from __future__ import annotations
import typing as t
import os
import io
import datetime
import pandas as pd

if t.TYPE_CHECKING:
    from fsspec import AbstractFileSystem
    from engines.fs.request_parser import FileOptions

from engines.fs.handlers.base import BaseFileHandler
from utils.dataset import merge_schema_dfs, promote_pandas_dtype


class ExcelFileHandler(BaseFileHandler):
    """
    Handles reading, describing, writing, and appending Excel and ODF files.
    """
    @staticmethod
    def _is_pandas_ge_2_1() -> bool:
        try:
            from packaging.version import Version
            return Version(pd.__version__) >= Version("2.1.0")
        except Exception:
            parts = []
            for p in str(pd.__version__).split(".")[:3]:
                digits = "".join(ch for ch in p if ch.isdigit())
                parts.append(int(digits) if digits else 0)
            while len(parts) < 3:
                parts.append(0)
            return tuple(parts) >= (2, 1, 0)

    @classmethod
    def _get_read_engine(cls, file_path: str) -> t.Optional[str]:
        _, file_ext = os.path.splitext(file_path.lower())

        has_calamine = False
        try:
            import python_calamine  # noqa: F401
            has_calamine = cls._is_pandas_ge_2_1()
        except ImportError:
            pass

        engine_map = {
            ".xls": "xlrd",
            ".xlt": "xlrd",
            ".xlsx": "calamine" if has_calamine else "openpyxl",
            ".xltx": "calamine" if has_calamine else "openpyxl",
            ".xlsm": "calamine" if has_calamine else "openpyxl",
            ".xltm": "calamine" if has_calamine else "openpyxl",
            ".xlsb": "calamine" if has_calamine else "pyxlsb",
            ".ods": "calamine" if has_calamine else "odf",
            ".ots": "calamine" if has_calamine else "odf",
        }
        return engine_map.get(file_ext)

    @classmethod
    def _group_by_sheet_name(cls, df: pd.DataFrame, metadata_prefix: str) -> t.Dict[str, pd.DataFrame]:
        sheet_name_col = metadata_prefix + "excel_sheet_name"
        if sheet_name_col not in df.columns or df.empty:
            return {"Sheet1": cls._drop_metadata_columns(df, metadata_prefix)}

        raw_names = df[sheet_name_col].astype(object)
        sheet_names = raw_names.where(raw_names.notna(), "Sheet1").astype(str)
        grouped: t.Dict[str, pd.DataFrame] = {}
        for sheet_name_str, group in df.groupby(sheet_names, sort=False):
            grouped[sheet_name_str] = cls._drop_metadata_columns(group, metadata_prefix)
        return grouped

    @staticmethod
    def _excel_cell_value(val: t.Any) -> t.Any:
        if val is None or isinstance(val, (str, int, bool)):
            return val
        if isinstance(val, float):
            return None if val != val else val
        if isinstance(val, pd.Timestamp):
            if pd.isna(val):
                return None
            dt = val.to_pydatetime()
            return dt.replace(tzinfo=None) if dt.tzinfo is not None else dt
        if isinstance(val, (datetime.datetime, datetime.time)):
            return val.replace(tzinfo=None) if val.tzinfo is not None else val
        try:
            if pd.isna(val):
                return None
        except (TypeError, ValueError):
            pass
        if hasattr(val, "item") and not isinstance(val, (str, bytes)):
            try:
                return val.item()
            except (ValueError, TypeError):
                pass
        return val

    @staticmethod
    def _strip_timezones(df: pd.DataFrame) -> pd.DataFrame:
        copied = False
        has_arrow_dtype = hasattr(pd, "ArrowDtype")
        for i in range(df.shape[1]):
            series = df.iloc[:, i]
            col_dtype = series.dtype
            is_tz_arrow = (
                has_arrow_dtype
                and isinstance(col_dtype, pd.ArrowDtype)
                and getattr(col_dtype.pyarrow_dtype, "tz", None) is not None
            )
            if isinstance(col_dtype, pd.DatetimeTZDtype) or is_tz_arrow:
                if not copied:
                    df = df.copy()
                    copied = True
                df.isetitem(i, series.dt.tz_localize(None))
            elif pd.api.types.is_object_dtype(col_dtype):
                if series.map(
                    lambda x: isinstance(x, (datetime.datetime, datetime.time, pd.Timestamp))
                    and getattr(x, "tzinfo", None) is not None
                ).any():
                    if not copied:
                        df = df.copy()
                        copied = True
                    df.isetitem(
                        i,
                        series.map(
                            lambda x: x.replace(tzinfo=None)
                            if isinstance(x, (datetime.datetime, datetime.time, pd.Timestamp))
                            and getattr(x, "tzinfo", None) is not None
                            else x
                        ),
                    )
        return df

    @classmethod
    def _write_df_to_openpyxl_ws(
        cls,
        ws: t.Any,
        df: pd.DataFrame,
        start_row: int,
        write_header: bool,
        leading_blank_rows: int = 0,
    ) -> None:
        cur_row = start_row
        for _ in range(leading_blank_rows):
            # Ensure XML row element exists so Excel readers count it when applying skiprows
            ws.cell(row=cur_row, column=1, value="")
            cur_row += 1
        if write_header:
            for col_idx, col_name in enumerate(df.columns, start=1):
                ws.cell(row=cur_row, column=col_idx, value=cls._excel_cell_value(col_name))
            cur_row += 1
        for row_vals in df.itertuples(index=False, name=None):
            for col_idx, val in enumerate(row_vals, start=1):
                ws.cell(row=cur_row, column=col_idx, value=cls._excel_cell_value(val))
            cur_row += 1

    def read(self, fs: AbstractFileSystem, file_path: str, options: t.Optional[FileOptions], metadata_prefix: str) -> t.Iterator[pd.DataFrame]:
        engine = self._get_read_engine(file_path)
        read_params = self._get_read_params(options)

        # Download via single sequential GET request (bypasses fragile HTTP Range requests)
        raw_bytes = fs.read_bytes(file_path)
        file_bytes = io.BytesIO(raw_bytes)

        sheets_dict: t.Dict[str, pd.DataFrame] = pd.read_excel(file_bytes, sheet_name=None, engine=engine, **read_params)
        multi_sheet = len(sheets_dict) > 1
        col_dtypes: t.Dict[t.Any, t.Any] = {}
        if multi_sheet:
            def _effective_sheet_dtype(s: pd.Series) -> t.Optional[t.Any]:
                dt = s.dtype
                if dt != object:
                    return dt
                if not s.empty:
                    non_null = s.dropna()
                    if not non_null.empty:
                        sample = non_null.iat[0]
                        if isinstance(sample, str):
                            return pd.StringDtype()
                        if isinstance(sample, bool):
                            return pd.Series(dtype="bool").dtype
                        if isinstance(sample, int):
                            return pd.Series(dtype="int64").dtype
                        if isinstance(sample, float):
                            return pd.Series(dtype="float64").dtype
                        return dt
                return None

            for sheet_df in sheets_dict.values():
                if sheet_df.empty and len(sheet_df.columns) == 0:
                    continue
                for col in sheet_df.columns:
                    eff_dt = _effective_sheet_dtype(sheet_df[col])
                    if col not in col_dtypes:
                        col_dtypes[col] = eff_dt
                    elif eff_dt is not None:
                        if col_dtypes[col] is None:
                            col_dtypes[col] = eff_dt
                        else:
                            col_dtypes[col] = promote_pandas_dtype(col_dtypes[col], eff_dt)
            col_dtypes = {
                col: (dt if dt is not None else pd.Series(dtype="object").dtype)
                for col, dt in col_dtypes.items()
            }
        else:
            for sheet_df in sheets_dict.values():
                for col, dt in sheet_df.dtypes.items():
                    if col not in col_dtypes:
                        col_dtypes[col] = dt
        master_columns = list(col_dtypes.keys())
        needs_align = multi_sheet and any(
            list(sheet_df.columns) != master_columns for sheet_df in sheets_dict.values()
        )

        for sheet_name, sheet_df in sheets_dict.items():
            if multi_sheet:
                if needs_align:
                    for col in master_columns:
                        if col not in sheet_df.columns:
                            target_dt = col_dtypes[col]
                            if pd.api.types.is_integer_dtype(target_dt) or pd.api.types.is_bool_dtype(target_dt):
                                sheet_df[col] = pd.Series(dtype="object", index=sheet_df.index)
                            else:
                                sheet_df[col] = pd.Series(dtype=target_dt, index=sheet_df.index)
                    sheet_df = sheet_df[master_columns].copy()
                else:
                    sheet_df = sheet_df.copy()
                for col in master_columns:
                    target_dt = col_dtypes[col]
                    cur_dt = sheet_df[col].dtype
                    if cur_dt == target_dt:
                        continue
                    if target_dt == object or isinstance(target_dt, pd.StringDtype):
                        sheet_df[col] = sheet_df[col].astype("object")
                    elif pd.api.types.is_float_dtype(target_dt) and pd.api.types.is_integer_dtype(cur_dt):
                        sheet_df[col] = sheet_df[col].astype(target_dt)
                    elif (
                        pd.api.types.is_integer_dtype(target_dt)
                        and pd.api.types.is_integer_dtype(cur_dt)
                        and target_dt.itemsize > cur_dt.itemsize
                    ):
                        sheet_df[col] = sheet_df[col].astype(target_dt)
            sheet_df[metadata_prefix + "excel_sheet_name"] = sheet_name
            sheet_df[metadata_prefix + "file_row_number"] = range(1, len(sheet_df) + 1)
            yield sheet_df

    def describe(self, fs: AbstractFileSystem, file_path: str, options: t.Optional[FileOptions], metadata_prefix: str) -> t.Optional[pd.DataFrame]:
        engine = self._get_read_engine(file_path)
        read_params = self._get_read_params(options)
        # Use nrows=1 to extract only one row without reading full data
        read_params["nrows"] = 1

        # Download via single sequential GET request
        raw_bytes = fs.read_bytes(file_path)
        file_bytes = io.BytesIO(raw_bytes)

        sheets_dict: t.Dict[str, pd.DataFrame] = pd.read_excel(file_bytes, sheet_name=None, engine=engine, **read_params)
        non_empty_sheets = [
            (sheet_name, sheet_df)
            for sheet_name, sheet_df in sheets_dict.items()
            if not (sheet_df.empty and len(sheet_df.columns) == 0)
        ]
        selected_sheets = non_empty_sheets if non_empty_sheets else list(sheets_dict.items())
        dfs: t.List[pd.DataFrame] = []
        for sheet_name, sheet_df in selected_sheets:
            sheet_df[metadata_prefix + "excel_sheet_name"] = sheet_name
            sheet_df[metadata_prefix + "file_row_number"] = range(1, len(sheet_df) + 1)
            dfs.append(sheet_df)
        return merge_schema_dfs(dfs)

    def _write_impl(self, fs: AbstractFileSystem, df: pd.DataFrame, write_path: str, options: t.Optional[FileOptions], metadata_prefix: str) -> pd.DataFrame:
        clean_df = self._drop_metadata_columns(df, metadata_prefix)
        _, file_ext = os.path.splitext(write_path.lower())
        
        if file_ext in (".xlsx", ".xlsm", ".xltx", ".xltm"):
            try:
                import xlsxwriter  # noqa: F401
                engine = "xlsxwriter"
            except ImportError:
                engine = "openpyxl"
        elif file_ext in (".ods", ".ots"):
            engine = "odf"
        elif file_ext in (".xls", ".xlt", ".xlsb"):
            raise ValueError(f"Writing {file_ext} files is not supported by Pandas. Please use .xlsx instead.")
        else:
            engine = None
        
        write_header = options.header if options else True
        sheets_to_write = self._group_by_sheet_name(df, metadata_prefix)

        with fs.open(write_path, "wb") as f:
            with pd.ExcelWriter(f, engine=engine) as writer:
                for sheet_name_str, clean_group in sheets_to_write.items():
                    self._strip_timezones(clean_group).to_excel(
                        writer, sheet_name=sheet_name_str, index=False, header=write_header
                    )

        return clean_df

    def _append_impl(self, fs: AbstractFileSystem, df: pd.DataFrame, read_path: str, write_path: str, options: t.Optional[FileOptions], metadata_prefix: str) -> pd.DataFrame:
        clean_df = self._drop_metadata_columns(df, metadata_prefix)
        _, file_ext = os.path.splitext(read_path.lower())
        
        has_existing = True
        try:
            with fs.open(read_path, "rb") as f:
                file_buffer = io.BytesIO(f.read())
        except FileNotFoundError:
            file_buffer = io.BytesIO()
            has_existing = False

        if file_ext in (".xlsx", ".xlsm", ".xltx", ".xltm"):
            engine = "openpyxl"
            can_overlay = True
        elif file_ext in (".ods", ".ots"):
            engine = "odf"
            can_overlay = False # ODF engine doesn't natively support overlay/append mode well
        else:
            raise ValueError(f"Append is not supported for {file_ext} files. Please use .xlsx.")
            
        sheets_to_append = self._group_by_sheet_name(df, metadata_prefix)
        write_header = options.header if options is not None else True
        skip_rows = options.excel_skip_rows if options is not None else 0

        if has_existing:
            if can_overlay:
                import openpyxl

                # Single-pass openpyxl load/validate/append (avoids parsing ZIP/XML twice)
                file_buffer.seek(0)
                keep_vba = file_ext in (".xlsm", ".xltm")
                wb = openpyxl.load_workbook(file_buffer, keep_vba=keep_vba)
                try:
                    for sheet_name, new_df in sheets_to_append.items():
                        if sheet_name in wb.sheetnames:
                            ws = wb[sheet_name]
                            last_non_empty_row = 0
                            for r_idx in range(ws.max_row or 0, 0, -1):
                                if any(cell.value is not None for cell in ws[r_idx]):
                                    last_non_empty_row = r_idx
                                    break

                            if last_non_empty_row <= skip_rows:
                                # Empty sheet or preamble-only sheet (no header/data past skip_rows)
                                self._write_df_to_openpyxl_ws(
                                    ws, new_df,
                                    start_row=(1 if last_non_empty_row == 0 else skip_rows + 1),
                                    write_header=write_header,
                                    leading_blank_rows=(skip_rows if last_non_empty_row == 0 else 0),
                                )
                                continue

                            new_cols = list(new_df.columns)
                            if write_header:
                                schema_row_idx = skip_rows + 1
                                raw_header_vals = [cell.value for cell in ws[schema_row_idx]] if schema_row_idx <= (ws.max_row or 0) else []
                                max_valid_col = 0
                                for c_idx in range(len(raw_header_vals) - 1, -1, -1):
                                    if raw_header_vals[c_idx] is not None:
                                        max_valid_col = c_idx + 1
                                        break
                                for r_idx in range(schema_row_idx + 1, last_non_empty_row + 1):
                                    row_cells = ws[r_idx]
                                    for c_idx in range(len(row_cells) - 1, max_valid_col - 1, -1):
                                        if row_cells[c_idx].value is not None:
                                            max_valid_col = c_idx + 1
                                            break
                                existing_cols = [
                                    (
                                        f"Unnamed: {i}"
                                        if (i >= len(raw_header_vals) or raw_header_vals[i] is None)
                                        else raw_header_vals[i]
                                    )
                                    for i in range(max_valid_col)
                                ]
                                if existing_cols != new_cols:
                                    raise ValueError(
                                        f"Schema mismatch for sheet '{sheet_name}'.\n"
                                        f"Expected: {existing_cols}\n"
                                        f"Got:      {new_cols}"
                                    )
                            else:
                                max_non_empty_col = 0
                                for r_idx in range(skip_rows + 1, last_non_empty_row + 1):
                                    row_cells = ws[r_idx]
                                    for c_idx in range(len(row_cells) - 1, -1, -1):
                                        if row_cells[c_idx].value is not None:
                                            if c_idx + 1 > max_non_empty_col:
                                                max_non_empty_col = c_idx + 1
                                            break
                                if max_non_empty_col != len(new_cols):
                                    raise ValueError(
                                        f"Schema mismatch for sheet '{sheet_name}'.\n"
                                        f"Expected {max_non_empty_col} columns, got {len(new_cols)}."
                                    )

                            self._write_df_to_openpyxl_ws(
                                ws, new_df, start_row=last_non_empty_row + 1,
                                write_header=False,
                            )
                        else:
                            ws = wb.create_sheet(title=sheet_name)
                            self._write_df_to_openpyxl_ws(
                                ws, new_df, start_row=1,
                                write_header=write_header,
                                leading_blank_rows=skip_rows,
                            )

                    file_buffer = io.BytesIO()
                    wb.save(file_buffer)
                finally:
                    wb.close()
            else:
                file_buffer.seek(0)
                with pd.ExcelFile(file_buffer, engine=engine) as excel_file:
                    existing_sheet_names = excel_file.sheet_names
                    final_sheets: t.Dict[str, pd.DataFrame] = {}
                    preambles: t.Dict[str, pd.DataFrame] = {}
                    untouched_sheets: t.Set[str] = set()

                    # Single read pass per sheet: preserve untouched sheets verbatim; extract preamble/validate/merge targets
                    for sheet_name in existing_sheet_names:
                        if sheet_name not in sheets_to_append:
                            final_sheets[sheet_name] = pd.read_excel(excel_file, sheet_name=sheet_name, header=None)
                            untouched_sheets.add(sheet_name)
                            continue

                        raw_df = pd.read_excel(excel_file, sheet_name=sheet_name, header=None)
                        if skip_rows > 0:
                            preamble_df = raw_df.iloc[:skip_rows]
                            if len(preamble_df) < skip_rows:
                                pad_rows = skip_rows - len(preamble_df)
                                width = max(preamble_df.shape[1], 1)
                                pad_df = pd.DataFrame([[""] + [None] * (width - 1)] * pad_rows)
                                if preamble_df.empty:
                                    preamble_df = pad_df
                                else:
                                    preamble_df = pd.concat(
                                        [preamble_df.reset_index(drop=True), pad_df],
                                        ignore_index=True,
                                    )
                            preambles[sheet_name] = preamble_df
                        body = raw_df.iloc[skip_rows:].reset_index(drop=True)
                        if body.empty:
                            existing_df = pd.DataFrame()
                        elif write_header:
                            header_row = body.iloc[0]
                            last_valid_col = -1
                            for col_idx in range(body.shape[1] - 1, -1, -1):
                                if pd.notna(header_row.iat[col_idx]) or body.iloc[1:, col_idx].notna().any():
                                    last_valid_col = col_idx
                                    break
                            if last_valid_col < 0:
                                existing_df = pd.DataFrame()
                            else:
                                trimmed = body.iloc[:, : last_valid_col + 1]
                                header_cols = [
                                    f"Unnamed: {i}" if pd.isna(v) else v
                                    for i, v in enumerate(trimmed.iloc[0].tolist())
                                ]
                                existing_df = trimmed.iloc[1:].reset_index(drop=True)
                                existing_df.columns = header_cols
                        else:
                            last_valid_col = -1
                            for col_idx in range(body.shape[1] - 1, -1, -1):
                                if body.iloc[:, col_idx].notna().any():
                                    last_valid_col = col_idx
                                    break
                            existing_df = pd.DataFrame() if last_valid_col < 0 else body.iloc[:, : last_valid_col + 1].copy()

                        new_part = sheets_to_append.pop(sheet_name)
                        existing_cols = list(existing_df.columns)
                        new_cols = list(new_part.columns)
                        if len(existing_cols) == 0:
                            final_sheets[sheet_name] = new_part
                        else:
                            if write_header:
                                if existing_cols != new_cols:
                                    raise ValueError(
                                        f"Schema mismatch for sheet '{sheet_name}'.\n"
                                        f"Expected: {existing_cols}\n"
                                        f"Got:      {new_cols}"
                                    )
                            else:
                                if len(existing_cols) != len(new_cols):
                                    raise ValueError(
                                        f"Schema mismatch for sheet '{sheet_name}'.\n"
                                        f"Expected {len(existing_cols)} columns, got {len(new_cols)}."
                                    )
                                new_part = new_part.set_axis(existing_df.columns, axis=1)
                            if len(set(existing_cols)) != len(existing_cols):
                                pos_existing = existing_df.set_axis(range(len(existing_cols)), axis=1)
                                pos_new = new_part.set_axis(range(len(existing_cols)), axis=1)
                                combined = pd.concat([pos_existing, pos_new], ignore_index=True)
                                combined.columns = existing_cols
                                final_sheets[sheet_name] = combined
                            else:
                                final_sheets[sheet_name] = pd.concat([existing_df, new_part], ignore_index=True)

                    # Include remaining brand new sheets (with blank preamble if skip_rows > 0)
                    for sheet_name, new_df in sheets_to_append.items():
                        if skip_rows > 0:
                            preambles[sheet_name] = pd.DataFrame([[""]] * skip_rows)
                        final_sheets[sheet_name] = new_df

                file_buffer = io.BytesIO() # Reset buffer
                with pd.ExcelWriter(file_buffer, engine=engine) as writer:
                    for sheet_name, sheet_df in final_sheets.items():
                        if sheet_name in untouched_sheets:
                            self._strip_timezones(sheet_df).to_excel(writer, sheet_name=sheet_name, index=False, header=False)
                            continue
                        preamble = preambles.get(sheet_name)
                        if preamble is not None and not preamble.empty:
                            # ODF writer does not reliably honor multiple startrow writes to the same sheet,
                            # so rebuild the sheet rows with preamble + optional header + data in a single write.
                            sheet_df = self._strip_timezones(sheet_df)
                            rows_to_concat: t.List[pd.DataFrame] = [
                                pd.DataFrame(preamble.values)
                            ]
                            if write_header:
                                rows_to_concat.append(pd.DataFrame([list(sheet_df.columns)]))
                            if not sheet_df.empty:
                                rows_to_concat.append(pd.DataFrame(sheet_df.values))
                            combined_sheet = pd.concat(rows_to_concat, ignore_index=True)
                            combined_sheet.to_excel(writer, sheet_name=sheet_name, index=False, header=False)
                        else:
                            self._strip_timezones(sheet_df).to_excel(writer, sheet_name=sheet_name, index=False, header=write_header)
        else:
            file_buffer = io.BytesIO()
            with pd.ExcelWriter(file_buffer, engine=engine) as writer:
                for sheet_name, sheet_df in sheets_to_append.items():
                    self._strip_timezones(sheet_df).to_excel(writer, sheet_name=sheet_name, index=False, header=write_header)

        # Write the completed buffer back to the file system, replacing the old immutable object
        with fs.open(write_path, "wb") as f:
            f.write(file_buffer.getbuffer())

        return clean_df

    def _get_read_params(self, options: t.Optional[FileOptions]) -> t.Dict[str, t.Any]:
        params = {"header": 0}
        if options:
            params["header"] = 0 if options.header else None
            if options.excel_skip_rows > 0:
                params["skiprows"] = options.excel_skip_rows
        return params