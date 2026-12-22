from __future__ import annotations
import typing as t
import os
import tempfile
import pandas as pd
import datetime
import decimal
import json
import math
import uuid

if t.TYPE_CHECKING:
    import openpyxl
    from pyspark.sql import DataFrame, SparkSession
    from engines.fs.request_parser import FileRequest, FileOptions
    from engines.fs.clients import FileSystemConnection

from engines.fs.handlers.base import BaseFileHandler
from engines.spark.file_handlers.base import BaseSparkFileHandler
from utils.dataset import DataFrameConverter
from utils.json import PortableJSONEncoder


class SparkExcelFileHandler(BaseSparkFileHandler):

    # Row count threshold to switch from fast in-memory batching to safe streaming
    STREAMING_THRESHOLD_ROWS = 50_000
    MAX_EXCEL_ROWS_PER_SHEET = 1_048_576
    _KNOWN_EXCEL_EXTENSIONS = frozenset({
        ".xls", ".xlsx", ".xlsm", ".xlsb", ".ods", ".xlt", ".xltx", ".xltm", ".ots",
    })

    @staticmethod
    def _ensure_parent_dir(fs: t.Any, target_path: str) -> None:
        if BaseFileHandler._is_object_store_prefix_fs(fs) or not hasattr(fs, "makedirs"):
            return
        parent_dir = os.path.dirname(target_path.rstrip("/"))
        if parent_dir and parent_dir not in ("/", "."):
            fs.makedirs(parent_dir, exist_ok=True)

    @staticmethod
    def _write_leading_blank_rows(ws: t.Any, start_row: int, end_row: int) -> None:
        for r_idx in range(start_row, end_row):
            # Emit explicit XML row elements so Excel readers (e.g. calamine) count them when applying skiprows
            ws.write_string(r_idx, 0, "")

    def _prepare_pandas_excel_df(
        self, df: DataFrame, metadata_prefix: str, cursor_meta_prefix: t.Optional[str]
    ) -> t.Tuple[DataFrame, pd.DataFrame]:
        clean_df = self._drop_metadata_columns(df, metadata_prefix)
        sheet_name_col = metadata_prefix + "excel_sheet_name"
        if sheet_name_col in df.columns:
            drop_cols = [c for c in df.columns if c.startswith(metadata_prefix) and c != sheet_name_col]
            df_with_sheet = df.drop(*drop_cols) if drop_cols else df
            if isinstance(cursor_meta_prefix, str) and cursor_meta_prefix and cursor_meta_prefix != metadata_prefix:
                df_with_sheet = df_with_sheet.withColumnRenamed(
                    sheet_name_col, cursor_meta_prefix + "excel_sheet_name"
                )
            return clean_df, DataFrameConverter.to_pandas(df_with_sheet)
        return clean_df, DataFrameConverter.to_pandas(clean_df)

    def _write_via_pandas(
        self, df: DataFrame, file_path: str, options: t.Optional[FileOptions], metadata_prefix: str,
        fs_conn: t.Optional[FileSystemConnection] = None,
    ) -> DataFrame:
        if not fs_conn:
            raise ValueError("FileSystemConnection (fs_conn) is required for writing files via Pandas.")

        fs_cursor = fs_conn.cursor()
        cursor_meta_prefix = getattr(fs_cursor, "METADATA_COLUMN_PREFIX", metadata_prefix)
        clean_df, pdf = self._prepare_pandas_excel_df(df, metadata_prefix, cursor_meta_prefix)
        stripped = self.strip_scheme(file_path)
        cleaned_path = stripped.rstrip("/") or stripped
        fs_cursor._write_single_file(pdf, cleaned_path, options)
        return clean_df

    def _append_via_pandas(
        self, df: DataFrame, file_path: str, options: t.Optional[FileOptions], metadata_prefix: str,
        fs_conn: t.Optional[FileSystemConnection] = None,
    ) -> DataFrame:
        if not fs_conn:
            raise ValueError("FileSystemConnection (fs_conn) is required for appending files via Pandas.")

        fs_cursor = fs_conn.cursor()
        cursor_meta_prefix = getattr(fs_cursor, "METADATA_COLUMN_PREFIX", metadata_prefix)
        clean_df, pdf = self._prepare_pandas_excel_df(df, metadata_prefix, cursor_meta_prefix)
        stripped = self.strip_scheme(file_path)
        cleaned_path = stripped.rstrip("/") or stripped
        fs_cursor._append_single_file(pdf, cleaned_path, options)
        return clean_df

    def _read_hadoop_fs(
        self, spark: SparkSession, files: t.Dict[str, t.Dict[str, t.Any]], consolidated_paths: t.List[str], request: FileRequest, metadata_prefix: str,
        fs_conn: t.Optional[FileSystemConnection] = None
    ) -> DataFrame:
        # As of Spark 4.2, native Excel datasource support is not built into core Spark.
        return self._read_via_pandas(spark, files, request, metadata_prefix, fs_conn)

    def _write_hadoop_fs(
        self, spark: SparkSession, df: DataFrame, file_path: str, options: t.Optional[FileOptions], metadata_prefix: str,
        fs_conn: t.Optional[FileSystemConnection] = None,
    ) -> DataFrame:
        normalized_path = file_path.rstrip("/") or file_path
        _, file_ext = os.path.splitext(normalized_path.lower())
        if file_ext in (".xlsx", ".xlsm", ".xltx", ".xltm"):
            try:
                import xlsxwriter
            except ImportError:
                return self._write_via_pandas(df, normalized_path, options, metadata_prefix, fs_conn)
        else:
            return self._write_via_pandas(df, normalized_path, options, metadata_prefix, fs_conn)

        sheet_name_col = metadata_prefix + "excel_sheet_name"
        total_row_count, sheet_counts, sheet_values = self._get_sheet_row_counts(df, sheet_name_col)
        if total_row_count <= self.STREAMING_THRESHOLD_ROWS:
            return self._write_via_pandas(df, normalized_path, options, metadata_prefix, fs_conn)

        if not fs_conn:
            raise ValueError("FileSystemConnection (fs_conn) is required for writing files.")

        cleaned_path = self.strip_scheme(normalized_path)

        # Use a local temp file on driver disk to eliminate s3fs RAM write buffering
        with tempfile.NamedTemporaryFile(suffix=file_ext, delete=False) as tmp_file:
            tmp_file_path = tmp_file.name

        try:
            clean_spark_df = self._stream_workbook_to_disk(
                df, tmp_file_path, options, metadata_prefix,
                total_row_count=total_row_count, sheet_counts=sheet_counts, sheet_values=sheet_values,
            )
            fs = fs_conn.get_fs()
            try:
                info = fs.info(cleaned_path)
                if info.get("type") == "directory":
                    BaseFileHandler._force_remove(fs, cleaned_path)
            except (FileNotFoundError, OSError):
                pass
            self._ensure_parent_dir(fs, cleaned_path)
            fs.put_file(tmp_file_path, cleaned_path)
        finally:
            if os.path.exists(tmp_file_path):
                os.remove(tmp_file_path)

        return clean_spark_df

    def _append_hadoop_fs(
        self, spark: SparkSession, df: DataFrame, file_path: str, options: t.Optional[FileOptions], metadata_prefix: str,
        fs_conn: t.Optional[FileSystemConnection] = None,
    ) -> DataFrame:
        normalized_path = file_path.rstrip("/") or file_path
        _, file_ext = os.path.splitext(normalized_path.lower())
        prechecked_info: t.Optional[t.Dict[str, t.Any]] = None
        info_checked = False
        cleaned_path = self.strip_scheme(normalized_path)
        fs: t.Any = None

        if file_ext not in self._KNOWN_EXCEL_EXTENSIONS and fs_conn is not None:
            fs = fs_conn.get_fs()
            try:
                prechecked_info = fs.info(cleaned_path)
            except FileNotFoundError:
                prechecked_info = None
            info_checked = True
            if isinstance(prechecked_info, dict) and prechecked_info.get("type") == "directory":
                for existing_path, _ in fs_conn.cursor()._lazy_glob(
                    cleaned_path, is_pattern=False, require_supported=False
                ):
                    _, inferred_ext = os.path.splitext(existing_path.rstrip("/").lower())
                    if inferred_ext in (".xlsx", ".xltx", ".xlsm", ".xltm"):
                        file_ext = inferred_ext
                        break

        if file_ext in (".xlsx", ".xltx"):
            try:
                import xlsxwriter
                import openpyxl
            except ImportError:
                return self._append_via_pandas(df, normalized_path, options, metadata_prefix, fs_conn)
        else:
            return self._append_via_pandas(df, normalized_path, options, metadata_prefix, fs_conn)

        sheet_name_col = metadata_prefix + "excel_sheet_name"
        total_row_count, sheet_counts, sheet_values = self._get_sheet_row_counts(df, sheet_name_col)
        if total_row_count <= self.STREAMING_THRESHOLD_ROWS:
            return self._append_via_pandas(df, normalized_path, options, metadata_prefix, fs_conn)

        if not fs_conn:
            raise ValueError("FileSystemConnection (fs_conn) is required for appending files.")

        if fs is None:
            fs = fs_conn.get_fs()
        if info_checked:
            info = prechecked_info
            is_existing_dir = isinstance(info, dict) and info.get("type") == "directory"
            has_existing = isinstance(info, dict) and info.get("type") == "file"
        else:
            try:
                info = fs.info(cleaned_path)
                is_existing_dir = info.get("type") == "directory"
                has_existing = info.get("type") == "file"
            except FileNotFoundError:
                is_existing_dir = False
                has_existing = False
        if not has_existing:
            target_path = (
                f"{cleaned_path.rstrip('/')}/part-00000-{uuid.uuid4()}-c000{file_ext}"
                if is_existing_dir
                else cleaned_path
            )
            with tempfile.NamedTemporaryFile(suffix=file_ext, delete=False) as tmp_file:
                tmp_file_path = tmp_file.name
            try:
                clean_spark_df = self._stream_workbook_to_disk(
                    df, tmp_file_path, options, metadata_prefix, 
                    total_row_count=total_row_count, sheet_counts=sheet_counts, sheet_values=sheet_values,
                    old_wb=None
                )
                self._ensure_parent_dir(fs, target_path)
                fs.put_file(tmp_file_path, target_path)
            finally:
                if os.path.exists(tmp_file_path):
                    os.remove(tmp_file_path)
            return clean_spark_df

        with tempfile.NamedTemporaryFile(suffix=file_ext, delete=False) as in_tmp:
            in_tmp_path = in_tmp.name
        with tempfile.NamedTemporaryFile(suffix=file_ext, delete=False) as out_tmp:
            out_tmp_path = out_tmp.name

        try:
            fs.get_file(cleaned_path, in_tmp_path)
            old_wb = openpyxl.load_workbook(in_tmp_path, read_only=True)
            try:
                clean_spark_df = self._stream_workbook_to_disk(
                    df, out_tmp_path, options, metadata_prefix, old_wb=old_wb,
                    total_row_count=total_row_count, sheet_counts=sheet_counts, sheet_values=sheet_values,
                )
            finally:
                old_wb.close()
            fs.put_file(out_tmp_path, cleaned_path)
        finally:
            if os.path.exists(in_tmp_path):
                os.remove(in_tmp_path)
            if os.path.exists(out_tmp_path):
                os.remove(out_tmp_path)

        return clean_spark_df

    def _stream_workbook_to_disk(
        self, df: DataFrame, out_tmp_path: str, options: t.Optional[FileOptions], metadata_prefix: str,
        old_wb: t.Optional[openpyxl.Workbook] = None,
        total_row_count: t.Optional[int] = None, sheet_counts: t.Optional[t.Dict[str, int]] = None, sheet_values: t.Optional[t.Dict[str, t.Any]] = None,
    ) -> DataFrame:
        """
        Unified logic for streaming PySpark rows to a constant-memory Excel workbook on local disk.
        If `old_wb` (an openpyxl read-only workbook) is provided, it acts as an append operation.
        """
        import xlsxwriter

        sheet_name_col = metadata_prefix + "excel_sheet_name"
        if (sheet_counts is None or sheet_values is None) and sheet_name_col in df.columns:
            _, sheet_counts, sheet_values = self._get_sheet_row_counts(df, sheet_name_col)

        clean_spark_df = self._drop_metadata_columns(df, metadata_prefix)
        write_header = options.header if options else True
        skip_rows = options.excel_skip_rows if (options and options.excel_skip_rows) else 0

        new_wb = xlsxwriter.Workbook(
            out_tmp_path,
            {
                "constant_memory": True,
                "nan_inf_to_errors": True,
                "strings_to_urls": False,
                "strings_to_formulas": False,
            },
        )
        try:
            processed_sheets = set()
            if sheet_name_col in df.columns and sheet_values is not None and sheet_counts is not None:
                # Normalize sheet_values/sheet_counts case-insensitively and map "" to "Sheet1"
                norm_counts: t.Dict[str, int] = {}
                norm_values: t.Dict[str, t.List[t.Any]] = {}
                lower_to_sheet: t.Dict[str, str] = {}
                for raw_name, raw_val in sheet_values.items():
                    base_name = raw_name if raw_name else "Sheet1"
                    canonical = lower_to_sheet.setdefault(base_name.lower(), base_name)
                    norm_counts[canonical] = norm_counts.get(canonical, 0) + sheet_counts.get(raw_name, 0)
                    vals_list = raw_val if isinstance(raw_val, list) else [raw_val]
                    norm_values.setdefault(canonical, []).extend(vals_list)
                sheet_counts = norm_counts
                sheet_values = norm_values

                # Copy old sheets (if appending) and append matching new data
                if old_wb is not None:
                    for sheet_name in old_wb.sheetnames:
                        old_ws = old_wb[sheet_name]
                        if hasattr(old_ws, "reset_dimensions"):
                            old_ws.reset_dimensions()
                        new_ws = new_wb.add_worksheet(sheet_name)

                        last_non_empty_count = 0
                        schema_row = None
                        max_body_col = 0
                        pending_blank_rows: t.List[t.Tuple[int, t.Any]] = []
                        for row_idx, row_vals in enumerate(old_ws.iter_rows(values_only=True)):
                            row_width = self._effective_row_width(row_vals)
                            if row_idx == skip_rows:
                                schema_row = row_vals
                            if row_idx >= skip_rows and row_width > max_body_col:
                                max_body_col = row_width
                            if row_width == 0:
                                pending_blank_rows.append((row_idx, row_vals))
                            else:
                                for p_idx, p_vals in pending_blank_rows:
                                    self._write_leading_blank_rows(new_ws, p_idx, p_idx + 1)
                                pending_blank_rows.clear()
                                new_ws.write_row(row_idx, 0, self._sanitize_row(row_vals))
                                last_non_empty_count = row_idx + 1

                        matched_key = lower_to_sheet.get(sheet_name.lower())
                        if matched_key is not None:
                            sheet_spark_df = self._filter_sheet_df(df, sheet_name_col, sheet_values[matched_key])
                            clean_sheet_df = self._drop_metadata_columns(sheet_spark_df, metadata_prefix)
                            clean_sheet_df, _ = DataFrameConverter._preprocess_spark_df(clean_sheet_df)

                            body_is_empty = max_body_col == 0
                            if not body_is_empty:
                                self._validate_append_schema(
                                    schema_row,
                                    list(clean_sheet_df.columns),
                                    write_header,
                                    sheet_name,
                                    effective_col_count=max_body_col,
                                )

                            new_rows_count = sheet_counts[matched_key]
                            start_offset = max(last_non_empty_count, skip_rows) if body_is_empty else last_non_empty_count
                            header_rows = 1 if (body_is_empty and write_header) else 0
                            if (start_offset + header_rows + new_rows_count) > self.MAX_EXCEL_ROWS_PER_SHEET:
                                raise ValueError(
                                    f"Sheet '{sheet_name}' total rows ({start_offset + header_rows + new_rows_count:,}) exceeds Excel limit."
                                )

                            if body_is_empty and start_offset > last_non_empty_count:
                                self._write_leading_blank_rows(new_ws, last_non_empty_count, start_offset)

                            if body_is_empty and write_header:
                                new_ws.write_row(start_offset, 0, clean_sheet_df.columns)
                                start_offset += 1

                            for r_offset, row in enumerate(clean_sheet_df.toLocalIterator(), start=start_offset):
                                new_ws.write_row(r_offset, 0, self._sanitize_row(row))

                            processed_sheets.add(matched_key)
                # Add brand new sheets (either new writes, or appends creating non-existent sheets)
                for sheet_name_str, raw_vals in sheet_values.items():
                    if sheet_name_str not in processed_sheets:
                        new_ws = new_wb.add_worksheet(sheet_name_str)
                        sheet_spark_df = self._filter_sheet_df(df, sheet_name_col, raw_vals)

                        sheet_count = sheet_counts[sheet_name_str]
                        new_sheet_skip = skip_rows if old_wb is not None else 0
                        header_rows = 1 if write_header else 0
                        if (new_sheet_skip + sheet_count + header_rows) > self.MAX_EXCEL_ROWS_PER_SHEET:
                            raise ValueError(
                                f"Sheet '{sheet_name_str}' contains {new_sheet_skip + sheet_count + header_rows:,} rows, exceeding Excel's limit."
                            )

                        clean_sheet_df = self._drop_metadata_columns(sheet_spark_df, metadata_prefix)
                        clean_sheet_df, _ = DataFrameConverter._preprocess_spark_df(clean_sheet_df)

                        if new_sheet_skip > 0:
                            self._write_leading_blank_rows(new_ws, 0, new_sheet_skip)

                        start_offset = new_sheet_skip
                        if write_header:
                            new_ws.write_row(start_offset, 0, clean_sheet_df.columns)
                            start_offset += 1

                        # Stream rows from PySpark partitions directly to disk via toLocalIterator
                        for r_offset, row in enumerate(clean_sheet_df.toLocalIterator(), start=start_offset):
                            new_ws.write_row(r_offset, 0, self._sanitize_row(row))

                if not sheet_values and (old_wb is None or not old_wb.sheetnames):
                    new_ws = new_wb.add_worksheet("Sheet1")
                    if write_header:
                        new_ws.write_row(0, 0, clean_spark_df.columns)
            else: # Single sheet append/write logic
                clean_spark_df, _ = DataFrameConverter._preprocess_spark_df(clean_spark_df)
                if old_wb is not None and old_wb.sheetnames:
                    target_sheet = old_wb.sheetnames[0]
                    for s_name in old_wb.sheetnames:
                        old_ws = old_wb[s_name]
                        if hasattr(old_ws, "reset_dimensions"):
                            old_ws.reset_dimensions()
                        new_ws = new_wb.add_worksheet(s_name)

                        last_non_empty_count = 0
                        schema_row = None
                        max_body_col = 0
                        pending_blank_rows: t.List[t.Tuple[int, t.Any]] = []
                        for row_idx, row_vals in enumerate(old_ws.iter_rows(values_only=True)):
                            row_width = self._effective_row_width(row_vals)
                            if row_idx == skip_rows:
                                schema_row = row_vals
                            if row_idx >= skip_rows and row_width > max_body_col:
                                max_body_col = row_width
                            if row_width == 0:
                                pending_blank_rows.append((row_idx, row_vals))
                            else:
                                for p_idx, p_vals in pending_blank_rows:
                                    self._write_leading_blank_rows(new_ws, p_idx, p_idx + 1)
                                pending_blank_rows.clear()
                                new_ws.write_row(row_idx, 0, self._sanitize_row(row_vals))
                                last_non_empty_count = row_idx + 1

                        if s_name == target_sheet:
                            body_is_empty = max_body_col == 0
                            if not body_is_empty:
                                self._validate_append_schema(
                                    schema_row,
                                    list(clean_spark_df.columns),
                                    write_header,
                                    s_name,
                                    effective_col_count=max_body_col,
                                )

                            new_rows_count = total_row_count if total_row_count is not None else df.count()
                            start_offset = max(last_non_empty_count, skip_rows) if body_is_empty else last_non_empty_count
                            header_rows = 1 if (body_is_empty and write_header) else 0
                            if (start_offset + header_rows + new_rows_count) > self.MAX_EXCEL_ROWS_PER_SHEET:
                                raise ValueError(f"Sheet '{s_name}' total rows exceeds Excel limit.")

                            if body_is_empty and start_offset > last_non_empty_count:
                                self._write_leading_blank_rows(new_ws, last_non_empty_count, start_offset)

                            if body_is_empty and write_header:
                                new_ws.write_row(start_offset, 0, clean_spark_df.columns)
                                start_offset += 1

                            for r_offset, row in enumerate(clean_spark_df.toLocalIterator(), start=start_offset):
                                new_ws.write_row(r_offset, 0, self._sanitize_row(row))
                else:
                    new_rows_count = total_row_count if total_row_count is not None else clean_spark_df.count()
                    header_rows = 1 if write_header else 0
                    if (new_rows_count + header_rows) > self.MAX_EXCEL_ROWS_PER_SHEET:
                        raise ValueError(f"Dataset contains {new_rows_count + header_rows:,} rows, exceeding Excel's limit.")

                    new_ws = new_wb.add_worksheet("Sheet1")

                    start_offset = 0
                    if write_header:
                        new_ws.write_row(0, 0, clean_spark_df.columns)
                        start_offset = 1

                    # Stream rows from PySpark partitions directly to disk
                    for row_idx, row in enumerate(clean_spark_df.toLocalIterator(), start=start_offset):
                        new_ws.write_row(row_idx, 0, self._sanitize_row(row))
        finally:
            new_wb.close()

        return clean_spark_df

    @staticmethod
    def _filter_sheet_df(df: DataFrame, sheet_name_col: str, raw_values: t.Any) -> DataFrame:
        values = raw_values if isinstance(raw_values, list) else [raw_values]
        has_null = False
        has_nan = False
        non_nulls: t.List[t.Any] = []
        for v in values:
            if v is None:
                has_null = True
            elif isinstance(v, float) and math.isnan(v):
                has_nan = True
            else:
                non_nulls.append(v)

        col_expr = df[sheet_name_col]
        conditions = []
        if len(non_nulls) == 1:
            conditions.append(col_expr == non_nulls[0])
        elif len(non_nulls) > 1:
            conditions.append(col_expr.isin(non_nulls))

        if has_null:
            conditions.append(col_expr.isNull())

        if has_nan:
            try:
                from pyspark.sql import functions as F
                nan_cond = F.isnan(col_expr)
            except ImportError:
                nan_cond = col_expr.eqNullSafe(float("nan"))
            conditions.append(nan_cond)

        cond = conditions[0]
        for extra_cond in conditions[1:]:
            cond = cond | extra_cond

        return df.filter(cond)

    @staticmethod
    def _effective_row_width(row: t.Optional[t.Sequence[t.Any]]) -> int:
        if not row:
            return 0
        for idx in range(len(row) - 1, -1, -1):
            if row[idx] is not None:
                return idx + 1
        return 0

    @staticmethod
    def _validate_append_schema(
        existing_first_row: t.Optional[t.Sequence[t.Any]],
        new_columns: t.List[str],
        write_header: bool,
        sheet_name: str,
        effective_col_count: t.Optional[int] = None,
    ) -> None:
        width = (
            effective_col_count
            if effective_col_count is not None
            else SparkExcelFileHandler._effective_row_width(existing_first_row)
        )
        if width == 0:
            return

        if write_header:
            existing_cols = [
                str(existing_first_row[i])
                if (existing_first_row is not None and i < len(existing_first_row) and existing_first_row[i] is not None)
                else f"Unnamed: {i}"
                for i in range(width)
            ]
            incoming_cols = [str(c) for c in new_columns]
            if existing_cols != incoming_cols:
                raise ValueError(
                    f"Schema mismatch when appending to sheet '{sheet_name}': "
                    f"existing columns {existing_cols} do not match incoming columns {incoming_cols}."
                )
        else:
            if width != len(new_columns):
                raise ValueError(
                    f"Schema mismatch when appending to sheet '{sheet_name}': "
                    f"existing column count ({width}) does not match incoming column count ({len(new_columns)})."
                )

    def _get_sheet_row_counts(
        self, df: DataFrame, sheet_name_col: str
    ) -> t.Tuple[int, t.Optional[t.Dict[str, int]], t.Optional[t.Dict[str, t.List[t.Any]]]]:
        """
        Consolidates row counting and distinct sheet lookup into a single Spark Action.
        Returns: (total_row_count, sheet_counts_map, sheet_values_map)
        """
        if sheet_name_col in df.columns:
            sheet_stats = df.groupBy(sheet_name_col).count().collect()
            sheet_counts: t.Dict[str, int] = {}
            sheet_values: t.Dict[str, t.List[t.Any]] = {}
            canonical_by_lower: t.Dict[str, str] = {}
            total_row_count = 0
            for row in sheet_stats:
                val = row[0]
                cnt = row['count']
                raw_str = str(val) if (val is not None and pd.notna(val)) else "Sheet1"
                sheet_str = raw_str if raw_str else "Sheet1"
                canonical = canonical_by_lower.setdefault(sheet_str.lower(), sheet_str)
                sheet_counts[canonical] = sheet_counts.get(canonical, 0) + cnt
                sheet_values.setdefault(canonical, []).append(val)
                total_row_count += cnt
            return total_row_count, sheet_counts, sheet_values
        else:
            return df.count(), None, None

    @classmethod
    def _make_json_safe(cls, obj: t.Any) -> t.Any:
        if hasattr(obj, "asDict"):
            return cls._make_json_safe(obj.asDict(recursive=True))
        if isinstance(obj, dict):
            return {
                (k if isinstance(k, (str, int, float, bool)) or k is None else str(k)): cls._make_json_safe(v)
                for k, v in obj.items()
            }
        if isinstance(obj, (list, tuple, set, frozenset)):
            return [cls._make_json_safe(item) for item in obj]
        return obj

    @staticmethod
    def _sanitize_row(row):
        """Helper to convert nested PySpark Row objects (Structs) and complex types into Excel-safe values."""
        sanitized = []
        for val in row:
            if hasattr(val, "asDict"):
                sanitized.append(json.dumps(SparkExcelFileHandler._make_json_safe(val), cls=_ExcelJSONEncoder))
            elif isinstance(val, (dict, list, tuple, set, frozenset)):
                sanitized.append(json.dumps(SparkExcelFileHandler._make_json_safe(val), cls=_ExcelJSONEncoder))
            elif isinstance(val, (bytes, bytearray)):
                sanitized.append(val.decode("utf-8", errors="replace"))
            elif isinstance(val, memoryview):
                sanitized.append(val.tobytes().decode("utf-8", errors="replace"))
            elif isinstance(val, (datetime.date, datetime.datetime, datetime.time)):
                # Safely serializes date/time objects to string format to prevent xlsxwriter serialization crashes.
                sanitized.append(val.isoformat())
            elif getattr(val, "t", None) == "array" and hasattr(val, "text"):
                sanitized.append(val.text)
            elif getattr(val, "t", None) == "dataTable" and hasattr(val, "ref"):
                sanitized.append(None)
            elif val is None or isinstance(val, (str, int, float, bool, decimal.Decimal, datetime.timedelta)):
                sanitized.append(val)
            else:
                sanitized.append(str(val))
        return sanitized


class _ExcelJSONEncoder(PortableJSONEncoder):
    def default(self, obj):
        try:
            return super().default(obj)
        except TypeError:
            return str(obj)