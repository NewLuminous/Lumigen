import datetime
import io
import math
import os
import shutil
import tempfile
import unittest
import uuid
import zipfile
from unittest.mock import MagicMock, patch

import openpyxl
from fsspec.implementations.local import LocalFileSystem
from fsspec.implementations.memory import MemoryFileSystem

from engines.fs.cursor import FileSystemCursor
from engines.fs.request_parser import FileOptions
from engines.spark.file_handlers.excel import SparkExcelFileHandler
from utils.dataset import DataFrameConverter


class _FakeSparkRow:
    def __init__(self, data: dict):
        self._data = data

    def asDict(self, recursive: bool = False):
        return dict(self._data)


class _FakeStatRow:
    def __init__(self, sheet_val, count_val):
        self._sheet_val = sheet_val
        self._count_val = count_val

    def __getitem__(self, key):
        if key == 0:
            return self._sheet_val
        if key == "count":
            return self._count_val
        raise KeyError(key)


class _FakeWorksheet:
    def __init__(self, rows):
        self._rows = rows

    def iter_rows(self, values_only=True):
        return iter(self._rows)


class _FakeWorkbook:
    def __init__(self, sheets: dict):
        self._sheets = {name: _FakeWorksheet(rows) for name, rows in sheets.items()}

    @property
    def sheetnames(self):
        return list(self._sheets.keys())

    def __getitem__(self, name):
        return self._sheets[name]


class _SparkSQLFakeExpr:
    def __init__(self, eval_row):
        self._eval_row = eval_row

    def eval_row(self, row, col_index):
        return self._eval_row(row, col_index)

    def __or__(self, other):
        return _SparkSQLFakeExpr(
            lambda row, ci: self.eval_row(row, ci) or other.eval_row(row, ci)
        )

    def __and__(self, other):
        return _SparkSQLFakeExpr(
            lambda row, ci: self.eval_row(row, ci) and other.eval_row(row, ci)
        )


def _spark_eq_val(left, right):
    if left is None or right is None:
        return False
    if isinstance(left, float) and math.isnan(left) and isinstance(right, float) and math.isnan(right):
        return True
    return left == right


def _spark_eq_null_safe_val(left, right):
    if left is None and right is None:
        return True
    if left is None or right is None:
        return False
    if isinstance(left, float) and math.isnan(left) and isinstance(right, float) and math.isnan(right):
        return True
    return left == right


class _SparkSQLFakeColumn:
    def __init__(self, col_name):
        self.col_name = col_name

    def isNull(self):
        # In Spark SQL, NaN is NOT NULL
        return _SparkSQLFakeExpr(lambda row, ci: row[ci[self.col_name]] is None)

    def __eq__(self, other):
        return _SparkSQLFakeExpr(lambda row, ci: _spark_eq_val(row[ci[self.col_name]], other))

    def __ne__(self, other):
        def _pred(row, ci):
            val = row[ci[self.col_name]]
            if val is None or other is None:
                return False
            return not _spark_eq_val(val, other)

        return _SparkSQLFakeExpr(_pred)

    def eqNullSafe(self, other):
        return _SparkSQLFakeExpr(lambda row, ci: _spark_eq_null_safe_val(row[ci[self.col_name]], other))

    def isin(self, vals):
        values = list(vals)

        def _pred(row, ci):
            val = row[ci[self.col_name]]
            if val is None:
                return False
            return any(_spark_eq_val(val, v) for v in values if v is not None)

        return _SparkSQLFakeExpr(_pred)


class _SparkSQLFakeDF:
    def __init__(self, columns, rows):
        self.columns = list(columns)
        self.rows = [tuple(r) for r in rows]

    def __getitem__(self, col_name):
        return _SparkSQLFakeColumn(col_name)

    def groupBy(self, col_name):
        col_idx = self.columns.index(col_name)
        rows = self.rows

        class _Grouped:
            def count(self):
                class _Counter:
                    def collect(self):
                        entries = []
                        counts = []
                        for row in rows:
                            val = row[col_idx]
                            matched = False
                            for i, existing in enumerate(entries):
                                if _spark_eq_null_safe_val(existing, val):
                                    counts[i] += 1
                                    matched = True
                                    break
                            if not matched:
                                entries.append(val)
                                counts.append(1)
                        return [_FakeStatRow(k, c) for k, c in zip(entries, counts)]

                return _Counter()

        return _Grouped()

    def filter(self, expr):
        col_index = {c: i for i, c in enumerate(self.columns)}
        filtered = [row for row in self.rows if expr.eval_row(row, col_index)]
        return _SparkSQLFakeDF(self.columns, filtered)

    def drop(self, *cols):
        drop_set = set(cols)
        keep_indices = [i for i, c in enumerate(self.columns) if c not in drop_set]
        new_cols = [self.columns[i] for i in keep_indices]
        new_rows = [tuple(row[i] for i in keep_indices) for row in self.rows]
        return _SparkSQLFakeDF(new_cols, new_rows)

    def withColumnRenamed(self, old, new):
        new_cols = [new if c == old else c for c in self.columns]
        return _SparkSQLFakeDF(new_cols, self.rows)

    def toLocalIterator(self):
        return iter(self.rows)

    def count(self):
        return len(self.rows)


class TestSparkExcelFileHandler(unittest.TestCase):
    def test_stream_workbook_to_disk_handles_struct_list_nan_and_inf_without_xlsxwriter_crash(self):
        handler = SparkExcelFileHandler()
        cases = [
            ("struct", _FakeSparkRow({"a": 1})),
            ("list", [1, 2]),
            ("nan", float("nan")),
            ("inf", float("inf")),
        ]
        for label, value in cases:
            with self.subTest(value_type=label):
                df = MagicMock()
                df.columns = ["col"]
                df.drop.return_value = df
                df.toLocalIterator.return_value = iter([(value,)])

                with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
                    tmp_path = tmp.name
                try:
                    with patch.object(DataFrameConverter, "_preprocess_spark_df", return_value=(df, {})):
                        handler._stream_workbook_to_disk(
                            df, tmp_path, FileOptions(header=True), "_metadata_", total_row_count=1
                        )
                    self.assertGreater(os.path.getsize(tmp_path), 0)
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)

    def test_get_sheet_row_counts_does_not_overwrite_when_null_and_sheet1_both_exist(self):
        handler = SparkExcelFileHandler()
        df = MagicMock()
        df.columns = ["id", "_metadata_excel_sheet_name"]
        df.groupBy.return_value.count.return_value.collect.return_value = [
            _FakeStatRow(None, 30_000),
            _FakeStatRow("Sheet1", 25_000),
        ]

        total, sheet_counts, _ = handler._get_sheet_row_counts(df, "_metadata_excel_sheet_name")

        self.assertEqual(total, 55_000)
        self.assertEqual(sheet_counts["Sheet1"], 55_000)

    def test_stream_workbook_to_disk_counts_header_row_against_max_excel_row_limit(self):
        handler = SparkExcelFileHandler()

        with self.subTest(mode="single_sheet"):
            df = MagicMock()
            df.columns = ["id"]
            df.drop.return_value = df
            df.toLocalIterator.return_value = iter([])

            with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                with patch.object(DataFrameConverter, "_preprocess_spark_df", return_value=(df, {})):
                    with self.assertRaises(ValueError):
                        handler._stream_workbook_to_disk(
                            df,
                            tmp_path,
                            FileOptions(header=True),
                            "_metadata_",
                            total_row_count=SparkExcelFileHandler.MAX_EXCEL_ROWS_PER_SHEET,
                        )
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        with self.subTest(mode="multi_sheet"):
            df = MagicMock()
            df.columns = ["id", "_metadata_excel_sheet_name"]
            df.drop.return_value = df
            df.__getitem__.return_value = MagicMock()
            filtered_df = MagicMock()
            filtered_df.columns = ["id"]
            filtered_df.drop.return_value = filtered_df
            filtered_df.toLocalIterator.return_value = iter([])
            df.filter.return_value = filtered_df

            with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                with patch.object(DataFrameConverter, "_preprocess_spark_df", return_value=(df, {})):
                    with self.assertRaises(ValueError):
                        handler._stream_workbook_to_disk(
                            df,
                            tmp_path,
                            FileOptions(header=True),
                            "_metadata_",
                            sheet_counts={"Sheet1": SparkExcelFileHandler.MAX_EXCEL_ROWS_PER_SHEET},
                            sheet_values={"Sheet1": "Sheet1"},
                        )
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

    def test_stream_workbook_to_disk_append_validates_schema_compatibility(self):
        handler = SparkExcelFileHandler()
        old_wb = _FakeWorkbook({"Sheet1": [("id", "name"), (1, "alice")]})

        with self.subTest(mode="single_sheet"):
            df = MagicMock()
            df.columns = ["x", "y", "z"]
            df.drop.return_value = df
            df.toLocalIterator.return_value = iter([(1, 2, 3)])

            with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                with patch.object(DataFrameConverter, "_preprocess_spark_df", return_value=(df, {})):
                    with self.assertRaises(ValueError):
                        handler._stream_workbook_to_disk(
                            df,
                            tmp_path,
                            FileOptions(header=True),
                            "_metadata_",
                            old_wb=old_wb,
                            total_row_count=1,
                        )
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        with self.subTest(mode="multi_sheet"):
            df = MagicMock()
            df.columns = ["x", "y", "z", "_metadata_excel_sheet_name"]
            df.drop.return_value = df
            df.__getitem__.return_value = MagicMock()
            filtered_df = MagicMock()
            filtered_df.columns = ["x", "y", "z"]
            filtered_df.drop.return_value = filtered_df
            filtered_df.toLocalIterator.return_value = iter([(1, 2, 3)])
            df.filter.return_value = filtered_df

            with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                with patch.object(DataFrameConverter, "_preprocess_spark_df", return_value=(df, {})):
                    with self.assertRaises(ValueError):
                        handler._stream_workbook_to_disk(
                            df,
                            tmp_path,
                            FileOptions(header=True),
                            "_metadata_",
                            old_wb=old_wb,
                            sheet_counts={"Sheet1": 1},
                            sheet_values={"Sheet1": "Sheet1"},
                        )
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

    def test_stream_workbook_to_disk_single_sheet_append_to_empty_sheet_writes_header(self):
        handler = SparkExcelFileHandler()
        old_wb = _FakeWorkbook({"Sheet1": []})
        df = MagicMock()
        df.columns = ["id", "name"]
        df.drop.return_value = df
        df.toLocalIterator.return_value = iter([(1, "alice")])

        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            with patch.object(DataFrameConverter, "_preprocess_spark_df", return_value=(df, {})):
                handler._stream_workbook_to_disk(
                    df,
                    tmp_path,
                    FileOptions(header=True),
                    "_metadata_",
                    old_wb=old_wb,
                    total_row_count=1,
                )
            wb = openpyxl.load_workbook(tmp_path, read_only=True)
            try:
                rows = list(wb["Sheet1"].iter_rows(values_only=True))
            finally:
                wb.close()
            self.assertEqual(rows, [("id", "name"), (1, "alice")])
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_stream_workbook_to_disk_multisheet_applies_preprocess_spark_df(self):
        handler = SparkExcelFileHandler()

        raw_df = MagicMock()
        raw_df.columns = ["val", "_metadata_excel_sheet_name"]
        raw_df.__getitem__.return_value = MagicMock()
        raw_filtered = MagicMock()
        raw_filtered.columns = ["val"]
        raw_filtered.drop.return_value = raw_filtered
        raw_filtered.toLocalIterator.return_value = iter([("RAW_UNPREPROCESSED",)])
        raw_df.filter.return_value = raw_filtered

        preprocessed_df = MagicMock()
        preprocessed_df.columns = ["val"]
        preprocessed_df.drop.return_value = preprocessed_df
        preprocessed_df.toLocalIterator.return_value = iter([("PREPROCESSED",)])

        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            with patch.object(DataFrameConverter, "_preprocess_spark_df", return_value=(preprocessed_df, {})):
                handler._stream_workbook_to_disk(
                    raw_df,
                    tmp_path,
                    FileOptions(header=True),
                    "_metadata_",
                    sheet_counts={"Sales": 1},
                    sheet_values={"Sales": "Sales"},
                )
            wb = openpyxl.load_workbook(tmp_path, read_only=True)
            try:
                rows = list(wb["Sales"].iter_rows(values_only=True))
            finally:
                wb.close()
            self.assertEqual(rows[1][0], "PREPROCESSED")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_stream_workbook_to_disk_single_sheet_append_writes_data_when_old_wb_has_no_sheets(self):
        handler = SparkExcelFileHandler()
        old_wb = _FakeWorkbook({})
        df = MagicMock()
        df.columns = ["id", "name"]
        df.drop.return_value = df
        df.toLocalIterator.return_value = iter([(1, "alice")])

        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            with patch.object(DataFrameConverter, "_preprocess_spark_df", return_value=(df, {})):
                handler._stream_workbook_to_disk(
                    df,
                    tmp_path,
                    FileOptions(header=True),
                    "_metadata_",
                    old_wb=old_wb,
                    total_row_count=1,
                )
            wb = openpyxl.load_workbook(tmp_path, read_only=True)
            try:
                rows = list(wb["Sheet1"].iter_rows(values_only=True))
            finally:
                wb.close()
            self.assertEqual(rows, [("id", "name"), (1, "alice")])
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_stream_workbook_to_disk_multisheet_empty_df_preserves_header(self):
        handler = SparkExcelFileHandler()
        df = MagicMock()
        df.columns = ["id", "name", "_metadata_excel_sheet_name"]
        clean_df = MagicMock()
        clean_df.columns = ["id", "name"]
        clean_df.toLocalIterator.return_value = iter([])
        df.drop.return_value = clean_df

        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            with patch.object(DataFrameConverter, "_preprocess_spark_df", side_effect=lambda x: (x, {})):
                handler._stream_workbook_to_disk(
                    df,
                    tmp_path,
                    FileOptions(header=True),
                    "_metadata_",
                    sheet_counts={},
                    sheet_values={},
                )
            wb = openpyxl.load_workbook(tmp_path, read_only=True)
            try:
                rows = list(wb[wb.sheetnames[0]].iter_rows(values_only=True))
            finally:
                wb.close()
            self.assertEqual(rows, [("id", "name")])
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_stream_workbook_to_disk_append_respects_excel_skip_rows(self):
        handler = SparkExcelFileHandler()
        old_wb = _FakeWorkbook({
            "Sheet1": [
                ("Report Title", None),
                ("Generated 2026", None),
                ("id", "name"),
                (1, "alice"),
            ]
        })
        opts = FileOptions(header=True, excel_skip_rows=2)

        with self.subTest(mode="single_sheet"):
            df = MagicMock()
            df.columns = ["id", "name"]
            df.drop.return_value = df
            df.toLocalIterator.return_value = iter([(2, "bob")])

            with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                with patch.object(DataFrameConverter, "_preprocess_spark_df", return_value=(df, {})):
                    handler._stream_workbook_to_disk(
                        df,
                        tmp_path,
                        opts,
                        "_metadata_",
                        old_wb=old_wb,
                        total_row_count=1,
                    )
                wb = openpyxl.load_workbook(tmp_path, read_only=True)
                try:
                    rows = list(wb["Sheet1"].iter_rows(values_only=True))
                finally:
                    wb.close()
                self.assertEqual(rows[-2:], [(1, "alice"), (2, "bob")])
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        with self.subTest(mode="multi_sheet"):
            df = MagicMock()
            df.columns = ["id", "name", "_metadata_excel_sheet_name"]
            df.__getitem__.return_value = MagicMock()
            filtered_df = MagicMock()
            filtered_df.columns = ["id", "name"]
            filtered_df.drop.return_value = filtered_df
            filtered_df.toLocalIterator.return_value = iter([(2, "bob")])
            df.drop.return_value = filtered_df
            df.filter.return_value = filtered_df

            with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                with patch.object(DataFrameConverter, "_preprocess_spark_df", side_effect=lambda x: (x, {})):
                    handler._stream_workbook_to_disk(
                        df,
                        tmp_path,
                        opts,
                        "_metadata_",
                        old_wb=old_wb,
                        sheet_counts={"Sheet1": 1},
                        sheet_values={"Sheet1": "Sheet1"},
                    )
                wb = openpyxl.load_workbook(tmp_path, read_only=True)
                try:
                    rows = list(wb["Sheet1"].iter_rows(values_only=True))
                finally:
                    wb.close()
                self.assertEqual(rows[-2:], [(1, "alice"), (2, "bob")])
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

    def test_stream_workbook_to_disk_append_tolerates_trailing_none_cells_and_blank_formatted_sheet(self):
        handler = SparkExcelFileHandler()

        with self.subTest(case="trailing_none_cells"):
            with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as src_tmp:
                src_path = src_tmp.name
            with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as out_tmp:
                out_path = out_tmp.name
            try:
                src_wb = openpyxl.Workbook()
                src_ws = src_wb.active
                src_ws.title = "Sheet1"
                src_ws.append(["id", "name"])
                src_ws.append([1, "alice"])
                src_ws.cell(row=1, column=4).number_format = "@"
                src_wb.save(src_path)
                src_wb.close()

                old_wb = openpyxl.load_workbook(src_path, read_only=True)
                try:
                    df = MagicMock()
                    df.columns = ["id", "name"]
                    df.drop.return_value = df
                    df.toLocalIterator.return_value = iter([(2, "bob")])
                    with patch.object(DataFrameConverter, "_preprocess_spark_df", return_value=(df, {})):
                        handler._stream_workbook_to_disk(
                            df,
                            out_path,
                            FileOptions(header=True),
                            "_metadata_",
                            old_wb=old_wb,
                            total_row_count=1,
                        )
                finally:
                    old_wb.close()

                res_wb = openpyxl.load_workbook(out_path, read_only=True)
                try:
                    rows = list(res_wb["Sheet1"].iter_rows(values_only=True))
                finally:
                    res_wb.close()
                self.assertEqual(rows[-1][:2], (2, "bob"))
            finally:
                for p in (src_path, out_path):
                    if os.path.exists(p):
                        os.remove(p)

        with self.subTest(case="blank_formatted_sheet"):
            old_wb = _FakeWorkbook({"Sheet1": [(None, None)]})
            df = MagicMock()
            df.columns = ["id", "name"]
            df.drop.return_value = df
            df.toLocalIterator.return_value = iter([(1, "alice")])

            with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as out_tmp:
                out_path = out_tmp.name
            try:
                with patch.object(DataFrameConverter, "_preprocess_spark_df", return_value=(df, {})):
                    handler._stream_workbook_to_disk(
                        df,
                        out_path,
                        FileOptions(header=True),
                        "_metadata_",
                        old_wb=old_wb,
                        total_row_count=1,
                    )
                res_wb = openpyxl.load_workbook(out_path, read_only=True)
                try:
                    rows = list(res_wb["Sheet1"].iter_rows(values_only=True))
                finally:
                    res_wb.close()
                self.assertIn((1, "alice"), rows)
            finally:
                if os.path.exists(out_path):
                    os.remove(out_path)

    def test_sanitize_row_handles_dict_with_non_primitive_keys_and_append_handles_existing_dataset_directory(self):
        with self.subTest(case="dict_with_date_keys"):
            sanitized = SparkExcelFileHandler._sanitize_row([{datetime.date(2026, 1, 1): "a"}])
            self.assertEqual(len(sanitized), 1)
            self.assertIn("2026-01-01", sanitized[0])

        with self.subTest(case="append_to_existing_directory"):
            handler = SparkExcelFileHandler()
            spark = MagicMock()
            df = MagicMock()
            df.columns = ["id"]
            df.drop.return_value = df
            df.count.return_value = SparkExcelFileHandler.STREAMING_THRESHOLD_ROWS + 1
            df.toLocalIterator.return_value = iter([(1,)])

            fs = MagicMock()
            fs.info.return_value = {"name": "bucket/report.xlsx", "type": "directory", "size": 0}
            fs_conn = MagicMock()
            fs_conn.get_fs.return_value = fs

            raised_dir_error = False
            with patch.object(DataFrameConverter, "_preprocess_spark_df", return_value=(df, {})):
                try:
                    handler._append_hadoop_fs(
                        spark, df, "s3a://bucket/report.xlsx", FileOptions(header=True), "_metadata_", fs_conn=fs_conn
                    )
                except (IsADirectoryError, ValueError):
                    raised_dir_error = True

            self.assertTrue(
                raised_dir_error or not any(
                    (call.args[1] if len(call.args) > 1 else call.kwargs.get("rpath")) == "bucket/report.xlsx"
                    for call in fs.put_file.call_args_list
                ),
                msg="put_file directly overwrote an existing directory path 'bucket/report.xlsx'",
            )

    def test_stream_workbook_to_disk_handles_case_insensitive_and_empty_sheet_name_collisions(self):
        handler = SparkExcelFileHandler()

        with self.subTest(case="case_insensitive_duplicate_in_incoming_df"):
            df = _SparkSQLFakeDF(
                ["id", "_metadata_excel_sheet_name"],
                [(1, "Sales"), (2, "sales")],
            )
            with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                with patch.object(DataFrameConverter, "_preprocess_spark_df", side_effect=lambda x: (x, {})):
                    handler._stream_workbook_to_disk(df, tmp_path, FileOptions(header=True), "_metadata_")
                wb = openpyxl.load_workbook(tmp_path, read_only=True)
                try:
                    self.assertEqual(len(wb.sheetnames), 1)
                    self.assertEqual(wb.sheetnames[0].lower(), "sales")
                    rows = list(wb[wb.sheetnames[0]].iter_rows(values_only=True))
                finally:
                    wb.close()
                self.assertIn((1,), rows)
                self.assertIn((2,), rows)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        with self.subTest(case="case_insensitive_append_to_existing_sheet"):
            old_wb = _FakeWorkbook({"Sales": [("id",), (1,)]})
            df = _SparkSQLFakeDF(["id", "_metadata_excel_sheet_name"], [(2, "sales")])
            with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                with patch.object(DataFrameConverter, "_preprocess_spark_df", side_effect=lambda x: (x, {})):
                    handler._stream_workbook_to_disk(
                        df, tmp_path, FileOptions(header=True), "_metadata_", old_wb=old_wb
                    )
                wb = openpyxl.load_workbook(tmp_path, read_only=True)
                try:
                    self.assertIn("Sales", wb.sheetnames)
                    rows = list(wb["Sales"].iter_rows(values_only=True))
                finally:
                    wb.close()
                self.assertEqual(rows, [("id",), (1,), (2,)])
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        with self.subTest(case="empty_string_and_null_sheet_names"):
            df = _SparkSQLFakeDF(["id", "_metadata_excel_sheet_name"], [(1, ""), (2, None)])
            with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                with patch.object(DataFrameConverter, "_preprocess_spark_df", side_effect=lambda x: (x, {})):
                    handler._stream_workbook_to_disk(df, tmp_path, FileOptions(header=True), "_metadata_")
                wb = openpyxl.load_workbook(tmp_path, read_only=True)
                try:
                    all_data_rows = []
                    for name in wb.sheetnames:
                        rows = list(wb[name].iter_rows(values_only=True))
                        all_data_rows.extend(r for r in rows if r != ("id",))
                finally:
                    wb.close()
                self.assertIn((1,), all_data_rows)
                self.assertIn((2,), all_data_rows)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

    def test_filter_sheet_df_matches_nan_sheet_name_rows_under_spark_sql_semantics(self):
        df = _SparkSQLFakeDF(
            ["id", "_metadata_excel_sheet_name"],
            [(1, float("nan")), (2, None), (3, "Sales")],
        )

        def _fake_isnan(col_expr):
            return _SparkSQLFakeExpr(
                lambda row, ci: isinstance(row[ci[col_expr.col_name]], float)
                and math.isnan(row[ci[col_expr.col_name]])
            )

        try:
            import pyspark.sql.functions as spark_F
        except ImportError:
            spark_F = None

        ctx = patch.object(spark_F, "isnan", side_effect=_fake_isnan) if spark_F is not None and hasattr(spark_F, "isnan") else None

        def _run_checks():
            with self.subTest(case="nan_only"):
                filtered = SparkExcelFileHandler._filter_sheet_df(
                    df, "_metadata_excel_sheet_name", [float("nan")]
                )
                ids = [r[0] for r in filtered.rows]
                self.assertIn(1, ids)
                self.assertNotIn(3, ids)

            with self.subTest(case="null_and_nan"):
                filtered = SparkExcelFileHandler._filter_sheet_df(
                    df, "_metadata_excel_sheet_name", [None, float("nan")]
                )
                self.assertEqual({r[0] for r in filtered.rows}, {1, 2})

        if ctx is not None:
            with ctx:
                _run_checks()
        else:
            _run_checks()

    def test_write_hadoop_fs_streaming_overwrites_existing_dataset_directory_cleanly(self):
        handler = SparkExcelFileHandler()

        def _make_streaming_df():
            df = MagicMock()
            df.columns = ["id"]
            df.drop.return_value = df
            df.count.return_value = SparkExcelFileHandler.STREAMING_THRESHOLD_ROWS + 1
            df.toLocalIterator.return_value = iter([(1,)])
            return df

        with self.subTest(case="memory_fs_removes_stale_directory_children"):
            bucket = f"excel_overwrite_dir_{uuid.uuid4().hex}"
            target = f"{bucket}/report.xlsx"
            stale = f"{target}/part-00000.xlsx"
            fs = MemoryFileSystem()
            fs.pipe(stale, b"stale-bytes")
            fs_conn = MagicMock()
            fs_conn.get_fs.return_value = fs
            df = _make_streaming_df()
            try:
                with patch.object(DataFrameConverter, "_preprocess_spark_df", return_value=(df, {})):
                    handler._write_hadoop_fs(
                        MagicMock(), df, f"s3a://{target}", FileOptions(header=True), "_metadata_", fs_conn=fs_conn
                    )
                self.assertEqual(fs.info(target).get("type"), "file")
                self.assertFalse(fs.exists(stale))
            finally:
                for key in list(MemoryFileSystem.store.keys()):
                    if key.lstrip("/").startswith(f"{bucket}/") or key.lstrip("/") == bucket:
                        MemoryFileSystem.store.pop(key, None)
                for pdir in list(MemoryFileSystem.pseudo_dirs):
                    if pdir.lstrip("/").startswith(f"{bucket}/") or pdir.lstrip("/") == bucket:
                        MemoryFileSystem.pseudo_dirs.remove(pdir)

        with self.subTest(case="local_fs_overwrites_existing_directory"):
            tmp_dir = tempfile.mkdtemp()
            target = os.path.join(tmp_dir, "report.xlsx")
            os.makedirs(target)
            with open(os.path.join(target, "part-00000.xlsx"), "wb") as f:
                f.write(b"stale-bytes")
            fs = LocalFileSystem()
            fs_conn = MagicMock()
            fs_conn.get_fs.return_value = fs
            df = _make_streaming_df()
            try:
                with patch.object(DataFrameConverter, "_preprocess_spark_df", return_value=(df, {})):
                    handler._write_hadoop_fs(
                        MagicMock(), df, target, FileOptions(header=True), "_metadata_", fs_conn=fs_conn
                    )
                self.assertTrue(os.path.isfile(target))
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_write_and_append_hadoop_fs_strip_trailing_slash_before_extension_check(self):
        handler = SparkExcelFileHandler()
        bucket = f"excel_trailing_slash_{uuid.uuid4().hex}"
        target = f"{bucket}/report.xlsx"
        fs = MemoryFileSystem()
        fs_conn = MagicMock()
        fs_conn.get_fs.return_value = fs

        def _make_streaming_df():
            df = MagicMock()
            df.columns = ["id"]
            df.drop.return_value = df
            df.count.return_value = SparkExcelFileHandler.STREAMING_THRESHOLD_ROWS + 1
            df.toLocalIterator.return_value = iter([(1,)])
            return df

        try:
            with self.subTest(case="write_hadoop_fs"):
                df = _make_streaming_df()
                with patch.object(handler, "_write_via_pandas") as mock_pandas_write, \
                        patch.object(DataFrameConverter, "_preprocess_spark_df", return_value=(df, {})):
                    handler._write_hadoop_fs(
                        MagicMock(), df, f"s3a://{target}/", FileOptions(header=True), "_metadata_", fs_conn=fs_conn
                    )
                mock_pandas_write.assert_not_called()
                self.assertTrue(fs.isfile(target))

            with self.subTest(case="append_hadoop_fs"):
                df = _make_streaming_df()
                with patch.object(handler, "_append_via_pandas") as mock_pandas_append, \
                        patch.object(DataFrameConverter, "_preprocess_spark_df", return_value=(df, {})):
                    handler._append_hadoop_fs(
                        MagicMock(), df, f"s3a://{target}/", FileOptions(header=True), "_metadata_", fs_conn=fs_conn
                    )
                mock_pandas_append.assert_not_called()
                self.assertTrue(fs.isfile(target))
        finally:
            for key in list(MemoryFileSystem.store.keys()):
                if key.lstrip("/").startswith(f"{bucket}/") or key.lstrip("/") == bucket:
                    MemoryFileSystem.store.pop(key, None)
            for pdir in list(MemoryFileSystem.pseudo_dirs):
                if pdir.lstrip("/").startswith(f"{bucket}/") or pdir.lstrip("/") == bucket:
                    MemoryFileSystem.pseudo_dirs.remove(pdir)

    def test_append_hadoop_fs_does_not_wipe_existing_file_on_transient_info_oserror(self):
        handler = SparkExcelFileHandler()
        df = MagicMock()
        df.columns = ["id"]
        df.drop.return_value = df
        df.count.return_value = SparkExcelFileHandler.STREAMING_THRESHOLD_ROWS + 1
        df.toLocalIterator.return_value = iter([(2,)])

        fs = MagicMock()
        fs.info.side_effect = OSError("S3 503 Service Unavailable")
        fs_conn = MagicMock()
        fs_conn.get_fs.return_value = fs

        with patch.object(DataFrameConverter, "_preprocess_spark_df", return_value=(df, {})):
            with self.assertRaises(OSError):
                handler._append_hadoop_fs(
                    MagicMock(), df, "s3a://bucket/report.xlsx", FileOptions(), "_metadata_", fs_conn=fs_conn
                )

        fs.put_file.assert_not_called()

    def test_stream_workbook_to_disk_respects_excel_skip_rows_for_new_and_empty_sheets(self):
        handler = SparkExcelFileHandler()

        with self.subTest(case="brand_new_sheet_during_append_respects_skip_rows"):
            old_wb = _FakeWorkbook({
                "Existing": [("P1", None), ("P2", None), ("id", "name"), (1, "alice")]
            })
            df = _SparkSQLFakeDF(
                ["id", "name", "_metadata_excel_sheet_name"],
                [(2, "bob", "NewSheet")],
            )
            with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                with patch.object(DataFrameConverter, "_preprocess_spark_df", side_effect=lambda x: (x, {})):
                    handler._stream_workbook_to_disk(
                        df,
                        tmp_path,
                        FileOptions(header=True, excel_skip_rows=2),
                        "_metadata_",
                        old_wb=old_wb,
                    )
                wb = openpyxl.load_workbook(tmp_path, read_only=True)
                try:
                    rows = list(wb["NewSheet"].iter_rows(values_only=True))
                finally:
                    wb.close()
                self.assertGreaterEqual(len(rows), 4, msg=f"Missing skip_rows preamble on new sheet: {rows}")
                self.assertEqual(rows[2][:2], ("id", "name"))
                self.assertEqual(rows[3][:2], (2, "bob"))
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        with self.subTest(case="empty_existing_sheet_emits_leading_xml_rows_for_skip_rows"):
            old_wb = _FakeWorkbook({"Sheet1": []})
            df = _SparkSQLFakeDF(["id", "name"], [(1, "alice")])
            with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                with patch.object(DataFrameConverter, "_preprocess_spark_df", side_effect=lambda x: (x, {})):
                    handler._stream_workbook_to_disk(
                        df,
                        tmp_path,
                        FileOptions(header=True, excel_skip_rows=2),
                        "_metadata_",
                        old_wb=old_wb,
                        total_row_count=1,
                    )
                wb = openpyxl.load_workbook(tmp_path, read_only=True)
                try:
                    min_row = wb["Sheet1"].min_row
                finally:
                    wb.close()
                with zipfile.ZipFile(tmp_path, "r") as zf:
                    sheet_xml = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
                self.assertEqual(min_row, 1)
                self.assertIn('r="1"', sheet_xml)
                self.assertIn('r="2"', sheet_xml)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

    def test_append_hadoop_fs_preserves_vba_project_for_xlsm_above_streaming_threshold(self):
        import pandas as pd

        handler = SparkExcelFileHandler()
        bucket = f"excel_xlsm_vba_{uuid.uuid4().hex}"
        target = f"{bucket}/macro.xlsm"
        fs = MemoryFileSystem()

        base_wb = openpyxl.Workbook()
        base_ws = base_wb.active
        base_ws.title = "Sheet1"
        base_ws.append(["a", "b"])
        base_ws.append([1, 2])
        base_buf = io.BytesIO()
        base_wb.save(base_buf)
        base_wb.close()

        xlsm_buf = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(base_buf.getvalue()), "r") as zin, zipfile.ZipFile(xlsm_buf, "w") as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "[Content_Types].xml":
                    data = data.replace(
                        b"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml",
                        b"application/vnd.ms-excel.sheet.macroEnabled.main+xml",
                    )
                zout.writestr(item, data)
            zout.writestr("xl/vbaProject.bin", b"FAKEVBA")
        fs.pipe(target, xlsm_buf.getvalue())

        fs_conn = MagicMock()
        fs_conn.get_fs.return_value = fs
        fs_conn.cursor.return_value = FileSystemCursor(fs)

        df = MagicMock()
        df.columns = ["a", "b"]
        df.drop.return_value = df
        df.count.return_value = SparkExcelFileHandler.STREAMING_THRESHOLD_ROWS + 1
        df.toLocalIterator.return_value = iter([(3, 4)])

        try:
            with patch.object(DataFrameConverter, "_preprocess_spark_df", return_value=(df, {})), \
                    patch.object(DataFrameConverter, "to_pandas", return_value=pd.DataFrame({"a": [3], "b": [4]})):
                handler._append_hadoop_fs(
                    MagicMock(), df, f"s3a://{target}", FileOptions(header=True), "_metadata_", fs_conn=fs_conn
                )

            with zipfile.ZipFile(io.BytesIO(fs.cat(target)), "r") as zchk:
                self.assertIn("xl/vbaProject.bin", zchk.namelist())
        finally:
            for key in list(MemoryFileSystem.store.keys()):
                if key.lstrip("/").startswith(f"{bucket}/") or key.lstrip("/") == bucket:
                    MemoryFileSystem.store.pop(key, None)
            for pdir in list(MemoryFileSystem.pseudo_dirs):
                if pdir.lstrip("/").startswith(f"{bucket}/") or pdir.lstrip("/") == bucket:
                    MemoryFileSystem.pseudo_dirs.remove(pdir)

    def test_validate_append_schema_maps_blank_header_cells_to_unnamed_columns(self):
        SparkExcelFileHandler._validate_append_schema(
            ("id", None, "name"),
            ["id", "Unnamed: 1", "name"],
            write_header=True,
            sheet_name="Sheet1",
            effective_col_count=3,
        )

    def test_write_and_append_hadoop_fs_create_missing_parent_directories_on_hierarchical_fs(self):
        handler = SparkExcelFileHandler()
        tmp_dir = tempfile.mkdtemp()
        fs = LocalFileSystem(auto_mkdir=False)
        fs_conn = MagicMock()
        fs_conn.get_fs.return_value = fs

        def _make_streaming_df():
            df = MagicMock()
            df.columns = ["id"]
            df.drop.return_value = df
            df.count.return_value = SparkExcelFileHandler.STREAMING_THRESHOLD_ROWS + 1
            df.toLocalIterator.return_value = iter([(1,)])
            return df

        try:
            with self.subTest(op="write_hadoop_fs"):
                target = os.path.join(tmp_dir, "nested_write", "sub", "report.xlsx")
                df = _make_streaming_df()
                with patch.object(DataFrameConverter, "_preprocess_spark_df", return_value=(df, {})):
                    handler._write_hadoop_fs(
                        MagicMock(), df, target, FileOptions(header=True), "_metadata_", fs_conn=fs_conn
                    )
                self.assertTrue(os.path.isfile(target))

            with self.subTest(op="append_hadoop_fs"):
                target = os.path.join(tmp_dir, "nested_append", "sub", "report.xlsx")
                df = _make_streaming_df()
                with patch.object(DataFrameConverter, "_preprocess_spark_df", return_value=(df, {})):
                    handler._append_hadoop_fs(
                        MagicMock(), df, target, FileOptions(header=True), "_metadata_", fs_conn=fs_conn
                    )
                self.assertTrue(os.path.isfile(target))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_append_hadoop_fs_streams_new_part_file_for_extensionless_xlsx_dataset_directory(self):
        handler = SparkExcelFileHandler()
        bucket = f"excel_extless_dir_{uuid.uuid4().hex}"
        dataset_dir = f"{bucket}/excel_dataset"
        existing_part = f"{dataset_dir}/part-00000.xlsx"
        fs = MemoryFileSystem()

        base_wb = openpyxl.Workbook()
        base_ws = base_wb.active
        base_ws.append(["id"])
        base_ws.append([1])
        buf = io.BytesIO()
        base_wb.save(buf)
        base_wb.close()
        fs.pipe(existing_part, buf.getvalue())

        fs_conn = MagicMock()
        fs_conn.get_fs.return_value = fs
        fs_conn.cursor.return_value = FileSystemCursor(fs)

        df = MagicMock()
        df.columns = ["id"]
        df.drop.return_value = df
        df.count.return_value = SparkExcelFileHandler.STREAMING_THRESHOLD_ROWS + 1
        df.toLocalIterator.return_value = iter([(2,)])

        try:
            with patch.object(handler, "_append_via_pandas") as mock_pandas_append, \
                    patch.object(DataFrameConverter, "_preprocess_spark_df", return_value=(df, {})):
                handler._append_hadoop_fs(
                    MagicMock(), df, f"s3a://{dataset_dir}", FileOptions(header=True), "_metadata_", fs_conn=fs_conn
                )

            mock_pandas_append.assert_not_called()
            xlsx_files = [
                k.lstrip("/")
                for k in list(MemoryFileSystem.store.keys())
                if k.lstrip("/").startswith(f"{dataset_dir}/") and k.lower().endswith(".xlsx")
            ]
            self.assertEqual(len(xlsx_files), 2, msg=f"Expected a new .xlsx part file in {dataset_dir}: {xlsx_files}")
        finally:
            for key in list(MemoryFileSystem.store.keys()):
                if key.lstrip("/").startswith(f"{bucket}/") or key.lstrip("/") == bucket:
                    MemoryFileSystem.store.pop(key, None)
            for pdir in list(MemoryFileSystem.pseudo_dirs):
                if pdir.lstrip("/").startswith(f"{bucket}/") or pdir.lstrip("/") == bucket:
                    MemoryFileSystem.pseudo_dirs.remove(pdir)

    def test_write_and_append_hadoop_fs_preserve_excel_sheet_names_below_streaming_threshold(self):
        import pandas as pd

        handler = SparkExcelFileHandler()
        bucket = f"excel_multisheet_below_thresh_{uuid.uuid4().hex}"
        fs = MemoryFileSystem()
        fs_conn = MagicMock()
        fs_conn.get_fs.return_value = fs
        fs_conn.cursor.return_value = FileSystemCursor(fs)

        def _cleanup():
            for key in list(MemoryFileSystem.store.keys()):
                if key.lstrip("/").startswith(f"{bucket}/") or key.lstrip("/") == bucket:
                    MemoryFileSystem.store.pop(key, None)
            for pdir in list(MemoryFileSystem.pseudo_dirs):
                if pdir.lstrip("/").startswith(f"{bucket}/") or pdir.lstrip("/") == bucket:
                    MemoryFileSystem.pseudo_dirs.remove(pdir)

        try:
            with self.subTest(case="write_below_threshold"):
                target = f"{bucket}/write_multi.xlsx"
                df = _SparkSQLFakeDF(
                    ["id", "_metadata_excel_sheet_name", "_metadata_file_path"],
                    [(1, "Sales", "/src.xlsx"), (2, "Ops", "/src.xlsx")],
                )
                with patch.object(
                    DataFrameConverter,
                    "to_pandas",
                    side_effect=lambda sdf: pd.DataFrame(sdf.rows, columns=sdf.columns),
                ), patch.object(
                    DataFrameConverter,
                    "_preprocess_spark_df",
                    side_effect=lambda x: (x, {}),
                ):
                    handler.write(
                        MagicMock(),
                        df,
                        f"s3a://{target}",
                        FileOptions(header=True),
                        "_metadata_",
                        "s3",
                        fs_conn=fs_conn,
                    )

                wb = openpyxl.load_workbook(io.BytesIO(fs.cat(target)), read_only=True)
                try:
                    self.assertEqual(set(wb.sheetnames), {"Sales", "Ops"})
                    self.assertEqual(list(wb["Sales"].iter_rows(values_only=True)), [("id",), (1,)])
                    self.assertEqual(list(wb["Ops"].iter_rows(values_only=True)), [("id",), (2,)])
                finally:
                    wb.close()

            with self.subTest(case="append_below_threshold"):
                target = f"{bucket}/append_multi.xlsx"
                base_wb = openpyxl.Workbook()
                sales_ws = base_wb.active
                sales_ws.title = "Sales"
                sales_ws.append(["id"])
                sales_ws.append([1])
                ops_ws = base_wb.create_sheet(title="Ops")
                ops_ws.append(["id"])
                ops_ws.append([10])
                buf = io.BytesIO()
                base_wb.save(buf)
                base_wb.close()
                fs.pipe(target, buf.getvalue())

                df = _SparkSQLFakeDF(
                    ["id", "_metadata_excel_sheet_name", "_metadata_file_path"],
                    [(2, "Sales", "/src.xlsx"), (20, "Ops", "/src.xlsx")],
                )
                with patch.object(
                    DataFrameConverter,
                    "to_pandas",
                    side_effect=lambda sdf: pd.DataFrame(sdf.rows, columns=sdf.columns),
                ), patch.object(
                    DataFrameConverter,
                    "_preprocess_spark_df",
                    side_effect=lambda x: (x, {}),
                ):
                    handler.append(
                        MagicMock(),
                        df,
                        f"s3a://{target}",
                        FileOptions(header=True),
                        "_metadata_",
                        "s3",
                        fs_conn=fs_conn,
                    )

                wb = openpyxl.load_workbook(io.BytesIO(fs.cat(target)), read_only=True)
                try:
                    self.assertEqual(set(wb.sheetnames), {"Sales", "Ops"})
                    self.assertEqual(list(wb["Sales"].iter_rows(values_only=True)), [("id",), (1,), (2,)])
                    self.assertEqual(list(wb["Ops"].iter_rows(values_only=True)), [("id",), (10,), (20,)])
                finally:
                    wb.close()
        finally:
            _cleanup()

    def test_stream_workbook_to_disk_append_preserves_leading_blank_xml_rows_for_skip_rows(self):
        handler = SparkExcelFileHandler()
        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as src_tmp:
            src_path = src_tmp.name
        try:
            src_wb = openpyxl.Workbook()
            src_ws = src_wb.active
            src_ws.title = "Sheet1"
            src_ws.cell(row=1, column=1, value="")
            src_ws.cell(row=2, column=1, value="")
            src_ws.cell(row=3, column=1, value="id")
            src_ws.cell(row=3, column=2, value="name")
            src_ws.cell(row=4, column=1, value=1)
            src_ws.cell(row=4, column=2, value="alice")
            src_wb.save(src_path)
            src_wb.close()

            for mode in ("single_sheet", "multi_sheet"):
                with self.subTest(mode=mode):
                    with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as out_tmp:
                        out_path = out_tmp.name
                    old_wb = openpyxl.load_workbook(src_path, read_only=True)
                    try:
                        if mode == "single_sheet":
                            df = _SparkSQLFakeDF(["id", "name"], [(2, "bob")])
                        else:
                            df = _SparkSQLFakeDF(
                                ["id", "name", "_metadata_excel_sheet_name"],
                                [(2, "bob", "Sheet1")],
                            )
                        with patch.object(
                            DataFrameConverter,
                            "_preprocess_spark_df",
                            side_effect=lambda x: (x, {}),
                        ):
                            handler._stream_workbook_to_disk(
                                df,
                                out_path,
                                FileOptions(header=True, excel_skip_rows=2),
                                "_metadata_",
                                old_wb=old_wb,
                            )
                    finally:
                        old_wb.close()

                    try:
                        res_wb = openpyxl.load_workbook(out_path, read_only=True)
                        try:
                            ws = res_wb["Sheet1"]
                            min_row = ws.min_row
                            rows = list(ws.iter_rows(values_only=True))
                        finally:
                            res_wb.close()

                        with zipfile.ZipFile(out_path, "r") as zf:
                            sheet_xml = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")

                        self.assertEqual(min_row, 1, msg=f"Leading blank XML rows dropped (min_row={min_row})")
                        self.assertIn('r="1"', sheet_xml)
                        self.assertIn('r="2"', sheet_xml)
                        self.assertEqual(rows[2][:2], ("id", "name"))
                        self.assertEqual(rows[3][:2], (1, "alice"))
                        self.assertEqual(rows[4][:2], (2, "bob"))
                    finally:
                        if os.path.exists(out_path):
                            os.remove(out_path)
        finally:
            if os.path.exists(src_path):
                os.remove(src_path)

    def test_stream_workbook_to_disk_append_handles_existing_array_formula_cells(self):
        from openpyxl.worksheet.formula import ArrayFormula

        handler = SparkExcelFileHandler()
        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as src_tmp:
            src_path = src_tmp.name
        try:
            src_wb = openpyxl.Workbook()
            src_ws = src_wb.active
            src_ws.title = "Sheet1"
            src_ws["A1"] = "val"
            src_ws["B1"] = "calc"
            src_ws["A2"] = 10
            src_ws["B2"] = ArrayFormula("B2", "=A2*2")
            src_wb.save(src_path)
            src_wb.close()

            for mode in ("single_sheet", "multi_sheet"):
                with self.subTest(mode=mode):
                    with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as out_tmp:
                        out_path = out_tmp.name
                    old_wb = openpyxl.load_workbook(src_path, read_only=True)
                    try:
                        if mode == "single_sheet":
                            df = _SparkSQLFakeDF(["val", "calc"], [(20, 40)])
                        else:
                            df = _SparkSQLFakeDF(
                                ["val", "calc", "_metadata_excel_sheet_name"],
                                [(20, 40, "Sheet1")],
                            )
                        with patch.object(
                            DataFrameConverter,
                            "_preprocess_spark_df",
                            side_effect=lambda x: (x, {}),
                        ):
                            handler._stream_workbook_to_disk(
                                df,
                                out_path,
                                FileOptions(header=True),
                                "_metadata_",
                                old_wb=old_wb,
                            )

                        res_wb = openpyxl.load_workbook(out_path, read_only=True)
                        try:
                            rows = list(res_wb["Sheet1"].iter_rows(values_only=True))
                        finally:
                            res_wb.close()

                        self.assertEqual(rows[0][:2], ("val", "calc"))
                        self.assertEqual(rows[1][0], 10)
                        self.assertEqual(rows[2][:2], (20, 40))
                    finally:
                        old_wb.close()
                        if os.path.exists(out_path):
                            os.remove(out_path)
        finally:
            if os.path.exists(src_path):
                os.remove(src_path)

    def test_append_hadoop_fs_streams_new_part_file_for_dotted_xlsx_dataset_directory(self):
        handler = SparkExcelFileHandler()
        bucket = f"excel_dotted_dir_{uuid.uuid4().hex}"
        dataset_dir = f"{bucket}/sales.v1"
        existing_part = f"{dataset_dir}/part-00000.xlsx"
        fs = MemoryFileSystem()

        base_wb = openpyxl.Workbook()
        base_ws = base_wb.active
        base_ws.append(["id"])
        base_ws.append([1])
        buf = io.BytesIO()
        base_wb.save(buf)
        base_wb.close()
        fs.pipe(existing_part, buf.getvalue())

        fs_conn = MagicMock()
        fs_conn.get_fs.return_value = fs
        fs_conn.cursor.return_value = FileSystemCursor(fs)

        df = MagicMock()
        df.columns = ["id"]
        df.drop.return_value = df
        df.count.return_value = SparkExcelFileHandler.STREAMING_THRESHOLD_ROWS + 1
        df.toLocalIterator.return_value = iter([(2,)])

        try:
            with patch.object(handler, "_append_via_pandas") as mock_pandas_append, \
                    patch.object(DataFrameConverter, "_preprocess_spark_df", return_value=(df, {})):
                handler._append_hadoop_fs(
                    MagicMock(), df, f"s3a://{dataset_dir}", FileOptions(header=True), "_metadata_", fs_conn=fs_conn
                )

            mock_pandas_append.assert_not_called()
            xlsx_files = [
                k.lstrip("/")
                for k in list(MemoryFileSystem.store.keys())
                if k.lstrip("/").startswith(f"{dataset_dir}/") and k.lower().endswith(".xlsx")
            ]
            self.assertEqual(len(xlsx_files), 2, msg=f"Expected a new .xlsx part file in {dataset_dir}: {xlsx_files}")
        finally:
            for key in list(MemoryFileSystem.store.keys()):
                if key.lstrip("/").startswith(f"{bucket}/") or key.lstrip("/") == bucket:
                    MemoryFileSystem.store.pop(key, None)
            for pdir in list(MemoryFileSystem.pseudo_dirs):
                if pdir.lstrip("/").startswith(f"{bucket}/") or pdir.lstrip("/") == bucket:
                    MemoryFileSystem.pseudo_dirs.remove(pdir)

    def test_stream_workbook_to_disk_append_reads_full_sheet_when_xlsx_has_stale_dimension_tag(self):
        handler = SparkExcelFileHandler()

        def _make_stale_xlsx(rows, old_dim):
            buf = io.BytesIO()
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "Sheet1"
            for r in rows:
                ws.append(list(r))
            wb.save(buf)
            wb.close()

            with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
                stale_path = tmp.name
            with zipfile.ZipFile(io.BytesIO(buf.getvalue()), "r") as zin, zipfile.ZipFile(stale_path, "w") as zout:
                for item in zin.infolist():
                    data = zin.read(item.filename)
                    if item.filename == "xl/worksheets/sheet1.xml":
                        data = data.replace(old_dim, b"A1:A1")
                    zout.writestr(item, data)
            return stale_path

        with self.subTest(case="single_column_preserves_existing_rows"):
            src_path = _make_stale_xlsx([("id",), (1,), (2,)], b"A1:A3")
            try:
                for mode in ("single_sheet", "multi_sheet"):
                    with self.subTest(mode=mode):
                        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as out_tmp:
                            out_path = out_tmp.name
                        old_wb = openpyxl.load_workbook(src_path, read_only=True)
                        try:
                            if mode == "single_sheet":
                                df = _SparkSQLFakeDF(["id"], [(3,)])
                            else:
                                df = _SparkSQLFakeDF(
                                    ["id", "_metadata_excel_sheet_name"],
                                    [(3, "Sheet1")],
                                )
                            with patch.object(
                                DataFrameConverter,
                                "_preprocess_spark_df",
                                side_effect=lambda x: (x, {}),
                            ):
                                handler._stream_workbook_to_disk(
                                    df,
                                    out_path,
                                    FileOptions(header=True),
                                    "_metadata_",
                                    old_wb=old_wb,
                                )

                            res_wb = openpyxl.load_workbook(out_path, read_only=True)
                            try:
                                rows = list(res_wb["Sheet1"].iter_rows(values_only=True))
                            finally:
                                res_wb.close()
                            self.assertEqual(rows, [("id",), (1,), (2,), (3,)])
                        finally:
                            old_wb.close()
                            if os.path.exists(out_path):
                                os.remove(out_path)
            finally:
                if os.path.exists(src_path):
                    os.remove(src_path)

        with self.subTest(case="multi_column_validates_and_preserves_all_columns"):
            src_path = _make_stale_xlsx([("id", "name"), (1, "alice")], b"A1:B2")
            try:
                for mode in ("single_sheet", "multi_sheet"):
                    with self.subTest(mode=mode):
                        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as out_tmp:
                            out_path = out_tmp.name
                        old_wb = openpyxl.load_workbook(src_path, read_only=True)
                        try:
                            if mode == "single_sheet":
                                df = _SparkSQLFakeDF(["id", "name"], [(2, "bob")])
                            else:
                                df = _SparkSQLFakeDF(
                                    ["id", "name", "_metadata_excel_sheet_name"],
                                    [(2, "bob", "Sheet1")],
                                )
                            with patch.object(
                                DataFrameConverter,
                                "_preprocess_spark_df",
                                side_effect=lambda x: (x, {}),
                            ):
                                handler._stream_workbook_to_disk(
                                    df,
                                    out_path,
                                    FileOptions(header=True),
                                    "_metadata_",
                                    old_wb=old_wb,
                                )

                            res_wb = openpyxl.load_workbook(out_path, read_only=True)
                            try:
                                rows = list(res_wb["Sheet1"].iter_rows(values_only=True))
                            finally:
                                res_wb.close()
                            self.assertEqual(rows, [("id", "name"), (1, "alice"), (2, "bob")])
                        finally:
                            old_wb.close()
                            if os.path.exists(out_path):
                                os.remove(out_path)
            finally:
                if os.path.exists(src_path):
                    os.remove(src_path)

    def test_stream_workbook_to_disk_preserves_long_urls_and_equals_prefixed_strings_verbatim(self):
        handler = SparkExcelFileHandler()

        with self.subTest(case="long_url_over_2079_chars_not_dropped_to_none"):
            long_url = "https://example.com/" + "a" * 2100
            df = _SparkSQLFakeDF(["url"], [(long_url,)])
            with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                with patch.object(
                    DataFrameConverter,
                    "_preprocess_spark_df",
                    side_effect=lambda x: (x, {}),
                ):
                    handler._stream_workbook_to_disk(
                        df, tmp_path, FileOptions(header=True), "_metadata_", total_row_count=1
                    )
                res_wb = openpyxl.load_workbook(tmp_path, read_only=True, data_only=True)
                try:
                    rows = list(res_wb["Sheet1"].iter_rows(values_only=True))
                finally:
                    res_wb.close()
                self.assertEqual(rows, [("url",), (long_url,)])
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        with self.subTest(case="equals_prefixed_plain_string_not_corrupted_to_formula_zero"):
            df = _SparkSQLFakeDF(["label"], [("===HEADER===",)])
            with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                with patch.object(
                    DataFrameConverter,
                    "_preprocess_spark_df",
                    side_effect=lambda x: (x, {}),
                ):
                    handler._stream_workbook_to_disk(
                        df, tmp_path, FileOptions(header=True), "_metadata_", total_row_count=1
                    )
                res_wb = openpyxl.load_workbook(tmp_path, read_only=True, data_only=True)
                try:
                    rows = list(res_wb["Sheet1"].iter_rows(values_only=True))
                finally:
                    res_wb.close()
                self.assertEqual(rows, [("label",), ("===HEADER===",)])
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

    def test_stream_workbook_to_disk_handles_memoryview_frozenset_and_uuid_without_xlsxwriter_crash(self):
        handler = SparkExcelFileHandler()
        cases = [
            ("memoryview", memoryview(b"hello"), lambda v: v == "hello"),
            ("frozenset", frozenset({1, 2}), lambda v: isinstance(v, str) and "1" in v and "2" in v),
            (
                "uuid",
                uuid.UUID("12345678-1234-5678-1234-567812345678"),
                lambda v: v == "12345678-1234-5678-1234-567812345678",
            ),
        ]
        for label, val, check_fn in cases:
            with self.subTest(value_type=label):
                df = MagicMock()
                df.columns = ["col"]
                df.drop.return_value = df
                df.toLocalIterator.return_value = iter([(val,)])

                with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
                    tmp_path = tmp.name
                try:
                    with patch.object(DataFrameConverter, "_preprocess_spark_df", return_value=(df, {})):
                        handler._stream_workbook_to_disk(
                            df, tmp_path, FileOptions(header=True), "_metadata_", total_row_count=1
                        )
                    res_wb = openpyxl.load_workbook(tmp_path, read_only=True)
                    try:
                        rows = list(res_wb["Sheet1"].iter_rows(values_only=True))
                    finally:
                        res_wb.close()
                    self.assertEqual(len(rows), 2)
                    self.assertTrue(check_fn(rows[1][0]), msg=f"Unexpected cell value for {label}: {rows[1][0]!r}")
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)


if __name__ == "__main__":
    unittest.main()
