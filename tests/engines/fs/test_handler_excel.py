import io
import json
import unittest
import zipfile

from fsspec.implementations.memory import MemoryFileSystem
import openpyxl
import pandas as pd
import pyarrow as pa

from engines.fs.cursor import FileSystemCursor
from engines.fs.handlers.excel import ExcelFileHandler
from engines.fs.request_parser import FileOptions


class TestExcelFileHandler(unittest.TestCase):
    def setUp(self) -> None:
        MemoryFileSystem.store.clear()
        MemoryFileSystem.pseudo_dirs[:] = [""]
        self.mfs = MemoryFileSystem()
        self.handler = ExcelFileHandler()

    def tearDown(self) -> None:
        MemoryFileSystem.store.clear()
        MemoryFileSystem.pseudo_dirs[:] = [""]

    def test_excel_xlsx_and_ods_roundtrip_and_header_false(self):
        for ext in (".xlsx", ".ods"):
            with self.subTest(ext=ext):
                path = f"/book{ext}"
                df1 = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
                df2 = pd.DataFrame({"a": [3], "b": ["z"]})
                self.handler.write(self.mfs, df1, path, FileOptions(), "_metadata_")
                self.handler.append(self.mfs, df2, path, FileOptions(), "_metadata_")
                res = pd.concat(list(self.handler.read(self.mfs, path, FileOptions(), "_metadata_")), ignore_index=True)
                self.assertEqual(res["a"].tolist(), [1, 2, 3])
                self.assertEqual(res["b"].tolist(), ["x", "y", "z"])

        with self.subTest("header_false"):
            opts = FileOptions(header=False)
            self.handler.write(self.mfs, pd.DataFrame([[1, "a"]]), "/no_hdr.xlsx", opts, "_metadata_")
            self.handler.append(self.mfs, pd.DataFrame([[2, "b"]]), "/no_hdr.xlsx", opts, "_metadata_")
            res = pd.concat(list(self.handler.read(self.mfs, "/no_hdr.xlsx", opts, "_metadata_")), ignore_index=True)
            self.assertEqual(res.iloc[:, 0].tolist(), [1, 2])

    def test_excel_write_and_append_handle_nan_and_categorical_sheet_names(self):
        df = pd.DataFrame({
            "a": [1, 2],
            "_metadata_excel_sheet_name": pd.Categorical(["Sales", None]),
        })
        self.handler.write(self.mfs, df, "/sheets.xlsx", FileOptions(), "_metadata_")
        self.handler.append(
            self.mfs,
            pd.DataFrame({"a": [3], "_metadata_excel_sheet_name": ["Sales"]}),
            "/sheets.xlsx",
            FileOptions(),
            "_metadata_",
        )
        sheets = list(self.handler.read(self.mfs, "/sheets.xlsx", FileOptions(), "_metadata_"))
        by_name = {s["_metadata_excel_sheet_name"].iloc[0]: s["a"].tolist() for s in sheets}
        self.assertEqual(by_name, {"Sales": [1, 3], "Sheet1": [2]})

    def test_excel_write_and_append_strip_timezones(self):
        import datetime

        ts = pa.array([datetime.datetime(2025, 1, 1, 12, 0, tzinfo=datetime.timezone.utc)], type=pa.timestamp("us", tz="UTC"))
        df = pd.DataFrame({"ts": pd.Series(ts, dtype=pd.ArrowDtype(ts.type))})
        for ext in (".xlsx", ".ods"):
            with self.subTest(ext=ext):
                path = f"/tz{ext}"
                self.handler.write(self.mfs, df, path, FileOptions(), "_metadata_")
                self.handler.append(self.mfs, df, path, FileOptions(), "_metadata_")
                res = pd.concat(list(self.handler.read(self.mfs, path, FileOptions(), "_metadata_")), ignore_index=True)
                self.assertEqual(len(res), 2)

    def test_excel_append_does_not_wipe_existing_file_on_transient_read_oserror(self):
        self.handler.write(self.mfs, pd.DataFrame({"a": [1]}), "/safe.xlsx", FileOptions(), "_metadata_")
        orig_open = self.mfs.open

        def failing_read(path, mode="rb", *args, **kwargs):
            if path == "/safe.xlsx" and "r" in mode:
                raise OSError("transient read failure")
            return orig_open(path, mode, *args, **kwargs)

        self.mfs.open = failing_read
        try:
            with self.assertRaises(OSError):
                self.handler.append(self.mfs, pd.DataFrame({"a": [2]}), "/safe.xlsx", FileOptions(), "_metadata_")
        finally:
            self.mfs.open = orig_open

        res = pd.concat(list(self.handler.read(self.mfs, "/safe.xlsx", FileOptions(), "_metadata_")), ignore_index=True)
        self.assertEqual(res["a"].tolist(), [1])

    def test_excel_append_to_empty_or_preamble_only_sheet_with_skip_rows(self):
        opts = FileOptions(excel_skip_rows=2)

        with self.subTest("xlsx_preamble_only"):
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "Sheet1"
            ws.cell(row=1, column=1, value="Title")
            buf = io.BytesIO()
            wb.save(buf)
            self.mfs.pipe("/pre.xlsx", buf.getvalue())
            self.handler.append(self.mfs, pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}), "/pre.xlsx", opts, "_metadata_")
            res = pd.concat(list(self.handler.read(self.mfs, "/pre.xlsx", opts, "_metadata_")), ignore_index=True)
            self.assertEqual(res["a"].tolist(), [1, 2])
            self.assertEqual(res["b"].tolist(), ["x", "y"])

        with self.subTest("ods_short_preamble"):
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="odf") as w:
                pd.DataFrame([["Title"]]).to_excel(w, sheet_name="Sheet1", index=False, header=False)
            self.mfs.pipe("/pre.ods", buf.getvalue())
            self.handler.append(self.mfs, pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}), "/pre.ods", opts, "_metadata_")
            res = pd.concat(list(self.handler.read(self.mfs, "/pre.ods", opts, "_metadata_")), ignore_index=True)
            self.assertEqual(res["a"].tolist(), [1, 2])
            self.assertEqual(res["b"].tolist(), ["x", "y"])

    def test_excel_ods_append_preserves_skip_rows_and_untouched_sheets(self):
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="odf") as w:
            pd.DataFrame([["P1", None], ["a", "b"], [1, 2]]).to_excel(w, sheet_name="Data", index=False, header=False)
            pd.DataFrame([[None, "NoteBody"], ["k", "v"]]).to_excel(w, sheet_name="Notes", index=False, header=False)
        self.mfs.pipe("/ods_keep.ods", buf.getvalue())

        opts = FileOptions(excel_skip_rows=1)
        self.handler.append(
            self.mfs,
            pd.DataFrame({"a": [3], "b": [4], "_metadata_excel_sheet_name": ["Data"]}),
            "/ods_keep.ods",
            opts,
            "_metadata_",
        )
        res = pd.read_excel(io.BytesIO(self.mfs.cat("/ods_keep.ods")), sheet_name="Data", engine="odf", skiprows=1)
        self.assertEqual(res["a"].tolist(), [1, 3])
        self.assertEqual(res["b"].tolist(), [2, 4])

        raw_notes = pd.read_excel(io.BytesIO(self.mfs.cat("/ods_keep.ods")), sheet_name="Notes", engine="odf", header=None)
        self.assertTrue(pd.isna(raw_notes.iat[0, 0]))
        self.assertEqual(raw_notes.iat[0, 1], "NoteBody")

    def test_excel_write_and_ods_append_handle_duplicate_column_names(self):
        dup_df = pd.DataFrame([[1, 2]], columns=["a", "a"])
        more_df = pd.DataFrame([[3, 4]], columns=["a", "a"])
        for ext in (".xlsx", ".ods"):
            with self.subTest(ext=ext):
                path = f"/dup{ext}"
                self.handler.write(self.mfs, dup_df, path, FileOptions(), "_metadata_")
                self.handler.append(self.mfs, more_df, path, FileOptions(), "_metadata_")
                res = pd.concat(list(self.handler.read(self.mfs, path, FileOptions(), "_metadata_")), ignore_index=True)
                self.assertEqual(len(res), 2)
                self.assertEqual(res.iloc[:, :2].values.tolist(), [[1, 2], [3, 4]])

    def test_excel_append_to_xlsm_preserves_vba_project(self):
        base_buf = io.BytesIO()
        with pd.ExcelWriter(base_buf, engine="openpyxl") as w:
            pd.DataFrame({"a": [1], "b": [2]}).to_excel(w, sheet_name="Sheet1", index=False)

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
        self.mfs.pipe("/macro.xlsm", xlsm_buf.getvalue())

        self.handler.append(self.mfs, pd.DataFrame({"a": [3], "b": [4]}), "/macro.xlsm", FileOptions(), "_metadata_")
        with zipfile.ZipFile(io.BytesIO(self.mfs.cat("/macro.xlsm")), "r") as zchk:
            self.assertIn("xl/vbaProject.bin", zchk.namelist())
        res = pd.concat(list(self.handler.read(self.mfs, "/macro.xlsm", FileOptions(), "_metadata_")), ignore_index=True)
        self.assertEqual(res["a"].tolist(), [1, 3])

    def test_excel_describe_empty_sheet_alongside_int_sheet_preserves_bigint(self):
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            pd.DataFrame().to_excel(w, sheet_name="EmptySheet", index=False)
            pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_excel(w, sheet_name="DataSheet", index=False)
        self.mfs.pipe("/empty_and_int.xlsx", buf.getvalue())

        cur = FileSystemCursor(self.mfs)
        cur.execute(json.dumps({"operation": "describe", "file_path": "/empty_and_int.xlsx"}))
        self.assertEqual(dict(cur.fetchall())["a"], "BIGINT")
