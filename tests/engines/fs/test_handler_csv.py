import gzip
import io
import tarfile
import unittest
import zipfile

from fsspec.implementations.memory import MemoryFileSystem
import pandas as pd

from engines.fs.handlers.csv import CSVFileHandler
from engines.fs.request_parser import FileOptions


class TestCSVFileHandler(unittest.TestCase):
    def setUp(self) -> None:
        MemoryFileSystem.store.clear()
        MemoryFileSystem.pseudo_dirs[:] = [""]
        self.mfs = MemoryFileSystem()
        self.handler = CSVFileHandler()

    def tearDown(self) -> None:
        MemoryFileSystem.store.clear()
        MemoryFileSystem.pseudo_dirs[:] = [""]

    def test_csv_tsv_roundtrip_and_header_false(self):
        for path, opts in (
            ("/data.csv", FileOptions()),
            ("/data.tsv", FileOptions()),
            ("/no_header.csv", FileOptions(header=False)),
        ):
            with self.subTest(path=path):
                df1 = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
                df2 = pd.DataFrame({"a": [3], "b": ["z"]})
                self.handler.write(self.mfs, df1, path, opts, "_metadata_")
                self.handler.append(self.mfs, df2, path, opts, "_metadata_")
                result = pd.concat(list(self.handler.read(self.mfs, path, opts, "_metadata_")), ignore_index=True)
                self.assertEqual(result.iloc[:, 0].tolist(), [1, 2, 3])
                self.assertEqual(result.iloc[:, 1].tolist(), ["x", "y", "z"])

    def test_csv_compressed_roundtrip_all_codecs(self):
        for ext in (".csv.gz", ".csv.bz2", ".csv.xz", ".csv.zst", ".csv.zip", ".csv.tar"):
            with self.subTest(ext=ext):
                path = f"/data{ext}"
                df1 = pd.DataFrame({"id": [1, 2], "name": ["a", "b"]})
                df2 = pd.DataFrame({"id": [3], "name": ["c"]})
                self.handler.write(self.mfs, df1, path, FileOptions(), "_metadata_")
                self.handler.append(self.mfs, df2, path, FileOptions(), "_metadata_")
                result = pd.concat(list(self.handler.read(self.mfs, path, FileOptions(), "_metadata_")), ignore_index=True)
                self.assertEqual(result["id"].tolist(), [1, 2, 3])
                self.assertEqual(result["name"].tolist(), ["a", "b", "c"])

    def test_csv_append_schema_mismatch_and_transient_read_oserror(self):
        self.handler.write(self.mfs, pd.DataFrame({"a": [1], "b": [2]}), "/schema.csv", FileOptions(), "_metadata_")
        with self.assertRaises(ValueError):
            self.handler.append(self.mfs, pd.DataFrame({"a": [3], "c": [4]}), "/schema.csv", FileOptions(), "_metadata_")

        orig_open = self.mfs.open

        def failing_read(path, mode="rb", *args, **kwargs):
            if path == "/schema.csv" and "r" in mode:
                raise OSError("transient read failure")
            return orig_open(path, mode, *args, **kwargs)

        self.mfs.open = failing_read
        try:
            with self.assertRaises(OSError):
                self.handler.append(self.mfs, pd.DataFrame({"a": [3], "b": [4]}), "/schema.csv", FileOptions(), "_metadata_")
        finally:
            self.mfs.open = orig_open

        result = pd.concat(list(self.handler.read(self.mfs, "/schema.csv", FileOptions(), "_metadata_")), ignore_index=True)
        self.assertEqual(result["a"].tolist(), [1])

    def test_csv_utf16_and_utf8_sig_bom_handling(self):
        for enc in ("utf-16", "u16", "utf-8-sig"):
            with self.subTest(encoding=enc):
                opts = FileOptions(encoding=enc)
                path = f"/enc_{enc}.csv"
                self.handler.write(self.mfs, pd.DataFrame({"a": [1], "b": ["x"]}), path, opts, "_metadata_")
                self.handler.append(self.mfs, pd.DataFrame({"a": [2], "b": ["y"]}), path, opts, "_metadata_")
                res = pd.concat(list(self.handler.read(self.mfs, path, opts, "_metadata_")), ignore_index=True)
                self.assertEqual(res["a"].tolist(), [1, 2])
                self.assertEqual(res["b"].tolist(), ["x", "y"])

        with self.subTest("utf8_sig_on_bomless_utf8"):
            self.mfs.pipe("/nobom.csv", b"a,b\n1,2\n")
            opts = FileOptions(encoding="utf-8-sig")
            self.handler.append(self.mfs, pd.DataFrame({"a": [3], "b": [4]}), "/nobom.csv", opts, "_metadata_")
            res = pd.concat(list(self.handler.read(self.mfs, "/nobom.csv", opts, "_metadata_")), ignore_index=True)
            self.assertEqual(res["a"].tolist(), [1, 3])
            self.assertEqual(res["b"].tolist(), [2, 4])

    def test_csv_append_to_zero_byte_compressed_files_succeeds(self):
        for ext in (".csv.gz", ".csv.bz2", ".csv.xz", ".csv.zst"):
            with self.subTest(ext=ext):
                path = f"/zero{ext}"
                self.mfs.pipe(path, b"")
                self.handler.append(self.mfs, pd.DataFrame({"a": [1], "b": [2]}), path, FileOptions(), "_metadata_")
                result = pd.concat(list(self.handler.read(self.mfs, path, FileOptions(), "_metadata_")), ignore_index=True)
                self.assertEqual(result["a"].tolist(), [1])
                self.assertEqual(result["b"].tolist(), [2])

    def test_csv_compressed_append_handles_row1_quoted_field_straddling_64kb(self):
        row1_big = '"' + ("x," * 35_000) + '"'
        payload = ("a,b\n" + row1_big + ",1\n").encode("utf-8")

        for ext, comp in ((".csv.gz", "gzip"), (".csv.zip", "zip"), (".csv.tar", "tar")):
            with self.subTest(ext=ext):
                path = f"/row1_straddle{ext}"
                if comp == "gzip":
                    with self.mfs.open(path, "wb", compression=comp) as f:
                        f.write(payload)
                elif comp == "zip":
                    with self.mfs.open(path, "wb") as f:
                        with zipfile.ZipFile(f, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                            zf.writestr("row1_straddle.csv", payload)
                else:
                    tar_info = tarfile.TarInfo(name="row1_straddle.csv")
                    tar_info.size = len(payload)
                    with self.mfs.open(path, "wb") as f:
                        with tarfile.open(fileobj=f, mode="w|") as tf:
                            tf.addfile(tar_info, io.BytesIO(payload))

                self.handler.append(self.mfs, pd.DataFrame({"a": ["ok"], "b": [2]}), path, FileOptions(), "_metadata_")
                result = pd.concat(list(self.handler.read(self.mfs, path, FileOptions(), "_metadata_")), ignore_index=True)
                self.assertEqual(len(result), 2)
                self.assertEqual(result["b"].tolist(), [1, 2])

    def test_csv_compressed_append_leading_space_before_unquoted_quote_does_not_buffer_file(self):
        payload = b' "5 inch pipe,1\n' + (b"normal row data here,2\n" * 30_000)
        self.mfs.pipe("/leadspace_quote.csv.gz", gzip.compress(payload, compresslevel=1))

        read_calls_before_write_open = 0
        write_opened = False
        orig_open = self.mfs.open

        class _CountingReader:
            def __init__(self, inner):
                self._inner = inner

            def read(self, n=-1):
                nonlocal read_calls_before_write_open
                if not write_opened:
                    read_calls_before_write_open += 1
                return self._inner.read(n)

            def __getattr__(self, item):
                return getattr(self._inner, item)

            def close(self):
                return self._inner.close()

        def tracking_open(path, mode="rb", *args, **kwargs):
            nonlocal write_opened
            if "w" in mode:
                write_opened = True
            stream = orig_open(path, mode, *args, **kwargs)
            if path == "/leadspace_quote.csv.gz" and "r" in mode:
                return _CountingReader(stream)
            return stream

        opts = FileOptions(header=False)
        self.mfs.open = tracking_open
        try:
            self.handler.append(self.mfs, pd.DataFrame([["end", 3]]), "/leadspace_quote.csv.gz", opts, "_metadata_")
        finally:
            self.mfs.open = orig_open

        self.assertEqual(read_calls_before_write_open, 1)
        result = pd.concat(list(self.handler.read(self.mfs, "/leadspace_quote.csv.gz", opts, "_metadata_")), ignore_index=True)
        self.assertEqual(len(result), 30_002)

    def test_csv_read_and_append_support_rfc4180_escape_equal_to_quote_char(self):
        opts = FileOptions(csv_quote_char='"', csv_escape_char='"')
        df1 = pd.DataFrame({"a": ['he said "hi"', "plain"], "b": [1, 2]})
        df2 = pd.DataFrame({"a": ['more "quotes"'], "b": [3]})
        for ext in (".csv", ".csv.gz"):
            with self.subTest(ext=ext):
                path = f"/rfc_dq{ext}"
                self.handler.write(self.mfs, df1, path, opts, "_metadata_")
                self.handler.append(self.mfs, df2, path, opts, "_metadata_")
                res = pd.concat(list(self.handler.read(self.mfs, path, opts, "_metadata_")), ignore_index=True)
                self.assertEqual(res["a"].tolist(), ['he said "hi"', "plain", 'more "quotes"'])
                self.assertEqual(res["b"].tolist(), [1, 2, 3])

    def test_csv_filename_containing_dot_tsv_uses_comma_and_archive_member_names(self):
        path = "/report.tsv.backup.csv"
        self.handler.write(self.mfs, pd.DataFrame({"a": [1], "b": ["x"]}), path, FileOptions(), "_metadata_")
        self.assertIn(b",", self.mfs.cat(path))

        self.handler.write(self.mfs, pd.DataFrame({"a": [1]}), "/my_report.csv.tar", FileOptions(), "_metadata_")
        with tarfile.open(fileobj=io.BytesIO(self.mfs.cat("/my_report.csv.tar")), mode="r:*") as tf:
            self.assertEqual(tf.getnames(), ["my_report.csv"])

        self.handler.write(self.mfs, pd.DataFrame({"a": [1]}), "/my_report.csv.zip", FileOptions(), "_metadata_")
        with zipfile.ZipFile(io.BytesIO(self.mfs.cat("/my_report.csv.zip")), "r") as zf:
            self.assertEqual(zf.namelist(), ["my_report.csv"])
