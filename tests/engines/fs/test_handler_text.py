import unittest

from fsspec.implementations.memory import MemoryFileSystem
import pandas as pd

from engines.fs.handlers.text import TextFileHandler
from engines.fs.request_parser import FileOptions


class TestTextFileHandler(unittest.TestCase):
    def setUp(self) -> None:
        MemoryFileSystem.store.clear()
        MemoryFileSystem.pseudo_dirs[:] = [""]
        self.mfs = MemoryFileSystem()
        self.handler = TextFileHandler()

    def tearDown(self) -> None:
        MemoryFileSystem.store.clear()
        MemoryFileSystem.pseudo_dirs[:] = [""]

    def test_text_read_splits_standard_crlf_and_custom_row_delimiters(self):
        self.mfs.pipe("/crlf.txt", b"a\r\nb\r\n")
        res = pd.concat(list(self.handler.read(self.mfs, "/crlf.txt", FileOptions(), "_metadata_")), ignore_index=True)
        self.assertEqual(res["value"].tolist(), ["a", "b"])

        self.mfs.pipe("/custom.txt", b"r1<END>r2<END>r3")
        opts = FileOptions(row_delimiter="<END>")
        res2 = pd.concat(list(self.handler.read(self.mfs, "/custom.txt", opts, "_metadata_")), ignore_index=True)
        self.assertEqual(res2["value"].tolist(), ["r1", "r2", "r3"])

    def test_text_compressed_and_multicolumn_roundtrip(self):
        opts = FileOptions(field_delimiter="|")
        df1 = pd.DataFrame({"c1": ["a", "b"], "c2": [1, 2]})
        df2 = pd.DataFrame({"c1": ["c"], "c2": [3]})
        for ext in (".txt", ".txt.gz", ".txt.bz2", ".txt.xz", ".txt.zst"):
            with self.subTest(ext=ext):
                path = f"/multi{ext}"
                self.handler.write(self.mfs, df1, path, opts, "_metadata_")
                self.handler.append(self.mfs, df2, path, opts, "_metadata_")
                res = pd.concat(list(self.handler.read(self.mfs, path, opts, "_metadata_")), ignore_index=True)
                self.assertEqual(res["value"].tolist(), ["a|1", "b|2", "c|3"])

    def test_text_append_inserts_delimiter_when_missing_trailing_newline(self):
        self.mfs.pipe("/no_nl.txt", b"line1")
        self.handler.append(self.mfs, pd.DataFrame({"value": ["line2"]}), "/no_nl.txt", FileOptions(), "_metadata_")
        res = pd.concat(list(self.handler.read(self.mfs, "/no_nl.txt", FileOptions(), "_metadata_")), ignore_index=True)
        self.assertEqual(res["value"].tolist(), ["line1", "line2"])

    def test_text_append_empty_dataframe_does_not_crash_or_add_blank_line(self):
        self.mfs.pipe("/base.txt", b"line1\n")
        self.handler.append(self.mfs, pd.DataFrame(columns=["a", "b"]), "/base.txt", FileOptions(), "_metadata_")
        self.handler.append(self.mfs, pd.DataFrame(columns=["value"]), "/base.txt", FileOptions(), "_metadata_")
        self.assertEqual(self.mfs.cat("/base.txt"), b"line1\n")

    def test_text_append_utf16_and_utf8_sig_avoid_midfile_bom(self):
        for enc in ("utf-16", "u16", "utf-8-sig"):
            with self.subTest(encoding=enc):
                opts = FileOptions(encoding=enc)
                path = f"/enc_{enc}.txt"
                self.handler.write(self.mfs, pd.DataFrame({"value": ["one"]}), path, opts, "_metadata_")
                self.handler.append(self.mfs, pd.DataFrame({"value": ["two"]}), path, opts, "_metadata_")
                res = pd.concat(list(self.handler.read(self.mfs, path, opts, "_metadata_")), ignore_index=True)
                self.assertEqual(res["value"].tolist(), ["one", "two"])

    def test_text_append_does_not_wipe_existing_file_on_transient_read_oserror(self):
        self.mfs.pipe("/safe.txt", b"keep\n")
        orig_open = self.mfs.open

        def failing_read(path, mode="rb", *args, **kwargs):
            if path == "/safe.txt" and "r" in mode:
                raise OSError("transient read failure")
            return orig_open(path, mode, *args, **kwargs)

        self.mfs.open = failing_read
        try:
            with self.assertRaises(OSError):
                self.handler.append(self.mfs, pd.DataFrame({"value": ["new"]}), "/safe.txt", FileOptions(), "_metadata_")
        finally:
            self.mfs.open = orig_open

        self.assertEqual(self.mfs.cat("/safe.txt"), b"keep\n")

    def test_text_append_to_zero_byte_compressed_files_succeeds(self):
        for ext in (".txt.gz", ".txt.bz2", ".txt.xz", ".txt.zst"):
            with self.subTest(ext=ext):
                path = f"/zero{ext}"
                self.mfs.pipe(path, b"")
                self.handler.append(self.mfs, pd.DataFrame({"value": ["hello"]}), path, FileOptions(), "_metadata_")
                res = pd.concat(list(self.handler.read(self.mfs, path, FileOptions(), "_metadata_")), ignore_index=True)
                self.assertEqual(res["value"].tolist(), ["hello"])
