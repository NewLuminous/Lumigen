import os
from pathlib import Path
import tempfile
import unittest

from fsspec.implementations.local import LocalFileSystem
from fsspec.implementations.memory import MemoryFileSystem
import pandas as pd

from engines.fs.handlers import FileHandlerFactory
from engines.fs.handlers.base import BaseFileHandler
from engines.fs.handlers.csv import CSVFileHandler
from engines.fs.request_parser import FileOptions


class TestBaseFileHandler(unittest.TestCase):
    def setUp(self) -> None:
        MemoryFileSystem.store.clear()
        MemoryFileSystem.pseudo_dirs[:] = [""]
        self.mfs = MemoryFileSystem()

    def tearDown(self) -> None:
        MemoryFileSystem.store.clear()
        MemoryFileSystem.pseudo_dirs[:] = [""]

    def test_get_temp_path_handles_root_and_trailing_slash(self):
        tmp_dir, tmp_path = BaseFileHandler._get_temp_path("/out.csv")
        self.assertFalse(tmp_dir.startswith("//"))
        self.assertEqual(tmp_dir, "/_temporary")
        self.assertTrue(tmp_path.endswith(".csv"))

        tmp_dir2, tmp_path2 = BaseFileHandler._get_temp_path("/data/target.csv/")
        self.assertEqual(tmp_dir2, "/data/_temporary")
        self.assertTrue(tmp_path2.endswith(".csv"))

    def test_write_preserves_existing_file_on_rename_failure(self):
        self.mfs.pipe("/existing.csv", b"a\n1\n")
        orig_rename = self.mfs.rename

        def failing_rename(src, dst, *args, **kwargs):
            if dst == "/existing.csv" and ".tmp." in src:
                raise OSError("simulated rename failure")
            return orig_rename(src, dst, *args, **kwargs)

        self.mfs.rename = failing_rename
        try:
            with self.assertRaises(OSError):
                CSVFileHandler().write(self.mfs, pd.DataFrame({"a": [99]}), "/existing.csv", FileOptions(), "_metadata_")
        finally:
            self.mfs.__dict__.pop("rename", None)

        self.assertEqual(self.mfs.cat("/existing.csv"), b"a\n1\n")

    def test_cleanup_temp_does_not_delete_concurrent_temp_file(self):
        with tempfile.TemporaryDirectory() as td:
            posix_td = Path(td).as_posix()
            tmp_dir = f"{posix_td}/_temporary"
            os.makedirs(tmp_dir)
            my_tmp = f"{tmp_dir}/mine.tmp.csv"
            other_tmp = f"{tmp_dir}/other.tmp.csv"
            with open(my_tmp, "w", encoding="utf-8") as f:
                f.write("mine")
            with open(other_tmp, "w", encoding="utf-8") as f:
                f.write("inflight")

            lfs = LocalFileSystem(auto_mkdir=False)
            BaseFileHandler._cleanup_temp(lfs, my_tmp, tmp_dir, remove_tmp_file=True)

            self.assertFalse(os.path.exists(my_tmp))
            self.assertTrue(os.path.exists(other_tmp))

    def test_compression_resolution_and_factory_extension_rules(self):
        self.assertEqual(BaseFileHandler._resolve_compression("/a.orc", FileOptions(compression_codec="zlib"), {"zlib"}), "zlib")
        with self.assertRaises(ValueError):
            BaseFileHandler._resolve_compression("/a.csv.gz", FileOptions(), set())

        for unsupported in ("/a.xlsx.gz", "/a.ods.bz2", "/a.orc.zst", "/a.orc.snappy"):
            with self.subTest(path=unsupported):
                handler, _ = FileHandlerFactory.get_handler_for_path(unsupported)
                self.assertIsNone(handler)

        self.assertEqual(BaseFileHandler._encode_for_append("3,4\n", "utf-8-sig", b"a,b\n"), b"3,4\n")
        self.assertEqual(BaseFileHandler._encode_for_append("a", "u16", b"\xff\xfex\x00"), "a".encode("utf-16-le"))
        self.assertEqual(BaseFileHandler._encode_for_append("a", "u32", b"\xff\xfe\x00\x00"), "a".encode("utf-32-le"))

    def test_overwrite_literal_file_and_directory_with_glob_brackets(self):
        self.mfs.pipe("/data[1].csv/part-0.csv", b"a\n1\n")
        self.mfs.pipe("/data1.csv", b"a\n999\n")

        CSVFileHandler().write(self.mfs, pd.DataFrame({"a": [42]}), "/data[1].csv", FileOptions(), "_metadata_")
        CSVFileHandler().write(self.mfs, pd.DataFrame({"a": [43]}), "/data[1].csv", FileOptions(), "_metadata_")

        self.assertEqual(self.mfs.cat("/data1.csv"), b"a\n999\n")
        result = pd.concat(list(CSVFileHandler().read(self.mfs, "/data[1].csv", FileOptions(), "_metadata_")), ignore_index=True)
        self.assertEqual(result["a"].tolist(), [43])

    def test_directory_overwrite_rollback_and_post_copy_tmp_rm_safety(self):
        with self.subTest("rollback_preserves_nested_partitions_and_cleans_backup_dir"):
            self.mfs.pipe("/bucket/ds.csv/year=2024/part-0.csv", b"a\n1\n")
            self.mfs.pipe("/bucket/ds.csv/year=2025/part-0.csv", b"a\n2\n")
            orig_cp_file = self.mfs.cp_file

            def failing_final_cp(src, dst, *args, **kwargs):
                if dst == "/bucket/ds.csv":
                    raise OSError("simulated commit failure")
                parent = os.path.dirname(dst)
                if parent:
                    self.mfs.makedirs(parent, exist_ok=True)
                return orig_cp_file(src, dst, *args, **kwargs)

            self.mfs.cp_file = failing_final_cp
            try:
                with self.assertRaises(OSError):
                    CSVFileHandler().write(self.mfs, pd.DataFrame({"a": [99]}), "/bucket/ds.csv", FileOptions(), "_metadata_")
            finally:
                self.mfs.cp_file = orig_cp_file

            self.assertEqual(self.mfs.cat("/bucket/ds.csv/year=2024/part-0.csv"), b"a\n1\n")
            self.assertEqual(self.mfs.cat("/bucket/ds.csv/year=2025/part-0.csv"), b"a\n2\n")
            self.assertFalse(self.mfs.exists("/bucket/_temporary"))

        with self.subTest("tmp_rm_failure_after_copy_does_not_restore_old_dir"):
            self.mfs.pipe("/dir/ds.csv/part-0.csv", b"a\n1\n")
            orig_rm_file = self.mfs.rm_file

            def failing_tmp_rm(path, *args, **kwargs):
                if "_temporary" in path and ".tmp." in path:
                    raise OSError("simulated tmp rm_file failure")
                return orig_rm_file(path, *args, **kwargs)

            self.mfs.rm_file = failing_tmp_rm
            try:
                try:
                    CSVFileHandler().write(self.mfs, pd.DataFrame({"a": [99]}), "/dir/ds.csv", FileOptions(), "_metadata_")
                except OSError:
                    pass
            finally:
                self.mfs.rm_file = orig_rm_file

            self.assertFalse(self.mfs.exists("/dir/ds.csv/part-0.csv"))
            self.assertEqual(self.mfs.cat("/dir/ds.csv"), b"a\n99\n")
