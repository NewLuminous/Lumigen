import datetime
import gzip
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fsspec.implementations.local import LocalFileSystem
from fsspec.implementations.memory import MemoryFileSystem
import pandas as pd
import pyarrow as pa
import pyarrow.orc as orc

from engines.fs.cursor import FileSystemCursor
from engines.fs.handlers.csv import CSVFileHandler
from engines.fs.handlers.excel import ExcelFileHandler
from engines.fs.request_parser import FileOptions


class TestFileSystemCursor(unittest.TestCase):
    def setUp(self) -> None:
        MemoryFileSystem.store.clear()
        MemoryFileSystem.pseudo_dirs[:] = [""]
        self.mfs = MemoryFileSystem()

    def tearDown(self) -> None:
        MemoryFileSystem.store.clear()
        MemoryFileSystem.pseudo_dirs[:] = [""]

    def test_clean_path_and_normalize_mtime(self):
        self.assertEqual(FileSystemCursor._clean_path("HDFS://namenode:8020/data/a.csv"), "/data/a.csv")
        self.assertEqual(FileSystemCursor._clean_path("s3a://bucket/path/a.csv"), "bucket/path/a.csv")
        self.assertEqual(
            FileSystemCursor._normalize_mtime({"mtime": 0}),
            datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc),
        )
        self.assertIsNone(FileSystemCursor._normalize_mtime({"mtime": pd.NaT}))

    def test_all_operations_happy_path_and_compressed_files(self):
        cur = FileSystemCursor(self.mfs)
        for path in ("/ops/a.csv", "/ops/a.csv.gz", "/ops/a.orc", "/ops/a.txt.gz"):
            with self.subTest(path=path):
                col = "value" if ".txt" in path else "id"
                df1 = pd.DataFrame({col: ["x", "y"] if col == "value" else [1, 2]})
                df2 = pd.DataFrame({col: ["z"] if col == "value" else [3]})

                cur.execute(json.dumps({"operation": "write", "file_path": path}), df1)
                cur.execute(json.dumps({"operation": "describe", "file_path": path}))
                self.assertIn(col, {r[0] for r in cur.fetchall()})

                cur.execute(json.dumps({"operation": "append", "file_path": path}), df2)
                cur.execute(json.dumps({"operation": "read", "file_path": path}))
                self.assertEqual(len(cur.fetchdf()), 3)

                cur.execute(json.dumps({"operation": "list", "file_path": path}))
                self.assertEqual(len(cur.fetchall()), 1)

                cur.execute(json.dumps({"operation": "remove", "file_path": path}))
                self.assertFalse(self.mfs.exists(path))

    def test_read_with_naive_modified_since_against_aware_mtime(self):
        self.mfs.pipe("/ms/a.csv", b"id\n1\n")
        orig_walk = self.mfs.walk
        aware_ts = datetime.datetime(2025, 1, 2, tzinfo=datetime.timezone.utc)

        def walk_with_mtime(root, *args, **kwargs):
            for dp, dirs, files in orig_walk(root, *args, **kwargs):
                for info in files.values():
                    info["mtime"] = aware_ts
                yield dp, dirs, files

        self.mfs.walk = walk_with_mtime
        try:
            cur = FileSystemCursor(self.mfs)
            cur.execute(json.dumps({
                "operation": "read",
                "file_pattern": "/ms/*.csv",
                "modified_since": "2025-01-01T00:00:00",
            }))
            self.assertEqual(cur.fetchdf()["id"].tolist(), [1])
        finally:
            self.mfs.walk = orig_walk

    def test_lazy_glob_partitions_dot_dirs_and_system_file_filtering(self):
        self.mfs.pipe("/ds/year=2025/part-0.csv", b"id\n1\n")
        self.mfs.pipe("/ds/_SUCCESS", b"")
        self.mfs.pipe("/ds/_temporary/tmp.csv", b"id\n99\n")
        cur = FileSystemCursor(self.mfs)
        found = [p for p, _ in cur._lazy_glob("/ds", require_supported=True, is_pattern=False)]
        self.assertEqual(found, ["/ds/year=2025/part-0.csv"])

        self.mfs.mkdir("/data/v1.0")
        orig_info = self.mfs.info
        info_calls = []

        def tracking_info(path, *args, **kwargs):
            info_calls.append(path)
            return orig_info(path, *args, **kwargs)

        self.mfs.info = tracking_info
        try:
            cur.execute(json.dumps({"operation": "read", "file_path": "/data/v1.0"}))
        finally:
            self.mfs.info = orig_info
        self.assertEqual(len(info_calls), 1)

    def test_lazy_glob_missing_file_and_fatal_error_propagation(self):
        cur = FileSystemCursor(self.mfs)
        with self.assertRaises(FileNotFoundError):
            list(cur._lazy_glob("/missing/file.csv", require_file_exists=True))

        orig_ls = self.mfs.ls

        def denied_ls(path, *args, **kwargs):
            raise PermissionError("access denied")

        self.mfs.ls = denied_ls
        try:
            with self.assertRaises(PermissionError):
                list(cur._lazy_glob("/secret/data.csv", require_file_exists=True))
        finally:
            self.mfs.ls = orig_ls

    def test_header_only_csv_and_zero_row_orc_preserve_schema(self):
        self.mfs.pipe("/empty_hdr.csv", b"id,name\n")
        with self.mfs.open("/empty_row.orc", "wb") as f:
            orc.write_table(pa.table({"id": pa.array([], type=pa.int64()), "name": pa.array([], type=pa.string())}), f)

        cur = FileSystemCursor(self.mfs)
        for path in ("/empty_hdr.csv", "/empty_row.orc"):
            with self.subTest(path=path):
                cur.execute(json.dumps({"operation": "describe", "file_path": path}))
                self.assertEqual([r[0] for r in cur.fetchall()][:2], ["id", "name"])
                cur.execute(json.dumps({"operation": "read", "file_path": path}))
                self.assertEqual(list(cur.fetchdf().columns)[:2], ["id", "name"])

    def test_describe_multifile_type_widening(self):
        with self.mfs.open("/w/a.orc", "wb") as f:
            orc.write_table(pa.table({"num": pa.array([1], type=pa.int32()), "dt": pa.array([datetime.date(2025, 1, 1)], type=pa.date32())}), f)
        self.mfs.pipe("/w/b.csv", b"num,dt\n1.5,2025-01-02\n")
        cur = FileSystemCursor(self.mfs)
        cur.execute(json.dumps({"operation": "describe", "file_path": "/w"}))
        schema = dict(cur.fetchall())
        self.assertEqual(schema["num"], "DOUBLE")
        self.assertEqual(schema["dt"], "TEXT")

        with self.mfs.open("/dt/a.orc", "wb") as f:
            orc.write_table(pa.table({"d": pa.array([datetime.date(2025, 1, 1)], type=pa.date32())}), f)
        ExcelFileHandler().write(self.mfs, pd.DataFrame({"d": [datetime.datetime(2025, 1, 2, 12, 30)]}), "/dt/b.xlsx", FileOptions(), "_metadata_")
        cur.execute(json.dumps({"operation": "describe", "file_path": "/dt"}))
        self.assertEqual(dict(cur.fetchall())["d"], "TIMESTAMP")

    def test_single_file_multisheet_excel_unifies_columns_and_widens_description(self):
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            pd.DataFrame({"a": [1, 2], "val": [10, 20], "only1": ["x", "y"]}).to_excel(w, sheet_name="S1", index=False)
            pd.DataFrame({"a": [3], "val": ["abc"], "only2": [99]}).to_excel(w, sheet_name="S2", index=False)
        self.mfs.pipe("/multi.xlsx", buf.getvalue())

        cur = FileSystemCursor(self.mfs)
        cur.execute(json.dumps({"operation": "read", "file_path": "/multi.xlsx"}))
        desc = {c[0]: c[1] for c in cur.description}
        self.assertTrue({"a", "val", "only1", "only2"}.issubset(desc.keys()))
        self.assertNotIn("int", desc["val"].lower())
        df = cur.fetchdf()
        self.assertEqual(df["val"].tolist(), [10, 20, "abc"])

    def test_ignore_corrupt_files_skips_truncated_compressed_file(self):
        good_gz = gzip.compress(b"id\n1\n")
        self.mfs.pipe("/corrupt/good.csv.gz", good_gz)
        self.mfs.pipe("/corrupt/bad.csv.gz", good_gz[:10])

        cur = FileSystemCursor(self.mfs)
        cur.execute(json.dumps({
            "operation": "read",
            "file_path": "/corrupt",
            "options": {"ignore_corrupt_files": True},
        }))
        self.assertEqual(cur.fetchdf()["id"].tolist(), [1])

    def test_fetchdf_after_partial_fetchone_preserves_types_safely(self):
        self.mfs.pipe("/mix/a.csv", b"b,i\ntrue,1\n")
        self.mfs.pipe("/mix/b.csv", b"b,i\nfalse,2\n")
        with self.mfs.open("/mix_orc/a.orc", "wb") as f:
            orc.write_table(pa.table({"d": pa.array([datetime.date(2025, 1, 1), datetime.date(2025, 1, 2)], type=pa.date32())}), f)
        with self.mfs.open("/mix_orc/b.orc", "wb") as f:
            orc.write_table(pa.table({"d": pa.array([datetime.date(2025, 1, 3)], type=pa.date32())}), f)

        cur = FileSystemCursor(self.mfs)
        cur.execute(json.dumps({"operation": "read", "file_path": "/mix"}))
        self.assertIsNotNone(cur.fetchone())
        rem = cur.fetchdf()
        self.assertTrue(pd.api.types.is_bool_dtype(rem["b"].dtype))

        cur.execute(json.dumps({"operation": "read", "file_path": "/mix_orc"}))
        self.assertIsNotNone(cur.fetchone())
        rem_orc = cur.fetchdf()
        self.assertTrue(all(type(v) is datetime.date for v in rem_orc["d"].tolist()))

    def test_single_file_read_close_closes_open_file_handle(self):
        with tempfile.TemporaryDirectory() as td:
            posix_path = (Path(td) / "big.csv").as_posix()
            with open(posix_path, "w", encoding="utf-8") as f:
                f.write("a\n1\n2\n")

            lfs = LocalFileSystem()
            opened_handles = []
            orig_open = lfs.open

            def tracking_open(*args, **kwargs):
                h = orig_open(*args, **kwargs)
                opened_handles.append(h)
                return h

            orig_chunk_size = CSVFileHandler.DEFAULT_CHUNK_SIZE
            CSVFileHandler.DEFAULT_CHUNK_SIZE = 1
            try:
                with patch.object(lfs, "open", side_effect=tracking_open):
                    cur = FileSystemCursor(lfs)
                    cur.execute(json.dumps({"operation": "read", "file_path": posix_path}))
                    cur.close()
            finally:
                CSVFileHandler.DEFAULT_CHUNK_SIZE = orig_chunk_size

            self.assertTrue(opened_handles)
            self.assertTrue(all(h.closed for h in opened_handles))

    def test_append_to_compressed_directory_preserves_codec_extension(self):
        self.mfs.pipe("/ds_gz/part-0.csv.gz", gzip.compress(b"id\n1\n"))
        cur = FileSystemCursor(self.mfs)
        cur.execute(json.dumps({"operation": "append", "file_path": "/ds_gz"}), pd.DataFrame({"id": [2]}))
        parts = [p for p, _ in cur._lazy_glob("/ds_gz", require_supported=True, is_pattern=False)]
        self.assertEqual(len(parts), 2)
        self.assertTrue(all(p.endswith(".csv.gz") for p in parts))

    def test_literal_brackets_in_read_append_and_remove_preserve_sibling(self):
        cur = FileSystemCursor(self.mfs)
        self.mfs.pipe("/br/report[1].csv", b"id\n1\n")
        self.mfs.pipe("/br/report1.csv", b"id\n999\n")

        cur.execute(json.dumps({"operation": "read", "file_path": "/br/report[1].csv"}))
        self.assertEqual(cur.fetchdf()["id"].tolist(), [1])

        cur.execute(json.dumps({"operation": "append", "file_path": "/br/report[1].csv"}), pd.DataFrame({"id": [2]}))
        cur.execute(json.dumps({"operation": "read", "file_path": "/br/report[1].csv"}))
        self.assertEqual(cur.fetchdf()["id"].tolist(), [1, 2])

        cur.execute(json.dumps({"operation": "remove", "file_path": "/br/report[1].csv"}))
        self.assertFalse(self.mfs.exists("/br/report[1].csv"))
        self.assertTrue(self.mfs.exists("/br/report1.csv"))

    def test_remove_glob_deletes_supported_unsupported_and_plain_directories(self):
        self.mfs.pipe("/lake/sales.csv/part-0.csv", b"a\n1\n")
        self.mfs.pipe("/lake/sales.parquet/part-0.parquet", b"PAR1")
        self.mfs.pipe("/lake/batch_1/a.csv", b"a\n2\n")
        self.mfs.pipe("/lake/keep.csv", b"a\n3\n")

        cur = FileSystemCursor(self.mfs)
        cur.execute(json.dumps({"operation": "remove", "file_pattern": "/lake/*.csv"}))
        self.assertFalse(self.mfs.exists("/lake/sales.csv/part-0.csv"))
        self.assertFalse(self.mfs.exists("/lake/keep.csv"))

        cur.execute(json.dumps({"operation": "remove", "file_pattern": "/lake/*.parquet"}))
        self.assertFalse(self.mfs.exists("/lake/sales.parquet/part-0.parquet"))

        cur.execute(json.dumps({"operation": "remove", "file_pattern": "/lake/batch_*"}))
        self.assertFalse(self.mfs.exists("/lake/batch_1/a.csv"))
