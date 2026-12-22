import os
import unittest
import uuid
from unittest.mock import MagicMock, patch

import pandas as pd
from fsspec.implementations.memory import MemoryFileSystem

from engines.fs.cursor import FileSystemCursor
from engines.fs.request_parser import FileOptions, FileRequest
from engines.spark.file_handlers import SparkFileHandlerFactory
from engines.spark.file_handlers.base import BaseSparkFileHandler
from engines.spark.file_handlers.csv import SparkCSVFileHandler
from engines.spark.file_handlers.text import SparkTextFileHandler
from utils.dataset import DataFrameConverter


class _DummySparkFileHandler(BaseSparkFileHandler):
    def _read_hadoop_fs(self, spark, files, consolidated_paths, request, metadata_prefix, fs_conn=None):
        return self._read_native_format(spark, "csv", files, consolidated_paths, request, metadata_prefix, fs_conn)

    def _write_hadoop_fs(self, spark, df, file_path, options, metadata_prefix, fs_conn=None):
        return self._drop_metadata_columns(df, metadata_prefix)

    def _append_hadoop_fs(self, spark, df, file_path, options, metadata_prefix, fs_conn=None):
        return self._drop_metadata_columns(df, metadata_prefix)


class _StrictPosixFakeFS:
    """Fake HDFS-like FS that requires parent directories to exist before rename()."""

    def __init__(self, files, dirs=None):
        self.files = dict(files)
        self.dirs = set(dirs or {"/"})

    def info(self, path):
        norm = path.rstrip("/") or "/"
        if norm in self.files:
            return {"name": norm, "type": "file", "size": len(self.files[norm])}
        if norm in self.dirs:
            return {"name": norm, "type": "directory", "size": 0}
        raise FileNotFoundError(path)

    def makedirs(self, path, exist_ok=True):
        norm = path.rstrip("/") or "/"
        if norm in self.files:
            raise FileExistsError(path)
        self.dirs.add(norm)

    def rename(self, src, dst):
        src_norm = src.rstrip("/") or "/"
        dst_norm = dst.rstrip("/") or "/"
        if src_norm not in self.files:
            raise FileNotFoundError(src)
        parent = os.path.dirname(dst_norm) or "/"
        if parent not in self.dirs:
            raise FileNotFoundError(f"Parent directory does not exist: {parent}")
        self.files[dst_norm] = self.files.pop(src_norm)

    def rm(self, path, recursive=False):
        norm = path.rstrip("/") or "/"
        if norm in self.dirs:
            if recursive:
                prefix = norm.rstrip("/") + "/"
                for fp in list(self.files):
                    if fp.startswith(prefix):
                        del self.files[fp]
            self.dirs.discard(norm)
        elif norm in self.files:
            del self.files[norm]
        else:
            raise FileNotFoundError(path)


class _RelaxedObjectFakeFS:
    """Fake object-store-like FS that allows rename without mkdirs and supports optional failure injection."""

    def __init__(self, files, fail_on_rename_call=None):
        self.files = dict(files)
        self.rename_calls = 0
        self.fail_on_rename_call = fail_on_rename_call

    def info(self, path):
        norm = path.rstrip("/")
        if norm in self.files:
            return {"name": norm, "type": "file", "size": len(self.files[norm])}
        prefix = norm + "/"
        if any(k.startswith(prefix) for k in self.files):
            return {"name": norm, "type": "directory", "size": 0}
        raise FileNotFoundError(path)

    def rename(self, src, dst):
        self.rename_calls += 1
        if self.fail_on_rename_call == self.rename_calls:
            raise OSError("disk full")
        src_norm = src.rstrip("/")
        dst_norm = dst.rstrip("/")
        if src_norm not in self.files:
            raise FileNotFoundError(src)
        self.files[dst_norm] = self.files.pop(src_norm)

    def rm(self, path, recursive=False):
        pass


class TestBaseSparkFileHandler(unittest.TestCase):
    def test_strip_scheme_handles_uppercase_hdfs_authority(self):
        self.assertEqual(
            BaseSparkFileHandler.strip_scheme("HDFS://namenode:8020/data/file.csv"),
            "/data/file.csv",
        )
        self.assertEqual(
            BaseSparkFileHandler.strip_scheme("Hdfs://namenode:8020"),
            "/",
        )

    def test_consolidate_paths_preserves_hdfs_root_and_uses_posix_slashes_and_isolates_special_filenames(self):
        with self.subTest(case="hdfs_root_paths"):
            paths = [f"hdfs:///f{i}.csv" for i in range(11)]
            result = BaseSparkFileHandler._consolidate_paths(paths)
            for p in result:
                self.assertTrue(p.startswith("hdfs:///"), msg=f"Broken HDFS root URI: {p}")
                self.assertNotIn("\\", p)

        with self.subTest(case="special_filenames_not_in_brace_group"):
            paths = [f"s3a://bucket/dir/f{i}.csv" for i in range(9)] + [
                "s3a://bucket/dir/sales,2026.csv",
                "s3a://bucket/dir/report{1}.csv",
            ]
            result = BaseSparkFileHandler._consolidate_paths(paths)
            for p in result:
                self.assertNotIn("\\", p)
                if "{" in p and "}" in p and "," in p:
                    self.assertNotIn("sales,2026.csv", p)
                    self.assertNotIn("report{1}.csv", p)
            self.assertIn("s3a://bucket/dir/sales,2026.csv", result)
            self.assertIn("s3a://bucket/dir/report{1}.csv", result)

    def test_promote_file_to_dataset_dir_creates_dirs_preserves_compound_ext_and_rolls_back_on_error(self):
        handler = _DummySparkFileHandler()

        with self.subTest(case="strict_posix_fs_requires_mkdir"):
            fs = _StrictPosixFakeFS({"/data/orders.csv": b"id\n1\n"}, dirs={"/", "/data"})
            fs_conn = MagicMock()
            fs_conn.get_fs.return_value = fs
            fs_conn.cursor.return_value._clean_path.side_effect = FileSystemCursor._clean_path

            handler._promote_file_to_dataset_dir("hdfs:///data/orders.csv", fs_conn)

            self.assertNotIn("/data/orders.csv", fs.files)
            promoted = [k for k in fs.files if k.startswith("/data/orders.csv/")]
            self.assertEqual(len(promoted), 1)
            self.assertTrue(promoted[0].endswith(".csv"))
            self.assertEqual(fs.files[promoted[0]], b"id\n1\n")

        with self.subTest(case="preserves_compound_extension"):
            fs = _RelaxedObjectFakeFS({"bucket/orders.csv.gz": b"gzbytes"})
            fs_conn = MagicMock()
            fs_conn.get_fs.return_value = fs
            fs_conn.cursor.return_value._clean_path.side_effect = FileSystemCursor._clean_path

            handler._promote_file_to_dataset_dir("s3a://bucket/orders.csv.gz", fs_conn)

            promoted = [k for k in fs.files if k.startswith("bucket/orders.csv.gz/")]
            self.assertEqual(len(promoted), 1)
            self.assertTrue(promoted[0].endswith(".csv.gz"), msg=f"Lost compound ext: {promoted[0]}")

        with self.subTest(case="rollback_or_raise_on_second_rename_error"):
            fs = _RelaxedObjectFakeFS({"bucket/orders.csv": b"id\n1\n"}, fail_on_rename_call=2)
            fs_conn = MagicMock()
            fs_conn.get_fs.return_value = fs
            fs_conn.cursor.return_value._clean_path.side_effect = FileSystemCursor._clean_path

            raised = False
            try:
                handler._promote_file_to_dataset_dir("s3a://bucket/orders.csv", fs_conn)
            except OSError:
                raised = True

            self.assertTrue(
                raised or "bucket/orders.csv" in fs.files,
                msg=f"Original file silently lost during failed promotion: {fs.files}",
            )

    def test_write_via_pandas_strips_scheme_before_delegating_to_fs_cursor(self):
        handler = _DummySparkFileHandler()
        dummy_pdf = MagicMock(name="pdf")
        dummy_df = MagicMock()
        dummy_df.columns = ["id"]
        dummy_df.drop.return_value = dummy_df

        for raw_path, expected in (
            ("hdfs:///data/out.xlsx", "/data/out.xlsx"),
            ("s3a://bucket/out.xlsx", "bucket/out.xlsx"),
        ):
            with self.subTest(file_path=raw_path):
                fs_conn = MagicMock()
                fs_cursor = MagicMock()
                fs_conn.cursor.return_value = fs_cursor
                with patch.object(DataFrameConverter, "to_pandas", return_value=dummy_pdf):
                    handler._write_via_pandas(dummy_df, raw_path, FileOptions(), "_metadata_", fs_conn=fs_conn)
                fs_cursor._write_single_file.assert_called_once()
                self.assertEqual(fs_cursor._write_single_file.call_args.args[1], expected)

    def test_read_clean_path_expr_strips_uppercase_hdfs_scheme_and_authority(self):
        handler = _DummySparkFileHandler()
        spark = MagicMock()
        result_df = MagicMock()
        result_df.columns = [
            "id",
            "_metadata_file_path",
            "_metadata_file_name",
            "_metadata_file_size",
            "_metadata_file_modification_time",
        ]
        result_df.select.return_value = result_df
        captured = {}
        result_df.selectExpr.side_effect = lambda *exprs: captured.setdefault("exprs", exprs) or result_df

        reader = MagicMock()
        reader.option.return_value = reader
        reader.schema.return_value = reader
        reader.load.return_value = result_df
        spark.read.format.return_value = reader

        req = FileRequest(operation="read", file_path="/data/a.csv")
        handler.read(spark, {"/data/a.csv": {}}, req, "_metadata_", "hdfs", fs_conn=None)

        path_expr = next(e for e in captured["exprs"] if "_metadata_file_path" in e and "CASE" in e)
        case_insensitive = (
            "lower(" in path_expr.lower()
            or "ilike" in path_expr.lower()
            or "(?i)" in path_expr
        )
        self.assertTrue(
            case_insensitive,
            msg=f"clean_path_expr is case-sensitive for hdfs://: {path_expr}",
        )

    def test_read_native_format_passes_schemeless_paths_to_fs_cursor_schema_inference_and_handles_metadata_only_schema(self):
        handler = _DummySparkFileHandler()

        with self.subTest(case="schemeless_paths_passed_to_infer_unified_schema"):
            spark = MagicMock()
            result_df = MagicMock()
            result_df.columns = [
                "id",
                "_metadata_file_path",
                "_metadata_file_name",
                "_metadata_file_size",
                "_metadata_file_modification_time",
            ]
            result_df.select.return_value = result_df
            result_df.selectExpr.return_value = result_df

            reader = MagicMock()
            reader.option.return_value = reader
            reader.schema.return_value = reader
            reader.load.return_value = result_df
            spark.read.format.return_value = reader

            captured = {}
            fs_conn = MagicMock()
            fs_cursor = MagicMock()

            def _infer(files, req):
                captured["files"] = files
                return pd.DataFrame()

            fs_cursor._infer_unified_schema.side_effect = _infer
            fs_conn.cursor.return_value = fs_cursor

            req = FileRequest(operation="read", file_path="/data/a.csv")
            handler.read(spark, {"/data/a.csv": {}}, req, "_metadata_", "hdfs", fs_conn=fs_conn)

            for key in captured["files"]:
                self.assertFalse(
                    key.startswith("hdfs://"),
                    msg=f"Scheme-prefixed path passed to _infer_unified_schema: {key}",
                )

        with self.subTest(case="metadata_only_inferred_schema_falls_back_to_merge_schema"):
            spark = MagicMock()
            reader = MagicMock()
            reader.option.return_value = reader
            reader.schema.return_value = reader
            reader.load.return_value = MagicMock()
            spark.read.format.return_value = reader

            meta_only_pdf = pd.DataFrame(
                columns=[
                    "_metadata_file_path",
                    "_metadata_file_name",
                    "_metadata_file_size",
                    "_metadata_file_modification_time",
                ]
            )
            fs_conn = MagicMock()
            fs_conn.cursor.return_value._infer_unified_schema.return_value = meta_only_pdf

            spark_meta_df = MagicMock()
            spark_meta_df.columns = list(meta_only_pdf.columns)
            empty_data_df = MagicMock()
            empty_data_df.columns = []
            empty_data_df.schema = []
            spark_meta_df.drop.return_value = empty_data_df

            req = FileRequest(operation="read", file_path="/data/a.csv")
            with patch.object(DataFrameConverter, "to_spark", return_value=spark_meta_df):
                handler._read_native_format(
                    spark, "csv", {"/data/a.csv": {}}, ["/data/a.csv"], req, "_metadata_", fs_conn=fs_conn
                )

            reader.schema.assert_not_called()
            reader.option.assert_any_call("mergeSchema", "true")

    def test_resolve_compression_preserves_explicit_none_and_validates_empty_supported_codecs(self):
        with self.subTest(case="explicit_none"):
            self.assertEqual(
                BaseSparkFileHandler._resolve_compression(
                    FileOptions(compression_codec="none"), "out.orc", {"none", "snappy"}
                ),
                "none",
            )
        with self.subTest(case="explicit_uncompressed"):
            self.assertEqual(
                BaseSparkFileHandler._resolve_compression(
                    FileOptions(compression_codec="uncompressed"), "out.orc", {"none", "snappy"}
                ),
                "none",
            )
        with self.subTest(case="empty_supported_codecs_rejects_gzip"):
            with self.assertRaises(ValueError):
                BaseSparkFileHandler._resolve_compression(
                    FileOptions(compression_codec="gzip"), "out.csv", supported_codecs=set()
                )

    def test_factory_resolves_compound_compressed_extensions(self):
        if hasattr(SparkFileHandlerFactory, "get_handler_for_path"):
            csv_handler, csv_ext = SparkFileHandlerFactory.get_handler_for_path("data/orders.csv.gz")
            log_handler, log_ext = SparkFileHandlerFactory.get_handler_for_path("data/app.log.bz2")
            self.assertIsInstance(csv_handler, SparkCSVFileHandler)
            self.assertEqual(csv_ext, ".csv")
            self.assertIsInstance(log_handler, SparkTextFileHandler)
            self.assertEqual(log_ext, ".log")
        else:
            csv_handler = SparkFileHandlerFactory.get_handler(".csv.gz")
            self.assertIsInstance(csv_handler, SparkCSVFileHandler)

    def test_consolidate_paths_preserves_leading_slash_for_posix_root_files(self):
        paths = [f"/f{i}.csv" for i in range(11)]
        result = BaseSparkFileHandler._consolidate_paths(paths)
        for p in result:
            self.assertTrue(p.startswith("/"), msg=f"Dropped leading slash in POSIX root path: {p}")

    def test_promote_file_to_dataset_dir_handles_glob_chars_on_default_mv_fs_and_cleans_temp_dir_on_first_rename_failure(self):
        handler = _DummySparkFileHandler()

        with self.subTest(case="glob_chars_on_memory_fs"):
            bucket = f"promote_glob_{uuid.uuid4().hex}"
            raw_file = f"{bucket}/report[1].csv"
            fs = MemoryFileSystem()
            fs.pipe(raw_file, b"id\n1\n")
            fs_conn = MagicMock()
            fs_conn.get_fs.return_value = fs
            fs_conn.cursor.return_value._clean_path.side_effect = FileSystemCursor._clean_path
            try:
                handler._promote_file_to_dataset_dir(f"s3a://{raw_file}", fs_conn)
                self.assertFalse(fs.isfile(raw_file))
                promoted = [
                    k.lstrip("/")
                    for k in list(MemoryFileSystem.store.keys())
                    if k.lstrip("/").startswith(f"{raw_file}/")
                ]
                self.assertEqual(len(promoted), 1)
                self.assertTrue(promoted[0].endswith(".csv"))
                self.assertEqual(fs.cat_file(promoted[0]), b"id\n1\n")
            finally:
                for key in list(MemoryFileSystem.store.keys()):
                    if key.lstrip("/").startswith(f"{bucket}/") or key.lstrip("/") == bucket:
                        MemoryFileSystem.store.pop(key, None)

        with self.subTest(case="cleans_temp_dir_when_first_rename_fails"):
            class _FailFirstRenameFS(_StrictPosixFakeFS):
                def rename(self, src, dst):
                    raise OSError("first rename failed")

            fs = _FailFirstRenameFS({"/data/orders.csv": b"id\n1\n"}, dirs={"/", "/data"})
            fs_conn = MagicMock()
            fs_conn.get_fs.return_value = fs
            fs_conn.cursor.return_value._clean_path.side_effect = FileSystemCursor._clean_path

            with self.assertRaises(OSError):
                handler._promote_file_to_dataset_dir("hdfs:///data/orders.csv", fs_conn)

            leaked_tmp_dirs = [d for d in fs.dirs if "_legacy_tmp_" in d]
            self.assertEqual(leaked_tmp_dirs, [], msg=f"Leaked temp directories: {leaked_tmp_dirs}")

    def test_describe_strips_uri_schemes_before_calling_infer_unified_schema(self):
        handler = _DummySparkFileHandler()
        spark = MagicMock()
        req = FileRequest(operation="describe", file_path="book.xlsx")

        for fs_type, raw_path, scheme in (
            ("hdfs", "hdfs://namenode:8020/data/book.xlsx", "hdfs://"),
            ("s3", "s3a://bucket/book.xlsx", "s3a://"),
        ):
            with self.subTest(fs_type=fs_type):
                captured = {}
                fs_conn = MagicMock()
                fs_cursor = MagicMock()

                def _infer(files, request):
                    captured["files"] = files
                    return pd.DataFrame()

                fs_cursor._infer_unified_schema.side_effect = _infer
                fs_conn.cursor.return_value = fs_cursor

                handler.describe(spark, {raw_path: {}}, req, "_metadata_", fs_type, fs_conn=fs_conn)

                for key in captured["files"]:
                    self.assertFalse(
                        key.lower().startswith(scheme),
                        msg=f"Scheme-prefixed path passed to _infer_unified_schema: {key}",
                    )

    def test_factory_and_resolve_compression_reject_spark_unsupported_archive_extensions(self):
        supported = {"none", "gzip", "bzip2", "lz4", "snappy", "deflate"}
        for ext in (".zip", ".xz", ".lzma", ".tar"):
            with self.subTest(check="factory", ext=ext):
                handler, _ = SparkFileHandlerFactory.get_handler_for_path(f"data/orders.csv{ext}")
                self.assertIsNone(handler, msg=f"Expected unsupported archive '{ext}' to be rejected")

            with self.subTest(check="resolve_compression", ext=ext):
                with self.assertRaises(ValueError):
                    BaseSparkFileHandler._resolve_compression(None, f"out.csv{ext}", supported)

    def test_factory_get_handler_for_path_handles_trailing_slash_directory_paths(self):
        for path in ("s3a://bucket/orders.csv/", "s3a://bucket/orders.csv.gz/"):
            with self.subTest(path=path):
                handler, ext = SparkFileHandlerFactory.get_handler_for_path(path)
                self.assertIsInstance(handler, SparkCSVFileHandler)
                self.assertEqual(ext, ".csv")

    def test_promote_file_to_dataset_dir_handles_trailing_slash_on_single_file_path(self):
        handler = _DummySparkFileHandler()

        with self.subTest(case="strict_posix_fs"):
            fs = _StrictPosixFakeFS({"/data/orders.csv": b"id\n1\n"}, dirs={"/", "/data"})
            fs_conn = MagicMock()
            fs_conn.get_fs.return_value = fs
            fs_conn.cursor.return_value._clean_path.side_effect = FileSystemCursor._clean_path

            handler._promote_file_to_dataset_dir("hdfs:///data/orders.csv/", fs_conn)

            self.assertNotIn("/data/orders.csv", fs.files)
            promoted = [k for k in fs.files if k.startswith("/data/orders.csv/")]
            self.assertEqual(len(promoted), 1)
            self.assertTrue(promoted[0].endswith(".csv"), msg=f"Lost extension: {promoted[0]}")
            self.assertEqual(fs.files[promoted[0]], b"id\n1\n")
            self.assertEqual([d for d in fs.dirs if "_legacy_tmp_" in d], [])

        with self.subTest(case="memory_fs"):
            bucket = f"promote_slash_{uuid.uuid4().hex}"
            raw_file = f"{bucket}/orders.csv"
            fs = MemoryFileSystem()
            fs.pipe(raw_file, b"id\n1\n")
            fs_conn = MagicMock()
            fs_conn.get_fs.return_value = fs
            fs_conn.cursor.return_value._clean_path.side_effect = FileSystemCursor._clean_path
            try:
                handler._promote_file_to_dataset_dir(f"s3a://{raw_file}/", fs_conn)
                self.assertFalse(fs.isfile(raw_file))
                promoted = [
                    k.lstrip("/")
                    for k in list(MemoryFileSystem.store.keys())
                    if k.lstrip("/").startswith(f"{raw_file}/")
                ]
                self.assertEqual(len(promoted), 1)
                self.assertTrue(promoted[0].endswith(".csv"), msg=f"Lost extension: {promoted[0]}")
                self.assertEqual(fs.cat_file(promoted[0]), b"id\n1\n")
            finally:
                for key in list(MemoryFileSystem.store.keys()):
                    if key.lstrip("/").startswith(f"{bucket}/") or key.lstrip("/") == bucket:
                        MemoryFileSystem.store.pop(key, None)
                for pdir in list(MemoryFileSystem.pseudo_dirs):
                    if pdir.lstrip("/").startswith(f"{bucket}/") or pdir.lstrip("/") == bucket:
                        MemoryFileSystem.pseudo_dirs.remove(pdir)

    def test_promote_file_to_dataset_dir_cleans_temp_dir_when_parent_contains_glob_chars(self):
        handler = _DummySparkFileHandler()
        bucket = f"promote_parent_glob_{uuid.uuid4().hex}"
        parent = f"{bucket}/dir[1]"
        raw_file = f"{parent}/orders.csv"
        fs = MemoryFileSystem()
        fs.pipe(raw_file, b"id\n1\n")
        fs_conn = MagicMock()
        fs_conn.get_fs.return_value = fs
        fs_conn.cursor.return_value._clean_path.side_effect = FileSystemCursor._clean_path
        try:
            handler._promote_file_to_dataset_dir(f"s3a://{raw_file}", fs_conn)
            entries = fs.ls(parent, detail=False)
            leaked = [e for e in entries if "_legacy_tmp_" in e]
            self.assertEqual(leaked, [], msg=f"Leaked temp directory: {leaked}")
        finally:
            for key in list(MemoryFileSystem.store.keys()):
                if key.lstrip("/").startswith(f"{bucket}/") or key.lstrip("/") == bucket:
                    MemoryFileSystem.store.pop(key, None)
            for pdir in list(MemoryFileSystem.pseudo_dirs):
                if pdir.lstrip("/").startswith(f"{bucket}/") or pdir.lstrip("/") == bucket:
                    MemoryFileSystem.pseudo_dirs.remove(pdir)

    def test_consolidate_paths_isolates_filenames_containing_backslash(self):
        paths = [f"s3a://bucket/dir/f{i}.csv" for i in range(10)] + [
            "s3a://bucket/dir/weird\\name.csv",
            "s3a://bucket/dir/trailing\\",
        ]
        result = BaseSparkFileHandler._consolidate_paths(paths)

        self.assertIn("s3a://bucket/dir/weird\\name.csv", result)
        self.assertIn("s3a://bucket/dir/trailing\\", result)
        for p in result:
            if "{" in p and "}" in p and "," in p:
                self.assertNotIn("weird\\name.csv", p)
                self.assertNotIn("trailing\\", p)

    def test_read_via_pandas_preserves_data_columns_for_header_only_empty_files(self):
        handler = _DummySparkFileHandler()
        spark = MagicMock()

        def _create_empty_df(rows, schema=""):
            cols = [part.strip().split()[0] for part in str(schema).split(",") if part.strip()]
            empty_df = MagicMock()
            empty_df.columns = cols
            return empty_df

        spark.createDataFrame.side_effect = _create_empty_df

        schema_pdf = pd.DataFrame(
            columns=[
                "id",
                "name",
                "_metadata_excel_sheet_name",
                "_metadata_file_row_number",
                "_metadata_file_path",
                "_metadata_file_name",
                "_metadata_file_size",
                "_metadata_file_modification_time",
            ]
        )
        fs_conn = MagicMock()
        fs_cursor = MagicMock()
        fs_cursor._generate_read_chunks.return_value = iter([])
        fs_cursor._infer_unified_schema.return_value = schema_pdf
        fs_conn.cursor.return_value = fs_cursor

        def _to_spark(pdf, sp):
            sdf = MagicMock()
            sdf.columns = list(pdf.columns)
            return sdf

        req = FileRequest(operation="read", file_path="bucket/empty.xlsx")
        with patch.object(DataFrameConverter, "to_spark", side_effect=_to_spark):
            res = handler._read_via_pandas(
                spark, {"bucket/empty.xlsx": {"size": 100}}, req, "_metadata_", fs_conn=fs_conn
            )

        self.assertIn("id", res.columns)
        self.assertIn("name", res.columns)

    def test_promote_file_to_dataset_dir_propagates_non_not_found_oserror_on_info(self):
        handler = _DummySparkFileHandler()
        for exc in (
            PermissionError("Access denied"),
            OSError("S3 503 Service Unavailable"),
        ):
            with self.subTest(error=type(exc).__name__):
                fs = MagicMock()
                fs.info.side_effect = exc
                fs_conn = MagicMock()
                fs_conn.get_fs.return_value = fs
                fs_conn.cursor.return_value._clean_path.side_effect = FileSystemCursor._clean_path

                with self.assertRaises(type(exc)):
                    handler._promote_file_to_dataset_dir("s3a://bucket/orders.csv", fs_conn)

    def test_promote_file_to_dataset_dir_preserves_staged_file_when_rollback_restore_fails(self):
        class _FailSecondAndRestoreRenameFS(_StrictPosixFakeFS):
            def __init__(self, files, dirs=None):
                super().__init__(files, dirs=dirs)
                self.rename_calls = 0

            def rename(self, src, dst):
                self.rename_calls += 1
                if self.rename_calls == 2:
                    raise OSError("second rename failed")
                if self.rename_calls == 3:
                    raise OSError("restore failed")
                return super().rename(src, dst)

        handler = _DummySparkFileHandler()
        fs = _FailSecondAndRestoreRenameFS({"/data/orders.csv": b"id\n1\n"}, dirs={"/", "/data"})
        fs_conn = MagicMock()
        fs_conn.get_fs.return_value = fs
        fs_conn.cursor.return_value._clean_path.side_effect = FileSystemCursor._clean_path

        with self.assertRaises(OSError):
            handler._promote_file_to_dataset_dir("hdfs:///data/orders.csv", fs_conn)

        self.assertIn(
            b"id\n1\n",
            fs.files.values(),
            msg=f"Original staged file was permanently deleted after failed rollback: {fs.files}",
        )

    def test_promote_file_to_dataset_dir_skips_makedirs_on_object_store_fs(self):
        class _ObjectStoreWithMakedirsFS(_RelaxedObjectFakeFS):
            protocol = ("s3", "s3a")

            def __init__(self, files):
                super().__init__(files)
                self.makedirs_calls = []

            def makedirs(self, path, exist_ok=True):
                self.makedirs_calls.append(path)
                raise PermissionError("s3:CreateBucket denied")

        handler = _DummySparkFileHandler()
        fs = _ObjectStoreWithMakedirsFS({"bucket/orders.csv": b"id\n1\n"})
        fs_conn = MagicMock()
        fs_conn.get_fs.return_value = fs
        fs_conn.cursor.return_value._clean_path.side_effect = FileSystemCursor._clean_path

        handler._promote_file_to_dataset_dir("s3a://bucket/orders.csv", fs_conn)

        self.assertEqual(fs.makedirs_calls, [], msg=f"Unexpected makedirs calls on S3 FS: {fs.makedirs_calls}")
        promoted = [k for k in fs.files if k.startswith("bucket/orders.csv/")]
        self.assertEqual(len(promoted), 1)
        self.assertEqual(fs.files[promoted[0]], b"id\n1\n")

    def test_consolidate_paths_does_not_brace_group_paths_with_special_chars_in_parent_dir(self):
        for parent_dir in ("dir{1", "dir{a,b}", "dir[1]", "dir,2026"):
            with self.subTest(parent_dir=parent_dir):
                paths = [f"s3a://bucket/{parent_dir}/f{i}.csv" for i in range(11)]
                result = BaseSparkFileHandler._consolidate_paths(paths)
                for p in result:
                    self.assertIn(
                        p,
                        paths,
                        msg=f"Introduced brace grouping under special-char parent '{parent_dir}': {p}",
                    )

    def test_custom_metadata_prefix_is_respected_in_pandas_paths_and_native_schema_inference(self):
        class _FakeSparkDF:
            def __init__(self, columns):
                self.columns = list(columns)

            @property
            def schema(self):
                return list(self.columns)

            def drop(self, *cols):
                drop_set = set(cols)
                return _FakeSparkDF([c for c in self.columns if c not in drop_set])

            def select(self, *cols):
                if "_metadata" in cols:
                    raise Exception("no _metadata")
                return self

            def withColumnRenamed(self, existing, new):
                return _FakeSparkDF([new if c == existing else c for c in self.columns])

            def toDF(self, *cols):
                return _FakeSparkDF(list(cols))

            def selectExpr(self, *exprs):
                new_cols = []
                for expr in exprs:
                    if " AS " in expr:
                        alias = expr.rsplit(" AS ", 1)[1].strip().strip("`").replace("``", "`")
                        new_cols.append(alias)
                    else:
                        new_cols.append(expr.strip().strip("`").replace("``", "`"))
                return _FakeSparkDF(new_cols)

        handler = _DummySparkFileHandler()

        with self.subTest(case="write_via_pandas_drops_custom_metadata_prefix"):
            df = _FakeSparkDF(["id", "_custom_file_path", "_custom_file_name"])
            fs_conn = MagicMock()
            fs_cursor = MagicMock()
            fs_conn.cursor.return_value = fs_cursor
            with patch.object(
                DataFrameConverter,
                "to_pandas",
                side_effect=lambda sdf: pd.DataFrame({c: [1] for c in sdf.columns}),
            ):
                handler._write_via_pandas(df, "s3a://bucket/out.xlsx", FileOptions(), "_custom_", fs_conn=fs_conn)

            written_pdf = fs_cursor._write_single_file.call_args.args[0]
            self.assertEqual(list(written_pdf.columns), ["id"])

        with self.subTest(case="append_via_pandas_drops_custom_metadata_prefix"):
            df = _FakeSparkDF(["id", "_custom_file_path", "_custom_file_name"])
            fs_conn = MagicMock()
            fs_cursor = MagicMock()
            fs_conn.cursor.return_value = fs_cursor
            with patch.object(
                DataFrameConverter,
                "to_pandas",
                side_effect=lambda sdf: pd.DataFrame({c: [1] for c in sdf.columns}),
            ):
                handler._append_via_pandas(df, "s3a://bucket/out.xlsx", FileOptions(), "_custom_", fs_conn=fs_conn)

            appended_pdf = fs_cursor._append_single_file.call_args.args[0]
            self.assertEqual(list(appended_pdf.columns), ["id"])

        with self.subTest(case="read_native_format_excludes_fs_cursor_metadata_columns_from_expected_schema"):
            spark = MagicMock()
            reader = MagicMock()
            reader.option.return_value = reader
            reader.schema.return_value = reader
            reader.load.return_value = MagicMock()
            spark.read.format.return_value = reader

            fs_conn = MagicMock()
            fs_cursor = MagicMock()
            fs_cursor.METADATA_COLUMN_PREFIX = "_metadata_"
            fs_cursor._infer_unified_schema.return_value = pd.DataFrame(
                {
                    "id": [1],
                    "_metadata_file_path": ["a.orc"],
                    "_metadata_file_name": ["a.orc"],
                    "_metadata_file_size": [10],
                    "_metadata_file_modification_time": [None],
                }
            )
            fs_conn.cursor.return_value = fs_cursor
            req = FileRequest(operation="read", file_path="s3a://bucket/a.orc")

            with patch.object(
                DataFrameConverter,
                "to_spark",
                side_effect=lambda pdf, sp: _FakeSparkDF(list(pdf.columns)),
            ):
                handler._read_native_format(
                    spark,
                    "orc",
                    {"s3a://bucket/a.orc": {}},
                    ["s3a://bucket/a.orc"],
                    req,
                    "_custom_",
                    fs_conn=fs_conn,
                )

            reader.schema.assert_called_once()
            passed_schema = reader.schema.call_args.args[0]
            self.assertIn("id", passed_schema)
            self.assertFalse(
                any(c.startswith("_metadata_") for c in passed_schema),
                msg=f"Metadata columns leaked into reader.schema(): {passed_schema}",
            )

        with self.subTest(case="read_via_pandas_produces_custom_metadata_prefix_columns"):
            spark = MagicMock()
            fs_conn = MagicMock()
            fs_cursor = MagicMock()
            fs_cursor.METADATA_COLUMN_PREFIX = "_metadata_"
            fs_cursor._generate_read_chunks.return_value = iter(
                [
                    pd.DataFrame(
                        {
                            "id": [1],
                            "_metadata_file_path": ["a.xlsx"],
                            "_metadata_file_name": ["a.xlsx"],
                            "_metadata_file_size": [10],
                            "_metadata_file_modification_time": ["2026-01-01T00:00:00Z"],
                        }
                    )
                ]
            )
            fs_conn.cursor.return_value = fs_cursor
            req = FileRequest(operation="read", file_path="a.xlsx")

            with patch.object(
                DataFrameConverter,
                "to_spark",
                side_effect=lambda pdf, sp: _FakeSparkDF(list(pdf.columns)),
            ):
                res = handler.read(spark, {"a.xlsx": {}}, req, "_custom_", "local", fs_conn=fs_conn)

            for suffix in ("file_path", "file_name", "file_size", "file_modification_time"):
                self.assertIn(f"_custom_{suffix}", res.columns)

    def test_write_native_format_does_not_promote_single_file_when_configure_writer_fails(self):
        handler = SparkCSVFileHandler()
        bucket = f"promote_before_validate_{uuid.uuid4().hex}"
        raw_file = f"{bucket}/orders.csv"
        fs = MemoryFileSystem()
        fs.pipe(raw_file, b"id\n1\n")
        fs_conn = MagicMock()
        fs_conn.get_fs.return_value = fs
        fs_conn.cursor.return_value._clean_path.side_effect = FileSystemCursor._clean_path

        writer = MagicMock()
        writer.format.return_value = writer
        writer.mode.return_value = writer
        writer.option.return_value = writer

        df = MagicMock()
        df.columns = ["id"]
        df.drop.return_value = df
        df.write = writer

        try:
            with self.assertRaises(ValueError):
                handler.append(
                    MagicMock(),
                    df,
                    f"s3a://{raw_file}",
                    FileOptions(compression_codec="zstd"),
                    "_metadata_",
                    "s3",
                    fs_conn=fs_conn,
                )

            self.assertTrue(
                fs.isfile(raw_file),
                msg=f"Single file was prematurely promoted to a directory before writer validation: {list(MemoryFileSystem.store.keys())}",
            )
            self.assertEqual(fs.cat_file(raw_file), b"id\n1\n")
            promoted = [
                k.lstrip("/")
                for k in list(MemoryFileSystem.store.keys())
                if k.lstrip("/").startswith(f"{raw_file}/")
            ]
            self.assertEqual(promoted, [], msg=f"Unexpected promoted part files: {promoted}")
        finally:
            for key in list(MemoryFileSystem.store.keys()):
                if key.lstrip("/").startswith(f"{bucket}/") or key.lstrip("/") == bucket:
                    MemoryFileSystem.store.pop(key, None)
            for pdir in list(MemoryFileSystem.pseudo_dirs):
                if pdir.lstrip("/").startswith(f"{bucket}/") or pdir.lstrip("/") == bucket:
                    MemoryFileSystem.pseudo_dirs.remove(pdir)

    def test_read_via_pandas_preserves_int64_precision_across_chunks_with_disjoint_columns(self):
        class _UnionFakeSparkDF:
            def __init__(self, columns):
                self.columns = list(columns)

            def unionByName(self, other, allowMissingColumns=True):
                merged = list(self.columns)
                for col in other.columns:
                    if col not in merged:
                        merged.append(col)
                return _UnionFakeSparkDF(merged)

            def withColumnRenamed(self, old, new):
                return _UnionFakeSparkDF([new if c == old else c for c in self.columns])

        handler = _DummySparkFileHandler()
        spark = MagicMock()
        chunk1 = pd.DataFrame(
            {
                "id": pd.Series([9007199254740993], dtype="int64"),
                "_metadata_file_path": ["a.xlsx"],
                "_metadata_file_name": ["a.xlsx"],
                "_metadata_file_size": [10],
                "_metadata_file_modification_time": [None],
            }
        )
        chunk2 = pd.DataFrame(
            {
                "other": pd.Series([1], dtype="int64"),
                "_metadata_file_path": ["b.xlsx"],
                "_metadata_file_name": ["b.xlsx"],
                "_metadata_file_size": [10],
                "_metadata_file_modification_time": [None],
            }
        )

        fs_conn = MagicMock()
        fs_cursor = MagicMock()
        fs_cursor.METADATA_COLUMN_PREFIX = "_metadata_"
        fs_cursor._generate_read_chunks.return_value = iter([chunk1, chunk2])
        fs_conn.cursor.return_value = fs_cursor

        captured_pdfs = []

        def _capture_to_spark(pdf, sp):
            captured_pdfs.append(pdf.copy())
            return _UnionFakeSparkDF(list(pdf.columns))

        req = FileRequest(operation="read", file_path="bucket/*.xlsx")
        with patch.object(DataFrameConverter, "to_spark", side_effect=_capture_to_spark):
            handler._read_via_pandas(spark, {"a.xlsx": {}, "b.xlsx": {}}, req, "_metadata_", fs_conn=fs_conn)

        id_pdfs = [pdf for pdf in captured_pdfs if "id" in pdf.columns]
        self.assertTrue(id_pdfs, msg="Expected at least one DataFrame containing column 'id'")

        non_null_ids = []
        for pdf in id_pdfs:
            self.assertFalse(
                pd.api.types.is_float_dtype(pdf["id"].dtype),
                msg=f"Disjoint int64 column 'id' was upcast to float dtype: {pdf['id'].dtype}",
            )
            non_null_ids.extend(v for v in pdf["id"].tolist() if pd.notna(v))

        self.assertEqual([int(v) for v in non_null_ids], [9007199254740993])

    def test_read_describe_and_empty_metadata_df_standardize_file_modification_time_as_timestamp(self):
        class _TypedFakeSparkDF:
            def __init__(self, col_types):
                self.col_types = dict(col_types)
                self.columns = list(col_types.keys())

            def withColumnRenamed(self, old, new):
                updated = {
                    (new if k == old else k): v
                    for k, v in self.col_types.items()
                }
                return _TypedFakeSparkDF(updated)

            def selectExpr(self, *exprs):
                updated = {}
                for expr in exprs:
                    lower_expr = expr.lower()
                    if " as " in lower_expr:
                        idx = lower_expr.rfind(" as ")
                        raw_alias = expr[idx + 4:].strip().strip("`").replace("``", "`")
                        rhs = lower_expr[:idx]
                        if "as timestamp" in rhs:
                            updated[raw_alias] = "timestamp"
                        elif "date_format(" in rhs or "as string" in rhs:
                            updated[raw_alias] = "string"
                        else:
                            src_col = rhs.strip().strip("`").replace("``", "`")
                            updated[raw_alias] = self.col_types.get(src_col, "string")
                    else:
                        col_name = expr.strip().strip("`").replace("``", "`")
                        updated[col_name] = self.col_types.get(col_name, "string")
                return _TypedFakeSparkDF(updated)

            def withColumn(self, col_name, col_expr):
                updated = dict(self.col_types)
                updated[col_name] = "timestamp" if col_name.endswith("file_modification_time") else updated.get(col_name, "string")
                return _TypedFakeSparkDF(updated)

            def select(self, *cols):
                if "_metadata" in cols:
                    raise Exception("no _metadata")
                return self

        handler = _DummySparkFileHandler()

        with self.subTest(case="read_with_fs_conn"):
            spark = MagicMock()
            reader = MagicMock()
            reader.option.return_value = reader
            reader.schema.return_value = reader
            reader.load.return_value = _TypedFakeSparkDF(
                {
                    "id": "bigint",
                    "_metadata_file_path": "string",
                    "_metadata_file_name": "string",
                    "_metadata_file_size": "bigint",
                    "_metadata_file_modification_time": "string",
                }
            )
            spark.read.format.return_value = reader

            req = FileRequest(operation="read", file_path="s3a://bucket/book.xlsx")
            res = handler.read(spark, {"s3a://bucket/book.xlsx": {}}, req, "_metadata_", "s3", fs_conn=None)

            self.assertEqual(
                res.col_types.get("_metadata_file_modification_time"),
                "timestamp",
                msg=f"read() returned inconsistent type for _metadata_file_modification_time: {res.col_types}",
            )

        with self.subTest(case="describe_with_fs_conn"):
            spark = MagicMock()
            unified_schema_df = pd.DataFrame(
                {
                    "id": [1],
                    "_metadata_file_path": ["bucket/book.xlsx"],
                    "_metadata_file_name": ["book.xlsx"],
                    "_metadata_file_size": [42],
                    "_metadata_file_modification_time": [pd.Timestamp("2026-01-01T00:00:00Z")],
                }
            )
            fs_conn = MagicMock()
            fs_cursor = MagicMock()
            fs_cursor.METADATA_COLUMN_PREFIX = "_metadata_"
            fs_cursor._infer_unified_schema.return_value = unified_schema_df
            fs_conn.cursor.return_value = fs_cursor

            def _to_spark(pdf, sp):
                col_types = {}
                for col in pdf.columns:
                    dt = pdf[col].dtype
                    if pd.api.types.is_datetime64_any_dtype(dt):
                        col_types[col] = "timestamp"
                    elif pd.api.types.is_integer_dtype(dt):
                        col_types[col] = "bigint"
                    else:
                        col_types[col] = "string"
                return _TypedFakeSparkDF(col_types)

            req = FileRequest(operation="describe", file_path="s3a://bucket/book.xlsx")
            with patch.object(DataFrameConverter, "to_spark", side_effect=_to_spark):
                res = handler.describe(spark, {"s3a://bucket/book.xlsx": {}}, req, "_metadata_", "s3", fs_conn=fs_conn)

            self.assertEqual(
                res.col_types.get("_metadata_file_modification_time"),
                "timestamp",
                msg=f"describe() returned inconsistent type for _metadata_file_modification_time: {res.col_types}",
            )

        with self.subTest(case="create_empty_metadata_df"):
            spark = MagicMock()
            captured = {}
            spark.createDataFrame.side_effect = lambda rows, schema="": captured.setdefault("schema", schema)

            BaseSparkFileHandler.create_empty_metadata_df(spark, "_metadata_")

            schema = captured["schema"]
            if isinstance(schema, str):
                col_types = {}
                for part in schema.split(","):
                    tokens = part.strip().split()
                    if len(tokens) >= 2:
                        col_types[tokens[0]] = tokens[1].lower()
                mtime_type = col_types.get("_metadata_file_modification_time")
            else:
                mtime_type = next(
                    (f.dataType.simpleString().lower() for f in schema.fields if f.name == "_metadata_file_modification_time"),
                    None,
                )

            self.assertEqual(
                mtime_type,
                "timestamp",
                msg=f"create_empty_metadata_df() used '{mtime_type}' instead of 'timestamp' for _metadata_file_modification_time",
            )

    def test_read_native_format_escapes_literal_glob_chars_while_preserving_brace_groups(self):
        handler = _DummySparkFileHandler()

        with self.subTest(case="single_literal_bracket_path"):
            spark = MagicMock()
            reader = MagicMock()
            reader.option.return_value = reader
            reader.schema.return_value = reader
            reader.load.return_value = MagicMock()
            spark.read.format.return_value = reader

            raw_path = "s3a://bucket/special/report[1].csv"
            req = FileRequest(operation="read", file_path=raw_path)
            handler._read_native_format(
                spark, "csv", {raw_path: {}}, [raw_path], req, "_metadata_", fs_conn=None
            )
            reader.load.assert_called_once_with(["s3a://bucket/special/report\\[1\\].csv"])

        with self.subTest(case="synthetic_brace_group_preserved_and_literal_brace_path_escaped"):
            spark = MagicMock()
            reader = MagicMock()
            reader.option.return_value = reader
            reader.schema.return_value = reader
            reader.load.return_value = MagicMock()
            spark.read.format.return_value = reader

            normal_paths = [f"s3a://bucket/dir/f{i}.csv" for i in range(10)]
            literal_brace = "s3a://bucket/dir/report{1}.csv"
            files = {p: {} for p in normal_paths + [literal_brace]}
            consolidated = handler._consolidate_paths(list(files.keys()))
            req = FileRequest(operation="read", file_path="s3a://bucket/dir")
            handler._read_native_format(
                spark, "csv", files, consolidated, req, "_metadata_", fs_conn=None
            )
            loaded = reader.load.call_args.args[0]
            self.assertIn("s3a://bucket/dir/report\\{1\\}.csv", loaded)
            self.assertTrue(
                any(p.startswith("s3a://bucket/dir/{") and p.endswith("}") for p in loaded),
                msg=f"Expected unescaped synthetic brace group in {loaded}",
            )


if __name__ == "__main__":
    unittest.main()
