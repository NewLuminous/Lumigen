import datetime
import json
import posixpath
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd
from pyspark.sql.utils import QueryExecutionException

from engines.fs.clients import HDFSConnection, S3Connection
from engines.fs.cursor import FileSystemCursor
from engines.fs.request_parser import FileOptions, FileRequest, RequestParseError
from engines.spark.cursors import SparkStreamToBatchCursor
from engines.spark.errors import NotSupportedError, ProgrammingError
from engines.spark.file_handlers.csv import SparkCSVFileHandler
from engines.spark.spark_fs import SparkFileSystemConnection, SparkFileSystemCursor, connection
from utils.dataset import DataFrameConverter


def _make_query_execution_exception(desc: str = "corrupt file") -> QueryExecutionException:
    exc = QueryExecutionException.__new__(QueryExecutionException)
    exc.desc = desc
    exc.stackTrace = "trace"
    exc.cause = None
    exc._origin = None
    return exc


class _FakeLiteralFS:
    """Minimal fsspec-like HDFS backend containing a literal filename with glob characters."""

    protocol = "hdfs"

    def __init__(self, files):
        self._files = dict(files)

    def ls(self, path, detail=True):
        norm = path.rstrip("/") or "/"
        if norm in self._files:
            info = {"name": norm, "type": "file", "size": len(self._files[norm])}
            return [info] if detail else [norm]
        prefix = norm if norm == "/" else norm + "/"
        entries = {}
        for fpath, data in self._files.items():
            if fpath.startswith(prefix):
                rel = fpath[len(prefix):]
                first = rel.split("/", 1)[0]
                child = prefix + first
                if "/" in rel:
                    entries[child] = {"name": child, "type": "directory", "size": 0}
                else:
                    entries[child] = {"name": child, "type": "file", "size": len(data)}
        if not entries:
            raise FileNotFoundError(path)
        return list(entries.values()) if detail else list(entries.keys())

    def info(self, path):
        norm = path.rstrip("/") or "/"
        if norm in self._files:
            return {"name": norm, "type": "file", "size": len(self._files[norm])}
        prefix = norm if norm == "/" else norm + "/"
        if any(fp.startswith(prefix) for fp in self._files):
            return {"name": norm, "type": "directory", "size": 0}
        raise FileNotFoundError(path)

    def walk(self, root, maxdepth=None, detail=True):
        root_norm = root.rstrip("/") or "/"
        prefix = root_norm if root_norm == "/" else root_norm + "/"
        dirs = {}
        files = {}
        for fpath, data in self._files.items():
            if not fpath.startswith(prefix):
                continue
            rel = fpath[len(prefix):]
            if "/" in rel:
                first = rel.split("/", 1)[0]
                child = prefix + first
                dirs[first] = {"name": child, "type": "directory", "size": 0}
            else:
                files[rel] = {"name": fpath, "type": "file", "size": len(data)}
        if detail:
            yield (root_norm, dirs, files)
        else:
            yield (root_norm, list(dirs.keys()), list(files.keys()))


def _make_mock_spark_for_conn():
    hadoop_conf_dict = {}
    spark_conf_dict = {}

    hadoop_conf = MagicMock()
    hadoop_conf.set.side_effect = lambda k, v: hadoop_conf_dict.__setitem__(k, v)
    hadoop_conf.get.side_effect = lambda k, default=None: hadoop_conf_dict.get(k, default)
    hadoop_conf.unset.side_effect = lambda k: hadoop_conf_dict.pop(k, None)

    spark = MagicMock()
    spark.sparkContext._jsc.hadoopConfiguration.return_value = hadoop_conf
    spark.conf.set.side_effect = lambda k, v: spark_conf_dict.__setitem__(k, v)
    spark.conf.get.side_effect = lambda k, default=None: spark_conf_dict.get(k, default)
    spark.conf.unset.side_effect = lambda k: spark_conf_dict.pop(k, None)
    spark.sparkContext._jvm = MagicMock()
    return spark, hadoop_conf_dict, spark_conf_dict


def _make_cursor(fs_conn=None, fs_type="s3"):
    spark = MagicMock()
    if fs_conn is None:
        fs_conn = MagicMock()
        fs_cursor = MagicMock()
        fs_cursor.METADATA_COLUMN_PREFIX = "_metadata_"
        fs_cursor._clean_path.side_effect = FileSystemCursor._clean_path
        fs_conn.cursor.return_value = fs_cursor
    return SparkFileSystemCursor(spark, fs_type, fs_conn), spark, fs_conn


class TestSparkFileSystem(unittest.TestCase):
    def test_execute_streaming_write_returns_without_falling_through_to_batch_write(self):
        cursor, _, _ = _make_cursor(fs_type="s3")
        streaming_df = MagicMock()
        streaming_df.isStreaming = True
        request = json.dumps({"operation": "write", "file_path": "s3a://bucket/out.csv"})

        with patch.object(SparkStreamToBatchCursor, "execute", return_value=None) as mock_super, \
                patch.object(cursor, "_write_single_file") as mock_write:
            cursor.execute(request, df=streaming_df)

        mock_super.assert_called_once()
        mock_write.assert_not_called()

    def test_execute_rejects_parameters_with_not_supported_error(self):
        cursor, _, _ = _make_cursor(fs_type="hdfs")
        request = json.dumps({"operation": "read", "file_path": "/data/a.csv"})

        with self.assertRaises(NotSupportedError):
            cursor.execute(request, parameters=[1])

    def test_read_write_append_support_compound_compressed_extensions(self):
        with self.subTest(operation="dispatch_read"):
            cursor, _, _ = _make_cursor(fs_type="s3")
            sentinel_df = MagicMock(name="csv_gz_df")
            req = FileRequest(operation="read", file_path="bucket/orders.csv.gz")
            with patch.object(SparkCSVFileHandler, "read", return_value=sentinel_df):
                result = cursor._dispatch_to_handlers({"bucket/orders.csv.gz": {}}, req, "read")
            self.assertIs(result, sentinel_df)

        with self.subTest(operation="write"):
            cursor, _, _ = _make_cursor(fs_type="s3")
            batch_df = MagicMock()
            with patch.object(SparkCSVFileHandler, "write") as mock_write:
                cursor._write_single_file(batch_df, "bucket/orders.csv.gz", FileOptions())
            mock_write.assert_called_once()

        with self.subTest(operation="append"):
            cursor, _, fs_conn = _make_cursor(fs_type="s3")
            fs_conn.cursor.return_value._lazy_glob.return_value = iter([("bucket/orders.csv.gz", {})])
            batch_df = MagicMock()
            with patch.object(SparkCSVFileHandler, "append") as mock_append:
                cursor._append_single_file(batch_df, "bucket/orders.csv.gz", FileOptions())
            mock_append.assert_called_once()

    def test_read_describe_and_append_treat_literal_file_path_with_glob_chars_as_non_pattern(self):
        literal_path = "/data/report[1].csv"
        fake_fs = _FakeLiteralFS({literal_path: b"id,name\n1,alice\n"})

        with self.subTest(operation="read"):
            fs_conn = MagicMock()
            fs_conn.cursor.return_value = FileSystemCursor(fake_fs)
            cursor, _, _ = _make_cursor(fs_conn=fs_conn, fs_type="hdfs")
            captured = {}

            def _capture_read(files, request):
                captured["files"] = files
                return MagicMock()

            with patch.object(cursor, "_read_files", side_effect=_capture_read):
                cursor.execute(json.dumps({"operation": "read", "file_path": literal_path}))
            self.assertIn(literal_path, captured["files"])

        with self.subTest(operation="describe"):
            fs_conn = MagicMock()
            fs_conn.cursor.return_value = FileSystemCursor(fake_fs)
            cursor, _, _ = _make_cursor(fs_conn=fs_conn, fs_type="hdfs")
            captured = {}

            def _capture_describe(files, request):
                captured["files"] = files
                return MagicMock()

            with patch.object(cursor, "_describe_files", side_effect=_capture_describe):
                cursor.execute(json.dumps({"operation": "describe", "file_path": literal_path}))
            self.assertIn(literal_path, captured["files"])

        with self.subTest(operation="append"):
            fs_conn = MagicMock()
            fs_conn.cursor.return_value = FileSystemCursor(fake_fs)
            cursor, _, _ = _make_cursor(fs_conn=fs_conn, fs_type="hdfs")
            batch_df = MagicMock()
            batch_df.isStreaming = False

            with patch.object(cursor, "_write_single_file") as mock_write, \
                    patch.object(SparkCSVFileHandler, "append") as mock_append:
                cursor.execute(json.dumps({"operation": "append", "file_path": literal_path}), df=batch_df)
            mock_append.assert_called_once()
            mock_write.assert_not_called()

    def test_dispatch_to_handlers_ignores_pyspark_query_execution_exception_when_ignore_corrupt_files(self):
        cursor, _, _ = _make_cursor(fs_type="s3")
        req = FileRequest(
            operation="read",
            file_path="bucket/bad.csv",
            options=FileOptions(ignore_corrupt_files=True),
        )
        with patch.object(SparkCSVFileHandler, "read", side_effect=_make_query_execution_exception("Corrupt CSV")):
            result = cursor._dispatch_to_handlers({"bucket/bad.csv": {}}, req, "read")
        self.assertIsNone(result)

    def test_connection_accepts_catalog_kwarg_passed_by_spark_fs_configurator(self):
        spark, _, _ = _make_mock_spark_for_conn()
        conn = connection(spark, "s3", lambda: S3Connection(), catalog="my_cat")
        self.assertEqual(conn.catalog, "my_cat")

    def test_s3_connection_configures_client_config_endpoint_token_profile_and_aws_path_style(self):
        with self.subTest(case="endpoint_from_client_config"):
            spark, hadoop_conf, _ = _make_mock_spark_for_conn()
            s3_conn = S3Connection(endpoint_url=None, client_config={"endpoint_url": "http://minio:9000"})
            SparkFileSystemConnection(spark, "s3", lambda: s3_conn)
            self.assertEqual(hadoop_conf.get("fs.s3a.endpoint"), "http://minio:9000")
            self.assertEqual(hadoop_conf.get("fs.s3a.committer.name"), "file")

        with self.subTest(case="token_from_client_config"):
            spark, hadoop_conf, _ = _make_mock_spark_for_conn()
            s3_conn = S3Connection(
                s3_access_key_id=None,
                s3_secret_access_key=None,
                client_config={"token": "sts-tok"},
            )
            SparkFileSystemConnection(spark, "s3", lambda: s3_conn)
            self.assertEqual(
                hadoop_conf.get("fs.s3a.aws.credentials.provider"),
                "org.apache.hadoop.fs.s3a.TemporaryAWSCredentialsProvider",
            )
            self.assertEqual(hadoop_conf.get("fs.s3a.session.token"), "sts-tok")

        with self.subTest(case="profile_does_not_force_anonymous"):
            spark, hadoop_conf, _ = _make_mock_spark_for_conn()
            s3_conn = S3Connection(
                s3_access_key_id=None,
                s3_secret_access_key=None,
                client_config={"profile": "prod-profile"},
            )
            SparkFileSystemConnection(spark, "s3", lambda: s3_conn)
            self.assertNotEqual(
                hadoop_conf.get("fs.s3a.aws.credentials.provider"),
                "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider",
            )

        with self.subTest(case="aws_s3_does_not_force_path_style"):
            spark, hadoop_conf, _ = _make_mock_spark_for_conn()
            s3_conn = S3Connection(endpoint_url="https://s3.us-east-1.amazonaws.com")
            SparkFileSystemConnection(spark, "s3", lambda: s3_conn)
            self.assertNotEqual(hadoop_conf.get("fs.s3a.path.style.access"), "true")

    def test_connection_and_cursor_close_delegate_to_underlying_fs_resources(self):
        spark, _, _ = _make_mock_spark_for_conn()
        mock_fs_conn = MagicMock()
        mock_fs_cursor = MagicMock()
        mock_fs_conn.cursor.return_value = mock_fs_cursor

        conn = SparkFileSystemConnection(spark, "s3", lambda: mock_fs_conn)
        cursor = conn.cursor()
        cursor.close()
        conn.close()

        mock_fs_cursor.close.assert_called_once()
        mock_fs_conn.close.assert_called_once()

    def test_read_and_describe_support_spark_native_compressed_files_and_ignore_spark_unsupported_archives(self):
        with self.subTest(case="direct_read_csv_snappy"):
            fake_fs = _FakeLiteralFS({"/data/orders.csv.snappy": b"snappy-bytes"})
            fs_conn = MagicMock()
            fs_conn.cursor.return_value = FileSystemCursor(fake_fs)
            cursor, _, _ = _make_cursor(fs_conn=fs_conn, fs_type="hdfs")
            captured = {}

            def _capture_read(files, request):
                captured["files"] = files
                return MagicMock()

            with patch.object(cursor, "_read_files", side_effect=_capture_read):
                cursor.execute(json.dumps({"operation": "read", "file_path": "/data/orders.csv.snappy"}))
            self.assertIn("/data/orders.csv.snappy", captured["files"])

        with self.subTest(case="directory_read_csv_snappy_parts"):
            fake_fs = _FakeLiteralFS({
                "/data/orders/part-00000.csv.snappy": b"snappy-bytes",
                "/data/orders/part-00001.csv": b"id\n1\n",
            })
            fs_conn = MagicMock()
            fs_conn.cursor.return_value = FileSystemCursor(fake_fs)
            cursor, _, _ = _make_cursor(fs_conn=fs_conn, fs_type="hdfs")
            captured = {}

            def _capture_read(files, request):
                captured["files"] = files
                return MagicMock()

            with patch.object(cursor, "_read_files", side_effect=_capture_read):
                cursor.execute(json.dumps({"operation": "read", "file_path": "/data/orders"}))
            self.assertIn("/data/orders/part-00000.csv.snappy", captured["files"])

        with self.subTest(case="direct_describe_csv_lz4"):
            fake_fs = _FakeLiteralFS({"/data/orders.csv.lz4": b"lz4-bytes"})
            fs_conn = MagicMock()
            fs_conn.cursor.return_value = FileSystemCursor(fake_fs)
            cursor, _, _ = _make_cursor(fs_conn=fs_conn, fs_type="hdfs")
            captured = {}

            def _capture_describe(files, request):
                captured["files"] = files
                return MagicMock()

            with patch.object(cursor, "_describe_files", side_effect=_capture_describe):
                cursor.execute(json.dumps({"operation": "describe", "file_path": "/data/orders.csv.lz4"}))
            self.assertIn("/data/orders.csv.lz4", captured["files"])

        with self.subTest(case="directory_skips_spark_unsupported_csv_zst"):
            fake_fs = _FakeLiteralFS({
                "/data/mixed/a.csv": b"id\n1\n",
                "/data/mixed/b.csv.zst": b"zstd-bytes",
            })
            fs_conn = MagicMock()
            fs_conn.cursor.return_value = FileSystemCursor(fake_fs)
            cursor, _, _ = _make_cursor(fs_conn=fs_conn, fs_type="hdfs")

            with patch.object(SparkCSVFileHandler, "read", return_value=MagicMock()) as mock_read:
                cursor.execute(json.dumps({"operation": "read", "file_path": "/data/mixed"}))
            mock_read.assert_called_once()

    def test_append_to_existing_extensionless_dataset_directory_infers_handler_from_existing_files(self):
        fake_fs = _FakeLiteralFS({"/data/orders/part-00000.csv": b"id,name\n1,alice\n"})
        fs_conn = MagicMock()
        fs_conn.cursor.return_value = FileSystemCursor(fake_fs)
        cursor, _, _ = _make_cursor(fs_conn=fs_conn, fs_type="hdfs")
        batch_df = MagicMock()
        batch_df.isStreaming = False

        with patch.object(cursor, "_write_single_file") as mock_write, \
                patch.object(SparkCSVFileHandler, "append") as mock_append:
            cursor.execute(json.dumps({"operation": "append", "file_path": "/data/orders"}), df=batch_df)

        mock_append.assert_called_once()
        mock_write.assert_not_called()

    def test_s3_connection_does_not_force_anonymous_when_direct_s3a_credentials_in_client_config(self):
        with self.subTest(case="direct_access_and_secret_keys"):
            spark, hadoop_conf, _ = _make_mock_spark_for_conn()
            s3_conn = S3Connection(
                s3_access_key_id=None,
                s3_secret_access_key=None,
                client_config={
                    "fs.s3a.access.key": "direct-ak",
                    "fs.s3a.secret.key": "direct-sk",
                },
            )
            SparkFileSystemConnection(spark, "s3", lambda: s3_conn)
            self.assertNotEqual(
                hadoop_conf.get("fs.s3a.aws.credentials.provider"),
                "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider",
            )

        with self.subTest(case="direct_session_token"):
            spark, hadoop_conf, _ = _make_mock_spark_for_conn()
            s3_conn = S3Connection(
                s3_access_key_id=None,
                s3_secret_access_key=None,
                client_config={
                    "fs.s3a.access.key": "direct-ak",
                    "fs.s3a.secret.key": "direct-sk",
                    "fs.s3a.session.token": "direct-tok",
                },
            )
            SparkFileSystemConnection(spark, "s3", lambda: s3_conn)
            self.assertNotEqual(
                hadoop_conf.get("fs.s3a.aws.credentials.provider"),
                "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider",
            )

    def test_s3_connection_converts_boto3_timeout_seconds_to_hadoop_s3a_milliseconds(self):
        spark, hadoop_conf, _ = _make_mock_spark_for_conn()
        s3_conn = S3Connection(client_config={"connect_timeout": 10, "read_timeout": 30})
        SparkFileSystemConnection(spark, "s3", lambda: s3_conn)

        self.assertIn(hadoop_conf.get("fs.s3a.connection.establish.timeout"), ("10000", "10s"))
        self.assertIn(hadoop_conf.get("fs.s3a.connection.timeout"), ("30000", "30s"))

    def test_list_uses_spark_file_handler_factory_for_supported_extensions(self):
        fake_fs = _FakeLiteralFS({
            "/data/a.csv.snappy": b"snappy",
            "/data/b.csv.lz4": b"lz4",
            "/data/c.csv.zst": b"zst",
            "/data/d.csv": b"id\n1\n",
        })
        fs_conn = MagicMock()
        fs_conn.cursor.return_value = FileSystemCursor(fake_fs)
        cursor, spark, _ = _make_cursor(fs_conn=fs_conn, fs_type="hdfs")

        listed_paths = []

        def _capture_to_spark(pdf, sp):
            listed_paths.extend(list(pdf["file_path"]))
            return MagicMock()

        def _capture_create_df(rows, *args, **kwargs):
            listed_paths.extend(r[0] for r in rows)
            return MagicMock()

        spark.createDataFrame.side_effect = _capture_create_df
        with patch.object(DataFrameConverter, "to_spark", side_effect=_capture_to_spark):
            cursor.execute(json.dumps({"operation": "list", "file_path": "/data"}))

        self.assertIn("/data/a.csv.snappy", listed_paths)
        self.assertIn("/data/b.csv.lz4", listed_paths)
        self.assertIn("/data/d.csv", listed_paths)
        self.assertNotIn("/data/c.csv.zst", listed_paths)

    def test_append_to_extensionless_dataset_directory_preserves_inferred_tsv_and_compression(self):
        def _make_recording_df():
            recorded_opts = {}
            writer = MagicMock()
            writer.format.return_value = writer
            writer.mode.return_value = writer

            def _record_opt(key, val):
                recorded_opts[key] = val
                return writer

            writer.option.side_effect = _record_opt
            writer.save.return_value = None

            df = MagicMock()
            df.isStreaming = False
            df.columns = ["id", "name"]
            df.drop.return_value = df
            df.write = writer
            return df, recorded_opts

        with self.subTest(case="tsv_directory"):
            fake_fs = _FakeLiteralFS({"/data/orders/part-00000.tsv": b"id\tname\n1\talice\n"})
            fs_conn = MagicMock()
            fs_conn.get_fs.return_value = fake_fs
            fs_conn.cursor.return_value = FileSystemCursor(fake_fs)
            cursor, _, _ = _make_cursor(fs_conn=fs_conn, fs_type="hdfs")
            batch_df, recorded_opts = _make_recording_df()

            cursor.execute(json.dumps({"operation": "append", "file_path": "/data/orders"}), df=batch_df)

            self.assertEqual(recorded_opts.get("sep"), "\t")

        with self.subTest(case="compressed_csv_directory"):
            fake_fs = _FakeLiteralFS({"/data/orders/part-00000.csv.gz": b"gzbytes"})
            fs_conn = MagicMock()
            fs_conn.get_fs.return_value = fake_fs
            fs_conn.cursor.return_value = FileSystemCursor(fake_fs)
            cursor, _, _ = _make_cursor(fs_conn=fs_conn, fs_type="hdfs")
            batch_df, recorded_opts = _make_recording_df()

            cursor.execute(json.dumps({"operation": "append", "file_path": "/data/orders"}), df=batch_df)

            self.assertEqual(recorded_opts.get("compression"), "gzip")

    def test_s3_connection_does_not_misclassify_non_aws_endpoints_containing_amazonaws_substring(self):
        for ep in (
            "http://amazonaws.com.internal:9000",
            "http://minio.local:9000/amazonaws.com",
        ):
            with self.subTest(endpoint=ep):
                spark, hadoop_conf, _ = _make_mock_spark_for_conn()
                s3_conn = S3Connection(endpoint_url=ep)
                SparkFileSystemConnection(spark, "s3", lambda: s3_conn)

                self.assertEqual(hadoop_conf.get("fs.s3a.committer.name"), "file")
                self.assertEqual(hadoop_conf.get("fs.s3a.path.style.access"), "true")

    def test_s3_connection_explicit_anon_true_takes_precedence_over_credentials(self):
        with self.subTest(case="anon_true_with_key_secret"):
            spark, hadoop_conf, _ = _make_mock_spark_for_conn()
            s3_conn = S3Connection(
                s3_access_key_id="ak",
                s3_secret_access_key="sk",
                client_config={"anon": True},
            )
            SparkFileSystemConnection(spark, "s3", lambda: s3_conn)

            self.assertEqual(
                hadoop_conf.get("fs.s3a.aws.credentials.provider"),
                "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider",
            )

        with self.subTest(case="anon_str_true_with_token"):
            spark, hadoop_conf, _ = _make_mock_spark_for_conn()
            s3_conn = S3Connection(
                s3_access_key_id="ak",
                s3_secret_access_key="sk",
                client_config={"token": "tok", "anon": "true"},
            )
            SparkFileSystemConnection(spark, "s3", lambda: s3_conn)

            self.assertEqual(
                hadoop_conf.get("fs.s3a.aws.credentials.provider"),
                "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider",
            )

    def test_s3_connection_direct_fs_s3a_keys_take_precedence_over_mapped_client_config_keys(self):
        with self.subTest(case="connection_timeout_vs_read_timeout"):
            spark, hadoop_conf, _ = _make_mock_spark_for_conn()
            s3_conn = S3Connection(
                client_config={"fs.s3a.connection.timeout": "15000", "read_timeout": 30}
            )
            SparkFileSystemConnection(spark, "s3", lambda: s3_conn)

            self.assertEqual(hadoop_conf.get("fs.s3a.connection.timeout"), "15000")

        with self.subTest(case="endpoint_region_vs_region_name"):
            spark, hadoop_conf, _ = _make_mock_spark_for_conn()
            s3_conn = S3Connection(
                client_config={"fs.s3a.endpoint.region": "eu-west-1", "region_name": "us-east-1"}
            )
            SparkFileSystemConnection(spark, "s3", lambda: s3_conn)

            self.assertEqual(hadoop_conf.get("fs.s3a.endpoint.region"), "eu-west-1")

    def test_hdfs_connection_normalizes_scheme_prefixed_host_and_skips_none_extra_conf(self):
        with self.subTest(case="scheme_prefixed_host_with_port"):
            spark, hadoop_conf, _ = _make_mock_spark_for_conn()
            hdfs_conn = HDFSConnection(host="hdfs://namenode", port=8020)
            SparkFileSystemConnection(spark, "hdfs", lambda: hdfs_conn)

            self.assertEqual(hadoop_conf.get("fs.defaultFS"), "hdfs://namenode:8020")

        with self.subTest(case="scheme_prefixed_host_with_embedded_port"):
            spark, hadoop_conf, _ = _make_mock_spark_for_conn()
            hdfs_conn = HDFSConnection(host="hdfs://namenode:8020", port=0)
            SparkFileSystemConnection(spark, "hdfs", lambda: hdfs_conn)

            self.assertEqual(hadoop_conf.get("fs.defaultFS"), "hdfs://namenode:8020")

        with self.subTest(case="none_value_in_extra_conf"):
            spark, hadoop_conf, _ = _make_mock_spark_for_conn()
            hdfs_conn = HDFSConnection(
                host="namenode",
                port=8020,
                extra_conf={
                    "dfs.namenode.kerberos.principal": None,
                    "dfs.blocksize": 134217728,
                },
            )
            SparkFileSystemConnection(spark, "hdfs", lambda: hdfs_conn)

            self.assertNotIn("dfs.namenode.kerberos.principal", hadoop_conf)
            self.assertEqual(hadoop_conf.get("dfs.blocksize"), "134217728")

    def test_append_single_file_does_not_overwrite_existing_file_on_transient_oserror(self):
        class _TransientErrorFS:
            protocol = ("s3", "s3a")

            def ls(self, path, detail=True):
                raise OSError("transient S3 503 Service Unavailable")

            def info(self, path):
                raise OSError("transient S3 503 Service Unavailable")

        fs_conn = MagicMock()
        fs_conn.cursor.return_value = FileSystemCursor(_TransientErrorFS())
        cursor, _, _ = _make_cursor(fs_conn=fs_conn, fs_type="s3")
        batch_df = MagicMock()
        batch_df.isStreaming = False

        with patch.object(cursor, "_write_single_file") as mock_write, \
                patch.object(SparkCSVFileHandler, "append"):
            with self.assertRaises(OSError):
                cursor._append_single_file(batch_df, "bucket/orders.csv", FileOptions())

        mock_write.assert_not_called()

    def test_s3_connection_clears_stale_session_config_across_connections_on_shared_spark_session(self):
        with self.subTest(case="aws_simple_creds_clears_stale_endpoint_path_style_and_session_token"):
            spark, hadoop_conf, spark_conf = _make_mock_spark_for_conn()
            conn1 = S3Connection(
                endpoint_url="http://minio:9000",
                s3_access_key_id="ak1",
                s3_secret_access_key="sk1",
                client_config={"token": "tok1"},
            )
            SparkFileSystemConnection(spark, "s3", lambda: conn1)

            conn2 = S3Connection(
                endpoint_url=None,
                s3_access_key_id="ak2",
                s3_secret_access_key="sk2",
            )
            SparkFileSystemConnection(spark, "s3", lambda: conn2)

            self.assertIn(hadoop_conf.get("fs.s3a.endpoint"), (None, ""))
            self.assertIn(spark_conf.get("spark.hadoop.fs.s3a.endpoint"), (None, ""))
            self.assertNotEqual(hadoop_conf.get("fs.s3a.path.style.access"), "true")
            self.assertIn(hadoop_conf.get("fs.s3a.session.token"), (None, ""))
            self.assertIn(spark_conf.get("spark.hadoop.fs.s3a.session.token"), (None, ""))

        with self.subTest(case="explicit_non_anon_clears_stale_credentials_and_provider"):
            spark, hadoop_conf, _ = _make_mock_spark_for_conn()
            conn1 = S3Connection(
                s3_access_key_id="ak1",
                s3_secret_access_key="sk1",
                client_config={"token": "tok1"},
            )
            SparkFileSystemConnection(spark, "s3", lambda: conn1)

            conn2 = S3Connection(
                s3_access_key_id=None,
                s3_secret_access_key=None,
                client_config={"anon": False},
            )
            SparkFileSystemConnection(spark, "s3", lambda: conn2)

            self.assertNotIn(
                hadoop_conf.get("fs.s3a.aws.credentials.provider"),
                {
                    "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider",
                    "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider",
                    "org.apache.hadoop.fs.s3a.TemporaryAWSCredentialsProvider",
                },
            )
            self.assertIn(hadoop_conf.get("fs.s3a.access.key"), (None, ""))
            self.assertIn(hadoop_conf.get("fs.s3a.secret.key"), (None, ""))
            self.assertIn(hadoop_conf.get("fs.s3a.session.token"), (None, ""))

    def test_s3_connection_recognizes_direct_fs_s3a_endpoint_for_non_aws_classification(self):
        spark, hadoop_conf, _ = _make_mock_spark_for_conn()
        s3_conn = S3Connection(
            endpoint_url=None,
            client_config={
                "fs.s3a.endpoint": "http://minio:9000",
                "fs.s3a.access.key": "ak",
                "fs.s3a.secret.key": "sk",
            },
        )
        SparkFileSystemConnection(spark, "s3", lambda: s3_conn)

        self.assertEqual(hadoop_conf.get("fs.s3a.endpoint"), "http://minio:9000")
        self.assertEqual(hadoop_conf.get("fs.s3a.committer.name"), "file")
        self.assertEqual(hadoop_conf.get("fs.s3a.path.style.access"), "true")

    def test_hdfs_connection_brackets_unbracketed_ipv6_host_and_appends_port(self):
        for host, port, expected in (
            ("::1", 8020, "hdfs://[::1]:8020"),
            ("2001:db8::1", 8020, "hdfs://[2001:db8::1]:8020"),
        ):
            with self.subTest(host=host, port=port):
                spark, hadoop_conf, spark_conf = _make_mock_spark_for_conn()
                hdfs_conn = HDFSConnection(host=host, port=port)
                SparkFileSystemConnection(spark, "hdfs", lambda: hdfs_conn)

                self.assertEqual(hadoop_conf.get("fs.defaultFS"), expected)
                self.assertEqual(spark_conf.get("spark.hadoop.fs.defaultFS"), expected)

    def test_hdfs_connection_clears_stale_session_and_jvm_config_across_connections_on_shared_spark_session(self):
        spark, hadoop_conf, spark_conf = _make_mock_spark_for_conn()
        jvm_props = {}
        java_system = spark.sparkContext._jvm.java.lang.System
        java_system.setProperty.side_effect = lambda k, v: jvm_props.__setitem__(k, v)
        java_system.clearProperty.side_effect = lambda k: jvm_props.pop(k, None)
        java_system.getProperty.side_effect = lambda k, default=None: jvm_props.get(k, default)

        conn1 = HDFSConnection(
            host="nn1",
            port=8020,
            user="alice",
            kerb_ticket="/tmp/krb5cc_alice",
            replication=2,
            extra_conf={"dfs.blocksize": 67108864},
        )
        SparkFileSystemConnection(spark, "hdfs", lambda: conn1)

        conn2 = HDFSConnection(
            host="default",
            port=0,
            user=None,
            kerb_ticket=None,
            replication=3,
            extra_conf=None,
        )
        SparkFileSystemConnection(spark, "hdfs", lambda: conn2)

        self.assertIn(hadoop_conf.get("fs.defaultFS"), (None, ""))
        self.assertIn(spark_conf.get("spark.hadoop.fs.defaultFS"), (None, ""))
        self.assertNotEqual(hadoop_conf.get("hadoop.security.authentication"), "kerberos")
        self.assertIn(hadoop_conf.get("hadoop.security.kerberos.ticket.cache.path"), (None, ""))
        self.assertIn(hadoop_conf.get("dfs.blocksize"), (None, ""))
        self.assertIn(spark_conf.get("spark.hadoop.dfs.blocksize"), (None, ""))
        self.assertIn(jvm_props.get("HADOOP_USER_NAME"), (None, ""))
        self.assertIn(jvm_props.get("java.security.krb5.ticketCache"), (None, ""))
        self.assertIn(jvm_props.get("KRB5CCNAME"), (None, ""))

    def test_execute_write_append_and_remove_clear_stale_cursor_result_state(self):
        for op in ("write", "append", "remove"):
            with self.subTest(operation=op):
                cursor, _, fs_conn = _make_cursor(fs_type="s3")
                fs_conn.cursor.return_value._lazy_glob.return_value = iter([("bucket/a.csv", {})])
                stale_df = MagicMock()
                stale_df.collect.return_value = [("stale",)]

                with patch.object(cursor, "_read_files", return_value=stale_df):
                    cursor.execute(json.dumps({"operation": "read", "file_path": "s3a://bucket/a.csv"}))
                self.assertEqual(cursor.fetchall(), [("stale",)])

                batch_df = MagicMock()
                batch_df.isStreaming = False
                if op == "write":
                    with patch.object(cursor, "_write_single_file"):
                        cursor.execute(
                            json.dumps({"operation": "write", "file_path": "s3a://bucket/out.csv"}),
                            df=batch_df,
                        )
                elif op == "append":
                    with patch.object(cursor, "_append_single_file"):
                        cursor.execute(
                            json.dumps({"operation": "append", "file_path": "s3a://bucket/out.csv"}),
                            df=batch_df,
                        )
                else:
                    cursor.execute(json.dumps({"operation": "remove", "file_path": "s3a://bucket/out.csv"}))

                self.assertIsNone(cursor.fetchdf())
                with self.assertRaises(ProgrammingError):
                    cursor.fetchall()

    def test_execute_streaming_validates_request_and_operation_before_starting_foreach_batch(self):
        cursor, _, _ = _make_cursor(fs_type="s3")
        streaming_df = MagicMock()
        streaming_df.isStreaming = True

        with self.subTest(case="invalid_json"):
            with patch.object(SparkStreamToBatchCursor, "execute", return_value=None) as mock_super:
                with self.assertRaises(RequestParseError):
                    cursor.execute("{not valid json", df=streaming_df)
            mock_super.assert_not_called()

        for op in ("read", "remove"):
            with self.subTest(case="non_write_operation", operation=op):
                req = json.dumps({"operation": op, "file_path": "s3a://bucket/a.csv"})
                with patch.object(SparkStreamToBatchCursor, "execute", return_value=None) as mock_super:
                    with self.assertRaises((ValueError, NotSupportedError, NotImplementedError)):
                        cursor.execute(req, df=streaming_df)
                mock_super.assert_not_called()

    def test_execute_write_with_negative_batch_id_performs_overwrite_instead_of_not_implemented(self):
        cursor, _, _ = _make_cursor(fs_type="s3")
        batch_df = MagicMock()
        batch_df.isStreaming = False
        request = json.dumps({"operation": "write", "file_path": "s3a://bucket/out.csv"})

        with patch.object(cursor, "_write_single_file") as mock_write, \
                patch.object(cursor, "_append_single_file") as mock_append:
            cursor.execute(request, df=batch_df, batch_id=-1)

        mock_write.assert_called_once()
        mock_append.assert_not_called()

    def test_append_single_file_strips_trailing_slash_before_fs_info_on_strict_fs(self):
        for error_type in ("not_a_directory", "not_found"):
            with self.subTest(error_type=error_type):
                class _StrictTrailingSlashFS:
                    protocol = "hdfs"

                    def info(self, path):
                        if path == "/data/orders.csv":
                            return {"name": "/data/orders.csv", "type": "file", "size": 5}
                        if path == "/data/orders.csv/":
                            if error_type == "not_a_directory":
                                raise NotADirectoryError(path)
                            raise FileNotFoundError(path)
                        raise FileNotFoundError(path)

                fake_fs = _StrictTrailingSlashFS()
                fs_conn = MagicMock()
                fs_conn.get_fs.return_value = fake_fs
                fs_conn.cursor.return_value = FileSystemCursor(fake_fs)
                cursor, _, _ = _make_cursor(fs_conn=fs_conn, fs_type="hdfs")
                batch_df = MagicMock()
                batch_df.isStreaming = False

                with patch.object(cursor, "_write_single_file") as mock_write, \
                        patch.object(SparkCSVFileHandler, "append") as mock_append:
                    cursor._append_single_file(batch_df, "/data/orders.csv/", FileOptions())

                mock_append.assert_called_once()
                mock_write.assert_not_called()

    def test_list_preserves_fixed_column_types_when_mtime_or_size_is_missing(self):
        class _ListTypedFakeSparkDF:
            def __init__(self, col_types):
                self.col_types = dict(col_types)
                self.columns = list(col_types.keys())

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
                        elif "as bigint" in rhs or "as long" in rhs:
                            updated[raw_alias] = "bigint"
                        elif "as double" in rhs:
                            updated[raw_alias] = "double"
                        elif "as string" in rhs:
                            updated[raw_alias] = "string"
                        else:
                            src_col = rhs.strip().strip("`").replace("``", "`")
                            updated[raw_alias] = self.col_types.get(src_col, "string")
                    else:
                        col_name = expr.strip().strip("`").replace("``", "`")
                        updated[col_name] = self.col_types.get(col_name, "string")
                return _ListTypedFakeSparkDF(updated)

            def withColumn(self, col_name, col_expr):
                updated = dict(self.col_types)
                expr_text = str(col_expr).lower()
                if "timestamp" in expr_text:
                    updated[col_name] = "timestamp"
                elif "bigint" in expr_text or "long" in expr_text:
                    updated[col_name] = "bigint"
                elif "double" in expr_text:
                    updated[col_name] = "double"
                elif "string" in expr_text:
                    updated[col_name] = "string"
                return _ListTypedFakeSparkDF(updated)

        def _types_from_pandas(pdf, sp):
            col_types = {}
            for col in pdf.columns:
                dt = pdf[col].dtype
                if pd.api.types.is_datetime64_any_dtype(dt):
                    col_types[col] = "timestamp"
                elif pd.api.types.is_integer_dtype(dt):
                    col_types[col] = "bigint"
                elif pd.api.types.is_float_dtype(dt):
                    col_types[col] = "double"
                else:
                    col_types[col] = "string"
            return _ListTypedFakeSparkDF(col_types)

        def _types_from_schema(rows, schema=None, **kwargs):
            col_types = {}
            if isinstance(schema, str):
                for part in schema.split(","):
                    tokens = part.strip().split()
                    if len(tokens) >= 2:
                        col_types[tokens[0]] = tokens[1].lower()
            elif hasattr(schema, "fields"):
                for field in schema.fields:
                    col_types[field.name] = field.dataType.simpleString().lower()
            return _ListTypedFakeSparkDF(col_types)

        with self.subTest(case="missing_mtime"):
            fake_fs = _FakeLiteralFS({"/data/a.csv": b"id\n1\n"})
            fs_conn = MagicMock()
            fs_conn.cursor.return_value = FileSystemCursor(fake_fs)
            cursor, spark, _ = _make_cursor(fs_conn=fs_conn, fs_type="hdfs")
            spark.createDataFrame.side_effect = _types_from_schema

            with patch.object(DataFrameConverter, "to_spark", side_effect=_types_from_pandas):
                cursor.execute(json.dumps({"operation": "list", "file_path": "/data"}))

            self.assertEqual(cursor._last_df.col_types.get("file_modification_time"), "timestamp")
            self.assertEqual(cursor._last_df.col_types.get("file_size"), "bigint")

        with self.subTest(case="mixed_missing_size"):
            now_utc = datetime.datetime(2026, 1, 1, 0, 0, tzinfo=datetime.timezone.utc)

            class _MixedSizeFS:
                protocol = "hdfs"

                def ls(self, path, detail=True):
                    entries = [
                        {"name": "/data/a.csv", "type": "file", "size": 10, "mtime": now_utc},
                        {"name": "/data/b.csv", "type": "file", "size": None, "mtime": now_utc},
                    ]
                    return entries if detail else [e["name"] for e in entries]

                def info(self, path):
                    return {"name": "/data", "type": "directory", "size": 0}

                def walk(self, root, maxdepth=None, detail=True):
                    files = {
                        "a.csv": {"name": "/data/a.csv", "type": "file", "size": 10, "mtime": now_utc},
                        "b.csv": {"name": "/data/b.csv", "type": "file", "size": None, "mtime": now_utc},
                    }
                    yield ("/data", {}, files) if detail else ("/data", [], list(files.keys()))

            fake_fs = _MixedSizeFS()
            fs_conn = MagicMock()
            fs_conn.cursor.return_value = FileSystemCursor(fake_fs)
            cursor, spark, _ = _make_cursor(fs_conn=fs_conn, fs_type="hdfs")
            spark.createDataFrame.side_effect = _types_from_schema

            with patch.object(DataFrameConverter, "to_spark", side_effect=_types_from_pandas):
                cursor.execute(json.dumps({"operation": "list", "file_path": "/data"}))

            self.assertEqual(cursor._last_df.col_types.get("file_size"), "bigint")
            self.assertEqual(cursor._last_df.col_types.get("file_modification_time"), "timestamp")

    def test_s3_connection_resets_tracked_extra_s3a_keys_when_client_config_is_empty(self):
        spark, hadoop_conf, spark_conf = _make_mock_spark_for_conn()

        SparkFileSystemConnection(
            spark,
            "s3",
            lambda: S3Connection(client_config={"fs.s3a.proxy.host": "proxy1.local"}),
        )
        SparkFileSystemConnection(spark, "s3", lambda: S3Connection(client_config={}))
        self.assertIsNone(hadoop_conf.get("fs.s3a.proxy.host"))

        hadoop_conf["fs.s3a.proxy.host"] = "cluster-proxy.internal"
        spark_conf["spark.hadoop.fs.s3a.proxy.host"] = "cluster-proxy.internal"

        SparkFileSystemConnection(spark, "s3", lambda: S3Connection(client_config={}))

        self.assertEqual(hadoop_conf.get("fs.s3a.proxy.host"), "cluster-proxy.internal")
        self.assertEqual(spark_conf.get("spark.hadoop.fs.s3a.proxy.host"), "cluster-proxy.internal")

    def test_s3_connection_classifies_endpoint_using_winning_fs_s3a_endpoint_override(self):
        with self.subTest(case="direct_non_aws_endpoint_overrides_aws_endpoint_url"):
            spark, hadoop_conf, _ = _make_mock_spark_for_conn()
            s3_conn = S3Connection(
                endpoint_url="https://s3.us-east-1.amazonaws.com",
                client_config={"fs.s3a.endpoint": "http://minio:9000"},
            )
            SparkFileSystemConnection(spark, "s3", lambda: s3_conn)

            self.assertEqual(hadoop_conf.get("fs.s3a.endpoint"), "http://minio:9000")
            self.assertEqual(hadoop_conf.get("fs.s3a.committer.name"), "file")
            self.assertEqual(hadoop_conf.get("fs.s3a.path.style.access"), "true")

        with self.subTest(case="direct_aws_endpoint_overrides_non_aws_endpoint_url"):
            spark, hadoop_conf, _ = _make_mock_spark_for_conn()
            s3_conn = S3Connection(
                endpoint_url="http://minio:9000",
                client_config={"fs.s3a.endpoint": "https://s3.us-east-1.amazonaws.com"},
            )
            SparkFileSystemConnection(spark, "s3", lambda: s3_conn)

            self.assertEqual(hadoop_conf.get("fs.s3a.endpoint"), "https://s3.us-east-1.amazonaws.com")
            self.assertEqual(hadoop_conf.get("fs.s3a.committer.name"), "directory")
            self.assertNotEqual(hadoop_conf.get("fs.s3a.path.style.access"), "true")

    def test_s3_connection_falls_back_to_anonymous_when_direct_s3a_cred_keys_are_none_or_empty(self):
        for cfg in (
            {"fs.s3a.aws.credentials.provider": None},
            {"fs.s3a.access.key": None, "fs.s3a.secret.key": None},
            {"fs.s3a.aws.credentials.provider": ""},
        ):
            with self.subTest(client_config=cfg):
                spark, hadoop_conf, _ = _make_mock_spark_for_conn()
                s3_conn = S3Connection(
                    s3_access_key_id=None,
                    s3_secret_access_key=None,
                    client_config=cfg,
                )
                SparkFileSystemConnection(spark, "s3", lambda: s3_conn)

                self.assertEqual(
                    hadoop_conf.get("fs.s3a.aws.credentials.provider"),
                    "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider",
                )

    def test_append_to_extensionless_tsv_directory_with_trailing_slash_renames_part_files_on_strict_fs(self):
        class _StrictTrailingSlashTsvFS:
            protocol = "hdfs"

            def __init__(self, files):
                self.files = dict(files)

            def info(self, path):
                if path != "/" and path.endswith("/"):
                    raise FileNotFoundError(path)
                if path in self.files:
                    return {"name": path, "type": "file", "size": len(self.files[path])}
                prefix = path if path == "/" else path + "/"
                if any(fp.startswith(prefix) for fp in self.files):
                    return {"name": path, "type": "directory", "size": 0}
                raise FileNotFoundError(path)

            def ls(self, path, detail=True):
                if path != "/" and path.endswith("/"):
                    raise FileNotFoundError(path)
                if path in self.files:
                    info = {"name": path, "type": "file", "size": len(self.files[path])}
                    return [info] if detail else [path]
                prefix = path if path == "/" else path + "/"
                entries = {}
                for fpath, data in self.files.items():
                    if fpath.startswith(prefix):
                        rel = fpath[len(prefix):]
                        first = rel.split("/", 1)[0]
                        child = prefix + first
                        if "/" in rel:
                            entries[child] = {"name": child, "type": "directory", "size": 0}
                        else:
                            entries[child] = {"name": child, "type": "file", "size": len(data)}
                if not entries:
                    raise FileNotFoundError(path)
                return list(entries.values()) if detail else list(entries.keys())

            def rename(self, src, dst):
                if src not in self.files:
                    raise FileNotFoundError(src)
                self.files[dst] = self.files.pop(src)

        fake_fs = _StrictTrailingSlashTsvFS({"/data/orders/part-00000.tsv": b"id\tname\n1\talice\n"})
        fs_conn = MagicMock()
        fs_conn.get_fs.return_value = fake_fs
        fs_conn.cursor.return_value = FileSystemCursor(fake_fs)
        cursor, _, _ = _make_cursor(fs_conn=fs_conn, fs_type="hdfs")

        writer = MagicMock()
        writer.format.return_value = writer
        writer.mode.return_value = writer
        writer.option.return_value = writer
        writer.save.side_effect = lambda path: fake_fs.files.__setitem__(
            "/data/orders/part-00001.csv", b"2\tbob\n"
        )

        batch_df = MagicMock()
        batch_df.isStreaming = False
        batch_df.columns = ["id", "name"]
        batch_df.drop.return_value = batch_df
        batch_df.write = writer

        cursor.execute(json.dumps({"operation": "append", "file_path": "/data/orders/"}), df=batch_df)

        self.assertIn("/data/orders/part-00001.tsv", fake_fs.files)
        self.assertNotIn("/data/orders/part-00001.csv", fake_fs.files)


if __name__ == "__main__":
    unittest.main()
