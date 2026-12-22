import unittest
import uuid
from unittest.mock import MagicMock, patch

import pandas as pd
from fsspec.implementations.memory import MemoryFileSystem

from engines.fs.cursor import FileSystemCursor
from engines.fs.request_parser import FileOptions, FileRequest
from engines.spark.file_handlers.csv import SparkCSVFileHandler
from utils.dataset import DataFrameConverter


def _make_option_recorder():
    options = {}
    obj = MagicMock()

    def _record(key, val):
        options[key] = val
        return obj

    obj.option.side_effect = _record
    return obj, options


class TestSparkCSVFileHandler(unittest.TestCase):
    def test_configure_reader_detects_tsv_inside_consolidated_brace_paths(self):
        reader, opts = _make_option_recorder()
        handler = SparkCSVFileHandler()

        handler._configure_reader(reader, FileOptions(), ["s3a://bucket/dir/{f0.tsv,f1.tsv,f2.tsv}"])

        self.assertEqual(opts["sep"], "\t")

    def test_csv_in_directory_containing_dot_tsv_dot_is_not_misclassified_as_tsv(self):
        path = "s3a://bucket/archive.tsv.v1/sales.csv"
        handler = SparkCSVFileHandler()

        with self.subTest(case="configure_reader"):
            reader, opts = _make_option_recorder()
            handler._configure_reader(reader, FileOptions(), [path])
            self.assertEqual(opts["sep"], ",")

        with self.subTest(case="configure_writer"):
            writer, opts = _make_option_recorder()
            handler._configure_writer(writer, FileOptions(), path)
            self.assertEqual(opts["sep"], ",")
            self.assertNotEqual(opts.get("extension"), "tsv")

        with self.subTest(case="ensure_tsv_extension"):
            fs = MagicMock()
            fs.ls.return_value = [{"name": "bucket/archive.tsv.v1/sales.csv/part-00000.csv"}]
            fs_conn = MagicMock()
            fs_conn.get_fs.return_value = fs

            handler._ensure_tsv_extension(path, fs_conn)

            fs.rename.assert_not_called()

    def test_ensure_tsv_extension_does_not_corrupt_parent_directory_containing_dot_csv(self):
        handler = SparkCSVFileHandler()
        fs = MagicMock()
        fs.ls.return_value = [{"name": "bucket/export.csv_backup/output.tsv/part-00000.csv"}]
        fs_conn = MagicMock()
        fs_conn.get_fs.return_value = fs

        handler._ensure_tsv_extension("s3a://bucket/export.csv_backup/output.tsv", fs_conn)

        fs.rename.assert_called_once_with(
            "bucket/export.csv_backup/output.tsv/part-00000.csv",
            "bucket/export.csv_backup/output.tsv/part-00000.tsv",
        )

    def test_ensure_tsv_extension_only_renames_csv_format_files_not_stems_or_directories(self):
        handler = SparkCSVFileHandler()

        with self.subTest(case="already_tsv_with_csv_in_stem"):
            fs = MagicMock()
            fs.ls.return_value = [{"name": "bucket/out.tsv/export.csv_backup.tsv", "type": "file"}]
            fs_conn = MagicMock()
            fs_conn.get_fs.return_value = fs

            handler._ensure_tsv_extension("s3a://bucket/out.tsv", fs_conn)

            fs.rename.assert_not_called()

        with self.subTest(case="directory_with_csv_in_name"):
            fs = MagicMock()
            fs.ls.return_value = [{"name": "bucket/out.tsv/sub.csv_dir", "type": "directory"}]
            fs_conn = MagicMock()
            fs_conn.get_fs.return_value = fs

            handler._ensure_tsv_extension("s3a://bucket/out.tsv", fs_conn)

            fs.rename.assert_not_called()

        with self.subTest(case="csv_in_stem_and_extension"):
            fs = MagicMock()
            fs.ls.return_value = [{"name": "bucket/out.tsv/my.csv_part.csv.gz", "type": "file"}]
            fs_conn = MagicMock()
            fs_conn.get_fs.return_value = fs

            handler._ensure_tsv_extension("s3a://bucket/out.tsv", fs_conn)

            fs.rename.assert_called_once_with(
                "bucket/out.tsv/my.csv_part.csv.gz",
                "bucket/out.tsv/my.csv_part.tsv.gz",
            )

    def test_ensure_tsv_extension_handles_glob_chars_in_path_on_default_mv_fs(self):
        handler = SparkCSVFileHandler()
        bucket = f"tsv_glob_{uuid.uuid4().hex}"
        dataset_dir = f"{bucket}/report[1].tsv"
        src = f"{dataset_dir}/part-00000.csv"
        dst = f"{dataset_dir}/part-00000.tsv"
        fs = MemoryFileSystem()
        fs.pipe(src, b"a\tb\n1\t2\n")
        fs_conn = MagicMock()
        fs_conn.get_fs.return_value = fs
        try:
            handler._ensure_tsv_extension(f"s3a://{dataset_dir}", fs_conn)
            self.assertTrue(fs.exists(dst), msg=f"Expected renamed TSV part file at {dst}")
            self.assertFalse(fs.exists(src), msg=f"Source CSV part file was not renamed: {src}")
        finally:
            for key in list(MemoryFileSystem.store.keys()):
                if key.lstrip("/").startswith(f"{bucket}/") or key.lstrip("/") == bucket:
                    MemoryFileSystem.store.pop(key, None)

    def test_read_and_describe_do_not_lock_csv_reader_schema_to_one_row_pandas_sample(self):
        class _FakeSchemaSparkDF:
            def __init__(self, columns):
                self.columns = list(columns)

            @property
            def schema(self):
                return list(self.columns)

            def drop(self, *cols):
                drop_set = set(cols)
                return _FakeSchemaSparkDF([c for c in self.columns if c not in drop_set])

        handler = SparkCSVFileHandler()
        meta_cols = [
            "_metadata_file_path",
            "_metadata_file_name",
            "_metadata_file_size",
            "_metadata_file_modification_time",
        ]
        sample_pdf = pd.DataFrame(
            {
                "id": [1],
                "val": [10],
                "_metadata_file_path": ["bucket/data.csv"],
                "_metadata_file_name": ["data.csv"],
                "_metadata_file_size": [30],
                "_metadata_file_modification_time": [None],
            }
        )

        for op in ("read", "describe"):
            with self.subTest(op=op):
                spark = MagicMock()
                reader, opts = _make_option_recorder()
                reader.schema.return_value = reader
                loaded_df = MagicMock()
                loaded_df.columns = ["id", "val"] + meta_cols
                loaded_df.select.return_value = loaded_df
                loaded_df.selectExpr.return_value = loaded_df
                reader.load.return_value = loaded_df
                spark.read.format.return_value = reader

                fs_conn = MagicMock()
                fs_cursor = MagicMock()
                fs_cursor._infer_unified_schema.return_value = sample_pdf
                fs_conn.cursor.return_value = fs_cursor
                req = FileRequest(operation=op, file_path="s3a://bucket/data.csv")

                with patch.object(
                    DataFrameConverter,
                    "to_spark",
                    side_effect=lambda pdf, sp: _FakeSchemaSparkDF(list(pdf.columns)),
                ):
                    if op == "read":
                        handler.read(spark, {"s3a://bucket/data.csv": {}}, req, "_metadata_", "s3", fs_conn=fs_conn)
                    else:
                        handler.describe(spark, {"s3a://bucket/data.csv": {}}, req, "_metadata_", "s3", fs_conn=fs_conn)

                reader.schema.assert_not_called()
                self.assertEqual(opts.get("inferSchema"), "true")

    def test_configure_reader_and_read_do_not_pass_multichar_linesep_to_spark_csv(self):
        handler = SparkCSVFileHandler()

        with self.subTest(case="crlf_configure_reader"):
            reader, opts = _make_option_recorder()
            handler._configure_reader(reader, FileOptions(row_delimiter="\r\n"), ["s3a://bucket/data.csv"])
            line_sep = opts.get("lineSep")
            self.assertTrue(
                line_sep is None or len(line_sep) == 1,
                msg=f"Spark CSV reader rejects multi-character lineSep: {line_sep!r}",
            )

        with self.subTest(case="custom_multichar_read_hadoop_fs"):
            spark = MagicMock()
            reader, opts = _make_option_recorder()
            reader.schema.return_value = reader
            reader.load.return_value = MagicMock()
            spark.read.format.return_value = reader
            req = FileRequest(
                operation="read",
                file_path="s3a://bucket/data.csv",
                options=FileOptions(row_delimiter="||"),
            )
            raised = False
            with patch.object(handler, "_read_via_pandas", return_value=MagicMock()):
                try:
                    handler._read_hadoop_fs(
                        spark,
                        {"s3a://bucket/data.csv": {}},
                        ["s3a://bucket/data.csv"],
                        req,
                        "_metadata_",
                        fs_conn=MagicMock(),
                    )
                except (ValueError, NotImplementedError):
                    raised = True

            if not raised and spark.read.format.called:
                line_sep = opts.get("lineSep")
                self.assertTrue(
                    line_sep is None or len(line_sep) == 1,
                    msg=f"Spark CSV reader rejects multi-character lineSep: {line_sep!r}",
                )

    def test_write_hadoop_fs_does_not_pass_multichar_linesep_to_spark_csv_writer(self):
        handler = SparkCSVFileHandler()

        for row_delim in ("\r\n", "||"):
            with self.subTest(row_delimiter=row_delim):
                writer, opts = _make_option_recorder()
                writer.format.return_value = writer
                writer.mode.return_value = writer
                writer.save.return_value = None

                df = MagicMock()
                df.columns = ["id"]
                df.drop.return_value = df
                df.write = writer

                raised = False
                with patch.object(handler, "_write_via_pandas", return_value=df):
                    try:
                        handler._write_hadoop_fs(
                            MagicMock(),
                            df,
                            "s3a://bucket/out.csv",
                            FileOptions(row_delimiter=row_delim),
                            "_metadata_",
                            fs_conn=MagicMock(),
                        )
                    except (ValueError, NotImplementedError):
                        raised = True

                if not raised and writer.format.called:
                    line_sep = opts.get("lineSep")
                    self.assertTrue(
                        line_sep is None or len(line_sep) == 1,
                        msg=f"Spark CSV writer rejects multi-character lineSep: {line_sep!r}",
                    )

    def test_csv_handler_does_not_pass_python_only_encoding_names_to_spark_csv(self):
        handler = SparkCSVFileHandler()
        invalid_java_encodings = ("utf-8-sig", "utf_8", "latin_1")
        invalid_java_lower = {"utf-8-sig", "utf_8_sig", "utf_8", "latin_1"}

        for enc in invalid_java_encodings:
            with self.subTest(op="read", encoding=enc):
                spark = MagicMock()
                reader, opts = _make_option_recorder()
                reader.schema.return_value = reader
                reader.load.return_value = MagicMock()
                spark.read.format.return_value = reader
                req = FileRequest(
                    operation="read",
                    file_path="s3a://bucket/data.csv",
                    options=FileOptions(encoding=enc),
                )
                raised = False
                with patch.object(handler, "_read_via_pandas", return_value=MagicMock()):
                    try:
                        handler._read_hadoop_fs(
                            spark,
                            {"s3a://bucket/data.csv": {}},
                            ["s3a://bucket/data.csv"],
                            req,
                            "_metadata_",
                            fs_conn=MagicMock(),
                        )
                    except (ValueError, NotImplementedError):
                        raised = True

                if not raised and spark.read.format.called:
                    passed_enc = opts.get("encoding")
                    self.assertNotIn(
                        (passed_enc or "").lower(),
                        invalid_java_lower,
                        msg=f"Python-only encoding '{passed_enc}' passed directly to Spark CSV reader",
                    )

            with self.subTest(op="write", encoding=enc):
                writer, opts = _make_option_recorder()
                writer.format.return_value = writer
                writer.mode.return_value = writer
                writer.save.return_value = None

                df = MagicMock()
                df.columns = ["id"]
                df.drop.return_value = df
                df.write = writer

                raised = False
                with patch.object(handler, "_write_via_pandas", return_value=df):
                    try:
                        handler._write_hadoop_fs(
                            MagicMock(),
                            df,
                            "s3a://bucket/out.csv",
                            FileOptions(encoding=enc),
                            "_metadata_",
                            fs_conn=MagicMock(),
                        )
                    except (ValueError, NotImplementedError):
                        raised = True

                if not raised and writer.format.called:
                    passed_enc = opts.get("encoding")
                    self.assertNotIn(
                        (passed_enc or "").lower(),
                        invalid_java_lower,
                        msg=f"Python-only encoding '{passed_enc}' passed directly to Spark CSV writer",
                    )

    def test_utf8_sig_read_and_describe_do_not_silently_drop_data_for_spark_only_compression_codecs(self):
        handler = SparkCSVFileHandler()

        for ext in (".csv.lz4", ".csv.snappy", ".csv.deflate"):
            for op in ("read", "describe"):
                with self.subTest(extension=ext, operation=op):
                    bucket = f"csv_codec_loss_{uuid.uuid4().hex}"
                    raw_file = f"{bucket}/orders{ext}"
                    fs = MemoryFileSystem()
                    fs.pipe(raw_file, b"compressed-payload")
                    fs_conn = MagicMock()
                    fs_conn.get_fs.return_value = fs
                    fs_conn.cursor.return_value = FileSystemCursor(fs)

                    def _create_empty_df(rows, schema=""):
                        cols = [part.strip().split()[0] for part in str(schema).split(",") if part.strip()]
                        empty_df = MagicMock()
                        empty_df.columns = cols
                        empty_df.select.side_effect = Exception("no _metadata")
                        empty_df.selectExpr.return_value = empty_df
                        return empty_df

                    spark = MagicMock()
                    spark.createDataFrame.side_effect = _create_empty_df
                    req = FileRequest(
                        operation=op,
                        file_path=f"s3a://{raw_file}",
                        options=FileOptions(encoding="utf-8-sig"),
                    )
                    try:
                        with self.assertRaises((ValueError, NotImplementedError, OSError)):
                            if op == "read":
                                handler.read(
                                    spark,
                                    {f"s3a://{raw_file}": {"size": len(b"compressed-payload")}},
                                    req,
                                    "_metadata_",
                                    "s3",
                                    fs_conn=fs_conn,
                                )
                            else:
                                handler.describe(
                                    spark,
                                    {f"s3a://{raw_file}": {"size": len(b"compressed-payload")}},
                                    req,
                                    "_metadata_",
                                    "s3",
                                    fs_conn=fs_conn,
                                )
                    finally:
                        for key in list(MemoryFileSystem.store.keys()):
                            if key.lstrip("/").startswith(f"{bucket}/") or key.lstrip("/") == bucket:
                                MemoryFileSystem.store.pop(key, None)
                        for pdir in list(MemoryFileSystem.pseudo_dirs):
                            if pdir.lstrip("/").startswith(f"{bucket}/") or pdir.lstrip("/") == bucket:
                                MemoryFileSystem.pseudo_dirs.remove(pdir)

    def test_custom_multichar_row_delimiter_read_does_not_silently_corrupt_data(self):
        class _FakeSparkDF:
            def __init__(self, columns, rows):
                self.columns = list(columns)
                self.rows = list(rows)

            def select(self, *cols):
                if "_metadata" in cols:
                    raise Exception("no _metadata")
                return self

            def selectExpr(self, *exprs):
                return self

            def unionByName(self, other, allowMissingColumns=True):
                merged_cols = list(self.columns)
                for col in other.columns:
                    if col not in merged_cols:
                        merged_cols.append(col)
                return _FakeSparkDF(merged_cols, self.rows + other.rows)

            def withColumnRenamed(self, old, new):
                new_cols = [new if c == old else c for c in self.columns]
                new_rows = [
                    {(new if k == old else k): v for k, v in row.items()}
                    for row in self.rows
                ]
                return _FakeSparkDF(new_cols, new_rows)

        handler = SparkCSVFileHandler()
        bucket = f"csv_multichar_delim_{uuid.uuid4().hex}"
        raw_file = f"{bucket}/records.csv"
        payload = b"id,name||1,alice||2,bob||"
        fs = MemoryFileSystem()
        fs.pipe(raw_file, payload)
        fs_conn = MagicMock()
        fs_conn.get_fs.return_value = fs
        fs_conn.cursor.return_value = FileSystemCursor(fs)

        def _create_empty_df(rows, schema=""):
            cols = [part.strip().split()[0] for part in str(schema).split(",") if part.strip()]
            return _FakeSparkDF(cols, [])

        spark = MagicMock()
        spark.createDataFrame.side_effect = _create_empty_df
        req = FileRequest(
            operation="read",
            file_path=f"s3a://{raw_file}",
            options=FileOptions(row_delimiter="||"),
        )
        raised = False
        res = None
        try:
            with patch.object(
                DataFrameConverter,
                "to_spark",
                side_effect=lambda pdf, sp: _FakeSparkDF(list(pdf.columns), pdf.to_dict(orient="records")),
            ):
                try:
                    res = handler.read(
                        spark,
                        {f"s3a://{raw_file}": {"size": len(payload)}},
                        req,
                        "_metadata_",
                        "s3",
                        fs_conn=fs_conn,
                    )
                except (ValueError, NotImplementedError):
                    raised = True

            if not raised:
                data_cols = [c for c in res.columns if not c.startswith("_metadata_")]
                self.assertEqual(data_cols, ["id", "name"])
                self.assertEqual([(r["id"], r["name"]) for r in res.rows], [(1, "alice"), (2, "bob")])
        finally:
            for key in list(MemoryFileSystem.store.keys()):
                if key.lstrip("/").startswith(f"{bucket}/") or key.lstrip("/") == bucket:
                    MemoryFileSystem.store.pop(key, None)
            for pdir in list(MemoryFileSystem.pseudo_dirs):
                if pdir.lstrip("/").startswith(f"{bucket}/") or pdir.lstrip("/") == bucket:
                    MemoryFileSystem.pseudo_dirs.remove(pdir)

    def test_ensure_tsv_extension_strips_trailing_slash_before_fs_ls_on_strict_fs(self):
        class _StrictTrailingSlashFS:
            def __init__(self, files):
                self.files = dict(files)

            def ls(self, path, detail=True):
                if path.endswith("/"):
                    raise FileNotFoundError(path)
                if path == "/data/out.tsv":
                    return [{"name": "/data/out.tsv/part-00000.csv", "type": "file"}]
                raise FileNotFoundError(path)

            def rename(self, src, dst):
                if src not in self.files:
                    raise FileNotFoundError(src)
                self.files[dst] = self.files.pop(src)

        handler = SparkCSVFileHandler()
        fs = _StrictTrailingSlashFS({"/data/out.tsv/part-00000.csv": b"a\tb\n1\t2\n"})
        fs_conn = MagicMock()
        fs_conn.get_fs.return_value = fs

        handler._ensure_tsv_extension("hdfs:///data/out.tsv/", fs_conn)

        self.assertIn("/data/out.tsv/part-00000.tsv", fs.files)
        self.assertNotIn("/data/out.tsv/part-00000.csv", fs.files)

    def test_read_hadoop_fs_delegates_to_pandas_for_literal_glob_or_comma_filenames_when_fs_conn_provided(self):
        handler = SparkCSVFileHandler()
        spark = MagicMock()
        sentinel_df = MagicMock(name="pandas_csv_df")
        fs_conn = MagicMock()
        req = FileRequest(operation="read", file_path="s3a://bucket/special/report[1].csv")

        with patch.object(handler, "_read_via_pandas", return_value=sentinel_df) as mock_pandas_read:
            result = handler._read_hadoop_fs(
                spark,
                {"s3a://bucket/special/report[1].csv": {}},
                ["s3a://bucket/special/report[1].csv"],
                req,
                "_metadata_",
                fs_conn=fs_conn,
            )

        self.assertIs(result, sentinel_df)
        spark.read.format.assert_not_called()
        mock_pandas_read.assert_called_once()
        self.assertEqual(mock_pandas_read.call_args.args[1], {"bucket/special/report[1].csv": {}})


if __name__ == "__main__":
    unittest.main()
