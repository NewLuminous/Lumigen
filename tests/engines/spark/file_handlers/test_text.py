import unittest
import uuid
from unittest.mock import MagicMock

from fsspec.implementations.memory import MemoryFileSystem
from sqlglot import exp, parse_one

from engines.fs.cursor import FileSystemCursor
from engines.fs.request_parser import FileOptions, FileRequest
from engines.spark.file_handlers.text import SparkTextFileHandler


class TestSparkTextFileHandler(unittest.TestCase):
    def test_configure_reader_does_not_force_linesep_for_default_newline(self):
        handler = SparkTextFileHandler()
        options_recorded = {}
        reader = MagicMock()
        reader.option.side_effect = lambda k, v: options_recorded.__setitem__(k, v) or reader

        handler._configure_reader(reader, FileOptions(), ["s3a://bucket/app.log"])

        self.assertNotIn("lineSep", options_recorded)

    def test_configure_writer_infers_compression_from_file_path_when_options_is_none(self):
        handler = SparkTextFileHandler()
        writer = MagicMock()
        writer.option.return_value = writer

        handler._configure_writer(writer, None, "s3a://bucket/output.txt.gz")

        writer.option.assert_called_with("compression", "gzip")

    def test_align_text_columns_escapes_backticks_in_column_names(self):
        handler = SparkTextFileHandler()

        with self.subTest(case="single_column"):
            df = MagicMock()
            df.columns = ["a`b"]
            df.drop.return_value = df
            df.selectExpr.return_value = df

            handler._align_text_columns(df, FileOptions(), "_metadata_")

            expr = df.selectExpr.call_args.args[0]
            parsed = parse_one(f"SELECT {expr}", dialect="spark")
            self.assertIsInstance(parsed, exp.Select)

        with self.subTest(case="multi_column"):
            df = MagicMock()
            df.columns = ["a`b", "c"]
            df.drop.return_value = df
            df.selectExpr.return_value = df

            handler._align_text_columns(df, FileOptions(), "_metadata_")

            expr = df.selectExpr.call_args.args[0]
            parsed = parse_one(f"SELECT {expr}", dialect="spark")
            self.assertIsInstance(parsed, exp.Select)

    def test_align_text_columns_escapes_backslash_and_quote_delimiters_for_spark_sql(self):
        handler = SparkTextFileHandler()

        with self.subTest(delimiter="\\"):
            df = MagicMock()
            df.columns = ["a", "b"]
            df.drop.return_value = df
            df.selectExpr.return_value = df

            handler._align_text_columns(df, FileOptions(field_delimiter="\\"), "_metadata_")

            expr = df.selectExpr.call_args.args[0]
            parsed = parse_one(f"SELECT {expr}", dialect="spark")
            concat_ws = parsed.find(exp.ConcatWs)
            self.assertIsNotNone(concat_ws)
            delim_expr = concat_ws.expressions[0]
            self.assertIsInstance(delim_expr, exp.Literal)
            self.assertEqual(delim_expr.this, "\\")

        with self.subTest(delimiter="'"):
            df = MagicMock()
            df.columns = ["a", "b"]
            df.drop.return_value = df
            df.selectExpr.return_value = df

            handler._align_text_columns(df, FileOptions(field_delimiter="'"), "_metadata_")

            expr = df.selectExpr.call_args.args[0]
            parsed = parse_one(f"SELECT {expr}", dialect="spark")
            concat_ws = parsed.find(exp.ConcatWs)
            self.assertIsNotNone(concat_ws)
            delim_expr = concat_ws.expressions[0]
            self.assertIsInstance(delim_expr, exp.Literal)
            self.assertEqual(delim_expr.this, "'")

    def test_align_text_columns_preserves_null_columns_instead_of_dropping_them_in_concat_ws(self):
        handler = SparkTextFileHandler()
        df = MagicMock()
        df.columns = ["a", "b", "c"]
        df.drop.return_value = df
        df.selectExpr.return_value = df

        handler._align_text_columns(df, FileOptions(field_delimiter=","), "_metadata_")

        expr = df.selectExpr.call_args.args[0]
        parsed = parse_one(f"SELECT {expr}", dialect="spark")
        concat_ws = parsed.find(exp.ConcatWs)
        self.assertIsNotNone(concat_ws)

        for arg in concat_ws.expressions[1:]:
            is_bare_column = isinstance(arg, exp.Column)
            is_bare_cast_column = isinstance(arg, exp.Cast) and isinstance(arg.this, exp.Column)
            has_null_guard = arg.find(exp.Coalesce) is not None or arg.find(exp.If) is not None or arg.find(exp.Case) is not None
            self.assertFalse(
                (is_bare_column or is_bare_cast_column) and not has_null_guard,
                msg=f"concat_ws arg drops NULLs without coalescing/null-guard: {arg.sql(dialect='spark')}",
            )

    def test_configure_writer_rejects_spark_unsupported_archive_extensions_like_xz_and_zip(self):
        handler = SparkTextFileHandler()
        writer = MagicMock()
        writer.option.return_value = writer

        for path in ("s3a://bucket/out.txt.xz", "s3a://bucket/out.txt.zip", "s3a://bucket/out.log.tar"):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    handler._configure_writer(writer, FileOptions(), path)

    def test_align_text_columns_single_column_preserves_null_rows_for_spark_text_writer(self):
        handler = SparkTextFileHandler()
        df = MagicMock()
        df.columns = ["line"]
        df.drop.return_value = df
        df.selectExpr.return_value = df

        handler._align_text_columns(df, FileOptions(), "_metadata_")

        expr = df.selectExpr.call_args.args[0]
        parsed = parse_one(f"SELECT {expr}", dialect="spark")
        proj = parsed.expressions[0]
        inner = proj.this if isinstance(proj, exp.Alias) else proj
        has_null_guard = (
            inner.find(exp.Coalesce) is not None
            or inner.find(exp.If) is not None
            or inner.find(exp.Case) is not None
        )
        self.assertTrue(
            has_null_guard,
            msg=f"Single-column text projection lacks null-guard (Spark TextOutputWriter drops NULL rows): {expr}",
        )

    def test_text_handler_does_not_ignore_non_utf8_encoding_on_hadoop_fs(self):
        handler = SparkTextFileHandler()

        with self.subTest(op="read_utf16"):
            formats_used = []
            spark = MagicMock()
            reader = MagicMock()
            reader.option.return_value = reader
            reader.schema.return_value = reader
            reader.load.return_value = MagicMock()

            def _record_read_format(fmt):
                formats_used.append(fmt)
                return reader

            spark.read.format.side_effect = _record_read_format
            fs_conn = MagicMock()
            req = FileRequest(
                operation="read",
                file_path="s3a://bucket/a.txt",
                options=FileOptions(encoding="utf-16"),
            )
            raised = False
            try:
                handler._read_hadoop_fs(
                    spark,
                    {"s3a://bucket/a.txt": {}},
                    ["s3a://bucket/a.txt"],
                    req,
                    "_metadata_",
                    fs_conn=fs_conn,
                )
            except (NotImplementedError, ValueError):
                raised = True

            if not raised:
                self.assertNotIn(
                    "text",
                    formats_used,
                    msg="Native Spark 'text' reader ignores non-UTF-8 encoding option",
                )

        with self.subTest(op="write_utf16"):
            formats_used = []
            spark = MagicMock()
            df = MagicMock()
            df.columns = ["value"]
            df.drop.return_value = df
            df.selectExpr.return_value = df
            writer = MagicMock()
            writer.mode.return_value = writer
            writer.option.return_value = writer
            writer.save.return_value = None

            def _record_write_format(fmt):
                formats_used.append(fmt)
                return writer

            df.write.format.side_effect = _record_write_format
            fs_conn = MagicMock()
            raised = False
            try:
                handler._write_hadoop_fs(
                    spark,
                    df,
                    "s3a://bucket/out.txt",
                    FileOptions(encoding="utf-16"),
                    "_metadata_",
                    fs_conn=fs_conn,
                )
            except (NotImplementedError, ValueError):
                raised = True

            if not raised:
                self.assertNotIn(
                    "text",
                    formats_used,
                    msg="Native Spark 'text' writer ignores non-UTF-8 encoding option",
                )

    def test_non_utf8_read_and_describe_do_not_silently_drop_data_for_spark_only_compression_codecs(self):
        handler = SparkTextFileHandler()

        for ext in (".txt.lz4", ".txt.snappy", ".txt.deflate"):
            for op in ("read", "describe"):
                with self.subTest(extension=ext, operation=op):
                    bucket = f"text_codec_loss_{uuid.uuid4().hex}"
                    raw_file = f"{bucket}/notes{ext}"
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
                        options=FileOptions(encoding="latin1"),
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


if __name__ == "__main__":
    unittest.main()
