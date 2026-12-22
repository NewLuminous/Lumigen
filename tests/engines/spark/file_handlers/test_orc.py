import unittest
import uuid
from unittest.mock import MagicMock

from fsspec.implementations.memory import MemoryFileSystem

from engines.fs.cursor import FileSystemCursor
from engines.fs.request_parser import FileOptions
from engines.spark.file_handlers.orc import SparkORCFileHandler


class TestSparkORCFileHandler(unittest.TestCase):
    def test_orc_rejects_unsupported_brotli_compression_codec(self):
        handler = SparkORCFileHandler()
        writer = MagicMock()
        writer.option.return_value = writer

        with self.assertRaises(ValueError):
            handler._configure_writer(writer, FileOptions(compression_codec="brotli"), "s3a://bucket/out.orc")

    def test_orc_explicit_none_compression_sets_spark_option_none(self):
        handler = SparkORCFileHandler()
        for codec in ("none", "uncompressed"):
            with self.subTest(codec=codec):
                writer = MagicMock()
                writer.option.return_value = writer

                handler._configure_writer(writer, FileOptions(compression_codec=codec), "s3a://bucket/out.orc")

                writer.option.assert_called_with("compression", "none")

    def test_orc_configure_writer_does_not_infer_compression_from_path_suffix(self):
        handler = SparkORCFileHandler()

        with self.subTest(case="unsupported_dir_suffix_gz"):
            writer = MagicMock()
            writer.option.return_value = writer

            handler._configure_writer(writer, FileOptions(), "s3a://bucket/archive.gz")

            compression_calls = [
                call for call in writer.option.call_args_list if call.args and call.args[0] == "compression"
            ]
            self.assertEqual(compression_calls, [])

        with self.subTest(case="supported_dir_suffix_lz4"):
            writer = MagicMock()
            writer.option.return_value = writer

            handler._configure_writer(writer, FileOptions(), "s3a://bucket/archive.lz4")

            compression_calls = [
                call for call in writer.option.call_args_list if call.args and call.args[0] == "compression"
            ]
            self.assertEqual(compression_calls, [])

    def test_append_hadoop_fs_does_not_promote_single_orc_file_when_compression_is_unsupported(self):
        handler = SparkORCFileHandler()
        bucket = f"orc_promote_before_validate_{uuid.uuid4().hex}"
        raw_file = f"{bucket}/orders.orc"
        fs = MemoryFileSystem()
        fs.pipe(raw_file, b"ORC-DATA")
        fs_conn = MagicMock()
        fs_conn.get_fs.return_value = fs
        fs_conn.cursor.return_value = FileSystemCursor(fs)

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
                    FileOptions(compression_codec="gzip"),
                    "_metadata_",
                    "s3",
                    fs_conn=fs_conn,
                )

            self.assertTrue(
                fs.isfile(raw_file),
                msg=f"Single ORC file was prematurely promoted to a directory before writer validation: {list(MemoryFileSystem.store.keys())}",
            )
            self.assertEqual(fs.cat_file(raw_file), b"ORC-DATA")
        finally:
            for key in list(MemoryFileSystem.store.keys()):
                if key.lstrip("/").startswith(f"{bucket}/") or key.lstrip("/") == bucket:
                    MemoryFileSystem.store.pop(key, None)
            for pdir in list(MemoryFileSystem.pseudo_dirs):
                if pdir.lstrip("/").startswith(f"{bucket}/") or pdir.lstrip("/") == bucket:
                    MemoryFileSystem.pseudo_dirs.remove(pdir)


if __name__ == "__main__":
    unittest.main()
