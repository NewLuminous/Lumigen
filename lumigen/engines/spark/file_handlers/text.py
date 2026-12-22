from __future__ import annotations
import typing as t

if t.TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession, DataFrameReader, DataFrameWriter
    from engines.fs.request_parser import FileRequest, FileOptions
    from engines.fs.clients import FileSystemConnection

from engines.fs.handlers.base import BaseFileHandler
from engines.fs.handlers.text import TextFileHandler
from engines.spark.file_handlers.base import BaseSparkFileHandler


class SparkTextFileHandler(BaseSparkFileHandler):
    USES_COMPRESSION_EXTENSION = True
    SUPPORTED_COMPRESSION_CODECS = {"none", "bzip2", "gzip", "lz4", "snappy", "deflate"}

    @staticmethod
    def _is_utf8_encoding(options: t.Optional[FileOptions]) -> bool:
        if not options or not options.encoding:
            return True
        return BaseFileHandler._canonical_encoding(options.encoding) == "utf-8"

    def _read_hadoop_fs(
        self, spark: SparkSession, files: t.Dict[str, t.Dict[str, t.Any]], consolidated_paths: t.List[str], request: FileRequest, metadata_prefix: str,
        fs_conn: t.Optional[FileSystemConnection] = None
    ) -> DataFrame:
        if not self._is_utf8_encoding(request.options):
            if fs_conn is not None:
                schemeless_files = {self.strip_scheme(k): v for k, v in files.items()}
                for path in schemeless_files:
                    BaseFileHandler._resolve_compression(
                        path, request.options, TextFileHandler.SUPPORTED_COMPRESSION_CODECS
                    )
                return self._read_via_pandas(spark, schemeless_files, request, metadata_prefix, fs_conn)
            raise ValueError(
                f"Non-UTF-8 encoding '{request.options.encoding}' is not supported by Spark's native text reader without fs_conn."
            )
        return self._read_native_format(spark, "text", files, consolidated_paths, request, metadata_prefix, fs_conn)

    def describe(
        self, spark: SparkSession, files: t.Dict[str, t.Dict[str, t.Any]], request: FileRequest, metadata_prefix: str,
        fs_type: str, fs_conn: t.Optional[FileSystemConnection] = None,
    ) -> DataFrame:
        return self.read(spark, files, request, metadata_prefix, fs_type, fs_conn)

    def _write_hadoop_fs(
        self, spark: SparkSession, df: DataFrame, file_path: str, options: t.Optional[FileOptions], metadata_prefix: str,
        fs_conn: t.Optional[FileSystemConnection] = None,
    ) -> DataFrame:
        if not self._is_utf8_encoding(options):
            if fs_conn is not None:
                return self._write_via_pandas(df, file_path, options, metadata_prefix, fs_conn)
            raise ValueError(
                f"Non-UTF-8 encoding '{options.encoding}' is not supported by Spark's native text writer without fs_conn."
            )
        prepared_df = self._align_text_columns(df, options, metadata_prefix)
        return self._write_native_format(spark, "text", prepared_df, file_path, "overwrite", options, metadata_prefix, fs_conn)

    def _append_hadoop_fs(
        self, spark: SparkSession, df: DataFrame, file_path: str, options: t.Optional[FileOptions], metadata_prefix: str,
        fs_conn: t.Optional[FileSystemConnection] = None,
    ) -> DataFrame:
        if not self._is_utf8_encoding(options):
            if fs_conn is not None:
                return self._append_via_pandas(df, file_path, options, metadata_prefix, fs_conn)
            raise ValueError(
                f"Non-UTF-8 encoding '{options.encoding}' is not supported by Spark's native text writer without fs_conn."
            )
        prepared_df = self._align_text_columns(df, options, metadata_prefix)
        return self._write_native_format(spark, "text", prepared_df, file_path, "append", options, metadata_prefix, fs_conn)

    def _configure_reader(self, reader: DataFrameReader, options: t.Optional[FileOptions], consolidated_paths: t.List[str]) -> DataFrameReader:
        if options and options.row_delimiter and options.row_delimiter != "\n":
            reader = reader.option("lineSep", options.row_delimiter)
        return reader

    def _configure_writer(self, writer: DataFrameWriter, options: t.Optional[FileOptions], file_path: str) -> DataFrameWriter:
        if options and options.row_delimiter:
            writer = writer.option("lineSep", options.row_delimiter)

        compression = self._resolve_compression(options, file_path, self.SUPPORTED_COMPRESSION_CODECS)
        if compression:
            writer = writer.option("compression", compression)
        return writer

    def _align_text_columns(self, df: DataFrame, options: t.Optional[FileOptions], metadata_prefix: str) -> DataFrame:
        """
        Formats and aligns the columns of a Spark DataFrame for raw text writing.
        """
        clean_df = self._drop_metadata_columns(df, metadata_prefix)
        col_delim = options.field_delimiter if (options and options.field_delimiter) else ","
        if len(clean_df.columns) > 1:
            escaped_delim = (
                col_delim
                .replace("\\", "\\\\")
                .replace("'", "\\'")
                .replace("\n", "\\n")
                .replace("\r", "\\r")
                .replace("\t", "\\t")
            )
            columns_str = ", ".join(
                f"COALESCE(CAST(`{col.replace('`', '``')}` AS STRING), '')"
                for col in clean_df.columns
            )
            expr = f"concat_ws('{escaped_delim}', {columns_str}) AS value"
            clean_df = clean_df.selectExpr(expr)
        elif len(clean_df.columns) == 1:
            col_name = clean_df.columns[0].replace("`", "``")
            expr = f"COALESCE(CAST(`{col_name}` AS STRING), '') AS value"
            clean_df = clean_df.selectExpr(expr)
        else:
            return df.sparkSession.createDataFrame([], schema="value STRING")
            
        return clean_df