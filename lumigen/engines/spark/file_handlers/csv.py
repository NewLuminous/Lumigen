from __future__ import annotations
import posixpath
import typing as t

if t.TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession, DataFrameReader, DataFrameWriter
    from engines.fs.request_parser import FileRequest, FileOptions
    from engines.fs.clients import FileSystemConnection

from engines.fs.handlers.base import BaseFileHandler
from engines.fs.handlers.csv import CSVFileHandler
from engines.spark.file_handlers.base import BaseSparkFileHandler


class SparkCSVFileHandler(BaseSparkFileHandler):
    """
    Spark File Handler for CSV/TSV format files using Spark's native CSV Data Source.
    """

    USE_DRIVER_SCHEMA_INFERENCE = False
    USES_COMPRESSION_EXTENSION = True
    SUPPORTED_COMPRESSION_CODECS = {"none", "bzip2", "gzip", "lz4", "snappy", "deflate"}
    _JAVA_CHARSET_MAP: t.Dict[str, str] = {
        "utf-8": "UTF-8",
        "utf-8-sig": "UTF-8",
        "utf-16": "UTF-16",
        "utf-16-le": "UTF-16LE",
        "utf-16-be": "UTF-16BE",
        "utf-32": "UTF-32",
        "utf-32-le": "UTF-32LE",
        "utf-32-be": "UTF-32BE",
        "ascii": "US-ASCII",
        "iso8859-1": "ISO-8859-1",
        "latin-1": "ISO-8859-1",
        "latin1": "ISO-8859-1",
        "cp1252": "windows-1252",
    }

    @classmethod
    def _normalize_spark_encoding(cls, encoding: t.Optional[str]) -> str:
        if not encoding:
            return "UTF-8"
        canonical = BaseFileHandler._canonical_encoding(encoding)
        if canonical in cls._JAVA_CHARSET_MAP:
            return cls._JAVA_CHARSET_MAP[canonical]
        if canonical.startswith("iso8859-"):
            return f"ISO-8859-{canonical[len('iso8859-'):]}"
        return canonical

    @staticmethod
    def _is_utf8_sig(options: t.Optional[FileOptions]) -> bool:
        if not options or not options.encoding:
            return False
        return BaseFileHandler._canonical_encoding(options.encoding) == "utf-8-sig"

    @classmethod
    def _is_tsv_filename(cls, filename: str) -> bool:
        stem, ext = posixpath.splitext(filename.lower())
        if ext in cls._COMPRESSION_EXTENSIONS:
            _, ext = posixpath.splitext(stem)
        return ext in (".tsv", ".tab")

    @classmethod
    def _is_tsv_path(cls, path: str) -> bool:
        base_name = path.rstrip("/").rsplit("/", 1)[-1]
        if base_name.startswith("{") and base_name.endswith("}"):
            members = base_name[1:-1].split(",")
            return any(cls._is_tsv_filename(m.strip()) for m in members if m.strip())
        return cls._is_tsv_filename(base_name)

    def _read_hadoop_fs(
        self, spark: SparkSession, files: t.Dict[str, t.Dict[str, t.Any]], consolidated_paths: t.List[str], request: FileRequest, metadata_prefix: str,
        fs_conn: t.Optional[FileSystemConnection] = None
    ) -> DataFrame:
        options = request.options
        custom_multichar_delim = bool(
            options and options.row_delimiter and len(options.row_delimiter) > 1 and options.row_delimiter != "\r\n"
        )
        if custom_multichar_delim:
            raise ValueError(
                f"Custom multi-character 'row_delimiter' ({options.row_delimiter!r}) is not supported for reading CSV files."
            )
        if self._is_utf8_sig(options):
            if fs_conn is not None:
                schemeless_files = {self.strip_scheme(k): v for k, v in files.items()}
                for path in schemeless_files:
                    BaseFileHandler._resolve_compression(
                        path, options, CSVFileHandler.SUPPORTED_COMPRESSION_CODECS
                    )
                return self._read_via_pandas(spark, schemeless_files, request, metadata_prefix, fs_conn)
            raise ValueError(
                "Spark's native CSV reader does not support custom multi-character 'row_delimiter' or 'utf-8-sig' encoding without fs_conn."
            )
        has_glob_or_comma = any(
            any(ch in "\\*?[]{}," for ch in path)
            for path in files
        )
        if has_glob_or_comma and fs_conn is not None:
            schemeless_files = {self.strip_scheme(k): v for k, v in files.items()}
            for path in schemeless_files:
                BaseFileHandler._resolve_compression(
                    path, options, CSVFileHandler.SUPPORTED_COMPRESSION_CODECS
                )
            return self._read_via_pandas(spark, schemeless_files, request, metadata_prefix, fs_conn)
        return self._read_native_format(spark, "csv", files, consolidated_paths, request, metadata_prefix, fs_conn)

    def describe(
        self, spark: SparkSession, files: t.Dict[str, t.Dict[str, t.Any]], request: FileRequest, metadata_prefix: str,
        fs_type: str, fs_conn: t.Optional[FileSystemConnection] = None,
    ) -> DataFrame:
        return self.read(spark, files, request, metadata_prefix, fs_type, fs_conn)

    def _write_hadoop_fs(
        self, spark: SparkSession, df: DataFrame, file_path: str, options: t.Optional[FileOptions], metadata_prefix: str,
        fs_conn: t.Optional[FileSystemConnection] = None,
    ) -> DataFrame:
        multichar_delim = bool(options and options.row_delimiter and len(options.row_delimiter) > 1)
        if multichar_delim or self._is_utf8_sig(options):
            if fs_conn is not None:
                return self._write_via_pandas(df, file_path, options, metadata_prefix, fs_conn)
            raise ValueError(
                "Spark's native CSV writer does not support multi-character 'row_delimiter' or 'utf-8-sig' encoding without fs_conn."
            )
        clean_df = self._write_native_format(spark, "csv", df, file_path, "overwrite", options, metadata_prefix, fs_conn)
        self._ensure_tsv_extension(file_path, fs_conn)
        return clean_df

    def _append_hadoop_fs(
        self, spark: SparkSession, df: DataFrame, file_path: str, options: t.Optional[FileOptions], metadata_prefix: str,
        fs_conn: t.Optional[FileSystemConnection] = None,
    ) -> DataFrame:
        multichar_delim = bool(options and options.row_delimiter and len(options.row_delimiter) > 1)
        if multichar_delim or self._is_utf8_sig(options):
            if fs_conn is not None:
                return self._append_via_pandas(df, file_path, options, metadata_prefix, fs_conn)
            raise ValueError(
                "Spark's native CSV writer does not support multi-character 'row_delimiter' or 'utf-8-sig' encoding without fs_conn."
            )
        clean_df = self._write_native_format(spark, "csv", df, file_path, "append", options, metadata_prefix, fs_conn)
        self._ensure_tsv_extension(file_path, fs_conn)
        return clean_df

    def _configure_reader(self, reader: DataFrameReader, options: t.Optional[FileOptions], consolidated_paths: t.List[str]) -> DataFrameReader:
        encoding_val = self._normalize_spark_encoding(options.encoding if options else None)
        header_val = "true" if (options.header if options is not None else True) else "false" # "true" by default
        quote_val = options.csv_quote_char if (options and options.csv_quote_char) else '"'
        escape_val = options.csv_escape_char if (options and options.csv_escape_char) else "\\"

        is_tsv = any(self._is_tsv_path(p) for p in consolidated_paths)
        # Default to '\t' for TSV files if delimiter was not explicitly customized
        if is_tsv and (not options or options.field_delimiter == ","):
            sep_val = "\t"
        else:
            sep_val = options.field_delimiter if (options and options.field_delimiter) else ","

        reader = (
            reader
            .option("sep", sep_val)
            .option("encoding", encoding_val)
            .option("quote", quote_val)
            .option("escape", escape_val)
            .option("header", header_val)
            .option("inferSchema", "true")
            .option("multiLine", "true")       # Allows multiline values inside quotes (parity with Pandas)
            .option("emptyValue", "")
            .option("nullValue", "")
            .option("nanValue", "NaN")
            .option("unescapedQuoteHandling", "STOP_AT_DELIMITER")
        )

        # Only set custom lineSep if explicitly non-default to preserve Spark's native (\r, \r\n, \n) autodetection
        if options and options.row_delimiter and options.row_delimiter not in ("\n", "\r\n"):
            if len(options.row_delimiter) > 1:
                raise ValueError(
                    f"Spark CSV reader only supports single-character 'lineSep', got {options.row_delimiter!r}."
                )
            reader = reader.option("lineSep", options.row_delimiter)

        if options and options.csv_comment_char:
            reader = reader.option("comment", options.csv_comment_char)

        if options and options.ignore_corrupt_files:
            reader = reader.option("mode", "DROPMALFORMED")
        elif options and options.csv_on_bad_lines:
            mode_map = {
                "error": "FAILFAST",
                "skip": "DROPMALFORMED",
                "warn": "DROPMALFORMED",
            }
            spark_mode = mode_map.get(options.csv_on_bad_lines.lower(), "FAILFAST")
            reader = reader.option("mode", spark_mode)
        else:
            reader = reader.option("mode", "FAILFAST")

        return reader

    def _configure_writer(self, writer: DataFrameWriter, options: t.Optional[FileOptions], file_path: str) -> DataFrameWriter:
        encoding_val = self._normalize_spark_encoding(options.encoding if options else None)
        header_val = "true" if (options.header if options is not None else True) else "false" # "true" by default
        quote_val = options.csv_quote_char if (options and options.csv_quote_char) else '"'
        escape_val = options.csv_escape_char if (options and options.csv_escape_char) else "\\"

        is_tsv = self._is_tsv_path(file_path)
        if is_tsv and (not options or options.field_delimiter == ","):
            sep_val = "\t"
        else:
            sep_val = options.field_delimiter if (options and options.field_delimiter) else ","

        writer = (
            writer
            .option("sep", sep_val)
            .option("encoding", encoding_val)
            .option("quote", quote_val)
            .option("escape", escape_val)
            .option("escapeQuotes", "true")
            .option("header", header_val)
            .option("emptyValue", "")
            .option("nullValue", "")
            .option("nanValue", "NaN")
        )

        if is_tsv:
            writer = writer.option("extension", "tsv")

        if options and options.row_delimiter:
            if len(options.row_delimiter) > 1:
                raise ValueError(
                    f"Spark CSV writer only supports single-character 'lineSep', got {options.row_delimiter!r}."
                )
            writer = writer.option("lineSep", options.row_delimiter)

        compression = self._resolve_compression(options, file_path, self.SUPPORTED_COMPRESSION_CODECS)
        if compression:
            writer = writer.option("compression", compression)

        return writer

    def _ensure_tsv_extension(self, file_path: str, fs_conn: t.Optional[FileSystemConnection], force_tsv: bool = False) -> None:
        """
        Post-process for Spark < 4.0 where CSV writer does not support the `extension` option.
        Renames output part files from .csv to .tsv if the target directory implies a TSV format.
        """
        if not fs_conn:
            return

        is_tsv = force_tsv or self._is_tsv_path(file_path)
        if is_tsv:
            fs = fs_conn.get_fs()
            stripped_path = self.strip_scheme(file_path)
            cleaned_path = stripped_path.rstrip("/") or stripped_path
            try:
                for item in fs.ls(cleaned_path, detail=True):
                    path: str = item["name"]
                    if item.get("type") == "directory" or path.endswith("/"):
                        continue
                    parent_dir, base_name = posixpath.split(path)
                    stem, ext = posixpath.splitext(base_name)
                    comp_ext = ""
                    if ext.lower() in self._COMPRESSION_EXTENSIONS:
                        comp_ext = ext
                        stem, ext = posixpath.splitext(stem)
                    if ext.lower() == ".csv":
                        new_base = f"{stem}.tsv{comp_ext}"
                        if not parent_dir:
                            new_path = new_base
                        elif parent_dir == "/":
                            new_path = f"/{new_base}"
                        else:
                            new_path = f"{parent_dir.rstrip('/')}/{new_base}"
                        BaseFileHandler._move_literal(fs, path, new_path)
            except Exception:
                pass