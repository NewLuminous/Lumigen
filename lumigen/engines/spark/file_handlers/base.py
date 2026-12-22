from __future__ import annotations
import typing as t
import logging
from abc import ABC, abstractmethod
from collections import defaultdict
import os
import posixpath
import re
import pandas as pd
import uuid

if t.TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession, DataFrameReader, DataFrameWriter
    from engines.fs.request_parser import FileRequest, FileOptions
    from engines.fs.clients import FileSystemConnection

from engines.fs.handlers.base import BaseFileHandler
from utils.dataset import DataFrameConverter

logger = logging.getLogger(__name__)


class BaseSparkFileHandler(ABC):
    SUPPORTED_FILE_SYSTEMS: set = {
        "hdfs", "s3",
    }

    # Threshold above which Spark's distributed mergeSchema is prefered over driver-side threaded schema inference.
    DRIVER_SCHEMA_INFERENCE_THRESHOLD = 1000
    USE_DRIVER_SCHEMA_INFERENCE: bool = True
    USES_COMPRESSION_EXTENSION: bool = False
    _COMPRESSION_EXTENSIONS = frozenset({
        ".gz", ".gzip", ".bz2", ".bzip2", ".zip", ".xz", ".lzma",
        ".zst", ".zstd", ".tar", ".snappy", ".br", ".brotli",
        ".lz4", ".deflate", ".zlib",
    })

    def read(
        self, spark: SparkSession, files: t.Dict[str, t.Dict[str, t.Any]], request: FileRequest, metadata_prefix: str,
        fs_type: str, fs_conn: t.Optional[FileSystemConnection] = None,
    ) -> DataFrame:
        if fs_type == "hdfs":
            hdfs_files = {}
            for path, info in files.items():
                no_scheme_path = self.strip_scheme(path)
                if not no_scheme_path.startswith("/"):
                    no_scheme_path = "/" + no_scheme_path
                hdfs_files["hdfs://" + no_scheme_path] = info
            consolidated_paths = self._consolidate_paths(list(hdfs_files.keys()))

            df = self._read_hadoop_fs(spark, hdfs_files, consolidated_paths, request, metadata_prefix, fs_conn)
        elif fs_type == "s3":
            s3_files = {}
            for path, info in files.items():
                no_scheme_path = self.strip_scheme(path).lstrip("/")
                s3_files["s3a://" + no_scheme_path] = info
            consolidated_paths = self._consolidate_paths(list(s3_files.keys()))

            df = self._read_hadoop_fs(spark, s3_files, consolidated_paths, request, metadata_prefix, fs_conn)
        else:
            df = self._read_via_pandas(spark, files, request, metadata_prefix, fs_conn)

        # Validate and populate metadata columns
        has_metadata = False
        try:
            df.select("_metadata")
            has_metadata = True
        except Exception:
            pass
        metadata_cols = ["file_path", "file_name", "file_size", "file_modification_time"]
        if has_metadata:
            metadata_struct = df["_metadata"]
            missing_metadata_exprs = [
                metadata_struct[suffix].alias(metadata_prefix + suffix)
                for suffix in metadata_cols
                if (metadata_prefix + suffix) not in df.columns
            ]
            if missing_metadata_exprs:
                df = df.select("*", *missing_metadata_exprs)
        for suffix in metadata_cols:
            col_name = metadata_prefix + suffix
            if col_name not in df.columns:
                class_name = self.__class__.__name__
                expected_list = [metadata_prefix + col for col in metadata_cols]
                raise NotImplementedError(
                    f"The reader subclass '{class_name}' returned a DataFrame missing the required metadata column: '{col_name}', "
                    f"and the native '_metadata' column is not present in the schema to extract it from.\n"
                    f"To resolve this, the subclass's internal read implementations must return a DataFrame "
                    f"populated with the following 4 metadata columns: {expected_list}, "
                    f"or read from a data source that natively exposes the '_metadata' struct."
                )

        # Standardize metadata columns
        return self._standardize_metadata_columns(df, metadata_prefix)

    @staticmethod
    def _standardize_metadata_columns(df: DataFrame, metadata_prefix: str) -> DataFrame:
        path_col = metadata_prefix + "file_path"
        time_col = metadata_prefix + "file_modification_time"
        if path_col not in df.columns and time_col not in df.columns:
            return df

        path_col_sql = f"`{path_col.replace('`', '``')}`"
        time_col_sql = f"`{time_col.replace('`', '``')}`"

        clean_path_expr = f"""CASE
            WHEN LOWER({path_col_sql}) LIKE 'hdfs://%' THEN COALESCE(NULLIF(regexp_replace({path_col_sql}, '(?i)^hdfs://(?:[^/]+)?', ''), ''), '/')
            ELSE regexp_replace({path_col_sql}, '^[a-zA-Z][a-zA-Z0-9+.-]*://', '')
        END AS {path_col_sql}"""

        # Standardize modification time to TIMESTAMP to match FileSystemCursor (datetime64[ns, UTC])
        formatted_time_expr = f"CAST({time_col_sql} AS TIMESTAMP) AS {time_col_sql}"

        select_exprs = []
        for col_name in df.columns:
            if col_name == path_col:
                select_exprs.append(clean_path_expr)
            elif col_name == time_col:
                select_exprs.append(formatted_time_expr)
            else:
                select_exprs.append(f"`{col_name.replace('`', '``')}`")
        return df.selectExpr(*select_exprs)

    def _read_native_format(
        self, spark: SparkSession, format_name: str,
        files: t.Dict[str, t.Dict[str, t.Any]], consolidated_paths: t.List[str], request: FileRequest, metadata_prefix: str,
        fs_conn: t.Optional[FileSystemConnection] = None,
    ) -> DataFrame:
        """
        Shared native Spark read execution engine.
        """
        file_count = len(files)
        if file_count == 0:
            return self.create_empty_metadata_df(spark, metadata_prefix)

        ignore_corrupt_str = "true" if (request.options and request.options.ignore_corrupt_files) else "false"
        reader = (
            spark.read.format(format_name)
            .option("ignoreCorruptFiles", ignore_corrupt_str)
            .option("ignoreMissingFiles", ignore_corrupt_str)
        )

        # Driver-Side Schema Inference Heuristic
        if self.USE_DRIVER_SCHEMA_INFERENCE and fs_conn and file_count <= self.DRIVER_SCHEMA_INFERENCE_THRESHOLD:
            try:
                schemeless_files = {self.strip_scheme(k): v for k, v in files.items()}
                fs_cursor = fs_conn.cursor()
                cursor_meta_prefix = getattr(fs_cursor, "METADATA_COLUMN_PREFIX", None)
                unified_schema_df = fs_cursor._infer_unified_schema(schemeless_files, request)
                if unified_schema_df is not None and len(unified_schema_df.columns) > 0:
                    spark_schema_df = DataFrameConverter.to_spark(unified_schema_df, spark)
                    expected_df = self._drop_metadata_columns(spark_schema_df, metadata_prefix)
                    if (
                        isinstance(cursor_meta_prefix, str)
                        and cursor_meta_prefix
                        and cursor_meta_prefix != metadata_prefix
                    ):
                        expected_df = self._drop_metadata_columns(expected_df, cursor_meta_prefix)
                    expected_schema = expected_df.schema
                    if len(expected_schema) > 0:
                        reader = reader.schema(expected_schema)
                    else:
                        reader = reader.option("mergeSchema", "true")
                else:
                    reader = reader.option("mergeSchema", "true")
            except Exception as e:
                logger.warning("Driver-side schema inference failed; falling back to mergeSchema.", exc_info=e)
                reader = reader.option("mergeSchema", "true")
        # Native Distributed Schema Merging
        else:
            reader = reader.option("mergeSchema", "true")

        reader = self._configure_reader(reader, request.options, consolidated_paths)
        load_paths = [self._escape_hadoop_glob(p) if p in files else p for p in consolidated_paths]
        return reader.load(load_paths)

    def _configure_reader(self, reader: DataFrameReader, options: t.Optional[FileOptions], consolidated_paths: t.List[str]) -> DataFrameReader:
        """
        Hook for subclasses to configure the PySpark DataFrameReader builder by chaining any options, schemas, or custom configurations.
        """
        return reader

    @abstractmethod
    def _read_hadoop_fs(
        self, spark: SparkSession, files: t.Dict[str, t.Dict[str, t.Any]], consolidated_paths: t.List[str], request: FileRequest, metadata_prefix: str,
        fs_conn: t.Optional[FileSystemConnection] = None
    ) -> DataFrame:
        """
        Handles reading from storage backends backed by Hadoop's FileSystem Java API.
        """
        pass

    def _read_via_pandas(
        self, spark: SparkSession, files: t.Dict[str, t.Dict[str, t.Any]], request: FileRequest, metadata_prefix: str,
        fs_conn: t.Optional[FileSystemConnection],
    ) -> DataFrame:
        """
        Streams chunks on the Driver.
        """
        if not fs_conn:
            raise ValueError("A valid FileSystemConnection (fs_conn) must be provided to read files via Pandas.")

        # Controls Python-to-JVM Serialization (keeps Python RAM bounded)
        PANDAS_BATCH_SIZE = 10
        
        # Controls JVM Lineage Truncation (keeps Spark Job Execution overhead low)
        SPARK_CHECKPOINT_INTERVAL = 10

        fs_cursor = fs_conn.cursor()
        cursor_meta_prefix = getattr(fs_cursor, "METADATA_COLUMN_PREFIX", None)
        accumulated_df: t.Optional[DataFrame] = None
        pandas_batch: t.List[pd.DataFrame] = []
        batch_schema_key: t.Optional[t.Tuple[t.Tuple[t.Any, str], ...]] = None
        converted_df_counter = 0

        def _flush_batch() -> None:
            nonlocal accumulated_df, converted_df_counter, batch_schema_key
            if not pandas_batch:
                return
            merged_pdf = pandas_batch[0] if len(pandas_batch) == 1 else pd.concat(pandas_batch, ignore_index=True)
            spark_chunk = DataFrameConverter.to_spark(merged_pdf, spark)
            pandas_batch.clear()
            batch_schema_key = None

            if accumulated_df is None:
                accumulated_df = spark_chunk
            else:
                # PySpark dynamically merges schemas and fills nulls for missing columns
                accumulated_df = accumulated_df.unionByName(spark_chunk, allowMissingColumns=True)

            converted_df_counter += 1
            # Truncate lineage to release JVM Heap memory in batches
            if converted_df_counter % SPARK_CHECKPOINT_INTERVAL == 0:
                accumulated_df = accumulated_df.localCheckpoint(eager=True)

        for chunk_df in fs_cursor._generate_read_chunks(files, request):
            if chunk_df is not None and not chunk_df.empty:
                chunk_schema_key = tuple((c, str(dt)) for c, dt in zip(chunk_df.columns, chunk_df.dtypes))
                if pandas_batch and chunk_schema_key != batch_schema_key:
                    _flush_batch()
                pandas_batch.append(chunk_df)
                batch_schema_key = chunk_schema_key
                if len(pandas_batch) >= PANDAS_BATCH_SIZE:
                    _flush_batch()

        _flush_batch()

        if accumulated_df is None:
            if files:
                try:
                    schemeless_files = {self.strip_scheme(k): v for k, v in files.items()}
                    unified_schema_df = fs_cursor._infer_unified_schema(schemeless_files, request)
                    if unified_schema_df is not None and len(unified_schema_df.columns) > 0:
                        empty_schema_df = unified_schema_df if unified_schema_df.empty else unified_schema_df.iloc[0:0]
                        return self._remap_metadata_prefix(
                            DataFrameConverter.to_spark(empty_schema_df, spark),
                            cursor_meta_prefix,
                            metadata_prefix,
                        )
                except Exception as e:
                    logger.warning("Failed to infer schema for empty files via Pandas; falling back to metadata-only schema.", exc_info=e)
            return self.create_empty_metadata_df(spark, metadata_prefix)

        return self._remap_metadata_prefix(accumulated_df, cursor_meta_prefix, metadata_prefix)

    def describe(
        self, spark: SparkSession, files: t.Dict[str, t.Dict[str, t.Any]], request: FileRequest, metadata_prefix: str,
        fs_type: str, fs_conn: t.Optional[FileSystemConnection] = None,
    ) -> DataFrame:
        if not fs_conn:
            lazy_spark_df = self.read(spark, files, request, metadata_prefix, fs_type, fs_conn)
            return lazy_spark_df
        else:
            schemeless_files = {self.strip_scheme(k): v for k, v in files.items()}
            fs_cursor = fs_conn.cursor()
            cursor_meta_prefix = getattr(fs_cursor, "METADATA_COLUMN_PREFIX", None)
            unified_schema_df = fs_cursor._infer_unified_schema(schemeless_files, request)
            if unified_schema_df is not None and len(unified_schema_df.columns) > 0:
                remapped_df = self._remap_metadata_prefix(
                    DataFrameConverter.to_spark(unified_schema_df, spark),
                    cursor_meta_prefix,
                    metadata_prefix,
                )
                return self._standardize_metadata_columns(remapped_df, metadata_prefix)
            else:
                return self.create_empty_metadata_df(spark, metadata_prefix)

    @staticmethod
    def _remap_metadata_prefix(df: DataFrame, source_prefix: t.Optional[str], target_prefix: str) -> DataFrame:
        if not isinstance(source_prefix, str) or not source_prefix or source_prefix == target_prefix:
            return df
        for col_name in list(df.columns):
            if col_name.startswith(source_prefix):
                new_name = target_prefix + col_name[len(source_prefix):]
                df = df.withColumnRenamed(col_name, new_name)
        return df

    @staticmethod
    def _drop_metadata_columns(df: DataFrame, metadata_prefix: str) -> DataFrame:
        """
        Helper for subclasses to drop metadata columns prior to writing.
        """
        metadata_cols = [c for c in df.columns if c.startswith(metadata_prefix)]
        return df.drop(*metadata_cols) if metadata_cols else df

    def _validate_written_df(self, written_df: t.Optional[DataFrame], method_name: str, metadata_prefix: str) -> None:
        """
        Audits the PySpark DataFrame returned by subclass implementations to guarantee no metadata leaked.
        """
        if written_df is None:
            raise ValueError(
                f"Write operation failed: An unexpected empty data state was returned during the write transaction. "
                f"Ensure the subclass implementation of '{method_name}' returns the active DataFrame used during the write operation."
            )
            
        leaked_cols = [c for c in written_df.columns if c.startswith(metadata_prefix)]
        if leaked_cols:
            raise ValueError(
                f"Data integrity check failed: The DataFrame returned from '{method_name}' contains reserved system metadata fields: {leaked_cols}. "
                f"Ensure '_drop_metadata_columns()' is called to sanitize the DataFrame before execution."
            )

    def write(
        self, spark: SparkSession, df: DataFrame, file_path: str, options: t.Optional[FileOptions], metadata_prefix: str,
        fs_type: str, fs_conn: t.Optional[FileSystemConnection] = None,
    ) -> None:
        """
        Writes a DataFrame to a file, overwriting it if it already exists.
        """
        method_name = "_write_impl"
        if fs_type == "hdfs":
            no_scheme_path = self.strip_scheme(file_path)
            if not no_scheme_path.startswith("/"):
                no_scheme_path = "/" + no_scheme_path

            method_name = "_write_hadoop_fs"
            written_df = self._write_hadoop_fs(spark, df, "hdfs://" + no_scheme_path, options, metadata_prefix, fs_conn)
        elif fs_type == "s3":
            no_scheme_path = self.strip_scheme(file_path).lstrip("/")
            method_name = "_write_hadoop_fs"
            written_df = self._write_hadoop_fs(spark, df, "s3a://" + no_scheme_path, options, metadata_prefix, fs_conn)
        else:
            method_name = "_write_via_pandas"
            written_df = self._write_via_pandas(df, file_path, options, metadata_prefix, fs_conn)

        self._validate_written_df(written_df, method_name, metadata_prefix)

    def _write_native_format(
        self, spark: SparkSession, format_name: str, df: DataFrame,
        file_path: str, mode: str, options: t.Optional[FileOptions], metadata_prefix: str,
        fs_conn: t.Optional[FileSystemConnection] = None,
    ) -> DataFrame:
        """
        Shared native Spark write/append execution engine.
        Converts single files to dataset directories automatically when mode='append'.
        """
        clean_df = self._drop_metadata_columns(df, metadata_prefix)

        writer = clean_df.write.format(format_name).mode(mode)
        writer = self._configure_writer(writer, options, file_path)

        if mode == "append":
            self._promote_file_to_dataset_dir(file_path, fs_conn)

        writer.save(file_path)
        return clean_df

    def _configure_writer(self, writer: DataFrameWriter, options: t.Optional[FileOptions], file_path: str) -> DataFrameWriter:
        """
        Hook for subclasses to configure the PySpark DataFrameWriter builder by chaining any options.
        """
        return writer

    @abstractmethod
    def _write_hadoop_fs(
        self, spark: SparkSession, df: DataFrame, file_path: str, options: t.Optional[FileOptions], metadata_prefix: str,
        fs_conn: t.Optional[FileSystemConnection] = None,
    ) -> DataFrame:
        """
        Writes a DataFrame to a file, overwriting it if it already exists.
        Subclasses must return the DataFrame passed to the writer.
        """
        pass

    def _write_via_pandas(
        self, df: DataFrame, file_path: str, options: t.Optional[FileOptions], metadata_prefix: str,
        fs_conn: t.Optional[FileSystemConnection] = None,
    ) -> DataFrame:
        if not fs_conn:
            raise ValueError("FileSystemConnection (fs_conn) is required for writing files via Pandas.")

        clean_df = self._drop_metadata_columns(df, metadata_prefix)
        pdf = DataFrameConverter.to_pandas(clean_df)
        stripped = self.strip_scheme(file_path)
        cleaned_path = stripped.rstrip("/") or stripped
        fs_conn.cursor()._write_single_file(pdf, cleaned_path, options)
        return clean_df

    def append(
        self, spark: SparkSession, df: DataFrame, file_path: str, options: t.Optional[FileOptions], metadata_prefix: str,
        fs_type: str, fs_conn: t.Optional[FileSystemConnection] = None,
    ) -> None:
        """
        Appends data to an existing file/dataset, validating schema compatibility first.
        """
        method_name = "_append_impl"
        if fs_type == "hdfs":
            no_scheme_path = self.strip_scheme(file_path)
            if not no_scheme_path.startswith("/"):
                no_scheme_path = "/" + no_scheme_path

            method_name = "_append_hadoop_fs"
            written_df = self._append_hadoop_fs(spark, df, "hdfs://" + no_scheme_path, options, metadata_prefix, fs_conn)
        elif fs_type == "s3":
            no_scheme_path = self.strip_scheme(file_path).lstrip("/")
            method_name = "_append_hadoop_fs"
            written_df = self._append_hadoop_fs(spark, df, "s3a://" + no_scheme_path, options, metadata_prefix, fs_conn)
        else:
            method_name = "_append_via_pandas"
            written_df = self._append_via_pandas(df, file_path, options, metadata_prefix, fs_conn)

        self._validate_written_df(written_df, method_name, metadata_prefix)

    @abstractmethod
    def _append_hadoop_fs(
        self, spark: SparkSession, df: DataFrame, file_path: str, options: t.Optional[FileOptions], metadata_prefix: str,
        fs_conn: t.Optional[FileSystemConnection] = None,
    ) -> DataFrame:
        """
        Appends a DataFrame to a distributed storage dataset natively.
        Subclasses must return the DataFrame passed to the writer.
        """
        pass

    def _append_via_pandas(
        self, df: DataFrame, file_path: str, options: t.Optional[FileOptions], metadata_prefix: str,
        fs_conn: t.Optional[FileSystemConnection] = None,
    ) -> DataFrame:
        if not fs_conn:
            raise ValueError("FileSystemConnection (fs_conn) is required for appending files via Pandas.")

        clean_df = self._drop_metadata_columns(df, metadata_prefix)
        pdf = DataFrameConverter.to_pandas(clean_df)
        stripped = self.strip_scheme(file_path)
        cleaned_path = stripped.rstrip("/") or stripped
        fs_conn.cursor()._append_single_file(pdf, cleaned_path, options)
        return clean_df

    @staticmethod
    def strip_scheme(path: str) -> str:
        """
        Removes any RFC 3986 compliant URI scheme (e.g., s3a://, file://, gs://).
        For HDFS, both the scheme and connection authority are removed.
        """
        if not path:
            return path
            
        # HDFS-specific authority stripping
        if path.lower().startswith("hdfs://"):
            cleaned = re.sub(r'^hdfs://(?:[^/]+)?', '', path, flags=re.IGNORECASE)
            return cleaned if cleaned else "/"
            
        # Universal scheme stripping (handles any alphanumeric scheme followed by ://)
        return re.sub(r'^[a-zA-Z][a-zA-Z0-9+.-]*://', '', path)

    @staticmethod
    def _escape_hadoop_glob(path: str) -> str:
        """Escapes Hadoop glob metacharacters so literal filenames are not interpreted as globs."""
        return re.sub(r'([\\*?\[\]{}])', r'\\\1', path)

    @staticmethod
    def _consolidate_paths(paths: t.List[str], max_files_per_brace: int = 50) -> t.List[str]:
        """
        Groups and minimizes file paths to optimize Py4J transmission and Spark's directory listings.
        """
        if not paths or len(paths) <= 10:
            return paths

        def _join(parent: str, name: str) -> str:
            if not parent or parent.endswith("/"):
                return f"{parent}{name}"
            return f"{parent}/{name}"

        special_chars = set(",{}*?[]\\")
        dir_to_files = defaultdict(list)
        standalone_paths: t.List[str] = []

        for p in paths:
            idx = p.rfind("/")
            if idx == -1:
                parent, filename = "", p
            elif idx == 0:
                parent, filename = "/", p[1:]
            elif p[:idx + 1].endswith(":///"):
                parent, filename = p[:idx + 1], p[idx + 1:]
            else:
                parent, filename = p[:idx], p[idx + 1:]

            if any(ch in special_chars for ch in filename) or any(ch in special_chars for ch in parent):
                standalone_paths.append(p)
            else:
                dir_to_files[parent].append(filename)

        compacted_patterns: t.List[str] = []
        for parent, filenames in dir_to_files.items():
            if len(filenames) == 1:
                compacted_patterns.append(_join(parent, filenames[0]))
            else:
                # Chunk filenames to keep pattern string length safe for Hadoop URI parsing
                for i in range(0, len(filenames), max_files_per_brace):
                    chunk = filenames[i : i + max_files_per_brace]
                    if len(chunk) == 1:
                        compacted_patterns.append(_join(parent, chunk[0]))
                    else:
                        brace_expr = "{" + ",".join(chunk) + "}"
                        compacted_patterns.append(_join(parent, brace_expr))

        compacted_patterns.extend(standalone_paths)
        return compacted_patterns

    def _promote_file_to_dataset_dir(self, file_path: str, fs_conn: t.Optional[FileSystemConnection]) -> None:
        """
        If file_path exists as a single binary file,
        converts it into a dataset directory containing the single file 
        formatted as an exact Spark part-file (part-00000-[uuid]-c000.ext).
        This prevents Spark's FileOutputCommitter from wiping out the single file during mode('append').
        """
        if not fs_conn:
            return

        fs = fs_conn.get_fs()
        cleaned_path = fs_conn.cursor()._clean_path(file_path)
        target_dir = cleaned_path.rstrip("/") or cleaned_path
        try:
            info = fs.info(target_dir)
        except FileNotFoundError:
            return

        if info.get("type") != "file":
            return

        parent_dir, base_name = posixpath.split(target_dir)
        stem, ext = posixpath.splitext(base_name)
        if ext.lower() in self._COMPRESSION_EXTENSIONS:
            _, inner_ext = posixpath.splitext(stem)
            if inner_ext:
                ext = inner_ext + ext

        spark_part_name = f"part-00000-{uuid.uuid4()}-c000{ext}"

        # Stage in a temporary directory to avoid ENOTDIR (Not a directory) path collisions
        tmp_name = f"_legacy_tmp_{uuid.uuid4().hex[:8]}"
        if not parent_dir:
            temp_dir = tmp_name
        elif parent_dir == "/":
            temp_dir = f"/{tmp_name}"
        else:
            temp_dir = f"{parent_dir.rstrip('/')}/{tmp_name}"

        temp_file_path = f"{temp_dir}/{spark_part_name}"
        target_part_path = f"{target_dir}/{spark_part_name}"

        is_object_store = BaseFileHandler._is_object_store_prefix_fs(fs)
        if not is_object_store and hasattr(fs, "makedirs"):
            fs.makedirs(temp_dir, exist_ok=True)

        # Move single file to temporary directory
        try:
            BaseFileHandler._move_literal(fs, target_dir, temp_file_path)
        except Exception:
            try:
                BaseFileHandler._force_remove(fs, temp_dir)
            except Exception:
                try:
                    if hasattr(fs, "rmdir"):
                        fs.rmdir(temp_dir)
                except Exception:
                    pass
            raise

        # Re-create target path as a directory and move the file inside
        try:
            if not is_object_store and hasattr(fs, "makedirs"):
                fs.makedirs(target_dir, exist_ok=True)
            BaseFileHandler._move_literal(fs, temp_file_path, target_part_path)
        except Exception:
            if not is_object_store:
                try:
                    if hasattr(fs, "rmdir"):
                        fs.rmdir(target_dir)
                    else:
                        BaseFileHandler._force_remove(fs, target_dir)
                except Exception:
                    pass
            restored = False
            try:
                BaseFileHandler._move_literal(fs, temp_file_path, target_dir)
                restored = True
            except Exception:
                pass
            if restored:
                try:
                    BaseFileHandler._force_remove(fs, temp_dir)
                except Exception:
                    pass
            raise

        try:
            BaseFileHandler._force_remove(fs, temp_dir)
        except Exception:
            pass

    @staticmethod
    def create_empty_metadata_df(spark: SparkSession, metadata_prefix: str) -> DataFrame:
        """
        Creates an empty PySpark DataFrame with the standard metadata columns schema.
        """
        schema_str = (
            f"{metadata_prefix}file_path STRING, "
            f"{metadata_prefix}file_name STRING, "
            f"{metadata_prefix}file_size BIGINT, "
            f"{metadata_prefix}file_modification_time TIMESTAMP"
        )
        return spark.createDataFrame([], schema=schema_str)

    @staticmethod
    def _resolve_compression(
        options: t.Optional[FileOptions] = None, 
        file_path: str = "", 
        supported_codecs: t.Optional[t.Collection[str]] = None
    ) -> t.Optional[str]:
        """
        Universal compression resolver for PySpark file handlers.
        Maps common aliases to canonical Spark compression codec names.
        """
        SPARK_COMPRESSION_MAP: t.Dict[str, str] = {
            "none": "none", "uncompressed": "none",
            "gzip": "gzip", "gz": "gzip",
            "bzip2": "bzip2", "bz2": "bzip2",
            "zip": "zip",
            "xz": "xz", "lzma": "xz",
            "tar": "tar",
            "deflate": "deflate",
            "snappy": "snappy",
            "lz4": "lz4",
            "zstd": "zstd", "zst": "zstd",
            "lzo": "lzo",
            "zlib": "zlib",
            "brotli": "brotli", "br": "brotli",
        }

        resolved_codec: t.Optional[str] = None

        if options and options.compression_codec and options.compression_codec.strip().lower() != "infer":
            codec_key = options.compression_codec.strip().lower()
            if codec_key not in SPARK_COMPRESSION_MAP:
                raise ValueError(f"Unknown compression codec '{options.compression_codec}'.")
            resolved_codec = SPARK_COMPRESSION_MAP[codec_key]
        elif file_path:
            lower_path = file_path.rstrip("/").lower()
            for ext, codec in SPARK_COMPRESSION_MAP.items():
                if ext not in ("none", "uncompressed") and lower_path.endswith(f".{ext}"):
                    resolved_codec = codec
                    break

        if resolved_codec is not None and supported_codecs is not None and resolved_codec not in supported_codecs:
            allowed = ", ".join(sorted(supported_codecs))
            raise ValueError(
                f"Compression codec '{resolved_codec}' is not supported by Spark for this format. "
                f"Supported codecs: {allowed}"
            )

        return resolved_codec


class SparkFileHandlerFactory:
    """
    Registry for providing the correct BaseSparkFileHandler based on the file extension.
    """
    _handlers: t.Dict[str, t.Type[BaseSparkFileHandler]] = {}

    @classmethod
    def register(cls, extensions: t.List[str], handler_cls: t.Type[BaseSparkFileHandler]):
        for ext in extensions:
            cls._handlers[ext.lower()] = handler_cls

    @classmethod
    def get_handler(cls, file_ext: str) -> t.Optional[BaseSparkFileHandler]:
        handler_cls = cls._handlers.get(file_ext.lower())
        return handler_cls() if handler_cls else None

    @classmethod
    def get_handler_for_path(cls, file_path: str) -> t.Tuple[t.Optional[BaseSparkFileHandler], str]:
        """
        Resolves the handler and effective format extension for a file path,
        transparently handling compound compression extensions such as '.csv.gz'.
        """
        lower_path = file_path.rstrip("/").lower()
        base_without_ext, ext = os.path.splitext(lower_path)
        handler = cls.get_handler(ext)
        if handler is not None:
            return handler, ext

        if ext in BaseSparkFileHandler._COMPRESSION_EXTENSIONS:
            _, inner_ext = os.path.splitext(base_without_ext)
            if inner_ext:
                inner_handler = cls.get_handler(inner_ext)
                if inner_handler is not None and getattr(inner_handler, "USES_COMPRESSION_EXTENSION", False):
                    supported = getattr(inner_handler, "SUPPORTED_COMPRESSION_CODECS", frozenset())
                    try:
                        BaseSparkFileHandler._resolve_compression(None, lower_path, supported)
                        return inner_handler, inner_ext
                    except ValueError:
                        return None, ext

        return None, ext