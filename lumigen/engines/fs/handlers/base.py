from __future__ import annotations
import codecs
import typing as t
import os
import re
import uuid
from abc import ABC, abstractmethod
from glob import has_magic
from fsspec import AbstractFileSystem as _AbstractFS

if t.TYPE_CHECKING:
    from pandas import DataFrame
    from fsspec import AbstractFileSystem
    from engines.fs.request_parser import FileOptions

class BaseFileHandler(ABC):
    USES_COMPRESSION_EXTENSION: bool = False
    _COMPRESSION_EXTENSIONS = frozenset({
        ".gz", ".gzip", ".bz2", ".bzip2", ".zip", ".xz", ".lzma",
        ".zst", ".zstd", ".tar", ".snappy", ".br", ".brotli",
        ".lz4", ".deflate", ".zlib",
    })

    @staticmethod
    def _get_temp_path(file_path: str) -> t.Tuple[str, str]:
        """
        Generates a staging path inside the standard '_temporary/' directory.
        """
        normalized_path = file_path.rstrip("/") or file_path
        parent_dir, base_name = os.path.split(normalized_path)
        if parent_dir in ("", "."):
            tmp_dir = "_temporary"
        elif parent_dir == "/":
            tmp_dir = "/_temporary"
        else:
            tmp_dir = f"{parent_dir.rstrip('/')}/_temporary"

        stem, ext = os.path.splitext(base_name)
        comp_ext = ""
        if ext.lower() in BaseFileHandler._COMPRESSION_EXTENSIONS:
            inner_stem, inner_ext = os.path.splitext(stem)
            if inner_ext:
                stem, ext, comp_ext = inner_stem, inner_ext, ext
        safe_stem = re.sub(r'[\*\?\[\]]', "_", stem)
        tmp_path = f"{tmp_dir}/{uuid.uuid4().hex}-{safe_stem}.tmp{ext}{comp_ext}"
        return tmp_dir, tmp_path

    @staticmethod
    def _canonical_encoding(encoding: str) -> str:
        try:
            return codecs.lookup(encoding).name.lower().replace("_", "-")
        except LookupError:
            return encoding.lower().replace("_", "-")

    @staticmethod
    def _encode_for_append(text: str, encoding: str, existing_bytes: bytes) -> bytes:
        """
        Encodes text for appending to existing bytes without emitting a duplicate
        mid-file BOM for UTF-16/UTF-32/UTF-8-SIG streams.
        """
        norm = BaseFileHandler._canonical_encoding(encoding)
        if existing_bytes:
            if norm == "utf-16":
                if existing_bytes.startswith(b"\xff\xfe"):
                    return text.encode("utf-16-le")
                if existing_bytes.startswith(b"\xfe\xff"):
                    return text.encode("utf-16-be")
            elif norm == "utf-32":
                if existing_bytes.startswith(b"\xff\xfe\x00\x00"):
                    return text.encode("utf-32-le")
                if existing_bytes.startswith(b"\x00\x00\xfe\xff"):
                    return text.encode("utf-32-be")
            elif norm == "utf-8-sig":
                return text.encode("utf-8")
        return text.encode(encoding)

    @staticmethod
    def _drop_metadata_columns(df: DataFrame, metadata_prefix: str) -> DataFrame:
        """
        Helper for subclasses to drop metadata columns prior to writing.
        """
        metadata_cols = [col for col in df.columns if str(col).startswith(metadata_prefix)]
        return df.drop(columns=metadata_cols, errors="ignore")

    def _validate_written_df(self, written_df: t.Optional[DataFrame], method_name: str, metadata_prefix: str) -> None:
        """
        Audits the DataFrame returned by subclass implementations to guarantee no metadata leaked.
        """
        if written_df is None:
            raise ValueError(
                f"Write operation failed: An unexpected empty data state was returned during the write transaction. "
                f"Ensure the subclass implementation of '{method_name}' returns the active DataFrame used during the write operation."
            )
            
        leaked_cols = [c for c in written_df.columns if str(c).startswith(metadata_prefix)]
        if leaked_cols:
            raise ValueError(
                f"Data integrity check failed: The DataFrame returned from '{method_name}' contains reserved system metadata fields: {leaked_cols}. "
                f"Ensure '_drop_metadata_columns()' is called to sanitize the DataFrame before execution."
            )

    @abstractmethod
    def read(self, fs: AbstractFileSystem, file_path: str, options: t.Optional[FileOptions], metadata_prefix: str) -> t.Iterator[DataFrame]:
        """
        Reads a file and yields chunks of DataFrames to prevent out-of-memory errors on massive files.
        """
        pass

    @abstractmethod
    def describe(self, fs: AbstractFileSystem, file_path: str, options: t.Optional[FileOptions], metadata_prefix: str) -> t.Optional[DataFrame]:
        """
        Returns a DataFrame containing exactly one row (i.e. first data row) when possible for lightweight schema inference.
        """
        pass

    @staticmethod
    def _is_object_store_prefix_fs(fs: AbstractFileSystem) -> bool:
        """
        True for object-store backends (e.g. S3/SeaweedFS/MinIO) where directories
        are virtual key prefixes and makedirs()/rmdir() calls are unnecessary.
        """
        protocol = getattr(fs, "protocol", None)
        if isinstance(protocol, str):
            return protocol.lower() in ("s3", "s3a", "s3n")
        if isinstance(protocol, (tuple, list, set, frozenset)):
            return any(str(p).lower() in ("s3", "s3a", "s3n") for p in protocol)
        return False

    @staticmethod
    def _remove_literal_file(fs: AbstractFileSystem, path: str) -> None:
        """
        Removes a single literal file without letting fsspec's expand_path()
        interpret glob metacharacters (e.g. '[1]', '*', '?').
        """
        if BaseFileHandler._uses_default_mv(fs) and hasattr(fs, "rm_file"):
            fs.rm_file(path)
            return
        fs.rm(path)

    @staticmethod
    def _uses_default_mv(fs: AbstractFileSystem) -> bool:
        """
        True for fsspec backends (e.g. S3FileSystem, MemoryFileSystem) that inherit
        AbstractFileSystem.mv(), which expands glob characters and copies/deletes keys.
        """
        fs_dict = getattr(fs, "__dict__", {})
        rename_attr = fs_dict.get("rename")
        mv_attr = fs_dict.get("mv")
        has_custom_rename = rename_attr is not None and getattr(rename_attr, "__func__", None) is not _AbstractFS.rename
        has_custom_mv = mv_attr is not None and getattr(mv_attr, "__func__", None) is not _AbstractFS.mv
        return (
            getattr(type(fs), "mv", None) is _AbstractFS.mv
            and not has_custom_rename
            and not has_custom_mv
        )

    @staticmethod
    def _move_literal(fs: AbstractFileSystem, src: str, dst: str) -> None:
        """
        Moves a single literal path without allowing fsspec's default mv() to
        interpret glob metacharacters (e.g. '[1]') or trigger redundant info() calls.
        """
        if BaseFileHandler._uses_default_mv(fs) and hasattr(fs, "cp_file") and hasattr(fs, "rm_file"):
            fs.cp_file(src, dst)
            fs.rm_file(src)
            return
        fs.rename(src, dst)

    @staticmethod
    def _batch_delete_keys(fs: AbstractFileSystem, keys: t.Sequence[str]) -> None:
        non_magic = [k for k in keys if not has_magic(k)]
        magic = [k for k in keys if has_magic(k)]
        for i in range(0, len(non_magic), 1000):
            batch = non_magic[i : i + 1000]
            try:
                fs.rm(batch)
            except (FileNotFoundError, OSError):
                for key in batch:
                    try:
                        fs.rm_file(key)
                    except (FileNotFoundError, OSError):
                        pass
        for key in magic:
            try:
                fs.rm_file(key)
            except (FileNotFoundError, OSError):
                pass

    def _commit_temp_file(
        self,
        fs: AbstractFileSystem,
        tmp_path: str,
        tmp_dir: str,
        file_path: str,
        target_exists: t.Optional[bool] = None,
        target_is_dir: t.Optional[bool] = None,
    ) -> None:
        """
        Safely moves the staged temp file into place.
        For object-store-style backends overwriting a single file key, replaces it directly
        via cp_file + rm_file to avoid copying the old object twice and to handle literal
        glob characters safely. When overwriting an existing directory on object-store
        backends, backs up its child keys first and restores them if the swap fails.
        """
        clean_target = file_path.rstrip("/") or file_path
        if target_exists is False:
            existed = False
            is_dir = False
        elif target_exists is True and target_is_dir is not None:
            existed = True
            is_dir = target_is_dir
        else:
            try:
                info = fs.info(clean_target)
                existed = True
                is_dir = info.get("type") == "directory"
            except (FileNotFoundError, OSError):
                existed = False
                is_dir = False

        uses_default_mv = self._uses_default_mv(fs)
        if not existed:
            self._move_literal(fs, tmp_path, clean_target)
        elif not is_dir and uses_default_mv and hasattr(fs, "cp_file") and hasattr(fs, "rm_file"):
            fs.cp_file(tmp_path, clean_target)
            fs.rm_file(tmp_path)
        elif is_dir and uses_default_mv and hasattr(fs, "cp_file") and hasattr(fs, "rm_file"):
            backup_dir = f"{tmp_dir}/{uuid.uuid4().hex}.bak"
            child_files: t.List[str] = []
            if hasattr(fs, "find"):
                try:
                    child_files = list(fs.find(clean_target))
                except (FileNotFoundError, OSError):
                    child_files = []

            backed_up: t.List[t.Tuple[str, str]] = []
            originals_deleted = False
            target_stripped = clean_target.strip("/")
            target_prefix_stripped = (target_stripped + "/") if target_stripped else ""
            data_children = [c for c in child_files if not c.endswith("/")]
            try:
                for child in data_children:
                    child_stripped = child.lstrip("/")
                    if target_prefix_stripped and child_stripped.startswith(target_prefix_stripped):
                        rel = child_stripped[len(target_prefix_stripped):]
                    else:
                        rel = child_stripped
                    bak_child = f"{backup_dir}/{rel}"
                    fs.cp_file(child, bak_child)
                    backed_up.append((child, bak_child))
                originals_deleted = True
                self._batch_delete_keys(fs, [orig for orig, _ in backed_up])
                self._force_remove(fs, clean_target)
                fs.cp_file(tmp_path, clean_target)
            except Exception:
                if originals_deleted:
                    for orig_child, bak_child in backed_up:
                        try:
                            fs.cp_file(bak_child, orig_child)
                            fs.rm_file(bak_child)
                        except Exception:
                            pass
                    self._force_remove(fs, backup_dir)
                else:
                    self._batch_delete_keys(fs, [bak for _, bak in backed_up])
                    self._force_remove(fs, backup_dir)
                raise
            try:
                fs.rm_file(tmp_path)
            except (FileNotFoundError, OSError):
                pass
            self._batch_delete_keys(fs, [bak for _, bak in backed_up])
            self._force_remove(fs, backup_dir)
        else:
            backup_path = f"{tmp_dir}/{uuid.uuid4().hex}.bak"
            self._move_literal(fs, clean_target, backup_path)
            try:
                self._move_literal(fs, tmp_path, clean_target)
            except Exception:
                try:
                    self._move_literal(fs, backup_path, clean_target)
                except Exception:
                    pass
                raise
            self._force_remove(fs, backup_path)

        if hasattr(fs, "invalidate_cache"):
            try:
                fs.invalidate_cache(clean_target)
                fs.invalidate_cache(os.path.dirname(clean_target))
            except Exception:
                pass

    def write(
        self,
        fs: AbstractFileSystem,
        df: DataFrame,
        file_path: str,
        options: t.Optional[FileOptions],
        metadata_prefix: str,
        target_exists: t.Optional[bool] = None,
    ) -> None:
        tmp_dir, tmp_path = self._get_temp_path(file_path)
        renamed = False
        try:
            if not self._is_object_store_prefix_fs(fs):
                fs.makedirs(tmp_dir, exist_ok=True)
            # Write data to the temporary file inside _temporary/
            written_df = self._write_impl(fs, df, tmp_path, options, metadata_prefix)
            self._validate_written_df(written_df, "_write_impl", metadata_prefix)
            # Atomically swap temp file into the final destination
            self._commit_temp_file(fs, tmp_path, tmp_dir, file_path, target_exists=target_exists)
            renamed = True
        finally:
            self._cleanup_temp(fs, tmp_path, tmp_dir, remove_tmp_file=not renamed)

    @abstractmethod
    def _write_impl(self, fs: AbstractFileSystem, df: DataFrame, write_path: str, options: t.Optional[FileOptions], metadata_prefix: str) -> DataFrame:
        """
        Writes a DataFrame to a file, overwriting it if it already exists.
        Subclasses must return the DataFrame passed to the writer.
        """
        pass

    def append(
        self,
        fs: AbstractFileSystem,
        df: DataFrame,
        file_path: str,
        options: t.Optional[FileOptions],
        metadata_prefix: str,
        target_exists: t.Optional[bool] = None,
        target_is_dir: t.Optional[bool] = None,
    ) -> None:
        tmp_dir, tmp_path = self._get_temp_path(file_path)
        renamed = False
        try:
            if not self._is_object_store_prefix_fs(fs):
                fs.makedirs(tmp_dir, exist_ok=True)
            written_df = self._append_impl(fs, df, read_path=file_path, write_path=tmp_path, options=options, metadata_prefix=metadata_prefix)
            self._validate_written_df(written_df, "_append_impl", metadata_prefix)
            self._commit_temp_file(
                fs, tmp_path, tmp_dir, file_path,
                target_exists=target_exists,
                target_is_dir=target_is_dir,
            )
            renamed = True
        finally:
            self._cleanup_temp(fs, tmp_path, tmp_dir, remove_tmp_file=not renamed)

    @abstractmethod
    def _append_impl(self, fs: AbstractFileSystem, df: DataFrame, read_path: str, write_path: str, options: t.Optional[FileOptions], metadata_prefix: str) -> DataFrame:
        """
        Appends data to an existing file, validating schema compatibility first.
        Subclasses must return the DataFrame passed to the writer.
        """
        pass

    @staticmethod
    def _force_remove(fs: AbstractFileSystem, path: str) -> None:
        """
        Completely removes a file or directory (including directory markers)
        """
        clean_path = path.rstrip("/")
        if has_magic(clean_path):
            if hasattr(fs, "walk"):
                try:
                    walk_entries = list(fs.walk(clean_path))
                except (FileNotFoundError, OSError):
                    walk_entries = []
                for dirpath, _, filenames in reversed(walk_entries):
                    for fname in filenames:
                        child = f"{dirpath.rstrip('/')}/{fname}" if dirpath else fname
                        try:
                            fs.rm_file(child)
                        except (FileNotFoundError, OSError):
                            pass
                    if hasattr(fs, "rmdir"):
                        try:
                            fs.rmdir(dirpath)
                        except (FileNotFoundError, OSError, NotImplementedError):
                            pass
            if hasattr(fs, "rm_file"):
                try:
                    fs.rm_file(clean_path)
                except (FileNotFoundError, OSError):
                    pass
                try:
                    fs.rm_file(clean_path + "/")
                except (FileNotFoundError, OSError):
                    pass
            if hasattr(fs, "rmdir"):
                try:
                    fs.rmdir(clean_path)
                except (FileNotFoundError, OSError, NotImplementedError):
                    pass
        else:
            try:
                fs.rm(clean_path, recursive=True)
            except (FileNotFoundError, OSError):
                pass
            try:
                fs.rm(clean_path)
            except (FileNotFoundError, OSError):
                pass
            try:
                fs.rm(clean_path + "/")
            except (FileNotFoundError, OSError):
                pass
        if hasattr(fs, "invalidate_cache"):
            try:
                fs.invalidate_cache(clean_path)
                fs.invalidate_cache(os.path.dirname(clean_path))
            except Exception:
                pass

    @staticmethod
    def _cleanup_temp(fs: AbstractFileSystem, tmp_path: str, tmp_dir: str, remove_tmp_file: bool = True) -> None:
        """
        Safely removes orphaned temp files and empty staging directories without
        recursively deleting files created by concurrent writers.
        """
        if remove_tmp_file:
            try:
                BaseFileHandler._remove_literal_file(fs, tmp_path)
            except (FileNotFoundError, OSError):
                pass
        if not BaseFileHandler._is_object_store_prefix_fs(fs):
            try:
                if hasattr(fs, "rmdir"):
                    fs.rmdir(tmp_dir)
            except (FileNotFoundError, OSError, NotImplementedError):
                pass

    @staticmethod
    def _resolve_compression(
        file_path: str = "", 
        options: t.Optional[FileOptions] = None, 
        supported_codecs: t.Optional[t.Collection[str]] = None
    ) -> t.Optional[str]:
        """
        Universal compression resolver for Pandas/fsspec file handlers.
        Resolves aliases and auto-detects compression from the file extension.
        """
        COMPRESSION_MAP: t.Dict[str, str] = {
            "none": "none", "uncompressed": "none",
            "gzip": "gzip", "gz": "gzip",
            "bz2": "bz2", "bzip2": "bz2",
            "zip": "zip",
            "xz": "xz", "lzma": "xz",
            "zstd": "zstd", "zst": "zstd",
            "tar": "tar",
            "snappy": "snappy",
            "brotli": "brotli", "br": "brotli",
            "lz4": "lz4",
            "deflate": "deflate",
            "zlib": "zlib",
        }

        resolved_codec: t.Optional[str] = None

        if options and options.compression_codec and options.compression_codec.strip().lower() != "infer":
            codec_key = options.compression_codec.strip().lower()
            if codec_key not in COMPRESSION_MAP:
                raise ValueError(f"Unknown compression codec '{options.compression_codec}'.")
            resolved_codec = COMPRESSION_MAP[codec_key]
        elif file_path:
            lower_path = file_path.lower()
            for ext, codec in COMPRESSION_MAP.items():
                if ext != "none" and lower_path.endswith(f".{ext}"):
                    resolved_codec = codec
                    break

        if resolved_codec in ("none", "uncompressed"):
            return None

        if resolved_codec and supported_codecs is not None and resolved_codec not in supported_codecs:
            allowed = ", ".join(sorted(supported_codecs))
            raise ValueError(
                f"Compression codec '{resolved_codec}' is not supported for this file format. "
                f"Supported codecs: {allowed}"
            )

        return resolved_codec


class FileHandlerFactory:
    """
    Registry for providing the correct BaseFileHandler based on the file extension.
    """
    _handlers: t.Dict[str, t.Type[BaseFileHandler]] = {}

    @classmethod
    def register(cls, extensions: t.List[str], handler_cls: t.Type[BaseFileHandler]):
        for ext in extensions:
            cls._handlers[ext.lower()] = handler_cls

    @classmethod
    def get_handler(cls, file_ext: str) -> t.Optional[BaseFileHandler]:
        handler_cls = cls._handlers.get(file_ext.lower())
        return handler_cls() if handler_cls else None

    @classmethod
    def get_handler_for_path(cls, file_path: str) -> t.Tuple[t.Optional[BaseFileHandler], str]:
        """
        Resolves the handler and effective format extension for a file path,
        transparently handling compound compression extensions such as '.csv.gz'.
        """
        lower_path = file_path.lower()
        base_without_ext, ext = os.path.splitext(lower_path)
        handler = cls.get_handler(ext)
        if handler is not None:
            return handler, ext

        if ext in BaseFileHandler._COMPRESSION_EXTENSIONS:
            _, inner_ext = os.path.splitext(base_without_ext)
            if inner_ext:
                inner_handler = cls.get_handler(inner_ext)
                if inner_handler is not None and getattr(inner_handler, "USES_COMPRESSION_EXTENSION", False):
                    supported = getattr(inner_handler, "SUPPORTED_COMPRESSION_CODECS", frozenset())
                    try:
                        BaseFileHandler._resolve_compression(lower_path, None, supported)
                        return inner_handler, inner_ext
                    except ValueError:
                        return None, ext

        return None, ext