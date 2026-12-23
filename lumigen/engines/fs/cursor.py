from __future__ import annotations
import typing as t
import logging
import os
import re
import time
import pandas as pd
import pyarrow as pa
import datetime
import uuid
from glob import has_magic
from fsspec.utils import glob_translate
import threading
import queue
from concurrent.futures import ThreadPoolExecutor
import zipfile
import lzma
import tarfile
import zlib

if t.TYPE_CHECKING:
    from fsspec import AbstractFileSystem

from engines.fs.request_parser import FileRequest, FileRequestParser, FileOperationType, FileOptions, RequestParseError
from engines.fs.handlers import BaseFileHandler, FileHandlerFactory
from engines.fs.listing import iter_object_store_files, has_matched_ancestor_dir
from utils.dataset import columns_to_types_from_df, merge_schema_dfs

_EXTRA_FILE_READ_ERRORS: t.List[t.Type[BaseException]] = []
for _mod_name, _attr_path in (
    ("xlrd", ("biffh", "XLRDError")),
    ("python_calamine", ("CalamineError",)),
    ("zstandard", ("ZstdError",)),
    ("openpyxl.utils.exceptions", ("InvalidFileException",)),
):
    try:
        _obj = __import__(_mod_name, fromlist=["*"])
        for _attr in _attr_path:
            _obj = getattr(_obj, _attr)
        _EXTRA_FILE_READ_ERRORS.append(_obj)
    except (ImportError, AttributeError):
        pass

FILE_READ_ERRORS = (
    OSError,               # Storage, network, permission (403), missing file (404)
    EOFError,              # Truncated compressed streams (gzip, bz2, lzma, zstd)
    ValueError,            # Parsing errors (ParserError, EmptyDataError, ArrowInvalid)
    zipfile.BadZipFile,    # Corrupted Excel/ZIP archives
    lzma.LZMAError,        # Corrupted XZ/LZMA archives
    tarfile.TarError,      # Corrupted TAR archives
    zlib.error,            # Corrupted deflate/zlib streams
) + tuple(_EXTRA_FILE_READ_ERRORS)

_HDFS_URI_RE = re.compile(r'^hdfs://(?:[^/]+)?', re.IGNORECASE)
_GENERIC_URI_RE = re.compile(r'^[a-zA-Z][a-zA-Z0-9+.-]*://')
_FATAL_FS_ERRORS = (PermissionError, ConnectionError, TimeoutError)

logger = logging.getLogger(__name__)


class FileSystemCursor:
    METADATA_COLUMN_PREFIX = "_metadata_"

    def __init__(self, fs: AbstractFileSystem):
        self._fs = fs
        self._last_df: t.Optional[pd.DataFrame] = None
        self._chunk_iterator: t.Optional[t.Iterator[pd.DataFrame]] = None
        self._row_iterator: t.Optional[t.Iterator[t.Tuple]] = None
        self._row_iter_started: bool = False
        self._closables: t.List[t.Any] = []

    def close(self) -> None:
        for attr in ("_row_iterator", "_chunk_iterator"):
            it = getattr(self, attr, None)
            setattr(self, attr, None)
            if it is not None and hasattr(it, "close"):
                try:
                    it.close()
                except Exception:
                    pass
        for closable in self._closables:
            if closable is not None and hasattr(closable, "close"):
                try:
                    closable.close()
                except Exception:
                    pass
        self._closables.clear()
        self._row_iter_started = False

    @staticmethod
    def _clean_path(path: str) -> str:
        """
        Removes any RFC 3986 compliant URI scheme (e.g., s3a://, file://, gs://).
        For HDFS, both the scheme and connection authority are removed.
        """
        if not path:
            return path
            
        # HDFS-specific authority stripping (case-insensitive)
        if path.lower().startswith("hdfs://"):
            cleaned = _HDFS_URI_RE.sub('', path)
            return cleaned if cleaned else "/"
            
        # Universal scheme stripping (handles any alphanumeric scheme followed by ://)
        return _GENERIC_URI_RE.sub('', path)

    @staticmethod
    def _normalize_mtime(info: dict) -> t.Optional[datetime.datetime]:
        """
        Converts any fsspec file modification time into a standardized, timezone-aware UTC datetime.
        """
        mtime = None
        for key in ("LastModified", "mtime", "time"):
            val = info.get(key)
            if val is not None:
                mtime = val
                break
        
        if mtime is None or isinstance(mtime, bool):
            return None

        try:
            if pd.isna(mtime):
                return None
        except (TypeError, ValueError):
            pass
            
        # Timezone-aware datetime (e.g., s3fs, sftpfs)
        if isinstance(mtime, datetime.datetime) and mtime.tzinfo is not None:
            return mtime.astimezone(datetime.timezone.utc)
            
        # Timezone-naive datetime (e.g., some HDFS / PyArrow versions)
        if isinstance(mtime, datetime.datetime) and mtime.tzinfo is None:
            return mtime.replace(tzinfo=datetime.timezone.utc)
            
        # Float / Integer epoch timestamp (e.g., LocalFileSystem / os.stat)
        if isinstance(mtime, (int, float)):
            return datetime.datetime.fromtimestamp(mtime, tz=datetime.timezone.utc)
            
        # Pandas / Numpy Timestamp
        if hasattr(mtime, "to_pydatetime"):
            py_dt = mtime.to_pydatetime()
            if py_dt is None:
                return None
            if py_dt.tzinfo is None:
                return py_dt.replace(tzinfo=datetime.timezone.utc)
            return py_dt.astimezone(datetime.timezone.utc)
            
        return None

    def _lazy_glob(self, target_path: str, modified_since: t.Optional[t.Any] = None,
                   require_file_exists: bool = False,
                   require_supported: bool = True, strict_extension_check: bool = False,
                   include_system_files: bool = False,
                   is_pattern: t.Optional[bool] = None,
                   matched_dirs: t.Optional[t.List[str]] = None,
                   handler_factory: t.Any = FileHandlerFactory,
                   max_duration_seconds: t.Optional[float] = None,
                   max_scanned_per_prefix: t.Optional[int] = None) -> t.Iterator[t.Tuple[str, t.Dict[str, t.Any]]]:
        """
        Lazily evaluates glob patterns. Yields file metadata tuples one-by-one.
        Universally replaces fsspec.glob() and fsspec.exists()
        """
        deadline = (time.monotonic() + max_duration_seconds) if max_duration_seconds is not None else None

        def _is_deadline_exceeded() -> bool:
            if deadline is not None and time.monotonic() >= deadline:
                logger.warning(
                    "File listing reached max_duration_seconds (%.2fs) under '%s'; returning partial results.",
                    max_duration_seconds, target_path,
                )
                return True
            return False
        if isinstance(modified_since, datetime.datetime):
            if modified_since.tzinfo is None:
                modified_since = modified_since.replace(tzinfo=datetime.timezone.utc)
            else:
                modified_since = modified_since.astimezone(datetime.timezone.utc)

        use_glob = has_magic(target_path) if is_pattern is None else (is_pattern and has_magic(target_path))
        pre_fetched_listing = None
        listing_fetched = False
        known_is_dir = False

        # Explicit extension validation (compression-aware)
        if require_supported and strict_extension_check and not target_path.endswith("/"):
            target_handler, ext = handler_factory.get_handler_for_path(target_path)
            if ext and (not use_glob or not has_magic(ext)) and target_handler is None:
                ext_lower = ext.lower()
                is_dir = False
                
                # If the path has magic (e.g. **/*.parquet), it's not an absolute directory name.
                # It's an explicit file search for an unsupported type. It can be rejected instantly.
                if not use_glob:
                    # Edge Case: Absolute path might be a directory named with a dot (e.g. /data/my.folder)
                    try:
                        pre_fetched_listing = self._fs.ls(target_path, detail=True)
                        listing_fetched = True
                        clean_target_stripped = target_path.strip("/")
                        
                        exact_file = next(
                            (
                                item for item in pre_fetched_listing
                                if not item.get("name", "").endswith("/")
                                and item.get("name", "").strip("/") == clean_target_stripped
                                and item.get("type") == "file"
                            ),
                            None
                        )
                        # If it's not an exact file, but items were returned, it's a directory
                        if exact_file is None and len(pre_fetched_listing) > 0:
                            is_dir = True
                            known_is_dir = True
                        elif len(pre_fetched_listing) == 0:
                            # Empty directory named with a dot (e.g. /data/v1.0)
                            try:
                                info = self._fs.info(target_path)
                                if info.get("type") == "directory":
                                    is_dir = True
                                    known_is_dir = True
                            except _FATAL_FS_ERRORS:
                                raise
                            except (FileNotFoundError, OSError):
                                pass
                    except _FATAL_FS_ERRORS:
                        raise
                    except (FileNotFoundError, OSError):
                        pass
                
                # If it's a file pattern or a missing path, raise the error.
                if not is_dir:
                    raise ValueError(f"Explicitly requested file extension '{ext_lower}' is not supported.")

        def _matches_filter(path: str, info: t.Dict[str, t.Any]) -> bool:
            if info.get("type") != "file" or path.endswith("/"):
                return False

            if not include_system_files:
                # Ignore Hadoop/Spark staging/system files (including relative '_temporary/...')
                path_parts = [p for p in path.replace("\\", "/").split("/") if p]
                if "_temporary" in path_parts:
                    return False
                basename = path_parts[-1] if path_parts else ""
                if basename in ("_SUCCESS", "_metadata", "_common_metadata") or basename.endswith(".crc"):
                    return False
            
            if require_supported:
                handler, _ = handler_factory.get_handler_for_path(path)
                if handler is None:
                    return False
            if modified_since is not None:
                mtime = self._normalize_mtime(info)
                if mtime is not None and mtime <= modified_since:
                    return False
            return True

        protocol = getattr(self._fs, "protocol", None)
        if isinstance(protocol, str):
            is_local_fs = protocol.lower() in ("file", "local")
        elif isinstance(protocol, (tuple, list, set, frozenset)):
            is_local_fs = any(str(p).lower() in ("file", "local") for p in protocol)
        else:
            is_local_fs = False
        match_target = target_path
        if is_local_fs and use_glob:
            match_target = target_path.replace("\\", "/")
            while match_target.startswith("./"):
                match_target = match_target[2:]

        cwd_prefix = (os.getcwd().replace("\\", "/").rstrip("/") + "/") if (is_local_fs and use_glob and not os.path.isabs(match_target)) else ""
        cwd_prefix_norm = os.path.normcase(cwd_prefix) if cwd_prefix else ""

        def _match_path(p: str) -> str:
            if cwd_prefix:
                p_posix = p.replace("\\", "/")
                if os.path.normcase(p_posix).startswith(cwd_prefix_norm):
                    return p_posix[len(cwd_prefix):]
            if match_target.startswith("/") and not p.startswith("/"):
                return "/" + p
            if not match_target.startswith("/") and p.startswith("/"):
                return p.lstrip("/")
            return p

        seen_paths: t.Set[str] = set()
        seen_dirs: t.Set[str] = set()

        def _traverse_matched_dir(dataset_path: str) -> t.Iterator[t.Tuple[str, t.Dict[str, t.Any]]]:
            norm_dir = dataset_path.rstrip("/")
            if norm_dir in seen_dirs:
                return
            seen_dirs.add(norm_dir)

            # Skip traversing into uncommitted staging directories unless requested
            if not include_system_files and os.path.basename(norm_dir) == "_temporary":
                return

            if BaseFileHandler._is_object_store_prefix_fs(self._fs) and hasattr(self._fs, "find"):
                try:
                    found = self._fs.find(dataset_path, detail=True)
                except _FATAL_FS_ERRORS:
                    raise
                except (FileNotFoundError, OSError):
                    return
                items = found.values() if isinstance(found, dict) else found
                for sub_item in items:
                    if not isinstance(sub_item, dict):
                        continue
                    raw_sub_name = sub_item.get("name", "")
                    if raw_sub_name.endswith("/"):
                        continue
                    sub_path: str = _match_path(raw_sub_name)
                    if sub_item.get("type") == "file" and sub_path not in seen_paths and _matches_filter(sub_path, sub_item):
                        seen_paths.add(sub_path)
                        yield (sub_path, sub_item)
                return

            try:
                sub_item: t.Dict[str, t.Any]
                for sub_item in self._fs.ls(dataset_path, detail=True):
                    raw_sub_name = sub_item.get("name", "")
                    if raw_sub_name.endswith("/") and raw_sub_name.strip("/") == norm_dir.strip("/"):
                        continue
                    sub_path: str = _match_path(raw_sub_name)
                        
                    if sub_item.get("type") == "file":
                        if sub_path not in seen_paths and _matches_filter(sub_path, sub_item):
                            seen_paths.add(sub_path)
                            yield (sub_path, sub_item)
                    elif sub_item.get("type") == "directory":
                        yield from _traverse_matched_dir(sub_path)
            except _FATAL_FS_ERRORS:
                raise
            except (FileNotFoundError, OSError):
                pass

        # SCENARIO A: Absolute Path (Single LS Query Optimization)
        if not use_glob:
            listing = None
            if listing_fetched:
                listing = pre_fetched_listing
            else:
                try:
                    # AWS S3: Missing file -> [], Exact file -> [info], Dir -> [info1, info2]
                    # HDFS: Dir -> [info1, info2], Exact File -> raises ArrowIOError "Not a directory"
                    listing = self._fs.ls(target_path, detail=True)
                except FileNotFoundError:
                    if require_file_exists and os.path.splitext(target_path)[1]:
                        raise FileNotFoundError(f"No such file: '{target_path}'")
                    return
                except _FATAL_FS_ERRORS:
                    raise
                except OSError:
                    # Catch PyArrow's HDFS bug where ls() on a file raises an uncaught generic OSError
                    pass

            if listing is None:
                try:
                    info = self._fs.info(target_path)
                    listing = [info]
                except FileNotFoundError:
                    if require_file_exists and os.path.splitext(target_path)[1]:
                        raise FileNotFoundError(f"No such file: '{target_path}'")
                    return
                except _FATAL_FS_ERRORS:
                    raise
                except OSError:
                    return

            if not listing:
                if known_is_dir:
                    return
                if require_file_exists and os.path.splitext(target_path)[1]:
                    try:
                        info = self._fs.info(target_path)
                        if info.get("type") == "directory":
                            return
                    except _FATAL_FS_ERRORS:
                        raise
                    except (FileNotFoundError, OSError):
                        pass
                    raise FileNotFoundError(f"No such file: '{target_path}'")
                return

            # Normalized path comparison (PyArrow strips leading slashes in paths, so we strip both sides)
            clean_target_stripped = target_path.strip("/")
            
            # Check if listing contains an exact single file match (prevents S3 prefix collision bugs)
            exact_file = next(
                (
                    item for item in listing
                    if not item.get("name", "").endswith("/")
                    and item.get("name", "").strip("/") == clean_target_stripped
                    and item.get("type") == "file"
                ),
                None
            )

            # Case 1: Target is an exact single existing file
            if exact_file is not None:
                if _matches_filter(target_path, exact_file):
                    yield (target_path, exact_file) # Yield exactly what the user asked for
                return

            # Case 2: Target is a directory (recursively traverse nested subdirectories / partitions)
            seen_dirs.add(target_path.rstrip("/"))
            has_nested_dir = any(
                item.get("type") == "directory"
                and not (item.get("name", "").endswith("/") and item.get("name", "").strip("/") == clean_target_stripped)
                for item in listing
            )
            if has_nested_dir and BaseFileHandler._is_object_store_prefix_fs(self._fs) and hasattr(self._fs, "find"):
                try:
                    found = self._fs.find(target_path, detail=True)
                except _FATAL_FS_ERRORS:
                    raise
                except (FileNotFoundError, OSError):
                    return
                items = found.values() if isinstance(found, dict) else found
                scanned = 0
                for sub_item in items:
                    if _is_deadline_exceeded():
                        return
                    if not isinstance(sub_item, dict):
                        continue
                    raw_sub_name = sub_item.get("name", "")
                    if raw_sub_name.endswith("/"):
                        continue
                    if sub_item.get("type") == "file":
                        scanned += 1
                        if max_scanned_per_prefix is not None and scanned > max_scanned_per_prefix:
                            logger.info(
                                "Prefix '%s' reached max_scanned_per_prefix (%d); stopping scan of this prefix.",
                                target_path, max_scanned_per_prefix,
                            )
                            return
                        sub_path: str = _match_path(raw_sub_name)
                        if sub_path not in seen_paths and _matches_filter(sub_path, sub_item):
                            seen_paths.add(sub_path)
                            yield (sub_path, sub_item)
                return
            scanned_in_dir = 0
            for item in listing:
                if _is_deadline_exceeded():
                    return
                raw_name = item.get("name", "")
                if raw_name.endswith("/") and raw_name.strip("/") == clean_target_stripped:
                    continue
                path: str = _match_path(raw_name)
                item_type = item.get("type")
                if item_type == "file":
                    scanned_in_dir += 1
                    if max_scanned_per_prefix is not None and scanned_in_dir > max_scanned_per_prefix:
                        logger.info(
                            "Prefix '%s' reached max_scanned_per_prefix (%d); stopping scan of this prefix.",
                            target_path, max_scanned_per_prefix,
                        )
                        return
                    if path not in seen_paths and _matches_filter(path, item):
                        seen_paths.add(path)
                        yield (path, item)
                elif item_type == "directory":
                    yield from _traverse_matched_dir(path)
            return

        # SCENARIO B: Glob Pattern (Lazy Traversal)
        # Identify the static root directory to start walking from
        idx_star = match_target.find("*") if match_target.find("*") >= 0 else len(match_target)
        idx_qmark = match_target.find("?") if match_target.find("?") >= 0 else len(match_target)
        idx_brace = match_target.find("[") if match_target.find("[") >= 0 else len(match_target)
        min_idx = min(idx_star, idx_qmark, idx_brace)

        if "/" in match_target[:min_idx]:
            last_slash = match_target[:min_idx].rindex("/")
            root = match_target[: last_slash + 1]
            depth = match_target[last_slash + 1 :].count("/") + 1
        else:
            root = ""
            depth = match_target[min_idx + 1 :].count("/") + 1
        if "**" in match_target:
            depth = None # Unlimited depth walk

        # Fix: HDFS throws IllegalArgumentException if root is "".
        if root == "":
            root = "." if is_local_fs else "/"

        pattern = re.compile(glob_translate(match_target))

        if (
            depth is None
            and matched_dirs is None
            and BaseFileHandler._is_object_store_prefix_fs(self._fs)
            and (hasattr(self._fs, "_iterdir") or hasattr(self._fs, "find"))
        ):
            norm_root = root.strip("/")
            ancestor_cache: t.Dict[str, bool] = {}
            obj_iter = iter_object_store_files(
                self._fs, root, match_target, include_system_files, _FATAL_FS_ERRORS,
                max_duration_seconds=max_duration_seconds,
                max_scanned_per_prefix=max_scanned_per_prefix,
            )
            try:
                for entry in obj_iter:
                    raw_name = entry.get("name", "")
                    if not raw_name or raw_name.endswith("/"):
                        continue
                    full_path = _match_path(raw_name)
                    if full_path in seen_paths or not _matches_filter(full_path, entry):
                        continue
                    if pattern.match(full_path) or has_matched_ancestor_dir(
                        full_path, norm_root, pattern, require_supported,
                        include_system_files, handler_factory, ancestor_cache,
                    ):
                        seen_paths.add(full_path)
                        yield (full_path, entry)
            finally:
                obj_iter.close()
            return

        norm_walk_root = root.strip("/")
        prefix_scan_counts: t.Dict[str, int] = {}
        capped_prefixes: t.Set[str] = set()

        def _prefix_key(dirpath: str) -> str:
            dp = dirpath.strip("/")
            if norm_walk_root and dp.startswith(norm_walk_root + "/"):
                rel = dp[len(norm_walk_root) + 1 :]
                first = rel.split("/", 1)[0]
                return f"{norm_walk_root}/{first}"
            return dp.split("/", 1)[0] if dp else norm_walk_root

        try:
            for dirpath, dirs, files in self._fs.walk(root, maxdepth=depth, detail=True):
                if _is_deadline_exceeded():
                    return
                pkey = _prefix_key(dirpath)
                if max_scanned_per_prefix is not None and pkey in capped_prefixes:
                    dirs.clear()
                    continue
                # Check exact file matches
                for name, info in files.items():
                    if _is_deadline_exceeded():
                        return
                    if max_scanned_per_prefix is not None:
                        count = prefix_scan_counts.get(pkey, 0) + 1
                        prefix_scan_counts[pkey] = count
                        if count > max_scanned_per_prefix:
                            capped_prefixes.add(pkey)
                            dirs.clear()
                            logger.info(
                                "Prefix '%s' reached max_scanned_per_prefix (%d); stopping scan of this prefix.",
                                pkey or "/", max_scanned_per_prefix,
                            )
                            break
                    full_path: str = _match_path(info["name"])
                    if full_path not in seen_paths and pattern.match(full_path) and _matches_filter(full_path, info):
                        seen_paths.add(full_path)
                        yield (full_path, info)

                # Check if a directory matches the pattern (i.e. it's a Spark Dataset)
                for d in list(dirs.keys()):
                    if not include_system_files and d == "_temporary":
                        del dirs[d]
                        continue

                    should_match_dir = not require_supported
                    if not should_match_dir:
                        dir_handler, dir_ext = handler_factory.get_handler_for_path(d)
                        should_match_dir = bool(dir_ext and dir_handler is not None)
                    if should_match_dir:
                        dir_full_path = _match_path(f"{dirpath}/{d}".replace("//", "/"))
                        if pattern.match(dir_full_path):
                            del dirs[d]
                            if matched_dirs is not None:
                                matched_dirs.append(dir_full_path)
                            yield from _traverse_matched_dir(dir_full_path)
        except _FATAL_FS_ERRORS:
            raise
        except (FileNotFoundError, OSError):
            return

    def _infer_unified_schema(self, files: t.Dict[str, t.Dict[str, t.Any]], parsed_request: FileRequest) -> pd.DataFrame:
        """
        Quickly scans the headers/metadata of all matched files in parallel and merges them to determine the global, unified schema.
        Returns the combined DataFrame, retaining the rows for downstream schema inference.
        """
        ignore_corrupt = parsed_request.options.ignore_corrupt_files if parsed_request.options else False

        df_list: t.List[pd.DataFrame] = []
        if len(files) == 1:
            path, info = next(iter(files.items()))
            try:
                res = self._describe_single_file(path, info, parsed_request.options)
                if res is not None:
                    df_list.append(res)
            except Exception as e:
                if ignore_corrupt and isinstance(e, FILE_READ_ERRORS):
                    logger.warning(f"Ignored corrupted/unreadable file schema for '{path}': {e}")
                else:
                    logger.error(f"Failed to inspect schema for file: '{path}'")
                    raise e
        else:
            executor = ThreadPoolExecutor(max_workers=parsed_request.concurrency)
            cancelled = False
            try:
                futures = {
                    executor.submit(self._describe_single_file, path, info, parsed_request.options): path
                    for path, info in files.items()
                }
                for future in futures:
                    path = futures[future]
                    try:
                        res = future.result()
                        if res is not None:
                            df_list.append(res)
                    except Exception as e:
                        if ignore_corrupt and isinstance(e, FILE_READ_ERRORS):
                            logger.warning(f"Ignored corrupted/unreadable file schema for '{path}': {e}")
                        else:
                            logger.error(f"Failed to inspect schema for file: '{path}'")
                            cancelled = True
                            for pending in futures:
                                pending.cancel()
                            raise e
            finally:
                executor.shutdown(wait=not cancelled, cancel_futures=cancelled)

        return merge_schema_dfs(df_list)

    def _ensure_row_iterator(self) -> t.Optional[t.Iterator[t.Tuple]]:
        if self._row_iterator is None and self._chunk_iterator is not None:
            chunk_stream = self._chunk_iterator

            def row_generator():
                for chunk in chunk_stream:
                    yield from chunk.itertuples(index=False, name=None)

            self._row_iterator = row_generator()
        return self._row_iterator

    def execute(self, request: str, payload: t.Optional[t.Any] = None, **kwargs) -> None:
        self.close()
        self._last_df = None

        try:
            parsed_request = FileRequestParser.parse(request)
        except RequestParseError as e:
            logger.error(f"Failed to execute request due to parsing error.", exc_info=e)
            raise

        is_pattern = bool(parsed_request.file_pattern)
        if parsed_request.operation == FileOperationType.READ:
            target_path = self._clean_path(parsed_request.file_pattern or parsed_request.file_path)
            files = dict(self._lazy_glob(
                target_path, parsed_request.modified_since,
                require_file_exists=True, require_supported=True, strict_extension_check=True,
                is_pattern=is_pattern,
            ))
            if not files:
                return

            ignore_corrupt = parsed_request.options.ignore_corrupt_files if parsed_request.options else False

            # Fast path for single-file READ: avoid reading the file twice via describe()
            if len(files) == 1:
                path, info = next(iter(files.items()))
                raw_chunks = self._read_file_chunks(path, info, parsed_request.options)
                self._closables.append(raw_chunks)

                first_chunk: t.Optional[pd.DataFrame] = None
                try:
                    first_chunk = next(raw_chunks, None)
                except Exception as e:
                    if ignore_corrupt and isinstance(e, FILE_READ_ERRORS):
                        logger.warning(f"Ignored unreadable file '{path}': {e}")
                        return
                    logger.error(f"Failed to read file: '{path}'")
                    raise

                if first_chunk is not None:
                    self._last_df = first_chunk

                    def single_file_stream(first: pd.DataFrame, rest: t.Iterator[pd.DataFrame], p: str):
                        try:
                            yield first
                            yield from rest
                        except Exception as exc:
                            if ignore_corrupt and isinstance(exc, FILE_READ_ERRORS):
                                logger.warning(f"Ignored unreadable file '{p}' during streaming: {exc}")
                            else:
                                raise
                        finally:
                            if hasattr(rest, "close"):
                                rest.close()

                    self._chunk_iterator = single_file_stream(first_chunk, raw_chunks, path)
                    return

                # File had 0 data rows: fall back to describe() so header-only CSV / 0-row ORC keeps schema
                unified_schema_df = self._infer_unified_schema(files, parsed_request)
                if len(unified_schema_df.columns) == 0:
                    return
                self._last_df = unified_schema_df
                return

            # Resolve Global Schema before streaming begins
            unified_schema_df = self._infer_unified_schema(files, parsed_request)
            if len(unified_schema_df.columns) == 0:
                return

            # Instantly populates .description properly
            self._last_df = unified_schema_df
            self._chunk_iterator = self._generate_read_chunks(files, parsed_request, unified_schema_df)
        elif parsed_request.operation == FileOperationType.DESCRIBE:
            target_path = self._clean_path(parsed_request.file_pattern or parsed_request.file_path)
            files = dict(self._lazy_glob(
                target_path, parsed_request.modified_since,
                require_file_exists=True, require_supported=True, strict_extension_check=True,
                is_pattern=is_pattern,
            ))
            if not files:
                self._last_df = pd.DataFrame(columns=["field", "type"])
                return

            unified_schema_df = self._infer_unified_schema(files, parsed_request)
            if len(unified_schema_df.columns) > 0:
                self._last_df = pd.DataFrame(
                    {"field": name, "type": dtype.sql()}
                    for name, dtype in columns_to_types_from_df(unified_schema_df).items()
                )
            else:
                self._last_df = pd.DataFrame(columns=["field", "type"])
            self._row_iterator = self._last_df.itertuples(index=False, name=None)
        elif parsed_request.operation == FileOperationType.WRITE:
            if isinstance(payload, pd.DataFrame):
                df = payload
            else:
                raise ValueError(f"Unsupported payload type: {type(payload)}.")
            
            cleaned_path = self._clean_path(parsed_request.file_path)
            self._write_single_file(df, cleaned_path, parsed_request.options)
        elif parsed_request.operation == FileOperationType.APPEND:
            if isinstance(payload, pd.DataFrame):
                df = payload
            else:
                raise ValueError(f"Unsupported payload type: {type(payload)}.")
            
            cleaned_path = self._clean_path(parsed_request.file_path)
            self._append_single_file(df, cleaned_path, parsed_request.options)
        elif parsed_request.operation == FileOperationType.REMOVE:
            target_path = self._clean_path(parsed_request.file_pattern or parsed_request.file_path)
            use_glob_rm = is_pattern and has_magic(target_path)
            if not use_glob_rm and parsed_request.modified_since is None:
                self._remove_literal_path(target_path)
            else:
                matched_dirs: t.List[str] = []
                files_to_remove = [
                    path for path, _ in self._lazy_glob(
                        target_path,
                        parsed_request.modified_since,
                        require_supported=False,
                        include_system_files=True,
                        is_pattern=is_pattern,
                        matched_dirs=matched_dirs if parsed_request.modified_since is None else None,
                    )
                ]
                if files_to_remove:
                    if any(has_magic(p) for p in files_to_remove):
                        for file_path in files_to_remove:
                            self._remove_literal_path(file_path)
                    else:
                        try:
                            self._fs.rm(files_to_remove, recursive=True)
                        except Exception:
                            for file_path in files_to_remove:
                                self._remove_literal_path(file_path)
                for dir_path in matched_dirs:
                    BaseFileHandler._force_remove(self._fs, dir_path)
        elif parsed_request.operation == FileOperationType.LIST:
            target_path = self._clean_path(parsed_request.file_pattern or parsed_request.file_path)
            self._last_df = pd.DataFrame({
                "file_path": pd.Series(dtype="str"),
                "file_name": pd.Series(dtype="str"),
                "file_size": pd.Series(dtype="int64"),
                "file_modification_time": pd.Series(dtype="datetime64[ns, UTC]") 
            })

            def list_generator():
                glob_gen = self._lazy_glob(
                    target_path,
                    parsed_request.modified_since,
                    require_supported=True,
                    is_pattern=is_pattern,
                    max_duration_seconds=parsed_request.max_duration_seconds,
                    max_scanned_per_prefix=parsed_request.max_scanned_per_prefix,
                )
                try:
                    for path, info in glob_gen:
                        yield (path, os.path.basename(path), info.get("Size", info.get("size")), self._normalize_mtime(info))
                finally:
                    glob_gen.close()
            self._row_iterator = list_generator()
        else:
            raise NotImplementedError(f"Operation {parsed_request.operation} is not implemented.")

    def _generate_read_chunks(self, files: t.Dict[str, t.Dict[str, t.Any]], parsed_request: FileRequest, unified_schema_df: t.Optional[pd.DataFrame] = None) -> t.Iterator[pd.DataFrame]:
        ignore_corrupt = parsed_request.options.ignore_corrupt_files if parsed_request.options else False
        # Bounding the queue forces background threads to pause reading if the consumer gets too slow.
        max_queue = max(1, parsed_request.concurrency) * 2
        chunk_queue: queue.Queue = queue.Queue(maxsize=max_queue)
        master_columns = list(unified_schema_df.columns) if unified_schema_df is not None else None
        stop_event = threading.Event()

        def _safe_put(item: t.Tuple[str, t.Any]) -> bool:
            while not stop_event.is_set():
                try:
                    chunk_queue.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def worker(path, info):
            if stop_event.is_set():
                return
            try:
                for chunk_df in self._read_file_chunks(path, info, parsed_request.options):
                    if stop_event.is_set():
                        return

                    if master_columns is not None:
                        # Missing columns become NaN. Unwanted extra columns are dropped.
                        processed_df = chunk_df.reindex(columns=master_columns)
                    else:
                        processed_df = chunk_df

                    if not _safe_put(("data", processed_df)):
                        return
            except Exception as e:
                _safe_put(("error", (e, path)))

        def manager():
            executor: t.Optional[ThreadPoolExecutor] = None
            futures: t.List[t.Any] = []
            try:
                executor = ThreadPoolExecutor(max_workers=parsed_request.concurrency)
                for p, i in files.items():
                    if stop_event.is_set():
                        break
                    futures.append(executor.submit(worker, p, i))
                for f in futures:
                    if stop_event.is_set():
                        f.cancel()
                        continue
                    try:
                        f.result()
                    except Exception as e:
                        _safe_put(("error", (e, "manager")))
            except Exception as e:
                _safe_put(("error", (e, "manager")))
            finally:
                if executor is not None:
                    if stop_event.is_set():
                        for f in futures:
                            f.cancel()
                        executor.shutdown(wait=False, cancel_futures=True)
                    else:
                        executor.shutdown(wait=True)
                _safe_put(("done", None))

        threading.Thread(target=manager, daemon=True).start()
        try:
            while True:
                msg_type, payload = chunk_queue.get()
                if msg_type == "done":
                    break
                elif msg_type == "error":
                    if isinstance(payload, tuple) and len(payload) == 2:
                        exc, err_path = payload
                    else:
                        exc, err_path = payload, "unknown"

                    if ignore_corrupt and isinstance(exc, FILE_READ_ERRORS):
                        logger.warning(f"Ignored unreadable file '{err_path}' during streaming: {exc}")
                    else:
                        raise exc
                elif msg_type == "data":
                    yield payload
        finally:
            stop_event.set()
            # Drain buffered items so any blocked producer wakes up and exits promptly
            while True:
                try:
                    chunk_queue.get_nowait()
                except queue.Empty:
                    break

    def _read_file_chunks(self, file_path: str, file_info: t.Dict[str, t.Any], file_options: FileOptions) -> t.Iterator[pd.DataFrame]:
        file_path = self._clean_path(file_path)
        handler, _ = FileHandlerFactory.get_handler_for_path(file_path)
        if not handler:
            return 
        
        chunk_gen = handler.read(self._fs, file_path, file_options, self.METADATA_COLUMN_PREFIX)
        try:
            for df in chunk_gen:
                if df is not None and not df.empty:
                    df[self.METADATA_COLUMN_PREFIX+"file_path"] = file_path
                    df[self.METADATA_COLUMN_PREFIX+"file_name"] = os.path.basename(file_path)
                    df[self.METADATA_COLUMN_PREFIX+"file_size"] = file_info.get("Size", file_info.get("size"))
                    df[self.METADATA_COLUMN_PREFIX+"file_modification_time"] = self._normalize_mtime(file_info)
                    yield df
        finally:
            if hasattr(chunk_gen, "close"):
                chunk_gen.close()
    
    def _describe_single_file(self, file_path: str, file_info: t.Optional[t.Dict[str, t.Any]] = None, file_options: t.Optional[FileOptions] = None) -> t.Optional[pd.DataFrame]:
        handler, _ = FileHandlerFactory.get_handler_for_path(file_path)
        if not handler:
            return None

        info = file_info or {}
        df = handler.describe(self._fs, file_path, file_options, self.METADATA_COLUMN_PREFIX)
        if df is not None and len(df.columns) > 0:
            df[self.METADATA_COLUMN_PREFIX+"file_path"] = file_path
            df[self.METADATA_COLUMN_PREFIX+"file_name"] = os.path.basename(file_path)
            df[self.METADATA_COLUMN_PREFIX+"file_size"] = info.get("Size", info.get("size"))
            df[self.METADATA_COLUMN_PREFIX+"file_modification_time"] = self._normalize_mtime(info)
        return df
    
    def _remove_literal_path(self, path: str) -> None:
        try:
            info = self._fs.info(path)
        except FileNotFoundError:
            return

        if info.get("type") == "file":
            BaseFileHandler._remove_literal_file(self._fs, path)
            return

        if BaseFileHandler._uses_default_mv(self._fs) and hasattr(self._fs, "rm_file") and hasattr(self._fs, "find"):
            try:
                children = list(self._fs.find(path))
            except FileNotFoundError:
                children = []
            non_magic_children = [c for c in children if not has_magic(c)]
            magic_children = [c for c in children if has_magic(c)]
            for i in range(0, len(non_magic_children), 1000):
                batch = non_magic_children[i : i + 1000]
                try:
                    self._fs.rm(batch)
                except (FileNotFoundError, OSError):
                    for child in batch:
                        try:
                            self._fs.rm_file(child)
                        except (FileNotFoundError, OSError):
                            pass
            for child in magic_children:
                try:
                    self._fs.rm_file(child)
                except (FileNotFoundError, OSError):
                    pass
            BaseFileHandler._force_remove(self._fs, path)
        elif has_magic(path):
            BaseFileHandler._force_remove(self._fs, path)
        else:
            self._fs.rm(path, recursive=True)

    def _write_single_file(
        self,
        df: pd.DataFrame,
        file_path: str,
        file_options: t.Optional[FileOptions] = None,
        target_exists: t.Optional[bool] = None,
    ) -> None:
        try:
            handler, _ = FileHandlerFactory.get_handler_for_path(file_path)
            if not handler:
                raise ValueError(f"Unsupported file format for writing: {file_path}")
            
            handler.write(
                self._fs, df, file_path, file_options, self.METADATA_COLUMN_PREFIX,
                target_exists=target_exists,
            )
        except Exception as e:
            logger.error(f"Failed to write file to {file_path}.", exc_info=e)
            raise

    def _append_single_file(self, df: pd.DataFrame, file_path: str, file_options: t.Optional[FileOptions] = None) -> None:
        cleaned_path = self._clean_path(file_path)

        # Single info() check avoids redundant HEAD retries on object stores and handles literal glob characters
        try:
            target_info = self._fs.info(cleaned_path)
        except FileNotFoundError:
            return self._write_single_file(df, cleaned_path, file_options, target_exists=False)

        is_dir = target_info.get("type") == "directory"
        if is_dir:
            dir_no_slash = cleaned_path.rstrip("/")
            dir_handler, ext = FileHandlerFactory.get_handler_for_path(dir_no_slash)
            target_handler: t.Optional[BaseFileHandler] = dir_handler
            sample_path = dir_no_slash
            if dir_handler is None:
                ext = ""
            # If directory name lacks a recognized extension, peek inside to infer the format from existing files.
            if not ext:
                for existing_path, _ in self._lazy_glob(cleaned_path, require_supported=True, is_pattern=False):
                    found_handler, found_ext = FileHandlerFactory.get_handler_for_path(existing_path)
                    if found_handler is not None and found_ext:
                        target_handler = found_handler
                        ext = found_ext
                        sample_path = existing_path
                        break
            if not ext or target_handler is None:
                raise ValueError(f"Cannot determine file format for appending to directory '{cleaned_path}'.")

            if getattr(target_handler, "USES_COMPRESSION_EXTENSION", False):
                codec = BaseFileHandler._resolve_compression(
                    sample_path,
                    file_options,
                    getattr(target_handler, "SUPPORTED_COMPRESSION_CODECS", None),
                )
                if codec:
                    comp_ext_map = {
                        "gzip": ".gz",
                        "bz2": ".bz2",
                        "xz": ".xz",
                        "zstd": ".zst",
                        "zip": ".zip",
                        "tar": ".tar",
                    }
                    ext += comp_ext_map.get(codec, "")

            new_part_name = f"part-00000-{uuid.uuid4()}-c000{ext}"
            new_part_path = f"{dir_no_slash}/{new_part_name}"
            # Write as a brand new single file inside the dataset directory
            self._write_single_file(df, new_part_path, file_options, target_exists=False)
            return

        try:
            handler, _ = FileHandlerFactory.get_handler_for_path(cleaned_path)
            if not handler:
                raise ValueError(f"Unsupported file format for appending: {cleaned_path}")
            
            handler.append(
                self._fs, df, cleaned_path, file_options, self.METADATA_COLUMN_PREFIX,
                target_exists=True,
                target_is_dir=False,
            )
        except Exception as e:
            logger.error(f"Failed to append data to file {cleaned_path}.", exc_info=e)
            raise

    def _release_closables(self) -> None:
        for closable in self._closables:
            if closable is not None and hasattr(closable, "close"):
                try:
                    closable.close()
                except Exception:
                    pass
        self._closables.clear()

    def fetchdf(self) -> pd.DataFrame:
        if self._chunk_iterator is not None and not self._row_iter_started:
            chunk_iter = self._chunk_iterator
            self._chunk_iterator = None
            self._row_iterator = None
            try:
                chunks = list(chunk_iter)
            finally:
                self._release_closables()
            if not chunks:
                return self._last_df.iloc[0:0] if self._last_df is not None else pd.DataFrame()
            return pd.concat(chunks, ignore_index=True)

        if self._last_df is None:
            return pd.DataFrame()

        row_iter = self._ensure_row_iterator()
        if row_iter is None:
            return self._last_df.iloc[0:0] # Preserves schema
            
        try:
            remaining_rows = list(row_iter)
        finally:
            self._chunk_iterator = None
            self._row_iterator = None
            self._release_closables()
        if not remaining_rows:
            return self._last_df.iloc[0:0] # Return empty df with matching schema

        # Construct dataframe preserving actual row types (avoid lossy casts from 1-row describe schema)
        df = pd.DataFrame(remaining_rows, columns=self._last_df.columns)
        for col in df.columns:
            target_dtype = self._last_df[col].dtype
            cur_dtype = df[col].dtype
            if cur_dtype == target_dtype:
                continue
            if pd.api.types.is_object_dtype(target_dtype):
                continue
            # Never truncate float -> int, narrow integers/floats, or convert between bool and non-bool
            if pd.api.types.is_integer_dtype(target_dtype) and pd.api.types.is_float_dtype(cur_dtype):
                continue
            if pd.api.types.is_integer_dtype(target_dtype) and pd.api.types.is_integer_dtype(cur_dtype):
                if target_dtype.itemsize < cur_dtype.itemsize or target_dtype.kind != cur_dtype.kind:
                    continue
            if pd.api.types.is_float_dtype(target_dtype) and pd.api.types.is_float_dtype(cur_dtype):
                if target_dtype.itemsize < cur_dtype.itemsize:
                    continue
            if pd.api.types.is_bool_dtype(target_dtype) != pd.api.types.is_bool_dtype(cur_dtype):
                continue
            if (
                hasattr(pd, "ArrowDtype")
                and isinstance(target_dtype, pd.ArrowDtype)
                and pa.types.is_date(target_dtype.pyarrow_dtype)
            ):
                continue
            if pd.api.types.is_datetime64_any_dtype(target_dtype):
                try:
                    is_tz_target = isinstance(target_dtype, pd.DatetimeTZDtype) or (
                        hasattr(pd, "ArrowDtype")
                        and isinstance(target_dtype, pd.ArrowDtype)
                        and getattr(target_dtype.pyarrow_dtype, "tz", None) is not None
                    )
                    df[col] = pd.to_datetime(df[col], utc=is_tz_target)
                except Exception:
                    pass
                continue
            if pd.api.types.is_object_dtype(cur_dtype):
                continue
            try:
                df[col] = df[col].astype(target_dtype)
            except Exception:
                pass
        return df
        
    def fetchone(self) -> t.Optional[t.Tuple]:
        self._row_iter_started = True
        row_iter = self._ensure_row_iterator()
        if row_iter is None:
            return None
        return next(row_iter, None)
    
    def fetchmany(self, size: int = 1) -> t.List[t.Tuple]:
        self._row_iter_started = True
        row_iter = self._ensure_row_iterator()
        if row_iter is None:
            return []
        
        results = []
        for _ in range(size):
            row = next(row_iter, None)
            if row is None:
                break
            results.append(row)
        return results

    def fetchall(self) -> t.List[t.Tuple]:
        self._row_iter_started = True
        row_iter = self._ensure_row_iterator()
        if row_iter is None:
            return []
        try:
            return list(row_iter)
        finally:
            self._chunk_iterator = None
            self._row_iterator = None
            self._release_closables()
    
    @property
    def description(self) -> t.Optional[t.List[t.Tuple]]:
        if self._last_df is None:
            return []
        
        return list((col_name, str(col_type), None, None, None, None, True) for col_name, col_type in zip(self._last_df.columns, self._last_df.dtypes))
    
    @property
    def rowcount(self) -> int:
        return -1 # row count is unknown until iteration finishes