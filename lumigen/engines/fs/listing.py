from __future__ import annotations
import asyncio
import logging
import queue
import re
import threading
import time
import typing as t
from fsspec.utils import glob_translate

if t.TYPE_CHECKING:
    from fsspec import AbstractFileSystem

logger = logging.getLogger(__name__)


def _translate_fs_error(exc: BaseException) -> BaseException:
    """Translates botocore ClientError via s3fs when available."""
    try:
        from botocore.exceptions import ClientError  # type: ignore
        from s3fs.errors import translate_boto_error  # type: ignore
    except Exception:
        return exc
    if isinstance(exc, ClientError):
        return translate_boto_error(exc)
    return exc


def _bucket_filter(clean_root: str, match_target: str) -> t.Optional[re.Pattern[str]]:
    """Returns a compiled regex matching allowed bucket names when scanning from root."""
    if clean_root != "":
        return None
    first_seg = match_target.lstrip("/").split("/", 1)[0]
    if first_seg and "**" not in first_seg:
        return re.compile(glob_translate(first_seg))
    return None


def _is_file_entry(entry: t.Any) -> bool:
    if not isinstance(entry, dict):
        return False
    raw_name = entry.get("name", "")
    return entry.get("type") == "file" and bool(raw_name) and not raw_name.endswith("/")


def _iter_sync_fallback(
    fs: AbstractFileSystem,
    clean_root: str,
    bucket_re: t.Optional[re.Pattern[str]],
    fatal_errors: t.Tuple[t.Type[BaseException], ...],
    deadline: t.Optional[float],
    max_duration_seconds: t.Optional[float],
    max_scanned_per_prefix: t.Optional[int],
) -> t.Iterator[t.Dict[str, t.Any]]:
    try:
        if clean_root == "":
            raw_buckets = fs.ls("/", detail=True)
            targets = [
                b_name
                for b in raw_buckets
                if (b_name := (b.get("name", "") if isinstance(b, dict) else str(b)).strip("/"))
                and (bucket_re is None or bucket_re.match(b_name))
            ]
        else:
            targets = [clean_root]

        for target in targets:
            if deadline is not None and time.monotonic() >= deadline:
                logger.warning(
                    "Object-store listing reached max_duration_seconds (%.2fs) under '%s'; returning partial results.",
                    max_duration_seconds, clean_root or "/",
                )
                return
            try:
                found = fs.find(target, detail=True)
            except fatal_errors:
                raise
            except (FileNotFoundError, OSError):
                continue
            items = found.values() if isinstance(found, dict) else found
            scanned = 0
            for entry in items:
                if deadline is not None and time.monotonic() >= deadline:
                    logger.warning(
                        "Object-store listing reached max_duration_seconds (%.2fs) under '%s'; returning partial results.",
                        max_duration_seconds, clean_root or "/",
                    )
                    return
                if _is_file_entry(entry):
                    scanned += 1
                    if max_scanned_per_prefix is not None and scanned > max_scanned_per_prefix:
                        logger.info(
                            "Prefix '%s' reached max_scanned_per_prefix (%d); stopping scan of this prefix.",
                            target, max_scanned_per_prefix,
                        )
                        break
                    yield entry
    except fatal_errors:
        raise
    except (FileNotFoundError, OSError):
        return


def _stream_async(
    fs: t.Any,
    clean_root: str,
    bucket_re: t.Optional[re.Pattern[str]],
    include_system_files: bool,
    fatal_errors: t.Tuple[t.Type[BaseException], ...],
    max_concurrency: int,
    fanout_limit: int,
    deadline: t.Optional[float],
    max_duration_seconds: t.Optional[float],
    max_scanned_per_prefix: t.Optional[int],
) -> t.Iterator[t.Dict[str, t.Any]]:
    item_queue: queue.Queue = queue.Queue(maxsize=64)
    stop_event = threading.Event()

    def _is_stopped() -> bool:
        return stop_event.is_set() or (deadline is not None and time.monotonic() >= deadline)

    async def _enqueue(msg: t.Tuple[str, t.Any]) -> bool:
        while not _is_stopped():
            try:
                item_queue.put_nowait(msg)
                return True
            except queue.Full:
                await asyncio.sleep(0.01)
        return False

    def _enqueue_terminal(msg: t.Tuple[str, t.Any]) -> None:
        try:
            item_queue.put_nowait(msg)
            return
        except queue.Full:
            pass
        if stop_event.is_set():
            return
        try:
            item_queue.get_nowait()
            item_queue.put_nowait(msg)
        except (queue.Empty, queue.Full):
            pass

    def _handle_error(exc: BaseException, default: t.Any) -> t.Any:
        err = _translate_fs_error(exc)
        if isinstance(err, fatal_errors):
            raise err
        if isinstance(err, (FileNotFoundError, OSError)):
            return default
        raise exc

    async def _cancel_tasks(tasks: t.List[asyncio.Task]) -> None:
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _producer() -> None:
        active_tasks: t.List[asyncio.Task] = []
        sem = asyncio.Semaphore(max_concurrency)

        async def _list_one_level(prefix_path: str) -> t.List[str]:
            if _is_stopped():
                return []
            bucket, key, _ = fs.split_path(prefix_path)
            if not bucket:
                return []
            clean_key = key.strip("/")
            prefix = f"{clean_key}/" if clean_key else ""
            norm_prefix = prefix_path.rstrip("/")
            batch: t.List[t.Dict[str, t.Any]] = []
            subdirs: t.List[str] = []
            scanned = 0
            try:
                async with sem:
                    if _is_stopped():
                        return []
                    entry_iter = fs._iterdir(bucket, delimiter="/", prefix=prefix)
                    try:
                        async for entry in entry_iter:
                            if _is_stopped():
                                break
                            if _is_file_entry(entry):
                                scanned += 1
                                if max_scanned_per_prefix is not None and scanned > max_scanned_per_prefix:
                                    logger.info(
                                        "Prefix '%s' reached max_scanned_per_prefix (%d); stopping scan of this prefix.",
                                        prefix_path, max_scanned_per_prefix,
                                    )
                                    break
                                batch.append(entry)
                                if len(batch) >= 256:
                                    if not await _enqueue(("data", batch)):
                                        return []
                                    batch = []
                            elif isinstance(entry, dict) and entry.get("type") == "directory":
                                raw_name = entry.get("name", "")
                                stripped = raw_name.rstrip("/")
                                if not raw_name or stripped == norm_prefix:
                                    continue
                                if not include_system_files and stripped.rsplit("/", 1)[-1] == "_temporary":
                                    continue
                                subdirs.append(raw_name)
                    finally:
                        if hasattr(entry_iter, "aclose"):
                            await entry_iter.aclose()
            except Exception as exc:
                return _handle_error(exc, [])

            if batch and not _is_stopped():
                await _enqueue(("data", batch))
            if not subdirs or _is_stopped():
                return []
            # Cap fan-out on huge Hive-partitioned prefixes by listing flat from the parent.
            return subdirs if len(subdirs) <= fanout_limit else [prefix_path]

        async def _stream_flat(target_path: str) -> None:
            if _is_stopped():
                return
            bucket, key, _ = fs.split_path(target_path)
            if not bucket:
                return
            clean_key = key.strip("/")
            prefix = f"{clean_key}/" if clean_key else ""
            batch: t.List[t.Dict[str, t.Any]] = []
            scanned = 0
            try:
                async with sem:
                    if _is_stopped():
                        return
                    entry_iter = fs._iterdir(bucket, delimiter="", prefix=prefix)
                    try:
                        async for entry in entry_iter:
                            if _is_stopped():
                                break
                            if _is_file_entry(entry):
                                scanned += 1
                                if max_scanned_per_prefix is not None and scanned > max_scanned_per_prefix:
                                    logger.info(
                                        "Prefix '%s' reached max_scanned_per_prefix (%d); stopping scan of this prefix.",
                                        target_path, max_scanned_per_prefix,
                                    )
                                    break
                                batch.append(entry)
                                if len(batch) >= 256:
                                    if not await _enqueue(("data", batch)):
                                        return
                                    batch = []
                    finally:
                        if hasattr(entry_iter, "aclose"):
                            await entry_iter.aclose()
            except Exception as exc:
                _handle_error(exc, None)
                return
            if batch and not _is_stopped():
                await _enqueue(("data", batch))

        try:
            if clean_root == "":
                try:
                    raw_buckets = await fs._ls("/", detail=True)
                except Exception as exc:
                    _handle_error(exc, None)
                    return
                initial_prefixes = [
                    b_name
                    for b in raw_buckets
                    if (b_name := (b.get("name", "") if isinstance(b, dict) else str(b)).strip("/"))
                    and (bucket_re is None or bucket_re.match(b_name))
                ]
            else:
                initial_prefixes = [clean_root]

            if not initial_prefixes or _is_stopped():
                return

            active_tasks = [asyncio.create_task(_list_one_level(p)) for p in initial_prefixes]
            level_results = await asyncio.gather(*active_tasks)
            flat_targets = [t_path for group in level_results for t_path in group]
            active_tasks = []

            if not flat_targets or _is_stopped():
                return

            active_tasks = [asyncio.create_task(_stream_flat(t_path)) for t_path in flat_targets]
            await asyncio.gather(*active_tasks)
            active_tasks = []
        except asyncio.CancelledError:
            await _cancel_tasks(active_tasks)
            raise
        except Exception as exc:
            await _cancel_tasks(active_tasks)
            _enqueue_terminal(("error", exc))
        finally:
            _enqueue_terminal(("done", None))

    fut = asyncio.run_coroutine_threadsafe(_producer(), fs.loop)
    try:
        while True:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.warning(
                        "Object-store listing reached max_duration_seconds (%.2fs) under '%s'; returning partial results.",
                        max_duration_seconds, clean_root or "/",
                    )
                    break
                try:
                    msg_type, payload = item_queue.get(timeout=min(remaining, 0.25))
                except queue.Empty:
                    continue
            else:
                msg_type, payload = item_queue.get()
            if msg_type == "done":
                break
            if msg_type == "error":
                raise payload
            for entry in payload:
                yield entry
    finally:
        stop_event.set()
        fut.cancel()
        while True:
            try:
                item_queue.get_nowait()
            except queue.Empty:
                break


def iter_object_store_files(
    fs: AbstractFileSystem,
    root: str,
    match_target: str,
    include_system_files: bool,
    fatal_errors: t.Tuple[t.Type[BaseException], ...],
    max_concurrency: int = 16,
    fanout_limit: int = 64,
    max_duration_seconds: t.Optional[float] = None,
    max_scanned_per_prefix: t.Optional[int] = None,
) -> t.Iterator[t.Dict[str, t.Any]]:
    """
    Concurrently streams file metadata dicts under `root` for object-store backends
    (e.g. S3/SeaweedFS/MinIO) using a 1-level adaptive fan-out followed by flat
    delimiter-free `list_objects_v2` pagination.
    """
    clean_root = root.strip("/")
    bucket_re = _bucket_filter(clean_root, match_target)
    deadline = (time.monotonic() + max_duration_seconds) if max_duration_seconds is not None else None

    can_stream_async = (
        getattr(fs, "loop", None) is not None
        and all(hasattr(fs, attr) for attr in ("_iterdir", "_ls", "split_path"))
    )
    if not can_stream_async:
        return _iter_sync_fallback(
            fs, clean_root, bucket_re, fatal_errors,
            deadline, max_duration_seconds, max_scanned_per_prefix,
        )
    return _stream_async(
        fs, clean_root, bucket_re, include_system_files, fatal_errors,
        max_concurrency, fanout_limit,
        deadline, max_duration_seconds, max_scanned_per_prefix,
    )


def has_matched_ancestor_dir(
    full_path: str,
    norm_root: str,
    pattern: re.Pattern[str],
    require_supported: bool,
    include_system_files: bool,
    handler_factory: t.Any,
    cache: t.Dict[str, bool],
) -> bool:
    """Returns True if any proper parent directory under `norm_root` matches `pattern`."""
    leading_slash = full_path.startswith("/")
    parts = full_path.strip("/").split("/")
    if len(parts) <= 1:
        return False

    prefix = ""
    for seg in parts[:-1]:
        prefix = f"{prefix}/{seg}" if prefix else seg
        if norm_root and (prefix == norm_root or not prefix.startswith(norm_root + "/")):
            continue
        anc = f"/{prefix}" if leading_slash else prefix
        cached = cache.get(anc)
        if cached is None:
            if not include_system_files and seg == "_temporary":
                cached = False
            elif require_supported:
                dir_handler, dir_ext = handler_factory.get_handler_for_path(seg)
                cached = bool(dir_ext and dir_handler is not None and pattern.match(anc))
            else:
                cached = bool(pattern.match(anc))
            cache[anc] = cached
        if cached:
            return True
    return False
