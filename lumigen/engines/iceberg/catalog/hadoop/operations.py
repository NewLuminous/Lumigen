"""TableOperations implementation mirroring Iceberg's ``HadoopTableOperations``."""

from __future__ import annotations

import gzip
import logging
import os
import re
import threading
import typing as t
import uuid
from enum import Enum

from pyiceberg.catalog import Catalog
from pyiceberg.exceptions import CommitFailedException, ValidationException
from pyiceberg.io import FileIO
from pyiceberg.table import TableProperties
from pyiceberg.table.metadata import TableMetadata, TableMetadataUtil
from pyiceberg.typedef import UTF8
from pyiceberg.utils.config import Config

from .filesystem import (
    HadoopFileSystem,
    canonical_lock_key,
    canonicalize_table_location,
    child_basename,
    is_local_scheme,
    is_object_store_scheme,
    is_s3_scheme,
    join_uri,
    parse_bool,
    strip_scheme,
)
from .locks import LockManager

logger = logging.getLogger(__name__)


class VersionAlreadyExistsError(CommitFailedException):
    """Raised when a commit loses a race because the target version file already exists."""

VERSION_HINT_FILENAME = "version-hint.text"
METADATA_COMPRESSION = "write.metadata.compression-codec"
METADATA_COMPRESSION_DEFAULT = "none"
TABLE_METADATA_FILE_EXTENSION = ".metadata.json"
OLD_GZIP_METADATA_FILE_EXTENSION = ".metadata.json.gz"
VERSION_PATTERN = re.compile(r"^v([^.]*)\..*")


class MetadataCodec(Enum):
    """Metadata file compression codecs matching ``TableMetadataParser.Codec``."""

    NONE = ""
    GZIP = ".gz"

    @property
    def file_extension(self) -> str:
        return f"{self.value}{TABLE_METADATA_FILE_EXTENSION}"

    @property
    def old_file_extension(self) -> str:
        return f"{TABLE_METADATA_FILE_EXTENSION}{self.value}"

    @classmethod
    def from_name(cls, codec_name: str | None) -> MetadataCodec:
        if codec_name is None:
            raise ValueError("Codec name is null")
        try:
            return cls[codec_name.strip().upper()]
        except KeyError as exc:
            raise ValueError(f"Invalid codec name: {codec_name}") from exc

    @classmethod
    def from_file_name(cls, file_name: str) -> MetadataCodec:
        if TABLE_METADATA_FILE_EXTENSION not in file_name:
            raise ValueError(f"{file_name} is not a valid metadata file")
        if file_name.endswith(OLD_GZIP_METADATA_FILE_EXTENSION):
            return cls.GZIP
        without_suffix = file_name[: file_name.rfind(TABLE_METADATA_FILE_EXTENSION)]
        if without_suffix.endswith(cls.GZIP.value):
            return cls.GZIP
        return cls.NONE


def read_table_metadata(io: FileIO, location: str) -> TableMetadata:
    """Read Iceberg table metadata supporting both ``.gz.metadata.json`` and legacy ``.metadata.json.gz``."""
    codec = MetadataCodec.from_file_name(location)
    with io.new_input(location).open() as stream:
        raw = stream.read()
    if codec is MetadataCodec.GZIP:
        raw = gzip.decompress(raw)
    text = raw.decode(UTF8) if isinstance(raw, (bytes, bytearray)) else raw
    return TableMetadataUtil.parse_raw(text)


def serialize_table_metadata(metadata: TableMetadata, codec: MetadataCodec) -> bytes:
    """Serialize Iceberg table metadata using the configured codec."""
    exclude_none = False if Config().get_bool("legacy-current-snapshot-id") else True
    json_bytes = metadata.model_dump_json(exclude_none=exclude_none).encode(UTF8)
    if codec is MetadataCodec.GZIP:
        return gzip.compress(json_bytes)
    return json_bytes


def _check_uuid(current_metadata: TableMetadata | None, new_metadata: TableMetadata) -> TableMetadata:
    if (
        current_metadata is not None
        and current_metadata.table_uuid is not None
        and new_metadata.table_uuid is not None
        and new_metadata.table_uuid != current_metadata.table_uuid
    ):
        raise ValidationException(
            f"Table UUID does not match: current={current_metadata.table_uuid} != refreshed={new_metadata.table_uuid}"
        )
    return new_metadata


def is_table_metadata_filename(name: str) -> bool:
    """Match Iceberg metadata files (both current and legacy gzip extensions)."""
    return name.endswith(TABLE_METADATA_FILE_EXTENSION) or name.endswith(OLD_GZIP_METADATA_FILE_EXTENSION)


def _file_basenames(entries: list[t.Any]) -> set[str]:
    """Extract basenames for file entries, skipping subdirectories (e.g. ``v2.metadata.json/``)."""
    names: set[str] = set()
    for entry in entries:
        if isinstance(entry, dict):
            if entry.get("type") != "file":
                continue
            names.add(child_basename(str(entry.get("name", ""))))
        else:
            names.add(child_basename(str(entry)))
    return names


class HadoopTableOperations:
    """Manages versioned metadata files and atomic commits under ``<table>/metadata``."""

    def __init__(
        self,
        location: str,
        io: FileIO,
        fs: HadoopFileSystem,
        lock_manager: LockManager,
        *,
        conditional_s3_writes: bool = False,
    ) -> None:
        self._location = location.rstrip("/\\") if location not in ("/", "file:///") else location
        self._io = io
        self._fs = fs
        self._lock_manager = lock_manager
        self._conditional_s3_writes = conditional_s3_writes
        self._state_lock = threading.RLock()
        self._current_metadata: TableMetadata | None = None
        self._current_metadata_location: str | None = None
        self._version: int | None = None
        self._should_refresh = True

    @property
    def location(self) -> str:
        return self._location

    @property
    def metadata_root(self) -> str:
        return join_uri(self._location, "metadata")

    @property
    def version_hint_file(self) -> str:
        return join_uri(self.metadata_root, VERSION_HINT_FILENAME)

    @property
    def io(self) -> FileIO:
        return self._io

    @property
    def version(self) -> int | None:
        with self._state_lock:
            return self._version

    @property
    def current_metadata_location(self) -> str | None:
        with self._state_lock:
            return self._current_metadata_location

    def metadata_path(self, filename: str) -> str:
        return join_uri(self.metadata_root, filename)

    def metadata_file_path(self, metadata_version: int, codec: MetadataCodec) -> str:
        return self.metadata_path(f"v{metadata_version}{codec.file_extension}")

    def old_metadata_file_path(self, metadata_version: int, codec: MetadataCodec) -> str:
        return self.metadata_path(f"v{metadata_version}{codec.old_file_extension}")

    def current(self) -> TableMetadata | None:
        if self._should_refresh:
            return self.refresh()
        return self._current_metadata

    def _parse_version(self, file_name: str) -> int:
        match = VERSION_PATTERN.match(file_name)
        if not match:
            return -1
        version_str = match.group(1)
        if not version_str.isascii() or not version_str.isdigit():
            return -1
        try:
            return int(version_str)
        except ValueError:
            return -1

    def get_metadata_file(
        self,
        metadata_version: int,
        *,
        cached_names: set[str] | None = None,
    ) -> str | None:
        """Locate the metadata file for ``metadata_version`` across codecs (including legacy ``.metadata.json.gz``)."""
        for codec in MetadataCodec:
            filename = f"v{metadata_version}{codec.file_extension}"
            if cached_names is not None:
                if filename in cached_names:
                    return self.metadata_path(filename)
            else:
                candidate = self.metadata_path(filename)
                if self._fs.is_file(candidate, refresh=False):
                    return candidate

            if codec is MetadataCodec.GZIP:
                old_filename = f"v{metadata_version}{codec.old_file_extension}"
                if cached_names is not None:
                    if old_filename in cached_names:
                        return self.metadata_path(old_filename)
                else:
                    old_candidate = self.metadata_path(old_filename)
                    if self._fs.is_file(old_candidate, refresh=False):
                        return old_candidate
        return None

    def find_version(self, *, cached_names: set[str] | None = None) -> int:
        """Read ``version-hint.text`` or recover the max valid version by scanning ``metadata/``."""
        try:
            if cached_names is not None and VERSION_HINT_FILENAME not in cached_names:
                raise FileNotFoundError(self.version_hint_file)
            hint_content = self._fs.read_text(self.version_hint_file).strip()
            if not hint_content:
                raise ValueError("Version hint file is empty")
            first_line = hint_content.splitlines()[0].strip()
            if not first_line.isascii() or not first_line.isdigit():
                raise ValueError(f"Invalid version hint: {first_line!r}")
            parsed_version = int(first_line)
            if parsed_version <= 0:
                raise ValueError(f"Invalid non-positive version hint: {parsed_version}")
            return parsed_version
        except Exception as exc:
            try:
                if cached_names is None:
                    try:
                        entries = self._fs.list_dir(self.metadata_root, detail=True, refresh=True)
                    except (FileNotFoundError, NotADirectoryError):
                        logger.debug("Metadata for table not found in directory %s", self.metadata_root, exc_info=True)
                        return 0
                    logger.warning("Error reading version hint file %s: %s", self.version_hint_file, exc)
                    names = _file_basenames(entries)
                else:
                    logger.warning("Error reading version hint file %s: %s", self.version_hint_file, exc)
                    names = cached_names

                max_version = 0
                for name in names:
                    if VERSION_PATTERN.match(name):
                        ver = self._parse_version(name)
                        if ver > max_version and self.get_metadata_file(ver, cached_names=names) is not None:
                            max_version = ver
                return max_version
            except Exception as recover_exc:
                logger.warning(
                    "Error trying to recover the latest version number for %s: %s",
                    self.version_hint_file,
                    recover_exc,
                )
                return 0

    def _update_version_and_metadata(self, new_version: int, metadata_file: str) -> None:
        with self._state_lock:
            if self._version is None or self._version != new_version:
                new_metadata = read_table_metadata(self._io, metadata_file)
                self._current_metadata = _check_uuid(self._current_metadata, new_metadata)
                self._version = new_version
                self._current_metadata_location = metadata_file

    def refresh(self) -> TableMetadata | None:
        """Refresh latest table metadata from storage, forward-scanning past a stale hint."""
        cached_names: set[str] | None = None
        if is_s3_scheme(self._fs.scheme):
            # Single fresh LIST call avoids HEAD/.exists() hangs on SeaweedFS and stale dircache.
            try:
                entries = self._fs.list_dir(self.metadata_root, detail=True, refresh=True)
                cached_names = _file_basenames(entries)
            except (FileNotFoundError, NotADirectoryError):
                with self._state_lock:
                    if self._version is None:
                        return None
                    missing_ver = self._version
                raise ValidationException(
                    f"Metadata file for version {missing_ver} is missing under {self.metadata_root}"
                )
        elif is_object_store_scheme(self._fs.scheme):
            self._fs.invalidate_cache(self.metadata_root)

        with self._state_lock:
            known_version = self._version

        ver = known_version if known_version is not None else self.find_version(cached_names=cached_names)
        metadata_file = self.get_metadata_file(ver, cached_names=cached_names)
        if known_version is None and metadata_file is None and ver == 0:
            return None
        if metadata_file is None:
            raise ValidationException(
                f"Metadata file for version {ver} is missing under {self.metadata_root}"
            )

        next_metadata_file = self.get_metadata_file(ver + 1, cached_names=cached_names)
        while next_metadata_file is not None:
            ver += 1
            metadata_file = next_metadata_file
            next_metadata_file = self.get_metadata_file(ver + 1, cached_names=cached_names)

        self._update_version_and_metadata(ver, metadata_file)
        with self._state_lock:
            self._should_refresh = False
            return self._current_metadata

    def commit(
        self,
        base: TableMetadata | None,
        metadata: TableMetadata,
        *,
        allow_location_change: bool = False,
        delete_old_metadata: bool = True,
    ) -> str:
        """Atomically commit ``metadata`` based on ``base``, returning the committed file URI."""
        with self._state_lock:
            current_version = self._version
            current_metadata = self._current_metadata
            current_location = self._current_metadata_location

        if base is None:
            if current_metadata is not None:
                raise CommitFailedException("Cannot commit changes based on stale table metadata")
        elif current_metadata is None or base != current_metadata:
            raise CommitFailedException("Cannot commit changes based on stale table metadata")

        if base is metadata and current_location is not None:
            logger.info("Nothing to commit.")
            return current_location

        if not allow_location_change:
            if base is not None and canonicalize_table_location(base.location) != canonicalize_table_location(metadata.location):
                raise ValueError("Hadoop path-based tables cannot be relocated")
        if TableProperties.WRITE_METADATA_PATH in metadata.properties:
            raise ValueError("Hadoop path-based tables cannot relocate metadata")

        codec_name = metadata.properties.get(METADATA_COMPRESSION, METADATA_COMPRESSION_DEFAULT)
        codec = MetadataCodec.from_name(codec_name)
        payload = serialize_table_metadata(metadata, codec)

        next_version = (current_version if current_version is not None else 0) + 1
        final_metadata_file = self.metadata_file_path(next_version, codec)

        if self._conditional_s3_writes and is_s3_scheme(self._fs.scheme):
            self._commit_conditional_s3(final_metadata_file, payload, next_version)
        else:
            track_local_dirs = base is None and is_local_scheme(self._fs.scheme)
            created_local_dirs = self._collect_missing_local_dirs() if track_local_dirs else []

            temp_metadata_file = self.metadata_path(f"{uuid.uuid4()}{codec.file_extension}")
            try:
                try:
                    self._fs.write_bytes(temp_metadata_file, payload, overwrite=False)
                except Exception as exc:
                    self._try_delete(temp_metadata_file)
                    raise CommitFailedException(
                        f"Failed to write temporary metadata file: {temp_metadata_file}"
                    ) from exc
                self._rename_to_final(temp_metadata_file, final_metadata_file, next_version)
            except BaseException:
                if created_local_dirs:
                    self._try_rmdir_created_dirs(created_local_dirs)
                raise

        logger.info("Committed a new metadata file %s", final_metadata_file)

        self._write_version_hint(next_version)
        if base is not None and delete_old_metadata:
            self._delete_old_metadata(base, metadata)

        with self._state_lock:
            self._version = next_version
            self._current_metadata = metadata
            self._current_metadata_location = final_metadata_file
            self._should_refresh = True

        return final_metadata_file

    def _list_metadata_names(self) -> set[str] | None:
        if not is_s3_scheme(self._fs.scheme):
            return None
        try:
            entries = self._fs.list_dir(self.metadata_root, detail=True, refresh=True)
            return _file_basenames(entries)
        except (FileNotFoundError, NotADirectoryError):
            return set()

    def _commit_conditional_s3(self, dst: str, payload: bytes, next_version: int) -> None:
        # Lock on the canonical, codec-independent version key so concurrent commits serialize.
        lock_entity = canonical_lock_key(self.metadata_path(f"v{next_version}"))
        owner_id = f"{uuid.uuid4()}"
        if not self._lock_manager.acquire(lock_entity, owner_id):
            raise CommitFailedException(f"Failed to acquire lock on file: {dst} with owner: {owner_id}")
        try:
            cached_names = self._list_metadata_names()
            if is_object_store_scheme(self._fs.scheme) and not is_s3_scheme(self._fs.scheme):
                self._fs.invalidate_cache(self.metadata_root)
            existing = self.get_metadata_file(next_version, cached_names=cached_names)
            if existing is not None:
                raise VersionAlreadyExistsError(f"Version {next_version} already exists: {dst}")
            try:
                self._fs.put_bytes_if_absent_s3(dst, payload)
            except FileExistsError as exc:
                raise VersionAlreadyExistsError(f"Version {next_version} already exists: {dst}") from exc
            except Exception as exc:
                raise CommitFailedException(f"Failed to commit changes: {dst}") from exc
        finally:
            if not self._lock_manager.release(lock_entity, owner_id):
                logger.warning("Failed to release lock on file: %s with owner: %s", lock_entity, owner_id)

    def _rename_to_final(self, src: str, dst: str, next_version: int) -> None:
        # Lock on the canonical, codec-independent version key so concurrent commits serialize.
        lock_entity = canonical_lock_key(self.metadata_path(f"v{next_version}"))
        acquired = False
        committed = False
        try:
            if not self._lock_manager.acquire(lock_entity, src):
                raise CommitFailedException(f"Failed to acquire lock on file: {dst} with owner: {src}")
            acquired = True

            cached_names = self._list_metadata_names()
            if is_object_store_scheme(self._fs.scheme) and not is_s3_scheme(self._fs.scheme):
                self._fs.invalidate_cache(self.metadata_root)
            existing = self.get_metadata_file(next_version, cached_names=cached_names)
            if existing is not None:
                raise VersionAlreadyExistsError(f"Version {next_version} already exists: {dst}")

            try:
                renamed = self._fs.rename_if_absent(src, dst)
            except FileExistsError as exc:
                raise VersionAlreadyExistsError(f"Version {next_version} already exists: {dst}") from exc
            except Exception as exc:
                raise CommitFailedException(f"Failed to commit changes using rename: {dst}") from exc

            if not renamed:
                raise CommitFailedException(f"Failed to commit changes using rename: {dst}")
            committed = True
        finally:
            if not committed:
                self._try_delete(src)
            if acquired and not self._lock_manager.release(lock_entity, src):
                logger.warning("Failed to release lock on file: %s with owner: %s", lock_entity, src)

    def _write_version_hint(self, version_to_write: int) -> None:
        temp_hint = self.metadata_path(f"{uuid.uuid4()}-version-hint.temp")
        try:
            self._fs.write_bytes(temp_hint, str(version_to_write).encode("utf-8"), overwrite=False)
            self._fs.replace_file(temp_hint, self.version_hint_file)
        except Exception as exc:
            self._try_delete(temp_hint)
            logger.warning("Failed to update version hint: %s", exc)

    def _delete_old_metadata(self, base: TableMetadata, metadata: TableMetadata) -> None:
        delete_after_commit = parse_bool(
            metadata.properties.get(TableProperties.METADATA_DELETE_AFTER_COMMIT_ENABLED),
            TableProperties.METADATA_DELETE_AFTER_COMMIT_ENABLED_DEFAULT,
        )
        if not delete_after_commit:
            return
        removed_files = {log.metadata_file for log in base.metadata_log if log.metadata_file}
        current_files = {log.metadata_file for log in metadata.metadata_log if log.metadata_file}
        removed_files.difference_update(current_files)
        for file_path in removed_files:
            try:
                self._io.delete(file_path)
            except FileNotFoundError:
                pass
            except Exception as exc:
                logger.warning("Failed to delete metadata file %s: %s", file_path, exc)

    def _collect_missing_local_dirs(self) -> list[str]:
        """Collect missing local directories from ``metadata_root`` up to (excluding) warehouse root."""
        wh_root = os.path.normpath(strip_scheme(self._fs.warehouse_location))
        cur = os.path.normpath(strip_scheme(self.metadata_root))
        missing: list[str] = []
        while cur and cur != wh_root:
            if os.path.exists(cur):
                break
            missing.append(cur)
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
        return missing

    def _try_rmdir_created_dirs(self, created_dirs: list[str]) -> None:
        """Remove newly created local directories deepest-first; stop if any is non-empty."""
        for directory in created_dirs:
            try:
                os.rmdir(directory)
            except OSError:
                break

    def _try_delete(self, uri: str) -> None:
        try:
            self._fs.delete(uri, recursive=False)
        except FileNotFoundError:
            pass
        except Exception:
            try:
                self._io.delete(uri)
            except Exception:
                logger.debug("Failed to clean up temporary file %s", uri, exc_info=True)
