"""PyIceberg HadoopCatalog mirroring Apache Iceberg's ``HadoopCatalog.java``."""

from __future__ import annotations

import logging
import os
import posixpath
import typing as t
from typing_extensions import override
from urllib.parse import quote, unquote, urlparse

import pyarrow as pa
from pyiceberg.catalog import (
    Catalog,
    MANIFEST,
    MANIFEST_LIST,
    METADATA,
    PREVIOUS_METADATA,
    PropertiesUpdateSummary,
    WAREHOUSE_LOCATION,
)
from pyiceberg.exceptions import (
    CommitFailedException,
    NamespaceAlreadyExistsError,
    NamespaceNotEmptyError,
    NoSuchNamespaceError,
    NoSuchTableError,
    NoSuchViewError,
    TableAlreadyExistsError,
)
from pyiceberg.io import (
    FileIO,
    InputFile,
    InputStream,
    OutputFile,
    OutputStream,
    S3_FORCE_VIRTUAL_ADDRESSING,
    load_file_io,
)
from pyiceberg.manifest import ManifestFile
from pyiceberg.partitioning import UNPARTITIONED_PARTITION_SPEC, PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.table import (
    CommitTableResponse,
    CreateTableTransaction,
    StagedTable,
    Table,
    TableProperties,
)
from pyiceberg.table.metadata import TableMetadata, TableMetadataV1, new_table_metadata
from pyiceberg.table.sorting import UNSORTED_SORT_ORDER, SortOrder
from pyiceberg.table.update import (
    AddSnapshotUpdate,
    AssertCreate,
    SetPartitionStatisticsUpdate,
    SetStatisticsUpdate,
    TableRequirement,
    TableUpdate,
    UpgradeFormatVersionUpdate,
    update_table_metadata,
)
from pyiceberg.typedef import EMPTY_DICT, Identifier, Properties

from .filesystem import (
    HadoopFileSystem,
    S3_PATH_STYLE_ACCESS,
    _is_permission_error,
    _is_windows_drive_path,
    _split_uri_authority_and_path,
    canonical_lock_key,
    canonicalize_table_location as _canonicalize_table_location,
    child_basename,
    extract_scheme,
    is_local_scheme,
    join_uri,
    normalize_file_io_properties,
    normalize_warehouse_location,
    parent_uri,
    parse_bool,
    strip_scheme,
    to_uri,
)
from .locks import LockManager, load_lock_manager
from .operations import (
    METADATA_COMPRESSION,
    METADATA_COMPRESSION_DEFAULT,
    HadoopTableOperations,
    MetadataCodec,
    VersionAlreadyExistsError,
    is_table_metadata_filename,
    read_table_metadata,
)

if t.TYPE_CHECKING:
    from pyiceberg.view import View
    from pyiceberg.view.metadata import ViewVersion

logger = logging.getLogger(__name__)

HADOOP_SUPPRESS_PERMISSION_ERROR = "suppress-permission-error"
TABLE_DEFAULT_PREFIX = "table-default."
TABLE_OVERRIDE_PREFIX = "table-override."
GC_ENABLED = "gc.enabled"
S3_CONDITIONAL_WRITES_ENABLED = "s3.conditional-writes.enabled"


def _table_metadata_equivalent(current: TableMetadata, updated: TableMetadata) -> bool:
    """Compare two TableMetadata objects ignoring timestamp and metadata_log churn."""
    normalized = updated.model_copy(
        update={
            "last_updated_ms": current.last_updated_ms,
            "metadata_log": current.metadata_log,
        }
    )
    return normalized == current


class _LocationPreservingInputFile(InputFile):
    """Wraps a delegate ``InputFile`` while preserving the original URI in ``.location``."""

    def __init__(self, location: str, delegate: InputFile) -> None:
        self._delegate = delegate
        super().__init__(location=location)

    @override
    def __len__(self) -> int:
        return len(self._delegate)

    @override
    def exists(self) -> bool:
        return self._delegate.exists()

    @override
    def open(self, seekable: bool = True) -> InputStream:
        return self._delegate.open(seekable=seekable)

    def __getattr__(self, name: str) -> t.Any:
        return getattr(self._delegate, name)


class _LocationPreservingOutputFile(OutputFile):
    """Wraps a delegate ``OutputFile`` while preserving the original URI in ``.location``."""

    def __init__(self, location: str, delegate: OutputFile) -> None:
        self._delegate = delegate
        super().__init__(location=location)

    @override
    def __len__(self) -> int:
        return len(self._delegate)

    @override
    def exists(self) -> bool:
        return self._delegate.exists()

    @override
    def create(self, overwrite: bool = False) -> OutputStream:
        return self._delegate.create(overwrite=overwrite)

    @override
    def to_input_file(self) -> InputFile:
        return _LocationPreservingInputFile(self.location, self._delegate.to_input_file())

    def __getattr__(self, name: str) -> t.Any:
        return getattr(self._delegate, name)


class _FileUriFileIO(FileIO):
    """Wraps a ``FileIO`` so ``file://`` URIs are percent-decoded (and normalized on Windows) for PyArrow."""

    def __init__(self, delegate: FileIO) -> None:
        self._delegate = delegate
        super().__init__(properties=delegate.properties)

    @staticmethod
    def _normalize_loc(location: str) -> str:
        if extract_scheme(location) == "file":
            return strip_scheme(location)
        return location

    @override
    def new_input(self, location: str) -> InputFile:
        normalized = self._normalize_loc(location)
        delegate_file = self._delegate.new_input(normalized)
        if normalized != location:
            return _LocationPreservingInputFile(location, delegate_file)
        return delegate_file

    @override
    def new_output(self, location: str) -> OutputFile:
        normalized = self._normalize_loc(location)
        delegate_file = self._delegate.new_output(normalized)
        if normalized != location:
            return _LocationPreservingOutputFile(location, delegate_file)
        return delegate_file

    @override
    def delete(self, location: str | InputFile | OutputFile) -> None:
        if isinstance(location, (InputFile, OutputFile)):
            target = self._normalize_loc(location.location)
        else:
            target = self._normalize_loc(location)
        self._delegate.delete(target)


_WindowsFileUriFileIO = _FileUriFileIO


class _StagedTableCreationFileIO(FileIO):
    """Tracks whether a target directory already existed as a namespace before staged writes."""

    def __init__(self, delegate: FileIO, catalog: HadoopCatalog, table_location: str) -> None:
        self._delegate = delegate
        self._catalog = catalog
        self._table_location = table_location
        self._table_key = canonical_lock_key(table_location)
        self._checked_first_write = False
        self._namespace_collision = False
        self._staged_outputs: list[str] = []
        self._created_local_dirs: list[str] = []
        super().__init__(properties=delegate.properties)

    def _record_local_missing_dirs(self, location: str) -> None:
        if not is_local_scheme(extract_scheme(self._table_location)):
            return
        wh_root = os.path.normpath(strip_scheme(self._catalog.warehouse_location))
        cur = os.path.normpath(os.path.dirname(strip_scheme(location)))
        seen = set(self._created_local_dirs)
        while cur and cur != wh_root:
            if os.path.exists(cur):
                break
            if cur not in seen:
                self._created_local_dirs.append(cur)
                seen.add(cur)
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent

    def cleanup_staged_writes(self) -> None:
        """Best-effort cleanup of staged files and newly created empty local subdirs."""
        staged_outputs = list(self._staged_outputs)
        created_dirs = list(self._created_local_dirs)
        self._staged_outputs.clear()
        self._created_local_dirs.clear()
        for out_loc in staged_outputs:
            try:
                self._delegate.delete(out_loc)
            except FileNotFoundError:
                pass
            except Exception as exc:
                logger.warning("Failed to clean up staged file %s: %s", out_loc, exc)
        if is_local_scheme(extract_scheme(self._table_location)):
            for directory in sorted(created_dirs, key=len, reverse=True):
                try:
                    os.rmdir(directory)
                except OSError:
                    pass
        else:
            self._catalog._hadoop_fs.invalidate_cache(self._table_location)
            parent = parent_uri(self._table_location)
            if parent:
                self._catalog._hadoop_fs.invalidate_cache(parent)
            seen_parents: set[str] = set()
            for out_loc in staged_outputs:
                out_parent = parent_uri(out_loc)
                if out_parent and out_parent not in seen_parents:
                    seen_parents.add(out_parent)
                    self._catalog._hadoop_fs.invalidate_cache(out_parent)

    @override
    def new_input(self, location: str) -> InputFile:
        return self._delegate.new_input(location)

    @override
    def new_output(self, location: str) -> OutputFile:
        if canonical_lock_key(location).startswith(self._table_key + "/"):
            if not self._checked_first_write:
                self._checked_first_write = True
                if self._catalog._is_namespace(self._table_location):
                    self._namespace_collision = True
            self._record_local_missing_dirs(location)
        self._staged_outputs.append(location)
        return self._delegate.new_output(location)

    @override
    def delete(self, location: str | InputFile | OutputFile) -> None:
        self._delegate.delete(location)

    def __getattr__(self, name: str) -> t.Any:
        return getattr(self._delegate, name)


def _normalize_relative_path(uri: str, base_uri: str) -> str | None:
    """Return POSIX-style relative path of ``uri`` under ``base_uri``, or None if outside."""
    base_key = canonical_lock_key(base_uri)
    uri_key = canonical_lock_key(uri)
    prefix = base_key + "/"
    if not uri_key.startswith(prefix):
        return None
    rel = uri_key[len(prefix) :].strip("/")
    return posixpath.normpath(rel) if rel else None


def _best_effort_delete_files(io: FileIO, files_to_delete: set[str], file_type: str) -> None:
    """Delete files best-effort, catching any exception per file (``CatalogUtil.dropTableData``)."""
    for file_path in files_to_delete:
        try:
            io.delete(file_path)
        except Exception as exc:
            logger.warning("Failed to delete %s file %s: %s", file_type, file_path, exc)


def _best_effort_delete_data_files(io: FileIO, manifests_to_delete: list[ManifestFile]) -> None:
    """Delete data/delete files referenced by manifests, catching any exception per file."""
    deleted_files: set[str] = set()
    for manifest_file in manifests_to_delete:
        try:
            entries = manifest_file.fetch_manifest_entry(io, discard_deleted=False)
        except Exception as exc:
            logger.warning(
                "Failed to read manifest %s while deleting data files: %s",
                manifest_file.manifest_path,
                exc,
            )
            continue
        for entry in entries:
            path = entry.data_file.file_path
            if path in deleted_files:
                continue
            deleted_files.add(path)
            try:
                io.delete(path)
            except Exception as exc:
                logger.warning("Failed to delete data file %s: %s", path, exc)


def _drop_table_data(io: FileIO, metadata: TableMetadata, metadata_location: str | None) -> None:
    """Drop data, delete, manifest, statistics, and metadata files (``CatalogUtil.dropTableData``)."""
    manifest_lists_to_delete: set[str] = set()
    manifests_to_delete: list[ManifestFile] = []
    seen_manifest_paths: set[str] = set()

    for snapshot in metadata.snapshots:
        try:
            for manifest in snapshot.manifests(io):
                if manifest.manifest_path not in seen_manifest_paths:
                    seen_manifest_paths.add(manifest.manifest_path)
                    manifests_to_delete.append(manifest)
        except Exception as exc:
            logger.warning(
                "Failed to read manifests for snapshot %s: %s",
                snapshot.snapshot_id,
                exc,
            )
        if snapshot.manifest_list:
            manifest_lists_to_delete.add(snapshot.manifest_list)

    gc_enabled = parse_bool(metadata.properties.get(GC_ENABLED), True)
    if gc_enabled and manifests_to_delete:
        _best_effort_delete_data_files(io, manifests_to_delete)

    if seen_manifest_paths:
        _best_effort_delete_files(io, seen_manifest_paths, MANIFEST)
    if manifest_lists_to_delete:
        _best_effort_delete_files(io, manifest_lists_to_delete, MANIFEST_LIST)

    prev_metadata = {log.metadata_file for log in metadata.metadata_log if log.metadata_file}
    if prev_metadata:
        _best_effort_delete_files(io, prev_metadata, PREVIOUS_METADATA)

    stat_files = {
        stat.statistics_path
        for stat in getattr(metadata, "statistics", ()) or ()
        if getattr(stat, "statistics_path", None)
    }
    if stat_files:
        _best_effort_delete_files(io, stat_files, "statistics")

    part_stat_files = {
        stat.statistics_path
        for stat in getattr(metadata, "partition_statistics", ()) or ()
        if getattr(stat, "statistics_path", None)
    }
    if part_stat_files:
        _best_effort_delete_files(io, part_stat_files, "partition statistics")

    if metadata_location:
        _best_effort_delete_files(io, {metadata_location}, METADATA)


class HadoopCatalog(Catalog):
    """Path-based Iceberg catalog mirroring Apache Iceberg's ``HadoopCatalog``.

    Organizes tables as directories under ``warehouse`` with versioned metadata files
    under ``<table>/metadata/vN[.gz].metadata.json`` and a best-effort ``version-hint.text``.
    On S3-compatible object stores, directory checks and listings use ``.ls()`` and
    0-byte markers rather than ``.exists()`` to avoid SeaweedFS hangs/timeouts.
    """

    def __init__(self, name: str, **properties: t.Any) -> None:
        super().__init__(name, **properties)
        self.warehouse_location = normalize_warehouse_location(properties.get(WAREHOUSE_LOCATION))
        self.suppress_permission_error = parse_bool(
            properties.get(HADOOP_SUPPRESS_PERMISSION_ERROR), False
        )
        self.conditional_s3_writes = parse_bool(
            properties.get(S3_CONDITIONAL_WRITES_ENABLED), False
        )
        self._io_properties = normalize_file_io_properties(dict(self.properties))
        self._hadoop_fs = HadoopFileSystem(
            self.warehouse_location,
            self._io_properties,
            suppress_permission_error=self.suppress_permission_error,
        )
        self.fs = self._hadoop_fs.fs
        self.file_io = self._load_file_io(location=self.warehouse_location)
        self.lock_manager: LockManager = load_lock_manager(self.properties)

    @override
    def _load_file_io(
        self,
        properties: Properties = EMPTY_DICT,
        location: str | None = None,
    ) -> FileIO:
        caller_props = dict(properties or {})
        raw_merged = {**self.properties, **caller_props}
        if S3_PATH_STYLE_ACCESS in caller_props and S3_FORCE_VIRTUAL_ADDRESSING not in caller_props:
            raw_merged.pop(S3_FORCE_VIRTUAL_ADDRESSING, None)
        merged = normalize_file_io_properties(raw_merged)
        io = load_file_io(merged, location)
        target_scheme = extract_scheme(location or self.warehouse_location)
        if target_scheme in ("", "file") or type(io).__name__ == "PyArrowFileIO":
            return _FileUriFileIO(io)
        return io

    def _properties_with_prefix(self, prefix: str) -> dict[str, str]:
        return {
            key[len(prefix) :]: str(val)
            for key, val in self.properties.items()
            if isinstance(key, str) and key.startswith(prefix) and val is not None
        }

    def _table_default_properties(self) -> dict[str, str]:
        return self._properties_with_prefix(TABLE_DEFAULT_PREFIX)

    def _table_override_properties(self) -> dict[str, str]:
        return self._properties_with_prefix(TABLE_OVERRIDE_PREFIX)

    def _merge_table_properties(self, properties: Properties | None) -> dict[str, str]:
        merged = self._table_default_properties()
        if properties:
            merged.update({str(k): str(v) for k, v in properties.items() if v is not None})
        merged.update(self._table_override_properties())
        return merged

    def _validate_identifier(
        self,
        identifier: str | Identifier,
        *,
        allow_empty: bool = False,
        err_cls: type[Exception] = ValueError,
    ) -> Identifier:
        if identifier is None:
            if allow_empty:
                return ()
            raise err_cls("Identifier must not be empty")

        if isinstance(identifier, str):
            if not identifier:
                if allow_empty:
                    return ()
                raise err_cls("Identifier must not be empty")
            ident = self.identifier_to_tuple(identifier)
        else:
            ident = tuple(identifier)

        if not ident:
            if allow_empty:
                return ()
            raise err_cls("Identifier must not be empty")

        for segment in ident:
            if not isinstance(segment, str) or not segment.strip():
                raise err_cls(f"Identifier contains an empty or whitespace segment: {identifier!r}")
            if segment in (".", "..") or any(ch in segment for ch in ("/", "\\", "#", "?")):
                raise err_cls(f"Identifier segment contains invalid path characters: {segment!r}")
        return ident

    def default_warehouse_location(self, identifier: str | Identifier) -> str:
        """Return the default path-based location for ``identifier`` under ``warehouse``."""
        ident = self._validate_identifier(identifier, err_cls=ValueError)
        return join_uri(self.warehouse_location, *ident)

    def new_table_ops(
        self,
        identifier: str | Identifier,
        *,
        io: FileIO | None = None,
    ) -> HadoopTableOperations:
        """Create a ``HadoopTableOperations`` instance for ``identifier``."""
        location = self.default_warehouse_location(identifier)
        table_io = io if io is not None else self._load_file_io(location=location)
        return HadoopTableOperations(
            location=location,
            io=table_io,
            fs=self._hadoop_fs,
            lock_manager=self.lock_manager,
            conditional_s3_writes=self.conditional_s3_writes,
        )

    def _is_table_dir(self, path_uri: str, *, refresh: bool = True) -> bool:
        metadata_uri = join_uri(path_uri, "metadata")
        try:
            entries = self._hadoop_fs.list_dir(metadata_uri, detail=True, refresh=refresh)
        except (FileNotFoundError, NotADirectoryError):
            return False
        except Exception as exc:
            if self.suppress_permission_error and _is_permission_error(exc):
                logger.warning("Unable to list metadata directory %s: %s", metadata_uri, exc)
                return False
            raise
        for entry in entries:
            if isinstance(entry, dict):
                if entry.get("type") != "file":
                    continue
                name = child_basename(str(entry.get("name", "")))
            else:
                name = child_basename(str(entry))
            if is_table_metadata_filename(name):
                return True
        return False

    def _is_namespace(self, path_uri: str, *, refresh: bool = True) -> bool:
        return self._hadoop_fs.is_directory(path_uri, refresh=refresh) and not self._is_table_dir(
            path_uri, refresh=refresh
        )

    def _check_no_ancestor_is_table(
        self,
        ident: Identifier,
        *,
        err_cls: type[Exception] = ValueError,
    ) -> None:
        for i in range(1, len(ident)):
            ancestor = ident[:i]
            ancestor_uri = join_uri(self.warehouse_location, *ancestor)
            if self._is_table_dir(ancestor_uri):
                raise err_cls(f"Cannot create {ident} under existing table {ancestor}")

    def _check_no_file_collision(
        self,
        ident: Identifier,
        path_uri: str,
        *,
        err_cls: type[Exception] = ValueError,
    ) -> None:
        for i in range(1, len(ident)):
            ancestor = ident[:i]
            ancestor_uri = join_uri(self.warehouse_location, *ancestor)
            if self._hadoop_fs.is_file(ancestor_uri) and not self._hadoop_fs.is_directory(ancestor_uri):
                raise err_cls(f"Cannot create table {ident}: ancestor {ancestor} is a file")
        if self._hadoop_fs.is_file(path_uri) and not self._hadoop_fs.is_directory(path_uri):
            raise err_cls(f"Cannot create table {ident}: path already exists as a file")

    def _validate_table_location(self, location: str | None, default_location: str) -> None:
        if location is None:
            return
        if _canonicalize_table_location(location) != _canonicalize_table_location(default_location):
            raise ValueError(
                f"Cannot set a custom location for a path-based table. "
                f"Expected {default_location} but got {location}"
            )

    @override
    def create_table(
        self,
        identifier: str | Identifier,
        schema: Schema | pa.Schema,
        location: str | None = None,
        partition_spec: PartitionSpec = UNPARTITIONED_PARTITION_SPEC,
        sort_order: SortOrder = UNSORTED_SORT_ORDER,
        properties: Properties = EMPTY_DICT,
    ) -> Table:
        ident = self._validate_identifier(identifier, err_cls=ValueError)
        default_loc = self.default_warehouse_location(ident)
        self._validate_table_location(location, default_loc)
        self._check_no_ancestor_is_table(ident, err_cls=ValueError)
        self._check_no_file_collision(ident, default_loc, err_cls=ValueError)

        merged_props = self._merge_table_properties(properties)
        if TableProperties.WRITE_METADATA_PATH in merged_props:
            raise ValueError("Hadoop path-based tables cannot relocate metadata")

        format_version = int(
            merged_props.get(TableProperties.FORMAT_VERSION, TableProperties.DEFAULT_FORMAT_VERSION)
        )
        converted_schema = self._convert_schema_if_needed(schema, format_version)  # type: ignore[arg-type]

        table_io = self._load_file_io(properties=merged_props, location=default_loc)
        ops = self.new_table_ops(ident, io=table_io)
        if ops.refresh() is not None:
            raise TableAlreadyExistsError(f"Table {ident} already exists")
        if self._is_namespace(default_loc):
            raise ValueError(f"Cannot create table {ident}: namespace already exists at {default_loc}")

        metadata = new_table_metadata(
            schema=converted_schema,
            partition_spec=partition_spec,
            sort_order=sort_order,
            location=default_loc,
            properties=merged_props,
        )
        try:
            metadata_location = ops.commit(None, metadata)
        except VersionAlreadyExistsError as exc:
            raise TableAlreadyExistsError(f"Table was created concurrently: {ident}") from exc

        return Table(
            identifier=ident,
            metadata=metadata,
            metadata_location=metadata_location,
            io=table_io,
            catalog=self,
        )

    @override
    def create_table_transaction(
        self,
        identifier: str | Identifier,
        schema: Schema | pa.Schema,
        location: str | None = None,
        partition_spec: PartitionSpec = UNPARTITIONED_PARTITION_SPEC,
        sort_order: SortOrder = UNSORTED_SORT_ORDER,
        properties: Properties = EMPTY_DICT,
    ) -> CreateTableTransaction:
        ident = self._validate_identifier(identifier, err_cls=ValueError)
        default_loc = self.default_warehouse_location(ident)
        self._validate_table_location(location, default_loc)
        self._check_no_ancestor_is_table(ident, err_cls=ValueError)
        self._check_no_file_collision(ident, default_loc, err_cls=ValueError)

        merged_props = self._merge_table_properties(properties)
        if TableProperties.WRITE_METADATA_PATH in merged_props:
            raise ValueError("Hadoop path-based tables cannot relocate metadata")

        format_version = int(
            merged_props.get(TableProperties.FORMAT_VERSION, TableProperties.DEFAULT_FORMAT_VERSION)
        )
        converted_schema = self._convert_schema_if_needed(schema, format_version)  # type: ignore[arg-type]

        table_io = self._load_file_io(properties=merged_props, location=default_loc)
        ops = self.new_table_ops(ident, io=table_io)
        if ops.refresh() is not None:
            raise TableAlreadyExistsError(f"Table {ident} already exists")
        if self._is_namespace(default_loc):
            raise ValueError(f"Cannot create table {ident}: namespace already exists at {default_loc}")

        codec = MetadataCodec.from_name(
            merged_props.get(METADATA_COMPRESSION, METADATA_COMPRESSION_DEFAULT)
        )
        metadata_location = ops.metadata_file_path(1, codec)
        metadata = new_table_metadata(
            schema=converted_schema,
            partition_spec=partition_spec,
            sort_order=sort_order,
            location=default_loc,
            properties=merged_props,
        )
        staged_table = StagedTable(
            identifier=ident,
            metadata=metadata,
            metadata_location=metadata_location,
            io=_StagedTableCreationFileIO(table_io, self, default_loc),
            catalog=self,
        )
        return CreateTableTransaction(staged_table)

    @override
    def load_table(self, identifier: str | Identifier) -> Table:
        ident = self._validate_identifier(identifier, err_cls=NoSuchTableError)
        ops = self.new_table_ops(ident)
        metadata = ops.refresh()
        if metadata is None or ops.current_metadata_location is None:
            raise NoSuchTableError(f"Table does not exist: {ident}")

        table_io = self._load_file_io(
            properties=metadata.properties, location=ops.current_metadata_location
        )
        return Table(
            identifier=ident,
            metadata=metadata,
            metadata_location=ops.current_metadata_location,
            io=table_io,
            catalog=self,
        )

    @override
    def table_exists(self, identifier: str | Identifier) -> bool:
        try:
            ident = self._validate_identifier(identifier, err_cls=NoSuchTableError)
            ops = self.new_table_ops(ident)
            return ops.refresh() is not None
        except NoSuchTableError:
            return False

    @override
    def view_exists(self, identifier: str | Identifier) -> bool:
        return False

    @override
    def namespace_exists(self, namespace: str | Identifier) -> bool:
        try:
            ns_tuple = self._validate_identifier(namespace, allow_empty=False, err_cls=NoSuchNamespaceError)
        except NoSuchNamespaceError:
            return False
        ns_path = join_uri(self.warehouse_location, *ns_tuple)
        return self._is_namespace(ns_path)

    @override
    def register_table(
        self,
        identifier: str | Identifier,
        metadata_location: str,
        overwrite: bool = False,
    ) -> Table:
        ident = self._validate_identifier(identifier, err_cls=ValueError)
        if not metadata_location or not metadata_location.strip():
            raise ValueError("Cannot register an empty metadata file location as a table")
        metadata_location = metadata_location.strip()

        ops = self.new_table_ops(ident)
        current = ops.refresh()
        if current is not None and not overwrite:
            raise TableAlreadyExistsError(f"Table already exists: {ident}")
        if current is None:
            self._check_no_ancestor_is_table(ident, err_cls=ValueError)
            self._check_no_file_collision(ident, ops.location, err_cls=ValueError)
            if self._is_namespace(ops.location):
                raise ValueError(f"Cannot register table {ident}: namespace already exists at {ops.location}")

        src_io = self._load_file_io(location=metadata_location)
        metadata = read_table_metadata(src_io, metadata_location)
        try:
            ops.commit(current, metadata, allow_location_change=True, delete_old_metadata=False)
        except VersionAlreadyExistsError as exc:
            if current is None and not overwrite:
                raise TableAlreadyExistsError(f"Table was created concurrently: {ident}") from exc
            raise
        return self.load_table(ident)

    @override
    def drop_table(self, identifier: str | Identifier) -> None:
        ident = self._validate_identifier(identifier, err_cls=NoSuchTableError)
        ops = self.new_table_ops(ident)
        if ops.refresh() is None:
            raise NoSuchTableError(f"Table does not exist: {ident}")
        self._hadoop_fs.delete(ops.location, recursive=True)

    @override
    def purge_table(self, identifier: str | Identifier) -> None:
        ident = self._validate_identifier(identifier, err_cls=NoSuchTableError)
        ops = self.new_table_ops(ident)
        last_metadata = ops.refresh()
        if last_metadata is None:
            raise NoSuchTableError(f"Table does not exist: {ident}")

        table_io = self._load_file_io(
            properties=last_metadata.properties,
            location=ops.current_metadata_location,
        )
        _drop_table_data(table_io, last_metadata, ops.current_metadata_location)
        try:
            self._hadoop_fs.delete(ops.location, recursive=True)
        except FileNotFoundError:
            pass

    @override
    def rename_table(
        self,
        from_identifier: str | Identifier,
        to_identifier: str | Identifier,
    ) -> Table:
        raise NotImplementedError("Cannot rename Hadoop tables")

    def _verify_create_target_has_only_staged_files(
        self,
        ident: Identifier,
        table: Table,
        ops: HadoopTableOperations,
        updates: tuple[TableUpdate, ...],
    ) -> None:
        msg = f"Cannot create table {ident}: namespace already exists at {ops.location}"

        def _cleanup_and_raise(cause: BaseException | None = None) -> t.NoReturn:
            cleanup = getattr(table.io, "cleanup_staged_writes", None)
            if callable(cleanup):
                cleanup()
            if cause is not None:
                raise ValueError(msg) from cause
            raise ValueError(msg)

        if getattr(table.io, "_namespace_collision", False):
            _cleanup_and_raise()
        if not self._is_namespace(ops.location):
            return

        snapshot_updates = [u for u in updates if isinstance(u, AddSnapshotUpdate)]
        stat_updates = [u for u in updates if isinstance(u, SetStatisticsUpdate)]
        part_stat_updates = [u for u in updates if isinstance(u, SetPartitionStatisticsUpdate)]
        if not snapshot_updates and not stat_updates and not part_stat_updates:
            _cleanup_and_raise()

        expected_rel_files: set[str] = set()
        expected_rel_dirs: set[str] = set()

        def _record_expected(path: str | None) -> None:
            if not path:
                return
            rel = _normalize_relative_path(path, ops.location)
            if rel is None or rel == ".":
                return
            expected_rel_files.add(rel)
            parent = posixpath.dirname(rel)
            while parent and parent != ".":
                expected_rel_dirs.add(parent)
                parent = posixpath.dirname(parent)

        for upd in snapshot_updates:
            snap = upd.snapshot
            _record_expected(snap.manifest_list)
            try:
                manifests = snap.manifests(table.io)
            except Exception as exc:
                _cleanup_and_raise(exc)
            for manifest in manifests:
                _record_expected(manifest.manifest_path)
                try:
                    entries = manifest.fetch_manifest_entry(table.io, discard_deleted=False)
                except Exception as exc:
                    _cleanup_and_raise(exc)
                for entry in entries:
                    _record_expected(entry.data_file.file_path)

        for upd in stat_updates:
            _record_expected(getattr(upd.statistics, "statistics_path", None))
        for upd in part_stat_updates:
            _record_expected(getattr(upd.partition_statistics, "statistics_path", None))

        if not expected_rel_files:
            _cleanup_and_raise()

        # Recursively verify every directory and file under ops.location belongs to staged updates.
        found_any_file = False
        stack = [ops.location]
        while stack:
            current_dir = stack.pop()
            try:
                entries = self._hadoop_fs.list_dir(current_dir, detail=True, refresh=True)
            except FileNotFoundError:
                continue
            if not entries:
                _cleanup_and_raise()
            for entry in entries:
                if isinstance(entry, dict):
                    entry_name = str(entry.get("name", ""))
                    entry_type = entry.get("type")
                else:
                    entry_name = str(entry)
                    entry_type = "file"
                child_uri = to_uri(self.warehouse_location, entry_name)
                rel = _normalize_relative_path(child_uri, ops.location)
                if rel is None or rel == ".":
                    _cleanup_and_raise()
                if entry_type == "directory":
                    if rel not in expected_rel_dirs:
                        _cleanup_and_raise()
                    stack.append(child_uri)
                else:
                    if rel not in expected_rel_files:
                        _cleanup_and_raise()
                    found_any_file = True

        if not found_any_file:
            _cleanup_and_raise()

    @override
    def commit_table(
        self,
        table: Table,
        requirements: tuple[TableRequirement, ...],
        updates: tuple[TableUpdate, ...],
    ) -> CommitTableResponse:
        ident = self._validate_identifier(table.name(), err_cls=NoSuchTableError)
        staged_io = table.io if isinstance(table.io, _StagedTableCreationFileIO) else None
        effective_io = staged_io._delegate if staged_io is not None else table.io
        ops = self.new_table_ops(ident, io=effective_io)
        is_create = False
        try:
            current_metadata = ops.refresh()
            latest_location = ops.current_metadata_location

            if current_metadata is None:
                if any(isinstance(r, AssertCreate) for r in requirements):
                    is_create = True
                else:
                    raise NoSuchTableError(f"Table does not exist: {ident}")

            for requirement in requirements:
                requirement.validate(current_metadata)

            if is_create:
                self._check_no_ancestor_is_table(ident, err_cls=ValueError)
                self._check_no_file_collision(ident, ops.location, err_cls=ValueError)
                self._verify_create_target_has_only_staged_files(ident, table, ops, updates)
                base_metadata = TableMetadataV1.model_construct(last_column_id=-1, schema=Schema())
                overrides = self._table_override_properties()
                override_fv_raw = overrides.pop(TableProperties.FORMAT_VERSION, None)
                effective_updates = updates
                if override_fv_raw is not None:
                    override_fv = int(override_fv_raw)
                    for u in updates:
                        if isinstance(u, UpgradeFormatVersionUpdate) and u.format_version > override_fv:
                            raise ValueError(
                                f"Cannot downgrade format-version from {u.format_version} to "
                                f"table-override.format-version={override_fv}"
                            )
                    fv_update = UpgradeFormatVersionUpdate(format_version=override_fv)
                    if any(isinstance(u, UpgradeFormatVersionUpdate) for u in updates):
                        effective_updates = tuple(
                            fv_update if isinstance(u, UpgradeFormatVersionUpdate) else u for u in updates
                        )
                    else:
                        effective_updates = (fv_update, *updates)
                new_metadata = update_table_metadata(base_metadata, effective_updates, enforce_validation=True)
                self._validate_table_location(new_metadata.location, ops.location)
                if TableProperties.FORMAT_VERSION in new_metadata.properties or overrides:
                    merged_props = {
                        k: v
                        for k, v in new_metadata.properties.items()
                        if k != TableProperties.FORMAT_VERSION
                    }
                    merged_props.update(overrides)
                    new_metadata = new_metadata.model_copy(update={"properties": merged_props})
            else:
                assert current_metadata is not None and latest_location is not None
                if not updates:
                    return CommitTableResponse(metadata=current_metadata, metadata_location=latest_location)
                new_metadata = update_table_metadata(
                    current_metadata, updates, metadata_location=latest_location
                )
                if _table_metadata_equivalent(current_metadata, new_metadata):
                    return CommitTableResponse(metadata=current_metadata, metadata_location=latest_location)

            new_location = ops.commit(current_metadata, new_metadata)
        except BaseException:
            if staged_io is not None:
                staged_io.cleanup_staged_writes()
            raise

        if is_create and staged_io is not None:
            table.io = staged_io._delegate
        return CommitTableResponse(metadata=new_metadata, metadata_location=new_location)

    @override
    def create_namespace(
        self,
        namespace: str | Identifier,
        properties: Properties = EMPTY_DICT,
    ) -> None:
        ns_tuple = self._validate_identifier(namespace, allow_empty=False, err_cls=ValueError)
        if properties:
            raise NotImplementedError(
                f"Cannot create namespace {ns_tuple}: metadata is not supported"
            )
        ns_path = join_uri(self.warehouse_location, *ns_tuple)
        self._check_no_ancestor_is_table(ns_tuple, err_cls=ValueError)
        for i in range(1, len(ns_tuple)):
            ancestor = ns_tuple[:i]
            ancestor_uri = join_uri(self.warehouse_location, *ancestor)
            if self._hadoop_fs.is_file(ancestor_uri) and not self._hadoop_fs.is_directory(ancestor_uri):
                raise ValueError(f"Cannot create namespace {ns_tuple}: ancestor {ancestor} is a file")
        if self._is_namespace(ns_path) or self._is_table_dir(ns_path):
            raise NamespaceAlreadyExistsError(f"Namespace already exists: {ns_tuple}")
        if self._hadoop_fs.is_file(ns_path):
            raise ValueError(f"Cannot create namespace {ns_tuple}: path already exists as a file")
        try:
            self._hadoop_fs.mkdirs(ns_path)
        except (FileExistsError, NotADirectoryError) as exc:
            raise ValueError(f"Cannot create namespace {ns_tuple}: {exc}") from exc

    @override
    def drop_namespace(self, namespace: str | Identifier) -> None:
        try:
            ns_tuple = self._validate_identifier(namespace, allow_empty=False, err_cls=NoSuchNamespaceError)
        except NoSuchNamespaceError:
            raise NoSuchNamespaceError(f"Namespace does not exist: {namespace}")
        ns_path = join_uri(self.warehouse_location, *ns_tuple)
        if not self._is_namespace(ns_path):
            raise NoSuchNamespaceError(f"Namespace does not exist: {ns_tuple}")

        contents = self._hadoop_fs.list_dir(ns_path, detail=False, refresh=True)
        if contents:
            raise NamespaceNotEmptyError(f"Namespace {ns_tuple} is not empty.")
        self._hadoop_fs.delete(ns_path, recursive=False, is_dir=True)

    @override
    def list_tables(self, namespace: str | Identifier) -> list[Identifier]:
        ns_tuple = self._validate_identifier(namespace, allow_empty=False, err_cls=ValueError)
        ns_path = join_uri(self.warehouse_location, *ns_tuple)
        if not self._hadoop_fs.is_directory(ns_path):
            raise NoSuchNamespaceError(f"Namespace does not exist: {ns_tuple}")

        tables: list[Identifier] = []
        entries = self._hadoop_fs.list_dir(ns_path, detail=True, refresh=True)
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("type") != "directory":
                continue
            entry_name = str(entry.get("name", ""))
            child_uri = to_uri(self.warehouse_location, entry_name)
            if self._is_table_dir(child_uri):
                tables.append(ns_tuple + (child_basename(entry_name),))
        return tables

    @override
    def list_namespaces(self, namespace: str | Identifier = ()) -> list[Identifier]:
        ns_tuple = self._validate_identifier(namespace, allow_empty=True, err_cls=NoSuchNamespaceError)
        if ns_tuple:
            ns_path = join_uri(self.warehouse_location, *ns_tuple)
            if not self._is_namespace(ns_path):
                raise NoSuchNamespaceError(f"Namespace does not exist: {ns_tuple}")
        else:
            ns_path = self.warehouse_location
            if not self._hadoop_fs.is_directory(ns_path):
                return []

        try:
            entries = self._hadoop_fs.list_dir(ns_path, detail=True, refresh=True)
        except FileNotFoundError:
            if not ns_tuple:
                return []
            raise NoSuchNamespaceError(f"Namespace does not exist: {ns_tuple}")

        namespaces: list[Identifier] = []
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("type") != "directory":
                continue
            entry_name = str(entry.get("name", ""))
            child_uri = to_uri(self.warehouse_location, entry_name)
            if self._is_namespace(child_uri):
                namespaces.append(ns_tuple + (child_basename(entry_name),))
        return namespaces

    @override
    def list_views(self, namespace: str | Identifier) -> list[Identifier]:
        if not self.namespace_exists(namespace):
            raise NoSuchNamespaceError(f"Namespace {namespace} does not exist")
        return []

    @override
    def load_namespace_properties(self, namespace: str | Identifier) -> Properties:
        try:
            ns_tuple = self._validate_identifier(namespace, allow_empty=False, err_cls=NoSuchNamespaceError)
        except NoSuchNamespaceError:
            raise NoSuchNamespaceError(f"Namespace does not exist: {namespace}")
        ns_path = join_uri(self.warehouse_location, *ns_tuple)
        if not self._is_namespace(ns_path):
            raise NoSuchNamespaceError(f"Namespace does not exist: {ns_tuple}")
        return {"location": ns_path}

    @override
    def update_namespace_properties(
        self,
        namespace: str | Identifier,
        removals: set[str] | None = None,
        updates: Properties = EMPTY_DICT,
    ) -> PropertiesUpdateSummary:
        raise NotImplementedError(
            f"Cannot update namespace properties {namespace}: namespace properties are not supported"
        )

    @override
    def drop_view(self, identifier: str | Identifier) -> None:
        raise NoSuchViewError(f"View {identifier} does not exist")

    @override
    def load_view(self, identifier: str | Identifier) -> View:
        raise NoSuchViewError(f"View {identifier} does not exist")

    @override
    def create_view(
        self,
        identifier: str | Identifier,
        schema: Schema | pa.Schema,
        view_version: ViewVersion,
        location: str | None = None,
        properties: Properties = EMPTY_DICT,
    ) -> View:
        raise NotImplementedError("HadoopCatalog does not natively support views.")

    @override
    def register_view(self, identifier: str | Identifier, metadata_location: str) -> View:
        raise NotImplementedError("HadoopCatalog does not natively support views.")

    @override
    def supports_server_side_planning(self) -> bool:
        return False

    @staticmethod
    @override
    def _delete_old_metadata(io: FileIO, base: TableMetadata, metadata: TableMetadata) -> None:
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
                io.delete(file_path)
            except FileNotFoundError:
                pass
            except Exception as exc:
                logger.warning("Failed to delete metadata file %s: %s", file_path, exc)

    @override
    def close(self) -> None:
        try:
            if getattr(self, "lock_manager", None) is not None:
                self.lock_manager.close()
        except Exception as exc:
            logger.warning("Error closing lock manager: %s", exc)

    def __repr__(self) -> str:
        return f"HadoopCatalog(name={self.name!r}, location={self.warehouse_location!r})"
