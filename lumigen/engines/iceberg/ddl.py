from __future__ import annotations
import contextlib
from dataclasses import dataclass, field
import logging
import math
import re
import typing as t
import uuid
import pyarrow as pa
from sqlglot import exp, parse_one
from sqlglot.dialects.dialect import Dialects
from pyiceberg.catalog import Catalog
from pyiceberg.exceptions import NoSuchNamespaceError, NoSuchTableError, NoSuchViewError
from pyiceberg.io.pyarrow import _pyarrow_to_schema_without_ids
from pyiceberg.schema import Schema, assign_fresh_schema_ids
from pyiceberg.table import ALWAYS_TRUE
from pyiceberg.types import IcebergType, ListType, MapType, NestedField, StructType
from pyiceberg.view.metadata import SQLViewRepresentation, ViewRepresentation, ViewVersion

if t.TYPE_CHECKING:
    from duckdb import DuckDBPyConnection
    from pandas import DataFrame
    from pyiceberg.partitioning import PartitionSpec
    from pyiceberg.table import Table as PyIcebergTable
    from sqlglot import DialectType
    from engines.iceberg.query import DuckDBQueryEngine
    from engines.iceberg.transaction import WAPTransactionManager

from engines.iceberg.arrow import (
    DEFAULT_SPILL_THRESHOLD_BYTES,
    SpillableArrowBuffer,
    align_arrow_table_to_schema,
    build_aligned_record_batch_reader,
    normalize_arrow_schema_for_iceberg,
    validate_arrow_schema,
)
from engines.iceberg.parser import (
    AddColumnAction,
    CreateTableMetadata,
    DeleteColumnAction,
    IcebergSQLParser,
    MoveColumnAction,
    RenameColumnAction,
    UpdateColumnAction,
)
from engines.iceberg.identifiers import iter_case_fallback_ids
from engines.iceberg.transaction import DMLOperation, StagedOperation
from utils.sql import visible_cte_map

logger = logging.getLogger(__name__)
_PLAIN_SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass
class CreateTableResult:
    """Outcome of executing a CREATE TABLE / CTAS statement."""
    reader: t.Optional[pa.RecordBatchReader] = None
    pa_table: t.Optional[pa.Table] = None
    already_populated: bool = False
    rowcount: int = -1
    created_new_table: t.Optional[str] = None
    props_sync_table: t.Optional[str] = None
    props_to_set: t.Dict[str, str] = field(default_factory=dict)
    props_to_remove: t.List[str] = field(default_factory=list)
    cleanup: t.Optional[t.Callable[[], None]] = None


def _iceberg_types_match(t1: IcebergType, t2: IcebergType) -> bool:
    if type(t1) is not type(t2):
        return False
    if isinstance(t1, StructType):
        t2_struct = t.cast(StructType, t2)
        if len(t1.fields) != len(t2_struct.fields):
            return False
        return all(_nested_fields_match(f1, f2) for f1, f2 in zip(t1.fields, t2_struct.fields))
    if isinstance(t1, ListType):
        t2_list = t.cast(ListType, t2)
        return (
            t1.element_required == t2_list.element_required
            and _iceberg_types_match(t1.element_type, t2_list.element_type)
        )
    if isinstance(t1, MapType):
        t2_map = t.cast(MapType, t2)
        return (
            t1.value_required == t2_map.value_required
            and _iceberg_types_match(t1.key_type, t2_map.key_type)
            and _iceberg_types_match(t1.value_type, t2_map.value_type)
        )
    return t1 == t2


def _default_values_equal(v1: t.Any, v2: t.Any) -> bool:
    if isinstance(v1, float) and isinstance(v2, float) and math.isnan(v1) and math.isnan(v2):
        return True
    return v1 == v2


def _nested_fields_match(f1: NestedField, f2: NestedField) -> bool:
    return (
        f1.name == f2.name
        and f1.required == f2.required
        and (f1.doc or None) == (f2.doc or None)
        and _default_values_equal(f1.initial_default, f2.initial_default)
        and _default_values_equal(f1.write_default, f2.write_default)
        and _iceberg_types_match(f1.field_type, f2.field_type)
    )


def _normalize_spec_fields(schema: Schema, spec: PartitionSpec) -> t.List[t.Tuple[t.Optional[str], t.Any, str]]:
    return [
        (schema.find_column_name(pf.source_id), pf.transform, pf.name)
        for pf in spec.fields
    ]


def _table_metadata_matches(existing_tbl: PyIcebergTable, create_meta: CreateTableMetadata) -> bool:
    existing_schema = existing_tbl.schema()
    requested_schema = create_meta.schema
    if len(existing_schema.fields) != len(requested_schema.fields):
        return False
    if not all(_nested_fields_match(f1, f2) for f1, f2 in zip(existing_schema.fields, requested_schema.fields)):
        return False

    existing_pks = {existing_schema.find_column_name(fid) for fid in existing_schema.identifier_field_ids}
    requested_pks = {requested_schema.find_column_name(fid) for fid in requested_schema.identifier_field_ids}
    if existing_pks != requested_pks:
        return False

    if _normalize_spec_fields(existing_schema, existing_tbl.spec()) != _normalize_spec_fields(
        requested_schema, create_meta.partition_spec
    ):
        return False

    if create_meta.location is not None and existing_tbl.location().rstrip("/") != create_meta.location.rstrip("/"):
        return False

    requested_props = {str(k): str(v) for k, v in (create_meta.properties or {}).items()}
    req_fv = requested_props.get("format-version")
    if req_fv is not None and str(existing_tbl.metadata.format_version) != req_fv:
        return False
    return True


def _compute_property_diff(
    existing_tbl: PyIcebergTable,
    create_meta: CreateTableMetadata,
    pending_props_to_set: t.Optional[t.Dict[str, str]] = None,
    pending_props_to_remove: t.Optional[t.Iterable[str]] = None,
) -> t.Tuple[t.Dict[str, str], t.List[str]]:
    existing_props = {str(k): str(v) for k, v in existing_tbl.properties.items()}
    for k in (pending_props_to_remove or ()):
        existing_props.pop(str(k), None)
    for k, v in (pending_props_to_set or {}).items():
        existing_props[str(k)] = str(v)
    requested_props = {str(k): str(v) for k, v in (create_meta.properties or {}).items()}
    existing_props.pop("format-version", None)
    requested_props.pop("format-version", None)
    to_set = {k: v for k, v in requested_props.items() if existing_props.get(k) != v}
    to_remove = [k for k in existing_props if k not in requested_props]
    return to_set, to_remove


def _collect_type_paths(
    field_type: IcebergType,
    prefix: t.Tuple[str, ...],
    out: t.Set[t.Tuple[str, ...]],
) -> None:
    if isinstance(field_type, StructType):
        for sf in field_type.fields:
            sp = (*prefix, sf.name.lower())
            out.add(sp)
            _collect_type_paths(sf.field_type, sp, out)
    elif isinstance(field_type, ListType):
        lp = (*prefix, "element")
        out.add(lp)
        _collect_type_paths(field_type.element_type, lp, out)
    elif isinstance(field_type, MapType):
        kp = (*prefix, "key")
        out.add(kp)
        _collect_type_paths(field_type.key_type, kp, out)
        vp = (*prefix, "value")
        out.add(vp)
        _collect_type_paths(field_type.value_type, vp, out)


def _collect_schema_paths(schema: Schema) -> t.Set[t.Tuple[str, ...]]:
    paths: t.Set[t.Tuple[str, ...]] = set()
    for f in schema.fields:
        cur = (f.name.lower(),)
        paths.add(cur)
        _collect_type_paths(f.field_type, cur, paths)
    return paths


def _norm_col_path(path: t.Union[str, t.Tuple[str, ...]]) -> t.Tuple[str, ...]:
    return tuple(p.lower() for p in path) if isinstance(path, tuple) else (path.lower(),)


def _find_schema_field_by_path(schema: Schema, path: t.Union[str, t.Tuple[str, ...]]) -> t.Optional[NestedField]:
    parts = (path,) if isinstance(path, str) else tuple(path)
    if not parts:
        return None
    matched = next((f for f in schema.fields if f.name.lower() == parts[0].lower()), None)
    if matched is None:
        return None
    for seg in parts[1:]:
        seg_l = seg.lower()
        ft = matched.field_type
        if isinstance(ft, StructType):
            matched = next((f for f in ft.fields if f.name.lower() == seg_l), None)
        elif isinstance(ft, ListType):
            matched = ft.element_field if seg_l == "element" else None
        elif isinstance(ft, MapType):
            if seg_l == "key":
                matched = ft.key_field
            elif seg_l == "value":
                matched = ft.value_field
            else:
                return None
        else:
            return None
        if matched is None:
            return None
    return matched


def _referenced_norm_paths(action: t.Any) -> t.List[t.Tuple[str, ...]]:
    if isinstance(action, RenameColumnAction):
        return [_norm_col_path(action.from_path)]
    if isinstance(action, MoveColumnAction):
        paths = [_norm_col_path(action.path)]
        if action.after_path is not None:
            paths.append(_norm_col_path(action.after_path))
        return paths
    if hasattr(action, "path"):
        return [_norm_col_path(action.path)]
    return []


def _paths_overlap(a: t.Tuple[str, ...], b: t.Tuple[str, ...]) -> bool:
    return a[: len(b)] == b or b[: len(a)] == a


def _filter_conditional_alter_actions(
    actions: t.List[t.Any],
    schema: Schema,
) -> t.List[t.Any]:
    """Filters IF NOT EXISTS / IF EXISTS column actions against live schema state."""
    if not any(
        (isinstance(a, AddColumnAction) and a.if_not_exists)
        or (isinstance(a, DeleteColumnAction) and a.if_exists)
        for a in actions
    ):
        return list(actions)

    known_paths = _collect_schema_paths(schema)
    filtered: t.List[t.Any] = []
    skipped_add_path: t.Optional[t.Tuple[str, ...]] = None

    for action in actions:
        if isinstance(action, AddColumnAction):
            np = _norm_col_path(action.path)
            if action.if_not_exists and np in known_paths:
                skipped_add_path = np
                continue
            skipped_add_path = None
            known_paths.add(np)
            if action.field_type is not None:
                _collect_type_paths(action.field_type, np, known_paths)
            filtered.append(action)
        elif isinstance(action, MoveColumnAction):
            if (
                action.from_add_column
                and skipped_add_path is not None
                and _norm_col_path(action.path) == skipped_add_path
            ):
                skipped_add_path = None
                continue
            skipped_add_path = None
            filtered.append(action)
        elif isinstance(action, DeleteColumnAction):
            skipped_add_path = None
            np = _norm_col_path(action.path)
            if action.if_exists and np not in known_paths:
                continue
            known_paths = {p for p in known_paths if p[: len(np)] != np}
            filtered.append(action)
        elif isinstance(action, RenameColumnAction):
            skipped_add_path = None
            fp = _norm_col_path(action.from_path)
            tp = (*fp[:-1], action.to_name.lower())
            known_paths = {
                (*tp, *p[len(fp) :]) if p[: len(fp)] == fp else p
                for p in known_paths
            }
            filtered.append(action)
        else:
            skipped_add_path = None
            filtered.append(action)

    return filtered


def _split_alter_action_batches(actions: t.List[t.Any]) -> t.List[t.List[t.Any]]:
    """Splits ALTER schema actions into sequential `update_schema` commits when paths depend on prior edits."""
    units: t.List[t.List[t.Any]] = []
    idx = 0
    while idx < len(actions):
        action = actions[idx]
        if isinstance(action, RenameColumnAction):
            fp = _norm_col_path(action.from_path)
            unit = [action]
            nxt_idx = idx + 1
            while nxt_idx < len(actions):
                nxt = actions[nxt_idx]
                if isinstance(nxt, (UpdateColumnAction, MoveColumnAction)) and _norm_col_path(nxt.path) == fp:
                    unit.append(nxt)
                    nxt_idx += 1
                else:
                    break
            units.append(unit)
            idx = nxt_idx
        else:
            units.append([action])
            idx += 1

    action_batches: t.List[t.List[t.Any]] = [[]]
    renamed_targets: t.Set[t.Tuple[str, ...]] = set()
    renamed_sources: t.Set[t.Tuple[str, ...]] = set()
    moved_paths: t.Set[t.Tuple[str, ...]] = set()
    added_paths: t.Set[t.Tuple[str, ...]] = set()
    updated_paths: t.Set[t.Tuple[str, ...]] = set()
    deleted_paths: t.Set[t.Tuple[str, ...]] = set()

    def _action_needs_split(action: t.Any) -> bool:
        refs = _referenced_norm_paths(action)
        if deleted_paths and any(_paths_overlap(np, dp) for np in refs for dp in deleted_paths):
            return True
        if renamed_targets and any(_paths_overlap(np, rt) for np in refs for rt in renamed_targets):
            return True
        if (
            moved_paths
            and isinstance(action, (DeleteColumnAction, RenameColumnAction))
            and any(_paths_overlap(np, mp) for np in refs for mp in moved_paths)
        ):
            return True
        if (
            updated_paths
            and isinstance(action, (DeleteColumnAction, UpdateColumnAction))
            and any(_paths_overlap(np, up) for np in refs for up in updated_paths)
        ):
            return True
        if (
            renamed_sources
            and isinstance(action, AddColumnAction)
            and any(_paths_overlap(np, rs) for np in refs for rs in renamed_sources)
        ):
            return True
        if added_paths:
            if isinstance(action, (RenameColumnAction, UpdateColumnAction, DeleteColumnAction)) or (
                isinstance(action, MoveColumnAction) and not action.from_add_column
            ):
                if any(_paths_overlap(np, ap) for np in refs for ap in added_paths):
                    return True
            elif isinstance(action, AddColumnAction):
                if any(np != ap and np[: len(ap)] == ap for np in refs for ap in added_paths):
                    return True
        return False

    for unit in units:
        if any(_action_needs_split(action) for action in unit):
            action_batches.append([])
            renamed_targets.clear()
            renamed_sources.clear()
            moved_paths.clear()
            added_paths.clear()
            updated_paths.clear()
            deleted_paths.clear()

        for action in unit:
            action_batches[-1].append(action)
            if isinstance(action, RenameColumnAction):
                fp = _norm_col_path(action.from_path)
                renamed_sources.add(fp)
                renamed_targets.add((*fp[:-1], action.to_name.lower()))
            elif isinstance(action, AddColumnAction):
                added_paths.add(_norm_col_path(action.path))
            elif isinstance(action, UpdateColumnAction):
                updated_paths.add(_norm_col_path(action.path))
            elif isinstance(action, DeleteColumnAction):
                deleted_paths.add(_norm_col_path(action.path))
            elif isinstance(action, MoveColumnAction):
                moved_paths.add(_norm_col_path(action.path))
                if action.after_path is not None:
                    moved_paths.add(_norm_col_path(action.after_path))

    return action_batches


class DDLExecutor:
    """Executes Iceberg DDL & metadata commands (CREATE, DROP, ALTER, DESCRIBE, SHOW)."""

    def __init__(
        self,
        catalog: Catalog,
        query_engine: DuckDBQueryEngine,
        txn: WAPTransactionManager,
        dialect: DialectType,
        lowercase_identifiers: bool = False,
        batch_size: int = 8192,
    ):
        self._catalog = catalog
        self._query = query_engine
        self._txn = txn
        self.dialect = dialect
        self._lowercase_identifiers = lowercase_identifiers
        self._batch_size = batch_size
        self._rename_table_supported: t.Optional[bool] = None

    def qualify_identifier(self, name: str) -> str:
        name = self._query.strip_catalog_prefix(name)
        if "." not in name and self._query.default_namespace:
            return f"{self._query.default_namespace}.{name}"
        return name

    def drop_temp_table(self, table_name: str, label: str = "temporary table") -> None:
        try:
            try:
                self._catalog.purge_table(table_name)
            except (NotImplementedError, AttributeError):
                self._catalog.drop_table(table_name)
        except Exception as drop_err:
            logger.warning(f"Failed to clean up {label} '{table_name}': {drop_err}")

    def execute_create_database(
        self, query: str, tokens: t.Optional[t.List[t.Any]] = None
    ) -> None:
        create_meta = IcebergSQLParser.parse_create_database(
            query, self.dialect, lowercase=self._lowercase_identifiers, tokens=tokens
        )
        namespace = self._query.strip_catalog_prefix(create_meta.namespace, is_namespace=True)
        if create_meta.if_not_exists:
            self._catalog.create_namespace_if_not_exists(
                namespace, properties=create_meta.properties
            )
        else:
            self._catalog.create_namespace(
                namespace, properties=create_meta.properties
            )

    def _effective_flush_threshold(self) -> int:
        threshold = self._txn.flush_threshold_bytes
        return threshold if threshold > 0 else DEFAULT_SPILL_THRESHOLD_BYTES

    def _append_reader_chunked(
        self,
        target_tbl: PyIcebergTable,
        reader: pa.RecordBatchReader,
        prep_batch: t.Callable[[pa.RecordBatch], pa.Table],
    ) -> int:
        """Flushes reader batches in flush_threshold_bytes-bounded pa.Table chunks inside one transaction."""
        threshold = self._effective_flush_threshold()
        rows_written = 0
        chunks: t.List[pa.Table] = []
        chunk_bytes = 0
        tx: t.Any = None

        with contextlib.ExitStack() as stack:
            for batch in reader:
                if batch.num_rows == 0:
                    continue
                aligned = prep_batch(batch)
                if aligned.num_rows == 0:
                    continue
                chunks.append(aligned)
                chunk_bytes += aligned.nbytes
                rows_written += aligned.num_rows
                if chunk_bytes >= threshold:
                    if tx is None:
                        tx = stack.enter_context(target_tbl.transaction())
                    tx.append(chunks[0] if len(chunks) == 1 else pa.concat_tables(chunks))
                    chunks.clear()
                    chunk_bytes = 0
            if chunks:
                if tx is None:
                    tx = stack.enter_context(target_tbl.transaction())
                tx.append(chunks[0] if len(chunks) == 1 else pa.concat_tables(chunks))
        return rows_written

    def _populate_table_from_source(
        self,
        target_tbl: PyIcebergTable,
        target_name: str,
        *,
        is_positional: bool,
        reader: t.Optional[pa.RecordBatchReader] = None,
        pa_table: t.Optional[pa.Table] = None,
    ) -> int:
        iceberg_schema = target_tbl.schema()
        arrow_schema = iceberg_schema.as_arrow()
        rows_written = 0
        if reader is not None:
            try:
                validate_arrow_schema(
                    target_tbl,
                    target_name,
                    reader.schema,
                    is_positional_insert=is_positional,
                )
                if target_tbl.spec().is_unpartitioned():
                    rows_counter = [0]

                    def _prep(b: pa.RecordBatch) -> pa.Table:
                        aligned = align_arrow_table_to_schema(
                            pa.Table.from_batches([b]),
                            target_tbl,
                            is_positional_insert=is_positional,
                            arrow_schema=arrow_schema,
                            iceberg_schema=iceberg_schema,
                        )
                        rows_counter[0] += aligned.num_rows
                        return aligned

                    first_aligned, stream_reader = build_aligned_record_batch_reader(reader, _prep)
                    if first_aligned is not None and stream_reader is not None:
                        target_tbl.append(stream_reader)
                    rows_written = rows_counter[0]
                else:
                    def _prep_part(b: pa.RecordBatch) -> pa.Table:
                        return align_arrow_table_to_schema(
                            pa.Table.from_batches([b]),
                            target_tbl,
                            is_positional_insert=is_positional,
                            arrow_schema=arrow_schema,
                            iceberg_schema=iceberg_schema,
                        )

                    rows_written = self._append_reader_chunked(target_tbl, reader, _prep_part)
            finally:
                self._query.clear_registered_tables()
        elif pa_table is not None:
            validate_arrow_schema(
                target_tbl,
                target_name,
                pa_table,
                is_positional_insert=is_positional,
            )
            aligned = align_arrow_table_to_schema(
                pa_table,
                target_tbl,
                is_positional_insert=is_positional,
                arrow_schema=arrow_schema,
                iceberg_schema=iceberg_schema,
            )
            if aligned.num_rows > 0:
                target_tbl.append(aligned)
            rows_written = aligned.num_rows
        return rows_written

    def _write_buffered_or_ipc_chunks(
        self,
        new_tbl: PyIcebergTable,
        create_meta: CreateTableMetadata,
        threshold: int,
        spill_buf: SpillableArrowBuffer,
    ) -> None:
        spill_buf.finalize()
        if spill_buf.total_rows == 0:
            return
        if create_meta.partition_spec.is_unpartitioned():
            new_tbl.append(spill_buf.to_record_batch_reader())
            return
        if not spill_buf.spilled:
            tbl = spill_buf.to_table()
            if tbl is not None:
                new_tbl.append(tbl)
            return
        with new_tbl.transaction() as tx:
            for chunk in spill_buf.iter_tables(max_chunk_bytes=threshold):
                tx.append(chunk)

    def _replace_table_via_staging(
        self,
        create_meta: CreateTableMetadata,
        old_table_name: str,
        namespace_tuple: t.Any,
        *,
        is_ctas: bool,
        is_positional: bool,
        reader: t.Optional[pa.RecordBatchReader],
        pa_table: t.Optional[pa.Table],
    ) -> int:
        raw_catalog = getattr(self._catalog, "_target", self._catalog)
        if (
            create_meta.location is not None
            and (
                self._rename_table_supported is False
                or getattr(type(raw_catalog), "rename_table", None) is Catalog.rename_table
            )
        ):
            return self._replace_table_same_location(
                create_meta,
                old_table_name,
                is_ctas=is_ctas,
                is_positional=is_positional,
                reader=reader,
                pa_table=pa_table,
            )
        ns_prefix = f"{self._catalog.namespace_to_string(namespace_tuple)}." if namespace_tuple else ""
        staging_name = f"{ns_prefix}__iceberg_stage_{uuid.uuid4().hex}"
        staging_tbl = self._catalog.create_table(
            staging_name,
            create_meta.schema,
            location=create_meta.location,
            partition_spec=create_meta.partition_spec,
            properties=create_meta.properties,
        )
        rows_written = -1
        try:
            if is_ctas:
                rows_written = self._populate_table_from_source(
                    staging_tbl,
                    staging_name,
                    is_positional=is_positional,
                    reader=reader,
                    pa_table=pa_table,
                )
        except Exception:
            self.drop_temp_table(staging_name, "staging table")
            raise

        backup_name = f"{ns_prefix}__iceberg_backup_{uuid.uuid4().hex}"
        try:
            self._catalog.rename_table(old_table_name, backup_name)
            self._rename_table_supported = True
        except NotImplementedError:
            self._rename_table_supported = False
            staging_dropped = False
            try:
                if create_meta.location is not None:
                    # Explicit location cannot be shared between staging_tbl and new_tbl; buffer/spill then drop staging first
                    threshold = self._effective_flush_threshold()
                    with SpillableArrowBuffer(threshold, prefix="stage_spill") as spill_buf:
                        if is_ctas and staging_tbl.current_snapshot() is not None:
                            for batch in staging_tbl.scan().to_arrow_batch_reader():
                                if batch.num_rows > 0:
                                    spill_buf.append(pa.Table.from_batches([batch]))
                        spill_buf.finalize()
                        self.drop_temp_table(staging_name, "temporary staging table")
                        staging_dropped = True
                        self._catalog.drop_table(old_table_name)
                        new_tbl = self._catalog.create_table(
                            create_meta.table_name,
                            create_meta.schema,
                            location=create_meta.location,
                            partition_spec=create_meta.partition_spec,
                            properties=create_meta.properties,
                        )
                        self._write_buffered_or_ipc_chunks(new_tbl, create_meta, threshold, spill_buf)
                else:
                    self._catalog.drop_table(old_table_name)
                    new_tbl = self._catalog.create_table(
                        create_meta.table_name,
                        create_meta.schema,
                        location=create_meta.location,
                        partition_spec=create_meta.partition_spec,
                        properties=create_meta.properties,
                    )
                    if is_ctas and staging_tbl.current_snapshot() is not None:
                        scan = staging_tbl.scan()
                        if create_meta.partition_spec.is_unpartitioned():
                            new_tbl.append(scan.to_arrow_batch_reader())
                        else:
                            self._append_reader_chunked(
                                new_tbl,
                                scan.to_arrow_batch_reader(),
                                lambda b: pa.Table.from_batches([b]),
                            )
            finally:
                if not staging_dropped:
                    self.drop_temp_table(staging_name, "temporary staging table")
        except Exception:
            self.drop_temp_table(staging_name, "staging table")
            raise
        else:
            try:
                self._catalog.rename_table(staging_name, create_meta.table_name)
            except Exception:
                try:
                    self._catalog.rename_table(backup_name, old_table_name)
                except Exception as restore_err:
                    logger.error(
                        f"CRITICAL: Failed to restore backup '{backup_name}' to '{old_table_name}': {restore_err}"
                    )
                self.drop_temp_table(staging_name, "staging table")
                raise
            self.drop_temp_table(backup_name, "backup table")
        return rows_written

    def _replace_table_same_location(
        self,
        create_meta: CreateTableMetadata,
        old_table_name: str,
        *,
        is_ctas: bool,
        is_positional: bool,
        reader: t.Optional[pa.RecordBatchReader],
        pa_table: t.Optional[pa.Table],
    ) -> int:
        # Explicit identical location cannot coexist with staging table; validate & align BEFORE drop
        target_arrow_schema = create_meta.schema.as_arrow()
        threshold = self._effective_flush_threshold()

        with SpillableArrowBuffer(threshold, prefix="replace") as spill_buf:
            if is_ctas:
                if reader is not None:
                    try:
                        validate_arrow_schema(
                            create_meta.schema,
                            create_meta.table_name,
                            reader.schema,
                            is_positional_insert=is_positional,
                        )
                        for batch in reader:
                            if batch.num_rows == 0:
                                continue
                            aligned = align_arrow_table_to_schema(
                                pa.Table.from_batches([batch]),
                                None,
                                is_positional_insert=is_positional,
                                arrow_schema=target_arrow_schema,
                                iceberg_schema=create_meta.schema,
                            )
                            spill_buf.append(aligned)
                    finally:
                        self._query.clear_registered_tables()
                elif pa_table is not None:
                    validate_arrow_schema(
                        create_meta.schema,
                        create_meta.table_name,
                        pa_table,
                        is_positional_insert=is_positional,
                    )
                    aligned = align_arrow_table_to_schema(
                        pa_table,
                        None,
                        is_positional_insert=is_positional,
                        arrow_schema=target_arrow_schema,
                        iceberg_schema=create_meta.schema,
                    )
                    spill_buf.append(aligned)

            spill_buf.finalize()
            self._catalog.drop_table(old_table_name)
            new_tbl = self._catalog.create_table(
                create_meta.table_name,
                create_meta.schema,
                location=create_meta.location,
                partition_spec=create_meta.partition_spec,
                properties=create_meta.properties,
            )
            if spill_buf.total_rows > 0:
                self._write_buffered_or_ipc_chunks(new_tbl, create_meta, threshold, spill_buf)
                return spill_buf.total_rows
            return 0 if is_ctas else -1

    def execute_create_table(
        self,
        create_exp: exp.Create,
        *,
        is_ctas: bool,
        df: t.Optional[DataFrame] = None,
        in_explicit_txn: bool = False,
    ) -> CreateTableResult:
        create_kind = str(create_exp.kind or "").upper()
        if create_kind and create_kind != "TABLE":
            raise NotImplementedError(f"CREATE {create_kind} unsupported.")
        reader: t.Optional[pa.RecordBatchReader] = None
        pa_table: t.Optional[pa.Table] = None
        inferred_schema = None
        ctas_cleanup: t.Optional[t.Callable[[], None]] = None

        try:
            if is_ctas:
                pa_schema = None
                if isinstance(create_exp.expression, (exp.Query, exp.Values)):
                    query_src = (
                        exp.select("*").from_(exp.Subquery(this=create_exp.expression.copy()))
                        if isinstance(create_exp.expression, exp.Values)
                        else create_exp.expression.copy()
                    )
                    IcebergSQLParser.propagate_create_with(query_src, create_exp)
                    rel = self._query.build_select_relation(query_src)
                    if create_exp.args.get("replace"):
                        target_name = self.qualify_identifier(
                            IcebergSQLParser.extract_table_name(create_exp, self.dialect, lowercase=self._lowercase_identifiers)
                        )
                        if self._query.has_cached_table(target_name):
                            # Drain into a spillable buffer before replacing target (works even for self-referencing views)
                            threshold = self._effective_flush_threshold()
                            ctas_spill = SpillableArrowBuffer(threshold, prefix="ctas_replace")
                            ctas_cleanup = ctas_spill.close
                            raw_reader = rel.to_arrow_reader(self._batch_size)
                            raw_schema = raw_reader.schema
                            for batch in raw_reader:
                                if batch.num_rows > 0:
                                    ctas_spill.append(pa.Table.from_batches([batch]))
                            reader = ctas_spill.to_record_batch_reader(empty_schema=raw_schema)
                        else:
                            reader = rel.to_arrow_reader(self._batch_size)
                    else:
                        reader = rel.to_arrow_reader(self._batch_size)
                    pa_schema = reader.schema
                elif df is not None:
                    pa_table = pa.Table.from_pandas(df, preserve_index=False)
                    pa_schema = pa_table.schema

                if pa_schema and not isinstance(create_exp.this, exp.Schema):
                    raw_schema = _pyarrow_to_schema_without_ids(normalize_arrow_schema_for_iceberg(pa_schema))
                    inferred_schema = assign_fresh_schema_ids(raw_schema)

            create_meta = IcebergSQLParser.parse_create_table(
                create_exp, self.dialect, inferred_schema=inferred_schema, lowercase=self._lowercase_identifiers
            )
            create_meta.table_name = self.qualify_identifier(create_meta.table_name)
            namespace_tuple = self._catalog.namespace_from(create_meta.table_name)
            if namespace_tuple and not self._catalog.namespace_exists(namespace_tuple):
                namespace_str = self._catalog.namespace_to_string(namespace_tuple)
                raise NoSuchNamespaceError(
                    f"Cannot create table '{create_meta.table_name}'. "
                    f"Namespace '{namespace_str}' does not exist."
                )

            # CREATE OR REPLACE TABLE
            if create_exp.args.get("replace"):
                existing_tbl: t.Optional[PyIcebergTable] = None
                try:
                    existing_tbl = self._query.load_table(create_meta.table_name)
                except NoSuchTableError:
                    existing_tbl = None

                if existing_tbl is not None:
                    canonical_old_id = self._query.canonical_table_id(existing_tbl)
                    if _table_metadata_matches(existing_tbl, create_meta):
                        # Preserve Table UUID & snapshot history via in-place overwrite/truncate and property sync
                        txn_state = self._txn.get_state(canonical_old_id) if self._txn.is_active else None
                        to_set, to_remove = _compute_property_diff(
                            existing_tbl,
                            create_meta,
                            pending_props_to_set=txn_state.pending_props_to_set if txn_state is not None else None,
                            pending_props_to_remove=txn_state.pending_props_to_remove if txn_state is not None else None,
                        )
                        if is_ctas:
                            return CreateTableResult(
                                reader=reader,
                                pa_table=pa_table,
                                already_populated=False,
                                props_sync_table=canonical_old_id if (to_set or to_remove) else None,
                                props_to_set=to_set,
                                props_to_remove=to_remove,
                                cleanup=ctas_cleanup,
                            )
                        if self._txn.is_active:
                            savepoint = self._txn.snapshot_table_state(canonical_old_id)
                            try:
                                self._txn.ensure_table(canonical_old_id, existing_tbl)
                                if to_set or to_remove:
                                    self._txn.stage_property_updates(canonical_old_id, to_set, to_remove)
                                self._txn.stage(
                                    canonical_old_id,
                                    StagedOperation(action=DMLOperation.TRUNCATE, table=canonical_old_id),
                                )
                            except Exception:
                                self._txn.restore_table_state(canonical_old_id, savepoint)
                                raise
                        else:
                            has_snap = existing_tbl.current_snapshot() is not None
                            if to_set or to_remove or has_snap:
                                with existing_tbl.transaction() as txn:
                                    if to_set:
                                        txn.set_properties(to_set)
                                    if to_remove:
                                        txn.remove_properties(*to_remove)
                                    if has_snap:
                                        txn.delete(delete_filter=ALWAYS_TRUE)
                                self._query.evict_table_cache(create_meta.table_name)
                        if ctas_cleanup is not None:
                            ctas_cleanup()
                            ctas_cleanup = None
                        return CreateTableResult(already_populated=True, rowcount=-1)

                    if in_explicit_txn:
                        raise RuntimeError(
                            f"Cannot replace table '{create_meta.table_name}' with changed schema or metadata "
                            f"inside an active transaction. Commit or roll back first."
                        )
                    is_positional = isinstance(create_exp.expression, (exp.Query, exp.Values))
                    same_explicit_location = (
                        create_meta.location is not None
                        and create_meta.location.rstrip("/") == existing_tbl.location().rstrip("/")
                    )
                    if not same_explicit_location:
                        replaced_rows = self._replace_table_via_staging(
                            create_meta,
                            canonical_old_id,
                            namespace_tuple,
                            is_ctas=is_ctas,
                            is_positional=is_positional,
                            reader=reader,
                            pa_table=pa_table,
                        )
                    else:
                        replaced_rows = self._replace_table_same_location(
                            create_meta,
                            canonical_old_id,
                            is_ctas=is_ctas,
                            is_positional=is_positional,
                            reader=reader,
                            pa_table=pa_table,
                        )

                    if ctas_cleanup is not None:
                        ctas_cleanup()
                        ctas_cleanup = None
                    self._txn.drop_table_state(canonical_old_id)
                    self._query.evict_table_cache(canonical_old_id)
                    if create_meta.table_name != canonical_old_id:
                        self._query.evict_table_cache(create_meta.table_name)
                    return CreateTableResult(already_populated=True, rowcount=replaced_rows)

            if is_ctas:
                is_positional = isinstance(create_exp.expression, (exp.Query, exp.Values))
                if reader is not None:
                    validate_arrow_schema(
                        create_meta.schema,
                        create_meta.table_name,
                        reader.schema,
                        is_positional_insert=is_positional,
                    )
                elif pa_table is not None:
                    validate_arrow_schema(
                        create_meta.schema,
                        create_meta.table_name,
                        pa_table,
                        is_positional_insert=is_positional,
                    )

            if create_meta.if_not_exists:
                self._catalog.create_table_if_not_exists(
                    create_meta.table_name,
                    create_meta.schema,
                    location=create_meta.location,
                    partition_spec=create_meta.partition_spec,
                    properties=create_meta.properties,
                )
            else:
                self._catalog.create_table(
                    create_meta.table_name,
                    create_meta.schema,
                    location=create_meta.location,
                    partition_spec=create_meta.partition_spec,
                    properties=create_meta.properties,
                )
            self._query.evict_table_cache(create_meta.table_name)
            return CreateTableResult(
                reader=reader,
                pa_table=pa_table,
                already_populated=False,
                created_new_table=create_meta.table_name if is_ctas else None,
                cleanup=ctas_cleanup,
            )
        except Exception:
            if ctas_cleanup is not None:
                ctas_cleanup()
            raise

    def _validate_no_circular_view_ref(self, view_name: str, view_query: exp.Query) -> None:
        """Rejects self-referential or circular CREATE [OR REPLACE] VIEW definitions."""
        target_canon = self._query.strip_catalog_prefix(view_name).lower()

        def _extract_refs(query_node: exp.Expression, fallback_ns: t.Optional[str]) -> t.List[str]:
            refs: t.List[str] = []
            for tbl_node in query_node.find_all(exp.Table):
                if not tbl_node.name:
                    continue
                if not tbl_node.db and not tbl_node.catalog and tbl_node.name.lower() in visible_cte_map(tbl_node):
                    continue
                raw_ref = IcebergSQLParser.extract_table_name(
                    tbl_node, self.dialect, lowercase=self._lowercase_identifiers
                )
                if "." not in raw_ref and fallback_ns:
                    raw_ref = f"{fallback_ns}.{raw_ref}"
                refs.append(self.qualify_identifier(raw_ref))
            return refs

        visited: t.Set[str] = set()
        pending = _extract_refs(view_query, self._query.default_namespace)
        while pending:
            ref = pending.pop()
            canon = self._query.strip_catalog_prefix(ref).lower()
            if canon == target_canon:
                raise ValueError(f"View '{view_name}' cannot reference itself directly or indirectly.")
            if canon in visited:
                continue
            visited.add(canon)
            referenced_view = self._query.try_load_view(ref)
            if referenced_view is None:
                continue
            try:
                ver = referenced_view.current_version()
                ver_ns = ".".join(ver.default_namespace) if ver.default_namespace else self._query.default_namespace
                for rep in ver.representations:
                    sql_text = getattr(rep, "sql", None)
                    if not sql_text:
                        continue
                    rep_ast = parse_one(sql_text, read=self.dialect)
                    pending.extend(_extract_refs(rep_ast, ver_ns))
            except Exception:
                continue

    def execute_create_view(self, create_exp: exp.Create) -> None:
        if not isinstance(create_exp.expression, exp.Query):
            raise ValueError("CREATE VIEW requires a SELECT query.")
        props_exp = t.cast("t.Optional[exp.Properties]", create_exp.args.get("properties"))
        if create_exp.args.get("temporary") or (
            props_exp is not None and any(isinstance(p, exp.TemporaryProperty) for p in props_exp.expressions)
        ):
            raise NotImplementedError("CREATE TEMPORARY VIEW is unsupported.")

        view_name = self.qualify_identifier(
            IcebergSQLParser.extract_table_name(create_exp, self.dialect, lowercase=self._lowercase_identifiers)
        )
        if_not_exists = bool(create_exp.args.get("exists"))
        replace = bool(create_exp.args.get("replace"))

        if if_not_exists and not replace:
            for cand in iter_case_fallback_ids(view_name, self._lowercase_identifiers):
                try:
                    if self._catalog.view_exists(cand):
                        return
                except (NoSuchNamespaceError, ValueError):
                    continue

        self._validate_no_circular_view_ref(view_name, create_exp.expression)

        # Support optional header aliases & comments: CREATE VIEW db.v (col_a COMMENT '...', col_b) AS SELECT ...
        view_query = create_exp.expression.copy()
        col_comments: t.Dict[str, str] = {}
        if isinstance(create_exp.this, exp.Schema) and create_exp.this.expressions:
            col_aliases: t.List[exp.Identifier] = []
            for col_node in create_exp.this.expressions:
                if isinstance(col_node, (exp.ColumnDef, exp.Identifier, exp.Column)):
                    col_aliases.append(exp.Identifier(this=col_node.name, quoted=True))
                    if isinstance(col_node, exp.ColumnDef):
                        for constr in col_node.constraints:
                            if isinstance(constr.kind, exp.CommentColumnConstraint):
                                col_comments[col_node.name] = IcebergSQLParser.extract_property_str(constr.kind.this)
            if col_aliases:
                view_query = exp.select(*[exp.column(c.name, quoted=True) for c in col_aliases]).from_(
                    exp.Subquery(
                        this=view_query,
                        alias=exp.TableAlias(this=exp.Identifier(this="_v", quoted=False), columns=col_aliases),
                    )
                )

        IcebergSQLParser.propagate_create_with(view_query, create_exp)

        try:
            pa_schema = self._query.build_select_relation(view_query, schema_only=True).to_arrow_reader(1).schema
        finally:
            self._query.clear_registered_tables()

        raw_schema = _pyarrow_to_schema_without_ids(normalize_arrow_schema_for_iceberg(pa_schema))
        view_schema = assign_fresh_schema_ids(raw_schema)
        if col_comments:
            view_schema = Schema(*[
                NestedField(
                    field_id=f.field_id,
                    name=f.name,
                    field_type=f.field_type,
                    required=f.required,
                    doc=col_comments.get(f.name, f.doc),
                )
                for f in view_schema.fields
            ])

        namespace_tuple = self._catalog.namespace_from(view_name)
        if namespace_tuple and not self._catalog.namespace_exists(namespace_tuple):
            raise NoSuchNamespaceError(
                f"Cannot create view '{view_name}'. Namespace '{self._catalog.namespace_to_string(namespace_tuple)}' does not exist."
            )

        view_props: t.Dict[str, str] = {}
        if props_exp:
            for prop_exp in props_exp.expressions:
                if isinstance(prop_exp, exp.SchemaCommentProperty):
                    view_props["comment"] = IcebergSQLParser.extract_property_str(prop_exp.this)
                elif "value" in prop_exp.args:
                    key = IcebergSQLParser.extract_property_str(prop_exp.this)
                    view_props[key] = IcebergSQLParser.extract_property_str(prop_exp.args["value"])

        qualified_view_query = view_query
        if not self._query.default_namespace:
            qualified_view_query = view_query.copy()
            for tbl_node in qualified_view_query.find_all(exp.Table):
                if tbl_node.db or tbl_node.catalog or not tbl_node.name:
                    continue
                if tbl_node.name.lower() in visible_cte_map(tbl_node):
                    continue
                canonical_id: t.Optional[str] = None
                try:
                    resolved_tbl = self._query.load_table(tbl_node.name)
                    canonical_id = self._query.canonical_table_id(resolved_tbl)
                except NoSuchTableError:
                    resolved_view = self._query.try_load_view(tbl_node.name)
                    if resolved_view is not None:
                        canonical_id = self._query.strip_catalog_prefix(".".join(resolved_view.name()))
                if canonical_id and "." in canonical_id:
                    ns_str, leaf_name = canonical_id.rsplit(".", 1)
                    ns_parts = [p for p in ns_str.split(".") if p]
                    if len(ns_parts) >= 2:
                        tbl_node.set("catalog", exp.Identifier(this=".".join(ns_parts[:-1]), quoted=True))
                        tbl_node.set("db", exp.Identifier(this=ns_parts[-1], quoted=True))
                    elif len(ns_parts) == 1:
                        tbl_node.set("db", exp.Identifier(this=ns_parts[0], quoted=True))
                    if leaf_name.lower() == tbl_node.name.lower() and leaf_name != tbl_node.name:
                        quoted = (
                            (isinstance(tbl_node.this, exp.Identifier) and bool(tbl_node.this.quoted))
                            or not _PLAIN_SQL_IDENT_RE.match(leaf_name)
                        )
                        tbl_node.set("this", exp.Identifier(this=leaf_name, quoted=quoted))

        view_sql = qualified_view_query.sql(dialect=self.dialect)
        if self._query.default_namespace:
            default_ns = self._catalog.identifier_to_tuple(self._query.default_namespace)
        else:
            default_ns = tuple(namespace_tuple) if namespace_tuple else ()

        view_version = ViewVersion(
            schema_id=view_schema.schema_id,
            summary={"engine-name": "pyiceberg-duckdb"},
            representations=[
                ViewRepresentation(
                    root=SQLViewRepresentation(type="sql", sql=view_sql, dialect=Dialects.SPARK)
                ),
            ],
            default_namespace=default_ns,
        )

        old_view = self._query.try_load_view(view_name) if replace else None
        canonical_old_view = (
            self._query.strip_catalog_prefix(".".join(old_view.name()))
            if old_view is not None
            else None
        )
        replaced_atomically = False
        if replace and old_view is not None and canonical_old_view == view_name:
            replace_fn = getattr(self._catalog, "replace_view", None)
            if callable(replace_fn):
                try:
                    replace_fn(
                        identifier=view_name,
                        schema=view_schema,
                        view_version=view_version,
                        properties=view_props,
                    )
                    replaced_atomically = True
                except NotImplementedError:
                    replaced_atomically = False

        if not replaced_atomically:
            drop_target = canonical_old_view or view_name
            if replace and old_view is not None:
                try:
                    self._catalog.drop_view(drop_target)
                except NoSuchViewError:
                    old_view = None

            try:
                self._catalog.create_view(
                    identifier=view_name,
                    schema=view_schema,
                    view_version=view_version,
                    properties=view_props,
                )
            except Exception:
                if old_view is not None:
                    try:
                        self._catalog.create_view(
                            identifier=drop_target,
                            schema=old_view.schema(),
                            view_version=old_view.current_version(),
                            location=old_view.location(),
                            properties=dict(old_view.properties),
                        )
                    except Exception as restore_err:
                        logger.error(f"CRITICAL: Failed to restore replaced view '{drop_target}': {restore_err}")
                raise
        self._query.evict_view_cache(view_name)
        if canonical_old_view and canonical_old_view != view_name:
            self._query.evict_view_cache(canonical_old_view)

    def _drop_namespace_cascade(self, ns_name: str, _root: bool = True) -> None:
        try:
            try:
                child_namespaces = self._catalog.list_namespaces(ns_name)
            except (NotImplementedError, AttributeError, NoSuchNamespaceError):
                child_namespaces = ()
            for child_ns in child_namespaces:
                child_str = (
                    self._catalog.namespace_to_string(child_ns)
                    if hasattr(self._catalog, "namespace_to_string")
                    else ".".join(child_ns)
                )
                if child_str and child_str != ns_name:
                    self._drop_namespace_cascade(child_str, _root=False)

            try:
                views = self._catalog.list_views(ns_name)
            except (NotImplementedError, AttributeError, NoSuchNamespaceError):
                views = ()
            for view_ident in views:
                try:
                    self._catalog.drop_view(view_ident)
                except (NoSuchViewError, NotImplementedError, AttributeError):
                    pass

            try:
                tables = self._catalog.list_tables(ns_name)
            except NoSuchNamespaceError:
                tables = ()
            for tbl_ident in tables:
                try:
                    self._catalog.drop_table(tbl_ident)
                except NoSuchTableError:
                    pass
                tbl_str = ".".join(tbl_ident) if isinstance(tbl_ident, tuple) else str(tbl_ident)
                canon_tbl = self._query.strip_catalog_prefix(tbl_str)
                if self._txn.has_table(canon_tbl):
                    self._txn.drop_table_state(canon_tbl)
                elif self._txn.has_table(canon_tbl.lower()):
                    self._txn.drop_table_state(canon_tbl.lower())

            self._catalog.drop_namespace(ns_name)
        finally:
            if _root:
                self._query.clear_caches()

    def execute_drop(self, drop_exp: exp.Drop) -> None:
        target_table = IcebergSQLParser.extract_table_name(drop_exp, self.dialect, lowercase=self._lowercase_identifiers)
        kind = (drop_exp.kind or "").upper()
        purge = bool(drop_exp.args.get("purge"))
        if purge and kind not in ("", "TABLE"):
            raise NotImplementedError(f"DROP {kind} PURGE unsupported.")
        is_table_drop = purge or kind == "TABLE"
        if_exists = bool(drop_exp.args.get("exists"))
        cascade = bool(drop_exp.args.get("cascade"))

        if purge:
            drop_func = self._catalog.purge_table
        elif kind == "TABLE":
            drop_func = self._catalog.drop_table
        elif kind == "VIEW":
            drop_func = self._catalog.drop_view
        elif kind in ("DATABASE", "SCHEMA", "NAMESPACE"):
            drop_func = self._drop_namespace_cascade if cascade else self._catalog.drop_namespace
        else:
            raise NotImplementedError(f"DROP {kind} unsupported.")

        resolved_target: str
        exists = True
        if is_table_drop:
            target_table = self.qualify_identifier(target_table)
            try:
                tbl = self._query.load_table(target_table)
                resolved_target = self._query.canonical_table_id(tbl)
            except NoSuchTableError:
                resolved_target = target_table
                exists = False
        elif kind == "VIEW":
            target_table = self.qualify_identifier(target_table)
            view = self._query.try_load_view(target_table)
            if view is not None:
                resolved_target = self._query.strip_catalog_prefix(".".join(view.name()))
            else:
                resolved_target = target_table
                exists = False
        else:
            ns_name = self._query.strip_catalog_prefix(target_table, is_namespace=True)
            resolved_target = ns_name
            exists = self._catalog.namespace_exists(ns_name)
            if not exists:
                for cand in iter_case_fallback_ids(ns_name, self._lowercase_identifiers):
                    if cand != ns_name and self._catalog.namespace_exists(cand):
                        resolved_target = cand
                        exists = True
                        break
            target_table = ns_name

        if not exists and if_exists:
            return

        dropped = True
        try:
            if if_exists:
                try:
                    drop_func(resolved_target)
                except (NoSuchTableError, NoSuchViewError, NoSuchNamespaceError):
                    dropped = False
            else:
                drop_func(resolved_target)
        except NotImplementedError as e:
            raise NotImplementedError(f"DROP {kind} unsupported.") from e

        if not dropped:
            return

        if is_table_drop:
            if self._txn.has_table(resolved_target):
                self._txn.drop_table_state(resolved_target)
            elif self._txn.has_table(target_table):
                self._txn.drop_table_state(target_table)
            elif self._txn.has_table(target_table.lower()):
                self._txn.drop_table_state(target_table.lower())
            self._query.evict_table_cache(target_table)
            if resolved_target != target_table:
                self._query.evict_table_cache(resolved_target)
        elif kind == "VIEW":
            self._query.evict_view_cache(target_table)
            if resolved_target != target_table:
                self._query.evict_view_cache(resolved_target)
        elif not cascade:
            self._query.clear_caches()

    def execute_alter(
        self, query: str, tokens: t.Optional[t.List[t.Any]] = None
    ) -> None:
        alter_meta = IcebergSQLParser.parse_alter_table(
            query, dialect=self.dialect, lowercase=self._lowercase_identifiers, tokens=tokens
        )
        alter_meta.target_table = self.qualify_identifier(alter_meta.target_table)
        has_table_updates = bool(
            alter_meta.schema_actions
            or alter_meta.properties_to_set
            or alter_meta.properties_to_remove
        )

        iceberg_tbl = None
        canonical_id = alter_meta.target_table
        if has_table_updates or alter_meta.rename_table_to is not None or self._txn.has_any_tables():
            try:
                iceberg_tbl = self._query.load_table(alter_meta.target_table)
            except NoSuchTableError:
                if alter_meta.if_exists:
                    return
                raise
            canonical_id = self._query.canonical_table_id(iceberg_tbl)
            if self._txn.has_table(canonical_id):
                raise RuntimeError(
                    f"Cannot ALTER TABLE '{alter_meta.target_table}' while uncommitted writes exist "
                    f"in the current transaction. Commit or roll back first."
                )

        if alter_meta.rename_table_to is not None:
            if "." not in alter_meta.rename_table_to:
                ns = (
                    canonical_id.rsplit(".", 1)[0]
                    if "." in canonical_id
                    else (
                        alter_meta.target_table.rsplit(".", 1)[0]
                        if "." in alter_meta.target_table
                        else self._query.default_namespace
                    )
                )
                if ns:
                    alter_meta.rename_table_to = f"{ns}.{alter_meta.rename_table_to}"
            else:
                alter_meta.rename_table_to = self._query.strip_catalog_prefix(alter_meta.rename_table_to)

        if has_table_updates and iceberg_tbl is not None:
            effective_actions = _filter_conditional_alter_actions(alter_meta.schema_actions, iceberg_tbl.schema())
            if alter_meta.property_actions:
                current_prop_keys = set(iceberg_tbl.properties.keys())
                orig_props = iceberg_tbl.properties
                final_props_to_set: t.Dict[str, str] = {}
                final_remove_set: t.Set[str] = set()
                strict_missing_keys: t.List[str] = []
                for act_kind, payload in alter_meta.property_actions:
                    if act_kind == "set":
                        for k, v in payload.items():
                            final_props_to_set[k] = v
                            final_remove_set.discard(k)
                            current_prop_keys.add(k)
                    elif act_kind == "unset":
                        unset_keys, unset_if_exists = payload
                        for k in unset_keys:
                            if k not in current_prop_keys:
                                if not unset_if_exists and k not in strict_missing_keys:
                                    strict_missing_keys.append(k)
                                continue
                            current_prop_keys.discard(k)
                            final_props_to_set.pop(k, None)
                            if k in orig_props:
                                final_remove_set.add(k)
                if strict_missing_keys:
                    raise KeyError(strict_missing_keys[0])
                effective_props_to_remove = sorted(final_remove_set)
            else:
                final_props_to_set = {}
                effective_props_to_remove = []

            if effective_actions or final_props_to_set or effective_props_to_remove:
                with iceberg_tbl.transaction() as txn:
                    if effective_actions:
                        for batch in _split_alter_action_batches(effective_actions):
                            batch_schema = txn.table_metadata.schema()
                            added_paths: t.Dict[t.Tuple[str, ...], t.Union[str, t.Tuple[str, ...]]] = {}
                            with txn.update_schema(allow_incompatible_changes=True, case_sensitive=False) as st:
                                for action in batch:
                                    if isinstance(action, AddColumnAction):
                                        added_paths[_norm_col_path(action.path)] = action.path
                                        st.add_column(
                                            path=action.path,
                                            field_type=action.field_type,
                                            doc=action.doc,
                                            required=action.required,
                                            default_value=action.default_value,
                                        )
                                    elif isinstance(action, RenameColumnAction):
                                        st.rename_column(action.from_path, action.to_name)
                                    elif isinstance(action, UpdateColumnAction):
                                        effective_field_type = action.field_type
                                        if effective_field_type is not None and not effective_field_type.is_primitive:
                                            existing_field = _find_schema_field_by_path(batch_schema, action.path)
                                            if existing_field is not None and _iceberg_types_match(
                                                existing_field.field_type, effective_field_type
                                            ):
                                                effective_field_type = None
                                        if (
                                            effective_field_type is None
                                            and action.required is None
                                            and action.doc is None
                                        ):
                                            continue
                                        st.update_column(
                                            path=action.path,
                                            field_type=effective_field_type,
                                            required=action.required,
                                            doc=action.doc,
                                        )
                                    elif isinstance(action, DeleteColumnAction):
                                        st.delete_column(action.path)
                                    elif isinstance(action, MoveColumnAction):
                                        move_path = added_paths.get(_norm_col_path(action.path), action.path)
                                        if action.first:
                                            st.move_first(move_path)
                                        elif action.after_path is not None:
                                            after_path = added_paths.get(
                                                _norm_col_path(action.after_path), action.after_path
                                            )
                                            st.move_after(move_path, after_path)

                    if final_props_to_set:
                        txn.set_properties(final_props_to_set)
                    if effective_props_to_remove:
                        txn.remove_properties(*effective_props_to_remove)

                self._query.evict_table_cache(canonical_id)
                if alter_meta.target_table != canonical_id:
                    self._query.evict_table_cache(alter_meta.target_table)

        if alter_meta.rename_table_to is not None:
            try:
                self._catalog.rename_table(canonical_id, alter_meta.rename_table_to)
            except NoSuchTableError:
                if alter_meta.if_exists:
                    return
                raise
            self._query.evict_table_cache(canonical_id)
            if alter_meta.target_table != canonical_id:
                self._query.evict_table_cache(alter_meta.target_table)
            self._query.evict_table_cache(alter_meta.rename_table_to)

    def execute_describe(self, describe_exp: exp.Describe) -> DuckDBPyConnection:
        kind = (describe_exp.args.get("kind") or "").upper()
        if kind and kind not in ("TABLE", "VIEW"):
            raise NotImplementedError(f"DESCRIBE {kind} unsupported.")

        target_name = IcebergSQLParser.extract_table_name(describe_exp, dialect=self.dialect, lowercase=self._lowercase_identifiers)
        if kind == "VIEW":
            view = self._query.try_load_view(target_name)
            if view is None:
                raise NoSuchViewError(f"View does not exist: {target_name}")
            schema = view.schema()
        else:
            try:
                schema = self._query.load_table(target_name).schema()
            except NoSuchTableError:
                view = self._query.try_load_view(target_name)
                if view is None:
                    raise
                schema = view.schema()

        records = [
            (
                field.name,
                str(field.field_type),
                "NO" if field.required else "YES",
                str(field.write_default) if field.write_default is not None else None,
                field.doc or "",
                str(field.initial_default) if field.initial_default is not None else None,
            )
            for field in schema.fields
        ]
        pa_table = pa.Table.from_arrays(
            [
                pa.array([r[0] for r in records], type=pa.string()),
                pa.array([r[1] for r in records], type=pa.string()),
                pa.array([r[2] for r in records], type=pa.string()),
                pa.array([r[3] for r in records], type=pa.string()),
                pa.array([r[4] for r in records], type=pa.string()),
                pa.array([r[5] for r in records], type=pa.string()),
            ],
            names=["field", "type", "nullable", "write_default", "comment", "initial_default"],
        )

        temp_view = "__iceberg_describe_table"
        self._query.register_temp_table(temp_view, pa_table)
        return self._query.conn.execute(exp.select("*").from_(exp.table_(temp_view)).sql(Dialects.DUCKDB))

    def execute_show(self, query: str) -> DuckDBPyConnection:
        show_header, where_cond = IcebergSQLParser.split_show_where(query)
        # Fallback to MySQL dialect for consistent SHOW command parsing
        parsed_exp = parse_one(IcebergSQLParser.normalize_show_query(show_header), dialect=Dialects.MYSQL)
        if isinstance(parsed_exp, exp.Show):
            if str(parsed_exp.this).upper() in ("DATABASES", "SCHEMAS"):
                namespaces = sorted(self._catalog.namespace_to_string(ns) for ns in self._catalog.list_namespaces() if ns)
                arrow_df = pa.Table.from_arrays([
                    pa.array(namespaces, type=pa.string())
                ], names=["database"])

                temp_view = "__iceberg_show_databases"
                self._query.register_temp_table(temp_view, arrow_df)

                select_exp = exp.select("*").from_(exp.table_(temp_view))
                like_lit = parsed_exp.args.get("like")
                if like_lit:
                    select_exp = select_exp.where(exp.column("database").ilike(like_lit))
                if where_cond is not None:
                    select_exp = select_exp.where(where_cond)
                else:
                    where_exp = parsed_exp.args.get("where")
                    if where_exp:
                        select_exp = select_exp.where(where_exp.this)

                return self._query.conn.execute(select_exp.sql(Dialects.DUCKDB))
            elif str(parsed_exp.this).upper() == "TABLES":
                namespaces = set()
                db_lit: t.Optional[exp.Expression] = parsed_exp.args.get("db")
                if db_lit:
                    db_lit.set("quoted", False)
                    db_name = db_lit.name or db_lit.sql()
                    db_name = self._query.strip_catalog_prefix(
                        db_name.lower() if self._lowercase_identifiers else db_name,
                        is_namespace=True,
                    )
                    resolved_ns = db_name
                    if not self._catalog.namespace_exists(resolved_ns):
                        for cand in iter_case_fallback_ids(db_name, self._lowercase_identifiers):
                            if cand != resolved_ns and self._catalog.namespace_exists(cand):
                                resolved_ns = cand
                                break
                    namespaces.add(resolved_ns)
                elif self._query.default_namespace:
                    namespaces.add(self._query.default_namespace)
                else:
                    namespaces.update(self._query.get_namespaces())

                table_names = []
                table_schemas = []
                table_types = []
                for ns in sorted(namespaces):
                    for table in sorted(self._catalog.list_tables(ns)):
                        table_names.append(table[-1])
                        table_schemas.append(".".join(table[:-1]))
                        table_types.append("TABLE")
                    try:
                        for view in sorted(self._catalog.list_views(ns)):
                            table_names.append(view[-1])
                            table_schemas.append(".".join(view[:-1]))
                            table_types.append("VIEW")
                    except (NotImplementedError, AttributeError):
                        pass
                arrow_df = pa.Table.from_arrays([
                    pa.array(table_names, type=pa.string()),
                    pa.array(table_schemas, type=pa.string()),
                    pa.array(table_types, type=pa.string()),
                ], names=["table_name", "table_schema", "table_type"])

                temp_view = "__iceberg_show_tables"
                self._query.register_temp_table(temp_view, arrow_df)

                select_exp = exp.select("*").from_(exp.table_(temp_view))
                like_lit = parsed_exp.args.get("like")
                if like_lit:
                    select_exp = select_exp.where(exp.column("table_name").ilike(like_lit))
                if where_cond is not None:
                    select_exp = select_exp.where(where_cond)
                else:
                    where_exp = parsed_exp.args.get("where")
                    if where_exp:
                        select_exp = select_exp.where(where_exp.this)

                return self._query.conn.execute(select_exp.sql(Dialects.DUCKDB))

        raise ValueError(f"Unsupported SHOW command: {query}")
