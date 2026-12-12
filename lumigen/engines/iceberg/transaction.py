from __future__ import annotations
from bisect import bisect_left
import itertools
import logging
import math
import typing as t
import uuid
from dataclasses import dataclass, field
from enum import Enum, auto
import pyarrow as pa
from pyiceberg.expressions import AlwaysFalse, BooleanExpression
from pyiceberg.conversions import from_bytes
from pyiceberg.exceptions import CommitStateUnknownException
from pyiceberg.io.pyarrow import _check_pyarrow_schema_compatible, _dataframe_to_data_files
from pyiceberg.manifest import DataFileContent, ManifestContent
from pyiceberg.table import ALWAYS_TRUE
from pyiceberg.transforms import IdentityTransform
from pyiceberg.types import DoubleType, FloatType, UUIDType

if t.TYPE_CHECKING:
    from pyiceberg.table import Table as PyIcebergTable
    from engines.iceberg.arrow import SpillableArrowBuffer

logger = logging.getLogger(__name__)
_NAN_PARTITION_SENTINEL = object()


def _norm_partition_val(v: t.Any) -> t.Any:
    if isinstance(v, float) and math.isnan(v):
        return _NAN_PARTITION_SENTINEL
    if isinstance(v, uuid.UUID):
        return v.bytes
    return v


def _partition_record_key(record: t.Any, num_fields: int) -> t.Tuple[t.Any, ...]:
    """Converts an Iceberg partition Record to a hashable tuple normalizing float NaN and UUIDs."""
    return tuple(_norm_partition_val(record[i]) for i in range(num_fields))


def _unwrap_uuid_partition_cols(
    df: pa.Table,
    iceberg_tbl: PyIcebergTable,
    *,
    schema: t.Any = None,
    spec: t.Any = None,
) -> pa.Table:
    """Unwraps Arrow UUID extension columns referenced by partition fields to binary(16) storage."""
    eff_spec = spec if spec is not None else iceberg_tbl.spec()
    if eff_spec.is_unpartitioned():
        return df
    eff_schema = schema if schema is not None else iceberg_tbl.schema()
    uuid_part_cols: t.Set[str] = set()
    for pf in eff_spec.fields:
        col_name = eff_schema.find_column_name(pf.source_id)
        if not col_name or "." in col_name:
            continue
        fld = eff_schema.find_field(pf.source_id)
        if isinstance(fld.field_type, UUIDType):
            uuid_part_cols.add(col_name.lower())
    if not uuid_part_cols:
        return df
    out = df
    for idx, field in enumerate(out.schema):
        if field.name.lower() in uuid_part_cols and (
            isinstance(field.type, pa.ExtensionType) or hasattr(field.type, "storage_type")
        ):
            col = out.column(idx)
            storage_type = field.type.storage_type
            unwrapped_col = pa.chunked_array([c.storage for c in col.chunks], type=storage_type)
            out = out.set_column(idx, field.with_type(storage_type), unwrapped_col)
    return out


class DMLOperation(Enum):
    APPEND = auto()
    OVERWRITE = auto()
    DYNAMIC_OVERWRITE = auto()
    TRUNCATE = auto()


@dataclass
class StagedOperation:
    action: DMLOperation
    table: str
    data: t.Optional[pa.Table] = None
    overwrite_filter: BooleanExpression = ALWAYS_TRUE
    data_buffer: t.Optional[SpillableArrowBuffer] = None


def _can_use_native_dynamic_overwrite(schema: t.Any, spec: t.Any) -> bool:
    """PyIceberg native dynamic overwrite only handles non-float, non-UUID top-level identity fields."""
    top_level_by_id = {f.field_id: f for f in schema.fields}
    for pf in spec.fields:
        if not isinstance(pf.transform, IdentityTransform):
            return False
        src_field = top_level_by_id.get(pf.source_id)
        if (
            src_field is None
            or "." in src_field.name
            or isinstance(src_field.field_type, (FloatType, DoubleType, UUIDType))
        ):
            return False
    return True


def _close_op_buffer(op: StagedOperation) -> None:
    if op.data_buffer is not None:
        op.data_buffer.close()
        op.data_buffer = None


def _normalize_staged_op(op: StagedOperation) -> t.Optional[StagedOperation]:
    row_count = (op.data.num_rows if op.data is not None else 0) + (
        op.data_buffer.total_rows if op.data_buffer is not None else 0
    )
    if op.action == DMLOperation.TRUNCATE:
        _close_op_buffer(op)
        return None if isinstance(op.overwrite_filter, AlwaysFalse) else op
    if op.action == DMLOperation.OVERWRITE and isinstance(op.overwrite_filter, AlwaysFalse):
        if row_count == 0:
            _close_op_buffer(op)
            return None
        return StagedOperation(
            action=DMLOperation.APPEND,
            table=op.table,
            data=op.data,
            data_buffer=op.data_buffer,
        )
    if op.action in (DMLOperation.APPEND, DMLOperation.DYNAMIC_OVERWRITE) and row_count == 0:
        _close_op_buffer(op)
        return None
    if op.action == DMLOperation.OVERWRITE and row_count == 0:
        _close_op_buffer(op)
        return StagedOperation(
            action=DMLOperation.TRUNCATE,
            table=op.table,
            data=None,
            overwrite_filter=op.overwrite_filter,
        )
    return op


@dataclass
class TableTxnState:
    table_name: str
    initial_snapshot_id: t.Optional[int]
    ops_queue: t.List[StagedOperation] = field(default_factory=list)
    wap_branch_created: bool = False
    flushed_to_main: bool = False
    last_flushed_main_snapshot_id: t.Optional[int] = None
    pending_props_to_set: t.Dict[str, str] = field(default_factory=dict)
    pending_props_to_remove: t.Set[str] = field(default_factory=set)
    deferred_close_buffers: t.List[SpillableArrowBuffer] = field(default_factory=list)
    _queued_bytes: int = 0

    def enqueue(
        self,
        op: StagedOperation,
        *,
        defer_close: bool = False,
    ) -> t.List[SpillableArrowBuffer]:
        normalized = _normalize_staged_op(op)
        if normalized is None:
            return []
        displaced: t.List[SpillableArrowBuffer] = []
        if normalized.action in (DMLOperation.OVERWRITE, DMLOperation.TRUNCATE) and normalized.overwrite_filter == ALWAYS_TRUE:
            if defer_close:
                displaced = [
                    old_op.data_buffer
                    for old_op in self.ops_queue
                    if old_op.data_buffer is not None and old_op.data_buffer is not normalized.data_buffer
                ]
                self.ops_queue.clear()
                self._queued_bytes = 0
            else:
                self.clear_queue(exclude_buffer=normalized.data_buffer)
        self.ops_queue.append(normalized)
        if normalized.data is not None:
            self._queued_bytes += normalized.data.nbytes
        if normalized.data_buffer is not None:
            self._queued_bytes += normalized.data_buffer.total_bytes
        return displaced

    def clear_queue(self, exclude_buffer: t.Optional[SpillableArrowBuffer] = None) -> None:
        closed_ids: t.Set[int] = set()
        for op in self.ops_queue:
            if op.data_buffer is not None and op.data_buffer is not exclude_buffer:
                bid = id(op.data_buffer)
                if bid not in closed_ids:
                    op.data_buffer.close()
                    closed_ids.add(bid)
                op.data_buffer = None
        remaining_deferred: t.List[SpillableArrowBuffer] = []
        for buf in self.deferred_close_buffers:
            if buf is exclude_buffer:
                remaining_deferred.append(buf)
            else:
                bid = id(buf)
                if bid not in closed_ids:
                    buf.close()
                    closed_ids.add(bid)
        self.deferred_close_buffers = remaining_deferred
        self.ops_queue.clear()
        self._queued_bytes = 0

    @property
    def queued_memory_bytes(self) -> int:
        return self._queued_bytes


def validate_flush_threshold_bytes(flush_threshold_bytes: int) -> int:
    if isinstance(flush_threshold_bytes, bool) or not isinstance(flush_threshold_bytes, int) or flush_threshold_bytes < 0:
        raise ValueError("flush_threshold_bytes must be a non-negative integer.")
    return flush_threshold_bytes


class WAPTransactionManager:
    """Manages Write-Audit-Publish (WAP) staging, coalescing, 2-phase commits, and rollbacks."""

    def __init__(
        self,
        load_table: t.Callable[[str, bool], PyIcebergTable],
        flush_threshold_bytes: int,
        on_cleanup: t.Optional[t.Callable[[], None]] = None,
    ):
        self._load_table = load_table
        self.flush_threshold_bytes = validate_flush_threshold_bytes(flush_threshold_bytes)
        self._on_cleanup = on_cleanup

        self._is_active: bool = False
        self._txn_id: t.Optional[str] = None
        self._states: t.Dict[str, TableTxnState] = {}

    @property
    def is_active(self) -> bool:
        return self._is_active

    @property
    def txn_id(self) -> t.Optional[str]:
        return self._txn_id

    def has_any_tables(self) -> bool:
        return bool(self._states)

    def has_table(self, canonical_id: str) -> bool:
        return canonical_id in self._states

    def get_state(self, canonical_id: str) -> t.Optional[TableTxnState]:
        return self._states.get(canonical_id)

    def ensure_table(self, canonical_id: str, iceberg_tbl: PyIcebergTable) -> TableTxnState:
        if canonical_id not in self._states:
            curr = iceberg_tbl.current_snapshot()
            self._states[canonical_id] = TableTxnState(
                table_name=canonical_id,
                initial_snapshot_id=curr.snapshot_id if curr else None,
            )
        return self._states[canonical_id]

    def drop_table_state(self, canonical_id: str) -> None:
        state = self._states.pop(canonical_id, None)
        if state is not None:
            state.clear_queue()

    def stage_property_updates(
        self,
        canonical_id: str,
        props_to_set: t.Optional[t.Dict[str, str]] = None,
        props_to_remove: t.Optional[t.Iterable[str]] = None,
    ) -> None:
        state = self._states[canonical_id]
        for k in (props_to_remove or ()):
            state.pending_props_to_set.pop(k, None)
            state.pending_props_to_remove.add(k)
        for k, v in (props_to_set or {}).items():
            state.pending_props_to_remove.discard(k)
            state.pending_props_to_set[k] = v

    def snapshot_table_state(
        self, canonical_id: str
    ) -> t.Optional[t.Tuple[t.List[StagedOperation], int, bool, bool, t.Optional[int], t.Optional[int], t.Optional[int], t.Dict[str, str], t.Set[str]]]:
        state = self._states.get(canonical_id)
        if state is None:
            return None
        prev_wap_snap_id: t.Optional[int] = None
        if state.wap_branch_created and self._txn_id:
            try:
                tbl = self._load_table(canonical_id, False)
                wap_snap = tbl.metadata.snapshot_by_name(self._txn_id)
                prev_wap_snap_id = wap_snap.snapshot_id if wap_snap is not None else None
            except Exception:
                prev_wap_snap_id = None
        prev_main_snap_id: t.Optional[int] = None
        if state.flushed_to_main:
            try:
                tbl = self._load_table(canonical_id, False)
                curr = tbl.current_snapshot()
                prev_main_snap_id = curr.snapshot_id if curr is not None else None
            except Exception:
                prev_main_snap_id = None
        return (
            list(state.ops_queue),
            state._queued_bytes,
            state.wap_branch_created,
            state.flushed_to_main,
            prev_wap_snap_id,
            prev_main_snap_id,
            state.last_flushed_main_snapshot_id,
            dict(state.pending_props_to_set),
            set(state.pending_props_to_remove),
        )

    def _remove_wap_branch(self, canonical_id: str, state: TableTxnState) -> None:
        if state.wap_branch_created and self._txn_id:
            try:
                tbl = self._load_table(canonical_id, True)
                if tbl.metadata.snapshot_by_name(self._txn_id) is not None:
                    with tbl.manage_snapshots() as ms:
                        ms.remove_branch(self._txn_id)
            except Exception as e:
                logger.error(
                    f"Failed to remove WAP branch {self._txn_id} during statement rollback for {canonical_id}: {e}"
                )
            state.wap_branch_created = False

    def _revert_empty_table_main_writes(
        self, canonical_id: str, state: TableTxnState
    ) -> t.Tuple[bool, t.Optional[int]]:
        try:
            tbl = self._load_table(canonical_id, True)
            curr = tbl.current_snapshot()
            curr_id = curr.snapshot_id if curr is not None else None
            if state.last_flushed_main_snapshot_id is not None and curr_id != state.last_flushed_main_snapshot_id:
                logger.error(
                    f"Refusing to revert flushed writes on empty table {canonical_id} during statement rollback: "
                    f"main moved concurrently from {state.last_flushed_main_snapshot_id} to {curr_id}."
                )
                return True, curr_id
            if curr_id is not None:
                tbl.delete(delete_filter=ALWAYS_TRUE)
                post = tbl.current_snapshot()
                return True, (post.snapshot_id if post is not None else None)
        except Exception as e:
            logger.error(
                f"Failed to revert flushed writes on empty table {canonical_id} during statement rollback: {e}"
            )
            return True, state.last_flushed_main_snapshot_id
        return False, None

    def restore_table_state(
        self,
        canonical_id: str,
        savepoint: t.Optional[t.Tuple[t.List[StagedOperation], int, bool, bool, t.Optional[int], t.Optional[int], t.Optional[int], t.Dict[str, str], t.Set[str]]],
    ) -> None:
        if savepoint is None:
            state = self._states.get(canonical_id)
            if state is not None:
                state.clear_queue()
                self._remove_wap_branch(canonical_id, state)
                if state.flushed_to_main and state.initial_snapshot_id is None:
                    self._revert_empty_table_main_writes(canonical_id, state)
                self.drop_table_state(canonical_id)
            return
        state = self._states.get(canonical_id)
        if state is None:
            return
        (
            prev_queue,
            prev_bytes,
            prev_wap_created,
            prev_flushed_to_main,
            prev_wap_snap_id,
            prev_main_snap_id,
            prev_last_flushed_main_id,
            prev_props_to_set,
            prev_props_to_remove,
        ) = savepoint
        keep_buf_ids = {id(op.data_buffer) for op in prev_queue if op.data_buffer is not None}
        for op in state.ops_queue:
            if op.data_buffer is not None and id(op.data_buffer) not in keep_buf_ids:
                op.data_buffer.close()
                op.data_buffer = None
        if state.deferred_close_buffers:
            state.deferred_close_buffers = [
                buf for buf in state.deferred_close_buffers if id(buf) not in keep_buf_ids
            ]
        state.ops_queue = prev_queue
        state._queued_bytes = prev_bytes
        state.pending_props_to_set = prev_props_to_set
        state.pending_props_to_remove = prev_props_to_remove
        if state.wap_branch_created and not prev_wap_created and self._txn_id:
            self._remove_wap_branch(canonical_id, state)
        elif state.wap_branch_created and prev_wap_created and prev_wap_snap_id is not None and self._txn_id:
            try:
                tbl = self._load_table(canonical_id, True)
                curr_wap = tbl.metadata.snapshot_by_name(self._txn_id)
                if curr_wap is not None and curr_wap.snapshot_id != prev_wap_snap_id:
                    with tbl.manage_snapshots() as ms:
                        ms.remove_branch(self._txn_id)
                        ms.create_branch(snapshot_id=prev_wap_snap_id, branch_name=self._txn_id)
            except Exception as e:
                logger.error(
                    f"Failed to restore WAP branch {self._txn_id} during statement rollback for {canonical_id}: {e}"
                )
        restored_flushed_to_main = prev_flushed_to_main
        restored_last_main_id = prev_last_flushed_main_id
        if state.flushed_to_main and state.initial_snapshot_id is None:
            if not prev_flushed_to_main:
                restored_flushed_to_main, restored_last_main_id = self._revert_empty_table_main_writes(
                    canonical_id, state
                )
            elif prev_main_snap_id is not None:
                try:
                    tbl = self._load_table(canonical_id, True)
                    curr = tbl.current_snapshot()
                    curr_id = curr.snapshot_id if curr is not None else None
                    if curr_id is not None and curr_id != prev_main_snap_id:
                        if state.last_flushed_main_snapshot_id is not None and curr_id != state.last_flushed_main_snapshot_id:
                            logger.error(
                                f"Refusing to revert main snapshot to {prev_main_snap_id} during statement rollback for {canonical_id}: "
                                f"main moved concurrently from {state.last_flushed_main_snapshot_id} to {curr_id}."
                            )
                            restored_last_main_id = curr_id
                        else:
                            with tbl.manage_snapshots() as ms:
                                ms.set_current_snapshot(snapshot_id=prev_main_snap_id)
                            restored_last_main_id = prev_main_snap_id
                except Exception as e:
                    logger.error(
                        f"Failed to revert main snapshot to {prev_main_snap_id} during statement rollback for {canonical_id}: {e}"
                    )
        state.flushed_to_main = restored_flushed_to_main
        state.last_flushed_main_snapshot_id = restored_last_main_id

    def begin(self) -> None:
        if self._is_active:
            logger.debug("begin() called on an already active transaction. Ignoring.")
            return

        self._txn_id = f"wap_txn_{uuid.uuid4().hex}"
        self._states.clear()
        self._is_active = True
        logger.debug(f"Iceberg WAP transaction started: {self._txn_id}")

    def stage(self, canonical_id: str, op: StagedOperation) -> None:
        """Stages a DML operation and automatically spills to the WAP branch if memory exceeds threshold."""
        state = self._states[canonical_id]
        prev_queue = list(state.ops_queue)
        prev_bytes = state._queued_bytes
        prev_deferred_len = len(state.deferred_close_buffers)
        displaced_buffers = state.enqueue(op, defer_close=True)
        if displaced_buffers:
            seen_ids = {id(b) for b in state.deferred_close_buffers}
            for buf in displaced_buffers:
                if id(buf) not in seen_ids:
                    state.deferred_close_buffers.append(buf)
                    seen_ids.add(id(buf))
        # Trigger WAP Flush if Memory Exceeds Threshold
        if state.queued_memory_bytes >= self.flush_threshold_bytes:
            try:
                self.flush_table(canonical_id)
            except Exception:
                state.ops_queue = prev_queue
                state._queued_bytes = prev_bytes
                del state.deferred_close_buffers[prev_deferred_len:]
                raise

    @staticmethod
    def coalesce_ops(ops_queue: t.List[StagedOperation]) -> t.List[StagedOperation]:
        """Coalesces consecutive writes in O(N) and prunes ops shadowed by full wipes."""
        # Each entry: [action, table, list_of_pa_tables, overwrite_filter, data_buffer]
        grouped: t.List[t.List[t.Any]] = []
        for raw_op in ops_queue:
            op = _normalize_staged_op(raw_op)
            if op is None:
                continue
            action = op.action
            data = None if action == DMLOperation.TRUNCATE else op.data

            if action in (DMLOperation.OVERWRITE, DMLOperation.TRUNCATE) and op.overwrite_filter == ALWAYS_TRUE:
                grouped.clear()
                grouped.append([action, op.table, [data] if data is not None else [], ALWAYS_TRUE, op.data_buffer])
                continue

            if grouped and action == DMLOperation.APPEND and op.data_buffer is None and grouped[-1][4] is None:
                prev = grouped[-1]
                if prev[0] in (DMLOperation.APPEND, DMLOperation.OVERWRITE):
                    if data is not None:
                        prev[2].append(data)
                    continue
                if prev[0] == DMLOperation.TRUNCATE and data is not None:
                    prev[0] = DMLOperation.OVERWRITE
                    prev[2].append(data)
                    continue

            grouped.append([action, op.table, [data] if data is not None else [], op.overwrite_filter, op.data_buffer])

        result: t.List[StagedOperation] = []
        for action, table, tables, filt, data_buf in grouped:
            merged_data = (tables[0] if len(tables) == 1 else pa.concat_tables(tables)) if tables else None
            if action == DMLOperation.OVERWRITE and merged_data is None and data_buf is None:
                action = DMLOperation.TRUNCATE
            result.append(StagedOperation(
                action=action,
                table=table,
                data=merged_data,
                overwrite_filter=filt,
                data_buffer=data_buf,
            ))
        return result

    @staticmethod
    def _manifest_may_match_partitions(
        manifest: t.Any,
        part_type: t.Any,
        touched_tuples: t.List[t.Tuple[t.Any, ...]],
        latest_spec_id: int,
        _single_col_index: t.Optional[t.Tuple[bool, bool, t.List[t.Any]]] = None,
    ) -> bool:
        if getattr(manifest, "partition_spec_id", latest_spec_id) != latest_spec_id:
            return False
        summaries = getattr(manifest, "partitions", None)
        if not summaries or len(summaries) != len(part_type.fields):
            return True
        decoded: t.List[t.Tuple[bool, t.Optional[bool], t.Any, t.Any]] = []
        for pf, psum in zip(part_type.fields, summaries):
            try:
                raw_lo = from_bytes(pf.field_type, psum.lower_bound) if psum.lower_bound is not None else None
                raw_hi = from_bytes(pf.field_type, psum.upper_bound) if psum.upper_bound is not None else None
                lo = raw_lo.bytes if isinstance(raw_lo, uuid.UUID) else raw_lo
                hi = raw_hi.bytes if isinstance(raw_hi, uuid.UUID) else raw_hi
            except Exception:
                return True
            decoded.append((bool(psum.contains_null), getattr(psum, "contains_nan", None), lo, hi))
        if len(decoded) == 1:
            has_null, has_nan, lo, hi = decoded[0]
            if _single_col_index is not None:
                has_none, has_nan_val, sorted_vals = _single_col_index
            else:
                has_none = any(pt[0] is None for pt in touched_tuples)
                has_nan_val = any(isinstance(pt[0], float) and math.isnan(pt[0]) for pt in touched_tuples)
                regular_vals = [
                    pt[0]
                    for pt in touched_tuples
                    if pt[0] is not None and not (isinstance(pt[0], float) and math.isnan(pt[0]))
                ]
                try:
                    sorted_vals = sorted(regular_vals)
                except TypeError:
                    sorted_vals = regular_vals
            if has_none and has_null:
                return True
            if has_nan_val and has_nan is not False:
                return True
            if not sorted_vals:
                return False
            if lo is None and hi is None:
                return not (has_null or has_nan)
            try:
                if lo is None:
                    return bool(sorted_vals[0] <= hi)
                idx = bisect_left(sorted_vals, lo)
                return idx < len(sorted_vals) and (hi is None or bool(sorted_vals[idx] <= hi))
            except TypeError:
                pass
        for pt in touched_tuples:
            matched_all = True
            for val, (has_null, has_nan, lo, hi) in zip(pt, decoded):
                if val is None:
                    if not has_null:
                        matched_all = False
                        break
                elif isinstance(val, float) and math.isnan(val):
                    if has_nan is False:
                        matched_all = False
                        break
                else:
                    if lo is None and hi is None:
                        if has_null or has_nan:
                            matched_all = False
                            break
                    elif (lo is not None and val < lo) or (hi is not None and val > hi):
                        matched_all = False
                        break
            if matched_all:
                return True
        return False

    @staticmethod
    def _apply_dynamic_partition_overwrite(
        tx: t.Any,
        iceberg_tbl: PyIcebergTable,
        df: t.Optional[pa.Table],
        branch: t.Optional[str],
        data_buffer: t.Optional[SpillableArrowBuffer] = None,
    ) -> None:
        spec = tx.table_metadata.spec()
        if spec.is_unpartitioned():
            raise ValueError("Cannot apply dynamic overwrite on an unpartitioned table.")

        if data_buffer is not None and not data_buffer.spilled:
            df = data_buffer.to_table()
            data_buffer = None

        if data_buffer is None:
            if df is None:
                return
            df = _unwrap_uuid_partition_cols(df, iceberg_tbl, schema=tx.table_metadata.schema(), spec=spec)
            if _can_use_native_dynamic_overwrite(tx.table_metadata.schema(), spec):
                branch_kwarg = {"branch": branch} if branch is not None else {}
                tx.dynamic_partition_overwrite(df, **branch_kwarg)
                return

        input_schema = (
            df.schema
            if df is not None
            else (
                _unwrap_uuid_partition_cols(
                    pa.Table.from_batches([], schema=data_buffer.schema),
                    iceberg_tbl,
                    schema=tx.table_metadata.schema(),
                    spec=spec,
                ).schema
                if data_buffer.schema is not None
                else None
            )
        )
        total_rows = df.num_rows if df is not None else data_buffer.total_rows
        if input_schema is None or total_rows == 0:
            return
        _check_pyarrow_schema_compatible(
            tx.table_metadata.schema(),
            provided_schema=input_schema,
            format_version=tx.table_metadata.format_version,
        )

        write_uuid = uuid.uuid4()
        file_counter = itertools.count(0)
        chunks_iter = (
            (
                _unwrap_uuid_partition_cols(chunk, iceberg_tbl, schema=tx.table_metadata.schema(), spec=spec)
                for chunk in data_buffer.iter_tables(max_chunk_bytes=data_buffer._threshold)
            )
            if data_buffer is not None
            else (df,)
        )
        new_files = [
            data_file
            for chunk in chunks_iter
            for data_file in _dataframe_to_data_files(
                table_metadata=tx.table_metadata,
                write_uuid=write_uuid,
                df=chunk,
                io=iceberg_tbl.io,
                counter=file_counter,
            )
        ]
        part_type = spec.partition_type(tx.table_metadata.schema())
        num_part_fields = len(part_type.fields)
        touched_partition_keys: t.Set[t.Tuple[t.Any, ...]] = set()
        touched_tuples: t.List[t.Tuple[t.Any, ...]] = []
        for df_file in new_files:
            pkey = _partition_record_key(df_file.partition, num_part_fields)
            if pkey not in touched_partition_keys:
                touched_partition_keys.add(pkey)
                touched_tuples.append(
                    tuple(
                        v.bytes if isinstance(v, uuid.UUID) else v
                        for v in (df_file.partition[i] for i in range(num_part_fields))
                    )
                )
        latest_spec_id = tx.table_metadata.default_spec_id
        target_branch = branch or "main"
        snap = tx.table_metadata.snapshot_by_name(target_branch)

        single_col_index: t.Optional[t.Tuple[bool, bool, t.List[t.Any]]] = None
        if num_part_fields == 1 and touched_tuples:
            sc_has_none = any(pt[0] is None for pt in touched_tuples)
            sc_has_nan = any(isinstance(pt[0], float) and math.isnan(pt[0]) for pt in touched_tuples)
            sc_regular = [
                pt[0]
                for pt in touched_tuples
                if pt[0] is not None and not (isinstance(pt[0], float) and math.isnan(pt[0]))
            ]
            try:
                sc_sorted = sorted(sc_regular)
            except TypeError:
                sc_sorted = sc_regular
            single_col_index = (sc_has_none, sc_has_nan, sc_sorted)

        existing_to_delete = []
        if snap is not None:
            for manifest in snap.manifests(iceberg_tbl.io):
                if manifest.content != ManifestContent.DATA:
                    continue
                if not WAPTransactionManager._manifest_may_match_partitions(
                    manifest, part_type, touched_tuples, latest_spec_id, _single_col_index=single_col_index
                ):
                    continue
                for entry in manifest.fetch_manifest_entry(iceberg_tbl.io, discard_deleted=True):
                    if (
                        entry.data_file.content == DataFileContent.DATA
                        and entry.data_file.spec_id == latest_spec_id
                        and _partition_record_key(entry.data_file.partition, num_part_fields) in touched_partition_keys
                    ):
                        existing_to_delete.append(entry.data_file)

        with tx.update_snapshot(branch=target_branch).overwrite(commit_uuid=write_uuid) as ow:
            for old_file in existing_to_delete:
                ow.delete_data_file(old_file)
            for new_file in new_files:
                ow.append_data_file(new_file)

    @staticmethod
    def apply_pending_props_in_tx(
        tx: t.Any,
        iceberg_tbl: PyIcebergTable,
        props_to_set: t.Optional[t.Dict[str, str]],
        props_to_remove: t.Optional[t.Set[str]],
    ) -> None:
        if props_to_set:
            tx.set_properties(props_to_set)
        if props_to_remove:
            existing_keys = set(iceberg_tbl.properties.keys()) | set((props_to_set or {}).keys())
            effective_remove = [k for k in props_to_remove if k in existing_keys]
            if effective_remove:
                tx.remove_properties(*effective_remove)

    def _apply_ops_to_table(
        self,
        iceberg_tbl: PyIcebergTable,
        ops_queue: t.List[StagedOperation],
        branch: t.Optional[str] = None,
        props_to_set: t.Optional[t.Dict[str, str]] = None,
        props_to_remove: t.Optional[t.Set[str]] = None,
    ) -> None:
        coalesced_ops = self.coalesce_ops(ops_queue)
        has_props = bool(props_to_set or props_to_remove)
        if not coalesced_ops and not has_props:
            return
        branch_kwarg = {"branch": branch} if branch is not None else {}

        with iceberg_tbl.transaction() as tx:
            self.apply_pending_props_in_tx(tx, iceberg_tbl, props_to_set, props_to_remove)
            for op in coalesced_ops:
                if op.action == DMLOperation.APPEND:
                    if op.data is not None:
                        tx.append(_unwrap_uuid_partition_cols(op.data, iceberg_tbl), **branch_kwarg)
                    elif op.data_buffer is not None:
                        if not op.data_buffer.spilled:
                            buf_tbl = op.data_buffer.to_table()
                            if buf_tbl is not None and buf_tbl.num_rows > 0:
                                tx.append(_unwrap_uuid_partition_cols(buf_tbl, iceberg_tbl), **branch_kwarg)
                        else:
                            for chunk in op.data_buffer.iter_tables(max_chunk_bytes=op.data_buffer._threshold):
                                if chunk.num_rows > 0:
                                    tx.append(_unwrap_uuid_partition_cols(chunk, iceberg_tbl), **branch_kwarg)
                elif op.action == DMLOperation.OVERWRITE:
                    if op.data is not None:
                        tx.overwrite(
                            _unwrap_uuid_partition_cols(op.data, iceberg_tbl),
                            overwrite_filter=op.overwrite_filter,
                            case_sensitive=False,
                            **branch_kwarg,
                        )
                    elif op.data_buffer is not None:
                        if not op.data_buffer.spilled:
                            buf_tbl = op.data_buffer.to_table()
                            if buf_tbl is not None and buf_tbl.num_rows > 0:
                                tx.overwrite(
                                    _unwrap_uuid_partition_cols(buf_tbl, iceberg_tbl),
                                    overwrite_filter=op.overwrite_filter,
                                    case_sensitive=False,
                                    **branch_kwarg,
                                )
                            else:
                                tx.delete(delete_filter=op.overwrite_filter, case_sensitive=False, **branch_kwarg)
                        else:
                            first_chunk = True
                            for chunk in op.data_buffer.iter_tables(max_chunk_bytes=op.data_buffer._threshold):
                                if chunk.num_rows == 0:
                                    continue
                                unwrapped_chunk = _unwrap_uuid_partition_cols(chunk, iceberg_tbl)
                                if first_chunk:
                                    tx.overwrite(
                                        unwrapped_chunk,
                                        overwrite_filter=op.overwrite_filter,
                                        case_sensitive=False,
                                        **branch_kwarg,
                                    )
                                    first_chunk = False
                                else:
                                    tx.append(unwrapped_chunk, **branch_kwarg)
                            if first_chunk:
                                tx.delete(delete_filter=op.overwrite_filter, case_sensitive=False, **branch_kwarg)
                elif op.action == DMLOperation.DYNAMIC_OVERWRITE and (op.data is not None or op.data_buffer is not None):
                    self._apply_dynamic_partition_overwrite(tx, iceberg_tbl, op.data, branch, data_buffer=op.data_buffer)
                elif op.action == DMLOperation.TRUNCATE:
                    tx.delete(delete_filter=op.overwrite_filter, case_sensitive=False, **branch_kwarg)

    def flush_table(self, table_name: str, refresh: bool = False) -> bool:
        """Flushes in-memory staged operations to the Iceberg WAP branch to prevent OOM. Returns True if flushed."""
        state = self._states.get(table_name)
        if not state or not state.ops_queue:
            return False

        logger.debug(f"Flushing {state.queued_memory_bytes} bytes for {table_name} to WAP branch.")
        iceberg_tbl = self._load_table(table_name, refresh)

        # Fail fast before creating WAP branches or uploading Parquet files if main already moved
        curr = iceberg_tbl.current_snapshot()
        curr_id = curr.snapshot_id if curr else None
        if not state.flushed_to_main:
            if curr_id != state.initial_snapshot_id:
                raise RuntimeError(
                    f"Concurrent commit conflict on '{table_name}': "
                    f"expected main at snapshot {state.initial_snapshot_id}, found {curr_id}."
                )
        elif state.last_flushed_main_snapshot_id is not None and curr_id != state.last_flushed_main_snapshot_id:
            raise RuntimeError(
                f"Concurrent commit conflict on '{table_name}': "
                f"expected main at snapshot {state.last_flushed_main_snapshot_id}, found {curr_id}."
            )

        is_first_empty_flush = False
        created_branch_now = False
        # Create WAP branch if it doesn't exist
        if not state.wap_branch_created and not state.flushed_to_main:
            if state.initial_snapshot_id is not None:
                with iceberg_tbl.manage_snapshots() as ms:
                    ms.create_branch(snapshot_id=state.initial_snapshot_id, branch_name=self._txn_id)
                state.wap_branch_created = True
                created_branch_now = True
            else:
                # Edge Case: Table is brand new with 0 snapshots.
                logger.warning(f"Table {table_name} is empty. Cannot create branch. Will write to main.")
                is_first_empty_flush = True

        # Write to the branch (or main if branching failed on empty table)
        try:
            self._apply_ops_to_table(
                iceberg_tbl,
                state.ops_queue,
                branch=self._txn_id if state.wap_branch_created else None,
            )
        except Exception as exc:
            if created_branch_now and not isinstance(exc, CommitStateUnknownException):
                try:
                    refreshed_tbl = self._load_table(table_name, refresh=True)
                    if refreshed_tbl.metadata.snapshot_by_name(self._txn_id) is not None:
                        with refreshed_tbl.manage_snapshots() as ms:
                            ms.remove_branch(self._txn_id)
                    state.wap_branch_created = False
                except Exception as cleanup_exc:
                    logger.warning(f"Failed to clean up newly created WAP branch '{self._txn_id}' on '{table_name}': {cleanup_exc}")
            if is_first_empty_flush and (
                isinstance(exc, CommitStateUnknownException) or iceberg_tbl.current_snapshot() is not None
            ):
                state.flushed_to_main = True
                if not isinstance(exc, CommitStateUnknownException):
                    post_exc_snap = iceberg_tbl.current_snapshot()
                    if post_exc_snap is not None:
                        state.last_flushed_main_snapshot_id = post_exc_snap.snapshot_id
            raise
        if not state.wap_branch_created:
            post_snap = iceberg_tbl.current_snapshot()
            state.last_flushed_main_snapshot_id = post_snap.snapshot_id if post_snap is not None else None
            if is_first_empty_flush and post_snap is not None:
                state.flushed_to_main = True
        state.clear_queue()
        return True

    def flush_if_partial_ops(self, canonical_id: str) -> bool:
        """JIT WAP flush when queued ops include a partial overwrite/truncate not shadowed by a full wipe."""
        state = self._states.get(canonical_id)
        if not state or not state.ops_queue:
            return False
        for op in reversed(state.ops_queue):
            if op.action in (DMLOperation.OVERWRITE, DMLOperation.TRUNCATE) and op.overwrite_filter == ALWAYS_TRUE:
                return False  # Earlier partial ops are shadowed by this full wipe
            if op.action == DMLOperation.DYNAMIC_OVERWRITE or (
                op.action in (DMLOperation.OVERWRITE, DMLOperation.TRUNCATE) and op.overwrite_filter != ALWAYS_TRUE
            ):
                self.flush_table(canonical_id)
                return True
        return False

    def commit(self, refresh: bool = True) -> None:
        """Publishes the transaction by fast-forwarding main to the WAP branch (or direct atomic commit for a single unflushed table)."""
        if not self._is_active:
            return

        dirty_states = [
            (tname, st)
            for tname, st in self._states.items()
            if st.ops_queue or st.wap_branch_created or st.flushed_to_main or st.pending_props_to_set or st.pending_props_to_remove
        ]
        # Protection against manually calling commit when no operations were queued
        if not dirty_states:
            self._cleanup()
            return

        # Fast path: single dirty table that never spilled to disk -> 1 GET + 1 POST
        if len(dirty_states) == 1:
            table_name, state = dirty_states[0]
            if not state.wap_branch_created and not state.flushed_to_main:
                try:
                    if state.ops_queue or state.pending_props_to_set or state.pending_props_to_remove:
                        logger.debug(f"Direct atomic commit for single table '{table_name}'.")
                        iceberg_tbl = self._load_table(table_name, refresh)
                        curr = iceberg_tbl.current_snapshot()
                        curr_id = curr.snapshot_id if curr else None
                        if curr_id != state.initial_snapshot_id:
                            raise RuntimeError(
                                f"Concurrent commit conflict on '{table_name}': "
                                f"expected main at snapshot {state.initial_snapshot_id}, found {curr_id}."
                            )
                        self._apply_ops_to_table(
                            iceberg_tbl,
                            state.ops_queue,
                            branch=None,
                            props_to_set=state.pending_props_to_set,
                            props_to_remove=state.pending_props_to_remove,
                        )
                        state.clear_queue()
                        state.pending_props_to_set.clear()
                        state.pending_props_to_remove.clear()
                    logger.debug("Iceberg transaction committed successfully.")
                except Exception as e:
                    logger.error("Commit failed mid-execution.", exc_info=e)
                    raise
                finally:
                    self._cleanup()
                return

        logger.debug(f"Publishing WAP transaction {self._txn_id}...")
        published_tables: t.Dict[str, int] = {}
        published_props: t.Dict[str, t.Dict[str, t.Optional[str]]] = {}
        flushed_in_phase1: t.Set[str] = set()
        try:
            # Phase 1: Flush all uncommitted memory queues for ALL tables first (branchable first, empty last).
            branchable_tables = [tname for tname, st in self._states.items() if st.initial_snapshot_id is not None]
            empty_tables = [tname for tname, st in self._states.items() if st.initial_snapshot_id is None]
            for table_name in branchable_tables:
                if self.flush_table(table_name, refresh=refresh):
                    flushed_in_phase1.add(table_name)
                elif self._states[table_name].wap_branch_created:
                    iceberg_tbl = self._load_table(table_name, refresh)
                    curr = iceberg_tbl.current_snapshot()
                    curr_id = curr.snapshot_id if curr else None
                    if curr_id != self._states[table_name].initial_snapshot_id:
                        raise RuntimeError(
                            f"Concurrent commit conflict on '{table_name}': "
                            f"expected main at snapshot {self._states[table_name].initial_snapshot_id}, found {curr_id}."
                        )
                    flushed_in_phase1.add(table_name)
            for table_name in empty_tables:
                st = self._states[table_name]
                if self.flush_table(table_name, refresh=refresh):
                    flushed_in_phase1.add(table_name)
                elif st.flushed_to_main and st.last_flushed_main_snapshot_id is not None:
                    iceberg_tbl = self._load_table(table_name, refresh)
                    curr = iceberg_tbl.current_snapshot()
                    curr_id = curr.snapshot_id if curr else None
                    if curr_id != st.last_flushed_main_snapshot_id:
                        raise RuntimeError(
                            f"Concurrent commit conflict on '{table_name}': "
                            f"expected main at snapshot {st.last_flushed_main_snapshot_id}, found {curr_id}."
                        )
                    flushed_in_phase1.add(table_name)
            for table_name, state in self._states.items():
                if table_name not in flushed_in_phase1 and (state.pending_props_to_set or state.pending_props_to_remove):
                    iceberg_tbl = self._load_table(table_name, refresh)
                    curr = iceberg_tbl.current_snapshot()
                    curr_id = curr.snapshot_id if curr else None
                    expected_id = (
                        state.last_flushed_main_snapshot_id if state.flushed_to_main else state.initial_snapshot_id
                    )
                    if curr_id != expected_id:
                        raise RuntimeError(
                            f"Concurrent commit conflict on '{table_name}': "
                            f"expected main at snapshot {expected_id}, found {curr_id}."
                        )
                    flushed_in_phase1.add(table_name)

            # Phase 2: ONLY once all data is safely written to disk, update `main` pointers.
            for table_name, state in self._states.items():
                iceberg_tbl = None
                if state.wap_branch_created:
                    # Skip redundant GET if Phase 1 just updated iceberg_tbl.metadata in-place
                    needs_refresh = refresh and (table_name not in flushed_in_phase1)
                    iceberg_tbl = self._load_table(table_name, needs_refresh)
                    wap_snapshot = iceberg_tbl.metadata.snapshot_by_name(self._txn_id)
                    if wap_snapshot:
                        # Publish the WAP branch to main
                        with iceberg_tbl.manage_snapshots() as ms:
                            if hasattr(ms, "fast_forward_branch"):
                                ms.fast_forward_branch(from_branch="main", to_ref=self._txn_id)
                            else:
                                curr = iceberg_tbl.current_snapshot()
                                curr_id = curr.snapshot_id if curr else None
                                if curr_id != state.initial_snapshot_id:
                                    raise RuntimeError(
                                        f"Concurrent commit conflict on '{table_name}': "
                                        f"expected main at snapshot {state.initial_snapshot_id}, found {curr_id}."
                                    )
                                ms.set_current_snapshot(snapshot_id=wap_snapshot.snapshot_id)
                            ms.remove_branch(self._txn_id)
                        published_tables[table_name] = wap_snapshot.snapshot_id

                if state.pending_props_to_set or state.pending_props_to_remove:
                    if iceberg_tbl is None:
                        needs_refresh = refresh and (table_name not in flushed_in_phase1)
                        iceberg_tbl = self._load_table(table_name, needs_refresh)
                    affected_keys = set(state.pending_props_to_set.keys()) | set(state.pending_props_to_remove)
                    prior_props = {k: iceberg_tbl.properties.get(k) for k in affected_keys}
                    with iceberg_tbl.transaction() as tx:
                        self.apply_pending_props_in_tx(
                            tx, iceberg_tbl, state.pending_props_to_set, state.pending_props_to_remove
                        )
                    published_props[table_name] = prior_props
                    state.pending_props_to_set.clear()
                    state.pending_props_to_remove.clear()

            logger.debug("Iceberg transaction committed successfully.")
        except Exception as e:
            logger.error("Commit failed mid-execution. Initiating rollback.", exc_info=e)
            self._perform_compensating_rollback(published_tables=published_tables, published_props=published_props)
            raise
        finally:
            self._cleanup()

    def _perform_compensating_rollback(
        self,
        published_tables: t.Optional[t.Union[t.Dict[str, int], t.Iterable[str]]] = None,
        published_props: t.Optional[t.Dict[str, t.Dict[str, t.Optional[str]]]] = None,
    ) -> None:
        """Gracefully removes temporary WAP branches to ensure the Data Lake remains clean on failure."""
        if (not self._is_active) and (not self._states):
            return

        if isinstance(published_tables, dict):
            published_map: t.Dict[str, t.Optional[int]] = dict(published_tables)
        else:
            published_map = {tname: None for tname in (published_tables or ())}
        logger.debug(f"Rolling back WAP transaction {self._txn_id}.")
        for table_name, state in self._states.items():
            if table_name in published_map and state.initial_snapshot_id is not None:
                try:
                    iceberg_tbl = self._load_table(table_name, True)
                    expected_snap_id = published_map[table_name]
                    curr = iceberg_tbl.current_snapshot()
                    curr_id = curr.snapshot_id if curr is not None else None
                    if expected_snap_id is not None and curr_id != expected_snap_id:
                        logger.error(
                            f"Refusing to revert main snapshot for {table_name} to {state.initial_snapshot_id}: "
                            f"main moved concurrently from {expected_snap_id} to {curr_id}."
                        )
                        continue
                    with iceberg_tbl.manage_snapshots() as ms:
                        ms.set_current_snapshot(snapshot_id=state.initial_snapshot_id)
                    logger.info(f"Reverted main snapshot to {state.initial_snapshot_id} for {table_name}")
                except Exception as e:
                    logger.error(f"Failed to revert main snapshot for {table_name}: {e}")
            elif state.wap_branch_created:
                try:
                    iceberg_tbl = self._load_table(table_name, True)
                    with iceberg_tbl.manage_snapshots() as ms:
                        ms.remove_branch(self._txn_id)
                    logger.info(f"Dropped orphaned WAP branch {self._txn_id} for {table_name}")
                except Exception as e:
                    logger.error(f"Failed to drop WAP branch {self._txn_id} for {table_name}: {e}")
            elif state.flushed_to_main and state.initial_snapshot_id is None:
                # Edge Case handling: it was an empty table and we flushed to main.
                # Only truncate if THIS transaction actually flushed directly to main on an empty table
                try:
                    iceberg_tbl = self._load_table(table_name, True)
                    curr = iceberg_tbl.current_snapshot()
                    curr_id = curr.snapshot_id if curr is not None else None
                    if state.last_flushed_main_snapshot_id is not None and curr_id != state.last_flushed_main_snapshot_id:
                        logger.error(
                            f"Refusing to truncate flushed writes on empty table {table_name}: "
                            f"main moved concurrently from {state.last_flushed_main_snapshot_id} to {curr_id}."
                        )
                        continue
                    if curr_id is not None:
                        iceberg_tbl.delete(delete_filter=ALWAYS_TRUE)
                except Exception as e:
                    logger.error(f"Failed to revert flushed writes on empty table {table_name}: {e}")

        for table_name, prior_props in (published_props or {}).items():
            try:
                iceberg_tbl = self._load_table(table_name, True)
                to_restore = {
                    k: v for k, v in prior_props.items()
                    if v is not None and iceberg_tbl.properties.get(k) != v
                }
                to_remove = {
                    k for k, v in prior_props.items()
                    if v is None and k in iceberg_tbl.properties
                }
                if to_restore or to_remove:
                    with iceberg_tbl.transaction() as tx:
                        self.apply_pending_props_in_tx(tx, iceberg_tbl, to_restore, to_remove)
                    logger.info(f"Reverted published properties for {table_name}")
            except Exception as e:
                logger.error(f"Failed to revert published properties for {table_name}: {e}")

        self._cleanup()

    def rollback(self) -> None:
        if not self._is_active:
            return
        self._perform_compensating_rollback()

    def _cleanup(self) -> None:
        # Do not call clear cursor state here
        # so result from the last query can still be fetched after transaction ends.
        for state in self._states.values():
            state.clear_queue()
        self._states.clear()
        self._is_active = False
        self._txn_id = None
        if self._on_cleanup is not None:
            self._on_cleanup()