from __future__ import annotations
from dataclasses import dataclass, field
import datetime
from decimal import Decimal
import math
import typing as t
import uuid
import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from sqlglot import exp
from pyiceberg.expressions import AlwaysFalse, And, BooleanExpression, EqualTo, IsNull, NotNaN
from pyiceberg.expressions.visitors import bind as bind_iceberg_expr
from pyiceberg.table import ALWAYS_TRUE
from pyiceberg.transforms import IdentityTransform
from pyiceberg.types import (
    DecimalType,
    DoubleType,
    FloatType,
    IntegerType,
    ListType,
    LongType,
    MapType,
    StructType,
    TimestamptzType,
    UUIDType,
)

if t.TYPE_CHECKING:
    from pandas import DataFrame
    from sqlglot import DialectType
    from pyiceberg.table import Table as PyIcebergTable
    from engines.iceberg.query import DuckDBQueryEngine

from engines.iceberg.dialect import IcebergDuckDB
from engines.iceberg.nan_rewrite import (
    has_unsafe_negated_float_pred,
    rewrite_float_nan_comparisons,
)
from engines.iceberg.schema_paths import (
    collect_arrow_paths,
    collect_schema_path_info,
)
from engines.iceberg.parser import IcebergSQLParser
from engines.iceberg.arrow import (
    DEFAULT_SPILL_THRESHOLD_BYTES,
    SpillableArrowBuffer,
    align_arrow_table_to_schema,
    build_aligned_record_batch_reader,
    cast_array_to_type,
    deduplicate_keys,
    repeat_arrow_scalar,
    validate_arrow_schema,
    validate_static_partition_values,
)
from engines.iceberg.pushdown import (
    build_null_safe_match_filter,
    extract_pushdown_literal,
    try_native_iceberg_filter,
)
from engines.iceberg.transaction import (
    DMLOperation,
    StagedOperation,
    WAPTransactionManager,
)
from utils.collections import SQLIdentifierSet

VALID_PARTITION_OVERWRITE_MODES = ("static", "dynamic")


def normalize_partition_overwrite_mode(mode: str) -> str:
    """Validates and normalizes Spark-style partition overwrite mode ('static' or 'dynamic')."""
    normalized = mode.strip().lower() if isinstance(mode, str) else ""
    if normalized not in VALID_PARTITION_OVERWRITE_MODES:
        raise ValueError(
            f"Invalid partition_overwrite_mode '{mode}'. Expected one of {VALID_PARTITION_OVERWRITE_MODES}."
        )
    return normalized


@dataclass
class _InsertClauses:
    is_overwrite: bool
    is_dynamic_overwrite: bool
    by_name: bool
    overwrite_filter: BooleanExpression
    static_partitions: t.Dict[str, t.Any]
    non_native_replace_where: t.Optional[exp.Expression]
    target_tbl_node: t.Optional[exp.Expression]


class _CompactRidBitset:
    """Compact bytearray bitset (~0.125 B/row) replacing Python set[int] for dense MERGE row IDs."""

    def __init__(self, size: int = 0) -> None:
        self._size = max(0, size)
        self._bits = bytearray((self._size + 7) // 8)

    def _ensure_capacity(self, rid: int) -> None:
        if rid >= self._size:
            new_size = rid + 1
            needed_bytes = (new_size + 7) // 8
            if needed_bytes > len(self._bits):
                target_bytes = max(needed_bytes, len(self._bits) * 2)
                self._bits.extend(b"\x00" * (target_bytes - len(self._bits)))
            self._size = new_size

    def _check_and_mark_arrow_chunk(self, chunk: pa.Array) -> bool:
        if len(chunk) == 0:
            return True
        np_rids = chunk.to_numpy(zero_copy_only=False)
        if np.unique(np_rids).size != np_rids.size:
            return False
        max_rid = int(np_rids.max())
        if max_rid >= self._size:
            self._ensure_capacity(max_rid)
        buf = np.frombuffer(self._bits, dtype=np.uint8)
        byte_idx = np_rids >> 3
        masks = (np.uint8(1) << (np_rids & 7)).astype(np.uint8)
        conflict = bool(np.any(buf[byte_idx] & masks))
        if not conflict:
            np.bitwise_or.at(buf, byte_idx, masks)
        del buf
        return not conflict

    def _mark_all_arrow_chunk(self, chunk: pa.Array) -> None:
        if len(chunk) == 0:
            return
        np_rids = chunk.to_numpy(zero_copy_only=False)
        max_rid = int(np_rids.max())
        if max_rid >= self._size:
            self._ensure_capacity(max_rid)
        buf = np.frombuffer(self._bits, dtype=np.uint8)
        np.bitwise_or.at(buf, np_rids >> 3, (np.uint8(1) << (np_rids & 7)).astype(np.uint8))
        del buf

    def check_and_mark(self, rids: t.Union[t.Iterable[int], pa.Array, pa.ChunkedArray]) -> bool:
        if isinstance(rids, pa.ChunkedArray):
            return all(self._check_and_mark_arrow_chunk(chunk) for chunk in rids.chunks)
        if isinstance(rids, pa.Array):
            return self._check_and_mark_arrow_chunk(rids)
        bits = self._bits
        size = self._size
        for rid in rids:
            if rid >= size:
                self._ensure_capacity(rid)
                bits = self._bits
                size = self._size
            byte_idx = rid >> 3
            mask = 1 << (rid & 7)
            if bits[byte_idx] & mask:
                return False
            bits[byte_idx] |= mask
        return True

    def mark_all(self, rids: t.Union[t.Iterable[int], pa.Array, pa.ChunkedArray]) -> None:
        if isinstance(rids, pa.ChunkedArray):
            for chunk in rids.chunks:
                self._mark_all_arrow_chunk(chunk)
            return
        if isinstance(rids, pa.Array):
            self._mark_all_arrow_chunk(rids)
            return
        bits = self._bits
        size = self._size
        for rid in rids:
            if rid >= size:
                self._ensure_capacity(rid)
                bits = self._bits
                size = self._size
            bits[rid >> 3] |= 1 << (rid & 7)

    def iter_set_batches(self, batch_size: int) -> t.Iterator[pa.RecordBatch]:
        if self._size == 0:
            return
        chunk_bytes = max(1, (batch_size + 7) // 8)
        view = memoryview(self._bits)
        for bit_offset in range(0, self._size, chunk_bytes * 8):
            byte_offset = bit_offset >> 3
            chunk_bits = min(chunk_bytes * 8, self._size - bit_offset)
            nbytes = (chunk_bits + 7) >> 3
            bool_arr = pa.Array.from_buffers(
                pa.bool_(), chunk_bits, [None, pa.py_buffer(view[byte_offset : byte_offset + nbytes])]
            )
            idx_arr = pc.indices_nonzero(bool_arr)
            if len(idx_arr) > 0:
                rids_arr = idx_arr.cast(pa.int64())
                if bit_offset > 0:
                    rids_arr = pc.add(rids_arr, pa.scalar(bit_offset, type=pa.int64()))
                yield pa.RecordBatch.from_arrays([rids_arr], names=["rid"])


@dataclass
class _MergeContext:
    target_table: str
    iceberg_tbl: PyIcebergTable
    iceberg_schema: t.Any
    arrow_schema: pa.Schema
    target_columns: t.List[str]
    target_col_set: SQLIdentifierSet
    target_alias: str
    source_alias: str
    on_condition: exp.Expression
    target_ref_node: exp.Table
    source_ref_node: exp.Table
    overwrite_key_cols: t.List[str]
    old_prefix: str
    rid_col: str
    merge_with: t.Optional[exp.With]
    merge_cte_names: t.Set[str]
    float_by_alias: t.Dict[str, t.Set[str]]
    all_by_alias: t.Dict[str, t.Set[str]]
    non_num_by_alias: t.Dict[str, t.Set[str]]
    track_rids: bool
    num_target_rows: int = 0
    handled_rids: t.Optional[_CompactRidBitset] = None
    matched_mutated_rids: t.Optional[_CompactRidBitset] = None
    keys_to_overwrite: t.List[pa.Table] = field(default_factory=list)
    write_buffers: t.List[SpillableArrowBuffer] = field(default_factory=list)
    mutated_rows: int = 0
    deleted_rows: int = 0


@dataclass
class _ParsedMergeBranch:
    branch_id: int
    is_matched: bool
    by_source: bool
    condition: t.Optional[exp.Condition]
    action_kind: str
    then_node: t.Optional[exp.Expression]
    assignments: t.Optional[t.Dict[str, exp.Expression]] = None
    insert_exprs: t.Optional[t.Dict[str, exp.Expression]] = None


class DMLExecutor:
    """Executes INSERT, CTAS, UPDATE, DELETE, and MERGE against PyIceberg + DuckDB."""

    def __init__(
        self,
        query_engine: DuckDBQueryEngine,
        txn: WAPTransactionManager,
        dialect: DialectType,
        lowercase_identifiers: bool = False,
        batch_size: int = 8192,
        max_composite_rows: int = 500,
        max_single_key_rows: int = 20_000,
        partition_overwrite_mode: t.Literal["static", "dynamic"] = "static",
    ):
        self._query = query_engine
        self._txn = txn
        self.dialect = dialect
        self._lowercase_identifiers = lowercase_identifiers
        self.batch_size = batch_size
        self.max_composite_rows = max_composite_rows
        self.max_single_key_rows = max_single_key_rows
        self.partition_overwrite_mode: str = normalize_partition_overwrite_mode(partition_overwrite_mode)

    def _exceeds_key_filter_cap(self, unique_key_count: int, num_cols: int) -> bool:
        cap = self.max_single_key_rows if num_cols == 1 else self.max_composite_rows
        return unique_key_count > cap

    def _spill_threshold(self) -> int:
        return (
            self._txn.flush_threshold_bytes
            if self._txn.flush_threshold_bytes > 0
            else DEFAULT_SPILL_THRESHOLD_BYTES
        )

    def _resolve_target_table(
        self,
        target_node: exp.Expression,
        target_table: t.Optional[str] = None,
        iceberg_tbl: t.Optional[PyIcebergTable] = None,
    ) -> t.Tuple[str, PyIcebergTable]:
        if target_table is not None and iceberg_tbl is not None:
            return target_table, iceberg_tbl
        raw_target = IcebergSQLParser.extract_table_name(target_node, self.dialect, lowercase=self._lowercase_identifiers)
        loaded = iceberg_tbl if iceberg_tbl is not None else self._query.load_table(raw_target)
        resolved = target_table if target_table is not None else self._query.canonical_table_id(loaded)
        return resolved, loaded

    def _parse_insert_clauses(
        self,
        parsed_exp: t.Union[exp.Insert, exp.Create],
        target_table: str,
        iceberg_tbl: PyIcebergTable,
    ) -> _InsertClauses:
        iceberg_schema = iceberg_tbl.schema()
        iceberg_fields_set = SQLIdentifierSet(f.name for f in iceberg_schema.fields)
        spec = iceberg_tbl.spec()
        is_partitioned = not spec.is_unpartitioned()

        target_tbl_node = parsed_exp.this.this if isinstance(parsed_exp.this, exp.Schema) else parsed_exp.this
        target_node = target_tbl_node if isinstance(target_tbl_node, exp.Table) else None
        target_alias = target_node.alias_or_name if target_node is not None else target_table.rsplit(".", 1)[-1]

        overwrite_filter: BooleanExpression = ALWAYS_TRUE
        static_partition_exprs: t.Dict[str, exp.Expression] = {}
        dynamic_partition_cols: t.List[str] = []
        partition_predicate_exprs: t.List[exp.Expression] = []
        is_dynamic_overwrite = False
        by_name = False
        replace_where_exp: t.Optional[exp.Expression] = None
        non_native_replace_where: t.Optional[exp.Expression] = None

        if isinstance(parsed_exp, exp.Create):
            # CREATE OR REPLACE TABLE ...
            is_ctas = isinstance(parsed_exp.expression, (exp.Query, exp.Values))
            is_overwrite = is_ctas or bool(parsed_exp.args.get("replace"))
        else:
            # INSERT [OVERWRITE] ... [PARTITION (...)] [BY NAME] [REPLACE WHERE ...]
            is_overwrite = bool(parsed_exp.args.get("overwrite"))
            by_name = bool(parsed_exp.args.get("by_name"))
            raw_where = parsed_exp.args.get("where")
            if isinstance(raw_where, exp.Expression):
                replace_where_exp = raw_where.this if isinstance(raw_where, exp.Where) else raw_where
            raw_part = parsed_exp.args.get("partition")
            partition_exp = raw_part if isinstance(raw_part, exp.Partition) else parsed_exp.this.find(exp.Partition)

            if replace_where_exp is not None and isinstance(partition_exp, exp.Partition) and partition_exp.expressions:
                raise ValueError("Cannot combine PARTITION (...) with REPLACE WHERE in INSERT.")

            if isinstance(partition_exp, exp.Partition) and partition_exp.expressions:
                for p_expr in partition_exp.expressions:
                    if (
                        isinstance(p_expr, exp.EQ)
                        and isinstance(p_expr.this, (exp.Column, exp.Identifier))
                        and not isinstance(p_expr.expression, exp.Column)
                    ):
                        static_partition_exprs[p_expr.this.name] = p_expr.expression
                    elif isinstance(p_expr, exp.Property) and "value" in p_expr.args:
                        static_partition_exprs[p_expr.this.name] = p_expr.args["value"]
                    elif isinstance(p_expr, (exp.Column, exp.Identifier)):
                        dynamic_partition_cols.append(p_expr.name)
                    else:
                        partition_predicate_exprs.append(p_expr)

                if partition_predicate_exprs:
                    if not is_overwrite:
                        raise ValueError(
                            "Predicate expressions in PARTITION (...) are only supported with INSERT OVERWRITE (or use REPLACE WHERE)."
                        )
                    # Backwards-compatible support for engine_adapter putting arbitrary boolean predicates in PARTITION (...)
                    all_preds = []
                    for p_expr in partition_exp.expressions:
                        if isinstance(p_expr, exp.Property) and "value" in p_expr.args:
                            val_node = p_expr.args["value"].copy()
                            col_node = _qcol(p_expr.this.name)
                            if isinstance(val_node, exp.Null):
                                all_preds.append(exp.Is(this=col_node, expression=exp.Null()))
                            else:
                                all_preds.append(exp.EQ(this=col_node, expression=val_node))
                        elif (
                            isinstance(p_expr, exp.EQ)
                            and isinstance(p_expr.this, (exp.Column, exp.Identifier))
                            and isinstance(p_expr.expression, exp.Null)
                        ):
                            all_preds.append(exp.Is(this=_qcol(p_expr.this.name), expression=exp.Null()))
                        else:
                            all_preds.append(p_expr.copy())
                    replace_where_exp = exp.and_(*all_preds) if len(all_preds) > 1 else all_preds[0]
                    static_partition_exprs.clear()
                    dynamic_partition_cols.clear()

        if static_partition_exprs:
            unknown_parts = {c for c in static_partition_exprs if c not in iceberg_fields_set}
            if unknown_parts:
                raise ValueError(f"Fail Fast: Unknown partition column(s) in INSERT into '{target_table}': {unknown_parts}")
        if dynamic_partition_cols:
            unknown_dyn = {c for c in dynamic_partition_cols if c not in iceberg_fields_set}
            if unknown_dyn:
                raise ValueError(f"Fail Fast: Unknown dynamic partition column(s) in INSERT into '{target_table}': {unknown_dyn}")

        static_partitions: t.Dict[str, t.Any] = {}
        if replace_where_exp is not None:
            # Spark REPLACE WHERE always overwrites rows matching the condition regardless of partition_overwrite_mode
            is_overwrite = True
            is_dynamic_overwrite = False
            native_filter = try_native_iceberg_filter(
                exp.Where(this=replace_where_exp),
                target_alias,
                iceberg_tbl,
                self.dialect,
                target_qualifiers=_target_qualifiers_for(target_node) if target_node is not None else None,
            )
            if native_filter is not None:
                overwrite_filter = native_filter
            else:
                non_native_replace_where = replace_where_exp
        else:
            (
                static_partitions,
                preds,
                static_sql_preds,
                has_non_native_static_part,
            ) = _build_static_partition_filters(iceberg_schema, static_partition_exprs)

            has_dynamic_partition_col = bool(dynamic_partition_cols) and is_overwrite
            if has_dynamic_partition_col and not is_partitioned:
                raise ValueError(f"Dynamic partition overwrite requires '{target_table}' to be partitioned.")

            if isinstance(parsed_exp, exp.Insert) and is_overwrite:
                # Spark SQL:
                # - static mode: PARTITION (k=v) overwrites matching filter; whole-table INSERT OVERWRITE replaces ALWAYS_TRUE;
                #                bare PARTITION (k) dynamically overwrites touched partitions.
                # - dynamic mode: on partitioned tables, INSERT OVERWRITE dynamically overwrites only touched partitions,
                #                 while fully static PARTITION (k1=v1, ...) clears that exact partition even on 0 rows.
                static_part_keys = SQLIdentifierSet(static_partitions.keys())
                is_full_static_partition = bool(
                    static_partitions
                    and not dynamic_partition_cols
                    and spec.fields
                    and all(isinstance(pf.transform, IdentityTransform) for pf in spec.fields)
                    and all(
                        (src_name := iceberg_schema.find_column_name(pf.source_id)) is not None
                        and src_name in static_part_keys
                        for pf in spec.fields
                    )
                )
                is_dynamic_overwrite = has_dynamic_partition_col or (
                    self.partition_overwrite_mode == "dynamic" and is_partitioned and not is_full_static_partition
                )
                if static_sql_preds and not is_dynamic_overwrite:
                    bound_filter = (
                        None
                        if has_non_native_static_part
                        else _try_bind_static_partition_filter(iceberg_schema, preds)
                    )
                    if bound_filter is not None:
                        overwrite_filter = bound_filter
                    else:
                        non_native_replace_where = (
                            exp.and_(*static_sql_preds) if len(static_sql_preds) > 1 else static_sql_preds[0]
                        )

        return _InsertClauses(
            is_overwrite=is_overwrite,
            is_dynamic_overwrite=is_dynamic_overwrite,
            by_name=by_name,
            overwrite_filter=overwrite_filter,
            static_partitions=static_partitions,
            non_native_replace_where=non_native_replace_where,
            target_tbl_node=target_tbl_node,
        )

    def _stage_non_native_replace_where(
        self,
        target_tbl_node: t.Optional[exp.Expression],
        target_table: str,
        iceberg_tbl: PyIcebergTable,
        non_native_replace_where: exp.Expression,
        chunks: t.Iterable[pa.Table],
        with_exp: t.Optional[exp.With] = None,
    ) -> int:
        savepoint = self._txn.snapshot_table_state(target_table)
        try:
            state = self._txn.get_state(target_table)
            has_target_data = iceberg_tbl.current_snapshot() is not None or bool(state and state.ops_queue)
            if has_target_data:
                clean_tbl = target_tbl_node.copy() if isinstance(target_tbl_node, exp.Table) else exp.table_(target_table)
                clean_tbl.set("partition", None)
                self._execute_delete_by_condition(
                    clean_tbl,
                    target_table,
                    iceberg_tbl,
                    exp.Where(this=non_native_replace_where.copy()),
                    with_exp=with_exp,
                )

            written = 0
            for chunk in chunks:
                if chunk.num_rows > 0:
                    written += chunk.num_rows
                    self._txn.stage(target_table, StagedOperation(
                        action=DMLOperation.APPEND,
                        table=target_table,
                        data=chunk,
                    ))
            return written
        except Exception:
            self._txn.restore_table_state(target_table, savepoint)
            raise

    @staticmethod
    def _resolve_insert_explicit_cols(
        parsed_exp: t.Union[exp.Insert, exp.Create],
        target_table: str,
        iceberg_fields_set: SQLIdentifierSet,
        by_name: bool,
    ) -> t.Optional[t.List[str]]:
        explicit_cols = (
            [c.name for c in parsed_exp.this.expressions if isinstance(c, (exp.ColumnDef, exp.Identifier, exp.Column))]
            if isinstance(parsed_exp, exp.Insert) and isinstance(parsed_exp.this, exp.Schema)
            else None
        )
        if by_name and explicit_cols is not None:
            raise ValueError("Cannot specify both an explicit column list and BY NAME in INSERT.")
        if explicit_cols is not None:
            unknown_cols = {c for c in explicit_cols if c not in iceberg_fields_set}
            if unknown_cols:
                raise ValueError(f"Fail Fast: Unknown column(s) in INSERT into '{target_table}': {unknown_cols}")
        return explicit_cols

    def _build_insert_query_reader(
        self,
        parsed_exp: t.Union[exp.Insert, exp.Create],
        iceberg_tbl: PyIcebergTable,
        iceberg_schema: t.Any,
        all_fields: t.List[str],
        explicit_cols: t.Optional[t.List[str]],
        non_part_cols: t.List[str],
        has_static_partitions: bool,
        with_exp: t.Optional[exp.With],
    ) -> pa.RecordBatchReader:
        if isinstance(parsed_exp.expression, exp.Values):
            values_exp = parsed_exp.expression
            has_default = any(
                _is_default_expr(elem)
                for row_expr in values_exp.expressions
                for elem in (row_expr.expressions if isinstance(row_expr, exp.Tuple) else (row_expr,))
            )
            if has_default:
                values_exp = values_exp.copy()
                for row_expr in values_exp.expressions:
                    if not isinstance(row_expr, exp.Tuple):
                        continue
                    n_cols = len(row_expr.expressions)
                    if explicit_cols is not None and len(explicit_cols) == n_cols:
                        col_order = explicit_cols
                    elif n_cols == len(all_fields):
                        col_order = all_fields
                    elif has_static_partitions and n_cols == len(non_part_cols):
                        col_order = non_part_cols
                    else:
                        col_order = None
                    if col_order is not None:
                        row_expr.set(
                            "expressions",
                            [
                                _default_expr_for_col(iceberg_tbl, col_order[i], iceberg_schema=iceberg_schema)
                                if _is_default_expr(elem)
                                else elem
                                for i, elem in enumerate(row_expr.expressions)
                            ],
                        )
                query_src = exp.select("*").from_(exp.Subquery(this=values_exp))
            else:
                query_src = exp.select("*").from_(exp.Subquery(this=values_exp.copy()))
        else:
            query_src = parsed_exp.expression
        if with_exp is not None and isinstance(query_src, exp.Query):
            query_src = IcebergSQLParser.merge_with_clauses(with_exp, query_src)
        rel = self._query.build_select_relation(query_src)
        return rel.to_arrow_reader(self.batch_size)

    def _stage_insert_query_reader(
        self,
        reader: pa.RecordBatchReader,
        prep_batch: t.Callable[[pa.RecordBatch], pa.Table],
        rows_counter: t.List[int],
        target_table: str,
        iceberg_tbl: PyIcebergTable,
        clauses: _InsertClauses,
        is_partitioned: bool,
        is_auto_commit: bool,
        with_exp: t.Optional[exp.With],
        props_to_set: t.Optional[t.Dict[str, str]] = None,
        props_to_remove: t.Optional[t.Sequence[str]] = None,
    ) -> int:
        has_props = bool(props_to_set or props_to_remove)
        if clauses.non_native_replace_where is not None:
            with SpillableArrowBuffer(self._spill_threshold(), prefix="replace_where") as spill_buf:
                for batch in reader:
                    if batch.num_rows == 0:
                        continue
                    aligned = prep_batch(batch)
                    spill_buf.append(aligned)
                self._query.clear_registered_tables()
                written = self._stage_non_native_replace_where(
                    clauses.target_tbl_node,
                    target_table,
                    iceberg_tbl,
                    clauses.non_native_replace_where,
                    spill_buf.iter_tables(),
                    with_exp=with_exp,
                )
            if has_props:
                self._txn.stage_property_updates(target_table, props_to_set, props_to_remove)
            return written

        # Dynamic partition overwrite must inspect touched partitions before replacing data files
        if clauses.is_dynamic_overwrite:
            spill_buf = SpillableArrowBuffer(self._spill_threshold(), prefix="dyn_overwrite")
            transferred = False
            try:
                for batch in reader:
                    if batch.num_rows == 0:
                        continue
                    aligned = prep_batch(batch)
                    spill_buf.append(aligned)
                total_rows = spill_buf.total_rows
                if total_rows > 0:
                    if not spill_buf.spilled:
                        full_tbl = spill_buf.to_table()
                        spill_buf.close()
                        self._txn.stage(target_table, StagedOperation(
                            action=DMLOperation.DYNAMIC_OVERWRITE,
                            table=target_table,
                            data=full_tbl,
                        ))
                    else:
                        spill_buf.finalize()
                        self._txn.stage(target_table, StagedOperation(
                            action=DMLOperation.DYNAMIC_OVERWRITE,
                            table=target_table,
                            data_buffer=spill_buf,
                        ))
                        transferred = True
            finally:
                if not transferred:
                    spill_buf.close()
            if has_props:
                self._txn.stage_property_updates(target_table, props_to_set, props_to_remove)
            return total_rows

        # Zero-buffer streaming fast path for auto-commit unpartitioned tables
        state = self._txn.get_state(target_table)
        if (
            is_auto_commit
            and not is_partitioned
            and (
                state is None
                or (not state.ops_queue and not state.pending_props_to_set and not state.pending_props_to_remove)
            )
        ):
            first_aligned, stream_reader = build_aligned_record_batch_reader(reader, prep_batch)
            is_always_false = clauses.overwrite_filter == AlwaysFalse()
            if has_props:
                props_remove_set = set(props_to_remove or ())
                with iceberg_tbl.transaction() as tx:
                    if first_aligned is None or stream_reader is None:
                        if clauses.is_overwrite and not is_always_false and iceberg_tbl.current_snapshot() is not None:
                            tx.delete(delete_filter=clauses.overwrite_filter, case_sensitive=False)
                    elif clauses.is_overwrite and not is_always_false and iceberg_tbl.current_snapshot() is not None:
                        tx.overwrite(stream_reader, overwrite_filter=clauses.overwrite_filter, case_sensitive=False)
                    else:
                        tx.append(stream_reader)
                    self._txn.apply_pending_props_in_tx(tx, iceberg_tbl, props_to_set, props_remove_set)
                self._query.evict_table_cache(target_table)
                return 0 if (first_aligned is None or stream_reader is None) else rows_counter[0]

            if first_aligned is None or stream_reader is None:
                if clauses.is_overwrite and not is_always_false and iceberg_tbl.current_snapshot() is not None:
                    iceberg_tbl.delete(delete_filter=clauses.overwrite_filter, case_sensitive=False)
                return 0

            if clauses.is_overwrite and not is_always_false and iceberg_tbl.current_snapshot() is not None:
                iceberg_tbl.overwrite(stream_reader, overwrite_filter=clauses.overwrite_filter, case_sensitive=False)
            else:
                iceberg_tbl.append(stream_reader)
            return rows_counter[0]

        # Standard WAP-staged batch loop (explicit transactions & partitioned tables)
        savepoint = self._txn.snapshot_table_state(target_table)
        try:
            first_chunk = True
            has_data = False
            for batch in reader:
                if batch.num_rows == 0:
                    continue
                aligned_chunk = prep_batch(batch)
                if aligned_chunk.num_rows == 0:
                    continue
                has_data = True

                if clauses.is_overwrite and first_chunk:
                    current_action = DMLOperation.OVERWRITE
                    current_filter = clauses.overwrite_filter
                else:
                    current_action = DMLOperation.APPEND
                    current_filter = ALWAYS_TRUE
                self._txn.stage(target_table, StagedOperation(
                    action=current_action,
                    table=target_table,
                    data=aligned_chunk,
                    overwrite_filter=current_filter,
                ))
                first_chunk = False

            if clauses.is_overwrite and not has_data:
                self._txn.stage(target_table, StagedOperation(
                    action=DMLOperation.TRUNCATE,
                    table=target_table,
                    overwrite_filter=clauses.overwrite_filter,
                ))
            if has_props:
                self._txn.stage_property_updates(target_table, props_to_set, props_to_remove)
            return rows_counter[0]
        except Exception:
            self._txn.restore_table_state(target_table, savepoint)
            raise

    def _execute_insert_from_query(
        self,
        parsed_exp: t.Union[exp.Insert, exp.Create],
        target_table: str,
        iceberg_tbl: PyIcebergTable,
        iceberg_schema: t.Any,
        arrow_schema: pa.Schema,
        all_fields: t.List[str],
        clauses: _InsertClauses,
        explicit_cols: t.Optional[t.List[str]],
        reader: t.Optional[pa.RecordBatchReader],
        is_partitioned: bool,
        is_auto_commit: bool,
        with_exp: t.Optional[exp.With],
        props_to_set: t.Optional[t.Dict[str, str]] = None,
        props_to_remove: t.Optional[t.Sequence[str]] = None,
    ) -> int:
        static_partitions = clauses.static_partitions
        part_set = SQLIdentifierSet(static_partitions.keys())
        non_part_cols = [f for f in all_fields if f not in part_set]

        try:
            if reader is None:
                reader = self._build_insert_query_reader(
                    parsed_exp,
                    iceberg_tbl,
                    iceberg_schema,
                    all_fields,
                    explicit_cols,
                    non_part_cols,
                    bool(static_partitions),
                    with_exp,
                )

            # Upfront schema resolution & validation (catches invalid BY NAME / missing required cols even on 0 rows)
            src_schema = reader.schema
            rename_cols_to: t.Optional[t.List[str]] = None
            if explicit_cols is not None:
                if len(src_schema) != len(explicit_cols):
                    raise ValueError(
                        f"INSERT specifies {len(explicit_cols)} columns, "
                        f"but source query returned {len(src_schema)} columns."
                    )
                rename_cols_to = explicit_cols
                is_positional = False
            elif clauses.by_name:
                is_positional = False
            elif static_partitions:
                if len(src_schema) == len(all_fields):
                    is_positional = True
                elif len(src_schema) == len(non_part_cols):
                    rename_cols_to = non_part_cols
                    is_positional = False
                else:
                    raise ValueError(
                        f"Fail Fast: INSERT with {len(static_partitions)} static partition column(s) has "
                        f"{len(src_schema)} columns, expected {len(non_part_cols)} (or {len(all_fields)})."
                    )
            else:
                is_positional = True

            effective_names = list(rename_cols_to) if rename_cols_to is not None else list(src_schema.names)
            effective_fields = [pa.field(n, f.type, nullable=f.nullable) for n, f in zip(effective_names, src_schema)]
            missing_static_parts: t.List[t.Tuple[str, t.Any]] = []
            if static_partitions and not is_positional:
                eff_cols_set = SQLIdentifierSet(effective_names)
                for p_col, p_val in static_partitions.items():
                    if p_col not in eff_cols_set:
                        missing_static_parts.append((p_col, p_val))
                        effective_fields.append(pa.field(p_col, arrow_schema.field(p_col).type))

            validate_arrow_schema(
                iceberg_tbl,
                target_table,
                pa.schema(effective_fields),
                is_positional_insert=is_positional,
            )

            missing_part_cols = SQLIdentifierSet(k for k, _ in missing_static_parts)
            present_static_parts = (
                {p_col: p_val for p_col, p_val in static_partitions.items() if p_col not in missing_part_cols}
                if static_partitions
                else {}
            )
            rows_counter = [0]

            def _prep_batch(batch: pa.RecordBatch) -> pa.Table:
                chunk_pa_df = pa.Table.from_batches([batch])
                if rename_cols_to is not None:
                    chunk_pa_df = chunk_pa_df.rename_columns(rename_cols_to)
                for p_col, p_val in missing_static_parts:
                    chunk_pa_df = chunk_pa_df.append_column(
                        p_col,
                        repeat_arrow_scalar(p_val, chunk_pa_df.num_rows, arrow_schema.field(p_col).type),
                    )
                aligned = align_arrow_table_to_schema(
                    chunk_pa_df,
                    iceberg_tbl,
                    is_positional_insert=is_positional,
                    arrow_schema=arrow_schema,
                    iceberg_schema=iceberg_schema,
                )
                if present_static_parts:
                    validate_static_partition_values(aligned, present_static_parts, arrow_schema)
                rows_counter[0] += aligned.num_rows
                return aligned

            return self._stage_insert_query_reader(
                reader,
                _prep_batch,
                rows_counter,
                target_table,
                iceberg_tbl,
                clauses,
                is_partitioned,
                is_auto_commit,
                with_exp,
                props_to_set=props_to_set,
                props_to_remove=props_to_remove,
            )
        finally:
            self._query.clear_registered_tables()

    def _execute_insert_from_dataframe(
        self,
        target_table: str,
        iceberg_tbl: PyIcebergTable,
        iceberg_schema: t.Any,
        arrow_schema: pa.Schema,
        clauses: _InsertClauses,
        explicit_cols: t.Optional[t.List[str]],
        df: t.Optional[DataFrame],
        pa_table: t.Optional[pa.Table],
        with_exp: t.Optional[exp.With],
    ) -> int:
        if pa_table is not None:
            pa_df = pa_table
        elif df is not None:
            pa_df = pa.Table.from_pandas(df, preserve_index=False)
        else:
            raise ValueError("DataFrame must be provided for INSERT statements without a SELECT clause")

        if explicit_cols is not None:
            df_cols_set = SQLIdentifierSet(pa_df.column_names)
            matched_cols = [df_cols_set.get(c) for c in explicit_cols]
            if all(m is not None for m in matched_cols):
                pa_df = pa_df.select([t.cast(str, m) for m in matched_cols]).rename_columns(explicit_cols)
            elif len(pa_df.column_names) == len(explicit_cols):
                pa_df = pa_df.rename_columns(explicit_cols)
            else:
                raise ValueError(
                    f"INSERT specifies {len(explicit_cols)} columns, "
                    f"but DataFrame has {len(pa_df.column_names)} columns."
                )

        present_df_static_parts: t.Dict[str, t.Any] = {}
        if clauses.static_partitions:
            df_cols = SQLIdentifierSet(pa_df.column_names)
            for p_col, p_val in clauses.static_partitions.items():
                if p_col not in df_cols:
                    pa_df = pa_df.append_column(
                        p_col,
                        repeat_arrow_scalar(p_val, pa_df.num_rows, arrow_schema.field(p_col).type),
                    )
                else:
                    present_df_static_parts[p_col] = p_val

        validate_arrow_schema(iceberg_tbl, target_table, pa_df)
        aligned_pa_df = align_arrow_table_to_schema(
            pa_df,
            iceberg_tbl,
            arrow_schema=arrow_schema,
            iceberg_schema=iceberg_schema,
        )
        if present_df_static_parts:
            validate_static_partition_values(aligned_pa_df, present_df_static_parts, arrow_schema)

        if clauses.non_native_replace_where is not None:
            return self._stage_non_native_replace_where(
                clauses.target_tbl_node,
                target_table,
                iceberg_tbl,
                clauses.non_native_replace_where,
                [aligned_pa_df] if aligned_pa_df.num_rows > 0 else [],
                with_exp=with_exp,
            )
        if clauses.is_dynamic_overwrite:
            if aligned_pa_df.num_rows > 0:
                self._txn.stage(target_table, StagedOperation(
                    action=DMLOperation.DYNAMIC_OVERWRITE,
                    table=target_table,
                    data=aligned_pa_df,
                ))
        elif clauses.is_overwrite:
            if aligned_pa_df.num_rows > 0:
                self._txn.stage(target_table, StagedOperation(
                    action=DMLOperation.OVERWRITE,
                    table=target_table,
                    data=aligned_pa_df,
                    overwrite_filter=clauses.overwrite_filter,
                ))
            else:
                self._txn.stage(target_table, StagedOperation(
                    action=DMLOperation.TRUNCATE,
                    table=target_table,
                    overwrite_filter=clauses.overwrite_filter,
                ))
        elif aligned_pa_df.num_rows > 0:
            self._txn.stage(target_table, StagedOperation(
                action=DMLOperation.APPEND,
                table=target_table,
                data=aligned_pa_df,
                overwrite_filter=ALWAYS_TRUE,
            ))
        return aligned_pa_df.num_rows

    def execute_insert(
        self,
        parsed_exp: t.Union[exp.Insert, exp.Create],
        target_table: str,
        iceberg_tbl: PyIcebergTable,
        *,
        reader: t.Optional[pa.RecordBatchReader] = None,
        df: t.Optional[DataFrame] = None,
        pa_table: t.Optional[pa.Table] = None,
        is_auto_commit: bool = False,
        props_to_set: t.Optional[t.Dict[str, str]] = None,
        props_to_remove: t.Optional[t.Sequence[str]] = None,
    ) -> int:
        iceberg_schema = iceberg_tbl.schema()
        arrow_schema = iceberg_schema.as_arrow()
        all_fields = [f.name for f in iceberg_schema.fields]
        iceberg_fields_set = SQLIdentifierSet(all_fields)
        is_partitioned = not iceberg_tbl.spec().is_unpartitioned()

        clauses = self._parse_insert_clauses(parsed_exp, target_table, iceberg_tbl)
        explicit_cols = self._resolve_insert_explicit_cols(
            parsed_exp, target_table, iceberg_fields_set, clauses.by_name
        )
        with_exp = parsed_exp.args.get("with_")

        # INSERT ... SELECT / UNION / VALUES ...
        if isinstance(parsed_exp.expression, (exp.Query, exp.Values)):
            return self._execute_insert_from_query(
                parsed_exp,
                target_table,
                iceberg_tbl,
                iceberg_schema,
                arrow_schema,
                all_fields,
                clauses,
                explicit_cols,
                reader,
                is_partitioned,
                is_auto_commit,
                with_exp,
                props_to_set=props_to_set,
                props_to_remove=props_to_remove,
            )
        written = self._execute_insert_from_dataframe(
            target_table,
            iceberg_tbl,
            iceberg_schema,
            arrow_schema,
            clauses,
            explicit_cols,
            df,
            pa_table,
            with_exp,
        )
        if props_to_set or props_to_remove:
            self._txn.stage_property_updates(target_table, props_to_set, props_to_remove)
        return written

    def _execute_delete_by_condition(
        self,
        target_node: exp.Table,
        target_table: str,
        iceberg_tbl: PyIcebergTable,
        where_exp: exp.Where,
        with_exp: t.Optional[exp.With] = None,
    ) -> int:
        """Executes conditional delete when WHERE cannot be pushed natively to PyIceberg."""
        iceberg_schema = iceberg_tbl.schema()
        pk_fields = iceberg_schema.identifier_field_ids
        if not pk_fields:
            dummy_delete = exp.Delete(this=target_node.copy(), where=where_exp.copy())
            return self._execute_scoped_cow(dummy_delete, target_table, iceberg_tbl, where_exp, with_exp=with_exp)

        target_alias = target_node.alias_or_name
        join_cols = [iceberg_schema.find_column_name(fid) for fid in pk_fields]
        if _has_unfilterable_dml_cols(iceberg_schema, join_cols):
            dummy_delete = exp.Delete(this=target_node.copy(), where=where_exp.copy())
            return self._execute_full_cow(dummy_delete, target_table, iceberg_tbl, where_exp, with_exp=with_exp)
        scan_target = _qualify_dml_target_for_cte(target_node, target_table, with_exp)
        key_cap = self.max_single_key_rows if len(join_cols) == 1 else self.max_composite_rows
        select_exprs = [_qcol(col, table=target_alias) for col in join_cols]
        select_exp = _attach_with(
            exp.select(*select_exprs).distinct().from_(scan_target).where(where_exp.copy()).limit(key_cap + 1),
            with_exp,
        )

        try:
            deleted_df = self._query.build_select_relation(select_exp).to_arrow_table()
            if len(deleted_df) > 0:
                if self._exceeds_key_filter_cap(len(deleted_df), len(join_cols)):
                    self._query.clear_registered_tables()
                    dummy_delete = exp.Delete(this=target_node.copy(), where=where_exp.copy())
                    return self._execute_full_cow(dummy_delete, target_table, iceberg_tbl, where_exp, with_exp=with_exp)
                overwrite_filter = build_null_safe_match_filter(deleted_df, join_cols, deduplicated=True)
                self._txn.stage(target_table, StagedOperation(
                    action=DMLOperation.TRUNCATE,
                    table=target_table,
                    overwrite_filter=overwrite_filter,
                ))
                return -1
            return 0
        finally:
            self._query.clear_registered_tables()

    def _execute_keyed_update(
        self,
        update_exp: exp.Update,
        target_table: str,
        iceberg_tbl: PyIcebergTable,
        key_cols: t.List[str],
        where_exp: t.Optional[exp.Where] = None,
        update_assignments: t.Optional[t.Dict[str, exp.Expression]] = None,
        with_exp: t.Optional[exp.With] = None,
    ) -> int:
        """Streams an UPDATE keyed on `key_cols` and bails out early to full-CoW if unique keys exceed the filter cap."""
        target_node: exp.Table = update_exp.this
        target_alias = target_node.alias_or_name
        iceberg_schema = iceberg_tbl.schema()
        arrow_schema = iceberg_schema.as_arrow()
        target_columns = [field.name for field in iceberg_schema.fields]

        old_prefix = _make_internal_prefix(target_columns)
        old_key_cols = [f"{old_prefix}{c}" for c in key_cols]
        select_exprs = [
            _qalias(_qcol(c, table=target_alias), old_c)
            for c, old_c in zip(key_cols, old_key_cols)
        ]
        for col in target_columns:
            if update_assignments and col in update_assignments:
                select_exprs.append(_qalias(update_assignments[col].copy(), col))
            else:
                select_exprs.append(_qcol(col, table=target_alias))

        scan_target = _qualify_dml_target_for_cte(target_node, target_table, with_exp)
        select_exp = exp.select(*select_exprs).from_(scan_target)
        if where_exp:
            select_exp = select_exp.where(where_exp.copy())
        select_exp = _attach_with(select_exp, with_exp)

        try:
            reader = self._query.build_select_relation(select_exp).to_arrow_reader(self.batch_size)
            key_chunks: t.List[pa.Table] = []
            buffered_key_rows = 0
            with SpillableArrowBuffer(self._spill_threshold(), prefix="keyed_upd") as spill_buf:
                for batch in reader:
                    if batch.num_rows == 0:
                        continue
                    chunk_tbl = pa.Table.from_batches([batch])
                    chunk_keys = deduplicate_keys(
                        chunk_tbl.select(old_key_cols).rename_columns(key_cols),
                        key_cols,
                    )
                    key_chunks.append(chunk_keys)
                    buffered_key_rows += chunk_keys.num_rows
                    if self._exceeds_key_filter_cap(buffered_key_rows, len(key_cols)) or len(key_chunks) >= 32:
                        merged_keys = deduplicate_keys(
                            key_chunks[0] if len(key_chunks) == 1 else pa.concat_tables(key_chunks),
                            key_cols,
                        )
                        key_chunks = [merged_keys]
                        buffered_key_rows = merged_keys.num_rows
                        if self._exceeds_key_filter_cap(buffered_key_rows, len(key_cols)):
                            self._query.clear_registered_tables()
                            return self._execute_full_cow(
                                update_exp, target_table, iceberg_tbl, where_exp, update_assignments, with_exp=with_exp
                            )
                    spill_buf.append(chunk_tbl)

                if spill_buf.total_rows == 0 or not key_chunks:
                    return 0
                unique_old = (
                    key_chunks[0]
                    if len(key_chunks) == 1
                    else deduplicate_keys(pa.concat_tables(key_chunks), key_cols)
                )
                if self._exceeds_key_filter_cap(len(unique_old), len(key_cols)) or _has_inf_float32_keys(
                    iceberg_schema, unique_old, key_cols
                ):
                    self._query.clear_registered_tables()
                    return self._execute_full_cow(
                        update_exp, target_table, iceberg_tbl, where_exp, update_assignments, with_exp=with_exp
                    )
                overwrite_filter = build_null_safe_match_filter(unique_old, key_cols, deduplicated=True)
                self._query.clear_registered_tables()

                savepoint = self._txn.snapshot_table_state(target_table)
                written_rows = 0
                first_chunk = True
                try:
                    for result_chunk in spill_buf.iter_tables():
                        aligned_df = align_arrow_table_to_schema(
                            result_chunk.select(target_columns),
                            iceberg_tbl,
                            arrow_schema=arrow_schema,
                            iceberg_schema=iceberg_schema,
                        )
                        if aligned_df.num_rows == 0:
                            continue
                        written_rows += aligned_df.num_rows
                        self._txn.stage(target_table, StagedOperation(
                            action=DMLOperation.OVERWRITE if first_chunk else DMLOperation.APPEND,
                            table=target_table,
                            data=aligned_df,
                            overwrite_filter=overwrite_filter if first_chunk else ALWAYS_TRUE,
                        ))
                        first_chunk = False
                except Exception:
                    self._txn.restore_table_state(target_table, savepoint)
                    raise
                return written_rows
        finally:
            self._query.clear_registered_tables()

    def _execute_scoped_cow(
        self,
        parsed_exp: t.Union[exp.Update, exp.Delete],
        target_table: str,
        iceberg_tbl: PyIcebergTable,
        where_exp: t.Optional[exp.Where] = None,
        update_assignments: t.Optional[t.Dict[str, exp.Expression]] = None,
        with_exp: t.Optional[exp.With] = None,
    ) -> int:
        """
        Single-scan fallback for UPDATE and DELETE on tables without Primary Keys
        when the WHERE clause cannot be pushed as a native Iceberg filter.
        """
        target_node: exp.Table = parsed_exp.this
        target_alias = target_node.alias_or_name
        iceberg_schema = iceberg_tbl.schema()
        schema_fields = iceberg_schema.fields
        target_columns = [field.name for field in schema_fields]
        has_nested_cols = any(isinstance(f.field_type, (ListType, MapType, StructType)) for f in schema_fields)

        # Complex nested columns, UUID columns, or dotted column names cannot be pushed as PyIceberg row filters -> full-table CoW
        if has_nested_cols or _has_unfilterable_dml_cols(iceberg_schema, target_columns):
            return self._execute_full_cow(
                parsed_exp, target_table, iceberg_tbl, where_exp, update_assignments, with_exp=with_exp
            )

        if not isinstance(parsed_exp, exp.Delete):
            return self._execute_keyed_update(
                parsed_exp,
                target_table,
                iceberg_tbl,
                target_columns,
                where_exp=where_exp,
                update_assignments=update_assignments,
                with_exp=with_exp,
            )

        scan_target = _qualify_dml_target_for_cte(target_node, target_table, with_exp)
        try:
            key_cap = self.max_single_key_rows if len(target_columns) == 1 else self.max_composite_rows
            select_keys = (
                exp.select(*[_qcol(c, table=target_alias) for c in target_columns])
                .distinct()
                .from_(scan_target)
            )
            if where_exp:
                select_keys = select_keys.where(where_exp.copy())
            select_keys = _attach_with(select_keys.limit(key_cap + 1), with_exp)

            matched_df = self._query.build_select_relation(select_keys).to_arrow_table()
            self._query.clear_registered_tables()

            if len(matched_df) == 0:
                return 0
            if self._exceeds_key_filter_cap(len(matched_df), len(target_columns)) or _has_inf_float32_keys(
                iceberg_schema, matched_df, target_columns
            ):
                return self._execute_full_cow(
                    parsed_exp, target_table, iceberg_tbl, where_exp, update_assignments, with_exp=with_exp
                )

            overwrite_filter = build_null_safe_match_filter(matched_df, target_columns, deduplicated=True)
            self._txn.stage(target_table, StagedOperation(
                action=DMLOperation.TRUNCATE,
                table=target_table,
                overwrite_filter=overwrite_filter,
            ))
            return -1
        finally:
            self._query.clear_registered_tables()

    def _execute_full_cow(
        self,
        parsed_exp: t.Union[exp.Update, exp.Delete],
        target_table: str,
        iceberg_tbl: PyIcebergTable,
        where_exp: t.Optional[exp.Where] = None,
        update_assignments: t.Optional[t.Dict[str, exp.Expression]] = None,
        with_exp: t.Optional[exp.With] = None,
    ) -> int:
        """Full-table CoW fallback for keyless tables with nested types or large blast radii."""
        target_node: exp.Table = parsed_exp.this
        target_alias = target_node.alias_or_name
        scan_target = _qualify_dml_target_for_cte(target_node, target_table, with_exp)
        iceberg_schema = iceberg_tbl.schema()
        arrow_schema = iceberg_schema.as_arrow()
        target_columns = [field.name for field in iceberg_schema.fields]

        match_col: t.Optional[str] = None
        if isinstance(parsed_exp, exp.Delete):
            if where_exp is not None:
                match_col = _make_internal_col(target_columns, "__iceberg_del_match")
                inner_select = exp.select(
                    *[_qcol(c, table=target_alias) for c in target_columns],
                    _qalias(_is_true(t.cast("exp.Condition", where_exp.this)), match_col),
                ).from_(scan_target)
                inner_subq = exp.Subquery(
                    this=inner_select,
                    alias=exp.TableAlias(this=exp.Identifier(this=target_alias, quoted=True)),
                )
                full_query = exp.select(
                    _qcol(match_col, table=target_alias),
                    *[_qcol(c, table=target_alias) for c in target_columns],
                ).from_(inner_subq)
            else:
                full_query = exp.select(*[_qcol(c, table=target_alias) for c in target_columns]).from_(scan_target)
        else:
            if where_exp is not None and update_assignments:
                match_col = _make_internal_col(target_columns, "__iceberg_upd_match")
                inner_select = exp.select(
                    *[_qcol(c, table=target_alias) for c in target_columns],
                    _qalias(_is_true(t.cast("exp.Condition", where_exp.this)), match_col),
                ).from_(scan_target)
                ta_lower = target_alias.lower()
                orig_db_lower = (target_node.db or "").lower()
                orig_cat_lower = (target_node.catalog or "").lower()
                has_explicit_alias = bool(target_node.alias)
                has_inner_collision = any(
                    rel.alias_or_name.lower() == ta_lower
                    for rhs_expr in update_assignments.values()
                    for rel in rhs_expr.find_all(exp.Table, exp.Subquery)
                )
                outer_alias = f"__upd_outer_{uuid.uuid4().hex[:12]}" if has_inner_collision else target_alias
                inner_subq = exp.Subquery(
                    this=inner_select,
                    alias=exp.TableAlias(this=exp.Identifier(this=outer_alias, quoted=True)),
                )
                select_exprs: t.List[exp.Expression] = [_qcol(match_col, table=outer_alias)]
                for col in target_columns:
                    if col in update_assignments:
                        rhs = update_assignments[col].copy()
                        _strip_target_qualifiers(
                            rhs,
                            ta_lower,
                            orig_db_lower,
                            orig_cat_lower,
                            new_alias=outer_alias if has_inner_collision else None,
                            has_explicit_alias=has_explicit_alias,
                        )
                        case_node = (
                            exp.Case()
                            .when(_qcol(match_col, table=outer_alias), rhs)
                            .else_(_qcol(col, table=outer_alias))
                        )
                        select_exprs.append(_qalias(case_node, col))
                    else:
                        select_exprs.append(_qcol(col, table=outer_alias))
                full_query = exp.select(*select_exprs).from_(inner_subq)
            else:
                select_exprs = []
                for col in target_columns:
                    if update_assignments and col in update_assignments:
                        select_exprs.append(_qalias(update_assignments[col].copy(), col))
                    else:
                        select_exprs.append(_qcol(col, table=target_alias))
                full_query = exp.select(*select_exprs).from_(scan_target)

        full_query = _attach_with(full_query, with_exp)

        savepoint = self._txn.snapshot_table_state(target_table)
        defer_buf: t.Optional[SpillableArrowBuffer] = None
        try:
            widened_rhs_map: t.Dict[str, str] = {}
            if not isinstance(parsed_exp, exp.Delete) and where_exp is not None and update_assignments:
                exact_assigned_cols = [
                    col
                    for col in update_assignments
                    if (fidx := arrow_schema.get_field_index(col)) >= 0
                    and _exact_sql_type_for_arrow(arrow_schema.field(fidx).type) is not None
                ]
                if exact_assigned_cols:
                    probe_schema = self._query.build_select_relation(full_query, schema_only=True).to_arrow_reader(1).schema
                    widened_cols = _has_lossy_fused_case_widening(
                        probe_schema, arrow_schema, exact_assigned_cols
                    )
                    self._query.clear_registered_tables()
                    if widened_cols:
                        used_names = list(target_columns)
                        new_projs: t.List[exp.Expression] = []
                        extra_projs: t.List[exp.Expression] = []
                        widened_set = set(widened_cols)
                        for proj in full_query.expressions:
                            if isinstance(proj, exp.Alias) and proj.alias in widened_set:
                                case_expr = proj.this
                                if isinstance(case_expr, exp.Case) and case_expr.args.get("ifs"):
                                    when_node = case_expr.args["ifs"][0]
                                    rhs_only = (
                                        exp.Case()
                                        .when(when_node.this.copy(), when_node.args["true"].copy())
                                        .else_(exp.Null())
                                    )
                                    rhs_name = _make_internal_col(used_names, f"__iceberg_rhs_{proj.alias}")
                                    used_names.append(rhs_name)
                                    widened_rhs_map[proj.alias] = rhs_name
                                    orig_ref = case_expr.args.get("default")
                                    new_projs.append(
                                        _qalias(orig_ref.copy(), proj.alias)
                                        if orig_ref is not None
                                        else _qcol(proj.alias, table=outer_alias)
                                    )
                                    extra_projs.append(_qalias(rhs_only, rhs_name))
                                    continue
                            new_projs.append(proj)
                        full_query.set("expressions", new_projs + extra_projs)
            rel = self._query.build_select_relation(full_query)
            reader = rel.to_arrow_reader(self.batch_size)
            first_chunk = True
            has_data = False
            written_rows = 0
            matched_rows = 0
            is_delete = isinstance(parsed_exp, exp.Delete)

            def _flush_deferred() -> None:
                nonlocal defer_buf, first_chunk
                if defer_buf is None:
                    return
                defer_buf.finalize()
                if defer_buf.total_rows > 0:
                    if defer_buf.spilled:
                        self._txn.stage(target_table, StagedOperation(
                            action=DMLOperation.OVERWRITE,
                            table=target_table,
                            data_buffer=defer_buf,
                            overwrite_filter=ALWAYS_TRUE,
                        ))
                        defer_buf = None
                    else:
                        buf_tbl = defer_buf.to_table()
                        defer_buf.close()
                        defer_buf = None
                        if buf_tbl is not None and buf_tbl.num_rows > 0:
                            self._txn.stage(target_table, StagedOperation(
                                action=DMLOperation.OVERWRITE,
                                table=target_table,
                                data=buf_tbl,
                                overwrite_filter=ALWAYS_TRUE,
                            ))
                    first_chunk = False
                else:
                    defer_buf.close()
                    defer_buf = None

            for batch in reader:
                if batch.num_rows == 0:
                    continue
                batch_tbl = pa.Table.from_batches([batch])
                if match_col is not None:
                    match_arr = batch_tbl.column(match_col)
                    matched_rows += int(pc.sum(match_arr).as_py() or 0)
                    if widened_rhs_map:
                        match_comb = match_arr.combine_chunks()
                        for wcol, rhs_name in widened_rhs_map.items():
                            cidx = batch_tbl.schema.get_field_index(wcol)
                            target_dt = arrow_schema.field(arrow_schema.get_field_index(wcol)).type
                            orig_arr = batch_tbl.column(cidx).combine_chunks()
                            if orig_arr.type != target_dt:
                                orig_arr = cast_array_to_type(orig_arr, target_dt)
                            cast_rhs = cast_array_to_type(batch_tbl.column(rhs_name).combine_chunks(), target_dt)
                            merged_arr = pc.if_else(match_comb, cast_rhs, orig_arr)
                            batch_tbl = batch_tbl.set_column(cidx, batch_tbl.schema.field(cidx).with_type(target_dt), merged_arr)
                        batch_tbl = batch_tbl.drop(list(widened_rhs_map.values()))
                    if is_delete:
                        batch_tbl = batch_tbl.filter(pc.invert(match_arr)).drop([match_col])
                        if batch_tbl.num_rows == 0:
                            continue
                    else:
                        batch_tbl = batch_tbl.drop([match_col])
                has_data = True
                aligned_chunk = align_arrow_table_to_schema(
                    batch_tbl, iceberg_tbl, arrow_schema=arrow_schema, iceberg_schema=iceberg_schema
                )
                written_rows += aligned_chunk.num_rows
                if match_col is not None and matched_rows == 0:
                    if defer_buf is None:
                        defer_buf = SpillableArrowBuffer(self._spill_threshold(), prefix="cow_defer")
                    if aligned_chunk.num_rows > 0:
                        defer_buf.append(aligned_chunk)
                    continue
                if defer_buf is not None:
                    _flush_deferred()
                self._txn.stage(target_table, StagedOperation(
                    action=DMLOperation.OVERWRITE if first_chunk else DMLOperation.APPEND,
                    table=target_table,
                    data=aligned_chunk,
                    overwrite_filter=ALWAYS_TRUE,
                ))
                first_chunk = False
            if match_col is not None and matched_rows == 0:
                return 0
            if defer_buf is not None:
                _flush_deferred()
            if not has_data:
                self._txn.stage(target_table, StagedOperation(
                    action=DMLOperation.TRUNCATE,
                    table=target_table,
                    overwrite_filter=ALWAYS_TRUE,
                ))
            if isinstance(parsed_exp, exp.Update):
                return matched_rows if where_exp is not None else written_rows
            return matched_rows if where_exp is not None else -1
        except Exception:
            self._txn.restore_table_state(target_table, savepoint)
            raise
        finally:
            if defer_buf is not None:
                defer_buf.close()
            self._query.clear_registered_tables()

    def execute_update(
        self,
        update_exp: exp.Update,
        target_table: t.Optional[str] = None,
        iceberg_tbl: t.Optional[PyIcebergTable] = None,
    ) -> int:
        if update_exp.args.get("from_") or update_exp.args.get("from") or update_exp.args.get("joins"):
            raise NotImplementedError("UPDATE ... FROM / JOIN is not supported; use MERGE INTO instead.")

        target_table, iceberg_tbl = self._resolve_target_table(
            update_exp.this, target_table=target_table, iceberg_tbl=iceberg_tbl
        )

        target_node: exp.Table = update_exp.this
        target_alias = target_node.alias_or_name
        where_exp = update_exp.args.get("where")
        with_exp = update_exp.args.get("with_")
        iceberg_schema = iceberg_tbl.schema()
        arrow_schema = iceberg_schema.as_arrow()
        target_columns = [field.name for field in iceberg_schema.fields]

        target_col_set = SQLIdentifierSet(target_columns)
        update_assignments: t.Dict[str, exp.Expression] = {}
        assignment: exp.EQ
        for assignment in update_exp.expressions:
            col = _resolve_assignment_target(
                assignment.this,
                target_alias,
                target_col_set,
                target_table,
                self.dialect,
                target_node=target_node,
            )
            if _is_default_expr(assignment.expression, target_col_set):
                update_assignments[col] = _default_expr_for_col(iceberg_tbl, col, iceberg_schema=iceberg_schema)
            else:
                update_assignments[col] = assignment.expression

        # Fast path 1: unconditional UPDATE (no WHERE)
        if where_exp is None:
            return self._execute_full_cow(
                update_exp, target_table, iceberg_tbl, None, update_assignments, with_exp=with_exp
            )

        # Fast path 2: native Iceberg filter pushdown (keeps FLOAT/DOUBLE pushdown fast, streams batches)
        native_filter = try_native_iceberg_filter(
            where_exp,
            target_alias,
            iceberg_tbl,
            self.dialect,
            target_qualifiers=_target_qualifiers_for(target_node),
        )
        if native_filter is not None:
            float_cols = {
                f.name.lower() for f in iceberg_schema.fields
                if isinstance(f.field_type, (FloatType, DoubleType))
            }
            if not has_unsafe_negated_float_pred(where_exp.this, float_cols):
                select_exprs = [
                    _qalias(update_assignments[col].copy(), col)
                    if col in update_assignments
                    else _qcol(col, table=target_alias)
                    for col in target_columns
                ]
                scan_target = _qualify_dml_target_for_cte(target_node, target_table, with_exp)
                select_exp = _attach_with(
                    exp.select(*select_exprs).from_(scan_target).where(where_exp.this.copy()),
                    with_exp,
                )
                savepoint = self._txn.snapshot_table_state(target_table)
                try:
                    reader = self._query.build_select_relation(select_exp).to_arrow_reader(self.batch_size)
                    first_chunk = True
                    updated_rows = 0
                    for batch in reader:
                        if batch.num_rows == 0:
                            continue
                        aligned_df = align_arrow_table_to_schema(
                            pa.Table.from_batches([batch]),
                            iceberg_tbl,
                            arrow_schema=arrow_schema,
                            iceberg_schema=iceberg_schema,
                        )
                        if aligned_df.num_rows == 0:
                            continue
                        updated_rows += aligned_df.num_rows
                        self._txn.stage(target_table, StagedOperation(
                            action=DMLOperation.OVERWRITE if first_chunk else DMLOperation.APPEND,
                            table=target_table,
                            data=aligned_df,
                            overwrite_filter=native_filter if first_chunk else ALWAYS_TRUE,
                        ))
                        first_chunk = False
                    return updated_rows
                except Exception:
                    self._txn.restore_table_state(target_table, savepoint)
                    raise
                finally:
                    self._query.clear_registered_tables()

        pk_fields = iceberg_schema.identifier_field_ids
        if not pk_fields:
            return self._execute_scoped_cow(
                update_exp, target_table, iceberg_tbl, where_exp, update_assignments, with_exp=with_exp
            )

        join_cols = [iceberg_schema.find_column_name(fid) for fid in pk_fields]
        if _has_unfilterable_dml_cols(iceberg_schema, join_cols):
            return self._execute_full_cow(
                update_exp, target_table, iceberg_tbl, where_exp, update_assignments, with_exp=with_exp
            )
        return self._execute_keyed_update(
            update_exp,
            target_table,
            iceberg_tbl,
            join_cols,
            where_exp=where_exp,
            update_assignments=update_assignments,
            with_exp=with_exp,
        )

    def execute_truncate(
        self,
        parsed_exp: exp.TruncateTable,
        target_table: str,
        iceberg_tbl: PyIcebergTable,
        target_node: exp.Table,
    ) -> int:
        partition_exp = parsed_exp.args.get("partition")
        if not isinstance(partition_exp, exp.Partition):
            self._txn.stage(target_table, StagedOperation(action=DMLOperation.TRUNCATE, table=target_table))
            return -1

        if not partition_exp.expressions:
            raise ValueError("TRUNCATE TABLE ... PARTITION (...) requires at least one static partition predicate.")

        spec = iceberg_tbl.spec()
        if spec.is_unpartitioned():
            raise ValueError(f"Cannot truncate partition on unpartitioned table '{target_table}'.")

        iceberg_schema = iceberg_tbl.schema()
        part_source_cols = set()
        for pf in spec.fields:
            col_name = iceberg_schema.find_column_name(pf.source_id)
            if col_name is not None:
                part_source_cols.add(col_name.lower())

        static_partition_exprs: t.Dict[str, exp.Expression] = {}
        for p_expr in partition_exp.expressions:
            if (
                isinstance(p_expr, exp.EQ)
                and isinstance(p_expr.this, (exp.Column, exp.Identifier))
                and not isinstance(p_expr.expression, exp.Column)
            ):
                p_col, p_val_expr = p_expr.this.name, p_expr.expression
            elif isinstance(p_expr, exp.Property) and "value" in p_expr.args:
                p_col, p_val_expr = p_expr.this.name, p_expr.args["value"]
            else:
                raise ValueError(
                    f"TRUNCATE TABLE ... PARTITION (...) requires static equality predicates, got: {p_expr.sql(self.dialect)}"
                )
            if p_col.lower() not in part_source_cols:
                raise ValueError(f"Unknown partition column '{p_col}' in TRUNCATE TABLE on '{target_table}'.")
            static_partition_exprs[p_col] = p_val_expr

        _, preds, static_sql_preds, has_non_native_static_part = _build_static_partition_filters(
            iceberg_schema, static_partition_exprs
        )
        if not has_non_native_static_part:
            filter_expr = _try_bind_static_partition_filter(iceberg_schema, preds)
            if filter_expr is not None:
                self._txn.stage(
                    target_table,
                    StagedOperation(action=DMLOperation.TRUNCATE, table=target_table, overwrite_filter=filter_expr),
                )
                return -1

        combined_sql_pred = (
            exp.and_(*static_sql_preds) if len(static_sql_preds) > 1 else static_sql_preds[0]
        )
        del_exp = exp.Delete(this=target_node.copy(), where=exp.Where(this=combined_sql_pred))
        self.execute_delete(del_exp, target_table=target_table, iceberg_tbl=iceberg_tbl)
        return -1

    def execute_delete(
        self,
        delete_exp: exp.Delete,
        target_table: t.Optional[str] = None,
        iceberg_tbl: t.Optional[PyIcebergTable] = None,
    ) -> int:
        if delete_exp.args.get("tables") or delete_exp.args.get("using") or delete_exp.args.get("joins"):
            raise NotImplementedError("DELETE ... USING / JOIN is not supported; use MERGE INTO or WHERE IN (SELECT ...) instead.")

        target_table, iceberg_tbl = self._resolve_target_table(
            delete_exp.this, target_table=target_table, iceberg_tbl=iceberg_tbl
        )

        where_exp = delete_exp.args.get("where")
        if not where_exp:
            self._txn.stage(target_table, StagedOperation(action=DMLOperation.TRUNCATE, table=target_table))
            self._query.clear_registered_tables()
            return -1

        target_node: exp.Table = delete_exp.this
        target_alias = target_node.alias_or_name

        native_filter = try_native_iceberg_filter(
            where_exp,
            target_alias,
            iceberg_tbl,
            self.dialect,
            target_qualifiers=_target_qualifiers_for(target_node),
        )
        if native_filter is not None:
            self._txn.stage(target_table, StagedOperation(
                action=DMLOperation.TRUNCATE,
                table=target_table,
                overwrite_filter=native_filter,
            ))
            return -1

        return self._execute_delete_by_condition(
            target_node, target_table, iceberg_tbl, where_exp, with_exp=delete_exp.args.get("with_")
        )

    def _normalize_merge_aliases_and_keys(
        self,
        merge_exp: exp.Merge,
    ) -> t.Tuple[
        str,
        str,
        exp.Condition,
        exp.Whens,
    ]:
        target_node: exp.Table = merge_exp.this
        target_alias = target_node.alias_or_name
        source_node: exp.Expression = merge_exp.args.get("using")
        source_alias = source_node.alias_or_name or f"__merge_src_{uuid.uuid4().hex[:8]}"
        on_condition: exp.Condition = merge_exp.args.get("on").copy()
        whens_exp: exp.Whens = merge_exp.args.get("whens").copy()

        ta_lower, sa_lower = target_alias.lower(), source_alias.lower()
        if ta_lower == sa_lower:
            # Handle colliding aliases/leaf names; explicitly aliased sides carry empty catalog/db qualifiers
            t_qual = (
                ("", "")
                if target_node.alias
                else ((target_node.catalog or "").lower(), (target_node.db or "").lower())
            )
            s_unaliased = isinstance(source_node, exp.Table) and not source_node.alias
            s_qual = (
                ("", "")
                if not s_unaliased
                else ((source_node.catalog or "").lower(), (source_node.db or "").lower())
            )
            if t_qual == s_qual:
                raise ValueError(
                    f"Ambiguous MERGE: target and source both resolve to alias '{target_alias}'. "
                    f"Please specify explicit aliases (e.g. 'MERGE INTO ... t USING ... s')."
                )
            t_quals = {t_qual}
            if not target_node.alias and t_qual[1]:
                t_quals.add(("", t_qual[1]))
            s_quals = {s_qual}
            if s_unaliased and s_qual[1]:
                s_quals.add(("", s_qual[1]))
            t_only = t_quals - s_quals
            s_only = s_quals - t_quals

            target_alias, source_alias = "__merge_tgt", "__merge_src"
            for expr_root in (on_condition, whens_exp):
                for col in expr_root.find_all(exp.Column):
                    if col.table and col.table.lower() == ta_lower:
                        if _is_column_shadowed_in_subquery(col, ta_lower, expr_root, qual_slot="table"):
                            continue
                        col_qual = ((col.catalog or "").lower(), (col.db or "").lower())
                        if col_qual in t_only:
                            col.set("table", exp.Identifier(this=target_alias, quoted=True))
                            col.args["db"] = None
                            col.args["catalog"] = None
                        elif col_qual in s_only:
                            col.set("table", exp.Identifier(this=source_alias, quoted=True))
                            col.args["db"] = None
                            col.args["catalog"] = None
                    elif col.db and col.db.lower() == ta_lower:
                        if _is_column_shadowed_in_subquery(col, ta_lower, expr_root, qual_slot="db"):
                            continue
                        col_qual = ("", (col.catalog or "").lower())
                        if col_qual in t_only:
                            col.set("db", exp.Identifier(this=target_alias, quoted=True))
                            col.args["catalog"] = None
                        elif col_qual in s_only:
                            col.set("db", exp.Identifier(this=source_alias, quoted=True))
                            col.args["catalog"] = None
                    elif col.catalog and col.catalog.lower() == ta_lower:
                        if _is_column_shadowed_in_subquery(col, ta_lower, expr_root, qual_slot="catalog"):
                            continue
                        col_qual = ("", "")
                        if col_qual in t_only:
                            col.set("catalog", exp.Identifier(this=target_alias, quoted=True))
                        elif col_qual in s_only:
                            col.set("catalog", exp.Identifier(this=source_alias, quoted=True))
        else:
            # Strip matching db/catalog from ON and WHEN/UPDATE/INSERT clauses without corrupting inner subqueries
            t_db = "" if target_node.alias else (target_node.db or "").lower()
            t_cat = "" if target_node.alias else (target_node.catalog or "").lower()
            s_unaliased = isinstance(source_node, exp.Table) and not source_node.alias
            s_db = (source_node.db or "").lower() if s_unaliased else ""
            s_cat = (source_node.catalog or "").lower() if s_unaliased else ""

            # If an inner subquery binds the same leaf/alias as target or source (e.g. `FROM other_db.t`
            # when target is `db.t`), rename our outer relation to an internal alias so correlated
            # outer refs remain unambiguous under DuckDB scoping.
            t_conflict = False
            s_conflict = False
            for expr_root in (on_condition, whens_exp):
                for inner_sel in expr_root.find_all(exp.Select):
                    from_exp = inner_sel.args.get("from_") or inner_sel.args.get("from")
                    srcs: t.List[exp.Expression] = [from_exp.this] if isinstance(from_exp, exp.From) else []
                    srcs.extend(j.this for j in (inner_sel.args.get("joins") or []))
                    for src in srcs:
                        if src.alias_or_name.lower() == ta_lower:
                            t_conflict = True
                        if src.alias_or_name.lower() == sa_lower:
                            s_conflict = True
            if t_conflict:
                target_alias = "__merge_tgt"
            if s_conflict:
                source_alias = "__merge_src"

            t_quals: t.Set[t.Tuple[str, str]] = {("", "")}
            if t_db:
                t_quals.add(("", t_db))
            if t_cat and t_db:
                t_quals.add((t_cat, t_db))

            s_quals: t.Set[t.Tuple[str, str]] = {("", "")}
            if s_db:
                s_quals.add(("", s_db))
            if s_cat and s_db:
                s_quals.add((s_cat, s_db))

            for expr_root in (on_condition, whens_exp):
                for col in expr_root.find_all(exp.Column):
                    col_qual = ((col.catalog or "").lower(), (col.db or "").lower())
                    if col.table and col.table.lower() == ta_lower:
                        if not _is_column_shadowed_in_subquery(col, ta_lower, expr_root, qual_slot="table") and col_qual in t_quals:
                            if t_conflict:
                                col.set("table", exp.Identifier(this=target_alias, quoted=True))
                            col.args["db"] = None
                            col.args["catalog"] = None
                    elif col.table and col.table.lower() == sa_lower:
                        if not _is_column_shadowed_in_subquery(col, sa_lower, expr_root, qual_slot="table") and col_qual in s_quals:
                            if s_conflict:
                                col.set("table", exp.Identifier(this=source_alias, quoted=True))
                            col.args["db"] = None
                            col.args["catalog"] = None
                    elif col.db and col.db.lower() == ta_lower and (not col.catalog or (t_db and col.catalog.lower() == t_db)):
                        if not _is_column_shadowed_in_subquery(col, ta_lower, expr_root, qual_slot="db"):
                            if t_conflict:
                                col.set("db", exp.Identifier(this=target_alias, quoted=True))
                            col.args["catalog"] = None
                    elif col.db and col.db.lower() == sa_lower and (not col.catalog or (s_db and col.catalog.lower() == s_db)):
                        if not _is_column_shadowed_in_subquery(col, sa_lower, expr_root, qual_slot="db"):
                            if s_conflict:
                                col.set("db", exp.Identifier(this=source_alias, quoted=True))
                            col.args["catalog"] = None
                    elif col.catalog and col.catalog.lower() == ta_lower and not t_cat:
                        if not _is_column_shadowed_in_subquery(col, ta_lower, expr_root, qual_slot="catalog"):
                            col.args["catalog"] = exp.Identifier(this=target_alias, quoted=True)
                    elif col.catalog and col.catalog.lower() == sa_lower and not s_cat:
                        if not _is_column_shadowed_in_subquery(col, sa_lower, expr_root, qual_slot="catalog"):
                            col.args["catalog"] = exp.Identifier(this=source_alias, quoted=True)

        return target_alias, source_alias, on_condition, whens_exp

    @staticmethod
    def _extract_merge_join_keys(
        on_condition: exp.Condition,
        target_alias: str,
        source_alias: str,
        target_table: str,
        iceberg_schema: t.Any,
        target_col_set: SQLIdentifierSet,
        source_col_set: SQLIdentifierSet,
    ) -> t.Tuple[t.List[t.Tuple[str, str]], bool, t.List[str], t.Set[str]]:
        ta_lower, sa_lower = target_alias.lower(), source_alias.lower()
        # Only extract cross-table equality keys from top-level AND conjuncts (never from OR / NOT or same-table filters)
        join_pairs: t.List[t.Tuple[str, str]] = []
        seen_target_cols: t.Set[str] = set()
        null_safe_target_cols: t.Set[str] = set()
        for node in IcebergSQLParser.flatten_and_conjuncts(on_condition):
            if not isinstance(node, (exp.EQ, exp.NullSafeEQ)):
                continue
            is_null_safe = isinstance(node, exp.NullSafeEQ)
            left_col = IcebergSQLParser.unwrap_parens(node.left)
            right_col = IcebergSQLParser.unwrap_parens(node.right)
            if (
                isinstance(left_col, exp.Column)
                and isinstance(right_col, exp.Column)
                and not left_col.db
                and not left_col.catalog
                and not right_col.db
                and not right_col.catalog
            ):
                lt = left_col.table.lower() if left_col.table else ""
                rt = right_col.table.lower() if right_col.table else ""
                pair: t.Optional[t.Tuple[str, str]] = None
                if lt == ta_lower and rt == sa_lower:
                    if left_col.name in target_col_set and right_col.name in source_col_set:
                        pair = (left_col.name, right_col.name)
                elif lt == ta_lower and not rt:
                    if left_col.name in target_col_set and right_col.name in source_col_set and right_col.name not in target_col_set:
                        pair = (left_col.name, right_col.name)
                elif not lt and rt == sa_lower:
                    if right_col.name in source_col_set and left_col.name in target_col_set and left_col.name not in source_col_set:
                        pair = (left_col.name, right_col.name)
                elif rt == ta_lower and lt == sa_lower:
                    if right_col.name in target_col_set and left_col.name in source_col_set:
                        pair = (right_col.name, left_col.name)
                elif rt == ta_lower and not lt:
                    if right_col.name in target_col_set and left_col.name in source_col_set and left_col.name not in target_col_set:
                        pair = (right_col.name, left_col.name)
                elif not rt and lt == sa_lower:
                    if left_col.name in source_col_set and right_col.name in target_col_set and right_col.name not in source_col_set:
                        pair = (right_col.name, left_col.name)
                elif not lt and not rt:
                    if (
                        left_col.name in target_col_set
                        and left_col.name not in source_col_set
                        and right_col.name in source_col_set
                        and right_col.name not in target_col_set
                    ):
                        pair = (left_col.name, right_col.name)
                    elif (
                        right_col.name in target_col_set
                        and right_col.name not in source_col_set
                        and left_col.name in source_col_set
                        and left_col.name not in target_col_set
                    ):
                        pair = (right_col.name, left_col.name)
                if pair:
                    t_low = pair[0].lower()
                    if t_low not in seen_target_cols:
                        seen_target_cols.add(t_low)
                        join_pairs.append(pair)
                    if is_null_safe:
                        null_safe_target_cols.add(t_low)

        has_and_join_keys = bool(join_pairs)
        # Find explicit row-level identifier (like Primary Key), normalizing nested fields to top-level struct cols
        pk_cols: t.List[str] = []
        seen_pk_cols: t.Set[str] = SQLIdentifierSet()
        for fid in iceberg_schema.identifier_field_ids:
            col = iceberg_schema.find_column_name(fid)
            if col is None:
                continue
            top_col = col.split(".", 1)[0] if "." in col else col
            if top_col not in seen_pk_cols:
                seen_pk_cols.add(top_col)
                pk_cols.append(top_col)
        if not join_pairs:
            join_pairs = [(c, c) for c in pk_cols]

        if not join_pairs:
            raise ValueError(
                f"Cannot execute MERGE INTO '{target_table}'. "
                f"Target table has no Primary Key identifier fields, and no top-level equality join keys (e.g. 't.id = s.id') were found in the ON clause."
            )

        return join_pairs, has_and_join_keys, pk_cols, null_safe_target_cols

    def _stage_merge_full_cow(
        self,
        target_table: str,
        iceberg_tbl: PyIcebergTable,
        iceberg_schema: t.Any,
        arrow_schema: pa.Schema,
        target_columns: t.List[str],
        target_temp_table: str,
        target_row_filter: t.Optional[BooleanExpression],
        all_keys_tbl: pa.Table,
        overwrite_key_cols: t.List[str],
        write_buffers: t.Sequence[SpillableArrowBuffer],
    ) -> None:
        full_target_tmp = target_temp_table
        if target_row_filter is not None:
            full_target_tmp = f"__mfull_{uuid.uuid4().hex}"
            self._query.register_single_table(origin_table=target_table, temp_table=full_target_tmp, materialize=False)
        keys_tmp = f"__mkeys_full_{uuid.uuid4().hex}"
        self._query.register_temp_table(keys_tmp, all_keys_tbl)
        anti_on = exp.and_(*[
            exp.NullSafeEQ(this=_qcol(c, table="t"), expression=_qcol(c, table="k"))
            for c in overwrite_key_cols
        ])
        untouched_query = (
            exp.select(*[_qcol(c, table="t") for c in target_columns])
            .from_(_qtable(full_target_tmp, alias="t"))
            .join(exp.Join(this=_qtable(keys_tmp, alias="k"), on=anti_on, kind="ANTI"))
        )
        untouched_reader = self._query.conn.sql(untouched_query.sql(IcebergDuckDB)).to_arrow_reader(self.batch_size)

        savepoint = self._txn.snapshot_table_state(target_table)
        try:
            first_chunk = True
            has_data = False
            for batch in untouched_reader:
                if batch.num_rows == 0:
                    continue
                has_data = True
                aligned = align_arrow_table_to_schema(
                    pa.Table.from_batches([batch]),
                    iceberg_tbl,
                    arrow_schema=arrow_schema,
                    iceberg_schema=iceberg_schema,
                )
                self._txn.stage(target_table, StagedOperation(
                    action=DMLOperation.OVERWRITE if first_chunk else DMLOperation.APPEND,
                    table=target_table,
                    data=aligned,
                    overwrite_filter=ALWAYS_TRUE,
                ))
                first_chunk = False

            for buf in write_buffers:
                for tbl_chunk in buf.iter_tables():
                    if tbl_chunk.num_rows == 0:
                        continue
                    has_data = True
                    self._txn.stage(target_table, StagedOperation(
                        action=DMLOperation.OVERWRITE if first_chunk else DMLOperation.APPEND,
                        table=target_table,
                        data=tbl_chunk,
                        overwrite_filter=ALWAYS_TRUE,
                    ))
                    first_chunk = False

            if not has_data:
                self._txn.stage(target_table, StagedOperation(
                    action=DMLOperation.TRUNCATE,
                    table=target_table,
                    overwrite_filter=ALWAYS_TRUE,
                ))
        except Exception:
            self._txn.restore_table_state(target_table, savepoint)
            raise

    def _register_merge_source(
        self,
        merge_exp: exp.Merge,
        source_node: exp.Expression,
        df: t.Optional[DataFrame],
        source_temp_table: str,
    ) -> t.Tuple[pa.Schema, bool]:
        if df is not None:
            source_df = pa.Table.from_pandas(df, preserve_index=False)
            self._query.register_temp_table(source_temp_table, source_df)
            return source_df.schema, source_df.num_rows > 0

        source_query = exp.select("*").from_(source_node.copy())
        if merge_exp.args.get("with_"):
            source_query.set("with_", merge_exp.args["with_"].copy())
        rel = self._query.build_select_relation(source_query)
        reader = rel.to_arrow_reader(self.batch_size)
        source_schema = reader.schema
        self._query.register_batch_stream(source_temp_table, source_schema, reader)
        self._query.clear_registered_tables(exclude=(source_temp_table,))
        qsrc = source_temp_table.replace('"', '""')
        has_rows = self._query.conn.execute(f'SELECT 1 FROM "{qsrc}" LIMIT 1').fetchone() is not None
        return source_schema, has_rows

    def _build_merge_target_pushdown_filter(
        self,
        iceberg_schema: t.Any,
        source_schema: pa.Schema,
        source_temp_table: str,
        resolved_target_join_cols: t.List[str],
        resolved_source_join_cols: t.List[str],
        has_and_join_keys: bool,
        not_matched_by_source_exists: bool,
        null_safe_target_cols: t.Optional[t.Set[str]] = None,
    ) -> t.Optional[BooleanExpression]:
        if not_matched_by_source_exists or not has_and_join_keys:
            return None
        has_unpushable_target_col = any(
            (
                isinstance(
                    (f := iceberg_schema.find_field(c, case_sensitive=False)).field_type,
                    (TimestamptzType, UUIDType, StructType, ListType, MapType),
                )
                or "." in f.name
            )
            for c in resolved_target_join_cols
        )
        has_unpushable_source_col = any(
            pa.types.is_timestamp((dt := source_schema.field(sc).type)) and dt.tz is not None
            for sc in resolved_source_join_cols
        )
        if has_unpushable_target_col or has_unpushable_source_col:
            return None
        num_cols = len(resolved_target_join_cols)
        cap = self.max_single_key_rows if num_cols == 1 else self.max_composite_rows
        sel_cols: t.List[exp.Expression] = []
        for tc, sc in zip(resolved_target_join_cols, resolved_source_join_cols):
            tgt_type = iceberg_schema.find_field(tc, case_sensitive=False).field_type
            src_dt = source_schema.field(sc).type
            if isinstance(tgt_type, DecimalType) and pa.types.is_floating(src_dt):
                return None
            if isinstance(tgt_type, (IntegerType, LongType, FloatType, DoubleType, DecimalType)) and not (
                pa.types.is_integer(src_dt) or pa.types.is_floating(src_dt) or pa.types.is_decimal(src_dt)
            ):
                return None
            if isinstance(tgt_type, FloatType) and (pa.types.is_integer(src_dt) or pa.types.is_decimal(src_dt)):
                src_expr: exp.Expression = exp.Cast(this=_qcol(sc), to=exp.DataType.build("FLOAT"))
            elif isinstance(tgt_type, DoubleType) and (pa.types.is_integer(src_dt) or pa.types.is_decimal(src_dt)):
                src_expr = exp.Cast(this=_qcol(sc), to=exp.DataType.build("DOUBLE"))
            else:
                src_expr = _qcol(sc)
            sel_cols.append(_qalias(src_expr, tc))
        # SQL '=' never matches NULLs; drop rows with any NULL on non-null-safe join keys before pushdown
        ns_cols = null_safe_target_cols or set()
        non_null_preds = [
            exp.Not(this=exp.Is(this=_qcol(sc), expression=exp.Null()))
            for tc, sc in zip(resolved_target_join_cols, resolved_source_join_cols)
            if tc.lower() not in ns_cols
        ]
        sel_keys = exp.select(*sel_cols).distinct().from_(_qtable(source_temp_table))
        if non_null_preds:
            sel_keys = sel_keys.where(exp.and_(*non_null_preds) if len(non_null_preds) > 1 else non_null_preds[0])
        sel_keys = sel_keys.limit(cap + 1)
        unique_src_keys = self._query.conn.sql(sel_keys.sql(IcebergDuckDB)).to_arrow_table()
        if len(unique_src_keys) == 0:
            return AlwaysFalse()
        if self._exceeds_key_filter_cap(len(unique_src_keys), num_cols):
            return None
        has_non_finite_join_key = any(
            pa.types.is_floating(unique_src_keys.schema.field(c).type)
            and (
                bool(pc.any(pc.is_nan(unique_src_keys.column(c))).as_py())
                or bool(pc.any(pc.is_inf(unique_src_keys.column(c))).as_py())
            )
            for c in resolved_target_join_cols
        )
        if not has_non_finite_join_key and not _has_inf_float32_keys(
            iceberg_schema, unique_src_keys, resolved_target_join_cols
        ):
            filt = build_null_safe_match_filter(unique_src_keys, resolved_target_join_cols, deduplicated=True)
            if filt is not None:
                try:
                    bind_iceberg_expr(iceberg_schema, filt, case_sensitive=False)
                except Exception:
                    return None
            return filt
        return None

    def _prepare_merge_target_temp(
        self,
        target_table: str,
        target_temp_table: str,
        target_row_filter: t.Optional[BooleanExpression],
        single_insert_only: bool,
        pk_cols: t.List[str],
        has_matched_mutating: bool,
        overwrite_key_cols: t.List[str],
        rid_col: str,
    ) -> t.Tuple[bool, int]:
        target_arrow = self._query.register_single_table(
            origin_table=target_table,
            temp_table=target_temp_table,
            condition=target_row_filter,
            materialize=bool(has_matched_mutating),
        )
        track_rids = False
        if not pk_cols and not single_insert_only:
            dup_check_sql = (
                exp.select(exp.Exists(
                    this=exp.select(exp.Literal.number(1))
                    .from_(_qtable(target_temp_table))
                    .group_by(*[_qcol(c) for c in overwrite_key_cols])
                    .having(exp.GT(this=exp.Count(this=exp.Star()), expression=exp.Literal.number(1)))
                )).sql(IcebergDuckDB)
            )
            track_rids = bool(self._query.conn.execute(dup_check_sql).fetchone()[0])

        num_target_rows = 0
        if track_rids or has_matched_mutating:
            if target_arrow is None:
                target_arrow = self._query.conn.sql(
                    exp.select(exp.Star()).from_(_qtable(target_temp_table)).sql(IcebergDuckDB)
                ).to_arrow_table()
            num_target_rows = len(target_arrow)
            target_with_rid = target_arrow.append_column(rid_col, pa.array(range(num_target_rows), type=pa.int64()))
            self._query.replace_temp_table(target_temp_table, target_with_rid)
        return track_rids, num_target_rows

    def _register_merge_branch_tables(self, ctx: _MergeContext, branch_select: exp.Select) -> None:
        target_in_select = t.cast("exp.From", branch_select.args.get("from_") or branch_select.args["from"]).this
        source_in_select = t.cast("exp.Join", branch_select.args["joins"][0]).this
        excluded = {id(target_in_select), id(source_in_select)}
        if ctx.merge_with is not None and any(
            id(tbl) not in excluded and not tbl.db and tbl.name.lower() in ctx.merge_cte_names
            for tbl in branch_select.find_all(exp.Table)
        ):
            branch_select.set("with_", ctx.merge_with.copy())
        if any(id(tbl) not in excluded for tbl in branch_select.find_all(exp.Table)):
            self._query.register_tables_for_ast(
                branch_select,
                exclude_table_exp_ids=excluded,
                extra_float_cols_by_alias=ctx.float_by_alias,
                extra_all_cols_by_alias=ctx.all_by_alias,
                extra_non_numeric_cols_by_alias=ctx.non_num_by_alias,
            )
        else:
            rewrite_float_nan_comparisons(
                branch_select,
                extractor=None,
                float_cols_by_tid={},
                float_cols_by_alias=ctx.float_by_alias,
                all_cols_by_tid={},
                all_cols_by_alias=ctx.all_by_alias,
                non_numeric_cols_by_tid={},
                non_numeric_cols_by_alias=ctx.non_num_by_alias,
            )

    @staticmethod
    def _record_merge_rids(
        ctx: _MergeContext,
        rids: t.Union[t.Sequence[int], pa.Array, pa.ChunkedArray],
        check_matched_cardinality: bool,
    ) -> None:
        if check_matched_cardinality:
            if ctx.matched_mutated_rids is None:
                ctx.matched_mutated_rids = _CompactRidBitset(ctx.num_target_rows)
            if not ctx.matched_mutated_rids.check_and_mark(rids):
                raise ValueError(
                    f"MERGE INTO '{ctx.target_table}' failed: multiple source rows matched and attempted to modify "
                    f"the same target row (cardinality violation)."
                )
        if ctx.track_rids:
            if ctx.handled_rids is None:
                ctx.handled_rids = _CompactRidBitset(ctx.num_target_rows)
            ctx.handled_rids.mark_all(rids)

    @staticmethod
    def _compact_key_tables(
        key_tables: t.List[pa.Table],
        key_cols: t.List[str],
        *,
        force: bool = False,
    ) -> None:
        if not key_tables or (not force and len(key_tables) < 32):
            return
        combined = key_tables[0] if len(key_tables) == 1 else pa.concat_tables(key_tables)
        key_tables[:] = [deduplicate_keys(combined, key_cols)]

    @staticmethod
    def _compact_merge_keys(ctx: _MergeContext, force: bool = False) -> None:
        DMLExecutor._compact_key_tables(ctx.keys_to_overwrite, ctx.overwrite_key_cols, force=force)

    def _execute_merge_delete_branch(
        self,
        ctx: _MergeContext,
        by_source: bool,
        final_condition: t.Optional[exp.Expression],
        include_rid: bool,
        check_matched_cardinality: bool,
    ) -> None:
        sel_cols = [_qcol(c, table=ctx.target_alias) for c in ctx.overwrite_key_cols]
        if include_rid:
            sel_cols.append(_qcol(ctx.rid_col, table=ctx.target_alias))
        join_exp = exp.Join(
            this=ctx.source_ref_node.copy(),
            on=ctx.on_condition.copy(),
            kind="INNER" if not by_source else "ANTI",
        )
        select_exp = exp.select(*sel_cols).from_(ctx.target_ref_node.copy()).join(join_exp)
        if final_condition:
            select_exp = select_exp.where(final_condition)

        self._register_merge_branch_tables(ctx, select_exp)
        del_reader = self._query.conn.sql(select_exp.sql(IcebergDuckDB)).to_arrow_reader(self.batch_size)
        for batch in del_reader:
            if batch.num_rows == 0:
                continue
            deleted_df = pa.Table.from_batches([batch])
            if include_rid:
                self._record_merge_rids(ctx, deleted_df[ctx.rid_col], check_matched_cardinality)
            ctx.deleted_rows += len(deleted_df)
            ctx.keys_to_overwrite.append(deleted_df.select(ctx.overwrite_key_cols))
            self._compact_merge_keys(ctx)

    def _parse_merge_update_assignments(
        self,
        ctx: _MergeContext,
        then_node: exp.Expression,
    ) -> t.Dict[str, exp.Expression]:
        update_assignments: t.Dict[str, exp.Expression] = {}
        for assignment in then_node.expressions:
            if isinstance(assignment, exp.Star):
                # UPDATE SET * [ EXCEPT ( column [, ...] ) ]
                except_nodes = assignment.args.get("except_") or assignment.args.get("except") or []
                except_cols = SQLIdentifierSet(c.name for c in t.cast("t.List[exp.Column]", except_nodes))
                for col in ctx.target_columns:
                    if col not in except_cols:
                        update_assignments[col] = _qcol(col, table=ctx.source_alias)
            else:
                # UPDATE SET { column = { expr | DEFAULT } }
                col = _resolve_assignment_target(
                    assignment.this,
                    ctx.target_alias,
                    ctx.target_col_set,
                    ctx.target_table,
                    self.dialect,
                    target_node=None,
                )
                if _is_default_expr(assignment.expression, ctx.target_col_set):
                    update_assignments[col] = _default_expr_for_col(
                        ctx.iceberg_tbl, col, iceberg_schema=ctx.iceberg_schema
                    )
                else:
                    update_assignments[col] = assignment.expression
        return update_assignments

    def _execute_merge_update_branch(
        self,
        ctx: _MergeContext,
        then_node: exp.Expression,
        by_source: bool,
        final_condition: t.Optional[exp.Expression],
        include_rid: bool,
        check_matched_cardinality: bool,
        *,
        parsed_assignments: t.Optional[t.Dict[str, exp.Expression]] = None,
    ) -> None:
        update_assignments = (
            parsed_assignments
            if parsed_assignments is not None
            else self._parse_merge_update_assignments(ctx, then_node)
        )

        select_exprs = []
        old_key_aliases = []
        for col in ctx.overwrite_key_cols:
            alias_name = f"{ctx.old_prefix}{col}"
            old_key_aliases.append(alias_name)
            select_exprs.append(_qalias(_qcol(col, table=ctx.target_alias), alias_name))
        if include_rid:
            select_exprs.append(_qcol(ctx.rid_col, table=ctx.target_alias))
        for col in ctx.target_columns:
            if col in update_assignments:
                select_exprs.append(_qalias(update_assignments[col].copy(), col))
            else:
                select_exprs.append(_qcol(col, table=ctx.target_alias))

        join_exp = exp.Join(
            this=ctx.source_ref_node.copy(),
            on=ctx.on_condition.copy(),
            kind="INNER" if not by_source else "ANTI",
        )
        select_exp = exp.select(*select_exprs).from_(ctx.target_ref_node.copy()).join(join_exp)
        if final_condition:
            select_exp = select_exp.where(final_condition)

        self._register_merge_branch_tables(ctx, select_exp)
        upd_reader = self._query.conn.sql(select_exp.sql(IcebergDuckDB)).to_arrow_reader(self.batch_size)
        branch_buf = SpillableArrowBuffer(self._spill_threshold(), prefix="merge_upd")
        transferred = False
        try:
            for batch in upd_reader:
                if batch.num_rows == 0:
                    continue
                result_df = pa.Table.from_batches([batch])
                if include_rid:
                    self._record_merge_rids(ctx, result_df[ctx.rid_col], check_matched_cardinality)
                ctx.keys_to_overwrite.append(result_df.select(old_key_aliases).rename_columns(ctx.overwrite_key_cols))
                self._compact_merge_keys(ctx)
                aligned_upd = align_arrow_table_to_schema(
                    result_df.select(ctx.target_columns),
                    ctx.iceberg_tbl,
                    arrow_schema=ctx.arrow_schema,
                    iceberg_schema=ctx.iceberg_schema,
                )
                if aligned_upd.num_rows > 0:
                    branch_buf.append(aligned_upd)
                    ctx.mutated_rows += aligned_upd.num_rows
            if branch_buf.total_rows > 0:
                ctx.write_buffers.append(branch_buf)
                transferred = True
        finally:
            if not transferred:
                branch_buf.close()

    def _parse_merge_insert_exprs(
        self,
        ctx: _MergeContext,
        then_node: exp.Expression,
    ) -> t.Dict[str, exp.Expression]:
        if isinstance(then_node.this, (exp.Tuple, exp.Schema)):
            # INSERT (column1 [, ...] ) VALUES ( expr | DEFAULT )
            insert_cols = []
            seen_insert_cols: t.Set[str] = set()
            dup_insert_cols: t.List[str] = []
            for c in t.cast("t.List[exp.Column]", then_node.this.expressions):
                resolved = ctx.target_col_set.get(c.name)
                if resolved is None:
                    raise ValueError(f"Column '{c.name}' does not exist in table '{ctx.target_table}'.")
                res_lower = resolved.lower()
                if res_lower in seen_insert_cols:
                    dup_insert_cols.append(resolved)
                seen_insert_cols.add(res_lower)
                insert_cols.append(resolved)
            if dup_insert_cols:
                raise ValueError(
                    f"Duplicate column(s) in MERGE INSERT into '{ctx.target_table}': {', '.join(dup_insert_cols)}."
                )
        elif isinstance(then_node.this, exp.Star):
            # INSERT * [ EXCEPT ( column [, ...] ) ]
            except_nodes = then_node.this.args.get("except_") or then_node.this.args.get("except") or []
            except_cols = SQLIdentifierSet(c.name for c in t.cast("t.List[exp.Column]", except_nodes))
            insert_cols = [col for col in ctx.target_columns if col not in except_cols]
        else:
            insert_cols = ctx.target_columns

        if isinstance(then_node.this, exp.Star):
            insert_vals = [_qcol(col, table=ctx.source_alias) for col in insert_cols]
        elif isinstance(then_node.expression, (exp.Tuple, exp.Values)):
            raw_vals = (
                then_node.expression.expressions[0].expressions
                if isinstance(then_node.expression, exp.Values)
                else then_node.expression.expressions
            )
            if len(raw_vals) != len(insert_cols):
                raise ValueError(
                    f"MERGE INSERT specifies {len(insert_cols)} column(s), "
                    f"but VALUES provides {len(raw_vals)} expression(s)."
                )
            insert_vals = [
                _default_expr_for_col(ctx.iceberg_tbl, col, iceberg_schema=ctx.iceberg_schema)
                if _is_default_expr(val, ctx.target_col_set)
                else val
                for col, val in zip(insert_cols, raw_vals)
            ]
        else:
            raise ValueError(f"Unsupported INSERT expression in MERGE: {then_node.expression}")

        expr_map = {col: val for col, val in zip(insert_cols, insert_vals)}
        for col in ctx.target_columns:
            if col not in expr_map:
                expr_map[col] = _default_expr_for_col(ctx.iceberg_tbl, col, iceberg_schema=ctx.iceberg_schema)
        return expr_map

    def _execute_merge_insert_branch(
        self,
        ctx: _MergeContext,
        then_node: exp.Expression,
        final_condition: t.Optional[exp.Expression],
        *,
        parsed_insert_exprs: t.Optional[t.Dict[str, exp.Expression]] = None,
    ) -> None:
        expr_map = (
            parsed_insert_exprs
            if parsed_insert_exprs is not None
            else self._parse_merge_insert_exprs(ctx, then_node)
        )
        select_exprs = [_qalias(expr_map[col].copy(), col) for col in ctx.target_columns]

        join_exp = exp.Join(this=ctx.target_ref_node.copy(), on=ctx.on_condition.copy(), kind="ANTI")
        select_exp = exp.select(*select_exprs).from_(ctx.source_ref_node.copy()).join(join_exp)
        if final_condition:
            select_exp = select_exp.where(final_condition)

        self._register_merge_branch_tables(ctx, select_exp)
        ins_reader = self._query.conn.sql(select_exp.sql(IcebergDuckDB)).to_arrow_reader(self.batch_size)
        branch_buf = SpillableArrowBuffer(self._spill_threshold(), prefix="merge_ins")
        transferred = False
        try:
            for batch in ins_reader:
                if batch.num_rows == 0:
                    continue
                inserted_df = pa.Table.from_batches([batch])
                aligned_ins = align_arrow_table_to_schema(
                    inserted_df,
                    ctx.iceberg_tbl,
                    arrow_schema=ctx.arrow_schema,
                    iceberg_schema=ctx.iceberg_schema,
                )
                if aligned_ins.num_rows > 0:
                    branch_buf.append(aligned_ins)
                    ctx.mutated_rows += aligned_ins.num_rows
            if branch_buf.total_rows > 0:
                ctx.write_buffers.append(branch_buf)
                transferred = True
        finally:
            if not transferred:
                branch_buf.close()

    def _execute_merge_group_per_branch(
        self,
        ctx: _MergeContext,
        branches: t.List[_ParsedMergeBranch],
        include_rid: bool,
        check_matched_cardinality: bool,
    ) -> None:
        prev_conds: t.List[t.Optional[exp.Condition]] = []
        for branch in branches:
            effective_conds = [branch.condition.copy()] if branch.condition else []
            for prev_cond in prev_conds:
                effective_conds.append(exp.false() if prev_cond is None else _negate_is_true(prev_cond))
            prev_conds.append(None if branch.condition is None else branch.condition.copy())
            final_condition = exp.and_(*effective_conds) if effective_conds else None

            if branch.action_kind == "DO_NOTHING":
                continue
            if branch.action_kind == "DELETE":
                self._execute_merge_delete_branch(
                    ctx, branch.by_source, final_condition, include_rid, check_matched_cardinality
                )
            elif branch.action_kind == "UPDATE":
                assert branch.then_node is not None
                self._execute_merge_update_branch(
                    ctx,
                    branch.then_node,
                    branch.by_source,
                    final_condition,
                    include_rid,
                    check_matched_cardinality,
                    parsed_assignments=branch.assignments,
                )
            elif branch.action_kind == "INSERT":
                assert branch.then_node is not None
                self._execute_merge_insert_branch(
                    ctx,
                    branch.then_node,
                    final_condition,
                    parsed_insert_exprs=branch.insert_exprs,
                )

    def _probe_fused_merge_compatible(self, ctx: _MergeContext, fused_sel: exp.Select) -> bool:
        try:
            probe_cur = self._query.conn.execute(fused_sel.copy().limit(0).sql(IcebergDuckDB))
            probe_schema = probe_cur.to_arrow_table().schema
        except (duckdb.BinderException, duckdb.InternalException):
            return False
        return not _has_lossy_fused_case_widening(probe_schema, ctx.arrow_schema, ctx.target_columns)

    def _execute_merge_fused_group(
        self,
        ctx: _MergeContext,
        reachable: t.List[_ParsedMergeBranch],
        is_matched: bool,
        by_source: bool,
        include_rid: bool,
        check_matched_cardinality: bool,
    ) -> None:
        active = [b for b in reachable if b.action_kind != "DO_NOTHING"]
        has_cte_when_subquery = ctx.merge_with is not None and any(
            b.condition is not None and b.condition.find(exp.Subquery, exp.Select) is not None
            for b in reachable
        )
        if len(active) <= 1 or has_cte_when_subquery or (
            not is_matched and not by_source and any(b.action_kind != "INSERT" for b in active)
        ) or (
            (is_matched or by_source) and any(b.action_kind not in ("DELETE", "UPDATE") for b in active)
        ):
            self._execute_merge_group_per_branch(ctx, reachable, include_rid, check_matched_cardinality)
            return

        src_col_names = list(ctx.all_by_alias.get(ctx.source_alias.lower(), ()))
        branch_col = _make_internal_col([*ctx.target_columns, *src_col_names], "__iceberg_merge_branch")
        branch_alias = _make_internal_col(
            [*ctx.target_columns, *src_col_names, ctx.target_alias, ctx.source_alias, branch_col],
            "__merge_branch",
        )
        case_branch = exp.Case()
        has_unconditional = False
        for b in reachable:
            w_cond = exp.true() if b.condition is None else b.condition.copy()
            case_branch = case_branch.when(w_cond, exp.Literal.number(b.branch_id))
            if b.condition is None:
                has_unconditional = True
                break
        if not has_unconditional:
            case_branch = case_branch.else_(exp.Literal.number(0))

        branch_ref = _qcol(branch_col, table=branch_alias)
        lat_join = exp.Join(
            this=exp.Lateral(
                this=exp.Subquery(this=exp.select(_qalias(case_branch, branch_col))),
                alias=exp.TableAlias(this=exp.Identifier(this=branch_alias, quoted=True)),
            ),
            kind="CROSS",
        )
        active_ids = [b.branch_id for b in active]
        branch_filter = exp.In(
            this=branch_ref.copy(),
            expressions=[exp.Literal.number(bid) for bid in active_ids],
        )

        if not is_matched and not by_source:
            select_exprs: t.List[exp.Expression] = [_qalias(branch_ref.copy(), branch_col)]
            for col in ctx.target_columns:
                col_case = exp.Case(this=branch_ref.copy())
                has_when = False
                for b in active:
                    if b.action_kind == "INSERT" and b.insert_exprs is not None:
                        col_case = col_case.when(exp.Literal.number(b.branch_id), b.insert_exprs[col].copy())
                        has_when = True
                if has_when:
                    col_expr: exp.Expression = col_case.else_(exp.Null())
                else:
                    col_expr = exp.Null()
                select_exprs.append(_qalias(col_expr, col))

            join_exp = exp.Join(this=ctx.target_ref_node.copy(), on=ctx.on_condition.copy(), kind="ANTI")
            fused_sel = (
                exp.select(*select_exprs)
                .from_(ctx.source_ref_node.copy())
                .join(join_exp)
                .join(lat_join)
                .where(branch_filter)
            )
            self._register_merge_branch_tables(ctx, fused_sel)
            if not self._probe_fused_merge_compatible(ctx, fused_sel):
                self._execute_merge_group_per_branch(ctx, reachable, include_rid, check_matched_cardinality)
                return

            group_buf = SpillableArrowBuffer(self._spill_threshold(), prefix="merge_fused")
            transferred = False
            group_rows = 0
            try:
                fused_reader = self._query.conn.sql(fused_sel.sql(IcebergDuckDB)).to_arrow_reader(self.batch_size)
                for batch in fused_reader:
                    if batch.num_rows == 0:
                        continue
                    fused_df = pa.Table.from_batches([batch])
                    aligned_ins = align_arrow_table_to_schema(
                        fused_df.select(ctx.target_columns),
                        ctx.iceberg_tbl,
                        arrow_schema=ctx.arrow_schema,
                        iceberg_schema=ctx.iceberg_schema,
                    )
                    if aligned_ins.num_rows > 0:
                        group_buf.append(aligned_ins)
                        group_rows += aligned_ins.num_rows
            except (duckdb.ConversionException, duckdb.BinderException, duckdb.InternalException):
                group_buf.close()
                self._execute_merge_group_per_branch(ctx, reachable, include_rid, check_matched_cardinality)
                return
            else:
                if group_buf.total_rows > 0:
                    ctx.mutated_rows += group_rows
                    ctx.write_buffers.append(group_buf)
                    transferred = True
                return
            finally:
                if not transferred:
                    group_buf.close()

        delete_ids = [b.branch_id for b in active if b.action_kind == "DELETE"]
        update_ids = [b.branch_id for b in active if b.action_kind == "UPDATE"]
        has_updates = bool(update_ids)

        select_exprs = []
        old_key_aliases: t.List[str] = []
        for col in ctx.overwrite_key_cols:
            alias_name = f"{ctx.old_prefix}{col}"
            old_key_aliases.append(alias_name)
            select_exprs.append(_qalias(_qcol(col, table=ctx.target_alias), alias_name))
        if include_rid:
            select_exprs.append(_qcol(ctx.rid_col, table=ctx.target_alias))
        select_exprs.append(_qalias(branch_ref.copy(), branch_col))

        if has_updates:
            for col in ctx.target_columns:
                col_case = exp.Case(this=branch_ref.copy())
                has_when = False
                for b in active:
                    if b.action_kind == "UPDATE" and b.assignments is not None and col in b.assignments:
                        col_case = col_case.when(exp.Literal.number(b.branch_id), b.assignments[col].copy())
                        has_when = True
                if has_when:
                    col_expr: exp.Expression = col_case.else_(_qcol(col, table=ctx.target_alias))
                    select_exprs.append(_qalias(col_expr, col))
                else:
                    select_exprs.append(_qcol(col, table=ctx.target_alias))

        join_exp = exp.Join(
            this=ctx.source_ref_node.copy(),
            on=ctx.on_condition.copy(),
            kind="INNER" if not by_source else "ANTI",
        )
        fused_sel = (
            exp.select(*select_exprs)
            .from_(ctx.target_ref_node.copy())
            .join(join_exp)
            .join(lat_join)
            .where(branch_filter)
        )
        self._register_merge_branch_tables(ctx, fused_sel)
        if has_updates and not self._probe_fused_merge_compatible(ctx, fused_sel):
            self._execute_merge_group_per_branch(ctx, reachable, include_rid, check_matched_cardinality)
            return

        group_buf = SpillableArrowBuffer(self._spill_threshold(), prefix="merge_fused")
        transferred = False
        group_keys: t.List[pa.Table] = []
        group_rids_buf = SpillableArrowBuffer(self._spill_threshold(), prefix="merge_rids") if include_rid else None
        group_deleted = 0
        group_mutated = 0
        del_id_arr = pa.array(delete_ids, type=pa.int64()) if delete_ids else None
        upd_id_arr = pa.array(update_ids, type=pa.int64()) if update_ids else None
        try:
            fused_reader = self._query.conn.sql(fused_sel.sql(IcebergDuckDB)).to_arrow_reader(self.batch_size)
            for batch in fused_reader:
                if batch.num_rows == 0:
                    continue
                fused_df = pa.Table.from_batches([batch])
                if group_rids_buf is not None:
                    group_rids_buf.append(fused_df.select([ctx.rid_col]))
                branch_arr = fused_df.column(branch_col)
                if del_id_arr is not None:
                    del_df = fused_df.filter(pc.is_in(branch_arr, value_set=del_id_arr))
                    if len(del_df) > 0:
                        group_deleted += len(del_df)
                        group_keys.append(del_df.select(old_key_aliases).rename_columns(ctx.overwrite_key_cols))
                        self._compact_key_tables(group_keys, ctx.overwrite_key_cols)
                if upd_id_arr is not None:
                    upd_df = fused_df.filter(pc.is_in(branch_arr, value_set=upd_id_arr))
                    if len(upd_df) > 0:
                        group_keys.append(upd_df.select(old_key_aliases).rename_columns(ctx.overwrite_key_cols))
                        self._compact_key_tables(group_keys, ctx.overwrite_key_cols)
                        aligned_upd = align_arrow_table_to_schema(
                            upd_df.select(ctx.target_columns),
                            ctx.iceberg_tbl,
                            arrow_schema=ctx.arrow_schema,
                            iceberg_schema=ctx.iceberg_schema,
                        )
                        if aligned_upd.num_rows > 0:
                            group_buf.append(aligned_upd)
                            group_mutated += aligned_upd.num_rows
        except (duckdb.ConversionException, duckdb.BinderException, duckdb.InternalException):
            group_buf.close()
            if group_rids_buf is not None:
                group_rids_buf.close()
            self._execute_merge_group_per_branch(ctx, reachable, include_rid, check_matched_cardinality)
            return
        else:
            if group_rids_buf is not None and group_rids_buf.total_rows > 0:
                for rid_tbl in group_rids_buf.iter_tables():
                    self._record_merge_rids(ctx, rid_tbl.column(0), check_matched_cardinality)
            ctx.deleted_rows += group_deleted
            ctx.mutated_rows += group_mutated
            if group_keys:
                ctx.keys_to_overwrite.extend(group_keys)
                self._compact_merge_keys(ctx)
            if group_buf.total_rows > 0:
                ctx.write_buffers.append(group_buf)
                transferred = True
        finally:
            if group_rids_buf is not None:
                group_rids_buf.close()
            if not transferred:
                group_buf.close()

    def _collect_keyless_merge_survivors(
        self,
        ctx: _MergeContext,
        target_temp_table: str,
        all_keys_tbl: pa.Table,
    ) -> None:
        keys_tmp = f"__mkeys_{uuid.uuid4().hex}"
        rids_tmp = f"__mrids_{uuid.uuid4().hex}"
        self._query.register_temp_table(keys_tmp, all_keys_tbl)
        rids_schema = pa.schema([("rid", pa.int64())])
        rids_iter = ctx.handled_rids.iter_set_batches(self.batch_size) if ctx.handled_rids is not None else iter(())
        self._query.register_batch_stream(rids_tmp, rids_schema, rids_iter)
        key_join = exp.and_(*[
            exp.NullSafeEQ(this=_qcol(c, table="t"), expression=_qcol(c, table="k"))
            for c in ctx.overwrite_key_cols
        ])
        survivor_query = (
            exp.select(*[_qcol(c, table="t") for c in ctx.target_columns])
            .from_(_qtable(target_temp_table, alias="t"))
            .join(exp.Join(this=_qtable(keys_tmp, alias="k"), on=key_join, kind="SEMI"))
            .join(exp.Join(
                this=_qtable(rids_tmp, alias="r"),
                on=exp.EQ(this=_qcol(ctx.rid_col, table="t"), expression=_qcol("rid", table="r")),
                kind="ANTI",
            ))
        )
        surv_reader = self._query.conn.sql(survivor_query.sql(IcebergDuckDB)).to_arrow_reader(self.batch_size)
        surv_buf = SpillableArrowBuffer(self._spill_threshold(), prefix="merge_surv")
        transferred = False
        try:
            for batch in surv_reader:
                if batch.num_rows == 0:
                    continue
                survivors = pa.Table.from_batches([batch])
                surv_buf.append(
                    align_arrow_table_to_schema(
                        survivors,
                        ctx.iceberg_tbl,
                        arrow_schema=ctx.arrow_schema,
                        iceberg_schema=ctx.iceberg_schema,
                    )
                )
            if surv_buf.total_rows > 0:
                ctx.write_buffers.append(surv_buf)
                transferred = True
        finally:
            if not transferred:
                surv_buf.close()

    def _stage_merge_mutations(
        self,
        ctx: _MergeContext,
        target_temp_table: str,
        target_row_filter: t.Optional[BooleanExpression],
    ) -> None:
        self._compact_merge_keys(ctx, force=True)
        all_keys_tbl = ctx.keys_to_overwrite[0] if ctx.keys_to_overwrite else None
        if ctx.track_rids and all_keys_tbl is not None and len(all_keys_tbl) > 0:
            self._collect_keyless_merge_survivors(ctx, target_temp_table, all_keys_tbl)

        # Cap large composite-key overwrite trees (or UUID/nested overwrite keys) -> anti-join full-table CoW
        if all_keys_tbl is not None and (
            _has_non_filterable_key_cols(ctx.iceberg_schema, ctx.overwrite_key_cols)
            or self._exceeds_key_filter_cap(len(all_keys_tbl), len(ctx.overwrite_key_cols))
            or _has_inf_float32_keys(ctx.iceberg_schema, all_keys_tbl, ctx.overwrite_key_cols)
        ):
            self._stage_merge_full_cow(
                ctx.target_table,
                ctx.iceberg_tbl,
                ctx.iceberg_schema,
                ctx.arrow_schema,
                ctx.target_columns,
                target_temp_table,
                target_row_filter,
                all_keys_tbl,
                ctx.overwrite_key_cols,
                ctx.write_buffers,
            )
            return

        combined_filter = (
            build_null_safe_match_filter(all_keys_tbl, ctx.overwrite_key_cols, deduplicated=True)
            if all_keys_tbl is not None
            else None
        )
        has_write_rows = any(buf.total_rows > 0 for buf in ctx.write_buffers)

        if combined_filter is not None and has_write_rows:
            savepoint = self._txn.snapshot_table_state(ctx.target_table)
            first_chunk = True
            try:
                for buf in ctx.write_buffers:
                    for tbl_chunk in buf.iter_tables():
                        if tbl_chunk.num_rows == 0:
                            continue
                        self._txn.stage(ctx.target_table, StagedOperation(
                            action=DMLOperation.OVERWRITE if first_chunk else DMLOperation.APPEND,
                            table=ctx.target_table,
                            data=tbl_chunk,
                            overwrite_filter=combined_filter if first_chunk else ALWAYS_TRUE,
                        ))
                        first_chunk = False
            except Exception:
                self._txn.restore_table_state(ctx.target_table, savepoint)
                raise
        elif combined_filter is not None:
            self._txn.stage(ctx.target_table, StagedOperation(
                action=DMLOperation.TRUNCATE, table=ctx.target_table, overwrite_filter=combined_filter
            ))
        elif has_write_rows:
            savepoint = self._txn.snapshot_table_state(ctx.target_table)
            try:
                for buf in ctx.write_buffers:
                    for tbl_chunk in buf.iter_tables():
                        if tbl_chunk.num_rows > 0:
                            self._txn.stage(ctx.target_table, StagedOperation(
                                action=DMLOperation.APPEND, table=ctx.target_table, data=tbl_chunk
                            ))
            except Exception:
                self._txn.restore_table_state(ctx.target_table, savepoint)
                raise

    def execute_merge(
        self,
        merge_exp: exp.Merge,
        df: t.Optional[DataFrame] = None,
        target_table: t.Optional[str] = None,
        iceberg_tbl: t.Optional[PyIcebergTable] = None,
    ) -> int:
        target_table, iceberg_tbl = self._resolve_target_table(
            merge_exp.this, target_table=target_table, iceberg_tbl=iceberg_tbl
        )
        iceberg_schema = iceberg_tbl.schema()
        arrow_schema = iceberg_schema.as_arrow()

        source_node: exp.Expression = merge_exp.args.get("using")
        target_alias, source_alias, on_condition, whens_exp = self._normalize_merge_aliases_and_keys(merge_exp)

        target_columns = [field.name for field in iceberg_schema.fields]
        target_col_set = SQLIdentifierSet(target_columns)
        old_prefix = _make_internal_prefix(target_columns)
        rid_col = _make_internal_col(target_columns, "__iceberg_rid")

        when_list = list(whens_exp.expressions)
        has_matched_mutating = any(
            bool(w.args.get("matched")) and not _is_merge_do_nothing(w.args.get("then"), self.dialect)
            for w in when_list
        )
        single_insert_only = (
            len(when_list) == 1
            and not bool(when_list[0].args.get("matched"))
            and not bool(when_list[0].args.get("source"))
        )
        not_matched_by_source_exists = any(
            bool(t.cast("exp.When", w).args.get("source")) for w in when_list
        )

        try:
            source_temp_table = f"temp_{uuid.uuid4().hex}"
            source_schema, source_has_rows = self._register_merge_source(
                merge_exp, source_node, df, source_temp_table
            )
            source_col_set = SQLIdentifierSet(source_schema.names)
            join_pairs, has_and_join_keys, pk_cols, null_safe_target_cols = self._extract_merge_join_keys(
                on_condition,
                target_alias,
                source_alias,
                target_table,
                iceberg_schema,
                target_col_set,
                source_col_set,
            )
            resolved_target_join_cols = [target_col_set.get(t_col) or t_col for t_col, _ in join_pairs]
            raw_source_join_cols = [s_col for _, s_col in join_pairs]
            # Prefer PK columns for overwrite filtering (guaranteed unique per row)
            overwrite_key_cols = pk_cols if pk_cols else resolved_target_join_cols
            resolved_source_join_cols = [source_col_set.get(c) or c for c in raw_source_join_cols]
            tgt_float_cols, tgt_non_num_cols, tgt_all_cols, _ = collect_schema_path_info(iceberg_schema.fields)
            src_float_cols, src_non_num_cols, src_all_cols = collect_arrow_paths(source_schema)
            merge_with = merge_exp.args.get("with_")
            merge_cte_names = (
                {cte.alias.lower() for cte in merge_with.expressions if cte.alias}
                if merge_with is not None
                else set()
            )
            ctx = _MergeContext(
                target_table=target_table,
                iceberg_tbl=iceberg_tbl,
                iceberg_schema=iceberg_schema,
                arrow_schema=arrow_schema,
                target_columns=target_columns,
                target_col_set=target_col_set,
                target_alias=target_alias,
                source_alias=source_alias,
                on_condition=on_condition,
                target_ref_node=_qtable("__pending_target", alias=target_alias),
                source_ref_node=_qtable(source_temp_table, alias=source_alias),
                overwrite_key_cols=overwrite_key_cols,
                old_prefix=old_prefix,
                rid_col=rid_col,
                merge_with=merge_with,
                merge_cte_names=merge_cte_names,
                float_by_alias={target_alias.lower(): tgt_float_cols, source_alias.lower(): src_float_cols},
                all_by_alias={target_alias.lower(): tgt_all_cols, source_alias.lower(): src_all_cols},
                non_num_by_alias={target_alias.lower(): tgt_non_num_cols, source_alias.lower(): src_non_num_cols},
                track_rids=False,
                num_target_rows=0,
                handled_rids=None,
                matched_mutated_rids=None,
            )

            grouped_branches: t.Dict[t.Tuple[bool, bool], t.List[_ParsedMergeBranch]] = {}
            group_order: t.List[t.Tuple[bool, bool]] = []
            for idx, when_exp in enumerate(when_list, start=1):
                is_matched = bool(when_exp.args.get("matched"))
                by_source = bool(when_exp.args.get("source"))
                cond: t.Optional[exp.Condition] = when_exp.args.get("condition")
                then_node: t.Optional[exp.Expression] = when_exp.args.get("then")
                then_upper = then_node.sql(self.dialect).upper() if then_node is not None else ""

                if _is_merge_do_nothing(then_node, self.dialect):
                    parsed = _ParsedMergeBranch(idx, is_matched, by_source, cond, "DO_NOTHING", then_node)
                elif isinstance(then_node, exp.Delete) or then_upper.startswith("DELETE"):
                    parsed = _ParsedMergeBranch(idx, is_matched, by_source, cond, "DELETE", then_node)
                elif isinstance(then_node, exp.Update) or then_upper.startswith("UPDATE"):
                    assert then_node is not None
                    parsed = _ParsedMergeBranch(
                        idx,
                        is_matched,
                        by_source,
                        cond,
                        "UPDATE",
                        then_node,
                        assignments=self._parse_merge_update_assignments(ctx, then_node),
                    )
                elif isinstance(then_node, exp.Insert) or then_upper.startswith("INSERT"):
                    assert then_node is not None
                    parsed = _ParsedMergeBranch(
                        idx,
                        is_matched,
                        by_source,
                        cond,
                        "INSERT",
                        then_node,
                        insert_exprs=self._parse_merge_insert_exprs(ctx, then_node),
                    )
                else:
                    raise ValueError(
                        f"Unsupported MERGE WHEN ... THEN action: {then_node.sql(self.dialect) if then_node is not None else then_node}"
                    )

                gkey = (is_matched, by_source)
                if gkey not in grouped_branches:
                    grouped_branches[gkey] = []
                    group_order.append(gkey)
                grouped_branches[gkey].append(parsed)

            if not source_has_rows and not not_matched_by_source_exists:
                return 0

            target_row_filter = self._build_merge_target_pushdown_filter(
                iceberg_schema,
                source_schema,
                source_temp_table,
                resolved_target_join_cols,
                resolved_source_join_cols,
                has_and_join_keys,
                not_matched_by_source_exists,
                null_safe_target_cols=null_safe_target_cols,
            )

            target_temp_table = f"temp_{uuid.uuid4().hex}"
            track_rids, num_target_rows = self._prepare_merge_target_temp(
                target_table,
                target_temp_table,
                target_row_filter,
                single_insert_only,
                pk_cols,
                has_matched_mutating,
                overwrite_key_cols,
                rid_col,
            )
            ctx.target_ref_node = _qtable(target_temp_table, alias=target_alias)
            ctx.track_rids = track_rids
            ctx.num_target_rows = num_target_rows
            ctx.handled_rids = _CompactRidBitset(num_target_rows) if track_rids else None
            ctx.matched_mutated_rids = _CompactRidBitset(num_target_rows) if has_matched_mutating else None

            for gkey in group_order:
                is_matched, by_source = gkey
                reachable: t.List[_ParsedMergeBranch] = []
                for b in grouped_branches[gkey]:
                    reachable.append(b)
                    if b.condition is None:
                        break
                check_matched_cardinality = is_matched and not by_source
                include_rid = track_rids or check_matched_cardinality
                self._execute_merge_fused_group(
                    ctx, reachable, is_matched, by_source, include_rid, check_matched_cardinality
                )

            self._stage_merge_mutations(ctx, target_temp_table, target_row_filter)
            return ctx.mutated_rows + ctx.deleted_rows
        finally:
            if "ctx" in locals():
                for buf in ctx.write_buffers:
                    buf.close()
                ctx.write_buffers.clear()
            self._query.clear_registered_tables()

def _is_true(cond: exp.Expression) -> exp.Expression:
    return exp.Is(this=exp.Paren(this=cond.copy()), expression=exp.true())


def _negate_is_true(cond: exp.Expression) -> exp.Expression:
    return exp.not_(exp.Paren(this=_is_true(cond)))


def _target_qualifiers_for(target_node: exp.Table) -> t.Optional[t.Tuple[str, ...]]:
    if target_node.alias:
        return None
    parts = tuple(p.lower() for p in (target_node.catalog, target_node.db, target_node.name) if p)
    return parts if len(parts) >= 2 else None


def _is_column_shadowed_in_subquery(
    col: exp.Column,
    qual_lower: str,
    root: exp.Expression,
    *,
    qual_slot: str = "table",
    include_root: bool = False,
) -> bool:
    if qual_slot == "table":
        parent_cat = (col.catalog or "").lower()
        parent_db = (col.db or "").lower()
    elif qual_slot == "db":
        parent_cat = ""
        parent_db = (col.catalog or "").lower()
    else:
        parent_cat = ""
        parent_db = ""
    has_parent_qual = bool(parent_cat or parent_db)
    curr = col.parent
    while curr is not None:
        if curr is root and not include_root:
            break
        if isinstance(curr, exp.Select):
            from_exp = curr.args.get("from_") or curr.args.get("from")
            sources: t.List[exp.Expression] = [from_exp.this] if isinstance(from_exp, exp.From) else []
            sources.extend(j.this for j in (curr.args.get("joins") or []))
            for src in sources:
                if has_parent_qual:
                    if (
                        isinstance(src, exp.Table)
                        and not src.alias
                        and (src.catalog or "").lower() == parent_cat
                        and (src.db or "").lower() == parent_db
                        and src.name.lower() == qual_lower
                    ):
                        return True
                elif src.alias_or_name.lower() == qual_lower:
                    return True
        if curr is root:
            break
        curr = curr.parent
    return False


def _strip_target_qualifiers(
    expr: exp.Expression,
    alias_lower: str,
    orig_db_lower: str = "",
    orig_cat_lower: str = "",
    new_alias: t.Optional[str] = None,
    has_explicit_alias: bool = False,
) -> None:
    for col_ref in expr.find_all(exp.Column):
        if col_ref.table and col_ref.table.lower() == alias_lower:
            matches = (
                (not col_ref.db and not col_ref.catalog)
                or (
                    not has_explicit_alias
                    and (col_ref.db or "").lower() == orig_db_lower
                    and (
                        (col_ref.catalog or "").lower() == orig_cat_lower
                        or (not col_ref.catalog and bool(orig_cat_lower))
                    )
                )
            )
            if matches and not _is_column_shadowed_in_subquery(col_ref, alias_lower, expr, qual_slot="table", include_root=True):
                col_ref.args["db"] = None
                col_ref.args["catalog"] = None
                if new_alias is not None:
                    col_ref.set("table", exp.Identifier(this=new_alias, quoted=True))
        elif col_ref.db and col_ref.db.lower() == alias_lower:
            matches = (not col_ref.catalog) or (
                not has_explicit_alias
                and bool(orig_db_lower)
                and col_ref.catalog.lower() == orig_db_lower
            )
            if matches and not _is_column_shadowed_in_subquery(col_ref, alias_lower, expr, qual_slot="db", include_root=True):
                col_ref.args["catalog"] = None
                if new_alias is not None:
                    col_ref.set("db", exp.Identifier(this=new_alias, quoted=True))
        elif (
            col_ref.catalog
            and col_ref.catalog.lower() == alias_lower
            and (has_explicit_alias or not orig_cat_lower)
        ):
            if not _is_column_shadowed_in_subquery(col_ref, alias_lower, expr, qual_slot="catalog", include_root=True):
                if new_alias is not None:
                    col_ref.set("catalog", exp.Identifier(this=new_alias, quoted=True))


def _attach_with(select_exp: exp.Select, with_exp: t.Optional[exp.With]) -> exp.Select:
    if with_exp is not None:
        select_exp.set("with_", with_exp.copy())
    return select_exp


def _qualify_dml_target_for_cte(
    target_node: exp.Table,
    target_table: str,
    with_exp: t.Optional[exp.With],
) -> exp.Table:
    """Qualifies an unqualified DML target table shadowed by a same-named CTE."""
    if with_exp is None or target_node.db or target_node.catalog or "." not in target_table:
        return target_node.copy()
    cte_names = {cte.alias.lower() for cte in with_exp.expressions if cte.alias}
    if target_node.name.lower() not in cte_names:
        return target_node.copy()
    parsed_tgt = exp.to_table(target_table, dialect=IcebergDuckDB)
    node = target_node.copy()
    if parsed_tgt.args.get("db") is not None:
        node.set("db", parsed_tgt.args["db"].copy())
    if parsed_tgt.args.get("catalog") is not None:
        node.set("catalog", parsed_tgt.args["catalog"].copy())
    if not node.alias:
        node.set("alias", exp.TableAlias(this=exp.Identifier(this=target_node.name, quoted=True)))
    return node


def _exact_sql_type_for_arrow(arrow_type: pa.DataType) -> t.Optional[exp.DataType]:
    if pa.types.is_int64(arrow_type):
        return exp.DataType.build("BIGINT")
    if pa.types.is_uint64(arrow_type):
        return exp.DataType.build("UBIGINT")
    if pa.types.is_decimal(arrow_type):
        return exp.DataType.build(f"DECIMAL({arrow_type.precision}, {arrow_type.scale})")
    return None


def _has_lossy_fused_case_widening(
    probe_schema: pa.Schema,
    target_schema: pa.Schema,
    assigned_cols: t.Sequence[str],
) -> t.List[str]:
    widened: t.List[str] = []
    for col in assigned_cols:
        tidx = target_schema.get_field_index(col)
        pidx = probe_schema.get_field_index(col)
        if tidx < 0 or pidx < 0:
            continue
        t_type = target_schema.field(tidx).type
        p_type = probe_schema.field(pidx).type
        if (
            pa.types.is_int64(t_type) or pa.types.is_uint64(t_type) or pa.types.is_decimal(t_type)
        ) and pa.types.is_floating(p_type):
            widened.append(col)
    return widened


def _resolve_assignment_target(
    lhs: exp.Expression,
    target_alias: str,
    target_col_set: SQLIdentifierSet,
    target_table: str,
    dialect: DialectType,
    *,
    target_node: t.Optional[exp.Table] = None,
) -> str:
    if not isinstance(lhs, exp.Column):
        raise ValueError(f"Unsupported assignment target in UPDATE/MERGE: {lhs.sql(dialect=dialect)}")
    if lhs.table:
        valid_table = lhs.table.lower() == target_alias.lower()
        valid_db = not lhs.db or (
            target_node is not None
            and not target_node.alias
            and lhs.db.lower() == (target_node.db or "").lower()
        )
        valid_cat = not lhs.catalog or (
            target_node is not None
            and not target_node.alias
            and lhs.catalog.lower() == (target_node.catalog or "").lower()
        )
        if not (valid_table and valid_db and valid_cat):
            raise NotImplementedError(
                f"Updating nested or external column '{lhs.sql(dialect=dialect)}' is not supported."
            )
    col = target_col_set.get(lhs.name)
    if col is None:
        raise ValueError(f"Column '{lhs.name}' does not exist in table '{target_table}'.")
    return col


def _qcol(col: str, table: t.Optional[str] = None) -> exp.Column:
    return exp.column(col, table=table, quoted=True)


def _qalias(expr: exp.Expression, alias: str) -> exp.Alias:
    return exp.alias_(expr, alias, quoted=True)


def _qtable(name: str, alias: t.Optional[str] = None) -> exp.Table:
    tbl = exp.table_(name, quoted=True)
    if alias is not None:
        tbl.set("alias", exp.TableAlias(this=exp.Identifier(this=alias, quoted=True)))
    return tbl


def _make_internal_prefix(existing_cols: t.Sequence[str], base: str = "__old_") -> str:
    lower_cols = [c.lower() for c in existing_cols]
    prefix = base
    while any(c.startswith(prefix) for c in lower_cols):
        prefix = f"{base}{uuid.uuid4().hex[:8]}_"
    return prefix


def _make_internal_col(existing_cols: t.Sequence[str], base: str = "__iceberg_rid") -> str:
    lower_set = {c.lower() for c in existing_cols}
    candidate = base
    while candidate.lower() in lower_set:
        candidate = f"{base}_{uuid.uuid4().hex[:8]}"
    return candidate


def _is_merge_do_nothing(then_node: t.Optional[exp.Expression], dialect: DialectType) -> bool:
    if isinstance(then_node, exp.Var) and str(then_node.this).strip().upper() == "DO NOTHING":
        return True
    return then_node is not None and then_node.sql(dialect).strip().upper() == "DO NOTHING"


def _is_default_expr(
    expr: exp.Expression,
    target_col_set: t.Optional[SQLIdentifierSet] = None,
) -> bool:
    if isinstance(expr, exp.Var) and str(expr.this).upper() == "DEFAULT":
        return True
    if (
        isinstance(expr, exp.Column)
        and not expr.table
        and not expr.db
        and not expr.catalog
        and isinstance(expr.this, exp.Identifier)
        and not expr.this.quoted
        and expr.name.upper() == "DEFAULT"
    ):
        return target_col_set is None or "DEFAULT" not in target_col_set
    return False


def _build_static_partition_filters(
    iceberg_schema: t.Any,
    static_partition_exprs: t.Dict[str, exp.Expression],
) -> t.Tuple[t.Dict[str, t.Any], t.List[BooleanExpression], t.List[exp.Expression], bool]:
    static_partitions: t.Dict[str, t.Any] = {}
    preds: t.List[BooleanExpression] = []
    static_sql_preds: t.List[exp.Expression] = []
    has_non_native_static_part = False
    for p_col, p_val_expr in static_partition_exprs.items():
        field = iceberg_schema.find_field(p_col, case_sensitive=False)
        if isinstance(p_val_expr, exp.Null):
            val = None
        else:
            ok, val = extract_pushdown_literal(p_val_expr, field.field_type)
            if not ok:
                val = IcebergSQLParser.extract_literal_value(p_val_expr)
                if isinstance(field.field_type, TimestamptzType) and isinstance(val, str):
                    s_val = val.strip()
                    if not (len(s_val) > 10 and s_val[10] not in (" ", "T", "t")):
                        try:
                            dt = datetime.datetime.fromisoformat(s_val.replace("Z", "+00:00"))
                            if dt.tzinfo is not None:
                                val = dt.isoformat()
                        except ValueError:
                            pass
                elif isinstance(field.field_type, (FloatType, DoubleType)) and isinstance(val, str):
                    try:
                        val = float(val.strip())
                    except ValueError:
                        pass
        static_partitions[field.name] = val
        is_nan_part = (
            isinstance(field.field_type, (FloatType, DoubleType))
            and isinstance(val, float)
            and math.isnan(val)
        )
        is_non_finite_float = (
            isinstance(field.field_type, (FloatType, DoubleType))
            and isinstance(val, float)
            and not math.isfinite(val)
        )
        is_non_native_part = isinstance(field.field_type, UUIDType) or is_non_finite_float or "." in field.name
        is_finite_float_part = (
            isinstance(field.field_type, (FloatType, DoubleType))
            and val is not None
            and not is_non_finite_float
        )
        if is_non_native_part:
            has_non_native_static_part = True
        if val is None:
            preds.append(IsNull(field.name))
            static_sql_preds.append(exp.Is(this=_qcol(field.name), expression=exp.Null()))
        else:
            if is_finite_float_part:
                preds.append(And(NotNaN(field.name), EqualTo(field.name, val)))
                static_sql_preds.append(
                    exp.and_(
                        exp.Not(this=exp.Anonymous(this="isnan", expressions=[_qcol(field.name)])),
                        exp.EQ(this=_qcol(field.name), expression=p_val_expr.copy()),
                    )
                )
            else:
                if not is_non_native_part:
                    preds.append(EqualTo(field.name, val))
                if is_nan_part:
                    static_sql_preds.append(exp.Anonymous(this="isnan", expressions=[_qcol(field.name)]))
                else:
                    static_sql_preds.append(exp.EQ(this=_qcol(field.name), expression=p_val_expr.copy()))
    return static_partitions, preds, static_sql_preds, has_non_native_static_part


def _try_bind_static_partition_filter(
    iceberg_schema: t.Any,
    preds: t.List[BooleanExpression],
) -> t.Optional[BooleanExpression]:
    if not preds:
        return None
    filter_expr = preds[0]
    for pred in preds[1:]:
        filter_expr = And(filter_expr, pred)
    try:
        bind_iceberg_expr(iceberg_schema, filter_expr, case_sensitive=False)
        return filter_expr
    except (ValueError, TypeError, AttributeError):
        return None


def _has_inf_float32_keys(schema: t.Any, tbl: pa.Table, cols: t.Sequence[str]) -> bool:
    """PyIceberg 0.12 folds DoubleLiteral(±inf).to(FloatType()) to AlwaysFalse; route to full CoW."""
    return any(
        isinstance(schema.find_field(c, case_sensitive=False).field_type, FloatType)
        and pa.types.is_floating(tbl.schema.field(c).type)
        and bool(pc.any(pc.is_inf(tbl.column(c))).as_py())
        for c in cols
    )


def _has_unfilterable_dml_cols(schema: t.Any, cols: t.Sequence[str]) -> bool:
    return any(
        isinstance((f := schema.find_field(c, case_sensitive=False)).field_type, UUIDType)
        or "." in f.name
        or "." in c
        for c in cols
    )


def _has_non_filterable_key_cols(schema: t.Any, cols: t.Sequence[str]) -> bool:
    return any(
        (
            isinstance(
                (f := schema.find_field(c, case_sensitive=False)).field_type,
                (UUIDType, StructType, ListType, MapType),
            )
            or "." in f.name
            or "." in c
        )
        for c in cols
    )


def _default_expr_for_col(
    iceberg_tbl: PyIcebergTable,
    col_name: str,
    *,
    iceberg_schema: t.Optional[t.Any] = None,
) -> exp.Expression:
    schema = iceberg_schema if iceberg_schema is not None else iceberg_tbl.schema()
    field = schema.find_field(col_name, case_sensitive=False)
    default_val = field.write_default if field.write_default is not None else field.initial_default
    if default_val is None:
        return exp.Null()
    if isinstance(default_val, uuid.UUID):
        return exp.Literal.string(str(default_val))
    if isinstance(field.field_type, UUIDType) and isinstance(default_val, (bytes, bytearray)) and len(default_val) == 16:
        return exp.Literal.string(str(uuid.UUID(bytes=bytes(default_val))))
    if isinstance(default_val, float) and (math.isnan(default_val) or math.isinf(default_val)):
        sql_type = exp.DataType.build("FLOAT" if isinstance(field.field_type, FloatType) else "DOUBLE")
        lit_str = "NaN" if math.isnan(default_val) else ("Infinity" if default_val > 0 else "-Infinity")
        return exp.cast(exp.Literal.string(lit_str), sql_type)
    if isinstance(default_val, Decimal) and isinstance(field.field_type, DecimalType):
        return exp.cast(
            exp.Literal.string(format(default_val, "f")),
            exp.DataType.build(f"DECIMAL({field.field_type.precision}, {field.field_type.scale})"),
        )
    return exp.convert(default_val)