from __future__ import annotations
import typing as t
import datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, localcontext
import math
import struct
from uuid import UUID
import pyarrow as pa
import pyarrow.compute as pc
from sqlglot import exp, parse_one
from pyiceberg.expressions import (
    AlwaysFalse,
    AlwaysTrue,
    And,
    EqualTo,
    GreaterThan,
    GreaterThanOrEqual,
    In,
    IsNaN,
    IsNull,
    LessThan,
    LessThanOrEqual,
    Not,
    NotEqualTo,
    NotIn,
    NotNaN,
    NotNull,
    NotStartsWith,
    Or,
    Reference,
    StartsWith,
)
from pyiceberg.expressions.visitors import bind as bind_iceberg_expr, rewrite_not
from pyiceberg.schema import Schema
from pyiceberg.types import (
    BinaryType,
    BooleanType,
    DateType,
    DecimalType,
    DoubleType,
    FixedType,
    FloatType,
    IcebergType,
    IntegerType,
    LongType,
    NestedField,
    StringType,
    StructType,
    TimeType,
    TimestampType,
    TimestamptzType,
    UUIDType,
)

if t.TYPE_CHECKING:
    from sqlglot import DialectType
    from pyiceberg.table import Table as PyIcebergTable
    from pyiceberg.expressions import BooleanExpression

from engines.iceberg.parser import IcebergSQLParser


_CMP_TO_ICEBERG = {
    exp.EQ: (EqualTo, EqualTo),
    exp.NEQ: (NotEqualTo, NotEqualTo),
    exp.LT: (LessThan, GreaterThan),
    exp.LTE: (LessThanOrEqual, GreaterThanOrEqual),
    exp.GT: (GreaterThan, LessThan),
    exp.GTE: (GreaterThanOrEqual, LessThanOrEqual),
}

_ORDERING_CMP_TYPES = (exp.LT, exp.LTE, exp.GT, exp.GTE)

_INT_CAST_BOUNDS: t.Dict[str, t.Tuple[int, int]] = {
    "TINYINT": (-(1 << 7), (1 << 7) - 1),
    "SMALLINT": (-(1 << 15), (1 << 15) - 1),
    "INT": (-(1 << 31), (1 << 31) - 1),
    "INTEGER": (-(1 << 31), (1 << 31) - 1),
    "BIGINT": (-(1 << 63), (1 << 63) - 1),
    "LONG": (-(1 << 63), (1 << 63) - 1),
}

_FLOAT_CMP_TYPES = (
    EqualTo,
    In,
    LessThan,
    LessThanOrEqual,
    GreaterThan,
    GreaterThanOrEqual,
)

_NAN_SENTINEL = object()


def _balanced_or(preds: t.List[BooleanExpression]) -> BooleanExpression:
    """Builds an O(log N)-depth Or tree so PyIceberg visitors never hit RecursionError."""
    if len(preds) == 1:
        return preds[0]
    mid = len(preds) // 2
    return Or(_balanced_or(preds[:mid]), _balanced_or(preds[mid:]))


def _is_nan(val: t.Any) -> bool:
    return isinstance(val, float) and math.isnan(val)


def _freeze_key_val(val: t.Any) -> t.Any:
    if val is None:
        return None
    if isinstance(val, float) and math.isnan(val):
        return _NAN_SENTINEL
    if isinstance(val, dict):
        return tuple((k, _freeze_key_val(v)) for k, v in val.items())
    if isinstance(val, (list, tuple)):
        return tuple(_freeze_key_val(v) for v in val)
    return val


def deduplicate_keys(df: pa.Table, join_cols: t.List[str]) -> pa.Table:
    key_tbl = df.select(join_cols)
    if len(key_tbl) <= 1:
        return key_tbl
    if any(pa.types.is_nested(field.type) for field in key_tbl.schema):
        seen: t.Set[t.Tuple[t.Any, ...]] = set()
        keep_indices: t.List[int] = []
        freeze_flags = [
            pa.types.is_nested(f.type) or pa.types.is_floating(f.type)
            for f in key_tbl.schema
        ]
        col_lists = [col.to_pylist() for col in key_tbl.columns]
        if len(join_cols) == 1:
            freeze0 = freeze_flags[0]
            for idx, val in enumerate(col_lists[0]):
                key = _freeze_key_val(val) if freeze0 else val
                if key not in seen:
                    seen.add(key)
                    keep_indices.append(idx)
        elif any(freeze_flags):
            for idx, row in enumerate(zip(*col_lists)):
                frozen = tuple(_freeze_key_val(v) if fr else v for v, fr in zip(row, freeze_flags))
                if frozen not in seen:
                    seen.add(frozen)
                    keep_indices.append(idx)
        else:
            for idx, row in enumerate(zip(*col_lists)):
                if row not in seen:
                    seen.add(row)
                    keep_indices.append(idx)
        return key_tbl.take(keep_indices)
    uuid_cols: t.List[t.Tuple[str, bool]] = []
    for idx, col_name in enumerate(join_cols):
        field = key_tbl.schema.field(idx)
        if getattr(field.type, "extension_name", None) == "arrow.uuid":
            uuid_cols.append((col_name, field.nullable))
            col = key_tbl.column(idx)
            storage_col = (
                pa.chunked_array([c.storage for c in col.chunks], type=pa.binary(16))
                if isinstance(col, pa.ChunkedArray)
                else col.storage
            )
            key_tbl = key_tbl.set_column(idx, pa.field(col_name, pa.binary(16), nullable=field.nullable), storage_col)
    unique_keys = key_tbl.group_by(join_cols).aggregate([])
    for col_name, orig_nullable in uuid_cols:
        idx = unique_keys.schema.get_field_index(col_name)
        col = unique_keys.column(idx)
        ext_col = pa.chunked_array(
            [pa.ExtensionArray.from_storage(pa.uuid(), c) for c in col.chunks],
            type=pa.uuid(),
        )
        unique_keys = unique_keys.set_column(
            idx, pa.field(col_name, pa.uuid(), nullable=orig_nullable or col.null_count > 0), ext_col
        )
    return unique_keys


def build_null_safe_match_filter(
    df: pa.Table,
    join_cols: t.List[str],
    deduplicated: bool = False,
) -> BooleanExpression:
    """NULL- and NaN-safe match filter builder."""
    if len(df) == 0:
        return AlwaysFalse()
    unique_keys = df if deduplicated else deduplicate_keys(df, join_cols)
    if len(unique_keys) == 0:
        return AlwaysFalse()
    if len(join_cols) == 1:
        col = join_cols[0]
        col_arr = unique_keys[col]
        is_float = pa.types.is_floating(col_arr.type)
        has_null = col_arr.null_count > 0
        if is_float:
            is_nan = pc.is_nan(col_arr)
            has_nan = bool(pc.any(is_nan).as_py())
            valid_mask = pc.and_(pc.is_valid(col_arr), pc.invert(is_nan)) if has_null else pc.invert(is_nan)
            regular_vals = pc.filter(col_arr, valid_mask).to_pylist()
        else:
            has_nan = False
            regular_vals = (pc.drop_null(col_arr) if has_null else col_arr).to_pylist()
        parts: t.List[BooleanExpression] = []
        if regular_vals:
            reg_pred: BooleanExpression = In(col, regular_vals)
            parts.append(And(NotNaN(col), reg_pred) if is_float else reg_pred)
        if has_null:
            parts.append(IsNull(col))
        if has_nan:
            parts.append(IsNaN(col))
        return Or(*parts) if len(parts) > 1 else parts[0]

    float_cols = {c for c in join_cols if pa.types.is_floating(unique_keys.schema.field(c).type)}
    null_cols = {c for c in join_cols if unique_keys.column(c).null_count > 0}
    col_lists = [unique_keys.column(c).to_pylist() for c in join_cols]
    row_preds: t.List[BooleanExpression] = []
    for vals in zip(*col_lists):
        col_preds: t.List[BooleanExpression] = []
        for c, v in zip(join_cols, vals):
            if v is None:
                col_preds.append(IsNull(c))
            elif _is_nan(v):
                col_preds.append(And(NotNull(c), IsNaN(c)) if c in null_cols else IsNaN(c))
            else:
                eq_pred: BooleanExpression = EqualTo(c, v)
                if c in float_cols:
                    eq_pred = And(NotNaN(c), eq_pred)
                if c in null_cols:
                    eq_pred = And(NotNull(c), eq_pred)
                col_preds.append(eq_pred)
        row_preds.append(And(*col_preds) if len(col_preds) > 1 else col_preds[0])
    return _balanced_or(row_preds)


# ---------------------------------------------------------------------------
# Iceberg Predicate Pushdown Support & Exclusion Rules
#
# Both `try_native_iceberg_filter` (UPDATE/DELETE/fast-COUNT, exact all-or-
# nothing pushdown with no DuckDB re-filter) and `build_select_pushdown_filter`
# (SELECT scan pruning, per-conjunct pushdown with DuckDB re-evaluation) share
# the AST-to-PyIceberg translator below. Any predicate returning `None` falls
# back to DuckDB.
#
# What is NOT supported for pushdown, and why:
#
# 1. Column Types & References
#    - `TimestamptzType` (top-level & nested): DuckDB interprets naive/session
#      timestamps in the local session timezone while Iceberg stores
#      `TIMESTAMPTZ` in UTC; pushing down risks UTC vs. local-TZ mismatches.
#    - `UUIDType` (top-level & nested): PyArrow's dataset/compute engine lacks
#      filter kernels for `extension<arrow.uuid>` (`ArrowNotImplementedError`).
#      (`extract_pushdown_literal` still parses UUIDs for direct callers, but
#      schema lookup blocks pushdown.)
#    - Non-primitive columns (`StructType` directly, `ListType`, `MapType`) and
#      `BinaryType`/`FixedType`: PyIceberg row filters only accept primitive
#      leaves with bindable literal coercions (no binary/fixed coercion).
#    - Nested struct field paths (`s.a`, `alias.s.a`): Disabled in
#      `try_native_iceberg_filter` because UPDATE/DELETE need exact SQL 3VL
#      when an ancestor struct is NULL; enabled only in
#      `build_select_pushdown_filter` for primitive leaves (DuckDB re-filters).
#    - Table alias matching a top-level struct column name (`alias.field`):
#      Refused because `<table_alias>.<col>` vs. `<struct_col>.<field>` is
#      ambiguous.
#    - Unresolved/other-table columns, column-to-column comparisons, and
#      computed expressions (`col + 1 = 5`, `fn(col) = 1`): PyIceberg row
#      filters only accept `<column_ref> <op> <typed_literal>`.
#
# 2. Literals & Casts
#    - `NULL` literals in comparisons or `IN` (`col = NULL`, `col IN (1, NULL)`):
#      SQL 3VL evaluates these to UNKNOWN, not equality; `NULL` is only pushed
#      via `IS [NOT] NULL` and `<=>` (`IS [NOT] DISTINCT FROM`).
#    - Non-finite floats/decimals (`NaN`, `Inf`, `-Inf`): PyIceberg literal
#      bounds/evaluators do not preserve IEEE-754/SQL non-finite comparison
#      semantics (`NaN` must use `IsNaN`/`NotNaN`).
#    - Out-of-range integers (exceeding explicit cast bounds or `IntegerType`
#      32-bit / `LongType` 64-bit bounds): PyIceberg folds out-of-range
#      comparisons to `AlwaysTrue`/`AlwaysFalse`, which breaks SQL 3VL on NULL
#      rows (e.g., deleting NULL rows when negated under `Not(...)`).
#    - Lossy decimal rescaling, precision overflow, and unparameterized
#      non-integral `CAST(... AS DECIMAL)`: Truncating/rounding or overflowing
#      `DECIMAL(p, s)` alters comparison truth values; unparameterized DECIMAL
#      defaults vary by dialect (e.g., DuckDB `DECIMAL(18, 3)` vs. Spark
#      `DECIMAL(10, 0)`), so only integral values fitting `DECIMAL(10, 0)` pass.
#    - Lossy `DOUBLE` casts and scientific-notation literals (`1.00000001e0`)
#      on `FloatType` (float32) columns, or float32 overflows: DuckDB widens
#      `FLOAT` columns to float64 for `DOUBLE` casts and scientific literals;
#      rounding an exact float64 down to float32 would drop matching rows in
#      SELECT or mis-delete rows in DELETE.
#    - Timezone-aware timestamps/times and temporal nodes with custom `format`
#      or `zone` arguments: Custom format strings are not parsed and TZ offsets
#      require session-timezone conversion.
#    - Negative string literals (`-'123'`), unsupported cast targets,
#      cross-type mismatches (e.g., string literal on an `INT` column), and
#      non-literal operands.
#
# 3. Operators & Predicates
#    - Positive `isnan(col)` / `col IS NAN` and double-negated
#      `NOT (NOT isnan(col))`: Only top-level `NOT isnan(col)` (`negated=False`)
#      is pushed; positive `IsNaN` falls back to DuckDB to avoid
#      PyIceberg/PyArrow `IsNaN` rewrite edge cases.
#    - `IS <expr>` other than `IS NULL` or `IS TRUE`/`IS FALSE` on `BooleanType`.
#    - Null-safe equality (`<=>`, `IS [NOT] DISTINCT FROM`) on
#      `FloatType`/`DoubleType` with non-NULL literals: IEEE-754/DuckDB `NaN`
#      equivalence (`NaN <=> NaN` is TRUE, `NaN <=> 1.0` is FALSE) requires
#      special `NaN` handling not emitted here.
#    - Negated ordering (`NOT (f < c)`, `NOT (f <= c)`, `NOT (f > c)`,
#      `NOT (f >= c)`) and negated `BETWEEN` on `FloatType`/`DoubleType`:
#      `rewrite_not(Not(LessThan(f, c)))` yields `GreaterThanOrEqual(f, c)`,
#      which excludes `NaN`, whereas IEEE-754 `NOT (NaN < c)` is `TRUE`.
#    - `IN` with subqueries, struct/array fields (`field`), empty lists, or any
#      NULL/uncoercible item (`NOT IN (..., NULL)` is always UNKNOWN in 3VL).
#    - `ILIKE`, `LIKE ... ESCAPE ...`, and `LIKE` patterns with leading/middle
#      wildcards (`%foo`, `a%b`, `a_b`, `%`) or backslashes (`\`): PyIceberg
#      only supports case-sensitive `EqualTo` or pure-prefix `StartsWith`, and
#      `\` is rejected because Spark/Databricks treat it as the default escape.
#    - Bare non-Boolean columns and all other AST expressions (`CASE`,
#      `REGEXP`, `EXISTS`, scalar/window/aggregate functions, etc.).
#
# 4. Strict Native vs. SELECT Pushdown Differences
#    - `try_native_iceberg_filter` refuses the entire predicate if any piece is
#      unsupported, disables nested structs, and rejects `OR` predicates
#      containing a float/double column without explicit `IsNaN`/`NotNaN`
#      handling because native DML evaluates `Not(filter)` on surviving rows.
#    - `build_select_pushdown_filter` pushes safe top-level `AND` conjuncts
#      individually and relaxes float `!=` / `NOT IN` to `NotNull` (nullable
#      top-level float) or `AlwaysTrue` (required/nested float, omitted) so
#      Parquet row-group min/max stats cannot prune files containing `NaN`.
# ---------------------------------------------------------------------------


def _extract_column_parts(node: exp.Expression) -> t.Optional[t.List[str]]:
    node = IcebergSQLParser.unwrap_parens(node)
    if isinstance(node, exp.Column):
        return [p.name for p in node.parts]
    if isinstance(node, exp.Dot):
        parts: t.List[str] = []
        for part in node.flatten():
            if isinstance(part, exp.Column):
                parts.extend(p.name for p in part.parts)
            elif isinstance(part, exp.Identifier):
                parts.append(part.name)
            else:
                return None
        return parts or None
    return None


def _walk_struct_path(
    parts: t.Sequence[str],
    schema_by_lower: t.Dict[str, NestedField],
) -> t.Optional[t.Tuple[str, NestedField]]:
    top_field = schema_by_lower.get(parts[0].lower())
    if top_field is None or not isinstance(top_field.field_type, StructType):
        return None
    current_field = top_field
    current_type: IcebergType = top_field.field_type
    effective_required = top_field.required
    canonical_parts = [top_field.name]
    for sub in parts[1:]:
        if not isinstance(current_type, StructType):
            return None
        sub_lower = sub.lower()
        child = next((f for f in current_type.fields if f.name.lower() == sub_lower), None)
        if child is None:
            return None
        canonical_parts.append(child.name)
        current_field = child
        current_type = child.field_type
        effective_required = effective_required and child.required
    # Reject TIMESTAMPTZ (local-TZ vs UTC), UUID (no PyArrow filter kernels),
    # and non-primitive leaf fields (PyIceberg row filters require primitive leaves).
    if isinstance(current_type, (TimestamptzType, UUIDType)) or not current_type.is_primitive:
        return None
    if current_field.required != effective_required:
        current_field = current_field.model_copy(update={"required": effective_required})
    return ".".join(canonical_parts), current_field


def _resolve_pushdown_column(
    node: exp.Expression,
    schema_by_lower: t.Dict[str, NestedField],
    target_alias_lower: t.Optional[str],
    struct_cols: t.Set[str],
    tz_cols: t.Set[str],
    allow_nested_struct: bool = False,
    target_qualifiers: t.Optional[t.Tuple[str, ...]] = None,
) -> t.Optional[t.Tuple[str, NestedField]]:
    parts = _extract_column_parts(node)
    if not parts:
        return None

    def _resolve_rem(rem: t.Sequence[str]) -> t.Optional[t.Tuple[str, NestedField]]:
        if len(rem) == 1:
            col_lower = rem[0].lower()
            # Exclude TIMESTAMPTZ (UTC vs local-TZ mismatch), UUID (no PyArrow compute
            # filter kernels), and top-level StructType (no direct struct predicates).
            if col_lower in tz_cols or col_lower in struct_cols:
                return None
            field = schema_by_lower.get(col_lower)
            if field is not None and not allow_nested_struct and "." in field.name:
                return None
            return (field.name, field) if field is not None else None
        # Nested struct paths (`alias.s.a` / `s.a`) are allowed only on SELECT scans; native
        # DML disables them so NULL parent structs keep exact SQL 3VL in DuckDB.
        if allow_nested_struct:
            return _walk_struct_path(rem, schema_by_lower)
        return None

    if len(parts) == 1:
        return _resolve_rem(parts)

    head_lower = parts[0].lower()
    if target_qualifiers and len(parts) >= 3:
        parts_lower = tuple(p.lower() for p in parts)
        prefixes: t.List[t.Tuple[str, ...]] = [target_qualifiers]
        if len(target_qualifiers) >= 3:
            prefixes.append(target_qualifiers[1:])
        for prefix in prefixes:
            plen = len(prefix)
            if plen >= 2 and len(parts) > plen and parts_lower[:plen] == prefix:
                return _resolve_rem(parts[plen:])

    if target_alias_lower and head_lower == target_alias_lower:
        # Refuse when table alias matches a struct column name (`alias.field` is ambiguous).
        if target_alias_lower in struct_cols:
            return None
        return _resolve_rem(parts[1:])

    # Allow unqualified nested struct paths (`s.a`) on SELECT scans only.
    if allow_nested_struct and head_lower in struct_cols:
        return _walk_struct_path(parts, schema_by_lower)
    return None


def _extract_isnan_target(node: exp.Expression) -> t.Optional[exp.Expression]:
    node = IcebergSQLParser.unwrap_parens(node)
    if isinstance(node, exp.IsNan):
        return node.this
    if (
        isinstance(node, exp.Is)
        and isinstance(node.expression, exp.Column)
        and not node.expression.table
        and not node.expression.db
        and not node.expression.catalog
        and node.expression.name.upper() == "NAN"
    ):
        return node.this
    return None


def _extract_raw_str(node: exp.Expression) -> t.Optional[str]:
    node = IcebergSQLParser.unwrap_parens(node)
    return node.this if isinstance(node, exp.Literal) and node.is_string else None


def _unwrap_literal_with_sign(node: exp.Expression) -> t.Tuple[bool, t.Optional[exp.Literal]]:
    node = IcebergSQLParser.unwrap_parens(node)
    neg = False
    if isinstance(node, exp.Neg):
        neg = True
        node = IcebergSQLParser.unwrap_parens(node.this)
    if isinstance(node, exp.Literal):
        return neg, node
    return False, None


def _extract_int_param(param: exp.Expression) -> t.Optional[int]:
    if isinstance(param, exp.DataTypeParam):
        param = param.this
    if isinstance(param, exp.Literal) and param.is_int:
        return int(param.this)
    return None


def _coerce_decimal_for_col(d: Decimal, col_type: DecimalType) -> t.Tuple[bool, t.Optional[Decimal]]:
    # Reject NaN/Inf and values that lose precision when rescaled or overflow DECIMAL(p, s);
    # rounding or overflowing a literal changes SQL comparison truth values.
    if not d.is_finite():
        return False, None
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, 80)
        try:
            rescaled = d.quantize(Decimal(1).scaleb(-col_type.scale), rounding=ROUND_HALF_UP)
            if rescaled != d:
                return False, None
            if abs(rescaled) >= Decimal(10) ** (col_type.precision - col_type.scale):
                return False, None
        except InvalidOperation:
            return False, None
    return True, rescaled


def _coerce_float_for_col(
    fval: float,
    col_type: IcebergType,
    *,
    strict_double: bool = False,
) -> t.Tuple[bool, t.Any]:
    # Reject non-finite values; PyIceberg bounds do not preserve IEEE-754 NaN/Inf rules.
    if not math.isfinite(fval):
        return False, None
    if isinstance(col_type, FloatType):
        try:
            f32 = struct.unpack("f", struct.pack("f", fval))[0]
        except OverflowError:
            return False, None
        if not math.isfinite(f32):
            return False, None
        # When `strict_double` is set (CAST(... AS DOUBLE) or scientific literal), DuckDB widens
        # FloatType to float64; reject if float32 rounding loses precision so rows aren't mis-filtered.
        if strict_double and f32 != fval:
            return False, None
        return True, f32
    return True, fval


def _coerce_int_for_col(v: int, col_type: IcebergType) -> t.Tuple[bool, t.Any]:
    # Enforce 32-bit / 64-bit bounds: PyIceberg folds out-of-range ints to AlwaysTrue/AlwaysFalse,
    # which breaks SQL 3VL on NULL rows (e.g., deleting NULL rows under Not(...)).
    if isinstance(col_type, IntegerType):
        return (True, v) if (-(1 << 31) <= v <= (1 << 31) - 1) else (False, None)
    if isinstance(col_type, LongType):
        return (True, v) if (-(1 << 63) <= v <= (1 << 63) - 1) else (False, None)
    if isinstance(col_type, DecimalType):
        return _coerce_decimal_for_col(Decimal(v), col_type)
    if isinstance(col_type, (FloatType, DoubleType)):
        try:
            fval = float(v)
        except OverflowError:
            return False, None
        # Integers outside DuckDB HUGEINT/UHUGEINT [-2^127, 2^128-1] parse as DOUBLE,
        # widening FloatType comparisons to float64.
        strict_double = v < -(1 << 127) or v >= (1 << 128)
        return _coerce_float_for_col(fval, col_type, strict_double=strict_double)
    # Reject integer literals against non-numeric columns (e.g., String/Date/Boolean/Binary).
    return False, None


def _parse_iso_timestamp_naive(raw: str) -> t.Optional[str]:
    """Parses naive ISO-8601 timestamps matching DuckDB's (' ', 'T', 't') date-time separator rules."""
    s = raw.strip()
    if "," in s or len(s) < 10 or s[4] != "-" or s[7] != "-":
        return None
    if len(s) > 10 and (s[10] not in (" ", "T", "t") or ":" not in s[11:]):
        return None
    try:
        dt = datetime.datetime.fromisoformat(s)
    except ValueError:
        return None
    return dt.isoformat() if dt.tzinfo is None else None


def _parse_iso_time_duckdb(raw: str) -> t.Optional[str]:
    """Parses naive HH:MM[:SS[.ffffff]] times matching DuckDB rules (rejects '12', '120000', 'T12:00:00')."""
    s = raw.strip()
    if "," in s or ":" not in s or not s[0].isdigit() or s.startswith("24:"):
        return None
    try:
        tm = datetime.time.fromisoformat(s)
    except ValueError:
        return None
    return tm.isoformat() if tm.tzinfo is None else None


def _parse_uuid_duckdb(raw: str) -> t.Optional[UUID]:
    """Parses UUID strings matching DuckDB rules (rejects prefixed 'urn:...' / 'uuid:...' forms)."""
    s = raw.strip()
    if ":" in s:
        return None
    try:
        return UUID(s)
    except ValueError:
        return None


def extract_pushdown_literal(node: exp.Expression, col_type: IcebergType) -> t.Tuple[bool, t.Any]:
    """Converts a sqlglot literal/temporal/CAST AST node into a PyIceberg-bindable Python primitive."""
    node = IcebergSQLParser.unwrap_parens(node)

    # Reject bare NULL literals in value comparisons / IN (`col = NULL` is UNKNOWN in 3VL).
    if isinstance(node, exp.Null):
        return False, None

    cast_target: t.Optional[str] = None
    inner: t.Optional[exp.Expression] = None

    if isinstance(node, (exp.Cast, exp.TryCast)) and isinstance(node.to, exp.DataType):
        t_type = node.to.this
        cast_target = (t_type.value if hasattr(t_type, "value") else str(t_type)).upper()
        inner = node.this
    elif isinstance(node, (exp.Date, exp.DateStrToDate)):
        cast_target, inner = "DATE", node.this
    # Exclude custom `format`/`zone` temporal casts: formats aren't parsed and TZ requires conversion.
    elif isinstance(node, exp.TsOrDsToDate) and not node.args.get("format"):
        cast_target, inner = "DATE", node.this
    elif isinstance(node, exp.Timestamp) and not node.args.get("zone"):
        cast_target, inner = "TIMESTAMP", node.this
    elif isinstance(node, exp.TsOrDsToTimestamp) and not node.args.get("format"):
        cast_target, inner = "TIMESTAMP", node.this
    elif isinstance(node, exp.Time):
        cast_target, inner = "TIME", node.this

    if cast_target is not None and inner is not None:
        raw_s = _extract_raw_str(inner)
        try:
            if cast_target == "DATE" and raw_s is not None:
                d = datetime.date.fromisoformat(raw_s.strip())
                if isinstance(col_type, DateType):
                    return True, d.isoformat()
                if isinstance(col_type, TimestampType):
                    return True, datetime.datetime(d.year, d.month, d.day).isoformat()
                return False, None

            if cast_target in ("TIMESTAMP", "TIMESTAMPNTZ", "DATETIME") and raw_s is not None:
                if not isinstance(col_type, TimestampType):
                    return False, None
                parsed = _parse_iso_timestamp_naive(raw_s)
                # Reject timezone-aware timestamps and non-standard separators; only naive TimestampType literals are supported.
                return (True, parsed) if parsed is not None else (False, None)

            if cast_target == "TIME" and raw_s is not None:
                if not isinstance(col_type, TimeType):
                    return False, None
                parsed_tm = _parse_iso_time_duckdb(raw_s)
                # Reject timezone-aware or short hour-only time strings that DuckDB evaluates to NULL.
                return (True, parsed_tm) if parsed_tm is not None else (False, None)

            if cast_target in ("DECIMAL", "NUMERIC") and isinstance(col_type, DecimalType):
                if raw_s is not None:
                    stripped_s = raw_s.strip()
                    if not stripped_s.isascii():
                        return False, None
                    raw_d = Decimal(stripped_s)
                else:
                    neg_lit, lit = _unwrap_literal_with_sign(inner)
                    if lit is None or lit.is_string or not (lit.is_int or lit.is_number):
                        return False, None
                    raw_lit = f"-{lit.this}" if neg_lit else lit.this
                    if lit.is_number and (
                        "e" in raw_lit or "E" in raw_lit or len(raw_lit.lstrip("-+").replace(".", "")) > 38
                    ):
                        # DuckDB parses scientific and >38-digit numeric literals as DOUBLE before CAST to DECIMAL.
                        return False, None
                    raw_d = Decimal(raw_lit)
                if not raw_d.is_finite():
                    return False, None
                cast_params = node.to.expressions if isinstance(node, (exp.Cast, exp.TryCast)) else []
                with localcontext() as ctx:
                    ctx.prec = max(ctx.prec, 80)
                    if cast_params:
                        p = _extract_int_param(cast_params[0])
                        s = _extract_int_param(cast_params[1]) if len(cast_params) >= 2 else 0
                        if p is None or s is None or p <= 0 or p > 38 or s < 0 or s > p:
                            return False, None
                        cast_d = raw_d.quantize(Decimal(1).scaleb(-s), rounding=ROUND_HALF_UP)
                        if abs(cast_d) >= Decimal(10) ** (p - s):
                            return False, None
                    else:
                        # Unparameterized `CAST(x AS DECIMAL)` differs across dialects (e.g. DuckDB
                        # defaults to DECIMAL(18, 3) vs Spark DECIMAL(10, 0)), so reject fractional
                        # values or integers >= 10^10 rather than guessing precision/scale.
                        if raw_d != raw_d.to_integral_value() or abs(raw_d) >= Decimal(10) ** 10:
                            return False, None
                        cast_d = raw_d
                return _coerce_decimal_for_col(cast_d, col_type)

            if cast_target in _INT_CAST_BOUNDS:
                if isinstance(col_type, (IntegerType, LongType, DecimalType, FloatType, DoubleType)):
                    if raw_s is not None:
                        stripped_s = raw_s.strip()
                        if not stripped_s.isascii():
                            return False, None
                        v = int(stripped_s)
                    else:
                        neg_lit, lit = _unwrap_literal_with_sign(inner)
                        if lit is None or not lit.is_int:
                            return False, None
                        v = -int(lit.this) if neg_lit else int(lit.this)
                    lo, hi = _INT_CAST_BOUNDS[cast_target]
                    # Reject integer casts that overflow the target cast width (runtime overflow/error).
                    if not (lo <= v <= hi):
                        return False, None
                    return _coerce_int_for_col(v, col_type)
                return False, None

            if cast_target in ("FLOAT", "DOUBLE", "REAL") and isinstance(col_type, (FloatType, DoubleType)):
                if raw_s is not None:
                    stripped_s = raw_s.strip()
                    if not stripped_s.isascii():
                        return False, None
                    fval = float(stripped_s)
                else:
                    neg_lit, lit = _unwrap_literal_with_sign(inner)
                    if lit is None or lit.is_string or not (lit.is_int or lit.is_number):
                        return False, None
                    fval = float(f"-{lit.this}" if neg_lit else lit.this)
                if not math.isfinite(fval):
                    return False, None
                if cast_target in ("FLOAT", "REAL"):
                    try:
                        fval = struct.unpack("f", struct.pack("f", fval))[0]
                    except OverflowError:
                        return False, None
                    if not math.isfinite(fval):
                        return False, None
                # Use strict_double for CAST(... AS DOUBLE) because DuckDB promotes FloatType columns to float64.
                return _coerce_float_for_col(fval, col_type, strict_double=(cast_target == "DOUBLE"))

            if cast_target == "UUID" and isinstance(col_type, UUIDType) and raw_s is not None:
                parsed_uid = _parse_uuid_duckdb(raw_s)
                return (True, parsed_uid) if parsed_uid is not None else (False, None)

            if cast_target in ("VARCHAR", "TEXT", "STRING", "CHAR") and isinstance(col_type, StringType) and raw_s is not None:
                return True, raw_s

            if cast_target in ("BOOLEAN", "BOOL") and isinstance(col_type, BooleanType):
                if isinstance(inner, exp.Boolean):
                    return True, bool(inner.this)
                if raw_s is not None and raw_s.strip().lower() in ("true", "false"):
                    return True, raw_s.strip().lower() == "true"
        except (ValueError, InvalidOperation):
            return False, None
        return False, None

    if isinstance(node, exp.Boolean):
        return (True, bool(node.this)) if isinstance(col_type, BooleanType) else (False, None)

    if isinstance(node, exp.HexString):
        if isinstance(col_type, (BinaryType, FixedType)):
            try:
                raw_bytes = bytes.fromhex(node.this)
            except ValueError:
                return False, None
            if isinstance(col_type, FixedType) and len(raw_bytes) != len(col_type):
                return False, None
            return True, raw_bytes
        return False, None

    neg, lit_node = _unwrap_literal_with_sign(node)
    if lit_node is None:
        return False, None
    node = lit_node

    if node.is_string:
        # Unary minus on a string literal (`-'123'`) is not pushed down.
        if neg:
            return False, None
        s = node.this
        try:
            if isinstance(col_type, StringType):
                return True, s
            if isinstance(col_type, DateType):
                return True, datetime.date.fromisoformat(s.strip()).isoformat()
            if isinstance(col_type, TimestampType):
                parsed = _parse_iso_timestamp_naive(s)
                return (True, parsed) if parsed is not None else (False, None)
            if isinstance(col_type, TimeType):
                parsed_tm = _parse_iso_time_duckdb(s)
                return (True, parsed_tm) if parsed_tm is not None else (False, None)
            if isinstance(col_type, UUIDType):
                parsed_uid = _parse_uuid_duckdb(s)
                return (True, parsed_uid) if parsed_uid is not None else (False, None)
        except ValueError:
            return False, None
        # Reject string literals against numeric/boolean/binary/timestamptz columns.
        return False, None

    if node.is_int:
        try:
            ival = -int(node.this) if neg else int(node.this)
            return _coerce_int_for_col(ival, col_type)
        except (ValueError, InvalidOperation):
            return False, None

    if node.is_number:
        raw_num = f"-{node.this}" if neg else node.this
        is_sci = "e" in raw_num or "E" in raw_num
        sig_digits = len(raw_num.lstrip("-+").replace(".", ""))
        if isinstance(col_type, DecimalType):
            # Scientific-notation and >38-digit literals parse as DOUBLE in SQL/DuckDB and widen DECIMAL to DOUBLE.
            if is_sci or sig_digits > 38:
                return False, None
            try:
                return _coerce_decimal_for_col(Decimal(raw_num), col_type)
            except InvalidOperation:
                return False, None
        if isinstance(col_type, (FloatType, DoubleType)):
            return _coerce_float_for_col(
                float(raw_num),
                col_type,
                # Scientific-notation and >38-digit decimals parse as DOUBLE in SQL/DuckDB and widen FloatType to float64.
                strict_double=(is_sci or sig_digits > 38),
            )
        return False, None

    return False, None


def _ast_to_iceberg_expr(
    node: exp.Expression,
    schema_by_lower: t.Dict[str, NestedField],
    target_alias_lower: t.Optional[str],
    struct_cols: t.Set[str],
    tz_cols: t.Set[str],
    allow_nested_struct: bool = False,
    negated: bool = False,
    target_qualifiers: t.Optional[t.Tuple[str, ...]] = None,
) -> t.Optional[BooleanExpression]:
    node = IcebergSQLParser.unwrap_parens(node)

    def _recur(sub: exp.Expression, *, sub_negated: bool = negated) -> t.Optional[BooleanExpression]:
        return _ast_to_iceberg_expr(
            sub, schema_by_lower, target_alias_lower, struct_cols, tz_cols,
            allow_nested_struct=allow_nested_struct, negated=sub_negated, target_qualifiers=target_qualifiers,
        )

    def _resolve_col(col_expr: exp.Expression) -> t.Optional[t.Tuple[str, NestedField]]:
        return _resolve_pushdown_column(
            col_expr, schema_by_lower, target_alias_lower, struct_cols, tz_cols,
            allow_nested_struct=allow_nested_struct, target_qualifiers=target_qualifiers,
        )

    if isinstance(node, exp.Boolean):
        return AlwaysTrue() if node.this else AlwaysFalse()

    if isinstance(node, exp.And):
        left = _recur(node.left)
        right = _recur(node.right)
        return And(left, right) if (left is not None and right is not None) else None

    if isinstance(node, exp.Or):
        left = _recur(node.left)
        right = _recur(node.right)
        return Or(left, right) if (left is not None and right is not None) else None

    if isinstance(node, exp.Not):
        isnan_target = _extract_isnan_target(node.this)
        if isnan_target is not None:
            # Only top-level `NOT isnan(col)` (`negated=False`) is pushed; double-negated
            # `NOT (NOT isnan(col))` and bare `isnan(col)` fall back to DuckDB.
            if negated:
                return None
            resolved = _resolve_col(isnan_target)
            if resolved is not None and isinstance(resolved[1].field_type, (FloatType, DoubleType)):
                ref_name, field = resolved
                return NotNaN(ref_name) if field.required else And(NotNull(ref_name), NotNaN(ref_name))
            return None
        inner = _recur(node.this, sub_negated=not negated)
        return Not(inner) if inner is not None else None

    if isinstance(node, exp.Is):
        if isinstance(node.expression, exp.Null):
            resolved = _resolve_col(node.this)
            return IsNull(resolved[0]) if resolved is not None else None
        if isinstance(node.expression, exp.Boolean):
            resolved = _resolve_col(node.this)
            if resolved is not None and isinstance(resolved[1].field_type, BooleanType):
                ref_name, field = resolved
                eq_expr = EqualTo(ref_name, bool(node.expression.this))
                return eq_expr if field.required else And(NotNull(ref_name), eq_expr)
        # Other `IS <expr>` forms (e.g., positive `col IS NAN`, non-Boolean `IS TRUE`) fall back to DuckDB.
        return None

    if isinstance(node, (exp.NullSafeEQ, exp.NullSafeNEQ)):
        is_eq = isinstance(node, exp.NullSafeEQ)
        resolved = _resolve_col(node.left)
        other = node.right
        if resolved is None:
            resolved = _resolve_col(node.right)
            other = node.left
        if resolved is None:
            return None
        ref_name, field = resolved
        other = IcebergSQLParser.unwrap_parens(other)
        if isinstance(other, exp.Null):
            return IsNull(ref_name) if is_eq else NotNull(ref_name)
        # Reject `<=>` / `IS [NOT] DISTINCT FROM` on Float/Double with non-NULL literals:
        # DuckDB treats `NaN <=> NaN` as TRUE and `NaN <=> 1.0` as FALSE without extra NaN guards.
        if isinstance(field.field_type, (FloatType, DoubleType)):
            return None
        ok, val = extract_pushdown_literal(other, field.field_type)
        if not ok:
            return None
        if is_eq:
            eq_expr = EqualTo(ref_name, val)
            return eq_expr if field.required else And(NotNull(ref_name), eq_expr)
        neq_expr = NotEqualTo(ref_name, val)
        return neq_expr if field.required else Or(IsNull(ref_name), neq_expr)

    if type(node) in _CMP_TO_ICEBERG:
        fwd_cls, rev_cls = _CMP_TO_ICEBERG[type(node)]
        resolved = _resolve_col(node.left)
        if resolved is not None:
            ref_name, field = resolved
            # Reject negated ordering on Float/Double (`NOT (f < c)`): `rewrite_not` flips `<`
            # into `>=`, which excludes `NaN`, whereas IEEE-754 `NOT (NaN < c)` is `TRUE`.
            if negated and isinstance(node, _ORDERING_CMP_TYPES) and isinstance(field.field_type, (FloatType, DoubleType)):
                return None
            ok, val = extract_pushdown_literal(node.right, field.field_type)
            return fwd_cls(ref_name, val) if ok else None
        resolved = _resolve_col(node.right)
        if resolved is not None:
            ref_name, field = resolved
            # Same `rewrite_not` + IEEE-754 `NaN` reason as above for literal-on-left ordering.
            if negated and isinstance(node, _ORDERING_CMP_TYPES) and isinstance(field.field_type, (FloatType, DoubleType)):
                return None
            ok, val = extract_pushdown_literal(node.left, field.field_type)
            return rev_cls(ref_name, val) if ok else None
        return None

    if isinstance(node, exp.Between):
        resolved = _resolve_col(node.this)
        if resolved is None:
            return None
        ref_name, field = resolved
        # Reject `NOT (f BETWEEN lo AND hi)` on Float/Double: `rewrite_not` excludes `NaN`,
        # whereas IEEE-754 `NOT (NaN BETWEEN lo AND hi)` evaluates to `TRUE`.
        if negated and isinstance(field.field_type, (FloatType, DoubleType)):
            return None
        ok_lo, lo = extract_pushdown_literal(node.args["low"], field.field_type)
        ok_hi, hi = extract_pushdown_literal(node.args["high"], field.field_type)
        if ok_lo and ok_hi:
            if node.args.get("symmetric"):
                try:
                    if lo > hi:
                        lo, hi = hi, lo
                except TypeError:
                    return None
            return And(GreaterThanOrEqual(ref_name, lo), LessThanOrEqual(ref_name, hi))
        return None

    if isinstance(node, exp.In):
        # Reject `IN (SELECT ...)`, `IN UNNEST/field`, and empty `IN ()` lists.
        if node.args.get("query") or node.args.get("field") or not node.expressions:
            return None
        resolved = _resolve_col(node.this)
        if resolved is None:
            return None
        ref_name, field = resolved
        vals: t.List[t.Any] = []
        for item in node.expressions:
            ok, val = extract_pushdown_literal(item, field.field_type)
            # Abort the whole IN if any element is NULL or uncoercible (`NOT IN (..., NULL)` is UNKNOWN in 3VL).
            if not ok:
                return None
            vals.append(val)
        return In(ref_name, vals)

    # Reject `ILIKE` (only case-sensitive `type(node) is exp.Like`) and custom `ESCAPE` clauses.
    if type(node) is exp.Like and not node.args.get("escape"):
        resolved = _resolve_col(node.this)
        pat = _extract_raw_str(node.expression)
        if resolved is not None and isinstance(resolved[1].field_type, StringType) and pat is not None:
            ref_name = resolved[0]
            like_expr: t.Optional[BooleanExpression] = None
            # Reject `%`, `_`, and `\` (Spark/Databricks default escape) in exact/prefix patterns;
            # PyIceberg only expresses exact `EqualTo` or non-empty pure-prefix `StartsWith`.
            if not any(ch in pat for ch in ("%", "_", "\\")):
                like_expr = EqualTo(ref_name, pat)
            elif pat.endswith("%"):
                prefix = pat.rstrip("%")
                if prefix and not any(ch in prefix for ch in ("%", "_", "\\")):
                    like_expr = StartsWith(ref_name, prefix)
            if like_expr is not None:
                return Not(like_expr) if node.args.get("negate") else like_expr
        return None

    if isinstance(node, exp.Column):
        resolved = _resolve_col(node)
        # Only bare Boolean columns (`WHERE flag`) translate to `EqualTo(flag, True)`.
        if resolved is not None and isinstance(resolved[1].field_type, BooleanType):
            return EqualTo(resolved[0], True)
        return None

    # All remaining AST nodes (positive `isnan()`, arithmetic, CASE, REGEXP, subqueries, functions, etc.)
    # are unsupported and fall back to DuckDB.
    return None


def _collect_null_guarded_cols(
    expr: BooleanExpression,
    nullable_cols: t.Set[str],
    in_or: bool = False,
) -> t.Set[str]:
    """Finds nullable columns where PyIceberg omits BoundIsNull rescue or positive terms appear in OR."""
    guarded: t.Set[str] = set()

    def _walk(node: BooleanExpression, inside_or: bool) -> None:
        if isinstance(node, And):
            _walk(node.left, inside_or)
            _walk(node.right, inside_or)
        elif isinstance(node, Or):
            _walk(node.left, True)
            _walk(node.right, True)
        elif isinstance(node, Not):
            _walk(node.child, inside_or)
        elif isinstance(getattr(node, "term", None), Reference):
            col_lower = node.term.name.lower()
            if col_lower in nullable_cols and (
                inside_or or isinstance(node, (IsNull, NotNull, NotEqualTo, NotIn, NotStartsWith))
            ):
                guarded.add(col_lower)

    _walk(expr, in_or)
    return guarded


def _inject_not_null_for_sql_3vl(
    expr: BooleanExpression,
    nullable_cols: t.Set[str],
    float_cols: t.Optional[t.Set[str]] = None,
    in_or: bool = False,
    force_not_null_cols: t.Optional[t.Set[str]] = None,
) -> BooleanExpression:
    """Bridges SQL 3VL (NULL), IEEE 754 (NaN), and PyIceberg complementary-filter semantics."""
    if isinstance(expr, And):
        # Preserve already-guarded And(NotNull(col), pred) on the same column without double-wrapping
        if (
            isinstance(expr.left, NotNull)
            and isinstance(expr.left.term, Reference)
            and isinstance(getattr(expr.right, "term", None), Reference)
            and expr.left.term.name.lower() == expr.right.term.name.lower()
        ):
            col_lower = expr.left.term.name.lower()
            is_float = bool(float_cols and col_lower in float_cols)
            if isinstance(expr.right, NotNaN) or (not is_float and isinstance(expr.right, _FLOAT_CMP_TYPES)):
                return expr
        return And(
            _inject_not_null_for_sql_3vl(
                expr.left, nullable_cols, float_cols, in_or=in_or, force_not_null_cols=force_not_null_cols
            ),
            _inject_not_null_for_sql_3vl(
                expr.right, nullable_cols, float_cols, in_or=in_or, force_not_null_cols=force_not_null_cols
            ),
        )
    if isinstance(expr, Or):
        return Or(
            _inject_not_null_for_sql_3vl(
                expr.left, nullable_cols, float_cols, in_or=True, force_not_null_cols=force_not_null_cols
            ),
            _inject_not_null_for_sql_3vl(
                expr.right, nullable_cols, float_cols, in_or=True, force_not_null_cols=force_not_null_cols
            ),
        )
    if isinstance(expr.term if hasattr(expr, "term") else None, Reference):
        col_lower = expr.term.name.lower()
        is_float = bool(float_cols and col_lower in float_cols)
        is_nullable = col_lower in nullable_cols
        needs_not_null = is_nullable and (
            in_or or (force_not_null_cols is not None and col_lower in force_not_null_cols)
        )
        if is_float and isinstance(expr, (NotEqualTo, NotIn)):
            guarded: BooleanExpression = Or(IsNaN(expr.term), expr)
            return And(NotNull(expr.term), guarded) if is_nullable else guarded
        if is_float and isinstance(expr, NotNull):
            return And(NotNull(expr.term), Or(IsNaN(expr.term), NotNaN(expr.term))) if is_nullable else AlwaysTrue()
        if is_float and isinstance(expr, _FLOAT_CMP_TYPES):
            guarded = And(NotNaN(expr.term), expr)
            return And(NotNull(expr.term), guarded) if needs_not_null else guarded
        if isinstance(expr, (NotEqualTo, NotIn, NotStartsWith)):
            return And(NotNull(expr.term), expr) if is_nullable else expr
        if needs_not_null and not isinstance(expr, (IsNull, NotNull, IsNaN, NotNaN)):
            return And(NotNull(expr.term), expr)
    return expr


def _build_schema_lookup(iceberg_tbl: PyIcebergTable):
    fields = iceberg_tbl.schema().fields
    schema_by_lower = {
        f.name.lower(): f
        for f in fields
        if isinstance(f.field_type, StructType) or f.field_type.is_primitive
    }
    struct_cols = {f.name.lower() for f in fields if isinstance(f.field_type, StructType)}
    # Block both TimestamptzType (local-TZ vs UTC mismatch) and UUIDType (no PyArrow kernels).
    tz_cols = {f.name.lower() for f in fields if isinstance(f.field_type, (TimestamptzType, UUIDType))}
    return schema_by_lower, struct_cols, tz_cols


def _contains_or(expr: BooleanExpression) -> bool:
    if isinstance(expr, Or):
        return True
    if isinstance(expr, And):
        return _contains_or(expr.left) or _contains_or(expr.right)
    if isinstance(expr, Not):
        return _contains_or(expr.child)
    return False


def _has_unmentioned_nan_float(expr: BooleanExpression, float_cols: t.Set[str]) -> bool:
    referenced: t.Set[str] = set()
    nan_mentioned: t.Set[str] = set()

    def _walk(node: BooleanExpression) -> None:
        if isinstance(node, (And, Or)):
            _walk(node.left)
            _walk(node.right)
        elif isinstance(node, Not):
            _walk(node.child)
        elif isinstance(getattr(node, "term", None), Reference):
            col_lower = node.term.name.lower()
            if col_lower in float_cols:
                referenced.add(col_lower)
                if isinstance(node, (IsNaN, NotNaN)):
                    nan_mentioned.add(col_lower)

    _walk(expr)
    return bool(referenced - nan_mentioned)


def _relax_float_scan_filter(expr: BooleanExpression, schema: Schema) -> BooleanExpression:
    """Relaxes float != / NOT IN on scans so Parquet min/max bounds cannot hide NaN rows."""
    if isinstance(expr, And):
        return And(
            _relax_float_scan_filter(expr.left, schema),
            _relax_float_scan_filter(expr.right, schema),
        )
    if isinstance(expr, Or):
        return Or(
            _relax_float_scan_filter(expr.left, schema),
            _relax_float_scan_filter(expr.right, schema),
        )
    if isinstance(expr, IsNull) and isinstance(expr.term, Reference) and "." in expr.term.name:
        try:
            field = schema.find_field(expr.term.name, case_sensitive=False)
        except ValueError:
            return expr
        # A schema-required nested subfield can still be NULL when an ancestor struct is NULL;
        # PyIceberg's binder would otherwise fold IsNull to AlwaysFalse.
        if field.required:
            return AlwaysTrue()
    if isinstance(expr, (NotEqualTo, NotIn)) and isinstance(expr.term, Reference):
        try:
            field = schema.find_field(expr.term.name, case_sensitive=False)
        except ValueError:
            return expr
        if isinstance(field.field_type, (FloatType, DoubleType)):
            # Float `!=` / `NOT IN` cannot be pushed safely on SELECT scans: Parquet min/max stats
            # could skip files whose `[c, NaN]` bounds appear equal, or PyArrow may drop NaN;
            # keep `NotNull` for optional top-level floats and `AlwaysTrue` for required/nested ones.
            return NotNull(expr.term) if (not field.required and "." not in expr.term.name) else AlwaysTrue()
    return expr


def try_native_iceberg_filter(
    where_exp: t.Union[exp.Where, exp.Condition],
    target_alias: str,
    iceberg_tbl: PyIcebergTable,
    dialect: t.Optional[DialectType] = None,
    target_qualifiers: t.Optional[t.Tuple[str, ...]] = None,
) -> t.Optional[BooleanExpression]:
    """Strict all-or-nothing pushdown for UPDATE/DELETE/fast-COUNT (with SQL 3VL + NaN safety)."""
    schema = iceberg_tbl.schema()
    schema_by_lower, struct_cols, tz_cols = _build_schema_lookup(iceberg_tbl)
    alias_lower = target_alias.lower() if target_alias else None
    cond_node = where_exp.this if isinstance(where_exp, exp.Where) else where_exp
    # Keep `allow_nested_struct=False`: native UPDATE/DELETE need exact 3VL on nullable parent structs.
    try:
        raw_expr = _ast_to_iceberg_expr(
            cond_node, schema_by_lower, alias_lower, struct_cols, tz_cols,
            target_qualifiers=target_qualifiers,
        )
        if raw_expr is None:
            return None
        rewritten = rewrite_not(raw_expr)
        float_cols = {f.name.lower() for f in schema.fields if isinstance(f.field_type, (FloatType, DoubleType))}
        nullable_cols = {f.name.lower() for f in schema.fields if not f.required}
        force_not_null_cols = _collect_null_guarded_cols(rewritten, nullable_cols)
        sql_safe_filter = _inject_not_null_for_sql_3vl(
            rewritten, nullable_cols, float_cols, force_not_null_cols=force_not_null_cols
        )
        # Reject OR filters touching a float column without explicit IsNaN/NotNaN guards:
        # native DML applies `Not(filter)` to keep surviving rows, where `NaN` can be mishandled.
        if float_cols and _contains_or(rewritten) and _has_unmentioned_nan_float(sql_safe_filter, float_cols):
            return None
        bind_iceberg_expr(schema, sql_safe_filter, case_sensitive=False)
        return sql_safe_filter
    except Exception:
        return None


def build_select_pushdown_filter(
    condition: t.Union[str, exp.Expression],
    target_alias: t.Optional[str],
    iceberg_tbl: PyIcebergTable,
    dialect: t.Optional[DialectType] = None,
    target_qualifiers: t.Optional[t.Tuple[str, ...]] = None,
) -> t.Optional[BooleanExpression]:
    """Per-conjunct pushdown for SELECT (safe predicates push down; DuckDB re-evaluates full WHERE)."""
    if isinstance(condition, exp.Expression):
        cond_ast = condition
    else:
        try:
            cond_ast = parse_one(condition, dialect=dialect)
        except Exception:
            return None

    schema = iceberg_tbl.schema()
    schema_by_lower, struct_cols, tz_cols = _build_schema_lookup(iceberg_tbl)
    alias_lower = target_alias.lower() if target_alias else None

    pushable: t.List[BooleanExpression] = []
    # Translate top-level AND conjuncts independently; unsupported conjuncts are skipped
    # because DuckDB re-evaluates the full WHERE clause after Iceberg file/row scanning.
    for conjunct in IcebergSQLParser.flatten_and_conjuncts(cond_ast):
        try:
            expr = _ast_to_iceberg_expr(
                conjunct, schema_by_lower, alias_lower, struct_cols, tz_cols,
                allow_nested_struct=True,
                target_qualifiers=target_qualifiers,
            )
            if expr is None:
                continue
            rewritten = rewrite_not(expr)
            relaxed = _relax_float_scan_filter(rewritten, schema)
            # Drop conjuncts relaxed to AlwaysTrue (e.g., `required_float != c`); no scan pruning left.
            if isinstance(relaxed, AlwaysTrue):
                continue
            bind_iceberg_expr(schema, relaxed, case_sensitive=False)
            pushable.append(relaxed)
        except Exception:
            continue

    if not pushable:
        return None
    return And(*pushable) if len(pushable) > 1 else pushable[0]
