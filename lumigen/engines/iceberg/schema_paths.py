from __future__ import annotations
import typing as t
import pyarrow as pa
from sqlglot import exp
from pyiceberg.types import (
    DecimalType,
    DoubleType,
    FloatType,
    IntegerType,
    ListType,
    LongType,
    MapType,
    StructType,
)

from engines.iceberg.parser import IcebergSQLParser


_SCOPE_TYPES = (exp.Select, exp.Update, exp.Delete)

_ALWAYS_FLOAT_EXPRS = tuple(
    cls
    for cls in (
        exp.Corr,
        getattr(exp, "CovarPop", None),
        getattr(exp, "CovarSamp", None),
        getattr(exp, "RegrAvgx", None),
        getattr(exp, "RegrAvgy", None),
        getattr(exp, "RegrIntercept", None),
        getattr(exp, "RegrR2", None),
        getattr(exp, "RegrSlope", None),
        getattr(exp, "RegrSxx", None),
        getattr(exp, "RegrSxy", None),
        getattr(exp, "RegrSyy", None),
        getattr(exp, "Degrees", None),
        getattr(exp, "Radians", None),
        getattr(exp, "Cot", None),
        getattr(exp, "Pow", None),
        getattr(exp, "Sqrt", None),
        getattr(exp, "Cbrt", None),
        getattr(exp, "Exp", None),
        getattr(exp, "Ln", None),
        getattr(exp, "Log", None),
        getattr(exp, "Sin", None),
        getattr(exp, "Cos", None),
        getattr(exp, "Tan", None),
        getattr(exp, "Asin", None),
        getattr(exp, "Acos", None),
        getattr(exp, "Atan", None),
        getattr(exp, "Atan2", None),
        getattr(exp, "Sinh", None),
        getattr(exp, "Cosh", None),
        getattr(exp, "Tanh", None),
        getattr(exp, "Asinh", None),
        getattr(exp, "Acosh", None),
        getattr(exp, "Atanh", None),
        getattr(exp, "Skewness", None),
        getattr(exp, "Kurtosis", None),
        exp.Avg,
        exp.Stddev,
        exp.StddevPop,
        exp.StddevSamp,
        exp.Variance,
        exp.VariancePop,
    )
    if cls is not None
)

_UNARY_FLOAT_EXPRS = tuple(
    cls
    for cls in (
        exp.Neg,
        exp.Abs,
        exp.Round,
        getattr(exp, "Floor", None),
        getattr(exp, "Ceil", None),
        getattr(exp, "Trunc", None),
        getattr(exp, "FirstValue", None),
        getattr(exp, "LastValue", None),
        getattr(exp, "NthValue", None),
        exp.Filter,
        exp.Window,
        exp.Order,
        getattr(exp, "Distinct", None),
        getattr(exp, "Mode", None),
        exp.IgnoreNulls,
        exp.RespectNulls,
        exp.Min,
        exp.Max,
        exp.Sum,
        exp.First,
        exp.Last,
        exp.AnyValue,
        exp.Median,
        exp.Quantile,
        exp.PercentileCont,
        exp.PercentileDisc,
        exp.ArgMax,
        exp.ArgMin,
    )
    if cls is not None
)

_LAG_LEAD_EXPRS = tuple(
    cls for cls in (getattr(exp, "Lag", None), getattr(exp, "Lead", None)) if cls is not None
)

_NUMERIC_RESULT_EXPRS = tuple(
    cls
    for cls in (
        exp.Count,
        exp.Length,
        getattr(exp, "RowNumber", None),
        getattr(exp, "Rank", None),
        getattr(exp, "DenseRank", None),
        getattr(exp, "Ntile", None),
        getattr(exp, "Sign", None),
        getattr(exp, "Extract", None),
        getattr(exp, "ArraySize", None),
        getattr(exp, "DateDiff", None),
        getattr(exp, "UnixTimestamp", None),
        getattr(exp, "BitwiseAnd", None),
        getattr(exp, "BitwiseOr", None),
        getattr(exp, "BitwiseXor", None),
        getattr(exp, "BitwiseLeftShift", None),
        getattr(exp, "BitwiseRightShift", None),
    )
    if cls is not None
)

_ZERO_ARG_FLOAT_EXPRS = tuple(
    cls
    for cls in (
        getattr(exp, "Rand", None),
        getattr(exp, "Randn", None),
        getattr(exp, "Pi", None),
    )
    if cls is not None
)

_ORDERED_SET_WITHIN_GROUP_EXPRS = tuple(
    cls
    for cls in (
        exp.Quantile,
        exp.PercentileCont,
        exp.PercentileDisc,
        getattr(exp, "Mode", None),
    )
    if cls is not None
)

_AGG_ANON_NAMES = frozenset({
    "FSUM", "FAVG", "KAHAN_SUM", "SUMKAHAN", "MEAN", "MEDIAN", "MODE", "PRODUCT",
    "GEOMETRIC_MEAN", "GEOMEAN", "MAD", "SEM", "SKEWNESS", "KURTOSIS", "ENTROPY",
    "MIN_BY", "MAX_BY", "HISTOGRAM", "LISTAGG", "STRING_AGG", "ARRAY_AGG",
    "COLLECT_LIST", "COLLECT_SET", "GROUP_CONCAT", "FIRST", "LAST", "ANY_VALUE",
    "ARBITRARY", "CORR", "COUNT", "SUM", "AVG", "MIN", "MAX",
})


def _is_agg_anon_name(fname: str) -> bool:
    return (
        fname in _AGG_ANON_NAMES
        or fname.startswith((
            "QUANTILE", "PERCENTILE", "ARG_MAX", "ARG_MIN", "ARGMAX", "ARGMIN",
            "APPROX_", "REGR_", "STDDEV", "VARIANCE", "VAR_", "COVAR_", "BOOL_", "BIT_",
        ))
    )


def _is_agg_boundary_node(node: exp.Expression) -> bool:
    return isinstance(node, (exp.AggFunc, exp.WithinGroup, exp.Quantile, exp.PercentileCont, exp.PercentileDisc)) or (
        isinstance(node, exp.Anonymous) and _is_agg_anon_name((node.name or "").upper())
    )


_ALWAYS_FLOAT_ANON_NAMES = frozenset({
    "CORR", "POW", "POWER", "SQRT", "CBRT", "EXP", "EXP2", "EXPM1", "LN", "LOG", "LOG2", "LOG10", "LOG1P",
    "SIN", "COS", "TAN", "COT", "ASIN", "ACOS", "ATAN", "ATAN2",
    "SINH", "COSH", "TANH", "ASINH", "ACOSH", "ATANH", "HYPOT",
    "DEGREES", "RADIANS", "SKEWNESS", "KURTOSIS", "ENTROPY",
    "FMOD", "AVG", "MEAN", "PRODUCT", "FSUM", "KAHAN_SUM", "SUMKAHAN", "FAVG",
    "GEOMETRIC_MEAN", "GEOMEAN", "MAD", "SEM", "GAMMA", "LGAMMA", "NEXTAFTER", "FDIV",
    "ERF", "ERFC",
})

_LIST_ALWAYS_FLOAT_ANON_NAMES = frozenset({
    "LIST_AVG", "ARRAY_AVG", "LIST_PRODUCT", "LIST_DOT_PRODUCT", "ARRAY_DOT_PRODUCT",
    "LIST_DISTANCE", "ARRAY_DISTANCE", "LIST_COSINE_DISTANCE", "ARRAY_COSINE_DISTANCE",
    "LIST_COSINE_SIMILARITY", "ARRAY_COSINE_SIMILARITY", "LIST_INNER_PRODUCT", "ARRAY_INNER_PRODUCT",
    "LIST_ENTROPY", "LIST_KURTOSIS", "LIST_SKEWNESS", "LIST_MAD", "LIST_SEM",
    "LIST_GEOMEAN", "LIST_GEOMETRIC_MEAN", "LIST_FSUM", "LIST_FAVG",
})

_LIST_ALWAYS_FLOAT_EXPRS = tuple(
    cls
    for cls in (
        getattr(exp, "EuclideanDistance", None),
        getattr(exp, "CosineDistance", None),
        getattr(exp, "ManhattanDistance", None),
        getattr(exp, "DotProduct", None),
    )
    if cls is not None
)

_LIST_AGGR_FLOAT_AGGS = frozenset({
    "AVG", "MEAN", "FAVG", "FSUM", "KAHAN_SUM", "SUMKAHAN", "PRODUCT",
    "GEOMETRIC_MEAN", "GEOMEAN", "MAD", "SEM", "SKEWNESS", "KURTOSIS", "ENTROPY", "STD",
})

_LIST_AGGR_PRESERVING_AGGS = frozenset({
    "MIN", "MAX", "SUM", "FIRST", "LAST", "ANY_VALUE", "ARBITRARY", "MEDIAN", "MODE",
    "QUANTILE", "QUANTILE_CONT", "QUANTILE_DISC", "PERCENTILE_CONT", "PERCENTILE_DISC",
    "ARG_MIN", "ARG_MAX", "MIN_BY", "MAX_BY",
})

_MODIFIER_WRAPPERS = tuple(
    cls
    for cls in (
        exp.Filter,
        exp.Window,
        exp.Order,
        getattr(exp, "Distinct", None),
        exp.IgnoreNulls,
        exp.RespectNulls,
    )
    if cls is not None
)

_LIST_CTOR_ANON_NAMES = frozenset({
    "LIST", "ARRAY_AGG", "COLLECT_LIST", "COLLECT_SET", "LIST_VALUE", "ARRAY",
})

_ARRAY_PASSTHROUGH_ANON_NAMES = frozenset({
    "LIST_CONCAT", "ARRAY_CONCAT", "LIST_DISTINCT", "ARRAY_DISTINCT",
    "LIST_SORT", "ARRAY_SORT", "LIST_REVERSE", "LIST_SLICE",
    "LIST_FILTER", "ARRAY_REMOVE", "ARRAY_COMPACT",
})

_ARRAY_PASSTHROUGH_EXPRS = tuple(
    cls
    for cls in (
        getattr(exp, "ArrayDistinct", None),
        getattr(exp, "ArraySort", None),
        getattr(exp, "ArrayCompact", None),
        getattr(exp, "ArrayRemove", None),
        getattr(exp, "ArraySlice", None),
        getattr(exp, "ArrayFilter", None),
        getattr(exp, "Reverse", None),
    )
    if cls is not None
)

_LIST_ELEM_AGG_ANON_NAMES = frozenset({
    "LIST_MAX", "LIST_MIN", "LIST_SUM", "LIST_MEDIAN", "LIST_MODE",
    "LIST_FIRST", "LIST_LAST", "LIST_ANY_VALUE", "ARRAY_MAX", "ARRAY_MIN",
})

_LIST_ELEM_AGG_EXPRS = tuple(
    cls
    for cls in (
        getattr(exp, "ArrayMax", None),
        getattr(exp, "ArrayMin", None),
        getattr(exp, "ArrayFirst", None),
        getattr(exp, "ArrayLast", None),
    )
    if cls is not None
)

_MAP_KEYS_EXP = getattr(exp, "MapKeys", None)
_TRANSFORM_EXP = getattr(exp, "Transform", None)
_REDUCE_EXP = getattr(exp, "Reduce", None)
_FLATTEN_EXP = getattr(exp, "Flatten", None)
_ARRAY_APPEND_EXP = getattr(exp, "ArrayAppend", None)
_ARRAY_PREPEND_EXP = getattr(exp, "ArrayPrepend", None)
_ARRAY_INSERT_EXP = getattr(exp, "ArrayInsert", None)


def _extract_transform_lambda(node: exp.Expression) -> t.Optional[exp.Lambda]:
    if _TRANSFORM_EXP is not None and isinstance(node, _TRANSFORM_EXP):
        lam = node.expression
        return lam if isinstance(lam, exp.Lambda) else None
    if isinstance(node, exp.Anonymous) and (node.name or "").upper() in (
        "TRANSFORM", "LIST_TRANSFORM", "ARRAY_TRANSFORM",
    ):
        exprs = node.expressions or ()
        if len(exprs) >= 2 and isinstance(exprs[1], exp.Lambda):
            return exprs[1]
    return None


def _is_always_float_anon_name(fname: str) -> bool:
    return fname in _ALWAYS_FLOAT_ANON_NAMES or fname.startswith(
        ("STDDEV", "VARIANCE", "VAR_", "COVAR_", "REGR_")
    )


def _is_list_always_float_anon_name(fname: str) -> bool:
    return fname in _LIST_ALWAYS_FLOAT_ANON_NAMES or fname.startswith(
        ("LIST_STDDEV", "LIST_VAR", "ARRAY_STDDEV", "ARRAY_VAR")
    )


def _is_float_producing_anon(node: exp.Anonymous) -> bool:
    fname = (node.name or "").upper()
    if _is_always_float_anon_name(fname) or _is_list_always_float_anon_name(fname):
        return True
    if fname in ("LIST_AGGR", "LIST_AGGREGATE", "ARRAY_AGGREGATE"):
        args = node.expressions or ()
        if len(args) >= 2:
            lit = IcebergSQLParser.unwrap_parens(args[1])
            if isinstance(lit, exp.Literal) and lit.is_string:
                agg_name = str(lit.this).strip().upper()
                return agg_name in _LIST_AGGR_FLOAT_AGGS or agg_name.startswith(("STDDEV", "VARIANCE", "VAR_"))
    return False


def _conditional_branches(node: exp.Expression) -> t.Optional[t.List[exp.Expression]]:
    """Extracts result value branches from IF / NVL2 / CASE / COALESCE."""
    if isinstance(node, (exp.If, exp.Nvl2)):
        return [b for b in (node.args.get("true"), node.args.get("false")) if b is not None]
    if isinstance(node, exp.Case):
        branches = [if_n.args.get("true") for if_n in (node.args.get("ifs") or ())]
        branches.append(node.args.get("default"))
        return [b for b in branches if b is not None]
    if isinstance(node, exp.Coalesce):
        return [a for a in (node.this, *(node.expressions or ())) if a is not None]
    return None


def _expr_args(node: exp.Expression) -> t.List[exp.Expression]:
    args: t.List[exp.Expression] = []
    if node.this is not None:
        args.append(node.this)
    if node.expression is not None:
        args.append(node.expression)
    args.extend(e for e in (node.expressions or ()) if e is not None)
    return args


OrderedColInfo = t.Tuple[t.Optional[str], str, t.Set[str], t.Set[str], t.Set[str]]


def _collect_iceberg_type_paths(
    field_type: t.Any,
    fpath: str,
    float_paths: t.Set[str],
    non_num_paths: t.Set[str],
    all_paths: t.Set[str],
) -> None:
    all_paths.add(fpath)
    if isinstance(field_type, (FloatType, DoubleType)):
        float_paths.add(fpath)
    elif isinstance(field_type, StructType):
        non_num_paths.add(fpath)
        for sf in field_type.fields:
            _collect_iceberg_type_paths(
                sf.field_type, f"{fpath}.{sf.name.lower()}", float_paths, non_num_paths, all_paths
            )
    elif isinstance(field_type, ListType):
        non_num_paths.add(fpath)
        _collect_iceberg_type_paths(
            field_type.element_type, f"{fpath}.[]", float_paths, non_num_paths, all_paths
        )
    elif isinstance(field_type, MapType):
        non_num_paths.add(fpath)
        _collect_iceberg_type_paths(
            field_type.key_type, f"{fpath}.[k]", float_paths, non_num_paths, all_paths
        )
        _collect_iceberg_type_paths(
            field_type.value_type, f"{fpath}.[]", float_paths, non_num_paths, all_paths
        )
    elif not isinstance(field_type, (IntegerType, LongType, DecimalType)):
        non_num_paths.add(fpath)


def collect_schema_path_info(
    fields: t.Iterable[t.Any],
) -> t.Tuple[t.Set[str], t.Set[str], t.Set[str], t.List[OrderedColInfo]]:
    """Collects float, non-numeric, all, and ordered schema path metadata in a single pass."""
    float_paths: t.Set[str] = set()
    non_num_paths: t.Set[str] = set()
    all_paths: t.Set[str] = set()
    ordered: t.List[OrderedColInfo] = []
    for f in fields:
        cname = f.name.lower()
        all_paths.add(cname)
        sub_f: t.Set[str] = set()
        sub_nn: t.Set[str] = set()
        sub_a: t.Set[str] = set()
        if isinstance(f.field_type, (FloatType, DoubleType)):
            kind = "float"
            float_paths.add(cname)
        elif isinstance(f.field_type, (IntegerType, LongType, DecimalType)):
            kind = "numeric"
        elif isinstance(f.field_type, StructType):
            kind = "other"
            non_num_paths.add(cname)
            for sf in f.field_type.fields:
                _collect_iceberg_type_paths(sf.field_type, sf.name.lower(), sub_f, sub_nn, sub_a)
        elif isinstance(f.field_type, ListType):
            kind = "other"
            non_num_paths.add(cname)
            _collect_iceberg_type_paths(f.field_type.element_type, "[]", sub_f, sub_nn, sub_a)
        elif isinstance(f.field_type, MapType):
            kind = "other"
            non_num_paths.add(cname)
            _collect_iceberg_type_paths(f.field_type.key_type, "[k]", sub_f, sub_nn, sub_a)
            _collect_iceberg_type_paths(f.field_type.value_type, "[]", sub_f, sub_nn, sub_a)
        else:
            kind = "other"
            non_num_paths.add(cname)
        for sp in sub_f:
            float_paths.add(f"{cname}.{sp}")
        for sp in sub_nn:
            non_num_paths.add(f"{cname}.{sp}")
        for sp in sub_a:
            all_paths.add(f"{cname}.{sp}")
        ordered.append((cname, kind, sub_f, sub_nn, sub_a))
    return float_paths, non_num_paths, all_paths, ordered


def collect_float_paths(fields: t.Iterable[t.Any], prefix: str = "") -> t.Set[str]:
    if not prefix:
        return collect_schema_path_info(fields)[0]
    paths: t.Set[str] = set()
    nn_paths: t.Set[str] = set()
    all_paths: t.Set[str] = set()
    for f in fields:
        fpath = f"{prefix}.{f.name.lower()}"
        _collect_iceberg_type_paths(f.field_type, fpath, paths, nn_paths, all_paths)
    return paths


def collect_non_numeric_paths(fields: t.Iterable[t.Any], prefix: str = "") -> t.Set[str]:
    if not prefix:
        return collect_schema_path_info(fields)[1]
    f_paths: t.Set[str] = set()
    paths: t.Set[str] = set()
    all_paths: t.Set[str] = set()
    for f in fields:
        fpath = f"{prefix}.{f.name.lower()}"
        _collect_iceberg_type_paths(f.field_type, fpath, f_paths, paths, all_paths)
    return paths


def collect_all_paths(fields: t.Iterable[t.Any], prefix: str = "") -> t.Set[str]:
    if not prefix:
        return collect_schema_path_info(fields)[2]
    f_paths: t.Set[str] = set()
    nn_paths: t.Set[str] = set()
    paths: t.Set[str] = set()
    for f in fields:
        fpath = f"{prefix}.{f.name.lower()}"
        _collect_iceberg_type_paths(f.field_type, fpath, f_paths, nn_paths, paths)
    return paths


def collect_ordered_cols(fields: t.Iterable[t.Any]) -> t.List[OrderedColInfo]:
    return collect_schema_path_info(fields)[3]


def _collect_iceberg_struct_orders(field_type: t.Any, path: str, out: t.Dict[str, t.List[str]]) -> None:
    if isinstance(field_type, StructType):
        out[path] = [sf.name.lower() for sf in field_type.fields]
        for sf in field_type.fields:
            _collect_iceberg_struct_orders(sf.field_type, f"{path}.{sf.name.lower()}", out)
    elif isinstance(field_type, ListType):
        _collect_iceberg_struct_orders(field_type.element_type, f"{path}.[]", out)
    elif isinstance(field_type, MapType):
        _collect_iceberg_struct_orders(field_type.key_type, f"{path}.[k]", out)
        _collect_iceberg_struct_orders(field_type.value_type, f"{path}.[]", out)


def collect_struct_field_orders(fields: t.Iterable[t.Any]) -> t.Dict[str, t.List[str]]:
    """Collects declaration-ordered child field names for struct and list-of-struct schema paths."""
    orders: t.Dict[str, t.List[str]] = {}
    for f in fields:
        _collect_iceberg_struct_orders(f.field_type, f.name.lower(), orders)
    return orders


def _collect_arrow_type_paths(
    dtype: pa.DataType,
    fpath: str,
    float_paths: t.Set[str],
    non_num_paths: t.Set[str],
    all_paths: t.Set[str],
) -> None:
    all_paths.add(fpath)
    if pa.types.is_floating(dtype):
        float_paths.add(fpath)
    elif pa.types.is_struct(dtype):
        non_num_paths.add(fpath)
        for sf in dtype:
            _collect_arrow_type_paths(sf.type, f"{fpath}.{sf.name.lower()}", float_paths, non_num_paths, all_paths)
    elif pa.types.is_list(dtype) or pa.types.is_large_list(dtype) or pa.types.is_fixed_size_list(dtype):
        non_num_paths.add(fpath)
        _collect_arrow_type_paths(dtype.value_type, f"{fpath}.[]", float_paths, non_num_paths, all_paths)
    elif pa.types.is_map(dtype):
        non_num_paths.add(fpath)
        _collect_arrow_type_paths(dtype.key_type, f"{fpath}.[k]", float_paths, non_num_paths, all_paths)
        _collect_arrow_type_paths(dtype.item_type, f"{fpath}.[]", float_paths, non_num_paths, all_paths)
    elif not (pa.types.is_integer(dtype) or pa.types.is_decimal(dtype)):
        non_num_paths.add(fpath)


def collect_arrow_paths(fields: t.Iterable[pa.Field], prefix: str = "") -> t.Tuple[t.Set[str], t.Set[str], t.Set[str]]:
    float_paths: t.Set[str] = set()
    non_num_paths: t.Set[str] = set()
    all_paths: t.Set[str] = set()
    for f in fields:
        fpath = f"{prefix}.{f.name.lower()}" if prefix else f.name.lower()
        _collect_arrow_type_paths(f.type, fpath, float_paths, non_num_paths, all_paths)
    return float_paths, non_num_paths, all_paths


def _merge_kinds(k1: str, k2: str) -> str:
    if k1 == "other" or k2 == "other":
        return "other"
    if k1 == "float" or k2 == "float":
        return "float"
    if k1 == "numeric" or k2 == "numeric":
        return "numeric"
    return "null"


def _merge_all(kinds: t.Iterable[str]) -> str:
    res: t.Optional[str] = None
    for ek in kinds:
        res = ek if res is None else _merge_kinds(res, ek)
    return res if res is not None else "null"


def _unwrap_subquery(node: exp.Expression) -> exp.Expression:
    curr = IcebergSQLParser.unwrap_parens(node)
    while isinstance(curr, exp.Subquery) and not any(
        curr.args.get(k) for k in ("order", "limit", "offset", "with_", "locks")
    ):
        if curr.this is None:
            break
        curr = IcebergSQLParser.unwrap_parens(curr.this)
    return curr


def _is_nan_string_literal(node: t.Optional[exp.Expression]) -> bool:
    if node is None:
        return False
    unwrapped = IcebergSQLParser.unwrap_parens(node)
    if isinstance(unwrapped, exp.Neg):
        unwrapped = IcebergSQLParser.unwrap_parens(unwrapped.this)
    return (
        isinstance(unwrapped, exp.Literal)
        and bool(unwrapped.is_string)
        and unwrapped.this.strip().lower() in ("nan", "+nan", "-nan")
    )


def _is_non_null_literal(node: exp.Expression) -> bool:
    unwrapped = IcebergSQLParser.unwrap_parens(node)
    if isinstance(unwrapped, exp.Neg):
        unwrapped = IcebergSQLParser.unwrap_parens(unwrapped.this)
    return isinstance(unwrapped, exp.Literal)


def _is_trivial_nan_operand(node: exp.Expression) -> bool:
    unwrapped = IcebergSQLParser.unwrap_parens(node)
    if _is_non_null_literal(unwrapped) or isinstance(unwrapped, (exp.Null, exp.Identifier)):
        return True
    if isinstance(unwrapped, exp.Column) and not isinstance(unwrapped.this, exp.Star):
        return True
    if isinstance(unwrapped, exp.Dot):
        curr: t.Optional[exp.Expression] = unwrapped
        while isinstance(curr, exp.Dot):
            if not isinstance(curr.expression, (exp.Identifier, exp.Var, exp.Literal)):
                return False
            curr = IcebergSQLParser.unwrap_parens(curr.this) if curr.this is not None else None
        return isinstance(curr, (exp.Column, exp.Identifier))
    return False


def _is_scientific_float_literal(node: exp.Expression) -> bool:
    unwrapped = IcebergSQLParser.unwrap_parens(node)
    if isinstance(unwrapped, exp.Neg):
        unwrapped = IcebergSQLParser.unwrap_parens(unwrapped.this)
    return (
        isinstance(unwrapped, exp.Literal)
        and not unwrapped.is_string
        and bool(unwrapped.is_number)
        and ("e" in unwrapped.this or "E" in unwrapped.this)
    )


def _dtype_name(dtype: exp.DataType) -> str:
    t_type = dtype.this
    return (t_type.value if hasattr(t_type, "value") else str(t_type)).upper()


def _dtype_is_float_scalar(dtype: exp.DataType) -> bool:
    return dtype.this in (exp.DataType.Type.FLOAT, exp.DataType.Type.DOUBLE) or _dtype_name(dtype) in (
        "FLOAT", "DOUBLE", "REAL",
    )


def _dtype_contains_float(dtype: exp.DataType) -> bool:
    if _dtype_is_float_scalar(dtype):
        return True
    for child in (dtype.expressions or ()):
        if isinstance(child, exp.DataType) and _dtype_contains_float(child):
            return True
        if isinstance(child, exp.ColumnDef):
            kind = child.args.get("kind")
            if isinstance(kind, exp.DataType) and _dtype_contains_float(kind):
                return True
    return False


def _dtype_scalar_kind(dtype: exp.DataType) -> str:
    if _dtype_is_float_scalar(dtype):
        return "float"
    if _dtype_name(dtype) in (
        "INT", "INTEGER", "BIGINT", "LONG", "SMALLINT", "TINYINT",
        "UTINYINT", "USMALLINT", "UINT", "UBIGINT", "HUGEINT", "UHUGEINT",
        "INT128", "UINT128", "DECIMAL", "NUMERIC",
    ):
        return "numeric"
    return "other"


def _dtype_struct_field_order(dtype: exp.DataType, *, unwrap_list: bool = False) -> t.Optional[t.List[str]]:
    t_name = _dtype_name(dtype)
    exprs = dtype.expressions or ()
    if unwrap_list and t_name in ("ARRAY", "LIST") and exprs and isinstance(exprs[0], exp.DataType):
        return _dtype_struct_field_order(exprs[0], unwrap_list=False)
    if t_name == "STRUCT":
        cols = [
            child.this.name.lower()
            for child in exprs
            if isinstance(child, exp.ColumnDef) and getattr(child.this, "name", None)
        ]
        return cols or None
    return None


def _dtype_struct_subpaths(dtype: exp.DataType) -> t.Tuple[t.Set[str], t.Set[str], t.Set[str]]:
    out_f: t.Set[str] = set()
    out_nn: t.Set[str] = set()
    out_a: t.Set[str] = set()
    t_name = _dtype_name(dtype)
    exprs = dtype.expressions or ()
    if t_name in ("ARRAY", "LIST") and len(exprs) >= 1 and isinstance(exprs[0], exp.DataType):
        elem_dt = exprs[0]
        ek = _dtype_scalar_kind(elem_dt)
        out_a.add("[]")
        if ek == "float":
            out_f.add("[]")
        elif ek == "other":
            out_nn.add("[]")
        sf, snn, sa = _dtype_struct_subpaths(elem_dt)
        out_f.update(f"[].{sp}" for sp in sf)
        out_nn.update(f"[].{sp}" for sp in snn)
        out_a.update(f"[].{sp}" for sp in sa)
    elif t_name == "MAP" and len(exprs) >= 2:
        key_dt, val_dt = exprs[0], exprs[1]
        kk = _dtype_scalar_kind(key_dt) if isinstance(key_dt, exp.DataType) else "other"
        vk = _dtype_scalar_kind(val_dt) if isinstance(val_dt, exp.DataType) else "other"
        out_a.update(("[k]", "[]"))
        if kk == "float":
            out_f.add("[k]")
        elif kk == "other":
            out_nn.add("[k]")
        if vk == "float":
            out_f.add("[]")
        elif vk == "other":
            out_nn.add("[]")
        if isinstance(val_dt, exp.DataType):
            sf, snn, sa = _dtype_struct_subpaths(val_dt)
            out_f.update(f"[].{sp}" for sp in sf)
            out_nn.update(f"[].{sp}" for sp in snn)
            out_a.update(f"[].{sp}" for sp in sa)
    elif t_name == "STRUCT":
        for child in exprs:
            if isinstance(child, exp.ColumnDef) and getattr(child.this, "name", None):
                fn = child.this.name.lower()
                fdt = child.args.get("kind")
                fk = _dtype_scalar_kind(fdt) if isinstance(fdt, exp.DataType) else "other"
                out_a.add(fn)
                if fk == "float":
                    out_f.add(fn)
                elif fk == "other":
                    out_nn.add(fn)
                if isinstance(fdt, exp.DataType):
                    sf, snn, sa = _dtype_struct_subpaths(fdt)
                    out_f.update(f"{fn}.{sp}" for sp in sf)
                    out_nn.update(f"{fn}.{sp}" for sp in snn)
                    out_a.update(f"{fn}.{sp}" for sp in sa)
    return out_f, out_nn, out_a


def _cast_contains_float(node: exp.Expression) -> bool:
    return (
        isinstance(node, (exp.Cast, exp.TryCast))
        and isinstance(node.to, exp.DataType)
        and _dtype_contains_float(node.to)
    )


def _is_float_cast(node: exp.Expression) -> bool:
    return (
        isinstance(node, (exp.Cast, exp.TryCast))
        and isinstance(node.to, exp.DataType)
        and _dtype_is_float_scalar(node.to)
    )


def _ancestor_depth(node: exp.Expression) -> int:
    d = 0
    p = node.parent
    while p is not None:
        d += 1
        p = p.parent
    return d


def _extract_quantified_rhs(expr: t.Optional[exp.Expression]) -> t.Optional[t.Tuple[bool, exp.Expression]]:
    if isinstance(expr, exp.All):
        return True, expr.this
    if isinstance(expr, exp.Any):
        return False, expr.this
    if (
        isinstance(expr, exp.Anonymous)
        and len(expr.expressions) == 1
        and (expr.name or "").upper() in ("ALL", "ANY", "SOME")
    ):
        return (expr.name or "").upper() == "ALL", expr.expressions[0]
    return None


def _contains_quantified_expr(node: exp.Expression) -> bool:
    if isinstance(node, (exp.LT, exp.LTE, exp.GT, exp.GTE)):
        return _extract_quantified_rhs(node.expression) is not None or _extract_quantified_rhs(node.this) is not None
    if isinstance(node, exp.Between):
        return any(
            _extract_quantified_rhs(IcebergSQLParser.unwrap_parens(node.args.get(k))) is not None
            for k in ("this", "low", "high")
            if node.args.get(k) is not None
        )
    return _extract_quantified_rhs(IcebergSQLParser.unwrap_parens(node)) is not None


def _iter_direct_child_queries(
    node: exp.Expression,
    *,
    skip_with: t.Any = None,
) -> t.Iterator[exp.Expression]:
    for child in node.iter_expressions():
        if skip_with is not None and child is skip_with:
            continue
        if isinstance(child, (exp.Subquery, exp.Select, exp.SetOperation, exp.Values)):
            yield child
        else:
            yield from _iter_direct_child_queries(child, skip_with=skip_with)


def _extract_bracket_string_key(node: exp.Bracket) -> t.Optional[str]:
    exprs = node.expressions or ()
    if len(exprs) == 1:
        key = IcebergSQLParser.unwrap_parens(exprs[0])
        if isinstance(key, exp.Literal) and key.is_string:
            return str(key.this)
    return None


def _extract_col_parts(
    node: exp.Expression,
    *,
    bracket_str_as_field: bool = False,
) -> t.Optional[t.List[str]]:
    node = IcebergSQLParser.unwrap_parens(node)
    if isinstance(node, exp.Bracket):
        prefix = _extract_col_parts(node.this, bracket_str_as_field=bracket_str_as_field)
        if prefix is None:
            return None
        if any(isinstance(e, exp.Slice) for e in (node.expressions or ())):
            return prefix
        if bracket_str_as_field:
            str_key = _extract_bracket_string_key(node)
            if str_key is not None:
                return [*prefix, str_key]
        return [*prefix, "[]"]
    if isinstance(node, exp.Anonymous) and (node.name or "").upper() in (
        "LIST_EXTRACT",
        "ARRAY_EXTRACT",
        "ELEMENT_AT",
    ):
        if node.expressions:
            prefix = _extract_col_parts(node.expressions[0], bracket_str_as_field=bracket_str_as_field)
            if prefix is not None:
                return [*prefix, "[]"]
        return None
    if isinstance(node, exp.Dot):
        prefix = _extract_col_parts(node.this, bracket_str_as_field=bracket_str_as_field)
        rhs = node.expression
        if prefix is not None and isinstance(rhs, (exp.Identifier, exp.Var, exp.Literal)):
            return [*prefix, rhs.name]
        return None
    if isinstance(node, exp.Identifier) and not isinstance(node.parent, (exp.DataType, exp.Table)):
        return [node.name]
    if isinstance(node, exp.Column) and not isinstance(node.this, exp.Star):
        parts = [
            p.name if isinstance(p, exp.Expression) else str(p)
            for p in (node.args.get("catalog"), node.args.get("db"), node.args.get("table"), node.this)
            if p
        ]
        return parts or None
    return None


def _is_in_join_on(node: t.Optional[exp.Expression], join: exp.Join) -> bool:
    on_exp = join.args.get("on")
    if node is None or on_exp is None:
        return False
    curr: t.Optional[exp.Expression] = node
    while curr is not None and curr is not join:
        if curr is on_exp:
            return True
        curr = curr.parent
    return False


def _candidate_rel_paths(
    parts_lower: t.List[str],
    tbl_node: t.Optional[exp.Table],
    rel_alias: t.Optional[str],
) -> t.Tuple[t.List[str], str]:
    qualified: t.List[str] = []
    if len(parts_lower) >= 2:
        if tbl_node is not None:
            if tbl_node.alias:
                if parts_lower[0] == tbl_node.alias.lower():
                    qualified.append(".".join(parts_lower[1:]))
            else:
                if (
                    len(parts_lower) >= 4
                    and (tbl_node.catalog or "").lower() == parts_lower[0]
                    and (tbl_node.db or "").lower() == parts_lower[1]
                    and tbl_node.name.lower() == parts_lower[2]
                ):
                    qualified.append(".".join(parts_lower[3:]))
                if (
                    len(parts_lower) >= 3
                    and (tbl_node.db or "").lower() == parts_lower[0]
                    and tbl_node.name.lower() == parts_lower[1]
                ):
                    qualified.append(".".join(parts_lower[2:]))
                if tbl_node.name.lower() == parts_lower[0]:
                    qualified.append(".".join(parts_lower[1:]))
        if rel_alias and parts_lower[0] == rel_alias:
            rel_path = ".".join(parts_lower[1:])
            if rel_path not in qualified:
                qualified.append(rel_path)
    return qualified, ".".join(parts_lower)


def _pos_to_col_sets(
    pos_list: t.List[OrderedColInfo],
) -> t.Tuple[t.Set[str], t.Set[str], t.Set[str]]:
    out_f: t.Set[str] = set()
    out_nn: t.Set[str] = set()
    out_a: t.Set[str] = set()
    for cname, kind, sub_f, sub_nn, sub_a in pos_list:
        if cname:
            out_a.add(cname)
            if kind == "float":
                out_f.add(cname)
            elif kind == "other":
                out_nn.add(cname)
            for sp in sub_f:
                out_f.add(f"{cname}.{sp}")
            for sp in sub_nn:
                out_nn.add(f"{cname}.{sp}")
            for sp in sub_a:
                out_a.add(f"{cname}.{sp}")
    return out_f, out_nn, out_a


def _iter_struct_field_exprs(node: exp.Expression) -> t.Optional[t.List[t.Tuple[str, exp.Expression]]]:
    """Extracts `(field_name_lower, value_expr)` pairs from Struct / NAMED_STRUCT / STRUCT_PACK nodes."""
    is_struct_lit = isinstance(node, exp.Struct) or (
        isinstance(node, exp.Anonymous) and (node.name or "").upper() in ("NAMED_STRUCT", "STRUCT_PACK", "STRUCT")
    )
    if not is_struct_lit:
        return None
    fields: t.List[t.Tuple[str, exp.Expression]] = []
    idx = 0
    exprs = list(node.expressions or ())
    kw_types = tuple(c for c in (exp.PropertyEQ, exp.EQ, getattr(exp, "Kwarg", None)) if c is not None)
    while idx < len(exprs):
        item = exprs[idx]
        if isinstance(item, kw_types):
            k_node = item.this
            k_name = (
                k_node.name.lower()
                if isinstance(k_node, (exp.Identifier, exp.Column))
                else (str(k_node.this).lower() if isinstance(k_node, exp.Literal) and k_node.is_string else None)
            )
            if k_name is not None and item.expression is not None:
                fields.append((k_name, item.expression))
            idx += 1
        elif isinstance(item, exp.Alias) and item.alias:
            fields.append((item.alias.lower(), item.this))
            idx += 1
        elif isinstance(item, exp.Literal) and item.is_string and idx + 1 < len(exprs):
            fields.append((str(item.this).lower(), exprs[idx + 1]))
            idx += 2
        else:
            idx += 1
    return fields


def _merge_subpath_maps(
    acc_f: t.Set[str],
    acc_nn: t.Set[str],
    acc_a: t.Set[str],
    new_f: t.Set[str],
    new_nn: t.Set[str],
    new_a: t.Set[str],
    initialized: bool,
) -> t.Tuple[t.Set[str], t.Set[str], t.Set[str]]:
    if not initialized:
        return set(new_f), set(new_nn), set(new_a)
    merged_nn = acc_nn | new_nn
    merged_f = (acc_f | new_f) - merged_nn
    return merged_f, merged_nn, acc_a | new_a


def _next_nan_bind_depth(operands: t.Sequence[t.Tuple[str, exp.Expression]]) -> int:
    """Returns deterministic lambda param depth strictly deeper than any nested `__nan_*` wrapper."""
    max_depth = 0
    for _, op_expr in operands:
        for lam in op_expr.find_all(exp.Lambda):
            for param in (lam.expressions or ()):
                pname = param.name if isinstance(param, exp.Expression) else str(param)
                if pname.startswith(("__nan_v", "__nan_p")):
                    suffix = pname[7:]
                    if suffix.isdigit():
                        max_depth = max(max_depth, int(suffix))
    return max_depth + 1


def _resolve_struct_expr_field(node: t.Union[exp.Dot, exp.Bracket]) -> t.Optional[exp.Expression]:
    """Resolves field access chains (e.g. `named_struct('a', f).a` or `named_struct('a', f)['a']`) to the value expression."""
    field_names: t.List[str] = []
    curr: t.Optional[exp.Expression] = node
    while isinstance(curr, (exp.Dot, exp.Bracket)):
        if isinstance(curr, exp.Dot):
            if not isinstance(curr.expression, (exp.Identifier, exp.Column)):
                return None
            field_names.append(curr.expression.name.lower())
        else:
            str_key = _extract_bracket_string_key(curr)
            if str_key is None:
                return None
            field_names.append(str_key.lower())
        curr = IcebergSQLParser.unwrap_parens(curr.this) if curr.this is not None else None
    if curr is None or not field_names:
        return None
    field_names.reverse()

    for target_name in field_names:
        curr = IcebergSQLParser.unwrap_parens(curr)
        field_pairs = _iter_struct_field_exprs(curr)
        if field_pairs is None:
            return None
        matched: t.Optional[exp.Expression] = None
        for k_name, val_expr in field_pairs:
            if k_name == target_name:
                matched = val_expr
                break
        if matched is None:
            return None
        curr = matched
    return curr
