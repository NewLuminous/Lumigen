from __future__ import annotations
import datetime
import itertools
import typing as t
import uuid
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, localcontext
from sqlglot import exp, parse_one, tokenize, Token, TokenType
from sqlglot.dialects.dialect import Dialect, Dialects
from sqlglot.errors import ParseError

from pyiceberg.schema import Schema
from pyiceberg.types import (
    DecimalType,
    IcebergType,
    NestedField,
    ListType,
    MapType,
    StructType,
    TimestampType,
    TimestamptzType,
)
from pyiceberg.partitioning import (
    PartitionSpec, 
    PartitionField, 
    PARTITION_FIELD_ID_START, 
    UNPARTITIONED_PARTITION_SPEC
)
from pyiceberg.transforms import (
    IdentityTransform, 
    YearTransform, 
    MonthTransform, 
    DayTransform, 
    HourTransform, 
    BucketTransform, 
    TruncateTransform
)

if t.TYPE_CHECKING:
    from sqlglot import DialectType

from engines.iceberg.dialect import Iceberg
from utils.sql import extract_main_table


ColPath = t.Union[str, t.Tuple[str, ...]]

@dataclass
class CreateDatabaseMetadata:
    namespace: str
    properties: t.Dict[str, str]
    if_not_exists: bool

@dataclass
class CreateTableMetadata:
    table_name: str
    schema: Schema
    location: t.Optional[str]
    partition_spec: PartitionSpec
    properties: t.Dict[str, str]
    if_not_exists: bool

@dataclass
class ColumnDefMetadata:
    name: str
    field_type: IcebergType
    required: bool
    doc: t.Optional[str]
    initial_default: t.Any
    is_primary_key: bool = False

@dataclass
class AddColumnAction:
    path: ColPath
    field_type: IcebergType
    doc: t.Optional[str] = None
    required: bool = False
    default_value: t.Any = None
    if_not_exists: bool = False

@dataclass
class RenameColumnAction:
    from_path: ColPath
    to_name: str

@dataclass
class UpdateColumnAction:
    path: ColPath
    field_type: t.Optional[IcebergType] = None
    required: t.Optional[bool] = None
    doc: t.Optional[str] = None

@dataclass
class DeleteColumnAction:
    path: ColPath
    if_exists: bool = False

@dataclass
class MoveColumnAction:
    path: ColPath
    first: bool = False
    after_path: t.Optional[ColPath] = None
    from_add_column: bool = field(default=False, compare=False)

AlterSchemaAction = t.Union[
    AddColumnAction,
    RenameColumnAction,
    UpdateColumnAction,
    DeleteColumnAction,
    MoveColumnAction,
]

@dataclass
class AlterTableMetadata:
    target_table: str
    rename_table_to: t.Optional[str] = None
    properties_to_set: t.Dict[str, str] = field(default_factory=dict)
    properties_to_remove: t.List[str] = field(default_factory=list)
    properties_to_remove_if_exists: t.Set[str] = field(default_factory=set)
    property_actions: t.List[t.Tuple[str, t.Any]] = field(default_factory=list)
    schema_actions: t.List[AlterSchemaAction] = field(default_factory=list)
    if_exists: bool = False


_DIRECT_TARGET_TYPES = (
    exp.Drop,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Describe,
    exp.Schema,
)

_NON_LIMIT_EXPR_TYPES = tuple(
    cls
    for cls in (
        exp.AggFunc,
        exp.Window,
        exp.Subquery,
        exp.Lateral,
        exp.TableSample,
        exp.Pivot,
        getattr(exp, "List", None),
        getattr(exp, "Unnest", None),
        getattr(exp, "Inline", None),
        getattr(exp, "Explode", None),
        getattr(exp, "ExplodeOuter", None),
        getattr(exp, "Posexplode", None),
        getattr(exp, "PosexplodeOuter", None),
        getattr(exp, "Generator", None),
        getattr(exp, "TableFromRows", None),
        getattr(exp, "GenerateSeries", None),
        getattr(exp, "ExplodingGenerateSeries", None),
    )
    if cls is not None
)

_UNARY_PARTITION_TRANSFORMS: t.Dict[str, t.Tuple[t.Type[t.Any], t.Optional[str]]] = {
    "identity": (IdentityTransform, None),
    "hour": (HourTransform, "hour"),
    "date_hour": (HourTransform, "hour"),
    "hours": (HourTransform, "hour"),
    "year": (YearTransform, "year"),
    "years": (YearTransform, "year"),
    "month": (MonthTransform, "month"),
    "months": (MonthTransform, "month"),
    "day": (DayTransform, "day"),
    "days": (DayTransform, "day"),
}

_BINARY_PARTITION_TRANSFORMS: t.Dict[str, t.Tuple[t.Type[t.Any], str, str]] = {
    "bucket": (BucketTransform, "bucket", "bucket(N, col)"),
    "truncate": (TruncateTransform, "truncate", "truncate(W, col)"),
}


class IcebergSQLParser:
    """Utility class to extract Iceberg metadata and routing info from sqlglot ASTs."""

    @staticmethod
    def split_sql_statements(query: str, dialect: DialectType) -> t.List[str]:
        statements: t.List[str] = []
        start = 0
        has_tokens = False
        for token in tokenize(query, dialect=dialect):
            if token.token_type == TokenType.SEMICOLON:
                if has_tokens:
                    statements.append(query[start:token.start].strip())
                    has_tokens = False
                start = token.end + 1
            else:
                has_tokens = True
        if has_tokens:
            statements.append(query[start:].strip())
        return statements

    @staticmethod
    def parse_tokens(tokens: t.List[Token], raw_sql: str, dialect: DialectType) -> exp.Expression:
        result = Dialect.get_or_raise(dialect).parser().parse(tokens, raw_sql)
        if not result or result[0] is None:
            raise ParseError(f"No expression was parsed from '{raw_sql}'")
        return exp.Block(expressions=result) if len(result) > 1 else result[0]

    @staticmethod
    def extract_table_name(parsed_exp: exp.Expression, dialect: DialectType, lowercase: bool = True) -> str:
        """
        Extracts the table/namespace identifier from a SQL AST node and normalizes it
        (normalization is required by some case-insensitive catalogs) without resolving
        CTEs on direct DDL/DML targets or deep-copying large ASTs unnecessarily.
        """
        target: t.Optional[exp.Expression] = None
        if isinstance(parsed_exp, (exp.Table, exp.Identifier)):
            target = parsed_exp
        elif isinstance(parsed_exp, exp.Use):
            target = parsed_exp.this
        elif isinstance(parsed_exp, (exp.Create, exp.Insert)):
            target = parsed_exp.this.this if isinstance(parsed_exp.this, exp.Schema) else parsed_exp.this
        elif isinstance(parsed_exp, _DIRECT_TARGET_TYPES):
            target = parsed_exp.this
        elif isinstance(parsed_exp, exp.TruncateTable):
            target = parsed_exp.expressions[0] if parsed_exp.expressions else parsed_exp.this

        if isinstance(target, exp.Table) and target.parts:
            unquoted_name = ".".join(p.name for p in target.parts)
        elif isinstance(target, exp.Identifier):
            unquoted_name = target.name
        else:
            unquoted_name = extract_main_table(parsed_exp, dialect=dialect, quoted=False)
        return unquoted_name.lower() if lowercase else unquoted_name

    @staticmethod
    def extract_truncate_targets(
        parsed_exp: exp.TruncateTable,
        dialect: DialectType,
        lowercase: bool = True,
    ) -> t.List[t.Tuple[exp.Table, str]]:
        """Extracts all `(table_ast, formatted_name)` targets from a TRUNCATE TABLE statement."""
        nodes = (
            list(parsed_exp.expressions)
            if parsed_exp.expressions
            else ([parsed_exp.this] if parsed_exp.this is not None else [])
        )
        return [
            (
                t_node,
                IcebergSQLParser.extract_table_name(t_node, dialect=dialect, lowercase=lowercase),
            )
            for t_node in nodes
        ]

    @staticmethod
    def unwrap_parens(node: exp.Expression) -> exp.Expression:
        while isinstance(node, exp.Paren):
            node = node.this
        return node

    @staticmethod
    def _rewrite_cte_table_refs(node: exp.Expression, rename_map: t.Dict[str, str]) -> None:
        if not rename_map:
            return
        local_shadowed: t.Set[str] = set()
        if isinstance(node, (exp.Select, exp.SetOperation, exp.Subquery)):
            with_exp = node.args.get("with_")
            if isinstance(with_exp, exp.With):
                local_shadowed = {c.alias.lower() for c in with_exp.expressions if c.alias}
        active_map = {k: v for k, v in rename_map.items() if k not in local_shadowed}
        if not active_map:
            return
        if isinstance(node, exp.Table) and not node.db and not node.catalog and node.name:
            mapped = active_map.get(node.name.lower())
            if mapped is not None:
                this_node = node.this
                quoted = isinstance(this_node, exp.Identifier) and bool(this_node.quoted)
                node.set("this", exp.Identifier(this=mapped, quoted=quoted))
            return
        for child in node.iter_expressions():
            IcebergSQLParser._rewrite_cte_table_refs(child, active_map)

    @staticmethod
    def merge_with_clauses(
        outer_with: t.Optional[exp.With],
        query: exp.Expression,
        *,
        inplace: bool = False,
    ) -> exp.Expression:
        if not isinstance(outer_with, exp.With):
            return query
        target_query = query if inplace else query.copy()
        existing_with = target_query.args.get("with_")
        if isinstance(existing_with, exp.With):
            inner_aliases = {c.alias.lower() for c in existing_with.expressions if c.alias}
            used_aliases = {c.alias.lower() for c in outer_with.expressions if c.alias} | inner_aliases
            is_recursive = bool(outer_with.args.get("recursive"))
            rename_map: t.Dict[str, str] = {}
            outer_ctes: t.List[exp.CTE] = []
            outer_exprs = outer_with.expressions
            for idx, orig_cte in enumerate(outer_exprs):
                c_copy = orig_cte.copy()
                if rename_map and c_copy.this is not None:
                    IcebergSQLParser._rewrite_cte_table_refs(c_copy.this, rename_map)
                alias = c_copy.alias
                alias_lower = alias.lower() if alias else ""
                if alias_lower and alias_lower in inner_aliases:
                    later_refs = any(
                        not tbl.db and not tbl.catalog and tbl.name.lower() == alias_lower
                        for later_cte in outer_exprs[idx + 1 :]
                        for tbl in later_cte.find_all(exp.Table)
                    )
                    if later_refs:
                        fresh = f"__ice_outer_{alias}_{idx}"
                        while fresh.lower() in used_aliases:
                            fresh = f"_{fresh}"
                        used_aliases.add(fresh.lower())
                        rename_map[alias_lower] = fresh
                        c_copy.set("alias", exp.TableAlias(this=exp.to_identifier(fresh)))
                        if is_recursive and c_copy.this is not None:
                            IcebergSQLParser._rewrite_cte_table_refs(c_copy.this, {alias_lower: fresh})
                        outer_ctes.append(c_copy)
                else:
                    outer_ctes.append(c_copy)
            existing_with.set("expressions", outer_ctes + list(existing_with.expressions))
            if is_recursive:
                existing_with.set("recursive", True)
        else:
            target_query.set("with_", outer_with.copy())
        return target_query

    @staticmethod
    def propagate_create_with(query: exp.Expression, create_exp: exp.Create) -> exp.Expression:
        return IcebergSQLParser.merge_with_clauses(create_exp.args.get("with_"), query, inplace=True)

    @staticmethod
    def normalize_show_query(query: str) -> str:
        tokens = tokenize(query, dialect=Dialects.MYSQL)
        if len(tokens) >= 4 and tokens[0].text.upper() == "SHOW":
            has_full = (
                len(tokens) >= 5
                and tokens[1].token_type != TokenType.STRING
                and tokens[1].text.upper() == "FULL"
            )
            tbl_idx = 2 if has_full else 1
            in_idx = tbl_idx + 1
            ns_idx = in_idx + 1
            if (
                ns_idx < len(tokens)
                and tokens[tbl_idx].token_type != TokenType.STRING
                and tokens[tbl_idx].text.upper() == "TABLES"
                and tokens[in_idx].token_type != TokenType.STRING
                and tokens[in_idx].text.upper() in ("IN", "FROM")
            ):
                ident_tokens, _ = IcebergSQLParser._read_dotted_col_tokens(
                    tokens, ns_idx, allow_double_quoted_sql=query
                )
                if len(ident_tokens) > 1 or (
                    len(ident_tokens) == 1
                    and query[ident_tokens[0].start : ident_tokens[0].start + 1] == '"'
                ):
                    dotted = ".".join(tk.text for tk in ident_tokens).replace("`", "``")
                    return f"{query[:ident_tokens[0].start]}`{dotted}`{query[ident_tokens[-1].end + 1:]}"
        return query

    @staticmethod
    def split_show_where(query: str) -> t.Tuple[str, t.Optional[exp.Expression]]:
        tokens = tokenize(query, dialect=Dialects.MYSQL)
        depth = 0
        prev_tok: t.Optional[Token] = None
        for tok in tokens:
            if tok.token_type == TokenType.L_PAREN:
                depth += 1
            elif tok.token_type == TokenType.R_PAREN:
                depth = max(0, depth - 1)
            elif (
                depth == 0
                and tok.token_type not in (TokenType.STRING, TokenType.IDENTIFIER)
                and tok.text.upper() == "WHERE"
                and not (
                    prev_tok is not None
                    and (
                        prev_tok.token_type == TokenType.DOT
                        or (
                            prev_tok.token_type != TokenType.STRING
                            and prev_tok.text.upper() in ("IN", "FROM")
                        )
                    )
                )
            ):
                header_sql = query[: tok.start].strip()
                raw_where = query[tok.end + 1 :].strip().rstrip(";").strip()
                if not raw_where:
                    return header_sql, None
                where_tokens = tokenize(raw_where, dialect=Dialects.MYSQL)
                parts: t.List[str] = []
                cursor = 0
                for wt in where_tokens:
                    if wt.token_type == TokenType.IDENTIFIER and raw_where[wt.start : wt.start + 1] == "`":
                        parts.append(raw_where[cursor : wt.start])
                        escaped = wt.text.replace('"', '""')
                        parts.append(f'"{escaped}"')
                        cursor = wt.end + 1
                    elif wt.token_type == TokenType.STRING and raw_where[wt.start : wt.start + 1] == "'":
                        parts.append(raw_where[cursor : wt.start])
                        escaped_str = wt.text.replace("'", "''")
                        parts.append(f"'{escaped_str}'")
                        cursor = wt.end + 1
                parts.append(raw_where[cursor:])
                duck_where_sql = "".join(parts)
                where_ast = parse_one(f"SELECT 1 WHERE {duck_where_sql}", dialect=Dialects.DUCKDB)
                where_node = t.cast("t.Optional[exp.Where]", where_ast.args.get("where"))
                return header_sql, (where_node.this if where_node is not None else None)
            prev_tok = tok
        return query, None

    @staticmethod
    def extract_dotted_parts(node: exp.Expression) -> t.List[str]:
        if isinstance(node, exp.Column):
            return [p.name for p in node.parts]
        if isinstance(node, exp.Dot):
            parts: t.List[str] = []
            for part in node.flatten():
                if isinstance(part, exp.Column):
                    parts.extend(p.name for p in part.parts)
                else:
                    parts.append(part.name)
            return parts
        return [node.name]

    @staticmethod
    def extract_col_path(col_exp: exp.Expression) -> ColPath:
        if isinstance(col_exp, (exp.Column, exp.Dot)):
            parts = IcebergSQLParser.extract_dotted_parts(col_exp)
            return tuple(parts) if (len(parts) > 1 or "." in parts[0]) else parts[0]
        if isinstance(col_exp, exp.Identifier) and col_exp.quoted:
            return (col_exp.name,) if "." in col_exp.name else col_exp.name
        name = col_exp.name
        return tuple(name.split(".")) if "." in name else name

    @staticmethod
    def _extract_partition_col_path(expr: exp.Expression) -> str:
        while isinstance(expr, (exp.Paren, exp.TsOrDsToDate, exp.TsOrDsToTimestamp)):
            expr = expr.this
        return ".".join(IcebergSQLParser.extract_dotted_parts(expr))

    @staticmethod
    def flatten_and_conjuncts(cond: exp.Expression) -> t.List[exp.Expression]:
        if isinstance(cond, exp.Paren):
            return IcebergSQLParser.flatten_and_conjuncts(cond.this)
        if isinstance(cond, exp.And):
            return (
                IcebergSQLParser.flatten_and_conjuncts(cond.left)
                + IcebergSQLParser.flatten_and_conjuncts(cond.right)
            )
        return [cond]

    @staticmethod
    def extract_pushable_limit(parsed_ast: exp.Expression, num_tables: int) -> t.Optional[int]:
        if num_tables != 1 or not isinstance(parsed_ast, exp.Select):
            return None
        if any(
            parsed_ast.args.get(k)
            for k in (
                "where", "joins", "group", "having", "order", "distinct",
                "offset", "qualify", "windows", "with_", "laterals", "sample", "pivots",
                "sort", "cluster", "distribute",
            )
        ):
            return None
        from_exp = parsed_ast.args.get("from_") or parsed_ast.args.get("from")
        if isinstance(from_exp, exp.From) and isinstance(from_exp.this, exp.Table):
            if from_exp.this.args.get("sample") or from_exp.this.args.get("pivots"):
                return None
        if parsed_ast.find(*_NON_LIMIT_EXPR_TYPES, exp.Anonymous):
            return None
        limit_exp = parsed_ast.args.get("limit")
        if isinstance(limit_exp, exp.Limit) and isinstance(limit_exp.expression, exp.Literal) and limit_exp.expression.is_int:
            limit_opts = limit_exp.args.get("limit_options")
            if limit_opts is not None and (limit_opts.args.get("percent") or limit_opts.args.get("with_ties")):
                return None
            val = int(limit_exp.expression.to_py())
            return val if val >= 0 else None
        if isinstance(limit_exp, exp.Fetch):
            limit_opts = limit_exp.args.get("limit_options")
            if limit_opts is not None and (limit_opts.args.get("percent") or limit_opts.args.get("with_ties")):
                return None
            count_exp = limit_exp.args.get("count")
            if isinstance(count_exp, exp.Literal) and count_exp.is_int:
                val = int(count_exp.to_py())
                return val if val >= 0 else None
        return None

    @staticmethod
    def quantize_decimal_default(val: t.Any, decimal_type: DecimalType) -> Decimal:
        """Converts and losslessly quantizes a default value to match `decimal_type` scale and precision."""
        if isinstance(val, bool) or not isinstance(val, (Decimal, int, float, str)):
            raise ValueError(f"Default value {val!r} is not a valid decimal for {decimal_type}.")
        try:
            dec = val if isinstance(val, Decimal) else Decimal(str(val).strip())
        except InvalidOperation as exc:
            raise ValueError(f"Default value {val!r} is not a valid decimal for {decimal_type}.") from exc
        if not dec.is_finite():
            raise ValueError(f"Default value {val!r} must be finite for {decimal_type}.")

        quantum = Decimal(1).scaleb(-decimal_type.scale)
        with localcontext() as ctx:
            ctx.prec = max(decimal_type.precision, 38) + 2
            try:
                quantized = dec.quantize(quantum)
            except InvalidOperation as exc:
                raise ValueError(f"Default value {val!r} cannot be represented as {decimal_type}.") from exc
            if quantized != dec:
                raise ValueError(f"Default value {val!r} cannot be represented losslessly as {decimal_type}.")
            int_limit = Decimal(10) ** (decimal_type.precision - decimal_type.scale)
            if abs(quantized) >= int_limit:
                raise ValueError(f"Default value {val!r} exceeds precision of {decimal_type}.")
        return quantized

    @staticmethod
    def _is_string_concat_literal(expr: t.Optional[exp.Expression]) -> bool:
        if expr is None:
            return False
        u = IcebergSQLParser.unwrap_parens(expr)
        if isinstance(u, exp.Literal):
            return bool(u.is_string)
        if isinstance(u, exp.Concat) and u.expressions:
            return all(IcebergSQLParser._is_string_concat_literal(e) for e in u.expressions)
        return False

    @staticmethod
    def _is_literal_default_expr(expr: t.Optional[exp.Expression]) -> bool:
        if expr is None:
            return False
        u = IcebergSQLParser.unwrap_parens(expr)
        if isinstance(u, (exp.Null, exp.Literal, exp.HexString, exp.Boolean)):
            return True
        if isinstance(u, (exp.Neg, exp.Cast, exp.TryCast, exp.Date, exp.DateStrToDate, exp.TsOrDsToDate, exp.Timestamp, exp.TsOrDsToTimestamp, exp.Time)):
            return IcebergSQLParser._is_literal_default_expr(u.this)
        if isinstance(u, exp.Concat):
            return bool(u.expressions) and all(IcebergSQLParser._is_string_concat_literal(e) for e in u.expressions)
        return False

    @staticmethod
    def extract_literal_value(expr: t.Optional[exp.Expression]) -> t.Any:
        if expr is None:
            return None
        expr = IcebergSQLParser.unwrap_parens(expr)
        if isinstance(expr, exp.Null):
            return None
        if isinstance(expr, (exp.Cast, exp.TryCast)):
            is_try_cast = isinstance(expr, exp.TryCast)
            inner_val = IcebergSQLParser.extract_literal_value(expr.this) if expr.this is not None else None
            if inner_val is None:
                return None
            if isinstance(expr.to, exp.DataType) and expr.to.this is not None:
                tname = expr.to.this.name.upper()
                handled = tname in (
                    "INT", "INTEGER", "BIGINT", "LONG", "SMALLINT", "SHORT", "TINYINT", "BYTE",
                    "FLOAT", "DOUBLE", "REAL",
                    "DECIMAL", "NUMERIC",
                    "BOOLEAN", "BOOL",
                    "VARCHAR", "STRING", "CHAR", "TEXT",
                    "DATE", "TIMESTAMP", "TIMESTAMPNTZ", "TIMESTAMPTZ", "TIMESTAMP_NTZ", "TIMESTAMP_LTZ",
                    "TIME", "UUID",
                )
                try:
                    if tname in ("INT", "INTEGER", "BIGINT", "LONG", "SMALLINT", "SHORT", "TINYINT", "BYTE"):
                        if isinstance(inner_val, bool):
                            return int(inner_val)
                        if isinstance(inner_val, (int, float, Decimal)):
                            return int(inner_val)
                        if isinstance(inner_val, str):
                            return int(Decimal(inner_val.strip()))
                    elif tname in ("FLOAT", "DOUBLE", "REAL"):
                        if isinstance(inner_val, bool):
                            return float(inner_val)
                        if isinstance(inner_val, (int, float, Decimal)):
                            return float(inner_val)
                        if isinstance(inner_val, str):
                            return float(inner_val.strip())
                    elif tname in ("DECIMAL", "NUMERIC"):
                        num_str = str(int(inner_val)) if isinstance(inner_val, bool) else str(inner_val).strip()
                        dec = Decimal(num_str)
                        params = expr.to.expressions or []
                        if params:
                            p_val = int(params[0].sql())
                            s_val = int(params[1].sql()) if len(params) > 1 else 0
                            return IcebergSQLParser.quantize_decimal_default(dec, DecimalType(p_val, s_val))
                        return dec
                    elif tname in ("BOOLEAN", "BOOL"):
                        if isinstance(inner_val, bool):
                            return inner_val
                        if isinstance(inner_val, (int, float, Decimal)):
                            return bool(inner_val)
                        if isinstance(inner_val, str):
                            low = inner_val.strip().lower()
                            if low in ("true", "1"):
                                return True
                            if low in ("false", "0"):
                                return False
                    elif tname in ("VARCHAR", "STRING", "CHAR", "TEXT"):
                        if isinstance(inner_val, bool):
                            return "true" if inner_val else "false"
                        return str(inner_val)
                    elif tname == "DATE":
                        if isinstance(inner_val, str):
                            s = inner_val.strip()
                            datetime.date.fromisoformat(s)
                            return s
                    elif tname in ("TIMESTAMP", "TIMESTAMPNTZ", "TIMESTAMPTZ", "TIMESTAMP_NTZ", "TIMESTAMP_LTZ"):
                        if isinstance(inner_val, str):
                            s = inner_val.strip()
                            ts_norm = f"{s[:-1]}+00:00" if s.endswith(("Z", "z")) else s
                            datetime.datetime.fromisoformat(ts_norm)
                            return s
                    elif tname == "TIME":
                        if isinstance(inner_val, str):
                            s = inner_val.strip()
                            if ":" not in s:
                                raise ValueError(f"Invalid TIME literal: {s!r}")
                            tm = datetime.time.fromisoformat(s)
                            if tm.tzinfo is not None:
                                raise ValueError(f"TIME literal cannot include timezone: {s!r}")
                            return s
                    elif tname == "UUID":
                        if isinstance(inner_val, str):
                            s = inner_val.strip()
                            uuid.UUID(s)
                            return s
                except (ValueError, InvalidOperation, OverflowError, TypeError) as exc:
                    if is_try_cast:
                        return None
                    raise ValueError(f"Invalid CAST({expr.this.sql()} AS {expr.to.sql()})") from exc
                if handled:
                    if is_try_cast:
                        return None
                    raise ValueError(f"Invalid CAST({expr.this.sql()} AS {expr.to.sql()})")
            return inner_val
        if isinstance(expr, (exp.Date, exp.DateStrToDate, exp.TsOrDsToDate, exp.Timestamp, exp.TsOrDsToTimestamp, exp.Time)):
            if expr.this is not None:
                return IcebergSQLParser.extract_literal_value(expr.this)
        if isinstance(expr, exp.Concat) and expr.expressions and IcebergSQLParser._is_string_concat_literal(expr):
            return "".join(str(IcebergSQLParser.extract_literal_value(e)) for e in expr.expressions)
        if isinstance(expr, exp.Literal):
            return expr.to_py()
        if isinstance(expr, exp.HexString):
            return bytes.fromhex(expr.this)
        if isinstance(expr, exp.Boolean):
            return bool(expr.this)
        if isinstance(expr, exp.Neg):
            inner_val = IcebergSQLParser.extract_literal_value(expr.this)
            if isinstance(inner_val, (int, float, Decimal)) and not isinstance(inner_val, bool):
                return -inner_val
            if isinstance(inner_val, str):
                stripped = inner_val.strip()
                if stripped:
                    try:
                        return -int(stripped)
                    except ValueError:
                        try:
                            return -Decimal(stripped)
                        except InvalidOperation:
                            try:
                                return -float(stripped)
                            except ValueError:
                                pass
        return expr.name or expr.sql()

    @staticmethod
    def extract_property_str(expr: exp.Expression) -> str:
        expr = IcebergSQLParser.unwrap_parens(expr)
        if isinstance(expr, (exp.Column, exp.Dot)):
            return ".".join(IcebergSQLParser.extract_dotted_parts(expr))
        val = IcebergSQLParser.extract_literal_value(expr)
        if isinstance(val, bool):
            return "true" if val else "false"
        return "" if val is None else str(val)

    @staticmethod
    def convert_data_type(dtype: t.Union[str, exp.DataType], id_counter: t.Optional[t.Iterator[int]] = None) -> IcebergType:
        if dtype is None:
            raise ValueError("Column data type cannot be None.")
        if id_counter is None:
            id_counter = itertools.count(1)
        if isinstance(dtype, str):
            dtype = parse_one(dtype, into=exp.DataType, dialect=Iceberg)

        t_type: exp.DataType.Type = dtype.this  # type: ignore
        t_type_str = t_type.value.upper() if hasattr(t_type, "value") else str(t_type).upper()

        if t_type_str == "ARRAY":
            type_args = dtype.expressions or []
            if len(type_args) < 1:
                raise ValueError(f"ARRAY type requires an element type: {dtype.sql()}")
            return ListType(
                element_id=next(id_counter),
                element=IcebergSQLParser.convert_data_type(type_args[0], id_counter),
                element_required=False,
            )
        elif t_type_str == "MAP":
            type_args = dtype.expressions or []
            if len(type_args) < 2:
                raise ValueError(f"MAP type requires key and value types: {dtype.sql()}")
            return MapType(
                key_id=next(id_counter),
                key_type=IcebergSQLParser.convert_data_type(type_args[0], id_counter),
                value_id=next(id_counter),
                value_type=IcebergSQLParser.convert_data_type(type_args[1], id_counter),
                value_required=False,
            )
        elif t_type_str == "STRUCT":
            fields = []
            col_def: exp.ColumnDef
            for col_def in dtype.expressions:
                field_id = next(id_counter)
                col_meta = IcebergSQLParser.parse_column_def(col_def, id_counter)
                fields.append(NestedField(
                    field_id=field_id,
                    name=col_meta.name,
                    field_type=col_meta.field_type,
                    required=col_meta.required,
                    doc=col_meta.doc,
                    initial_default=col_meta.initial_default,
                    write_default=col_meta.initial_default,
                ))
            return StructType(*fields)

        return NestedField.convert_field_type(Iceberg.to_pyiceberg_type_str(dtype))

    @staticmethod
    def parse_column_def(col_def: exp.ColumnDef, id_counter: t.Optional[t.Iterator[int]] = None) -> ColumnDefMetadata:
        not_null_constr = False
        is_primary_key = False
        comment_col_constr = None
        default_col_constr = None
        for constr in col_def.constraints:
            if isinstance(constr.kind, exp.PrimaryKeyColumnConstraint):
                is_primary_key = True
                not_null_constr = True  # Iceberg requires identifier fields to be NOT NULL
            elif isinstance(constr.kind, exp.NotNullColumnConstraint) and not constr.kind.args.get("allow_null"):
                not_null_constr = True
            elif isinstance(constr.kind, exp.CommentColumnConstraint):
                comment_col_constr = IcebergSQLParser.extract_property_str(constr.kind.this)
            elif isinstance(constr.kind, exp.DefaultColumnConstraint):
                if not IcebergSQLParser._is_literal_default_expr(constr.kind.this):
                    raise ValueError(
                        f"Unsupported non-literal DEFAULT expression: {constr.kind.this.sql()}"
                    )
                default_col_constr = IcebergSQLParser.extract_literal_value(constr.kind.this)
        
        field_type = IcebergSQLParser.convert_data_type(col_def.kind, id_counter)
        if default_col_constr is not None and isinstance(field_type, DecimalType):
            default_col_constr = IcebergSQLParser.quantize_decimal_default(default_col_constr, field_type)
        elif (
            isinstance(default_col_constr, str)
            and isinstance(field_type, (TimestampType, TimestamptzType))
        ):
            s = default_col_constr.strip()
            if len(s) > 10 and s[10] == " ":
                s = f"{s[:10]}T{s[11:]}"
            if isinstance(field_type, TimestamptzType) and s.endswith(("Z", "z")):
                s = f"{s[:-1]}+00:00"
            default_col_constr = s

        return ColumnDefMetadata(
            name=col_def.name,
            field_type=field_type,
            required=not_null_constr,
            doc=comment_col_constr,
            initial_default=default_col_constr,
            is_primary_key=is_primary_key,
        )

    @staticmethod
    def parse_schema(schema_exp: exp.Schema) -> t.Tuple[t.List[NestedField], t.List[int]]:
        # Collect table-level PRIMARY KEY (col1, col2) constraints first
        table_pk_cols: t.Set[str] = set()
        for item in schema_exp.expressions:
            pk_nodes = [item] if isinstance(item, exp.PrimaryKey) else list(item.find_all(exp.PrimaryKey)) if isinstance(item, exp.Constraint) else []
            for pk_node in pk_nodes:
                col_expr: exp.Expression
                for col_expr in pk_node.expressions:
                    col_name = col_expr.this.name if isinstance(col_expr, (exp.Ordered, exp.IndexColumnConstraint)) else col_expr.name
                    table_pk_cols.add(col_name.lower())

        fields: t.List[NestedField] = []
        identifier_field_ids: t.List[int] = []
        id_counter = itertools.count(1)
        for expr in schema_exp.expressions:
            if not isinstance(expr, exp.ColumnDef):
                continue
            field_id = next(id_counter)
            field = IcebergSQLParser.parse_column_def(expr, id_counter)
            is_pk = field.is_primary_key or (field.name.lower() in table_pk_cols)
            if is_pk:
                identifier_field_ids.append(field_id)
            fields.append(
                NestedField(
                    field_id=field_id,
                    name=field.name,
                    field_type=field.field_type,
                    required=True if is_pk else field.required,
                    doc=field.doc,
                    initial_default=field.initial_default,
                    write_default=field.initial_default,
                )
            )

        defined_cols_lower = {f.name.lower() for f in fields}
        missing_pk_cols = table_pk_cols - defined_cols_lower
        if missing_pk_cols:
            raise ValueError(f"PRIMARY KEY references undefined column(s): {sorted(missing_pk_cols)}")
        return fields, identifier_field_ids

    @staticmethod
    def _find_matching_paren(tokens: t.Sequence[t.Any], lparen_idx: int) -> t.Optional[int]:
        depth = 0
        for idx in range(lparen_idx, len(tokens)):
            tt = tokens[idx].token_type
            if tt == TokenType.L_PAREN:
                depth += 1
            elif tt == TokenType.R_PAREN:
                depth -= 1
                if depth == 0:
                    return idx
        return None

    @staticmethod
    def _is_ident_token(tok: t.Any, allow_double_quoted_sql: t.Optional[str] = None) -> bool:
        if (
            allow_double_quoted_sql is not None
            and tok.token_type == TokenType.STRING
            and allow_double_quoted_sql[tok.start : tok.start + 1] == '"'
        ):
            return True
        return tok.token_type not in (
            TokenType.DOT,
            TokenType.COMMA,
            TokenType.SEMICOLON,
            TokenType.L_PAREN,
            TokenType.R_PAREN,
            TokenType.L_BRACKET,
            TokenType.R_BRACKET,
            TokenType.STRING,
            TokenType.NUMBER,
            TokenType.EQ,
            TokenType.LT,
            TokenType.GT,
            TokenType.COLON,
        )

    @staticmethod
    def _read_dotted_col_tokens(
        tokens: t.Sequence[t.Any],
        start_idx: int,
        allow_double_quoted_sql: t.Optional[str] = None,
    ) -> t.Tuple[t.List[t.Any], int]:
        if start_idx >= len(tokens) or not IcebergSQLParser._is_ident_token(tokens[start_idx], allow_double_quoted_sql):
            return [], start_idx
        ident_tokens = [tokens[start_idx]]
        idx = start_idx + 1
        while (
            idx + 1 < len(tokens)
            and tokens[idx].token_type == TokenType.DOT
            and IcebergSQLParser._is_ident_token(tokens[idx + 1], allow_double_quoted_sql)
        ):
            ident_tokens.append(tokens[idx + 1])
            idx += 2
        return ident_tokens, idx

    @staticmethod
    def _tokens_to_col_path(ident_tokens: t.Sequence[t.Any]) -> ColPath:
        if len(ident_tokens) == 1:
            tok = ident_tokens[0]
            if tok.token_type == TokenType.IDENTIFIER and "." in tok.text:
                return (tok.text,)
            return tok.text
        return tuple(tk.text for tk in ident_tokens)

    @staticmethod
    def parse_create_database(
        query: str,
        dialect: DialectType,
        lowercase: bool = False,
        tokens: t.Optional[t.List[t.Any]] = None,
    ) -> CreateDatabaseMetadata:
        properties: t.Dict[str, str] = {}

        # Extract database properties (token-aware so string literals like COMMENT 'see DBPROPERTIES (a=1)' stay untouched)
        if tokens is None:
            tokens = tokenize(query, dialect=dialect)
        removed_span: t.Optional[t.Tuple[int, int]] = None
        for i, tok in enumerate(tokens):
            if (
                i > 1
                and tok.token_type != TokenType.STRING
                and tok.text.upper() in ("DBPROPERTIES", "PROPERTIES")
                and i + 1 < len(tokens)
                and tokens[i + 1].token_type == TokenType.L_PAREN
            ):
                rparen_idx = IcebergSQLParser._find_matching_paren(tokens, i + 1)
                if rparen_idx is not None:
                    lparen_tok = tokens[i + 1]
                    rparen_tok = tokens[rparen_idx]
                    props_str = query[lparen_tok.end + 1 : rparen_tok.start].strip()
                    if props_str:
                        dummy_ast = parse_one(f"CREATE TABLE _t (_c INT) TBLPROPERTIES ({props_str})", dialect=dialect)
                        dummy_props = t.cast("t.Optional[exp.Properties]", dummy_ast.args.get("properties"))
                        if dummy_props:
                            for prop in dummy_props.expressions:
                                if isinstance(prop, exp.SchemaCommentProperty):
                                    properties["comment"] = IcebergSQLParser.extract_property_str(prop.this)
                                elif isinstance(prop, exp.LocationProperty):
                                    properties["location"] = IcebergSQLParser.extract_property_str(prop.this)
                                elif "value" in prop.args:
                                    key = IcebergSQLParser.extract_property_str(prop.this)
                                    value = IcebergSQLParser.extract_property_str(prop.args["value"])
                                    properties[key] = value
                    has_with_kw = (
                        i > 0
                        and tokens[i - 1].token_type != TokenType.STRING
                        and tokens[i - 1].text.upper() == "WITH"
                    )
                    span_tok_idx = i - 1 if has_with_kw else i
                    span_start = tokens[span_tok_idx].start
                    removed_span = (span_tok_idx, rparen_idx)
                    query = f"{query[:span_start]} {query[rparen_tok.end + 1:]}"
                    break

        create_exp = parse_one(query, dialect=dialect)

        if isinstance(create_exp, exp.Command) and str(create_exp.expression).strip().upper().startswith(("DATABASE", "SCHEMA", "NAMESPACE")):
            tokens = [
                tk
                for k_idx, tk in enumerate(tokens[1:], start=1)
                if removed_span is None or not (removed_span[0] <= k_idx <= removed_span[1])
            ]
            idx = 1 if tokens and tokens[0].text.upper() in ("DATABASE", "SCHEMA", "NAMESPACE") else 0
            if_not_exists = False
            if (
                idx + 2 < len(tokens)
                and tokens[idx].text.upper() == "IF"
                and tokens[idx + 1].text.upper() == "NOT"
                and tokens[idx + 2].text.upper() == "EXISTS"
            ):
                if_not_exists = True
                idx += 3

            ns_parts: t.List[str] = []
            while idx < len(tokens):
                tok = tokens[idx]
                if tok.token_type == TokenType.DOT:
                    idx += 1
                    continue
                if tok.text.upper() in ("COMMENT", "LOCATION", "WITH", "MANAGED") and ns_parts:
                    break
                if tok.token_type == TokenType.SEMICOLON:
                    break
                ns_parts.append(tok.text)
                idx += 1
                if idx < len(tokens) and tokens[idx].token_type != TokenType.DOT:
                    break

            namespace = ".".join(ns_parts)
            if not namespace:
                raise ValueError(f"Could not extract database/schema name from: {query}")
            if lowercase:
                namespace = namespace.lower()

            while idx < len(tokens):
                kw = tokens[idx].text.upper()
                if kw in ("LOCATION", "COMMENT") and idx + 1 < len(tokens) and tokens[idx + 1].token_type == TokenType.STRING:
                    properties[kw.lower()] = tokens[idx + 1].text
                    idx += 2
                else:
                    idx += 1
        elif isinstance(create_exp, exp.Create) and str(create_exp.args.get("kind", "")).upper() in ("DATABASE", "SCHEMA", "NAMESPACE"):
            namespace = IcebergSQLParser.extract_table_name(create_exp.this, dialect, lowercase=lowercase)
            if_not_exists = bool(create_exp.args.get("exists"))

            properties_exp = t.cast("t.Optional[exp.Properties]", create_exp.args.get("properties"))
            if properties_exp:
                for property_exp in properties_exp.expressions:
                    if isinstance(property_exp, exp.LocationProperty):
                        properties["location"] = IcebergSQLParser.extract_property_str(property_exp.this)
                    elif isinstance(property_exp, exp.SchemaCommentProperty):
                        properties["comment"] = IcebergSQLParser.extract_property_str(property_exp.this)
                    elif "value" in property_exp.args:
                        key = IcebergSQLParser.extract_property_str(property_exp.this)
                        value = IcebergSQLParser.extract_property_str(property_exp.args["value"])
                        properties[key] = value
        else:
            raise ValueError(f"Expected a CREATE DATABASE statement, got: {query}")

        return CreateDatabaseMetadata(
            namespace=namespace,
            properties=properties,
            if_not_exists=if_not_exists,
        )

    @staticmethod
    def parse_create_table(
        create_exp: exp.Create,
        dialect: DialectType,
        inferred_schema: t.Optional[Schema] = None,
        lowercase: bool = False,
    ) -> CreateTableMetadata:
        """Converts a sqlglot CREATE TABLE AST into PyIceberg primitives."""
        target_table = IcebergSQLParser.extract_table_name(create_exp, dialect, lowercase=lowercase)

        fields: t.List[NestedField] = []
        identifier_field_ids: t.List[int] = []
        if isinstance(create_exp.this, exp.Schema):
            fields, identifier_field_ids = IcebergSQLParser.parse_schema(create_exp.this)
            schema = Schema(*fields, identifier_field_ids=identifier_field_ids)
        elif isinstance(create_exp.this, exp.Table):
            if inferred_schema is None:
                raise ValueError("CREATE TABLE AS SELECT statements require an inferred schema.")
            schema = inferred_schema
            fields = list(schema.fields)
            identifier_field_ids = list(schema.identifier_field_ids)
        else:
            raise ValueError("Unsupported CREATE TABLE target.")

        tblproperties = {}
        next_field_id = itertools.count(max(schema.field_ids, default=0) + 1)
        tbl_location = None
        partition_fields = []
        partition_field_id = PARTITION_FIELD_ID_START
        properties_exp = t.cast(exp.Properties, create_exp.args.get("properties"))
        if properties_exp:
            property_exp: exp.Property
            for property_exp in properties_exp.expressions:
                if isinstance(property_exp, (exp.FileFormatProperty, exp.ExternalProperty)):
                    pass
                elif isinstance(property_exp, exp.LocationProperty):
                    tbl_location = IcebergSQLParser.extract_property_str(property_exp.this)
                elif isinstance(property_exp, exp.SchemaCommentProperty):
                    tblproperties["comment"] = IcebergSQLParser.extract_property_str(property_exp.this)
                elif isinstance(property_exp, exp.PartitionedByProperty):
                    for part_exp in t.cast("exp.Schema", property_exp.this).expressions:
                        if isinstance(part_exp, exp.ColumnDef):
                            # Hive-style typed partition column: PARTITIONED BY (dt STRING)
                            col_name = part_exp.name
                            if not any(f.name.lower() == col_name.lower() for f in fields):
                                field_id = next(next_field_id)
                                part_col = IcebergSQLParser.parse_column_def(part_exp, next_field_id)
                                fields.append(NestedField(
                                    field_id=field_id,
                                    name=part_col.name,
                                    field_type=part_col.field_type,
                                    required=part_col.required,
                                    doc=part_col.doc,
                                    initial_default=part_col.initial_default,
                                    write_default=part_col.initial_default,
                                ))
                                schema = Schema(*fields, identifier_field_ids=identifier_field_ids)
                            transform = IdentityTransform()
                            partition_field_name = col_name
                        elif isinstance(part_exp, (exp.Identifier, exp.Column)):
                            col_name = IcebergSQLParser._extract_partition_col_path(part_exp)
                            transform = IdentityTransform()
                            partition_field_name = col_name.replace(".", "_")
                        elif isinstance(part_exp, exp.Anonymous):
                            transform_name = part_exp.name.lower()
                            if transform_name in _UNARY_PARTITION_TRANSFORMS:
                                if len(part_exp.expressions) != 1:
                                    raise ValueError(f"Partition transform '{transform_name}' requires 1 argument.")
                                transform_cls, suffix = _UNARY_PARTITION_TRANSFORMS[transform_name]
                                transform = transform_cls()
                                col_name = IcebergSQLParser._extract_partition_col_path(part_exp.expressions[0])
                                base_name = col_name.replace(".", "_")
                                partition_field_name = f"{base_name}_{suffix}" if suffix else base_name
                            elif transform_name in _BINARY_PARTITION_TRANSFORMS:
                                transform_cls, suffix, sig = _BINARY_PARTITION_TRANSFORMS[transform_name]
                                if len(part_exp.expressions) != 2:
                                    raise ValueError(f"Partition transform '{transform_name}' requires 2 arguments: {sig}.")
                                param = int(t.cast("exp.Literal", part_exp.expressions[0]).to_py())
                                col_name = IcebergSQLParser._extract_partition_col_path(part_exp.expressions[1])
                                transform = transform_cls(param)
                                partition_field_name = f"{col_name.replace('.', '_')}_{suffix}_{param}"
                            else:
                                raise NotImplementedError(f"Unsupported partition transform: {transform_name}")
                        else:
                            col_name = IcebergSQLParser._extract_partition_col_path(part_exp.this)
                            safe_col = col_name.replace(".", "_")
                            partition_field_name = f"{safe_col}_{type(part_exp).__name__.lower()}"

                            # Reference: https://iceberg.apache.org/docs/latest/spark-ddl/#partitioned-by
                            if isinstance(part_exp, exp.Year):
                                transform = YearTransform()
                            elif isinstance(part_exp, exp.Month):
                                transform = MonthTransform()
                            elif (
                                isinstance(part_exp, (exp.Day, exp.Date))
                                or (
                                    isinstance(part_exp, exp.Cast)
                                    and isinstance(part_exp.to, exp.DataType)
                                    and part_exp.to.this == exp.DataType.Type.DATE
                                )
                            ):
                                transform = DayTransform()
                                partition_field_name = f"{safe_col}_day"
                            elif isinstance(part_exp, exp.Hour):
                                transform = HourTransform()
                            elif isinstance(part_exp, exp.PartitionedByBucket):
                                num_buckets = int(t.cast("exp.Literal", part_exp.expression).to_py())
                                transform = BucketTransform(num_buckets)
                                partition_field_name = f"{safe_col}_bucket_{num_buckets}"
                            elif isinstance(part_exp, exp.PartitionByTruncate):
                                width = int(t.cast("exp.Literal", part_exp.expression).to_py())
                                transform = TruncateTransform(width)
                                partition_field_name = f"{safe_col}_truncate_{width}"
                            else:
                                raise NotImplementedError(f"Unsupported partition transform: {type(part_exp).__name__}")

                        partition_fields.append(PartitionField(
                            source_id=schema.find_field(col_name, case_sensitive=False).field_id,
                            field_id=partition_field_id,
                            transform=transform,
                            name=partition_field_name,
                        ))
                        partition_field_id += 1
                elif "value" in property_exp.args:
                    key = IcebergSQLParser.extract_property_str(property_exp.this)
                    value = IcebergSQLParser.extract_property_str(property_exp.args["value"])
                    tblproperties[key] = value
                else:
                    raise NotImplementedError(f"Unsupported table property type: {type(property_exp).__name__}") 
        partition_spec = PartitionSpec(*partition_fields) if partition_fields else UNPARTITIONED_PARTITION_SPEC

        return CreateTableMetadata(
            table_name=target_table,
            schema=schema,
            partition_spec=partition_spec,
            location=tbl_location,
            properties=tblproperties,
            if_not_exists=bool(create_exp.args.get("exists"))
        )

    @staticmethod
    def _split_top_level_comma_tokens(
        tokens: t.Sequence[t.Any],
        start: int = 0,
        end: t.Optional[int] = None,
        *,
        stop_on_semicolon: bool = False,
    ) -> t.List[t.List[t.Any]]:
        groups: t.List[t.List[t.Any]] = []
        curr: t.List[t.Any] = []
        paren_depth = 0
        angle_depth = 0
        limit = len(tokens) if end is None else end
        for i in range(start, limit):
            tok = tokens[i]
            if tok.token_type == TokenType.L_PAREN:
                paren_depth += 1
            elif tok.token_type == TokenType.R_PAREN:
                paren_depth = max(0, paren_depth - 1)
            elif tok.token_type == TokenType.LT:
                angle_depth += 1
            elif tok.token_type == TokenType.GT:
                angle_depth = max(0, angle_depth - 1)
            elif paren_depth == 0 and angle_depth == 0:
                if tok.token_type == TokenType.COMMA:
                    if curr:
                        groups.append(curr)
                        curr = []
                    continue
                if stop_on_semicolon and tok.token_type == TokenType.SEMICOLON:
                    break
            curr.append(tok)
        if curr:
            groups.append(curr)
        return groups

    @staticmethod
    def _find_trailing_after_keyword(
        tokens: t.Sequence[t.Any],
        start: int,
        end: int,
        *,
        min_match_idx: int = 0,
    ) -> t.Tuple[t.Optional[int], t.List[t.Any]]:
        tp, ta, tb = 0, 0, 0
        candidates: t.List[int] = []
        for k in range(start, end):
            tk = tokens[k]
            if tk.token_type == TokenType.L_PAREN:
                tp += 1
            elif tk.token_type == TokenType.R_PAREN:
                tp = max(0, tp - 1)
            elif tk.token_type == TokenType.LT:
                ta += 1
            elif tk.token_type == TokenType.GT:
                ta = max(0, ta - 1)
            elif tk.token_type == TokenType.L_BRACKET:
                tb += 1
            elif tk.token_type == TokenType.R_BRACKET:
                tb = max(0, tb - 1)
            elif (
                tp == 0
                and ta == 0
                and tb == 0
                and tk.token_type not in (TokenType.STRING, TokenType.IDENTIFIER)
                and tk.text.upper() == "AFTER"
                and k >= min_match_idx
                and (k == 0 or tokens[k - 1].token_type != TokenType.DOT)
            ):
                candidates.append(k)
        for cand_idx in reversed(candidates):
            after_idents, after_end = IcebergSQLParser._read_dotted_col_tokens(tokens, cand_idx + 1)
            if after_idents and after_end == end:
                return cand_idx, after_idents
        return None, []

    @staticmethod
    def _apply_text_spans(
        base_text: str,
        base_offset: int,
        spans: t.Sequence[t.Tuple[int, int, str]],
    ) -> str:
        if not spans:
            return base_text
        result = base_text
        for s_start, s_end, repl in sorted(spans, key=lambda x: x[0], reverse=True):
            result = f"{result[: s_start - base_offset]}{repl}{result[s_end - base_offset :]}"
        return result

    @staticmethod
    def _parse_alter_unset_tblproperties(
        c_tokens: t.Sequence[t.Any],
    ) -> t.Optional[t.Tuple[t.List[str], bool]]:
        # ALTER TABLE table_identifier UNSET TBLPROPERTIES ( key1, key2, ... )
        if not (
            len(c_tokens) >= 3
            and c_tokens[0].token_type != TokenType.STRING
            and c_tokens[0].text.upper() == "UNSET"
            and c_tokens[1].token_type != TokenType.STRING
            and c_tokens[1].text.upper() == "TBLPROPERTIES"
        ):
            return None
        p_idx = 2
        unset_if_exists = False
        if (
            p_idx + 1 < len(c_tokens)
            and c_tokens[p_idx].token_type != TokenType.STRING
            and c_tokens[p_idx].text.upper() == "IF"
            and c_tokens[p_idx + 1].token_type != TokenType.STRING
            and c_tokens[p_idx + 1].text.upper() == "EXISTS"
        ):
            unset_if_exists = True
            p_idx += 2
        if p_idx >= len(c_tokens) or c_tokens[p_idx].token_type != TokenType.L_PAREN:
            return None
        rparen_idx = IcebergSQLParser._find_matching_paren(c_tokens, p_idx)
        if rparen_idx is None or rparen_idx != len(c_tokens) - 1:
            return None
        key_groups = IcebergSQLParser._split_top_level_comma_tokens(c_tokens, p_idx + 1, rparen_idx)
        keys: t.List[str] = []
        for grp in key_groups:
            if len(grp) == 1:
                key_name = grp[0].text
            else:
                parts = [tk.text for tk in grp if tk.token_type != TokenType.DOT]
                key_name = ".".join(parts) if parts else ""
            if key_name:
                keys.append(key_name)
        return keys, unset_if_exists

    @staticmethod
    def _parse_alter_drop_columns_paren(
        c_tokens: t.Sequence[t.Any],
    ) -> t.Optional[t.List[DeleteColumnAction]]:
        d_idx = 1
        if (
            d_idx < len(c_tokens)
            and c_tokens[d_idx].token_type != TokenType.STRING
            and c_tokens[d_idx].text.upper() in ("COLUMN", "COLUMNS")
        ):
            d_idx += 1
        drop_if_exists = False
        if (
            d_idx + 1 < len(c_tokens)
            and c_tokens[d_idx].token_type != TokenType.STRING
            and c_tokens[d_idx].text.upper() == "IF"
            and c_tokens[d_idx + 1].token_type != TokenType.STRING
            and c_tokens[d_idx + 1].text.upper() == "EXISTS"
        ):
            drop_if_exists = True
            d_idx += 2
        if d_idx >= len(c_tokens) or c_tokens[d_idx].token_type != TokenType.L_PAREN:
            return None
        rparen_idx = IcebergSQLParser._find_matching_paren(c_tokens, d_idx)
        if rparen_idx is None or rparen_idx != len(c_tokens) - 1:
            return None
        drop_groups = IcebergSQLParser._split_top_level_comma_tokens(c_tokens, d_idx + 1, rparen_idx)
        if not drop_groups:
            return None
        parsed_drops: t.List[DeleteColumnAction] = []
        for grp in drop_groups:
            col_toks, consumed = IcebergSQLParser._read_dotted_col_tokens(grp, 0)
            if not col_toks or consumed != len(grp):
                return None
            parsed_drops.append(
                DeleteColumnAction(
                    path=IcebergSQLParser._tokens_to_col_path(col_toks),
                    if_exists=drop_if_exists,
                )
            )
        return parsed_drops

    @staticmethod
    def _collect_add_item_spans(
        item_toks: t.Sequence[t.Any],
        register_placeholder: t.Callable[[t.Sequence[t.Any]], str],
        spans: t.List[t.Tuple[int, int, str]],
    ) -> None:
        col_idents, after_col = IcebergSQLParser._read_dotted_col_tokens(item_toks, 0)
        if not col_idents:
            return
        if len(col_idents) > 1:
            spans.append((col_idents[0].start, col_idents[-1].end + 1, register_placeholder(col_idents)))
        after_idx, after_idents = IcebergSQLParser._find_trailing_after_keyword(
            item_toks, after_col, len(item_toks), min_match_idx=after_col + 1
        )
        if after_idx is not None and len(after_idents) > 1:
            spans.append((after_idents[0].start, after_idents[-1].end + 1, register_placeholder(after_idents)))

    @staticmethod
    def _rewrite_alter_add_clauses(
        raw_clause: str,
        c_start: int,
        c_tokens: t.Sequence[t.Any],
        register_placeholder: t.Callable[[t.Sequence[t.Any]], str],
    ) -> t.List[str]:
        pos = 1
        if pos < len(c_tokens) and c_tokens[pos].token_type != TokenType.STRING and c_tokens[pos].text.upper() in ("COLUMN", "COLUMNS"):
            pos += 1
        has_if_not_exists = (
            pos + 2 < len(c_tokens)
            and c_tokens[pos].token_type != TokenType.STRING
            and c_tokens[pos].text.upper() == "IF"
            and c_tokens[pos + 1].token_type != TokenType.STRING
            and c_tokens[pos + 1].text.upper() == "NOT"
            and c_tokens[pos + 2].token_type != TokenType.STRING
            and c_tokens[pos + 2].text.upper() == "EXISTS"
        )
        if has_if_not_exists:
            pos += 3
        if pos < len(c_tokens) and c_tokens[pos].token_type == TokenType.L_PAREN:
            rparen_rel = IcebergSQLParser._find_matching_paren(c_tokens, pos)
            if rparen_rel is not None:
                sub_items = IcebergSQLParser._split_top_level_comma_tokens(c_tokens, pos + 1, rparen_rel)
                if has_if_not_exists and sub_items:
                    out_clauses: t.List[str] = []
                    for sub_item in sub_items:
                        if not sub_item:
                            continue
                        item_start = sub_item[0].start
                        item_raw = raw_clause[item_start - c_start : sub_item[-1].end + 1 - c_start].strip()
                        item_spans: t.List[t.Tuple[int, int, str]] = []
                        IcebergSQLParser._collect_add_item_spans(sub_item, register_placeholder, item_spans)
                        rewritten_item = IcebergSQLParser._apply_text_spans(item_raw, item_start, item_spans)
                        out_clauses.append(f"ADD COLUMN IF NOT EXISTS {rewritten_item}")
                    if out_clauses:
                        return out_clauses
                spans: t.List[t.Tuple[int, int, str]] = []
                for sub_item in sub_items:
                    IcebergSQLParser._collect_add_item_spans(sub_item, register_placeholder, spans)
                return [IcebergSQLParser._apply_text_spans(raw_clause, c_start, spans)]
        spans = []
        IcebergSQLParser._collect_add_item_spans(c_tokens[pos:], register_placeholder, spans)
        return [IcebergSQLParser._apply_text_spans(raw_clause, c_start, spans)]

    @staticmethod
    def _rewrite_alter_modify_clause(
        raw_clause: str,
        c_start: int,
        c_tokens: t.Sequence[t.Any],
        op_kw: str,
        query: str,
        register_placeholder: t.Callable[[t.Sequence[t.Any]], str],
    ) -> t.Tuple[str, t.Optional[MoveColumnAction], bool]:
        # Extract FIRST / AFTER clauses before parsing
        col_rel = 1
        if c_tokens[col_rel].token_type != TokenType.STRING and c_tokens[col_rel].text.upper() == "COLUMN":
            col_rel += 1
        col_ident_tokens, after_col_rel = IcebergSQLParser._read_dotted_col_tokens(c_tokens, col_rel)
        if not col_ident_tokens:
            return raw_clause, None, False

        clause_move: t.Optional[MoveColumnAction] = None
        pos_start: t.Optional[int] = None
        if len(c_tokens) > after_col_rel:
            after_tok_rel, after_idents = IcebergSQLParser._find_trailing_after_keyword(
                c_tokens,
                after_col_rel,
                len(c_tokens),
                min_match_idx=(after_col_rel + 1 if op_kw == "CHANGE" else after_col_rel),
            )
            if after_tok_rel is not None:
                clause_move = MoveColumnAction(
                    path=IcebergSQLParser._tokens_to_col_path(col_ident_tokens),
                    after_path=IcebergSQLParser._tokens_to_col_path(after_idents),
                )
                pos_start = c_tokens[after_tok_rel].start
            else:
                last_tok = c_tokens[-1]
                prev_tok = c_tokens[-2] if len(c_tokens) - 2 >= after_col_rel else None
                if (
                    last_tok.token_type not in (TokenType.STRING, TokenType.IDENTIFIER)
                    and last_tok.text.upper() == "FIRST"
                    and (op_kw != "CHANGE" or len(c_tokens) - 1 > after_col_rel)
                    and not (
                        prev_tok is not None
                        and prev_tok.token_type not in (TokenType.STRING, TokenType.IDENTIFIER)
                        and prev_tok.text.upper() in ("TO", "AFTER")
                    )
                ):
                    clause_move = MoveColumnAction(
                        path=IcebergSQLParser._tokens_to_col_path(col_ident_tokens),
                        first=True,
                    )
                    pos_start = last_tok.start

        if pos_start is not None:
            intermediate = query[col_ident_tokens[-1].end + 1 : pos_start].strip()
            if not intermediate and clause_move is not None:
                return raw_clause, clause_move, True
            col_ph = register_placeholder(col_ident_tokens)
            return f"{op_kw} COLUMN {col_ph} {intermediate}", clause_move, False
        if len(col_ident_tokens) > 1:
            col_ph = register_placeholder(col_ident_tokens)
            rewritten = IcebergSQLParser._apply_text_spans(
                raw_clause, c_start, [(col_ident_tokens[0].start, col_ident_tokens[-1].end + 1, col_ph)]
            )
            return rewritten, clause_move, False
        return raw_clause, clause_move, False

    @staticmethod
    def _record_alter_set(action: exp.AlterSet, props_to_set: t.Dict[str, str]) -> None:
        if not action.expressions:
            raise NotImplementedError(f"Unsupported ALTER TABLE SET clause: {action.sql()}")
        for set_exp in action.expressions:
            if isinstance(set_exp, exp.Properties):
                for property_exp in set_exp.expressions:
                    if isinstance(property_exp, exp.SchemaCommentProperty):
                        props_to_set["comment"] = IcebergSQLParser.extract_property_str(property_exp.this)
                    elif "value" in property_exp.args:
                        key = IcebergSQLParser.extract_property_str(property_exp.this)
                        value = IcebergSQLParser.extract_property_str(property_exp.args["value"])
                        props_to_set[key] = value
                    else:
                        raise NotImplementedError(f"Unsupported table property type: {type(property_exp).__name__}")
            else:
                raise NotImplementedError(f"Unsupported ALTER TABLE SET clause: {set_exp.sql()}")

    @staticmethod
    def _record_alter_column_defs(
        action: t.Union[exp.Schema, exp.ColumnDef],
        resolve_col_path: t.Callable[[exp.Expression], ColPath],
        schema_actions: t.List[AlterSchemaAction],
    ) -> None:
        # ALTER TABLE ADD COLUMN(S)
        col_defs: t.List[exp.ColumnDef] = [action] if isinstance(action, exp.ColumnDef) else action.expressions
        for col_def in col_defs:
            new_col = IcebergSQLParser.parse_column_def(col_def)
            col_path = resolve_col_path(col_def.this)
            schema_actions.append(AddColumnAction(
                path=col_path,
                field_type=new_col.field_type,
                doc=new_col.doc,
                required=new_col.required,
                default_value=new_col.initial_default,
                if_not_exists=bool(col_def.args.get("exists") or action.args.get("exists")),
            ))

            position: t.Optional[exp.ColumnPosition] = col_def.args.get("position")
            if position:
                pos_kind = position.args.get("position")
                if pos_kind == "FIRST":
                    schema_actions.append(MoveColumnAction(path=col_path, first=True, from_add_column=True))
                elif pos_kind == "AFTER":
                    after_path = resolve_col_path(position.this)
                    schema_actions.append(
                        MoveColumnAction(path=col_path, after_path=after_path, from_add_column=True)
                    )
                else:
                    raise ValueError(f"Unsupported column position: {pos_kind}")

    @staticmethod
    def _record_alter_column_op(
        action: exp.AlterColumn,
        dialect: DialectType,
        resolve_col_path: t.Callable[[exp.Expression], ColPath],
        schema_actions: t.List[AlterSchemaAction],
        *,
        option_comment: t.Optional[str] = None,
    ) -> None:
        if action.args.get("default") is not None or (action.args.get("drop") and action.args.get("allow_null") is None):
            raise NotImplementedError(f"Unsupported ALTER COLUMN action: {action.sql(dialect=dialect)}")
        col_path = resolve_col_path(action.this)
        rename_to = action.args.get("rename_to")
        did_rename = False
        if rename_to is not None:
            from_leaf = col_path[-1] if isinstance(col_path, tuple) else col_path
            to_name = rename_to.name
            if from_leaf != to_name:
                schema_actions.append(RenameColumnAction(from_path=col_path, to_name=to_name))
                did_rename = True

        col_dtype = IcebergSQLParser.convert_data_type(action.args.get("dtype")) if action.args.get("dtype") else None
        comment_lit: t.Optional[exp.Literal] = action.args.get("comment")
        doc = (
            comment_lit.to_py()
            if comment_lit and hasattr(comment_lit, "to_py")
            else (comment_lit if isinstance(comment_lit, str) else option_comment)
        )
        allow_null = action.args.get("allow_null")
        required = (not allow_null) if allow_null is not None else None
        if col_dtype is not None or required is not None or doc is not None:
            schema_actions.append(UpdateColumnAction(
                path=col_path,
                field_type=col_dtype,
                required=required,
                doc=doc,
            ))
        elif not did_rename:
            raise NotImplementedError(f"Unsupported ALTER COLUMN action: {action.sql(dialect=dialect)}")

    @staticmethod
    def _record_modify_column_op(
        action: exp.ModifyColumn,
        resolve_col_path: t.Callable[[exp.Expression], ColPath],
        schema_actions: t.List[AlterSchemaAction],
    ) -> None:
        col_def = t.cast("exp.ColumnDef", action.this)
        if any(isinstance(c.kind, exp.DefaultColumnConstraint) for c in col_def.constraints):
            raise NotImplementedError(f"Unsupported ALTER COLUMN DEFAULT action: {action.sql()}")
        new_col = IcebergSQLParser.parse_column_def(col_def)
        rename_from = action.args.get("rename_from")
        if rename_from is not None:
            from_path = resolve_col_path(rename_from)
            from_leaf = from_path[-1] if isinstance(from_path, tuple) else from_path
            to_name = col_def.name
            if from_leaf != to_name:
                schema_actions.append(RenameColumnAction(from_path=from_path, to_name=to_name))
            col_path = from_path
        else:
            col_path = resolve_col_path(col_def.this)

        required = None
        for constr in col_def.constraints:
            if isinstance(constr.kind, exp.NotNullColumnConstraint):
                required = not constr.kind.args.get("allow_null")

        schema_actions.append(UpdateColumnAction(
            path=col_path,
            field_type=new_col.field_type,
            required=required,
            doc=new_col.doc,
        ))

        position = col_def.args.get("position")
        if position:
            pos_kind = position.args.get("position")
            if pos_kind == "FIRST":
                schema_actions.append(MoveColumnAction(path=col_path, first=True))
            elif pos_kind == "AFTER":
                after_path = resolve_col_path(position.this)
                schema_actions.append(MoveColumnAction(path=col_path, after_path=after_path))
            else:
                raise ValueError(f"Unsupported column position: {pos_kind}")

    @staticmethod
    def parse_alter_table(
        query: str,
        dialect: DialectType,
        lowercase: bool = False,
        tokens: t.Optional[t.List[t.Any]] = None,
    ) -> AlterTableMetadata:
        orig_query = query
        if tokens is None:
            tokens = tokenize(query, dialect=dialect)

        if not (
            len(tokens) >= 3
            and tokens[0].token_type != TokenType.STRING
            and tokens[0].text.upper() == "ALTER"
            and tokens[1].token_type != TokenType.STRING
            and tokens[1].text.upper() == "TABLE"
        ):
            alter_exp = parse_one(orig_query, dialect=dialect)
            if not isinstance(alter_exp, exp.Alter):
                alter_exp = parse_one(orig_query, dialect=Dialects.MYSQL)
                if not isinstance(alter_exp, exp.Alter):
                    raise ValueError(f"Unsupported SQL statement: {orig_query}")
            if (alter_exp.kind or "").upper() != "TABLE":
                raise NotImplementedError(f"ALTER {alter_exp.kind} unsupported.")
            raise ValueError(f"Unsupported SQL statement: {orig_query}")

        table_if_exists = False
        tbl_start = 2
        if (
            tbl_start + 1 < len(tokens)
            and tokens[tbl_start].token_type != TokenType.STRING
            and tokens[tbl_start].text.upper() == "IF"
            and tokens[tbl_start + 1].token_type != TokenType.STRING
            and tokens[tbl_start + 1].text.upper() == "EXISTS"
        ):
            table_if_exists = True
            tbl_start += 2

        tbl_ident_tokens, i = IcebergSQLParser._read_dotted_col_tokens(tokens, tbl_start)
        if not tbl_ident_tokens:
            raise ValueError(f"Unsupported SQL statement: {orig_query}")

        tbl_sql = query[tbl_ident_tokens[0].start : tbl_ident_tokens[-1].end + 1]
        parse_header = f"ALTER TABLE {tbl_sql}"
        header_exp = parse_one(f"{parse_header} SET TBLPROPERTIES ()", dialect=dialect)
        target_table = IcebergSQLParser.extract_table_name(header_exp.this, dialect=dialect, lowercase=lowercase)

        # Split remaining tokens into top-level comma-separated clauses so each clause preserves SQL order
        clauses = IcebergSQLParser._split_top_level_comma_tokens(tokens, start=i, stop_on_semicolon=True)
        if not clauses:
            raise ValueError(f"Unsupported SQL statement: {orig_query}")

        path_placeholders: t.Dict[str, ColPath] = {}

        def _register_placeholder(ident_tokens: t.Sequence[t.Any]) -> str:
            col_path = IcebergSQLParser._tokens_to_col_path(ident_tokens)
            if len(ident_tokens) <= 1:
                return query[ident_tokens[0].start : ident_tokens[-1].end + 1]
            ph_name = f"__ice_path_{len(path_placeholders)}__"
            path_placeholders[ph_name] = col_path
            return f"`{ph_name}`"

        def _resolve_col_path(col_exp: exp.Expression) -> ColPath:
            extracted = IcebergSQLParser.extract_col_path(col_exp)
            if isinstance(extracted, str) and extracted in path_placeholders:
                return path_placeholders[extracted]
            if isinstance(extracted, tuple) and len(extracted) == 1 and extracted[0] in path_placeholders:
                return path_placeholders[extracted[0]]
            return extracted

        rename_tbl_to: t.Optional[str] = None
        props_to_set: t.Dict[str, str] = {}
        props_to_remove: t.List[str] = []
        props_to_remove_if_exists: t.Set[str] = set()
        property_actions: t.List[t.Tuple[str, t.Any]] = []
        schema_actions: t.List[AlterSchemaAction] = []

        for c_tokens in clauses:
            c_start = c_tokens[0].start
            raw_clause = query[c_start : c_tokens[-1].end + 1]
            first_tok = c_tokens[0]
            kw = first_tok.text.upper() if first_tok.token_type != TokenType.STRING else ""

            unset_res = IcebergSQLParser._parse_alter_unset_tblproperties(c_tokens)
            if unset_res is not None:
                unset_keys, unset_if_exists = unset_res
                property_actions.append(("unset", (list(unset_keys), unset_if_exists)))
                for k in unset_keys:
                    props_to_set.pop(k, None)
                    if k not in props_to_remove:
                        props_to_remove.append(k)
                    if unset_if_exists:
                        props_to_remove_if_exists.add(k)
                    else:
                        props_to_remove_if_exists.discard(k)
                continue

            clause_move: t.Optional[MoveColumnAction] = None
            rewritten_clauses = [raw_clause]
            if (
                kw in ("ALTER", "CHANGE", "MODIFY")
                and len(c_tokens) > 1
                and not (c_tokens[1].token_type != TokenType.STRING and c_tokens[1].text.upper() == "TABLE")
            ):
                rewritten_clause, clause_move, is_standalone_move = IcebergSQLParser._rewrite_alter_modify_clause(
                    raw_clause, c_start, c_tokens, kw, query, _register_placeholder
                )
                if is_standalone_move and clause_move is not None:
                    schema_actions.append(clause_move)
                    continue
                rewritten_clauses = [rewritten_clause]
            elif kw == "ADD":
                rewritten_clauses = IcebergSQLParser._rewrite_alter_add_clauses(
                    raw_clause, c_start, c_tokens, _register_placeholder
                )
            elif kw == "DROP":
                parsed_drops = IcebergSQLParser._parse_alter_drop_columns_paren(c_tokens)
                if parsed_drops is not None:
                    schema_actions.extend(parsed_drops)
                    continue

            for rc in rewritten_clauses:
                stmt = f"{parse_header} {rc}"
                clause_alter = parse_one(stmt, dialect=dialect)
                if not isinstance(clause_alter, exp.Alter):
                    # Fallback to MySQL dialect for ALTER TABLE DROP COLUMN / CHANGE COLUMN
                    clause_alter = parse_one(stmt, dialect=Dialects.MYSQL)
                    if not isinstance(clause_alter, exp.Alter):
                        raise ValueError(
                            f"Unsupported SQL statement: {orig_query}\n"
                            'You may need to quote field names that contain "."'
                        )

                option_comment: t.Optional[str] = None
                for opt in (clause_alter.args.get("options") or ()):
                    if isinstance(opt, exp.SchemaCommentProperty):
                        option_comment = IcebergSQLParser.extract_property_str(opt.this)

                for action in clause_alter.actions:
                    if isinstance(action, exp.AlterRename):
                        rename_tbl_to = IcebergSQLParser.extract_table_name(action.this, dialect, lowercase=lowercase)
                    elif isinstance(action, exp.AlterSet):
                        clause_props: t.Dict[str, str] = {}
                        IcebergSQLParser._record_alter_set(action, clause_props)
                        if clause_props:
                            property_actions.append(("set", clause_props))
                            props_to_set.update(clause_props)
                            for k in clause_props:
                                if k in props_to_remove:
                                    props_to_remove.remove(k)
                                props_to_remove_if_exists.discard(k)
                    elif isinstance(action, (exp.Schema, exp.ColumnDef)):
                        IcebergSQLParser._record_alter_column_defs(action, _resolve_col_path, schema_actions)
                    elif isinstance(action, exp.RenameColumn):
                        from_path = _resolve_col_path(action.this)
                        from_leaf = from_path[-1] if isinstance(from_path, tuple) else from_path
                        to_name = t.cast("exp.Column", action.args["to"]).name
                        if from_leaf != to_name:
                            schema_actions.append(RenameColumnAction(from_path=from_path, to_name=to_name))
                    elif isinstance(action, exp.AlterColumn):
                        IcebergSQLParser._record_alter_column_op(
                            action, dialect, _resolve_col_path, schema_actions, option_comment=option_comment
                        )
                    elif isinstance(action, exp.ModifyColumn):
                        IcebergSQLParser._record_modify_column_op(action, _resolve_col_path, schema_actions)
                    elif isinstance(action, exp.Drop) and (action.kind or "").upper() in ("COLUMN", "COLUMNS"):
                        drop_targets = action.this.expressions if isinstance(action.this, exp.Schema) else [action.this]
                        drop_if_exists = bool(action.args.get("exists"))
                        for drop_node in drop_targets:
                            schema_actions.append(DeleteColumnAction(
                                path=_resolve_col_path(drop_node),
                                if_exists=drop_if_exists,
                            ))
                    else:
                        raise ValueError(f"Unsupported SQL statement: {orig_query}")

            if clause_move is not None:
                schema_actions.append(clause_move)

        return AlterTableMetadata(
            target_table=target_table,
            rename_table_to=rename_tbl_to,
            properties_to_set=props_to_set,
            properties_to_remove=props_to_remove,
            properties_to_remove_if_exists=props_to_remove_if_exists,
            property_actions=property_actions,
            schema_actions=schema_actions,
            if_exists=table_if_exists,
        )
