import re
import typing as t
from sqlglot import exp
from sqlglot.dialects.dialect import Dialect, NormalizationStrategy
from sqlglot.errors import ParseError
from sqlglot.parser import Parser
from sqlglot.generator import Generator
from sqlglot.tokens import Tokenizer, TokenType

from engines.kafka.kafka_utils import TopicValidator

# A regex to validate Kafka topic names as per the rules.
# Allows alphanumeric, '.', '_', '-' and a length of 1-249.
TOPIC_NAME_REGEX = re.compile(r"\A[a-zA-Z0-9._-]{1,249}\Z")

ALLOWED_KAFKA_FIELDS = {
    "key", "value", "topic", "partition", "offset",
    "timestamp", "timestamptype", "headers",
}

_ALLOWED_CREATE_PROPERTIES = {"PARTITIONS", "REPLICAS"}
_UNQUOTED_SQL_IDENT_SEGMENT_RE = re.compile(r"\A[a-zA-Z_][a-zA-Z0-9_-]*\Z")


def _is_safe_unquoted_identifier(name: str, reserved_keywords: t.AbstractSet[str]) -> bool:
    if not TopicValidator.is_valid(name):
        return False
    return all(
        bool(_UNQUOTED_SQL_IDENT_SEGMENT_RE.fullmatch(seg))
        and seg.upper() not in reserved_keywords
        for seg in name.split(".")
    )


class Kafka(Dialect):
    """
    The Kafka custom dialect for SQLGlot.

    This dialect treats Kafka topics as tables and enforces Kafka-specific rules:
    - `TOPIC` and `TABLE` are interchangeable keywords for DDL statements.
    - Unquoted identifiers must follow Kafka topic naming conventions (alphanumeric, '.', '_', '-').
    - Quoted identifiers can represent a comma-separated list of topics.
    - Projections (`SELECT` clauses) on a topic directly are restricted to simple selections
      of allowed Kafka message fields (or `*` / `t.*`), rejecting transformations.
    - `CREATE TABLE` / `CREATE TOPIC` statements only allow `PARTITIONS` and `REPLICAS`
      properties with positive integer values.
    """
    NORMALIZATION_STRATEGY = NormalizationStrategy.CASE_SENSITIVE

    class Tokenizer(Tokenizer):
        IDENTIFIERS = ['"']
        VAR_SINGLE_TOKENS = set(Tokenizer.VAR_SINGLE_TOKENS) | {"-"}

        KEYWORDS = {
            **Tokenizer.KEYWORDS,
            "TOPIC": TokenType.TABLE,
            "PARTITIONS": TokenType.VAR,
            "REPLICAS": TokenType.VAR,
        }

    class Parser(Parser):
        def _parse_with(self, skip_with_token: bool = False) -> t.Optional[exp.With]:
            if skip_with_token or self._match(TokenType.WITH):
                if self._match(TokenType.RECURSIVE):
                    raise ParseError("WITH RECURSIVE clauses are not supported in Kafka SQL.")
                raise ParseError("CTE (WITH) clauses are not supported in Kafka SQL.")
            return None

        def _validate_topic_name(self, name: str) -> None:
            """Validates a single topic name against Kafka's naming rules."""
            reason = TopicValidator.detect_invalid_topic(name)
            if reason is not None:
                raise ParseError(f"Invalid Kafka topic name: '{name}'. {reason}.")

        def _parse_table(self, **kwargs) -> t.Optional[exp.Expression]:
            """
            Overrides the table parser to validate topic names.
            - For unquoted identifiers, it validates all parts and the full dotted name.
            - For a single quoted identifier containing commas, it splits by comma and validates each part.
            """
            table_expr = super()._parse_table(**kwargs)

            if table_expr and isinstance(table_expr, exp.Table):
                parts = _extract_table_parts(table_expr)
                if len(parts) == 1 and parts[0].quoted:
                    raw = parts[0].this
                    if "," in raw:
                        topic_names = [name.strip(" ") for name in raw.split(",")]
                        if not topic_names or any(not name for name in topic_names):
                            raise ParseError(
                                "Quoted topic identifier cannot be empty or contain empty names "
                                "after splitting by comma."
                            )
                        for topic_name in topic_names:
                            self._validate_topic_name(topic_name)
                    else:
                        self._validate_topic_name(raw)
                elif parts:
                    for part in parts:
                        if not part.this or not TopicValidator.contains_valid_pattern(part.this):
                            self._validate_topic_name(part.this)
                    full_name = ".".join(part.this for part in parts)
                    self._validate_topic_name(full_name)

            return table_expr

        def _parse_select(self, **kwargs) -> t.Optional[exp.Expression]:
            """
            Overrides the SELECT parser to validate that only allowed Kafka fields are selected
            (with no transformations) WHEN querying directly from a topic. This check is skipped
            for subqueries, CTEs, and FROM-less queries.
            """
            select_expr = super()._parse_select(**kwargs)

            if not isinstance(select_expr, exp.Select):
                return select_expr

            from_clause = select_expr.args.get("from_") or select_expr.args.get("from")
            if from_clause is None:
                return select_expr

            def _is_derived_source(node: t.Optional[exp.Expression]) -> bool:
                while isinstance(node, exp.Subquery):
                    node = node.this
                return not isinstance(node, exp.Table)

            def _validate_star(star_expr: exp.Star, projection: exp.Expression) -> None:
                if (
                    star_expr.args.get("replace")
                    or star_expr.args.get("except_")
                    or star_expr.args.get("rename")
                ):
                    raise ParseError(
                        "Star modifiers (REPLACE, EXCEPT, RENAME) are not supported when querying "
                        f"a Kafka topic directly: '{projection.sql(dialect='kafka')}'."
                    )

            is_querying_derived_table = _is_derived_source(from_clause.this)

            if not is_querying_derived_table:
                for join in select_expr.args.get("joins", []):
                    if _is_derived_source(join.this):
                        is_querying_derived_table = True
                        break

            if is_querying_derived_table:
                return select_expr

            for projection in select_expr.expressions:
                col_expr = projection.this if isinstance(projection, exp.Alias) else projection
                if isinstance(col_expr, exp.Star):
                    _validate_star(col_expr, projection)
                    continue

                if isinstance(col_expr, exp.Column):
                    if isinstance(col_expr.this, exp.Star):
                        _validate_star(col_expr.this, projection)
                        continue
                    field_name = col_expr.name.lower()
                    if field_name not in ALLOWED_KAFKA_FIELDS:
                        raise ParseError(
                            f"Invalid field '{col_expr.name}'. When querying a topic directly, "
                            f"allowed fields are: {', '.join(sorted(ALLOWED_KAFKA_FIELDS))}"
                        )
                else:
                    raise ParseError(
                        f"Transformations or complex expressions are not supported when querying "
                        f"a Kafka topic directly: '{col_expr.sql(dialect='kafka')}'. "
                        f"Allowed fields are: {', '.join(sorted(ALLOWED_KAFKA_FIELDS))}"
                    )

            return select_expr

        def _parse_create(self) -> t.Union[exp.Create, exp.Command]:
            """
            Overrides the CREATE parser to validate properties for `CREATE TABLE` and `CREATE TOPIC`.
            """
            create_expr = super()._parse_create()

            if not isinstance(create_expr, exp.Create) or (create_expr.kind or "").upper() not in {"TABLE", "TOPIC"}:
                return create_expr

            properties = create_expr.args.get("properties")
            if properties:
                seen_properties: t.Set[str] = set()
                for prop in properties.expressions:
                    if type(prop) is not exp.Property or not isinstance(prop.this, (exp.Var, exp.Identifier)):
                        raise ParseError(
                            f"Unexpected expression in WITH/CREATE clause: {prop.sql(dialect='kafka')}"
                        )

                    prop_name = prop.this.name.upper()
                    if prop_name not in _ALLOWED_CREATE_PROPERTIES:
                        raise ParseError(
                            f"Invalid property '{prop.this.name}'. "
                            "Only PARTITIONS and REPLICAS are allowed."
                        )
                    if prop_name in seen_properties:
                        raise ParseError(f"Duplicate property '{prop_name}' in WITH clause.")
                    seen_properties.add(prop_name)

                    prop_value = prop.args.get("value")
                    py_value = prop_value.to_py() if isinstance(prop_value, exp.Literal) else None
                    if not (
                        isinstance(prop_value, exp.Literal)
                        and prop_value.is_number
                        and not isinstance(py_value, bool)
                        and isinstance(py_value, int)
                        and py_value > 0
                    ):
                        raise ParseError(
                            f"Property '{prop_name}' must be a positive integer."
                        )

            return create_expr

    class Generator(Generator):
        RESERVED_KEYWORDS = {
            "SELECT", "FROM", "WHERE", "TABLE", "TOPIC", "CREATE", "DROP",
            "INSERT", "INTO", "VALUES", "WITH", "TRUNCATE", "AS", "AND",
            "OR", "JOIN", "ON", "ORDER", "GROUP", "BY", "UNION", "LIMIT",
        }
        _ALL_RESERVED_KEYWORDS: t.FrozenSet[str] = frozenset()

        def identifier_sql(self, expression: exp.Identifier) -> str:
            """
            Custom identifier generation for the Kafka dialect.
            """
            name = expression.name
            
            # The name MUST be quoted if:
            # 1. The original SQL had it quoted.
            # 2. The generator is configured to quote everything (`identify=True`).
            # 3. It's a reserved keyword for our dialect.
            # 4. It is not a valid Kafka topic name or contains segments unsafe as unquoted SQL identifiers.
            
            should_quote = (
                expression.quoted
                or (self.identify is True or self.identify == "always")
                or (self.identify == "safe" and self.dialect.case_sensitive(name))
                or not _is_safe_unquoted_identifier(name, self._ALL_RESERVED_KEYWORDS)
            )

            if should_quote:
                escaped_name = name.replace(self._identifier_end, self._escaped_identifier_end)
                return f"{self._identifier_start}{escaped_name}{self._identifier_end}"

            return name


Kafka.Generator._ALL_RESERVED_KEYWORDS = frozenset(
    Kafka.Generator.RESERVED_KEYWORDS
    | {"DESCRIBE", "FORMAT", "FUNCTION", "UNNEST", "USER-DEFINED"}
    | {
        k.upper()
        for k, tt in Kafka.Tokenizer.KEYWORDS.items()
        if k and tt not in Kafka.Parser.ID_VAR_TOKENS
    }
)


def _extract_table_parts(table_expr: exp.Table) -> t.List[exp.Identifier]:
    """Collects all identifier parts (catalog, db, and nested Dot/Identifier in this) in order."""
    parts: t.List[exp.Identifier] = []

    def _collect(node: t.Optional[t.Union[exp.Expression, str]]) -> None:
        if node is None:
            return
        if isinstance(node, exp.Identifier):
            parts.append(node)
        elif isinstance(node, str):
            parts.append(exp.Identifier(this=node, quoted=False))
        elif isinstance(node, exp.Dot):
            _collect(node.this)
            _collect(node.expression)

    _collect(table_expr.args.get("catalog"))
    _collect(table_expr.args.get("db"))
    _collect(table_expr.this)
    return parts