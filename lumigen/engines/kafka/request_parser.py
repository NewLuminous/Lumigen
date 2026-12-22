from __future__ import annotations
import re
import typing as t
import json
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from sqlglot import exp
from sqlglot import parse as sqlglot_parse
from sqlglot.errors import ParseError, TokenError
from engines.kafka.dialect import Kafka, _extract_table_parts
from engines.kafka.kafka_utils import TopicValidator

_REGEX_META_CHARS = frozenset("*?+{}[]()|^$\\")

# ===================================================================
# Custom Exceptions
# ===================================================================

class RequestParseError(ValueError):
    """
    Raised when an input string is not a valid request.
    This could be due to malformed JSON or a failure to meet the defined Pydantic schema.
    """
    pass


class SQLParseError(ValueError):
    """
    Raised when a SQL-like statement intended for Kafka is malformed,
    unsupported, or cannot be correctly translated into a Kafka operation.
    """
    pass


# ===================================================================
# Pydantic Models for Kafka Operations (The "Instruction Language")
# ===================================================================

class KafkaCreateOperation(BaseModel):
    """Defines the parameters for a Kafka 'create' operation."""
    model_config = ConfigDict(extra="forbid")

    topic: str = Field(min_length=1)
    num_partitions: int = Field(default=1, gt=0)
    replication_factor: int = Field(default=1, gt=0)

    @field_validator("num_partitions", "replication_factor", mode="before")
    @classmethod
    def _default_none_to_one(cls, v: t.Any) -> t.Any:
        if v is None:
            return 1
        if isinstance(v, bool):
            raise ValueError("Value must be a positive integer, not a boolean.")
        return v

    @field_validator("topic")
    @classmethod
    def _validate_topic(cls, v: str) -> str:
        stripped = v.strip(" ")
        reason = TopicValidator.detect_invalid_topic(stripped)
        if reason is not None:
            raise ValueError(f"Invalid Kafka topic name '{stripped}': {reason}.")
        return stripped


class KafkaConsumeOperation(BaseModel):
    """Defines the parameters for a Kafka 'consume' operation."""
    model_config = ConfigDict(extra="forbid")

    topics: t.List[str] = Field(min_length=1)
    stored_offsets: t.Optional[t.Dict[str, t.Dict[str, int]]] = None
    limit: t.Optional[int] = Field(default=None, ge=0)

    @field_validator("topics")
    @classmethod
    def _validate_topics(cls, v: t.List[str]) -> t.List[str]:
        return _validate_non_empty_topics(v)

    @field_validator("limit", mode="before")
    @classmethod
    def _validate_limit(cls, v: t.Any) -> t.Any:
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError("limit must be a non-negative integer.")
        return v

    @field_validator("stored_offsets", mode="before")
    @classmethod
    def _validate_stored_offsets(cls, v: t.Any) -> t.Any:
        if v is None:
            return None
        if not isinstance(v, dict):
            raise ValueError("stored_offsets must be a dictionary.")
        for topic_name, part_map in v.items():
            if not isinstance(topic_name, str) or not topic_name.strip():
                raise ValueError("stored_offsets topic keys must be non-empty strings.")
            reason = TopicValidator.detect_invalid_topic(topic_name)
            if reason is not None:
                raise ValueError(
                    f"Invalid Kafka topic name '{topic_name}' in stored_offsets: {reason}."
                )
            if not isinstance(part_map, dict):
                raise ValueError(f"stored_offsets entry for topic '{topic_name}' must be a dictionary.")
            for part_key, offset_val in part_map.items():
                if not isinstance(part_key, str) or not (part_key.isascii() and part_key.isdigit()):
                    raise ValueError(
                        f"Invalid partition key '{part_key}' for topic '{topic_name}'. "
                        "Must be a non-negative integer string."
                    )
                if len(part_key) > 1 and part_key.startswith("0"):
                    raise ValueError(
                        f"Invalid partition key '{part_key}' for topic '{topic_name}'. "
                        "Must be a canonical non-negative integer string without leading zeros."
                    )
                if isinstance(offset_val, bool) or not isinstance(offset_val, int) or offset_val < -2:
                    raise ValueError(
                        f"Invalid offset '{offset_val}' for {topic_name}:{part_key}. "
                        "Must be an integer >= -2."
                    )
        return v


class KafkaProduceOperation(BaseModel):
    """Defines the parameters for a Kafka 'produce' operation."""
    model_config = ConfigDict(extra="forbid")

    topic: str = Field(min_length=1)
    messages: t.Optional[t.List[t.Dict[str, t.Any]]] = None

    @field_validator("topic")
    @classmethod
    def _validate_topic(cls, v: str) -> str:
        stripped = v.strip(" ")
        reason = TopicValidator.detect_invalid_topic(stripped)
        if reason is not None:
            raise ValueError(f"Invalid Kafka topic name '{stripped}': {reason}.")
        return stripped


class KafkaDeleteOperation(BaseModel):
    """Defines the parameters for a Kafka 'delete' operation."""
    model_config = ConfigDict(extra="forbid")

    topics: t.List[str] = Field(min_length=1)

    @field_validator("topics")
    @classmethod
    def _validate_topics(cls, v: t.List[str]) -> t.List[str]:
        return _validate_non_empty_topics(v)


class KafkaClearOperation(BaseModel):
    """Defines the parameters for a Kafka 'clear' operation."""
    model_config = ConfigDict(extra="forbid")

    topics: t.List[str] = Field(min_length=1)

    @field_validator("topics")
    @classmethod
    def _validate_topics(cls, v: t.List[str]) -> t.List[str]:
        return _validate_non_empty_topics(v)


class KafkaRequest(BaseModel):
    """
    Represents a single, validated Kafka request.
    This is the root model for the Kafka JSON instruction language.
    """
    model_config = ConfigDict(extra="forbid")

    create: t.Optional[KafkaCreateOperation] = None
    consume: t.Optional[KafkaConsumeOperation] = None
    produce: t.Optional[KafkaProduceOperation] = None
    delete: t.Optional[KafkaDeleteOperation] = None
    clear: t.Optional[KafkaClearOperation] = None

    @model_validator(mode="after")
    def check_mutual_exclusion(self) -> "KafkaRequest":
        field_names = list(self.__class__.model_fields.keys())
        provided_operations = [
            field_name for field_name in field_names if getattr(self, field_name) is not None
        ]

        if len(provided_operations) == 0:
            raise ValueError(
                f"Operation must contain exactly one of the following keys: {field_names}"
            )

        if len(provided_operations) > 1:
            raise ValueError(
                f"Operation cannot contain multiple keys at once. Provided: {provided_operations}"
            )

        return self


def _validate_non_empty_topics(topics: t.List[str]) -> t.List[str]:
    if not topics:
        raise ValueError("topics must not be empty.")
    cleaned: t.List[str] = []
    for topic in topics:
        stripped = topic.strip(" ") if isinstance(topic, str) else topic
        if not isinstance(stripped, str) or not stripped:
            raise ValueError("Topic names must be non-empty strings.")
        if any(ch in _REGEX_META_CHARS for ch in stripped):
            try:
                re.compile(stripped)
            except re.error as e:
                raise ValueError(f"Invalid topic regex pattern '{stripped}': {e}") from e
        else:
            reason = TopicValidator.detect_invalid_topic(stripped)
            if reason is not None:
                raise ValueError(f"Invalid Kafka topic name '{stripped}': {reason}.")
        cleaned.append(stripped)
    return cleaned


# ===================================================================
# Parsers
# ===================================================================

class KafkaRequestParser:
    """
    Parses and validates an input string into a structured KafkaRequest.
    It dispatches JSON objects (starting with '{') strictly as JSON instructions,
    and parses all other inputs as Kafka SQL-like statements.
    """
    @staticmethod
    def parse(request_str: str) -> KafkaRequest:
        if not isinstance(request_str, str):
            raise RequestParseError(
                f"Invalid request: Expected a string, got {type(request_str).__name__}."
            )

        stripped = request_str.lstrip()
        if stripped.startswith("{"):
            try:
                data = json.loads(request_str)
                return KafkaRequest.model_validate(data)
            except json.JSONDecodeError as e:
                raise RequestParseError(
                    f"Invalid request: Not a valid JSON string. Details: {e}"
                ) from e
            except ValidationError as e:
                raise RequestParseError(
                    f"Invalid request: Schema validation failed. Details: {e}"
                ) from e

        return KafkaSQLParser.parse(request_str)


class KafkaSQLParser:
    """
    Translates SQL-like statements into structured KafkaRequest objects.
    This provides a familiar, SQL-based interface for interacting with Kafka.
    """
    _ALLOWED_INSERT_COLUMNS = frozenset(("key", "value"))

    @staticmethod
    def parse(sql: str) -> KafkaRequest:
        """
        Parses a single SQL-like statement and translates it into a KafkaRequest.
        """
        try:
            all_exps = sqlglot_parse(sql, dialect=Kafka)
        except (ParseError, TokenError) as e:
            raise SQLParseError(str(e)) from e

        exps = [e for e in all_exps if e is not None and not isinstance(e, exp.Semicolon)]
        if not exps:
            raise SQLParseError("Invalid request: The SQL statement is empty.")

        if len(exps) > 1:
            raise RequestParseError("Invalid request: Only a single SQL statement is supported.")

        parsed_exp = exps[0]
        try:
            if isinstance(parsed_exp, exp.Create):
                return KafkaSQLParser._build_create_request(parsed_exp)
            elif isinstance(parsed_exp, exp.Select):
                return KafkaSQLParser._build_consume_request(parsed_exp)
            elif isinstance(parsed_exp, exp.Insert):
                return KafkaSQLParser._build_produce_request(parsed_exp)
            elif isinstance(parsed_exp, exp.Drop):
                return KafkaSQLParser._build_delete_request(parsed_exp)
            elif isinstance(parsed_exp, exp.TruncateTable):
                return KafkaSQLParser._build_clear_request(parsed_exp)
        except (SQLParseError, RequestParseError):
            raise
        except Exception as e:
            raise SQLParseError(str(e)) from e

        raise SQLParseError(f"Unsupported SQL statement of type: '{type(parsed_exp).__name__.upper()}'")

    @staticmethod
    def _extract_topics_from_table(table_exp: exp.Table) -> t.List[str]:
        parts = _extract_table_parts(table_exp)
        if not parts:
            raise SQLParseError("Invalid request: Empty topic.")

        if len(parts) == 1 and parts[0].quoted and "," in parts[0].this:
            topics = [tp.strip(" ") for tp in parts[0].this.split(",")]
            if not topics or any(not tp for tp in topics):
                raise SQLParseError("Invalid request: Empty topic.")
            return topics

        if any(not part.name for part in parts):
            raise SQLParseError("Invalid request: Empty topic segment in dotted topic name.")
        full_name = ".".join(part.name for part in parts).strip(" ")
        if not full_name:
            raise SQLParseError("Invalid request: Empty topic.")
        return [full_name]

    @staticmethod
    def _extract_main_table_node(query_exp: exp.Expression) -> exp.Table:
        def _resolve(node: t.Optional[exp.Expression], visited: t.Set[int]) -> t.Optional[exp.Table]:
            if node is None:
                return None
            node_id = id(node)
            if node_id in visited:
                return None
            visited.add(node_id)

            if isinstance(node, exp.Table):
                return node
            if isinstance(node, exp.Create):
                target = node.this.find(exp.Table) if isinstance(node.this, exp.Expression) else None
                return _resolve(target, visited)
            if isinstance(node, exp.Drop):
                if node.this is not None:
                    return _resolve(node.this, visited)
                tables = node.args.get("tables")
                if isinstance(tables, list) and len(tables) == 1:
                    return _resolve(tables[0], visited)
                return None
            if isinstance(node, (exp.Insert, exp.Subquery, exp.Schema)):
                return _resolve(node.this, visited)
            if isinstance(node, exp.Select):
                from_exp = node.args.get("from_") or node.args.get("from")
                if isinstance(from_exp, exp.From):
                    return _resolve(from_exp.this, visited)
            if isinstance(node, exp.Union):
                return _resolve(node.this, visited)
            return None

        table_node = _resolve(query_exp, set())
        if not isinstance(table_node, exp.Table):
            raise SQLParseError("Invalid request: Could not extract a valid Kafka topic name.")
        return table_node

    @staticmethod
    def _build_create_request(create_exp: exp.Create) -> KafkaRequest:
        data: t.Dict[str, t.Any] = {"create": {}}

        kind = (create_exp.kind or "").upper()
        if kind not in {"TABLE", "TOPIC"}:
            raise SQLParseError(f"Invalid CREATE statement. Must be 'CREATE TABLE' or 'CREATE TOPIC'. Found 'CREATE {create_exp.kind}'.")

        if create_exp.args.get("replace"):
            raise SQLParseError("CREATE OR REPLACE is not supported for Kafka.")

        if create_exp.args.get("exists"):
            raise SQLParseError("CREATE TABLE/TOPIC IF NOT EXISTS is not supported for Kafka.")

        if create_exp.args.get("clone"):
            raise SQLParseError("CLONE clause is not supported in CREATE TABLE/TOPIC for Kafka.")

        for arg_name, label in (
            ("unique", "UNIQUE"),
            ("refresh", "REFRESH"),
            ("concurrently", "CONCURRENTLY"),
            ("clustered", "CLUSTERED"),
        ):
            if create_exp.args.get(arg_name):
                raise SQLParseError(f"{label} clause is not supported in CREATE TABLE/TOPIC for Kafka.")

        if create_exp.expression is not None:
            raise SQLParseError("CREATE TABLE/TOPIC ... AS SELECT is not supported for Kafka.")

        if isinstance(create_exp.this, exp.Schema) and create_exp.this.expressions:
            raise SQLParseError("Column definitions are not supported in CREATE TABLE/TOPIC for Kafka.")

        table_exp = KafkaSQLParser._extract_main_table_node(create_exp)
        topics = KafkaSQLParser._extract_topics_from_table(table_exp)
        if len(topics) != 1:
            raise SQLParseError("Invalid request: Only support creating one topic at a time.")
        data["create"]["topic"] = topics[0]

        properties_exp: exp.Properties = create_exp.args.get("properties")
        if properties_exp:
            for property_exp in properties_exp.find_all(exp.Property):
                property_name = property_exp.this.name.upper() if property_exp.this else ""
                property_value = property_exp.args.get("value")
                if property_value is not None:
                    prop_int = (
                        property_value.to_py()
                        if isinstance(property_value, exp.Literal)
                        else int(str(property_value))
                    )
                    if property_name == "PARTITIONS":
                        data["create"]["num_partitions"] = prop_int
                    elif property_name == "REPLICAS":
                        data["create"]["replication_factor"] = prop_int
        return KafkaRequest.model_validate(data)

    @staticmethod
    def _build_consume_request(select_exp: exp.Select) -> KafkaRequest:
        if select_exp.args.get("joins"):
            raise SQLParseError(
                "JOIN and unquoted comma-separated topics are not supported in Kafka SQL. "
                "Use double quotes for multiple topics (e.g., '\"topic1, topic2\"')."
            )
        unsupported_clauses = (
            ("distinct", "DISTINCT"),
            ("into", "INTO"),
            ("connect", "CONNECT BY"),
            ("pivots", "PIVOT / UNPIVOT"),
            ("where", "WHERE"),
            ("order", "ORDER BY"),
            ("group", "GROUP BY"),
            ("having", "HAVING"),
            ("qualify", "QUALIFY"),
            ("windows", "WINDOW"),
            ("laterals", "LATERAL"),
            ("cluster", "CLUSTER BY"),
            ("distribute", "DISTRIBUTE BY"),
            ("sort", "SORT BY"),
            ("locks", "LOCK / FOR UPDATE"),
            ("sample", "TABLESAMPLE"),
            ("offset", "OFFSET"),
        )
        for arg_name, label in unsupported_clauses:
            if select_exp.args.get(arg_name):
                raise SQLParseError(f"{label} clause is not supported in Kafka SQL.")

        limit_val: t.Optional[int] = None
        limit_exp = select_exp.args.get("limit")
        if limit_exp is not None:
            if not isinstance(limit_exp, exp.Limit):
                raise SQLParseError(
                    f"Unsupported LIMIT clause in Kafka SQL: {limit_exp.sql(dialect=Kafka)}"
                )
            if limit_exp.args.get("offset") or limit_exp.args.get("expressions"):
                raise SQLParseError(
                    f"Unsupported LIMIT clause in Kafka SQL: {limit_exp.sql(dialect=Kafka)}"
                )
            limit_options = limit_exp.args.get("limit_options")
            if limit_options is not None and (
                limit_options.args.get("percent") or limit_options.args.get("with_ties")
            ):
                raise SQLParseError(
                    f"Unsupported LIMIT clause in Kafka SQL: {limit_exp.sql(dialect=Kafka)}"
                )
            limit_expr = limit_exp.expression
            py_limit = limit_expr.to_py() if isinstance(limit_expr, exp.Literal) else None
            if not (
                isinstance(limit_expr, exp.Literal)
                and limit_expr.is_number
                and not isinstance(py_limit, bool)
                and isinstance(py_limit, int)
                and py_limit >= 0
            ):
                raise SQLParseError("LIMIT must be a non-negative integer.")
            limit_val = py_limit

        from_exp = select_exp.args.get("from_") or select_exp.args.get("from")
        if not isinstance(from_exp, exp.From):
            raise SQLParseError("Invalid request: SELECT statement must specify a FROM topic.")
        if not isinstance(from_exp.this, exp.Table):
            raise SQLParseError("Subqueries and derived tables in FROM clause are not supported in Kafka SQL.")
        table_exp = from_exp.this
        if table_exp.args.get("sample"):
            raise SQLParseError("TABLESAMPLE clause is not supported in Kafka SQL.")
        if table_exp.args.get("pivots"):
            raise SQLParseError("PIVOT / UNPIVOT clause is not supported in Kafka SQL.")
        if table_exp.args.get("partition"):
            raise SQLParseError("PARTITION clause is not supported in Kafka SQL.")
        topics = KafkaSQLParser._extract_topics_from_table(table_exp)
        consume_data: t.Dict[str, t.Any] = {"topics": topics}
        if limit_val is not None:
            consume_data["limit"] = limit_val
        return KafkaRequest.model_validate({"consume": consume_data})

    @staticmethod
    def _extract_insert_value(val_exp: exp.Expression) -> t.Optional[str]:
        if isinstance(val_exp, exp.Null):
            return None
        if isinstance(val_exp, exp.Literal):
            return str(val_exp.this)
        if isinstance(val_exp, exp.Neg) and isinstance(val_exp.this, exp.Literal) and val_exp.this.is_number:
            return f"-{val_exp.this.this}"
        if isinstance(val_exp, exp.Boolean):
            return "true" if val_exp.this else "false"
        raise SQLParseError(
            f"Unsupported value expression in INSERT VALUES: {val_exp.sql(dialect=Kafka)}"
        )

    @staticmethod
    def _build_produce_request(insert_exp: exp.Insert) -> KafkaRequest:
        if insert_exp.args.get("overwrite"):
            raise SQLParseError("INSERT OVERWRITE is not supported in Kafka SQL. Use TRUNCATE followed by INSERT.")
        if insert_exp.args.get("returning"):
            raise SQLParseError("RETURNING clause is not supported in Kafka SQL.")
        if insert_exp.args.get("alternative"):
            raise SQLParseError(
                f"INSERT OR {insert_exp.args.get('alternative')} is not supported in Kafka SQL."
            )
        if insert_exp.args.get("conflict"):
            raise SQLParseError("ON CONFLICT clause is not supported in Kafka SQL.")
        if insert_exp.args.get("ignore"):
            raise SQLParseError("INSERT IGNORE is not supported in Kafka SQL.")
        if insert_exp.args.get("by_name"):
            raise SQLParseError("INSERT ... BY NAME is not supported in Kafka SQL.")
        table_exp = insert_exp.this.find(exp.Table) if isinstance(insert_exp.this, exp.Expression) else None
        if not isinstance(table_exp, exp.Table):
            raise SQLParseError("INSERT statement is missing a valid topic name (e.g., 'INSERT INTO my_topic ...').")
        if insert_exp.args.get("partition") or table_exp.args.get("partition"):
            raise SQLParseError("PARTITION clause is not supported in INSERT for Kafka SQL.")

        topics = KafkaSQLParser._extract_topics_from_table(table_exp)
        if len(topics) != 1:
            raise SQLParseError("Invalid request: Only support producing to one topic at a time.")

        columns_exp = insert_exp.this.args.get("expressions", []) if isinstance(insert_exp.this, exp.Schema) else []
        if columns_exp:
            columns = [c.name.lower() for c in columns_exp]
            invalid_cols = [c for c in columns if c not in KafkaSQLParser._ALLOWED_INSERT_COLUMNS]
            if invalid_cols:
                raise SQLParseError(
                    f"Invalid INSERT column(s): {', '.join(invalid_cols)}. Only 'key' and 'value' are allowed."
                )
            if len(set(columns)) != len(columns):
                raise SQLParseError(f"Duplicate column names in INSERT statement: {columns}")
        else:
            columns = ["key", "value"]

        values_exp = insert_exp.expression
        if not isinstance(values_exp, exp.Values):
            raise SQLParseError("Only 'INSERT INTO <topic> [(key, value)] VALUES (...)' is supported.")

        messages: t.List[t.Dict[str, t.Any]] = []
        for tuple_exp in values_exp.expressions:
            if not isinstance(tuple_exp, exp.Tuple):
                raise SQLParseError(f"Expected VALUES row tuple, got: {tuple_exp.sql(dialect=Kafka)}")
            row_values = [KafkaSQLParser._extract_insert_value(val_exp) for val_exp in tuple_exp.expressions]
            if len(row_values) != len(columns):
                raise SQLParseError(
                    f"INSERT column count ({len(columns)}) does not match value count ({len(row_values)})."
                )
            messages.append(dict(zip(columns, row_values)))

        return KafkaRequest.model_validate({"produce": {"topic": topics[0], "messages": messages}})

    @staticmethod
    def _build_delete_request(drop_exp: exp.Drop) -> KafkaRequest:
        kind = (drop_exp.kind or "").upper()
        if kind not in {"TABLE", "TOPIC"}:
            raise SQLParseError(f"Invalid DROP statement. Must be 'DROP TABLE' or 'DROP TOPIC'. Found 'DROP {drop_exp.kind}'.")
        for arg_name, label in (
            ("temporary", "DROP TEMPORARY"),
            ("materialized", "DROP MATERIALIZED"),
            ("cascade", "CASCADE"),
            ("restrict", "RESTRICT"),
            ("purge", "PURGE"),
            ("cluster", "ON CLUSTER"),
            ("concurrently", "CONCURRENTLY"),
        ):
            if drop_exp.args.get(arg_name):
                raise SQLParseError(f"{label} clause is not supported in DROP for Kafka.")

        raw_tables = drop_exp.args.get("tables")
        table_exps: t.List[exp.Table] = []
        if isinstance(raw_tables, list) and raw_tables:
            for item in raw_tables:
                if not isinstance(item, exp.Table):
                    raise SQLParseError("Invalid request: Could not extract a valid Kafka topic name.")
                table_exps.append(item)
        else:
            table_exps = [KafkaSQLParser._extract_main_table_node(drop_exp)]

        topics: t.List[str] = []
        for table_exp in table_exps:
            topics.extend(KafkaSQLParser._extract_topics_from_table(table_exp))
        return KafkaRequest.model_validate({"delete": {"topics": topics}})

    @staticmethod
    def _build_clear_request(truncate_exp: exp.TruncateTable) -> KafkaRequest:
        if truncate_exp.args.get("is_database"):
            raise SQLParseError("TRUNCATE DATABASE is not supported for Kafka.")
        for arg_name, label in (
            ("partition", "PARTITION"),
            ("identity", "RESTART / CONTINUE IDENTITY"),
            ("option", "CASCADE / RESTRICT"),
            ("cluster", "ON CLUSTER"),
            ("only", "ONLY"),
        ):
            if truncate_exp.args.get(arg_name):
                raise SQLParseError(f"{label} clause is not supported in TRUNCATE for Kafka.")
        topics: t.List[str] = []
        table_exps = [e for e in truncate_exp.expressions if isinstance(e, exp.Table)]
        if not table_exps:
            fallback = truncate_exp.find(exp.Table)
            if isinstance(fallback, exp.Table):
                table_exps = [fallback]
        if not table_exps:
            raise SQLParseError("TRUNCATE statement is missing a valid topic name.")

        for table_exp in table_exps:
            topics.extend(KafkaSQLParser._extract_topics_from_table(table_exp))

        return KafkaRequest.model_validate({"clear": {"topics": topics}})
