from sqlglot import exp, TokenType
from sqlglot.dialects.databricks import Databricks
from sqlglot.dialects.duckdb import DuckDB


class Iceberg(Databricks):
    class Tokenizer(Databricks.Tokenizer):
        KEYWORDS = {
            **Databricks.Tokenizer.KEYWORDS,
            "TIMESTAMP WITHOUT TIME ZONE": TokenType.TIMESTAMPNTZ,
            "TIMESTAMP WITH TIME ZONE": TokenType.TIMESTAMPTZ,
            "FIXED": TokenType.BINARY,
        }

    class Parser(Databricks.Parser):
        def _parse_types(
            self,
            check_func: bool = False,
            schema: bool = False,
            allow_identifiers: bool = True,
            with_collation: bool = False,
        ) -> exp.Expression | None:
            start_idx = self._index
            parsed = super()._parse_types(
                check_func=check_func,
                schema=schema,
                allow_identifiers=allow_identifiers,
                with_collation=with_collation,
            )
            if (
                isinstance(parsed, exp.DataType)
                and parsed.this == exp.DataType.Type.TIMESTAMPTZ
                and self._index - start_idx >= 3
                and [tk.text.upper() for tk in self._tokens[self._index - 3 : self._index]]
                == ["WITHOUT", "TIME", "ZONE"]
            ):
                parsed.set("this", exp.DataType.Type.TIMESTAMPNTZ)
            return parsed

        def _parse_table_parts(
            self,
            schema: bool = False,
            is_db_reference: bool = False,
            wildcard: bool = False,
            fast: bool = False,
        ) -> exp.Table | exp.Dot | None:
            if not is_db_reference or fast:
                return super()._parse_table_parts(
                    schema=schema,
                    is_db_reference=is_db_reference,
                    wildcard=wildcard,
                    fast=fast,
                )

            catalog: exp.Expression | str | None = None
            db: exp.Expression | str | None = None
            table: exp.Expression | str | None = self._parse_table_part(schema=schema)

            while self._match(TokenType.DOT):
                if catalog:
                    table = self.expression(
                        exp.Dot(this=table, expression=self._parse_table_part(schema=schema))
                    )
                else:
                    catalog = db
                    db = table
                    table = self._parse_table_part(schema=schema) or ""

            # Only shift when <= 2 dot segments were supplied; preserve 3+ level hierarchical Iceberg namespaces.
            if catalog is None:
                catalog = db
                db = table
                table = None

            if not db:
                self.raise_error(f"Expected database name but got {self._curr}")

            table_node = self.expression(exp.Table(this=table, db=db, catalog=catalog))

            comments = []
            for part in table_node.parts:
                if part_comments := part.pop_comments():
                    comments.extend(part_comments)
            if comments:
                table_node.add_comments(comments)

            changes = self._parse_changes()
            if changes:
                table_node.set("changes", changes)

            at_before = self._parse_historical_data()
            if at_before:
                table_node.set("when", at_before)

            pivots = self._parse_pivots()
            if pivots:
                table_node.set("pivots", pivots)

            return table_node

    # Reference: https://github.com/apache/iceberg-python/blob/main/pyiceberg/types.py
    ICEBERG_TYPE_MAPPING = {
        exp.DataType.Type.BIGINT: "long",
        exp.DataType.Type.INT: "int",
        exp.DataType.Type.SMALLINT: "int",
        exp.DataType.Type.TINYINT: "int",
        exp.DataType.Type.UTINYINT: "int",
        exp.DataType.Type.USMALLINT: "int",
        exp.DataType.Type.UINT: "long",
        exp.DataType.Type.UBIGINT: "long",
        exp.DataType.Type.VARCHAR: "string",
        exp.DataType.Type.NVARCHAR: "string",
        exp.DataType.Type.TEXT: "string",
        exp.DataType.Type.CHAR: "string",
        exp.DataType.Type.NCHAR: "string",
        exp.DataType.Type.LONGTEXT: "string",
        exp.DataType.Type.MEDIUMTEXT: "string",
        exp.DataType.Type.TINYTEXT: "string",
        exp.DataType.Type.FLOAT: "float",
        exp.DataType.Type.DOUBLE: "double",
        exp.DataType.Type.BOOLEAN: "boolean",
        exp.DataType.Type.DATE: "date",
        exp.DataType.Type.TIME: "time",
        # Keeps programmatic / non-Databricks AST TIMESTAMP nodes mapped; Databricks parses TIMESTAMP as TIMESTAMPTZ.
        exp.DataType.Type.TIMESTAMP: "timestamp",
        exp.DataType.Type.TIMESTAMPNTZ: "timestamp",
        exp.DataType.Type.DATETIME: "timestamp",
        exp.DataType.Type.TIMESTAMPTZ: "timestamptz",
        exp.DataType.Type.TIMESTAMPLTZ: "timestamptz",
        exp.DataType.Type.BINARY: "binary",
        exp.DataType.Type.VARBINARY: "binary",
        exp.DataType.Type.UUID: "uuid",
        exp.DataType.Type.DECIMAL: "decimal",
    }

    @classmethod
    def to_pyiceberg_type_str(cls, expression: exp.DataType) -> str:
        """Converts a sqlglot DataType node into a PyIceberg primitive type string."""
        dtype = expression.this
        base_type = cls.ICEBERG_TYPE_MAPPING.get(
            dtype,
            dtype.value.lower() if hasattr(dtype, "value") else str(dtype).lower(),
        )

        # PyIceberg uses square brackets for fixed-length binary: fixed[L]
        if dtype == exp.DataType.Type.BINARY and expression.expressions:
            length = expression.expressions[0].sql(dialect=cls)
            return f"fixed[{length}]"

        # PyIceberg requires explicit (precision, scale) for decimal types
        if base_type == "decimal":
            params = [e.sql(dialect=cls) for e in expression.expressions]
            if not params:
                return "decimal(10, 0)"
            if len(params) == 1:
                return f"decimal({params[0]}, 0)"
            return f"decimal({params[0]}, {params[1]})"

        if base_type in ("struct", "array", "map"):
            raise ValueError(f"Complex type '{base_type}' cannot be represented as a PyIceberg primitive type string.")

        return base_type

    class Generator(Databricks.Generator):
        TYPE_MAPPING = {
            **Databricks.Generator.TYPE_MAPPING,
            exp.DataType.Type.TIME: "TIME",
            exp.DataType.Type.UUID: "UUID",
            exp.DataType.Type.TIMESTAMP: "TIMESTAMP_NTZ",
            exp.DataType.Type.DATETIME: "TIMESTAMP_NTZ",
            exp.DataType.Type.VARBINARY: "VARBINARY",
        }


class IcebergDuckDB(DuckDB):
    """DuckDB rendering dialect that strips length parameters on BINARY(n)/VARBINARY(n) -> BLOB."""

    class Generator(DuckDB.Generator):
        def datatype_sql(self, expression: exp.DataType) -> str:
            if expression.this in (exp.DataType.Type.BINARY, exp.DataType.Type.VARBINARY) and expression.expressions:
                return "BLOB"
            return super().datatype_sql(expression)