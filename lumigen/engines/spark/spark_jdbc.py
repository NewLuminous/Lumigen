from __future__ import annotations
import typing as t
from sqlglot import exp, parse_one

if t.TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession
    from core.config.connection import ConnectionConfig

from engines.spark.errors import NotSupportedError, ProgrammingError
from engines.spark.cursors import SparkStreamToBatchCursor
from engines.spark.spark_session import SparkSessionConnection


class SparkJDBCCursor(SparkStreamToBatchCursor):
    """
    This class translates the abstract `execute` command into specific calls to
    Spark's native DataFrame reader and writer for the JDBC format.
    """
    SUPPORTED_SOURCES: set = {
        "mssql", "mysql", "oracle", "postgres"
    }

    def __init__(self, spark: SparkSession, dialect: str, connection_config: "ConnectionConfig"):
        super().__init__(spark)
        self.dialect = dialect
        self.jdbc_options = self._jdbc_options_factory(connection_config)

    @classmethod
    def _jdbc_options_factory(cls, connection_config: "ConnectionConfig"):
        c = connection_config
        extra_options: t.Dict[str, t.Any] = {}
        if c.type_ == "oracle":
            if c.service_name:
                connect_string = f"jdbc:oracle:thin:@{c.host}:{c.port}/{c.service_name}"
            elif c.sid:
                connect_string = f"jdbc:oracle:thin:@{c.host}:{c.port}:{c.sid}"
            else:
                raise ValueError("Oracle JDBC connection requires either 'service_name' or 'sid'.")
            jdbc_driver = "oracle.jdbc.driver.OracleDriver"
        elif c.type_ == "postgres":
            host_port = f"{c.host}:{c.port}" if c.port is not None else c.host
            connect_string = f"jdbc:postgresql://{host_port}/{c.database}" if c.database else f"jdbc:postgresql://{host_port}"
            jdbc_driver = "org.postgresql.Driver"
            if getattr(c, "sslmode", None):
                extra_options["sslmode"] = c.sslmode
        elif c.type_ == "mysql":
            host_port = f"{c.host}:{c.port}" if c.port is not None else c.host
            connect_string = f"jdbc:mysql://{host_port}/{c.database}" if c.database else f"jdbc:mysql://{host_port}"
            jdbc_driver = "com.mysql.cj.jdbc.Driver"
            if getattr(c, "ssl_disabled", None):
                extra_options["sslMode"] = "DISABLED"
        elif c.type_ == "mssql":
            host_port = f"{c.host}:{c.port}" if c.port is not None else c.host
            encrypt = True if getattr(c, "encrypt", None) is None else bool(c.encrypt)
            trust_cert = True if getattr(c, "trust_server_certificate", None) is None else bool(c.trust_server_certificate)
            parts = [f"jdbc:sqlserver://{host_port}"]
            if c.database:
                parts.append(f"databaseName={c.database}")
            parts.append(f"encrypt={'true' if encrypt else 'false'}")
            parts.append(f"trustServerCertificate={'true' if trust_cert else 'false'}")
            connect_string = ";".join(parts)
            jdbc_driver = "com.microsoft.sqlserver.jdbc.SQLServerDriver"
        else:
            raise NotSupportedError(f"JDBC for {c.type_} is not supported")
            
        jdbc_options = {
            "driver": jdbc_driver,
            "url": connect_string,
            "fetchsize": "10000",
            **extra_options,
        }
        if c.user is not None:
            jdbc_options["user"] = c.user
        if c.password is not None:
            jdbc_options["password"] = c.password
        return jdbc_options

    def execute(self, query: str, df: t.Optional[DataFrame] = None, batch_id: int = 0, parameters: t.Optional[t.Any] = None, **kwargs) -> None:
        """
        Overrides the base `execute` method to provide JDBC-specific read/write logic.
        This method is the main entry point for this cursor's functionality.

        Args:
            query: A SQL query string.
            df: The DataFrame to write. This is None for read operations.
            batch_id: The ID of the micro-batch, provided by `foreachBatch`.
            parameters: Optional query parameters (not supported).
        """
        if parameters:
            raise NotSupportedError("Parameterized queries are not supported")

        self._last_df = None
        self._last_output = None
        self._last_output_cursor = 0

        if df is not None:
            parsed_exp = parse_one(query, dialect=self.dialect)
            if not isinstance(parsed_exp, exp.Insert):
                raise ProgrammingError(
                    f"Expected an INSERT statement when writing a DataFrame via JDBC, got: {type(parsed_exp).__name__}"
                )
            self._extract_target_table(parsed_exp)
            # If a streaming DataFrame is passed, delegate to the base class's `foreachBatch` setup.
            # This will then call this same `execute` method again for each micro-batch.
            if df.isStreaming:
                return super().execute(query, df, batch_id=batch_id, **kwargs)

            # In a streaming `foreachBatch` write, only the first batch (batch_id=0) should perform an overwrite.
            # All subsequent batches must be appended.
            if batch_id > 0:
                parsed_exp.set("overwrite", False)
            self._write(parsed_exp, df, **kwargs)
        else:
            cleaned_query = _clean_read_query(query)
            self._last_df = self._spark.read.format("jdbc") \
                .options(**self.jdbc_options) \
                .option("query", cleaned_query) \
                .load()

    def _extract_target_table(self, insert_exp: exp.Insert) -> str:
        target = insert_exp.this
        if isinstance(target, exp.Schema):
            target = target.this
        if not isinstance(target, exp.Table) or not target.name:
            raise ProgrammingError("INSERT statement is missing a target table.")
        table_without_alias = target.copy()
        table_without_alias.set("alias", None)
        return table_without_alias.sql(dialect=self.dialect)

    def _write(self, insert_exp: exp.Insert, df: DataFrame, **kwargs):
        target_table = self._extract_target_table(insert_exp)
        if insert_exp.args.get("overwrite"):
            truncate = kwargs.get("truncate")
            # TODO: When creating table if not exists, create CLOB columns when data length > 255
            df.write.format("jdbc") \
                .options(**self.jdbc_options) \
                .option("dbtable", target_table) \
                .option("truncate", True if truncate is None else truncate) \
                .mode("overwrite").save()
        else:
            df.write.format("jdbc") \
                .options(**self.jdbc_options) \
                .option("dbtable", target_table) \
                .mode("append").save()


class SparkJDBCConnection(SparkSessionConnection):
    def __init__(self, spark: SparkSession, dialect: str, connection_config: "ConnectionConfig", catalog: t.Optional[str] = None):
        super().__init__(spark, catalog)
        self.dialect = dialect
        self.connection_config = connection_config

    def cursor(self) -> SparkJDBCCursor:
        super().cursor()
        return SparkJDBCCursor(self.spark, self.dialect, self.connection_config)


def connection(spark: SparkSession, dialect: str, connection_config: "ConnectionConfig", catalog: t.Optional[str] = None) -> SparkJDBCConnection:
    return SparkJDBCConnection(spark, dialect, connection_config, catalog)


def _scan_sql_tokens(query: str) -> t.Tuple[t.List[t.Tuple[int, str]], bool]:
    """Scans SQL text respecting quotes and comments.

    Returns (non_ws_code_chars, ends_in_line_comment).
    """
    code_chars: t.List[t.Tuple[int, str]] = []
    n = len(query)
    i = 0
    in_quote: t.Optional[str] = None
    in_line_comment = False
    in_block_comment = False

    while i < n:
        ch = query[i]
        nxt = query[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue

        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
            else:
                i += 1
            continue

        if in_quote is not None:
            if not ch.isspace():
                code_chars.append((i, ch))
            if ch == in_quote:
                if nxt == in_quote:
                    if not nxt.isspace():
                        code_chars.append((i + 1, nxt))
                    i += 2
                    continue
                in_quote = None
            i += 1
            continue

        if ch == "-" and nxt == "-":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch in ("'", '"', "`"):
            in_quote = ch
            code_chars.append((i, ch))
            i += 1
            continue

        if not ch.isspace():
            code_chars.append((i, ch))
        i += 1

    return code_chars, in_line_comment


def _clean_read_query(query: str) -> str:
    """Strips trailing semicolons outside quotes/comments and preserves a newline
    after trailing `--` line comments so Spark's subquery wrapper stays valid.
    """
    code_chars, _ = _scan_sql_tokens(query)
    drop_indices: t.Set[int] = set()
    while code_chars and code_chars[-1][1] == ";":
        idx, _ = code_chars.pop()
        drop_indices.add(idx)

    if drop_indices:
        query = "".join(ch for i, ch in enumerate(query) if i not in drop_indices)

    cleaned = query.strip()
    _, ends_in_line_comment = _scan_sql_tokens(cleaned)
    if ends_in_line_comment:
        cleaned += "\n"
    return cleaned