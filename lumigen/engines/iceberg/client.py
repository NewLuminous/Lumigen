from __future__ import annotations
import typing as t
import logging
import os
from threading import Lock
from sqlglot import exp, tokenize, TokenType
from pyiceberg.catalog import CatalogType, WAREHOUSE_LOCATION, URI
from pyiceberg.io import load_file_io, AWS_REGION, S3_REGION
from pyiceberg.exceptions import NoSuchNamespaceError

if t.TYPE_CHECKING:
    from pandas import DataFrame
    from pyiceberg.catalog import Catalog
    from duckdb import DuckDBPyConnection

from engines.iceberg.dialect import Iceberg
from engines.iceberg.catalog import load_catalog
from engines.iceberg.parser import IcebergSQLParser
from engines.iceberg.transaction import (
    DMLOperation,
    StagedOperation,
    WAPTransactionManager,
    validate_flush_threshold_bytes,
)
from engines.iceberg.arrow import DEFAULT_SPILL_THRESHOLD_BYTES
from engines.iceberg.identifiers import iter_case_fallback_ids, strip_catalog_prefix
from engines.iceberg.query import (
    DuckDBQueryEngine,
    validate_duckdb_threads,
)
from engines.iceberg.dml import DMLExecutor, normalize_partition_overwrite_mode
from engines.iceberg.ddl import CreateTableResult, DDLExecutor
from utils.decorators import TimeoutProxy
from utils.ssl import TrustStoreManager

logger = logging.getLogger(__name__)
_pyiceberg_logger = logging.getLogger("pyiceberg")
if _pyiceberg_logger.level == logging.NOTSET:
    _pyiceberg_logger.setLevel(logging.WARNING)


class IcebergCursor:
    BATCH_SIZE = 8192
    MAX_COMPOSITE_ROWS = 500
    MAX_SINGLE_KEY_ROWS = 20_000

    def __init__(
        self,
        catalog: Catalog,
        flush_threshold_bytes: int,
        lowercase_identifiers: bool = False,
        default_namespace: t.Optional[str] = None,
        partition_overwrite_mode: t.Literal["static", "dynamic"] = "static",
        duckdb_threads: t.Optional[int] = None,
    ):
        self._catalog = catalog
        self.dialect = Iceberg
        self._lowercase_identifiers = lowercase_identifiers
        flush_threshold_bytes = validate_flush_threshold_bytes(flush_threshold_bytes)
        validated_threads = validate_duckdb_threads(duckdb_threads)
        spill_threshold_bytes = (
            flush_threshold_bytes if flush_threshold_bytes > 0 else DEFAULT_SPILL_THRESHOLD_BYTES
        )

        self._query = DuckDBQueryEngine(
            catalog=catalog,
            dialect=self.dialect,
            batch_size=self.BATCH_SIZE,
            lowercase_identifiers=lowercase_identifiers,
            default_namespace=default_namespace,
            duckdb_threads=validated_threads,
            spill_threshold_bytes=spill_threshold_bytes,
        )
        self._txn = WAPTransactionManager(
            load_table=self._query.load_table,
            flush_threshold_bytes=flush_threshold_bytes,
            on_cleanup=self._query.clear_caches,
        )
        self._query.bind_transaction(self._txn)
        self._dml = DMLExecutor(
            query_engine=self._query,
            txn=self._txn,
            dialect=self.dialect,
            lowercase_identifiers=lowercase_identifiers,
            batch_size=self.BATCH_SIZE,
            max_composite_rows=self.MAX_COMPOSITE_ROWS,
            max_single_key_rows=self.MAX_SINGLE_KEY_ROWS,
            partition_overwrite_mode=partition_overwrite_mode,
        )
        self._ddl = DDLExecutor(
            catalog=catalog,
            query_engine=self._query,
            txn=self._txn,
            dialect=self.dialect,
            lowercase_identifiers=lowercase_identifiers,
            batch_size=self.BATCH_SIZE,
        )

        self._last_df: t.Optional[DuckDBPyConnection] = None
        self._rowcount: int = -1

    @property
    def txn_id(self) -> t.Optional[str]:
        return self._txn.txn_id

    @property
    def flush_threshold_bytes(self) -> int:
        return self._txn.flush_threshold_bytes

    @property
    def partition_overwrite_mode(self) -> str:
        return self._dml.partition_overwrite_mode

    def begin(self) -> None:
        self._txn.begin()

    def commit(self) -> None:
        self._txn.commit()

    def rollback(self) -> None:
        self._txn.rollback()

    def _clear_cursor_state(self) -> None:
        """Clears the result set and temporary tables from the previous query."""
        self._last_df = None
        self._rowcount = -1
        self._query.clear_registered_tables()

    def close(self) -> None:
        try:
            if self._txn.is_active:
                logger.warning("Cursor closed with an active transaction. Attempting to roll back.")
                self.rollback()
        finally:
            self._last_df = None
            self._rowcount = -1
            self._query.close()

    def __enter__(self) -> IcebergCursor:
        return self

    def __exit__(self, exc_type: t.Any, exc_val: t.Any, exc_tb: t.Any) -> None:
        self.close()

    def execute(self, query: str, df: t.Optional[DataFrame] = None, **kwargs) -> None:
        statements = IcebergSQLParser.split_sql_statements(query, self.dialect)
        if not statements:
            self._clear_cursor_state()
            return
        if len(statements) > 1 and df is not None:
            self._clear_cursor_state()
            raise ValueError("Passing a DataFrame 'df' is only supported for single SQL statements.")
        for stmt in statements:
            self._execute_single(stmt, df=df, **kwargs)

    def _execute_single(
        self,
        query: str,
        df: t.Optional[DataFrame] = None,
        **kwargs,
    ) -> None:
        self._clear_cursor_state()
        # Always clear per-statement caches (even inside a transaction): retaining them across
        # statements risks stale initial_snapshot_id / fast-forward conflicts, Table UUID
        # mismatch errors on refresh(), and leaked negative view/namespace lookups.
        self._query.clear_caches()

        # Route token-parsed DDL statements before AST parsing to avoid double tokenization and premature
        # ParseError on nested ALTER statements (e.g. CHANGE COLUMN s.a a_new BIGINT AFTER s.b).
        toks = tokenize(query, dialect=self.dialect)
        kw0 = toks[0].text.upper() if toks and toks[0].token_type != TokenType.STRING else ""
        kw1 = toks[1].text.upper() if len(toks) > 1 and toks[1].token_type != TokenType.STRING else ""
        # SHOW ...
        if kw0 == "SHOW":
            self._last_df = self._ddl.execute_show(query)
            return
        # CREATE DATABASE / SCHEMA / NAMESPACE
        if kw0 == "CREATE" and kw1 in ("DATABASE", "SCHEMA", "NAMESPACE"):
            self._ddl.execute_create_database(query, tokens=toks)
            return
        if kw0 == "ALTER":
            if kw1 == "TABLE":
                self._ddl.execute_alter(query, tokens=toks)
                return
            raise ValueError(f"Unsupported SQL statement: {query}")
        if (
            kw0 == "USE"
            and kw1 == "NAMESPACE"
            and len(toks) > 2
            and query[toks[1].start : toks[1].start + 1] not in ('"', "'", "`")
        ):
            ns_expr = query[toks[1].end + 1 :].strip()
            parsed_exp = IcebergSQLParser.parse_tokens(
                tokenize(f"USE SCHEMA {ns_expr}", dialect=self.dialect),
                f"USE SCHEMA {ns_expr}",
                self.dialect,
            )
        else:
            parsed_exp = IcebergSQLParser.parse_tokens(toks, query, self.dialect)

        # USE DATABASE / SCHEMA / NAMESPACE
        if isinstance(parsed_exp, exp.Use):
            use_kind = parsed_exp.args.get("kind")
            if use_kind is not None:
                kind_name = str(use_kind.name if hasattr(use_kind, "name") else use_kind).upper()
                if kind_name not in ("DATABASE", "SCHEMA", "NAMESPACE"):
                    raise NotImplementedError(f"USE {kind_name} is unsupported.")
            use_target = parsed_exp.this
            if (
                use_kind is None
                and isinstance(use_target, exp.Table)
                and not use_target.db
                and not use_target.catalog
                and isinstance(use_target.this, exp.Identifier)
                and not use_target.this.quoted
                and use_target.name.upper() == "NAMESPACE"
                and isinstance(use_target.args.get("alias"), exp.TableAlias)
            ):
                use_target = exp.Table(this=use_target.args["alias"].this)
            raw_ns = IcebergSQLParser.extract_table_name(
                use_target, dialect=self.dialect, lowercase=self._lowercase_identifiers
            )
            self._query.default_namespace = self._query.strip_catalog_prefix(raw_ns, is_namespace=True)
            return

        # DESCRIBE
        if isinstance(parsed_exp, exp.Describe):
            self._last_df = self._ddl.execute_describe(parsed_exp)
            return

        # CREATE VIEW
        if isinstance(parsed_exp, exp.Create) and str(parsed_exp.kind).upper() == "VIEW":
            self._ddl.execute_create_view(parsed_exp)
            return

        # CREATE TABLE ... AS SELECT / VALUES
        if isinstance(parsed_exp, exp.Create) and isinstance(parsed_exp.expression, (exp.Query, exp.Values)):
            is_ctas = True
        elif isinstance(parsed_exp, exp.Create) and df is not None:
            is_ctas = True
        else:
            is_ctas = False

        # CREATE TABLE IF NOT EXISTS fast-exit (prevents CTAS from running SELECT & deduplicates mixed-case targets)
        if isinstance(parsed_exp, exp.Create) and parsed_exp.args.get("exists") and not parsed_exp.args.get("replace"):
            existing_target = self._ddl.qualify_identifier(
                IcebergSQLParser.extract_table_name(parsed_exp, self.dialect, lowercase=self._lowercase_identifiers)
            )
            cands = tuple(iter_case_fallback_ids(existing_target, self._lowercase_identifiers))
            if is_ctas or len(cands) > 1:
                for cand in cands:
                    try:
                        if self._catalog.table_exists(cand):
                            return
                    except (NoSuchNamespaceError, ValueError):
                        continue

        is_dml = isinstance(parsed_exp, (exp.Insert, exp.Update, exp.Delete, exp.TruncateTable, exp.Merge)) or is_ctas

        is_auto_commit = False
        if is_dml and not self._txn.is_active:
            self.begin()
            is_auto_commit = True

        create_result = CreateTableResult()
        ctas_txn_table: t.Optional[str] = None
        newly_registered_dml_tables: t.List[str] = []
        truncate_savepoints: t.List[t.Tuple[str, t.Any]] = []
        try:
            # DDL operations
            is_ddl = True
            if isinstance(parsed_exp, exp.Create):
                create_result = self._ddl.execute_create_table(
                    parsed_exp,
                    is_ctas=is_ctas,
                    df=df,
                    in_explicit_txn=(not is_auto_commit and self._txn.is_active),
                )
            elif isinstance(parsed_exp, exp.Drop):
                self._ddl.execute_drop(parsed_exp)
            else:
                is_ddl = False

            # DML operations
            if is_dml and not create_result.already_populated:
                if isinstance(parsed_exp, exp.TruncateTable):
                    truncate_targets = IcebergSQLParser.extract_truncate_targets(
                        parsed_exp, self.dialect, lowercase=self._lowercase_identifiers
                    )
                    if len(truncate_targets) > 1 and parsed_exp.args.get("partition") is not None:
                        raise ValueError("TRUNCATE TABLE ... PARTITION (...) only supports a single target table.")
                    resolved_truncate_targets = []
                    for t_node, raw_target_table in truncate_targets:
                        iceberg_tbl = self._query.load_table(raw_target_table)
                        target_table = self._query.canonical_table_id(iceberg_tbl)
                        resolved_truncate_targets.append((t_node, target_table, iceberg_tbl))
                    for _, target_table, iceberg_tbl in resolved_truncate_targets:
                        if not self._txn.has_table(target_table):
                            newly_registered_dml_tables.append(target_table)
                        self._txn.ensure_table(target_table, iceberg_tbl)
                        if not is_auto_commit:
                            truncate_savepoints.append((target_table, self._txn.snapshot_table_state(target_table)))
                    for t_node, target_table, iceberg_tbl in resolved_truncate_targets:
                        self._rowcount = self._dml.execute_truncate(
                            parsed_exp, target_table, iceberg_tbl, target_node=t_node
                        )
                else:
                    raw_target_table = IcebergSQLParser.extract_table_name(
                        parsed_exp, self.dialect, lowercase=self._lowercase_identifiers
                    )
                    iceberg_tbl = self._query.load_table(raw_target_table)
                    target_table = self._query.canonical_table_id(iceberg_tbl)
                    if not self._txn.has_table(target_table):
                        newly_registered_dml_tables.append(target_table)
                    # Setup Transaction State Tracking for this table
                    self._txn.ensure_table(target_table, iceberg_tbl)
                    if is_ctas and create_result.created_new_table is not None:
                        ctas_txn_table = target_table
                    if isinstance(parsed_exp, (exp.Insert, exp.Create)):
                        self._rowcount = self._dml.execute_insert(
                            parsed_exp,
                            target_table,
                            iceberg_tbl,
                            reader=create_result.reader,
                            df=df,
                            pa_table=create_result.pa_table,
                            is_auto_commit=is_auto_commit,
                            props_to_set=create_result.props_to_set if create_result.props_sync_table is not None else None,
                            props_to_remove=(
                                create_result.props_to_remove if create_result.props_sync_table is not None else None
                            ),
                        )
                    # UPDATE
                    elif isinstance(parsed_exp, exp.Update):
                        self._rowcount = self._dml.execute_update(
                            parsed_exp, target_table=target_table, iceberg_tbl=iceberg_tbl
                        )
                    # DELETE
                    elif isinstance(parsed_exp, exp.Delete):
                        self._rowcount = self._dml.execute_delete(
                            parsed_exp, target_table=target_table, iceberg_tbl=iceberg_tbl
                        )
                    # MERGE INTO
                    elif isinstance(parsed_exp, exp.Merge):
                        self._rowcount = self._dml.execute_merge(
                            parsed_exp, df=df, target_table=target_table, iceberg_tbl=iceberg_tbl
                        )
                    else:
                        raise ValueError(f"Unsupported SQL statement of type: '{type(parsed_exp).__name__.upper()}'")
            # DQL operation
            elif isinstance(parsed_exp, exp.Query):
                self._last_df = self._query.execute_select(parsed_exp)
            elif not is_ddl and not create_result.already_populated:
                if not isinstance(parsed_exp, exp.Command):
                    raise ValueError(f"Unsupported SQL statement of type: '{type(parsed_exp).__name__.upper()}'")
                else:
                    raise ValueError(f"Unsupported SQL statement: {query}")
            elif create_result.already_populated:
                self._rowcount = create_result.rowcount

            if is_auto_commit:
                self._txn.commit(refresh=False)
        except Exception:
            self._clear_cursor_state()
            if create_result.created_new_table is not None:
                self._ddl.drop_temp_table(create_result.created_new_table, "failed CTAS table")
                self._query.evict_table_cache(create_result.created_new_table)
                self._txn.drop_table_state(create_result.created_new_table)
                if ctas_txn_table is not None:
                    self._txn.drop_table_state(ctas_txn_table)
            if is_auto_commit:
                self.rollback()
            else:
                for tbl_name, savepoint in reversed(truncate_savepoints):
                    self._txn.restore_table_state(tbl_name, savepoint)
                for dml_tbl in newly_registered_dml_tables:
                    st = self._txn.get_state(dml_tbl)
                    if (
                        st is not None
                        and not st.ops_queue
                        and not st.wap_branch_created
                        and not st.flushed_to_main
                        and not st.pending_props_to_set
                        and not st.pending_props_to_remove
                    ):
                        self._txn.drop_table_state(dml_tbl)
            raise
        finally:
            if create_result.cleanup is not None:
                create_result.cleanup()

    def fetchone(self) -> t.Optional[t.Tuple]:
        return self._last_df.fetchone() if self._last_df else None

    def fetchmany(self, size: int = 1) -> t.List[t.Tuple]:
        return self._last_df.fetchmany(size=size) if self._last_df else []

    def fetchall(self) -> t.List[t.Tuple]:
        return self._last_df.fetchall() if self._last_df else []

    def fetchdf(self) -> t.Optional[DataFrame]:
        return self._last_df.df() if self._last_df else None

    @property
    def description(self) -> t.Optional[t.List[t.Tuple]]:
        return self._last_df.description if self._last_df else None

    @property
    def rowcount(self) -> int:
        return self._last_df.rowcount if self._last_df is not None else self._rowcount


class IcebergConnection:
    DEFAULT_FLUSH_THRESHOLD_BYTES = DEFAULT_SPILL_THRESHOLD_BYTES
    DEFAULT_TIMEOUT_SECONDS = 10
    LOWERCASE_CATALOG_TYPES = {CatalogType.HIVE.value, CatalogType.GLUE.value}
    CATALOG_TIMEOUT_BYPASS_METHODS: t.FrozenSet[str] = frozenset({
        "identifier_to_database",
        "identifier_to_database_and_table",
        "identifier_to_tuple",
        "namespace_from",
        "namespace_to_string",
        "table_name_from",
        "purge_table",
        "list_tables",
        "list_views",
        "close",
    })

    def __init__(
        self,
        catalog_type: str,
        catalog_properties: t.Optional[t.Dict[str, t.Any]] = None,
        connect_timeout: t.Optional[int] = None,
        default_namespace: t.Optional[str] = None,
        lowercase_identifiers: t.Optional[bool] = None,
        partition_overwrite_mode: t.Literal["static", "dynamic"] = "static",
        duckdb_threads: t.Optional[int] = None,
    ):
        self.catalog_type = catalog_type
        self.catalog_props = dict(catalog_properties) if catalog_properties is not None else {}
        self.catalog_props.pop("type", None)
        self.catalog_props.pop("name", None)
        self.connect_timeout = self.DEFAULT_TIMEOUT_SECONDS if connect_timeout is None else connect_timeout
        self.lowercase_identifiers = (
            catalog_type.lower() in self.LOWERCASE_CATALOG_TYPES
            if lowercase_identifiers is None
            else lowercase_identifiers
        )
        self.default_namespace = (
            default_namespace.lower()
            if (default_namespace is not None and self.lowercase_identifiers)
            else default_namespace
        )
        self.partition_overwrite_mode: str = normalize_partition_overwrite_mode(partition_overwrite_mode)
        self.duckdb_threads: t.Optional[int] = validate_duckdb_threads(duckdb_threads)

        self._catalog: t.Optional[Catalog] = None
        self._catalog_proxy: t.Optional[Catalog] = None
        self._catalog_lock = Lock()

    @property
    def catalog(self) -> Catalog:
        if self._catalog_proxy is None:
            with self._catalog_lock:
                if self._catalog_proxy is None:
                    self._catalog = load_catalog("default", type=self.catalog_type, **self.catalog_props)
                    self._catalog_proxy = (
                        TimeoutProxy(
                            self._catalog,
                            self.connect_timeout,
                            bypass_methods=self.CATALOG_TIMEOUT_BYPASS_METHODS,
                        )
                        if self.connect_timeout > 0
                        else self._catalog
                    )

        return self._catalog_proxy

    def get_catalog(self) -> Catalog:
        return self.catalog

    def ping(self) -> None:
        namespaces = self.catalog.list_namespaces()

        warehouse = self.catalog.properties.get(WAREHOUSE_LOCATION)
        # If warehouse isn't explicitly configured locally, try to fetch it from the server
        if (not warehouse) and namespaces:
            try:
                ns_props = self.catalog.load_namespace_properties(namespaces[0])
                warehouse = ns_props.get("location")
            except Exception:
                pass
        if warehouse:
            ping_props: t.Dict[str, str] = {}
            if self.connect_timeout > 0:
                timeout_sec = str(self.connect_timeout)
                if "s3.connect-timeout" not in self.catalog.properties:
                    ping_props["s3.connect-timeout"] = timeout_sec
                if "s3.request-timeout" not in self.catalog.properties:
                    ping_props["s3.request-timeout"] = timeout_sec

            try:
                catalog_load_io = getattr(self.catalog, "_load_file_io", None)
                if callable(catalog_load_io):
                    io = catalog_load_io(ping_props, location=warehouse)
                else:
                    io = load_file_io({**self.catalog.properties, **ping_props}, location=warehouse)
                # Calling exists() forces a HEAD request to the storage API.
                io.new_input(warehouse).exists()
            except Exception as e:
                raise ConnectionError(
                    f"Catalog connected successfully, but Storage ping failed for '{warehouse}'. "
                    f"Check your S3 endpoints, region, and credentials. Details: {str(e)}"
                ) from e

    def _object_exists(
        self,
        exists_fn: t.Callable[[str], bool],
        name: str,
        namespace: t.Optional[str] = None,
    ) -> bool:
        def _try_exists(ident: str) -> bool:
            for cand in iter_case_fallback_ids(ident, self.lowercase_identifiers):
                try:
                    if exists_fn(cand):
                        return True
                except (NoSuchNamespaceError, ValueError):
                    continue
            return False

        if self.lowercase_identifiers:
            name = name.lower()
            namespace = namespace.lower() if namespace else None
        try:
            if not namespace and "." in name:
                clean_name = strip_catalog_prefix(self.catalog, name, lowercase=self.lowercase_identifiers)
                return _try_exists(clean_name)
            ns_target = namespace or (
                self.default_namespace.lower()
                if (self.default_namespace and self.lowercase_identifiers)
                else self.default_namespace
            )
            if ns_target:
                ns_target = strip_catalog_prefix(
                    self.catalog, ns_target, lowercase=self.lowercase_identifiers, is_namespace=True
                )
                return _try_exists(f"{ns_target}.{name}")
        except (NoSuchNamespaceError, ValueError):
            return False
        namespaces = (self.catalog.namespace_to_string(ns) for ns in self.catalog.list_namespaces() if ns)
        for ns in namespaces:
            cands = (
                (f"{ns}.{name}", f"{ns}.{name.lower()}")
                if (not self.lowercase_identifiers and name != name.lower())
                else (f"{ns}.{name}",)
            )
            for cand in cands:
                try:
                    if exists_fn(cand):
                        return True
                except (NoSuchNamespaceError, ValueError):
                    continue
        return False

    def table_exists(self, table: str, namespace: t.Optional[str] = None) -> bool:
        return self._object_exists(self.catalog.table_exists, table, namespace)

    def view_exists(self, table: str, namespace: t.Optional[str] = None) -> bool:
        try:
            return self._object_exists(self.catalog.view_exists, table, namespace)
        except (NotImplementedError, AttributeError):
            return False

    def cursor(
        self,
        flush_threshold_bytes: t.Optional[int] = None,
        partition_overwrite_mode: t.Optional[t.Literal["static", "dynamic"]] = None,
        duckdb_threads: t.Optional[int] = None,
    ) -> IcebergCursor:
        threshold = (
            self.DEFAULT_FLUSH_THRESHOLD_BYTES
            if flush_threshold_bytes is None
            else validate_flush_threshold_bytes(flush_threshold_bytes)
        )
        mode = (
            self.partition_overwrite_mode
            if partition_overwrite_mode is None
            else normalize_partition_overwrite_mode(partition_overwrite_mode)
        )
        threads = self.duckdb_threads if duckdb_threads is None else validate_duckdb_threads(duckdb_threads)
        return IcebergCursor(
            catalog=self.catalog,
            flush_threshold_bytes=threshold,
            lowercase_identifiers=self.lowercase_identifiers,
            default_namespace=self.default_namespace,
            partition_overwrite_mode=mode,
            duckdb_threads=threads,
        )

    def commit(self) -> None:
        """
        Satisfies PEP-249 DB-API requirements for Pandas.
        Note: Actual WAP transactions in this engine are managed and committed locally by the IcebergCursor.
        """
        pass

    def rollback(self) -> None:
        """
        Satisfies PEP-249 DB-API requirements for Pandas error-handling.
        Note: Actual WAP rollbacks are handled locally by the IcebergCursor.
        """
        pass

    def close(self) -> None:
        with self._catalog_lock:
            catalog = self._catalog
            self._catalog_proxy = None
            self._catalog = None
        if catalog is not None and hasattr(catalog, "close"):
            catalog.close()

    def __enter__(self) -> IcebergConnection:
        return self

    def __exit__(self, exc_type: t.Any, exc_val: t.Any, exc_tb: t.Any) -> None:
        self.close()


def _uses_s3_storage(catalog_type: str, props: t.Dict[str, t.Any]) -> bool:
    if catalog_type.lower() == CatalogType.GLUE.value:
        return True
    if any(k.startswith("s3.") for k in props):
        return True
    return any(
        isinstance(props.get(k), str) and props[k].lower().startswith(("s3://", "s3a://", "s3n://"))
        for k in (WAREHOUSE_LOCATION, URI)
    )


def connect(
    catalog_type: str,
    warehouse: t.Optional[str] = None,
    uri: t.Optional[str] = None,
    catalog_properties: t.Optional[t.Dict[str, t.Any]] = None,
    hadoop_config: t.Optional[t.Dict[str, t.Any]] = None,
    connect_timeout: t.Optional[int] = None,
    default_namespace: t.Optional[str] = None,
    lowercase_identifiers: t.Optional[bool] = None,
    partition_overwrite_mode: t.Literal["static", "dynamic"] = "static",
    duckdb_threads: t.Optional[int] = None,
    ca_cert: t.Optional[str] = None,
) -> IcebergConnection:
    props = (catalog_properties or {}).copy()

    # Explicit arguments take precedence if they are not None
    if warehouse is not None:
        props[WAREHOUSE_LOCATION] = warehouse
    if uri is not None:
        props[URI] = uri
    if hadoop_config:
        for k, v in hadoop_config.items():
            if v is not None:
                props["hadoop." + k] = v
    if ca_cert:
        bundle_path = TrustStoreManager.get_or_create_pem_bundle([ca_cert])
        ssl_cfg = dict(props.get("ssl") or {}) if isinstance(props.get("ssl"), dict) else {}
        ssl_cfg.setdefault("cabundle", bundle_path)
        props["ssl"] = ssl_cfg
        props.setdefault("ca_cert", bundle_path)
        os.environ.setdefault("AWS_CA_BUNDLE", bundle_path)
    filtered_props = {k: v for k, v in props.items() if v is not None}
    if AWS_REGION not in filtered_props and S3_REGION not in filtered_props and _uses_s3_storage(catalog_type, filtered_props):
        filtered_props[AWS_REGION] = "us-east-1"

    return IcebergConnection(
        catalog_type,
        filtered_props,
        connect_timeout,
        default_namespace,
        lowercase_identifiers,
        partition_overwrite_mode=partition_overwrite_mode,
        duckdb_threads=duckdb_threads,
    )
