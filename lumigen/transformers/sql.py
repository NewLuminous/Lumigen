import typing as t
import copy
import functools
import logging
import threading
import sys
from concurrent.futures import ThreadPoolExecutor
from sqlglot import exp, parse_one, Dialects, Dialect
from sqlglot.errors import ParseError, TokenError, SqlglotError
from sqlmesh.utils.connection_pool import ThreadLocalConnectionPool
import pyspark.sql as pyspark_sql
from pyspark.sql.functions import col, current_timestamp, lit, array, create_map, struct
from pyspark.sql.utils import CapturedException
import duckdb
import numpy as np
import pandas as pd
import uuid

from transformers.base import AbstractTransformer, AbstractTransformerDecorator
from transformers.mixins import SQLFunctionMixin
from utils.errors import UnsupportedDataFrameError, InvalidParameterError
from utils.parsing import extract_params, extract_name_wo_params
from utils.dataset import get_spark_data_type, cast_pandas, case_insensitive_column_name_mapping
from utils.sql import TablePushdownExtractor, visible_cte_map
from core.engine_context import SQLContextManager
from core.engine_adapter import EngineAdapter
from core.engine_adapter.mixins import QueryBuilderMixin
from core.config.job import JobSourceRelatedFields

logger = logging.getLogger(__name__)


class SQL(AbstractTransformerDecorator, SQLFunctionMixin):
    PROCESSING_VIEW_NAME = "DUAL" # The alias used within SQL queries to refer to the in-flight data frame
    _MAX_MERGED_PREDICATES = 16

    def __init__(self, pre_transformer: t.Optional[AbstractTransformer] = None, **kwargs):
        super().__init__(pre_transformer=pre_transformer, **kwargs)
        self._duckdb_sample_lock = threading.Lock()
        self._duckdb_analyze_sample: t.Optional[int] = None

    @staticmethod
    def _resolve_source_dialect(source: t.Optional[EngineAdapter]) -> t.Optional[str]:
        if source and source.dialect and Dialect.get(source.dialect):
            return source.dialect
        return None

    @staticmethod
    def _register_duckdb_udf(conn: "duckdb.DuckDBPyConnection") -> t.Optional[t.Union[str, t.Iterable[str]]]:
        return None

    @staticmethod
    def parse_and_validate_query(query: str, source: EngineAdapter, engine_dialect: t.Optional[str] = Dialects.SPARK, **kwargs) -> exp.Select:
        # --- Validation and Parsing Logic ---
        source_dialect = SQL._resolve_source_dialect(source)
        try:
            # Assuming users write queries targeting the compute engine
            select_exp = parse_one(query, dialect=engine_dialect, into=exp.Select)
        except (SqlglotError, ValueError):
            try:
                # Fallback: users may use source dialect; parse for sqlglot transpilation
                select_exp = parse_one(query, dialect=source_dialect, into=exp.Select)
            except ParseError as e:
                err_msg = str(e)
                if (err_msg.startswith("Failed ") and "'" in err_msg) or err_msg.startswith("No expression was parsed"):
                    raise InvalidParameterError(f"Not a valid SELECT statement: {query}")
                else:
                    raise e
            except TokenError:
                raise InvalidParameterError(f"Not a valid SELECT statement: {query}")

        if not isinstance(select_exp, exp.Query):
            raise InvalidParameterError(f"Not a valid SELECT statement: {query}")
        
        # --- In-Flight View Validation Logic ---
        dual_exists = False
        src_tbl_exists = False
        source_table = None
        try:
            source_path = JobSourceRelatedFields(**kwargs).get_source_path()
            if source_path:
                source_table = exp.to_table(source_path, dialect=source_dialect)
        except Exception:
            pass

        for table_exp in select_exp.find_all(exp.Table):
            if (
                table_exp.name.upper() == SQL.PROCESSING_VIEW_NAME
                and not table_exp.db
                and not table_exp.catalog
                and SQL.PROCESSING_VIEW_NAME.lower() not in visible_cte_map(table_exp)
            ):
                dual_exists = True
            if source_table is not None and not src_tbl_exists:
                is_src_tbl = True
                if table_exp.catalog and table_exp.catalog != source_table.catalog:
                    is_src_tbl = False
                if table_exp.db and table_exp.db != source_table.db:
                    is_src_tbl = False
                if table_exp.name != source_table.name:
                    is_src_tbl = False
                src_tbl_exists = src_tbl_exists or is_src_tbl

        if not dual_exists:
            raise InvalidParameterError(
                f"The SQL query must reference the `{SQL.PROCESSING_VIEW_NAME}` table at least once.\n\n"
                f"Note on the table references in the query:\n"
                f"  - `{SQL.PROCESSING_VIEW_NAME}` represents the specific batch of data currently flowing through the ETL pipeline "
                f"(e.g., only the new records during an INCREMENTAL load, or the extracted dataset during a FULL load).\n"
                f"  - Any physical table names referenced in the query (even if it is the same name as the source table) "
                f"are queried directly against the source data system. "
                f"Conceptually, the query operates against the entire current state of those physical tables.\n"
                f"    (Hint: Referencing physical tables is fully supported and intended for operations like JOINs or UNIONs to enrich your data, "
                f"but they cannot entirely replace `{SQL.PROCESSING_VIEW_NAME}`).\n\n"
                f"To transform the data currently being ingested, you must select from `{SQL.PROCESSING_VIEW_NAME}`."
            )
            
        return select_exp

    @staticmethod
    def _rewrite_query_using_temp_views(select_exp: exp.Select, source: EngineAdapter,
                                        is_global_temp: t.Optional[bool] = True) -> t.Tuple[t.Dict, t.Dict]:
        source_dialect = SQL._resolve_source_dialect(source)
        tbl_dict = {}
        origin2predicates: t.Dict[str, t.Optional[t.List[exp.Expression]]] = {}
        extractor = TablePushdownExtractor(select_exp)
        tbl_pushdowns = extractor.extract()
        for tbl_pushdown in tbl_pushdowns:
            table_exp: exp.Table = tbl_pushdown.table_node
            is_dual = (
                table_exp.name.upper() == SQL.PROCESSING_VIEW_NAME
                and not table_exp.db
                and not table_exp.catalog
            )
            if is_dual:
                origin_table = SQL.PROCESSING_VIEW_NAME
            elif source:
                origin_table = source.get_qualified_table_name(table_exp.name, table_exp.db, table_exp.catalog)
            else: # Tables from Spark's built-in catalog
                continue
            
            condition = tbl_pushdown.condition_node
            tbl_dict[id(table_exp)] = (origin_table, condition)
            if origin_table not in origin2predicates:
                origin2predicates[origin_table] = None if condition is None else [condition]
            elif origin2predicates[origin_table] is not None:
                # Do not pushdown if another reference is unfiltered or exceeds predicate merge cap
                if condition is None:
                    origin2predicates[origin_table] = None
                elif all(existing != condition for existing in origin2predicates[origin_table]):
                    if len(origin2predicates[origin_table]) >= SQL._MAX_MERGED_PREDICATES:
                        origin2predicates[origin_table] = None
                    else:
                        origin2predicates[origin_table].append(condition)

        origin2tmp = {}
        origin2fetch_query = {}
        for origin_table, predicates in origin2predicates.items():
            origin2tmp[origin_table] = f"temp_{uuid.uuid4().hex}"
            
            if origin_table == SQL.PROCESSING_VIEW_NAME:
                origin2fetch_query[origin_table] = None
            elif source:
                if isinstance(source, QueryBuilderMixin):
                    fetch_query = source.build_query(path=origin_table)
                else:
                    fetch_query = exp.select('*').from_(exp.to_table(origin_table, dialect=source_dialect))
                    if predicates:
                        if len(predicates) == 1:
                            predicate = predicates[0]
                        else:
                            predicate = functools.reduce(
                                lambda a, b: exp.or_(a, b),
                                [exp.paren(p.copy()) for p in predicates],
                            )
                        fetch_query = fetch_query.where(predicate)

                origin2fetch_query[origin_table] = fetch_query

        for column_exp in select_exp.find_all(exp.Column):
            if not column_exp.table:
                continue
            table_exp, strip_mode = extractor._resolve_column_target(column_exp)
            if not table_exp or id(table_exp) not in tbl_dict or strip_mode == "none":
                continue

            origin_table = tbl_dict[id(table_exp)][0]
            temp_table = origin2tmp[origin_table]
            alias_lower = (table_exp.alias or "").lower()

            if strip_mode == "full":
                if not column_exp.db and not column_exp.catalog and alias_lower and column_exp.table.lower() == alias_lower:
                    continue
                column_exp.args["catalog"] = None
                column_exp.args["db"] = None
                column_exp.args["table"] = exp.Identifier(this=temp_table, quoted=False)
            elif strip_mode == "db":
                if alias_lower and column_exp.db and column_exp.db.lower() == alias_lower:
                    continue
                column_exp.args["db"] = exp.Identifier(this=temp_table, quoted=False)
            elif strip_mode == "cat_db":
                column_exp.args["catalog"] = None
                column_exp.args["db"] = exp.Identifier(this=temp_table, quoted=False)
            elif strip_mode == "cat":
                if alias_lower and column_exp.catalog and column_exp.catalog.lower() == alias_lower:
                    continue
                column_exp.args["catalog"] = exp.Identifier(this=temp_table, quoted=False)

        for tbl_pushdown in tbl_pushdowns:
            table_exp: exp.Table = tbl_pushdown.table_node
            if id(table_exp) not in tbl_dict:
                continue
            origin_table = tbl_dict[id(table_exp)][0]
            if origin_table not in origin2predicates:
                continue
            
            temp_table = origin2tmp[origin_table]

            table_exp.args["catalog"] = None
            if is_global_temp:
                table_exp.args["db"] = exp.Identifier(this="global_temp", quoted=False)
            else:
                table_exp.args["db"] = None
            table_exp.args["this"] = exp.Identifier(this=temp_table, quoted=False)

        return origin2tmp, origin2fetch_query

    @staticmethod
    def _is_non_predicate_error(exc: Exception) -> bool:
        if isinstance(exc, (TimeoutError, MemoryError, ConnectionError, OSError)):
            return True
        msg = str(exc).lower()
        fatal_markers = (
            "timed out", "timeout", "statement_timeout", "cancelled", "canceled", "query execution was interrupted",
            "out of memory", "memory limit", "oom",
            "connection refused", "connection reset", "connection closed", "broken pipe", "could not connect", "network error", "lost connection",
            "permission denied", "access denied", "authentication failed", "unauthorized", "insufficient privilege",
            "no such table", "unknown table", "table or view does not exist", "table with name",
        )
        if any(marker in msg for marker in fatal_markers):
            return True
        if "does not exist" in msg and ("relation " in msg or "table " in msg) and "column " not in msg:
            return True
        return False

    @staticmethod
    def _safe_fetch(fetch_func: t.Callable, fetch_query: t.Union[exp.Select, str]) -> t.Any:
        """Attempts to fetch data, falling back to a query without a WHERE clause if the predicate is unsupported by the source engine."""
        try:
            return fetch_func(fetch_query)
        except Exception as fe:
            if (
                isinstance(fetch_query, exp.Select)
                and fetch_query.args.get("where") is not None
                and not SQL._is_non_predicate_error(fe)
            ):
                logger.warning(f"Predicate pushdown failed ({fe}); retrying fetch without WHERE clause.")
                fallback_query = fetch_query.copy()
                fallback_query.args["where"] = None
                return fetch_func(fallback_query)
            raise fe

    @staticmethod
    def _can_parallel_fetch(source: t.Optional[EngineAdapter], remote_count: int) -> bool:
        return (
            remote_count > 1
            and source is not None
            and not isinstance(source, QueryBuilderMixin)
            and isinstance(getattr(source, "_connection_pool", None), ThreadLocalConnectionPool)
        )

    @staticmethod
    def _fetch_remote_tables(
        remote_items: t.List[t.Tuple[str, t.Any]],
        source: t.Optional[EngineAdapter],
        fetch_one: t.Callable[[t.Any], t.Any],
    ) -> t.Dict[str, t.Any]:
        if not remote_items:
            return {}

        if not SQL._can_parallel_fetch(source, len(remote_items)):
            fetched: t.Dict[str, t.Any] = {}
            for origin_table, fetch_query in remote_items:
                try:
                    fetched[origin_table] = fetch_one(fetch_query)
                except Exception as e:
                    raise Exception(f"Failed to fetch data from {origin_table}: {e}")
            return fetched

        pool = source._connection_pool

        def _worker(origin_table: str, fetch_query: t.Any) -> t.Any:
            try:
                return fetch_one(fetch_query)
            except Exception as e:
                raise Exception(f"Failed to fetch data from {origin_table}: {e}")
            finally:
                try:
                    pool.close()
                except Exception as cleanup_err:
                    logger.debug(f"Failed to close worker thread connection for '{origin_table}': {cleanup_err}")

        max_workers = min(len(remote_items), 4)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                (origin_table, executor.submit(_worker, origin_table, fetch_query))
                for origin_table, fetch_query in remote_items
            ]
            fetched = {}
            first_error: t.Optional[Exception] = None
            for origin_table, future in futures:
                try:
                    fetched[origin_table] = future.result()
                except Exception as e:
                    if first_error is None:
                        first_error = e
            if first_error is not None:
                raise first_error
            return fetched

    @staticmethod
    def _prepare_spark_query(
        df: pyspark_sql.DataFrame,
        query: str,
        spark: pyspark_sql.SparkSession,
        source: EngineAdapter,
        is_global: t.Optional[bool] = True,
        **kwargs
    ) -> t.Tuple[str, t.Dict]:
        """Parses the SQL, validates it, and rewrites it to use temporary views."""
        parse_kwargs = {k: v for k, v in kwargs.items() if k != "engine_dialect"}
        select_exp = SQL.parse_and_validate_query(query, source, engine_dialect=Dialects.SPARK, **parse_kwargs)
        origin2tmp, origin2fetch_query = SQL._rewrite_query_using_temp_views(select_exp, source, is_global_temp=is_global)
            
        # --- Temp Table Creation and Query Rewriting Logic ---
        def _fetch_one(fetch_query):
            if source:
                return SQL._safe_fetch(source.fetch_pyspark_df, fetch_query)
            else:
                return spark.sql(fetch_query)

        remote_items = [
            (origin_table, fetch_query)
            for origin_table, fetch_query in origin2fetch_query.items()
            if fetch_query is not None
        ]
        fetched_dfs = SQL._fetch_remote_tables(remote_items, source, _fetch_one)

        registered_views: t.List[str] = []
        try:
            for origin_table, fetch_query in origin2fetch_query.items():
                sub_df = df if fetch_query is None else fetched_dfs[origin_table]
                temp_table = origin2tmp[origin_table]
                if is_global:
                    sub_df.createOrReplaceGlobalTempView(temp_table)
                else:
                    sub_df.createOrReplaceTempView(temp_table)
                registered_views.append(temp_table)
        except Exception:
            for view_name in registered_views:
                try:
                    if is_global:
                        spark.catalog.dropGlobalTempView(view_name)
                    else:
                        spark.catalog.dropTempView(view_name)
                except Exception as cleanup_err:
                    logger.debug(f"Failed to drop temp view '{view_name}' during error cleanup: {cleanup_err}")
            raise
        
        query_spark = select_exp.sql(dialect=Dialects.SPARK)
        return query_spark, origin2tmp
    
    @staticmethod
    def _prepare_duckdb_query(
        df: pd.DataFrame,
        query: str,
        conn: duckdb.DuckDBPyConnection,
        source: EngineAdapter,
        **kwargs
    ) -> t.Tuple[str, t.Dict]:
        """Parses the SQL, validates it, and rewrites it to use temporary views."""
        parse_kwargs = {k: v for k, v in kwargs.items() if k != "engine_dialect"}
        select_exp = SQL.parse_and_validate_query(query, source, engine_dialect=Dialects.DUCKDB, **parse_kwargs)
        origin2tmp, origin2fetch_query = SQL._rewrite_query_using_temp_views(select_exp, source, is_global_temp=False)
            
        # --- Temp Table Creation and Query Rewriting Logic ---
        source_limit = kwargs.get("source_limit")

        def _fetch_one(fetch_query):
            if source:
                if not source_limit:
                    return SQL._safe_fetch(source.fetchdf, fetch_query)
                else:
                    def _fetch_limited(q):
                        gen = source.fetch_batch_df(q, source_limit)
                        try:
                            batch = next(gen, None)
                        finally:
                            gen.close()
                        if batch is not None:
                            return batch
                        return source.fetchdf(q)

                    return SQL._safe_fetch(_fetch_limited, fetch_query)
            else:
                return conn.execute(fetch_query).df()

        remote_items = [
            (origin_table, fetch_query)
            for origin_table, fetch_query in origin2fetch_query.items()
            if fetch_query is not None
        ]
        fetched_dfs = SQL._fetch_remote_tables(remote_items, source, _fetch_one)

        registered_views: t.List[str] = []
        try:
            for origin_table, fetch_query in origin2fetch_query.items():
                sub_df = df if fetch_query is None else fetched_dfs[origin_table]
                temp_table = origin2tmp[origin_table]
                conn.register(temp_table, sub_df)
                registered_views.append(temp_table)
        except Exception:
            for view_name in registered_views:
                try:
                    conn.unregister(view_name)
                except Exception as cleanup_err:
                    logger.debug(f"Failed to unregister temp view '{view_name}' during error cleanup: {cleanup_err}")
            raise
        
        query_duckdb = select_exp.sql(dialect=Dialects.DUCKDB)
        return query_duckdb, origin2tmp

    @staticmethod
    def _remap_exception(e: Exception, temp_views: t.Dict, is_global: bool = False) -> Exception:
        """Remaps temp view names in exception messages back to their original table names."""
        def _replace_names(msg: str) -> str:
            for origin, temp in temp_views.items():
                if is_global:
                    msg = msg.replace(f"global_temp.{temp}", origin)
                msg = msg.replace(temp, origin)
            return msg

        if isinstance(e, CapturedException):
            if e.desc:
                e.desc = _replace_names(e.desc)
            return e

        exc_type = type(e)
        orig_desc = str(e)
        exc_desc = _replace_names(orig_desc)
        if exc_desc == orig_desc:
            return e
        try:
            return exc_type(exc_desc)
        except TypeError:
            return e

    @staticmethod
    def _execute_spark_query(
        query: str,
        temp_views: t.Dict,
        spark_session: pyspark_sql.SparkSession,
        is_global: t.Optional[bool] = True,
    ) -> pyspark_sql.DataFrame:
        """Executes the query and cleans up temp views."""
        try:
            df = spark_session.sql(query)
            return df
        except Exception as e:
            _, _, exc_traceback = sys.exc_info()
            remapped = SQL._remap_exception(e, temp_views, is_global=bool(is_global))
            if remapped is e:
                raise
            raise remapped.with_traceback(exc_traceback) from None
        finally:
            # Ensure cleanup happens even if the query fails
            for view_name in temp_views.values():
                try:
                    if is_global:
                        spark_session.catalog.dropGlobalTempView(view_name)
                    else:
                        spark_session.catalog.dropTempView(view_name)
                except Exception as cleanup_err:
                    logger.debug(f"Failed to drop Spark temp view '{view_name}': {cleanup_err}")

    @staticmethod
    def _execute_duckdb_query(
        query: str,
        temp_views: t.Dict,
        duckdb_conn: duckdb.DuckDBPyConnection,
        on_sample_step_up: t.Optional[t.Callable[[int], None]] = None,
    ) -> pd.DataFrame:
        """Executes the query and cleans up temp views."""
        max_sample = 2**63 - 1
        try:
            try:
                return duckdb_conn.execute(query).df()
            except duckdb.InvalidInputException as e:
                # Reference: https://duckdb.org/docs/2.0/clients/python/data_ingestion#pandas-dataframes--object-columns
                if "Failed to cast value" not in str(e):
                    raise

                current_sample = int(
                    duckdb_conn.execute(
                        "SELECT current_setting('pandas_analyze_sample')"
                    ).fetchone()[0]
                )
                if current_sample >= max_sample:
                    raise

                next_baseline = min(max(current_sample, 1_000) * 10, max_sample)
                try:
                    duckdb_conn.execute(f"SET SESSION pandas_analyze_sample = {max_sample}")
                    return duckdb_conn.execute(query).df()
                finally:
                    try:
                        if on_sample_step_up is not None:
                            on_sample_step_up(next_baseline)
                        duckdb_conn.execute(f"SET SESSION pandas_analyze_sample = {next_baseline}")
                    except Exception as sample_err:
                        logger.debug(f"Failed to update pandas_analyze_sample baseline: {sample_err}")
        except Exception as e:
            _, _, exc_traceback = sys.exc_info()
            remapped = SQL._remap_exception(e, temp_views, is_global=False)
            if remapped is e:
                raise
            raise remapped.with_traceback(exc_traceback) from None
        finally:
            for view_name in temp_views.values():
                try:
                    duckdb_conn.unregister(view_name)
                except Exception as cleanup_err:
                    logger.debug(f"Failed to unregister DuckDB temp view '{view_name}': {cleanup_err}")

    def transform(
        self, df,
        query: str,
        source: EngineAdapter = None,
        spark_session: pyspark_sql.SparkSession = None,
        duckdb_conn: duckdb.DuckDBPyConnection = None,
        *args, **kwargs
    ):
        """
        Executes a SQL query against a DataFrame, allowing joins with other sources.

        Parameters
        ----------
        df: The primary input DataFrame, accessible as `DUAL` in the query.
        query: The SQL query to execute.
        source: An EngineAdapter for fetching data from other tables mentioned in the query.
        spark_session: (Optional) An active SparkSession. If not provided, one will be
                       retrieved from the global SQLContextManager.
        """
        df = super().transform(df, *args, **kwargs)

        if isinstance(df, pyspark_sql.DataFrame):
            # The dependency injection pattern: use provided session or get the global one.
            spark = spark_session or SQLContextManager.get_instance().get_spark_session()
            spark_query, temp_views = self.__class__._prepare_spark_query(df, query, spark, source, **kwargs)
            df = self.__class__._execute_spark_query(spark_query, temp_views, spark)
        elif isinstance(df, pd.DataFrame):
            owns_conn = duckdb_conn is None
            conn = duckdb_conn or SQLContextManager.get_instance().get_duckdb_conn()
            try:
                with self._duckdb_sample_lock:
                    sample_baseline = self._duckdb_analyze_sample
                if sample_baseline is not None:
                    conn.execute(f"SET SESSION pandas_analyze_sample = {sample_baseline}")

                def _record_sample_baseline(new_baseline: int) -> None:
                    with self._duckdb_sample_lock:
                        if self._duckdb_analyze_sample is None or new_baseline > self._duckdb_analyze_sample:
                            self._duckdb_analyze_sample = new_baseline

                duckdb_query, temp_views = self.__class__._prepare_duckdb_query(df, query, conn, source, **kwargs)
                df = self.__class__._execute_duckdb_query(
                    duckdb_query,
                    temp_views,
                    conn,
                    on_sample_step_up=_record_sample_baseline,
                )
            finally:
                if owns_conn:
                    try:
                        conn.close()
                    except Exception as cleanup_err:
                        logger.debug(f"Failed to close DuckDB cursor: {cleanup_err}")
        else:
            raise UnsupportedDataFrameError(f"DataFrame type `{type(df).__name__}` not supported.")

        return df


class Select(AbstractTransformerDecorator):
    def transform(self, 
                  df, 
                  exclude_fields: t.Optional[t.List[str]] = None,
                  include_fields: t.Optional[t.List[str]] = None,
                  rename_fields: t.Optional[t.Dict[str, str]] = None,
                  *args, **kwargs):
        """
        Parameters
        ----------
        df: A data frame.
        exclude_fields: list of columns to exclude.
        include_fields: list of columns to include. Defaults to all if not provided.
        rename_fields: a dict of existing column names and corresponding desired column names.
        """
        df = super().transform(df, *args, **kwargs)

        exclude_fields = exclude_fields or []
        include_fields = include_fields or []
        rename_fields = rename_fields or {}

        if isinstance(df, pyspark_sql.DataFrame):
            if exclude_fields:
                df = df.drop(*exclude_fields)
            if include_fields:
                spark_col_map = {c.lower(): c for c in df.columns}
                resolved_include = [spark_col_map.get(c.lower(), c) for c in include_fields]
                df = df.select(*[_spark_col(c) for c in resolved_include])
            if rename_fields:
                rename_lookup = {k.lower(): v for k, v in rename_fields.items()}
                df = df.select([_spark_col(c).alias(rename_lookup.get(c.lower(), c)) for c in df.columns])
        elif isinstance(df, pd.DataFrame):
            col_map = case_insensitive_column_name_mapping(df)
            if exclude_fields:
                drop_cols = [col_map[c] for c in exclude_fields if c in col_map]
                if drop_cols:
                    df = df.drop(columns=drop_cols)
            if include_fields:
                df = df[[col_map[c] for c in include_fields]].copy()
            if rename_fields:
                df = df.rename(columns={col_map[k]: v for k, v in rename_fields.items() if k in col_map})
        else:
            raise UnsupportedDataFrameError(f"DataFrame type `{type(df).__name__}` not supported.")

        return df
    

class Copy(AbstractTransformerDecorator):
    def transform(self, df, field_mapping: t.Optional[t.Dict[str, str]] = None, *args, **kwargs):
        """
        Parameters
        ----------
        df: A data frame.
        field_mapping: a dict of new column names and corresponding copied column names.
        """
        df = super().transform(df, *args, **kwargs)

        if not field_mapping:
            return df

        if isinstance(df, pyspark_sql.DataFrame):
            df = df.withColumns({k: _spark_col(v) for k, v in field_mapping.items()})
        elif isinstance(df, pd.DataFrame):
            col_map = case_insensitive_column_name_mapping(df)
            copied_cols = {new_col: df[col_map[old_col]].copy() for new_col, old_col in field_mapping.items()}
            df = df.copy()
            for new_col, series in copied_cols.items():
                df = _assign_pandas_column(df, new_col, series)
        else:
            raise UnsupportedDataFrameError(f"DataFrame type `{type(df).__name__}` not supported.")

        return df
    

class Literal(AbstractTransformerDecorator):
    def transform(self,
                  df,
                  as_column: str,
                  data_type: str, data_type_params: t.Optional[t.List[t.Any]] = None,
                  default_value: t.Optional[t.Any] = None,
                  *args, **kwargs):
        df = super().transform(df, *args, **kwargs)

        if isinstance(df, pyspark_sql.DataFrame):
            df = df.withColumn(as_column, self.build_spark_instance(data_type, data_type_params, default_value))
        elif isinstance(df, pd.DataFrame):
            df = df.copy()
            if isinstance(default_value, (list, dict, tuple, set, np.ndarray)):
                col_values = pd.Series(
                    [copy.deepcopy(default_value) for _ in range(len(df))],
                    index=df.index,
                    dtype=object,
                )
            else:
                col_values = default_value
            df = _assign_pandas_column(df, as_column, col_values)
            df[as_column] = cast_pandas(df, as_column, data_type)
        else:
            raise UnsupportedDataFrameError(f"DataFrame type `{type(df).__name__}` not supported.")

        return df
    
    @staticmethod
    def build_spark_instance(data_type: str, data_type_params: t.Optional[t.List[t.Any]] = None,
                       default_value: t.Optional[t.Any] = None):
        data_type_params = list(data_type_params) if data_type_params else []
        params = extract_params(data_type)
        if params:
            data_type_params = params
        base_type = extract_name_wo_params(data_type)
        base_type_lower = base_type.lower()
        if base_type_lower.startswith("array"):
            if len(data_type_params) > 0:
                element_dtype = data_type_params[0]
            else:
                raise InvalidParameterError("Data type of array element not found in `data_type_params`")
            
            ddl = get_spark_data_type("array", [element_dtype])
            if default_value is None:
                return lit(None).cast(ddl)
            if len(default_value) == 0:
                return array().cast(ddl)
            element_exprs = [Literal.build_spark_instance(element_dtype, None, element_value) for element_value in default_value]
            return array(element_exprs).cast(ddl)
        elif base_type_lower.startswith("map"):
            if len(data_type_params) > 0:
                key_dtype = data_type_params[0]
            else:
                raise InvalidParameterError("Data type of key and value not found in `data_type_params`")
            if len(data_type_params) > 1:
                value_dtype = data_type_params[1]
            else:
                raise InvalidParameterError("Data type of value not found in `data_type_params`")
            
            ddl = get_spark_data_type("map", [key_dtype, value_dtype])
            if default_value is None:
                return lit(None).cast(ddl)
            if len(default_value) == 0:
                return create_map().cast(ddl)
            map_exprs = []
            for k, v in default_value.items():
                default_key_value = Literal.build_spark_instance(key_dtype, None, k)
                default_val_value = Literal.build_spark_instance(value_dtype, None, v)
                map_exprs.extend([default_key_value, default_val_value])
            return create_map(*map_exprs).cast(ddl)
        elif base_type_lower.startswith("struct"):
            if len(data_type_params) == 0:
                raise InvalidParameterError("Struct fields not found in `data_type_params`")

            ddl = get_spark_data_type("struct", data_type_params)
            if default_value is None:
                return lit(None).cast(ddl)
            struct_exprs = []
            for idx, field in enumerate(ddl.fields):
                if isinstance(default_value, dict):
                    field_val = default_value.get(field.name)
                elif isinstance(default_value, (list, tuple)) and idx < len(default_value):
                    field_val = default_value[idx]
                else:
                    field_val = None
                field_expr = Literal.build_spark_instance(field.dataType.simpleString(), None, field_val).alias(field.name)
                struct_exprs.append(field_expr)
            return struct(*struct_exprs).cast(ddl)
        else:
            ddl = get_spark_data_type(base_type, data_type_params)
            return lit(default_value).cast(ddl)


class CurrentTimestamp(AbstractTransformerDecorator):
    def transform(self, df, as_column: str, *args, **kwargs):
        df = super().transform(df, *args, **kwargs)

        if isinstance(df, pyspark_sql.DataFrame):
            df = df.withColumn(as_column, current_timestamp())
        elif isinstance(df, pd.DataFrame):
            df = _assign_pandas_column(df.copy(), as_column, pd.Timestamp.now())
        else:
            raise UnsupportedDataFrameError(f"DataFrame type `{type(df).__name__}` not supported.")

        return df


def _assign_pandas_column(df: pd.DataFrame, target_col: str, value: t.Any) -> pd.DataFrame:
    target_lower = target_col.lower()
    matching = [c for c in df.columns if str(c).lower() == target_lower]
    if matching:
        if target_col in matching:
            other_cols = [c for c in matching if c != target_col]
            if other_cols:
                df = df.drop(columns=other_cols)
        else:
            first = matching[0]
            other_cols = [c for c in matching[1:] if c != first]
            if other_cols:
                df = df.drop(columns=other_cols)
            df = df.rename(columns={first: target_col})
    df[target_col] = value
    return df


def _spark_col(name: str):
    escaped = name.replace("`", "``")
    return col(f"`{escaped}`")