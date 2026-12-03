import threading
import unittest
from unittest.mock import MagicMock, patch

import duckdb
import numpy as np
import pandas as pd
import pyspark.sql as pyspark_sql
from pyspark.sql.utils import CapturedException
from sqlglot import Dialect, Dialects, exp, parse_one
from sqlmesh.core.engine_adapter.duckdb import DuckDBEngineAdapter
from sqlmesh.utils.connection_pool import SingletonConnectionPool, ThreadLocalConnectionPool

from core.engine_adapter.fake import FakeEngineAdapter
from core.engine_adapter.fs import FileSystemEngineAdapter
from core.engine_adapter.iceberg import IcebergEngineAdapter
from core.engine_adapter.kafka import KafkaEngineAdapter
from core.engine_adapter.mixins import EngineAdapterMixin, FetchBatchMixin
from core.engine_adapter.mssql import MSSQLEngineAdapter
from core.engine_adapter.postgres import PostgresEngineAdapter
from engines.kafka.request_parser import KafkaRequestParser
from transformers.sql import Copy, CurrentTimestamp, Literal, SQL, Select
from utils.dataset import get_spark_data_type
from utils.errors import InvalidParameterError


class DuckDBTestAdapter(FetchBatchMixin, EngineAdapterMixin, DuckDBEngineAdapter):
    """DuckDB adapter equipped with Lumigen's EngineAdapterMixin and FetchBatchMixin."""


class MultiArgError(Exception):
    def __init__(self, msg: str, code: int):
        super().__init__(msg)
        self.code = code


class TestSQLParseAndValidate(unittest.TestCase):
    def test_valid_queries(self):
        valid = [
            "SELECT * FROM DUAL",
            "SELECT * FROM DUAL;",
            "SELECT id FROM DUAL UNION ALL SELECT id FROM users",
            "WITH cte AS (SELECT id FROM DUAL) SELECT * FROM cte",
        ]
        for query in valid:
            with self.subTest(query=query):
                res = SQL.parse_and_validate_query(query, source=None)
                self.assertIsInstance(res, exp.Query)

    def test_empty_whitespace_comment_queries_raise_invalid_parameter(self):
        for query in ["", "   ", "-- comment only"]:
            with self.subTest(query=query):
                with self.assertRaises(InvalidParameterError):
                    SQL.parse_and_validate_query(query, source=None)

    def test_multi_statement_block_rejected(self):
        with self.assertRaises(InvalidParameterError):
            SQL.parse_and_validate_query("SELECT * FROM DUAL; SELECT 1", source=None)

    def test_cte_shadowing_dual_rejected(self):
        with self.assertRaises(InvalidParameterError):
            SQL.parse_and_validate_query(
                "WITH dual AS (SELECT * FROM users) SELECT * FROM dual",
                source=None,
            )

    def test_catalog_qualified_dual_without_bare_dual_rejected(self):
        with self.assertRaises(InvalidParameterError):
            SQL.parse_and_validate_query("SELECT * FROM mycat.mydb.DUAL", source=None)

    def test_unregistered_dialect_fallback_does_not_raise_value_error(self):
        fake_src = FakeEngineAdapter(lambda: None)
        with self.assertRaises(InvalidParameterError):
            SQL.parse_and_validate_query("DELETE FROM DUAL", source=fake_src)

    def test_token_error_unclosed_string_raises_invalid_parameter(self):
        with self.assertRaises(InvalidParameterError):
            SQL.parse_and_validate_query("SELECT 'unclosed FROM DUAL", source=None)

    def test_src_tbl_exists_block_does_not_raise_type_error(self):
        with patch("transformers.sql.JobSourceRelatedFields.get_source_path", return_value="other_tbl") as mock_get:
            res = SQL.parse_and_validate_query(
                "SELECT * FROM DUAL JOIN users ON DUAL.id = users.id JOIN items ON DUAL.id = items.id",
                source=None,
                source_table="other_tbl",
            )
        self.assertIsInstance(res, exp.Select)
        mock_get.assert_called_once_with()

    def test_token_error_falls_back_to_source_dialect(self):
        pg = PostgresEngineAdapter(lambda: None)
        res_pg = SQL.parse_and_validate_query(
            "SELECT $$it's ok$$ AS s FROM DUAL",
            source=pg,
            engine_dialect=Dialects.SPARK,
        )
        self.assertIsInstance(res_pg, exp.Select)

        mssql = MSSQLEngineAdapter(lambda: None)
        res_mssql = SQL.parse_and_validate_query(
            "SELECT 'a' AS [s] FROM DUAL",
            source=mssql,
            engine_dialect=Dialects.SPARK,
        )
        self.assertIsInstance(res_mssql, exp.Select)


class TestSQLRewritingAndAdapters(unittest.TestCase):
    def setUp(self):
        self.conn = duckdb.connect()
        self.conn.execute(
            "CREATE TABLE users AS "
            "SELECT 1 AS id, 'admin' AS role UNION ALL "
            "SELECT 2 AS id, 'user' AS role"
        )
        self.conn.execute(
            "CREATE TABLE items AS "
            "SELECT 1 AS id, {'k': 'hello'} AS meta"
        )
        self.src = DuckDBTestAdapter(lambda: self.conn)

    def tearDown(self):
        self.conn.close()

    def test_repeated_table_filtered_and_unfiltered_disables_pushdown(self):
        df = pd.DataFrame({"id": [1], "mgr_id": [2]})
        q_filtered_first = (
            "SELECT d.id, u1.role AS r1, u2.role AS r2 "
            "FROM DUAL d "
            "JOIN users u1 ON d.id = u1.id AND u1.role = 'admin' "
            "JOIN users u2 ON d.mgr_id = u2.id"
        )
        q_unfiltered_first = (
            "SELECT d.id, u2.role AS r2, u1.role AS r1 "
            "FROM DUAL d "
            "JOIN users u2 ON d.mgr_id = u2.id "
            "JOIN users u1 ON d.id = u1.id AND u1.role = 'admin'"
        )
        r1 = SQL().transform(df, query=q_filtered_first, source=self.src, duckdb_conn=self.conn)
        r2 = SQL().transform(df, query=q_unfiltered_first, source=self.src, duckdb_conn=self.conn)
        self.assertEqual(r1.to_dict("records"), [{"id": 1, "r1": "admin", "r2": "user"}])
        self.assertEqual(r2.to_dict("records"), [{"id": 1, "r2": "user", "r1": "admin"}])

    def test_repeated_table_conflicting_vs_identical_predicates(self):
        select_conflict = parse_one(
            "SELECT * FROM DUAL d "
            "JOIN users u1 ON d.id = u1.id AND u1.role = 'admin' "
            "JOIN users u2 ON d.id = u2.id AND u2.role = 'user'",
            dialect=Dialects.DUCKDB,
            into=exp.Select,
        )
        _, fetch_conflict = SQL._rewrite_query_using_temp_views(select_conflict, self.src, is_global_temp=False)
        where_exp = fetch_conflict["users"].args.get("where")
        self.assertIsNotNone(where_exp)
        self.assertEqual(where_exp.this.sql(dialect=Dialects.DUCKDB), "(role = 'admin') OR (role = 'user')")

        select_same = parse_one(
            "SELECT * FROM DUAL d "
            "JOIN users u1 ON d.id = u1.id AND u1.role = 'admin' "
            "JOIN users u2 ON d.id = u2.id AND u2.role = 'admin'",
            dialect=Dialects.DUCKDB,
            into=exp.Select,
        )
        _, fetch_same = SQL._rewrite_query_using_temp_views(select_same, self.src, is_global_temp=False)
        self.assertEqual(fetch_same["users"].args.get("where").this.sql(dialect=Dialects.DUCKDB), "role = 'admin'")

    def test_repeated_table_or_merge_compound_and_cap(self):
        self.conn.execute("INSERT INTO users VALUES (3, 'guest')")
        df = pd.DataFrame({"id1": [1], "id2": [2]})
        q_compound = (
            "SELECT u1.role AS r1, u2.role AS r2 "
            "FROM DUAL d "
            "JOIN users u1 ON d.id1 = u1.id AND u1.role = 'admin' AND u1.id = 1 "
            "JOIN users u2 ON d.id2 = u2.id AND u2.role = 'user'"
        )
        res = SQL().transform(df, query=q_compound, source=self.src, duckdb_conn=self.conn)
        self.assertEqual(res.to_dict("records"), [{"r1": "admin", "r2": "user"}])

        # Exceeding _MAX_MERGED_PREDICATES falls back to unfiltered fetch
        joins = " ".join(
            f"JOIN users u{i} ON d.id = u{i}.id AND u{i}.id = {i}"
            for i in range(SQL._MAX_MERGED_PREDICATES + 1)
        )
        select_many = parse_one(f"SELECT d.id FROM DUAL d {joins}", dialect=Dialects.DUCKDB, into=exp.Select)
        _, fetch_many = SQL._rewrite_query_using_temp_views(select_many, self.src, is_global_temp=False)
        self.assertIsNone(fetch_many["users"].args.get("where"))

    def test_source_none_joins_local_table_without_keyerror(self):
        df = pd.DataFrame({"id": [1, 2], "val": ["a", "b"]})
        res = SQL().transform(
            df,
            query="SELECT DUAL.id, DUAL.val, users.role FROM DUAL JOIN users ON DUAL.id = users.id ORDER BY DUAL.id",
            source=None,
            duckdb_conn=self.conn,
        )
        self.assertEqual(
            res.to_dict("records"),
            [{"id": 1, "val": "a", "role": "admin"}, {"id": 2, "val": "b", "role": "user"}],
        )

    def test_three_part_catalog_passes_catalog_arg_to_get_qualified_table_name(self):
        mock_src = MagicMock()
        mock_src.dialect = "postgres"
        mock_src.get_qualified_table_name.return_value = "cat.db.tbl"
        select_exp = parse_one(
            "SELECT * FROM DUAL JOIN cat.db.tbl ON DUAL.id = cat.db.tbl.id",
            dialect=Dialects.SPARK,
            into=exp.Select,
        )
        SQL._rewrite_query_using_temp_views(select_exp, mock_src, is_global_temp=False)
        mock_src.get_qualified_table_name.assert_called_once_with("tbl", "db", "cat")

    def test_query_builder_mixin_adapters_build_query(self):
        kafka_src = KafkaEngineAdapter(lambda: None)
        for topic_ref, expected_topic in [
            ("my_topic", "my_topic"),
            ("`my-topic`", "my-topic"),
            ("events.orders", "events.orders"),
        ]:
            with self.subTest(topic=topic_ref):
                ast = parse_one(
                    f"SELECT * FROM DUAL JOIN {topic_ref} ON DUAL.key = {topic_ref}.key",
                    dialect=Dialects.SPARK,
                    into=exp.Select,
                )
                _, fetch_map = SQL._rewrite_query_using_temp_views(ast, kafka_src, is_global_temp=False)
                fetch_req = fetch_map[expected_topic]
                self.assertIsInstance(fetch_req, str)
                parsed = KafkaRequestParser.parse(fetch_req)
                self.assertEqual(parsed.consume.topics, [expected_topic])

        fs_src = FileSystemEngineAdapter(lambda: None, file_options={"format": "parquet"})
        ast_fs = parse_one(
            "SELECT * FROM DUAL JOIN `/data/lookup.parquet` ON DUAL.id = `/data/lookup.parquet`.id",
            dialect=Dialects.SPARK,
            into=exp.Select,
        )
        _, fetch_fs = SQL._rewrite_query_using_temp_views(ast_fs, fs_src, is_global_temp=False)
        self.assertIn('"file_pattern": "/data/lookup.parquet"', fetch_fs["/data/lookup.parquet"])

    def test_iceberg_adapter_direct_import_registers_dialect(self):
        self.assertIsNotNone(Dialect.get("iceberg"))
        ic_src = IcebergEngineAdapter(lambda: None)
        ast = SQL.parse_and_validate_query(
            "SELECT * FROM DUAL JOIN ns.tbl ON DUAL.id = tbl.id",
            source=ic_src,
        )
        _, fetch_map = SQL._rewrite_query_using_temp_views(ast, ic_src, is_global_temp=False)
        self.assertIsInstance(fetch_map["ns.tbl"], exp.Select)


class TestSQLColumnsAndStructs(unittest.TestCase):
    def setUp(self):
        self.conn = duckdb.connect()
        self.conn.execute("CREATE TABLE items AS SELECT 1 AS id, {'k': 'hello'} AS meta")
        self.conn.execute("CREATE SCHEMA IF NOT EXISTS db")
        self.conn.execute("CREATE TABLE db.items AS SELECT 1 AS id, {'k': 'world'} AS meta")
        self.src = DuckDBTestAdapter(lambda: self.conn)

    def tearDown(self):
        self.conn.close()

    def test_case_mismatched_alias_works_and_stays_untouched(self):
        df = pd.DataFrame({"id": [1, 2]})
        ast = parse_one("SELECT d.id FROM DUAL AS D", dialect=Dialects.SPARK, into=exp.Select)
        SQL._rewrite_query_using_temp_views(ast, source=None, is_global_temp=False)
        self.assertIn("d.id", ast.sql(dialect=Dialects.SPARK))

        res = SQL().transform(df, query="SELECT d.id FROM DUAL AS D", duckdb_conn=self.conn)
        self.assertEqual(res.to_dict("records"), [{"id": 1}, {"id": 2}])

    def test_unqualified_column_with_alias_stays_unqualified(self):
        ast = parse_one("SELECT id FROM DUAL AS D", dialect=Dialects.SPARK, into=exp.Select)
        SQL._rewrite_query_using_temp_views(ast, source=None, is_global_temp=False)
        sql_out = ast.sql(dialect=Dialects.SPARK)
        self.assertTrue(sql_out.startswith("SELECT id FROM "))

    def test_self_join_unaliased_dual_with_case_mismatched_alias(self):
        df = pd.DataFrame({"id": [1, 2]})
        res = SQL().transform(
            df,
            query="SELECT DUAL.id AS id1, d2.id AS id2 FROM DUAL JOIN DUAL AS D2 ON DUAL.id = d2.id + 1",
            source=self.src,
            duckdb_conn=self.conn,
        )
        self.assertEqual(res.to_dict("records"), [{"id1": 2, "id2": 1}])

    def test_nested_struct_paths_and_qualified_stars(self):
        df_nested = pd.DataFrame(
            {"id": [1], "meta": [{"k": "v1"}], "a": [{"b": {"c": {"d": 99}}}]}
        )

        # DUAL.meta.k (3-part), DUAL.a.b.c (4-part), DUAL.a.b.c.d (5-part)
        r1 = SQL().transform(df_nested, query="SELECT DUAL.meta.k AS k FROM DUAL", duckdb_conn=self.conn)
        self.assertEqual(r1.to_dict("records"), [{"k": "v1"}])

        r2 = SQL().transform(df_nested, query="SELECT DUAL.a.b.c.d AS d FROM DUAL", duckdb_conn=self.conn)
        self.assertEqual(r2.to_dict("records"), [{"d": 99}])

        # Alias case-mismatch on 3-part and 4-part struct paths
        r3 = SQL().transform(df_nested, query="SELECT d.meta.k AS k, d.a.b.c.d AS dv FROM DUAL AS D", duckdb_conn=self.conn)
        self.assertEqual(r3.to_dict("records"), [{"k": "v1", "dv": 99}])

        # 2-part and 3-part joined tables with structs
        r4 = SQL().transform(
            df_nested,
            query="SELECT items.meta.k AS ik FROM DUAL JOIN items ON DUAL.id = items.id",
            source=self.src,
            duckdb_conn=self.conn,
        )
        self.assertEqual(r4.to_dict("records"), [{"ik": "hello"}])

        r5 = SQL().transform(
            df_nested,
            query="SELECT db.items.meta.k AS dk FROM DUAL JOIN db.items ON DUAL.id = db.items.id",
            source=self.src,
            duckdb_conn=self.conn,
        )
        self.assertEqual(r5.to_dict("records"), [{"dk": "world"}])

        # Qualified stars: DUAL.*, d.*, db.items.*
        r_star = SQL().transform(
            pd.DataFrame({"id": [1]}),
            query="SELECT DUAL.*, db.items.* FROM DUAL JOIN db.items ON DUAL.id = db.items.id",
            source=self.src,
            duckdb_conn=self.conn,
        )
        self.assertEqual(len(r_star), 1)

        r_alias_star = SQL().transform(
            pd.DataFrame({"id": [1]}),
            query="SELECT d.* FROM DUAL AS D",
            duckdb_conn=self.conn,
        )
        self.assertEqual(r_alias_star.to_dict("records"), [{"id": 1}])


class TestSQLFetchCleanupConcurrencyErrors(unittest.TestCase):
    def test_safe_fetch_class_and_instance_no_redundant_retry(self):
        calls = []

        def fail_once_or_always(q):
            calls.append(q.sql() if isinstance(q, exp.Expression) else q)
            raise RuntimeError("boom")

        # Class and instance invocation without WHERE -> 1 call only
        with self.assertRaises(RuntimeError):
            SQL._safe_fetch(fail_once_or_always, exp.select("*").from_("users"))
        self.assertEqual(len(calls), 1)

        calls.clear()
        with self.assertRaises(RuntimeError):
            SQL()._safe_fetch(fail_once_or_always, exp.select("*").from_("users"))
        self.assertEqual(len(calls), 1)

        # With WHERE -> retries without WHERE and logs a warning
        calls.clear()

        def fail_if_where(q):
            calls.append(q.sql())
            if q.args.get("where") is not None:
                raise RuntimeError("unsupported predicate")
            return "ok"

        with self.assertLogs("transformers.sql", level="WARNING") as log_ctx:
            res = SQL()._safe_fetch(fail_if_where, exp.select("*").from_("users").where("id = 1"))
        self.assertEqual(res, "ok")
        self.assertEqual(len(calls), 2)
        self.assertNotIn("WHERE", calls[1])
        self.assertTrue(any("retrying fetch without WHERE" in m for m in log_ctx.output))

    def test_safe_fetch_skips_retry_on_non_predicate_errors(self):
        non_predicate_errors = [
            TimeoutError("read timed out"),
            MemoryError("oom"),
            ConnectionError("connection refused"),
            RuntimeError("Query timed out after 30s"),
            RuntimeError("Permission denied for table users"),
            RuntimeError("Table does not exist: users"),
            RuntimeError("relation users does not exist"),
        ]
        for err in non_predicate_errors:
            with self.subTest(err=err):
                calls = []

                def _fail(q, _err=err):
                    calls.append(q)
                    raise _err

                with self.assertRaises(type(err)):
                    SQL._safe_fetch(_fail, exp.select("*").from_("users").where("id = 1"))
                self.assertEqual(len(calls), 1)

        # Column / function errors still trigger fallback retry
        for msg in ["Unsupported function foo", "Referenced column 'x' does not exist"]:
            with self.subTest(msg=msg):
                calls = []

                def _fail_once(q, _msg=msg):
                    calls.append(q)
                    if len(calls) == 1:
                        raise RuntimeError(_msg)
                    return "ok"

                with self.assertLogs("transformers.sql", level="WARNING"):
                    self.assertEqual(SQL._safe_fetch(_fail_once, exp.select("*").from_("users").where("x = 1")), "ok")
                self.assertEqual(len(calls), 2)

    def test_source_limit_closes_generator_and_handles_empty_iterator(self):
        conn = duckdb.connect()
        try:
            closed = False
            empty_df = pd.DataFrame({"id": pd.Series(dtype="int64")})
            chunk_df = pd.DataFrame({"id": [1]})

            def batch_gen_with_row(_q, _limit):
                nonlocal closed
                try:
                    yield chunk_df
                finally:
                    closed = True

            mock_src = MagicMock()
            mock_src.dialect = "duckdb"
            mock_src.get_qualified_table_name.return_value = "users"
            mock_src.fetch_batch_df.side_effect = batch_gen_with_row

            df_in = pd.DataFrame({"id": [1]})
            q_str, views = SQL._prepare_duckdb_query(
                df_in,
                "SELECT * FROM DUAL JOIN users ON DUAL.id = users.id",
                conn,
                mock_src,
                source_limit=1,
            )
            self.assertTrue(closed)
            for v in views.values():
                conn.unregister(v)

            # Empty generator falls back to fetchdf instead of StopIteration
            empty_closed = False

            def empty_batch_gen(_q, _limit):
                nonlocal empty_closed
                try:
                    if False:
                        yield chunk_df
                finally:
                    empty_closed = True

            mock_src.fetch_batch_df.side_effect = empty_batch_gen
            mock_src.fetchdf.return_value = empty_df
            q_str, views = SQL._prepare_duckdb_query(
                df_in,
                "SELECT * FROM DUAL JOIN users ON DUAL.id = users.id",
                conn,
                mock_src,
                source_limit=1,
            )
            self.assertTrue(empty_closed)
            mock_src.fetchdf.assert_called_once()
            for v in views.values():
                conn.unregister(v)
        finally:
            conn.close()

    def test_partial_failure_cleans_up_temp_views_duckdb_and_spark(self):
        conn = duckdb.connect()
        try:
            src = DuckDBTestAdapter(lambda: conn)
            df = pd.DataFrame({"id": [1]})
            before = conn.execute("SHOW ALL TABLES").fetchall()
            with self.assertRaises(Exception):
                SQL().transform(
                    df,
                    query="SELECT * FROM DUAL JOIN missing_tbl ON DUAL.id = missing_tbl.id",
                    source=src,
                    duckdb_conn=conn,
                )
            after = conn.execute("SHOW ALL TABLES").fetchall()
            self.assertEqual(len(after), len(before))

            # Mid-registration failure in DuckDB unregisters already-registered view
            conn.execute("CREATE TABLE t_ok AS SELECT 1 AS id")
            orig_register = conn.register

            class FailSecondRegisterConn:
                def __init__(self, inner):
                    self._inner = inner
                    self._count = 0

                def __getattr__(self, item):
                    return getattr(self._inner, item)

                def register(self, name, obj):
                    self._count += 1
                    if self._count == 2:
                        raise RuntimeError("register failed")
                    return orig_register(name, obj)

            with self.assertRaises(RuntimeError):
                SQL._prepare_duckdb_query(
                    df,
                    "SELECT * FROM DUAL JOIN t_ok ON DUAL.id = t_ok.id",
                    FailSecondRegisterConn(conn),
                    src,
                )
            self.assertEqual(len(conn.execute("SHOW ALL TABLES").fetchall()), len(before) + 1)
        finally:
            conn.close()

        # Mocked Spark remote fetch failure leaves no temp views
        mock_spark = MagicMock()
        mock_df = MagicMock()
        mock_src = MagicMock()
        mock_src.dialect = "spark"
        mock_src.get_qualified_table_name.return_value = "missing_tbl"
        mock_src.fetch_pyspark_df.side_effect = RuntimeError("fetch failed")
        with self.assertRaises(Exception):
            SQL._prepare_spark_query(
                mock_df,
                "SELECT * FROM DUAL JOIN missing_tbl ON DUAL.id = missing_tbl.id",
                mock_spark,
                mock_src,
            )
        mock_df.createOrReplaceGlobalTempView.assert_not_called()
        mock_spark.catalog.dropGlobalTempView.assert_not_called()

        # Mocked Spark mid-registration failure drops already-registered views
        mock_src.fetch_pyspark_df.side_effect = None
        remote_df = MagicMock()
        remote_df.createOrReplaceGlobalTempView.side_effect = RuntimeError("register failed")
        mock_src.fetch_pyspark_df.return_value = remote_df
        with self.assertRaises(RuntimeError):
            SQL._prepare_spark_query(
                mock_df,
                "SELECT * FROM DUAL JOIN missing_tbl ON DUAL.id = missing_tbl.id",
                mock_spark,
                mock_src,
            )
        mock_df.createOrReplaceGlobalTempView.assert_called_once()
        created_view = mock_df.createOrReplaceGlobalTempView.call_args[0][0]
        mock_spark.catalog.dropGlobalTempView.assert_called_once_with(created_view)

    def test_parallel_fetch_thread_local_pool_and_sequential_singleton_pool(self):
        conn = duckdb.connect()
        try:
            df = pd.DataFrame({"id": [1]})
            barrier = threading.Barrier(2, timeout=2.0)
            thread_ids = []
            closed_threads = []

            tl_pool = MagicMock(spec=ThreadLocalConnectionPool)
            tl_pool.close.side_effect = lambda: closed_threads.append(threading.get_ident())

            tl_src = MagicMock()
            tl_src.dialect = "duckdb"
            tl_src._connection_pool = tl_pool
            tl_src.get_qualified_table_name.side_effect = lambda name, *_: name

            def _parallel_fetch(q):
                thread_ids.append(threading.get_ident())
                barrier.wait()
                tbl_name = q.find(exp.Table).name
                return pd.DataFrame({"id": [1], "src": [tbl_name]})

            tl_src.fetchdf.side_effect = _parallel_fetch

            res = SQL().transform(
                df,
                query="SELECT DUAL.id, t1.src AS s1, t2.src AS s2 "
                      "FROM DUAL JOIN t1 ON DUAL.id = t1.id JOIN t2 ON DUAL.id = t2.id",
                source=tl_src,
                duckdb_conn=conn,
            )
            self.assertEqual(res.to_dict("records"), [{"id": 1, "s1": "t1", "s2": "t2"}])
            self.assertEqual(len(set(thread_ids)), 2)
            self.assertEqual(len(closed_threads), 2)

            # Error in one worker thread propagates cleanly and closes worker connections
            closed_threads.clear()

            def _fail_one(q):
                if q.find(exp.Table).name == "t2":
                    raise RuntimeError("t2 failed")
                return pd.DataFrame({"id": [1], "src": ["t1"]})

            tl_src.fetchdf.side_effect = _fail_one
            with self.assertRaises(Exception) as err_ctx:
                SQL().transform(
                    df,
                    query="SELECT DUAL.id FROM DUAL JOIN t1 ON DUAL.id = t1.id JOIN t2 ON DUAL.id = t2.id",
                    source=tl_src,
                    duckdb_conn=conn,
                )
            self.assertIn("Failed to fetch data from t2", str(err_ctx.exception))
            self.assertEqual(len(closed_threads), 2)

            # SingletonConnectionPool runs sequentially on calling thread
            seq_threads = []
            singleton_src = MagicMock()
            singleton_src.dialect = "duckdb"
            singleton_src._connection_pool = MagicMock(spec=SingletonConnectionPool)
            singleton_src.get_qualified_table_name.side_effect = lambda name, *_: name
            singleton_src.fetchdf.side_effect = lambda q: (
                seq_threads.append(threading.get_ident()) or pd.DataFrame({"id": [1]})
            )
            SQL().transform(
                df,
                query="SELECT DUAL.id FROM DUAL JOIN t1 ON DUAL.id = t1.id JOIN t2 ON DUAL.id = t2.id",
                source=singleton_src,
                duckdb_conn=conn,
            )
            self.assertEqual(seq_threads, [threading.get_ident(), threading.get_ident()])
        finally:
            conn.close()

    def test_transform_closes_owned_duckdb_cursor_only(self):
        df = pd.DataFrame({"id": [1, 2]})
        caller_conn = duckdb.connect()
        try:
            SQL().transform(df, query="SELECT * FROM DUAL", duckdb_conn=caller_conn)
            # Caller connection must still be usable
            self.assertEqual(caller_conn.execute("SELECT 1").fetchone(), (1,))
        finally:
            caller_conn.close()

        root = duckdb.connect()
        try:
            owned_cursor = root.cursor()
            closed_flag = False
            orig_close = owned_cursor.close

            class TrackedCursor:
                def __getattr__(self, item):
                    return getattr(owned_cursor, item)

                def close(self):
                    nonlocal closed_flag
                    closed_flag = True
                    return orig_close()

            tracked = TrackedCursor()
            mock_mgr = MagicMock()
            mock_mgr.get_duckdb_conn.return_value = tracked
            with patch("transformers.sql.SQLContextManager.get_instance", return_value=mock_mgr):
                res = SQL().transform(df, query="SELECT * FROM DUAL")
            self.assertEqual(len(res), 2)
            self.assertTrue(closed_flag)
        finally:
            root.close()

    def test_duckdb_session_sample_per_instance_isolation(self):
        root = duckdb.connect()
        try:
            c1 = root.cursor()
            c2 = root.cursor()
            c_next = root.cursor()
            c_other = root.cursor()
            df_in = pd.DataFrame({"x": [1, 2]})

            class FailOnceCursor:
                def __init__(self, inner):
                    self._inner = inner
                    self._failed = False

                def __getattr__(self, item):
                    return getattr(self._inner, item)

                def execute(self, sql, *args, **kwargs):
                    if not self._failed and "SELECT" in sql and "current_setting" not in sql:
                        self._failed = True
                        raise duckdb.InvalidInputException("Failed to cast value: mock narrow sample")
                    return self._inner.execute(sql, *args, **kwargs)

            sql_a = SQL()
            sql_b = SQL()
            wrapped_c1 = FailOnceCursor(c1)
            res = sql_a.transform(df_in, query="SELECT x FROM DUAL", duckdb_conn=wrapped_c1)
            self.assertEqual(len(res), 2)

            # c1 stepped up to 10_000 on sql_a, while sibling c2 & GLOBAL remain untouched at 1_000
            self.assertEqual(c1.execute("SELECT current_setting('pandas_analyze_sample')").fetchone(), (10_000,))
            self.assertEqual(c2.execute("SELECT current_setting('pandas_analyze_sample')").fetchone(), (1_000,))
            self.assertEqual(sql_a._duckdb_analyze_sample, 10_000)

            # Fresh cursor used by sql_a inherits sql_a's 10_000 SESSION baseline
            res_next = sql_a.transform(df_in, query="SELECT x FROM DUAL", duckdb_conn=c_next)
            self.assertEqual(len(res_next), 2)
            self.assertEqual(c_next.execute("SELECT current_setting('pandas_analyze_sample')").fetchone(), (10_000,))

            # Separate SQL() instance sql_b remains at default 1_000
            res_b = sql_b.transform(df_in, query="SELECT x FROM DUAL", duckdb_conn=c_other)
            self.assertEqual(len(res_b), 2)
            self.assertEqual(c_other.execute("SELECT current_setting('pandas_analyze_sample')").fetchone(), (1_000,))

            # Monotonic per-instance baseline: higher baseline on sql_a is not lowered
            sql_a._duckdb_analyze_sample = 50_000
            c1.execute("SET SESSION pandas_analyze_sample = 1000")
            wrapped_c1._failed = False
            res2 = sql_a.transform(df_in, query="SELECT x FROM DUAL", duckdb_conn=wrapped_c1)
            self.assertEqual(len(res2), 2)
            self.assertEqual(sql_a._duckdb_analyze_sample, 500_000)
            c1.close()
            c2.close()
            c_next.close()
            c_other.close()
        finally:
            root.close()

    def test_multi_arg_exception_and_guarded_cleanup(self):
        bad_duck_conn = MagicMock()
        bad_duck_conn.execute.side_effect = MultiArgError("fail on temp_abc", 500)
        bad_duck_conn.unregister.side_effect = RuntimeError("conn dead")
        with self.assertRaises(MultiArgError) as ctx:
            SQL._execute_duckdb_query("SELECT 1", {"DUAL": "temp_abc"}, bad_duck_conn)
        self.assertEqual(ctx.exception.code, 500)

        bad_spark = MagicMock()
        bad_spark.sql.side_effect = MultiArgError("spark fail temp_abc", 503)
        bad_spark.catalog.dropGlobalTempView.side_effect = RuntimeError("spark dead")
        with self.assertRaises(MultiArgError) as ctx2:
            SQL._execute_spark_query("SELECT 1", {"DUAL": "temp_abc"}, bad_spark, is_global=True)
        self.assertEqual(ctx2.exception.code, 503)

    def test_spark_captured_exception_strips_global_temp_prefix(self):
        mock_spark = MagicMock()
        cap_exc = CapturedException.__new__(CapturedException)
        cap_exc.desc = "Table global_temp.temp_abc not found"
        cap_exc.stackTrace = "trace"
        cap_exc.cause = None
        cap_exc._origin = None
        mock_spark.sql.side_effect = cap_exc
        with self.assertRaises(CapturedException) as ctx:
            SQL._execute_spark_query("SELECT * FROM global_temp.temp_abc", {"DUAL": "temp_abc"}, mock_spark, is_global=True)
        self.assertEqual(ctx.exception.desc, "Table DUAL not found")
        mock_spark.catalog.dropGlobalTempView.assert_called_once_with("temp_abc")

    def test_prepare_duckdb_query_ignores_engine_dialect_in_kwargs(self):
        conn = duckdb.connect()
        try:
            df = pd.DataFrame({"id": [1]})
            q_str, views = SQL._prepare_duckdb_query(
                df,
                "SELECT * FROM DUAL",
                conn,
                source=None,
                engine_dialect=Dialects.SPARK,
            )
            self.assertIn("SELECT", q_str)
            for v in views.values():
                conn.unregister(v)
        finally:
            conn.close()

    def test_duckdb_retry_finally_failure_does_not_mask_retry_error(self):
        conn = MagicMock()
        conn.execute.side_effect = [
            duckdb.InvalidInputException("Failed to cast value: narrow sample"),
            MagicMock(fetchone=MagicMock(return_value=(1000,))),
            None,
            RuntimeError("query failed on retry"),
            RuntimeError("connection closed during finally"),
        ]
        with self.assertRaises(RuntimeError) as ctx:
            SQL._execute_duckdb_query("SELECT 1", {"DUAL": "temp_abc"}, conn)
        self.assertIn("query failed on retry", str(ctx.exception))

    def test_remap_exception_handles_none_desc_and_unchanged_exceptions(self):
        cap = CapturedException.__new__(CapturedException)
        cap.desc = None
        cap.stackTrace = "trace"
        cap.cause = None
        cap._origin = None
        self.assertIs(SQL._remap_exception(cap, {"DUAL": "temp_abc"}, is_global=True), cap)

        orig_ke = KeyError("foo")
        remapped_ke = SQL._remap_exception(orig_ke, {"DUAL": "temp_abc"})
        self.assertIs(remapped_ke, orig_ke)
        self.assertEqual(repr(remapped_ke), "KeyError('foo')")

        orig_os = OSError(2, "No such file or directory", "/tmp/x")
        remapped_os = SQL._remap_exception(orig_os, {"DUAL": "temp_abc"})
        self.assertIs(remapped_os, orig_os)
        self.assertEqual(remapped_os.errno, 2)
        self.assertEqual(remapped_os.filename, "/tmp/x")

    def test_prepare_spark_query_ignores_engine_dialect_in_kwargs(self):
        mock_spark = MagicMock()
        mock_df = MagicMock()
        with patch("transformers.sql.SQL.parse_and_validate_query", wraps=SQL.parse_and_validate_query) as spy_parse:
            q_spark, views = SQL._prepare_spark_query(
                mock_df,
                "SELECT * FROM DUAL",
                mock_spark,
                source=None,
                engine_dialect=Dialects.DUCKDB,
            )
        self.assertIn("SELECT", q_spark)
        self.assertEqual(spy_parse.call_args.kwargs["engine_dialect"], Dialects.SPARK)
        self.assertEqual(len(views), 1)


class TestSelectCopyLiteralCurrentTimestamp(unittest.TestCase):
    def test_select_none_args_missing_exclude_and_chaining_no_mutation(self):
        df_orig = pd.DataFrame({"ID": [1, 2], "Name": ["a", "b"]})
        res_none = Select().transform(df_orig, exclude_fields=None, include_fields=None, rename_fields=None)
        self.assertEqual(res_none.to_dict("records"), [{"ID": 1, "Name": "a"}, {"ID": 2, "Name": "b"}])

        # Missing column in exclude_fields is a no-op (matching PySpark)
        res_excl = Select().transform(df_orig, exclude_fields=["missing", "name"])
        self.assertEqual(list(res_excl.columns), ["ID"])

        # Chaining Select(include_fields=...) -> CurrentTimestamp must not mutate df_orig
        df_selected = Select().transform(df_orig, include_fields=["id"], rename_fields={"ID": "user_id"})
        res_chain = CurrentTimestamp().transform(df_selected, as_column="loaded_at")
        self.assertEqual(list(df_orig.columns), ["ID", "Name"])
        self.assertEqual(list(df_selected.columns), ["user_id"])
        self.assertEqual(list(res_chain.columns), ["user_id", "loaded_at"])

    def test_select_pyspark_case_insensitive_rename_and_dotted_columns(self):
        mock_spark_df = MagicMock(spec=pyspark_sql.DataFrame)
        mock_spark_df.columns = ["ID", "a.b"]
        mock_spark_df.drop.return_value = mock_spark_df
        mock_spark_df.select.return_value = mock_spark_df

        created_cols = []

        def _make_col(expr):
            m = MagicMock()
            m.alias.side_effect = lambda alias_name: ("ALIAS", expr, alias_name)
            created_cols.append((expr, m))
            return m

        with patch("transformers.sql.col", side_effect=_make_col):
            Select().transform(
                mock_spark_df,
                include_fields=["a.b", "ID"],
                rename_fields={"id": "user_id", "A.B": "ab"},
            )

        called_exprs = [expr for expr, _ in created_cols]
        self.assertIn("`a.b`", called_exprs)
        self.assertIn("`ID`", called_exprs)
        # Last two calls are from the rename step over mock_spark_df.columns = ["ID", "a.b"]
        alias_calls = [m.alias.call_args.args[0] for _, m in created_cols[-2:]]
        self.assertEqual(alias_calls, ["user_id", "ab"])

    def test_copy_none_overlapping_tz_non_mutating_and_spark_backticks(self):
        df_orig = pd.DataFrame(
            {
                "a": [1, 2],
                "b": [10, 20],
                "ts": pd.to_datetime(["2025-01-01", "2025-01-02"], utc=True),
            }
        )
        self.assertIs(Copy().transform(df_orig, field_mapping=None), df_orig)

        res = Copy().transform(df_orig, field_mapping={"a": "b", "c": "a", "ts2": "ts"})
        # Overlapping copy keeps original a=[1, 2] for c
        self.assertEqual(res["a"].tolist(), [10, 20])
        self.assertEqual(res["c"].tolist(), [1, 2])
        # Timezone preserved
        self.assertEqual(res["ts2"].dtype, df_orig["ts"].dtype)
        # Original df untouched
        self.assertEqual(df_orig["a"].tolist(), [1, 2])
        self.assertNotIn("c", df_orig.columns)

        mock_spark_df = MagicMock(spec=pyspark_sql.DataFrame)
        with patch("transformers.sql.col", side_effect=lambda expr: MagicMock(name=expr)) as mock_col:
            Copy().transform(mock_spark_df, field_mapping={"target": "src.col"})
        mock_col.assert_called_once_with("`src.col`")

    def test_literal_pandas_complex_nulls_and_sql_types(self):
        df2 = pd.DataFrame({"id": [1, 2]})
        df3 = pd.DataFrame({"id": [1, 2, 3]})

        # Array on 2 rows and 3 rows; verify each row gets an independent copy
        r_arr2 = Literal().transform(df2, as_column="arr", data_type="array", default_value=[1, 2])
        r_arr3 = Literal().transform(df3, as_column="arr", data_type="ARRAY<INT>", default_value=[1, 2])
        self.assertEqual(r_arr2["arr"].tolist(), [[1, 2], [1, 2]])
        self.assertEqual(r_arr3["arr"].tolist(), [[1, 2], [1, 2], [1, 2]])
        r_arr3["arr"].iloc[0].append(99)
        self.assertEqual(r_arr3["arr"].iloc[1], [1, 2])
        self.assertNotIn("arr", df3.columns)

        # Map on 3 rows
        r_map = Literal().transform(df3, as_column="mp", data_type="map", default_value={"a": 1})
        self.assertEqual(r_map["mp"].tolist(), [{"a": 1}, {"a": 1}, {"a": 1}])

        # Nullable integer and boolean
        r_int_null = Literal().transform(df3, as_column="n", data_type="integer", default_value=None)
        self.assertEqual(str(r_int_null["n"].dtype), "Int64")
        self.assertTrue(r_int_null["n"].isna().all())

        r_bool_null = Literal().transform(df3, as_column="b", data_type="boolean", default_value=None)
        self.assertEqual(str(r_bool_null["b"].dtype), "boolean")
        self.assertTrue(r_bool_null["b"].isna().all())

        # Binary with None preserves None instead of b'None'
        r_bin_null = Literal().transform(df3, as_column="bin", data_type="binary", default_value=None)
        self.assertEqual(r_bin_null["bin"].tolist(), [None, None, None])

        # Parameterized / SQL types
        r_dec = Literal().transform(df3, as_column="d", data_type="decimal(10, 2)", default_value=1.5)
        self.assertEqual(str(r_dec["d"].dtype), "float64")
        r_big = Literal().transform(df3, as_column="bg", data_type="bigint", default_value=7)
        self.assertEqual(str(r_big["bg"].dtype), "int64")
        r_var = Literal().transform(df3, as_column="v", data_type="varchar(50)", default_value="hi")
        self.assertEqual(r_var["v"].tolist(), ["hi", "hi", "hi"])
        r_flt = Literal().transform(df3, as_column="f", data_type="float", default_value=1.25)
        self.assertEqual(str(r_flt["f"].dtype), "float64")
        r_ts = Literal().transform(df3, as_column="ts", data_type="timestamp", default_value="2025-01-01 00:00:00")
        self.assertEqual(str(r_ts["ts"].dtype), "datetime64[ns]")

    def test_literal_build_spark_instance_complex_nested_and_null_empty(self):
        def _make_expr(tag):
            m = MagicMock()
            m.tag = tag
            m.cast.side_effect = lambda ddl: ("CAST", tag, ddl)
            return m

        with (
            patch("pyspark.sql.types._parse_datatype_string", side_effect=lambda ddl: f"DDL:{ddl}"),
            patch("transformers.sql.lit", side_effect=lambda v: _make_expr(("LIT", v))),
            patch("transformers.sql.array", side_effect=lambda *args: _make_expr(("ARRAY", args))),
            patch("transformers.sql.create_map", side_effect=lambda *args: _make_expr(("MAP", args))),
        ):
            # data_type_params=None with scalar type works
            res_scalar = Literal.build_spark_instance("int", None, 5)
            self.assertEqual(res_scalar, ("CAST", ("LIT", 5), "DDL:int"))

            # Uppercase ARRAY<INT>
            res_arr = Literal.build_spark_instance("ARRAY<INT>", None, [1, 2])
            self.assertEqual(res_arr[0], "CAST")
            self.assertEqual(res_arr[2], "DDL:array<INT>")

            # Nested array<array<int>>
            res_nested_arr = Literal.build_spark_instance("array<array<int>>", None, [[1]])
            self.assertEqual(res_nested_arr[2], "DDL:array<array<int>>")

            # Nested map<string, decimal(10, 2)>
            res_map = Literal.build_spark_instance("map<string, decimal(10, 2)>", None, {"k": 1.25})
            self.assertEqual(res_map[2], "DDL:map<string,decimal(10, 2)>")

            # None on array / map produces typed NULL
            res_arr_null = Literal.build_spark_instance("array<int>", None, None)
            self.assertEqual(res_arr_null, ("CAST", ("LIT", None), "DDL:array<int>"))
            res_map_null = Literal.build_spark_instance("MAP<STRING, INT>", None, None)
            self.assertEqual(res_map_null, ("CAST", ("LIT", None), "DDL:map<STRING,INT>"))

            # Empty [] / {} preserves element/key/value types
            res_arr_empty = Literal.build_spark_instance("array<int>", None, [])
            self.assertEqual(res_arr_empty, ("CAST", ("ARRAY", ()), "DDL:array<int>"))
            res_map_empty = Literal.build_spark_instance("map<string, int>", None, {})
            self.assertEqual(res_map_empty, ("CAST", ("MAP", ()), "DDL:map<string,int>"))

    def test_literal_pandas_uppercase_parameterized_struct_and_ndarray(self):
        df = pd.DataFrame({"id": [1, 2]})

        cases = [
            ("INT", 5, [5, 5]),
            ("int(11)", 5, [5, 5]),
            ("STRING", "hi", ["hi", "hi"]),
            ("DOUBLE", 1.5, [1.5, 1.5]),
            ("FLOAT", 2.5, [2.5, 2.5]),
            ("BOOL", True, [True, True]),
            ("struct<x:int>", {"x": 1}, [{"x": 1}, {"x": 1}]),
        ]
        for dtype, val, expected in cases:
            with self.subTest(dtype=dtype):
                out = Literal().transform(df, as_column="x", data_type=dtype, default_value=val)
                self.assertEqual(out["x"].tolist(), expected)

        # np.ndarray default creates per-row copy without length mismatch
        out_nd = Literal().transform(df, as_column="arr", data_type="array<int>", default_value=np.array([1, 2, 3]))
        self.assertEqual(out_nd["arr"].tolist(), [[1, 2, 3], [1, 2, 3]])

    def test_get_spark_data_type_struct(self):
        with patch("pyspark.sql.types._parse_datatype_string", side_effect=lambda ddl: f"DDL:{ddl}") as mock_parse:
            dt = get_spark_data_type("struct", ["a: int", "b: string"])
        mock_parse.assert_called_once_with("struct<a: int,b: string>")
        self.assertEqual(dt, "DDL:struct<a: int,b: string>")

        with (
            patch("pyspark.sql.types._parse_datatype_string", side_effect=lambda ddl: f"DDL:{ddl}"),
            patch("transformers.sql.lit", side_effect=lambda v: MagicMock(cast=lambda ddl: ("CAST", v, ddl))),
        ):
            res = Literal.build_spark_instance("struct<a: int, b: string>", None, None)
        self.assertEqual(res, ("CAST", None, "DDL:struct<a: int,b: string>"))

    def test_pandas_case_insensitive_overwrite_copy_literal_current_timestamp(self):
        df_cp = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        res_cp = Copy().transform(df_cp, field_mapping={"A": "b"})
        self.assertEqual(list(res_cp.columns), ["A", "b"])
        self.assertEqual(res_cp["A"].tolist(), [3, 4])

        res_swap = Copy().transform(df_cp, field_mapping={"A": "b", "B": "a"})
        self.assertEqual(list(res_swap.columns), ["A", "B"])
        self.assertEqual(res_swap["A"].tolist(), [3, 4])
        self.assertEqual(res_swap["B"].tolist(), [1, 2])

        res_lit = Literal().transform(df_cp, as_column="A", data_type="int", default_value=99)
        self.assertEqual(list(res_lit.columns), ["A", "b"])
        self.assertEqual(res_lit["A"].tolist(), [99, 99])

        df_ts = pd.DataFrame({"ts": ["old", "old2"], "id": [1, 2]})
        res_ts = CurrentTimestamp().transform(df_ts, as_column="TS")
        self.assertEqual(list(res_ts.columns), ["TS", "id"])
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(res_ts["TS"]))

    def test_literal_build_spark_instance_struct_values_and_errors(self):
        from pyspark.sql.types import IntegerType, StringType, StructField, StructType

        class _ExprStub:
            def __init__(self, tag):
                self.tag = tag

            def cast(self, ddl):
                return _ExprStub(("CAST", self.tag, ddl))

            def alias(self, name):
                return _ExprStub(("ALIAS", self.tag, name))

        inner_schema = StructType([StructField("c", StringType(), True)])
        nested_schema = StructType(
            [
                StructField("a", IntegerType(), True),
                StructField("b", inner_schema, True),
            ]
        )
        flat_schema = StructType(
            [
                StructField("a", IntegerType(), True),
                StructField("b", StringType(), True),
            ]
        )

        with self.assertRaises(InvalidParameterError):
            Literal.build_spark_instance("struct", [], {"a": 1})

        with (
            patch("transformers.sql.get_spark_data_type") as mock_get_dt,
            patch("transformers.sql.lit", side_effect=lambda v: _ExprStub(("LIT", v))),
            patch("transformers.sql.struct", side_effect=lambda *args: _ExprStub(("STRUCT", args))),
        ):
            def _schema_dispatch(dt, params=None):
                if dt == "struct":
                    joined = ",".join(str(p) for p in (params or []))
                    if "struct<" in joined:
                        return nested_schema
                    if joined == "c:string":
                        return inner_schema
                    return flat_schema
                return f"SCALAR:{dt}"

            mock_get_dt.side_effect = _schema_dispatch

            # Nested struct with missing inner field -> defaults missing to None
            res_nested = Literal.build_spark_instance(
                "struct<a: int, b: struct<c: string>>",
                None,
                {"a": 1, "b": {"c": "x"}},
            )
            self.assertEqual(res_nested.tag[0], "CAST")
            self.assertEqual(res_nested.tag[1][0], "STRUCT")
            self.assertEqual(res_nested.tag[2], nested_schema)

            # Partial dict defaults missing field 'b' to None
            res_partial = Literal.build_spark_instance("struct<a: int, b: string>", None, {"a": 7})
            self.assertEqual(res_partial.tag[0], "CAST")
            struct_args = res_partial.tag[1][1]
            self.assertEqual(len(struct_args), 2)
            self.assertEqual(struct_args[0].tag, ("ALIAS", ("CAST", ("LIT", 7), "SCALAR:int"), "a"))
            self.assertEqual(struct_args[1].tag, ("ALIAS", ("CAST", ("LIT", None), "SCALAR:string"), "b"))

            # None value produces typed NULL
            res_null = Literal.build_spark_instance("struct<a: int, b: string>", None, None)
            self.assertEqual(res_null.tag, ("CAST", ("LIT", None), flat_schema))

    def test_select_pyspark_include_fields_preserves_df_casing(self):
        mock_spark_df = MagicMock(spec=pyspark_sql.DataFrame)
        mock_spark_df.columns = ["ID", "Name"]
        mock_spark_df.select.return_value = mock_spark_df

        with patch("transformers.sql.col", side_effect=lambda expr: expr) as mock_col:
            Select().transform(mock_spark_df, include_fields=["id"])

        mock_col.assert_called_once_with("`ID`")

    def test_pandas_assign_collapses_preexisting_case_colliding_columns(self):
        df_dup = pd.DataFrame([[1, 2, 3]], columns=["a", "A", "b"])
        res_lit = Literal().transform(df_dup, as_column="a", data_type="int", default_value=9)
        self.assertEqual(list(res_lit.columns), ["a", "b"])
        self.assertEqual(res_lit["a"].tolist(), [9])

        res_ts = CurrentTimestamp().transform(df_dup, as_column="A")
        self.assertEqual(list(res_ts.columns), ["A", "b"])
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(res_ts["A"]))

        res_cp = Copy().transform(df_dup, field_mapping={"a": "b"})
        self.assertEqual(list(res_cp.columns), ["a", "b"])
        self.assertEqual(res_cp["a"].tolist(), [3])

    def test_literal_pandas_timezone_timestamp_aliases(self):
        df = pd.DataFrame({"id": [1, 2]})
        for dt in ["timestamptz", "timestamp_ltz", "timestamp with time zone"]:
            with self.subTest(dtype=dt):
                r_none = Literal().transform(df, as_column="ts", data_type=dt, default_value=None)
                self.assertEqual(str(r_none["ts"].dtype), "datetime64[ns, UTC]")
                self.assertTrue(r_none["ts"].isna().all())

                r_val = Literal().transform(df, as_column="ts", data_type=dt, default_value="2025-01-01 12:00:00")
                self.assertEqual(str(r_val["ts"].dtype), "datetime64[ns, UTC]")
                self.assertEqual(r_val["ts"].iloc[0], pd.Timestamp("2025-01-01 12:00:00", tz="UTC"))

        r_ntz = Literal().transform(df, as_column="ts", data_type="timestamp without time zone", default_value="2025-01-01 12:00:00")
        self.assertEqual(str(r_ntz["ts"].dtype), "datetime64[ns]")


if __name__ == "__main__":
    unittest.main()
