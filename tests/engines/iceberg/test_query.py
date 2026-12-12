import os
import threading
import unittest
from unittest.mock import patch
import duckdb
import pandas as pd
import pyarrow as pa
from sqlglot import parse_one
from sqlglot.dialects.dialect import Dialects

from pyiceberg.exceptions import NoSuchNamespaceError, NoSuchTableError
from pyiceberg.expressions import EqualTo
from pyiceberg.schema import Schema
from pyiceberg.table import DataScan
from pyiceberg.types import DoubleType, IntegerType, ListType, NestedField, StringType
from pyiceberg.view.metadata import SQLViewRepresentation, ViewRepresentation, ViewVersion

from engines.iceberg.dialect import Iceberg, IcebergDuckDB
from engines.iceberg.query import DuckDBQueryEngine
from tests.engines.iceberg.helpers import IcebergTestCase


class TestDuckDBQueryEngine(IcebergTestCase):
    def setUp(self):
        super().setUp()
        self.cursor.execute("CREATE TABLE db.t1 (id INT, amt INT, note STRING)")
        self.cursor.execute("INSERT INTO db.t1 VALUES (1, 10, 'alpha'), (2, 20, 'beta')")
        self.cursor.execute("CREATE TABLE db.t2 (id INT, label STRING)")
        self.cursor.execute("INSERT INTO db.t2 VALUES (1, 'L1'), (2, 'L2')")

    # ── Catalog resolution & caching ─────────────────────────────────────────

    def test_namespace_scoping_lowercase_fallback_and_cache_eviction(self):
        self.catalog.create_namespace("ns_other")
        self.cursor.execute("CREATE TABLE ns_other.only_other (id INT)")
        self.cursor.execute("INSERT INTO ns_other.only_other VALUES (7)")

        # Unqualified multi-namespace discovery finds ns_other.only_other
        self.cursor.execute("SELECT id FROM only_other")
        self.assertEqual(self.cursor.fetchall(), [(7,)])

        # Strict default_namespace scoping blocks cross-namespace fallthrough
        scoped = self.make_cursor(default_namespace="db")
        try:
            with self.assertRaises(NoSuchTableError):
                scoped.execute("SELECT id FROM only_other")
        finally:
            scoped.close()

        # Lowercase fallback when lowercase_identifiers=False and table is lowercase in catalog
        self.cursor.execute("SELECT id FROM DB.T1 ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1,), (2,)])

        # Cache eviction removes matching entries
        self.cursor._query.load_table("db.t1")
        self.assertTrue(self.cursor._query.has_cached_table("t1"))
        self.cursor._query.evict_table_cache("db.t1")
        self.assertFalse(self.cursor._query.has_cached_table("db.t1"))

    def test_canonical_table_id_preserves_real_default_parent_namespace(self):
        self.catalog.create_namespace(("default", "sub"))
        tbl = self.catalog.create_table(
            ("default", "sub", "real_tbl"),
            Schema(NestedField(1, "id", IntegerType(), required=False)),
        )
        self.assertEqual(self.cursor._query.canonical_table_id(tbl), "default.sub.real_tbl")

    # ── View expansion ───────────────────────────────────────────────────────

    def test_view_expansion_nested_circular_cte_scope_and_qualified_refs(self):
        self.cursor.execute("CREATE VIEW db.v1 AS SELECT id, amt FROM db.t1 WHERE id >= 1")
        self.cursor.execute("CREATE VIEW db.v2 AS SELECT id, amt * 10 AS scaled FROM v1")

        # Nested view + default_namespace qualification inside view
        self.cursor.execute("SELECT id, scaled FROM db.v2 ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 100), (2, 200)])

        # Qualified reference to an unaliased expanded view (`SELECT db.v1.id FROM db.v1`)
        self.cursor.execute("SELECT db.v1.id, db.v1.amt FROM db.v1 ORDER BY db.v1.id")
        self.assertEqual(self.cursor.fetchall(), [(1, 10), (2, 20)])

        # View with column aliases
        self.cursor.execute("CREATE VIEW db.v_alias (k, v) AS SELECT id, amt FROM db.t1")
        self.cursor.execute("SELECT k, v FROM db.v_alias ORDER BY k")
        self.assertEqual(self.cursor.fetchall(), [(1, 10), (2, 20)])

        # Ancestor-scoped CTE: inner subquery CTE does NOT shadow outer view `v1`,
        # and non-recursive `WITH v1 AS (SELECT * FROM db.v1)` expands the underlying view `db.v1`!
        self.cursor.execute(
            "SELECT * FROM db.v1 WHERE id IN (WITH v1 AS (SELECT 2 AS id) SELECT id FROM v1)"
        )
        self.assertEqual(self.cursor.fetchall(), [(2, 20)])

        self.cursor.execute("WITH v1 AS (SELECT id FROM db.v1) SELECT id FROM v1 ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1,), (2,)])

        # Circular view reference raises ValueError
        circ_schema = Schema(NestedField(1, "id", IntegerType(), required=False))
        self.catalog.create_view(
            "db.v_circ_a",
            circ_schema,
            ViewVersion(
                version_id=1,
                timestamp_ms=1,
                schema_id=0,
                summary={},
                representations=[ViewRepresentation(root=SQLViewRepresentation(type="sql", sql="SELECT id FROM db.v_circ_b", dialect="spark"))],
                default_namespace=(),
            ),
        )
        self.catalog.create_view(
            "db.v_circ_b",
            circ_schema,
            ViewVersion(
                version_id=1,
                timestamp_ms=1,
                schema_id=0,
                summary={},
                representations=[ViewRepresentation(root=SQLViewRepresentation(type="sql", sql="SELECT id FROM db.v_circ_a", dialect="spark"))],
                default_namespace=(),
            ),
        )
        with self.assertRaises(ValueError):
            self.cursor.execute("SELECT * FROM db.v_circ_a")

    def test_view_default_namespace_with_table_function_and_foreign_dialect(self):
        # Empty-name table function (`UNNEST`) inside view should not be prefixed with default_namespace
        self.cursor.execute("CREATE TABLE db.arr_t (id INT, arr ARRAY<INT>)")
        self.cursor.execute("INSERT INTO db.arr_t VALUES (1, [10, 20])")
        self.cursor.execute("CREATE VIEW db.v_arr AS SELECT id, x FROM arr_t CROSS JOIN UNNEST(arr) AS u(x)")
        self.cursor.execute("SELECT id, x FROM db.v_arr ORDER BY x")
        self.assertEqual(self.cursor.fetchall(), [(1, 10), (1, 20)])

        # Foreign SQL dialect view (Postgres)
        pg_schema = Schema(NestedField(1, "id", IntegerType(), required=False))
        self.catalog.create_view(
            "db.v_pg",
            pg_schema,
            ViewVersion(
                version_id=1,
                timestamp_ms=1,
                schema_id=0,
                summary={},
                representations=[
                    ViewRepresentation(root=SQLViewRepresentation(type="sql", sql='SELECT "id" FROM "db"."t1"', dialect="postgres"))
                ],
                default_namespace=(),
            ),
        )
        self.cursor.execute("SELECT id FROM db.v_pg ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1,), (2,)])

    # ── Projection pruning regressions ───────────────────────────────────────

    def test_projection_pruning_alias_shadow_columns_and_qualifiers(self):
        # Regression 1: Alias shadowing physical column in SELECT list (`amt * 2 AS amt`)
        self.cursor.execute("SELECT t1.id, amt * 2 AS amt FROM db.t1 t1 JOIN db.t2 t2 ON t1.id = t2.id ORDER BY t1.id")
        self.assertEqual(self.cursor.fetchall(), [(1, 20), (2, 40)])

        # Regression 2: Window `OVER (ORDER BY amt)` inside SELECT with `AS amt`
        self.cursor.execute("SELECT id, SUM(amt) OVER (ORDER BY amt) AS amt FROM db.t1 ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 10), (2, 30)])

        # Alias in outer ORDER BY works cleanly
        self.cursor.execute("SELECT id, amt * 3 AS total FROM db.t1 ORDER BY total DESC")
        self.assertEqual(self.cursor.fetchall(), [(2, 60), (1, 30)])

        # Regression 3: Mixed-case unaliased table qualifier (`SELECT T1.id FROM db.t1`)
        self.cursor.execute("SELECT T1.id FROM db.t1 ORDER BY T1.id")
        self.assertEqual(self.cursor.fetchall(), [(1,), (2,)])

        # Regression 4: DuckDB `COLUMNS('.*')` dynamic projection returns all columns
        self.cursor.execute("SELECT COLUMNS('.*') FROM db.t1 ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 10, "alpha"), (2, 20, "beta")])

        # Regression 5: Unqualified column from subquery in join with name clash / non-clash
        self.cursor.execute(
            "SELECT t1.id, sub_note FROM db.t1 t1 "
            "JOIN (SELECT id, label AS sub_note FROM db.t2) sub ON t1.id = sub.id "
            "WHERE sub_note = 'L1'"
        )
        self.assertEqual(self.cursor.fetchall(), [(1, "L1")])

        # USING join disables pruning safely without dropping join key
        self.cursor.execute("SELECT id, t1.amt, t2.label FROM db.t1 JOIN db.t2 USING (id) ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 10, "L1"), (2, 20, "L2")])

    # ── Quoted pushdown & CTE/LATERAL materialization ────────────────────────

    def test_quoted_column_pushdown_ctes_recursive_and_lateral(self):
        self.cursor.execute("CREATE TABLE db.tq (`my col` INT, `Order` INT, name STRING)")
        self.cursor.execute("INSERT INTO db.tq VALUES (1, 10, 'x'), (2, 20, 'y')")

        # Verify AST pushdown translates quoted identifiers (no Databricks string literal bug)
        pushed_filters = []
        real_scan = type(self.catalog.load_table("db.tq")).scan

        def spy_scan(tbl_self, *args, **kwargs):
            if "row_filter" in kwargs:
                pushed_filters.append(kwargs["row_filter"])
            return real_scan(tbl_self, *args, **kwargs)

        with patch.object(type(self.catalog.load_table("db.tq")), "scan", spy_scan):
            self.cursor.execute("SELECT name FROM db.tq WHERE `my col` = 2 AND `Order` >= 15")
            self.assertEqual(self.cursor.fetchall(), [("y",)])
        self.assertEqual(len(pushed_filters), 1)

        # Multi-referenced CTE materialization (streams once, queried twice in join)
        self.cursor.execute(
            "WITH c AS (SELECT id, amt FROM db.t1) "
            "SELECT a.id, b.amt FROM c a JOIN c b ON a.id = b.id ORDER BY a.id"
        )
        self.assertEqual(self.cursor.fetchall(), [(1, 10), (2, 20)])

        # Nested WITH RECURSIVE inside a subquery
        self.cursor.execute(
            "SELECT n FROM ("
            "  WITH RECURSIVE r(n) AS (SELECT id FROM db.t1 WHERE id = 1 UNION ALL SELECT n + 1 FROM r WHERE n < 3) "
            "  SELECT n FROM r"
            ") sub ORDER BY n"
        )
        self.assertEqual(self.cursor.fetchall(), [(1,), (2,), (3,)])

        # LATERAL join re-scans inner relation per outer row safely
        self.cursor.execute(
            "SELECT t1.id, lat.label FROM db.t1, LATERAL (SELECT label FROM db.t2 WHERE t2.id = t1.id) lat ORDER BY t1.id"
        )
        self.assertEqual(self.cursor.fetchall(), [(1, "L1"), (2, "L2")])

    # ── _try_fast_count O(1) & guards ────────────────────────────────────────

    def test_try_fast_count_o1_summary_filtered_wap_and_guards(self):
        # Unfiltered COUNT(*) uses snapshot.summary in O(1) without calling DataScan.plan_files()
        with patch.object(DataScan, "plan_files", side_effect=AssertionError("plan_files should not be called")):
            self.cursor.execute("SELECT COUNT(*) AS cnt FROM db.t1")
            self.assertEqual(self.cursor.fetchall(), [(2,)])

            # Empty table returns 0 in O(1)
            self.cursor.execute("CREATE TABLE db.t_empty (id INT)")
            self.cursor.execute("SELECT COUNT(*) FROM db.t_empty")
            self.assertEqual(self.cursor.fetchall(), [(0,)])

            # Uncommitted appends + full overwrite + truncate inside transaction also use O(1)
            self.cursor.begin()
            self.cursor.execute("INSERT INTO db.t1 VALUES (3, 30, 'gamma')")
            self.cursor.execute("SELECT COUNT(*) FROM db.t1")
            self.assertEqual(self.cursor.fetchall(), [(3,)])
            self.cursor.execute("INSERT OVERWRITE TABLE db.t1 VALUES (10, 100, 'only')")
            self.cursor.execute("SELECT COUNT(*) FROM db.t1")
            self.assertEqual(self.cursor.fetchall(), [(1,)])
            self.cursor.execute("TRUNCATE TABLE db.t1")
            self.cursor.execute("SELECT COUNT(*) FROM db.t1")
            self.assertEqual(self.cursor.fetchall(), [(0,)])
            self.cursor.rollback()

        # Filtered COUNT(*) on pushable predicate and float NaN preservation
        self.cursor.execute("CREATE TABLE db.tf (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.tf VALUES (1, 10.0), (2, 1.0), (3, CAST('NaN' AS DOUBLE))")
        self.cursor.execute("SELECT COUNT(*) FROM db.tf WHERE f > 5.0")
        self.assertEqual(self.cursor.fetchall(), [(1,)])

        # TABLESAMPLE and LATERAL bypass _try_fast_count
        self.cursor.execute("SELECT COUNT(*) FROM db.t1 TABLESAMPLE (0 PERCENT)")
        self.assertEqual(self.cursor.fetchall(), [(0,)])

        self.cursor.execute("CREATE TABLE db.tarr (id INT, arr ARRAY<INT>)")
        self.cursor.execute("INSERT INTO db.tarr VALUES (1, [10, 20, 30])")
        self.cursor.execute("SELECT COUNT(*) FROM db.tarr, LATERAL (SELECT UNNEST(arr))")
        self.assertEqual(self.cursor.fetchall(), [(3,)])

    # ── Struct qualification, view discovery & limit pushdown ────────────────

    def test_unaliased_three_part_struct_reference(self):
        self.cursor.execute("CREATE TABLE db.st_tbl (id INT, meta STRUCT<k: STRING, v: INT>)")
        self.cursor.execute(
            "INSERT INTO db.st_tbl",
            df=pd.DataFrame({"id": [1, 2], "meta": [{"k": "x", "v": 10}, {"k": "y", "v": 20}]}),
        )
        self.cursor.execute("SELECT st_tbl.meta.k FROM db.st_tbl ORDER BY st_tbl.id")
        self.assertEqual(self.cursor.fetchall(), [("x",), ("y",)])

    def test_unqualified_mixed_case_view_discovery(self):
        self.cursor.execute("CREATE VIEW db.v_case AS SELECT id FROM db.t1")
        self.cursor.execute("SELECT id FROM V_CASE ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1,), (2,)])

    def test_limit_percent_returns_exact_percentage_of_rows(self):
        self.cursor.execute("CREATE TABLE db.lim_pct (id INT)")
        self.cursor.execute("INSERT INTO db.lim_pct SELECT * FROM range(20)")
        self.cursor.execute("SELECT id FROM db.lim_pct LIMIT 10 PERCENT")
        self.assertEqual(len(self.cursor.fetchall()), 2)

    def test_outer_join_where_is_null_and_or_not_corrupted_by_pushdown(self):
        self.cursor.execute("INSERT INTO db.t1 VALUES (3, 30, 'gamma')")

        self.cursor.execute(
            "SELECT a.id FROM db.t1 a LEFT JOIN db.t2 b ON a.id = b.id WHERE b.id IS NULL ORDER BY a.id"
        )
        self.assertEqual(self.cursor.fetchall(), [(3,)])

        self.cursor.execute(
            "SELECT a.id FROM db.t1 a LEFT JOIN db.t2 b ON a.id = b.id "
            "WHERE b.label IS NULL OR b.label = 'L1' ORDER BY a.id"
        )
        self.assertEqual(self.cursor.fetchall(), [(1,), (3,)])

        self.cursor.execute("INSERT INTO db.t2 VALUES (4, 'L4')")
        self.cursor.execute(
            "SELECT b.id FROM db.t1 a RIGHT JOIN db.t2 b ON a.id = b.id WHERE a.id IS NULL ORDER BY b.id"
        )
        self.assertEqual(self.cursor.fetchall(), [(4,)])

        self.cursor.execute(
            "SELECT a.id, b.id FROM db.t1 a FULL OUTER JOIN db.t2 b ON a.id = b.id "
            "WHERE a.id IS NULL OR b.id IS NULL ORDER BY a.id NULLS LAST, b.id NULLS LAST"
        )
        self.assertEqual(self.cursor.fetchall(), [(3, None), (None, 4)])

    def test_order_by_expr_shadowing_physical_column_not_pruned(self):
        self.cursor.execute("CREATE TABLE db.ord_t1 (id INT, amt INT)")
        self.cursor.execute("INSERT INTO db.ord_t1 VALUES (1, 100), (2, 10)")
        self.cursor.execute("CREATE TABLE db.ord_t2 (id INT, val INT)")
        self.cursor.execute("INSERT INTO db.ord_t2 VALUES (1, 1), (2, 2)")

        self.cursor.execute(
            "SELECT t1.id, t2.val AS amt FROM db.ord_t1 t1 JOIN db.ord_t2 t2 ON t1.id = t2.id ORDER BY amt + 1"
        )
        self.assertEqual(self.cursor.fetchall(), [(2, 2), (1, 1)])

    def test_struct_column_not_pruned_by_unrelated_subquery_alias(self):
        self.cursor.execute("CREATE TABLE db.st_sub (id INT, extra INT, meta STRUCT<k: STRING>)")
        self.cursor.execute(
            "INSERT INTO db.st_sub",
            df=pd.DataFrame({"id": [1, 2], "extra": [10, 20], "meta": [{"k": "x"}, {"k": "y"}]}),
        )
        self.cursor.execute("SELECT id, meta.k FROM db.st_sub WHERE id IN (SELECT meta.id FROM (SELECT 1 AS id) meta)")
        self.assertEqual(self.cursor.fetchall(), [(1, "x")])

    def test_limit_with_duckdb_anonymous_aggregate_returns_full_result(self):
        self.cursor.execute("SELECT list(id) FROM db.t1 LIMIT 1")
        self.assertEqual(sorted(self.cursor.fetchall()[0][0]), [1, 2])

        self.cursor.execute("SELECT product(amt) FROM db.t1 LIMIT 1")
        self.assertEqual(self.cursor.fetchall(), [(200.0,)])

    def test_view_select_star_survives_underlying_drop_column(self):
        self.cursor.execute("CREATE TABLE db.vdrop_base (a INT, b INT, c INT)")
        self.cursor.execute("INSERT INTO db.vdrop_base VALUES (1, 2, 3)")
        self.cursor.execute("CREATE VIEW db.vdrop_v AS SELECT * FROM db.vdrop_base")
        self.cursor.execute("ALTER TABLE db.vdrop_base DROP COLUMN c")
        self.cursor.execute("SELECT * FROM db.vdrop_v")
        self.assertEqual(self.cursor.fetchall(), [(1, 2)])

    def test_join_two_unaliased_views_with_same_leaf_name(self):
        self.catalog.create_namespace("ns_v1")
        self.catalog.create_namespace("ns_v2")
        self.cursor.execute("CREATE TABLE ns_v1.src (id INT)")
        self.cursor.execute("INSERT INTO ns_v1.src VALUES (1), (2)")
        self.cursor.execute("CREATE TABLE ns_v2.src (id INT)")
        self.cursor.execute("INSERT INTO ns_v2.src VALUES (2), (3)")
        self.cursor.execute("CREATE VIEW ns_v1.v AS SELECT id FROM ns_v1.src")
        self.cursor.execute("CREATE VIEW ns_v2.v AS SELECT id FROM ns_v2.src")

        self.cursor.execute("SELECT ns_v1.v.id, ns_v2.v.id FROM ns_v1.v JOIN ns_v2.v ON ns_v1.v.id = ns_v2.v.id")
        self.assertEqual(self.cursor.fetchall(), [(2, 2)])

    def test_negative_table_cache_and_canonical_id_cache_avoid_redundant_rpcs(self):
        self.cursor.execute("CREATE VIEW db.v_cache AS SELECT id FROM db.t1")
        with patch.object(self.catalog, "load_table", wraps=self.catalog.load_table) as load_spy:
            self.cursor.execute(
                "SELECT a.id, b.id FROM db.v_cache a JOIN db.v_cache b ON a.id = b.id ORDER BY a.id"
            )
            self.assertEqual(self.cursor.fetchall(), [(1, 1), (2, 2)])
        loaded_args = [call.args[0] for call in load_spy.call_args_list]
        self.assertEqual(loaded_args.count("db.v_cache"), 1)
        self.assertEqual(loaded_args.count("db.t1"), 1)

        self.catalog.create_namespace(("default", "sub_rpc"))
        tbl = self.catalog.create_table(
            ("default", "sub_rpc", "tbl"),
            Schema(NestedField(1, "id", IntegerType(), required=False)),
        )
        with patch.object(self.catalog, "namespace_exists", wraps=self.catalog.namespace_exists) as ns_spy:
            self.assertEqual(self.cursor._query.canonical_table_id(tbl), "default.sub_rpc.tbl")
            self.assertEqual(self.cursor._query.canonical_table_id(tbl), "default.sub_rpc.tbl")
        self.assertEqual(ns_spy.call_count, 1)

    def test_negated_float_ordering_preserves_null_3vl_and_rhs_nan(self):
        self.cursor.execute("CREATE TABLE db.fg_nan (id INT, f DOUBLE, g DOUBLE)")
        self.cursor.execute(
            "INSERT INTO db.fg_nan VALUES (1, CAST('NaN' AS DOUBLE), NULL), (2, 1.0, CAST('NaN' AS DOUBLE))"
        )
        self.cursor.execute("SELECT id FROM db.fg_nan WHERE NOT (f < CAST(NULL AS DOUBLE))")
        self.assertEqual(self.cursor.fetchall(), [])

        self.cursor.execute("SELECT id FROM db.fg_nan WHERE NOT (f < g)")
        self.assertEqual(self.cursor.fetchall(), [(2,)])

    def test_select_float_gt_pushdown_vs_fallback_nan_consistency(self):
        self.cursor.execute("CREATE TABLE db.sel_nan_gt (id INT, f DOUBLE)")
        self.cursor.execute(
            "INSERT INTO db.sel_nan_gt VALUES (1, 1.0), (2, 10.0), (3, CAST('NaN' AS DOUBLE)), (4, NULL)"
        )
        self.cursor.execute("SELECT id FROM db.sel_nan_gt WHERE f > 5.0 ORDER BY id")
        res_push = self.cursor.fetchall()
        self.cursor.execute("SELECT id FROM db.sel_nan_gt WHERE f > 5.0 OR abs(id) = 999 ORDER BY id")
        res_fallback = self.cursor.fetchall()
        self.assertEqual(res_push, [(2,)])
        self.assertEqual(res_fallback, [(2,)])

    def test_nested_with_not_materialized_cte_does_not_exhaust_stream(self):
        self.cursor.execute("CREATE TABLE db.t_nested_cte (id INT, amt INT)")
        self.cursor.execute("INSERT INTO db.t_nested_cte VALUES (1, 10), (2, 20)")
        self.cursor.execute("INSERT INTO db.t_nested_cte VALUES (3, 30), (4, 40)")
        self.cursor.execute("""
            WITH c1 AS NOT MATERIALIZED (SELECT id, amt FROM db.t_nested_cte)
            SELECT id, amt FROM (
                WITH c2 AS NOT MATERIALIZED (SELECT id, amt FROM c1)
                SELECT a.id, b.amt FROM c2 a JOIN c2 b ON a.id = b.id
            ) sub
            ORDER BY id
        """)
        self.assertEqual(self.cursor.fetchall(), [(1, 10), (2, 20), (3, 30), (4, 40)])

    def test_view_leaf_collision_does_not_corrupt_inner_subquery_view(self):
        self.catalog.create_namespace("ns_vc1")
        self.catalog.create_namespace("ns_vc2")
        self.cursor.execute("CREATE TABLE ns_vc1.src (id INT)")
        self.cursor.execute("INSERT INTO ns_vc1.src VALUES (1), (2)")
        self.cursor.execute("CREATE TABLE ns_vc2.src (id INT)")
        self.cursor.execute("INSERT INTO ns_vc2.src VALUES (1), (2)")
        self.cursor.execute("CREATE VIEW ns_vc1.v AS SELECT id FROM ns_vc1.src")
        self.cursor.execute("CREATE VIEW ns_vc2.v AS SELECT id FROM ns_vc2.src")

        self.cursor.execute("""
            SELECT ns_vc1.v.id
            FROM ns_vc1.v
            JOIN ns_vc2.v ON ns_vc1.v.id = ns_vc2.v.id
            WHERE EXISTS (SELECT 1 FROM ns_vc1.v WHERE ns_vc1.v.id = 2)
            ORDER BY ns_vc1.v.id
        """)
        self.assertEqual(self.cursor.fetchall(), [(1,), (2,)])

    def test_unaliased_view_four_part_struct_reference(self):
        self.cursor.execute("CREATE TABLE db.st_v4 (id INT, meta STRUCT<k: STRING>)")
        self.cursor.execute(
            "INSERT INTO db.st_v4",
            df=pd.DataFrame({"id": [1], "meta": [{"k": "ok"}]}),
        )
        self.cursor.execute("CREATE VIEW db.v_st4 AS SELECT id, meta FROM db.st_v4")
        self.cursor.execute("SELECT db.v_st4.meta.k FROM db.v_st4")
        self.assertEqual(self.cursor.fetchall(), [("ok",)])

    def test_struct_column_not_pruned_by_outer_scope_subquery_alias(self):
        self.cursor.execute("CREATE TABLE db.st_outer (id INT, meta STRUCT<k: STRING>)")
        self.cursor.execute(
            "INSERT INTO db.st_outer",
            df=pd.DataFrame({"id": [1], "meta": [{"k": "ok"}]}),
        )
        self.cursor.execute(
            "SELECT id FROM (SELECT 1 AS id) meta WHERE EXISTS (SELECT 1 FROM db.st_outer WHERE meta.k = 'ok')"
        )
        self.assertEqual(self.cursor.fetchall(), [(1,)])

    def test_three_part_struct_ref_not_misattributed_to_joined_table_of_same_name(self):
        self.cursor.execute("CREATE TABLE db.st_join (id INT, meta STRUCT<k: STRING>)")
        self.cursor.execute(
            "INSERT INTO db.st_join",
            df=pd.DataFrame({"id": [1], "meta": [{"k": "ok"}]}),
        )
        self.cursor.execute("CREATE TABLE db.meta (id INT)")
        self.cursor.execute("INSERT INTO db.meta VALUES (1)")
        self.cursor.execute("SELECT st_join.meta.k FROM db.st_join JOIN db.meta ON st_join.id = meta.id")
        self.assertEqual(self.cursor.fetchall(), [("ok",)])

    def test_nested_struct_predicate_pushed_down_on_select(self):
        self.cursor.execute("CREATE TABLE db.st_push (id INT, meta STRUCT<k: STRING>)")
        self.cursor.execute(
            "INSERT INTO db.st_push",
            df=pd.DataFrame({"id": [1], "meta": [{"k": "alpha"}]}),
        )
        self.cursor.execute(
            "INSERT INTO db.st_push",
            df=pd.DataFrame({"id": [2], "meta": [{"k": "beta"}]}),
        )
        tbl_cls = type(self.catalog.load_table("db.st_push"))
        real_scan = tbl_cls.scan
        pushed_filters = []

        def spy_scan(tbl_self, *args, **kwargs):
            pushed_filters.append(kwargs.get("row_filter"))
            return real_scan(tbl_self, *args, **kwargs)

        with patch.object(tbl_cls, "scan", spy_scan):
            self.cursor.execute("SELECT id FROM db.st_push WHERE meta.k = 'alpha'")
            self.assertEqual(self.cursor.fetchall(), [(1,)])
            self.cursor.execute("SELECT id FROM db.st_push t WHERE t.meta.k = 'alpha'")
            self.assertEqual(self.cursor.fetchall(), [(1,)])
        self.assertEqual(pushed_filters, [EqualTo("meta.k", "alpha"), EqualTo("meta.k", "alpha")])

    def test_fast_count_does_not_shadow_table_valued_function_under_use(self):
        self.cursor.execute("USE db")
        self.cursor.execute("CREATE TABLE db.range (id INT)")
        self.cursor.execute("INSERT INTO db.range VALUES (1)")
        self.cursor.execute("SELECT COUNT(*) FROM range(10)")
        self.assertEqual(self.cursor.fetchone()[0], 10)

    def test_float_nan_ordering_consistent_for_rhs_nan_views_and_subqueries(self):
        self.cursor.execute("CREATE TABLE db.t_nan (id INT, score DOUBLE)")
        self.cursor.execute("INSERT INTO db.t_nan VALUES (1, CAST('NaN' AS DOUBLE)), (2, 5.0), (3, 0.5)")

        self.cursor.execute("SELECT id FROM db.t_nan WHERE score < CAST('NaN' AS DOUBLE)")
        self.assertEqual(self.cursor.fetchall(), [])

        self.cursor.execute("CREATE VIEW db.v_nan AS SELECT id, score + 0.0 AS score FROM db.t_nan")
        self.cursor.execute("SELECT id FROM db.v_nan WHERE score > 1.0 ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(2,)])

        self.cursor.execute("SELECT id, score > 1.0 FROM (SELECT id, score FROM db.t_nan) sub ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, False), (2, True), (3, False)])

    def test_partitioned_aggregate_window_functions_do_not_exhaust_stream(self):
        self.cursor.execute("CREATE TABLE db.win_t (id INT, grp STRING, v DOUBLE)")
        self.cursor.execute(
            "INSERT INTO db.win_t VALUES (1, 'a', 10.0), (2, 'a', 20.0), (3, 'b', 30.0), (4, 'b', 40.0)"
        )

        self.cursor.execute("SELECT id, SUM(v) OVER (PARTITION BY grp) FROM db.win_t ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 30.0), (2, 30.0), (3, 70.0), (4, 70.0)])

        self.cursor.execute("SELECT id, MAX(v) OVER w FROM db.win_t WINDOW w AS (PARTITION BY grp) ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 20.0), (2, 20.0), (3, 40.0), (4, 40.0)])

        self.cursor.execute("SELECT id FROM db.win_t QUALIFY COUNT(*) OVER (PARTITION BY grp) > 1 ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1,), (2,), (3,), (4,)])

    def test_load_table_does_not_alias_distinct_case_tables_on_case_sensitive_catalog(self):
        self.cursor.execute("CREATE TABLE db.users (id INT)")
        self.cursor.execute("CREATE TABLE db.`Users` (id INT)")
        self.cursor.execute("INSERT INTO db.users VALUES (1)")
        self.cursor.execute("INSERT INTO db.`Users` VALUES (2)")

        self.cursor.execute("SELECT a.id, b.id FROM db.users a JOIN db.`Users` b ON 1 = 1")
        self.assertEqual(self.cursor.fetchall(), [(1, 2)])

    def test_float_nan_rewrite_handles_varchar_rhs_aggregates_and_struct_float_fields(self):
        self.cursor.execute("CREATE TABLE db.nan_edge (id INT, f DOUBLE, s STRING, meta STRUCT<score: DOUBLE>)")
        self.cursor.execute(
            "INSERT INTO db.nan_edge "
            "SELECT 1, 2.5, '2.0', named_struct('score', 2.5) "
            "UNION ALL SELECT 2, CAST('NaN' AS DOUBLE), '2.0', named_struct('score', CAST('NaN' AS DOUBLE)) "
            "UNION ALL SELECT 3, NULL, '2.0', named_struct('score', NULL)"
        )

        ast = parse_one("SELECT id FROM t WHERE f > s AND f > id", dialect=Dialects.DUCKDB)
        DuckDBQueryEngine.rewrite_float_nan_comparisons(ast, float_cols_by_alias={"t": {"f"}})
        rewritten_sql = ast.sql(Dialects.DUCKDB)
        self.assertIn("ISNAN((f))", rewritten_sql)
        self.assertNotIn("ISNAN((s))", rewritten_sql)
        self.assertNotIn("ISNAN((id))", rewritten_sql)

        self.cursor.execute("SELECT id FROM db.nan_edge WHERE f > id ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1,)])

        with self.assertRaises(duckdb.BinderException) as cm:
            self.cursor.execute("SELECT id FROM db.nan_edge WHERE f > s ORDER BY id")
        self.assertIn("Cannot compare", str(cm.exception))
        self.assertNotIn("no function matches", str(cm.exception).lower())

        self.cursor.execute("SELECT id FROM db.nan_edge GROUP BY id HAVING SUM(f) > 0 ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1,)])

        self.cursor.execute("SELECT id FROM db.nan_edge WHERE meta.score > 1.0 OR ABS(id) = 99 ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1,)])

        self.cursor.execute("SELECT id, f > (SELECT 1.0) FROM db.nan_edge ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, True), (2, False), (3, None)])

    def test_view_expansion_correlated_subquery_leaf_name_collision(self):
        self.catalog.create_namespace("db2")
        self.cursor.execute("CREATE TABLE db.vc_t1 (id INT)")
        self.cursor.execute("INSERT INTO db.vc_t1 VALUES (1), (2), (3)")
        self.cursor.execute("CREATE TABLE db2.vc_t2 (id INT)")
        self.cursor.execute("INSERT INTO db2.vc_t2 VALUES (2)")
        self.cursor.execute("CREATE VIEW db.vc_v AS SELECT id FROM db.vc_t1")
        self.cursor.execute("CREATE VIEW db2.vc_v AS SELECT id FROM db2.vc_t2")

        self.cursor.execute(
            "SELECT db.vc_v.id FROM db.vc_v "
            "WHERE EXISTS (SELECT 1 FROM db2.vc_v WHERE db2.vc_v.id = db.vc_v.id) ORDER BY db.vc_v.id"
        )
        self.assertEqual(self.cursor.fetchall(), [(2,)])

        self.cursor.execute(
            "SELECT db.vc_v.id FROM db.vc_v "
            "WHERE EXISTS (SELECT 1 FROM db2.vc_t2 AS vc_v WHERE vc_v.id = db.vc_v.id) ORDER BY db.vc_v.id"
        )
        self.assertEqual(self.cursor.fetchall(), [(2,)])

    def test_nan_rewrite_does_not_apply_isnan_to_shadowed_non_float_subquery_or_cte_column(self):
        self.cursor.execute("CREATE TABLE db.flt_shadow (id INT, x DOUBLE)")
        self.cursor.execute("INSERT INTO db.flt_shadow VALUES (1, 1.5), (2, CAST('NaN' AS DOUBLE))")

        self.cursor.execute(
            "SELECT t.id FROM db.flt_shadow AS t "
            "WHERE EXISTS (SELECT 1 FROM (SELECT 'hello' AS x) sub WHERE x > 'a') ORDER BY t.id"
        )
        self.assertEqual(self.cursor.fetchall(), [(1,), (2,)])

        self.cursor.execute(
            "WITH c AS (SELECT 'hello' AS x) "
            "SELECT t.id FROM db.flt_shadow AS t WHERE EXISTS (SELECT 1 FROM c WHERE x > 'a') ORDER BY t.id"
        )
        self.assertEqual(self.cursor.fetchall(), [(1,), (2,)])

    def test_nan_rewrite_preserves_between_symmetric_and_handles_math_and_window_functions(self):
        self.cursor.execute("CREATE TABLE db.flt_sym (id INT, x DOUBLE)")
        self.cursor.execute("INSERT INTO db.flt_sym VALUES (1, 1.5), (2, CAST('NaN' AS DOUBLE))")

        self.cursor.execute("SELECT id FROM db.flt_sym WHERE x BETWEEN SYMMETRIC 5.0 AND 1.0")
        self.assertEqual(self.cursor.fetchall(), [(1,)])

        self.cursor.execute("SELECT id FROM db.flt_sym WHERE FLOOR(x) > 1.0")
        self.assertEqual(self.cursor.fetchall(), [])

        self.cursor.execute("SELECT id FROM db.flt_sym QUALIFY LEAD(x) OVER (ORDER BY id) > 1.0")
        self.assertEqual(self.cursor.fetchall(), [])

    def test_fast_count_does_not_intercept_multi_arg_count(self):
        self.cursor.execute("CREATE TABLE db.cnt_t (id INT, x INT)")
        self.cursor.execute("INSERT INTO db.cnt_t VALUES (1, 10), (2, NULL), (3, 30)")

        ast = parse_one("SELECT COUNT(1, x) FROM db.cnt_t", dialect=Iceberg)
        self.assertIsNone(self.cursor._query._try_fast_count(ast))

        with self.assertRaises(duckdb.BinderException):
            self.cursor.execute("SELECT COUNT(1, x) FROM db.cnt_t")

    def test_projection_pruning_preserves_struct_column_matching_excluded_merge_alias(self):
        self.cursor.execute("CREATE TABLE db.m_tgt (id INT, val INT)")
        self.cursor.execute("INSERT INTO db.m_tgt VALUES (1, 10)")
        self.cursor.execute("CREATE TABLE db.m_other (id INT, s STRUCT<a: INT>)")
        self.cursor.execute("INSERT INTO db.m_other VALUES (1, STRUCT(42 AS a))")

        self.cursor.execute(
            """
            MERGE INTO db.m_tgt AS t
            USING (SELECT 1 AS id) AS s
            ON t.id = s.id
            WHEN MATCHED THEN UPDATE SET val = (SELECT o.s.a FROM db.m_other AS o WHERE o.id = t.id)
            """
        )
        self.cursor.execute("SELECT id, val FROM db.m_tgt")
        self.assertEqual(self.cursor.fetchall(), [(1, 42)])

    def test_column_pruning_preserves_unqualified_correlated_outer_column(self):
        self.cursor.execute("CREATE TABLE db.outer_t (id INT, x INT, y INT)")
        self.cursor.execute("INSERT INTO db.outer_t VALUES (1, 10, 100), (2, 3, 200)")
        self.cursor.execute("CREATE TABLE db.inner_u (id INT, z INT)")
        self.cursor.execute("INSERT INTO db.inner_u VALUES (1, 50), (2, 60)")

        self.cursor.execute(
            "SELECT a.id FROM db.outer_t a "
            "WHERE EXISTS (SELECT 1 FROM db.inner_u b WHERE b.id = a.id AND x > 5) "
            "ORDER BY a.id"
        )
        self.assertEqual(self.cursor.fetchall(), [(1,)])

    def test_nan_rewrite_propagates_through_chained_ctes_and_cte_subqueries(self):
        self.cursor.execute("CREATE TABLE db.flts (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.flts VALUES (1, 0.5), (2, 2.5), (3, CAST('NaN' AS DOUBLE))")

        self.cursor.execute(
            "WITH c1 AS (SELECT id, f FROM db.flts), c2 AS (SELECT id, f FROM c1) "
            "SELECT id, f > 1.0 FROM c2 ORDER BY id"
        )
        self.assertEqual(self.cursor.fetchall(), [(1, False), (2, True), (3, False)])

        self.cursor.execute(
            "WITH c1 AS (SELECT id, f FROM db.flts) "
            "SELECT id, f > 1.0 FROM (SELECT id, f FROM c1) sub ORDER BY id"
        )
        self.assertEqual(self.cursor.fetchall(), [(1, False), (2, True), (3, False)])

    def test_nan_rewrite_propagates_through_except_intersect_and_union_aliases(self):
        self.cursor.execute("CREATE TABLE db.flts (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.flts VALUES (1, 0.5), (2, 2.5), (3, CAST('NaN' AS DOUBLE))")
        self.cursor.execute("CREATE TABLE db.flts2 (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.flts2 VALUES (1, 0.5), (2, 2.5), (3, CAST('NaN' AS DOUBLE))")
        self.cursor.execute("CREATE TABLE db.ints (id INT, x INT)")
        self.cursor.execute("INSERT INTO db.ints VALUES (10, 0)")

        self.cursor.execute(
            "SELECT id, u.v > 1.0 FROM ("
            "SELECT id, x AS v FROM db.ints UNION ALL SELECT id, f AS w FROM db.flts"
            ") u ORDER BY id"
        )
        self.assertEqual(self.cursor.fetchall(), [(1, False), (2, True), (3, False), (10, False)])

        self.cursor.execute(
            "SELECT id, u.f > 1.0 FROM ("
            "SELECT id, f FROM db.flts EXCEPT SELECT id, f FROM db.flts2 WHERE id = 1"
            ") u ORDER BY id"
        )
        self.assertEqual(self.cursor.fetchall(), [(2, True), (3, False)])

        self.cursor.execute(
            "SELECT id, u.f > 1.0 FROM ("
            "SELECT id, f FROM db.flts INTERSECT SELECT id, f FROM db.flts2"
            ") u ORDER BY id"
        )
        self.assertEqual(self.cursor.fetchall(), [(1, False), (2, True), (3, False)])

    def test_view_leaf_collision_rewrites_three_part_struct_reference(self):
        self.catalog.create_namespace("db2")
        self.cursor.execute("CREATE TABLE db.st (id INT, meta STRUCT<k: INT>)")
        self.cursor.execute("INSERT INTO db.st SELECT 1, STRUCT(10 AS k)")
        self.cursor.execute("CREATE VIEW db.v AS SELECT id, meta FROM db.st")
        self.cursor.execute("CREATE TABLE db2.st2 (id INT)")
        self.cursor.execute("INSERT INTO db2.st2 VALUES (1)")
        self.cursor.execute("CREATE VIEW db2.v AS SELECT id FROM db2.st2")

        self.cursor.execute("SELECT v.meta.k FROM db.v WHERE EXISTS (SELECT 1 FROM db2.v WHERE db2.v.id = v.id)")
        self.assertEqual(self.cursor.fetchall(), [(10,)])

    def test_fast_count_uses_native_pushdown_for_three_part_qualified_predicate(self):
        self.cursor.execute("CREATE TABLE db.fc3 (id INT)")
        self.cursor.execute("INSERT INTO db.fc3 VALUES (1), (2), (3)")
        with patch.object(self.cursor._query, "build_select_relation", side_effect=AssertionError("should use fast count")):
            self.cursor.execute("SELECT COUNT(*) FROM db.fc3 WHERE db.fc3.id = 2")
            self.assertEqual(self.cursor.fetchall(), [(1,)])

    def test_nan_rewrite_does_not_apply_isnan_to_varchar_having_alias_shadowing_float_col(self):
        self.cursor.execute("CREATE TABLE db.nan_alias_sh (id INT, f DOUBLE, s STRING)")
        self.cursor.execute("INSERT INTO db.nan_alias_sh VALUES (1, 1.0, 'hello'), (2, CAST('NaN' AS DOUBLE), 'world')")
        self.cursor.execute("SELECT s AS f FROM db.nan_alias_sh GROUP BY s HAVING f > 'a' ORDER BY f")
        self.assertEqual(self.cursor.fetchall(), [("hello",), ("world",)])

    def test_nan_rewrite_does_not_apply_isnan_to_joined_table_column_matching_struct_float_field(self):
        self.cursor.execute("CREATE TABLE db.t_has_st (id INT, st STRUCT<f: DOUBLE>)")
        self.cursor.execute("INSERT INTO db.t_has_st SELECT 1, STRUCT(2.0 AS f) UNION ALL SELECT 2, STRUCT(CAST('NaN' AS DOUBLE) AS f)")
        self.cursor.execute("CREATE TABLE db.st (id INT, f STRING)")
        self.cursor.execute("INSERT INTO db.st VALUES (1, 'zebra'), (2, 'alpha')")
        self.cursor.execute("SELECT st.id FROM db.t_has_st JOIN db.st ON db.t_has_st.id = db.st.id WHERE st.f > 'm'")
        self.assertEqual(self.cursor.fetchall(), [(1,)])

    def test_nan_rewrite_does_not_apply_isnan_to_union_widened_to_varchar(self):
        self.cursor.execute("CREATE TABLE db.u_flt_str (id INT, f DOUBLE, s STRING)")
        self.cursor.execute("INSERT INTO db.u_flt_str VALUES (1, 1.0, 'hello')")
        self.cursor.execute(
            "SELECT u.x FROM (SELECT f AS x FROM db.u_flt_str UNION ALL SELECT s AS x FROM db.u_flt_str) u "
            "WHERE u.x > 'a' ORDER BY u.x"
        )
        self.assertEqual(self.cursor.fetchall(), [("hello",)])

    def test_nan_rewrite_handles_values_cte_scalar_star_subquery_and_scientific_nan(self):
        self.cursor.execute("WITH v(x) AS (VALUES (CAST('NaN' AS DOUBLE)), (1.0)) SELECT x FROM v WHERE x > 0.0")
        self.assertEqual(self.cursor.fetchall(), [(1.0,)])

        self.cursor.execute("CREATE TABLE db.one_dbl (x DOUBLE)")
        self.cursor.execute("INSERT INTO db.one_dbl VALUES (CAST('NaN' AS DOUBLE))")
        self.cursor.execute("SELECT id FROM db.t1 WHERE (SELECT * FROM db.one_dbl LIMIT 1) > 0.0")
        self.assertEqual(self.cursor.fetchall(), [])

        self.cursor.execute("SELECT id FROM db.t1 WHERE (0e0 / 0e0) > 0.0")
        self.assertEqual(self.cursor.fetchall(), [])

    def test_nan_rewrite_handles_quantified_all_comparison(self):
        self.cursor.execute("CREATE TABLE db.q_all_l (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.q_all_l VALUES (1, 1.0), (2, CAST('NaN' AS DOUBLE))")
        self.cursor.execute("CREATE TABLE db.q_all_r (x DOUBLE)")
        self.cursor.execute("INSERT INTO db.q_all_r VALUES (5.0), (10.0)")
        self.cursor.execute("SELECT id FROM db.q_all_l WHERE f > ALL (SELECT x FROM db.q_all_r) ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [])

    def test_cte_same_name_as_physical_table_under_use_namespace(self):
        self.cursor.execute("USE db")
        self.cursor.execute("WITH t1 AS (SELECT id FROM t1 WHERE id = 1) SELECT id FROM t1")
        self.assertEqual(self.cursor.fetchall(), [(1,)])

        self.cursor.execute("SELECT id FROM t1 WHERE id IN (WITH t1 AS (SELECT 2 AS id) SELECT id FROM t1)")
        self.assertEqual(self.cursor.fetchall(), [(2,)])

    def test_binary_and_varbinary_casts_execute_in_duckdb_queries_and_views(self):
        self.cursor.execute("SELECT CAST(X'0102' AS BINARY(2)), CAST(X'aabb' AS VARBINARY(16))")
        self.assertEqual(self.cursor.fetchall(), [(b"\x01\x02", b"\xaa\xbb")])

        self.cursor.execute(
            "CREATE VIEW db.v_bin_cast AS SELECT CAST(X'0304' AS BINARY(2)) AS fb, CAST(X'ccdd' AS VARBINARY(8)) AS vb"
        )
        self.cursor.execute("SELECT fb, vb FROM db.v_bin_cast")
        self.assertEqual(self.cursor.fetchall(), [(b"\x03\x04", b"\xcc\xdd")])

    def test_nan_rewrite_does_not_leak_float_col_from_anti_or_semi_join(self):
        self.cursor.execute("CREATE TABLE db.aj_str (id INT, x STRING)")
        self.cursor.execute("INSERT INTO db.aj_str VALUES (1, 'hello'), (2, 'world')")
        self.cursor.execute("CREATE TABLE db.aj_flt (id INT, x DOUBLE)")
        self.cursor.execute("INSERT INTO db.aj_flt VALUES (1, 1.5)")

        with self.subTest("anti_join"):
            self.cursor.execute(
                "SELECT id FROM db.aj_str ANTI JOIN db.aj_flt ON aj_str.id = aj_flt.id WHERE x > 'a'"
            )
            self.assertEqual(self.cursor.fetchall(), [(2,)])

        with self.subTest("semi_join"):
            self.cursor.execute(
                "SELECT id FROM db.aj_str SEMI JOIN db.aj_flt ON aj_str.id = aj_flt.id WHERE x > 'a'"
            )
            self.assertEqual(self.cursor.fetchall(), [(1,)])

    def test_nan_rewrite_handles_array_map_float_elements_any_array_and_int_division(self):
        with self.subTest("array_double_index"):
            self.cursor.execute("CREATE TABLE db.arr_nan (id INT, arr ARRAY<DOUBLE>)")
            self.cursor.execute(
                "INSERT INTO db.arr_nan VALUES (1, ARRAY(CAST('NaN' AS DOUBLE))), (2, ARRAY(2.0))"
            )
            self.cursor.execute("SELECT id FROM db.arr_nan WHERE arr[0] > 0.0 ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(2,)])

        with self.subTest("map_double_lookup"):
            self.cursor.execute("CREATE TABLE db.map_nan (id INT, m MAP<STRING, DOUBLE>)")
            self.cursor.execute(
                "INSERT INTO db.map_nan VALUES (1, MAP('k', CAST('NaN' AS DOUBLE))), (2, MAP('k', 2.0))"
            )
            self.cursor.execute("SELECT id FROM db.map_nan WHERE m['k'] > 0.0 ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(2,)])

        with self.subTest("quantified_any_on_float_array"):
            self.cursor.execute("CREATE TABLE db.any_arr_nan (id INT, f DOUBLE, arr ARRAY<DOUBLE>)")
            self.cursor.execute(
                "INSERT INTO db.any_arr_nan VALUES (1, 1.0, ARRAY(CAST('NaN' AS DOUBLE))), (2, 1.0, ARRAY(2.0))"
            )
            self.cursor.execute("SELECT id FROM db.any_arr_nan WHERE f < ANY (arr) ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(2,)])
            self.cursor.execute("SELECT id FROM db.any_arr_nan WHERE 1 < ANY (arr) ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(2,)])

        with self.subTest("integer_division_producing_nan"):
            self.cursor.execute("CREATE TABLE db.div_nan (id INT, a INT, b INT)")
            self.cursor.execute("INSERT INTO db.div_nan VALUES (1, 0, 0), (2, 10, 2), (3, 1, 2)")
            self.cursor.execute("SELECT id FROM db.div_nan WHERE a / b > 1.0 ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(2,)])

    def test_window_stream_materialization_narrowed_to_partitioned_unordered_aggregates(self):
        self.cursor.execute("CREATE TABLE db.win_n (id INT, grp STRING, v DOUBLE)")
        self.cursor.execute(
            "INSERT INTO db.win_n VALUES (1, 'a', 10.0), (2, 'a', 20.0), (3, 'b', 30.0), (4, 'b', 40.0)"
        )
        self.cursor.execute("CREATE TABLE db.win_aux (k INT)")
        self.cursor.execute("INSERT INTO db.win_aux VALUES (5)")

        calls = []
        orig_reg = self.cursor._query.register_single_table

        def _spy_reg(*args, **kwargs):
            origin = kwargs.get("origin_table") if "origin_table" in kwargs else args[0]
            mat = kwargs.get("materialize", False)
            calls.append((origin, mat))
            return orig_reg(*args, **kwargs)

        with patch.object(self.cursor._query, "register_single_table", side_effect=_spy_reg):
            calls.clear()
            self.cursor.execute("SELECT id, ROW_NUMBER() OVER (ORDER BY id) FROM db.win_n ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, 1), (2, 2), (3, 3), (4, 4)])
            self.assertEqual(calls, [("db.win_n", False)])

            calls.clear()
            self.cursor.execute("SELECT id, SUM(v) OVER (ORDER BY id) FROM db.win_n ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, 10.0), (2, 30.0), (3, 60.0), (4, 100.0)])
            self.assertEqual(calls, [("db.win_n", False)])

            calls.clear()
            self.cursor.execute("SELECT id, SUM(v) OVER () FROM db.win_n ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, 100.0), (2, 100.0), (3, 100.0), (4, 100.0)])
            self.assertEqual(calls, [("db.win_n", False)])

            calls.clear()
            self.cursor.execute(
                "SELECT t1.id, SUM(t1.v) OVER (PARTITION BY t1.grp), (SELECT MAX(k) FROM db.win_aux) "
                "FROM db.win_n t1 ORDER BY t1.id"
            )
            self.assertEqual(
                self.cursor.fetchall(),
                [(1, 30.0, 5), (2, 30.0, 5), (3, 70.0, 5), (4, 70.0, 5)],
            )
            mat_by_tbl = dict(calls)
            self.assertFalse(mat_by_tbl["db.win_n"])
            self.assertFalse(mat_by_tbl["db.win_aux"])

    def test_order_by_limit_returns_rows_with_nulls_first_and_non_nulls(self):
        self.cursor.execute("CREATE TABLE db.ord_lim (id INT)")
        self.cursor.execute("INSERT INTO db.ord_lim VALUES (1), (2), (3), (4), (5)")

        with self.subTest("asc_limit"):
            self.cursor.execute("SELECT id FROM db.ord_lim ORDER BY id LIMIT 3")
            self.assertEqual(self.cursor.fetchall(), [(1,), (2,), (3,)])

        with self.subTest("desc_nulls_first_limit"):
            self.cursor.execute("SELECT id FROM db.ord_lim ORDER BY id DESC NULLS FIRST LIMIT 3")
            self.assertEqual(self.cursor.fetchall(), [(5,), (4,), (3,)])

        with self.subTest("nulls_and_non_nulls"):
            self.cursor.execute("CREATE TABLE db.ord_lim_null (id INT)")
            self.cursor.execute("INSERT INTO db.ord_lim_null VALUES (NULL), (2), (1), (4), (3)")
            self.cursor.execute("SELECT id FROM db.ord_lim_null ORDER BY id LIMIT 3")
            self.assertEqual(self.cursor.fetchall(), [(None,), (1,), (2,)])

    def test_pivot_column_pruning_preserves_pivot_and_grouping_columns(self):
        self.cursor.execute("CREATE TABLE db.pv1 (id INT, grp INT, x INT)")
        self.cursor.execute("INSERT INTO db.pv1 VALUES (1, 0, 10), (2, 1, 20)")

        with self.subTest("subquery_pivot"):
            self.cursor.execute("SELECT * FROM (PIVOT db.pv1 ON grp USING COUNT(x))")
            self.assertEqual(sorted(self.cursor.fetchall()), [(1, 1, 0), (2, 0, 1)])

        with self.subTest("non_star_pivot_grouping"):
            self.cursor.execute("CREATE TABLE db.pv2 (id INT, grp STRING, x INT, a INT)")
            self.cursor.execute(
                "INSERT INTO db.pv2 VALUES (1, 'a', 10, 0), (1, 'b', 20, 0), (2, 'a', 30, 0), (2, 'b', 40, 0)"
            )
            self.cursor.execute("SELECT a FROM db.pv2 PIVOT (SUM(x) FOR grp IN ('a'))")
            self.assertEqual(sorted(self.cursor.fetchall()), [(0,), (0,)])

    def test_nan_rewrite_correlated_outer_float_and_select_aliases_in_where_qualify(self):
        self.cursor.execute("CREATE TABLE db.outer_f (id INT, f DOUBLE)")
        self.cursor.execute(
            "INSERT INTO db.outer_f VALUES (1, 1.0), (2, CAST('nan' AS DOUBLE)), (3, 10.0)"
        )
        self.cursor.execute("CREATE TABLE db.inner_i (id INT, x INT)")
        self.cursor.execute("INSERT INTO db.inner_i VALUES (1, 10), (2, 20), (3, 30)")

        with self.subTest("correlated_unqualified_outer_float"):
            self.cursor.execute(
                "SELECT outer_t.id FROM db.outer_f outer_t "
                "WHERE EXISTS (SELECT 1 FROM db.inner_i inner_t WHERE inner_t.id = outer_t.id AND f > 5.0) "
                "ORDER BY outer_t.id"
            )
            self.assertEqual(self.cursor.fetchall(), [(3,)])

        with self.subTest("qualify_float_select_alias"):
            self.cursor.execute(
                "SELECT id, MAX(f) OVER (PARTITION BY id) AS val FROM db.outer_f QUALIFY val > 5.0 ORDER BY id"
            )
            self.assertEqual(self.cursor.fetchall(), [(3, 10.0)])

        with self.subTest("where_float_select_alias"):
            self.cursor.execute("SELECT id, f + 0.0 AS val FROM db.outer_f WHERE val > 5.0 ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(3, 10.0)])

    def test_nan_rewrite_within_group_mode_and_named_struct_float_comparisons(self):
        self.cursor.execute("CREATE TABLE db.nf_agg (id INT, f DOUBLE)")
        self.cursor.execute(
            "INSERT INTO db.nf_agg VALUES (1, 1.0), (2, CAST('nan' AS DOUBLE)), (3, 10.0)"
        )

        with self.subTest("percentile_cont"):
            self.cursor.execute(
                "SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY f) > 5.0 FROM db.nf_agg WHERE id = 2"
            )
            self.assertEqual(self.cursor.fetchall(), [(False,)])

        with self.subTest("percentile_disc"):
            self.cursor.execute(
                "SELECT PERCENTILE_DISC(0.5) WITHIN GROUP (ORDER BY f) > 5.0 FROM db.nf_agg WHERE id = 2"
            )
            self.assertEqual(self.cursor.fetchall(), [(False,)])

        with self.subTest("mode"):
            self.cursor.execute("SELECT MODE(f) > 5.0 FROM db.nf_agg WHERE id = 2")
            self.assertEqual(self.cursor.fetchall(), [(False,)])

        with self.subTest("named_struct"):
            self.cursor.execute("SELECT id FROM db.nf_agg WHERE named_struct('a', f).a > 5.0 ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(3,)])

    def test_concurrent_selects_do_not_deadlock_at_io_thread_count(self):
        self.cursor.execute("CREATE TABLE db.conc_t (id INT, v INT)")
        for base in (0, 500):
            self.cursor.execute(
                f"INSERT INTO db.conc_t SELECT CAST(i + {base} AS INT), CAST((i + {base}) * 2 AS INT) "
                "FROM range(500) AS r(i)"
            )

        n_workers = max(pa.io_thread_count() + 2, 10)
        barrier = threading.Barrier(n_workers)
        results = []
        errors = []
        res_lock = threading.Lock()
        uri = self.catalog.properties["uri"]
        wh = self.catalog.properties["warehouse"]

        def _worker():
            from engines.iceberg.client import connect
            conn = None
            try:
                conn = connect("sql", uri=uri, warehouse=wh, duckdb_threads=1)
                cur = conn.cursor()
                # Warm metadata and synchronize concurrent scan + DuckDB execution
                barrier.wait(timeout=5.0)
                cur.execute("SELECT COUNT(*), SUM(v) FROM db.conc_t")
                row = cur.fetchone()
                with res_lock:
                    results.append(row)
                cur.close()
            except Exception as exc:
                with res_lock:
                    errors.append(repr(exc))
            finally:
                if conn is not None:
                    conn.close()

        threads = [threading.Thread(target=_worker, daemon=True) for _ in range(n_workers)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=15.0)
        alive = sum(1 for th in threads if th.is_alive())
        self.assertEqual(alive, 0, "Concurrent Iceberg SELECTs hung (deadlock)")
        self.assertEqual(errors, [])
        self.assertEqual(results, [(1000, 999000)] * n_workers)

    def test_single_cursor_multi_table_join_does_not_deadlock(self):
        n_scans = max(pa.io_thread_count() + 2, 10)
        self.cursor.execute("CREATE TABLE db.j_t (id INT, v INT)")
        self.cursor.execute("INSERT INTO db.j_t VALUES (1, 10), (2, 20)")
        self.cursor.execute("INSERT INTO db.j_t VALUES (3, 30), (4, 40)")

        aliases = [f"a{i}" for i in range(n_scans)]
        joins = " ".join(f"JOIN db.j_t {al} ON a0.id = {al}.id" for al in aliases[1:])
        sql = f"SELECT a0.id, a0.v FROM db.j_t a0 {joins} ORDER BY a0.id"

        done = []
        err = []

        def _run():
            try:
                self.cursor.execute(sql)
                done.append(self.cursor.fetchall())
            except Exception as exc:
                err.append(repr(exc))

        th = threading.Thread(target=_run, daemon=True)
        th.start()
        th.join(timeout=15.0)
        self.assertFalse(th.is_alive(), "Single-cursor multi-table join deadlocked")
        self.assertEqual(err, [])
        self.assertEqual(done, [[(1, 10), (2, 20), (3, 30), (4, 40)]])

    def test_hybrid_spill_threshold_promotes_large_scan_to_temp_table_and_cleans_up(self):
        from uuid import UUID

        self.cursor.execute("CREATE TABLE db.sp_t (id INT, f DOUBLE, u UUID, s STRUCT<a: INT, b: STRING>)")
        df = pd.DataFrame({
            "id": list(range(1, 51)),
            "f": [float(i) if i != 2 else float("nan") for i in range(1, 51)],
            "u": [str(UUID(int=i)) for i in range(1, 51)],
            "s": [{"a": i, "b": f"row_{i}"} for i in range(1, 51)],
        })
        self.cursor.execute("INSERT INTO db.sp_t", df=df)

        # High threshold stays on zero-copy pa.Table path
        fast_cur = self.make_cursor(flush_threshold_bytes=64 * 1024 * 1024)
        try:
            fast_cur.execute("SELECT COUNT(*), MIN(id), MAX(s.a) FROM db.sp_t WHERE f >= 1.0")
            fast_res = fast_cur.fetchall()
            self.assertGreater(len(fast_cur._query._registered_tables), 0)
            self.assertEqual(len(fast_cur._query._temp_tables), 0)
            self.assertIsNone(fast_cur._query._temp_dir)
        finally:
            fast_cur.close()

        # Tiny threshold promotes multi-batch scan into a DuckDB TEMP TABLE with temp_directory cleanup
        spill_cur = self.make_cursor(flush_threshold_bytes=64)
        try:
            spill_cur.execute("SELECT COUNT(*), MIN(id), MAX(s.a) FROM db.sp_t WHERE f >= 1.0")
            spill_res = spill_cur.fetchall()
            self.assertEqual(spill_res, fast_res)
            self.assertGreater(len(spill_cur._query._temp_tables), 0)
            temp_dir = spill_cur._query._temp_dir
            self.assertIsNotNone(temp_dir)
            self.assertTrue(os.path.isdir(temp_dir))

            spill_cur._clear_cursor_state()
            self.assertEqual(len(spill_cur._query._temp_tables), 0)
            self.assertEqual(len(spill_cur._query._registered_tables), 0)
        finally:
            spill_cur.close()
        self.assertIsNone(spill_cur._query._temp_dir)
        self.assertFalse(os.path.exists(temp_dir))

    def test_nested_uuid_empty_table_limit_zero_view_and_spill_do_not_crash(self):
        table_ddls = [
            ("db.nu_struct", "CREATE TABLE db.nu_struct (id INT, s STRUCT<a: INT, u: UUID>)"),
            ("db.nu_list", "CREATE TABLE db.nu_list (id INT, arr ARRAY<UUID>)"),
            ("db.nu_map", "CREATE TABLE db.nu_map (id INT, m MAP<STRING, UUID>)"),
        ]
        for tname, ddl in table_ddls:
            self.cursor.execute(ddl)
            with self.subTest(table=tname, op="empty_select"):
                self.cursor.execute(f"SELECT * FROM {tname}")
                self.assertEqual(self.cursor.fetchall(), [])
            with self.subTest(table=tname, op="limit_zero"):
                self.cursor.execute(f"SELECT * FROM {tname} LIMIT 0")
                self.assertEqual(self.cursor.fetchall(), [])
            with self.subTest(table=tname, op="create_view"):
                self.cursor.execute(f"CREATE VIEW {tname}_v AS SELECT * FROM {tname}")

        self.cursor.execute(
            "INSERT INTO db.nu_struct VALUES (1, named_struct('a', 1, 'u', '11111111-1111-1111-1111-111111111111'))"
        )
        with self.subTest(table="db.nu_struct", op="uncommitted_truncate_select"):
            self.cursor.begin()
            try:
                self.cursor.execute("TRUNCATE TABLE db.nu_struct")
                self.cursor.execute("SELECT * FROM db.nu_struct")
                self.assertEqual(self.cursor.fetchall(), [])
            finally:
                self.cursor.rollback()

        with self.subTest(table="db.nu_struct", op="temp_table_spill"):
            spill_cur = self.make_cursor(flush_threshold_bytes=1)
            try:
                spill_cur.execute("SELECT * FROM db.nu_struct")
                rows = spill_cur.fetchall()
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0][0], 1)
            finally:
                spill_cur.close()

    def test_expand_views_preserves_pivot_unpivot_and_tablesample(self):
        self.cursor.execute("CREATE TABLE db.pv_src (k STRING, v INT)")
        self.cursor.execute("INSERT INTO db.pv_src VALUES ('a', 10), ('b', 20)")
        self.cursor.execute("CREATE VIEW db.pv_view AS SELECT k, v FROM db.pv_src")

        with self.subTest("pivot_on_view"):
            self.cursor.execute("SELECT * FROM db.pv_view PIVOT (SUM(v) FOR k IN ('a', 'b'))")
            self.assertEqual(self.cursor.fetchall(), [(10, 20)])

        self.cursor.execute("CREATE TABLE db.uv_src (id INT, a INT, b INT)")
        self.cursor.execute("INSERT INTO db.uv_src VALUES (1, 10, 20)")
        self.cursor.execute("CREATE VIEW db.uv_view AS SELECT id, a, b FROM db.uv_src")

        with self.subTest("unpivot_on_view"):
            self.cursor.execute("SELECT * FROM db.uv_view UNPIVOT (val FOR col IN (a, b)) ORDER BY col")
            self.assertEqual(self.cursor.fetchall(), [(1, "a", 10), (1, "b", 20)])

        with self.subTest("tablesample_on_view"):
            self.cursor.execute("SELECT * FROM db.uv_view TABLESAMPLE 0 PERCENT")
            self.assertEqual(self.cursor.fetchall(), [])

    def test_nan_rewrite_handles_select_star_replace_and_exclude(self):
        self.cursor.execute("CREATE TABLE db.nr_star (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.nr_star VALUES (1, CAST('NaN' AS DOUBLE)), (2, 2.0)")

        with self.subTest("replace_float_with_varchar"):
            self.cursor.execute(
                "SELECT * FROM (SELECT * REPLACE (CAST(f AS VARCHAR) AS f) FROM db.nr_star) sub "
                "WHERE sub.f > '1' ORDER BY sub.id"
            )
            self.assertEqual(self.cursor.fetchall(), [(1, "nan"), (2, "2.0")])

        with self.subTest("exclude_float_and_join_varchar"):
            self.cursor.execute(
                "SELECT s1.id, f FROM (SELECT * EXCLUDE (f) FROM db.nr_star) s1 "
                "JOIN (SELECT 'z' AS f) s2 ON TRUE WHERE f > 'a' ORDER BY s1.id"
            )
            self.assertEqual(self.cursor.fetchall(), [(1, "z"), (2, "z")])

        with self.subTest("replace_int_with_double_nan"):
            self.cursor.execute(
                "SELECT sub.id FROM (SELECT * REPLACE (CASE WHEN id = 1 THEN CAST('NaN' AS DOUBLE) "
                "ELSE CAST(id AS DOUBLE) END AS id) FROM db.nr_star) sub WHERE sub.id > 1.0 ORDER BY sub.id"
            )
            self.assertEqual(self.cursor.fetchall(), [(2.0,)])

    def test_nan_rewrite_handles_union_by_name_swapped_and_asymmetric_columns(self):
        self.cursor.execute("CREATE TABLE db.nr_u1 (s STRING, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.nr_u1 VALUES ('b', CAST('NaN' AS DOUBLE)), ('c', 2.0)")
        self.cursor.execute("CREATE TABLE db.nr_u2 (f DOUBLE, s STRING)")
        self.cursor.execute("INSERT INTO db.nr_u2 VALUES (3.0, 'd'), (CAST('NaN' AS DOUBLE), 'e')")

        with self.subTest("swapped_columns_select_cmp"):
            self.cursor.execute(
                "SELECT u.s, u.f > 1.0 FROM "
                "(SELECT s, f FROM db.nr_u1 UNION ALL BY NAME SELECT f, s FROM db.nr_u2) u ORDER BY u.s"
            )
            self.assertEqual(
                self.cursor.fetchall(),
                [("b", False), ("c", True), ("d", True), ("e", False)],
            )

        with self.subTest("swapped_columns_or_where"):
            self.cursor.execute(
                "SELECT u.s FROM "
                "(SELECT s, f FROM db.nr_u1 UNION ALL BY NAME SELECT f, s FROM db.nr_u2) u "
                "WHERE u.f > 1.0 OR u.s = 'z' ORDER BY u.s"
            )
            self.assertEqual(self.cursor.fetchall(), [("c",), ("d",)])

        self.cursor.execute("CREATE TABLE db.nr_u3 (id INT, s STRING)")
        self.cursor.execute("INSERT INTO db.nr_u3 VALUES (1, 'a')")
        self.cursor.execute("CREATE TABLE db.nr_u4 (id INT, g DOUBLE)")
        self.cursor.execute("INSERT INTO db.nr_u4 VALUES (2, CAST('NaN' AS DOUBLE)), (3, 5.0)")

        with self.subTest("asymmetric_columns"):
            self.cursor.execute(
                "SELECT u.id, u.g > 1.0 FROM "
                "(SELECT id, s FROM db.nr_u3 UNION ALL BY NAME SELECT id, g FROM db.nr_u4) u ORDER BY u.id"
            )
            self.assertEqual(self.cursor.fetchall(), [(1, None), (2, False), (3, True)])

    def test_nan_rewrite_handles_unnest_in_from_and_select(self):
        self.cursor.execute("CREATE TABLE db.nr_arr (id INT, arr ARRAY<DOUBLE>)")
        self.cursor.execute(
            "INSERT INTO db.nr_arr VALUES (1, ARRAY(CAST('NaN' AS DOUBLE), 1.0)), (2, ARRAY(0.5))"
        )

        with self.subTest("unnest_in_from"):
            self.cursor.execute(
                "SELECT id, elem FROM db.nr_arr, UNNEST(db.nr_arr.arr) AS u(elem) "
                "WHERE u.elem > 0.0 ORDER BY id, elem"
            )
            self.assertEqual(self.cursor.fetchall(), [(1, 1.0), (2, 0.5)])

        with self.subTest("unnest_in_select_subquery"):
            self.cursor.execute(
                "SELECT id, elem FROM (SELECT id, UNNEST(arr) AS elem FROM db.nr_arr) s "
                "WHERE s.elem > 0.0 ORDER BY id, elem"
            )
            self.assertEqual(self.cursor.fetchall(), [(1, 1.0), (2, 0.5)])

    def test_nan_rewrite_handles_quantified_all_and_some_on_arrays(self):
        self.cursor.execute("CREATE TABLE db.nr_q (id INT, f DOUBLE, arr ARRAY<DOUBLE>)")
        self.cursor.execute(
            "INSERT INTO db.nr_q VALUES "
            "(1, CAST('NaN' AS DOUBLE), ARRAY(1.0)), "
            "(2, 2.0, ARRAY(1.0, 1.5)), "
            "(3, 2.0, ARRAY(1.0, CAST('NaN' AS DOUBLE)))"
        )

        with self.subTest("quantified_all_array"):
            self.cursor.execute("SELECT id, f > ALL (arr) FROM db.nr_q ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, False), (2, True), (3, False)])

        with self.subTest("quantified_some_array"):
            self.cursor.execute("SELECT id, f > SOME (arr) FROM db.nr_q ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, False), (2, True), (3, True)])

    def test_nan_rewrite_quantified_any_on_null_array_returns_null_not_false(self):
        self.cursor.execute("CREATE TABLE db.nr_qnull (id INT, f DOUBLE, arr ARRAY<DOUBLE>)")
        self.cursor.execute("INSERT INTO db.nr_qnull VALUES (1, 2.0, NULL), (2, 2.0, ARRAY(1.0))")
        self.cursor.execute("SELECT id, f > ANY (arr) FROM db.nr_qnull ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, None), (2, True)])

    def test_nan_rewrite_handles_corr_pow_and_list_extract_nan_comparisons(self):
        self.cursor.execute("CREATE TABLE db.nr_ints (id INT, x INT, y INT)")
        self.cursor.execute("INSERT INTO db.nr_ints VALUES (1, 1, 1), (2, 1, 1)")

        with self.subTest("corr_on_int_only_table"):
            self.cursor.execute("SELECT CORR(x, y) > 0 FROM db.nr_ints")
            self.assertEqual(self.cursor.fetchall(), [(False,)])

        with self.subTest("pow_producing_nan_without_float_col"):
            self.cursor.execute("SELECT POW(-1, 0.5) > 0 FROM db.nr_ints LIMIT 1")
            self.assertEqual(self.cursor.fetchall(), [(False,)])

        self.cursor.execute("CREATE TABLE db.nr_ext (id INT, arr ARRAY<DOUBLE>)")
        self.cursor.execute(
            "INSERT INTO db.nr_ext VALUES (1, ARRAY(CAST('NaN' AS DOUBLE), 1.0)), (2, ARRAY(2.0))"
        )

        with self.subTest("list_extract"):
            self.cursor.execute("SELECT id, list_extract(arr, 1) > 0.5 FROM db.nr_ext ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, False), (2, True)])

        with self.subTest("array_extract"):
            self.cursor.execute("SELECT id, array_extract(arr, 1) > 0.5 FROM db.nr_ext ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, False), (2, True)])

    def test_non_ordering_queries_short_circuit_nan_schema_walk(self):
        with patch("engines.iceberg.query.collect_schema_path_info", wraps=__import__("engines.iceberg.nan_rewrite", fromlist=["collect_schema_path_info"]).collect_schema_path_info) as spy_collect:
            self.cursor.execute("SELECT id, note FROM db.t1 WHERE id = 1")
            self.assertEqual(self.cursor.fetchall(), [(1, "alpha")])
            self.assertEqual(spy_collect.call_count, 0)

            self.cursor.execute("SELECT id FROM db.t1 WHERE amt > 10 ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(2,)])
            self.assertEqual(spy_collect.call_count, 1)

    def test_register_batch_stream_unregisters_scratch_on_create_temp_table_error(self):
        schema = pa.schema([("id", pa.int32()), ("val", pa.string())])
        batch = pa.RecordBatch.from_pydict({"id": [1, 2], "val": ["a", "b"]}, schema=schema)
        engine = DuckDBQueryEngine(
            catalog=self.catalog,
            dialect=Iceberg,
            spill_threshold_bytes=1,
        )
        try:
            real_conn = engine._duckdb_conn
            registered_scratch = []
            unregistered_scratch = []

            class _SpyConn:
                def register(self, name, obj):
                    if name.startswith("__iceberg_spill_batch_"):
                        registered_scratch.append(name)
                    return real_conn.register(name, obj)

                def unregister(self, name):
                    if name.startswith("__iceberg_spill_batch_"):
                        unregistered_scratch.append(name)
                    return real_conn.unregister(name)

                def execute(self, sql, *args, **kwargs):
                    if isinstance(sql, str) and sql.startswith("CREATE TEMP TABLE"):
                        raise duckdb.Error("Simulated CREATE TEMP TABLE failure")
                    return real_conn.execute(sql, *args, **kwargs)

                def __getattr__(self, item):
                    return getattr(real_conn, item)

            engine._duckdb_conn = _SpyConn()
            try:
                with self.assertRaises(duckdb.Error):
                    engine.register_batch_stream("spill_err", schema, [batch])
            finally:
                engine._duckdb_conn = real_conn

            self.assertEqual(len(registered_scratch), 1)
            self.assertEqual(unregistered_scratch, registered_scratch)
        finally:
            engine.close()

    def test_select_two_part_column_ref_from_catalog_qualified_view(self):
        self.cursor.execute("CREATE TABLE db.vbase (id INT)")
        self.cursor.execute("INSERT INTO db.vbase VALUES (1), (2)")
        self.cursor.execute("CREATE VIEW db.v AS SELECT id FROM db.vbase")

        self.cursor.execute("SELECT db.v.id FROM default.db.v ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1,), (2,)])

    def test_interval_arithmetic_comparison_does_not_emit_isnan_on_interval(self):
        self.cursor.execute("CREATE TABLE db.ts_t (ts1 TIMESTAMP_NTZ, ts2 TIMESTAMP_NTZ, f DOUBLE)")
        self.cursor.execute(
            "INSERT INTO db.ts_t VALUES (TIMESTAMP_NTZ '2024-01-02 00:00:00', TIMESTAMP_NTZ '2024-01-01 00:00:00', 2.0)"
        )

        queries = [
            "SELECT (ts1 - ts2) / 2 > INTERVAL '1' HOUR FROM db.ts_t",
            "SELECT AVG(ts1 - ts2) > INTERVAL '1' HOUR FROM db.ts_t",
            "SELECT ((ts1 - ts2) * 2e0) > INTERVAL '1' HOUR FROM db.ts_t",
            "SELECT ((ts1 - ts2) * f) > INTERVAL '1' HOUR FROM db.ts_t",
        ]
        for q in queries:
            with self.subTest(query=q):
                self.cursor.execute(q)
                self.assertEqual(self.cursor.fetchall(), [(True,)])

    def test_recursive_cte_float_nan_comparison_follows_ieee754(self):
        self.cursor.execute(
            """
            WITH RECURSIVE r(x) AS (
                SELECT CAST('NaN' AS DOUBLE)
                UNION ALL
                SELECT x FROM r WHERE x < 5.0
            )
            SELECT x > 5.0 FROM r
            """
        )
        self.assertEqual(self.cursor.fetchall(), [(False,)])

    def test_lateral_subquery_float_nan_comparison_follows_ieee754(self):
        self.cursor.execute("CREATE TABLE db.lat_f (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.lat_f VALUES (1, 2.0), (2, CAST('NaN' AS DOUBLE))")

        queries = [
            "SELECT t.id FROM db.lat_f t, LATERAL (SELECT t.f AS x) sub WHERE sub.x > 1.0 ORDER BY t.id",
            "SELECT t.id FROM db.lat_f t CROSS JOIN LATERAL (SELECT t.f AS x) sub WHERE sub.x > 1.0 ORDER BY t.id",
        ]
        for q in queries:
            with self.subTest(query=q):
                self.cursor.execute(q)
                self.assertEqual(self.cursor.fetchall(), [(1,)])

    def test_chained_lateral_select_and_having_aliases_preserve_float_nan_semantics(self):
        self.cursor.execute("CREATE TABLE db.chain_f (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.chain_f VALUES (1, CAST('NaN' AS DOUBLE)), (2, 5.0)")

        with self.subTest("select_chained_alias"):
            self.cursor.execute(
                "SELECT id, f AS a, a + 1 AS b, b > 1.0 AS cmp FROM db.chain_f ORDER BY id"
            )
            rows = self.cursor.fetchall()
            self.assertEqual([(r[0], r[3]) for r in rows], [(1, False), (2, True)])

        with self.subTest("having_chained_alias"):
            self.cursor.execute(
                "SELECT id, MAX(f) AS m, m + 1 AS m2 FROM db.chain_f GROUP BY id HAVING m2 > 1.0 ORDER BY id"
            )
            rows = self.cursor.fetchall()
            self.assertEqual([r[0] for r in rows], [2])

    def test_first_class_float_sql_functions_preserve_nan_semantics(self):
        self.cursor.execute("CREATE TABLE db.fn_nan (x DOUBLE, y DOUBLE)")
        self.cursor.execute("INSERT INTO db.fn_nan VALUES (CAST('NaN' AS DOUBLE), 1.0), (2.0, 3.0)")

        queries = [
            "SELECT COVAR_POP(x, y) > 0 FROM db.fn_nan",
            "SELECT COVAR_SAMP(x, y) > 0 FROM db.fn_nan",
            "SELECT REGR_AVGX(y, x) > 0 FROM db.fn_nan",
            "SELECT DEGREES(x) > 0 FROM db.fn_nan WHERE isnan(x)",
            "SELECT RADIANS(x) > 0 FROM db.fn_nan WHERE isnan(x)",
            "SELECT ASINH(x) > 0 FROM db.fn_nan WHERE isnan(x)",
        ]
        for q in queries:
            with self.subTest(query=q):
                self.cursor.execute(q)
                self.assertEqual(self.cursor.fetchall(), [(False,)])

    def test_nan_rewrite_evaluates_non_trivial_comparison_operands_once_and_keeps_simple_column_compact(self):
        from engines.iceberg.nan_rewrite import rewrite_float_nan_comparisons

        self.cursor.execute("CREATE TABLE db.nan_once (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.nan_once VALUES (1, 1.0), (2, CAST('NaN' AS DOUBLE))")

        # Non-trivial operand with a subquery must be bound once via LIST_TRANSFORM, not duplicated 3x
        with patch.object(
            self.cursor._query,
            "register_single_table",
            wraps=self.cursor._query.register_single_table,
        ) as spy_reg:
            self.cursor.execute(
                "SELECT (SELECT MAX(f) FROM db.nan_once) > 0.5 FROM db.nan_once LIMIT 1"
            )
            self.assertEqual(self.cursor.fetchall(), [(False,)])
            self.assertEqual(spy_reg.call_count, 2)  # once for outer table, once (not 3x!) for subquery

        # Verify LIST_TRANSFORM + single-eval AST structure and compact column fast path directly
        ast_nontriv = parse_one("SELECT f + 1.0 > 1.5 FROM db.t", read=Iceberg)
        rewrite_float_nan_comparisons(ast_nontriv, float_cols_by_alias={"t": {"f"}}, all_cols_by_alias={"t": {"f"}})
        sql_nontriv = ast_nontriv.sql(IcebergDuckDB)
        self.assertIn("LIST_TRANSFORM", sql_nontriv)
        self.assertEqual(sql_nontriv.count("f + 1.0"), 1)

        ast_triv = parse_one("SELECT f > 1.5 FROM db.t", read=Iceberg)
        rewrite_float_nan_comparisons(ast_triv, float_cols_by_alias={"t": {"f"}}, all_cols_by_alias={"t": {"f"}})
        sql_triv = ast_triv.sql(IcebergDuckDB)
        self.assertNotIn("LIST_TRANSFORM", sql_triv)
        self.assertNotIn("IS NULL", sql_triv)
        self.assertIn("ISNAN", sql_triv)

    def test_txn_read_your_own_writes_after_add_and_drop_column(self):
        with self.subTest("add_column"):
            self.cursor.execute("CREATE TABLE db.t_add (id INT, s STRING)")
            self.cursor.execute("INSERT INTO db.t_add VALUES (1, 'a')")
            self.cursor.execute("ALTER TABLE db.t_add ADD COLUMN extra INT")

            self.cursor.begin()
            try:
                self.cursor.execute("INSERT INTO db.t_add VALUES (2, 'b', 99)")
                self.cursor.execute("SELECT * FROM db.t_add ORDER BY id")
                self.assertEqual(self.cursor.fetchall(), [(1, "a", None), (2, "b", 99)])
                self.cursor.commit()
            finally:
                if self.cursor._txn.is_active:
                    self.cursor.rollback()

        with self.subTest("drop_column"):
            self.cursor.execute("CREATE TABLE db.t_drop (id INT, s STRING)")
            self.cursor.execute("INSERT INTO db.t_drop VALUES (1, 'a')")
            self.cursor.execute("ALTER TABLE db.t_drop DROP COLUMNS (s)")

            self.cursor.begin()
            try:
                self.cursor.execute("INSERT INTO db.t_drop VALUES (2)")
                self.cursor.execute("SELECT * FROM db.t_drop ORDER BY id")
                self.assertEqual(self.cursor.fetchall(), [(1,), (2,)])
                self.cursor.commit()
            finally:
                if self.cursor._txn.is_active:
                    self.cursor.rollback()

    def test_txn_read_your_own_writes_after_widen_int_to_bigint(self):
        self.cursor.execute("CREATE TABLE db.t (id INT, v INT)")
        self.cursor.execute("INSERT INTO db.t VALUES (1, 10)")
        self.cursor.execute("ALTER TABLE db.t ALTER COLUMN v TYPE BIGINT")

        self.cursor.begin()
        self.cursor.execute("INSERT INTO db.t VALUES (2, 5000000000)")
        self.cursor.execute("SELECT id, v FROM db.t ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 10), (2, 5000000000)])
        self.cursor.commit()

    def test_fast_count_in_txn_after_add_column(self):
        self.cursor.execute("CREATE TABLE db.t (id INT, p STRING) PARTITIONED BY (p)")
        self.cursor.execute("INSERT INTO db.t VALUES (1, 'a'), (2, 'b')")
        self.cursor.execute("ALTER TABLE db.t ADD COLUMN extra INT")

        self.cursor.begin()
        self.cursor.execute("INSERT INTO db.t SELECT 3, 'c', 1 WHERE 1 = 0")
        self.cursor.execute("SELECT COUNT(*) FROM db.t WHERE extra IS NULL")
        self.assertEqual(self.cursor.fetchall(), [(2,)])
        self.cursor.rollback()

    def test_column_pruning_correlated_outer_col_in_having_and_order_agg(self):
        self.cursor.execute("CREATE TABLE db.prune_outer (id INT, outer_col INT)")
        self.cursor.execute("CREATE TABLE db.prune_inner (g INT)")
        self.cursor.execute("INSERT INTO db.prune_outer VALUES (1, 10), (2, -5)")
        self.cursor.execute("INSERT INTO db.prune_inner VALUES (1)")

        with self.subTest("having_agg"):
            self.cursor.execute(
                "SELECT prune_outer.id FROM db.prune_outer "
                "GROUP BY prune_outer.id "
                "HAVING EXISTS (SELECT 1 AS outer_col FROM db.prune_inner GROUP BY prune_inner.g HAVING SUM(outer_col) > 0)"
            )
            self.assertEqual(self.cursor.fetchall(), [(1,)])

        with self.subTest("order_agg"):
            self.cursor.execute(
                "SELECT prune_outer.id FROM db.prune_outer "
                "GROUP BY prune_outer.id "
                "HAVING EXISTS (SELECT 1 AS outer_col FROM db.prune_inner GROUP BY prune_inner.g ORDER BY SUM(outer_col) DESC) "
                "ORDER BY prune_outer.id"
            )
            self.assertEqual(self.cursor.fetchall(), [(1,), (2,)])

    def test_nan_rewrite_quantified_any_over_values_and_parenthesized_subquery(self):
        self.cursor.execute("CREATE TABLE db.t (id INT, f DOUBLE)")
        self.cursor.execute("CREATE TABLE db.s (v DOUBLE)")
        self.cursor.execute("INSERT INTO db.t VALUES (1, 0.5), (2, 5.0), (3, CAST('NaN' AS DOUBLE))")
        self.cursor.execute("INSERT INTO db.s VALUES (1.0), (CAST('NaN' AS DOUBLE))")

        with self.subTest("any_values"):
            self.cursor.execute(
                "SELECT id FROM db.t WHERE f > ANY (VALUES (1.0), (CAST('NaN' AS DOUBLE))) ORDER BY id"
            )
            self.assertEqual(self.cursor.fetchall(), [(2,)])

        with self.subTest("any_double_paren_subquery"):
            self.cursor.execute("SELECT id FROM db.t WHERE f > ANY ((SELECT v FROM db.s)) ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(2,)])

    def test_nan_rewrite_container_expressions_and_list_aggregates(self):
        self.cursor.execute("CREATE TABLE db.t_arr (id INT, arr ARRAY<DOUBLE>)")
        self.cursor.execute("INSERT INTO db.t_arr VALUES (1, ARRAY(CAST('NaN' AS DOUBLE))), (2, ARRAY(5.0))")
        self.cursor.execute("CREATE TABLE db.t_agg (k INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.t_agg VALUES (1, CAST('NaN' AS DOUBLE)), (2, 5.0)")

        with self.subTest("any_coalesce_arr"):
            self.cursor.execute("SELECT id FROM db.t_arr WHERE 1.0 < ANY (COALESCE(arr, ARRAY())) ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(2,)])

        with self.subTest("coalesce_arr_bracket"):
            self.cursor.execute("SELECT id FROM db.t_arr WHERE COALESCE(arr, ARRAY())[0] > 1.0 ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(2,)])

        with self.subTest("array_agg_bracket"):
            self.cursor.execute("SELECT k FROM db.t_agg GROUP BY k HAVING ARRAY_AGG(f)[0] > 1.0 ORDER BY k")
            self.assertEqual(self.cursor.fetchall(), [(2,)])

        with self.subTest("list_max"):
            self.cursor.execute("SELECT id FROM db.t_arr WHERE LIST_MAX(arr) > 1.0 ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(2,)])

        with self.subTest("list_sum"):
            self.cursor.execute("SELECT id FROM db.t_arr WHERE LIST_SUM(arr) > 1.0 ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(2,)])

    def test_nan_rewrite_tuple_comparison_and_string_nan_literal(self):
        self.cursor.execute("CREATE TABLE db.t (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.t VALUES (1, 1.0), (2, CAST('NaN' AS DOUBLE))")

        with self.subTest("tuple_cmp"):
            self.cursor.execute("SELECT id FROM db.t WHERE (1, f) > (1, 0.0) ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1,)])

        with self.subTest("string_nan_literal"):
            self.cursor.execute("SELECT id FROM db.t WHERE f < 'NaN' ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [])

    def test_nan_rewrite_non_trivial_between_emits_single_list_transform(self):
        from engines.iceberg.nan_rewrite import rewrite_float_nan_comparisons

        ast = parse_one("SELECT f FROM db.t WHERE (f + 0.0) BETWEEN 1.0 AND 2.0", read=Iceberg)
        rewrite_float_nan_comparisons(ast, float_cols_by_alias={"t": {"f"}}, all_cols_by_alias={"t": {"f"}})
        sql = ast.sql(IcebergDuckDB)
        self.assertEqual(sql.count("LIST_TRANSFORM"), 1)
        self.assertEqual(sql.count("ISNAN"), 1)

    def test_register_batch_stream_batches_spilled_inserts(self):
        schema = pa.schema([("id", pa.int32()), ("val", pa.string())])
        batches = [
            pa.RecordBatch.from_pydict(
                {"id": list(range(i * 5, (i + 1) * 5)), "val": [f"v{i}"] * 5},
                schema=schema,
            )
            for i in range(20)
        ]
        engine = DuckDBQueryEngine(catalog=self.catalog, dialect=Iceberg, spill_threshold_bytes=200)
        try:
            real_conn = engine._duckdb_conn
            insert_calls = []

            class _SpyConn:
                def execute(self, sql, *args, **kwargs):
                    if isinstance(sql, str) and sql.startswith("INSERT INTO"):
                        insert_calls.append(sql)
                    return real_conn.execute(sql, *args, **kwargs)

                def __getattr__(self, item):
                    return getattr(real_conn, item)

            engine._duckdb_conn = _SpyConn()
            try:
                engine.register_batch_stream("spill_batched", schema, batches)
            finally:
                engine._duckdb_conn = real_conn

            self.assertLess(len(insert_calls), 10)
            self.assertEqual(real_conn.execute('SELECT COUNT(*) FROM "spill_batched"').fetchone()[0], 100)
        finally:
            engine.close()

    def test_nan_rewrite_tuple_and_string_nan_edge_cases(self):
        self.cursor.execute("CREATE TABLE db.t_edge (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.t_edge VALUES (1, 1.0), (2, CAST('NaN' AS DOUBLE)), (3, NULL)")

        with self.subTest("tuple_between"):
            self.cursor.execute("SELECT id FROM db.t_edge WHERE (1, f) BETWEEN (1, 0.0) AND (1, 2.0) ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1,)])

        with self.subTest("tuple_first_elem_decides_with_null_and_nan"):
            self.cursor.execute("SELECT id FROM db.t_edge WHERE (2, f) > (1, 0.0) ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1,), (2,), (3,)])

        with self.subTest("tuple_tie_with_null_yields_null_filtered"):
            self.cursor.execute("SELECT id FROM db.t_edge WHERE (1, f) > (1, 0.0) ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1,)])

        with self.subTest("nan_string_reversed_and_between"):
            self.cursor.execute("SELECT id FROM db.t_edge WHERE 'NaN' > f ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [])
            self.cursor.execute("SELECT id FROM db.t_edge WHERE f BETWEEN 0.0 AND 'NaN' ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [])

    def test_concurrent_main_snapshot_isolation_after_schema_evolution(self):
        self.cursor.execute("CREATE TABLE db.t_conc (id INT, s STRING)")
        self.cursor.execute("INSERT INTO db.t_conc VALUES (1, 'a')")
        self.cursor.execute("CREATE TABLE db.t_other (id INT)")

        cur1 = self.make_cursor()
        cur2 = self.make_cursor()
        try:
            cur1.begin()
            # Trigger txn state tracking for db.t_conc at snap0 (append 0-row no-op or stage untouched snapshot)
            cur1._txn.ensure_table("db.t_conc", self.catalog.load_table("db.t_conc"))

            # Concurrent writer evolves schema AND moves main forward to snap1
            cur2.execute("ALTER TABLE db.t_conc ADD COLUMN extra INT, RENAME COLUMN s TO label")
            cur2.execute("INSERT INTO db.t_conc VALUES (2, 'b', 99)")

            # cur1 reading db.t_conc with stale initial_snapshot_id should project snap0 onto evolved schema
            cur1.execute("SELECT id, label, extra FROM db.t_conc ORDER BY id")
            self.assertEqual(cur1.fetchall(), [(1, "a", None)])
            cur1.rollback()
        finally:
            cur1.close()
            cur2.close()

    def test_nested_tuple_comparison_nan_and_null_semantics(self):
        self.cursor.execute("CREATE TABLE db.nt (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.nt VALUES (1, CAST('NaN' AS DOUBLE)), (2, NULL), (3, 1.0)")

        with self.subTest("nan_and_null_vs_nan"):
            self.cursor.execute("SELECT id, ((f, 1), 2) < ((CAST('NaN' AS DOUBLE), 1), 3) FROM db.nt ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, False), (2, None), (3, False)])

        with self.subTest("null_vs_finite"):
            self.cursor.execute("SELECT id, ((f, 1), 2) < ((1.0::DOUBLE, 1), 3) FROM db.nt ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, False), (2, None), (3, True)])

    def test_float_comparison_with_subquery_operands_parses_cleanly(self):
        self.cursor.execute("CREATE TABLE db.nf (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.nf VALUES (1, 1.0), (2, CAST('NaN' AS DOUBLE)), (3, 5.0)")

        with self.subTest("compound_scalar_subquery_lhs"):
            self.cursor.execute(
                "SELECT id FROM db.nf WHERE (SELECT MIN(f) FROM db.nf WHERE id IN (1, 3)) + 1.0 > f ORDER BY id"
            )
            self.assertEqual(self.cursor.fetchall(), [(1,)])

        with self.subTest("two_nontrivial_operands_with_correlated_subquery"):
            self.cursor.execute(
                "SELECT a.id FROM db.nf a WHERE (a.f + 1.0) > (SELECT MIN(b.f) FROM db.nf b WHERE b.id = a.id) ORDER BY a.id"
            )
            self.assertEqual(self.cursor.fetchall(), [(1,), (3,)])

        with self.subTest("between_with_subquery_and_arithmetic"):
            self.cursor.execute(
                "SELECT id FROM db.nf WHERE (f + 1.0) BETWEEN 0.0 AND (SELECT MIN(f) + 2.0 FROM db.nf WHERE id IN (1, 3)) ORDER BY id"
            )
            self.assertEqual(self.cursor.fetchall(), [(1,)])

    def test_quantified_float_comparison_with_window_function_lhs(self):
        self.cursor.execute("CREATE TABLE db.q1 (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.q1 VALUES (1, 10.0), (2, 20.0)")
        self.cursor.execute("CREATE TABLE db.q2 (x DOUBLE)")
        self.cursor.execute("INSERT INTO db.q2 VALUES (5.0), (25.0)")
        self.cursor.execute("SELECT id, AVG(f) OVER () > ANY (SELECT x FROM db.q2) FROM db.q1 ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, True), (2, True)])

    def test_quantified_comparison_with_nan_string_literal(self):
        self.cursor.execute("CREATE TABLE db.nq (f DOUBLE)")
        self.cursor.execute("INSERT INTO db.nq VALUES (1.0), (2.0)")
        self.cursor.execute("SELECT 'NaN' > ANY (SELECT f FROM db.nq)")
        self.assertEqual(self.cursor.fetchall(), [(False,)])

    def test_struct_bracket_access_applies_float_nan_guard(self):
        self.cursor.execute("CREATE TABLE db.st_flt (id INT, s STRUCT<a: DOUBLE>)")
        self.cursor.execute(
            "INSERT INTO db.st_flt VALUES "
            "(1, STRUCT(1.0::DOUBLE AS a)), (2, STRUCT(CAST('NaN' AS DOUBLE) AS a)), (3, STRUCT(-1.0::DOUBLE AS a)), (4, NULL)"
        )

        with self.subTest("table_struct_column_bracket"):
            self.cursor.execute("SELECT id, s['a'] > 0 FROM db.st_flt ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, True), (2, False), (3, False), (4, None)])

        with self.subTest("named_struct_bracket"):
            self.cursor.execute("SELECT id, named_struct('a', s.a)['a'] > 0 FROM db.st_flt ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, True), (2, False), (3, False), (4, None)])

    def test_evict_table_and_view_cache_strip_catalog_prefix(self):
        self.cursor.execute("CREATE TABLE db.ev_t (id INT)")
        self.cursor.execute("CREATE VIEW db.ev_v AS SELECT id FROM db.ev_t")

        with self.subTest("table_cache"):
            self.cursor._query.load_table("db.ev_t")
            self.assertTrue(self.cursor._query.has_cached_table("db.ev_t"))
            self.cursor._query.evict_table_cache("default.db.ev_t")
            self.assertFalse(self.cursor._query.has_cached_table("db.ev_t"))

        with self.subTest("view_cache"):
            self.assertIsNotNone(self.cursor._query.try_load_view("db.ev_v"))
            self.assertTrue(any(k.lower() == "db.ev_v" for k in self.cursor._query._view_cache))
            self.cursor._query.evict_view_cache("default.db.ev_v")
            self.assertFalse(any(k.lower() == "db.ev_v" for k in self.cursor._query._view_cache))

    def test_nested_non_float_tuple_inside_float_tuple_null_semantics(self):
        self.cursor.execute("CREATE TABLE db.nt_nf (id INT, f DOUBLE, n INT)")
        self.cursor.execute(
            "INSERT INTO db.nt_nf VALUES "
            "(1, 1.0, NULL), (2, 1.0, 2), (3, CAST('NaN' AS DOUBLE), 2), "
            "(4, 4.0, 2), (5, CAST('NaN' AS DOUBLE), 1)"
        )
        self.cursor.execute("SELECT id, ((1, n), f) < ((1, 2), 3.0) FROM db.nt_nf ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, None), (2, True), (3, False), (4, False), (5, True)])

    def test_quantified_all_and_array_edge_cases(self):
        self.cursor.execute("CREATE TABLE db.qa_lhs (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.qa_lhs VALUES (1, 10.0), (2, 20.0), (3, CAST('NaN' AS DOUBLE)), (4, NULL)")
        self.cursor.execute("CREATE TABLE db.qa_rhs (id INT, x DOUBLE)")
        self.cursor.execute("INSERT INTO db.qa_rhs VALUES (1, 5.0), (1, CAST('NaN' AS DOUBLE)), (2, 5.0), (2, NULL)")
        self.cursor.execute("CREATE TABLE db.qa_empty (x DOUBLE)")

        with self.subTest("all_nan_null_empty"):
            self.cursor.execute("SELECT id, f > ALL (SELECT x FROM db.qa_empty) FROM db.qa_lhs ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, True), (2, True), (3, True), (4, True)])

            self.cursor.execute(
                "SELECT id, f > ALL (SELECT x FROM db.qa_rhs WHERE id = 1) FROM db.qa_lhs ORDER BY id"
            )
            self.assertEqual(self.cursor.fetchall(), [(1, False), (2, False), (3, False), (4, None)])

            self.cursor.execute(
                "SELECT id, f > ALL (SELECT x FROM db.qa_rhs WHERE id = 2) FROM db.qa_lhs ORDER BY id"
            )
            self.assertEqual(self.cursor.fetchall(), [(1, None), (2, None), (3, False), (4, None)])

        with self.subTest("correlated_rhs_with_window_lhs_and_having"):
            self.cursor.execute(
                "SELECT l.id, AVG(l.f) OVER () > ANY (SELECT r.x FROM db.qa_rhs r WHERE r.id = l.id) "
                "FROM db.qa_lhs l WHERE l.id IN (1, 2) ORDER BY l.id"
            )
            self.assertEqual(self.cursor.fetchall(), [(1, True), (2, True)])

            self.cursor.execute(
                "SELECT l.id FROM db.qa_lhs l WHERE l.id IN (1, 2) "
                "GROUP BY l.id HAVING AVG(l.f) > ALL (SELECT r.x FROM db.qa_rhs r WHERE r.id = l.id) ORDER BY l.id"
            )
            self.assertEqual(self.cursor.fetchall(), [])

    def test_tuple_between_single_evaluation_wrapping(self):
        self.cursor.execute("CREATE TABLE db.tb_eval (id INT, f DOUBLE, g INT)")
        self.cursor.execute("INSERT INTO db.tb_eval VALUES (1, 1.0, 5), (2, CAST('NaN' AS DOUBLE), 5)")
        ast = parse_one(
            "SELECT id FROM db.tb_eval WHERE (f + 1.0, g) BETWEEN SYMMETRIC (10.0, 10) AND (0.0, 0) ORDER BY id",
            dialect=Iceberg,
        )
        self.cursor._query.register_tables_for_ast(ast)
        try:
            rendered = ast.sql(IcebergDuckDB)
            self.assertEqual(rendered.count("LIST_VALUE"), 1)
            self.assertEqual(self.cursor._query.conn.execute(rendered).fetchall(), [(1,)])
        finally:
            self.cursor._query.clear_registered_tables()

    def test_lateral_queries_preserve_column_pruning(self):
        self.cursor.execute("CREATE TABLE db.lat_wide (id INT, a INT, unused STRING, arr ARRAY<INT>)")
        self.cursor.execute("INSERT INTO db.lat_wide VALUES (1, 10, 'skip', ARRAY(100, 200))")

        seen_fields = []
        tbl = self.catalog.load_table("db.lat_wide")
        orig_cls_scan = type(tbl).scan

        def _spy_scan(tbl_self, *args, **kwargs):
            seen_fields.append(tuple(kwargs.get("selected_fields") or ()))
            return orig_cls_scan(tbl_self, *args, **kwargs)

        with patch.object(type(tbl), "scan", _spy_scan):
            self.cursor.execute(
                "SELECT t.id, l.x FROM db.lat_wide t, LATERAL (SELECT t.a + 1 AS x) AS l ORDER BY t.id"
            )
            self.assertEqual(self.cursor.fetchall(), [(1, 11)])
            self.cursor.execute("SELECT t.id, v FROM db.lat_wide t LATERAL VIEW EXPLODE(t.arr) u AS v ORDER BY v")
            self.assertEqual(self.cursor.fetchall(), [(1, 100), (1, 200)])

        self.assertEqual(len(seen_fields), 2)
        for sf in seen_fields:
            self.assertNotIn("*", sf)
            self.assertNotIn("unused", sf)

    def test_column_pruning_preserves_outer_correlated_column_when_inner_subquery_renames_alias(self):
        self.cursor.execute("CREATE TABLE db.corr_outer (id INT, a INT, val INT)")
        self.cursor.execute("INSERT INTO db.corr_outer VALUES (1, 10, 100), (2, 20, 200)")

        with self.subTest("exists_subquery_renamed_alias"):
            self.cursor.execute(
                "SELECT o.id FROM db.corr_outer o "
                "WHERE EXISTS (SELECT 1 FROM (SELECT 1 AS a) AS sub(z) WHERE a = 10)"
            )
            self.assertEqual(self.cursor.fetchall(), [(1,)])

        with self.subTest("scalar_subquery_renamed_alias"):
            self.cursor.execute(
                "SELECT o.id, (SELECT val FROM (SELECT 999 AS val) AS sub(z)) "
                "FROM db.corr_outer o ORDER BY o.id"
            )
            self.assertEqual(self.cursor.fetchall(), [(1, 100), (2, 200)])

    def test_nan_rewrite_having_multi_aggregate_comparisons_do_not_crash(self):
        self.cursor.execute("CREATE TABLE db.nan_hav (id INT, grp INT, f DOUBLE, g DOUBLE)")
        self.cursor.execute(
            "INSERT INTO db.nan_hav VALUES "
            "(1, 1, 1.0, 2.0), "
            "(2, 1, 3.0, 1.0), "
            "(3, 2, CAST('NaN' AS DOUBLE), 1.0), "
            "(4, 2, 1.0, CAST('NaN' AS DOUBLE)), "
            "(5, 3, 2.0, 2.0)"
        )

        with self.subTest("binary_cmp"):
            self.cursor.execute(
                "SELECT grp FROM db.nan_hav GROUP BY grp HAVING SUM(f) > AVG(f) ORDER BY grp"
            )
            self.assertEqual(self.cursor.fetchall(), [(1,)])

        with self.subTest("between"):
            self.cursor.execute(
                "SELECT grp FROM db.nan_hav GROUP BY grp HAVING SUM(f) BETWEEN AVG(f) AND MAX(f) ORDER BY grp"
            )
            self.assertEqual(self.cursor.fetchall(), [(3,)])

        with self.subTest("tuple_cmp"):
            self.cursor.execute(
                "SELECT grp FROM db.nan_hav GROUP BY grp HAVING (SUM(f), AVG(g)) > (1.0, 1.0) ORDER BY grp"
            )
            self.assertEqual(self.cursor.fetchall(), [(1,), (3,)])

    def test_nan_rewrite_guards_typed_array_and_map_functions(self):
        self.cursor.execute(
            "CREATE TABLE db.nan_coll (id INT, arr ARRAY<DOUBLE>, m MAP<STRING, DOUBLE>, mk MAP<DOUBLE, STRING>)"
        )
        self.cursor.execute(
            "INSERT INTO db.nan_coll VALUES "
            "(1, ARRAY(2.0, 0.5), MAP('k', 2.0), MAP(2.0, 'a')), "
            "(2, ARRAY(CAST('NaN' AS DOUBLE)), MAP('k', CAST('NaN' AS DOUBLE)), MAP(CAST('NaN' AS DOUBLE), 'b')), "
            "(3, ARRAY(0.2, 0.3), MAP('k', 0.2), MAP(0.2, 'c'))"
        )

        cases = (
            ("array_max", "SELECT id FROM db.nan_coll WHERE array_max(arr) > 1.0 ORDER BY id", [(1,)]),
            ("array_min", "SELECT id FROM db.nan_coll WHERE array_min(arr) > 1.0 ORDER BY id", []),
            ("array_distinct", "SELECT id FROM db.nan_coll WHERE array_distinct(arr)[0] > 1.0 ORDER BY id", [(1,)]),
            ("array_sort", "SELECT id FROM db.nan_coll WHERE array_sort(arr)[0] > 1.0 ORDER BY id", []),
            ("array_compact", "SELECT id FROM db.nan_coll WHERE array_compact(arr)[0] > 1.0 ORDER BY id", [(1,)]),
            ("array_remove", "SELECT id FROM db.nan_coll WHERE array_remove(arr, 0.5)[0] > 1.0 ORDER BY id", [(1,)]),
            ("slice", "SELECT id FROM db.nan_coll WHERE slice(arr, 1, 1)[0] > 1.0 ORDER BY id", [(1,)]),
            ("map_extract", "SELECT id FROM db.nan_coll WHERE map_extract(m, 'k')[0] > 1.0 ORDER BY id", [(1,)]),
            ("map_extract_value", "SELECT id FROM db.nan_coll WHERE map_extract_value(m, 'k') > 1.0 ORDER BY id", [(1,)]),
            ("map_values", "SELECT id FROM db.nan_coll WHERE map_values(m)[0] > 1.0 ORDER BY id", [(1,)]),
            ("map_keys", "SELECT id FROM db.nan_coll WHERE map_keys(mk)[0] > 1.0 ORDER BY id", [(1,)]),
        )
        for name, sql, expected in cases:
            with self.subTest(name):
                self.cursor.execute(sql)
                self.assertEqual(self.cursor.fetchall(), expected)

    def test_mixed_float_non_float_tuple_between_single_evaluation(self):
        self.cursor.execute("CREATE TABLE db.tb_mix (id INT, f DOUBLE, g INT)")
        self.cursor.execute("INSERT INTO db.tb_mix VALUES (1, 1.0, 5), (2, CAST('NaN' AS DOUBLE), 5)")
        ast = parse_one(
            "SELECT id FROM db.tb_mix WHERE (g + 1, id + 1) BETWEEN (CAST(0.0 AS DOUBLE), 0) AND (10, 10) ORDER BY id",
            dialect=Iceberg,
        )
        self.cursor._query.register_tables_for_ast(ast)
        try:
            rendered = ast.sql(IcebergDuckDB)
            self.assertEqual(rendered.count("LIST_VALUE"), 1)
            self.assertEqual(rendered.count("g + 1"), 1)
            self.assertEqual(rendered.count("id + 1"), 1)
            self.assertEqual(self.cursor._query.conn.execute(rendered).fetchall(), [(1,), (2,)])
        finally:
            self.cursor._query.clear_registered_tables()

    def test_fast_count_does_not_miscount_invalid_short_time_try_cast(self):
        self.cursor.execute("CREATE TABLE db.fc_tm (id INT, tm TIME) PARTITIONED BY (tm)")
        self.cursor.execute("INSERT INTO db.fc_tm VALUES (1, TIME '12:00:00')")
        self.cursor.execute("INSERT INTO db.fc_tm VALUES (2, TIME '13:00:00')")

        self.cursor.execute("SELECT id FROM db.fc_tm WHERE tm = TRY_CAST('12' AS TIME)")
        self.assertEqual(self.cursor.fetchall(), [])
        self.cursor.execute("SELECT COUNT(*) FROM db.fc_tm WHERE tm = TRY_CAST('12' AS TIME)")
        self.assertEqual(self.cursor.fetchall(), [(0,)])

    def test_nan_rewrite_group_by_and_having_with_non_trivial_float_comparisons(self):
        self.cursor.execute("CREATE TABLE db.nan_gb (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.nan_gb VALUES (1, 1.0), (2, CAST('NaN' AS DOUBLE)), (3, 10.0)")

        with self.subTest("binary_cmp_group_by"):
            self.cursor.execute(
                "SELECT (f + 1.0) < 5.0 AS flag, COUNT(*) FROM db.nan_gb GROUP BY (f + 1.0) < 5.0 ORDER BY flag"
            )
            self.assertEqual(self.cursor.fetchall(), [(False, 2), (True, 1)])

        with self.subTest("between_group_by"):
            self.cursor.execute(
                "SELECT (f + 1.0) BETWEEN 1.0 AND 5.0 AS flag, COUNT(*) "
                "FROM db.nan_gb GROUP BY (f + 1.0) BETWEEN 1.0 AND 5.0 ORDER BY flag"
            )
            self.assertEqual(self.cursor.fetchall(), [(False, 2), (True, 1)])

        with self.subTest("group_by_and_having"):
            self.cursor.execute(
                "SELECT (f + 1.0) > 5.0 AS flag, COUNT(*) "
                "FROM db.nan_gb GROUP BY (f + 1.0) > 5.0 HAVING (f + 1.0) > 5.0"
            )
            self.assertEqual(self.cursor.fetchall(), [(True, 1)])

    def test_nan_rewrite_tracks_float_elements_in_constructed_containers_across_ctes_and_values(self):
        self.cursor.execute("CREATE TABLE db.nan_ctr (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.nan_ctr VALUES (1, 1.0), (2, CAST('NaN' AS DOUBLE)), (3, 20.0)")

        cases = (
            (
                "cte_struct",
                "WITH c AS (SELECT id, named_struct('a', f) AS s FROM db.nan_ctr) "
                "SELECT id FROM c WHERE s.a > 10.0 ORDER BY id",
                [(3,)],
            ),
            (
                "cte_array",
                "WITH c AS (SELECT id, ARRAY(f) AS arr FROM db.nan_ctr) "
                "SELECT id FROM c WHERE arr[0] > 10.0 ORDER BY id",
                [(3,)],
            ),
            (
                "cte_array_agg",
                "WITH c AS (SELECT id, ARRAY_AGG(f) AS arr FROM db.nan_ctr GROUP BY id) "
                "SELECT id FROM c WHERE arr[0] > 10.0 ORDER BY id",
                [(3,)],
            ),
            (
                "cte_map",
                "WITH c AS (SELECT id, MAP('k', f) AS m FROM db.nan_ctr) "
                "SELECT id FROM c WHERE m['k'] > 10.0 ORDER BY id",
                [(3,)],
            ),
            (
                "subq_unnest",
                "SELECT id FROM (SELECT id, ARRAY(f) AS arr FROM db.nan_ctr) sub "
                "CROSS JOIN UNNEST(sub.arr) AS u(v) WHERE u.v > 10.0 ORDER BY id",
                [(3,)],
            ),
            (
                "values_struct",
                "SELECT id FROM (VALUES (1, named_struct('a', CAST('NaN' AS DOUBLE))), "
                "(2, named_struct('a', 20.0))) AS t(id, s) WHERE s.a > 10.0 ORDER BY id",
                [(2,)],
            ),
            (
                "values_array",
                "SELECT id FROM (VALUES (1, ARRAY(CAST('NaN' AS DOUBLE))), "
                "(2, ARRAY(20.0))) AS t(id, arr) WHERE arr[0] > 10.0 ORDER BY id",
                [(2,)],
            ),
        )
        for name, sql, expected in cases:
            with self.subTest(name):
                self.cursor.execute(sql)
                self.assertEqual(self.cursor.fetchall(), expected)

    def test_nan_rewrite_guards_array_lambda_parameters_and_unpivot_value_columns(self):
        self.cursor.execute("CREATE TABLE db.nan_lmb (id INT, f DOUBLE, f2 DOUBLE, arr ARRAY<DOUBLE>)")
        self.cursor.execute(
            "INSERT INTO db.nan_lmb VALUES "
            "(1, 1.0, 2.0, ARRAY(1.0, CAST('NaN' AS DOUBLE), 20.0)), "
            "(2, CAST('NaN' AS DOUBLE), 20.0, ARRAY(CAST('NaN' AS DOUBLE)))"
        )

        with self.subTest("filter_lambda"):
            self.cursor.execute("SELECT id, FILTER(arr, x -> x > 10.0) FROM db.nan_lmb ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, [20.0]), (2, [])])

        with self.subTest("transform_lambda"):
            self.cursor.execute("SELECT id, TRANSFORM(arr, x -> x > 10.0) FROM db.nan_lmb ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, [False, False, True]), (2, [False])])

        with self.subTest("unpivot"):
            self.cursor.execute(
                "SELECT id, col, val FROM db.nan_lmb UNPIVOT (val FOR col IN (f, f2)) "
                "WHERE val > 10.0 ORDER BY id, col"
            )
            self.assertEqual(self.cursor.fetchall(), [(2, "f2", 20.0)])

    def test_try_load_view_handles_no_such_namespace_error(self):
        orig_load_view = self.catalog.load_view

        def raising_load_view(ident):
            ns = self.catalog.namespace_from(ident)
            if not self.catalog.namespace_exists(ns):
                raise NoSuchNamespaceError(f"Namespace does not exist: {ns}")
            return orig_load_view(ident)

        with patch.object(self.catalog, "load_view", side_effect=raising_load_view):
            self.assertIsNone(self.cursor._query.try_load_view("missing_ns.v"))
            self.cursor.execute("DROP VIEW IF EXISTS missing_ns.v")

    def test_struct_three_part_ref_preserves_column_pruning_on_joined_table(self):
        self.cursor.execute("CREATE TABLE db.st_left (id INT, meta STRUCT<k INT>, pad STRING)")
        self.cursor.execute("INSERT INTO db.st_left VALUES (1, STRUCT_PACK(k := 42), 'x')")
        self.cursor.execute("CREATE TABLE db.st_right (id INT, keep_col STRING, unused STRING)")
        self.cursor.execute("INSERT INTO db.st_right VALUES (1, 'ok', 'big_unused')")

        seen_by_table = {}
        tbl_left = self.catalog.load_table("db.st_left")
        orig_scan = type(tbl_left).scan

        def _spy_scan(tbl_self, *args, **kwargs):
            seen_by_table[".".join(tbl_self.name()[-2:])] = tuple(kwargs.get("selected_fields") or ())
            return orig_scan(tbl_self, *args, **kwargs)

        with patch.object(type(tbl_left), "scan", _spy_scan):
            self.cursor.execute(
                "SELECT st_left.meta.k, st_right.keep_col "
                "FROM db.st_left JOIN db.st_right ON st_left.id = st_right.id"
            )
            self.assertEqual(self.cursor.fetchall(), [(42, "ok")])

        self.assertEqual(set(seen_by_table.get("db.st_left", ())), {"id", "meta"})
        self.assertEqual(set(seen_by_table.get("db.st_right", ())), {"id", "keep_col"})

    def test_nan_rewrite_nested_single_eval_lambdas_do_not_shadow(self):
        self.cursor.execute("CREATE TABLE db.nan_nest (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.nan_nest VALUES (1, 1.0), (2, CAST('NaN' AS DOUBLE)), (3, 10.0)")
        self.cursor.execute(
            "SELECT id FROM db.nan_nest "
            "WHERE (CASE WHEN (f + 1.0) > 5.0 THEN f + 2.0 ELSE f + 0.0 END) > 5.0 "
            "ORDER BY id"
        )
        self.assertEqual(self.cursor.fetchall(), [(3,)])

    def test_nan_rewrite_guards_list_reduce_accumulator_and_return_value(self):
        self.cursor.execute("CREATE TABLE db.nan_red (id INT, arr ARRAY<DOUBLE>)")
        self.cursor.execute(
            "INSERT INTO db.nan_red VALUES "
            "(1, ARRAY(1.0, 2.0)), "
            "(2, ARRAY(CAST('NaN' AS DOUBLE), 0.5)), "
            "(3, ARRAY(5.0))"
        )

        with self.subTest("two_arg_accumulator_cmp"):
            self.cursor.execute(
                "SELECT id, LIST_REDUCE(arr, (acc, x) -> CASE WHEN acc > 1.5 THEN acc ELSE x END) "
                "FROM db.nan_red ORDER BY id"
            )
            self.assertEqual(self.cursor.fetchall(), [(1, 2.0), (2, 0.5), (3, 5.0)])

        with self.subTest("three_arg_float_init_accumulator_cmp"):
            self.cursor.execute(
                "SELECT id, LIST_REDUCE(arr, (acc, x) -> CASE WHEN acc > 1.5 THEN acc ELSE x END, 0.0) "
                "FROM db.nan_red ORDER BY id"
            )
            self.assertEqual(self.cursor.fetchall(), [(1, 2.0), (2, 0.5), (3, 5.0)])

        with self.subTest("list_reduce_return_value_cmp"):
            self.cursor.execute(
                "SELECT id FROM db.nan_red WHERE LIST_REDUCE(arr, (acc, x) -> acc + x) > 3.5 ORDER BY id"
            )
            self.assertEqual(self.cursor.fetchall(), [(3,)])

        with self.subTest("spark_reduce_return_value_cmp"):
            self.cursor.execute(
                "SELECT id FROM db.nan_red WHERE REDUCE(arr, 0.0, (acc, x) -> acc + x) > 3.5 ORDER BY id"
            )
            self.assertEqual(self.cursor.fetchall(), [(3,)])

    def test_nan_rewrite_guards_transformed_array_elements(self):
        self.cursor.execute("CREATE TABLE db.nan_xform (id INT, arr ARRAY<DOUBLE>)")
        self.cursor.execute(
            "INSERT INTO db.nan_xform VALUES "
            "(1, ARRAY(1.0)), "
            "(2, ARRAY(CAST('NaN' AS DOUBLE), 0.5)), "
            "(3, ARRAY(5.0))"
        )

        with self.subTest("unnest_list_transform"):
            self.cursor.execute(
                "SELECT id FROM db.nan_xform, UNNEST(LIST_TRANSFORM(arr, x -> x + 1.0)) AS u(v) "
                "WHERE v > 2.5 ORDER BY id"
            )
            self.assertEqual(self.cursor.fetchall(), [(3,)])

        with self.subTest("array_max_list_transform"):
            self.cursor.execute(
                "SELECT id FROM db.nan_xform WHERE ARRAY_MAX(LIST_TRANSFORM(arr, x -> x + 0.0)) > 1.5 ORDER BY id"
            )
            self.assertEqual(self.cursor.fetchall(), [(3,)])

        with self.subTest("array_max_transform"):
            self.cursor.execute(
                "SELECT id FROM db.nan_xform WHERE ARRAY_MAX(TRANSFORM(arr, x -> x + 0.0)) > 1.5 ORDER BY id"
            )
            self.assertEqual(self.cursor.fetchall(), [(3,)])

    def test_nan_rewrite_guards_list_append_prepend_and_flatten(self):
        self.cursor.execute("CREATE TABLE db.nan_lops (id INT, arr ARRAY<DOUBLE>)")
        self.cursor.execute(
            "INSERT INTO db.nan_lops VALUES "
            "(1, ARRAY(1.0, 2.0)), "
            "(2, ARRAY(CAST('NaN' AS DOUBLE), 0.5)), "
            "(3, ARRAY(5.0))"
        )
        cases = (
            ("list_append", "SELECT id FROM db.nan_lops WHERE ARRAY_MAX(LIST_APPEND(arr, 0.5)) > 3.0 ORDER BY id"),
            ("array_append", "SELECT id FROM db.nan_lops WHERE ARRAY_MAX(ARRAY_APPEND(arr, 0.5)) > 3.0 ORDER BY id"),
            ("list_prepend", "SELECT id FROM db.nan_lops WHERE ARRAY_MAX(LIST_PREPEND(0.5, arr)) > 3.0 ORDER BY id"),
            ("flatten", "SELECT id FROM db.nan_lops WHERE ARRAY_MAX(FLATTEN(ARRAY(arr))) > 3.0 ORDER BY id"),
        )
        for name, sql in cases:
            with self.subTest(name):
                self.cursor.execute(sql)
                self.assertEqual(self.cursor.fetchall(), [(3,)])

    def test_nan_rewrite_preserves_subpaths_for_unaliased_complex_cte_columns(self):
        self.cursor.execute("CREATE TABLE db.nan_cte_sub (id INT, f DOUBLE)")
        self.cursor.execute(
            "INSERT INTO db.nan_cte_sub VALUES (1, 1.0), (2, CAST('NaN' AS DOUBLE)), (3, 5.0)"
        )

        with self.subTest("cte_col_list_struct"):
            self.cursor.execute(
                "WITH c(x) AS (SELECT struct_pack(a := f) FROM db.nan_cte_sub) "
                "SELECT x.a FROM c WHERE x.a > 2.0"
            )
            self.assertEqual(self.cursor.fetchall(), [(5.0,)])

        with self.subTest("cte_col_list_array"):
            self.cursor.execute(
                "WITH c(a) AS (SELECT ARRAY(f, 0.5) FROM db.nan_cte_sub) "
                "SELECT a[0] FROM c WHERE a[0] > 2.0"
            )
            self.assertEqual(self.cursor.fetchall(), [(5.0,)])

    def test_nan_rewrite_unpivot_for_column_reusing_float_name(self):
        self.cursor.execute("CREATE TABLE db.nan_unpiv_reuse (id INT, f DOUBLE)")
        self.cursor.execute(
            "INSERT INTO db.nan_unpiv_reuse VALUES (1, 1.0), (2, CAST('NaN' AS DOUBLE)), (3, 5.0)"
        )
        self.cursor.execute(
            "SELECT id, f FROM db.nan_unpiv_reuse UNPIVOT (val FOR f IN (f)) WHERE f > 'a' ORDER BY id"
        )
        self.assertEqual(self.cursor.fetchall(), [(1, "f"), (2, "f"), (3, "f")])

    def test_ryow_single_uncommitted_source_skips_concat_and_noop_cast(self):
        self.cursor.execute("CREATE TABLE db.ryow_s22 (id INT, note STRING)")
        self.cursor.begin()
        try:
            self.cursor.execute("INSERT INTO db.ryow_s22 VALUES (1, 'a'), (2, 'b')")
            with patch("engines.iceberg.query.pa.concat_tables", wraps=pa.concat_tables) as spy_concat:
                self.cursor.execute("SELECT id, note FROM db.ryow_s22 ORDER BY id")
                self.assertEqual(self.cursor.fetchall(), [(1, "a"), (2, "b")])
                self.assertEqual(spy_concat.call_count, 0)
            self.cursor.commit()
        except Exception:
            self.cursor.rollback()
            raise

    def test_nan_rewrite_guards_cast_to_complex_float_types(self):
        with self.subTest("cast_array_double_no_float_col"):
            self.cursor.execute("CREATE TABLE db.nan_cast_arr (id INT, arr ARRAY<STRING>)")
            self.cursor.execute(
                "INSERT INTO db.nan_cast_arr VALUES "
                "(1, ARRAY('NaN', '1.0')), (2, ARRAY('10.0', '20.0'))"
            )
            self.cursor.execute(
                "SELECT id FROM db.nan_cast_arr WHERE CAST(arr AS ARRAY<DOUBLE>)[0] > 5.0 ORDER BY id"
            )
            self.assertEqual(self.cursor.fetchall(), [(2,)])

        with self.subTest("cast_struct_double_no_float_col"):
            self.cursor.execute("CREATE TABLE db.nan_cast_st (id INT, st STRUCT<x: STRING>, s STRING)")
            self.cursor.execute(
                "INSERT INTO db.nan_cast_st VALUES "
                "(1, named_struct('x', 'NaN'), 'NaN'), (2, named_struct('x', '10.0'), '10.0')"
            )
            self.cursor.execute(
                "SELECT id FROM db.nan_cast_st WHERE CAST(st AS STRUCT<x: DOUBLE>).x > 5.0 ORDER BY id"
            )
            self.assertEqual(self.cursor.fetchall(), [(2,)])

        with self.subTest("cast_map_double_no_float_col"):
            self.cursor.execute(
                "SELECT id FROM db.nan_cast_st WHERE CAST(map('k', s) AS MAP<STRING, DOUBLE>)['k'] > 5.0 ORDER BY id"
            )
            self.assertEqual(self.cursor.fetchall(), [(2,)])

        with self.subTest("cast_struct_double_on_table_with_float_col"):
            self.cursor.execute("CREATE TABLE db.nan_cast_flt (id INT, f DOUBLE)")
            self.cursor.execute("INSERT INTO db.nan_cast_flt VALUES (1, 1.0), (2, 2.0)")
            self.cursor.execute(
                "SELECT id FROM db.nan_cast_flt "
                "WHERE CAST(named_struct('x', 'NaN') AS STRUCT<x: DOUBLE>).x > 5.0 ORDER BY id"
            )
            self.assertEqual(self.cursor.fetchall(), [])

    def test_nan_rewrite_guards_lateral_view_generators(self):
        self.cursor.execute("CREATE TABLE db.nan_lat (id INT, arr ARRAY<DOUBLE>, st_arr ARRAY<STRUCT<x: DOUBLE>>)")
        self.cursor.execute(
            "INSERT INTO db.nan_lat VALUES "
            "(1, ARRAY(CAST('NaN' AS DOUBLE), 1.0), ARRAY(named_struct('x', CAST('NaN' AS DOUBLE)))), "
            "(2, ARRAY(10.0, 20.0), ARRAY(named_struct('x', 10.0)))"
        )
        cases = (
            (
                "explode",
                "SELECT id, x FROM db.nan_lat LATERAL VIEW EXPLODE(arr) e AS x WHERE x > 5.0 ORDER BY id, x",
                [(2, 10.0), (2, 20.0)],
            ),
            (
                "outer_explode",
                "SELECT id, x FROM db.nan_lat LATERAL VIEW OUTER EXPLODE(arr) e AS x WHERE x > 5.0 ORDER BY id, x",
                [(2, 10.0), (2, 20.0)],
            ),
            (
                "posexplode",
                "SELECT id, pos, x FROM db.nan_lat LATERAL VIEW POSEXPLODE(arr) e AS pos, x WHERE x > 5.0 ORDER BY id, pos",
                [(2, 0, 10.0), (2, 1, 20.0)],
            ),
            (
                "inline",
                "SELECT id, x FROM db.nan_lat LATERAL VIEW INLINE(st_arr) e AS x WHERE x > 5.0 ORDER BY id",
                [(2, 10.0)],
            ),
        )
        for name, sql, expected in cases:
            with self.subTest(name):
                self.cursor.execute(sql)
                self.assertEqual(self.cursor.fetchall(), expected)

    def test_nan_rewrite_guards_pivot_float_aggregations(self):
        self.cursor.execute("CREATE TABLE db.nan_piv (id INT, kind STRING, f DOUBLE)")
        self.cursor.execute(
            "INSERT INTO db.nan_piv VALUES "
            "(1, 'a', CAST('NaN' AS DOUBLE)), (1, 'b', 1.0), "
            "(2, 'a', 10.0), (2, 'b', 2.0)"
        )
        self.cursor.execute(
            "SELECT id, a FROM db.nan_piv PIVOT (MAX(f) FOR kind IN ('a', 'b')) WHERE a > 5.0 ORDER BY id"
        )
        self.assertEqual(self.cursor.fetchall(), [(2, 10.0)])

    def test_nan_rewrite_guards_nvl2_and_additional_float_functions(self):
        self.cursor.execute(
            "CREATE TABLE db.nan_fns (id INT, grp INT, f DOUBLE, arr ARRAY<DOUBLE>, arr2 ARRAY<DOUBLE>)"
        )
        self.cursor.execute(
            "INSERT INTO db.nan_fns VALUES "
            "(1, 1, CAST('NaN' AS DOUBLE), ARRAY(CAST('NaN' AS DOUBLE), 1.0), ARRAY(1.0, 2.0)), "
            "(2, 2, 10.0, ARRAY(10.0, 20.0), ARRAY(1.0, 2.0))"
        )
        cases = (
            ("nvl2", "SELECT id FROM db.nan_fns WHERE NVL2(id > 0, f, 0.0) > 5.0 ORDER BY id", [(2,)]),
            ("product", "SELECT grp FROM db.nan_fns GROUP BY grp HAVING PRODUCT(f) > 5.0 ORDER BY grp", [(2,)]),
            ("fsum", "SELECT grp FROM db.nan_fns GROUP BY grp HAVING FSUM(f) > 5.0 ORDER BY grp", [(2,)]),
            ("kahan_sum", "SELECT grp FROM db.nan_fns GROUP BY grp HAVING KAHAN_SUM(f) > 5.0 ORDER BY grp", [(2,)]),
            ("favg", "SELECT grp FROM db.nan_fns GROUP BY grp HAVING FAVG(f) > 5.0 ORDER BY grp", [(2,)]),
            ("geometric_mean", "SELECT grp FROM db.nan_fns GROUP BY grp HAVING GEOMETRIC_MEAN(f) > 5.0 ORDER BY grp", [(2,)]),
            ("mad", "SELECT grp FROM db.nan_fns GROUP BY grp HAVING MAD(f) > 0.0 ORDER BY grp", []),
            ("list_product", "SELECT id FROM db.nan_fns WHERE LIST_PRODUCT(arr) > 5.0 ORDER BY id", [(2,)]),
            ("list_dot_product", "SELECT id FROM db.nan_fns WHERE LIST_DOT_PRODUCT(arr, arr2) > 5.0 ORDER BY id", [(2,)]),
            ("list_distance", "SELECT id FROM db.nan_fns WHERE LIST_DISTANCE(arr, arr2) > 5.0 ORDER BY id", [(2,)]),
            ("list_aggr", "SELECT id FROM db.nan_fns WHERE LIST_AGGR(arr, 'max') > 5.0 ORDER BY id", [(2,)]),
            ("list_aggregate", "SELECT id FROM db.nan_fns WHERE LIST_AGGREGATE(arr, 'sum') > 5.0 ORDER BY id", [(2,)]),
            ("gamma", "SELECT id FROM db.nan_fns WHERE GAMMA(f) > 5.0 ORDER BY id", [(2,)]),
            ("lgamma", "SELECT id FROM db.nan_fns WHERE LGAMMA(f) > 5.0 ORDER BY id", [(2,)]),
            ("nextafter", "SELECT id FROM db.nan_fns WHERE NEXTAFTER(f, 20.0) > 5.0 ORDER BY id", [(2,)]),
            ("fdiv", "SELECT id FROM db.nan_fns WHERE FDIV(f, 1.0) > 5.0 ORDER BY id", [(2,)]),
        )
        for name, sql, expected in cases:
            with self.subTest(name):
                self.cursor.execute(sql)
                self.assertEqual(self.cursor.fetchall(), expected)

    def test_select_pushdown_forwards_multi_part_table_qualifiers(self):
        from engines.iceberg.pushdown import build_select_pushdown_filter

        self.cursor.execute("CREATE TABLE db.push_qual (id INT, note STRING)")
        self.cursor.execute("INSERT INTO db.push_qual VALUES (1, 'a'), (2, 'b')")

        captured_results = []

        def _tracking_pushdown(*args, **kwargs):
            res = build_select_pushdown_filter(*args, **kwargs)
            captured_results.append((kwargs.get("target_qualifiers"), res))
            return res

        with patch("engines.iceberg.query.build_select_pushdown_filter", side_effect=_tracking_pushdown):
            self.cursor.execute("SELECT id FROM db.push_qual WHERE db.push_qual.id = 2")
            self.assertEqual(self.cursor.fetchall(), [(2,)])

        self.assertEqual(len(captured_results), 1)
        quals, pred = captured_results[0]
        self.assertEqual(quals, ("db", "push_qual"))
        self.assertIsNotNone(pred)

    def test_register_tables_struct_ref_respects_inner_subquery_and_alias_shadowing(self):
        self.cursor.execute("CREATE TABLE db.t_q1 (id INT, s STRUCT<a: INT>)")
        self.cursor.execute("INSERT INTO db.t_q1 VALUES (1, STRUCT(10 AS a))")
        self.cursor.execute("CREATE TABLE db.other_q1 (s STRUCT<a: INT>)")
        self.cursor.execute("INSERT INTO db.other_q1 VALUES (STRUCT(99 AS a))")

        with self.subTest("subquery_alias_wrong_result"):
            self.cursor.execute(
                "SELECT db.t_q1.id, db.t_q1.s.a, "
                "(SELECT t_q1.s.a FROM (SELECT STRUCT(99 AS a) AS s) AS t_q1) AS inner_a "
                "FROM db.t_q1"
            )
            self.assertEqual(self.cursor.fetchall(), [(1, 10, 99)])

        with self.subTest("subquery_alias_pruned_outer_crash"):
            self.cursor.execute(
                "SELECT db.t_q1.id, (SELECT t_q1.s.a FROM (SELECT STRUCT(99 AS a) AS s) AS t_q1) AS inner_a "
                "FROM db.t_q1"
            )
            self.assertEqual(self.cursor.fetchall(), [(1, 99)])

        with self.subTest("aliased_physical_table_shadow"):
            self.cursor.execute(
                "SELECT db.t_q1.id, db.t_q1.s.a, (SELECT t_q1.s.a FROM db.other_q1 AS t_q1) AS inner_a "
                "FROM db.t_q1"
            )
            self.assertEqual(self.cursor.fetchall(), [(1, 10, 99)])

    def test_view_expansion_outer_qualified_ref_not_shadowed_by_inner_aliased_table(self):
        self.cursor.execute("CREATE TABLE db.base_q2 (id INT)")
        self.cursor.execute("CREATE TABLE db.other_q2 (id INT)")
        self.cursor.execute("INSERT INTO db.base_q2 VALUES (1), (2)")
        self.cursor.execute("INSERT INTO db.other_q2 VALUES (1)")
        self.cursor.execute("CREATE VIEW db.v_q2 AS SELECT id FROM db.base_q2")

        self.cursor.execute(
            "SELECT db.v_q2.id FROM db.v_q2 "
            "WHERE EXISTS (SELECT 1 FROM db.other_q2 AS v_q2 WHERE db.v_q2.id = v_q2.id)"
        )
        self.assertEqual(self.cursor.fetchall(), [(1,)])

    def test_canonical_table_id_case_insensitive_catalog_and_default_namespace_cache_invalidation(self):
        with self.subTest("canonical_table_id_case_insensitive"):
            cur_lc = self.make_cursor(lowercase_identifiers=True)
            try:
                class _FakeTbl:
                    def name(self):
                        return ("DEFAULT", "db", "t1")

                self.assertEqual(
                    cur_lc._query.canonical_table_id(_FakeTbl()),
                    cur_lc._query.strip_catalog_prefix("DEFAULT.db.t1"),
                )
            finally:
                cur_lc.close()

        with self.subTest("default_namespace_setter_invalidates_unqualified_cache"):
            self.catalog.create_namespace("db2")
            self.cursor.execute("CREATE TABLE db.same_t (id INT)")
            self.cursor.execute("INSERT INTO db.same_t VALUES (111)")
            self.cursor.execute("CREATE TABLE db2.same_t (id INT)")
            self.cursor.execute("INSERT INTO db2.same_t VALUES (222)")

            qe = self.cursor._query
            prev_ns = qe.default_namespace
            try:
                qe.clear_caches()
                qe.default_namespace = "db"
                self.assertEqual(qe.load_table("same_t").name(), ("db", "same_t"))
                qe.default_namespace = "db2"
                self.assertEqual(qe.load_table("same_t").name(), ("db2", "same_t"))
            finally:
                qe.default_namespace = prev_ns

    def test_nan_rewrite_within_group_and_quantile_non_numeric_do_not_crash(self):
        self.cursor.execute("CREATE TABLE db.nan_wg (s STRING, f DOUBLE, ts1 TIMESTAMP, ts2 TIMESTAMP)")
        self.cursor.execute(
            "INSERT INTO db.nan_wg VALUES "
            "('z', CAST('NaN' AS DOUBLE), TIMESTAMP '2025-01-02 00:00:00', TIMESTAMP '2025-01-01 00:00:00'), "
            "('b', 10.0, TIMESTAMP '2025-01-03 00:00:00', TIMESTAMP '2025-01-01 00:00:00')"
        )
        cases = (
            ("listagg", "SELECT LISTAGG(s, ',') WITHIN GROUP (ORDER BY f) > 'a' FROM db.nan_wg", [(True,)]),
            ("array_agg", "SELECT ARRAY_AGG(s) WITHIN GROUP (ORDER BY f) > ARRAY('a') FROM db.nan_wg", [(True,)]),
            (
                "quantile_timestamp_interval",
                "SELECT (QUANTILE_DISC(ts1, 0.5) - QUANTILE_DISC(ts2, 0.5)) / 2 > INTERVAL '1' HOUR FROM db.nan_wg",
                [(True,)],
            ),
        )
        for name, sql, expected in cases:
            with self.subTest(name):
                self.cursor.execute(sql)
                self.assertEqual(self.cursor.fetchall(), expected)

    def test_nan_rewrite_parenthesized_union_and_cte_branches(self):
        self.cursor.execute("CREATE TABLE db.nan_pu (s STRING, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.nan_pu VALUES ('z', CAST('NaN' AS DOUBLE)), ('b', 10.0)")

        with self.subTest("union_widens_float_and_varchar"):
            self.cursor.execute(
                "SELECT u.x FROM (SELECT f AS x FROM db.nan_pu UNION ALL (SELECT s AS x FROM db.nan_pu LIMIT 1)) u "
                "WHERE u.x > 'a'"
            )
            self.assertGreaterEqual(len(self.cursor.fetchall()), 1)

        with self.subTest("both_branches_parenthesized_float"):
            self.cursor.execute(
                "SELECT u.f FROM ((SELECT f FROM db.nan_pu LIMIT 5) UNION ALL (SELECT f FROM db.nan_pu LIMIT 5)) u "
                "WHERE u.f > 1.0"
            )
            self.assertEqual(self.cursor.fetchall(), [(10.0,), (10.0,)])

        with self.subTest("double_paren_cte"):
            self.cursor.execute("WITH c AS ((SELECT f FROM db.nan_pu LIMIT 5)) SELECT f FROM c WHERE f > 1.0")
            self.assertEqual(self.cursor.fetchall(), [(10.0,)])

    def test_nan_rewrite_select_subquery_referencing_from_subquery(self):
        self.cursor.execute("CREATE TABLE db.nan_subord (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.nan_subord VALUES (1, CAST('NaN' AS DOUBLE)), (2, 10.0)")

        with self.subTest("select_subquery_string_shadows_outer_float"):
            self.cursor.execute(
                "SELECT t.id FROM db.nan_subord t "
                "WHERE EXISTS (SELECT (SELECT f) > 'a' FROM (SELECT 'hello' AS f) sub) ORDER BY t.id"
            )
            self.assertEqual(self.cursor.fetchall(), [(1,), (2,)])

        with self.subTest("select_subquery_float_from_subquery"):
            self.cursor.execute(
                "SELECT sub.id, (SELECT sub.x) > 1.0 FROM (SELECT id, f AS x FROM db.nan_subord) sub ORDER BY sub.id"
            )
            self.assertEqual(self.cursor.fetchall(), [(1, False), (2, True)])

    def test_nan_rewrite_pivot_unpivot_on_subquery_and_unpivot_as_labels(self):
        self.cursor.execute("CREATE TABLE db.nan_pivsub (id INT, kind STRING, f DOUBLE, f2 DOUBLE)")
        self.cursor.execute(
            "INSERT INTO db.nan_pivsub VALUES (1, 'a', CAST('NaN' AS DOUBLE), 1.0), (2, 'b', 10.0, 20.0)"
        )
        cases = (
            (
                "unpivot_subquery_for_col_reusing_float_name",
                "SELECT id, f FROM (SELECT id, f FROM db.nan_pivsub) sub UNPIVOT (val FOR f IN (f)) WHERE f > 'a' ORDER BY id",
                [(1, "f"), (2, "f")],
            ),
            (
                "unpivot_subquery_float_values",
                "SELECT id, val FROM (SELECT id, f, f2 FROM db.nan_pivsub) sub "
                "UNPIVOT (val FOR col IN (f, f2)) WHERE val > 5.0 ORDER BY id, val",
                [(2, 10.0), (2, 20.0)],
            ),
            (
                "pivot_subquery_float_values",
                "SELECT id, a FROM (SELECT id, kind, f FROM db.nan_pivsub) sub "
                "PIVOT (MAX(f) FOR kind IN ('a', 'b')) WHERE a > 5.0",
                [],
            ),
            (
                "unpivot_with_as_labels",
                "SELECT id, val FROM db.nan_pivsub UNPIVOT (val FOR col IN (f AS 'c1', f2 AS 'c2')) "
                "WHERE val > 5.0 ORDER BY id, val",
                [(2, 10.0), (2, 20.0)],
            ),
        )
        for name, sql, expected in cases:
            with self.subTest(name):
                self.cursor.execute(sql)
                self.assertEqual(self.cursor.fetchall(), expected)

    def test_nan_rewrite_having_anonymous_agg_inline_and_rename_swap(self):
        self.cursor.execute(
            "CREATE TABLE db.nan_misc (id INT, s STRING, f DOUBLE, st_arr ARRAY<STRUCT<z: DOUBLE, a: STRING>>)"
        )
        self.cursor.execute(
            "INSERT INTO db.nan_misc VALUES "
            "(1, 'z', CAST('NaN' AS DOUBLE), ARRAY(named_struct('z', CAST('NaN' AS DOUBLE), 'a', 'z'))), "
            "(2, 'b', 10.0, ARRAY(named_struct('z', 10.0, 'a', 'b')))"
        )
        with self.subTest("having_anonymous_agg_string_not_shadowed"):
            self.cursor.execute("SELECT MAX(f) AS s FROM db.nan_misc GROUP BY id HAVING QUANTILE_DISC(s, 0.5) > 'a'")
            self.assertEqual(len(self.cursor.fetchall()), 2)

        with self.subTest("having_anonymous_agg_float_not_shadowed"):
            self.cursor.execute("SELECT s AS f FROM db.nan_misc GROUP BY s HAVING FSUM(f) > 1.0")
            self.assertEqual(self.cursor.fetchall(), [("b",)])

        with self.subTest("lateral_view_inline_positional"):
            self.cursor.execute(
                "SELECT id, col0, col1 FROM db.nan_misc LATERAL VIEW INLINE(st_arr) e AS col0, col1 "
                "WHERE col0 > 1.0 AND col1 > 'a'"
            )
            self.assertEqual(self.cursor.fetchall(), [(2, 10.0, "b")])

        with self.subTest("select_star_rename_swap"):
            self.cursor.execute(
                "SELECT sub.f, sub.s FROM (SELECT * RENAME (f AS s, s AS f) FROM db.nan_misc) sub "
                "WHERE sub.f > 'a' AND sub.s > 1.0"
            )
            self.assertEqual(self.cursor.fetchall(), [("b", 10.0)])

    def test_nan_rewrite_nested_quantified_arithmetic_and_float_functions(self):
        self.cursor.execute("CREATE TABLE db.nan_arith (id INT, grp INT, s STRING, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.nan_arith VALUES (1, 1, 'z', CAST('NaN' AS DOUBLE)), (2, 2, 'b', 10.0)")
        cases = (
            ("nested_any_in_case", "SELECT id FROM db.nan_arith WHERE (CASE WHEN id = ANY (SELECT 1) THEN f ELSE 0.0 END) > 1.0", []),
            ("sum_div_count", "SELECT grp FROM db.nan_arith GROUP BY grp HAVING SUM(f) / COUNT(*) > 1.0", [(2,)]),
            ("float_plus_length", "SELECT id FROM db.nan_arith WHERE f + LENGTH(s) > 1.0", [(2,)]),
            ("float_plus_hugeint", "SELECT id FROM db.nan_arith WHERE (f + CAST(1 AS HUGEINT)) > 0.0", [(2,)]),
            ("try_divide", "SELECT id FROM db.nan_arith WHERE TRY_DIVIDE(f, 2.0) > 1.0", [(2,)]),
            ("int_div", "SELECT id FROM db.nan_arith WHERE (f DIV 1) > 0", [(2,)]),
            ("try_fn", "SELECT id FROM db.nan_arith WHERE TRY(f + 1.0) > 0.0", [(2,)]),
            ("mean_fn", "SELECT grp FROM db.nan_arith GROUP BY grp HAVING MEAN(f) > 1.0", [(2,)]),
            (
                "values_with_subquery",
                "WITH v(x) AS (VALUES ((SELECT f FROM db.nan_arith WHERE id = 1 LIMIT 1))) SELECT x FROM v WHERE x > 1.0",
                [],
            ),
        )
        for name, sql, expected in cases:
            with self.subTest(name):
                self.cursor.execute(sql)
                self.assertEqual(self.cursor.fetchall(), expected)

    def test_has_cached_table_skips_namespace_exists_and_register_batch_stream_casts_directly(self):
        self.catalog.create_namespace(("db", "sub_s32"))
        self.cursor.execute("CREATE TABLE db.sub_s32.t (id INT)")
        qe = self.cursor._query
        qe.load_table("db.sub_s32.t")

        with patch.object(self.catalog, "namespace_exists", wraps=self.catalog.namespace_exists) as spy_ns:
            self.assertTrue(qe.has_cached_table("db.sub_s32.t"))
        self.assertEqual(spy_ns.call_count, 0)

        real_batch = pa.record_batch([pa.array([1, 2], type=pa.int32())], names=["id"])
        cast_calls = 0

        class _SpyBatch:
            def __init__(self, inner: pa.RecordBatch):
                self._inner = inner

            @property
            def num_rows(self):
                return self._inner.num_rows

            @property
            def schema(self):
                return self._inner.schema

            @property
            def nbytes(self):
                return self._inner.nbytes

            def cast(self, target_schema):
                nonlocal cast_calls
                cast_calls += 1
                return self._inner.cast(target_schema)

        target_schema = pa.schema([pa.field("id", pa.int64())])
        qe.register_batch_stream("cast_stream_s32", target_schema, [_SpyBatch(real_batch)])
        self.assertEqual(cast_calls, 1)
        self.assertEqual(qe.conn.execute('SELECT id FROM "cast_stream_s32" ORDER BY id').fetchall(), [(1,), (2,)])

    def test_nan_rewrite_caches_relation_sources_and_skips_lambda_walk_without_lambdas(self):
        from engines.iceberg.nan_rewrite import _FloatNaNRewriter

        ast = parse_one(
            "SELECT f FROM db.t WHERE f > 1.0 AND f < 10.0 AND (f + 1.0) > 2.0 AND (f * 2.0) < 5.0",
            read=Iceberg,
        )
        rw = _FloatNaNRewriter(ast, float_cols_by_alias={"t": {"f"}}, all_cols_by_alias={"t": {"f"}})
        lambda_checks = 0

        def _spy_resolve_lambda(name_lower, ref_node, start_scope):
            nonlocal lambda_checks
            if rw._has_lambdas:
                lambda_checks += 1
            return None

        with (
            patch.object(rw, "_resolve_lambda_param", side_effect=_spy_resolve_lambda),
            patch.object(rw, "_compute_expr_struct_subpaths", wraps=rw._compute_expr_struct_subpaths) as spy_subpaths,
        ):
            rw.rewrite()
        self.assertFalse(rw._has_lambdas)
        self.assertEqual(lambda_checks, 0)
        self.assertGreaterEqual(len(rw._rel_sources_cache), 1)
        self.assertLessEqual(spy_subpaths.call_count, 2)

    def test_nan_rewrite_quantified_all_any_scans_rhs_subquery_once(self):
        from engines.iceberg.nan_rewrite import rewrite_float_nan_comparisons

        for op_sql in (
            "SELECT id FROM db.t WHERE f < ALL (SELECT v FROM db.q_rhs_s39)",
            "SELECT id FROM db.t WHERE f > ANY (SELECT v FROM db.q_rhs_s39)",
        ):
            with self.subTest(op_sql=op_sql):
                ast = parse_one(op_sql, read=Iceberg)
                rewrite_float_nan_comparisons(
                    ast,
                    float_cols_by_alias={"t": {"f"}, "q_rhs_s39": {"v"}},
                    all_cols_by_alias={"t": {"id", "f"}, "q_rhs_s39": {"v"}},
                )
                self.assertEqual(ast.sql(IcebergDuckDB).count("q_rhs_s39"), 1)

        self.cursor.execute("CREATE TABLE db.q_lhs_s39 (id INT, f DOUBLE)")
        self.cursor.execute("CREATE TABLE db.q_rhs_s39 (v DOUBLE)")
        self.cursor.execute("INSERT INTO db.q_lhs_s39 VALUES (1, 1.0), (2, 10.0), (3, CAST('NaN' AS DOUBLE)), (4, NULL)")
        self.cursor.execute("INSERT INTO db.q_rhs_s39 VALUES (5.0), (CAST('NaN' AS DOUBLE)), (NULL)")
        self.cursor.execute("SELECT id, f < ALL (SELECT v FROM db.q_rhs_s39) FROM db.q_lhs_s39 ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, False), (2, False), (3, False), (4, None)])
        self.cursor.execute("SELECT id, f < ANY (SELECT v FROM db.q_rhs_s39) FROM db.q_lhs_s39 ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, True), (2, None), (3, None), (4, None)])


if __name__ == "__main__":
    unittest.main()
