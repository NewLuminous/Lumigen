import datetime
from decimal import Decimal
import math
import unittest
from unittest.mock import patch
import uuid
import duckdb
import pandas as pd
import pyarrow as pa
from sqlglot import parse_one
from sqlglot.dialects.dialect import Dialects
from pyiceberg.expressions import AlwaysTrue
from pyiceberg.partitioning import PartitionSpec, PartitionField
from pyiceberg.schema import Schema
from pyiceberg.transforms import IdentityTransform
from pyiceberg.types import DoubleType, IntegerType, LongType, NestedField, StringType, StructType, UUIDType

from engines.iceberg.arrow import align_arrow_table_to_schema, deduplicate_keys
from engines.iceberg.dialect import Iceberg, IcebergDuckDB
from engines.iceberg.dml import _CompactRidBitset, _default_expr_for_col
import engines.iceberg.nan_rewrite as _nan_rewrite_mod
from engines.iceberg.pushdown import build_null_safe_match_filter
from tests.engines.iceberg.helpers import IcebergTestCase


class TestIcebergDML(IcebergTestCase):
    def _create_kv_table(self, name: str = "db.kv") -> None:
        self.cursor.execute(f"CREATE TABLE {name} (id INT, name STRING, dt STRING)")

    def test_insert_positional_explicit_zero_row_and_by_name(self):
        self._create_kv_table()
        self.cursor.execute("INSERT INTO db.kv VALUES (1, 'alice', '2026-01-01')")
        tbl = self.catalog.load_table("db.kv")
        snap_before = tbl.current_snapshot().snapshot_id

        # 0-row non-overwrite append should be a no-op (no new empty snapshot)
        self.cursor.execute("INSERT INTO db.kv SELECT 99, 'nobody', '2026-01-02' WHERE 1 = 0")
        self.assertEqual(self.catalog.load_table("db.kv").current_snapshot().snapshot_id, snap_before)

        # Upfront 0-row validation should fail fast on wrong column name / extra column in BY NAME
        with self.assertRaises(ValueError):
            self.cursor.execute("INSERT INTO db.kv BY NAME SELECT 1 AS id, 'x' AS unknown_col WHERE 1 = 0")

        # Valid BY NAME with reordered columns
        self.cursor.execute("INSERT INTO db.kv BY NAME SELECT '2026-01-02' AS dt, 'bob' AS name, 2 AS id")
        self.cursor.execute("SELECT id, name, dt FROM db.kv ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, "alice", "2026-01-01"), (2, "bob", "2026-01-02")])

        # Combining explicit column list and BY NAME must be rejected
        with self.assertRaises(ValueError):
            self.cursor.execute("INSERT INTO db.kv (id, name, dt) BY NAME SELECT 3 AS id, 'c' AS name, '2026-01-03' AS dt")

        # Explicit column overwrite with 0 rows truncates table
        self.cursor.execute("INSERT OVERWRITE db.kv (id, name, dt) SELECT id, name, dt FROM db.kv WHERE 1 = 0")
        self.cursor.execute("SELECT COUNT(*) FROM db.kv")
        self.assertEqual(self.cursor.fetchone()[0], 0)

    def test_replace_where_and_backwards_compat_partition_predicates(self):
        self.cursor.execute("""
            CREATE TABLE db.events (
                id INT,
                name STRING,
                dt STRING
            ) PARTITIONED BY (dt)
        """)
        self.cursor.execute("""
            INSERT INTO db.events VALUES
                (1, 'keep_p1', '2026-01-01'),
                (2, 'old_p2', '2026-01-02'),
                (3, 'keep_p2', '2026-01-02'),
                (4, 'old_p3', '2026-01-03')
        """)

        # Spark REPLACE WHERE with native pushable predicate
        self.cursor.execute("""
            INSERT INTO db.events REPLACE WHERE dt = '2026-01-02' AND id = 2
            VALUES (2, 'replaced_p2', '2026-01-02')
        """)
        self.cursor.execute("SELECT id, name, dt FROM db.events ORDER BY id")
        self.assertEqual(
            self.cursor.fetchall(),
            [
                (1, "keep_p1", "2026-01-01"),
                (2, "replaced_p2", "2026-01-02"),
                (3, "keep_p2", "2026-01-02"),
                (4, "old_p3", "2026-01-03"),
            ],
        )

        # Spark REPLACE WHERE with non-native predicate (length(name)...) triggers scoped/full CoW fallback
        self.cursor.execute("""
            INSERT INTO db.events REPLACE WHERE length(name) = 6
            VALUES (40, 'brandnew', '2026-01-04')
        """)
        self.cursor.execute("SELECT id, name, dt FROM db.events ORDER BY id")
        self.assertEqual(
            self.cursor.fetchall(),
            [
                (1, "keep_p1", "2026-01-01"),
                (2, "replaced_p2", "2026-01-02"),
                (3, "keep_p2", "2026-01-02"),
                (40, "brandnew", "2026-01-04"),
            ],
        )

        # Backwards-compatible engine_adapter style arbitrary boolean predicate in PARTITION (...)
        self.cursor.execute("""
            INSERT OVERWRITE db.events PARTITION (dt >= '2026-01-02' AND dt < '2026-01-04')
            VALUES (20, 'range_new', '2026-01-02')
        """)
        self.cursor.execute("SELECT id, name, dt FROM db.events ORDER BY id")
        self.assertEqual(
            self.cursor.fetchall(),
            [
                (1, "keep_p1", "2026-01-01"),
                (20, "range_new", "2026-01-02"),
                (40, "brandnew", "2026-01-04"),
            ],
        )

        # Combining PARTITION (...) and REPLACE WHERE must fail
        with self.assertRaises(ValueError):
            self.cursor.execute("INSERT INTO db.events PARTITION (dt = '2026-01-01') REPLACE WHERE id = 1 VALUES (1, 'x', '2026-01-01')")

        # Predicate in PARTITION (...) on non-overwrite INSERT must fail
        with self.assertRaises(ValueError):
            self.cursor.execute("INSERT INTO db.events PARTITION (dt >= '2026-01-01') VALUES (1, 'x', '2026-01-01')")

    def test_partition_overwrite_mode_static_vs_dynamic(self):
        self.cursor.execute("""
            CREATE TABLE db.part_tbl (id INT, val STRING, dt STRING)
            PARTITIONED BY (dt)
        """)
        self.cursor.execute("CREATE TABLE db.unpart_tbl (id INT, val STRING)")
        self.cursor.execute("""
            INSERT INTO db.part_tbl VALUES
                (1, 'a', '2026-01-01'),
                (2, 'b', '2026-01-02')
        """)
        self.cursor.execute("INSERT INTO db.unpart_tbl VALUES (1, 'u1'), (2, 'u2')")

        # Dynamic mode: INSERT OVERWRITE on partitioned table only replaces partitions present in incoming rows
        dyn_cur = self.make_cursor(partition_overwrite_mode="dynamic")
        try:
            self.assertEqual(dyn_cur.partition_overwrite_mode, "dynamic")
            # 0-row dynamic overwrite is a no-op
            dyn_cur.execute("INSERT OVERWRITE db.part_tbl SELECT 9, 'none', '2026-01-01' WHERE 1 = 0")
            dyn_cur.execute("SELECT id, val, dt FROM db.part_tbl ORDER BY id")
            self.assertEqual(dyn_cur.fetchall(), [(1, "a", "2026-01-01"), (2, "b", "2026-01-02")])

            # Replacing only dt='2026-01-02' preserves dt='2026-01-01'
            dyn_cur.execute("INSERT OVERWRITE db.part_tbl VALUES (20, 'b_new', '2026-01-02'), (30, 'c_new', '2026-01-03')")
            dyn_cur.execute("SELECT id, val, dt FROM db.part_tbl ORDER BY id")
            self.assertEqual(
                dyn_cur.fetchall(),
                [(1, "a", "2026-01-01"), (20, "b_new", "2026-01-02"), (30, "c_new", "2026-01-03")],
            )

            # Unpartitioned table in dynamic mode still replaces entire table per Spark semantics
            dyn_cur.execute("INSERT OVERWRITE db.unpart_tbl VALUES (100, 'only')")
            dyn_cur.execute("SELECT id, val FROM db.unpart_tbl ORDER BY id")
            self.assertEqual(dyn_cur.fetchall(), [(100, "only")])

            # REPLACE WHERE ignores dynamic mode and deletes matching rows even with 0 incoming rows
            dyn_cur.execute("INSERT INTO db.part_tbl REPLACE WHERE dt = '2026-01-03' SELECT 1, 'x', '2026-01-03' WHERE 1 = 0")
            dyn_cur.execute("SELECT id, dt FROM db.part_tbl ORDER BY id")
            self.assertEqual(dyn_cur.fetchall(), [(1, "2026-01-01"), (20, "2026-01-02")])
        finally:
            dyn_cur.close()

        # Static mode: bare PARTITION (dt) still performs dynamic overwrite
        self.cursor.execute("INSERT OVERWRITE db.part_tbl PARTITION (dt) VALUES (10, 'a_new', '2026-01-01')")
        self.cursor.execute("SELECT id, val, dt FROM db.part_tbl ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(10, "a_new", "2026-01-01"), (20, "b_new", "2026-01-02")])

        # Static mode: unpartitioned whole-table INSERT OVERWRITE replaces everything
        self.cursor.execute("INSERT OVERWRITE db.part_tbl VALUES (99, 'all_replaced', '2026-02-01')")
        self.cursor.execute("SELECT id, val, dt FROM db.part_tbl ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(99, "all_replaced", "2026-02-01")])

        with self.assertRaises(ValueError):
            self.make_cursor(partition_overwrite_mode="invalid")

    def test_update_streaming_nan_parentheses_old_prefix_and_uuid_default(self):
        self.cursor.execute("CREATE TABLE db.floats (id INT, __old_id INT, f DOUBLE)")
        self.cursor.execute("""
            INSERT INTO db.floats VALUES
                (1, 10, 3.0),
                (2, 20, 10.0),
                (3, 30, CAST('NaN' AS DOUBLE))
        """)

        # Native filter with parenthesized float column must still guard NaN (must NOT rewrite or duplicate NaN row)
        cur = self.make_cursor()
        cur.BATCH_SIZE = 1
        cur._dml.batch_size = 1
        try:
            cur.execute("UPDATE db.floats SET id = id + 100 WHERE (f) > 5.0")
            cur.execute("SELECT id, __old_id, isnan(f) FROM db.floats ORDER BY __old_id")
            self.assertEqual(cur.fetchall(), [(1, 10, False), (102, 20, False), (3, 30, True)])

            # Non-native filter on keyless table with actual column named '__old_id' must not collide
            cur.execute("UPDATE db.floats SET __old_id = __old_id + 1 WHERE abs(id) = 102")
            cur.execute("SELECT id, __old_id FROM db.floats WHERE id = 102")
            self.assertEqual(cur.fetchall(), [(102, 21)])
        finally:
            cur.close()

        # UUID default in ALTER TABLE ... ADD COLUMN + UPDATE SET col = DEFAULT
        default_u = str(uuid.uuid4())
        self.cursor.execute("CREATE TABLE db.u_tbl (id INT)")
        self.cursor.execute("INSERT INTO db.u_tbl VALUES (1)")
        self.cursor.execute(f"ALTER TABLE db.u_tbl ADD COLUMN uid UUID DEFAULT '{default_u}'")
        self.cursor.execute("UPDATE db.u_tbl SET uid = NULL WHERE id = 1")
        self.cursor.execute("UPDATE db.u_tbl SET uid = DEFAULT WHERE id = 1")
        self.cursor.execute("SELECT uid FROM db.u_tbl WHERE id = 1")
        self.assertEqual(str(self.cursor.fetchone()[0]), default_u)

    def test_uuid_primary_key_update_and_delete(self):
        u1 = uuid.uuid4()
        u2 = uuid.uuid4()
        schema = Schema(
            NestedField(1, "id", UUIDType(), required=True),
            NestedField(2, "label", StringType(), required=False),
            identifier_field_ids=[1],
        )
        tbl = self.catalog.create_table("db.uuid_pk", schema)
        tbl.append(
            align_arrow_table_to_schema(
                pa.table(
                    {
                        "id": pa.array([u1.bytes, u2.bytes], type=pa.uuid()),
                        "label": pa.array(["one", "two"], type=pa.string()),
                    }
                ),
                tbl,
            )
        )

        # Non-native condition triggers PK _deduplicate_keys on pa.uuid()
        self.cursor.execute("UPDATE db.uuid_pk SET label = 'updated' WHERE upper(label) = 'ONE'")
        self.cursor.execute("SELECT label FROM db.uuid_pk ORDER BY label")
        self.assertEqual(self.cursor.fetchall(), [("two",), ("updated",)])

        self.cursor.execute("DELETE FROM db.uuid_pk WHERE lower(label) = 'updated'")
        self.cursor.execute("SELECT label FROM db.uuid_pk")
        self.assertEqual(self.cursor.fetchall(), [("two",)])

    def test_merge_cardinality_violation_and_edge_cases(self):
        self.cursor.execute("CREATE TABLE db.tgt (id INT, __iceberg_rid STRING, val STRING)")
        self.cursor.execute("CREATE TABLE db.src (id INT, val STRING, action STRING)")
        self.cursor.execute("INSERT INTO db.tgt VALUES (1, 'orig_1', 'a'), (2, 'orig_2', 'b')")
        # Two source rows match id=1 cleanly in separate WHEN MATCHED mutations -> Spark cardinality error
        self.cursor.execute("INSERT INTO db.src VALUES (1, 'x1', 'upd'), (1, 'x2', 'del')")

        with self.assertRaises(ValueError) as ctx:
            self.cursor.execute("""
                MERGE INTO db.tgt t USING db.src s ON t.id = s.id
                WHEN MATCHED AND s.action = 'upd' THEN UPDATE SET val = s.val
                WHEN MATCHED AND s.action = 'del' THEN DELETE
            """)
        self.assertIn("cardinality violation", str(ctx.exception))

        # Target must remain unmodified after failed MERGE
        self.cursor.execute("SELECT id, __iceberg_rid, val FROM db.tgt ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, "orig_1", "a"), (2, "orig_2", "b")])

        # Test DO NOTHING + CTE + single WHEN NOT MATCHED THEN INSERT + keyless siblings
        self.cursor.execute("INSERT INTO db.tgt VALUES (1, 'sibling_1', 'dup')")
        self.cursor.execute("""
            WITH staged AS (
                SELECT 1 AS id, 'upd_both' AS val, 'skip' AS action
                UNION ALL
                SELECT 2 AS id, 'upd_2' AS val, 'upd' AS action
                UNION ALL
                SELECT 3 AS id, 'ins_3' AS val, 'ins' AS action
            )
            MERGE INTO db.tgt t USING staged s ON t.id = s.id
            WHEN MATCHED AND s.action = 'skip' THEN DO NOTHING
            WHEN MATCHED THEN UPDATE SET val = s.val
            WHEN NOT MATCHED THEN INSERT (id, val) VALUES (s.id, s.val)
        """)
        self.cursor.execute("SELECT id, __iceberg_rid, val FROM db.tgt ORDER BY id, __iceberg_rid")
        self.assertEqual(
            self.cursor.fetchall(),
            [(1, "orig_1", "a"), (1, "sibling_1", "dup"), (2, "orig_2", "upd_2"), (3, None, "ins_3")],
        )

        # Single-clause WHEN NOT MATCHED THEN INSERT fast path (unmaterialized target)
        self.cursor.execute("""
            MERGE INTO db.tgt t USING (SELECT 4 AS id, 'fast_4' AS val UNION ALL SELECT 2 AS id, 'ignore_2' AS val) s
            ON t.id = s.id
            WHEN NOT MATCHED THEN INSERT (id, val) VALUES (s.id, s.val)
        """)
        self.cursor.execute("SELECT id, val FROM db.tgt WHERE id >= 2 ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(2, "upd_2"), (3, "ins_3"), (4, "fast_4")])

        # Keyless sibling preservation with backtick-quoted SQL identifiers
        self.cursor.execute("CREATE TABLE db.weird_tgt (`weird col` INT, payload STRING)")
        self.cursor.execute("CREATE TABLE db.weird_src (`weird col` INT, old_p STRING, new_p STRING)")
        self.cursor.execute("INSERT INTO db.weird_tgt VALUES (10, 'keep'), (10, 'change')")
        self.cursor.execute("INSERT INTO db.weird_src VALUES (10, 'change', 'changed')")
        self.cursor.execute("""
            MERGE INTO db.weird_tgt t USING db.weird_src s
            ON t.`weird col` = s.`weird col` AND t.payload = s.old_p
            WHEN MATCHED THEN UPDATE SET payload = s.new_p
        """)
        self.cursor.execute("SELECT `weird col`, payload FROM db.weird_tgt ORDER BY payload")
        self.assertEqual(self.cursor.fetchall(), [(10, "changed"), (10, "keep")])

    def test_spark_writes_insert_into_and_overwrite_variants(self):
        self.cursor.execute("CREATE TABLE db.mp (id INT, a STRING, b STRING) PARTITIONED BY (a, b)")
        self.cursor.execute("ALTER TABLE db.mp ADD COLUMN tag STRING DEFAULT 'def_tag'")

        # INSERT INTO TABLE ... SELECT / CTE UNION ALL / partial column list (defaults & NULLs)
        self.cursor.execute("INSERT INTO TABLE db.mp SELECT 1, 'x', 'p1', 't1'")
        self.cursor.execute(
            """
            INSERT INTO db.mp
            WITH cte AS (
                SELECT 2 AS id, 'x' AS a, 'p2' AS b, 't2' AS tag
                UNION ALL
                SELECT 3, 'y', 'p1', 't3'
            )
            SELECT id, a, b, tag FROM cte
            """
        )
        self.cursor.execute("INSERT INTO db.mp (id, a, b) VALUES (4, 'y', 'p2')")
        self.cursor.execute("SELECT id, a, b, tag FROM db.mp ORDER BY id")
        self.assertEqual(
            self.cursor.fetchall(),
            [(1, "x", "p1", "t1"), (2, "x", "p2", "t2"), (3, "y", "p1", "t3"), (4, "y", "p2", "def_tag")],
        )

        # Static partition append omitting partition columns (VALUES & SELECT)
        self.cursor.execute("INSERT INTO db.mp PARTITION (a='x', b='p3') VALUES (5, 't5')")
        self.cursor.execute("INSERT INTO db.mp PARTITION (a='x') BY NAME SELECT 'p4' AS b, 6 AS id, 't6' AS tag")
        self.cursor.execute("SELECT id, a, b, tag FROM db.mp WHERE id >= 5 ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(5, "x", "p3", "t5"), (6, "x", "p4", "t6")])

        # Mixed static + dynamic partition overwrite: PARTITION (a='x', b) replaces touched (x, p1) while keeping (x, p2), (y, ...)
        self.cursor.execute("INSERT OVERWRITE db.mp PARTITION (a='x', b) VALUES (10, 'p1', 'new_x_p1')")
        self.cursor.execute("SELECT id, a, b FROM db.mp WHERE a = 'x' ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(2, "x", "p2"), (5, "x", "p3"), (6, "x", "p4"), (10, "x", "p1")])

        # Static single-partition overwrite with 0 rows clears only that partition
        self.cursor.execute("INSERT OVERWRITE db.mp PARTITION (a='y', b='p1') SELECT 0, 'n/a' WHERE 1 = 0")
        self.cursor.execute("SELECT id FROM db.mp WHERE a = 'y' ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(4,)])

        # INSERT OVERWRITE TABLE ... BY NAME SELECT
        self.cursor.execute("CREATE TABLE db.byname_w (id INT, val STRING, part STRING) PARTITIONED BY (part)")
        self.cursor.execute("INSERT INTO db.byname_w VALUES (1, 'old', 'p1'), (2, 'old2', 'p2')")
        self.cursor.execute(
            "INSERT OVERWRITE TABLE db.byname_w BY NAME SELECT 'p9' AS part, 'replaced' AS val, 9 AS id"
        )
        self.cursor.execute("SELECT id, val, part FROM db.byname_w")
        self.assertEqual(self.cursor.fetchall(), [(9, "replaced", "p9")])

        # Self-referencing INSERT INTO ... BY NAME REPLACE WHERE ... SELECT ... FROM target
        self.cursor.execute("INSERT INTO db.byname_w VALUES (10, 'keep', 'p9')")
        self.cursor.execute(
            "INSERT INTO db.byname_w BY NAME REPLACE WHERE id = 9 SELECT part, 'self_upd' AS val, id FROM db.byname_w WHERE id = 9"
        )
        self.cursor.execute("SELECT id, val, part FROM db.byname_w ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(9, "self_upd", "p9"), (10, "keep", "p9")])

        # Bare dynamic PARTITION (col) on unpartitioned table raises ValueError
        self.cursor.execute("CREATE TABLE db.unpart_err (id INT, p STRING)")
        with self.assertRaises(ValueError):
            self.cursor.execute("INSERT OVERWRITE db.unpart_err PARTITION (p) VALUES (1, 'a')")

        # REPLACE WHERE with Float/Double NaN preservation
        self.cursor.execute("CREATE TABLE db.f_rw (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.f_rw VALUES (1, 2.0), (2, 10.0), (3, CAST('NaN' AS DOUBLE))")
        self.cursor.execute("INSERT OVERWRITE db.f_rw REPLACE WHERE f > 5.0 VALUES (20, 20.0)")
        self.cursor.execute("SELECT id, isnan(f) FROM db.f_rw ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, False), (3, True), (20, False)])

        # DataFrame INSERT paths: append, 0-row append no-op, PARTITION (p='v')
        df_init = pd.DataFrame({"id": [1], "val": ["df1"], "part": ["p1"]})
        self.cursor.execute("INSERT OVERWRITE db.byname_w", df=df_init)
        snap_before = self.catalog.load_table("db.byname_w").current_snapshot().snapshot_id
        self.cursor.execute("INSERT INTO db.byname_w", df=df_init.iloc[0:0])
        self.assertEqual(self.catalog.load_table("db.byname_w").current_snapshot().snapshot_id, snap_before)
        self.cursor.execute("INSERT INTO db.byname_w PARTITION (part='p2')", df=pd.DataFrame({"id": [2], "val": ["df2"]}))
        self.cursor.execute("SELECT id, val, part FROM db.byname_w ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, "df1", "p1"), (2, "df2", "p2")])

    def test_spark_writes_merge_into_all_clauses_and_cardinality(self):
        self.cursor.execute("CREATE TABLE db.m_tgt (id INT PRIMARY KEY, count INT, category STRING)")
        self.cursor.execute("ALTER TABLE db.m_tgt ADD COLUMN tag STRING DEFAULT 'def_tag'")
        self.cursor.execute("CREATE TABLE db.m_src (id INT, count INT, category STRING, tag STRING, op STRING)")

        self.cursor.execute("""
            INSERT INTO db.m_tgt VALUES
                (1, 10, 'a', 't1'),
                (2, 20, 'b', 't2'),
                (3, 30, 'c', 't3'),
                (4, 40, 'd', 't4'),
                (5, 50, 'c', 't5')
        """)
        self.cursor.execute("""
            INSERT INTO db.m_src VALUES
                (1, 5, 'a', 'new', 'inc'),
                (2, 0, 'b', 'new', 'delete'),
                (3, 99, 'c_new', 'new', 'all'),
                (6, 60, 'f', 'ignored', 'ins'),
                (7, 70, 'g', 't7', 'star')
        """)

        # Full Spark MERGE with ordered WHEN MATCHED, UPDATE SET *, explicit INSERT with DEFAULT, INSERT *, WHEN NOT MATCHED BY SOURCE
        self.cursor.execute("""
            MERGE INTO db.m_tgt t
            USING db.m_src s ON t.id = s.id
            WHEN MATCHED AND s.op = 'delete' THEN DELETE
            WHEN MATCHED AND s.op = 'inc' THEN UPDATE SET t.count = t.count + s.count
            WHEN MATCHED THEN UPDATE SET *
            WHEN NOT MATCHED AND s.op = 'ins' THEN INSERT (id, count, category, tag) VALUES (s.id, s.count, s.category, DEFAULT)
            WHEN NOT MATCHED THEN INSERT *
            WHEN NOT MATCHED BY SOURCE AND t.category = 'c' THEN UPDATE SET count = 0
            WHEN NOT MATCHED BY SOURCE THEN DELETE
        """)
        self.cursor.execute("SELECT id, count, category, tag FROM db.m_tgt ORDER BY id")
        self.assertEqual(
            self.cursor.fetchall(),
            [
                (1, 15, "a", "t1"),
                (3, 99, "c_new", "new"),
                (5, 0, "c", "t5"),
                (6, 60, "f", "def_tag"),
                (7, 70, "g", "t7"),
            ],
        )

        # UPDATE SET * EXCEPT (...) + INSERT * EXCEPT (...) + WHEN NOT MATCHED BY TARGET THEN INSERT *
        self.cursor.execute("TRUNCATE TABLE db.m_src")
        self.cursor.execute("INSERT INTO db.m_src VALUES (1, 100, 'changed', 't1_new', 'u'), (8, 80, 'h', 't8', 'i')")
        self.cursor.execute("""
            MERGE INTO db.m_tgt t
            USING (SELECT id, count, category, tag FROM db.m_src) s ON t.id = s.id
            WHEN MATCHED THEN UPDATE SET * EXCEPT (category)
            WHEN NOT MATCHED THEN INSERT * EXCEPT (tag)
        """)
        self.cursor.execute("SELECT id, count, category, tag FROM db.m_tgt WHERE id IN (1, 8) ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 100, "a", "t1_new"), (8, 80, "h", "def_tag")])

        self.cursor.execute("""
            MERGE INTO db.m_tgt t
            USING (SELECT 9 AS id, 90 AS count, 'i' AS category, 't9' AS tag) s ON t.id = s.id
            WHEN NOT MATCHED BY TARGET THEN INSERT *
        """)
        self.cursor.execute("SELECT id, count FROM db.m_tgt WHERE id = 9")
        self.assertEqual(self.cursor.fetchall(), [(9, 90)])

        # Spark MERGE cardinality matrix:
        # 1) Single-clause 2-to-1 source match -> ValueError
        with self.assertRaises(ValueError):
            self.cursor.execute("""
                MERGE INTO db.m_tgt t
                USING (SELECT 1 AS id, 111 AS count UNION ALL SELECT 1 AS id, 222 AS count) s
                ON t.id = s.id
                WHEN MATCHED THEN UPDATE SET count = s.count
            """)

        # 2) Duplicate source keys where ONLY ONE row satisfies WHEN MATCHED AND <cond> -> succeeds!
        self.cursor.execute("""
            MERGE INTO db.m_tgt t
            USING (SELECT 1 AS id, 555 AS count, 1 AS pick UNION ALL SELECT 1 AS id, 999 AS count, 0 AS pick) s
            ON t.id = s.id
            WHEN MATCHED AND s.pick = 1 THEN UPDATE SET count = s.count
        """)
        self.cursor.execute("SELECT count FROM db.m_tgt WHERE id = 1")
        self.assertEqual(self.cursor.fetchone()[0], 555)

        # 3) Keyless 1-source-to-many-target match -> succeeds (updates both target rows)
        self.cursor.execute("CREATE TABLE db.m_keyless (k INT, v STRING)")
        self.cursor.execute("INSERT INTO db.m_keyless VALUES (1, 'old1'), (1, 'old2')")
        self.cursor.execute("""
            MERGE INTO db.m_keyless t USING (SELECT 1 AS k, 'both_new' AS v) s ON t.k = s.k
            WHEN MATCHED THEN UPDATE SET v = s.v
        """)
        self.cursor.execute("SELECT k, v FROM db.m_keyless ORDER BY v")
        self.assertEqual(self.cursor.fetchall(), [(1, "both_new"), (1, "both_new")])

        # MERGE with DataFrame source + unaliased same-leaf tables across namespaces + cap fallback
        self.cursor.execute("CREATE DATABASE ns1")
        self.cursor.execute("CREATE DATABASE ns2")
        self.cursor.execute("CREATE TABLE ns1.orders (id INT, amt INT)")
        self.cursor.execute("CREATE TABLE ns2.orders (id INT, amt INT)")
        self.cursor.execute("INSERT INTO ns1.orders VALUES (1, 10), (2, 20)")
        self.cursor.execute("INSERT INTO ns2.orders VALUES (2, 200), (3, 300)")
        self.cursor.execute("""
            MERGE INTO ns1.orders USING ns2.orders ON ns1.orders.id = ns2.orders.id
            WHEN MATCHED THEN UPDATE SET ns1.orders.amt = ns2.orders.amt
            WHEN NOT MATCHED THEN INSERT (id, amt) VALUES (ns2.orders.id, ns2.orders.amt)
        """)
        self.cursor.execute("SELECT id, amt FROM ns1.orders ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 10), (2, 200), (3, 300)])

        cap_cur = self.make_cursor()
        cap_cur._dml.max_single_key_rows = 1
        try:
            df_src = pd.DataFrame({"id": [1, 2], "amt": [11, 22]})
            cap_cur.execute("""
                MERGE INTO ns1.orders t USING src_df s ON t.id = s.id
                WHEN MATCHED THEN UPDATE SET amt = s.amt
            """, df=df_src)
            cap_cur.execute("SELECT id, amt FROM ns1.orders ORDER BY id")
            self.assertEqual(cap_cur.fetchall(), [(1, 11), (2, 22), (3, 300)])
        finally:
            cap_cur.close()

    def test_spark_writes_update_delete_and_truncate(self):
        # 1. UPDATE & DELETE variants on PK table (multi-col SET, alias, subquery, cap fallback, unconditional)
        self.cursor.execute("CREATE TABLE db.pk_w (id INT PRIMARY KEY, count INT, category STRING)")
        self.cursor.execute("CREATE TABLE db.filter_ids (id INT)")
        self.cursor.execute("INSERT INTO db.pk_w VALUES (1, 10, 'a'), (2, 20, 'b'), (3, 30, 'a'), (4, 40, 'c')")
        self.cursor.execute("INSERT INTO db.filter_ids VALUES (2), (3)")

        # Aliased + multi-col UPDATE
        self.cursor.execute("UPDATE db.pk_w AS t SET t.count = t.count + 1, t.category = 'aa' WHERE t.id = 1")
        # Subquery UPDATE (PK path) & DELETE
        self.cursor.execute("UPDATE db.pk_w SET count = count + 5 WHERE id IN (SELECT id FROM db.filter_ids)")
        self.cursor.execute("DELETE FROM db.pk_w AS t WHERE t.id = 4")
        self.cursor.execute("SELECT id, count, category FROM db.pk_w ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 11, "aa"), (2, 25, "b"), (3, 35, "a")])

        # Unconditional UPDATE
        self.cursor.execute("UPDATE db.pk_w SET count = count * 2")
        self.cursor.execute("SELECT id, count FROM db.pk_w ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 22), (2, 50), (3, 70)])

        # Cap fallback for PK UPDATE & DELETE (max_single_key_rows = 1)
        cap_cur = self.make_cursor()
        cap_cur._dml.max_single_key_rows = 1
        try:
            cap_cur.execute("UPDATE db.pk_w SET category = 'Bulk' WHERE id IN (SELECT id FROM db.filter_ids)")
            cap_cur.execute("SELECT id, category FROM db.pk_w ORDER BY id")
            self.assertEqual(cap_cur.fetchall(), [(1, "aa"), (2, "Bulk"), (3, "Bulk")])

            cap_cur.execute("DELETE FROM db.pk_w WHERE id IN (SELECT id FROM db.filter_ids)")
            cap_cur.execute("SELECT id, category FROM db.pk_w")
            self.assertEqual(cap_cur.fetchall(), [(1, "aa")])
        finally:
            cap_cur.close()

        # 2. Nested struct column triggers full-table CoW on non-native UPDATE & DELETE
        self.cursor.execute("CREATE TABLE db.nested_u (id INT, meta STRUCT<k: STRING>)")
        self.cursor.execute("INSERT INTO db.nested_u", df=pd.DataFrame({"id": [1, 2], "meta": [{"k": "a"}, {"k": "b"}]}))
        self.cursor.execute("UPDATE db.nested_u SET id = id + 100 WHERE meta.k = 'a'")
        self.cursor.execute("DELETE FROM db.nested_u WHERE meta.k = 'b'")
        self.cursor.execute("SELECT id, meta.k FROM db.nested_u")
        self.assertEqual(self.cursor.fetchall(), [(101, "a")])

        # Unsupported UPDATE ... FROM and DELETE ... USING raise NotImplementedError
        with self.assertRaises(NotImplementedError):
            self.cursor.execute("UPDATE db.pk_w SET count = 1 FROM db.filter_ids WHERE pk_w.id = filter_ids.id")
        with self.assertRaises(NotImplementedError):
            self.cursor.execute("DELETE FROM db.pk_w USING db.filter_ids WHERE pk_w.id = filter_ids.id")

        # 3. Unconditional DELETE & TRUNCATE TABLE (auto-commit + transactional rollback)
        self.cursor.execute("DELETE FROM db.pk_w")
        self.cursor.execute("SELECT COUNT(*) FROM db.pk_w")
        self.assertEqual(self.cursor.fetchone()[0], 0)

        self.cursor.execute("INSERT INTO db.pk_w VALUES (10, 100, 'keep'), (20, 200, 'keep')")
        self.cursor.begin()
        self.cursor.execute("TRUNCATE TABLE db.pk_w")
        self.cursor.execute("INSERT INTO db.pk_w VALUES (99, 999, 'tmp')")
        self.cursor.rollback()
        self.cursor.execute("SELECT id, count FROM db.pk_w ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(10, 100), (20, 200)])

        self.cursor.execute("TRUNCATE TABLE db.pk_w")
        self.cursor.execute("SELECT COUNT(*) FROM db.pk_w")
        self.assertEqual(self.cursor.fetchone()[0], 0)

    # ── Float NaN, CTE, struct assignment & partition transform edge cases ───

    def test_update_float_neq_nan_no_duplication_and_root_guard(self):
        self.cursor.execute("CREATE TABLE db.nan_upd (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.nan_upd VALUES (1, 1.0), (2, 10.0), (3, CAST('NaN' AS DOUBLE))")
        self.cursor.execute("UPDATE db.nan_upd SET id = id + 100 WHERE f != 1.0")
        self.cursor.execute("SELECT COUNT(*) FROM db.nan_upd")
        self.assertEqual(self.cursor.fetchone()[0], 3)
        self.assertFalse(hasattr(_nan_rewrite_mod, "guard_duckdb_float_nan"))
        self.assertTrue(_nan_rewrite_mod.has_unsafe_negated_float_pred(parse_one("NOT (f > 5.0)", dialect=Iceberg), {"f"}))

    def test_delete_float_neq_native_vs_fallback_consistency(self):
        self.cursor.execute("CREATE TABLE db.nan_del_a (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.nan_del_a VALUES (1, 1.0), (2, CAST('NaN' AS DOUBLE))")
        self.cursor.execute("INSERT INTO db.nan_del_a VALUES (3, 10.0), (4, NULL), (5, CAST('NaN' AS DOUBLE))")

        for suffix, where_sql in [
            ("neq", "f != 1.0"),
            ("notin", "f NOT IN (1.0, 10.0)"),
            ("or", "f != 1.0 OR id = 4"),
            ("is_not_null", "f IS NOT NULL"),
        ]:
            with self.subTest(case=suffix):
                self.cursor.execute(f"CREATE TABLE db.nan_{suffix}_a AS SELECT * FROM db.nan_del_a")
                self.cursor.execute(f"CREATE TABLE db.nan_{suffix}_b AS SELECT * FROM db.nan_del_a")

                self.cursor.execute(f"SELECT id FROM db.nan_{suffix}_a WHERE {where_sql} ORDER BY id")
                sel_native = self.cursor.fetchall()
                self.cursor.execute(f"SELECT id FROM db.nan_{suffix}_b WHERE ({where_sql}) AND abs(id) > 0 ORDER BY id")
                sel_fallback = self.cursor.fetchall()
                self.assertEqual(sel_native, sel_fallback)

                self.cursor.execute(f"SELECT COUNT(*) FROM db.nan_{suffix}_a WHERE {where_sql}")
                cnt_native = self.cursor.fetchone()[0]
                self.assertEqual(cnt_native, len(sel_fallback))

                self.cursor.execute(f"DELETE FROM db.nan_{suffix}_a WHERE {where_sql}")
                self.cursor.execute(f"DELETE FROM db.nan_{suffix}_b WHERE ({where_sql}) AND abs(id) > 0")

                self.cursor.execute(f"SELECT id FROM db.nan_{suffix}_a ORDER BY id")
                rem_a = self.cursor.fetchall()
                self.cursor.execute(f"SELECT id FROM db.nan_{suffix}_b ORDER BY id")
                rem_b = self.cursor.fetchall()
                self.assertEqual(rem_a, rem_b)

        # UPDATE native vs fallback consistency on mixed [1.0, NaN] Parquet files
        self.cursor.execute("CREATE TABLE db.nan_upd_a AS SELECT * FROM db.nan_del_a")
        self.cursor.execute("CREATE TABLE db.nan_upd_b AS SELECT * FROM db.nan_del_a")
        self.cursor.execute("UPDATE db.nan_upd_a SET id = id + 100 WHERE f NOT IN (1.0, 2.0)")
        upd_count_native = self.cursor.rowcount
        self.cursor.execute("UPDATE db.nan_upd_b SET id = id + 100 WHERE f NOT IN (1.0, 2.0) AND abs(id) > 0")
        upd_count_fallback = self.cursor.rowcount
        self.assertEqual(upd_count_native, upd_count_fallback)
        self.cursor.execute("SELECT id, isnan(f) FROM db.nan_upd_a ORDER BY id")
        upd_rows_a = self.cursor.fetchall()
        self.cursor.execute("SELECT id, isnan(f) FROM db.nan_upd_b ORDER BY id")
        self.assertEqual(upd_rows_a, self.cursor.fetchall())
        self.assertEqual(upd_rows_a, [(1, False), (4, None), (102, True), (103, False), (105, True)])

        # INSERT ... REPLACE WHERE with float != 1.0
        self.cursor.execute("CREATE TABLE db.nan_rep AS SELECT * FROM db.nan_del_a")
        self.cursor.execute("INSERT INTO db.nan_rep REPLACE WHERE f != 1.0 VALUES (99, 99.0)")
        self.cursor.execute("SELECT id FROM db.nan_rep ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1,), (4,), (99,)])

    def test_update_nested_struct_field_does_not_overwrite_top_level_column(self):
        self.cursor.execute("CREATE TABLE db.nest_upd (x INT, point STRUCT<x: INT, y: INT>)")
        self.cursor.execute("INSERT INTO db.nest_upd", df=pd.DataFrame({"x": [10], "point": [{"x": 1, "y": 2}]}))
        with self.assertRaises((ValueError, NotImplementedError)):
            self.cursor.execute("UPDATE db.nest_upd SET point.x = 999")

    def test_with_cte_delete_and_update(self):
        self.cursor.execute("CREATE TABLE db.cte_dml (id INT PRIMARY KEY, v STRING)")
        self.cursor.execute("INSERT INTO db.cte_dml VALUES (1, 'a'), (2, 'b')")

        self.cursor.execute("WITH c AS (SELECT 1 AS id) UPDATE db.cte_dml SET v = 'z' WHERE id IN (SELECT id FROM c)")
        self.cursor.execute("SELECT id, v FROM db.cte_dml ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, "z"), (2, "b")])

        self.cursor.execute("WITH c AS (SELECT 1 AS id) DELETE FROM db.cte_dml WHERE id IN (SELECT id FROM c)")
        self.cursor.execute("SELECT id, v FROM db.cte_dml ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(2, "b")])

    def test_dynamic_partition_overwrite_non_identity_transform(self):
        self.cursor.execute("CREATE TABLE db.part_day (id INT, ts TIMESTAMP_NTZ) PARTITIONED BY (days(ts))")
        self.cursor.execute(
            "INSERT INTO db.part_day VALUES (1, TIMESTAMP '2026-01-01 10:00:00'), (2, TIMESTAMP '2026-01-02 10:00:00')"
        )
        dyn_cur = self.make_cursor(partition_overwrite_mode="dynamic")
        try:
            dyn_cur.execute("INSERT OVERWRITE db.part_day VALUES (10, TIMESTAMP '2026-01-01 12:00:00')")
            dyn_cur.execute("SELECT id FROM db.part_day ORDER BY id")
            self.assertEqual(dyn_cur.fetchall(), [(2,), (10,)])
        finally:
            dyn_cur.close()

    def test_merge_rejects_nested_struct_set_and_df_explicit_cols(self):
        self.cursor.execute("CREATE TABLE db.m_nest (id INT, x INT, point STRUCT<x: INT, y: INT>)")
        self.cursor.execute("INSERT INTO db.m_nest", df=pd.DataFrame({"id": [1], "x": [10], "point": [{"x": 1, "y": 2}]}))
        with self.assertRaises((ValueError, NotImplementedError)):
            self.cursor.execute(
                "MERGE INTO db.m_nest t USING (SELECT 1 AS id, 99 AS nx) s ON t.id = s.id "
                "WHEN MATCHED THEN UPDATE SET point.x = s.nx"
            )

        self.cursor.execute("CREATE TABLE db.exp_df (id INT, name STRING, tag STRING)")
        self.cursor.execute("INSERT INTO db.exp_df (id, name)", df=pd.DataFrame({"name": ["alice"], "id": [1]}))
        self.cursor.execute("SELECT id, name, tag FROM db.exp_df")
        self.assertEqual(self.cursor.fetchall(), [(1, "alice", None)])

    def test_delete_and_select_not_float_lt_native_vs_fallback_consistency(self):
        self.cursor.execute("CREATE TABLE db.nflt_a (id INT, f DOUBLE)")
        self.cursor.execute(
            "INSERT INTO db.nflt_a VALUES (1, 1.0), (2, 10.0), (3, CAST('NaN' AS DOUBLE)), (4, NULL)"
        )
        self.cursor.execute("CREATE TABLE db.nflt_b AS SELECT * FROM db.nflt_a")

        self.cursor.execute("SELECT id FROM db.nflt_a WHERE NOT (f < 5.0) ORDER BY id")
        sel_native = self.cursor.fetchall()
        self.cursor.execute("SELECT id FROM db.nflt_b WHERE (NOT (f < 5.0)) OR abs(id) = 999 ORDER BY id")
        sel_fallback = self.cursor.fetchall()
        self.assertEqual(sel_native, [(2,), (3,)])
        self.assertEqual(sel_native, sel_fallback)

        self.cursor.execute("DELETE FROM db.nflt_a WHERE NOT (f < 5.0)")
        self.cursor.execute("DELETE FROM db.nflt_b WHERE (NOT (f < 5.0)) OR abs(id) = 999")
        self.cursor.execute("SELECT id FROM db.nflt_a ORDER BY id")
        rem_native = self.cursor.fetchall()
        self.cursor.execute("SELECT id FROM db.nflt_b ORDER BY id")
        rem_fallback = self.cursor.fetchall()
        self.assertEqual(rem_native, [(1,), (4,)])
        self.assertEqual(rem_native, rem_fallback)

    def test_static_partition_overwrite_zero_rows_clears_partition_in_dynamic_mode(self):
        self.cursor.execute("CREATE TABLE db.dyn_static_p (id INT, dt STRING) PARTITIONED BY (dt)")
        self.cursor.execute("INSERT INTO db.dyn_static_p VALUES (1, '2026-01-01'), (2, '2026-01-02')")
        dyn_cur = self.make_cursor(partition_overwrite_mode="dynamic")
        try:
            dyn_cur.execute("INSERT OVERWRITE db.dyn_static_p PARTITION (dt='2026-01-01') SELECT 99 WHERE 1 = 0")
            dyn_cur.execute("SELECT id, dt FROM db.dyn_static_p ORDER BY id")
            self.assertEqual(dyn_cur.fetchall(), [(2, "2026-01-02")])
        finally:
            dyn_cur.close()

    def test_full_cow_multi_col_update_and_merge_no_extra_select_star(self):
        self.cursor.execute("CREATE TABLE db.fc_upd (id INT, a INT, b INT, meta STRUCT<k: STRING>)")
        self.cursor.execute("CREATE TABLE db.fc_ids (id INT)")
        self.cursor.execute(
            "INSERT INTO db.fc_upd",
            df=pd.DataFrame({"id": [1, 2], "a": [10, 30], "b": [20, 40], "meta": [{"k": "x"}, {"k": "y"}]}),
        )
        self.cursor.execute("INSERT INTO db.fc_ids VALUES (1)")
        self.cursor.execute("UPDATE db.fc_upd SET a = a + 1, b = b + 2 WHERE id IN (SELECT id FROM db.fc_ids)")
        self.cursor.execute("SELECT id, a, b FROM db.fc_upd ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 11, 22), (2, 30, 40)])

        self.cursor.execute("CREATE TABLE db.m_nocopy_tgt (id INT PRIMARY KEY, v STRING)")
        self.cursor.execute("CREATE TABLE db.m_nocopy_src (id INT, v STRING)")
        self.cursor.execute("INSERT INTO db.m_nocopy_tgt VALUES (1, 'old')")
        self.cursor.execute("INSERT INTO db.m_nocopy_src VALUES (1, 'new')")
        orig_sql = self.cursor._query.conn.sql
        executed_sql = []

        def spy_sql(query_str, *args, **kwargs):
            executed_sql.append(query_str)
            return orig_sql(query_str, *args, **kwargs)

        with patch.object(self.cursor._query, "_duckdb_conn", wraps=self.cursor._query.conn) as conn_spy:
            conn_spy.sql.side_effect = spy_sql
            self.cursor.execute(
                "MERGE INTO db.m_nocopy_tgt t USING db.m_nocopy_src s ON t.id = s.id "
                "WHEN MATCHED THEN UPDATE SET v = s.v"
            )
        self.assertFalse(any(q.startswith('SELECT * FROM "temp_') for q in executed_sql))
        self.cursor.execute("SELECT id, v FROM db.m_nocopy_tgt")
        self.assertEqual(self.cursor.fetchall(), [(1, "new")])

    def test_full_cow_delete_compound_and_or_precedence(self):
        self.cursor.execute("CREATE TABLE db.cow_and (id INT, meta STRUCT<k: STRING>)")
        self.cursor.execute(
            "INSERT INTO db.cow_and",
            df=pd.DataFrame({"id": [1, 2, 3], "meta": [{"k": "a"}, {"k": "b"}, {"k": "c"}]}),
        )
        self.cursor.execute("DELETE FROM db.cow_and WHERE id = 1 AND meta.k = 'a'")
        self.cursor.execute("SELECT id FROM db.cow_and ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(2,), (3,)])

        self.cursor.execute("CREATE TABLE db.cow_or (id INT, meta STRUCT<k: STRING>)")
        self.cursor.execute(
            "INSERT INTO db.cow_or",
            df=pd.DataFrame({"id": [1, 2, 3], "meta": [{"k": "a"}, {"k": "b"}, {"k": "c"}]}),
        )
        self.cursor.execute("DELETE FROM db.cow_or WHERE id = 1 OR meta.k = 'b'")
        self.cursor.execute("SELECT id FROM db.cow_or ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(3,)])

    def test_merge_multiple_when_clauses_with_compound_and_or_conditions(self):
        self.cursor.execute("CREATE TABLE db.m_and_tgt (id INT PRIMARY KEY, v STRING)")
        self.cursor.execute("INSERT INTO db.m_and_tgt VALUES (1, 'old1'), (2, 'old2'), (3, 'old3')")
        self.cursor.execute("CREATE TABLE db.m_and_src (id INT, a INT, b INT)")
        self.cursor.execute("INSERT INTO db.m_and_src VALUES (1, 1, 2), (2, 1, 0), (3, 0, 0)")
        self.cursor.execute("""
            MERGE INTO db.m_and_tgt t USING db.m_and_src s ON t.id = s.id
            WHEN MATCHED AND s.a = 1 AND s.b = 2 THEN UPDATE SET v = 'first'
            WHEN MATCHED THEN UPDATE SET v = 'second'
        """)
        self.cursor.execute("SELECT id, v FROM db.m_and_tgt ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, "first"), (2, "second"), (3, "second")])

        self.cursor.execute("CREATE TABLE db.m_or_tgt (id INT PRIMARY KEY, v STRING)")
        self.cursor.execute("INSERT INTO db.m_or_tgt VALUES (1, 'old1'), (2, 'old2'), (3, 'old3')")
        self.cursor.execute("CREATE TABLE db.m_or_src (id INT, a INT, b INT)")
        self.cursor.execute("INSERT INTO db.m_or_src VALUES (1, 1, 0), (2, 0, 2), (3, 0, 0)")
        self.cursor.execute("""
            MERGE INTO db.m_or_tgt t USING db.m_or_src s ON t.id = s.id
            WHEN MATCHED AND s.a = 1 OR s.b = 2 THEN UPDATE SET v = 'first'
            WHEN MATCHED THEN UPDATE SET v = 'second'
        """)
        self.cursor.execute("SELECT id, v FROM db.m_or_tgt ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, "first"), (2, "first"), (3, "second")])

    def test_merge_into_with_uuid_join_key(self):
        u1, u2, u3 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        u_schema = Schema(
            NestedField(1, "id", UUIDType(), required=True),
            NestedField(2, "v", StringType(), required=False),
            identifier_field_ids=[1],
        )
        u_tgt = self.catalog.create_table("db.m_uuid_tgt", u_schema)
        u_tgt.append(
            align_arrow_table_to_schema(
                pa.table({"id": pa.array([u1.bytes, u2.bytes], type=pa.uuid()), "v": ["old1", "old2"]}),
                u_tgt,
            )
        )
        u_src = self.catalog.create_table("db.m_uuid_src", u_schema)
        u_src.append(
            align_arrow_table_to_schema(
                pa.table({"id": pa.array([u1.bytes, u3.bytes], type=pa.uuid()), "v": ["new1", "ins3"]}),
                u_src,
            )
        )
        self.cursor.execute("""
            MERGE INTO db.m_uuid_tgt t USING db.m_uuid_src s ON t.id = s.id
            WHEN MATCHED THEN UPDATE SET v = s.v
            WHEN NOT MATCHED THEN INSERT *
        """)
        self.cursor.execute("SELECT v FROM db.m_uuid_tgt ORDER BY v")
        self.assertEqual(self.cursor.fetchall(), [("ins3",), ("new1",), ("old2",)])

    def test_delete_float_gt_native_vs_fallback_nan_consistency(self):
        self.cursor.execute("CREATE TABLE db.nan_gt_a (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.nan_gt_a VALUES (1, 1.0), (2, 10.0), (3, CAST('NaN' AS DOUBLE))")
        self.cursor.execute("CREATE TABLE db.nan_gt_b AS SELECT * FROM db.nan_gt_a")

        self.cursor.execute("DELETE FROM db.nan_gt_a WHERE f > 5.0")
        self.cursor.execute("DELETE FROM db.nan_gt_b WHERE f > 5.0 OR abs(id) = 999")
        self.cursor.execute("SELECT id FROM db.nan_gt_a ORDER BY id")
        rem_a = self.cursor.fetchall()
        self.cursor.execute("SELECT id FROM db.nan_gt_b ORDER BY id")
        rem_b = self.cursor.fetchall()
        self.assertEqual(rem_a, [(1,), (3,)])
        self.assertEqual(rem_a, rem_b)

    def test_full_cow_multi_col_update_with_qualified_struct_rhs(self):
        self.cursor.execute("CREATE TABLE db.fc_st (id INT, a INT, b INT, meta STRUCT<v: INT>)")
        self.cursor.execute(
            "INSERT INTO db.fc_st",
            df=pd.DataFrame({"id": [1, 2], "a": [0, 0], "b": [0, 0], "meta": [{"v": 10}, {"v": 20}]}),
        )
        self.cursor.execute("UPDATE db.fc_st SET a = db.fc_st.meta.v, b = b + 1 WHERE abs(id) = 1")
        self.cursor.execute("SELECT id, a, b FROM db.fc_st ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 10, 1), (2, 0, 0)])

    def test_merge_unaliased_qualified_struct_ref_in_on_clause(self):
        self.cursor.execute("CREATE TABLE db.ms_tgt (id INT, meta STRUCT<k: STRING>)")
        self.cursor.execute(
            "INSERT INTO db.ms_tgt",
            df=pd.DataFrame({"id": [1], "meta": [{"k": "old"}]}),
        )
        self.cursor.execute("CREATE TABLE db.ms_src (id INT, k STRING)")
        self.cursor.execute("INSERT INTO db.ms_src VALUES (1, 'old')")
        self.cursor.execute("""
            MERGE INTO db.ms_tgt USING db.ms_src
            ON db.ms_tgt.id = db.ms_src.id AND db.ms_tgt.meta.k = db.ms_src.k
            WHEN MATCHED THEN UPDATE SET id = 99
        """)
        self.cursor.execute("SELECT id FROM db.ms_tgt")
        self.assertEqual(self.cursor.fetchall(), [(99,)])

    def test_insert_replace_where_with_cte(self):
        self.cursor.execute("CREATE TABLE db.rw_cte (id INT, v STRING)")
        self.cursor.execute("INSERT INTO db.rw_cte VALUES (1, 'a'), (2, 'b')")
        self.cursor.execute("""
            WITH targets AS (SELECT 1 AS id)
            INSERT INTO db.rw_cte REPLACE WHERE id IN (SELECT id FROM targets)
            VALUES (1, 'replaced')
        """)
        self.cursor.execute("SELECT id, v FROM db.rw_cte ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, "replaced"), (2, "b")])

    def test_update_out_of_range_int_preserves_null_rows(self):
        self.cursor.execute("CREATE TABLE db.upd_ovf (id INT, v INT, label STRING)")
        self.cursor.execute("INSERT INTO db.upd_ovf VALUES (1, 10, 'a'), (2, NULL, 'b')")
        self.cursor.execute("UPDATE db.upd_ovf SET label = 'updated' WHERE v < 3000000000")
        self.cursor.execute("SELECT id, v, label FROM db.upd_ovf ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 10, "updated"), (2, None, "b")])

    def test_full_cow_conditional_update_returns_exact_rowcount_and_early_cap_bailout(self):
        self.cursor.execute("CREATE TABLE db.fc_rc (id INT, v INT, meta STRUCT<k: STRING>)")
        self.cursor.execute(
            "INSERT INTO db.fc_rc",
            df=pd.DataFrame({
                "id": [1, 2, 3],
                "v": [10, 20, 30],
                "meta": [{"k": "hit"}, {"k": "miss"}, {"k": "hit"}],
            }),
        )
        self.cursor.execute("UPDATE db.fc_rc SET v = v + 1 WHERE meta.k = 'hit'")
        self.assertEqual(self.cursor.rowcount, 2)
        self.cursor.execute("SELECT id, v FROM db.fc_rc ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 11), (2, 20), (3, 31)])

        # Streaming PK UPDATE with batch_size=1 and max_single_key_rows=1 bails out early to full-CoW
        self.cursor.execute("CREATE TABLE db.pk_cap (id INT PRIMARY KEY, v INT)")
        self.cursor.execute("INSERT INTO db.pk_cap VALUES (1, 10), (2, 20), (3, 30)")
        cap_cur = self.make_cursor()
        cap_cur.BATCH_SIZE = 1
        cap_cur._dml.batch_size = 1
        cap_cur._dml.max_single_key_rows = 1
        try:
            with patch.object(cap_cur._dml, "_execute_full_cow", wraps=cap_cur._dml._execute_full_cow) as cow_spy:
                cap_cur.execute("UPDATE db.pk_cap SET v = v + 100 WHERE abs(id) <= 2")
            self.assertEqual(cow_spy.call_count, 1)
            self.assertEqual(cap_cur.rowcount, 2)
            cap_cur.execute("SELECT id, v FROM db.pk_cap ORDER BY id")
            self.assertEqual(cap_cur.fetchall(), [(1, 110), (2, 120), (3, 30)])
        finally:
            cap_cur.close()

    def test_failed_multibatch_insert_in_transaction_does_not_commit_partial_rows(self):
        self.cursor.execute("CREATE TABLE db.t_atom (id INT)")
        self.cursor.execute("INSERT INTO db.t_atom VALUES (0)")
        self.cursor.begin()
        self.cursor.execute("INSERT INTO db.t_atom VALUES (1)")
        with self.assertRaises(Exception):
            self.cursor.execute(
                "INSERT INTO db.t_atom "
                "SELECT CASE WHEN i = 9000 THEN 'bad' ELSE CAST(i AS VARCHAR) END "
                "FROM range(9100) AS r(i)"
            )
        self.cursor.commit()
        self.cursor.execute("SELECT COUNT(*) FROM db.t_atom")
        self.assertEqual(self.cursor.fetchone()[0], 2)

    def test_merge_explicit_alias_colliding_with_other_table_leaf_name(self):
        self.cursor.execute("CREATE DATABASE db_m1")
        self.cursor.execute("CREATE DATABASE db_m2")

        self.cursor.execute("CREATE TABLE db_m1.orders (id INT PRIMARY KEY, val INT)")
        self.cursor.execute("INSERT INTO db_m1.orders VALUES (1, 10), (2, 20)")
        self.cursor.execute("CREATE TABLE db_m2.staging (id INT, val INT)")
        self.cursor.execute("INSERT INTO db_m2.staging VALUES (1, 100)")
        self.cursor.execute(
            "MERGE INTO db_m1.orders "
            "USING db_m2.staging AS orders "
            "ON db_m1.orders.id = orders.id "
            "WHEN MATCHED THEN UPDATE SET val = orders.val"
        )
        self.cursor.execute("SELECT id, val FROM db_m1.orders ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 100), (2, 20)])

        self.cursor.execute("CREATE TABLE db_m1.tgt_tbl (id INT PRIMARY KEY, val INT)")
        self.cursor.execute("INSERT INTO db_m1.tgt_tbl VALUES (1, 10), (2, 20)")
        self.cursor.execute("CREATE TABLE db_m2.orders (id INT, val INT)")
        self.cursor.execute("INSERT INTO db_m2.orders VALUES (1, 100)")
        self.cursor.execute(
            "MERGE INTO db_m1.tgt_tbl AS orders "
            "USING db_m2.orders "
            "ON orders.id = db_m2.orders.id "
            "WHEN MATCHED THEN UPDATE SET val = db_m2.orders.val"
        )
        self.cursor.execute("SELECT id, val FROM db_m1.tgt_tbl ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 100), (2, 20)])

    def test_merge_on_clause_with_unqualified_same_table_equality(self):
        self.cursor.execute("CREATE TABLE db.mt_unq (id INT PRIMARY KEY, a INT, b INT, val INT)")
        self.cursor.execute("INSERT INTO db.mt_unq VALUES (1, 5, 5, 10), (2, 5, 6, 20)")
        self.cursor.execute("CREATE TABLE db.ms_unq (id INT, val INT)")
        self.cursor.execute("INSERT INTO db.ms_unq VALUES (1, 100), (2, 200)")
        self.cursor.execute(
            "MERGE INTO db.mt_unq t "
            "USING db.ms_unq s "
            "ON t.id = s.id AND t.a = b "
            "WHEN MATCHED THEN UPDATE SET val = s.val"
        )
        self.cursor.execute("SELECT id, val FROM db.mt_unq ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 100), (2, 20)])

    def test_merge_with_struct_join_key(self):
        self.cursor.execute("CREATE TABLE db.m_st (k STRUCT<a: INT>, v INT)")
        self.cursor.execute("INSERT INTO db.m_st SELECT named_struct('a', 1), 10 UNION ALL SELECT named_struct('a', 2), 20")
        self.cursor.execute("CREATE TABLE db.m_ss (k STRUCT<a: INT>, v INT)")
        self.cursor.execute("INSERT INTO db.m_ss SELECT named_struct('a', 1), 100")
        self.cursor.execute(
            "MERGE INTO db.m_st t "
            "USING db.m_ss s "
            "ON t.k = s.k "
            "WHEN MATCHED THEN UPDATE SET v = s.v"
        )
        self.cursor.execute("SELECT k, v FROM db.m_st ORDER BY v")
        self.assertEqual(self.cursor.fetchall(), [({"a": 2}, 20), ({"a": 1}, 100)])

    def test_merge_float_nan_ordering_in_when_conditions(self):
        self.cursor.execute("CREATE TABLE db.m_nan (id INT PRIMARY KEY, score DOUBLE, tag STRING)")
        self.cursor.execute("INSERT INTO db.m_nan VALUES (1, CAST('NaN' AS DOUBLE), 'init'), (2, 5.0, 'init'), (3, 0.5, 'init')")
        self.cursor.execute("CREATE TABLE db.m_nans (id INT)")
        self.cursor.execute("INSERT INTO db.m_nans VALUES (1), (2), (3)")

        self.cursor.execute(
            "MERGE INTO db.m_nan t "
            "USING db.m_nans s "
            "ON t.id = s.id "
            "WHEN MATCHED AND (t.score > 1.0 OR t.id = 99) THEN UPDATE SET tag = 'gt1'"
        )
        self.cursor.execute("SELECT id, tag FROM db.m_nan ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, "init"), (2, "gt1"), (3, "init")])

        self.cursor.execute(
            "MERGE INTO db.m_nan t "
            "USING (SELECT 999 AS id) s "
            "ON t.id = s.id "
            "WHEN NOT MATCHED BY SOURCE AND (t.score > 1.0 OR t.id = 99) THEN DELETE"
        )
        self.cursor.execute("SELECT id FROM db.m_nan ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1,), (3,)])

    def test_merge_does_not_strip_db_qualifier_from_other_schema_table_in_subquery(self):
        self.catalog.create_namespace("other_db")
        self.cursor.execute("CREATE TABLE other_db.t (id INT, val STRING)")
        self.cursor.execute("INSERT INTO other_db.t VALUES (1, 'one'), (2, 'two')")
        self.cursor.execute("CREATE TABLE db.t (id INT PRIMARY KEY, val STRING)")
        self.cursor.execute("INSERT INTO db.t VALUES (1, 'orig1'), (2, 'orig2')")

        self.cursor.execute(
            "MERGE INTO db.t "
            "USING (SELECT 1 AS id) AS s "
            "ON db.t.id = s.id "
            "WHEN MATCHED THEN UPDATE SET val = ("
            "SELECT MAX(other_db.t.val) FROM other_db.t WHERE other_db.t.id = db.t.id"
            ")"
        )
        self.cursor.execute("SELECT id, val FROM db.t ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, "one"), (2, "orig2")])

    def test_failed_non_native_replace_where_in_transaction_restores_savepoint(self):
        self.cursor.execute("CREATE TABLE db.rw_atom (id INT PRIMARY KEY, val STRING)")
        self.cursor.execute("INSERT INTO db.rw_atom VALUES (1, 'a'), (2, 'b')")

        self.cursor.begin()
        orig_stage = self.cursor._txn.stage
        call_count = [0]

        def failing_stage(table, op):
            call_count[0] += 1
            if call_count[0] == 2:
                raise RuntimeError("Simulated append failure")
            return orig_stage(table, op)

        try:
            self.cursor._txn.stage = failing_stage
            with self.assertRaises(RuntimeError):
                self.cursor.execute("INSERT INTO db.rw_atom REPLACE WHERE id % 2 = 1 SELECT 1, 'new_a'")
        finally:
            self.cursor._txn.stage = orig_stage

        try:
            self.cursor.execute("SELECT id, val FROM db.rw_atom ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, "a"), (2, "b")])
        finally:
            self.cursor.rollback()

    def test_full_cow_update_correlated_subquery_same_leaf_table_not_corrupted(self):
        self.catalog.create_namespace("db2")
        self.cursor.execute("CREATE TABLE db.u_cow (id INT, val INT, meta STRUCT<k: STRING>)")
        self.cursor.execute("INSERT INTO db.u_cow VALUES (1, 10, STRUCT('a' AS k)), (2, 20, STRUCT('b' AS k))")
        self.cursor.execute("CREATE TABLE db2.u_cow (id INT, val INT)")
        self.cursor.execute("INSERT INTO db2.u_cow VALUES (99, 999)")

        self.cursor.execute(
            """
            UPDATE db.u_cow
            SET val = (SELECT db2.u_cow.val FROM db2.u_cow WHERE db2.u_cow.id = db.u_cow.id)
            WHERE id + 0 = 1
            """
        )
        self.cursor.execute("SELECT id, val FROM db.u_cow ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, None), (2, 20)])

        self.cursor.execute("INSERT INTO db2.u_cow VALUES (1, 100), (2, 200)")
        self.cursor.execute(
            """
            UPDATE db.u_cow
            SET val = (SELECT db2.u_cow.val FROM db2.u_cow WHERE db2.u_cow.id = db.u_cow.id)
            WHERE id + 0 = 1
            """
        )
        self.cursor.execute("SELECT id, val FROM db.u_cow ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 100), (2, 20)])

    def test_merge_nested_struct_float_nan_comparison_not_treated_as_true(self):
        self.cursor.execute("CREATE TABLE db.m_st (id INT, meta STRUCT<score: DOUBLE>, tag STRING)")
        self.cursor.execute(
            "INSERT INTO db.m_st VALUES (1, STRUCT(CAST('NaN' AS DOUBLE) AS score), 'old'), (2, STRUCT(5.0 AS score), 'old')"
        )
        self.cursor.execute(
            """
            MERGE INTO db.m_st AS t
            USING (SELECT 1 AS id, 1 AS cutoff, 'new' AS tag UNION ALL SELECT 2, 1, 'new') AS s
            ON t.id = s.id
            WHEN MATCHED AND t.meta.score > s.cutoff THEN UPDATE SET tag = s.tag
            """
        )
        self.cursor.execute("SELECT id, tag FROM db.m_st ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, "old"), (2, "new")])

    def test_insert_overwrite_static_partition_rejects_mismatched_partition_values(self):
        self.cursor.execute("CREATE TABLE db.p1 (id INT, p STRING) PARTITIONED BY (p)")
        self.cursor.execute("INSERT INTO db.p1 VALUES (1, 'a'), (2, 'b')")

        with self.assertRaises(ValueError):
            self.cursor.execute("INSERT OVERWRITE db.p1 PARTITION (p = 'a') SELECT 10, 'b'")

        with self.assertRaises(ValueError):
            self.cursor.execute(
                "INSERT OVERWRITE db.p1 PARTITION (p = 'a')",
                df=pd.DataFrame({"id": [10], "p": ["b"]}),
            )

    def test_merge_upsert_on_float_nan_does_not_duplicate_on_mixed_file(self):
        self.cursor.execute("CREATE TABLE db.m_flt (f DOUBLE, v INT)")
        self.cursor.execute("INSERT INTO db.m_flt VALUES (1.0, 10), (CAST('NaN' AS DOUBLE), 20)")

        self.cursor.execute(
            """
            MERGE INTO db.m_flt t
            USING (SELECT CAST('NaN' AS DOUBLE) AS f, 99 AS v) s
            ON t.f = s.f
            WHEN MATCHED THEN UPDATE SET v = s.v
            WHEN NOT MATCHED THEN INSERT (f, v) VALUES (s.f, s.v)
            """
        )
        self.cursor.execute("SELECT f, v FROM db.m_flt ORDER BY v")
        rows = self.cursor.fetchall()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0], (1.0, 10))
        self.assertTrue(math.isnan(rows[1][0]))
        self.assertEqual(rows[1][1], 99)

    def test_insert_overwrite_static_timestamptz_partition_with_sql_space_literal(self):
        self.cursor.execute("CREATE TABLE db.tz_part (id INT, ts TIMESTAMPTZ) PARTITIONED BY (ts)")
        self.cursor.execute(
            "INSERT INTO db.tz_part VALUES "
            "(1, TIMESTAMPTZ '2024-01-01 00:00:00+00:00'), "
            "(2, TIMESTAMPTZ '2024-01-02 00:00:00+00:00')"
        )
        self.cursor.execute("INSERT OVERWRITE db.tz_part PARTITION (ts = '2024-01-01 00:00:00+00:00') VALUES (10)")
        self.cursor.execute("SELECT id FROM db.tz_part ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(2,), (10,)])

    def test_full_cow_update_with_inner_collision_rewrites_four_part_struct_ref(self):
        self.cursor.execute("CREATE TABLE db.st_upd (id INT, x INT, a STRUCT<b: STRUCT<c: INT>>)")
        self.cursor.execute("INSERT INTO db.st_upd SELECT 1, 0, STRUCT(STRUCT(42 AS c) AS b)")
        self.cursor.execute("CREATE TABLE db.other_u (id INT)")
        self.cursor.execute("INSERT INTO db.other_u VALUES (1)")

        self.cursor.execute(
            """
            UPDATE db.st_upd t
            SET x = t.a.b.c + (SELECT COUNT(*) FROM db.other_u t WHERE t.id = 1)
            WHERE t.id + 0 = 1
            """
        )
        self.cursor.execute("SELECT id, x FROM db.st_upd")
        self.assertEqual(self.cursor.fetchall(), [(1, 43)])

    def test_merge_with_unaliased_using_subquery(self):
        self.cursor.execute("CREATE TABLE db.m_unaliased (id INT PRIMARY KEY, v INT)")
        self.cursor.execute("INSERT INTO db.m_unaliased VALUES (1, 10)")

        self.cursor.execute(
            """
            MERGE INTO db.m_unaliased t
            USING (SELECT 1 AS sid, 99 AS sval)
            ON t.id = sid
            WHEN MATCHED THEN UPDATE SET v = sval
            """
        )
        self.cursor.execute("SELECT id, v FROM db.m_unaliased")
        self.assertEqual(self.cursor.fetchall(), [(1, 99)])

    def test_update_and_delete_three_part_qualified_where_pushdown_natively(self):
        self.cursor.execute("CREATE TABLE db.q3_dml (id INT, v INT)")
        self.cursor.execute("INSERT INTO db.q3_dml VALUES (1, 10), (2, 20), (3, 30)")
        with patch.object(
            self.cursor._dml, "_execute_scoped_cow", side_effect=AssertionError("should push down natively")
        ), patch.object(
            self.cursor._dml, "_execute_delete_by_condition", side_effect=AssertionError("should push down natively")
        ):
            self.cursor.execute("UPDATE db.q3_dml SET v = 99 WHERE db.q3_dml.id = 2")
            self.cursor.execute("DELETE FROM db.q3_dml WHERE db.q3_dml.id = 3")
        self.cursor.execute("SELECT id, v FROM db.q3_dml ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 10), (2, 99)])

    def test_merge_on_three_part_struct_matching_source_alias_does_not_crash_or_drop_rows(self):
        self.cursor.execute("CREATE TABLE db.m_st1 (id INT PRIMARY KEY, v INT, s STRUCT<x: INT>)")
        self.cursor.execute("CREATE TABLE db.m_src1 (id INT, v INT)")
        self.cursor.execute("INSERT INTO db.m_st1 SELECT 1, 10, STRUCT(10 AS x) UNION ALL SELECT 2, 20, STRUCT(99 AS x)")
        self.cursor.execute("INSERT INTO db.m_src1 VALUES (1, 100), (2, 200)")
        self.cursor.execute(
            """
            MERGE INTO db.m_st1 AS t
            USING db.m_src1 AS s
            ON t.id = s.id AND t.s.x = t.v
            WHEN MATCHED THEN UPDATE SET v = s.v
            """
        )
        self.cursor.execute("SELECT id, v FROM db.m_st1 ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 100), (2, 20)])

        self.cursor.execute("CREATE TABLE db.m_st2 (id INT PRIMARY KEY, v INT, s STRUCT<x: INT>)")
        self.cursor.execute("CREATE TABLE db.m_src2 (id INT, v INT, x INT)")
        self.cursor.execute("INSERT INTO db.m_st2 SELECT 1, 10, STRUCT(10 AS x)")
        self.cursor.execute("INSERT INTO db.m_src2 VALUES (1, 999, 777)")
        self.cursor.execute(
            """
            MERGE INTO db.m_st2 AS t
            USING db.m_src2 AS s
            ON t.id = s.id AND t.s.x = t.v
            WHEN MATCHED THEN UPDATE SET v = s.v
            """
        )
        self.cursor.execute("SELECT id, v FROM db.m_st2 ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 999)])

    def test_insert_overwrite_static_uuid_partition_predicate_succeeds(self):
        u1 = "550e8400-e29b-41d4-a716-446655440000"
        u2 = "550e8400-e29b-41d4-a716-446655440001"
        self.cursor.execute("CREATE TABLE db.sp_uuid_ow (id INT, u UUID)")
        self.cursor.execute(f"INSERT INTO db.sp_uuid_ow VALUES (1, '{u1}'), (2, '{u2}')")
        self.cursor.execute(f"INSERT OVERWRITE db.sp_uuid_ow PARTITION (u = '{u1}') VALUES (10)")
        self.cursor.execute("SELECT id FROM db.sp_uuid_ow ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(2,), (10,)])

    def test_insert_values_default_and_multi_batch_keyed_update_compaction(self):
        self.cursor.execute("CREATE TABLE db.ins_def (id INT, v INT, note STRING)")
        self.cursor.execute("ALTER TABLE db.ins_def ADD COLUMN dcol INT DEFAULT 42")
        self.cursor.execute("INSERT INTO db.ins_def VALUES (1, DEFAULT, 'hi', DEFAULT)")
        self.cursor.execute("SELECT id, v, note, dcol FROM db.ins_def")
        self.assertEqual(self.cursor.fetchall(), [(1, None, "hi", 42)])

        self.cursor.execute("CREATE TABLE db.ku_batch (id INT, val STRING, PRIMARY KEY (id) NOT ENFORCED)")
        vals = ", ".join(f"({i}, 'v{i}')" for i in range(1, 75))
        self.cursor.execute(f"INSERT INTO db.ku_batch VALUES {vals}")
        orig_bs = self.cursor._dml.batch_size
        self.cursor._dml.batch_size = 2
        try:
            # Uses keyed update path (NOT wraps float doesn't apply; subquery in WHERE forces Path 3)
            self.cursor.execute("UPDATE db.ku_batch SET val = 'upd' WHERE id > (SELECT 0)")
        finally:
            self.cursor._dml.batch_size = orig_bs
        self.cursor.execute("SELECT COUNT(*), MIN(val), MAX(val) FROM db.ku_batch")
        self.assertEqual(self.cursor.fetchall(), [(74, "upd", "upd")])

    def test_insert_overwrite_static_nan_partition_predicate_succeeds(self):
        self.cursor.execute("CREATE TABLE db.part_nan_ow (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.part_nan_ow VALUES (1, 1.5), (2, CAST('NaN' AS DOUBLE)), (3, NULL)")
        self.cursor.execute("INSERT OVERWRITE db.part_nan_ow PARTITION (f = CAST('NaN' AS DOUBLE)) VALUES (99)")
        self.cursor.execute("SELECT id, f FROM db.part_nan_ow ORDER BY id")
        rows = self.cursor.fetchall()
        self.assertEqual([r[0] for r in rows], [1, 3, 99])
        self.assertEqual(rows[0][1], 1.5)
        self.assertIsNone(rows[1][1])
        self.assertTrue(math.isnan(rows[2][1]))

    def test_merge_keyless_on_parenthesized_join_keys(self):
        self.cursor.execute("CREATE TABLE db.m_paren_keys (id INT, v INT)")
        self.cursor.execute("INSERT INTO db.m_paren_keys VALUES (1, 10), (2, 20)")
        self.cursor.execute(
            """
            MERGE INTO db.m_paren_keys AS t
            USING (SELECT 1 AS id, 99 AS v) AS s
            ON (t.id) = (s.id)
            WHEN MATCHED THEN UPDATE SET v = s.v
            """
        )
        self.cursor.execute("SELECT id, v FROM db.m_paren_keys ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 99), (2, 20)])

    def test_merge_not_matched_branches_do_not_apply_isnan_to_varchar_col_matching_other_side_float(self):
        with self.subTest("when_not_matched_by_source"):
            self.cursor.execute("CREATE TABLE db.m_nms_tgt (id INT PRIMARY KEY, x STRING)")
            self.cursor.execute("INSERT INTO db.m_nms_tgt VALUES (1, 'hello'), (2, 'world')")
            self.cursor.execute("CREATE TABLE db.m_nms_src (id INT, x DOUBLE)")
            self.cursor.execute("INSERT INTO db.m_nms_src VALUES (1, 1.5)")
            self.cursor.execute(
                """
                MERGE INTO db.m_nms_tgt AS t
                USING db.m_nms_src AS s
                ON t.id = s.id
                WHEN NOT MATCHED BY SOURCE AND x > 'a' THEN DELETE
                """
            )
            self.cursor.execute("SELECT id, x FROM db.m_nms_tgt ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, "hello")])

        with self.subTest("when_not_matched_by_target"):
            self.cursor.execute("CREATE TABLE db.m_nmt_tgt (id INT PRIMARY KEY, x DOUBLE)")
            self.cursor.execute("INSERT INTO db.m_nmt_tgt VALUES (1, 1.5)")
            self.cursor.execute("CREATE TABLE db.m_nmt_src (id INT, x STRING)")
            self.cursor.execute("INSERT INTO db.m_nmt_src VALUES (2, 'hello')")
            self.cursor.execute(
                """
                MERGE INTO db.m_nmt_tgt AS t
                USING db.m_nmt_src AS s
                ON t.id = s.id
                WHEN NOT MATCHED AND x > 'a' THEN INSERT (id, x) VALUES (s.id, 9.9)
                """
            )
            self.cursor.execute("SELECT id, x FROM db.m_nmt_tgt ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, 1.5), (2, 9.9)])

    def test_insert_overwrite_static_float_partition_preserves_nan_in_mixed_file(self):
        self.cursor.execute("CREATE TABLE db.f_part (id INT, f DOUBLE)")
        self.cursor.execute("INSERT INTO db.f_part VALUES (1, 1.0), (2, CAST('nan' AS DOUBLE))")
        self.cursor.execute("INSERT OVERWRITE db.f_part PARTITION (f = 1.0) VALUES (10)")
        self.cursor.execute("SELECT id, f FROM db.f_part ORDER BY id")
        rows = self.cursor.fetchall()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0][0], 2)
        self.assertTrue(math.isnan(rows[0][1]))
        self.assertEqual(rows[1], (10, 1.0))

    def test_insert_preserves_outer_with_ctes_when_source_query_has_with(self):
        self.cursor.execute("CREATE TABLE db.ins_double_with (id INT)")
        self.cursor.execute(
            "WITH c1 AS (SELECT 1 AS id) "
            "INSERT INTO db.ins_double_with "
            "WITH c2 AS (SELECT id + 1 AS id FROM c1) "
            "SELECT id FROM c2"
        )
        self.cursor.execute("SELECT id FROM db.ins_double_with")
        self.assertEqual(self.cursor.fetchall(), [(2,)])

    def test_default_expr_for_col_non_finite_float_defaults(self):
        schema = Schema(
            NestedField(1, "f_nan", DoubleType(), write_default=float("nan")),
            NestedField(2, "f_inf", DoubleType(), write_default=float("inf")),
            NestedField(3, "f_ninf", DoubleType(), write_default=float("-inf")),
        )
        con = duckdb.connect()
        try:
            with self.subTest("nan"):
                sql = _default_expr_for_col(None, "f_nan", iceberg_schema=schema).sql(IcebergDuckDB)
                val = con.execute(f"SELECT {sql}").fetchone()[0]
                self.assertIsNotNone(val)
                self.assertTrue(math.isnan(val))

            with self.subTest("pos_inf"):
                sql = _default_expr_for_col(None, "f_inf", iceberg_schema=schema).sql(IcebergDuckDB)
                val = con.execute(f"SELECT {sql}").fetchone()[0]
                self.assertEqual(val, float("inf"))

            with self.subTest("neg_inf"):
                sql = _default_expr_for_col(None, "f_ninf", iceberg_schema=schema).sql(IcebergDuckDB)
                val = con.execute(f"SELECT {sql}").fetchone()[0]
                self.assertEqual(val, float("-inf"))
        finally:
            con.close()

    def test_insert_overwrite_static_binary_hex_partition(self):
        self.cursor.execute("CREATE TABLE db.bin_part (id INT, b BINARY)")
        self.cursor.execute("INSERT INTO db.bin_part VALUES (1, UNHEX('deadbeef')), (2, UNHEX('cafebabe'))")
        self.cursor.execute("INSERT OVERWRITE db.bin_part PARTITION (b = X'deadbeef') VALUES (10)")
        self.cursor.execute("SELECT id, UPPER(hex(b)) FROM db.bin_part ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(2, "CAFEBABE"), (10, "DEADBEEF")])

    def test_insert_replace_where_false_auto_commit_bypasses_delete(self):
        self.cursor.execute("CREATE TABLE db.rw_false (id INT, val STRING)")
        self.cursor.execute("INSERT INTO db.rw_false VALUES (1, 'a'), (2, 'b')")

        tbl = self.catalog.load_table("db.rw_false")
        tbl_cls = type(tbl)
        with (
            patch.object(tbl_cls, "delete", side_effect=AssertionError("delete should not be called")) as _,
            patch.object(tbl_cls, "overwrite", side_effect=AssertionError("overwrite should not be called")) as _,
        ):
            self.cursor.execute("INSERT INTO db.rw_false REPLACE WHERE FALSE SELECT 99, 'nope' WHERE 1 = 0")
            self.cursor.execute("INSERT INTO db.rw_false REPLACE WHERE FALSE SELECT 3, 'c'")

        self.cursor.execute("SELECT id, val FROM db.rw_false ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, "a"), (2, "b"), (3, "c")])

    def test_merge_multi_branch_fusion_and_spilled_source(self):
        self.cursor.execute("CREATE TABLE db.m_fus_tgt (id INT, v INT, tag STRING)")
        self.cursor.execute(
            "INSERT INTO db.m_fus_tgt VALUES (1, 10, 't1'), (2, 20, 't2'), (3, 30, 't3'), (4, 40, 't4'), (5, 50, 't5')"
        )
        self.cursor.execute("CREATE TABLE db.m_fus_src (id INT, v INT, tag STRING)")
        self.cursor.execute(
            "INSERT INTO db.m_fus_src VALUES "
            "(1, 100, 's1'), (2, -1, 'del'), (3, 0, 'skip'), "
            "(10, 1000, 'ins_hi'), (11, 5, 'ins_skip'), (12, 200, 'ins_lo')"
        )

        # Small flush_threshold_bytes exercises spilled MERGE source registration
        cur = self.make_cursor(flush_threshold_bytes=64)
        try:
            cur.execute("""
                MERGE INTO db.m_fus_tgt AS t
                USING (SELECT id, v, tag FROM db.m_fus_src) AS s
                ON t.id = s.id
                WHEN MATCHED AND s.tag = 'skip' THEN DO NOTHING
                WHEN MATCHED AND s.tag = 'del' THEN DELETE
                WHEN MATCHED AND s.v >= 100 THEN UPDATE SET v = t.v + s.v, tag = 'updated'
                WHEN NOT MATCHED AND s.tag = 'ins_skip' THEN DO NOTHING
                WHEN NOT MATCHED AND s.v >= 500 THEN INSERT (id, v, tag) VALUES (s.id, s.v, 'hi')
                WHEN NOT MATCHED THEN INSERT (id, v, tag) VALUES (s.id, s.v, 'lo')
                WHEN NOT MATCHED BY SOURCE AND t.id = 4 THEN DELETE
                WHEN NOT MATCHED BY SOURCE AND t.id = 5 THEN UPDATE SET v = t.v + 5, tag = 'stale'
            """)
            cur.execute("SELECT id, v, tag FROM db.m_fus_tgt ORDER BY id")
            self.assertEqual(
                cur.fetchall(),
                [
                    (1, 110, "updated"),
                    (3, 30, "t3"),
                    (5, 55, "stale"),
                    (10, 1000, "hi"),
                    (12, 200, "lo"),
                ],
            )

            # Duplicate matching source keys across two matched branches still violate cardinality
            cur.execute("CREATE TABLE db.m_fus_dup (id INT, op STRING)")
            cur.execute("INSERT INTO db.m_fus_dup VALUES (1, 'del'), (1, 'upd')")
            with self.assertRaises(ValueError):
                cur.execute("""
                    MERGE INTO db.m_fus_tgt AS t
                    USING db.m_fus_dup AS s
                    ON t.id = s.id
                    WHEN MATCHED AND s.op = 'del' THEN DELETE
                    WHEN MATCHED THEN UPDATE SET tag = s.op
                """)
        finally:
            cur.close()

    def test_merge_timestamptz_source_into_date_and_timestamp_ntz_target_under_non_utc_tz(self):
        with self.subTest("date_target_timestamptz_source"):
            self.cursor._query.conn.execute("SET TimeZone = 'Asia/Ho_Chi_Minh'")
            self.cursor.execute("CREATE TABLE db.m_tz_dt (d DATE, v INT)")
            self.cursor.execute("INSERT INTO db.m_tz_dt VALUES (DATE '2024-01-01', 1)")
            self.cursor.execute(
                """
                MERGE INTO db.m_tz_dt t
                USING (SELECT TIMESTAMPTZ '2024-01-01 00:00:00+07:00' AS d, 10 AS v) s
                ON t.d = s.d
                WHEN MATCHED THEN UPDATE SET v = s.v
                WHEN NOT MATCHED THEN INSERT VALUES (CAST(s.d AS DATE), s.v)
                """
            )
            self.cursor.execute("SELECT d, v FROM db.m_tz_dt ORDER BY d, v")
            self.assertEqual(self.cursor.fetchall(), [(datetime.date(2024, 1, 1), 10)])

        with self.subTest("timestamp_ntz_target_timestamptz_source"):
            self.cursor._query.conn.execute("SET TimeZone = 'America/New_York'")
            self.cursor.execute("CREATE TABLE db.m_tz_ts (ts TIMESTAMP_NTZ, v INT)")
            self.cursor.execute("INSERT INTO db.m_tz_ts VALUES (TIMESTAMP_NTZ '2024-01-01 12:00:00', 1)")
            self.cursor.execute(
                """
                MERGE INTO db.m_tz_ts t
                USING (SELECT TIMESTAMPTZ '2024-01-01 12:00:00-05:00' AS ts, 10 AS v) s
                ON t.ts = s.ts
                WHEN MATCHED THEN UPDATE SET v = s.v
                WHEN NOT MATCHED THEN INSERT VALUES (CAST(s.ts AS TIMESTAMP_NTZ), s.v)
                """
            )
            self.cursor.execute("SELECT ts, v FROM db.m_tz_ts ORDER BY ts, v")
            self.assertEqual(self.cursor.fetchall(), [(datetime.datetime(2024, 1, 1, 12, 0), 10)])

    def test_dml_on_quoted_column_name_containing_literal_dot(self):
        self.cursor.execute("CREATE TABLE db.dot_tbl (id INT, `a.b` INT)")
        self.cursor.execute("INSERT INTO db.dot_tbl VALUES (1, 10), (2, 20), (3, 30)")

        with self.subTest("native_delete_on_dotted_column"):
            self.cursor.execute("DELETE FROM db.dot_tbl WHERE `a.b` = 10")
            self.cursor.execute("SELECT id, `a.b` FROM db.dot_tbl ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(2, 20), (3, 30)])

        with self.subTest("native_update_on_dotted_column"):
            self.cursor.execute("UPDATE db.dot_tbl SET `a.b` = 99 WHERE `a.b` = 20")
            self.cursor.execute("SELECT id, `a.b` FROM db.dot_tbl ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(2, 99), (3, 30)])

        with self.subTest("non_native_keyless_delete_with_dotted_column"):
            self.cursor.execute("DELETE FROM db.dot_tbl WHERE id + 0 = 3")
            self.cursor.execute("SELECT id, `a.b` FROM db.dot_tbl ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(2, 99)])

        with self.subTest("merge_on_dotted_column_key"):
            self.cursor.execute("CREATE TABLE db.dot_m (`a.b` INT, v INT)")
            self.cursor.execute("INSERT INTO db.dot_m VALUES (1, 10), (2, 20)")
            self.cursor.execute(
                """
                MERGE INTO db.dot_m t
                USING (SELECT 1 AS `a.b`, 99 AS v) s
                ON t.`a.b` = s.`a.b`
                WHEN MATCHED THEN UPDATE SET v = s.v
                """
            )
            self.cursor.execute("SELECT `a.b`, v FROM db.dot_m ORDER BY `a.b`")
            self.assertEqual(self.cursor.fetchall(), [(1, 99), (2, 20)])

    def test_merge_fused_group_evaluates_when_subqueries_once_via_lateral(self):
        self.cursor.execute("CREATE TABLE db.mf_tgt (id INT, v DOUBLE, note STRING)")
        self.cursor.execute(
            "INSERT INTO db.mf_tgt VALUES (1, 10.0, 'a'), (2, CAST('NaN' AS DOUBLE), 'b'), (3, 30.0, 'c')"
        )
        self.cursor.execute("CREATE TABLE db.mf_src (id INT, v DOUBLE, note STRING)")
        self.cursor.execute(
            "INSERT INTO db.mf_src VALUES (1, 100.0, 's1'), (2, 200.0, 's2'), (3, 300.0, 's3'), (4, 400.0, 's4'), (5, 500.0, 's5')"
        )
        self.cursor.execute("CREATE TABLE db.mf_lkp_m (k INT)")
        self.cursor.execute("INSERT INTO db.mf_lkp_m VALUES (1)")
        self.cursor.execute("CREATE TABLE db.mf_lkp_i (k INT)")
        self.cursor.execute("INSERT INTO db.mf_lkp_i VALUES (4)")

        reg_calls = []
        orig_reg = self.cursor._query.register_single_table

        def spy_reg(origin_table, *args, **kwargs):
            reg_calls.append(origin_table)
            return orig_reg(origin_table, *args, **kwargs)

        with patch.object(self.cursor._query, "register_single_table", side_effect=spy_reg):
            self.cursor.execute(
                """
                MERGE INTO db.mf_tgt t
                USING db.mf_src s
                ON t.id = s.id
                WHEN MATCHED AND t.id IN (SELECT k FROM db.mf_lkp_m) THEN UPDATE SET v = s.v, note = 'upd1'
                WHEN MATCHED AND t.v > 25.0 THEN DELETE
                WHEN NOT MATCHED AND s.id IN (SELECT k FROM db.mf_lkp_i) THEN INSERT (id, v, note) VALUES (s.id, s.v, 'ins4')
                WHEN NOT MATCHED THEN INSERT (id, v, note) VALUES (s.id, s.v + 1.0, s.note)
                """
            )

        self.assertEqual(reg_calls.count("db.mf_lkp_m"), 1)
        self.assertEqual(reg_calls.count("db.mf_lkp_i"), 1)
        self.cursor.execute("SELECT id, v, note FROM db.mf_tgt ORDER BY id")
        rows = self.cursor.fetchall()
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0], (1, 100.0, "upd1"))
        self.assertEqual(rows[1][0], 2)
        self.assertTrue(math.isnan(rows[1][1]))
        self.assertEqual(rows[2], (4, 400.0, "ins4"))
        self.assertEqual(rows[3], (5, 501.0, "s5"))

    def test_truncate_table_partition_validation_and_non_native_partitions(self):
        self.cursor.execute("CREATE TABLE db.tr_unpart (id INT)")
        with self.assertRaises(ValueError):
            self.cursor.execute("TRUNCATE TABLE db.tr_unpart PARTITION (id = 1)")

        self.cursor.execute("CREATE TABLE db.tr_p (id INT, p INT) PARTITIONED BY (p)")
        self.cursor.execute("CREATE TABLE db.tr_p2 (id INT, p INT) PARTITIONED BY (p)")
        with self.assertRaises(ValueError):
            self.cursor.execute("TRUNCATE TABLE db.tr_p, db.tr_p2 PARTITION (p = 1)")
        with self.assertRaises(ValueError):
            self.cursor.execute("TRUNCATE TABLE db.tr_p PARTITION (id = 1)")
        with self.assertRaises(ValueError):
            self.cursor.execute("TRUNCATE TABLE db.tr_p PARTITION (p > 1)")

        self.cursor.execute("CREATE TABLE db.tr_null (id INT, p INT) PARTITIONED BY (p)")
        self.cursor.execute("INSERT INTO db.tr_null VALUES (1, NULL), (2, 1), (3, 2)")
        self.cursor.execute("TRUNCATE TABLE db.tr_null PARTITION (p = NULL)")
        self.cursor.execute("SELECT id, p FROM db.tr_null ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(2, 1), (3, 2)])

        self.cursor.execute("CREATE TABLE db.tr_dot (id INT, `p.k` INT) PARTITIONED BY (`p.k`)")
        self.cursor.execute("INSERT INTO db.tr_dot VALUES (1, 1), (2, 2)")
        self.cursor.execute("TRUNCATE TABLE db.tr_dot PARTITION (`p.k` = 1)")
        self.cursor.execute("SELECT id, `p.k` FROM db.tr_dot ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(2, 2)])

    def test_truncate_partition_uses_native_path_without_execute_delete_fallback(self):
        self.cursor.execute("CREATE TABLE db.part_t (id INT, p INT) PARTITIONED BY (p)")
        self.cursor.execute("INSERT INTO db.part_t VALUES (1, 10), (2, 20)")

        with patch.object(
            self.cursor._dml,
            "execute_delete",
            side_effect=AssertionError("TRUNCATE PARTITION fell back to execute_delete"),
        ):
            self.cursor.execute("TRUNCATE TABLE db.part_t PARTITION (p = 10)")

        self.cursor.execute("SELECT id, p FROM db.part_t ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(2, 20)])

    def test_merge_unqualified_unambiguous_join_keys_on_keyless_table(self):
        self.cursor.execute("CREATE TABLE db.mt (id INT, val STRING)")
        self.cursor.execute("CREATE TABLE db.ms (src_id INT, src_val STRING)")
        self.cursor.execute("INSERT INTO db.mt VALUES (1, 'old')")
        self.cursor.execute("INSERT INTO db.ms VALUES (1, 'new'), (2, 'ins')")

        self.cursor.execute(
            """
            MERGE INTO db.mt t
            USING db.ms s
            ON id = src_id
            WHEN MATCHED THEN UPDATE SET val = src_val
            WHEN NOT MATCHED THEN INSERT (id, val) VALUES (src_id, src_val)
            """
        )

        self.cursor.execute("SELECT id, val FROM db.mt ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, "new"), (2, "ins")])

    def test_merge_null_safe_equality_join_key_on_keyless_table(self):
        self.cursor.execute("CREATE TABLE db.mt_ns (id INT, val STRING)")
        self.cursor.execute("CREATE TABLE db.ms_ns (id INT, val STRING)")
        self.cursor.execute("INSERT INTO db.mt_ns VALUES (1, 'old'), (NULL, 'null_old')")
        self.cursor.execute("INSERT INTO db.ms_ns VALUES (1, 'new'), (NULL, 'null_new')")

        self.cursor.execute(
            """
            MERGE INTO db.mt_ns t
            USING db.ms_ns s
            ON t.id <=> s.id
            WHEN MATCHED THEN UPDATE SET val = s.val
            """
        )

        self.cursor.execute("SELECT id, val FROM db.mt_ns ORDER BY id NULLS LAST")
        self.assertEqual(self.cursor.fetchall(), [(1, "new"), (None, "null_new")])

    def test_delete_and_update_try_cast_unicode_digits_do_not_corrupt_rows(self):
        with self.subTest("delete_try_cast_unicode_int"):
            self.cursor.execute("CREATE TABLE db.uni_int (id INT)")
            self.cursor.execute("INSERT INTO db.uni_int VALUES (123)")
            self.cursor.execute("DELETE FROM db.uni_int WHERE id = TRY_CAST('١٢٣' AS INT)")
            self.cursor.execute("SELECT id FROM db.uni_int")
            self.assertEqual(self.cursor.fetchall(), [(123,)])

        with self.subTest("delete_try_cast_unicode_double"):
            self.cursor.execute("CREATE TABLE db.uni_dbl (f DOUBLE)")
            self.cursor.execute("INSERT INTO db.uni_dbl VALUES (123.5)")
            self.cursor.execute("DELETE FROM db.uni_dbl WHERE f = TRY_CAST('١٢٣.5' AS DOUBLE)")
            self.cursor.execute("SELECT f FROM db.uni_dbl")
            self.assertEqual(self.cursor.fetchall(), [(123.5,)])

        with self.subTest("delete_try_cast_unicode_decimal"):
            self.cursor.execute("CREATE TABLE db.uni_dec (d DECIMAL(10, 2))")
            self.cursor.execute("INSERT INTO db.uni_dec VALUES (123.50)")
            self.cursor.execute("DELETE FROM db.uni_dec WHERE d = TRY_CAST('١٢٣.50' AS DECIMAL(10, 2))")
            self.cursor.execute("SELECT d FROM db.uni_dec")
            self.assertEqual(self.cursor.fetchall(), [(Decimal("123.50"),)])

        with self.subTest("update_try_cast_unicode_digits_silent_data_loss"):
            self.cursor.execute("CREATE TABLE db.upd_uni (id INT, v INT)")
            self.cursor.execute("INSERT INTO db.upd_uni VALUES (1, 10), (123, 20)")
            self.cursor.execute("UPDATE db.upd_uni SET v = 99 WHERE id = TRY_CAST('١٢٣' AS INT) OR id = 1")
            self.cursor.execute("SELECT id, v FROM db.upd_uni ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, 99), (123, 20)])

    def test_pushdown_rejects_decimal_cast_precision_above_38(self):
        self.cursor.execute("CREATE TABLE db.dec_t (d DECIMAL(10, 2))")
        self.cursor.execute("INSERT INTO db.dec_t VALUES (1.23)")

        with self.assertRaises(Exception):
            self.cursor.execute("DELETE FROM db.dec_t WHERE d = CAST(1.23 AS DECIMAL(39, 2))")

        self.cursor.execute("SELECT d FROM db.dec_t")
        self.assertEqual(self.cursor.fetchall(), [(Decimal("1.23"),)])

    def test_truncate_partition_propagates_stage_errors_instead_of_falling_back(self):
        self.cursor.execute("CREATE TABLE db.tr_err_p (id INT, p INT) PARTITIONED BY (p)")
        self.cursor.execute("INSERT INTO db.tr_err_p VALUES (1, 10), (2, 20)")

        with (
            patch.object(self.cursor._txn, "stage", side_effect=RuntimeError("boom")),
            patch.object(
                self.cursor._dml,
                "execute_delete",
                side_effect=AssertionError("Must not fall back to execute_delete on stage error"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                self.cursor.execute("TRUNCATE TABLE db.tr_err_p PARTITION (p = 10)")

    def test_full_cow_conditional_update_zero_matches_skips_staging_and_wap_spill(self):
        self.cursor.execute("CREATE TABLE db.cow_z (id INT, meta STRUCT<k: STRING>, v INT)")
        self.cursor.execute("INSERT INTO db.cow_z VALUES (1, NAMED_STRUCT('k', 'a'), 10)")

        low_cur = self.make_cursor(flush_threshold_bytes=1)
        try:
            low_cur.begin()
            txn_id = low_cur.txn_id
            with (
                patch.object(low_cur._txn, "stage", wraps=low_cur._txn.stage) as spy_stage,
                patch.object(
                    low_cur._query,
                    "register_single_table",
                    wraps=low_cur._query.register_single_table,
                ) as spy_reg,
            ):
                low_cur.execute("UPDATE db.cow_z SET v = 99 WHERE id = 999")
                self.assertEqual(low_cur.rowcount, 0)
                self.assertEqual(spy_stage.call_count, 0)
                self.assertEqual(spy_reg.call_count, 1)
            self.assertIsNone(self.catalog.load_table("db.cow_z").metadata.snapshot_by_name(txn_id))
            low_cur.rollback()
        finally:
            low_cur.close()

    def test_autocommit_update_after_add_column(self):
        self.cursor.execute("CREATE TABLE db.t (id INT, s STRING)")
        self.cursor.execute("INSERT INTO db.t VALUES (1, 'a')")
        self.cursor.execute("ALTER TABLE db.t ADD COLUMN extra INT")

        self.cursor.execute("UPDATE db.t SET s = 'updated' WHERE id = 1")
        self.cursor.execute("SELECT * FROM db.t")
        self.assertEqual(self.cursor.fetchall(), [(1, "updated", None)])

    def test_autocommit_merge_after_add_column(self):
        self.cursor.execute("CREATE TABLE db.t (id INT, s STRING)")
        self.cursor.execute("INSERT INTO db.t VALUES (1, 'a')")
        self.cursor.execute("ALTER TABLE db.t ADD COLUMN extra INT")

        self.cursor.execute(
            "MERGE INTO db.t t USING (SELECT 1 AS id, 'updated' AS s) s "
            "ON t.id = s.id WHEN MATCHED THEN UPDATE SET s = s.s"
        )
        self.cursor.execute("SELECT * FROM db.t")
        self.assertEqual(self.cursor.fetchall(), [(1, "updated", None)])

    def test_autocommit_non_native_delete_after_add_column(self):
        self.cursor.execute("CREATE TABLE db.t (id INT, s STRING)")
        self.cursor.execute("INSERT INTO db.t VALUES (1, 'a'), (2, 'b')")
        self.cursor.execute("ALTER TABLE db.t ADD COLUMN extra INT")

        self.cursor.execute("DELETE FROM db.t WHERE COALESCE(extra, id) = 1")
        self.cursor.execute("SELECT * FROM db.t")
        self.assertEqual(self.cursor.fetchall(), [(2, "b", None)])

    def test_autocommit_update_reading_renamed_column(self):
        self.cursor.execute("CREATE TABLE db.t (id INT, s STRING)")
        self.cursor.execute("INSERT INTO db.t VALUES (1, 'a')")
        self.cursor.execute("ALTER TABLE db.t RENAME COLUMN s TO label")

        self.cursor.execute("UPDATE db.t SET label = upper(label) WHERE id = 1")
        self.cursor.execute("SELECT * FROM db.t")
        self.assertEqual(self.cursor.fetchall(), [(1, "A")])

    def test_merge_three_part_catalog_prefix_colliding_leaf_with_two_part_refs(self):
        self.catalog.create_namespace("db2")
        self.cursor.execute("CREATE TABLE db.items (id INT, val STRING)")
        self.cursor.execute("CREATE TABLE db2.items (id INT, val STRING)")
        self.cursor.execute("INSERT INTO db.items VALUES (1, 'old')")
        self.cursor.execute("INSERT INTO db2.items VALUES (1, 'new')")

        self.cursor.execute(
            "MERGE INTO default.db.items USING default.db2.items "
            "ON db.items.id = db2.items.id "
            "WHEN MATCHED THEN UPDATE SET db.items.val = db2.items.val"
        )
        self.cursor.execute("SELECT * FROM db.items")
        self.assertEqual(self.cursor.fetchall(), [(1, "new")])

    def test_float32_inf_static_partition_overwrite_and_truncate(self):
        self.cursor.execute("CREATE TABLE db.f_inf (id INT, p FLOAT) PARTITIONED BY (p)")
        self.cursor.execute(
            "INSERT INTO db.f_inf VALUES "
            "(1, CAST(1.0 AS FLOAT)), "
            "(2, CAST('inf' AS FLOAT)), "
            "(3, CAST('-inf' AS FLOAT))"
        )

        self.cursor.execute("INSERT OVERWRITE db.f_inf PARTITION (p = CAST('inf' AS FLOAT)) VALUES (20)")
        self.cursor.execute("SELECT id, p FROM db.f_inf ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 1.0), (3, float("-inf")), (20, float("inf"))])

        self.cursor.execute("TRUNCATE TABLE db.f_inf PARTITION (p = CAST('-inf' AS FLOAT))")
        self.cursor.execute("SELECT id, p FROM db.f_inf ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 1.0), (20, float("inf"))])

    def test_merge_three_part_colliding_catalog_and_db_remains_ambiguous(self):
        merge_ast = parse_one(
            "MERGE INTO cat1.db.items USING cat2.db.items "
            "ON db.items.id = db.items.id "
            "WHEN MATCHED THEN UPDATE SET val = 'x'",
            read=Iceberg,
        )
        _, _, on_cond, _ = self.cursor._dml._normalize_merge_aliases_and_keys(merge_ast)
        # Ambiguous 2-part db.items.id must NOT be rewritten to __merge_tgt or __merge_src
        tables = {col.table for col in on_cond.find_all(__import__("sqlglot").exp.Column)}
        self.assertEqual(tables, {"items"})

    def test_spilled_dynamic_overwrite_keyed_update_and_merge(self):
        low_cur = self.make_cursor(flush_threshold_bytes=128, partition_overwrite_mode="dynamic")
        low_cur._query.batch_size = 5
        try:
            with self.subTest("spilled_dynamic_overwrite"):
                low_cur.execute("CREATE TABLE db.sp_dyn (id INT, p STRING, pad STRING) PARTITIONED BY (p)")
                low_cur.execute(
                    "INSERT INTO db.sp_dyn SELECT CAST(i AS INT), CASE WHEN i % 2 = 0 THEN 'e' ELSE 'o' END, "
                    "REPEAT('x', 30) FROM range(20) AS r(i)"
                )
                low_cur.execute(
                    "INSERT OVERWRITE db.sp_dyn SELECT CAST(100 + i AS INT), 'e', REPEAT('y', 30) FROM range(20) AS r(i)"
                )
                low_cur.execute("SELECT p, COUNT(*) FROM db.sp_dyn GROUP BY p ORDER BY p")
                self.assertEqual(low_cur.fetchall(), [("e", 20), ("o", 10)])

            with self.subTest("spilled_keyed_update"):
                low_cur.execute("CREATE TABLE db.sp_upd (id INT, pad STRING, v INT, PRIMARY KEY (id))")
                low_cur.execute(
                    "INSERT INTO db.sp_upd SELECT CAST(i AS INT), REPEAT('x', 30), CAST(i AS INT) FROM range(20) AS r(i)"
                )
                low_cur.execute("UPDATE db.sp_upd SET v = v + 100 WHERE id >= 0 AND v IS NOT NULL")
                low_cur.execute("SELECT COUNT(*), MIN(v), MAX(v) FROM db.sp_upd")
                self.assertEqual(low_cur.fetchall(), [(20, 100, 119)])

            with self.subTest("spilled_merge"):
                low_cur.execute("CREATE TABLE db.sp_mrg (id INT, pad STRING, v INT, PRIMARY KEY (id))")
                low_cur.execute(
                    "INSERT INTO db.sp_mrg SELECT CAST(i AS INT), REPEAT('a', 30), CAST(i AS INT) FROM range(20) AS r(i)"
                )
                low_cur.execute(
                    "MERGE INTO db.sp_mrg t "
                    "USING (SELECT CAST(i AS INT) AS id, REPEAT('b', 30) AS pad, CAST(i * 10 AS INT) AS v FROM range(10, 25) AS r(i)) s "
                    "ON t.id = s.id "
                    "WHEN MATCHED AND s.id % 2 = 0 THEN UPDATE SET v = s.v, pad = s.pad "
                    "WHEN MATCHED THEN DELETE "
                    "WHEN NOT MATCHED THEN INSERT (id, pad, v) VALUES (s.id, s.pad, s.v)"
                )
                low_cur.execute("SELECT COUNT(*), MIN(id), MAX(id) FROM db.sp_mrg")
                self.assertEqual(low_cur.fetchall(), [(20, 0, 24)])
        finally:
            low_cur.close()

    def test_native_delete_sql_3vl_and_with_is_null(self):
        with self.subTest("and_eq_is_null"):
            self.cursor.execute("CREATE TABLE db.t3vl_eq (id INT, a INT)")
            self.cursor.execute("INSERT INTO db.t3vl_eq VALUES (1, 1), (2, NULL), (3, 2)")
            self.cursor.execute("DELETE FROM db.t3vl_eq WHERE a = 1 AND a IS NULL")
            self.cursor.execute("SELECT id FROM db.t3vl_eq ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1,), (2,), (3,)])

        with self.subTest("negated_or_neq_is_not_null"):
            self.cursor.execute("CREATE TABLE db.t3vl_not (id INT, a INT)")
            self.cursor.execute("INSERT INTO db.t3vl_not VALUES (1, 1), (2, NULL), (3, 2)")
            self.cursor.execute("DELETE FROM db.t3vl_not WHERE NOT (a != 1 OR a IS NOT NULL)")
            self.cursor.execute("SELECT id FROM db.t3vl_not ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1,), (2,), (3,)])

        with self.subTest("like_and_is_null"):
            self.cursor.execute("CREATE TABLE db.t3vl_like (id INT, name STRING)")
            self.cursor.execute("INSERT INTO db.t3vl_like VALUES (1, 'alice'), (2, NULL), (3, 'bob')")
            self.cursor.execute("DELETE FROM db.t3vl_like WHERE name LIKE 'a%' AND name IS NULL")
            self.cursor.execute("SELECT id FROM db.t3vl_like ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1,), (2,), (3,)])

        with self.subTest("float_eq_and_is_null"):
            self.cursor.execute("CREATE TABLE db.t3vl_flt (id INT, f DOUBLE)")
            self.cursor.execute("INSERT INTO db.t3vl_flt VALUES (1, 1.0), (2, NULL), (3, CAST('NaN' AS DOUBLE))")
            self.cursor.execute("DELETE FROM db.t3vl_flt WHERE f = 1.0 AND f IS NULL")
            self.cursor.execute("SELECT id FROM db.t3vl_flt ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1,), (2,), (3,)])

    def test_native_update_sql_3vl_and_with_or_is_null(self):
        self.cursor.execute("CREATE TABLE db.t3vl_u (id INT, a INT, b INT, v STRING)")
        self.cursor.execute("INSERT INTO db.t3vl_u VALUES (1, 1, 2, 'one'), (2, NULL, 2, 'null_a'), (3, 2, 2, 'two')")
        self.cursor.execute("UPDATE db.t3vl_u SET v = 'upd' WHERE a = 1 AND (b = 2 OR a IS NULL)")
        self.cursor.execute("SELECT id, a, b, v FROM db.t3vl_u ORDER BY id")
        self.assertEqual(
            self.cursor.fetchall(),
            [(1, 1, 2, "upd"), (2, None, 2, "null_a"), (3, 2, 2, "two")],
        )

    def test_composite_match_filter_preserves_unmatched_null_rows_in_merge(self):
        self.cursor.execute("CREATE TABLE db.comp_m (a INT, b INT, v STRING)")
        self.cursor.execute(
            "INSERT INTO db.comp_m VALUES (1, 10, 'm1'), (NULL, 20, 'm2'), (NULL, 10, 'KEEP_ME'), (2, 10, 'keep2')"
        )
        self.cursor.execute("CREATE TABLE db.comp_ms (a INT, b INT, v STRING)")
        self.cursor.execute("INSERT INTO db.comp_ms VALUES (1, 10, 'u1'), (NULL, 20, 'u2')")
        self.cursor.execute(
            "MERGE INTO db.comp_m t USING db.comp_ms s ON t.a <=> s.a AND t.b <=> s.b WHEN MATCHED THEN UPDATE SET v = s.v"
        )
        self.cursor.execute("SELECT a, b, v FROM db.comp_m ORDER BY a NULLS LAST, b")
        self.assertEqual(
            self.cursor.fetchall(),
            [(1, 10, "u1"), (2, 10, "keep2"), (None, 10, "KEEP_ME"), (None, 20, "u2")],
        )

    def test_composite_match_filter_preserves_unmatched_null_rows_in_keyless_delete_and_update(self):
        with self.subTest("keyless_delete"):
            self.cursor.execute("CREATE TABLE db.kl_del (a INT, b INT)")
            self.cursor.execute("INSERT INTO db.kl_del VALUES (1, 10), (NULL, 20), (NULL, 10), (2, 10)")
            self.cursor.execute("DELETE FROM db.kl_del WHERE ((a = 1 AND b = 10) OR (a IS NULL AND b = 20)) AND (b + 0) > 0")
            self.cursor.execute("SELECT a, b FROM db.kl_del ORDER BY a NULLS LAST, b")
            self.assertEqual(self.cursor.fetchall(), [(2, 10), (None, 10)])

        with self.subTest("keyless_update"):
            self.cursor.execute("CREATE TABLE db.kl_upd (a INT, b INT, v STRING)")
            self.cursor.execute(
                "INSERT INTO db.kl_upd VALUES (1, 10, 'same'), (NULL, 20, 'same'), (NULL, 10, 'same'), (2, 10, 'same')"
            )
            self.cursor.execute(
                "UPDATE db.kl_upd SET v = 'NEW' WHERE ((a = 1 AND b = 10) OR (a IS NULL AND b = 20)) AND length(v) > 0"
            )
            self.cursor.execute("SELECT a, b, v FROM db.kl_upd ORDER BY a NULLS LAST, b")
            self.assertEqual(
                self.cursor.fetchall(),
                [(1, 10, "NEW"), (2, 10, "same"), (None, 10, "same"), (None, 20, "NEW")],
            )

    def test_native_delete_rejects_non_standard_timestamp_separator(self):
        self.cursor.execute("CREATE TABLE db.ts_sep (id INT, ts TIMESTAMP_NTZ)")
        self.cursor.execute("INSERT INTO db.ts_sep VALUES (1, TIMESTAMP_NTZ '2026-01-01 12:00:00')")
        self.cursor.execute("DELETE FROM db.ts_sep WHERE ts = TRY_CAST('2026-01-01X12:00:00' AS TIMESTAMP_NTZ)")
        self.cursor.execute("SELECT id FROM db.ts_sep")
        self.assertEqual(self.cursor.fetchall(), [(1,)])

    def test_deduplicate_keys_preserves_uuid_nullability(self):
        u1 = uuid.uuid4().bytes
        u2 = uuid.uuid4().bytes
        schema = pa.schema([pa.field("u", pa.uuid(), nullable=True)])
        t1 = pa.table({"u": pa.ExtensionArray.from_storage(pa.uuid(), pa.array([u1, u1, u2], type=pa.binary(16)))}, schema=schema)
        t2 = pa.table({"u": pa.ExtensionArray.from_storage(pa.uuid(), pa.array([None], type=pa.binary(16)))}, schema=schema)

        d1 = deduplicate_keys(t1, ["u"])
        d2 = deduplicate_keys(t2, ["u"])
        self.assertTrue(d1.schema.field("u").nullable)
        self.assertEqual(pa.concat_tables([d1, d2]).num_rows, 3)

    def test_merge_float32_infinity_join_key_updates_without_duplication(self):
        self.cursor.execute("CREATE TABLE db.mf (k FLOAT, v STRING)")
        self.cursor.execute(
            "INSERT INTO db.mf VALUES (1.0, 'one'), (CAST('Infinity' AS FLOAT), 'old'), (CAST('-Infinity' AS FLOAT), 'neg_old')"
        )
        self.cursor.execute("CREATE TABLE db.mfs (k FLOAT, v STRING)")
        self.cursor.execute(
            "INSERT INTO db.mfs VALUES (CAST('Infinity' AS FLOAT), 'new'), (CAST('-Infinity' AS FLOAT), 'neg_new')"
        )
        self.cursor.execute(
            "MERGE INTO db.mf t USING db.mfs s ON t.k = s.k "
            "WHEN MATCHED THEN UPDATE SET v = s.v "
            "WHEN NOT MATCHED THEN INSERT (k, v) VALUES (s.k, s.v)"
        )
        self.cursor.execute("SELECT k, v FROM db.mf ORDER BY k, v")
        self.assertEqual(
            self.cursor.fetchall(),
            [(float("-inf"), "neg_new"), (1.0, "one"), (float("inf"), "new")],
        )

    def test_native_delete_sql_3vl_and_with_or_neq_and_or_eq(self):
        self.cursor.execute("CREATE TABLE db.t3vl_more (id INT, a INT, b INT)")
        self.cursor.execute("INSERT INTO db.t3vl_more VALUES (1, 1, 2), (2, NULL, 2), (3, 2, 2)")
        self.cursor.execute("DELETE FROM db.t3vl_more WHERE a = 1 AND (b = 2 OR a != 2)")
        self.cursor.execute("SELECT id FROM db.t3vl_more ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(2,), (3,)])

        self.cursor.execute("DELETE FROM db.t3vl_more WHERE a = 1 AND (b = 2 OR a = 3)")
        self.cursor.execute("SELECT id FROM db.t3vl_more ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(2,), (3,)])

    def test_merge_cross_type_float32_target_with_int_source(self):
        self.cursor.execute("CREATE TABLE db.mf_cross (k FLOAT, v STRING)")
        self.cursor.execute("INSERT INTO db.mf_cross VALUES (1.0, 'old'), (CAST('Infinity' AS FLOAT), 'inf_old')")
        self.cursor.execute("CREATE TABLE db.mfs_int (k INT, v STRING)")
        self.cursor.execute("INSERT INTO db.mfs_int VALUES (1, 'new')")
        self.cursor.execute(
            "MERGE INTO db.mf_cross t USING db.mfs_int s ON t.k = s.k WHEN MATCHED THEN UPDATE SET v = s.v"
        )
        self.cursor.execute("SELECT k, v FROM db.mf_cross ORDER BY k")
        self.assertEqual(self.cursor.fetchall(), [(1.0, "new"), (float("inf"), "inf_old")])

    def test_compact_rid_bitset_and_keyless_duplicate_merge(self):
        bs = _CompactRidBitset(20)
        self.assertTrue(bs.check_and_mark([0, 7, 8, 15, 19]))
        self.assertFalse(bs.check_and_mark([1, 15]))
        self.assertFalse(bs.check_and_mark([2, 2]))
        bs.mark_all([3, 17, 25])
        decoded = [
            rid
            for batch in bs.iter_set_batches(batch_size=8)
            for rid in batch.column(0).to_pylist()
        ]
        self.assertEqual(decoded, [0, 1, 2, 3, 7, 8, 15, 17, 19, 25])

        # End-to-end keyless merge with duplicate target keys relies on RID bitset survivor tracking
        self.cursor.execute("CREATE TABLE db.kl_dup (k INT, tag STRING, v STRING)")
        self.cursor.execute("INSERT INTO db.kl_dup VALUES (1, 'a', 'old_a'), (1, 'b', 'keep_b'), (2, 'c', 'old_c')")
        self.cursor.execute("CREATE TABLE db.kl_dup_s (k INT, tag STRING, v STRING)")
        self.cursor.execute("INSERT INTO db.kl_dup_s VALUES (1, 'a', 'upd_a'), (2, 'c', 'del_c')")
        self.cursor.execute(
            "MERGE INTO db.kl_dup t USING db.kl_dup_s s ON t.k = s.k "
            "WHEN MATCHED AND t.tag = 'a' THEN UPDATE SET v = s.v "
            "WHEN MATCHED AND t.tag = 'c' THEN DELETE"
        )
        self.cursor.execute("SELECT k, tag, v FROM db.kl_dup ORDER BY k, tag")
        self.assertEqual(self.cursor.fetchall(), [(1, "a", "upd_a"), (1, "b", "keep_b")])

    def test_full_cow_delete_skips_zero_row_rewrite_and_returns_exact_rowcount(self):
        self.cursor.execute("CREATE TABLE db.cow_del (id INT, tags ARRAY<STRING>)")
        self.cursor.execute(
            "INSERT INTO db.cow_del VALUES (1, ARRAY('a')), (2, ARRAY('b')), (3, ARRAY('c'))"
        )
        snap_before = self.catalog.load_table("db.cow_del").current_snapshot().snapshot_id

        self.cursor.execute("DELETE FROM db.cow_del WHERE id + 0 = 999")
        self.assertEqual(self.cursor.rowcount, 0)
        self.assertEqual(
            self.catalog.load_table("db.cow_del").current_snapshot().snapshot_id,
            snap_before,
        )

        self.cursor.execute("DELETE FROM db.cow_del WHERE id + 0 >= 2")
        self.assertEqual(self.cursor.rowcount, 2)
        self.cursor.execute("SELECT id FROM db.cow_del ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1,)])

        self.cursor.execute("DELETE FROM db.cow_del WHERE id + 0 = 1")
        self.assertEqual(self.cursor.rowcount, 1)
        self.cursor.execute("SELECT id FROM db.cow_del")
        self.assertEqual(self.cursor.fetchall(), [])

    def test_short_time_try_cast_pushdown_does_not_delete_or_corrupt_rows(self):
        with self.subTest("delete"):
            self.cursor.execute("CREATE TABLE db.tm_del (id INT, tm TIME)")
            self.cursor.execute("INSERT INTO db.tm_del VALUES (1, TIME '12:00:00'), (2, TIME '13:00:00')")
            self.cursor.execute("DELETE FROM db.tm_del WHERE tm = TRY_CAST('12' AS TIME)")
            self.cursor.execute("SELECT id FROM db.tm_del ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1,), (2,)])

        with self.subTest("update_or_disjunct"):
            self.cursor.execute("CREATE TABLE db.tm_upd (id INT, tm TIME, tag STRING)")
            self.cursor.execute(
                "INSERT INTO db.tm_upd VALUES (1, TIME '12:00:00', 'keep'), (2, TIME '13:00:00', 'upd')"
            )
            self.cursor.execute("UPDATE db.tm_upd SET tag = 'changed' WHERE tm = TRY_CAST('12' AS TIME) OR id = 2")
            self.cursor.execute("SELECT id, tag FROM db.tm_upd ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, "keep"), (2, "changed")])

        with self.subTest("replace_where"):
            self.cursor.execute("CREATE TABLE db.tm_rw (id INT, tm TIME)")
            self.cursor.execute("INSERT INTO db.tm_rw VALUES (1, TIME '12:00:00'), (2, TIME '13:00:00')")
            self.cursor.execute(
                "INSERT OVERWRITE db.tm_rw REPLACE WHERE tm = TRY_CAST('12' AS TIME) VALUES (99, TIME '14:00:00')"
            )
            self.cursor.execute("SELECT id FROM db.tm_rw ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1,), (2,), (99,)])

    def test_merge_cross_type_float32_join_key_pushdown_matches_int_and_decimal(self):
        with self.subTest("float32_vs_int32_update"):
            self.cursor.execute("CREATE TABLE db.mf_i (f FLOAT, val STRING)")
            self.cursor.execute("INSERT INTO db.mf_i VALUES (CAST(16777216.0 AS FLOAT), 'old')")
            self.cursor.execute("CREATE TABLE db.sf_i (f INT, val STRING)")
            self.cursor.execute("INSERT INTO db.sf_i VALUES (16777217, 'new')")
            self.cursor.execute(
                "MERGE INTO db.mf_i t USING db.sf_i s ON t.f = s.f WHEN MATCHED THEN UPDATE SET val = s.val"
            )
            self.cursor.execute("SELECT f, val FROM db.mf_i")
            self.assertEqual(self.cursor.fetchall(), [(16777216.0, "new")])

        with self.subTest("float32_vs_decimal_upsert_no_duplicate"):
            self.cursor.execute("CREATE TABLE db.mf_d (f FLOAT, val STRING)")
            self.cursor.execute("INSERT INTO db.mf_d VALUES (CAST(1.0 AS FLOAT), 'old')")
            self.cursor.execute("CREATE TABLE db.sf_d (f DECIMAL(10, 8), val STRING)")
            self.cursor.execute("INSERT INTO db.sf_d VALUES (1.00000001, 'new')")
            self.cursor.execute(
                "MERGE INTO db.mf_d t USING db.sf_d s ON t.f = s.f "
                "WHEN MATCHED THEN UPDATE SET val = s.val "
                "WHEN NOT MATCHED THEN INSERT (f, val) VALUES (CAST(s.f AS FLOAT), s.val)"
            )
            self.cursor.execute("SELECT f, val FROM db.mf_d ORDER BY val")
            self.assertEqual(self.cursor.fetchall(), [(1.0, "new")])

    def test_full_cow_update_three_part_target_with_two_part_correlated_subquery_ref(self):
        self.cursor.execute("CREATE TABLE db.t3_upd (id INT, val INT, arr ARRAY<INT>)")
        self.cursor.execute("CREATE TABLE db.t3_other (id INT, x INT)")
        self.cursor.execute("INSERT INTO db.t3_upd VALUES (1, 10, ARRAY(1)), (2, 20, ARRAY(2))")
        self.cursor.execute("INSERT INTO db.t3_other VALUES (1, 99)")
        self.cursor.execute(
            "UPDATE default.db.t3_upd "
            "SET val = (SELECT MAX(x) FROM db.t3_other WHERE db.t3_other.id = db.t3_upd.id) "
            "WHERE id + 0 = 1"
        )
        self.cursor.execute("SELECT id, val FROM db.t3_upd ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 99), (2, 20)])

    def test_merge_insert_rejects_duplicate_target_columns(self):
        self.cursor.execute("CREATE TABLE db.m_dup (id INT, val INT)")
        self.cursor.execute("CREATE TABLE db.m_dup_s (id INT, val INT)")
        self.cursor.execute("INSERT INTO db.m_dup_s VALUES (1, 10)")
        with self.assertRaises(ValueError):
            self.cursor.execute(
                "MERGE INTO db.m_dup t USING db.m_dup_s s ON t.id = s.id "
                "WHEN NOT MATCHED THEN INSERT (id, id) VALUES (s.id, s.val)"
            )

    def test_full_cow_conditional_update_and_delete_single_scan(self):
        self.cursor.execute("CREATE TABLE db.cow_once (id INT, val STRING, tags ARRAY<INT>)")
        self.cursor.execute("INSERT INTO db.cow_once VALUES (1, 'a', ARRAY(1)), (2, 'b', ARRAY(2))")

        self.cursor._dml.batch_size = 1
        real_conn = self.cursor._query._duckdb_conn
        probe_sqls = []

        class _ConnSpy:
            def __init__(self, inner):
                self._inner = inner

            def execute(self, q, *args, **kwargs):
                if "__cow_matched" in q and "LIMIT 1" in q:
                    probe_sqls.append(q)
                return self._inner.execute(q, *args, **kwargs)

            def __getattr__(self, item):
                return getattr(self._inner, item)

        snap_before = self.catalog.load_table("db.cow_once").current_snapshot().snapshot_id
        self.cursor._query._duckdb_conn = _ConnSpy(real_conn)
        try:
            # 0-row match skips rewrite in a single scan (no separate probe_query)
            self.cursor.execute("UPDATE db.cow_once SET val = 'z' WHERE id + 0 = 999")
            self.assertEqual(self.cursor.rowcount, 0)
            self.assertEqual(self.catalog.load_table("db.cow_once").current_snapshot().snapshot_id, snap_before)
            self.assertEqual(probe_sqls, [])

            # Multi-batch DELETE where first batch has 0 matches (buffered) and last batch matches completely
            self.cursor.execute("DELETE FROM db.cow_once WHERE id + 0 = 2")
            self.assertEqual(self.cursor.rowcount, 1)
            self.assertEqual(probe_sqls, [])
        finally:
            self.cursor._query._duckdb_conn = real_conn

        self.cursor.execute("SELECT id, val FROM db.cow_once ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, "a")])

    def test_compact_rid_bitset_arrow_vectorized_and_composite_match_filter(self):
        bs = _CompactRidBitset(8)
        self.assertTrue(bs.check_and_mark(pa.array([0, 7, 15], type=pa.int64())))
        self.assertFalse(bs.check_and_mark(pa.array([2, 15], type=pa.int64())))
        self.assertFalse(bs.check_and_mark(pa.array([3, 3], type=pa.int64())))
        bs.mark_all(pa.chunked_array([pa.array([4], type=pa.int64()), pa.array([19, 25], type=pa.int64())]))
        decoded = [
            rid
            for batch in bs.iter_set_batches(batch_size=8)
            for rid in batch.column(0).to_pylist()
        ]
        self.assertEqual(decoded, [0, 4, 7, 15, 19, 25])

        keys = pa.table({
            "k1": pa.array([1, None, 2], type=pa.int64()),
            "f2": pa.array([1.5, 2.5, float("nan")], type=pa.float64()),
        })
        filt = build_null_safe_match_filter(keys, ["k1", "f2"], deduplicated=True)
        self.assertIsNotNone(filt)

    def test_merge_fused_group_binder_exception_fast_fallback(self):
        self.cursor.execute("CREATE TABLE db.mf_bind (id INT, val STRING)")
        self.cursor.execute("INSERT INTO db.mf_bind VALUES (1, 'old'), (2, 'keep')")
        self.cursor.execute("CREATE TABLE db.mf_bind_s (id INT, x INT, flag INT)")
        self.cursor.execute("INSERT INTO db.mf_bind_s VALUES (1, 10, 1)")

        real_conn = self.cursor._query._duckdb_conn
        limit_zero_checks = []
        fused_stream_calls = []

        class _ConnSpy:
            def __init__(self, inner):
                self._inner = inner

            def execute(self, q, *args, **kwargs):
                if "LIMIT 0" in q and "__merge_branch" in q:
                    limit_zero_checks.append(q)
                return self._inner.execute(q, *args, **kwargs)

            def sql(self, q, *args, **kwargs):
                if "__merge_branch" in q and "LIMIT 0" not in q:
                    fused_stream_calls.append(q)
                return self._inner.sql(q, *args, **kwargs)

            def __getattr__(self, item):
                return getattr(self._inner, item)

        self.cursor._query._duckdb_conn = _ConnSpy(real_conn)
        try:
            self.cursor.execute(
                "MERGE INTO db.mf_bind t USING db.mf_bind_s s ON t.id = s.id "
                "WHEN MATCHED AND s.flag = 1 THEN UPDATE SET val = 10 "
                "WHEN MATCHED THEN UPDATE SET val = DATE '2025-01-01'"
            )
            self.cursor.execute("SELECT id, val FROM db.mf_bind ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, "10"), (2, "keep")])
            self.assertGreaterEqual(len(limit_zero_checks), 1)
            self.assertEqual(fused_stream_calls, [])
        finally:
            self.cursor._query._duckdb_conn = real_conn

    def test_merge_fused_group_preserves_decimal_precision_without_case_widening(self):
        with self.subTest("matched_update_untouched_else_column"):
            self.cursor.execute("CREATE TABLE db.mf_dec_upd (id INT, x INT, d DECIMAL(38, 0))")
            self.cursor.execute(
                "INSERT INTO db.mf_dec_upd VALUES (1, 10, 10000000000000000001), (2, 20, 20000000000000000001)"
            )
            self.cursor.execute(
                "MERGE INTO db.mf_dec_upd t "
                "USING (VALUES (1, 1), (2, 2)) AS s(id, kind) ON t.id = s.id "
                "WHEN MATCHED AND s.kind = 1 THEN UPDATE SET x = 99 "
                "WHEN MATCHED AND s.kind = 2 THEN UPDATE SET d = 5e0"
            )
            self.cursor.execute("SELECT id, x, d FROM db.mf_dec_upd ORDER BY id")
            self.assertEqual(
                self.cursor.fetchall(),
                [(1, 99, Decimal("10000000000000000001")), (2, 20, Decimal("5"))],
            )

        with self.subTest("not_matched_insert_branches"):
            self.cursor.execute("CREATE TABLE db.mf_dec_ins (id INT, d DECIMAL(38, 0))")
            self.cursor.execute(
                "MERGE INTO db.mf_dec_ins t "
                "USING (VALUES (1, 1), (2, 2)) AS s(id, kind) ON t.id = s.id "
                "WHEN NOT MATCHED AND s.kind = 1 THEN INSERT (id, d) VALUES (s.id, CAST(10000000000000000001 AS DECIMAL(38, 0))) "
                "WHEN NOT MATCHED AND s.kind = 2 THEN INSERT (id, d) VALUES (s.id, 5e0)"
            )
            self.cursor.execute("SELECT id, d FROM db.mf_dec_ins ORDER BY id")
            self.assertEqual(
                self.cursor.fetchall(),
                [(1, Decimal("10000000000000000001")), (2, Decimal("5"))],
            )

    def test_merge_fused_group_with_cte_in_when_condition(self):
        with self.subTest("matched_with_cte"):
            self.cursor.execute("CREATE TABLE db.mf_cte_m (id INT PRIMARY KEY, v INT)")
            self.cursor.execute("INSERT INTO db.mf_cte_m VALUES (1, 10), (2, 20), (3, 30)")
            self.cursor.execute(
                "WITH c AS (SELECT 2 AS id) "
                "MERGE INTO db.mf_cte_m t "
                "USING (VALUES (2, 222), (3, 333)) AS s(id, v) ON t.id = s.id "
                "WHEN MATCHED AND t.id IN (SELECT id FROM c) THEN DELETE "
                "WHEN MATCHED THEN UPDATE SET v = s.v"
            )
            self.cursor.execute("SELECT id, v FROM db.mf_cte_m ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, 10), (3, 333)])

        with self.subTest("not_matched_by_source_with_cte"):
            self.cursor.execute("CREATE TABLE db.mf_cte_nmbs (id INT PRIMARY KEY, v INT)")
            self.cursor.execute("INSERT INTO db.mf_cte_nmbs VALUES (1, 10), (2, 20), (3, 30)")
            self.cursor.execute(
                "WITH c AS (SELECT 1 AS id) "
                "MERGE INTO db.mf_cte_nmbs t "
                "USING (VALUES (3, 333)) AS s(id, v) ON t.id = s.id "
                "WHEN NOT MATCHED BY SOURCE AND t.id IN (SELECT id FROM c) THEN DELETE "
                "WHEN NOT MATCHED BY SOURCE THEN UPDATE SET v = t.v + 1"
            )
            self.cursor.execute("SELECT id, v FROM db.mf_cte_nmbs ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(2, 21), (3, 30)])

        with self.subTest("not_matched_insert_with_cte"):
            self.cursor.execute("CREATE TABLE db.mf_cte_nm (id INT PRIMARY KEY, v INT)")
            self.cursor.execute("INSERT INTO db.mf_cte_nm VALUES (3, 30)")
            self.cursor.execute(
                "WITH c AS (SELECT 4 AS id) "
                "MERGE INTO db.mf_cte_nm t "
                "USING (VALUES (4, 400), (5, 500)) AS s(id, v) ON t.id = s.id "
                "WHEN NOT MATCHED AND s.id IN (SELECT id FROM c) THEN INSERT (id, v) VALUES (s.id, s.v + 1) "
                "WHEN NOT MATCHED THEN INSERT (id, v) VALUES (s.id, s.v)"
            )
            self.cursor.execute("SELECT id, v FROM db.mf_cte_nm ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(3, 30), (4, 401), (5, 500)])

    def test_merge_fused_delete_only_group_skips_limit_zero_probe(self):
        self.cursor.execute("CREATE TABLE db.mf_del_only (id INT PRIMARY KEY, v INT)")
        self.cursor.execute("INSERT INTO db.mf_del_only VALUES (1, 10), (2, 20), (3, 30)")
        self.cursor.execute("CREATE TABLE db.mf_del_src (id INT, flag INT)")
        self.cursor.execute("INSERT INTO db.mf_del_src VALUES (1, 1), (2, 2)")

        real_conn = self.cursor._query._duckdb_conn
        limit_zero_checks = []

        class _ConnSpy:
            def __init__(self, inner):
                self._inner = inner

            def execute(self, q, *args, **kwargs):
                if "LIMIT 0" in q and "__merge_branch" in q:
                    limit_zero_checks.append(q)
                return self._inner.execute(q, *args, **kwargs)

            def __getattr__(self, item):
                return getattr(self._inner, item)

        self.cursor._query._duckdb_conn = _ConnSpy(real_conn)
        try:
            self.cursor.execute(
                "MERGE INTO db.mf_del_only t USING db.mf_del_src s ON t.id = s.id "
                "WHEN MATCHED AND s.flag = 1 THEN DELETE "
                "WHEN MATCHED AND s.flag = 2 THEN DELETE"
            )
            self.cursor.execute("SELECT id, v FROM db.mf_del_only ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(3, 30)])
            self.assertEqual(limit_zero_checks, [])
        finally:
            self.cursor._query._duckdb_conn = real_conn

    def test_full_cow_update_preserves_bigint_and_decimal_precision_on_unmatched_rows(self):
        with self.subTest("bigint_unmatched_row"):
            self.cursor.execute("CREATE TABLE db.big_cow (id INT, big BIGINT, tags ARRAY<INT>)")
            self.cursor.execute("INSERT INTO db.big_cow VALUES (1, 9007199254740993, [1]), (2, 10, [2])")
            self.cursor.execute("UPDATE db.big_cow SET big = CAST(20 AS DOUBLE) WHERE len(tags) = 1 AND id = 2")
            self.cursor.execute("SELECT id, big FROM db.big_cow ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, 9007199254740993), (2, 20)])

        with self.subTest("decimal38_unmatched_row"):
            self.cursor.execute("CREATE TABLE db.dec_cow (id INT, d DECIMAL(38, 0), tags ARRAY<INT>)")
            self.cursor.execute(
                "INSERT INTO db.dec_cow VALUES (1, 12345678901234567890123456789012345678, [1]), (2, 10, [2])"
            )
            self.cursor.execute("UPDATE db.dec_cow SET d = CAST(20 AS DOUBLE) WHERE len(tags) = 1 AND id = 2")
            self.cursor.execute("SELECT id, d FROM db.dec_cow ORDER BY id")
            self.assertEqual(
                self.cursor.fetchall(),
                [(1, Decimal("12345678901234567890123456789012345678")), (2, Decimal("20"))],
            )

    def test_dml_with_cte_matching_unqualified_target_table_name(self):
        self.cursor.execute("USE db")

        with self.subTest("full_cow_update_same_schema_no_data_loss"):
            self.cursor.execute("CREATE TABLE db.t_cte_cow (id INT, v INT, tags ARRAY<INT>)")
            self.cursor.execute("INSERT INTO db.t_cte_cow VALUES (1, 10, [1]), (2, 20, [2]), (3, 30, [3])")
            self.cursor.execute(
                "WITH t_cte_cow AS (SELECT 2 AS id, 20 AS v, [2] AS tags) "
                "UPDATE t_cte_cow SET v = 99 WHERE id IN (SELECT id FROM t_cte_cow)"
            )
            self.cursor.execute("SELECT id, v FROM db.t_cte_cow ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, 10), (2, 99), (3, 30)])

        with self.subTest("keyed_update_different_cte_schema"):
            self.cursor.execute("CREATE TABLE db.t_cte_upd (id INT, v INT)")
            self.cursor.execute("INSERT INTO db.t_cte_upd VALUES (1, 10), (2, 20)")
            self.cursor.execute(
                "WITH t_cte_upd AS (SELECT 2 AS id) "
                "UPDATE t_cte_upd SET v = 99 WHERE id IN (SELECT id FROM t_cte_upd)"
            )
            self.cursor.execute("SELECT id, v FROM db.t_cte_upd ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, 10), (2, 99)])

        with self.subTest("aliased_update_different_cte_schema"):
            self.cursor.execute("CREATE TABLE db.t_cte_alias (id INT, v INT)")
            self.cursor.execute("INSERT INTO db.t_cte_alias VALUES (1, 10), (2, 20)")
            self.cursor.execute(
                "WITH t_cte_alias AS (SELECT 2 AS id) "
                "UPDATE t_cte_alias AS tgt SET v = 99 WHERE tgt.id IN (SELECT id FROM t_cte_alias)"
            )
            self.cursor.execute("SELECT id, v FROM db.t_cte_alias ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, 10), (2, 99)])

        with self.subTest("delete_different_cte_schema"):
            self.cursor.execute("CREATE TABLE db.t_cte_del (id INT, v INT)")
            self.cursor.execute("INSERT INTO db.t_cte_del VALUES (1, 10), (2, 20), (3, 30)")
            self.cursor.execute(
                "WITH t_cte_del AS (SELECT 2 AS id) "
                "DELETE FROM t_cte_del WHERE id IN (SELECT id FROM t_cte_del)"
            )
            self.cursor.execute("SELECT id, v FROM db.t_cte_del ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, 10), (3, 30)])

        with self.subTest("insert_replace_where_different_cte_schema"):
            self.cursor.execute("CREATE TABLE db.t_cte_rw (id INT, v INT, tags ARRAY<INT>)")
            self.cursor.execute("INSERT INTO db.t_cte_rw VALUES (1, 10, [1]), (2, 20, [2])")
            self.cursor.execute(
                "WITH t_cte_rw AS (SELECT 2 AS id) "
                "INSERT INTO t_cte_rw REPLACE WHERE id IN (SELECT id FROM t_cte_rw) VALUES (2, 99, [2])"
            )
            self.cursor.execute("SELECT id, v FROM db.t_cte_rw ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1, 10), (2, 99)])

    def test_compact_rid_bitset_geometric_growth_and_exact_size(self):
        from engines.iceberg.dml import _CompactRidBitset

        bs = _CompactRidBitset(0)
        bs.mark_all([0])
        self.assertEqual(bs._size, 1)
        self.assertEqual(len(bs._bits), 1)

        bs.mark_all([15])
        self.assertEqual(bs._size, 16)
        self.assertEqual(len(bs._bits), 2)

        # Next needed_bytes=3 grows geometrically to 4 bytes while keeping logical _size exact
        bs.mark_all([17])
        self.assertEqual(bs._size, 18)
        self.assertEqual(len(bs._bits), 4)

        bs.mark_all([100])
        self.assertEqual(bs._size, 101)
        self.assertGreaterEqual(len(bs._bits), 13)

        rids = [rid for batch in bs.iter_set_batches(16) for rid in batch.column("rid").to_pylist()]
        self.assertEqual(rids, [0, 15, 17, 100])
        self.assertFalse(bs.check_and_mark([17]))

    def test_merge_decimal_target_vs_double_source_preserves_duckdb_widening(self):
        self.cursor.execute("CREATE TABLE db.m_dec (id INT, d DECIMAL(38, 0), v STRING)")
        self.cursor.execute("INSERT INTO db.m_dec VALUES (1, 10000000000000000001, 'old1'), (2, 10000000000000000000, 'old2')")
        self.cursor.execute(
            "MERGE INTO db.m_dec t USING (SELECT CAST(1e19 AS DOUBLE) AS d, 'new' AS v) s "
            "ON t.d = s.d WHEN MATCHED THEN UPDATE SET v = s.v"
        )
        self.cursor.execute("SELECT id, v FROM db.m_dec ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, "new"), (2, "new")])

    def test_insert_into_uuid_partitioned_table_succeeds(self):
        self.cursor.execute("CREATE TABLE db.uuid_part_ins (id INT, u UUID) PARTITIONED BY (u)")
        self.cursor.execute("INSERT INTO db.uuid_part_ins VALUES (1, '11111111-1111-1111-1111-111111111111')")
        self.cursor.execute("SELECT id, CAST(u AS STRING) FROM db.uuid_part_ins")
        self.assertEqual(self.cursor.fetchall(), [(1, "11111111-1111-1111-1111-111111111111")])

    def test_decimal_default_small_magnitude_preserves_full_precision(self):
        self.cursor.execute("CREATE TABLE db.dec38_prec (id INT)")
        self.cursor.execute("ALTER TABLE db.dec38_prec ADD COLUMN d DECIMAL(38, 25) DEFAULT 0.0000001234567890123456789")
        self.cursor.execute("INSERT INTO db.dec38_prec VALUES (1, NULL)")
        self.cursor.execute("UPDATE db.dec38_prec SET d = DEFAULT WHERE id = 1")
        self.cursor.execute("SELECT id, d FROM db.dec38_prec")
        self.assertEqual(self.cursor.fetchall(), [(1, Decimal("0.0000001234567890123456789"))])

    def test_dml_on_table_with_nested_struct_primary_key(self):
        schema = Schema(
            NestedField(1, "s", StructType(NestedField(2, "id", IntegerType(), required=True)), required=True),
            NestedField(3, "val", StringType(), required=False),
            identifier_field_ids=[2],
        )
        self.catalog.create_table("db.nested_pk", schema=schema)
        self.cursor.execute("INSERT INTO db.nested_pk VALUES (STRUCT(1 AS id), 'a'), (STRUCT(2 AS id), 'b')")

        with self.subTest("update"):
            self.cursor.execute("UPDATE db.nested_pk SET val = 'updated' WHERE val || '' = 'a'")
            self.cursor.execute("SELECT s.id, val FROM db.nested_pk ORDER BY s.id")
            self.assertEqual(self.cursor.fetchall(), [(1, "updated"), (2, "b")])

        with self.subTest("merge"):
            self.cursor.execute(
                "MERGE INTO db.nested_pk t USING (SELECT 1 AS id, 'merged' AS val) src "
                "ON t.s.id = src.id WHEN MATCHED THEN UPDATE SET val = src.val"
            )
            self.cursor.execute("SELECT s.id, val FROM db.nested_pk ORDER BY s.id")
            self.assertEqual(self.cursor.fetchall(), [(1, "merged"), (2, "b")])

        with self.subTest("delete"):
            self.cursor.execute("DELETE FROM db.nested_pk WHERE val || '' = 'b'")
            self.cursor.execute("SELECT s.id, val FROM db.nested_pk ORDER BY s.id")
            self.assertEqual(self.cursor.fetchall(), [(1, "merged")])

    def test_merge_colliding_alias_with_four_part_struct_reference(self):
        self.cursor.execute("CREATE TABLE db.items_m4 (id INT, s STRUCT<a: STRUCT<b: INT>>)")
        self.cursor.execute("INSERT INTO db.items_m4 VALUES (1, STRUCT(STRUCT(10 AS b) AS a))")
        self.cursor.execute(
            "MERGE INTO db.items_m4 "
            "USING (SELECT 1 AS id, STRUCT(STRUCT(99 AS b) AS a) AS s) AS items_m4 "
            "ON db.items_m4.id = items_m4.id "
            "WHEN MATCHED AND items_m4.s.a.b > 0 THEN UPDATE SET s = items_m4.s"
        )
        self.cursor.execute("SELECT s.a.b FROM db.items_m4")
        self.assertEqual(self.cursor.fetchall(), [(99,)])

    def test_insert_overwrite_partition_mixed_null_property_and_predicate(self):
        self.cursor.execute("CREATE TABLE db.p_null_mix (id INT, p STRING)")
        self.cursor.execute("INSERT INTO db.p_null_mix VALUES (10, NULL), (2, NULL), (10, 'x')")
        self.cursor.execute("INSERT OVERWRITE db.p_null_mix PARTITION (p = NULL, id > 5) VALUES (20, NULL)")
        self.cursor.execute("SELECT id, p FROM db.p_null_mix ORDER BY id, p")
        self.assertEqual(self.cursor.fetchall(), [(2, None), (10, "x"), (20, None)])

    def test_insert_merged_with_clauses_preserves_outer_cte_dependency_when_shadowed(self):
        self.cursor.execute("CREATE TABLE db.cte_shadow_m (x INT)")
        self.cursor.execute(
            "WITH a AS (SELECT 1 AS x), b AS (SELECT x FROM a) "
            "INSERT INTO db.cte_shadow_m "
            "WITH a AS (SELECT 100 AS x) "
            "SELECT a.x + b.x FROM a, b"
        )
        self.cursor.execute("SELECT x FROM db.cte_shadow_m")
        self.assertEqual(self.cursor.fetchall(), [(101,)])

    def test_full_cow_update_rejects_fractional_float_to_bigint_consistently_with_keyed_update(self):
        self.cursor.execute("CREATE TABLE db.t_keyed_frac (id INT, big BIGINT)")
        self.cursor.execute("INSERT INTO db.t_keyed_frac VALUES (1, 10), (2, 20)")
        self.cursor.execute("CREATE TABLE db.t_cow_frac (id INT, big BIGINT, tags ARRAY<INT>)")
        self.cursor.execute("INSERT INTO db.t_cow_frac VALUES (1, 9007199254740993, [1]), (2, 20, [2])")

        with self.assertRaises(pa.ArrowInvalid):
            self.cursor.execute("UPDATE db.t_keyed_frac SET big = CAST(1.5 AS DOUBLE) WHERE id = 2")

        with self.assertRaises(pa.ArrowInvalid):
            self.cursor.execute("UPDATE db.t_cow_frac SET big = CAST(1.5 AS DOUBLE) WHERE len(tags) = 1 AND id = 2")

    def test_merge_empty_source_still_validates_when_target_columns(self):
        self.cursor.execute("CREATE TABLE db.m_empty_val (id INT, val INT)")
        with self.assertRaises(ValueError):
            self.cursor.execute(
                "MERGE INTO db.m_empty_val t USING (SELECT 1 AS id WHERE 1 = 0) s "
                "ON t.id = s.id WHEN MATCHED THEN UPDATE SET nonexistent_col = 1"
            )

    def test_merge_fused_group_compacts_keys_during_multi_batch_streaming(self):
        self.cursor.execute("CREATE TABLE db.m_compact_s34 (id INT, val INT)")
        rows_sql = ", ".join(f"({i}, {i})" for i in range(65))
        self.cursor.execute(f"INSERT INTO db.m_compact_s34 VALUES {rows_sql}")
        prev_batch_size = self.cursor._dml.batch_size
        self.cursor._dml.batch_size = 1
        try:
            with patch("engines.iceberg.dml.deduplicate_keys", wraps=deduplicate_keys) as spy_dedup:
                self.cursor.execute(
                    f"MERGE INTO db.m_compact_s34 t "
                    f"USING (SELECT s.id, s.val + 10 AS val FROM db.m_compact_s34 s) s "
                    f"ON t.id = s.id "
                    f"WHEN MATCHED THEN UPDATE SET val = s.val"
                )
            # 65 batches at batch_size=1 compacts twice mid-stream (>= 32 chunks) + final force=True compaction
            self.assertGreaterEqual(spy_dedup.call_count, 3)
        finally:
            self.cursor._dml.batch_size = prev_batch_size

    def test_full_cow_update_widening_scans_parquet_once(self):
        self.cursor.execute("CREATE TABLE db.t_cow_s35 (id INT, big BIGINT, tags ARRAY<INT>)")
        self.cursor.execute("INSERT INTO db.t_cow_s35 VALUES (1, 9007199254740993, [1]), (2, 20, [2])")
        schema_only_false_calls = 0
        orig_bsr = self.cursor._query.build_select_relation

        def _spy_bsr(*args, **kwargs):
            nonlocal schema_only_false_calls
            if not kwargs.get("schema_only", False):
                schema_only_false_calls += 1
            return orig_bsr(*args, **kwargs)

        with patch.object(self.cursor._query, "build_select_relation", side_effect=_spy_bsr):
            self.cursor.execute("UPDATE db.t_cow_s35 SET big = CAST(99 AS DOUBLE) WHERE len(tags) = 1 AND id = 2")
        self.assertEqual(schema_only_false_calls, 1)
        self.cursor.execute("SELECT id, big FROM db.t_cow_s35 ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, 9007199254740993), (2, 99)])

    def test_collect_keyless_merge_survivors_uses_semi_join(self):
        self.cursor.execute("CREATE TABLE db.m_surv_s36 (id INT, val STRING)")
        self.cursor.execute("INSERT INTO db.m_surv_s36 VALUES (1, 'a'), (1, 'b'), (2, 'c')")
        real_conn = self.cursor._query._duckdb_conn
        sql_calls = []

        class _SpyConn:
            def sql(self, query, *args, **kwargs):
                sql_calls.append(query)
                return real_conn.sql(query, *args, **kwargs)

            def __getattr__(self, item):
                return getattr(real_conn, item)

        self.cursor._query._duckdb_conn = _SpyConn()
        try:
            self.cursor.execute(
                "MERGE INTO db.m_surv_s36 t USING (SELECT 1 AS id) s "
                "ON t.id = s.id "
                "WHEN MATCHED AND t.val = 'a' THEN DELETE"
            )
        finally:
            self.cursor._query._duckdb_conn = real_conn

        surv_sqls = [q for q in sql_calls if "__mkeys_" in q]
        self.assertEqual(len(surv_sqls), 1)
        self.assertIn("SEMI JOIN", surv_sqls[0])
        self.assertNotIn("INNER JOIN", surv_sqls[0])
        self.cursor.execute("SELECT id, val FROM db.m_surv_s36 ORDER BY id, val")
        self.assertEqual(self.cursor.fetchall(), [(1, "b"), (2, "c")])


if __name__ == "__main__":
    unittest.main()
