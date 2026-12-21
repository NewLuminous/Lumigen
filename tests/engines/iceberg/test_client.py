import datetime
from decimal import Decimal
import unittest
from unittest.mock import MagicMock, patch
from uuid import UUID
import pandas as pd
import pyarrow as pa
from pyiceberg.io import AWS_REGION, S3_REGION
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.exceptions import NoSuchNamespaceError
from pyiceberg.transforms import (
    BucketTransform,
    DayTransform,
    HourTransform,
    IdentityTransform,
    MonthTransform,
    TruncateTransform,
    YearTransform,
)
from pyiceberg.types import DecimalType, DoubleType, IntegerType, LongType, NestedField
from sqlglot import parse_one

from engines.iceberg.client import IcebergConnection, IcebergCursor, connect
from engines.iceberg.ddl import _nested_fields_match
from tests.engines.iceberg.helpers import IcebergTestCase, ViewCapableSqlCatalog


class TestIcebergClientAndConnection(IcebergTestCase):
    def test_alter_database_not_misrouted(self):
        # Regression: ALTER DATABASE must NOT match CREATE DATABASE exp.Command branch
        with self.assertRaises(ValueError) as ctx:
            self.cursor.execute("ALTER DATABASE db SET DBPROPERTIES ('k'='v')")
        self.assertIn("Unsupported SQL statement", str(ctx.exception))

    def test_ddl_use_describe_show_alter_and_drop(self):
        self.cursor.execute("CREATE DATABASE IF NOT EXISTS db_z")
        self.cursor.execute("CREATE DATABASE IF NOT EXISTS db_a")
        self.cursor.execute("SHOW DATABASES")
        dbs = [r[0] for r in self.cursor.fetchall()]
        self.assertEqual(dbs, sorted(dbs))
        self.assertIn("db_a", dbs)
        self.assertIn("db_z", dbs)

        self.cursor.execute("USE db_a")
        self.cursor.execute("CREATE TABLE items (id INT COMMENT 'pk', price DECIMAL(10, 2))")
        self.cursor.execute("CREATE VIEW v_items (item_id COMMENT 'aliased') AS SELECT id FROM items")

        self.cursor.execute("SHOW TABLES")
        self.assertEqual(
            self.cursor.fetchall(),
            [("items", "db_a", "TABLE"), ("v_items", "db_a", "VIEW")],
        )

        self.cursor.execute("DESCRIBE items")
        desc = self.cursor.fetchall()
        self.assertEqual(desc[0][0], "id")
        self.assertEqual(desc[0][4], "pk")

        self.cursor.execute("DESCRIBE VIEW v_items")
        vdesc = self.cursor.fetchall()
        self.assertEqual(vdesc[0][0], "item_id")
        self.assertEqual(vdesc[0][4], "aliased")

        # ALTER TABLE during active uncommitted writes raises RuntimeError
        self.cursor.begin()
        self.cursor.execute("INSERT INTO items VALUES (1, 12.50)")
        with self.assertRaises(RuntimeError):
            self.cursor.execute("ALTER TABLE items ADD COLUMN note STRING")
        self.cursor.commit()

        self.cursor.execute("ALTER TABLE items ADD COLUMN note STRING")
        self.cursor.execute("ALTER TABLE items RENAME TO items_v2")
        self.cursor.execute("SELECT id, price, note FROM items_v2")
        self.assertEqual(self.cursor.fetchall(), [(1, 12.50, None)])

        # DROP VIEW / DROP TABLE / DROP IF EXISTS
        self.cursor.execute("DROP VIEW v_items")
        self.cursor.execute("DROP TABLE items_v2")
        self.cursor.execute("DROP TABLE IF EXISTS does_not_exist")

        # Unsupported DROP raises NotImplementedError consistently
        with patch.object(self.catalog, "drop_namespace", side_effect=NotImplementedError("no drop ns")):
            with self.assertRaises(NotImplementedError):
                self.cursor.execute("DROP DATABASE db_a")

    def test_create_or_replace_table_safety_and_inplace_uuid_preservation(self):
        self.cursor.execute("CREATE TABLE db.t (id INT, name STRING)")
        self.cursor.execute("INSERT INTO db.t VALUES (1, 'a'), (2, 'b')")
        tbl_before = self.catalog.load_table("db.t")
        uuid_before = tbl_before.metadata.table_uuid
        snap_before = tbl_before.current_snapshot().snapshot_id

        # 1. Identical metadata CTAS preserves Table UUID & snapshot history via atomic in-place overwrite
        self.cursor.execute("CREATE OR REPLACE TABLE db.t (id INT, name STRING) AS SELECT id, upper(name) FROM db.t")
        tbl_after_inplace = self.catalog.load_table("db.t")
        self.assertEqual(tbl_after_inplace.metadata.table_uuid, uuid_before)
        # Verify snap_before remains in current snapshot's linear parent chain
        ancestors = []
        cur_snap = tbl_after_inplace.current_snapshot()
        while cur_snap is not None and cur_snap.parent_snapshot_id is not None:
            ancestors.append(cur_snap.parent_snapshot_id)
            cur_snap = tbl_after_inplace.snapshot_by_id(cur_snap.parent_snapshot_id)
        self.assertIn(snap_before, ancestors)
        self.cursor.execute("SELECT id, name FROM db.t ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, "A"), (2, "B")])

        # 2. Failed CREATE OR REPLACE TABLE (changed schema) must NOT drop or corrupt existing db.t
        with self.assertRaises(Exception):
            self.cursor.execute(
                "CREATE OR REPLACE TABLE db.t (id INT, name STRING, extra INT NOT NULL) "
                "AS SELECT 1 AS id, 'x' AS name, CAST(NULL AS INT) AS extra"
            )
        self.cursor.execute("SELECT id, name FROM db.t ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, "A"), (2, "B")])

        # 3. Changed metadata succeeds via staging + swap
        self.cursor.execute("""
            CREATE OR REPLACE TABLE db.t (id INT, name STRING, tag STRING)
            TBLPROPERTIES ('custom.prop'='v2')
            AS SELECT id, name, 'new' FROM db.t
        """)
        tbl_swapped = self.catalog.load_table("db.t")
        self.assertEqual(tbl_swapped.properties.get("custom.prop"), "v2")
        self.cursor.execute("SELECT id, name, tag FROM db.t ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, "A", "new"), (2, "B", "new")])

        # 4. Fallback when catalog.rename_table raises NotImplementedError
        with patch.object(self.catalog, "rename_table", side_effect=NotImplementedError("no rename")):
            self.cursor.execute("""
                CREATE OR REPLACE TABLE db.t (id INT, name STRING)
                AS SELECT id, lower(name) FROM db.t
            """)
        self.cursor.execute("SELECT id, name FROM db.t ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, "a"), (2, "b")])

        # 5. Identical metadata non-CTAS clears table cleanly without dropping UUID
        uuid_pre_empty = self.catalog.load_table("db.t").metadata.table_uuid
        self.cursor.execute("CREATE OR REPLACE TABLE db.t (id INT, name STRING)")
        self.assertEqual(self.catalog.load_table("db.t").metadata.table_uuid, uuid_pre_empty)
        self.cursor.execute("SELECT COUNT(*) FROM db.t")
        self.assertEqual(self.cursor.fetchone()[0], 0)

    def test_ctas_with_dataframe_single_arrow_conversion(self):
        df = pd.DataFrame({"id": [1, 2], "name": ["x", "y"]})
        spy_from_pandas = MagicMock(side_effect=pa.Table.from_pandas)

        class _TableProxy:
            from_pandas = staticmethod(spy_from_pandas)
            from_batches = staticmethod(pa.Table.from_batches)
            from_arrays = staticmethod(pa.Table.from_arrays)
            from_pylist = staticmethod(pa.Table.from_pylist)

        class _PaProxy:
            Table = _TableProxy

            def __getattr__(self, name):
                return getattr(pa, name)

        proxy_pa = _PaProxy()
        with patch("engines.iceberg.ddl.pa", proxy_pa), patch("engines.iceberg.dml.pa", proxy_pa):
            self.cursor.execute("CREATE OR REPLACE TABLE db.from_df", df=df)
        self.assertEqual(spy_from_pandas.call_count, 1)
        self.cursor.execute("SELECT id, name FROM db.from_df ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, "x"), (2, "y")])

    def test_create_or_replace_view_prevalidation_and_restore(self):
        self.cursor.execute("CREATE TABLE db.vsrc (id INT, label STRING)")
        self.cursor.execute("INSERT INTO db.vsrc VALUES (1, 'ok')")
        self.cursor.execute("CREATE VIEW db.v AS SELECT id, CAST(id AS BIGINT) AS big_id FROM db.vsrc")
        self.assertEqual(
            self.catalog.load_view("db.v").current_version().representations[0].root.dialect,
            "spark",
        )

        # Invalid query in CREATE OR REPLACE VIEW must preserve the existing view
        with self.assertRaises(Exception):
            self.cursor.execute("CREATE OR REPLACE VIEW db.v AS SELECT missing_col FROM db.vsrc")
        self.assertTrue(self.catalog.view_exists("db.v"))

        # Restore original view if create_view fails after drop
        orig_create_view = self.catalog.create_view
        fail_once = {"done": False}

        def _flaky_create_view(*args, **kwargs):
            if not fail_once["done"]:
                fail_once["done"] = True
                raise RuntimeError("boom during create_view")
            return orig_create_view(*args, **kwargs)

        with patch.object(self.catalog, "create_view", side_effect=_flaky_create_view):
            with self.assertRaises(RuntimeError):
                self.cursor.execute("CREATE OR REPLACE VIEW db.v AS SELECT id FROM db.vsrc")

        # Original view must have been restored
        self.cursor.execute("SELECT id, big_id FROM db.v")
        self.assertEqual(self.cursor.fetchall(), [(1, 1)])

    def test_connect_and_connection_hardening(self):
        # Local sqlite/file catalog should NOT inject AWS_REGION
        conn_local = connect(
            catalog_type="sql",
            uri=f"sqlite:///{self.tmpdir}/conn_test.db",
            warehouse=f"file://{self.tmpdir}/conn_wh",
            connect_timeout=0,
            partition_overwrite_mode="dynamic",
        )
        try:
            self.assertNotIn(AWS_REGION, conn_local.catalog_props)
            self.assertEqual(conn_local.connect_timeout, 0)
            self.assertEqual(conn_local.partition_overwrite_mode, "dynamic")
            # connect_timeout=0 bypasses TimeoutProxy completely
            self.assertIsInstance(conn_local.catalog, SqlCatalog)

            conn_local.catalog.create_namespace("ns1")
            cur = conn_local.cursor(flush_threshold_bytes=0)
            try:
                # Explicit 0 must NOT fall back to DEFAULT_FLUSH_THRESHOLD_BYTES
                self.assertEqual(cur.flush_threshold_bytes, 0)
                self.assertEqual(cur.partition_overwrite_mode, "dynamic")
                cur.execute("CREATE TABLE ns1.t1 (id INT)")
                self.assertTrue(conn_local.table_exists("t1", namespace=""))
                self.assertFalse(conn_local.table_exists("missing_ns.t1"))
                self.assertFalse(conn_local.view_exists("t1", namespace="missing_ns"))
            finally:
                cur.close()
        finally:
            conn_local.close()
            self.assertIsNone(conn_local._catalog)
            self.assertIsNone(conn_local._catalog_proxy)

        # S3 warehouse URL DOES get default AWS_REGION, and TimeoutProxy bypasses static catalog helpers
        conn_s3 = connect(
            catalog_type="sql",
            uri=f"sqlite:///{self.tmpdir}/s3_conn.db",
            warehouse="s3://my-bucket/warehouse",
            connect_timeout=5,
        )
        try:
            self.assertEqual(conn_s3.catalog_props.get(AWS_REGION), "us-east-1")
            self.assertEqual(conn_s3.catalog.namespace_to_string, conn_s3._catalog.namespace_to_string)
            self.assertEqual(conn_s3.catalog.purge_table, conn_s3._catalog.purge_table)
            self.assertFalse(hasattr(conn_s3.catalog.purge_table, "__wrapped__"))
            self.assertTrue(hasattr(conn_s3.catalog.load_table, "__wrapped__"))
        finally:
            conn_s3.close()

    def test_spark_ddl_create_ctas_rtas_and_drop_purge(self):
        # 1. CREATE TABLE ... USING iceberg + NOT NULL + COMMENT + PARTITIONED BY + LOCATION + TBLPROPERTIES
        loc_s1 = f"file://{self.tmpdir}/custom_s1"
        self.cursor.execute(
            f"""
            CREATE TABLE db.s1 (
                id BIGINT NOT NULL COMMENT 'unique id',
                data STRING,
                category STRING,
                ts TIMESTAMP_NTZ
            ) USING iceberg
            COMMENT 'table comment'
            PARTITIONED BY (bucket(16, id), days(ts), category)
            LOCATION '{loc_s1}'
            TBLPROPERTIES ('read.split.target-size'='268435456')
            """
        )
        tbl_s1 = self.catalog.load_table("db.s1")
        self.assertEqual(tbl_s1.location().rstrip("/"), loc_s1.rstrip("/"))
        self.assertEqual(tbl_s1.properties.get("comment"), "table comment")
        self.assertEqual(tbl_s1.properties.get("read.split.target-size"), "268435456")
        self.assertTrue(tbl_s1.schema().find_field("id").required)
        self.assertEqual(tbl_s1.schema().find_field("id").doc, "unique id")
        self.assertEqual(
            [type(pf.transform) for pf in tbl_s1.spec().fields],
            [BucketTransform, DayTransform, IdentityTransform],
        )

        # Second partitioned table with years / months / hours / truncate
        self.cursor.execute(
            """
            CREATE TABLE db.s2 (ts TIMESTAMP_NTZ, name STRING) USING iceberg
            PARTITIONED BY (years(ts), months(ts), hours(ts), truncate(4, name))
            """
        )
        self.assertEqual(
            [type(pf.transform) for pf in self.catalog.load_table("db.s2").spec().fields],
            [YearTransform, MonthTransform, HourTransform, TruncateTransform],
        )

        self.cursor.execute("INSERT INTO db.s1 VALUES (10, 'hello', 'cat_a', TIMESTAMP '2026-01-01 12:00:00')")
        self.cursor.execute("SELECT id, data, category FROM db.s1")
        self.assertEqual(self.cursor.fetchall(), [(10, "hello", "cat_a")])

        # 2. CREATE TABLE IF NOT EXISTS on existing table is a no-op
        self.cursor.execute("CREATE TABLE IF NOT EXISTS db.s1 (other INT)")
        self.assertIsNotNone(self.catalog.load_table("db.s1").schema().find_field("data"))

        # 3. CTAS with USING iceberg + PARTITIONED BY + TBLPROPERTIES
        self.cursor.execute(
            """
            CREATE TABLE db.ctas_p USING iceberg
            PARTITIONED BY (category)
            TBLPROPERTIES ('k'='v1')
            AS SELECT id, data, category FROM db.s1
            """
        )
        ctas_tbl = self.catalog.load_table("db.ctas_p")
        self.assertEqual(ctas_tbl.properties.get("k"), "v1")
        self.assertEqual([pf.name for pf in ctas_tbl.spec().fields], ["category"])
        self.cursor.execute("SELECT id, data, category FROM db.ctas_p")
        self.assertEqual(self.cursor.fetchall(), [(10, "hello", "cat_a")])

        # 4. CREATE TABLE IF NOT EXISTS ... AS SELECT must fast-exit without altering existing data
        self.cursor.execute(
            "CREATE TABLE IF NOT EXISTS db.ctas_p USING iceberg AS SELECT 999 AS id, 'bad' AS data, 'z' AS category"
        )
        self.cursor.execute("SELECT id FROM db.ctas_p")
        self.assertEqual(self.cursor.fetchall(), [(10,)])

        # 5. CREATE OR REPLACE TABLE ... USING iceberg changing partition spec + properties
        self.cursor.execute(
            """
            CREATE OR REPLACE TABLE db.ctas_p USING iceberg
            PARTITIONED BY (category, bucket(4, id))
            TBLPROPERTIES ('k'='v2')
            AS SELECT 20 AS id, 'updated' AS data, 'cat_b' AS category
            """
        )
        replaced_tbl = self.catalog.load_table("db.ctas_p")
        self.assertEqual(replaced_tbl.properties.get("k"), "v2")
        self.assertEqual(len(replaced_tbl.spec().fields), 2)
        self.cursor.execute("SELECT id, data, category FROM db.ctas_p")
        self.assertEqual(self.cursor.fetchall(), [(20, "updated", "cat_b")])

        # 6. DROP TABLE ... PURGE and DROP TABLE IF EXISTS ... PURGE
        self.cursor.execute("DROP TABLE db.ctas_p PURGE")
        self.assertFalse(self.catalog.table_exists("db.ctas_p"))
        self.cursor.execute("DROP TABLE IF EXISTS db.ctas_p PURGE")

    def test_spark_ddl_alter_table_evolution_end_to_end(self):
        self.cursor.execute(
            """
            CREATE TABLE db.evo (
                id INT NOT NULL,
                score FLOAT,
                amount DECIMAL(10, 2),
                data STRING,
                point STRUCT<x: INT, y: DOUBLE>
            )
            """
        )
        self.cursor.execute("INSERT INTO db.evo VALUES (1, 1.5, 12.34, 'hello', NULL)")

        # SET & UNSET TBLPROPERTIES (including comment)
        self.cursor.execute(
            "ALTER TABLE db.evo SET TBLPROPERTIES ('write.format.default'='parquet', 'comment'='evo doc')"
        )
        props = self.catalog.load_table("db.evo").properties
        self.assertEqual(props.get("write.format.default"), "parquet")
        self.assertEqual(props.get("comment"), "evo doc")

        self.cursor.execute("ALTER TABLE db.evo UNSET TBLPROPERTIES ('write.format.default')")
        self.cursor.execute("ALTER TABLE db.evo UNSET TBLPROPERTIES IF EXISTS ('comment')")
        props_after = self.catalog.load_table("db.evo").properties
        self.assertNotIn("write.format.default", props_after)
        self.assertNotIn("comment", props_after)

        # ADD COLUMNS (multiple), ADD COLUMN FIRST, ADD COLUMN AFTER
        self.cursor.execute("ALTER TABLE db.evo ADD COLUMNS (c1 STRING COMMENT 'doc1', c2 INT)")
        self.cursor.execute("ALTER TABLE db.evo ADD COLUMN c0 INT FIRST")
        self.cursor.execute("ALTER TABLE db.evo ADD COLUMN c_after BIGINT AFTER id")
        field_names = [f.name for f in self.catalog.load_table("db.evo").schema().fields]
        self.assertEqual(field_names[:3], ["c0", "id", "c_after"])
        self.assertEqual(self.catalog.load_table("db.evo").schema().find_field("c1").doc, "doc1")

        # RENAME COLUMN (top-level + nested struct field)
        self.cursor.execute("ALTER TABLE db.evo RENAME COLUMN data TO payload")
        self.cursor.execute("ALTER TABLE db.evo RENAME COLUMN point.x TO px")
        evo_schema = self.catalog.load_table("db.evo").schema()
        self.assertIsNotNone(evo_schema.find_field("payload"))
        self.assertIsNotNone(evo_schema.find_field("point.px"))

        # ALTER COLUMN TYPE widening (int->bigint, float->double, decimal precision), COMMENT, DROP/SET NOT NULL
        self.cursor.execute("ALTER TABLE db.evo ALTER COLUMN c2 TYPE BIGINT")
        self.cursor.execute("ALTER TABLE db.evo ALTER COLUMN score TYPE DOUBLE")
        self.cursor.execute("ALTER TABLE db.evo ALTER COLUMN amount TYPE DECIMAL(18, 2)")
        self.cursor.execute("ALTER TABLE db.evo ALTER COLUMN payload COMMENT 'payload doc'")
        self.cursor.execute("ALTER TABLE db.evo ALTER COLUMN id DROP NOT NULL")
        self.cursor.execute("ALTER TABLE db.evo ALTER COLUMN c0 SET NOT NULL")
        evo_schema = self.catalog.load_table("db.evo").schema()
        self.assertEqual(evo_schema.find_field("c2").field_type, LongType())
        self.assertEqual(evo_schema.find_field("score").field_type, DoubleType())
        self.assertEqual(evo_schema.find_field("amount").field_type, DecimalType(18, 2))
        self.assertEqual(evo_schema.find_field("payload").doc, "payload doc")
        self.assertFalse(evo_schema.find_field("id").required)
        self.assertTrue(evo_schema.find_field("c0").required)

        # Column reordering FIRST / AFTER (top-level & nested struct)
        self.cursor.execute("ALTER TABLE db.evo ALTER COLUMN payload FIRST")
        self.cursor.execute("ALTER TABLE db.evo ALTER COLUMN c1 AFTER id")
        names_reordered = [f.name for f in self.catalog.load_table("db.evo").schema().fields]
        self.assertEqual(names_reordered[0], "payload")
        self.assertEqual(names_reordered[names_reordered.index("id") + 1], "c1")

        self.cursor.execute("ALTER TABLE db.evo ALTER COLUMN point.px AFTER point.y")
        point_fields = [f.name for f in self.catalog.load_table("db.evo").schema().find_field("point").field_type.fields]
        self.assertEqual(point_fields, ["y", "px"])
        self.cursor.execute("ALTER TABLE db.evo ALTER COLUMN point.px FIRST")
        point_fields_first = [f.name for f in self.catalog.load_table("db.evo").schema().find_field("point").field_type.fields]
        self.assertEqual(point_fields_first, ["px", "y"])

        # CHANGE COLUMN (rename + type + comment + position)
        self.cursor.execute("ALTER TABLE db.evo CHANGE COLUMN c2 c2_new BIGINT COMMENT 'changed' AFTER c1")
        evo_schema = self.catalog.load_table("db.evo").schema()
        self.assertIsNotNone(evo_schema.find_field("c2_new"))
        self.assertEqual(evo_schema.find_field("c2_new").doc, "changed")
        names_after_change = [f.name for f in evo_schema.fields]
        self.assertEqual(names_after_change[names_after_change.index("c1") + 1], "c2_new")

        # DROP COLUMN (top-level, nested, DROP COLUMNS (...), multi-action DROP COLUMN)
        self.cursor.execute("ALTER TABLE db.evo DROP COLUMN c0")
        self.cursor.execute("ALTER TABLE db.evo DROP COLUMN point.px")
        self.cursor.execute("ALTER TABLE db.evo DROP COLUMNS (c1, c_after)")
        self.cursor.execute("ALTER TABLE db.evo DROP COLUMN score, DROP COLUMN amount")
        final_names = [f.name for f in self.catalog.load_table("db.evo").schema().fields]
        self.assertEqual(final_names, ["payload", "id", "c2_new", "point"])
        point_after_drop = [f.name for f in self.catalog.load_table("db.evo").schema().find_field("point").field_type.fields]
        self.assertEqual(point_after_drop, ["y"])

    # ── Replace table & view edge cases ──────────────────────────────────────

    def test_create_or_replace_same_location_schema_change_ctas(self):
        loc = f"file://{self.tmpdir}/same_loc_ctas"
        self.cursor.execute(f"CREATE TABLE db.sloc (id INT, a STRING) LOCATION '{loc}'")
        self.cursor.execute("INSERT INTO db.sloc VALUES (1, 'x')")
        self.cursor.execute(
            f"CREATE OR REPLACE TABLE db.sloc (id INT, a STRING, b INT) LOCATION '{loc}' AS SELECT 1, 'x', 2"
        )
        self.cursor.execute("SELECT id, a, b FROM db.sloc")
        self.assertEqual(self.cursor.fetchall(), [(1, "x", 2)])

    def test_create_or_replace_same_location_invalid_df_preserves_existing_table(self):
        loc = f"file://{self.tmpdir}/same_loc_df"
        self.cursor.execute(f"CREATE TABLE db.sloc_df (id INT, a STRING) LOCATION '{loc}'")
        self.cursor.execute("INSERT INTO db.sloc_df VALUES (1, 'precious')")
        with self.assertRaises(ValueError):
            self.cursor.execute(
                f"CREATE OR REPLACE TABLE db.sloc_df (id INT, a STRING, b INT NOT NULL) LOCATION '{loc}'",
                df=pd.DataFrame({"id": [1], "a": ["x"]}),
            )
        self.assertEqual(
            [f.name for f in self.catalog.load_table("db.sloc_df").schema().fields],
            ["id", "a"],
        )
        self.cursor.execute("SELECT id, a FROM db.sloc_df")
        self.assertEqual(self.cursor.fetchall(), [(1, "precious")])

    def test_create_view_preserves_time_and_uuid_casts(self):
        u_str = "550e8400-e29b-41d4-a716-446655440000"
        self.cursor.execute("CREATE TABLE db.vt (u STRING, tm STRING)")
        self.cursor.execute(f"INSERT INTO db.vt VALUES ('{u_str}', '12:30:00')")
        self.cursor.execute("CREATE VIEW db.v_casts AS SELECT CAST(u AS UUID) AS u_col, CAST(tm AS TIME) AS t_col FROM db.vt")
        self.cursor.execute("SELECT u_col, t_col FROM db.v_casts")
        self.assertEqual(self.cursor.fetchall(), [(UUID(u_str), datetime.time(12, 30, 0))])

    def test_create_view_uses_session_default_namespace(self):
        self.catalog.create_namespace("db_src")
        self.catalog.create_namespace("db_views")
        cur = self.make_cursor()
        try:
            cur.execute("CREATE TABLE db_src.s1 (id INT)")
            cur.execute("INSERT INTO db_src.s1 VALUES (42)")
            cur.execute("USE db_src")
            cur.execute("CREATE VIEW db_views.v1 AS SELECT id FROM s1")
            cur.execute("SELECT id FROM db_views.v1")
            self.assertEqual(cur.fetchall(), [(42,)])
        finally:
            cur.close()

    def test_create_or_replace_preserves_uuid_with_format_version_property(self):
        self.cursor.execute("CREATE TABLE db.fv_tbl (id INT) TBLPROPERTIES ('format-version'='2')")
        self.cursor.execute("INSERT INTO db.fv_tbl VALUES (1)")
        uuid_before = self.catalog.load_table("db.fv_tbl").metadata.table_uuid
        self.cursor.execute("CREATE OR REPLACE TABLE db.fv_tbl (id INT) TBLPROPERTIES ('format-version'='2') AS SELECT 2 AS id")
        self.assertEqual(self.catalog.load_table("db.fv_tbl").metadata.table_uuid, uuid_before)

        self.cursor.execute("ALTER TABLE db.fv_tbl SET TBLPROPERTIES ('catalog.custom.default'='1')")
        self.cursor.execute("CREATE OR REPLACE TABLE db.fv_tbl (id INT) AS SELECT 3 AS id")
        self.assertEqual(self.catalog.load_table("db.fv_tbl").metadata.table_uuid, uuid_before)

        self.cursor.execute(
            "CREATE OR REPLACE TABLE db.fv_tbl (id INT) TBLPROPERTIES ('catalog.custom.default'='2') AS SELECT 4 AS id"
        )
        self.assertEqual(self.catalog.load_table("db.fv_tbl").properties.get("catalog.custom.default"), "2")

    def test_connect_respects_s3_region_and_public_exports(self):
        conn = connect(
            catalog_type="sql",
            uri=f"sqlite:///{self.tmpdir}/s3_reg.db",
            warehouse="s3://bucket/wh",
            catalog_properties={S3_REGION: "ap-southeast-1"},
        )
        try:
            self.assertEqual(conn.catalog_props.get(S3_REGION), "ap-southeast-1")
            self.assertNotIn(AWS_REGION, conn.catalog_props)
        finally:
            conn.close()

    def test_create_view_properties_staging_purge_and_rowcount(self):
        self.cursor.execute("CREATE TABLE db.rc_t (id INT, name STRING)")
        self.cursor.execute("INSERT INTO db.rc_t VALUES (1, 'a'), (2, 'b')")
        self.assertEqual(self.cursor.rowcount, 2)

        self.cursor.execute("UPDATE db.rc_t SET name = 'x' WHERE id = 1")
        self.assertEqual(self.cursor.rowcount, 1)

        self.cursor.execute("CREATE VIEW db.v_props COMMENT 'vdoc' TBLPROPERTIES ('k'='v') AS SELECT id FROM db.rc_t")
        v_props = self.catalog.load_view("db.v_props").properties
        self.assertEqual(v_props.get("comment"), "vdoc")
        self.assertEqual(v_props.get("k"), "v")

        purge_calls = []
        orig_purge = self.catalog.purge_table

        def _spy_purge(ident):
            purge_calls.append(ident)
            return orig_purge(ident)

        with patch.object(self.catalog, "purge_table", side_effect=_spy_purge):
            self.cursor.execute("CREATE OR REPLACE TABLE db.rc_t (id INT, name STRING, extra INT) AS SELECT id, name, 1 FROM db.rc_t")
        self.assertTrue(any("__iceberg_backup_" in str(c) for c in purge_calls))

        self.cursor.execute("TRUNCATE TABLE db.rc_t")
        self.assertEqual(self.cursor.rowcount, -1)

    def test_create_table_as_values(self):
        self.cursor.execute("CREATE TABLE db.ctas_vals AS VALUES (1, 'a'), (2, 'b')")
        self.cursor.execute("SELECT * FROM db.ctas_vals ORDER BY 1")
        self.assertEqual(self.cursor.fetchall(), [(1, "a"), (2, "b")])

    def test_show_tables_in_nested_namespace(self):
        self.catalog.create_namespace(("ns1", "ns2"))
        self.cursor.execute("CREATE TABLE ns1.ns2.nested_t (id INT)")
        self.cursor.execute("SHOW TABLES IN ns1.ns2")
        self.assertEqual(self.cursor.fetchall(), [("nested_t", "ns1.ns2", "TABLE")])

    def test_create_or_replace_ctas_rowcount_on_schema_change(self):
        self.cursor.execute("CREATE TABLE db.rc_crt (id INT)")
        self.cursor.execute(
            "CREATE OR REPLACE TABLE db.rc_crt (id INT, extra STRING) "
            "AS SELECT 1 AS id, 'a' AS extra UNION ALL SELECT 2, 'b'"
        )
        self.assertEqual(self.cursor.rowcount, 2)

    def test_cursor_close_still_closes_query_engine_when_rollback_fails(self):
        cur = self.make_cursor()
        cur.begin()
        with patch.object(cur, "rollback", side_effect=RuntimeError("rollback boom")), patch.object(
            cur._query, "close", wraps=cur._query.close
        ) as close_spy:
            with self.assertRaises(RuntimeError):
                cur.close()
        self.assertEqual(close_spy.call_count, 1)

    def test_create_or_replace_preserves_uuid_between_plural_and_singular_partition_transforms(self):
        self.cursor.execute("CREATE TABLE db.p_uuid (ts TIMESTAMP_NTZ) PARTITIONED BY (days(ts))")
        uuid_before = self.catalog.load_table("db.p_uuid").metadata.table_uuid
        self.cursor.execute("CREATE OR REPLACE TABLE db.p_uuid (ts TIMESTAMP_NTZ) PARTITIONED BY (day(ts))")
        self.assertEqual(self.catalog.load_table("db.p_uuid").metadata.table_uuid, uuid_before)

    def test_connection_object_exists_case_insensitive_fallback(self):
        conn = connect(
            catalog_type="sql",
            uri=f"sqlite:///{self.tmpdir}/ci_fallback.db",
            warehouse=f"file://{self.tmpdir}/ci_wh",
            connect_timeout=0,
            lowercase_identifiers=False,
        )
        try:
            conn.catalog.create_namespace("db")
            cur = conn.cursor()
            try:
                cur.execute("CREATE TABLE db.lower_tbl (id INT)")
            finally:
                cur.close()
            self.assertTrue(conn.table_exists("DB.LOWER_TBL"))
            self.assertTrue(conn.table_exists("LOWER_TBL", namespace="DB"))
        finally:
            conn.close()

    def test_connection_and_cursor_context_managers(self):
        with connect(
            catalog_type="sql",
            uri=f"sqlite:///{self.tmpdir}/ctx_mgr.db",
            warehouse=f"file://{self.tmpdir}/ctx_wh",
            connect_timeout=0,
        ) as conn:
            conn.catalog.create_namespace("db")
            with conn.cursor() as cur:
                cur.execute("CREATE TABLE db.ctx_t (id INT)")
                cur.execute("INSERT INTO db.ctx_t VALUES (1)")
                cur.execute("SELECT id FROM db.ctx_t")
                self.assertEqual(cur.fetchall(), [(1,)])
            self.assertIsNone(cur._last_df)
        self.assertIsNone(conn._catalog)

    def test_failed_ctas_does_not_leave_orphaned_table(self):
        with self.assertRaises(ValueError):
            self.cursor.execute("CREATE TABLE db.orphan (id INT, name STRING) AS SELECT 1")
        self.assertFalse(self.catalog.table_exists("db.orphan"))

        with self.assertRaises(ValueError):
            self.cursor.execute(
                "CREATE TABLE db.orphan_df (id INT, name STRING NOT NULL)",
                df=pd.DataFrame({"id": [1]}),
            )
        self.assertFalse(self.catalog.table_exists("db.orphan_df"))

    def test_alter_table_rename_preserves_target_namespace_under_use(self):
        self.cursor.execute("CREATE DATABASE db_ren_a")
        self.cursor.execute("CREATE DATABASE db_ren_b")
        self.cursor.execute("CREATE TABLE db_ren_b.old_t (id INT)")
        self.cursor.execute("USE db_ren_a")
        self.cursor.execute("ALTER TABLE db_ren_b.old_t RENAME TO new_t")
        self.assertTrue(self.catalog.table_exists("db_ren_b.new_t"))
        self.assertFalse(self.catalog.table_exists("db_ren_a.new_t"))

    def test_connect_applies_default_aws_region_when_passed_as_none(self):
        conn = connect(
            catalog_type="sql",
            uri=f"sqlite:///{self.tmpdir}/none_reg.db",
            warehouse="s3://my-bucket/wh",
            catalog_properties={AWS_REGION: None},
        )
        try:
            self.assertEqual(conn.catalog_props.get(AWS_REGION), "us-east-1")
        finally:
            conn.close()

    def test_alter_table_drop_column_if_exists_and_add_column_if_not_exists(self):
        self.cursor.execute("CREATE TABLE db.alt_if (id INT)")
        self.cursor.execute("ALTER TABLE db.alt_if DROP COLUMN IF EXISTS missing_col")
        self.cursor.execute("ALTER TABLE db.alt_if ADD COLUMN IF NOT EXISTS id INT")
        self.assertEqual([f.name for f in self.catalog.load_table("db.alt_if").schema().fields], ["id"])

    def test_failed_multibatch_ctas_in_transaction_does_not_poison_commit(self):
        self.cursor.execute("CREATE TABLE db.good_t (id INT)")
        self.cursor.execute("INSERT INTO db.good_t VALUES (1)")
        self.cursor.begin()
        self.cursor.execute("INSERT INTO db.good_t VALUES (2)")
        with self.assertRaises(Exception):
            self.cursor.execute(
                "CREATE TABLE db.bad_ctas (id INT) AS "
                "SELECT CASE WHEN i = 9000 THEN 'bad' ELSE CAST(i AS VARCHAR) END AS v "
                "FROM range(9100) AS r(i)"
            )
        self.assertFalse(self.catalog.table_exists("db.bad_ctas"))
        self.cursor.commit()
        self.cursor.execute("SELECT id FROM db.good_t ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1,), (2,)])

    def test_alter_table_add_column_if_not_exists_with_position_is_noop(self):
        self.cursor.execute("CREATE TABLE db.alt_pos (id INT, a INT)")
        self.cursor.execute("ALTER TABLE db.alt_pos ADD COLUMN IF NOT EXISTS a INT FIRST")
        self.assertEqual([f.name for f in self.catalog.load_table("db.alt_pos").schema().fields], ["id", "a"])

    def test_ctas_from_pandas_dataframe_with_nanosecond_timestamps(self):
        df_ns = pd.DataFrame({"id": [1, 2], "ts": pd.to_datetime(["2024-01-01", "2024-01-02"])})
        self.cursor.execute("CREATE TABLE db.ctas_pd_ns", df=df_ns)
        self.cursor.execute("SELECT id FROM db.ctas_pd_ns ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1,), (2,)])

    def test_show_commands_respect_double_quoted_column_identifiers_in_where(self):
        self.cursor.execute("CREATE TABLE db.t_show (id INT)")
        self.cursor.execute('SHOW TABLES IN db WHERE "table_name" = \'t_show\'')
        self.assertEqual(self.cursor.fetchall(), [("t_show", "db", "TABLE")])
        self.cursor.execute('SHOW DATABASES WHERE "database" = \'db\'')
        self.assertEqual(self.cursor.fetchall(), [("db",)])

    def test_alter_table_if_exists_on_missing_table_is_noop(self):
        self.cursor.execute("ALTER TABLE IF EXISTS db.does_not_exist ADD COLUMN a INT")
        self.cursor.execute("ALTER TABLE IF EXISTS db.does_not_exist RENAME TO db.still_missing")
        self.assertFalse(self.catalog.table_exists("db.does_not_exist"))
        self.assertFalse(self.catalog.table_exists("db.still_missing"))

    def test_ctas_and_create_view_with_non_utc_session_timezone(self):
        self.cursor.execute("CREATE TABLE db.src_tz (id INT, ts TIMESTAMP)")
        self.cursor.execute("INSERT INTO db.src_tz VALUES (1, TIMESTAMP '2024-01-01 00:00:00+00:00')")
        self.cursor._query.conn.execute("SET TimeZone = 'America/New_York'")

        self.cursor.execute("CREATE TABLE db.ctas_tz AS SELECT * FROM db.src_tz")
        self.cursor.execute("CREATE VIEW db.v_tz AS SELECT * FROM db.src_tz")

        self.cursor.execute("SELECT id FROM db.ctas_tz")
        self.assertEqual(self.cursor.fetchall(), [(1,)])
        self.cursor.execute("SELECT id FROM db.v_tz")
        self.assertEqual(self.cursor.fetchall(), [(1,)])

    def test_ctas_with_leading_cte(self):
        self.cursor.execute("CREATE TABLE db.nums (id INT)")
        self.cursor.execute("INSERT INTO db.nums VALUES (1), (2)")
        self.cursor.execute("WITH c AS (SELECT id FROM db.nums) CREATE TABLE db.ctas_w AS SELECT * FROM c")
        self.cursor.execute("SELECT id FROM db.ctas_w ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1,), (2,)])

    def test_alter_table_add_if_not_exists_does_not_suppress_independent_alter_move(self):
        self.cursor.execute("CREATE TABLE db.alt_move (a INT, b INT, c INT)")
        self.cursor.execute("ALTER TABLE db.alt_move ADD COLUMN IF NOT EXISTS b INT, ALTER COLUMN b FIRST")
        self.assertEqual(
            [f.name for f in self.catalog.load_table("db.alt_move").schema().fields],
            ["b", "a", "c"],
        )

    def test_alter_table_rename_then_move_in_single_statement(self):
        self.cursor.execute("CREATE TABLE db.alt_rn (a INT, b INT, c INT)")
        self.cursor.execute("ALTER TABLE db.alt_rn RENAME COLUMN a TO a2, ALTER COLUMN a2 FIRST")
        self.assertEqual(
            [f.name for f in self.catalog.load_table("db.alt_rn").schema().fields],
            ["a2", "b", "c"],
        )

    def test_create_or_replace_table_clears_removed_properties_and_comment(self):
        self.cursor.execute("CREATE TABLE db.rep_props (id INT) COMMENT 'old_comment' TBLPROPERTIES ('owner'='alice')")
        self.cursor.execute("CREATE OR REPLACE TABLE db.rep_props (id INT)")
        props = self.catalog.load_table("db.rep_props").properties
        self.assertNotIn("comment", props)
        self.assertNotIn("owner", props)

    def test_alter_table_move_after_column_then_drop_that_column(self):
        self.cursor.execute("CREATE TABLE db.alt_mv_drop (a INT, b INT, c INT)")
        self.cursor.execute("ALTER TABLE db.alt_mv_drop ALTER COLUMN c AFTER a, DROP COLUMN a")
        self.assertEqual(
            [f.name for f in self.catalog.load_table("db.alt_mv_drop").schema().fields],
            ["c", "b"],
        )

    def test_create_or_replace_failed_ctas_preserves_existing_properties(self):
        self.cursor.execute(
            "CREATE TABLE db.rep_fail (id INT NOT NULL) COMMENT 'keep_doc' TBLPROPERTIES ('owner'='alice')"
        )
        self.cursor.execute("INSERT INTO db.rep_fail VALUES (1)")
        with self.assertRaises(Exception):
            self.cursor.execute("CREATE OR REPLACE TABLE db.rep_fail (id INT NOT NULL) AS SELECT CAST(NULL AS INT) AS id")
        props = self.catalog.load_table("db.rep_fail").properties
        self.assertEqual(props.get("comment"), "keep_doc")
        self.assertEqual(props.get("owner"), "alice")
        self.cursor.execute("SELECT id FROM db.rep_fail")
        self.assertEqual(self.cursor.fetchall(), [(1,)])

    def test_replace_table_via_staging_rename_fallback_partitioned_and_unpartitioned(self):
        self.cursor.execute("CREATE TABLE db.stg_fb (id INT, p STRING) PARTITIONED BY (p)")
        self.cursor.execute("INSERT INTO db.stg_fb VALUES (1, 'a')")
        with patch.object(self.catalog, "rename_table", side_effect=NotImplementedError("no rename")):
            self.cursor.execute(
                "CREATE OR REPLACE TABLE db.stg_fb (id INT, p STRING, extra STRING) "
                "PARTITIONED BY (p) AS SELECT id, p, 'x' FROM db.stg_fb"
            )
            self.cursor.execute("SELECT id, p, extra FROM db.stg_fb")
            self.assertEqual(self.cursor.fetchall(), [(1, "a", "x")])

            self.cursor.execute(
                "CREATE OR REPLACE TABLE db.stg_fb (id INT, p STRING) AS SELECT id, p FROM db.stg_fb"
            )
            self.cursor.execute("SELECT id, p FROM db.stg_fb")
            self.assertEqual(self.cursor.fetchall(), [(1, "a")])

    def test_alter_table_change_column_nested_struct_executes_via_cursor(self):
        self.cursor.execute("CREATE TABLE db.alt_ch_nested (id INT, s STRUCT<a: INT, b: STRING>)")
        self.cursor.execute("ALTER TABLE db.alt_ch_nested CHANGE COLUMN s.a a_new BIGINT AFTER s.b")
        s_field = self.catalog.load_table("db.alt_ch_nested").schema().find_field("s")
        self.assertEqual(
            [(f.name, str(f.field_type)) for f in s_field.field_type.fields],
            [("b", "string"), ("a_new", "long")],
        )

    def test_alter_table_multi_action_add_then_mutate_and_rename_then_readd(self):
        self.cursor.execute("CREATE TABLE db.alt_ra (id INT, a INT)")
        self.cursor.execute("ALTER TABLE db.alt_ra RENAME COLUMN a TO b, ADD COLUMN a STRING")
        self.assertEqual(
            [(f.name, str(f.field_type)) for f in self.catalog.load_table("db.alt_ra").schema().fields],
            [("id", "int"), ("b", "int"), ("a", "string")],
        )

        self.cursor.execute("CREATE TABLE db.alt_ar (id INT)")
        self.cursor.execute("ALTER TABLE db.alt_ar ADD COLUMN b INT, RENAME COLUMN b TO c")
        self.assertEqual(
            [f.name for f in self.catalog.load_table("db.alt_ar").schema().fields],
            ["id", "c"],
        )

        self.cursor.execute("CREATE TABLE db.alt_ac (id INT)")
        self.cursor.execute("ALTER TABLE db.alt_ac ADD COLUMN b INT, ALTER COLUMN b COMMENT 'added_doc'")
        b_field = self.catalog.load_table("db.alt_ac").schema().find_field("b")
        self.assertEqual(b_field.doc, "added_doc")

        self.cursor.execute("CREATE TABLE db.alt_ad (id INT)")
        self.cursor.execute("ALTER TABLE db.alt_ad ADD COLUMN b INT, DROP COLUMN b")
        self.assertEqual(
            [f.name for f in self.catalog.load_table("db.alt_ad").schema().fields],
            ["id"],
        )

    def test_alter_table_unset_tblproperties_if_exists_ignores_missing_keys(self):
        self.cursor.execute("CREATE TABLE db.alt_unset_ie (id INT) TBLPROPERTIES ('k1'='1', 'k2'='2')")
        self.cursor.execute("ALTER TABLE db.alt_unset_ie UNSET TBLPROPERTIES IF EXISTS ('missing_key', 'k2')")
        props = self.catalog.load_table("db.alt_unset_ie").properties
        self.assertNotIn("k2", props)
        self.assertEqual(props.get("k1"), "1")

    def test_create_or_replace_in_transaction_rollback_preserves_properties(self):
        self.cursor.execute("CREATE TABLE db.rep_txn_props (id INT, v STRING) TBLPROPERTIES ('k1'='v1')")
        self.cursor.execute("INSERT INTO db.rep_txn_props VALUES (1, 'orig')")
        self.cursor.begin()
        self.cursor.execute(
            "CREATE OR REPLACE TABLE db.rep_txn_props (id INT, v STRING) TBLPROPERTIES ('k2'='v2') AS SELECT 2, 'new'"
        )
        self.cursor.rollback()
        self.cursor.execute("SELECT id, v FROM db.rep_txn_props")
        self.assertEqual(self.cursor.fetchall(), [(1, "orig")])
        props = self.catalog.load_table("db.rep_txn_props").properties
        self.assertEqual(props.get("k1"), "v1")
        self.assertNotIn("k2", props)

    def test_three_part_default_catalog_prefix_and_ddl_replace_rollback(self):
        self.cursor.execute("CREATE TABLE default.db.cat3 (id INT, v STRING) TBLPROPERTIES ('k1'='v1')")
        self.cursor.execute("INSERT INTO default.db.cat3 VALUES (1, 'one')")
        self.cursor.execute("SELECT id, v FROM default.db.cat3")
        self.assertEqual(self.cursor.fetchall(), [(1, "one")])

        self.cursor.begin()
        self.cursor.execute("CREATE OR REPLACE TABLE default.db.cat3 (id INT, v STRING) TBLPROPERTIES ('k2'='v2')")
        self.cursor.rollback()
        self.cursor.execute("SELECT id, v FROM default.db.cat3")
        self.assertEqual(self.cursor.fetchall(), [(1, "one")])
        props = self.catalog.load_table("db.cat3").properties
        self.assertEqual(props.get("k1"), "v1")
        self.assertNotIn("k2", props)
        self.cursor.execute("DROP TABLE default.db.cat3")

    def test_repeated_create_or_replace_in_transaction_replaces_staged_properties(self):
        self.cursor.execute("CREATE TABLE db.rep_twice (id INT) TBLPROPERTIES ('k0'='v0')")
        self.cursor.execute("INSERT INTO db.rep_twice VALUES (1)")
        self.cursor.begin()
        self.cursor.execute(
            "CREATE OR REPLACE TABLE db.rep_twice (id INT) TBLPROPERTIES ('a'='1') AS SELECT 2 AS id"
        )
        self.cursor.execute(
            "CREATE OR REPLACE TABLE db.rep_twice (id INT) TBLPROPERTIES ('b'='2') AS SELECT 3 AS id"
        )
        self.cursor.commit()
        props = self.catalog.load_table("db.rep_twice").properties
        self.assertEqual(props.get("b"), "2")
        self.assertNotIn("a", props)
        self.assertNotIn("k0", props)

    def test_alter_table_update_then_drop_same_column_in_single_statement(self):
        self.cursor.execute("CREATE TABLE db.alt_ud (id INT, a INT)")
        self.cursor.execute("ALTER TABLE db.alt_ud ALTER COLUMN a COMMENT 'hi', DROP COLUMN a")
        self.assertEqual(
            [f.name for f in self.catalog.load_table("db.alt_ud").schema().fields],
            ["id"],
        )

    def test_alter_table_add_or_rename_then_change_column_after_new_col(self):
        with self.subTest("add_then_change_after_added"):
            self.cursor.execute("CREATE TABLE db.alt_chg_add (a INT, x INT)")
            self.cursor.execute("ALTER TABLE db.alt_chg_add ADD COLUMN b INT, CHANGE COLUMN a a_new BIGINT AFTER b")
            self.assertEqual(
                [(f.name, str(f.field_type)) for f in self.catalog.load_table("db.alt_chg_add").schema().fields],
                [("x", "int"), ("b", "int"), ("a_new", "long")],
            )
        with self.subTest("rename_then_change_after_renamed"):
            self.cursor.execute("CREATE TABLE db.alt_chg_ren (a INT, x INT)")
            self.cursor.execute("ALTER TABLE db.alt_chg_ren RENAME COLUMN x TO b, CHANGE COLUMN a a_new BIGINT AFTER b")
            self.assertEqual(
                [(f.name, str(f.field_type)) for f in self.catalog.load_table("db.alt_chg_ren").schema().fields],
                [("b", "int"), ("a_new", "long")],
            )

    def test_three_part_catalog_prefix_in_rename_show_use_and_table_exists(self):
        with self.subTest("alter_table_rename_to_with_catalog_prefix"):
            self.cursor.execute("CREATE TABLE db.ren_cat1 (id INT)")
            self.cursor.execute("ALTER TABLE default.db.ren_cat1 RENAME TO default.db.ren_cat2")
            self.assertTrue(self.catalog.table_exists("db.ren_cat2"))
            self.assertFalse(self.catalog.table_exists("db.ren_cat1"))

        with self.subTest("show_tables_in_catalog_prefixed_namespace"):
            self.cursor.execute("CREATE TABLE db.show_cat_tbl (id INT)")
            self.cursor.execute("SHOW TABLES IN default.db")
            names = [row[0] for row in self.cursor.fetchall()]
            self.assertIn("show_cat_tbl", names)

        with self.subTest("use_catalog_prefixed_namespace_then_create_table"):
            cur2 = self.make_cursor()
            try:
                cur2.execute("USE default.db")
                cur2.execute("CREATE TABLE t_use_cat (id INT)")
                self.assertTrue(self.catalog.table_exists("db.t_use_cat"))
            finally:
                cur2.close()

        with self.subTest("connection_table_exists_with_catalog_prefix"):
            conn = connect(
                catalog_type="sql",
                uri=f"sqlite:///{self.tmpdir}/cat_exists.db",
                warehouse=f"file://{self.tmpdir}/cat_exists_wh",
                connect_timeout=0,
            )
            try:
                conn.catalog.create_namespace("db")
                with conn.cursor() as c:
                    c.execute("CREATE TABLE db.cat_exists_tbl (id INT)")
                self.assertTrue(conn.table_exists("default.db.cat_exists_tbl"))
            finally:
                conn.close()

    def test_auto_commit_create_or_replace_syncs_properties_atomically(self):
        # Unpartitioned streaming path
        self.cursor.execute("CREATE TABLE db.rep_atom_unp (id INT NOT NULL, v INT) TBLPROPERTIES ('old'='1')")
        self.cursor.execute("INSERT INTO db.rep_atom_unp VALUES (1, 10)")

        with patch.object(self.catalog, "commit_table", wraps=self.catalog.commit_table) as commit_spy:
            self.cursor.execute(
                "CREATE OR REPLACE TABLE db.rep_atom_unp (id INT NOT NULL, v INT) TBLPROPERTIES ('new'='2') "
                "AS SELECT 2 AS id, 20 AS v"
            )
            self.assertEqual(commit_spy.call_count, 1)

        tbl = self.catalog.load_table("db.rep_atom_unp")
        self.assertEqual(tbl.properties.get("new"), "2")
        self.assertNotIn("old", tbl.properties)
        self.cursor.execute("SELECT id, v FROM db.rep_atom_unp")
        self.assertEqual(self.cursor.fetchall(), [(2, 20)])

        # Mid-stream NOT NULL failure on batch 2 must leave neither data nor properties altered
        orig_bs = self.cursor._query.batch_size
        self.cursor._query.batch_size = 1
        try:
            with self.assertRaises(ValueError):
                self.cursor.execute(
                    "CREATE OR REPLACE TABLE db.rep_atom_unp (id INT NOT NULL, v INT) TBLPROPERTIES ('bad'='9') "
                    "AS SELECT 3 AS id, 30 AS v UNION ALL SELECT CAST(NULL AS INT), 40"
                )
        finally:
            self.cursor._query.batch_size = orig_bs
        tbl_after_err = self.catalog.load_table("db.rep_atom_unp")
        self.assertEqual(tbl_after_err.properties.get("new"), "2")
        self.assertNotIn("bad", tbl_after_err.properties)
        self.cursor.execute("SELECT id, v FROM db.rep_atom_unp")
        self.assertEqual(self.cursor.fetchall(), [(2, 20)])

        # Partitioned staged auto-commit path
        self.cursor.execute(
            "CREATE TABLE db.rep_atom_part (id INT, p STRING) PARTITIONED BY (p) TBLPROPERTIES ('old'='1')"
        )
        self.cursor.execute("INSERT INTO db.rep_atom_part VALUES (1, 'a')")
        with patch.object(self.catalog, "commit_table", wraps=self.catalog.commit_table) as commit_spy:
            self.cursor.execute(
                "CREATE OR REPLACE TABLE db.rep_atom_part (id INT, p STRING) PARTITIONED BY (p) "
                "TBLPROPERTIES ('new'='2') AS SELECT 2 AS id, 'b' AS p"
            )
            self.assertEqual(commit_spy.call_count, 1)
        part_tbl = self.catalog.load_table("db.rep_atom_part")
        self.assertEqual(part_tbl.properties.get("new"), "2")
        self.assertNotIn("old", part_tbl.properties)
        self.cursor.execute("SELECT id, p FROM db.rep_atom_part")
        self.assertEqual(self.cursor.fetchall(), [(2, "b")])

    def test_partitioned_ctas_and_staging_fallback_chunked_within_threshold(self):
        cur = self.make_cursor(flush_threshold_bytes=1)
        orig_q_bs = cur._query.batch_size
        orig_ddl_bs = cur._ddl._batch_size
        cur._query.batch_size = 2
        cur._ddl._batch_size = 2
        try:
            cur.execute("CREATE TABLE db.part_src (id INT, p STRING)")
            cur.execute("INSERT INTO db.part_src VALUES (1, 'a'), (2, 'b'), (3, 'a'), (4, 'b'), (5, 'c')")

            # Mismatched existing schema routes CREATE OR REPLACE through _replace_table_via_staging -> _append_reader_chunked
            cur.execute("CREATE TABLE db.part_ctas (id INT, p STRING, old_col INT)")
            with patch.object(self.catalog, "commit_table", wraps=self.catalog.commit_table) as commit_spy:
                cur.execute(
                    "CREATE OR REPLACE TABLE db.part_ctas (id INT, p STRING) PARTITIONED BY (p) "
                    "AS SELECT id, p FROM db.part_src"
                )
                self.assertEqual(commit_spy.call_count, 1)

            ctas_tbl = self.catalog.load_table("db.part_ctas")
            self.assertGreaterEqual(len(ctas_tbl.metadata.snapshots), 2)
            cur.execute("SELECT id, p FROM db.part_ctas ORDER BY id")
            self.assertEqual(cur.fetchall(), [(1, "a"), (2, "b"), (3, "a"), (4, "b"), (5, "c")])

            # Partitioned staging fallback when rename_table raises NotImplementedError (2 atomic transactions: stage + final)
            with patch.object(self.catalog, "rename_table", side_effect=NotImplementedError("no rename")):
                with patch.object(self.catalog, "commit_table", wraps=self.catalog.commit_table) as commit_spy:
                    cur.execute(
                        "CREATE OR REPLACE TABLE db.part_ctas (id INT, p STRING, tag STRING) PARTITIONED BY (p) "
                        "TBLPROPERTIES ('replaced'='1') AS SELECT id * 10 AS id, p, 'x' AS tag FROM db.part_src"
                    )
                    self.assertEqual(commit_spy.call_count, 2)
            replaced = self.catalog.load_table("db.part_ctas")
            self.assertEqual(replaced.properties.get("replaced"), "1")
            self.assertGreaterEqual(len(replaced.metadata.snapshots), 2)
            cur.execute("SELECT id, p, tag FROM db.part_ctas ORDER BY id")
            self.assertEqual(
                cur.fetchall(),
                [(10, "a", "x"), (20, "b", "x"), (30, "a", "x"), (40, "b", "x"), (50, "c", "x")],
            )
        finally:
            cur._query.batch_size = orig_q_bs
            cur._ddl._batch_size = orig_ddl_bs
            cur.close()

    def test_mixed_case_namespace_leaf_lowercase_fallback_and_fixed_end_to_end(self):
        mixed_cat = ViewCapableSqlCatalog(
            "default",
            uri=f"sqlite:///{self.tmpdir}/mixed_ns.db",
            warehouse=f"file://{self.tmpdir}/mixed_ns_wh",
        )
        conn = connect(
            catalog_type="sql",
            uri=f"sqlite:///{self.tmpdir}/mixed_ns.db",
            warehouse=f"file://{self.tmpdir}/mixed_ns_wh",
            lowercase_identifiers=False,
            connect_timeout=0,
        )
        try:
            with patch("engines.iceberg.client.load_catalog", return_value=mixed_cat):
                conn.catalog.create_namespace("MixedNS")
            with conn.cursor() as cur:
                cur.execute("CREATE TABLE `MixedNS`.my_tbl (id INT, b FIXED(4))")
                cur.execute("INSERT INTO `MixedNS`.my_tbl VALUES (1, X'01020304')")
                cur.execute("CREATE VIEW `MixedNS`.my_view AS SELECT id, b FROM `MixedNS`.my_tbl")

                cur.execute("SELECT id, b FROM `MixedNS`.MY_TBL")
                self.assertEqual(cur.fetchall(), [(1, b"\x01\x02\x03\x04")])

                cur.execute("SELECT id FROM `MixedNS`.MY_VIEW")
                self.assertEqual(cur.fetchall(), [(1,)])

                cur.execute("USE `MixedNS`")
                cur.execute("SELECT id FROM MY_TBL")
                self.assertEqual(cur.fetchall(), [(1,)])
                cur.execute("SELECT id FROM MY_VIEW")
                self.assertEqual(cur.fetchall(), [(1,)])

            self.assertTrue(conn.table_exists("MixedNS.MY_TBL"))
            self.assertTrue(conn.table_exists("MY_TBL", namespace="MixedNS"))
            self.assertTrue(conn.view_exists("MixedNS.MY_VIEW"))
            self.assertTrue(conn.view_exists("MY_VIEW", namespace="MixedNS"))
        finally:
            conn.close()

    def test_alter_table_unset_then_set_same_property_preserves_set_value(self):
        with self.subTest("unset_then_set"):
            self.cursor.execute("CREATE TABLE db.alt_prop1 (id INT) TBLPROPERTIES ('k' = '1')")
            self.cursor.execute("ALTER TABLE db.alt_prop1 UNSET TBLPROPERTIES ('k'), SET TBLPROPERTIES ('k' = '2')")
            self.assertEqual(self.catalog.load_table("db.alt_prop1").properties.get("k"), "2")

        with self.subTest("unset_if_exists_then_set"):
            self.cursor.execute("CREATE TABLE db.alt_prop2 (id INT)")
            self.cursor.execute(
                "ALTER TABLE db.alt_prop2 UNSET TBLPROPERTIES IF EXISTS ('k'), SET TBLPROPERTIES ('k' = '2')"
            )
            self.assertEqual(self.catalog.load_table("db.alt_prop2").properties.get("k"), "2")

    def test_create_view_in_other_namespace_without_default_namespace_is_queryable(self):
        self.cursor.execute("CREATE TABLE db.base_t (id INT)")
        self.cursor.execute("INSERT INTO db.base_t VALUES (1), (2)")
        self.catalog.create_namespace("db2")
        self.cursor.execute("CREATE VIEW db2.v_cross AS SELECT id FROM base_t")
        self.cursor.execute("SELECT id FROM db2.v_cross ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1,), (2,)])

    def test_connection_table_exists_continues_case_fallback_on_no_such_namespace(self):
        self.cursor.execute("CREATE TABLE db.case_tbl (id INT)")
        orig_exists = self.catalog.table_exists

        def _strict_exists(ident):
            s = ident if isinstance(ident, str) else ".".join(ident)
            if s.startswith("DB."):
                raise NoSuchNamespaceError("DB")
            return orig_exists(ident)

        conn = IcebergConnection("sql", connect_timeout=0, lowercase_identifiers=False)
        conn._catalog = self.catalog
        conn._catalog_proxy = self.catalog
        with patch.object(self.catalog, "table_exists", side_effect=_strict_exists):
            self.assertTrue(conn.table_exists("DB.CASE_TBL"))

    def test_duckdb_threads_validation_and_plumbing(self):
        from engines.iceberg.client import IcebergCursor
        from engines.iceberg.dialect import Iceberg
        from engines.iceberg.query import DuckDBQueryEngine

        for bad_val in (True, False, 0, -1, "2"):
            with self.subTest(bad_val=bad_val):
                with self.assertRaises(ValueError):
                    DuckDBQueryEngine(self.catalog, Iceberg, duckdb_threads=bad_val)
                with self.assertRaises(ValueError):
                    IcebergCursor(self.catalog, flush_threshold_bytes=1024, duckdb_threads=bad_val)
                with self.assertRaises(ValueError):
                    IcebergConnection("sql", connect_timeout=0, duckdb_threads=bad_val)
                with self.assertRaises(ValueError):
                    connect("sql", uri=self.catalog.properties["uri"], warehouse=self.catalog.properties["warehouse"], duckdb_threads=bad_val)

        conn = connect(
            "sql",
            uri=self.catalog.properties["uri"],
            warehouse=self.catalog.properties["warehouse"],
            duckdb_threads=2,
        )
        try:
            cur_default = conn.cursor()
            try:
                cur_default.execute("SELECT current_setting('threads')")
                self.assertEqual(int(cur_default.fetchone()[0]), 2)
            finally:
                cur_default.close()

            cur_override = conn.cursor(duckdb_threads=1)
            try:
                cur_override.execute("SELECT current_setting('threads')")
                self.assertEqual(int(cur_override.fetchone()[0]), 1)
            finally:
                cur_override.close()

            with self.assertRaises(ValueError):
                conn.cursor(duckdb_threads=0)
        finally:
            conn.close()

    def test_replace_table_same_location_spills_to_ipc_when_exceeding_flush_threshold(self):
        same_loc = f"{self.tmpdir}/same_loc_spill"
        self.cursor.execute("CREATE TABLE db.src_spill (id INT, grp STRING, val STRING)")
        self.cursor.execute(
            "INSERT INTO db.src_spill SELECT CAST(i AS INT), CASE WHEN i % 2 = 0 THEN 'e' ELSE 'o' END, "
            "REPEAT('x', 40) FROM range(30) AS r(i)"
        )

        low_cur = self.make_cursor(flush_threshold_bytes=128)
        low_cur._query.batch_size = 5
        try:
            with self.subTest("unpartitioned_same_location_ipc_spill"):
                low_cur.execute(f"CREATE TABLE db.rep_unpart (id INT, grp STRING, val STRING) LOCATION '{same_loc}_u'")
                low_cur.execute(
                    f"CREATE OR REPLACE TABLE db.rep_unpart (id INT, grp STRING, val STRING) "
                    f"LOCATION '{same_loc}_u' AS SELECT id, grp, val FROM db.src_spill"
                )
                low_cur.execute("SELECT COUNT(*), MIN(id), MAX(id) FROM db.rep_unpart")
                self.assertEqual(low_cur.fetchall(), [(30, 0, 29)])

            with self.subTest("partitioned_same_location_ipc_spill"):
                low_cur.execute(
                    f"CREATE TABLE db.rep_part (id INT, grp STRING, val STRING) "
                    f"PARTITIONED BY (grp) LOCATION '{same_loc}_p'"
                )
                low_cur.execute(
                    f"CREATE OR REPLACE TABLE db.rep_part (id INT, grp STRING, val STRING) "
                    f"PARTITIONED BY (grp) LOCATION '{same_loc}_p' AS SELECT id, grp, val FROM db.src_spill"
                )
                low_cur.execute("SELECT COUNT(*), MIN(id), MAX(id) FROM db.rep_part")
                self.assertEqual(low_cur.fetchall(), [(30, 0, 29)])
        finally:
            low_cur.close()

    def test_truncate_table_partition_does_not_wipe_other_partitions(self):
        self.cursor.execute("CREATE TABLE db.trunc_part (id INT, p INT) PARTITIONED BY (p)")
        self.cursor.execute("INSERT INTO db.trunc_part VALUES (1, 1), (2, 2)")
        self.cursor.execute("TRUNCATE TABLE db.trunc_part PARTITION (p = 1)")
        self.cursor.execute("SELECT id, p FROM db.trunc_part ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(2, 2)])

    def test_truncate_table_multiple_tables_does_not_silently_skip_second_table(self):
        self.cursor.execute("CREATE TABLE db.tr_multi_1 (id INT)")
        self.cursor.execute("CREATE TABLE db.tr_multi_2 (id INT)")
        self.cursor.execute("INSERT INTO db.tr_multi_1 VALUES (1)")
        self.cursor.execute("INSERT INTO db.tr_multi_2 VALUES (2)")
        self.cursor.execute("TRUNCATE TABLE db.tr_multi_1, db.tr_multi_2")
        self.cursor.execute("SELECT COUNT(*) FROM db.tr_multi_1")
        self.assertEqual(self.cursor.fetchone()[0], 0)
        self.cursor.execute("SELECT COUNT(*) FROM db.tr_multi_2")
        self.assertEqual(self.cursor.fetchone()[0], 0)

    def test_alter_table_drop_and_readd_column_with_position_does_not_crash(self):
        with self.subTest("drop_then_add_first"):
            self.cursor.execute("CREATE TABLE db.alt_readd_1 (id INT, a INT, b INT)")
            self.cursor.execute("ALTER TABLE db.alt_readd_1 DROP COLUMN a, ADD COLUMN a STRING FIRST")
            fields = [(f.name, str(f.field_type)) for f in self.catalog.load_table("db.alt_readd_1").schema().fields]
            self.assertEqual(fields, [("a", "string"), ("id", "int"), ("b", "int")])

        with self.subTest("drop_then_add_after"):
            self.cursor.execute("CREATE TABLE db.alt_readd_2 (id INT, a INT, b INT)")
            self.cursor.execute("ALTER TABLE db.alt_readd_2 DROP COLUMN a, ADD COLUMN a STRING AFTER b")
            fields = [(f.name, str(f.field_type)) for f in self.catalog.load_table("db.alt_readd_2").schema().fields]
            self.assertEqual(fields, [("id", "int"), ("b", "int"), ("a", "string")])

    def test_alter_table_change_and_modify_complex_column_without_type_change(self):
        with self.subTest("change_column_rename_struct"):
            self.cursor.execute("CREATE TABLE db.alt_cplx_1 (id INT, s STRUCT<x: INT>)")
            self.cursor.execute("ALTER TABLE db.alt_cplx_1 CHANGE COLUMN s s2 STRUCT<x: INT>")
            names = [f.name for f in self.catalog.load_table("db.alt_cplx_1").schema().fields]
            self.assertEqual(names, ["id", "s2"])

        with self.subTest("modify_column_comment_array"):
            self.cursor.execute("CREATE TABLE db.alt_cplx_2 (id INT, arr ARRAY<INT>)")
            self.cursor.execute("ALTER TABLE db.alt_cplx_2 MODIFY COLUMN arr ARRAY<INT> COMMENT 'items'")
            arr_field = self.catalog.load_table("db.alt_cplx_2").schema().find_field("arr")
            self.assertEqual(arr_field.doc, "items")

    def test_flush_threshold_bytes_validation_and_create_if_not_exists_case_fallback(self):
        from engines.iceberg.client import IcebergCursor
        from engines.iceberg.transaction import WAPTransactionManager

        for bad_val in (-1, True, False, "10", 1.5):
            with self.subTest(bad_val=bad_val):
                with self.assertRaises(ValueError):
                    IcebergCursor(self.catalog, flush_threshold_bytes=bad_val)
                with self.assertRaises(ValueError):
                    WAPTransactionManager(lambda n, r=False: self.catalog.load_table(n), flush_threshold_bytes=bad_val)
                with IcebergConnection("sql", {"uri": f"sqlite:///{self.tmpdir}/cat.db"}) as conn_local:
                    with self.assertRaises(ValueError):
                        conn_local.cursor(flush_threshold_bytes=bad_val)

        zero_cur = self.make_cursor(flush_threshold_bytes=0)
        try:
            self.assertEqual(zero_cur.flush_threshold_bytes, 0)
        finally:
            zero_cur.close()

        self.catalog.create_namespace("MixedCaseNS")
        cur = IcebergCursor(self.catalog, flush_threshold_bytes=128 * 1024 * 1024, lowercase_identifiers=False)
        try:
            cur.execute("CREATE TABLE MixedCaseNS.mixed_t (id INT)")
            cur.execute("INSERT INTO MixedCaseNS.mixed_t VALUES (42)")
            # Existing mixed-case namespace + lowercase leaf should be found by MixedCaseNS.MIXED_T
            cur.execute("CREATE TABLE IF NOT EXISTS MixedCaseNS.MIXED_T AS SELECT 999 AS id")
            cur.execute("SELECT id FROM MixedCaseNS.mixed_t")
            self.assertEqual(cur.fetchall(), [(42,)])

            if isinstance(self.catalog, ViewCapableSqlCatalog):
                cur.execute("CREATE VIEW MixedCaseNS.mixed_v AS SELECT 1 AS v")
                cur.execute("CREATE VIEW IF NOT EXISTS MixedCaseNS.MIXED_V AS SELECT 2 AS v")
                cur.execute("SELECT v FROM MixedCaseNS.mixed_v")
                self.assertEqual(cur.fetchall(), [(1,)])
        finally:
            cur.close()

    def test_connect_with_type_in_catalog_properties_does_not_raise_typeerror(self):
        conn = connect(
            catalog_type="sql",
            uri=f"sqlite:///{self.tmpdir}/cat_props.db",
            warehouse=f"file://{self.tmpdir}/wh_props",
            catalog_properties={"type": "sql"},
        )
        try:
            cat = conn.catalog
            self.assertIsNotNone(cat)
        finally:
            conn.close()

    def test_default_namespace_normalized_when_lowercase_identifiers_enabled(self):
        self.catalog.create_namespace("mydb")
        self.cursor.execute("CREATE TABLE mydb.existing_t (id INT)")

        with self.subTest("cursor_ddl_dml"):
            cur = self.make_cursor(lowercase_identifiers=True, default_namespace="MyDB")
            try:
                cur.execute("CREATE TABLE t1 (id INT)")
                cur.execute("INSERT INTO t1 VALUES (1)")
                cur.execute("SELECT id FROM t1")
                self.assertEqual(cur.fetchall(), [(1,)])
            finally:
                cur.close()

        with self.subTest("connection_table_exists"):
            conn = connect(
                catalog_type="sql",
                uri=f"sqlite:///{self.tmpdir}/catalog.db",
                warehouse=f"file://{self.tmpdir}/warehouse",
                lowercase_identifiers=True,
                default_namespace="MyDB",
            )
            try:
                self.assertTrue(conn.table_exists("existing_t"))
            finally:
                conn.close()

    def test_default_namespace_strips_catalog_prefix(self):
        cur = self.make_cursor(default_namespace="default.db")
        try:
            cur.execute("CREATE TABLE pref_t (id INT)")
            cur.execute("INSERT INTO pref_t VALUES (7)")
            cur.execute("SELECT id FROM pref_t")
            self.assertEqual(cur.fetchall(), [(7,)])
        finally:
            cur.close()

    def test_alter_table_multiple_nullability_updates_same_column(self):
        with self.subTest("set_then_drop_not_null"):
            self.cursor.execute("CREATE TABLE db.alt_null1 (id INT, c INT)")
            self.cursor.execute(
                "ALTER TABLE db.alt_null1 ALTER COLUMN c SET NOT NULL, ALTER COLUMN c DROP NOT NULL"
            )
            self.assertFalse(self.catalog.load_table("db.alt_null1").schema().find_field("c").required)

        with self.subTest("drop_then_set_not_null"):
            self.cursor.execute("CREATE TABLE db.alt_null2 (id INT, c INT NOT NULL)")
            self.cursor.execute(
                "ALTER TABLE db.alt_null2 ALTER COLUMN c DROP NOT NULL, ALTER COLUMN c SET NOT NULL"
            )
            self.assertTrue(self.catalog.load_table("db.alt_null2").schema().find_field("c").required)

    def test_create_or_replace_table_schema_change_with_case_fallback_name(self):
        self.cursor.execute("CREATE TABLE db.case_tbl (id INT)")
        self.cursor.execute("INSERT INTO db.case_tbl VALUES (1)")

        self.cursor.execute("CREATE OR REPLACE TABLE db.CASE_TBL (id BIGINT)")
        self.cursor.execute("SELECT * FROM db.CASE_TBL")
        self.assertEqual(self.cursor.fetchall(), [])

    def test_create_and_drop_database_strip_catalog_prefix(self):
        with self.subTest("create_database"):
            self.cursor.execute("CREATE DATABASE default.db2")
            self.assertTrue(self.catalog.namespace_exists(("db2",)))
            self.assertFalse(self.catalog.namespace_exists(("default", "db2")))

        with self.subTest("drop_database"):
            self.catalog.create_namespace("db3")
            self.cursor.execute("DROP DATABASE default.db3")
            self.assertFalse(self.catalog.namespace_exists(("db3",)))

    def test_create_or_replace_table_explicit_location_rename_not_implemented_purges_staging_first(self):
        self.cursor.execute("CREATE TABLE db.rep_loc (id INT)")
        self.cursor.execute("INSERT INTO db.rep_loc VALUES (1)")
        new_loc = f"file://{self.tmpdir}/warehouse/db/rep_loc_explicit"

        events = []
        orig_create = self.catalog.create_table
        orig_purge = self.catalog.purge_table

        def track_create(ident, *args, **kwargs):
            events.append(("create", str(ident), kwargs.get("location")))
            return orig_create(ident, *args, **kwargs)

        def track_purge(ident, *args, **kwargs):
            events.append(("purge", str(ident)))
            return orig_purge(ident, *args, **kwargs)

        with (
            patch.object(self.catalog, "rename_table", side_effect=NotImplementedError("no rename")),
            patch.object(self.catalog, "create_table", side_effect=track_create),
            patch.object(self.catalog, "purge_table", side_effect=track_purge),
        ):
            self.cursor.execute(
                f"CREATE OR REPLACE TABLE db.rep_loc (id BIGINT) LOCATION '{new_loc}' AS SELECT 42 AS id UNION ALL SELECT 43 AS id"
            )

        purge_stage_idx = next(i for i, e in enumerate(events) if e[0] == "purge" and "__iceberg_stage_" in e[1])
        create_new_idx = next(i for i, e in enumerate(events) if e[0] == "create" and e[1] == "db.rep_loc")
        self.assertLess(purge_stage_idx, create_new_idx)
        self.cursor.execute("SELECT id FROM db.rep_loc ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(42,), (43,)])

    def test_create_view_referencing_table_in_hyphenated_namespace(self):
        self.cursor.execute("CREATE DATABASE `my-db`")
        self.cursor.execute("CREATE TABLE `my-db`.t (id INT)")
        self.cursor.execute("INSERT INTO `my-db`.t VALUES (1)")
        self.cursor.execute("CREATE VIEW db.v AS SELECT id FROM t")
        self.cursor.execute("SELECT * FROM db.v")
        self.assertEqual(self.cursor.fetchall(), [(1,)])

    def test_execute_tokenizes_once_and_resolves_dml_target_once(self):
        import sqlglot
        import engines.iceberg.parser as parser_mod

        self.cursor.execute("CREATE TABLE db.opt_cnt (id INT, v INT)")
        self.cursor.execute("INSERT INTO db.opt_cnt VALUES (1, 10), (2, 20)")

        for label, sql in [
            ("select", "SELECT id, v FROM db.opt_cnt ORDER BY id"),
            ("update", "UPDATE db.opt_cnt SET v = v + 1 WHERE id = 1"),
            ("delete", "DELETE FROM db.opt_cnt WHERE id = 2"),
            ("merge", "MERGE INTO db.opt_cnt t USING (SELECT 1 AS id, 99 AS v) s ON t.id = s.id WHEN MATCHED THEN UPDATE SET v = s.v"),
        ]:
            with self.subTest(stmt=label):
                tok_calls = 0
                orig_tok = sqlglot.tokenize

                def _spy_tok(*args, **kwargs):
                    nonlocal tok_calls
                    tok_calls += 1
                    return orig_tok(*args, **kwargs)

                cat_load_calls = 0
                orig_cat_load = self.catalog.load_table

                def _spy_cat_load(ident, *args, **kwargs):
                    nonlocal cat_load_calls
                    if str(ident).endswith("opt_cnt"):
                        cat_load_calls += 1
                    return orig_cat_load(ident, *args, **kwargs)

                with (
                    patch.object(parser_mod, "tokenize", side_effect=_spy_tok),
                    patch("engines.iceberg.client.tokenize", side_effect=_spy_tok),
                    patch.object(self.catalog, "load_table", side_effect=_spy_cat_load),
                ):
                    if label in ("update", "delete", "merge"):
                        dml_method = f"execute_{label}"
                        with patch.object(
                            self.cursor._dml, dml_method, wraps=getattr(self.cursor._dml, dml_method)
                        ) as spy_dml:
                            self.cursor.execute(sql)
                            self.assertIsNotNone(spy_dml.call_args.kwargs.get("target_table"))
                            self.assertIsNotNone(spy_dml.call_args.kwargs.get("iceberg_tbl"))
                    else:
                        self.cursor.execute(sql)

                self.assertEqual(tok_calls, 2)
                self.assertEqual(cat_load_calls, 1)

    def test_create_or_replace_view_prefers_atomic_replace_view(self):
        self.cursor.execute("CREATE TABLE db.v_at_src (id INT, v STRING)")
        self.cursor.execute("INSERT INTO db.v_at_src VALUES (1, 'old')")
        self.cursor.execute("CREATE VIEW db.v_at AS SELECT id, v FROM db.v_at_src")

        replace_calls = []

        def _pure_atomic_replace(identifier, schema, view_version, properties=None):
            replace_calls.append(identifier)
            parts = self.catalog._norm_ident(identifier)
            self.catalog._views.pop(parts, None)
            return self.catalog.create_view(identifier, schema, view_version, properties=properties or {})

        with (
            patch.object(self.catalog, "replace_view", create=True, side_effect=_pure_atomic_replace),
            patch.object(self.catalog, "drop_view", side_effect=AssertionError("drop_view should not be called")),
        ):
            self.cursor.execute("CREATE OR REPLACE VIEW db.v_at AS SELECT id, 'new' AS v FROM db.v_at_src")

        self.assertEqual(len(replace_calls), 1)
        self.cursor.execute("SELECT id, v FROM db.v_at")
        self.assertEqual(self.cursor.fetchall(), [(1, "new")])

        with patch.object(self.catalog, "replace_view", create=True, side_effect=NotImplementedError("unsupported")):
            self.cursor.execute("CREATE OR REPLACE VIEW db.v_at AS SELECT id, 'fallback' AS v FROM db.v_at_src")
        self.cursor.execute("SELECT id, v FROM db.v_at")
        self.assertEqual(self.cursor.fetchall(), [(1, "fallback")])

    def test_self_referencing_ctas_replace_spills_when_exceeding_flush_threshold(self):
        self.cursor.execute("CREATE TABLE db.self_rep (id INT, payload STRING)")
        self.cursor.execute(
            "INSERT INTO db.self_rep SELECT CAST(i AS INT), REPEAT('p', 40) FROM range(30) AS r(i)"
        )

        low_cur = self.make_cursor(flush_threshold_bytes=128)
        low_cur._query.batch_size = 5
        try:
            # Populate query engine cache so replace path sees cached self-reference
            low_cur.execute("SELECT COUNT(*) FROM db.self_rep")
            self.assertEqual(low_cur.fetchone()[0], 30)
            low_cur.execute(
                "CREATE OR REPLACE TABLE db.self_rep AS SELECT id, payload FROM db.self_rep WHERE id >= 10"
            )
            low_cur.execute("SELECT COUNT(*), MIN(id), MAX(id) FROM db.self_rep")
            self.assertEqual(low_cur.fetchall(), [(20, 10, 29)])
        finally:
            low_cur.close()

    def test_create_or_replace_view_case_fallback_replaces_existing_view(self):
        self.cursor.execute("CREATE TABLE db.vs (id INT)")
        self.cursor.execute("INSERT INTO db.vs VALUES (1)")
        self.cursor.execute("CREATE VIEW db.my_v AS SELECT id FROM db.vs")
        self.cursor.execute("CREATE OR REPLACE VIEW db.MY_V AS SELECT id + 10 AS id FROM db.vs")
        self.assertEqual(len(self.catalog.list_views("db")), 1)
        self.cursor.execute("SELECT id FROM db.MY_V")
        self.assertEqual(self.cursor.fetchall(), [(11,)])

    def test_alter_table_rename_with_case_fallback(self):
        self.cursor.execute("CREATE TABLE db.low_t (id INT)")
        self.cursor.execute("ALTER TABLE db.LOW_T RENAME TO db.low_t2")
        self.assertTrue(self.catalog.table_exists("db.low_t2"))
        self.assertFalse(self.catalog.table_exists("db.low_t"))

    def test_alter_table_multi_clause_add_and_rename_with_case_fallback(self):
        self.cursor.execute("CREATE TABLE db.low_both (id INT)")
        self.cursor.execute("ALTER TABLE db.LOW_BOTH ADD COLUMN x INT, RENAME TO db.low_both2")
        self.assertTrue(self.catalog.table_exists("db.low_both2"))
        self.assertFalse(self.catalog.table_exists("db.low_both"))
        self.assertEqual(
            [f.name for f in self.catalog.load_table("db.low_both2").schema().fields],
            ["id", "x"],
        )

    def test_alter_table_rename_unqualified_target_with_case_fallback_namespace(self):
        self.cursor.execute("CREATE TABLE db.low_ns_t (id INT)")
        self.cursor.execute("ALTER TABLE DB.LOW_NS_T RENAME TO low_ns_t2")
        self.assertTrue(self.catalog.table_exists("db.low_ns_t2"))
        self.assertFalse(self.catalog.table_exists("db.low_ns_t"))

    def test_show_tables_in_namespace_case_fallback(self):
        self.cursor.execute("CREATE TABLE db.show_cf_t (id INT)")
        self.cursor.execute("SHOW TABLES IN DB")
        names = [row[0] for row in self.cursor.fetchall()]
        self.assertIn("show_cf_t", names)

    def test_append_reader_chunked_zero_flush_threshold_coalesces_batches(self):
        self.cursor.execute("CREATE TABLE db.chunk_src (id INT)")
        self.cursor.execute("INSERT INTO db.chunk_src SELECT CAST(i AS INT) FROM range(15) AS r(i)")
        self.cursor.execute("CREATE TABLE db.chunk_dst (id INT)")
        zero_cur = self.make_cursor(flush_threshold_bytes=0)
        zero_cur._ddl._batch_size = 5
        zero_cur._query.batch_size = 5
        try:
            append_calls = 0
            dst_tbl = self.catalog.load_table("db.chunk_dst")
            orig_dst_txn = dst_tbl.transaction

            def _counting_dst_txn():
                tx = orig_dst_txn()
                orig_append = tx.append

                def _wrapped_append(*args, **kwargs):
                    nonlocal append_calls
                    append_calls += 1
                    return orig_append(*args, **kwargs)

                tx.append = _wrapped_append
                return tx

            dst_tbl.transaction = _counting_dst_txn
            rel = zero_cur._query.build_select_relation(parse_one("SELECT id FROM db.chunk_src"))
            reader = rel.to_arrow_reader(5)
            rows = zero_cur._ddl._append_reader_chunked(
                dst_tbl,
                reader,
                lambda b: pa.Table.from_batches([b]),
            )
            self.assertEqual(rows, 15)
            self.assertEqual(append_calls, 1)
        finally:
            zero_cur._query.clear_registered_tables()
            zero_cur.close()

    def test_drop_table_and_view_resolution_and_if_exists_txn_integrity(self):
        with self.subTest("drop_if_exists_case_mismatch_does_not_corrupt_txn_or_leave_table"):
            self.cursor.execute("CREATE TABLE db.my_tbl (id INT)")
            self.cursor.execute("INSERT INTO db.my_tbl VALUES (1)")
            self.cursor.begin()
            try:
                self.cursor.execute("INSERT INTO db.my_tbl VALUES (2)")
                self.cursor.execute("DROP TABLE IF EXISTS db.MY_TBL")
                self.assertFalse(self.catalog.table_exists("db.my_tbl"))
            finally:
                if self.cursor._txn.is_active:
                    self.cursor.rollback()

        with self.subTest("drop_table_and_view_case_fallback"):
            self.cursor.execute("CREATE TABLE db.cf_tbl (id INT)")
            self.cursor.execute("CREATE VIEW db.cf_view AS SELECT 1 AS x")
            self.cursor.execute("DROP VIEW db.CF_VIEW")
            self.assertFalse(self.catalog.view_exists("db.cf_view"))
            self.cursor.execute("DROP TABLE db.CF_TBL")
            self.assertFalse(self.catalog.table_exists("db.cf_tbl"))

        with self.subTest("drop_unqualified_table_and_view_discovery"):
            self.cursor.execute("CREATE TABLE db.solo_drop_tbl (id INT)")
            self.cursor.execute("CREATE VIEW db.solo_drop_view AS SELECT 1 AS x")
            self.cursor.execute("DROP VIEW solo_drop_view")
            self.assertFalse(self.catalog.view_exists("db.solo_drop_view"))
            self.cursor.execute("DROP TABLE solo_drop_tbl")
            self.assertFalse(self.catalog.table_exists("db.solo_drop_tbl"))

    def test_failed_create_or_replace_table_in_txn_does_not_leak_pending_properties(self):
        cur = self.make_cursor(flush_threshold_bytes=0)
        try:
            cur.execute("CREATE TABLE db.pt_leak (id INT) TBLPROPERTIES ('k'='v1')")
            cur.execute("INSERT INTO db.pt_leak VALUES (1)")
            cur.execute("CREATE TABLE db.pt_other (id INT)")

            cur.begin()
            cur.execute("INSERT INTO db.pt_other VALUES (10)")
            with patch.object(cur._txn, "flush_table", side_effect=RuntimeError("simulated flush error")):
                with self.assertRaisesRegex(RuntimeError, "simulated flush error"):
                    cur.execute("CREATE OR REPLACE TABLE db.pt_leak (id INT) TBLPROPERTIES ('k'='leaked')")
            cur.commit()

            tbl = self.catalog.load_table("db.pt_leak")
            self.assertEqual(tbl.properties.get("k"), "v1")
            cur.execute("SELECT id FROM db.pt_leak")
            self.assertEqual(cur.fetchall(), [(1,)])
        finally:
            cur.close()

    def test_alter_table_add_decimal_column_with_unquantized_default(self):
        self.cursor.execute("CREATE TABLE db.dec_def (id INT)")
        self.cursor.execute("INSERT INTO db.dec_def VALUES (1)")

        col_defs = (
            ("p1", "p1 DECIMAL(10, 2) DEFAULT 1.5"),
            ("p2", "p2 DECIMAL(10, 2) DEFAULT 0.0"),
            ("p3", "p3 DECIMAL(10, 2) DEFAULT -1.5"),
            ("p4", "p4 DECIMAL(10, 2) DEFAULT 1.500"),
            ("p5", "p5 DECIMAL(10, 2) DEFAULT CAST('2.5' AS DECIMAL(10, 2))"),
        )
        for name, col_def in col_defs:
            with self.subTest(name):
                self.cursor.execute(f"ALTER TABLE db.dec_def ADD COLUMN {col_def}")

        self.cursor.execute("INSERT INTO db.dec_def (id) VALUES (2)")
        self.cursor.execute("SELECT id, p1, p2, p3, p4, p5 FROM db.dec_def ORDER BY id")
        expected_vals = (Decimal("1.50"), Decimal("0.00"), Decimal("-1.50"), Decimal("1.50"), Decimal("2.50"))
        self.assertEqual(
            self.cursor.fetchall(),
            [(1, *expected_vals), (2, *expected_vals)],
        )

    def test_drop_database_cascade_drops_non_empty_namespace(self):
        self.cursor.execute("CREATE DATABASE db_casc")
        self.cursor.execute("CREATE TABLE db_casc.t (id INT)")
        self.cursor.execute("DROP DATABASE db_casc CASCADE")
        self.assertFalse(self.catalog.namespace_exists("db_casc"))

    def test_nested_fields_match_treats_identical_nan_defaults_as_equal(self):
        f1 = NestedField(1, "f", DoubleType(), initial_default=float("nan"), write_default=float("nan"))
        f2 = NestedField(1, "f", DoubleType(), initial_default=float("nan"), write_default=float("nan"))
        self.assertTrue(_nested_fields_match(f1, f2))

    def test_replace_table_explicit_location_without_rename_table_avoids_double_write(self):
        class _NoRenameCatalog(SqlCatalog):
            def rename_table(self, from_identifier, to_identifier):
                raise NotImplementedError("rename_table unsupported")

        cat = _NoRenameCatalog(
            "noren",
            **{
                "uri": f"sqlite:///{self.tmpdir}/noren.db",
                "warehouse": f"file://{self.tmpdir}/noren_wh",
            },
        )
        cat.create_namespace("db")
        cur = IcebergCursor(catalog=cat, flush_threshold_bytes=128 * 1024 * 1024)
        try:
            loc1 = f"{self.tmpdir}/explicit_noren_loc1"
            loc2 = f"{self.tmpdir}/explicit_noren_loc2"
            cur.execute("CREATE TABLE db.src_nr (id INT) AS SELECT 1 AS id")
            cur.execute("CREATE TABLE db.rep_nr1 (id INT)")
            cur.execute("CREATE TABLE db.rep_nr2 (id INT)")
            # First replacement with explicit new location & schema detects NotImplementedError and caches it.
            cur.execute(
                f"CREATE OR REPLACE TABLE db.rep_nr1 (id INT, tag STRING) LOCATION '{loc1}' "
                f"AS SELECT id + 1 AS id, 'a' AS tag FROM db.src_nr"
            )
            # Subsequent replacement with explicit new location routes straight to single-write path.
            with patch.object(
                cur._ddl, "_replace_table_same_location", wraps=cur._ddl._replace_table_same_location
            ) as spy_same:
                cur.execute(
                    f"CREATE OR REPLACE TABLE db.rep_nr2 (id INT, tag STRING) LOCATION '{loc2}' "
                    f"AS SELECT id + 10 AS id, 'b' AS tag FROM db.src_nr"
                )
                self.assertEqual(spy_same.call_count, 1)
            cur.execute("SELECT id, tag FROM db.rep_nr1")
            self.assertEqual(cur.fetchall(), [(2, "a")])
            cur.execute("SELECT id, tag FROM db.rep_nr2")
            self.assertEqual(cur.fetchall(), [(11, "b")])
        finally:
            cur.close()

    def test_show_tables_double_quoted_namespace(self):
        self.cursor.execute("CREATE TABLE db.t_db (id INT)")
        self.catalog.create_namespace("db2")
        self.cursor.execute("CREATE TABLE db2.t_db2 (id INT)")
        self.catalog.create_namespace(("ns1", "ns2"))
        self.cursor.execute("CREATE TABLE ns1.ns2.t_nested (id INT)")

        with self.subTest("single_level"):
            self.cursor.execute('SHOW TABLES IN "db2"')
            self.assertEqual(self.cursor.fetchall(), [("t_db2", "db2", "TABLE")])

        with self.subTest("nested_multi_level"):
            self.cursor.execute('SHOW TABLES FROM "ns1"."ns2"')
            self.assertEqual(self.cursor.fetchall(), [("t_nested", "ns1.ns2", "TABLE")])

    def test_drop_database_cascade_clears_caches_once_without_per_table_evictions(self):
        self.cursor.execute("CREATE DATABASE db_s20")
        self.cursor.execute("CREATE TABLE db_s20.t1 (id INT)")
        self.cursor.execute("CREATE TABLE db_s20.t2 (id INT)")
        self.cursor.execute("CREATE TABLE db_s20.t3 (id INT)")

        with (
            patch.object(self.cursor._query, "evict_table_cache", wraps=self.cursor._query.evict_table_cache) as spy_evict_tbl,
            patch.object(self.cursor._query, "evict_view_cache", wraps=self.cursor._query.evict_view_cache) as spy_evict_view,
            patch.object(self.cursor._query, "clear_caches", wraps=self.cursor._query.clear_caches) as spy_clear,
        ):
            self.cursor.execute("DROP DATABASE db_s20 CASCADE")

        self.assertEqual(spy_evict_tbl.call_count, 0)
        self.assertEqual(spy_evict_view.call_count, 0)
        # Expect 1 clear at start of _execute_single + 1 single clear in _drop_namespace_cascade
        self.assertEqual(spy_clear.call_count, 2)
        self.assertFalse(self.catalog.namespace_exists("db_s20"))

    def test_create_table_if_not_exists_non_ctas_lowercase_skips_upfront_table_exists(self):
        with patch.object(self.catalog, "table_exists", wraps=self.catalog.table_exists) as spy_exists:
            self.cursor.execute("CREATE TABLE IF NOT EXISTS db.fast_ine (id INT)")
            self.cursor.execute("CREATE TABLE IF NOT EXISTS db.fast_ine (id INT)")
            self.assertEqual(spy_exists.call_count, 0)

            self.cursor.execute("INSERT INTO db.fast_ine VALUES (42)")
            # CTAS IF NOT EXISTS still checks table_exists upfront to avoid executing SELECT
            self.cursor.execute("CREATE TABLE IF NOT EXISTS db.fast_ine AS SELECT 999 AS id")
            self.assertEqual(spy_exists.call_count, 1)

        self.cursor.execute("SELECT id FROM db.fast_ine")
        self.assertEqual(self.cursor.fetchall(), [(42,)])

    def test_alter_table_conditional_and_change_column_inside_list_and_map_structs(self):
        with self.subTest("drop_if_exists_inside_list_and_map"):
            self.cursor.execute(
                "CREATE TABLE db.alter_nested_cond ("
                "id INT, arr ARRAY<STRUCT<a: INT, b: STRING>>, m MAP<STRING, STRUCT<a: INT, b: STRING>>)"
            )
            self.cursor.execute("ALTER TABLE db.alter_nested_cond DROP COLUMN IF EXISTS arr.element.b")
            self.cursor.execute("ALTER TABLE db.alter_nested_cond DROP COLUMN IF EXISTS m.value.b")
            schema = self.catalog.load_table("db.alter_nested_cond").schema()
            arr_fields = [f.name for f in schema.find_field("arr").field_type.element_type.fields]
            map_val_fields = [f.name for f in schema.find_field("m").field_type.value_type.fields]
            self.assertEqual(arr_fields, ["a"])
            self.assertEqual(map_val_fields, ["a"])

        with self.subTest("add_if_not_exists_existing_inside_list_and_map"):
            self.cursor.execute(
                "CREATE TABLE db.alter_nested_ine ("
                "id INT, arr ARRAY<STRUCT<a: INT, b: STRING>>, m MAP<STRING, STRUCT<a: INT, b: STRING>>)"
            )
            self.cursor.execute("ALTER TABLE db.alter_nested_ine ADD COLUMN IF NOT EXISTS arr.element.b STRING")
            self.cursor.execute("ALTER TABLE db.alter_nested_ine ADD COLUMN IF NOT EXISTS m.value.b STRING")
            schema = self.catalog.load_table("db.alter_nested_ine").schema()
            arr_fields = [f.name for f in schema.find_field("arr").field_type.element_type.fields]
            map_val_fields = [f.name for f in schema.find_field("m").field_type.value_type.fields]
            self.assertEqual(arr_fields, ["a", "b"])
            self.assertEqual(map_val_fields, ["a", "b"])

        with self.subTest("add_list_then_drop_if_exists_element_in_same_statement"):
            self.cursor.execute("CREATE TABLE db.alter_nested_same (id INT)")
            self.cursor.execute(
                "ALTER TABLE db.alter_nested_same "
                "ADD COLUMN IF NOT EXISTS arr ARRAY<STRUCT<x: INT, y: STRING>>, "
                "DROP COLUMN IF EXISTS arr.element.y"
            )
            schema = self.catalog.load_table("db.alter_nested_same").schema()
            arr_fields = [f.name for f in schema.find_field("arr").field_type.element_type.fields]
            self.assertEqual(arr_fields, ["x"])

        with self.subTest("change_column_doc_on_struct_inside_list"):
            self.cursor.execute(
                "CREATE TABLE db.alter_nested_doc (id INT, arr ARRAY<STRUCT<sub: STRUCT<x: INT>>>)"
            )
            self.cursor.execute(
                "ALTER TABLE db.alter_nested_doc CHANGE COLUMN arr.element.sub sub STRUCT<x: INT> COMMENT 'updated doc'"
            )
            schema = self.catalog.load_table("db.alter_nested_doc").schema()
            sub_field = next(
                f for f in schema.find_field("arr").field_type.element_type.fields if f.name == "sub"
            )
            self.assertEqual(sub_field.doc, "updated doc")

    def test_cursor_ddl_reuses_pretokenized_tokens_without_parser_retokenize(self):
        self.cursor.execute("CREATE TABLE db.tok_tbl (id INT)")
        with patch("engines.iceberg.parser.tokenize", side_effect=AssertionError("unexpected retokenize")):
            self.cursor._execute_single("CREATE DATABASE db_tok_reuse WITH PROPERTIES ('owner' = 'qa')")
            self.cursor._execute_single("ALTER TABLE db.tok_tbl ADD COLUMN v INT")

        self.assertEqual(self.catalog.load_namespace_properties("db_tok_reuse")["owner"], "qa")
        col_names = [f.name for f in self.catalog.load_table("db.tok_tbl").schema().fields]
        self.assertEqual(col_names, ["id", "v"])

    def test_create_and_drop_schema_three_part_namespace_does_not_drop_leading_segment(self):
        self.cursor.execute("CREATE SCHEMA org.team.sub")
        self.assertTrue(self.catalog.namespace_exists(("org", "team", "sub")))

        self.catalog.create_namespace(("team", "sub"))
        self.cursor.execute("CREATE TABLE team.sub.prod (id INT)")
        self.catalog.create_namespace(("staging", "team", "sub"))

        self.cursor.execute("DROP SCHEMA staging.team.sub CASCADE")
        self.assertTrue(self.catalog.namespace_exists(("team", "sub")))
        self.assertFalse(self.catalog.namespace_exists(("staging", "team", "sub")))

    def test_alter_table_case_insensitive_schema_updates(self):
        self.cursor.execute("CREATE TABLE db.mixed_alt (UserId INT, Name STRING)")

        with self.subTest("drop_if_exists_case_insensitive"):
            self.cursor.execute("ALTER TABLE db.mixed_alt DROP COLUMN IF EXISTS name")
            fields = [f.name for f in self.catalog.load_table("db.mixed_alt").schema().fields]
            self.assertEqual(fields, ["UserId"])

        with self.subTest("alter_type_case_insensitive"):
            self.cursor.execute("ALTER TABLE db.mixed_alt ALTER COLUMN userid TYPE BIGINT")
            self.assertIsInstance(self.catalog.load_table("db.mixed_alt").schema().find_field("UserId").field_type, LongType)

        with self.subTest("add_duplicate_case_column_rejected"):
            with self.assertRaises(ValueError):
                self.cursor.execute("ALTER TABLE db.mixed_alt ADD COLUMN userid INT")

    def test_alter_table_combined_type_and_comment_and_unsupported_set_clauses(self):
        self.cursor.execute("CREATE TABLE db.alt_comb (a INT)")
        self.cursor.execute("ALTER TABLE db.alt_comb ALTER COLUMN a TYPE BIGINT COMMENT 'doc'")
        self.assertEqual(self.catalog.load_table("db.alt_comb").schema().find_field("a").doc, "doc")

        for sql in (
            "ALTER TABLE db.alt_comb SET LOCATION '/tmp/new_loc'",
            "ALTER TABLE db.missing_set_tbl SET FILEFORMAT PARQUET",
        ):
            with self.subTest(sql=sql):
                with self.assertRaises((NotImplementedError, ValueError)):
                    self.cursor.execute(sql)

    def test_drop_view_and_database_purge_rejected_instead_of_purging_table(self):
        self.cursor.execute("CREATE VIEW db.v_purge AS SELECT 1 AS id")
        self.cursor.execute("CREATE DATABASE db_purge")

        with patch.object(self.catalog, "purge_table", wraps=self.catalog.purge_table) as spy_purge:
            with self.subTest("drop_view_purge"):
                with self.assertRaises((NotImplementedError, ValueError)):
                    self.cursor.execute("DROP VIEW db.v_purge PURGE")
                self.assertEqual(spy_purge.call_count, 0)

            with self.subTest("drop_database_purge"):
                with self.assertRaises((NotImplementedError, ValueError)):
                    self.cursor.execute("DROP DATABASE db_purge PURGE")
                self.assertEqual(spy_purge.call_count, 0)

    def test_use_namespace_and_use_catalog_do_not_corrupt_default_namespace(self):
        with self.subTest("use_namespace"):
            self.cursor.execute("USE NAMESPACE db")
            self.assertEqual(self.cursor._query.default_namespace, "db")

        with self.subTest("use_catalog"):
            self.cursor.execute("USE db")
            try:
                self.cursor.execute("USE CATALOG mycat")
            except (NotImplementedError, ValueError):
                pass
            else:
                self.assertNotEqual(self.cursor._query.default_namespace, "mycat")

    def test_create_namespace_and_temporary_view_routing(self):
        with self.subTest("create_namespace"):
            self.cursor.execute("CREATE NAMESPACE db_ns_new")
            self.assertTrue(self.catalog.namespace_exists("db_ns_new"))

        with self.subTest("create_temporary_view_not_persisted"):
            with self.assertRaises((NotImplementedError, ValueError)):
                self.cursor.execute("CREATE TEMPORARY VIEW db.tmp_v AS SELECT 1 AS id")
            self.assertFalse(self.catalog.view_exists("db.tmp_v"))

    def test_create_or_replace_table_metadata_change_inside_active_transaction_respects_rollback(self):
        self.cursor.execute("CREATE TABLE db.tx_crt (id INT)")
        self.cursor.execute("INSERT INTO db.tx_crt VALUES (1)")
        self.cursor.begin()
        try:
            self.cursor.execute("INSERT INTO db.tx_crt VALUES (2)")
            try:
                self.cursor.execute("CREATE OR REPLACE TABLE db.tx_crt (id BIGINT) AS SELECT id FROM db.tx_crt")
            except RuntimeError:
                self.cursor.rollback()
                return
            self.cursor.rollback()
            self.cursor.execute("SELECT id FROM db.tx_crt ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1,)])
            self.assertIsInstance(
                self.catalog.load_table("db.tx_crt").schema().find_field("id").field_type,
                IntegerType,
            )
        finally:
            if self.cursor._txn.is_active:
                self.cursor.rollback()

    def test_create_or_replace_view_rejects_self_reference(self):
        self.cursor.execute("CREATE VIEW db.v_self AS SELECT 1 AS id")
        with self.assertRaises(ValueError):
            self.cursor.execute("CREATE OR REPLACE VIEW db.v_self AS SELECT id + 1 AS id FROM db.v_self")
        self.cursor.execute("SELECT id FROM db.v_self")
        self.assertEqual(self.cursor.fetchall(), [(1,)])

    def test_timeout_proxy_replace_uses_same_location_fast_path_without_staging(self):
        from pyiceberg.catalog import Catalog
        from engines.iceberg.client import TimeoutProxy

        class _ProxyNoRenameCatalog(SqlCatalog):
            rename_table = Catalog.rename_table

        _ProxyNoRenameCatalog.__abstractmethods__ = frozenset()

        cat = _ProxyNoRenameCatalog(
            "noren_tp",
            **{
                "uri": f"sqlite:///{self.tmpdir}/noren_tp.db",
                "warehouse": f"file://{self.tmpdir}/noren_tp_wh",
            },
        )
        cat.create_namespace("db")
        proxied_cat = TimeoutProxy(cat, 5.0, bypass_methods=IcebergConnection.CATALOG_TIMEOUT_BYPASS_METHODS)
        cur = IcebergCursor(catalog=proxied_cat, flush_threshold_bytes=128 * 1024 * 1024)
        try:
            cur.execute("CREATE TABLE db.rep_tp (id INT) AS SELECT 1 AS id")
            loc1 = f"{self.tmpdir}/explicit_tp_loc"
            with patch.object(
                cur._ddl, "_replace_table_same_location", wraps=cur._ddl._replace_table_same_location
            ) as spy_same:
                cur.execute(
                    f"CREATE OR REPLACE TABLE db.rep_tp (id INT, tag STRING) LOCATION '{loc1}' "
                    f"AS SELECT 2 AS id, 'ok' AS tag"
                )
                self.assertEqual(spy_same.call_count, 1)
            cur.execute("SELECT id, tag FROM db.rep_tp")
            self.assertEqual(cur.fetchall(), [(2, "ok")])
        finally:
            cur.close()

    def test_object_exists_avoids_redundant_lowercase_rpc_on_mixed_case_namespaces(self):
        conn = connect(
            catalog_type="sql",
            uri=f"sqlite:///{self.tmpdir}/s29.db",
            warehouse=f"file://{self.tmpdir}/s29_wh",
            connect_timeout=0,
            lowercase_identifiers=False,
        )
        try:
            conn.catalog.create_namespace("MixedNs_S29")
            with patch.object(conn.catalog, "table_exists", wraps=conn.catalog.table_exists) as spy_exists:
                self.assertFalse(conn.table_exists("missing_s29"))
            called_idents = [call.args[0] for call in spy_exists.call_args_list]
            self.assertIn("MixedNs_S29.missing_s29", called_idents)
            self.assertNotIn("mixedns_s29.missing_s29", called_idents)
        finally:
            conn.close()

    def test_spark_properties_translator_anonymous_fallback_respects_alt_auth(self):
        from engines.iceberg.catalog import SparkPropertiesTranslator

        # Default without credentials or alt auth -> forces anonymous
        res_default = SparkPropertiesTranslator.translate_to_pyiceberg("c", {"type": "rest"})
        self.assertEqual(res_default.get("s3.anonymous"), "true")

        # Vended credentials delegation header -> must NOT force anonymous
        res_vended = SparkPropertiesTranslator.translate_to_pyiceberg(
            "c",
            {"type": "rest", "header.X-Iceberg-Access-Delegation": "vended-credentials"},
        )
        self.assertNotIn("s3.anonymous", res_vended)

        # Remote signing -> must NOT force anonymous
        res_signer = SparkPropertiesTranslator.translate_to_pyiceberg(
            "c",
            {"type": "rest", "s3.remote-signing-enabled": "true"},
        )
        self.assertNotIn("s3.anonymous", res_signer)

        # Explicit s3.anonymous="false" -> must be preserved
        res_explicit = SparkPropertiesTranslator.translate_to_pyiceberg(
            "c",
            {"type": "rest", "s3.anonymous": "false"},
        )
        self.assertEqual(res_explicit.get("s3.anonymous"), "false")

    def test_rest_catalog_config_headers_preserves_explicit_access_delegation(self):
        from requests import Session
        from engines.iceberg.catalog.rest import RestCatalog

        for props, expected in [
            ({}, None),
            ({"header.X-Iceberg-Access-Delegation": "vended-credentials"}, "vended-credentials"),
            ({"header.x-iceberg-access-delegation": "vended-credentials"}, "vended-credentials"),
            ({"header.X-Iceberg-Access-Delegation": ""}, None),
        ]:
            cat = RestCatalog.__new__(RestCatalog)
            cat.properties = dict(props)
            s = Session()
            cat._config_headers(s)
            self.assertEqual(s.headers.get("X-Iceberg-Access-Delegation"), expected)

    def test_spark_iceberg_configurator_anonymous_fallback_respects_alt_auth(self):
        from types import SimpleNamespace
        from core.config.connection import IcebergConnectionConfig
        from core.engine_adapter.spark.configurators.iceberg import SparkIcebergConfigurator

        class _FakeConf:
            def __init__(self):
                self._data = {}

            def get(self, key, default=None):
                return self._data.get(key, default)

            def set(self, key, value):
                self._data[key] = value

        def _run_configure(ext_cfg):
            conf = _FakeConf()
            jvm_props = {}
            fake_sc = SimpleNamespace(
                _jsc=None,
                _jvm=SimpleNamespace(
                    java=SimpleNamespace(
                        lang=SimpleNamespace(
                            System=SimpleNamespace(setProperty=lambda k, v: jvm_props.__setitem__(k, v))
                        )
                    )
                ),
            )
            fake_spark = SimpleNamespace(conf=conf, sparkContext=fake_sc)
            spark_cfg = SimpleNamespace(
                concurrent_tasks=1,
                register_comments=False,
                _static_connection_kwargs={"spark": fake_spark},
                _connection_kwargs_keys=set(),
                dict=lambda: {},
            )
            SparkIcebergConfigurator().configure(spark_cfg, ext_cfg)
            return conf._data

        # REST with vended credentials -> must NOT set AnonymousCredentialsProvider
        vended_cfg = IcebergConnectionConfig(
            catalog_type="rest",
            uri="https://polaris.example/api/catalog",
            warehouse="wh",
            catalog_properties={"header.X-Iceberg-Access-Delegation": "vended-credentials"},
        )
        vended_conf = _run_configure(vended_cfg)
        self.assertNotIn(f"spark.sql.catalog.iceberg{id(vended_cfg)}.client.credentials-provider", vended_conf)

        # REST without keys or alt auth -> still defaults to AnonymousCredentialsProvider
        anon_cfg = IcebergConnectionConfig(
            catalog_type="rest",
            uri="https://seaweed.example/api/catalog",
            warehouse="wh",
            catalog_properties={},
        )
        anon_conf = _run_configure(anon_cfg)
        self.assertEqual(
            anon_conf.get(f"spark.sql.catalog.iceberg{id(anon_cfg)}.client.credentials-provider"),
            "software.amazon.awssdk.auth.credentials.AnonymousCredentialsProvider",
        )

        # REST with explicit custom credentials provider -> preserved
        custom_cfg = IcebergConnectionConfig(
            catalog_type="rest",
            uri="https://custom.example/api/catalog",
            warehouse="wh",
            catalog_properties={"client.credentials-provider": "com.example.MyProvider"},
        )
        custom_conf = _run_configure(custom_cfg)
        self.assertEqual(
            custom_conf.get(f"spark.sql.catalog.iceberg{id(custom_cfg)}.client.credentials-provider"),
            "com.example.MyProvider",
        )

        # Hadoop catalog with explicit s3.anonymous="false" -> must NOT force AnonymousAWSCredentialsProvider
        hadoop_cfg = IcebergConnectionConfig(
            catalog_type="hadoop",
            warehouse="s3a://bucket/wh",
            catalog_properties={"s3.anonymous": "false"},
        )
        hadoop_conf = _run_configure(hadoop_cfg)
        self.assertNotIn(
            f"spark.sql.catalog.iceberg{id(hadoop_cfg)}.hadoop.fs.s3a.aws.credentials.provider",
            hadoop_conf,
        )


if __name__ == "__main__":
    unittest.main()
