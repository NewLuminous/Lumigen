import datetime
import math
import unittest
from sqlglot import exp, parse_one
from sqlglot.dialects.dialect import Dialects
from pyiceberg.types import (
    BinaryType,
    DateType,
    DecimalType,
    DoubleType,
    FixedType,
    IntegerType,
    ListType,
    LongType,
    MapType,
    StringType,
    StructType,
    TimestampType,
    TimestamptzType,
    TimeType,
    UUIDType,
)
from pyiceberg.transforms import (
    BucketTransform,
    DayTransform,
    HourTransform,
    IdentityTransform,
    MonthTransform,
    TruncateTransform,
    YearTransform,
)

from engines.iceberg.dialect import Iceberg
from engines.iceberg.parser import (
    AddColumnAction,
    DeleteColumnAction,
    IcebergSQLParser,
    MoveColumnAction,
    RenameColumnAction,
    UpdateColumnAction,
)


class TestIcebergSQLParser(unittest.TestCase):
    def test_split_sql_statements(self):
        sql = "SELECT 'a;b' AS s; /* c;d */ INSERT INTO t VALUES (1); -- trailing"
        stmts = IcebergSQLParser.split_sql_statements(sql, Iceberg)
        self.assertEqual(stmts, ["SELECT 'a;b' AS s", "/* c;d */ INSERT INTO t VALUES (1)"])
        self.assertEqual(IcebergSQLParser.split_sql_statements("  ;  ", Iceberg), [])

    def test_extract_table_name_direct_and_cte_collision(self):
        cases = [
            ("SELECT * FROM db.my_tbl", "db.my_tbl", "db.my_tbl"),
            ("INSERT INTO db.Target VALUES (1)", "db.target", "db.Target"),
            ("UPDATE cat.db.Orders AS o SET x = 1", "cat.db.orders", "cat.db.Orders"),
            ("DELETE FROM db.Events WHERE id = 1", "db.events", "db.Events"),
            ("TRUNCATE TABLE db.Staging", "db.staging", "db.Staging"),
            ("DROP TABLE IF EXISTS db.OldTbl PURGE", "db.oldtbl", "db.OldTbl"),
            ("DESCRIBE TABLE db.MyView", "db.myview", "db.MyView"),
            ("USE ns1.ns2", "ns1.ns2", "ns1.ns2"),
            (
                "CREATE TABLE db.x AS WITH x AS (SELECT * FROM db.real_src) SELECT * FROM x",
                "db.x",
                "db.x",
            ),
            (
                "WITH cte AS (SELECT * FROM db.other) DELETE FROM db.target WHERE id IN (SELECT id FROM cte)",
                "db.target",
                "db.target",
            ),
        ]
        for query, expected_lower, expected_orig in cases:
            with self.subTest(query=query):
                ast = parse_one(query, dialect=Iceberg)
                self.assertEqual(IcebergSQLParser.extract_table_name(ast, Iceberg, lowercase=True), expected_lower)
                self.assertEqual(IcebergSQLParser.extract_table_name(ast, Iceberg, lowercase=False), expected_orig)

    def test_extract_col_path_and_flatten_and_conjuncts(self):
        self.assertEqual(IcebergSQLParser.extract_col_path(parse_one("a.b.c", into=exp.Column)), ("a", "b", "c"))
        self.assertEqual(IcebergSQLParser.extract_col_path(parse_one("col", into=exp.Column)), "col")
        self.assertEqual(IcebergSQLParser.extract_col_path(exp.Identifier(this="a.b", quoted=True)), ("a.b",))

        cond = parse_one("(a = 1 AND (b = 2 AND c = 3))", dialect=Iceberg)
        parts = [p.sql(dialect=Iceberg) for p in IcebergSQLParser.flatten_and_conjuncts(cond)]
        self.assertEqual(parts, ["a = 1", "b = 2", "c = 3"])

    def test_extract_pushable_limit(self):
        self.assertEqual(IcebergSQLParser.extract_pushable_limit(parse_one("SELECT * FROM t LIMIT 10", dialect=Iceberg), 1), 10)
        self.assertEqual(IcebergSQLParser.extract_pushable_limit(parse_one("SELECT * FROM t LIMIT 0", dialect=Iceberg), 1), 0)
        self.assertIsNone(IcebergSQLParser.extract_pushable_limit(parse_one("SELECT * FROM t LIMIT 5", dialect=Iceberg), 2))

        rejected = [
            "SELECT * FROM t WHERE id > 1 LIMIT 5",
            "SELECT * FROM t ORDER BY id LIMIT 5",
            "SELECT DISTINCT id FROM t LIMIT 5",
            "SELECT COUNT(*) FROM t LIMIT 5",
            "SELECT UNNEST(arr) FROM t LIMIT 5",
            "SELECT EXPLODE(arr) FROM t LIMIT 5",
            "SELECT * FROM t LATERAL VIEW EXPLODE(arr) e AS x LIMIT 5",
            "SELECT * FROM t TABLESAMPLE (10 PERCENT) LIMIT 5",
            "SELECT * FROM t PIVOT (SUM(v) FOR k IN ('a')) LIMIT 5",
            "SELECT * FROM t SORT BY id LIMIT 5",
            "SELECT * FROM t CLUSTER BY id LIMIT 5",
            "SELECT * FROM t DISTRIBUTE BY id LIMIT 5",
        ]
        for query in rejected:
            with self.subTest(query=query):
                ast = parse_one(query, dialect=Iceberg)
                self.assertIsNone(IcebergSQLParser.extract_pushable_limit(ast, 1))

    def test_convert_data_type_nested_and_primitives(self):
        self.assertEqual(IcebergSQLParser.convert_data_type("INT"), IntegerType())
        self.assertEqual(IcebergSQLParser.convert_data_type("BIGINT"), LongType())
        self.assertEqual(IcebergSQLParser.convert_data_type("TIMESTAMP_NTZ"), TimestampType())
        self.assertEqual(IcebergSQLParser.convert_data_type("TIMESTAMP"), TimestamptzType())
        self.assertEqual(IcebergSQLParser.convert_data_type("TIME"), TimeType())
        self.assertEqual(IcebergSQLParser.convert_data_type("UUID"), UUIDType())
        self.assertEqual(IcebergSQLParser.convert_data_type("BINARY(16)"), FixedType(16))
        self.assertEqual(IcebergSQLParser.convert_data_type("VARBINARY(16)"), BinaryType())
        self.assertEqual(IcebergSQLParser.convert_data_type("DECIMAL"), DecimalType(10, 0))
        self.assertEqual(IcebergSQLParser.convert_data_type("DECIMAL(12)"), DecimalType(12, 0))
        self.assertEqual(IcebergSQLParser.convert_data_type("DECIMAL(10, 2)"), DecimalType(10, 2))

        complex_type = IcebergSQLParser.convert_data_type("ARRAY<STRUCT<id: BIGINT NOT NULL, tags: MAP<STRING, INT>>>")
        self.assertIsInstance(complex_type, ListType)
        self.assertIsInstance(complex_type.element_type, StructType)
        self.assertEqual(len(complex_type.element_type.fields), 2)
        self.assertTrue(complex_type.element_type.fields[0].required)
        self.assertIsInstance(complex_type.element_type.fields[1].field_type, MapType)

    def test_parse_schema_primary_keys_and_typed_defaults(self):
        ddl = """
        CREATE TABLE db.events (
            id BIGINT PRIMARY KEY,
            tenant STRING NOT NULL COMMENT 'tenant id',
            d DATE DEFAULT DATE '2026-01-01',
            ts TIMESTAMP_NTZ DEFAULT TIMESTAMP '2026-01-01 12:00:00',
            n INT DEFAULT (-5)
        )
        """
        create_exp = parse_one(ddl, dialect=Iceberg)
        fields, pk_ids = IcebergSQLParser.parse_schema(create_exp.this)
        self.assertEqual(pk_ids, [1])
        self.assertEqual([f.name for f in fields], ["id", "tenant", "d", "ts", "n"])
        self.assertTrue(fields[0].required)
        self.assertTrue(fields[1].required)
        self.assertEqual(fields[1].doc, "tenant id")
        self.assertEqual(fields[2].initial_default, datetime.date(2026, 1, 1))
        self.assertEqual(fields[3].initial_default, datetime.datetime(2026, 1, 1, 12, 0))
        self.assertEqual(fields[4].initial_default, -5)

        # Table-level composite PK
        ddl_pk = "CREATE TABLE db.t (a INT, b STRING, PRIMARY KEY (a, b))"
        fields2, pk_ids2 = IcebergSQLParser.parse_schema(parse_one(ddl_pk, dialect=Iceberg).this)
        self.assertEqual(pk_ids2, [1, 2])
        self.assertTrue(all(f.required for f in fields2))

        # Missing PK column fails
        with self.assertRaises(ValueError):
            IcebergSQLParser.parse_schema(parse_one("CREATE TABLE db.t (a INT, PRIMARY KEY (missing))", dialect=Iceberg).this)

    def test_parse_create_database(self):
        meta = IcebergSQLParser.parse_create_database(
            "CREATE DATABASE IF NOT EXISTS MyDB COMMENT 'lake' LOCATION '/tmp/lake' WITH DBPROPERTIES ('owner'='de', 'tier'=1)",
            dialect=Iceberg,
            lowercase=True,
        )
        self.assertEqual(meta.namespace, "mydb")
        self.assertTrue(meta.if_not_exists)
        self.assertEqual(meta.properties["comment"], "lake")
        self.assertEqual(meta.properties["location"], "/tmp/lake")
        self.assertEqual(meta.properties["owner"], "de")
        self.assertEqual(meta.properties["tier"], "1")

        # Command fallback with keyword inside escaped string literal
        meta_cmd = IcebergSQLParser.parse_create_database(
            r"CREATE DATABASE IF NOT EXISTS ns.db COMMENT 'it\'s LOCATION fake' LOCATION '/tmp/real'",
            dialect=Iceberg,
        )
        self.assertEqual(meta_cmd.namespace, "ns.db")
        self.assertTrue(meta_cmd.if_not_exists)
        self.assertEqual(meta_cmd.properties.get("location"), "/tmp/real")

    def test_parse_create_table_partitions_singular_plural_and_nested(self):
        ddl_singular = """
        CREATE TABLE db.p1 (
            ts TIMESTAMP_NTZ,
            id INT,
            name STRING,
            meta STRUCT<created_at: TIMESTAMP_NTZ>
        )
        PARTITIONED BY (year(ts), month(ts), day(ts), hour(ts), bucket(16, id), truncate(4, name), day(meta.created_at))
        LOCATION '/tmp/p1'
        TBLPROPERTIES ('format-version'='2')
        """
        meta = IcebergSQLParser.parse_create_table(parse_one(ddl_singular, dialect=Iceberg), Iceberg)
        self.assertEqual(meta.location, "/tmp/p1")
        self.assertEqual(meta.properties["format-version"], "2")
        transforms = [pf.transform for pf in meta.partition_spec.fields]
        self.assertEqual(
            transforms,
            [
                YearTransform(),
                MonthTransform(),
                DayTransform(),
                HourTransform(),
                BucketTransform(16),
                TruncateTransform(4),
                DayTransform(),
            ],
        )

        # Plural forms + Hive typed partition column
        ddl_plural = """
        CREATE TABLE db.p2 (ts TIMESTAMP_NTZ, id INT)
        PARTITIONED BY (years(ts), months(ts), days(ts), hours(ts), dt STRING)
        """
        meta2 = IcebergSQLParser.parse_create_table(parse_one(ddl_plural, dialect=Iceberg), Iceberg)
        self.assertEqual(
            [pf.transform for pf in meta2.partition_spec.fields],
            [YearTransform(), MonthTransform(), DayTransform(), HourTransform(), IdentityTransform()],
        )
        self.assertIsNotNone(meta2.schema.find_field("dt"))

    def test_parse_alter_table_all_actions(self):
        # DROP COLUMNS (a, b)
        m1 = IcebergSQLParser.parse_alter_table("ALTER TABLE db.t DROP COLUMNS (a, b)", Iceberg)
        self.assertEqual(m1.schema_actions, [DeleteColumnAction("a"), DeleteColumnAction("b")])

        # Multiple DROP COLUMN via MySQL fallback
        m2 = IcebergSQLParser.parse_alter_table("ALTER TABLE db.t DROP COLUMN a, DROP COLUMN b", Iceberg)
        self.assertEqual(m2.schema_actions, [DeleteColumnAction("a"), DeleteColumnAction("b")])

        # CHANGE COLUMN rename + type + comment + NOT NULL + AFTER
        m3 = IcebergSQLParser.parse_alter_table(
            "ALTER TABLE db.t CHANGE COLUMN old_col new_col BIGINT COMMENT 'updated' NOT NULL AFTER after_col",
            Iceberg,
        )
        self.assertEqual(
            m3.schema_actions,
            [
                RenameColumnAction(from_path="old_col", to_name="new_col"),
                UpdateColumnAction(path="old_col", field_type=LongType(), required=True, doc="updated"),
                MoveColumnAction(path="old_col", first=False, after_path="after_col"),
            ],
        )

        # ALTER COLUMN TYPE + FIRST
        m4 = IcebergSQLParser.parse_alter_table("ALTER TABLE db.t ALTER COLUMN c TYPE DECIMAL(10, 2) FIRST", Iceberg)
        self.assertEqual(
            m4.schema_actions,
            [
                UpdateColumnAction(path="c", field_type=DecimalType(10, 2)),
                MoveColumnAction(path="c", first=True),
            ],
        )

        # ADD COLUMN + SET/UNSET TBLPROPERTIES + RENAME TO
        m5 = IcebergSQLParser.parse_alter_table("ALTER TABLE db.t ADD COLUMN x STRING COMMENT 'c' FIRST", Iceberg)
        self.assertEqual(
            m5.schema_actions,
            [
                AddColumnAction(path="x", field_type=StringType(), doc="c", required=False, default_value=None),
                MoveColumnAction(path="x", first=True),
            ],
        )
        m6 = IcebergSQLParser.parse_alter_table("ALTER TABLE db.t UNSET TBLPROPERTIES ('k1', 'k2')", Iceberg)
        self.assertEqual(m6.properties_to_remove, ["k1", "k2"])
        m7 = IcebergSQLParser.parse_alter_table("ALTER TABLE db.t SET TBLPROPERTIES ('k1'='v1')", Iceberg)
        self.assertEqual(m7.properties_to_set, {"k1": "v1"})
        m8 = IcebergSQLParser.parse_alter_table("ALTER TABLE db.t RENAME TO db.t2", Iceberg)
        self.assertEqual(m8.rename_table_to, "db.t2")

    def test_parse_spark_ddl_alter_and_create_variants(self):
        # USING iceberg + table/col COMMENT + LOCATION + PARTITIONED BY + TBLPROPERTIES
        c1 = IcebergSQLParser.parse_create_table(
            parse_one(
                """
                CREATE TABLE db.s (
                    id BIGINT NOT NULL COMMENT 'uid',
                    ts TIMESTAMP_NTZ,
                    category STRING
                ) USING iceberg
                COMMENT 'tbl doc'
                PARTITIONED BY (bucket(16, id), days(ts), category)
                LOCATION '/tmp/s'
                TBLPROPERTIES ('k'='v')
                """,
                dialect=Iceberg,
            ),
            Iceberg,
        )
        self.assertEqual(c1.properties["comment"], "tbl doc")
        self.assertEqual(c1.properties["k"], "v")
        self.assertEqual(c1.location, "/tmp/s")
        self.assertTrue(c1.schema.find_field("id").required)
        self.assertEqual(c1.schema.find_field("id").doc, "uid")
        self.assertEqual([type(pf.transform) for pf in c1.partition_spec.fields], [BucketTransform, DayTransform, IdentityTransform])

        # RENAME COLUMN (top-level & nested struct)
        self.assertEqual(
            IcebergSQLParser.parse_alter_table("ALTER TABLE db.t RENAME COLUMN data TO payload", Iceberg).schema_actions,
            [RenameColumnAction(from_path="data", to_name="payload")],
        )
        self.assertEqual(
            IcebergSQLParser.parse_alter_table("ALTER TABLE db.t RENAME COLUMN point.x TO px", Iceberg).schema_actions,
            [RenameColumnAction(from_path=("point", "x"), to_name="px")],
        )

        # ALTER COLUMN COMMENT / DROP NOT NULL / SET NOT NULL / AFTER / nested FIRST & AFTER
        self.assertEqual(
            IcebergSQLParser.parse_alter_table("ALTER TABLE db.t ALTER COLUMN id COMMENT 'doc'", Iceberg).schema_actions,
            [UpdateColumnAction(path="id", doc="doc")],
        )
        self.assertEqual(
            IcebergSQLParser.parse_alter_table("ALTER TABLE db.t ALTER COLUMN id DROP NOT NULL", Iceberg).schema_actions,
            [UpdateColumnAction(path="id", required=False)],
        )
        self.assertEqual(
            IcebergSQLParser.parse_alter_table("ALTER TABLE db.t ALTER COLUMN id SET NOT NULL", Iceberg).schema_actions,
            [UpdateColumnAction(path="id", required=True)],
        )
        self.assertEqual(
            IcebergSQLParser.parse_alter_table("ALTER TABLE db.t ALTER COLUMN a AFTER b", Iceberg).schema_actions,
            [MoveColumnAction(path="a", after_path="b")],
        )
        self.assertEqual(
            IcebergSQLParser.parse_alter_table("ALTER TABLE db.t ALTER COLUMN point.x FIRST", Iceberg).schema_actions,
            [MoveColumnAction(path=("point", "x"), first=True)],
        )
        self.assertEqual(
            IcebergSQLParser.parse_alter_table("ALTER TABLE db.t ALTER COLUMN point.x AFTER point.y", Iceberg).schema_actions,
            [MoveColumnAction(path=("point", "x"), after_path=("point", "y"))],
        )

        # ADD COLUMNS (multi), ADD COLUMN AFTER, UNSET TBLPROPERTIES IF EXISTS, DROP COLUMN nested
        add_multi = IcebergSQLParser.parse_alter_table(
            "ALTER TABLE db.t ADD COLUMNS (c1 STRING COMMENT 'd1', c2 INT)", Iceberg
        ).schema_actions
        self.assertEqual(
            add_multi,
            [
                AddColumnAction(path="c1", field_type=StringType(), doc="d1", required=False, default_value=None),
                AddColumnAction(path="c2", field_type=IntegerType(), doc=None, required=False, default_value=None),
            ],
        )
        add_after = IcebergSQLParser.parse_alter_table(
            "ALTER TABLE db.t ADD COLUMN c3 BIGINT AFTER id", Iceberg
        ).schema_actions
        self.assertEqual(
            add_after,
            [
                AddColumnAction(path="c3", field_type=LongType(), doc=None, required=False, default_value=None),
                MoveColumnAction(path="c3", after_path="id"),
            ],
        )
        self.assertEqual(
            IcebergSQLParser.parse_alter_table("ALTER TABLE db.t UNSET TBLPROPERTIES IF EXISTS ('k1')", Iceberg).properties_to_remove,
            ["k1"],
        )
        self.assertEqual(
            IcebergSQLParser.parse_alter_table("ALTER TABLE db.t DROP COLUMN point.x", Iceberg).schema_actions,
            [DeleteColumnAction(path=("point", "x"))],
        )

    # ── Limit options, literal safety & quoted identifiers ───────────────────

    def test_extract_pushable_limit_rejects_percent_and_with_ties(self):
        self.assertIsNone(
            IcebergSQLParser.extract_pushable_limit(parse_one("SELECT * FROM t LIMIT 10 PERCENT", dialect=Iceberg), 1)
        )
        self.assertIsNone(
            IcebergSQLParser.extract_pushable_limit(parse_one("SELECT * FROM t LIMIT 1 WITH TIES", dialect=Iceberg), 1)
        )

    def test_parse_create_database_preserves_dbproperties_inside_comment(self):
        meta = IcebergSQLParser.parse_create_database(
            "CREATE DATABASE db COMMENT 'see DBPROPERTIES (a=1)'",
            Iceberg,
        )
        self.assertEqual(meta.properties, {"comment": "see DBPROPERTIES (a=1)"})

    def test_parse_alter_table_ignores_unset_inside_string_literal(self):
        meta = IcebergSQLParser.parse_alter_table(
            "ALTER TABLE db.t SET TBLPROPERTIES ('comment'='UNSET TBLPROPERTIES (\"x\")')",
            Iceberg,
        )
        self.assertEqual(meta.properties_to_set, {"comment": 'UNSET TBLPROPERTIES ("x")'})
        self.assertEqual(meta.properties_to_remove, [])

    def test_parse_alter_table_quoted_column_with_spaces_first_and_after(self):
        m_first = IcebergSQLParser.parse_alter_table("ALTER TABLE db.t ALTER COLUMN `my col` FIRST", Iceberg)
        self.assertEqual(m_first.schema_actions, [MoveColumnAction(path="my col", first=True)])

        m_after = IcebergSQLParser.parse_alter_table(
            "ALTER TABLE db.t ALTER COLUMN `my col` AFTER `other col`",
            Iceberg,
        )
        self.assertEqual(m_after.schema_actions, [MoveColumnAction(path="my col", after_path="other col")])

    def test_extract_pushable_limit_rejects_anonymous_aggregates(self):
        for query in (
            "SELECT list(id) FROM t LIMIT 1",
            "SELECT product(id) FROM t LIMIT 1",
            "SELECT histogram(id) FROM t LIMIT 1",
        ):
            with self.subTest(query=query):
                self.assertIsNone(IcebergSQLParser.extract_pushable_limit(parse_one(query, dialect=Iceberg), 1))

    def test_parse_alter_table_first_after_identifiers_and_keyword_unset_properties(self):
        m_after = IcebergSQLParser.parse_alter_table("ALTER TABLE db.t ALTER COLUMN a AFTER first", Iceberg)
        self.assertEqual(m_after.schema_actions, [MoveColumnAction(path="a", after_path="first")])

        m_rename = IcebergSQLParser.parse_alter_table("ALTER TABLE db.t RENAME COLUMN a TO first", Iceberg)
        self.assertEqual(m_rename.schema_actions, [RenameColumnAction(from_path="a", to_name="first")])

        m_change_first = IcebergSQLParser.parse_alter_table("ALTER TABLE db.t CHANGE COLUMN old_col first INT", Iceberg)
        self.assertEqual(
            m_change_first.schema_actions,
            [
                RenameColumnAction(from_path="old_col", to_name="first"),
                UpdateColumnAction(path="old_col", field_type=IntegerType()),
            ],
        )

        m_change = IcebergSQLParser.parse_alter_table("ALTER TABLE db.t CHANGE COLUMN old_col `after` INT", Iceberg)
        self.assertEqual(
            m_change.schema_actions,
            [
                RenameColumnAction(from_path="old_col", to_name="after"),
                UpdateColumnAction(path="old_col", field_type=IntegerType()),
            ],
        )

        m_unset = IcebergSQLParser.parse_alter_table("ALTER TABLE db.t UNSET TBLPROPERTIES (comment)", Iceberg)
        self.assertEqual(m_unset.properties_to_remove, ["comment"])

    def test_parse_create_table_canonical_plural_partition_names(self):
        meta_pl = IcebergSQLParser.parse_create_table(
            parse_one(
                "CREATE TABLE db.p_pl (ts TIMESTAMP_NTZ) PARTITIONED BY (years(ts), months(ts), days(ts), hours(ts))",
                dialect=Iceberg,
            ),
            Iceberg,
        )
        meta_sg = IcebergSQLParser.parse_create_table(
            parse_one(
                "CREATE TABLE db.p_sg (ts TIMESTAMP_NTZ) PARTITIONED BY (year(ts), month(ts), day(ts), hour(ts))",
                dialect=Iceberg,
            ),
            Iceberg,
        )
        self.assertEqual(
            [pf.name for pf in meta_pl.partition_spec.fields],
            [pf.name for pf in meta_sg.partition_spec.fields],
        )

    def test_extract_col_path_and_partition_path_preserve_deep_nested_struct(self):
        m_drop = IcebergSQLParser.parse_alter_table("ALTER TABLE db.t DROP COLUMN a.b.c.d.e", Iceberg)
        self.assertEqual(m_drop.schema_actions, [DeleteColumnAction(path=("a", "b", "c", "d", "e"))])

        m_ren = IcebergSQLParser.parse_alter_table("ALTER TABLE db.t RENAME COLUMN a.b.c.d.e TO z", Iceberg)
        self.assertEqual(m_ren.schema_actions, [RenameColumnAction(from_path=("a", "b", "c", "d", "e"), to_name="z")])

        meta = IcebergSQLParser.parse_create_table(
            parse_one(
                "CREATE TABLE db.deep (a STRUCT<b: STRUCT<c: STRUCT<d: STRUCT<e: TIMESTAMP_NTZ>>>>) "
                "PARTITIONED BY (day(a.b.c.d.e))",
                dialect=Iceberg,
            ),
            Iceberg,
        )
        self.assertEqual(meta.partition_spec.fields[0].transform, DayTransform())

    def test_parse_alter_table_add_column_named_alter_with_first(self):
        m = IcebergSQLParser.parse_alter_table("ALTER TABLE db.t ADD COLUMN alter INT FIRST", Iceberg)
        self.assertEqual(
            m.schema_actions,
            [
                AddColumnAction(path="alter", field_type=IntegerType(), doc=None, required=False, default_value=None),
                MoveColumnAction(path="alter", first=True),
            ],
        )

    def test_parse_create_table_explicit_identity_partition_transform(self):
        meta = IcebergSQLParser.parse_create_table(
            parse_one("CREATE TABLE db.p_id (id INT) PARTITIONED BY (identity(id))", dialect=Iceberg),
            Iceberg,
        )
        self.assertEqual([pf.transform for pf in meta.partition_spec.fields], [IdentityTransform()])

    def test_parse_alter_table_if_exists_with_first_and_after(self):
        m_first = IcebergSQLParser.parse_alter_table("ALTER TABLE IF EXISTS db.t ALTER COLUMN a FIRST", Iceberg)
        self.assertEqual(m_first.schema_actions, [MoveColumnAction(path="a", first=True)])

        m_after = IcebergSQLParser.parse_alter_table("ALTER TABLE IF EXISTS db.t ALTER COLUMN a AFTER id", Iceberg)
        self.assertEqual(m_after.schema_actions, [MoveColumnAction(path="a", after_path="id")])

    def test_extract_pushable_limit_blocks_inline_table_generator(self):
        ast = parse_one("SELECT inline(arr) FROM db.t LIMIT 1", dialect=Iceberg)
        self.assertIsNone(IcebergSQLParser.extract_pushable_limit(ast, 1))

    def test_parse_alter_table_nested_add_update_and_multi_action_move(self):
        self.assertEqual(
            IcebergSQLParser.parse_alter_table("ALTER TABLE db.t ADD COLUMN s.z DOUBLE", Iceberg).schema_actions,
            [AddColumnAction(path=("s", "z"), field_type=DoubleType())],
        )
        self.assertEqual(
            IcebergSQLParser.parse_alter_table("ALTER TABLE db.t ALTER COLUMN s.x TYPE BIGINT", Iceberg).schema_actions,
            [UpdateColumnAction(path=("s", "x"), field_type=LongType())],
        )
        self.assertEqual(
            IcebergSQLParser.parse_alter_table(
                "ALTER TABLE db.t ALTER COLUMN c TYPE BIGINT, ALTER COLUMN c FIRST", Iceberg
            ).schema_actions,
            [
                UpdateColumnAction(path="c", field_type=LongType()),
                MoveColumnAction(path="c", first=True),
            ],
        )

    def test_parse_alter_table_multiple_or_mixed_unset_tblproperties(self):
        mixed = IcebergSQLParser.parse_alter_table(
            "ALTER TABLE db.t SET TBLPROPERTIES ('k1' = 'v1'), UNSET TBLPROPERTIES ('k2')",
            Iceberg,
        )
        self.assertEqual(mixed.properties_to_set, {"k1": "v1"})
        self.assertEqual(mixed.properties_to_remove, ["k2"])

        multi_unset = IcebergSQLParser.parse_alter_table(
            "ALTER TABLE db.t UNSET TBLPROPERTIES ('k1'), UNSET TBLPROPERTIES ('k2')",
            Iceberg,
        )
        self.assertEqual(multi_unset.properties_to_remove, ["k1", "k2"])

    def test_parse_unquoted_dotted_property_keys(self):
        create_meta = IcebergSQLParser.parse_create_table(
            parse_one("CREATE TABLE db.t (id INT) TBLPROPERTIES (write.format.default = 'parquet')", dialect=Iceberg),
            Iceberg,
        )
        self.assertEqual(create_meta.properties, {"write.format.default": "parquet"})

        alter_set_meta = IcebergSQLParser.parse_alter_table(
            "ALTER TABLE db.t SET TBLPROPERTIES (write.format.default = 'parquet')",
            Iceberg,
        )
        self.assertEqual(alter_set_meta.properties_to_set, {"write.format.default": "parquet"})

        db_meta = IcebergSQLParser.parse_create_database(
            "CREATE DATABASE db WITH DBPROPERTIES (owner.team = 'data')",
            Iceberg,
        )
        self.assertEqual(db_meta.properties, {"owner.team": "data"})

        alter_unset_meta = IcebergSQLParser.parse_alter_table(
            "ALTER TABLE db.t UNSET TBLPROPERTIES (write.format.default)",
            Iceberg,
        )
        self.assertEqual(alter_unset_meta.properties_to_remove, ["write.format.default"])

    def test_parse_alter_table_preserves_clause_order_for_moves_before_drop(self):
        meta = IcebergSQLParser.parse_alter_table(
            "ALTER TABLE db.t ALTER COLUMN c AFTER a, DROP COLUMN a",
            Iceberg,
        )
        self.assertEqual(
            meta.schema_actions,
            [
                MoveColumnAction(path="c", after_path="a"),
                DeleteColumnAction(path="a"),
            ],
        )

    def test_parse_alter_table_modify_column_nested_struct_path(self):
        meta = IcebergSQLParser.parse_alter_table(
            "ALTER TABLE db.t MODIFY COLUMN s.a BIGINT AFTER s.b",
            Iceberg,
        )
        self.assertEqual(
            meta.schema_actions,
            [
                UpdateColumnAction(path=("s", "a"), field_type=LongType()),
                MoveColumnAction(path=("s", "a"), after_path=("s", "b")),
            ],
        )

    def test_parse_alter_table_drop_columns_if_exists_parenthesized(self):
        meta = IcebergSQLParser.parse_alter_table(
            "ALTER TABLE db.t DROP COLUMNS IF EXISTS (a, b)",
            Iceberg,
        )
        self.assertEqual(
            meta.schema_actions,
            [
                DeleteColumnAction(path="a", if_exists=True),
                DeleteColumnAction(path="b", if_exists=True),
            ],
        )

    def test_extract_pushable_limit_ansi_fetch_first(self):
        for sql, expected in (
            ("SELECT * FROM db.t FETCH FIRST 5 ROWS ONLY", 5),
            ("SELECT * FROM db.t FETCH NEXT 0 ROWS ONLY", 0),
            ("SELECT * FROM db.t FETCH FIRST 5 ROWS WITH TIES", None),
            ("SELECT * FROM db.t FETCH FIRST 50 PERCENT ROWS ONLY", None),
            ("SELECT * FROM db.t OFFSET 2 ROWS FETCH FIRST 5 ROWS ONLY", None),
        ):
            with self.subTest(sql=sql):
                ast = parse_one(sql, dialect=Iceberg)
                self.assertEqual(IcebergSQLParser.extract_pushable_limit(ast, 1), expected)

    def test_parse_create_table_preserves_nested_struct_path_for_identity_partition_column(self):
        create_ast = parse_one(
            "CREATE TABLE db.t (id INT, region STRING, s STRUCT<region: STRING>) PARTITIONED BY (region)",
            dialect=Iceberg,
        )
        part_prop = create_ast.args["properties"].find(exp.PartitionedByProperty)
        part_prop.this.set("expressions", [exp.column("region", table="s")])

        meta = IcebergSQLParser.parse_create_table(create_ast, Iceberg)
        pf = meta.partition_spec.fields[0]
        self.assertEqual(meta.schema.find_column_name(pf.source_id), "s.region")

    def test_extract_literal_value_respects_cast_and_negation(self):
        def extract(sql_expr: str):
            return IcebergSQLParser.extract_literal_value(parse_one(sql_expr, dialect=Iceberg))

        with self.subTest("cast_int"):
            val = extract("CAST('123' AS INT)")
            self.assertEqual(val, 123)
            self.assertIs(type(val), int)

        with self.subTest("cast_nan_double"):
            val = extract("CAST('NaN' AS DOUBLE)")
            self.assertIsInstance(val, float)
            self.assertTrue(math.isnan(val))

        with self.subTest("cast_boolean"):
            val = extract("CAST('true' AS BOOLEAN)")
            self.assertIs(val, True)

        with self.subTest("negated_cast"):
            val = extract("-(CAST(5 AS INT))")
            self.assertEqual(val, -5)

        with self.subTest("negated_string_literal"):
            val = extract("-'1'")
            self.assertEqual(val, -1)

    def test_parse_alter_table_add_columns_if_not_exists_parenthesized(self):
        meta = IcebergSQLParser.parse_alter_table(
            "ALTER TABLE db.alt_add ADD COLUMNS IF NOT EXISTS (a INT, b STRING)",
            Iceberg,
        )
        self.assertEqual(
            meta.schema_actions,
            [
                AddColumnAction(path="a", field_type=IntegerType(), if_not_exists=True),
                AddColumnAction(path="b", field_type=StringType(), if_not_exists=True),
            ],
        )

    def test_extract_literal_value_folds_concat_and_rejects_non_literal_default(self):
        self.assertEqual(
            IcebergSQLParser.extract_literal_value(parse_one("'hello ' 'world'", dialect=Iceberg)),
            "hello world",
        )
        fields, _ = IcebergSQLParser.parse_schema(
            parse_one("CREATE TABLE db.t (s STRING DEFAULT 'a' 'b')", dialect=Iceberg).this
        )
        self.assertEqual(fields[0].initial_default, "ab")

        with self.assertRaises(ValueError):
            IcebergSQLParser.parse_schema(
                parse_one("CREATE TABLE db.t (x INT DEFAULT 1 + 2)", dialect=Iceberg).this
            )
        with self.assertRaises(ValueError):
            IcebergSQLParser.parse_alter_table(
                "ALTER TABLE db.t ADD COLUMN ts TIMESTAMP DEFAULT CURRENT_TIMESTAMP()",
                dialect=Iceberg,
            )

    def test_parse_schema_sets_write_default_alongside_initial_default(self):
        fields, _ = IcebergSQLParser.parse_schema(
            parse_one(
                "CREATE TABLE db.t (id INT, n INT DEFAULT 42, s STRUCT<a: INT DEFAULT 7>)",
                dialect=Iceberg,
            ).this
        )
        self.assertEqual(fields[1].initial_default, 42)
        self.assertEqual(fields[1].write_default, 42)
        nested = fields[2].field_type.fields[0]
        self.assertEqual(nested.initial_default, 7)
        self.assertEqual(nested.write_default, 7)

    def test_extract_literal_value_failed_try_cast_returns_none(self):
        for expr in (
            "TRY_CAST('abc' AS INT)",
            "TRY_CAST('notabool' AS BOOLEAN)",
            "TRY_CAST('notanum' AS DOUBLE)",
            "TRY_CAST('notadec' AS DECIMAL(10, 2))",
        ):
            with self.subTest(expr=expr):
                self.assertIsNone(IcebergSQLParser.extract_literal_value(parse_one(expr, dialect=Iceberg)))

        with self.subTest("schema_default_try_cast_is_null"):
            fields, _ = IcebergSQLParser.parse_schema(
                parse_one("CREATE TABLE db.t (s STRING DEFAULT TRY_CAST('abc' AS INT))", dialect=Iceberg).this
            )
            self.assertIsNone(fields[0].initial_default)
            self.assertIsNone(fields[0].write_default)

    def test_parse_create_database_with_properties(self):
        with self.subTest("with_properties_only"):
            meta = IcebergSQLParser.parse_create_database(
                "CREATE DATABASE db_props WITH PROPERTIES ('owner' = 'alice', 'env' = 'prod')",
                Iceberg,
            )
            self.assertEqual(meta.namespace, "db_props")
            self.assertEqual(meta.properties, {"owner": "alice", "env": "prod"})

        with self.subTest("comment_and_with_properties"):
            meta = IcebergSQLParser.parse_create_database(
                "CREATE SCHEMA IF NOT EXISTS db_props COMMENT 'desc' WITH PROPERTIES ('owner' = 'alice')",
                Iceberg,
            )
            self.assertTrue(meta.if_not_exists)
            self.assertEqual(meta.namespace, "db_props")
            self.assertEqual(meta.properties, {"comment": "desc", "owner": "alice"})

    def test_normalize_show_query_double_quoted_namespace(self):
        cases = (
            ('SHOW TABLES IN "ns1"."ns2"', "ns1.ns2"),
            ('SHOW TABLES FROM "db2"', "db2"),
        )
        for sql, expected_ns in cases:
            with self.subTest(sql=sql):
                normalized = IcebergSQLParser.normalize_show_query(sql)
                parsed = parse_one(normalized, dialect=Dialects.MYSQL)
                db_arg = parsed.args.get("db")
                self.assertIsNotNone(db_arg)
                db_arg.set("quoted", False)
                self.assertEqual(db_arg.name or db_arg.sql(), expected_ns)

    def test_parse_alter_table_after_column_named_after(self):
        with self.subTest("standalone_move"):
            meta = IcebergSQLParser.parse_alter_table(
                "ALTER TABLE db.t ALTER COLUMN x AFTER after",
                dialect=Iceberg,
            )
            self.assertEqual(
                meta.schema_actions,
                [MoveColumnAction(path="x", after_path="after")],
            )

        with self.subTest("comment_with_after"):
            meta = IcebergSQLParser.parse_alter_table(
                "ALTER TABLE db.t ALTER COLUMN x COMMENT 'moved' AFTER after",
                dialect=Iceberg,
            )
            self.assertEqual(
                meta.schema_actions,
                [
                    UpdateColumnAction(path="x", doc="moved"),
                    MoveColumnAction(path="x", after_path="after"),
                ],
            )

        with self.subTest("type_with_after"):
            meta = IcebergSQLParser.parse_alter_table(
                "ALTER TABLE db.t ALTER COLUMN x TYPE BIGINT AFTER after",
                dialect=Iceberg,
            )
            self.assertEqual(
                meta.schema_actions,
                [
                    UpdateColumnAction(path="x", field_type=LongType()),
                    MoveColumnAction(path="x", after_path="after"),
                ],
            )

        with self.subTest("nested_struct_field_named_after"):
            meta = IcebergSQLParser.parse_alter_table(
                "ALTER TABLE db.t ALTER COLUMN s.sub.b COMMENT 'doc' AFTER s.sub.after",
                dialect=Iceberg,
            )
            self.assertEqual(
                meta.schema_actions,
                [
                    UpdateColumnAction(path=("s", "sub", "b"), doc="doc"),
                    MoveColumnAction(path=("s", "sub", "b"), after_path=("s", "sub", "after")),
                ],
            )

    def test_parse_schema_and_drop_3_part_namespace_preserves_leading_segment(self):
        meta = IcebergSQLParser.parse_create_database("CREATE SCHEMA org.team.sub", Iceberg)
        self.assertEqual(meta.namespace, "org.team.sub")

        drop_ast = parse_one("DROP SCHEMA staging.team.sub CASCADE", dialect=Iceberg)
        self.assertEqual(IcebergSQLParser.extract_table_name(drop_ast.this, Iceberg), "staging.team.sub")

    def test_parse_alter_table_combined_column_action_preserves_comment(self):
        cases = (
            (
                "ALTER TABLE db.t ALTER COLUMN a TYPE BIGINT COMMENT 'doc'",
                [UpdateColumnAction(path="a", field_type=LongType(), doc="doc")],
            ),
            (
                "ALTER TABLE db.t ALTER COLUMN a SET NOT NULL COMMENT 'req'",
                [UpdateColumnAction(path="a", required=True, doc="req")],
            ),
            (
                "ALTER TABLE db.t ALTER COLUMN a DROP NOT NULL COMMENT 'opt'",
                [UpdateColumnAction(path="a", required=False, doc="opt")],
            ),
        )
        for sql, expected in cases:
            with self.subTest(sql=sql):
                meta = IcebergSQLParser.parse_alter_table(sql, Iceberg)
                self.assertEqual(meta.schema_actions, expected)

    def test_parse_alter_table_rejects_unsupported_set_location_fileformat_and_modify_default(self):
        for sql in (
            "ALTER TABLE db.t SET LOCATION '/tmp/new_loc'",
            "ALTER TABLE db.t SET FILEFORMAT PARQUET",
            "ALTER TABLE db.t MODIFY COLUMN x INT DEFAULT 5",
            "ALTER TABLE db.t CHANGE COLUMN x y INT DEFAULT 5",
        ):
            with self.subTest(sql=sql):
                with self.assertRaises((NotImplementedError, ValueError)):
                    IcebergSQLParser.parse_alter_table(sql, Iceberg)

    def test_parse_create_table_partitioned_by_date_transform(self):
        ast = parse_one("CREATE TABLE db.t (ts TIMESTAMP) PARTITIONED BY (date(ts))", dialect=Iceberg)
        meta = IcebergSQLParser.parse_create_table(ast, Iceberg)
        self.assertEqual(len(meta.partition_spec.fields), 1)
        self.assertEqual(meta.partition_spec.fields[0].transform, DayTransform())

    def test_extract_literal_value_try_cast_edge_cases_and_invalid_cast(self):
        with self.subTest("try_cast_bool_to_int"):
            self.assertEqual(
                IcebergSQLParser.extract_literal_value(parse_one("TRY_CAST(TRUE AS INT)", dialect=Iceberg)),
                1,
            )

        with self.subTest("cast_bool_to_int"):
            val = IcebergSQLParser.extract_literal_value(parse_one("CAST(TRUE AS INT)", dialect=Iceberg))
            self.assertIs(type(val), int)
            self.assertEqual(val, 1)

        with self.subTest("try_cast_invalid_temporal_and_uuid"):
            for expr in (
                "TRY_CAST('not-a-date' AS DATE)",
                "TRY_CAST('bad' AS TIMESTAMP)",
                "TRY_CAST('bad' AS TIME)",
                "TRY_CAST('bad' AS UUID)",
            ):
                with self.subTest(expr=expr):
                    self.assertIsNone(IcebergSQLParser.extract_literal_value(parse_one(expr, dialect=Iceberg)))

        with self.subTest("try_cast_inf_to_int"):
            self.assertIsNone(
                IcebergSQLParser.extract_literal_value(
                    parse_one("TRY_CAST(CAST('inf' AS DOUBLE) AS INT)", dialect=Iceberg)
                )
            )

        with self.subTest("invalid_cast_raises"):
            with self.assertRaises(ValueError):
                IcebergSQLParser.extract_literal_value(parse_one("CAST('abc' AS INT)", dialect=Iceberg))

    def test_parse_column_def_timestamptz_default_normalizes_trailing_z(self):
        fields, _ = IcebergSQLParser.parse_schema(
            parse_one(
                "CREATE TABLE db.t (ts TIMESTAMP DEFAULT TIMESTAMP '2026-01-01 12:00:00Z')",
                dialect=Iceberg,
            ).this
        )
        self.assertIsNotNone(fields[0].initial_default)

    def test_show_query_parsing_escaped_quotes_where_namespace_and_show_full_tables(self):
        with self.subTest("escaped_single_quote_in_where"):
            header, where_exp = IcebergSQLParser.split_show_where("SHOW TABLES WHERE table_name = 'a\\'b'")
            self.assertEqual(header, "SHOW TABLES")
            self.assertIsNotNone(where_exp)

        with self.subTest("namespace_named_where"):
            header, where_exp = IcebergSQLParser.split_show_where("SHOW TABLES IN db.where")
            self.assertEqual(header, "SHOW TABLES IN db.where")
            self.assertIsNone(where_exp)

        with self.subTest("show_full_tables_nested_namespace"):
            normalized = IcebergSQLParser.normalize_show_query("SHOW FULL TABLES IN ns1.ns2")
            parsed = parse_one(normalized, dialect=Dialects.MYSQL)
            self.assertIsNotNone(parsed.args.get("db"))


if __name__ == "__main__":
    unittest.main()
