import datetime
from decimal import Decimal
import math
import os
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import UUID, uuid4

import pandas as pd
import pyarrow as pa
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.expressions import (
    AlwaysFalse,
    AlwaysTrue,
    And,
    EqualTo,
    GreaterThan,
    GreaterThanOrEqual,
    In,
    IsNaN,
    IsNull,
    LessThan,
    LessThanOrEqual,
    NotEqualTo,
    NotIn,
    NotNaN,
    NotNull,
    NotStartsWith,
    Or,
    StartsWith,
)
from pyiceberg.expressions.visitors import bind as bind_iceberg_expr
from pyiceberg.io.pyarrow import _pyarrow_to_schema_without_ids
from pyiceberg.schema import Schema, assign_fresh_schema_ids
from pyiceberg.types import (
    BinaryType,
    BooleanType,
    DateType,
    DecimalType,
    DoubleType,
    FloatType,
    IntegerType,
    ListType,
    LongType,
    MapType,
    NestedField,
    StringType,
    StructType,
    TimeType,
    TimestampType,
    TimestamptzType,
    UUIDType,
)
from sqlglot import exp, parse_one

from engines.iceberg.arrow import (
    SpillableArrowBuffer,
    _compact_masked_list_children,
    _placeholder_array,
    _rewrap_extension_type,
    _strip_validity_bitmap,
    _unwrap_extension_storage,
    align_arrow_table_to_schema,
    cast_array_to_type,
    normalize_arrow_schema_for_iceberg,
    repeat_arrow_scalar,
    validate_arrow_schema,
    validate_static_partition_values,
)
from engines.iceberg.pushdown import (
    build_null_safe_match_filter,
    build_select_pushdown_filter,
    deduplicate_keys,
    extract_pushdown_literal,
    try_native_iceberg_filter,
)
from engines.iceberg.client import IcebergCursor
from engines.iceberg.dialect import Iceberg


class TestIcebergArrow(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="test_iceberg_arrow_")
        self.catalog = SqlCatalog(
            "default",
            **{
                "uri": f"sqlite:///{self.tmpdir}/catalog.db",
                "warehouse": f"file://{self.tmpdir}/warehouse",
            },
        )
        self.catalog.create_namespace("db")

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    # ── validate_arrow_schema ────────────────────────────────────────────────

    def test_validate_arrow_schema_named_positional_defaults_and_duplicates(self):
        schema = Schema(
            NestedField(1, "id", IntegerType(), required=True),
            NestedField(2, "status", StringType(), required=True, initial_default="open"),
            NestedField(3, "note", StringType(), required=False),
        )
        # Note: PyIceberg 0.12 create_table() strips field defaults in V2 metadata, so use a schema-backed stub here
        tbl = SimpleNamespace(schema=lambda: schema)

        # Positional insert checks column count
        ok_pos = pa.table({"c1": [1], "c2": ["a"], "c3": ["b"]})
        validate_arrow_schema(tbl, "db.val_tbl", ok_pos, is_positional_insert=True)
        bad_pos = pa.table({"c1": [1], "c2": ["a"]})
        with self.assertRaises(ValueError):
            validate_arrow_schema(tbl, "db.val_tbl", bad_pos, is_positional_insert=True)

        # Case-insensitive duplicate columns fail even with different cases
        dup_df = pa.table({"id": [1], "ID": [2]})
        with self.assertRaises(ValueError):
            validate_arrow_schema(tbl, "db.val_tbl", dup_df)

        # Required column with initial_default / write_default can be omitted
        omit_defaulted = pa.table({"ID": [1]})
        validate_arrow_schema(tbl, "db.val_tbl", omit_defaulted)

        # Required column without default cannot be omitted
        missing_req = pa.table({"note": ["hi"]})
        with self.assertRaises(ValueError):
            validate_arrow_schema(tbl, "db.val_tbl", missing_req)

        # Extra unknown column fails
        extra_col = pa.table({"id": [1], "unknown": [9]})
        with self.assertRaises(ValueError):
            validate_arrow_schema(tbl, "db.val_tbl", extra_col)

        # Direct pa.Schema validation works for 0-row queries
        validate_arrow_schema(tbl, "db.val_tbl", pa.schema([pa.field("id", pa.int32())]))
        with self.assertRaises(ValueError):
            validate_arrow_schema(tbl, "db.val_tbl", pa.schema([pa.field("id", pa.int32()), pa.field("ID", pa.int32())]))

    # ── cast_array_to_type & repeat_arrow_scalar ─────────────────────────────

    def test_cast_array_to_type_primitives_nested_and_sliced_lists(self):
        # ChunkedArray preserves chunking while casting
        chunked = pa.chunked_array([pa.array([1, 2], type=pa.int32()), pa.array([3], type=pa.int32())])
        cast_chunked = cast_array_to_type(chunked, pa.int64())
        self.assertIsInstance(cast_chunked, pa.ChunkedArray)
        self.assertEqual(cast_chunked.type, pa.int64())
        self.assertEqual(cast_chunked.to_pylist(), [1, 2, 3])

        # Null array cast
        self.assertEqual(cast_array_to_type(pa.nulls(3), pa.string()).type, pa.string())

        # Timestamp/time ns -> us
        ts_ns = pa.array([datetime.datetime(2026, 1, 1, 12, 0)], type=pa.timestamp("ns"))
        self.assertEqual(cast_array_to_type(ts_ns, pa.timestamp("us")).type, pa.timestamp("us"))
        tm_ns = pa.array([datetime.time(12, 30)], type=pa.time64("ns"))
        self.assertEqual(cast_array_to_type(tm_ns, pa.time64("us")).type, pa.time64("us"))

        # Struct with case-insensitive match, missing field, and null mask
        s_arr = pa.array([{"A": 1}, None], type=pa.struct([pa.field("A", pa.int32())]))
        target_struct = pa.struct([pa.field("a", pa.int64()), pa.field("b", pa.string())])
        cast_s = cast_array_to_type(s_arr, target_struct)
        self.assertEqual(cast_s.to_pylist(), [{"a": 1, "b": None}, None])

        # Sliced ListArray and LargeListArray with nulls (non-zero offset regression)
        sliced_list = pa.array([[1, 2], None, [3, 4, 5]], type=pa.list_(pa.int64())).slice(1, 2)
        cast_list = cast_array_to_type(sliced_list, pa.list_(pa.int32()))
        self.assertEqual(cast_list.type, pa.list_(pa.int32()))
        self.assertEqual(cast_list.to_pylist(), [None, [3, 4, 5]])

        sliced_large = pa.array([[1, 2], None, [3, 4, 5]], type=pa.large_list(pa.int64())).slice(1, 2)
        cast_to_regular = cast_array_to_type(sliced_large, pa.list_(pa.int32()))
        self.assertEqual(cast_to_regular.to_pylist(), [None, [3, 4, 5]])

        empty_list = pa.array([], type=pa.list_(pa.int64()))
        self.assertEqual(cast_array_to_type(empty_list, pa.list_(pa.int32())).to_pylist(), [])

        # Sliced FixedSizeListArray -> variable-size list
        sliced_fsl = pa.array([[1, 2], None, [3, 4]], type=pa.list_(pa.int64(), 2)).slice(1, 2)
        cast_fsl = cast_array_to_type(sliced_fsl, pa.list_(pa.int32()))
        self.assertEqual(cast_fsl.type, pa.list_(pa.int32()))
        self.assertEqual(cast_fsl.to_pylist(), [None, [3, 4]])

        # Sliced MapArray
        sliced_map = pa.array([[("a", 1)], [("b", 2), ("c", 3)], [("d", 4)]], type=pa.map_(pa.string(), pa.int64())).slice(1, 2)
        cast_map = cast_array_to_type(sliced_map, pa.map_(pa.string(), pa.int32()))
        self.assertEqual(cast_map.to_pylist(), [[("b", 2), ("c", 3)], [("d", 4)]])

    def test_uuid_cast_and_repeat_arrow_scalar(self):
        u1 = UUID("550e8400-e29b-41d4-a716-446655440000")
        u2 = UUID("123e4567-e89b-12d3-a456-426614174000")
        uuid_type = pa.uuid()

        # From string array
        from_str = cast_array_to_type(pa.array([str(u1), None, str(u2)], type=pa.string()), uuid_type)
        self.assertEqual(from_str.type, uuid_type)
        self.assertEqual(from_str.to_pylist(), [u1, None, u2])

        # From binary(16) array
        from_bin = cast_array_to_type(pa.array([u1.bytes, None], type=pa.binary(16)), uuid_type)
        self.assertEqual(from_bin.type, uuid_type)
        self.assertEqual(from_bin.to_pylist(), [u1, None])

        # From all-null array
        from_null = cast_array_to_type(pa.nulls(2), uuid_type)
        self.assertEqual(from_null.type, uuid_type)
        self.assertEqual(from_null.to_pylist(), [None, None])

        # repeat_arrow_scalar with UUID, string, bytes, and 0 rows
        self.assertEqual(repeat_arrow_scalar(u1, 3, uuid_type).to_pylist(), [u1, u1, u1])
        self.assertEqual(repeat_arrow_scalar(str(u2), 2, uuid_type).to_pylist(), [u2, u2])
        self.assertEqual(repeat_arrow_scalar(u1.bytes, 2, uuid_type).to_pylist(), [u1, u1])
        self.assertEqual(len(repeat_arrow_scalar(u1, 0, uuid_type)), 0)
        self.assertEqual(repeat_arrow_scalar(None, 2, uuid_type).to_pylist(), [None, None])
        self.assertEqual(
            repeat_arrow_scalar("12:30:45", 2, pa.time64("us")).to_pylist(),
            [datetime.time(12, 30, 45), datetime.time(12, 30, 45)],
        )

    def test_align_arrow_table_to_schema_defaults_and_uuid(self):
        u_default = UUID("550e8400-e29b-41d4-a716-446655440000")
        schema = Schema(
            NestedField(1, "id", LongType(), required=True),
            NestedField(2, "uid", UUIDType(), required=False, initial_default=u_default),
            NestedField(3, "tag", StringType(), required=False, initial_default="init", write_default="wr"),
        )
        stub_tbl = SimpleNamespace(schema=lambda: schema)
        src = pa.table({"ID": pa.array([1, 2], type=pa.int32())})
        aligned = align_arrow_table_to_schema(src, stub_tbl)
        self.assertEqual(aligned.column_names, ["id", "uid", "tag"])
        self.assertEqual(aligned.schema.field("id").type, pa.int64())
        self.assertEqual(aligned.schema.field("uid").type, pa.uuid())
        self.assertEqual(aligned["uid"].to_pylist(), [u_default, u_default])
        self.assertEqual(aligned["tag"].to_pylist(), ["wr", "wr"])

        # Write aligned UUID + add_column default through a real PyIceberg table
        real_tbl = self.catalog.create_table(
            "db.align_tbl",
            Schema(
                NestedField(1, "id", LongType(), required=True),
                NestedField(2, "uid", UUIDType(), required=False),
            ),
        )
        with real_tbl.update_schema() as us:
            us.add_column("tag", StringType(), required=False, default_value="open")
        src_real = pa.table({
            "ID": pa.array([1, 2], type=pa.int32()),
            "uid": pa.array([str(u_default), str(u_default)], type=pa.string()),
        })
        aligned_real = align_arrow_table_to_schema(src_real, real_tbl)
        real_tbl.append(aligned_real)
        read_back = real_tbl.scan().to_arrow().to_pylist()
        self.assertEqual(len(read_back), 2)
        self.assertEqual(read_back[0]["uid"], u_default)
        self.assertEqual(read_back[0]["tag"], "open")

    # ── build_null_safe_match_filter ─────────────────────────────────────────

    def test_build_null_safe_match_filter_and_types(self):
        empty = pa.table({"id": pa.array([], type=pa.int32())})
        self.assertEqual(build_null_safe_match_filter(empty, ["id"]), AlwaysFalse())

        # Single key with regular, None, and NaN
        f_tbl = pa.table({"f": pa.array([1.5, None, float("nan"), 1.5], type=pa.float64())})
        flt = build_null_safe_match_filter(f_tbl, ["f"])
        self.assertIsInstance(flt, Or)

        # Balanced Or recursion depth safety for > 2000 composite keys
        many = pa.table({
            "a": pa.array(list(range(2100)), type=pa.int32()),
            "b": pa.array([x % 7 for x in range(2100)], type=pa.int32()),
        })
        comp_flt = build_null_safe_match_filter(many, ["a", "b"], deduplicated=True)
        comp_schema = Schema(NestedField(1, "a", IntegerType()), NestedField(2, "b", IntegerType()))
        bind_iceberg_expr(comp_schema, comp_flt, case_sensitive=False)

        # Bind across diverse Iceberg types
        u_val = uuid4()
        u_val2 = uuid4()
        typed_tbl = pa.table({
            "d": pa.array([datetime.date(2026, 1, 1), datetime.date(2026, 1, 1)], type=pa.date32()),
            "ts": pa.array([datetime.datetime(2026, 1, 1, 12, 0), datetime.datetime(2026, 1, 1, 12, 0)], type=pa.timestamp("us")),
            "tstz": pa.array([
                datetime.datetime(2026, 1, 1, 12, 0, tzinfo=datetime.timezone.utc),
                datetime.datetime(2026, 1, 1, 12, 0, tzinfo=datetime.timezone.utc),
            ], type=pa.timestamp("us", tz="UTC")),
            "tm": pa.array([datetime.time(12, 30, 0), datetime.time(12, 30, 0)], type=pa.time64("us")),
            "bin": pa.array([b"\x01\x02", b"\x01\x02"], type=pa.binary()),
            "dec": pa.array([Decimal("12.34"), Decimal("12.34")], type=pa.decimal128(10, 2)),
            "u": pa.ExtensionArray.from_storage(pa.uuid(), pa.array([u_val.bytes, u_val2.bytes], type=pa.binary(16))),
        })
        typed_schema = Schema(
            NestedField(1, "d", DateType()),
            NestedField(2, "ts", TimestampType()),
            NestedField(3, "tstz", TimestamptzType()),
            NestedField(4, "tm", TimeType()),
            NestedField(5, "bin", BinaryType()),
            NestedField(6, "dec", DecimalType(10, 2)),
            NestedField(7, "u", UUIDType()),
        )
        for col in typed_tbl.column_names:
            with self.subTest(col=col):
                expr = build_null_safe_match_filter(typed_tbl, [col])
                bind_iceberg_expr(typed_schema, expr, case_sensitive=False)

    # ── extract_pushdown_literal & narrowing regressions ─────────────────────

    def test_extract_pushdown_literal_casts_and_narrowing(self):
        # Decimal quantization & lossy literal rejection
        self.assertEqual(
            extract_pushdown_literal(parse_one("CAST('1.555' AS DECIMAL(10, 2))", dialect=Iceberg), DecimalType(10, 3)),
            (True, Decimal("1.560")),
        )
        self.assertEqual(
            extract_pushdown_literal(parse_one("CAST(-1.555 AS DECIMAL(10, 2))", dialect=Iceberg), DecimalType(10, 2)),
            (True, Decimal("-1.56")),
        )
        self.assertEqual(
            extract_pushdown_literal(parse_one("1", dialect=Iceberg), DecimalType(10, 3)),
            (True, Decimal("1.000")),
        )
        # Bare decimal fractional cast refused; integral accepted
        self.assertEqual(
            extract_pushdown_literal(parse_one("CAST('1.555' AS DECIMAL)", dialect=Iceberg), DecimalType(10, 3)),
            (False, None),
        )
        self.assertEqual(
            extract_pushdown_literal(parse_one("CAST('42' AS DECIMAL)", dialect=Iceberg), DecimalType(10, 3)),
            (True, Decimal("42.000")),
        )
        # Cast precision overflow refused
        self.assertEqual(
            extract_pushdown_literal(parse_one("CAST('999' AS DECIMAL(2, 0))", dialect=Iceberg), DecimalType(10, 0)),
            (False, None),
        )
        # Lossy literal against narrower column scale refused
        self.assertEqual(
            extract_pushdown_literal(parse_one("1.555", dialect=Iceberg), DecimalType(10, 2)),
            (False, None),
        )

        # Integer cast bounds
        self.assertEqual(
            extract_pushdown_literal(parse_one("CAST('127' AS TINYINT)", dialect=Iceberg), IntegerType()),
            (True, 127),
        )
        self.assertEqual(
            extract_pushdown_literal(parse_one("CAST('128' AS TINYINT)", dialect=Iceberg), IntegerType()),
            (False, None),
        )
        self.assertEqual(
            extract_pushdown_literal(parse_one("CAST('9999999999999' AS INT)", dialect=Iceberg), LongType()),
            (False, None),
        )
        self.assertEqual(
            extract_pushdown_literal(parse_one("TRY_CAST(-32768 AS SMALLINT)", dialect=Iceberg), IntegerType()),
            (True, -32768),
        )

        # Float cast rounding on DoubleType
        ok_f, f_val = extract_pushdown_literal(parse_one("CAST(0.1 AS FLOAT)", dialect=Iceberg), DoubleType())
        self.assertTrue(ok_f)
        self.assertNotEqual(f_val, 0.1)
        self.assertTrue(math.isclose(f_val, 0.1, rel_tol=1e-7))

    # ── Pushdown filters & real SqlCatalog regressions ───────────────────────

    def test_native_and_select_pushdown_operators(self):
        schema = Schema(
            NestedField(1, "id", IntegerType(), required=True),
            NestedField(2, "name", StringType(), required=False),
            NestedField(3, "active", BooleanType(), required=False),
            NestedField(4, "f", DoubleType(), required=False),
            NestedField(5, "ts_tz", TimestamptzType(), required=False),
            NestedField(6, "meta", StructType(NestedField(7, "k", StringType(), required=False)), required=False),
            NestedField(8, "my col", IntegerType(), required=False),
        )
        tbl = self.catalog.create_table("db.filt_tbl", schema)

        # Native filter: 3VL NotNull + NotNaN + reversed operands + BETWEEN + IN + LIKE prefix
        where_exp = parse_one(
            "SELECT * FROM db.filt_tbl t WHERE 10 < t.id AND t.name LIKE 'ab%' AND NOT (t.name = 'cd') AND t.active",
            dialect=Iceberg,
        ).args["where"]
        flt = try_native_iceberg_filter(where_exp, "t", tbl)
        self.assertIsNotNone(flt)
        bind_iceberg_expr(schema, flt, case_sensitive=False)

        # Nullable NOT IN -> And(NotNull, NotIn)
        where_not_in = parse_one("SELECT * FROM t WHERE name NOT IN ('a', 'b')", dialect=Iceberg).args["where"]
        flt_not_in = try_native_iceberg_filter(where_not_in, "t", tbl)
        self.assertEqual(flt_not_in, And(NotNull("name"), NotIn("name", ["a", "b"])))

        # Non-prefix LIKE / escaped LIKE rejected in native filter
        where_bad_like = parse_one("SELECT * FROM t WHERE name LIKE '%ab'", dialect=Iceberg).args["where"]
        self.assertIsNone(try_native_iceberg_filter(where_bad_like, "t", tbl))

        # TIMESTAMPTZ and STRUCT columns never push down
        self.assertIsNone(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE ts_tz > '2026-01-01'", dialect=Iceberg).args["where"], "t", tbl)
        )
        self.assertIsNone(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE meta.k = 'x'", dialect=Iceberg).args["where"], "t", tbl)
        )

        # SELECT pushdown accepts AST directly (quoted columns work without Databricks string literal bug)
        cond_ast = parse_one("`my col` = 1 AND f >= 2.5", dialect=Iceberg)
        sel_flt = build_select_pushdown_filter(cond_ast, None, tbl)
        self.assertEqual(sel_flt, And(EqualTo("my col", 1), GreaterThanOrEqual("f", 2.5)))

        # Full float pushdown in build_select_pushdown_filter across all comparison operators
        for sql_cond in (
            "f = 1.5",
            "f != 1.5",
            "f < 1.5",
            "f <= 1.5",
            "f > 1.5",
            "f >= 1.5",
            "f BETWEEN 1.0 AND 2.0",
            "f IN (1.0, 2.0)",
            "f NOT IN (1.0, 2.0)",
            "f IS NULL",
            "f IS NOT NULL",
        ):
            with self.subTest(sql_cond=sql_cond):
                res = build_select_pushdown_filter(sql_cond, None, tbl, Iceberg)
                self.assertIsNotNone(res)

    def test_native_delete_decimal_cast_and_float_nan_regressions(self):
        # Regression 1: DECIMAL(10, 3) DELETE with CAST('1.555' AS DECIMAL(10, 2))
        dec_tbl = self.catalog.create_table(
            "db.dec_tbl",
            Schema(
                NestedField(1, "id", IntegerType(), required=True),
                NestedField(2, "d", DecimalType(10, 3), required=False),
            ),
        )
        dec_tbl.append(align_arrow_table_to_schema(pa.table({
            "id": pa.array([1, 2], type=pa.int32()),
            "d": pa.array([Decimal("1.555"), Decimal("1.560")], type=pa.decimal128(10, 3)),
        }), dec_tbl))
        where_dec = parse_one("DELETE FROM db.dec_tbl WHERE d = CAST('1.555' AS DECIMAL(10, 2))", dialect=Iceberg).args["where"]
        dec_flt = try_native_iceberg_filter(where_dec, "dec_tbl", dec_tbl)
        self.assertIsNotNone(dec_flt)
        dec_tbl.delete(delete_filter=dec_flt, case_sensitive=False)
        remaining = dec_tbl.scan().to_arrow().to_pylist()
        self.assertEqual(remaining, [{"id": 1, "d": Decimal("1.555")}])

        # Regression 2: DoubleType DELETE preserves NaN while pruning non-matching files
        flt_tbl = self.catalog.create_table(
            "db.nan_tbl",
            Schema(
                NestedField(1, "id", IntegerType(), required=True),
                NestedField(2, "f", DoubleType(), required=False),
            ),
        )
        flt_tbl.append(align_arrow_table_to_schema(pa.table({"id": pa.array([1, 2], type=pa.int32()), "f": pa.array([1.0, 2.0], type=pa.float64())}), flt_tbl))
        flt_tbl.append(align_arrow_table_to_schema(pa.table({"id": pa.array([3, 4], type=pa.int32()), "f": pa.array([10.0, float("nan")], type=pa.float64())}), flt_tbl))

        where_flt = parse_one("DELETE FROM db.nan_tbl WHERE f > 5.0", dialect=Iceberg).args["where"]
        nat_flt = try_native_iceberg_filter(where_flt, "nan_tbl", flt_tbl)
        self.assertEqual(nat_flt, And(NotNaN("f"), GreaterThan("f", 5.0)))
        self.assertEqual(len(list(flt_tbl.scan(row_filter=nat_flt).plan_files())), 1)

        flt_tbl.delete(delete_filter=nat_flt, case_sensitive=False)
        rows = sorted(flt_tbl.scan().to_arrow().to_pylist(), key=lambda r: r["id"])
        self.assertEqual([r["id"] for r in rows], [1, 2, 4])
        self.assertTrue(math.isnan(rows[2]["f"]))

    def test_end_to_end_cursor_smoke_after_phase2(self):
        # End-to-end smoke test
        cur = IcebergCursor(self.catalog, flush_threshold_bytes=128 * 1024 * 1024)
        try:
            u = UUID("550e8400-e29b-41d4-a716-446655440000")
            cur.execute(
                "CREATE TABLE db.smoke ("
                "id INT PRIMARY KEY, "
                "d DECIMAL(10, 3), "
                "f DOUBLE, "
                "uid UUID, "
                "tags ARRAY<INT>"
                ")"
            )
            cur.execute("ALTER TABLE db.smoke ADD COLUMN status STRING DEFAULT 'open'")
            cur.execute(f"INSERT INTO db.smoke (id, d, f, uid, tags) VALUES (1, 1.555, 10.0, '{u}', [1, 2]), (2, 1.560, CAST('NaN' AS DOUBLE), '{u}', [3])")
            cur.execute("SELECT id, d, status FROM db.smoke WHERE f > 5.0")
            self.assertEqual(cur.fetchall(), [(1, Decimal("1.555"), "open")])

            cur.execute("UPDATE db.smoke SET d = 2.000 WHERE id = 1")
            cur.execute("DELETE FROM db.smoke WHERE f > 5.0")
            cur.execute("SELECT id, f FROM db.smoke")
            res = cur.fetchall()
            self.assertEqual(len(res), 1)
            self.assertEqual(res[0][0], 2)
            self.assertTrue(math.isnan(res[0][1]))
        finally:
            cur.close()

    def test_adopted_like_boolean_nullsafe_not_isnan_and_nested_struct_pushdown(self):
        schema = Schema(
            NestedField(1, "id", IntegerType(), required=False),
            NestedField(2, "name", StringType(), required=False),
            NestedField(3, "active", BooleanType(), required=False),
            NestedField(4, "req_active", BooleanType(), required=True),
            NestedField(5, "f", DoubleType(), required=False),
            NestedField(6, "req_f", DoubleType(), required=True),
            NestedField(
                7,
                "meta",
                StructType(
                    NestedField(8, "k", StringType(), required=False),
                    NestedField(9, "ts_tz", TimestamptzType(), required=False),
                    NestedField(
                        10,
                        "sub",
                        StructType(NestedField(11, "v", IntegerType(), required=False)),
                        required=False,
                    ),
                ),
                required=False,
            ),
        )
        tbl = self.catalog.create_table("db.adopt_tbl", schema)

        # 1. Wildcard-free LIKE -> EqualTo; wildcard '_' or '%' inside still rejected
        self.assertEqual(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE name LIKE 'exact'", dialect=Iceberg).args["where"], "t", tbl),
            EqualTo("name", "exact"),
        )
        self.assertEqual(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE name LIKE ''", dialect=Iceberg).args["where"], "t", tbl),
            EqualTo("name", ""),
        )
        self.assertEqual(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE name NOT LIKE 'exact'", dialect=Iceberg).args["where"], "t", tbl),
            And(NotNull("name"), NotEqualTo("name", "exact")),
        )
        self.assertEqual(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE name NOT LIKE 'ab%'", dialect=Iceberg).args["where"], "t", tbl),
            And(NotNull("name"), NotStartsWith("name", "ab")),
        )
        for bad_like in ("name LIKE 'a_b'", "name LIKE 'a_b%'", "name LIKE '%ab'", r"name LIKE 'a\%'"):
            with self.subTest(bad_like=bad_like):
                self.assertIsNone(
                    try_native_iceberg_filter(parse_one(f"SELECT * FROM t WHERE {bad_like}", dialect=Iceberg).args["where"], "t", tbl)
                )

        # 2. IS TRUE / IS FALSE / IS NOT TRUE / IS NOT FALSE
        self.assertEqual(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE req_active IS TRUE", dialect=Iceberg).args["where"], "t", tbl),
            EqualTo("req_active", True),
        )
        self.assertEqual(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE active IS TRUE", dialect=Iceberg).args["where"], "t", tbl),
            And(NotNull("active"), EqualTo("active", True)),
        )
        self.assertEqual(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE active IS NOT TRUE", dialect=Iceberg).args["where"], "t", tbl),
            Or(IsNull("active"), And(NotNull("active"), NotEqualTo("active", True))),
        )
        self.assertEqual(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE req_active IS NOT FALSE", dialect=Iceberg).args["where"], "t", tbl),
            NotEqualTo("req_active", False),
        )

        # 3. NullSafeEQ (<=> / IS NOT DISTINCT FROM) and NullSafeNEQ (IS DISTINCT FROM)
        self.assertEqual(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE id <=> 5", dialect=Iceberg).args["where"], "t", tbl),
            And(NotNull("id"), EqualTo("id", 5)),
        )
        self.assertEqual(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE 5 <=> id", dialect=Iceberg).args["where"], "t", tbl),
            And(NotNull("id"), EqualTo("id", 5)),
        )
        self.assertEqual(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE id IS NOT DISTINCT FROM NULL", dialect=Iceberg).args["where"], "t", tbl),
            IsNull("id"),
        )
        self.assertEqual(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE id IS DISTINCT FROM NULL", dialect=Iceberg).args["where"], "t", tbl),
            NotNull("id"),
        )
        self.assertEqual(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE id IS DISTINCT FROM 5", dialect=Iceberg).args["where"], "t", tbl),
            Or(IsNull("id"), And(NotNull("id"), NotEqualTo("id", 5))),
        )
        self.assertIsNone(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE f <=> 5.0", dialect=Iceberg).args["where"], "t", tbl)
        )

        # 4. NOT isnan(f) / f IS NOT NAN (and bare isnan(f) / double-negation safely rejected)
        self.assertEqual(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE NOT isnan(f)", dialect=Iceberg).args["where"], "t", tbl),
            And(NotNull("f"), NotNaN("f")),
        )
        self.assertEqual(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE f IS NOT NAN", dialect=Iceberg).args["where"], "t", tbl),
            And(NotNull("f"), NotNaN("f")),
        )
        self.assertEqual(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE NOT isnan(req_f)", dialect=Iceberg).args["where"], "t", tbl),
            NotNaN("req_f"),
        )
        for unsafe_nan in ("isnan(f)", "f IS NAN", "NOT (NOT isnan(f))", "NOT (NOT isnan(f) OR id = 1)"):
            with self.subTest(unsafe_nan=unsafe_nan):
                self.assertIsNone(
                    try_native_iceberg_filter(parse_one(f"SELECT * FROM t WHERE {unsafe_nan}", dialect=Iceberg).args["where"], "t", tbl)
                )
                self.assertIsNone(
                    build_select_pushdown_filter(parse_one(unsafe_nan, dialect=Iceberg), "t", tbl)
                )

        # 5. Nested struct pushdown allowed ONLY in build_select_pushdown_filter, never try_native_iceberg_filter
        self.assertIsNone(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE meta.k = 'alpha'", dialect=Iceberg).args["where"], "t", tbl)
        )
        self.assertEqual(
            build_select_pushdown_filter(parse_one("meta.k = 'alpha'", dialect=Iceberg), "t", tbl),
            EqualTo("meta.k", "alpha"),
        )
        self.assertEqual(
            build_select_pushdown_filter(parse_one("t.meta.k LIKE 'al%'", dialect=Iceberg), "t", tbl),
            StartsWith("meta.k", "al"),
        )
        self.assertEqual(
            build_select_pushdown_filter(parse_one("t.meta.sub.v > 15 AND meta.k IS NULL", dialect=Iceberg), "t", tbl),
            And(GreaterThan("meta.sub.v", 15), IsNull("meta.k")),
        )
        self.assertIsNone(
            build_select_pushdown_filter(parse_one("meta.ts_tz > '2026-01-01'", dialect=Iceberg), "t", tbl)
        )
        self.assertIsNone(
            build_select_pushdown_filter(parse_one("meta.sub IS NULL", dialect=Iceberg), "t", tbl)
        )

    def test_adopted_predicates_real_sqlcatalog_execution(self):
        # Boolean IS NOT TRUE / IS FALSE delete
        btbl = self.catalog.create_table(
            "db.bool_tbl",
            Schema(NestedField(1, "id", IntegerType(), required=True), NestedField(2, "b", BooleanType(), required=False)),
        )
        btbl.append(align_arrow_table_to_schema(pa.table({
            "id": pa.array([1, 2, 3], type=pa.int32()),
            "b": pa.array([True, False, None], type=pa.bool_()),
        }), btbl))
        flt_not_true = try_native_iceberg_filter(
            parse_one("DELETE FROM db.bool_tbl WHERE b IS NOT TRUE", dialect=Iceberg).args["where"], "bool_tbl", btbl
        )
        btbl.delete(delete_filter=flt_not_true, case_sensitive=False)
        self.assertEqual(btbl.scan().to_arrow().to_pylist(), [{"id": 1, "b": True}])

        # IS DISTINCT FROM delete on nullable int
        ntbl = self.catalog.create_table(
            "db.ns_tbl",
            Schema(NestedField(1, "id", IntegerType(), required=False)),
        )
        ntbl.append(pa.table({"id": pa.array([1, 2, None], type=pa.int32())}))
        flt_distinct = try_native_iceberg_filter(
            parse_one("DELETE FROM db.ns_tbl WHERE id IS DISTINCT FROM 1", dialect=Iceberg).args["where"], "ns_tbl", ntbl
        )
        ntbl.delete(delete_filter=flt_distinct, case_sensitive=False)
        self.assertEqual(ntbl.scan().to_arrow().to_pylist(), [{"id": 1}])

        # NOT isnan(f) scan & delete on [1.0, NaN, None]
        ftbl = self.catalog.create_table(
            "db.not_nan_tbl",
            Schema(NestedField(1, "id", IntegerType(), required=True), NestedField(2, "f", DoubleType(), required=False)),
        )
        ftbl.append(align_arrow_table_to_schema(pa.table({
            "id": pa.array([1, 2, 3], type=pa.int32()),
            "f": pa.array([1.0, float("nan"), None], type=pa.float64()),
        }), ftbl))
        scan_not_nan = build_select_pushdown_filter(parse_one("NOT isnan(f)", dialect=Iceberg), None, ftbl)
        self.assertEqual(ftbl.scan(row_filter=scan_not_nan).to_arrow().to_pylist(), [{"id": 1, "f": 1.0}])
        del_not_nan = try_native_iceberg_filter(
            parse_one("DELETE FROM db.not_nan_tbl WHERE f IS NOT NAN", dialect=Iceberg).args["where"], "not_nan_tbl", ftbl
        )
        ftbl.delete(delete_filter=del_not_nan, case_sensitive=False)
        rem = sorted(ftbl.scan().to_arrow().to_pylist(), key=lambda r: r["id"])
        self.assertEqual([r["id"] for r in rem], [2, 3])
        self.assertTrue(math.isnan(rem[0]["f"]))
        self.assertIsNone(rem[1]["f"])

        # Nested struct scan via build_select_pushdown_filter
        stbl = self.catalog.create_table(
            "db.struct_tbl",
            Schema(
                NestedField(1, "id", IntegerType(), required=True),
                NestedField(
                    2,
                    "meta",
                    StructType(
                        NestedField(3, "k", StringType(), required=False),
                        NestedField(4, "sub", StructType(NestedField(5, "v", IntegerType(), required=False)), required=False),
                    ),
                    required=False,
                ),
            ),
        )
        stbl.append(align_arrow_table_to_schema(pa.table({
            "id": pa.array([1, 2, 3, 4], type=pa.int32()),
            "meta": pa.array(
                [{"k": "alpha", "sub": {"v": 10}}, {"k": "beta", "sub": {"v": 20}}, {"k": None, "sub": None}, None],
                type=pa.struct([pa.field("k", pa.string()), pa.field("sub", pa.struct([pa.field("v", pa.int32())]))]),
            ),
        }), stbl))
        sf = build_select_pushdown_filter(parse_one("t.meta.sub.v > 15 AND meta.k = 'beta'", dialect=Iceberg), "t", stbl)
        self.assertEqual([r["id"] for r in stbl.scan(row_filter=sf, case_sensitive=False).to_arrow().to_pylist()], [2])

    # ── Cast edge cases ──────────────────────────────────────────────────────

    def test_cast_dictionary_string_array_to_uuid(self):
        u = UUID("550e8400-e29b-41d4-a716-446655440000")
        dict_arr = pa.array([str(u), None], type=pa.string()).dictionary_encode()
        res = cast_array_to_type(dict_arr, pa.uuid())
        self.assertEqual(res.type, pa.uuid())
        self.assertEqual(res.to_pylist(), [u, None])

    def test_cast_struct_array_ignores_masked_null_child_values(self):
        child = pa.array(["550e8400-e29b-41d4-a716-446655440000", "NOT_A_UUID"], type=pa.string())
        s = pa.StructArray.from_arrays([child], names=["u"], mask=pa.array([False, True]))
        res = cast_array_to_type(s, pa.struct([pa.field("u", pa.uuid())]))
        self.assertEqual(res.to_pylist(), [{"u": UUID("550e8400-e29b-41d4-a716-446655440000")}, None])

    def test_float_neq_notin_notnull_and_or_pushdown(self):
        schema = Schema(
            NestedField(1, "id", IntegerType(), required=False),
            NestedField(2, "f", DoubleType(), required=False),
            NestedField(3, "req_f", DoubleType(), required=True),
        )
        tbl = self.catalog.create_table("db.flt_push_tbl", schema)

        self.assertEqual(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE f != 1.0", dialect=Iceberg).args["where"], "t", tbl),
            And(NotNull("f"), Or(IsNaN("f"), NotEqualTo("f", 1.0))),
        )
        self.assertEqual(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE req_f != 1.0", dialect=Iceberg).args["where"], "t", tbl),
            Or(IsNaN("req_f"), NotEqualTo("req_f", 1.0)),
        )
        self.assertEqual(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE f NOT IN (1.0, 2.0)", dialect=Iceberg).args["where"], "t", tbl),
            And(NotNull("f"), Or(IsNaN("f"), NotIn("f", [1.0, 2.0]))),
        )
        self.assertEqual(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE NOT (f = 1.0)", dialect=Iceberg).args["where"], "t", tbl),
            And(NotNull("f"), Or(IsNaN("f"), NotEqualTo("f", 1.0))),
        )
        self.assertEqual(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE f IS NOT NULL", dialect=Iceberg).args["where"], "t", tbl),
            And(NotNull("f"), Or(IsNaN("f"), NotNaN("f"))),
        )
        self.assertEqual(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE id = 1 OR f != 1.0", dialect=Iceberg).args["where"], "t", tbl),
            Or(And(NotNull("id"), EqualTo("id", 1)), And(NotNull("f"), Or(IsNaN("f"), NotEqualTo("f", 1.0)))),
        )
        self.assertIsNone(
            try_native_iceberg_filter(parse_one("SELECT * FROM t WHERE id = 1 OR f IS NULL", dialect=Iceberg).args["where"], "t", tbl)
        )

        # SELECT pushdown relaxes float != / NOT IN so [1.0, NaN] row groups never hide NaN
        self.assertEqual(build_select_pushdown_filter("f != 1.0", "t", tbl, Iceberg), NotNull("f"))
        self.assertEqual(build_select_pushdown_filter("f NOT IN (1.0, 2.0)", "t", tbl, Iceberg), NotNull("f"))
        self.assertIsNone(build_select_pushdown_filter("req_f != 1.0", "t", tbl, Iceberg))

        # Execute against real Parquet files including a mixed [1.0, NaN] file
        real_tbl = self.catalog.create_table("db.flt_real_tbl", schema)
        file1 = pa.table(
            {
                "id": pa.array([1, 2], type=pa.int32()),
                "f": pa.array([1.0, float("nan")], type=pa.float64()),
                "req_f": pa.array([1.0, float("nan")], type=pa.float64()),
            },
            schema=schema.as_arrow(),
        )
        file2 = pa.table(
            {
                "id": pa.array([3, 4], type=pa.int32()),
                "f": pa.array([10.0, None], type=pa.float64()),
                "req_f": pa.array([10.0, 20.0], type=pa.float64()),
            },
            schema=schema.as_arrow(),
        )
        real_tbl.append(file1)
        real_tbl.append(file2)

        sel_flt = build_select_pushdown_filter("f != 1.0", None, real_tbl, Iceberg)
        scanned_ids = sorted(r["id"] for r in real_tbl.scan(row_filter=sel_flt).to_arrow().to_pylist())
        self.assertEqual(scanned_ids, [1, 2, 3])  # NaN (id=2) is NOT dropped; DuckDB then filters out id=1

        del_flt = try_native_iceberg_filter(parse_one("DELETE FROM t WHERE f != 1.0", dialect=Iceberg).args["where"], "t", real_tbl)
        real_tbl.delete(delete_filter=del_flt, case_sensitive=False)
        rem_ids = sorted(r["id"] for r in real_tbl.scan().to_arrow().to_pylist())
        self.assertEqual(rem_ids, [1, 4])

        # Verify OR on nullable int keeps expected NULL semantics under delete()
        int_tbl = self.catalog.create_table(
            "db.int_or_del",
            Schema(
                NestedField(1, "id", IntegerType(), required=True),
                NestedField(2, "a", IntegerType(), required=False),
                NestedField(3, "b", IntegerType(), required=False),
            ),
        )
        int_tbl.append(
            pa.table(
                {
                    "id": pa.array([1, 2, 3, 4], type=pa.int32()),
                    "a": pa.array([1, 2, None, None], type=pa.int32()),
                    "b": pa.array([None, 2, 2, None], type=pa.int32()),
                },
                schema=int_tbl.schema().as_arrow(),
            )
        )
        or_flt = try_native_iceberg_filter(parse_one("DELETE FROM t WHERE a = 1 OR b = 2", dialect=Iceberg).args["where"], "t", int_tbl)
        int_tbl.delete(delete_filter=or_flt, case_sensitive=False)
        self.assertEqual([r["id"] for r in int_tbl.scan().to_arrow().to_pylist()], [4])

    def test_cast_sliced_map_array_ignores_out_of_slice_entries(self):
        u = uuid4()
        m = pa.array([[("NOT_A_UUID", 1)], None, [(str(u), 2)]], type=pa.map_(pa.string(), pa.int64())).slice(1, 2)
        res = cast_array_to_type(m, pa.map_(pa.uuid(), pa.int32()))
        self.assertEqual(res.to_pylist(), [None, [(u, 2)]])

    def test_cast_uuid_array_to_string(self):
        u = uuid4()
        u_arr = pa.ExtensionArray.from_storage(pa.uuid(), pa.array([u.bytes, None], type=pa.binary(16)))
        res = cast_array_to_type(u_arr, pa.string())
        self.assertEqual(res.to_pylist(), [str(u), None])

    def test_extract_pushdown_literal_huge_int_for_float_no_overflow(self):
        huge = "9" * 400
        self.assertEqual(extract_pushdown_literal(parse_one(huge, dialect=Iceberg), DoubleType()), (False, None))
        tbl = self.catalog.create_table("db.huge_f", Schema(NestedField(1, "f", DoubleType(), required=False)))
        self.assertIsNone(build_select_pushdown_filter(f"f < {huge}", None, tbl, Iceberg))
        self.assertIsNone(
            try_native_iceberg_filter(parse_one(f"SELECT * FROM t WHERE f < {huge}", dialect=Iceberg).args["where"], "t", tbl)
        )

    def test_not_float_lt_matches_nan_in_native_and_select_pushdown(self):
        schema = Schema(
            NestedField(1, "id", IntegerType(), required=True),
            NestedField(2, "f", DoubleType(), required=False),
        )
        tbl = self.catalog.create_table("db.not_lt_nan", schema)
        tbl.append(
            align_arrow_table_to_schema(
                pa.table({
                    "id": pa.array([1, 2, 3, 4], type=pa.int32()),
                    "f": pa.array([1.0, 10.0, float("nan"), None], type=pa.float64()),
                }),
                tbl,
            )
        )

        sel_flt = build_select_pushdown_filter(parse_one("NOT (f < 5.0)", dialect=Iceberg), None, tbl)
        scanned = tbl.scan(row_filter=sel_flt).to_arrow().to_pylist() if sel_flt is not None else tbl.scan().to_arrow().to_pylist()
        scanned_ids = sorted(r["id"] for r in scanned)
        self.assertIn(2, scanned_ids)
        self.assertIn(3, scanned_ids)

        del_flt = try_native_iceberg_filter(
            parse_one("DELETE FROM db.not_lt_nan WHERE NOT (f < 5.0)", dialect=Iceberg).args["where"],
            "not_lt_nan",
            tbl,
        )
        if del_flt is not None:
            tbl.delete(delete_filter=del_flt, case_sensitive=False)
            rem_ids = sorted(r["id"] for r in tbl.scan().to_arrow().to_pylist())
            self.assertEqual(rem_ids, [1, 4])

    def test_cast_sliced_map_array_with_leading_empty_preserves_entries(self):
        m = pa.array([[], [("a", 1)], [("b", 2)]], type=pa.map_(pa.string(), pa.int64())).slice(1, 2)
        res = cast_array_to_type(m, pa.map_(pa.string(), pa.int32()))
        self.assertEqual(res.to_pylist(), [[("a", 1)], [("b", 2)]])

    def test_cast_sliced_list_array_with_leading_empty_and_null_mask(self):
        lst = pa.array([[], [1, 2], None, [3]], type=pa.list_(pa.int64())).slice(1, 3)
        res = cast_array_to_type(lst, pa.list_(pa.int32()))
        self.assertEqual(res.to_pylist(), [[1, 2], None, [3]])

    def test_cast_struct_array_with_null_mask_and_uuid_child_to_string(self):
        u1, u2 = uuid4(), uuid4()
        child = pa.ExtensionArray.from_storage(pa.uuid(), pa.array([u1.bytes, u2.bytes], type=pa.binary(16)))
        s = pa.StructArray.from_arrays([child], names=["u"], mask=pa.array([False, True]))
        res = cast_array_to_type(s, pa.struct([pa.field("u", pa.string())]))
        self.assertEqual(res.to_pylist(), [{"u": str(u1)}, None])

    def test_cast_and_repeat_integer_to_narrow_decimal(self):
        self.assertEqual(
            cast_array_to_type(pa.array([12], type=pa.int32()), pa.decimal128(10, 2)).to_pylist(),
            [Decimal("12.00")],
        )
        self.assertEqual(
            cast_array_to_type(pa.array([12], type=pa.int64()), pa.decimal128(10, 2)).to_pylist(),
            [Decimal("12.00")],
        )
        self.assertEqual(
            repeat_arrow_scalar(12, 2, pa.decimal128(10, 2)).to_pylist(),
            [Decimal("12.00"), Decimal("12.00")],
        )
        cur = IcebergCursor(self.catalog, flush_threshold_bytes=128 * 1024 * 1024)
        try:
            cur.execute("CREATE TABLE db.dec_int (id INT, price DECIMAL(10, 2))")
            cur.execute("INSERT INTO db.dec_int VALUES (1, 12)")
            cur.execute("SELECT id, price FROM db.dec_int")
            self.assertEqual(cur.fetchall(), [(1, Decimal("12.00"))])
        finally:
            cur.close()

    def test_native_delete_out_of_range_int_and_bigint_preserves_null_rows(self):
        cur = IcebergCursor(self.catalog, flush_threshold_bytes=128 * 1024 * 1024)
        try:
            cur.execute("CREATE TABLE db.ovf_i1 (id INT, v INT)")
            cur.execute("INSERT INTO db.ovf_i1 VALUES (1, 10), (2, NULL)")
            cur.execute("DELETE FROM db.ovf_i1 WHERE v < 3000000000")
            cur.execute("SELECT id, v FROM db.ovf_i1")
            self.assertEqual(cur.fetchall(), [(2, None)])

            cur.execute("CREATE TABLE db.ovf_i2 (id INT, v INT)")
            cur.execute("INSERT INTO db.ovf_i2 VALUES (1, 10), (2, NULL)")
            cur.execute("DELETE FROM db.ovf_i2 WHERE v > -3000000000")
            cur.execute("SELECT id, v FROM db.ovf_i2")
            self.assertEqual(cur.fetchall(), [(2, None)])

            cur.execute("CREATE TABLE db.ovf_i3 (id INT, v INT)")
            cur.execute("INSERT INTO db.ovf_i3 VALUES (1, 10), (2, NULL)")
            cur.execute("DELETE FROM db.ovf_i3 WHERE v BETWEEN -3000000000 AND 3000000000")
            cur.execute("SELECT id, v FROM db.ovf_i3")
            self.assertEqual(cur.fetchall(), [(2, None)])

            cur.execute("CREATE TABLE db.ovf_b1 (id INT, v BIGINT)")
            cur.execute("INSERT INTO db.ovf_b1 VALUES (1, 10), (2, NULL)")
            cur.execute("DELETE FROM db.ovf_b1 WHERE v < 99999999999999999999")
            cur.execute("SELECT id, v FROM db.ovf_b1")
            self.assertEqual(cur.fetchall(), [(2, None)])
        finally:
            cur.close()

    def test_float32_pushdown_does_not_drop_matching_rows(self):
        cur = IcebergCursor(self.catalog, flush_threshold_bytes=128 * 1024 * 1024)
        try:
            cur.execute("CREATE TABLE db.f32_push (id INT, f FLOAT)")
            cur.execute(
                "INSERT INTO db.f32_push VALUES "
                "(1, CAST(0.1 AS FLOAT)), (2, CAST(16777216 AS FLOAT)), (3, CAST(0.5 AS FLOAT))"
            )
            cur.execute("SELECT id FROM db.f32_push WHERE f = 0.1")
            self.assertEqual(cur.fetchall(), [(1,)])

            cur.execute("SELECT id FROM db.f32_push WHERE f = 16777217")
            self.assertEqual(cur.fetchall(), [(2,)])

            cur.execute("DELETE FROM db.f32_push WHERE f = 0.1")
            cur.execute("SELECT id FROM db.f32_push ORDER BY id")
            self.assertEqual(cur.fetchall(), [(2,), (3,)])
        finally:
            cur.close()

    def test_insert_duckdb_map_column_does_not_abort_in_cast_array_to_type(self):
        script = (
            "import shutil, tempfile\n"
            "from pyiceberg.catalog.sql import SqlCatalog\n"
            "from engines.iceberg.client import IcebergCursor\n"
            "tmp = tempfile.mkdtemp(prefix='test_iceberg_map_abort_')\n"
            "try:\n"
            "    cat = SqlCatalog('default', uri=f'sqlite:///{tmp}/catalog.db', warehouse=f'file://{tmp}/warehouse')\n"
            "    cat.create_namespace('db')\n"
            "    cur = IcebergCursor(cat, flush_threshold_bytes=128 * 1024 * 1024)\n"
            "    try:\n"
            "        cur.execute('CREATE TABLE db.m_tbl (id INT, m MAP<STRING, INT>)')\n"
            "        cur.execute(\"INSERT INTO db.m_tbl SELECT 1, MAP('k', 1)\")\n"
            "        cur.execute('SELECT id, m FROM db.m_tbl')\n"
            "        rows = cur.fetchall()\n"
            "        assert rows == [(1, {'k': 1})], f'Unexpected rows: {rows}'\n"
            "    finally:\n"
            "        cur.close()\n"
            "finally:\n"
            "    shutil.rmtree(tmp, ignore_errors=True)\n"
        )
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
        self.assertEqual(
            proc.returncode,
            0,
            f"Child process aborted/failed (rc={proc.returncode}): {proc.stderr}",
        )

    def test_uuid_where_predicate_works_in_select_update_and_delete(self):
        cur = IcebergCursor(self.catalog, flush_threshold_bytes=128 * 1024 * 1024)
        u1 = "12345678-1234-5678-1234-567812345678"
        u2 = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        try:
            cur.execute("CREATE TABLE db.tu (id INT, u UUID, v INT)")
            cur.execute(f"INSERT INTO db.tu VALUES (1, '{u1}', 10), (2, '{u2}', 20), (3, NULL, 30)")

            cur.execute(f"SELECT id, v FROM db.tu WHERE u = '{u1}'")
            self.assertEqual(cur.fetchall(), [(1, 10)])

            cur.execute(f"UPDATE db.tu SET v = 99 WHERE u = '{u1}'")
            cur.execute("SELECT id, v FROM db.tu ORDER BY id")
            self.assertEqual(cur.fetchall(), [(1, 99), (2, 20), (3, 30)])

            cur.execute(f"DELETE FROM db.tu WHERE u = '{u2}'")
            cur.execute("SELECT id, v FROM db.tu ORDER BY id")
            self.assertEqual(cur.fetchall(), [(1, 99), (3, 30)])
        finally:
            cur.close()

    def test_scientific_double_literal_on_float32_does_not_drop_or_overdelete(self):
        cur = IcebergCursor(self.catalog, flush_threshold_bytes=128 * 1024 * 1024)
        try:
            cur.execute("CREATE TABLE db.f32_sci (id INT, f FLOAT)")
            cur.execute("INSERT INTO db.f32_sci VALUES (1, CAST(1.0 AS FLOAT))")

            cur.execute("SELECT id FROM db.f32_sci WHERE f < 1.00000001e0")
            self.assertEqual(cur.fetchall(), [(1,)])

            cur.execute("DELETE FROM db.f32_sci WHERE f = 1.00000001e0")
            cur.execute("SELECT id FROM db.f32_sci")
            self.assertEqual(cur.fetchall(), [(1,)])
        finally:
            cur.close()

    def test_insert_nullable_struct_with_required_child_accepts_null_struct_row(self):
        cur = IcebergCursor(self.catalog, flush_threshold_bytes=128 * 1024 * 1024)
        try:
            cur.execute("CREATE TABLE db.ts_nn (id INT, s STRUCT<a: INT NOT NULL, b: STRING>)")
            cur.execute(
                "INSERT INTO db.ts_nn SELECT 1, NULL UNION ALL SELECT 2, named_struct('a', CAST(10 AS INT), 'b', 'hi')"
            )
            cur.execute("SELECT id, s FROM db.ts_nn ORDER BY id")
            self.assertEqual(cur.fetchall(), [(1, None), (2, {"a": 10, "b": "hi"})])
        finally:
            cur.close()

    def test_list_and_map_is_null_predicates_not_pushed_and_execute_cleanly(self):
        cur = IcebergCursor(self.catalog, flush_threshold_bytes=128 * 1024 * 1024)
        try:
            cur.execute("CREATE TABLE db.coll (id INT, arr ARRAY<INT>, m MAP<STRING, INT>)")
            cur.execute(
                "INSERT INTO db.coll "
                "SELECT 1, ARRAY(1, 2), MAP('a', 1) "
                "UNION ALL SELECT 2, NULL, NULL"
            )

            cur.execute("SELECT id FROM db.coll WHERE arr IS NULL")
            self.assertEqual(cur.fetchall(), [(2,)])

            cur.execute("SELECT id FROM db.coll WHERE arr IS NOT NULL")
            self.assertEqual(cur.fetchall(), [(1,)])

            cur.execute("SELECT id FROM db.coll WHERE m IS NULL")
            self.assertEqual(cur.fetchall(), [(2,)])

            cur.execute("SELECT COUNT(*) FROM db.coll WHERE arr IS NULL")
            self.assertEqual(cur.fetchall(), [(1,)])

            cur.execute("UPDATE db.coll SET id = 20 WHERE arr IS NULL")
            cur.execute("SELECT id FROM db.coll ORDER BY id")
            self.assertEqual(cur.fetchall(), [(1,), (20,)])
        finally:
            cur.close()

    def test_nested_struct_required_leaf_under_nullable_parent_preserves_null_parent_rows(self):
        cur = IcebergCursor(self.catalog, flush_threshold_bytes=128 * 1024 * 1024)
        try:
            cur.execute("CREATE TABLE db.st_req (id INT, meta STRUCT<k: STRING NOT NULL, flag: BOOLEAN NOT NULL>)")
            cur.execute(
                "INSERT INTO db.st_req "
                "SELECT 1, NULL "
                "UNION ALL SELECT 2, named_struct('k', 'a', 'flag', true) "
                "UNION ALL SELECT 3, named_struct('k', 'b', 'flag', false)"
            )

            cur.execute("SELECT id FROM db.st_req WHERE meta.k IS NULL ORDER BY id")
            self.assertEqual(cur.fetchall(), [(1,)])

            cur.execute("SELECT id FROM db.st_req WHERE meta.k IS DISTINCT FROM 'a' ORDER BY id")
            self.assertEqual(cur.fetchall(), [(1,), (3,)])

            cur.execute("SELECT id FROM db.st_req WHERE NOT (meta.flag IS TRUE) ORDER BY id")
            self.assertEqual(cur.fetchall(), [(1,), (3,)])
        finally:
            cur.close()

    def test_null_struct_with_required_child_omitted_or_deeply_nested(self):
        cur = IcebergCursor(self.catalog, flush_threshold_bytes=128 * 1024 * 1024)
        try:
            cur.execute("CREATE TABLE db.st_omit (id INT, s STRUCT<x: INT NOT NULL>)")
            cur.execute("INSERT INTO db.st_omit (id) VALUES (1)")
            cur.execute("SELECT id, s FROM db.st_omit")
            self.assertEqual(cur.fetchall(), [(1, None)])

            cur.execute("CREATE TABLE db.st_deep (id INT, outer_s STRUCT<inner_s: STRUCT<x: INT NOT NULL>>)")
            cur.execute("INSERT INTO db.st_deep VALUES (1, NULL)")
            cur.execute("SELECT id, outer_s FROM db.st_deep")
            self.assertEqual(cur.fetchall(), [(1, None)])
        finally:
            cur.close()

    def test_strip_validity_bitmap_handles_struct_and_list_arrays(self):
        s_arr = pa.StructArray.from_arrays(
            [pa.array([1, 2], type=pa.int32())],
            names=["x"],
            mask=pa.array([False, False]),
        )
        clean_s = _strip_validity_bitmap(s_arr)
        self.assertIsNone(clean_s.buffers()[0])
        self.assertEqual(clean_s.to_pylist(), [{"x": 1}, {"x": 2}])

        l_arr = pa.ListArray.from_arrays(
            pa.array([0, 1, 2], type=pa.int32()),
            pa.array([10, 20], type=pa.int32()),
            mask=pa.array([False, False]),
        )
        clean_l = _strip_validity_bitmap(l_arr)
        self.assertIsNone(clean_l.buffers()[0])
        self.assertEqual(clean_l.to_pylist(), [[10], [20]])

    def test_wide_decimal_literal_exceeding_38_digits_on_float32_does_not_drop_or_overdelete(self):
        cur = IcebergCursor(self.catalog, flush_threshold_bytes=128 * 1024 * 1024)
        lit = "1.00000001000000000000000000000000000000"  # 39 digits -> DOUBLE in DuckDB
        try:
            cur.execute("CREATE TABLE db.f32_wide (id INT, f FLOAT)")
            cur.execute("INSERT INTO db.f32_wide VALUES (1, CAST(1.0 AS FLOAT))")

            cur.execute(f"SELECT id FROM db.f32_wide WHERE f < {lit}")
            self.assertEqual(cur.fetchall(), [(1,)])

            cur.execute(f"DELETE FROM db.f32_wide WHERE f = {lit}")
            cur.execute("SELECT id FROM db.f32_wide")
            self.assertEqual(cur.fetchall(), [(1,)])
        finally:
            cur.close()

    def test_normalize_arrow_schema_converts_non_utc_timestamps_to_utc(self):
        schema = pa.schema(
            [
                pa.field("ts", pa.timestamp("us", tz="America/New_York")),
                pa.field("meta", pa.struct([pa.field("ts", pa.timestamp("us", tz="Asia/Ho_Chi_Minh"))])),
            ]
        )
        norm = normalize_arrow_schema_for_iceberg(schema)
        self.assertEqual(norm.field("ts").type.tz, "UTC")
        self.assertEqual(norm.field("meta").type.field("ts").type.tz, "UTC")
        iceberg_schema = _pyarrow_to_schema_without_ids(norm)
        self.assertIsNotNone(iceberg_schema)

        cur = IcebergCursor(self.catalog, flush_threshold_bytes=128 * 1024 * 1024)
        try:
            cur.execute("CREATE TABLE db.src_tz (id INT, ts TIMESTAMP)")
            cur.execute("INSERT INTO db.src_tz VALUES (1, TIMESTAMP '2024-01-01 00:00:00+00:00')")
            cur._query.conn.execute("SET TimeZone = 'America/New_York'")
            cur.execute("CREATE TABLE db.ctas_tz AS SELECT * FROM db.src_tz")
            cur.execute("SELECT id FROM db.ctas_tz")
            self.assertEqual(cur.fetchall(), [(1,)])
        finally:
            cur.close()

    def test_cast_nullable_struct_with_nested_uuid_children(self):
        u1 = UUID("11111111-1111-1111-1111-111111111111").bytes

        # 1. Nullable outer struct with non-nullable struct<u: uuid> child
        inner_struct = pa.StructArray.from_arrays(
            [pa.ExtensionArray.from_storage(pa.uuid(), pa.array([None, u1], type=pa.binary(16)))],
            fields=[pa.field("u", pa.uuid(), nullable=True)],
            mask=pa.array([True, False]),
        )
        outer_struct_nn = pa.StructArray.from_arrays(
            [inner_struct],
            names=["inner"],
            mask=pa.array([True, False]),
        )
        dst_struct_nn = pa.struct(
            [pa.field("inner", pa.struct([pa.field("u", pa.uuid(), nullable=True)]), nullable=False)]
        )
        res_struct_nn = cast_array_to_type(outer_struct_nn, dst_struct_nn)
        self.assertEqual(res_struct_nn.null_count, 1)

        # 2. Nullable outer struct with non-nullable list<uuid> child
        list_uuid = pa.ListArray.from_arrays(
            pa.array([0, 0, 1], type=pa.int32()),
            pa.ExtensionArray.from_storage(pa.uuid(), pa.array([u1], type=pa.binary(16))),
            mask=pa.array([True, False]),
        )
        outer_list_nn = pa.StructArray.from_arrays(
            [list_uuid],
            names=["lu"],
            mask=pa.array([True, False]),
        )
        dst_list_nn = pa.struct([pa.field("lu", pa.list_(pa.uuid()), nullable=False)])
        res_list_nn = cast_array_to_type(outer_list_nn, dst_list_nn)
        self.assertEqual(res_list_nn.null_count, 1)

        # 3. Nullable outer struct with list<uuid> child cast to list<string>
        dst_list_str = pa.struct([pa.field("lu", pa.list_(pa.string()), nullable=True)])
        res_list_str = cast_array_to_type(outer_list_nn, dst_list_str)
        self.assertEqual(res_list_str.to_pylist(), [None, {"lu": ["11111111-1111-1111-1111-111111111111"]}])

        # 4. End-to-end SQL INSERT with nullable outer struct and non-nullable nested UUID struct
        cur = IcebergCursor(self.catalog, flush_threshold_bytes=128 * 1024 * 1024)
        try:
            cur.execute("CREATE TABLE db.st_uuid (id INT, outer_s STRUCT<inner_s: STRUCT<u: UUID> NOT NULL>)")
            cur.execute(
                """
                INSERT INTO db.st_uuid VALUES
                (1, NULL),
                (2, STRUCT(STRUCT(CAST('11111111-1111-1111-1111-111111111111' AS UUID) AS u) AS inner_s))
                """
            )
            cur.execute("SELECT id, outer_s FROM db.st_uuid ORDER BY id")
            self.assertEqual(
                cur.fetchall(),
                [(1, None), (2, {"inner_s": {"u": UUID("11111111-1111-1111-1111-111111111111")}})],
            )
        finally:
            cur.close()

    def test_between_symmetric_pushdown_select_count_and_delete(self):
        cur = IcebergCursor(self.catalog, flush_threshold_bytes=128 * 1024 * 1024)
        try:
            cur.execute("CREATE TABLE db.bs (id INT, val STRING)")
            cur.execute("INSERT INTO db.bs VALUES (1, 'a'), (3, 'b'), (5, 'c'), (10, 'd')")

            cur.execute("SELECT id FROM db.bs WHERE id BETWEEN SYMMETRIC 5 AND 1 ORDER BY id")
            self.assertEqual(cur.fetchall(), [(1,), (3,), (5,)])

            cur.execute("SELECT COUNT(*) FROM db.bs WHERE id BETWEEN SYMMETRIC 5 AND 1")
            self.assertEqual(cur.fetchone(), (3,))

            cur.execute("DELETE FROM db.bs WHERE id NOT BETWEEN SYMMETRIC 5 AND 1")
            cur.execute("SELECT id FROM db.bs ORDER BY id")
            self.assertEqual(cur.fetchall(), [(1,), (3,), (5,)])
        finally:
            cur.close()

    def test_build_null_safe_match_filter_preserves_unrelated_nan_rows_in_dml(self):
        cur = IcebergCursor(self.catalog, flush_threshold_bytes=128 * 1024 * 1024)
        try:
            # 1. Single-column keyless DELETE
            cur.execute("CREATE TABLE db.d_wipe (f DOUBLE)")
            cur.execute("INSERT INTO db.d_wipe VALUES (1.0), (CAST('NaN' AS DOUBLE))")
            cur.execute("DELETE FROM db.d_wipe WHERE f + 0.0 = 1.0")
            cur.execute("SELECT f FROM db.d_wipe")
            rows = cur.fetchall()
            self.assertEqual(len(rows), 1)
            self.assertTrue(math.isnan(rows[0][0]))

            # 2. Single-column keyless UPDATE
            cur.execute("CREATE TABLE db.u_wipe (f DOUBLE)")
            cur.execute("INSERT INTO db.u_wipe VALUES (1.0), (CAST('NaN' AS DOUBLE))")
            cur.execute("UPDATE db.u_wipe SET f = 2.0 WHERE f + 0.0 = 1.0")
            cur.execute("SELECT f FROM db.u_wipe")
            rows = cur.fetchall()
            self.assertEqual(len(rows), 2)
            self.assertTrue(any(r[0] == 2.0 for r in rows))
            self.assertTrue(any(isinstance(r[0], float) and math.isnan(r[0]) for r in rows))

            # 3. Composite keyless DELETE
            cur.execute("CREATE TABLE db.comp_wipe (f DOUBLE, v INT)")
            cur.execute("INSERT INTO db.comp_wipe VALUES (1.5, 1), (CAST('NaN' AS DOUBLE), 1)")
            cur.execute("DELETE FROM db.comp_wipe WHERE f + 0.0 = 1.5")
            cur.execute("SELECT f, v FROM db.comp_wipe")
            rows = cur.fetchall()
            self.assertEqual(len(rows), 1)
            self.assertTrue(math.isnan(rows[0][0]))
            self.assertEqual(rows[0][1], 1)

            # 4. MERGE on finite float key
            cur.execute("CREATE TABLE db.m_wipe (f DOUBLE, v INT)")
            cur.execute("INSERT INTO db.m_wipe VALUES (1.0, 10), (CAST('NaN' AS DOUBLE), 20)")
            cur.execute(
                """
                MERGE INTO db.m_wipe t
                USING (SELECT 1.0 AS f, 99 AS v) s
                ON t.f = s.f
                WHEN MATCHED THEN UPDATE SET v = s.v
                """
            )
            cur.execute("SELECT f, v FROM db.m_wipe ORDER BY v")
            rows = cur.fetchall()
            self.assertEqual(len(rows), 2)
            self.assertTrue(math.isnan(rows[0][0]))
            self.assertEqual(rows[0][1], 20)
            self.assertEqual(rows[1], (1.0, 99))
        finally:
            cur.close()

    def test_cast_string_array_and_insert_to_time_column(self):
        casted = cast_array_to_type(pa.array(["12:34:56", None]), pa.time64("us"))
        self.assertEqual(casted.to_pylist(), [datetime.time(12, 34, 56), None])

        cur = IcebergCursor(self.catalog, flush_threshold_bytes=128 * 1024 * 1024)
        try:
            cur.execute("CREATE TABLE db.tm_ins (id INT, tm TIME)")
            cur.execute("INSERT INTO db.tm_ins VALUES (1, '12:34:56')")
            cur.execute("SELECT id, tm FROM db.tm_ins")
            self.assertEqual(cur.fetchall(), [(1, datetime.time(12, 34, 56))])
        finally:
            cur.close()

    def test_normalize_arrow_schema_handles_time32_and_date64(self):
        src_schema = pa.schema([
            pa.field("t_s", pa.time32("s")),
            pa.field("t_ms", pa.time32("ms")),
            pa.field("d64", pa.date64()),
        ])
        norm = normalize_arrow_schema_for_iceberg(src_schema)
        ice_schema = assign_fresh_schema_ids(_pyarrow_to_schema_without_ids(norm))
        self.assertEqual(ice_schema.find_field("t_s").field_type, TimeType())
        self.assertEqual(ice_schema.find_field("t_ms").field_type, TimeType())
        self.assertEqual(ice_schema.find_field("d64").field_type, DateType())

    def test_strip_validity_bitmap_handles_map_array_and_three_part_pushdown_qualifier(self):
        m = pa.array([[("a", 1)], [("b", 2)]], type=pa.map_(pa.string(), pa.int64()))
        m_with_bm = pa.Array.from_buffers(
            m.type, len(m), [pa.py_buffer(b"\xff"), m.buffers()[1]], null_count=0, children=[m.values]
        )
        stripped = _strip_validity_bitmap(m_with_bm)
        stripped.validate(full=True)
        self.assertIsNone(stripped.buffers()[0])
        self.assertEqual(stripped.to_pylist(), [[("a", 1)], [("b", 2)]])

        schema = Schema(NestedField(1, "id", IntegerType(), required=True))
        tbl = self.catalog.create_table("db.q3", schema)
        where_exp = parse_one("SELECT * FROM db.q3 WHERE db.q3.id = 5", dialect=Iceberg).args["where"]
        self.assertIsNone(try_native_iceberg_filter(where_exp, "q3", tbl, Iceberg))
        filt = try_native_iceberg_filter(where_exp, "q3", tbl, Iceberg, target_qualifiers=("db", "q3"))
        self.assertEqual(filt, EqualTo("id", 5))

    def test_decimal38_high_precision_and_scale_pushdown_does_not_raise_invalid_operation(self):
        cur = IcebergCursor(self.catalog, flush_threshold_bytes=128 * 1024 * 1024)
        try:
            cur.execute("CREATE TABLE db.td38 (id INT, d DECIMAL(38, 30), big DECIMAL(38, 2))")
            cur.execute(
                "INSERT INTO db.td38 VALUES "
                "(1, CAST('1.0' AS DECIMAL(38, 30)), CAST('123456789012345678901234567890.00' AS DECIMAL(38, 2))), "
                "(2, CAST('2.0' AS DECIMAL(38, 30)), CAST('5.00' AS DECIMAL(38, 2)))"
            )
            cur.execute("SELECT id FROM db.td38 WHERE d = 1")
            self.assertEqual(cur.fetchall(), [(1,)])

            cur.execute("SELECT id FROM db.td38 WHERE big = 123456789012345678901234567890")
            self.assertEqual(cur.fetchall(), [(1,)])

            cur.execute("DELETE FROM db.td38 WHERE d = 1")
            cur.execute("SELECT id FROM db.td38 ORDER BY id")
            self.assertEqual(cur.fetchall(), [(2,)])
        finally:
            cur.close()

        ok, val = extract_pushdown_literal(
            parse_one("123456789012345678901234567890.12", dialect=Iceberg),
            DecimalType(38, 2),
        )
        self.assertTrue(ok)
        self.assertEqual(val, Decimal("123456789012345678901234567890.12"))

        ok2, val2 = extract_pushdown_literal(
            parse_one("CAST('0.1' AS DECIMAL(38, 30))", dialect=Iceberg),
            DecimalType(38, 30),
        )
        self.assertTrue(ok2)
        self.assertEqual(val2, Decimal("0.100000000000000000000000000000"))

    def test_rewrap_extension_type_preserves_slice_for_fixed_size_list(self):
        b1, b2, b3 = b"\x01" * 16, b"\x02" * 16, b"\x03" * 16
        raw_fsl = pa.FixedSizeListArray.from_arrays(
            pa.array([b1, b2, b3], type=pa.binary(16)), 1
        ).slice(1)
        rewrapped = _rewrap_extension_type(raw_fsl, pa.list_(pa.uuid(), 1))
        rewrapped.validate(full=True)
        self.assertEqual(len(rewrapped), 2)
        self.assertEqual(rewrapped.to_pylist(), [[UUID(bytes=b2)], [UUID(bytes=b3)]])

    def test_vectorized_uuid_string_casts_and_fixed_size_list_metadata_preservation(self):
        u1 = UUID("01234567-89ab-cdef-0123-456789abcdef")
        u2 = UUID("ffffffff-ffff-ffff-ffff-ffffffffffff")
        for str_type in (pa.string(), pa.large_string(), pa.string_view()):
            base = pa.array([str(u1), None, " 00000000000000000000000000000000 ", str(u2)], type=str_type)
            sliced = base.slice(1, 3)
            ext = cast_array_to_type(sliced, pa.uuid())
            self.assertEqual(ext.to_pylist(), [None, UUID(int=0), u2])
            roundtrip = cast_array_to_type(ext, str_type)
            self.assertEqual(roundtrip.to_pylist(), [None, "00000000-0000-0000-0000-000000000000", str(u2)])

        # Braced UUID fallback + invalid UUID ValueError
        braced = cast_array_to_type(pa.array([f"{{{u1}}}", None]), pa.uuid())
        self.assertEqual(braced.to_pylist(), [u1, None])
        with self.assertRaises(ValueError):
            cast_array_to_type(pa.array(["not-a-uuid"]), pa.uuid())

        # _unwrap_extension_storage preserves value_field metadata/nullability for FixedSizeList
        val_field = pa.field("elem", pa.uuid(), nullable=False, metadata={b"k": b"v"})
        fsl_type = pa.list_(val_field, 1)
        fsl_arr = pa.FixedSizeListArray.from_arrays(
            pa.ExtensionArray.from_storage(pa.uuid(), pa.array([u1.bytes], type=pa.binary(16))),
            type=fsl_type,
        )
        unwrapped = _unwrap_extension_storage(fsl_arr)
        self.assertFalse(unwrapped.type.value_field.nullable)
        self.assertEqual(unwrapped.type.value_field.metadata, {b"k": b"v"})

    def test_strip_validity_bitmap_handles_sliced_struct_array(self):
        s_arr = pa.StructArray.from_arrays(
            [pa.array([1, 2, 3], type=pa.int64())],
            names=["a"],
            mask=pa.array([True, False, False]),
        ).slice(1)
        self.assertEqual(s_arr.null_count, 0)
        self.assertIsNotNone(s_arr.buffers()[0])

        clean_s = _strip_validity_bitmap(s_arr)
        clean_s.validate(full=True)
        self.assertIsNone(clean_s.buffers()[0])
        self.assertEqual(clean_s.to_pylist(), [{"a": 2}, {"a": 3}])

    def test_strip_validity_bitmap_handles_sliced_dictionary_array_without_abort(self):
        script = (
            "import pyarrow as pa\n"
            "from engines.iceberg.arrow import _strip_validity_bitmap\n"
            "d = pa.DictionaryArray.from_arrays(\n"
            "    pa.array([None, 0, 1], type=pa.int32()),\n"
            "    pa.array(['a', 'b']),\n"
            ").slice(1)\n"
            "assert d.null_count == 0 and d.buffers()[0] is not None\n"
            "cleaned = _strip_validity_bitmap(d)\n"
            "cleaned.validate(full=True)\n"
            "assert cleaned.buffers()[0] is None\n"
            "assert cleaned.to_pylist() == ['a', 'b']\n"
        )
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
        self.assertEqual(
            proc.returncode,
            0,
            f"Child process aborted/failed (rc={proc.returncode}): {proc.stderr}",
        )

    def test_cast_string_to_time_accepts_variable_length_iso_fractional_seconds(self):
        arr = pa.array(["12:30:45.5", "01:02:03.12", None], type=pa.string())
        casted = cast_array_to_type(arr, pa.time64("us"))
        self.assertEqual(
            casted.to_pylist(),
            [datetime.time(12, 30, 45, 500000), datetime.time(1, 2, 3, 120000), None],
        )
        repeated = repeat_arrow_scalar("12:30:45.5", 2, pa.time64("us"))
        self.assertEqual(repeated.to_pylist(), [datetime.time(12, 30, 45, 500000)] * 2)

    def test_cast_fixed_size_list_of_strings_to_fixed_size_list_of_uuids(self):
        u1 = UUID("00000000-0000-0000-0000-000000000001")
        u2 = UUID("00000000-0000-0000-0000-000000000002")
        arr = pa.array([[str(u1), str(u2)], None], type=pa.list_(pa.string(), 2))
        casted = cast_array_to_type(arr, pa.list_(pa.uuid(), 2))
        self.assertEqual(casted.to_pylist(), [[u1, u2], None])

    def test_cast_list_and_map_arrays_ignore_masked_null_child_entries(self):
        with self.subTest("list_null_row_with_unparseable_underlying_value"):
            offsets = pa.array([0, 1, 2], type=pa.int32())
            vals = pa.array(["123", "not_an_int"], type=pa.string())
            mask = pa.array([False, True], type=pa.bool_())
            list_arr = pa.ListArray.from_arrays(offsets, vals, mask=mask)
            out = cast_array_to_type(list_arr, pa.list_(pa.int32()))
            self.assertEqual(out.to_pylist(), [[123], None])

        with self.subTest("map_null_row_with_unparseable_underlying_value"):
            offsets = pa.array([0, 1, 2], type=pa.int32())
            entries = pa.StructArray.from_arrays(
                [pa.array(["k1", "k2"], type=pa.string()), pa.array(["10", "not_int"], type=pa.string())],
                fields=[pa.field("key", pa.string(), nullable=False), pa.field("value", pa.string())],
            )
            tmp_list = pa.ListArray.from_arrays(offsets, entries, mask=pa.array([False, True], type=pa.bool_()))
            map_arr = pa.Array.from_buffers(
                pa.map_(pa.string(), pa.string()),
                2,
                tmp_list.buffers()[:2],
                null_count=1,
                children=[entries],
            )
            out = cast_array_to_type(map_arr, pa.map_(pa.string(), pa.int32()))
            self.assertEqual(out.to_pylist(), [[("k1", 10)], None])

        with self.subTest("fixed_size_list_null_row_with_unparseable_child"):
            vals = pa.array(["1", "2", "bad_1", "bad_2"], type=pa.string())
            mask = pa.array([False, True], type=pa.bool_())
            fsl_arr = pa.FixedSizeListArray.from_arrays(vals, list_size=2, mask=mask)
            out = cast_array_to_type(fsl_arr, pa.list_(pa.int32(), 2))
            self.assertEqual(out.to_pylist(), [[1, 2], None])
            out_nn = cast_array_to_type(fsl_arr, pa.list_(pa.field("item", pa.int32(), nullable=False), 2))
            self.assertEqual(out_nn.to_pylist(), [[1, 2], None])

    def test_repeat_arrow_scalar_supports_map_target_type(self):
        map_type = pa.map_(pa.string(), pa.int64())

        with self.subTest("list_of_kv_tuples"):
            arr = repeat_arrow_scalar([("k", 1)], 2, map_type)
            self.assertEqual(arr.type, map_type)
            self.assertEqual(arr.to_pylist(), [[("k", 1)], [("k", 1)]])

        with self.subTest("dict"):
            arr = repeat_arrow_scalar({"k": 1}, 2, map_type)
            self.assertEqual(arr.type, map_type)
            self.assertEqual(arr.to_pylist(), [[("k", 1)], [("k", 1)]])

        with self.subTest("empty_map"):
            arr = repeat_arrow_scalar([], 2, map_type)
            self.assertEqual(arr.type, map_type)
            self.assertEqual(arr.to_pylist(), [[], []])

    def test_repeat_arrow_scalar_uuid_to_iceberg_binary_type(self):
        u = UUID("11111111-1111-1111-1111-111111111111")
        binary_arrow_type = Schema(NestedField(1, "b", BinaryType())).as_arrow().field("b").type
        arr = repeat_arrow_scalar(u, 2, binary_arrow_type)
        self.assertEqual(arr.to_pylist(), [u.bytes, u.bytes])

    def test_spillable_arrow_buffer_in_memory_and_spilled_cleanup(self):
        schema = pa.schema([("id", pa.int32()), ("txt", pa.string())])
        c1 = pa.table({"id": pa.array([1, 2], type=pa.int32()), "txt": ["a" * 20, "b" * 20]})
        c2 = pa.table({"id": pa.array([3], type=pa.int32()), "txt": ["c" * 20]})

        with self.subTest("in_memory"):
            with SpillableArrowBuffer(1024 * 1024, prefix="test_mem_") as buf:
                buf.append(c1)
                buf.append(c2)
                self.assertFalse(buf.spilled)
                self.assertEqual(buf.total_rows, 3)
                self.assertEqual(buf.to_table()["id"].to_pylist(), [1, 2, 3])
                self.assertEqual(buf.to_record_batch_reader(schema).read_all()["id"].to_pylist(), [1, 2, 3])

        with self.subTest("spilled_early_break_cleanup_windows"):
            buf = SpillableArrowBuffer(1, prefix="test_spill_")
            buf.append(c1)
            buf.append(c2)
            self.assertTrue(buf.spilled)
            self.assertIsNotNone(buf._tmp_dir)
            tmp_dir_path = buf._tmp_dir.name
            self.assertTrue(os.path.isdir(tmp_dir_path))
            it = buf.iter_tables()
            first = next(it)
            self.assertEqual(first["id"].to_pylist(), [1, 2])
            buf.close()
            self.assertFalse(os.path.exists(tmp_dir_path))

        with self.subTest("spilled_roundtrip_and_chunked"):
            with SpillableArrowBuffer(1, prefix="test_chunk_") as buf:
                buf.append(c1)
                buf.append(c2)
                self.assertEqual([t["id"].to_pylist() for t in buf.iter_tables(max_chunk_bytes=10_000)], [[1, 2, 3]])
                self.assertEqual(buf.to_record_batch_reader(schema).read_all()["id"].to_pylist(), [1, 2, 3])

    def test_compact_masked_list_children_runs(self):
        # Build list arrays with unmasked valid entries around NULL rows that hold masked garbage
        validity = pa.array([True, True, False, True, True, False, True], type=pa.bool_())
        offsets = pa.array([0, 2, 3, 5, 6, 6, 7, 9], type=pa.int32())
        child = pa.array([1, 2, 3, 99, 100, 4, 88, 5, 6], type=pa.int32())
        arr = pa.Array.from_buffers(
            pa.list_(pa.int32()),
            len(validity),
            [validity.buffers()[1], offsets.buffers()[1]],
            null_count=2,
            children=[child],
        )
        new_off, (new_ch,) = _compact_masked_list_children(arr, offsets, child)
        compacted = pa.ListArray.from_arrays(new_off, new_ch, mask=arr.is_null())
        self.assertEqual(compacted.to_pylist(), [[1, 2], [3], None, [4], [], None, [5, 6]])
        self.assertEqual(new_ch.to_pylist(), [1, 2, 3, 4, 5, 6])

        # All-null with masked children -> completely empty child
        v_all_null = pa.array([False, False], type=pa.bool_())
        off_all = pa.array([0, 2, 3], type=pa.int32())
        ch_all = pa.array([10, 20, 30], type=pa.int32())
        arr_all = pa.Array.from_buffers(
            pa.list_(pa.int32()), 2, [v_all_null.buffers()[1], off_all.buffers()[1]], null_count=2, children=[ch_all]
        )
        no2, (nc2,) = _compact_masked_list_children(arr_all, off_all, ch_all)
        self.assertEqual(no2.to_pylist(), [0, 0, 0])
        self.assertEqual(nc2.to_pylist(), [])

    def test_vectorized_iso_time_string_casts_and_edge_cases(self):
        samples = ["12:34:56", " 09:05:01.5 ", "12:34:56.123456789", None]
        expected = [
            datetime.time(12, 34, 56),
            datetime.time(9, 5, 1, 500000),
            datetime.time(12, 34, 56, 123456),
            None,
        ]
        for str_type in (pa.string(), pa.large_string(), pa.string_view()):
            with self.subTest(str_type=str(str_type)):
                out = cast_array_to_type(pa.array(samples, type=str_type), pa.time64("us"))
                self.assertEqual(out.type, pa.time64("us"))
                self.assertEqual(out.to_pylist(), expected)

        with self.subTest("gt_9_fractional_digits_fallback"):
            out = cast_array_to_type(pa.array(["12:34:56.1234567891", None], type=pa.string()), pa.time64("us"))
            self.assertEqual(out.to_pylist(), [datetime.time(12, 34, 56, 123456), None])

        with self.subTest("rejects_timezone_suffix"):
            with self.assertRaises((pa.ArrowInvalid, ValueError)):
                cast_array_to_type(pa.array(["12:34:56Z"], type=pa.string()), pa.time64("us"))

    def test_spillable_arrow_buffer_append_after_finalize_preserves_or_rejects(self):
        buf = SpillableArrowBuffer(threshold_bytes=1)
        t1 = pa.table({"id": pa.array([1, 2], type=pa.int32())})
        t2 = pa.table({"id": pa.array([3, 4], type=pa.int32())})
        buf.append(t1)
        first_dir = buf._tmp_dir.name
        try:
            res1 = buf.to_table()
            self.assertEqual(res1["id"].to_pylist(), [1, 2])
            try:
                buf.append(t2)
            except (RuntimeError, ValueError):
                return
            res2 = buf.to_table()
            self.assertEqual(res2.num_rows, buf.total_rows)
            self.assertEqual(res2["id"].to_pylist(), [1, 2, 3, 4])
        finally:
            buf.close()
            shutil.rmtree(first_dir, ignore_errors=True)

    def test_ctas_uint32_widens_to_long_without_int32_overflow(self):
        cur = IcebergCursor(catalog=self.catalog, flush_threshold_bytes=128 * 1024 * 1024)
        try:
            with self.subTest("sql_ctas_uint32"):
                cur.execute("CREATE TABLE db.u32_sql AS SELECT CAST(3000000000 AS UINT) AS x")
                cur.execute("SELECT x FROM db.u32_sql")
                self.assertEqual(cur.fetchall(), [(3000000000,)])

            with self.subTest("dataframe_ctas_uint32"):
                cur.execute(
                    "CREATE TABLE db.u32_df",
                    df=pd.DataFrame({"x": pd.Series([0, 3_000_000_000], dtype="uint32")}),
                )
                cur.execute("SELECT x FROM db.u32_df ORDER BY x")
                self.assertEqual(cur.fetchall(), [(0,), (3000000000,)])

            with self.subTest("nested_struct_and_array_uint32"):
                cur.execute("CREATE TABLE db.u32_struct AS SELECT STRUCT(CAST(3000000000 AS UINT) AS u) AS s")
                cur.execute("SELECT s.u FROM db.u32_struct")
                self.assertEqual(cur.fetchall(), [(3000000000,)])

                cur.execute("CREATE TABLE db.u32_arr AS SELECT ARRAY(CAST(3000000000 AS UINT)) AS a")
                cur.execute("SELECT a[0] FROM db.u32_arr")
                self.assertEqual(cur.fetchall(), [(3000000000,)])
        finally:
            cur.close()

    def test_spillable_arrow_buffer_post_close_state_and_read_behavior(self):
        for threshold in (1024 * 1024, 1):
            with self.subTest(threshold=threshold):
                buf = SpillableArrowBuffer(threshold_bytes=threshold)
                tmp_dir = None
                try:
                    buf.append(pa.table({"id": pa.array([1, 2], type=pa.int32())}))
                    if buf._tmp_dir is not None:
                        tmp_dir = buf._tmp_dir.name
                    buf.close()

                    try:
                        tbl = buf.to_table()
                    except RuntimeError:
                        # Explicit RuntimeError on closed buffer is acceptable
                        pass
                    else:
                        self.assertIsNone(tbl)
                        self.assertEqual(buf.total_rows, 0)
                        self.assertEqual(buf.total_bytes, 0)
                finally:
                    buf.close()
                    if tmp_dir:
                        shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_normalize_arrow_schema_handles_dictionary_encoded_unsupported_value_types(self):
        with self.subTest("schema_normalization"):
            sch = pa.schema([
                pa.field("ts", pa.dictionary(pa.int8(), pa.timestamp("ns"))),
                pa.field("tm", pa.dictionary(pa.int8(), pa.time32("ms"))),
                pa.field("dt", pa.dictionary(pa.int8(), pa.date64())),
                pa.field("u32", pa.dictionary(pa.int8(), pa.uint32())),
            ])
            norm = normalize_arrow_schema_for_iceberg(sch)
            iceberg_schema = _pyarrow_to_schema_without_ids(norm)
            self.assertEqual(len(iceberg_schema.fields), 4)

        with self.subTest("pandas_categorical_timestamp_ns_ctas"):
            cur = IcebergCursor(catalog=self.catalog, flush_threshold_bytes=128 * 1024 * 1024)
            try:
                df = pd.DataFrame({
                    "id": [1, 2],
                    "ts": pd.Categorical(pd.to_datetime(["2025-01-01", "2025-01-02"])),
                })
                cur.execute("CREATE TABLE db.dict_ts_ctas", df=df)
                cur.execute("SELECT id, ts FROM db.dict_ts_ctas ORDER BY id")
                self.assertEqual(
                    cur.fetchall(),
                    [
                        (1, datetime.datetime(2025, 1, 1, 0, 0)),
                        (2, datetime.datetime(2025, 1, 2, 0, 0)),
                    ],
                )
            finally:
                cur.close()

    def test_extract_pushdown_literal_rejects_duckdb_invalid_short_time_and_urn_uuid(self):
        self.assertEqual(
            extract_pushdown_literal(parse_one("TRY_CAST('12' AS TIME)", dialect=Iceberg), TimeType()),
            (False, None),
        )
        self.assertEqual(
            extract_pushdown_literal(parse_one("'12'", dialect=Iceberg), TimeType()),
            (False, None),
        )
        self.assertEqual(
            extract_pushdown_literal(
                parse_one("TRY_CAST('urn:uuid:550e8400-e29b-41d4-a716-446655440000' AS UUID)", dialect=Iceberg),
                UUIDType(),
            ),
            (False, None),
        )

    def test_cast_array_to_type_masked_struct_and_fixed_size_list_scalar_paths(self):
        src_struct = pa.StructArray.from_arrays(
            [
                pa.array([10, 20], type=pa.int32()),
                pa.array(["a", "b"], type=pa.string()),
                pa.array([datetime.date(2025, 1, 1), datetime.date(2025, 1, 2)], type=pa.date32()),
                pa.array([Decimal("1.25"), Decimal("2.50")], type=pa.decimal128(10, 2)),
            ],
            names=["i", "s", "d", "dec"],
            mask=pa.array([True, False], type=pa.bool_()),
        )
        target_struct = pa.struct([
            pa.field("i", pa.int64(), nullable=False),
            pa.field("s", pa.string(), nullable=False),
            pa.field("d", pa.date32(), nullable=False),
            pa.field("dec", pa.decimal128(12, 2), nullable=False),
        ])
        out_struct = cast_array_to_type(src_struct, target_struct)
        self.assertEqual(out_struct.type, target_struct)
        self.assertTrue(out_struct.is_null()[0].as_py())
        self.assertEqual(out_struct[1].as_py(), {"i": 20, "s": "b", "d": datetime.date(2025, 1, 2), "dec": Decimal("2.50")})
        for idx in range(target_struct.num_fields):
            self.assertEqual(out_struct.field(idx).null_count, 0)

        src_fsl = pa.FixedSizeListArray.from_arrays(
            pa.array([1, 2, 3, 4], type=pa.int32()),
            list_size=2,
            mask=pa.array([True, False], type=pa.bool_()),
        )
        target_fsl = pa.list_(pa.field("item", pa.int64(), nullable=False), 2)
        out_fsl = cast_array_to_type(src_fsl, target_fsl)
        self.assertEqual(out_fsl.type, target_fsl)
        self.assertIsNone(out_fsl.to_pylist()[0])
        self.assertEqual(out_fsl.to_pylist()[1], [3, 4])
        self.assertEqual(out_fsl.values.null_count, 0)

    def test_extract_pushdown_literal_rejects_double_widening_literals_on_decimal(self):
        self.assertEqual(
            extract_pushdown_literal(parse_one("1e19", dialect=Iceberg), DecimalType(38, 0)),
            (False, None),
        )
        self.assertEqual(
            extract_pushdown_literal(
                parse_one("10000000000000000000.0000000000000000000", dialect=Iceberg),
                DecimalType(38, 0),
            ),
            (False, None),
        )
        cast_res = extract_pushdown_literal(
            parse_one("CAST(1.0000000000000000001e19 AS DECIMAL(38, 0))", dialect=Iceberg),
            DecimalType(38, 0),
        )
        self.assertNotEqual(cast_res, (True, Decimal("10000000000000000001")))
        self.assertIn(cast_res, ((False, None), (True, Decimal("10000000000000000000"))))

    def test_decimal_pushdown_preserves_duckdb_double_widening_in_select_count_and_delete(self):
        cur = IcebergCursor(catalog=self.catalog, flush_threshold_bytes=128 * 1024 * 1024)
        try:
            cur.execute("CREATE TABLE db.dec_sci (id INT, d DECIMAL(38, 0))")
            cur.execute("INSERT INTO db.dec_sci VALUES (1, 10000000000000000001), (2, 10000000000000000000)")

            with self.subTest("select_scientific"):
                cur.execute("SELECT id FROM db.dec_sci WHERE d = 1e19 ORDER BY id")
                self.assertEqual(cur.fetchall(), [(1,), (2,)])

            with self.subTest("count_scientific"):
                cur.execute("SELECT COUNT(*) FROM db.dec_sci WHERE d = 1e19")
                self.assertEqual(cur.fetchall(), [(2,)])

            with self.subTest("select_over_38_digits"):
                cur.execute("SELECT id FROM db.dec_sci WHERE d = 10000000000000000000.0000000000000000000 ORDER BY id")
                self.assertEqual(cur.fetchall(), [(1,), (2,)])

            with self.subTest("select_cast_scientific_to_decimal"):
                cur.execute(
                    "SELECT id FROM db.dec_sci WHERE d = CAST(1.0000000000000000001e19 AS DECIMAL(38, 0)) ORDER BY id"
                )
                self.assertEqual(cur.fetchall(), [(2,)])

            with self.subTest("delete_scientific"):
                cur.execute("DELETE FROM db.dec_sci WHERE d = 1e19")
                cur.execute("SELECT id FROM db.dec_sci ORDER BY id")
                self.assertEqual(cur.fetchall(), [])
        finally:
            cur.close()

    def test_spillable_arrow_buffer_spilled_to_table_reads_ipc_directly_without_concat(self):
        with SpillableArrowBuffer(threshold_bytes=1, prefix="s18_test") as buf:
            buf.append(pa.table({"id": pa.array([1, 2], type=pa.int32())}))
            buf.append(pa.table({"id": pa.array([3, 4], type=pa.int32())}))
            self.assertTrue(buf.spilled)
            with patch("engines.iceberg.arrow.pa.concat_tables", wraps=pa.concat_tables) as spy_concat:
                tbl = buf.to_table()
                self.assertEqual(spy_concat.call_count, 0)
            self.assertIsNotNone(tbl)
            self.assertEqual(tbl.to_pydict(), {"id": [1, 2, 3, 4]})

    def test_placeholder_array_uses_vectorized_offsets_for_list_and_map(self):
        for dtype in (
            pa.list_(pa.int32()),
            pa.large_list(pa.string()),
            pa.map_(pa.string(), pa.int64()),
        ):
            with self.subTest(dtype=str(dtype)):
                arr = _placeholder_array(dtype, 5)
                arr.validate(full=True)
                self.assertEqual(len(arr), 5)
                self.assertEqual(arr.null_count, 0)
                self.assertTrue(all(len(v) == 0 for v in arr.to_pylist()))

    def test_time_string_cast_and_scalar_reject_timezone_offset_and_hour_only(self):
        for bad in ("12:34:56+02:00", "12:34:56-05:00", "12"):
            with self.subTest(bad=bad):
                with self.assertRaises((pa.ArrowInvalid, ValueError)):
                    cast_array_to_type(pa.array([bad], type=pa.string()), pa.time64("us"))
                with self.assertRaises((pa.ArrowInvalid, ValueError)):
                    repeat_arrow_scalar(bad, 1, pa.time64("us"))

    def test_all_null_fixed_size_list_with_non_nullable_items_has_zero_child_nulls(self):
        target_fsl = pa.list_(pa.field("item", pa.int64(), nullable=False), 2)
        src_all_null = pa.FixedSizeListArray.from_arrays(
            pa.array([1, 2, 3, 4], type=pa.int32()),
            list_size=2,
            mask=pa.array([True, True]),
        )
        out = cast_array_to_type(src_all_null, target_fsl)
        self.assertEqual(out.null_count, 2)
        self.assertEqual(out.values.null_count, 0)

        out_scalar = repeat_arrow_scalar(None, 2, target_fsl)
        self.assertEqual(out_scalar.null_count, 2)
        self.assertEqual(out_scalar.values.null_count, 0)

    def test_validate_static_partition_values_case_insensitive_schema_lookup(self):
        tbl = pa.table({"P": pa.array([1], type=pa.int32())})
        schema = pa.schema([pa.field("p", pa.int32())])
        validate_static_partition_values(tbl, {"p": 1}, schema)

    def test_pushdown_rejects_duckdb_invalid_hour_only_timestamp_and_uuid_prefix(self):
        with self.subTest("extract_literal"):
            self.assertEqual(
                extract_pushdown_literal(
                    parse_one("TRY_CAST('2024-01-01 12' AS TIMESTAMP_NTZ)", dialect=Iceberg),
                    TimestampType(),
                ),
                (False, None),
            )
            self.assertEqual(
                extract_pushdown_literal(
                    parse_one("TRY_CAST('uuid:550e8400-e29b-41d4-a716-446655440000' AS UUID)", dialect=Iceberg),
                    UUIDType(),
                ),
                (False, None),
            )

        with self.subTest("end_to_end_count_and_delete"):
            cur = IcebergCursor(catalog=self.catalog, flush_threshold_bytes=128 * 1024 * 1024)
            try:
                cur.execute("CREATE TABLE db.ts_short_pd (id INT, ts TIMESTAMP_NTZ) PARTITIONED BY (ts)")
                cur.execute("INSERT INTO db.ts_short_pd VALUES (1, TIMESTAMP_NTZ '2024-01-01 12:00:00')")

                cur.execute("SELECT COUNT(*) FROM db.ts_short_pd WHERE ts = TRY_CAST('2024-01-01 12' AS TIMESTAMP_NTZ)")
                self.assertEqual(cur.fetchall(), [(0,)])

                cur.execute("DELETE FROM db.ts_short_pd WHERE ts = TRY_CAST('2024-01-01 12' AS TIMESTAMP_NTZ)")
                cur.execute("SELECT id FROM db.ts_short_pd")
                self.assertEqual(cur.fetchall(), [(1,)])
            finally:
                cur.close()

    def test_cast_sliced_nullable_uuid_string_array_uses_vectorized_path(self):
        u1 = "11111111-1111-1111-1111-111111111111"
        u2 = "22222222-2222-2222-2222-222222222222"
        sliced = pa.array([u1, None, u2], type=pa.string()).slice(1)
        with patch("engines.iceberg.arrow._parse_uuid_bytes") as spy_py:
            out = cast_array_to_type(sliced, pa.uuid())
        self.assertEqual(spy_py.call_count, 0)
        self.assertEqual(out.null_count, 1)
        self.assertIsNone(out[0].as_py())
        self.assertEqual(str(out[1].as_py()), u2)

    def test_deduplicate_keys_skips_groupby_for_zero_or_one_row_tables(self):
        class _NoGroupByTable:
            def __init__(self, inner: pa.Table):
                self._inner = inner

            def __len__(self):
                return len(self._inner)

            def select(self, cols):
                return self._inner.select(cols)

            def group_by(self, *args, **kwargs):
                raise AssertionError("group_by should not be called for <= 1 rows")

        for vals in ([], [42]):
            tbl = pa.table({"id": pa.array(vals, type=pa.int32()), "v": pa.array(vals, type=pa.int32())})
            out = deduplicate_keys(_NoGroupByTable(tbl), ["id"])
            self.assertEqual(out.column_names, ["id"])
            self.assertEqual(out["id"].to_pylist(), vals)


if __name__ == "__main__":
    unittest.main()
