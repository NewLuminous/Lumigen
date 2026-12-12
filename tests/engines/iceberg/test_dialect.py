import unittest
from sqlglot import exp, parse_one
from sqlglot.dialects.dialect import Dialects
from pyiceberg.types import FixedType, IcebergType, NestedField

from engines.iceberg.dialect import Iceberg, IcebergDuckDB


class TestIcebergDialect(unittest.TestCase):
    def test_to_pyiceberg_type_str_primitives(self):
        expected = {
            "INT": "int",
            "SMALLINT": "int",
            "TINYINT": "int",
            "BIGINT": "long",
            "VARCHAR(255)": "string",
            "CHAR(10)": "string",
            "NCHAR(5)": "string",
            "NVARCHAR(20)": "string",
            "TEXT": "string",
            "STRING": "string",
            "LONGTEXT": "string",
            "MEDIUMTEXT": "string",
            "TINYTEXT": "string",
            "FLOAT": "float",
            "DOUBLE": "double",
            "BOOLEAN": "boolean",
            "DATE": "date",
            "TIME": "time",
            "TIMESTAMP": "timestamptz",
            "TIMESTAMPTZ": "timestamptz",
            "TIMESTAMP_LTZ": "timestamptz",
            "TIMESTAMP_NTZ": "timestamp",
            "DATETIME": "timestamp",
            "BINARY": "binary",
            "BINARY(16)": "fixed[16]",
            "VARBINARY": "binary",
            "VARBINARY(16)": "binary",
            "UUID": "uuid",
            "DECIMAL": "decimal(10, 0)",
            "DECIMAL(12)": "decimal(12, 0)",
            "DECIMAL(18, 4)": "decimal(18, 4)",
        }
        for sql_type, target in expected.items():
            with self.subTest(sql_type=sql_type):
                dt = parse_one(sql_type, into=exp.DataType, dialect=Iceberg)
                result = Iceberg.to_pyiceberg_type_str(dt)
                self.assertEqual(result, target)
                self.assertIsInstance(NestedField.convert_field_type(result), IcebergType)

    def test_to_pyiceberg_type_str_rejects_complex_types(self):
        for complex_sql in ("ARRAY<INT>", "MAP<STRING, INT>", "STRUCT<a: INT>"):
            with self.subTest(complex_sql=complex_sql):
                dt = parse_one(complex_sql, into=exp.DataType, dialect=Iceberg)
                with self.assertRaises(ValueError):
                    Iceberg.to_pyiceberg_type_str(dt)

    def test_complex_type_sql_round_trip(self):
        dt = parse_one("ARRAY<STRUCT<a: BIGINT, b: MAP<STRING, TIME>>>", into=exp.DataType, dialect=Iceberg)
        rendered = dt.sql(dialect=Iceberg)
        reparsed = parse_one(rendered, into=exp.DataType, dialect=Iceberg)
        self.assertEqual(reparsed.sql(dialect=Iceberg), rendered)

    def test_sql_round_trip_preserves_types(self):
        queries = [
            "SELECT CAST(a AS BIGINT), CAST(b AS TIMESTAMP_NTZ), CAST(c AS TIMESTAMPTZ) FROM t",
            "SELECT CAST(u AS UUID), CAST(tm AS TIME) FROM t",
            "SELECT CAST(b1 AS BINARY(16)), CAST(b2 AS VARBINARY(16)) FROM t",
            "SELECT CAST(d1 AS DECIMAL), CAST(d2 AS DECIMAL(10, 2)) FROM t",
        ]
        for query in queries:
            with self.subTest(query=query):
                ast = parse_one(query, dialect=Iceberg)
                rendered = ast.sql(dialect=Iceberg)
                reparsed = parse_one(rendered, dialect=Iceberg)
                cast_types = [c.to.this for c in reparsed.find_all(exp.Cast)]
                orig_types = [c.to.this for c in ast.find_all(exp.Cast)]
                self.assertEqual(cast_types, orig_types)
                # Also verify DuckDB SQL generation stays valid
                duck_sql = reparsed.sql(dialect=Dialects.DUCKDB)
                self.assertIn("CAST(", duck_sql)

    def test_binary_cast_not_corrupted_to_decimal_in_view_sql(self):
        ast = parse_one("SELECT CAST(b AS BINARY(16)) AS bin_col FROM t", dialect=Iceberg)
        rendered = ast.sql(dialect=Iceberg)
        self.assertIn("BINARY(16)", rendered)
        reparsed = parse_one(rendered, dialect=Iceberg)
        cast_node = reparsed.find(exp.Cast)
        self.assertIsNotNone(cast_node)
        self.assertEqual(cast_node.to.this, exp.DataType.Type.BINARY)

    def test_timestamp_without_time_zone_maps_to_timestamp_not_timestamptz(self):
        dt = parse_one("TIMESTAMP WITHOUT TIME ZONE", into=exp.DataType, dialect=Iceberg)
        self.assertEqual(Iceberg.to_pyiceberg_type_str(dt), "timestamp")

    def test_unsigned_integers_map_to_iceberg_types(self):
        for sql_type, target in (
            ("UTINYINT", "int"),
            ("USMALLINT", "int"),
            ("UINT", "long"),
            ("UBIGINT", "long"),
        ):
            with self.subTest(sql_type=sql_type):
                dt = parse_one(sql_type, into=exp.DataType, dialect=Dialects.DUCKDB)
                self.assertEqual(Iceberg.to_pyiceberg_type_str(dt), target)

    def test_iceberg_duckdb_strips_binary_length_parameter_while_preserving_iceberg_sql(self):
        for sql in (
            "SELECT CAST(b AS BINARY(16)) FROM t",
            "SELECT CAST(b AS VARBINARY(32)) FROM t",
        ):
            ast = parse_one(sql, dialect=Iceberg)
            self.assertRegex(ast.sql(dialect=Iceberg), r"(BINARY|VARBINARY)\((16|32)\)")
            duck_sql = ast.sql(dialect=IcebergDuckDB)
            self.assertIn("CAST(b AS BLOB)", duck_sql)
            self.assertNotIn("BLOB(", duck_sql)

    def test_fixed_type_maps_to_iceberg_fixed_and_duckdb_blob(self):
        dt = parse_one("FIXED(16)", into=exp.DataType, dialect=Iceberg)
        self.assertEqual(Iceberg.to_pyiceberg_type_str(dt), "fixed[16]")
        self.assertEqual(NestedField.convert_field_type("fixed[16]"), FixedType(16))

        cast_ast = parse_one("SELECT CAST(b AS FIXED(16)) FROM t", dialect=Iceberg)
        duck_sql = cast_ast.sql(dialect=IcebergDuckDB)
        self.assertIn("CAST(b AS BLOB)", duck_sql)
        self.assertNotIn("BLOB(", duck_sql)

        dec_ast = parse_one("SELECT CAST(d AS DECIMAL(10, 2)), fixed FROM t", dialect=Iceberg)
        self.assertEqual(Iceberg.to_pyiceberg_type_str(dec_ast.find(exp.Cast).to), "decimal(10, 2)")
        cols = [c.name for c in dec_ast.find_all(exp.Column)]
        self.assertIn("fixed", cols)

    def test_timestamp_precision_without_time_zone_and_generator_round_trip(self):
        with self.subTest("timestamp_precision_without_tz"):
            dt = parse_one("TIMESTAMP(6) WITHOUT TIME ZONE", into=exp.DataType, dialect=Iceberg)
            self.assertEqual(Iceberg.to_pyiceberg_type_str(dt), "timestamp")

        with self.subTest("generator_timestamp_round_trip"):
            dt = exp.DataType(this=exp.DataType.Type.TIMESTAMP)
            reparsed = parse_one(dt.sql(dialect=Iceberg), into=exp.DataType, dialect=Iceberg)
            self.assertEqual(Iceberg.to_pyiceberg_type_str(reparsed), "timestamp")


if __name__ == "__main__":
    unittest.main()
