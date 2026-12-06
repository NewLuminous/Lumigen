from datetime import date, datetime, timezone
import unittest

try:
    from sqlglot import Dialect, exp, parse_one
    from sqlglot.dialects.oracle import Oracle as BaseOracle
    from engines.oracle.dialect import Oracle

    SQLGLOT_AVAILABLE = True
except ImportError:
    SQLGLOT_AVAILABLE = False


@unittest.skipUnless(SQLGLOT_AVAILABLE, "sqlglot is not available")
class TestOracleDialect(unittest.TestCase):
    def test_dialect_registration_does_not_mutate_base(self):
        self.assertIs(Dialect.get("oracle"), Oracle)
        self.assertNotIn(exp.TimeStrToTime, BaseOracle.Generator.TRANSFORMS)
        self.assertIn(exp.TimeStrToTime, Oracle.Generator.TRANSFORMS)
        self.assertEqual(Oracle.Tokenizer.KEYWORDS, BaseOracle.Tokenizer.KEYWORDS)

    def test_datetime_without_subseconds(self):
        dt = datetime(2026, 11, 29, 11, 6, 0)
        sql = exp.convert(dt).sql(dialect="oracle")
        self.assertEqual(sql, "TO_TIMESTAMP('2026-11-29 11:06:00', 'YYYY-MM-DD HH24:MI:SS')")

    def test_datetime_with_subseconds(self):
        dt = datetime(2026, 11, 29, 11, 6, 0, 123456)
        sql = exp.convert(dt).sql(dialect="oracle")
        self.assertEqual(
            sql,
            "TO_TIMESTAMP('2026-11-29 11:06:00.123456', 'YYYY-MM-DD HH24:MI:SS.FF')",
        )

    def test_datetime_with_timezone_offset(self):
        dt = datetime(2026, 11, 29, 11, 6, 0, tzinfo=timezone.utc)
        sql = exp.convert(dt).sql(dialect="oracle")
        self.assertEqual(
            sql,
            "TO_TIMESTAMP_TZ('2026-11-29 11:06:00+00:00', 'YYYY-MM-DD HH24:MI:SS TZH:TZM')",
        )

    def test_timestrtotime_with_zone_name_uses_from_tz(self):
        node = exp.TimeStrToTime(
            this=exp.Literal.string("2026-11-29 11:06:00"),
            zone=exp.Literal.string("UTC"),
        )
        self.assertEqual(
            node.sql(dialect="oracle"),
            "FROM_TZ(TO_TIMESTAMP('2026-11-29 11:06:00', 'YYYY-MM-DD HH24:MI:SS'), 'UTC')",
        )

    def test_timestrtotime_with_non_literal_expression(self):
        node = exp.TimeStrToTime(this=exp.column("ts_col"))
        self.assertEqual(
            node.sql(dialect="oracle"),
            "TO_TIMESTAMP(ts_col, 'YYYY-MM-DD HH24:MI:SS.FF')",
        )

    def test_incremental_query_roundtrip(self):
        base_query = exp.select("*").from_(exp.to_table("CBSPROD.CBS_PAYROLL_EMPLOYER"))
        watermark_col = exp.to_column('"updated_time"', dialect="oracle")
        watermark_lit = exp.convert(datetime(2026, 11, 29, 11, 6, 0))
        query = (
            exp.select("*")
            .from_(base_query.subquery(alias="foo"))
            .where(exp.GT(this=watermark_col, expression=watermark_lit))
        )

        rendered = query.sql(dialect="oracle")
        self.assertEqual(
            rendered,
            'SELECT * FROM (SELECT * FROM CBSPROD.CBS_PAYROLL_EMPLOYER) foo '
            'WHERE "updated_time" > TO_TIMESTAMP(\'2026-11-29 11:06:00\', \'YYYY-MM-DD HH24:MI:SS\')',
        )
        reparsed = parse_one(rendered, dialect="oracle")
        self.assertEqual(reparsed.sql(dialect="oracle"), rendered)

    def test_date_conversion_preserved(self):
        d = date(2026, 11, 29)
        self.assertEqual(exp.convert(d).sql(dialect="oracle"), "TO_DATE('2026-11-29', 'YYYY-MM-DD')")
