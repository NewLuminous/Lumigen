import unittest

from sqlglot import exp, parse_one
from sqlglot.errors import ParseError

from engines.kafka.dialect import Kafka, _extract_table_parts


class TestKafkaDialect(unittest.TestCase):
    def test_select_without_from_clause_does_not_raise_key_error(self):
        self.assertIsInstance(parse_one("SELECT 1", dialect=Kafka), exp.Select)
        self.assertIsInstance(
            parse_one("SELECT key FROM my_topic JOIN (SELECT 1 AS x) sub ON 1 = 1", dialect=Kafka),
            exp.Select,
        )

    def test_select_qualified_star_does_not_raise_attribute_error(self):
        self.assertIsInstance(parse_one("SELECT my_topic.* FROM my_topic", dialect=Kafka), exp.Select)
        self.assertIsInstance(parse_one("SELECT t.* FROM my_topic AS t", dialect=Kafka), exp.Select)

    def test_create_topic_enforces_with_property_validation(self):
        invalid_ddls = [
            "CREATE TOPIC my_topic WITH (PARTITIONS = -1)",
            "CREATE TOPIC my_topic WITH (PARTITIONS = 0)",
            "CREATE TOPIC my_topic WITH (PARTITIONS = 1.5)",
            "CREATE TOPIC my_topic WITH (REPLICAS = 0)",
            "CREATE TOPIC my_topic WITH (INVALID_PROP = 1)",
            "CREATE TOPIC my_topic WITH (PARTITIONS = true)",
        ]
        for ddl in invalid_ddls:
            with self.subTest(ddl=ddl), self.assertRaises(ParseError):
                parse_one(ddl, dialect=Kafka)

        self.assertIsInstance(
            parse_one("CREATE TOPIC my_topic WITH (PARTITIONS = 3, REPLICAS = 1)", dialect=Kafka),
            exp.Create,
        )

    def test_create_temporary_table_raises_parse_error_not_attribute_error(self):
        with self.assertRaises(ParseError):
            parse_one("CREATE TEMPORARY TABLE my_topic", dialect=Kafka)

    def test_topic_validation_rejects_dot_dotdot_and_trailing_newline(self):
        with self.subTest("dot"), self.assertRaises(ParseError):
            parse_one('SELECT * FROM "."', dialect=Kafka)

        with self.subTest("dotdot"), self.assertRaises(ParseError):
            parse_one('SELECT * FROM ".."', dialect=Kafka)

        with self.subTest("trailing_newline_parser"), self.assertRaises(ParseError):
            Kafka.Parser()._validate_topic_name("orders\n")

        with self.subTest("trailing_newline_generator"):
            rendered = Kafka().generator(identify="safe").sql(exp.Identifier(this="orders\n", quoted=False))
            self.assertEqual(rendered, '"orders\n"')

    def test_multipart_and_dotted_topic_names_are_validated(self):
        with self.subTest("dotted_over_249_chars"), self.assertRaises(ParseError):
            parse_one(f"SELECT * FROM {'a' * 150}.{'b' * 150}", dialect=Kafka)

        with self.subTest("invalid_db_segment"), self.assertRaises(ParseError):
            parse_one('SELECT * FROM "bad$db".good_topic', dialect=Kafka)

        with self.subTest("four_part_dot_expression"), self.assertRaises(ParseError):
            parse_one('SELECT * FROM a.b.c."bad$topic"', dialect=Kafka)

    def test_cte_and_recursive_cte_are_rejected(self):
        with self.subTest("cte"), self.assertRaises(ParseError) as ctx_cte:
            parse_one("WITH c AS (SELECT key AS my_key FROM my_topic) SELECT my_key FROM c", dialect=Kafka)
        self.assertIn("WITH", str(ctx_cte.exception))

        with self.subTest("recursive_cte"), self.assertRaises(ParseError) as ctx_rec:
            parse_one(
                "WITH RECURSIVE c AS (SELECT key AS k FROM my_topic UNION ALL SELECT k FROM c) SELECT k FROM c",
                dialect=Kafka,
            )
        self.assertIn("WITH RECURSIVE", str(ctx_rec.exception))

    def test_select_rejects_invalid_fields_and_transformations(self):
        for sql in (
            "SELECT LOWER(invalid_col) FROM my_topic",
            "SELECT invalid_col + 1 FROM my_topic",
            "SELECT LOWER(key) FROM my_topic",
            "SELECT offset + 1 FROM my_topic",
            "SELECT invalid_col FROM my_topic",
        ):
            with self.subTest(sql=sql), self.assertRaises(ParseError):
                parse_one(sql, dialect=Kafka)

    def test_simple_select_and_hyphenated_topics_and_reserved_keyword_quoting(self):
        for sql in (
            "SELECT * FROM my-topic",
            "SELECT key, value AS v, timestamp FROM my-topic",
            'SELECT * FROM "topic1, topic2"',
            "SELECT LOWER(key) FROM (SELECT key FROM my_topic) sub",
        ):
            with self.subTest(sql=sql):
                self.assertIsInstance(parse_one(sql, dialect=Kafka), exp.Select)

        gen = Kafka().generator()
        for kw in ("SELECT", "ORDER", "GROUP", "UNION", "LIMIT"):
            with self.subTest(keyword=kw):
                self.assertEqual(gen.sql(exp.Identifier(this=kw, quoted=False)), f'"{kw}"')

    def test_create_rejects_duplicate_with_properties(self):
        for sql in (
            "CREATE TOPIC my_topic WITH (PARTITIONS = 3, PARTITIONS = 5)",
            "CREATE TABLE my_topic WITH (REPLICAS = 1, replicas = 2)",
        ):
            with self.subTest(sql=sql), self.assertRaises(ParseError):
                parse_one(sql, dialect=Kafka)

    def test_generator_quotes_valid_topics_unsafe_as_unquoted_sql_identifiers(self):
        gen = Kafka().generator()
        for name in (
            "123-events",
            "0_topic",
            "-events",
            ".events",
            "events.",
            "a..b",
            "a.123",
            "DISTINCT",
            "HAVING",
            "NOT",
            "IN",
            "EXCEPT",
            "FETCH",
        ):
            with self.subTest(topic=name):
                rendered = gen.sql(exp.Identifier(this=name, quoted=False))
                parsed = parse_one(f"SELECT * FROM {rendered}", dialect=Kafka)
                tbl = parsed.find(exp.Table)
                reconstructed = ".".join(p.name for p in _extract_table_parts(tbl))
                self.assertEqual(reconstructed, name)

    def test_select_star_with_replace_or_except_transformations_is_rejected(self):
        for sql in (
            "SELECT * REPLACE (LOWER(key) AS key) FROM my_topic",
            "SELECT my_topic.* REPLACE (LOWER(key) AS key) FROM my_topic",
            "SELECT * EXCEPT (invalid_col) FROM my_topic",
        ):
            with self.subTest(sql=sql), self.assertRaises(ParseError):
                parse_one(sql, dialect=Kafka)

    def test_generator_quotes_special_id_var_tokens_for_ddl_dml_and_case_preservation(self):
        gen = Kafka().generator()
        for name in ("function", "unnest", "format", "user-defined"):
            rendered = gen.sql(exp.Identifier(this=name, quoted=False))
            for sql in (
                f"SELECT * FROM {rendered}",
                f"CREATE TOPIC {rendered}",
                f"INSERT INTO {rendered} (key, value) VALUES ('k', 'v')",
            ):
                with self.subTest(topic=name, sql=sql):
                    parsed = parse_one(sql, dialect=Kafka)
                    tbl = parsed.find(exp.Table)
                    self.assertIsNotNone(tbl)
                    reconstructed = ".".join(p.name for p in _extract_table_parts(tbl))
                    self.assertEqual(reconstructed, name)

    def test_select_from_parenthesized_topic_still_enforces_field_and_transformation_rules(self):
        for sql in (
            "SELECT invalid_col FROM (my_topic)",
            "SELECT LOWER(key) FROM (my_topic)",
            "SELECT key + 1 FROM ((my_topic))",
        ):
            with self.subTest(sql=sql), self.assertRaises(ParseError):
                parse_one(sql, dialect=Kafka)

    def test_double_dot_table_names_do_not_silently_collapse_segments_or_bypass_length_limit(self):
        # 125 + 2 ('..') + 123 = 250 chars > Kafka's 249-char max topic name length.
        # Currently passes because _extract_table_parts drops empty db="" and validates 249 chars.
        with self.subTest("double_dot_over_249_chars"), self.assertRaises(ParseError):
            parse_one(f"SELECT * FROM {'a' * 125}..{'b' * 123}", dialect=Kafka)

        for sql, original, wrong_collapsed in (
            ("SELECT * FROM a..b", "a..b", "a.b"),
            ("DROP TOPIC a..b", "a..b", "a.b"),
            ("SELECT * FROM a.b..c", "a.b..c", "a.b.c"),
            ("SELECT * FROM ..b", "..b", "b"),
            ('SELECT * FROM "a".."b"', "a..b", "a.b"),
        ):
            with self.subTest(sql=sql):
                try:
                    ast = parse_one(sql, dialect=Kafka)
                except ParseError:
                    continue
                tbl = ast.find(exp.Table)
                self.assertIsNotNone(tbl)
                reconstructed = ".".join(p.name for p in _extract_table_parts(tbl))
                self.assertNotEqual(reconstructed, wrong_collapsed)
                self.assertEqual(reconstructed, original)

    def test_quoted_comma_separated_topics_reject_control_whitespace(self):
        for sql in (
            'SELECT * FROM "topic1\n, topic2"',
            'SELECT * FROM "topic1\t, topic2"',
        ):
            with self.subTest(sql=sql), self.assertRaises(ParseError):
                parse_one(sql, dialect=Kafka)


if __name__ == "__main__":
    unittest.main()
