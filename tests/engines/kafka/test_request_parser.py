import json
import unittest

from sqlglot import exp, parse_one
from sqlglot.errors import ParseError

from engines.kafka.dialect import Kafka
from engines.kafka.request_parser import KafkaRequestParser, KafkaSQLParser, RequestParseError, SQLParseError


class TestKafkaRequestParser(unittest.TestCase):
    def test_multitopic_quoted_sql_strips_surrounding_quotes(self):
        self.assertEqual(
            KafkaRequestParser.parse('SELECT * FROM "topic1, topic2"').consume.topics,
            ["topic1", "topic2"],
        )
        self.assertEqual(
            KafkaRequestParser.parse('DROP TOPIC "topic1, topic2"').delete.topics,
            ["topic1", "topic2"],
        )
        self.assertEqual(
            KafkaRequestParser.parse('TRUNCATE TABLE "topic1, topic2"').clear.topics,
            ["topic1", "topic2"],
        )

    def test_insert_quoted_topic_name_is_unquoted(self):
        req = KafkaRequestParser.parse("INSERT INTO \"my_topic\" (key, value) VALUES ('k1', 'v1')")
        self.assertEqual(req.produce.topic, "my_topic")

    def test_insert_null_key_preserves_column_alignment(self):
        req = KafkaSQLParser.parse("INSERT INTO my_topic (key, value) VALUES (NULL, 'v1')")
        self.assertEqual(len(req.produce.messages), 1)
        self.assertIsNone(req.produce.messages[0].get("key"))
        self.assertEqual(req.produce.messages[0].get("value"), "v1")

    def test_insert_negative_number_preserves_sign_and_column_order(self):
        req = KafkaSQLParser.parse("INSERT INTO my_topic (key, value) VALUES (-1, 'v1')")
        self.assertEqual(req.produce.messages, [{"key": "-1", "value": "v1"}])

    def test_insert_uppercase_and_quoted_columns_are_recognized(self):
        req_upper = KafkaSQLParser.parse("INSERT INTO my_topic (KEY, VALUE) VALUES ('k1', 'v1')")
        self.assertEqual(req_upper.produce.messages, [{"key": "k1", "value": "v1"}])

        req_quoted = KafkaSQLParser.parse('INSERT INTO my_topic ("key", "value") VALUES (\'k1\', \'v1\')')
        self.assertEqual(req_quoted.produce.messages, [{"key": "k1", "value": "v1"}])

    def test_insert_does_not_mutate_ast_and_rejects_insert_select(self):
        ast = parse_one("INSERT INTO my_topic (key, value) VALUES ('k1', 'v1')", dialect=Kafka)
        req = KafkaSQLParser._build_produce_request(ast)
        self.assertEqual(req.produce.messages, [{"key": "k1", "value": "v1"}])
        self.assertEqual(ast.sql(dialect=Kafka), "INSERT INTO my_topic (key, value) VALUES ('k1', 'v1')")

        with self.assertRaises(SQLParseError):
            KafkaSQLParser.parse("INSERT INTO my_topic SELECT key, value FROM other_topic")

    def test_invalid_json_objects_raise_request_parse_error_not_sql_parse_error(self):
        payloads = [
            "{}",
            '{"create": {"topic": "a"}, "delete": {"topics": ["b"]}}',
            '{"consume": {"topics": "not_a_list"}}',
            '{"consume": {"topics": []}}',
            '{"consume": {"topics": ["a"], "extra_key": 1}}',
            '{"create": {"topic": "a", "num_partitions": 0}}',
            '{"unknown_op": {}}',
            '{invalid json',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(RequestParseError):
                KafkaRequestParser.parse(payload)

    def test_sql_dialect_parse_error_is_not_swallowed_as_json_error(self):
        with self.subTest("sql_parser"), self.assertRaises(SQLParseError):
            KafkaSQLParser.parse("SELECT invalid_col FROM my_topic")

        with self.subTest("request_parser"), self.assertRaises(SQLParseError):
            KafkaRequestParser.parse("SELECT invalid_col FROM my_topic")

    def test_create_topic_invalid_properties_rejected_by_sql_parser(self):
        for sql in (
            "CREATE TOPIC my_topic WITH (PARTITIONS = -1, REPLICAS = 0)",
            "CREATE TOPIC my_topic WITH (UNKNOWN_PROP = 1)",
        ):
            with self.subTest(sql=sql), self.assertRaises((SQLParseError, ParseError)):
                KafkaSQLParser.parse(sql)

    def test_truncate_multiple_tables_keeps_all_topics(self):
        req = KafkaSQLParser.parse("TRUNCATE TABLE t1, t2")
        self.assertEqual(req.clear.topics, ["t1", "t2"])

    def test_trailing_semicolon_and_multi_statement_sql(self):
        req = KafkaRequestParser.parse("SELECT key, value FROM my_topic;")
        self.assertEqual(req.consume.topics, ["my_topic"])

        with self.assertRaises(RequestParseError):
            KafkaRequestParser.parse("SELECT key FROM t1; SELECT key FROM t2")

    def test_with_and_with_recursive_raise_sql_parse_error(self):
        for sql in (
            "WITH c AS (SELECT key FROM my_topic) SELECT * FROM c",
            "WITH RECURSIVE c AS (SELECT key FROM my_topic UNION ALL SELECT key FROM c) SELECT * FROM c",
        ):
            with self.subTest(sql=sql), self.assertRaises(SQLParseError):
                KafkaRequestParser.parse(sql)

    def test_insert_duplicate_columns_raises_sql_parse_error(self):
        with self.assertRaises(SQLParseError):
            KafkaSQLParser.parse("INSERT INTO my_topic (key, key) VALUES ('k1', 'k2')")

    def test_create_topic_as_select_raises_sql_parse_error(self):
        with self.assertRaises(SQLParseError):
            KafkaSQLParser.parse("CREATE TOPIC new_topic AS SELECT key, value FROM src_topic")

    def test_json_create_and_produce_reject_invalid_kafka_topic_names(self):
        payloads = [
            '{"create": {"topic": "bad topic!"}}',
            '{"create": {"topic": ".."}}',
            '{"create": {"topic": "' + "a" * 250 + '"}}',
            '{"produce": {"topic": "bad$topic"}}',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(RequestParseError):
                KafkaRequestParser.parse(payload)

    def test_json_rejects_invalid_stored_offsets_and_boolean_counts(self):
        payloads = [
            '{"consume": {"topics": ["events"], "stored_offsets": {"events": {"not_an_int": 0}}}}',
            '{"consume": {"topics": ["events"], "stored_offsets": {"events": {"-1": 0}}}}',
            '{"consume": {"topics": ["events"], "stored_offsets": {"events": {"0": -3}}}}',
            '{"consume": {"topics": ["events"], "stored_offsets": {"events": {"0": true}}}}',
            '{"create": {"topic": "events", "num_partitions": true}}',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(RequestParseError):
                KafkaRequestParser.parse(payload)

    def test_json_rejects_invalid_regex_patterns_in_topics(self):
        payloads = [
            '{"consume": {"topics": ["[unclosed"]}}',
            '{"delete": {"topics": ["(unclosed"]}}',
            '{"clear": {"topics": ["*invalid"]}}',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(RequestParseError):
                KafkaRequestParser.parse(payload)

    def test_select_limit_supported_and_unsupported_clauses_rejected(self):
        self.assertEqual(KafkaSQLParser.parse("SELECT * FROM events LIMIT 10").consume.limit, 10)
        self.assertEqual(
            KafkaSQLParser.parse('SELECT * FROM "t1, t2" LIMIT 0').consume.limit,
            0,
        )
        self.assertEqual(
            KafkaRequestParser.parse('{"consume": {"topics": ["events"], "limit": 5}}').consume.limit,
            5,
        )
        self.assertIsNone(KafkaSQLParser.parse("SELECT * FROM events").consume.limit)

        invalid_sqls = [
            "SELECT * FROM t1 JOIN t2 ON t1.key = t2.key",
            "SELECT * FROM t1, t2",
            "SELECT * FROM events WHERE key = 'k'",
            "SELECT * FROM events ORDER BY offset DESC",
            "SELECT * FROM events GROUP BY key",
            "SELECT * FROM events HAVING 1 = 1",
            "SELECT * FROM events LIMIT 10 OFFSET 5",
            "SELECT * FROM events LIMIT -1",
            "SELECT * FROM events LIMIT 1.5",
            "SELECT * FROM events LIMIT '10'",
            "SELECT * FROM events LIMIT ALL",
            "SELECT * FROM events FETCH FIRST 5 ROWS ONLY",
        ]
        for sql in invalid_sqls:
            with self.subTest(sql=sql), self.assertRaises(SQLParseError):
                KafkaSQLParser.parse(sql)

        for payload in (
            '{"consume": {"topics": ["events"], "limit": -1}}',
            '{"consume": {"topics": ["events"], "limit": true}}',
        ):
            with self.subTest(payload=payload), self.assertRaises(RequestParseError):
                KafkaRequestParser.parse(payload)

    def test_json_rejects_leading_zero_partition_keys_in_stored_offsets(self):
        for payload in (
            '{"consume": {"topics": ["events"], "stored_offsets": {"events": {"00": 1}}}}',
            '{"consume": {"topics": ["events"], "stored_offsets": {"events": {"01": 1}}}}',
        ):
            with self.subTest(payload=payload), self.assertRaises(RequestParseError):
                KafkaRequestParser.parse(payload)

    def test_select_subquery_raises_sql_parse_error_instead_of_silently_dropping_inner_clauses(self):
        for sql in (
            "SELECT * FROM (SELECT key FROM events WHERE key = 'a') sub",
            "SELECT LOWER(key) FROM (SELECT key FROM events) sub",
            "SELECT * FROM (SELECT * FROM t1 JOIN t2 ON t1.key = t2.key) sub",
            "SELECT * FROM (SELECT * FROM events LIMIT 5) sub",
        ):
            with self.subTest(sql=sql), self.assertRaises(SQLParseError):
                KafkaSQLParser.parse(sql)

    def test_select_rejects_distinct_limit_modifiers_and_other_unsupported_clauses(self):
        for sql in (
            "SELECT DISTINCT key FROM events",
            "SELECT DISTINCT ON (key) key FROM events",
            "SELECT * FROM events LIMIT 5 PERCENT",
            "SELECT * FROM events LIMIT 5 WITH TIES",
            "SELECT * FROM events LIMIT 5 BY key",
            "SELECT key FROM events QUALIFY 1 = 1",
            "SELECT key FROM events TABLESAMPLE (10 PERCENT)",
            "SELECT key FROM events LATERAL VIEW EXPLODE(headers) t AS h",
            "SELECT * FROM events PIVOT (COUNT(*) FOR key IN ('a'))",
            "SELECT * FROM events UNPIVOT (v FOR k IN (key, value))",
            "SELECT key FROM events WINDOW w AS (PARTITION BY key)",
            "SELECT key FROM events SORT BY key",
        ):
            with self.subTest(sql=sql), self.assertRaises(SQLParseError):
                KafkaSQLParser.parse(sql)

    def test_insert_overwrite_and_create_or_replace_and_column_schema_raise_sql_parse_error(self):
        for sql in (
            "INSERT OVERWRITE TABLE my_topic VALUES ('k', 'v')",
            "CREATE OR REPLACE TABLE my_topic",
            "CREATE TOPIC my_topic (id INT)",
        ):
            with self.subTest(sql=sql), self.assertRaises(SQLParseError):
                KafkaSQLParser.parse(sql)

    def test_unsupported_destructive_and_semantic_sql_clauses_raise_sql_parse_error(self):
        for sql in (
            "TRUNCATE TABLE my_topic PARTITION (p0)",
            "TRUNCATE DATABASE my_db",
            "INSERT INTO my_topic PARTITION (p=1) VALUES ('k', 'v')",
            "INSERT OR REPLACE INTO my_topic (key, value) VALUES ('k', 'v')",
            "INSERT OR IGNORE INTO my_topic (key, value) VALUES ('k', 'v')",
            "INSERT INTO my_topic (key, value) VALUES ('k', 'v') ON CONFLICT DO NOTHING",
            "SELECT * INTO new_tbl FROM my_topic",
            "DROP TEMPORARY TABLE my_topic",
            "CREATE TOPIC my_topic CLONE other_topic",
            "CREATE TOPIC IF NOT EXISTS my_topic",
        ):
            with self.subTest(sql=sql), self.assertRaises(SQLParseError):
                KafkaSQLParser.parse(sql)

    def test_json_rejects_invalid_topic_names_in_stored_offsets(self):
        for bad_topic in ("bad topic!", "..", "a" * 250, "orders\n"):
            payload = json.dumps(
                {
                    "consume": {
                        "topics": ["events"],
                        "stored_offsets": {bad_topic: {"0": 1}},
                    }
                }
            )
            with self.subTest(bad_topic=bad_topic), self.assertRaises(RequestParseError):
                KafkaRequestParser.parse(payload)

    def test_json_consume_delete_clear_reject_invalid_literal_topic_names(self):
        for op in ("consume", "delete", "clear"):
            for bad_topic in ("bad topic!", "..", "a" * 250, "orders\n"):
                payload = json.dumps({op: {"topics": [bad_topic]}})
                with self.subTest(op=op, bad_topic=bad_topic), self.assertRaises(RequestParseError):
                    KafkaRequestParser.parse(payload)

        self.assertEqual(
            KafkaRequestParser.parse('{"consume": {"topics": ["logs-.*"]}}').consume.topics,
            ["logs-.*"],
        )

    def test_double_dot_sql_topic_does_not_silently_target_single_dot_topic(self):
        cases = (
            ("DROP TOPIC a..b", "delete", "topics", ["a..b"], ["a.b"]),
            ("TRUNCATE TABLE a..b", "clear", "topics", ["a..b"], ["a.b"]),
            ("SELECT * FROM a..b", "consume", "topics", ["a..b"], ["a.b"]),
            ("SELECT * FROM a.b..c", "consume", "topics", ["a.b..c"], ["a.b.c"]),
            ("CREATE TOPIC a..b", "create", "topic", "a..b", "a.b"),
            ("INSERT INTO a..b (key, value) VALUES ('k', 'v')", "produce", "topic", "a..b", "a.b"),
        )
        for sql, op_attr, field_attr, expected, wrong in cases:
            with self.subTest(sql=sql):
                try:
                    req = KafkaRequestParser.parse(sql)
                except SQLParseError:
                    continue
                actual = getattr(getattr(req, op_attr), field_attr)
                self.assertNotEqual(actual, wrong)
                self.assertEqual(actual, expected)

    def test_json_create_and_produce_reject_control_whitespace_in_topic_names(self):
        for bad_topic in ("orders\n", "orders\t", "orders\r", "\norders"):
            for payload in (
                json.dumps({"create": {"topic": bad_topic}}),
                json.dumps(
                    {"produce": {"topic": bad_topic, "messages": [{"key": "k", "value": "v"}]}}
                ),
            ):
                with self.subTest(payload=payload), self.assertRaises(RequestParseError):
                    KafkaRequestParser.parse(payload)

    def test_single_sql_statement_with_trailing_comment_after_semicolon_succeeds(self):
        for sql in (
            "SELECT * FROM my_topic; -- trailing line comment",
            "SELECT key, value FROM my_topic; /* trailing block comment */",
        ):
            with self.subTest(sql=sql):
                req = KafkaRequestParser.parse(sql)
                self.assertEqual(req.consume.topics, ["my_topic"])

    def test_drop_and_truncate_reject_unsupported_clauses_and_quoted_control_whitespace(self):
        for sql in (
            "DROP TABLE my_topic CASCADE",
            "DROP TABLE my_topic PURGE",
            "DROP TOPIC my_topic RESTRICT",
            "TRUNCATE TABLE my_topic RESTART IDENTITY",
            "TRUNCATE TABLE my_topic CASCADE",
            "TRUNCATE TABLE my_topic CONTINUE IDENTITY RESTRICT",
            'SELECT * FROM "topic1\n, topic2"',
        ):
            with self.subTest(sql=sql), self.assertRaises(SQLParseError):
                KafkaRequestParser.parse(sql)

    def test_drop_supports_both_legacy_this_and_new_tables_ast(self):
        self.assertEqual(
            KafkaRequestParser.parse('DROP TOPIC "my-topic"').delete.topics,
            ["my-topic"],
        )
        self.assertEqual(
            KafkaRequestParser.parse("DROP TABLE my_topic").delete.topics,
            ["my_topic"],
        )

        legacy_drop = exp.Drop(
            this=exp.Table(this=exp.Identifier(this="legacy_t", quoted=False)),
            kind="TOPIC",
        )
        self.assertEqual(KafkaSQLParser._extract_main_table_node(legacy_drop).name, "legacy_t")
        self.assertEqual(KafkaSQLParser._build_delete_request(legacy_drop).delete.topics, ["legacy_t"])

        new_single_drop = exp.Drop(
            tables=[exp.Table(this=exp.Identifier(this="new_t", quoted=False))],
            kind="TOPIC",
        )
        self.assertEqual(KafkaSQLParser._extract_main_table_node(new_single_drop).name, "new_t")
        self.assertEqual(KafkaSQLParser._build_delete_request(new_single_drop).delete.topics, ["new_t"])

        new_multi_drop = exp.Drop(
            tables=[
                exp.Table(this=exp.Identifier(this="t1", quoted=False)),
                exp.Table(this=exp.Identifier(this="t2", quoted=False)),
            ],
            kind="TOPIC",
        )
        self.assertEqual(KafkaSQLParser._build_delete_request(new_multi_drop).delete.topics, ["t1", "t2"])


if __name__ == "__main__":
    unittest.main()
