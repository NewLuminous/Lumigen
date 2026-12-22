from concurrent.futures import Future, TimeoutError as FuturesTimeoutError
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from confluent_kafka import KafkaException
from confluent_kafka.admin import NewTopic

from engines.kafka.request_parser import SQLParseError
from engines.spark.errors import ProgrammingError, SparkDbApiError
from engines.spark.spark_kafka import SparkKafkaConnection, SparkKafkaCursor, connection


def _make_done_future(value=None) -> Future:
    fut = Future()
    fut.set_result(value)
    return fut


def _make_spark_mock(reject_batch_latest: bool = False):
    spark = MagicMock()
    batch_df_sentinel = MagicMock(name="batch_read_df")
    stream_df_sentinel = MagicMock(name="stream_read_df")
    captured = {"read_options": None, "stream_options": None}

    def _read_format(fmt: str):
        reader = MagicMock()

        def _options(**opts):
            captured["read_options"] = opts
            loader = MagicMock()

            def _load():
                if reject_batch_latest:
                    starting = opts.get("startingOffsets")
                    if starting == "latest":
                        raise ValueError("starting offset can't be latest for batch queries on Kafka")
                    if isinstance(starting, str) and starting.startswith("{"):
                        parsed = json.loads(starting)
                        for partitions in parsed.values():
                            if any(offset == -1 for offset in partitions.values()):
                                raise ValueError("starting offset can't be latest for batch queries on Kafka")
                return batch_df_sentinel

            loader.load.side_effect = _load
            return loader

        reader.options.side_effect = _options
        return reader

    def _stream_format(fmt: str):
        reader = MagicMock()

        def _options(**opts):
            captured["stream_options"] = opts
            loader = MagicMock()
            loader.load.return_value = stream_df_sentinel
            return loader

        reader.options.side_effect = _options
        return reader

    spark.read.format.side_effect = _read_format
    spark.readStream.format.side_effect = _stream_format
    return spark, captured, batch_df_sentinel, stream_df_sentinel


def _make_batch_write_df():
    df = MagicMock()
    df.isStreaming = False
    captured = {"write_options": None}

    def _write_format(fmt: str):
        writer = MagicMock()

        def _options(**opts):
            captured["write_options"] = opts
            saver = MagicMock()
            saver.mode.return_value = saver
            return saver

        writer.options.side_effect = _options
        return writer

    df.write.format.side_effect = _write_format
    return df, captured


def _make_streaming_write_df():
    df = MagicMock()
    df.isStreaming = True

    writer = MagicMock()
    writer.options.return_value = writer
    writer.option.return_value = writer
    writer.outputMode.return_value = writer

    query = MagicMock()
    query.name = "kafka_stream_query"
    query.isActive = True
    writer.start.return_value = query

    df.writeStream.format.return_value = writer
    return df, writer, query


class TestSparkKafka(unittest.TestCase):
    def test_kafka_config_none_and_no_shared_mutable_default(self):
        with self.subTest(case="options_factory_none"):
            opts = SparkKafkaCursor._kafka_options_factory(starting_mode="earliest", kafka_config=None)
            self.assertEqual(opts["startingOffsets"], "earliest")

        with self.subTest(case="cursor_with_none_config"):
            spark, _, _, _ = _make_spark_mock()
            admin = MagicMock()
            cursor = SparkKafkaCursor(spark, admin, "localhost:9092", kafka_config=None)
            cursor.execute('{"consume": {"topics": ["events"]}}')

            batch_df, _ = _make_batch_write_df()
            cursor.execute('{"produce": {"topic": "events"}}', payload=batch_df)

        with self.subTest(case="no_shared_mutable_default"):
            spark, _, _, _ = _make_spark_mock()
            admin = MagicMock()
            c1 = SparkKafkaCursor(spark, admin, "localhost:9092")
            c2 = SparkKafkaCursor(spark, admin, "localhost:9092")
            self.assertIsNot(c1._kafka_config, c2._kafka_config)

            with patch("engines.spark.spark_kafka.AdminClient", return_value=admin):
                conn1 = connection(spark, "localhost:9092")
                conn2 = connection(spark, "localhost:9092")
            self.assertIsNot(conn1.kafka_config, conn2.kafka_config)

    def test_fetchstreamdf_before_consume_and_with_positional_batch_size(self):
        spark, _, _, stream_df_sentinel = _make_spark_mock()
        admin = MagicMock()
        cursor = SparkKafkaCursor(spark, admin, "localhost:9092")

        with self.subTest(case="before_consume"):
            self.assertIsNone(next(cursor.fetchstreamdf()))

        with self.subTest(case="positional_batch_size"):
            cursor.execute('{"consume": {"topics": ["events"]}}')
            self.assertIs(next(cursor.fetchstreamdf(100)), stream_df_sentinel)

    def test_subscribe_with_starting_mode_latest_does_not_fail_streaming_via_eager_batch_read(self):
        with self.subTest(case="starting_mode_latest"):
            spark, _, _, stream_df_sentinel = _make_spark_mock(reject_batch_latest=True)
            admin = MagicMock()
            cursor = SparkKafkaCursor(spark, admin, "localhost:9092", starting_mode="latest")

            cursor.execute('{"consume": {"topics": ["events"]}}')
            self.assertIs(next(cursor.fetchstreamdf()), stream_df_sentinel)

        with self.subTest(case="stored_offsets_latest_sentinel"):
            spark, _, _, stream_df_sentinel = _make_spark_mock(reject_batch_latest=True)
            admin = MagicMock()
            admin.list_topics.return_value = SimpleNamespace(
                topics={"events": SimpleNamespace(partitions={0: object()})}
            )
            cursor = SparkKafkaCursor(spark, admin, "localhost:9092", starting_mode="earliest")

            cursor.execute('{"consume": {"topics": ["events"], "stored_offsets": {"events": {"0": -1}}}}')
            self.assertIs(next(cursor.fetchstreamdf()), stream_df_sentinel)

    def test_subscribe_detects_alternation_grouping_and_escape_regex_metacharacters(self):
        for topics in (["orders|payments"], ["(orders|payments)"], [r"events_\d"]):
            with self.subTest(topics=topics):
                spark, captured, _, _ = _make_spark_mock()
                admin = MagicMock()
                cursor = SparkKafkaCursor(spark, admin, "localhost:9092")

                cursor.execute(json.dumps({"consume": {"topics": topics}}))

                opts = captured["stream_options"]
                self.assertIn("subscribePattern", opts)
                self.assertNotIn("subscribe", opts)

    def test_subscribe_pattern_anchoring_respects_alternation_precedence(self):
        with self.subTest(topics=["foo|bar.*"]):
            spark, captured, _, _ = _make_spark_mock()
            admin = MagicMock()
            cursor = SparkKafkaCursor(spark, admin, "localhost:9092")

            cursor.execute(json.dumps({"consume": {"topics": ["foo|bar.*"]}}))
            pattern = captured["stream_options"]["subscribePattern"]

            self.assertIsNotNone(re.search(pattern, "foo"))
            self.assertIsNotNone(re.search(pattern, "bar_123"))
            self.assertIsNone(re.search(pattern, "foo_unrelated"))
            self.assertIsNone(re.search(pattern, "unrelated_bar"))

        with self.subTest(topics=["^foo|bar$"]):
            spark, captured, _, _ = _make_spark_mock()
            admin = MagicMock()
            cursor = SparkKafkaCursor(spark, admin, "localhost:9092")

            cursor.execute(json.dumps({"consume": {"topics": ["^foo|bar$"]}}))
            pattern = captured["stream_options"]["subscribePattern"]

            self.assertIsNotNone(re.search(pattern, "foo"))
            self.assertIsNotNone(re.search(pattern, "bar"))
            self.assertIsNone(re.search(pattern, "foo_unrelated"))
            self.assertIsNone(re.search(pattern, "unrelated_bar"))

    def test_subscribe_stored_offsets_does_not_leak_unsubscribed_dotted_topic_matches(self):
        spark, captured, _, _ = _make_spark_mock()
        admin = MagicMock()
        admin.list_topics.return_value = SimpleNamespace(
            topics={
                "SOURCE.TRANSACTION": SimpleNamespace(partitions={0: object()}),
                "SOURCE_TRANSACTION": SimpleNamespace(partitions={0: object()}),
            }
        )
        cursor = SparkKafkaCursor(spark, admin, "localhost:9092")

        cursor.execute(
            json.dumps(
                {
                    "consume": {
                        "topics": ["SOURCE.TRANSACTION"],
                        "stored_offsets": {"SOURCE.TRANSACTION": {"0": 10}},
                    }
                }
            )
        )

        opts = captured["stream_options"]
        self.assertEqual(opts["subscribe"], "SOURCE.TRANSACTION")
        self.assertEqual(json.loads(opts["startingOffsets"]), {"SOURCE.TRANSACTION": {"0": 11}})

    def test_subscribe_stored_offsets_with_no_matching_topics_does_not_set_empty_json(self):
        spark, captured, _, _ = _make_spark_mock()
        admin = MagicMock()
        admin.list_topics.return_value = SimpleNamespace(topics={})
        cursor = SparkKafkaCursor(spark, admin, "localhost:9092", starting_mode="earliest")

        cursor.execute(
            json.dumps(
                {
                    "consume": {
                        "topics": ["new_topic"],
                        "stored_offsets": {"new_topic": {"0": 5}},
                    }
                }
            )
        )

        opts = captured["stream_options"]
        self.assertNotEqual(opts["startingOffsets"], "{}")
        self.assertEqual(opts["startingOffsets"], "earliest")

    def test_produce_without_dataframe_raises_clear_error_not_attribute_error(self):
        spark, _, _, _ = _make_spark_mock()
        admin = MagicMock()
        cursor = SparkKafkaCursor(spark, admin, "localhost:9092")

        with self.assertRaises((ValueError, TypeError, SparkDbApiError)):
            cursor.execute('{"produce": {"topic": "events"}}')

    def test_produce_does_not_pass_consumer_only_options_to_kafka_sink(self):
        spark, _, _, _ = _make_spark_mock()
        admin = MagicMock()
        cursor = SparkKafkaCursor(spark, admin, "localhost:9092")
        batch_df, captured = _make_batch_write_df()

        cursor.execute('{"produce": {"topic": "out"}}', payload=batch_df)

        opts = captured["write_options"]
        self.assertEqual(opts["topic"], "out")
        self.assertEqual(opts["kafka.bootstrap.servers"], "localhost:9092")
        for consumer_opt in ("startingOffsets", "failOnDataLoss", "includeHeaders"):
            self.assertNotIn(consumer_opt, opts)

    def test_produce_streaming_temp_checkpoint_is_valid_uri_and_stops_query_on_interrupt(self):
        with self.subTest(case="valid_file_uri"):
            parent = tempfile.mkdtemp(prefix="lumigen space ")
            ckpt_dir = os.path.join(parent, "spark-tmp-ckpt_test")
            os.makedirs(ckpt_dir, exist_ok=True)
            try:
                spark, _, _, _ = _make_spark_mock()
                spark.conf.get.return_value = None
                admin = MagicMock()
                cursor = SparkKafkaCursor(spark, admin, "localhost:9092")
                streaming_df, writer, _ = _make_streaming_write_df()

                with patch("engines.spark.spark_kafka.tempfile.mkdtemp", return_value=ckpt_dir):
                    cursor.execute('{"produce": {"topic": "out"}}', payload=streaming_df)

                checkpoint_calls = [
                    call.args[1]
                    for call in writer.option.call_args_list
                    if len(call.args) >= 2 and call.args[0] == "checkpointLocation"
                ]
                self.assertEqual(len(checkpoint_calls), 1)
                checkpoint_loc = checkpoint_calls[0]
                self.assertNotIn("\\", checkpoint_loc)
                self.assertNotIn(" ", checkpoint_loc)
                self.assertEqual(checkpoint_loc, Path(ckpt_dir).as_uri())
            finally:
                shutil.rmtree(parent, ignore_errors=True)

        with self.subTest(case="stops_query_before_rmtree_on_interrupt"):
            spark, _, _, _ = _make_spark_mock()
            spark.conf.get.return_value = None
            admin = MagicMock()
            cursor = SparkKafkaCursor(spark, admin, "localhost:9092")
            streaming_df, _, query = _make_streaming_write_df()

            events = []
            query.isActive = True
            query.awaitTermination.side_effect = KeyboardInterrupt()
            query.stop.side_effect = lambda: events.append("stop")

            real_rmtree = shutil.rmtree

            def _tracked_rmtree(path, *args, **kwargs):
                events.append("rmtree")
                return real_rmtree(path, *args, **kwargs)

            with patch("engines.spark.spark_kafka.shutil.rmtree", side_effect=_tracked_rmtree):
                with self.assertRaises(KeyboardInterrupt):
                    cursor.execute('{"produce": {"topic": "out"}}', payload=streaming_df)

            query.stop.assert_called_once()
            self.assertIn("stop", events)
            self.assertIn("rmtree", events)
            self.assertLess(events.index("stop"), events.index("rmtree"))

    def test_create_topic_with_none_partitions_or_replication_factor(self):
        spark, _, _, _ = _make_spark_mock()
        admin = MagicMock()
        admin.create_topics.return_value = {"orders": _make_done_future()}
        cursor = SparkKafkaCursor(spark, admin, "localhost:9092")

        cursor.execute('{"create": {"topic": "orders", "num_partitions": null, "replication_factor": null}}')

        admin.create_topics.assert_called_once()
        topics_arg = admin.create_topics.call_args.args[0]
        self.assertEqual(len(topics_arg), 1)
        self.assertIsInstance(topics_arg[0], NewTopic)
        self.assertEqual(topics_arg[0].topic, "orders")

    def test_clear_topics_skips_delete_records_when_matched_topic_has_no_partitions(self):
        spark, _, _, _ = _make_spark_mock()
        admin = MagicMock()
        admin.list_topics.return_value = SimpleNamespace(
            topics={"empty_topic": SimpleNamespace(partitions={})}
        )
        cursor = SparkKafkaCursor(spark, admin, "localhost:9092")

        cursor.execute('{"clear": {"topics": ["empty_topic"]}}')

        admin.delete_records.assert_not_called()

    def test_create_topic_direct_with_none_partitions_or_replication_factor(self):
        spark, _, _, _ = _make_spark_mock()
        admin = MagicMock()
        admin.create_topics.return_value = {"orders": _make_done_future()}
        cursor = SparkKafkaCursor(spark, admin, "localhost:9092")

        cursor._create_topic("orders", num_partitions=None, replication_factor=None)

        admin.create_topics.assert_called_once()
        new_topic = admin.create_topics.call_args.args[0][0]
        self.assertIsInstance(new_topic, NewTopic)
        self.assertEqual(new_topic.topic, "orders")
        self.assertEqual(new_topic.num_partitions, 1)
        self.assertEqual(new_topic.replication_factor, 1)

    def test_lazy_fetchdf_applies_limit_and_fetchall_triggers_read(self):
        spark, captured, batch_df_sentinel, _ = _make_spark_mock()
        limited_df = MagicMock(name="limited_df")
        limited_df.collect.return_value = [("k1", "v1")]
        batch_df_sentinel.limit.return_value = limited_df
        admin = MagicMock()
        cursor = SparkKafkaCursor(spark, admin, "localhost:9092")

        cursor.execute("SELECT * FROM events LIMIT 5")

        spark.read.format.assert_not_called()
        rows = cursor.fetchall()
        spark.read.format.assert_called_once_with("kafka")
        self.assertEqual(captured["read_options"]["subscribe"], "events")
        batch_df_sentinel.limit.assert_called_once_with(5)
        self.assertEqual(rows, [("k1", "v1")])

    def test_connection_forwards_admin_safe_config_only(self):
        spark, _, _, _ = _make_spark_mock()
        admin_mock = MagicMock()
        kafka_cfg = {
            "security.protocol": "SASL_SSL",
            "ssl.ca.location": "/path/to/ca.pem",
            "sasl.mechanism": "SCRAM-SHA-256",
            "fetch.min.bytes": 1024,
            "acks": "all",
        }
        with patch("engines.spark.spark_kafka.AdminClient", return_value=admin_mock) as admin_cls:
            SparkKafkaConnection(spark, "localhost:9092", kafka_config=kafka_cfg)

        admin_conf = admin_cls.call_args.args[0]
        self.assertEqual(admin_conf["bootstrap.servers"], "localhost:9092")
        self.assertEqual(admin_conf["security.protocol"], "SASL_SSL")
        self.assertEqual(admin_conf["ssl.ca.location"], "/path/to/ca.pem")
        self.assertEqual(admin_conf["sasl.mechanism"], "SCRAM-SHA-256")
        self.assertNotIn("fetch.min.bytes", admin_conf)
        self.assertNotIn("acks", admin_conf)

    def test_connection_ping_validates_nodes_and_wraps_timeout(self):
        spark, _, _, _ = _make_spark_mock()
        admin_mock = MagicMock()

        with patch("engines.spark.spark_kafka.AdminClient", return_value=admin_mock):
            conn = SparkKafkaConnection(spark, "localhost:9092")

        with self.subTest(case="missing_nodes"):
            admin_mock.describe_cluster.return_value = _make_done_future(
                SimpleNamespace(nodes=[], controller=SimpleNamespace(id=1, host="127.0.0.1", port=9092))
            )
            with self.assertRaises(KafkaException):
                conn.ping(timeout=1.0)

        with self.subTest(case="timeout"):
            timed_out_future = MagicMock()
            timed_out_future.result.side_effect = FuturesTimeoutError()
            admin_mock.describe_cluster.return_value = timed_out_future
            with self.assertRaises(KafkaException):
                conn.ping(timeout=0.5)

    def test_kafka_options_factory_excludes_spark_forbidden_group_id(self):
        opts = SparkKafkaCursor._kafka_options_factory(
            starting_mode="earliest",
            kafka_config={"group.id": "my-group", "max.partition.fetch.bytes": 1024},
            for_sink=False,
        )
        self.assertNotIn("kafka.group.id", opts)
        self.assertEqual(opts["kafka.max.partition.fetch.bytes"], 1024)

    def test_subscribe_with_empty_stored_offsets_topic_map_preserves_starting_mode_latest(self):
        spark, captured, _, _ = _make_spark_mock()
        admin = MagicMock()
        admin.list_topics.return_value = SimpleNamespace(
            topics={"events": SimpleNamespace(partitions={0: object()})}
        )
        cursor = SparkKafkaCursor(spark, admin, "localhost:9092", starting_mode="latest")

        cursor.execute(
            json.dumps(
                {
                    "consume": {
                        "topics": ["events"],
                        "stored_offsets": {"events": {}},
                    }
                }
            )
        )

        self.assertEqual(captured["stream_options"]["startingOffsets"], "latest")

    def test_subscribe_failure_does_not_leave_split_brain_cursor_state(self):
        spark, _, _, stream_a = _make_spark_mock()
        admin = MagicMock()
        cursor = SparkKafkaCursor(spark, admin, "localhost:9092")

        cursor.execute('{"consume": {"topics": ["topic_a"]}}')
        self.assertIs(next(cursor.fetchstreamdf()), stream_a)

        spark.readStream.format.side_effect = RuntimeError("stream init failed")
        with self.assertRaises(RuntimeError):
            cursor.execute('{"consume": {"topics": ["topic_b"]}}')

        self.assertIsNone(next(cursor.fetchstreamdf()))
        self.assertIsNone(cursor.fetchdf())
        spark.read.format.assert_not_called()

    def test_non_consume_execute_clears_previous_consume_state(self):
        spark, _, _, _ = _make_spark_mock()
        admin = MagicMock()
        admin.list_topics.return_value = SimpleNamespace(
            topics={"events": SimpleNamespace(partitions={0: object()})}
        )
        admin.delete_topics.return_value = {"events": _make_done_future()}
        cursor = SparkKafkaCursor(spark, admin, "localhost:9092")

        cursor.execute('{"consume": {"topics": ["events"]}}')
        cursor.execute('{"delete": {"topics": ["events"]}}')

        self.assertIsNone(cursor.fetchdf())
        self.assertIsNone(next(cursor.fetchstreamdf()))
        spark.read.format.assert_not_called()
        with self.assertRaises(ProgrammingError):
            cursor.fetchall()

    def test_fetchmany_negative_size_does_not_trigger_lazy_batch_read(self):
        spark, _, _, _ = _make_spark_mock(reject_batch_latest=True)
        admin = MagicMock()
        cursor = SparkKafkaCursor(spark, admin, "localhost:9092", starting_mode="latest")

        cursor.execute('{"consume": {"topics": ["events"]}}')

        with self.assertRaises(ProgrammingError):
            cursor.fetchmany(-1)

        spark.read.format.assert_not_called()

    def test_connection_excludes_java_only_ssl_sasl_props_from_librdkafka_admin_client(self):
        spark, _, _, _ = _make_spark_mock()
        admin_mock = MagicMock()
        java_only_keys = (
            "sasl.jaas.config",
            "ssl.truststore.location",
            "ssl.truststore.password",
            "ssl.truststore.type",
            "ssl.keystore.type",
            "ssl.protocol",
            "ssl.enabled.protocols",
        )
        kafka_cfg = {
            "security.protocol": "SASL_SSL",
            "sasl.mechanism": "SCRAM-SHA-256",
            "ssl.ca.location": "/path/to/ca.pem",
            "sasl.jaas.config": "org.apache.kafka.common.security.scram.ScramLoginModule required;",
            "ssl.truststore.location": "/path/to/truststore.jks",
            "ssl.truststore.password": "secret",
            "ssl.truststore.type": "JKS",
            "ssl.keystore.type": "PKCS12",
            "ssl.protocol": "TLSv1.3",
            "ssl.enabled.protocols": "TLSv1.3,TLSv1.2",
        }
        with patch("engines.spark.spark_kafka.AdminClient", return_value=admin_mock) as admin_cls:
            conn = SparkKafkaConnection(spark, "localhost:9092", kafka_config=kafka_cfg)

        admin_conf = admin_cls.call_args.args[0]
        self.assertEqual(admin_conf["bootstrap.servers"], "localhost:9092")
        self.assertEqual(admin_conf["security.protocol"], "SASL_SSL")
        self.assertEqual(admin_conf["sasl.mechanism"], "SCRAM-SHA-256")
        self.assertEqual(admin_conf["ssl.ca.location"], "/path/to/ca.pem")
        for key in java_only_keys:
            self.assertNotIn(key, admin_conf)
            self.assertIn(key, conn.kafka_config)

    def test_subscribe_and_filter_topics_preserve_regex_backreferences_and_inline_flags(self):
        with self.subTest(case="subscribe_backreference"):
            spark, captured, _, _ = _make_spark_mock()
            admin = MagicMock()
            cursor = SparkKafkaCursor(spark, admin, "localhost:9092")

            cursor.execute(json.dumps({"consume": {"topics": [r"(foo)-\1"]}}))
            pattern = captured["stream_options"]["subscribePattern"]
            compiled = re.compile(pattern)

            self.assertIsNotNone(compiled.search("foo-foo"))
            self.assertIsNone(compiled.search("foo-foo-extra"))

        with self.subTest(case="subscribe_alternation_backreference"):
            spark, captured, _, _ = _make_spark_mock()
            admin = MagicMock()
            cursor = SparkKafkaCursor(spark, admin, "localhost:9092")

            cursor.execute(json.dumps({"consume": {"topics": [r"(a)\1|b"]}}))
            pattern = captured["stream_options"]["subscribePattern"]
            compiled = re.compile(pattern)

            self.assertIsNotNone(compiled.search("aa"))
            self.assertIsNotNone(compiled.search("b"))
            self.assertIsNone(compiled.search("aa_extra"))

        with self.subTest(case="filter_topics_alternation_backreference"):
            spark, _, _, _ = _make_spark_mock()
            admin = MagicMock()
            admin.list_topics.return_value = SimpleNamespace(
                topics={
                    "aa": SimpleNamespace(partitions={0: object()}),
                    "b": SimpleNamespace(partitions={0: object()}),
                    "ab": SimpleNamespace(partitions={0: object()}),
                }
            )
            cursor = SparkKafkaCursor(spark, admin, "localhost:9092")

            matched = cursor.filter_topics([r"(a)\1|b"])
            self.assertEqual(set(matched.keys()), {"aa", "b"})

    def test_failed_execute_on_parse_or_metadata_error_clears_previous_consume_state(self):
        with self.subTest(case="parse_error"):
            spark, _, _, stream_a = _make_spark_mock()
            admin = MagicMock()
            cursor = SparkKafkaCursor(spark, admin, "localhost:9092")

            cursor.execute('{"consume": {"topics": ["topic_a"]}}')
            self.assertIs(next(cursor.fetchstreamdf()), stream_a)

            with self.assertRaises(SQLParseError):
                cursor.execute("INVALID SQL")

            self.assertIsNone(next(cursor.fetchstreamdf()))
            self.assertIsNone(cursor.fetchdf())
            spark.read.format.assert_not_called()
            with self.assertRaises(ProgrammingError):
                cursor.fetchall()

        with self.subTest(case="list_topics_error_in_subscribe"):
            spark, _, _, stream_a = _make_spark_mock()
            admin = MagicMock()
            cursor = SparkKafkaCursor(spark, admin, "localhost:9092")

            cursor.execute('{"consume": {"topics": ["topic_a"]}}')
            self.assertIs(next(cursor.fetchstreamdf()), stream_a)

            admin.list_topics.side_effect = KafkaException("broker unreachable")
            with self.assertRaises(KafkaException):
                cursor.execute(
                    '{"consume": {"topics": ["topic_b"], "stored_offsets": {"topic_b": {"0": 5}}}}'
                )

            self.assertIsNone(next(cursor.fetchstreamdf()))
            self.assertIsNone(cursor.fetchdf())
            spark.read.format.assert_not_called()
            with self.assertRaises(ProgrammingError):
                cursor.fetchall()

    def test_produce_streaming_cleans_up_temp_checkpoint_when_option_fails(self):
        parent = tempfile.mkdtemp(prefix="lumigen_ckpt_leak_")
        ckpt_dir = os.path.join(parent, "spark-tmp-ckpt_test")
        os.makedirs(ckpt_dir, exist_ok=True)
        try:
            spark, _, _, _ = _make_spark_mock()
            spark.conf.get.return_value = None
            admin = MagicMock()
            cursor = SparkKafkaCursor(spark, admin, "localhost:9092")
            streaming_df, writer, _ = _make_streaming_write_df()
            writer.option.side_effect = RuntimeError("option failed")

            with patch("engines.spark.spark_kafka.tempfile.mkdtemp", return_value=ckpt_dir):
                with self.assertRaises(RuntimeError):
                    cursor.execute('{"produce": {"topic": "out"}}', payload=streaming_df)

            self.assertFalse(os.path.exists(ckpt_dir))
        finally:
            shutil.rmtree(parent, ignore_errors=True)

    def test_connection_excludes_additional_java_only_kafka_props_from_admin_client(self):
        spark, _, _, _ = _make_spark_mock()
        admin_mock = MagicMock()
        additional_java_only_keys = (
            "ssl.truststore.certificates",
            "ssl.keystore.certificate.chain",
            "ssl.keystore.key",
            "ssl.engine.factory.class",
            "security.providers",
            "metadata.max.idle.ms",
            "socket.connection.setup.timeout.max.ms",
            "sasl.login.connect.timeout.ms",
            "sasl.login.read.timeout.ms",
            "sasl.oauthbearer.jwks.endpoint.url",
        )
        kafka_cfg = {
            "security.protocol": "SSL",
            "ssl.ca.location": "/ca.pem",
            **{k: "val" for k in additional_java_only_keys},
        }
        with patch("engines.spark.spark_kafka.AdminClient", return_value=admin_mock) as admin_cls:
            conn = SparkKafkaConnection(spark, "localhost:9092", kafka_config=kafka_cfg)

        admin_conf = admin_cls.call_args.args[0]
        self.assertEqual(admin_conf["security.protocol"], "SSL")
        self.assertEqual(admin_conf["ssl.ca.location"], "/ca.pem")
        for key in additional_java_only_keys:
            self.assertNotIn(key, admin_conf)
            self.assertIn(key, conn.kafka_config)

    def test_subscribe_multiple_regex_topics_preserves_backreferences_across_branches(self):
        with self.subTest(case="two_backreferenced_topics"):
            spark, captured, _, _ = _make_spark_mock()
            admin = MagicMock()
            cursor = SparkKafkaCursor(spark, admin, "localhost:9092")

            cursor.execute(json.dumps({"consume": {"topics": [r"(foo)-\1", r"(bar)-\1"]}}))
            pattern = captured["stream_options"]["subscribePattern"]

            self.assertIsNotNone(re.search(pattern, "foo-foo"))
            self.assertIsNotNone(re.search(pattern, "bar-bar"))
            self.assertIsNone(re.search(pattern, "bar-foo"))

        with self.subTest(case="subscribe_pattern_and_filter_topics_agree"):
            spark, captured, _, _ = _make_spark_mock()
            admin = MagicMock()
            admin.list_topics.return_value = SimpleNamespace(
                topics={
                    "orders": SimpleNamespace(partitions={0: object()}),
                    "v1-v1": SimpleNamespace(partitions={0: object()}),
                }
            )
            cursor = SparkKafkaCursor(spark, admin, "localhost:9092")

            cursor.execute(
                json.dumps(
                    {
                        "consume": {
                            "topics": [r"(orders|payments)", r"(v\d+)-\1"],
                            "stored_offsets": {"v1-v1": {"0": 4}},
                        }
                    }
                )
            )
            opts = captured["stream_options"]
            self.assertIn("v1-v1", json.loads(opts["startingOffsets"]))
            self.assertIsNotNone(re.search(opts["subscribePattern"], "v1-v1"))

    def test_kafka_options_factory_filters_java_producer_and_consumer_only_keys(self):
        kafka_cfg = {
            "metadata.max.idle.ms": 30000,
            "buffer.memory": 33554432,
            "max.poll.records": 500,
            "max.partition.fetch.bytes": 1048576,
        }
        consumer_opts = SparkKafkaCursor._kafka_options_factory(
            kafka_config=kafka_cfg,
            for_sink=False,
        )
        self.assertNotIn("kafka.metadata.max.idle.ms", consumer_opts)
        self.assertNotIn("kafka.buffer.memory", consumer_opts)
        self.assertEqual(consumer_opts["kafka.max.poll.records"], 500)
        self.assertEqual(consumer_opts["kafka.max.partition.fetch.bytes"], 1048576)

        producer_opts = SparkKafkaCursor._kafka_options_factory(
            kafka_config=kafka_cfg,
            for_sink=True,
        )
        self.assertEqual(producer_opts["kafka.metadata.max.idle.ms"], 30000)
        self.assertEqual(producer_opts["kafka.buffer.memory"], 33554432)
        self.assertNotIn("kafka.max.poll.records", producer_opts)
        self.assertNotIn("kafka.max.partition.fetch.bytes", producer_opts)


if __name__ == "__main__":
    unittest.main()
