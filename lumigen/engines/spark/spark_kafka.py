from __future__ import annotations
import concurrent.futures
import typing as t
import os
from pathlib import Path
import re
import json
import time
import uuid
import tempfile
import shutil
import logging
from confluent_kafka import KafkaException, TopicPartition, OFFSET_END
from confluent_kafka.admin import AdminClient, NewTopic

if t.TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession

from engines.spark.errors import NotSupportedError, ProgrammingError
from engines.spark.spark_session import SparkSessionCursor, SparkSessionConnection
from engines.kafka.kafka_client import (
    _ADMIN_SAFE_KEYS,
    _ADMIN_SAFE_PREFIXES,
    _CONSUMER_ONLY_CONFIG_KEYS,
    _CONSUMER_ONLY_CONFIG_PREFIXES,
    _PRODUCER_ONLY_CONFIG_KEYS,
    _PRODUCER_ONLY_CONFIG_PREFIXES,
    KafkaClientConnection,
    KafkaClientCursor,
)
from engines.kafka.request_parser import (
    KafkaRequestParser,
    RequestParseError,
    SQLParseError,
    _REGEX_META_CHARS,
)
from utils import merge_dicts

logger = logging.getLogger(__name__)

# Java Kafka client SSL/SASL properties understood by Spark/JVM clients
# that librdkafka (`confluent_kafka.AdminClient`) rejects.
_JAVA_ONLY_ADMIN_CONFIG_KEYS = frozenset((
    "sasl.jaas.config",
    "ssl.truststore.location",
    "ssl.truststore.password",
    "ssl.truststore.type",
    "ssl.truststore.certificates",
    "ssl.keystore.type",
    "ssl.keystore.certificate.chain",
    "ssl.keystore.key",
    "ssl.protocol",
    "ssl.enabled.protocols",
    "ssl.cipher.suites",
    "ssl.provider",
    "ssl.secure.random.implementation",
    "ssl.trustmanager.algorithm",
    "ssl.keymanager.algorithm",
    "ssl.engine.factory.class",
    "security.providers",
    "metadata.max.idle.ms",
    "metadata.recovery.strategy",
    "socket.connection.setup.timeout.max.ms",
    "sasl.login.callback.handler.class",
    "sasl.client.callback.handler.class",
    "sasl.login.class",
    "sasl.login.connect.timeout.ms",
    "sasl.login.read.timeout.ms",
    "sasl.login.retry.backoff.ms",
    "sasl.login.retry.backoff.max.ms",
    "sasl.login.refresh.window.factor",
    "sasl.login.refresh.window.jitter",
    "sasl.login.refresh.min.period.seconds",
    "sasl.login.refresh.buffer.seconds",
    "sasl.kerberos.kinit.cmd",
    "sasl.kerberos.min.time.before.relogin",
    "sasl.kerberos.ticket.renew.jitter",
    "sasl.kerberos.ticket.renew.window.factor",
    "sasl.oauthbearer.jwks.endpoint.url",
    "sasl.oauthbearer.clock.skew.seconds",
    "sasl.oauthbearer.expected.audience",
    "sasl.oauthbearer.expected.issuer",
    "sasl.oauthbearer.scope.claim.name",
    "sasl.oauthbearer.sub.claim.name",
))


def _generate_unique_id(prefix: str = "lumigen") -> str:
    return f"{prefix}-{uuid.uuid4()}"


class SparkKafkaCursor(SparkSessionCursor):
    LATEST_OFFSET = -1
    EARLIEST_OFFSET = -2
    # Some Kafka params cannot be set and the Kafka source or sink will throw an exception
    # (https://spark.apache.org/docs/3.5.1/structured-streaming-kafka-integration.html)
    FORBIDDEN_KAFKA_PARAMS = frozenset((
        "group.id",
        "auto.offset.reset",
        "key.deserializer", "value.deserializer", "key.serializer", "value.serializer",
        "enable.auto.commit",
        "interceptor.classes",
    ))

    def __init__(
        self,
        spark: SparkSession,
        admin: AdminClient,
        bootstrap_servers: str,
        group_id: t.Optional[str] = None,
        starting_mode: t.Optional[str] = "earliest",
        kafka_config: t.Optional[t.Dict[str, t.Any]] = None,
    ):
        super().__init__(spark)
        self._admin = admin
        self._bootstrap_servers = bootstrap_servers
        self._group_id = group_id
        self._starting_mode = starting_mode or "earliest"
        self._kafka_config = dict(kafka_config) if kafka_config is not None else {}
        self._stream_df: t.Optional[DataFrame] = None
        self._consumer_config: t.Optional[t.Dict[str, t.Any]] = None
        self._consume_limit: t.Optional[int] = None

    @classmethod
    def _kafka_options_factory(
        cls,
        starting_mode: t.Optional[str] = "earliest",
        kafka_config: t.Optional[t.Dict[str, t.Any]] = None,
        *,
        for_sink: bool = False,
    ) -> t.Dict[str, t.Any]:
        if for_sink:
            kafka_options: t.Dict[str, t.Any] = {}
        else:
            kafka_options = {
                "startingOffsets": starting_mode or "earliest",
                "failOnDataLoss": True,
                "includeHeaders": True,
            }

        for k, v in (kafka_config or {}).items():
            if k in cls.FORBIDDEN_KAFKA_PARAMS:
                logger.warning(f"Kafka param {k} cannot be set.")
                continue
            if for_sink and (
                k in _CONSUMER_ONLY_CONFIG_KEYS
                or k.startswith(_CONSUMER_ONLY_CONFIG_PREFIXES)
            ):
                continue
            if not for_sink and (
                k in _PRODUCER_ONLY_CONFIG_KEYS
                or k.startswith(_PRODUCER_ONLY_CONFIG_PREFIXES)
            ):
                continue
            kafka_options[f"kafka.{k}"] = v

        return kafka_options

    @staticmethod
    def _has_regex_meta(pattern: str) -> bool:
        return any(ch in _REGEX_META_CHARS for ch in pattern)

    @staticmethod
    def _count_capturing_groups(pattern: str) -> int:
        count = 0
        n = len(pattern)
        i = 0
        in_char_class = False
        char_class_start = -1

        while i < n:
            ch = pattern[i]
            if ch == "\\":
                i += 2
                continue
            if in_char_class:
                if ch == "]" and i != char_class_start and not (
                    i == char_class_start + 1 and pattern[char_class_start] == "^"
                ):
                    in_char_class = False
                i += 1
                continue
            if ch == "[":
                in_char_class = True
                char_class_start = i + 1
                i += 1
                continue
            if ch == "(":
                if i + 1 >= n or pattern[i + 1] != "?":
                    count += 1
                elif pattern.startswith("(?P<", i):
                    count += 1
                elif pattern.startswith("(?<", i) and not pattern.startswith(("(?<=", "(?<!"), i):
                    count += 1
            i += 1

        return count

    @classmethod
    def _shift_regex_backreferences(cls, pattern: str, group_offset: int) -> t.Tuple[str, int]:
        total_groups = cls._count_capturing_groups(pattern)
        if group_offset == 0 or total_groups == 0:
            return pattern, total_groups

        out: t.List[str] = []
        n = len(pattern)
        i = 0
        in_char_class = False
        char_class_start = -1

        while i < n:
            ch = pattern[i]
            if ch == "\\":
                if in_char_class or i + 1 >= n:
                    out.append(pattern[i : i + 2])
                    i += 2
                    continue
                nxt = pattern[i + 1]
                if "1" <= nxt <= "9":
                    j = i + 1
                    while j < n and pattern[j].isdigit():
                        j += 1
                    digits = pattern[i + 1 : j]
                    best_len = 0
                    for k in range(1, len(digits) + 1):
                        if int(digits[:k]) <= total_groups:
                            best_len = k
                        else:
                            break
                    if best_len > 0:
                        ref_num = int(digits[:best_len])
                        out.append(f"\\{ref_num + group_offset}{digits[best_len:]}")
                        i = j
                        continue
                out.append(pattern[i : i + 2])
                i += 2
                continue
            if in_char_class:
                out.append(ch)
                if ch == "]" and i != char_class_start and not (
                    i == char_class_start + 1 and pattern[char_class_start] == "^"
                ):
                    in_char_class = False
                i += 1
                continue
            if ch == "[":
                in_char_class = True
                char_class_start = i + 1
            out.append(ch)
            i += 1

        return "".join(out), total_groups

    @classmethod
    def _anchor_subscribe_pattern(cls, pattern: str) -> str:
        if not cls._has_regex_meta(pattern):
            return f"^{re.escape(pattern)}$"
        inner = pattern[1:] if pattern.startswith("^") else pattern
        if inner.endswith("$"):
            backslashes = len(inner) - 1 - len(inner[:-1].rstrip("\\"))
            if backslashes % 2 == 0:
                inner = inner[:-1]
        if "|" in inner:
            return f"^(?:{inner})$"
        return f"^{inner}$"

    def _reset_consume_state(self) -> None:
        self._consumer_config = None
        self._consume_limit = None
        self._last_df = None
        self._stream_df = None
        self._last_output = None
        self._last_output_cursor = 0

    def execute(self, request: str, payload: t.Optional[t.Any] = None, **kwargs) -> None:
        if kwargs.get("parameters"):
            raise NotSupportedError("Parameterized queries are not supported")

        self._reset_consume_state()
        try:
            parsed_request = KafkaRequestParser.parse(request)
        except (RequestParseError, SQLParseError) as e:
            logger.error("Failed to execute request due to parsing error.", exc_info=e)
            raise

        if parsed_request.consume:
            self._subscribe(
                topics=parsed_request.consume.topics,
                stored_offsets=parsed_request.consume.stored_offsets,
                limit=parsed_request.consume.limit,
            )
        elif parsed_request.produce:
            self._reset_consume_state()
            self._produce(parsed_request.produce.topic, payload)
        elif parsed_request.create:
            self._reset_consume_state()
            self._create_topic(
                topic=parsed_request.create.topic,
                num_partitions=parsed_request.create.num_partitions,
                replication_factor=parsed_request.create.replication_factor,
            )
        elif parsed_request.delete:
            self._reset_consume_state()
            self._delete_topics(topics=parsed_request.delete.topics)
        elif parsed_request.clear:
            self._reset_consume_state()
            self._clear_topics(topics=parsed_request.clear.topics)
        else:
            self._reset_consume_state()
            raise NotImplementedError()

    def _create_topic(
        self,
        topic: str,
        num_partitions: t.Optional[int] = 1,
        replication_factor: t.Optional[int] = 1,
        timeout: float = 10.0,
    ):
        resolved_partitions = 1 if num_partitions is None else num_partitions
        resolved_replicas = 1 if replication_factor is None else replication_factor
        new_topic = NewTopic(topic, resolved_partitions, resolved_replicas)
        create_response = self._admin.create_topics(
            [new_topic], operation_timeout=timeout, request_timeout=timeout
        )
        for topic_name, future in create_response.items():
            try:
                future.result(timeout=timeout)  # Block until the operation is complete
                logger.info(f"Topic '{topic_name}' successfully created.")
            except (concurrent.futures.TimeoutError, TimeoutError) as e:
                logger.error(f"Timed out creating topic '{topic_name}' within {timeout}s.")
                raise KafkaException(
                    f"Timed out creating topic '{topic_name}' within {timeout}s."
                ) from e
            except Exception as e:
                logger.error(f"Failed to create topic '{topic_name}'.")
                raise e

    def _subscribe(
        self,
        topics: t.List[str],
        stored_offsets: t.Optional[t.Dict[str, dict]] = None,
        limit: t.Optional[int] = None,
    ):
        self._reset_consume_state()
        default_kafka_config = {
            'bootstrap.servers': self._bootstrap_servers,
            #'group.id': self._group_id, # NOTE: Not using for now
        }
        kafka_config = merge_dicts(default_kafka_config, self._kafka_config)
        consumer_config = self._kafka_options_factory(self._starting_mode, kafka_config, for_sink=False)

        has_wildcards = any(self._has_regex_meta(tn) for tn in topics)
        if not has_wildcards:
            consumer_config["subscribe"] = ",".join(topics)
        else:
            anchored_patterns = []
            group_offset = 0
            for tn in topics:
                anchored = self._anchor_subscribe_pattern(tn)
                shifted, num_groups = self._shift_regex_backreferences(anchored, group_offset)
                anchored_patterns.append(f"(?:{shifted})")
                group_offset += num_groups
            consumer_config["subscribePattern"] = "|".join(anchored_patterns)

        has_stored_offsets = bool(
            stored_offsets and any(parts for parts in stored_offsets.values())
        )
        if has_stored_offsets:
            subscribed_topics = self.filter_topics(topics)
            starting_offsets: t.Dict[str, t.Dict[int, int]] = {}
            for topic_name, topic_metadata in subscribed_topics.items():
                partitions: t.Dict[int, t.Any] = topic_metadata.partitions
                if not partitions:
                    continue
                topic_offsets: t.Dict[int, int] = {}
                for partition_id in partitions:
                    partition_str = str(partition_id)
                    stored_offset = stored_offsets.get(topic_name, {}).get(partition_str)
                    if stored_offset is None:
                        topic_offsets[partition_id] = self.EARLIEST_OFFSET
                    elif stored_offset >= 0:
                        topic_offsets[partition_id] = stored_offset + 1
                    else:
                        topic_offsets[partition_id] = stored_offset
                if topic_offsets:
                    starting_offsets[topic_name] = topic_offsets

            if starting_offsets:
                consumer_config["startingOffsets"] = json.dumps(starting_offsets)

        # Only build the streaming DataFrame eagerly; batch `spark.read` forbids
        # `startingOffsets="latest"` / JSON `-1` and is loaded lazily in `fetchdf()`.
        stream_df = self._spark.readStream.format("kafka").options(**consumer_config).load()
        self._consumer_config = dict(consumer_config)
        self._consume_limit = limit
        self._stream_df = stream_df

    def fetchdf(self) -> t.Optional[DataFrame]:
        if self._last_df is None and self._consumer_config is not None:
            df = self._spark.read.format("kafka").options(**self._consumer_config).load()
            if self._consume_limit is not None:
                df = df.limit(self._consume_limit)
            self._last_df = df
        return self._last_df

    def _fetch(self, size: t.Optional[int] = None) -> t.List[t.Tuple]:
        if size and size < 0:
            raise ProgrammingError("The size argument can't be negative")
        if self._last_df is None and self._consumer_config is not None:
            self.fetchdf()
        return super()._fetch(size=size)

    def fetchstreamdf(self, size: t.Optional[int] = None, **kwargs) -> t.Iterator[t.Optional[DataFrame]]:
        yield self._stream_df

    def _produce(self, topic: str, df: t.Optional[DataFrame] = None):
        if df is None:
            raise ProgrammingError("A valid DataFrame payload is required for PRODUCE operations.")

        default_kafka_config = {
            'bootstrap.servers': self._bootstrap_servers,
        }
        kafka_config = merge_dicts(default_kafka_config, self._kafka_config)
        producer_config = self._kafka_options_factory(kafka_config=kafka_config, for_sink=True)
        producer_config["topic"] = topic

        if df.isStreaming:
            writer = df.writeStream.format("kafka").options(**producer_config)

            checkpoint_location = self._spark.conf.get("spark.sql.streaming.checkpointLocation", None)
            temp_dir_to_clean = None
            if not checkpoint_location:
                try:
                    temp_dir_to_clean = tempfile.mkdtemp(prefix="spark-tmp-ckpt_")
                    checkpoint_location = Path(os.path.abspath(temp_dir_to_clean)).as_uri()
                    logger.info(
                        f"No spark.sql.streaming.checkpointLocation configured. "
                        f"Using temporary checkpoint for this write: {checkpoint_location}"
                    )
                except Exception as e:
                    logger.error("Failed to create temporary checkpoint directory for Kafka sink.", exc_info=True)
                    raise RuntimeError("Could not create a temporary directory for Spark checkpointing.") from e
            query = None
            try:
                writer = writer.option("checkpointLocation", checkpoint_location)
                query = writer.outputMode("append").start()
                logger.info(f"Spark streaming Kafka producer '{query.name}' started. Awaiting termination...")
                query.awaitTermination()
                logger.info(f"Spark streaming Kafka producer '{query.name}' terminated.")
            finally:
                if query is not None and getattr(query, "isActive", False):
                    try:
                        logger.info(f"Stopping active Spark streaming Kafka producer '{query.name}'...")
                        query.stop()
                    except Exception as e:
                        logger.warning(f"Failed to stop Spark streaming Kafka producer cleanly: {e}")
                if temp_dir_to_clean:
                    try:
                        logger.info(f"Cleaning up temporary checkpoint directory: {temp_dir_to_clean}")
                        shutil.rmtree(temp_dir_to_clean)
                        logger.debug("Temporary directory successfully removed.")
                    except Exception as e:
                        logger.warning(
                            f"Failed to clean up temporary Kafka sink checkpoint directory: {temp_dir_to_clean}. "
                            f"Manual cleanup may be required. Error: {e}"
                        )
        else:
            writer = df.write.format("kafka").options(**producer_config)
            writer.mode("append").save()

    def _delete_topics(self, topics: t.List[str], timeout: float = 30.0):
        topics_to_delete = self.filter_topics(topics)
        if len(topics_to_delete) > 0:
            deadline = time.monotonic() + timeout
            delete_response = self._admin.delete_topics(
                list(topics_to_delete), operation_timeout=timeout, request_timeout=timeout
            )
            for topic, future in delete_response.items():
                try:
                    future.result(timeout=max(0.0, deadline - time.monotonic()))  # Block until the operation is complete
                    logger.info(f"Topic '{topic}' successfully deleted.")
                except (concurrent.futures.TimeoutError, TimeoutError) as e:
                    logger.error(f"Timed out deleting topic '{topic}' within {timeout}s.")
                    raise KafkaException(
                        f"Timed out deleting topic '{topic}' within {timeout}s."
                    ) from e
                except Exception as e:
                    logger.error(f"Failed to delete topic '{topic}'.")
                    raise e

    def _clear_topics(self, topics: t.List[str], timeout: float = 30.0):
        topics_to_clear = self.filter_topics(topics)
        if len(topics_to_clear) > 0:
            topic_partitions_to_clear = []
            for topic_name, topic_metadata in topics_to_clear.items():
                topic_partitions_to_clear.extend(
                    TopicPartition(topic=topic_name, partition=partition_id, offset=OFFSET_END)
                    for partition_id in topic_metadata.partitions
                )
            if not topic_partitions_to_clear:
                return
            deadline = time.monotonic() + timeout
            pending = topic_partitions_to_clear
            last_exc: t.Optional[Exception] = None
            while pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if last_exc is not None:
                        raise last_exc
                    raise KafkaException(f"Timed out clearing topics within {timeout}s.")
                response = self._admin.delete_records(
                    pending, operation_timeout=remaining, request_timeout=remaining
                )
                retry_tps: t.List[TopicPartition] = []
                for topic_partition, future in response.items():
                    try:
                        future.result(timeout=max(0.0, deadline - time.monotonic()))  # Block until the operation is complete
                        logger.info(
                            f"Messages of topic '{topic_partition.topic}' partition "
                            f"{topic_partition.partition} successfully cleared."
                        )
                    except (concurrent.futures.TimeoutError, TimeoutError) as e:
                        logger.error(
                            f"Timed out clearing topic '{topic_partition.topic}' "
                            f"partition {topic_partition.partition} within {timeout}s."
                        )
                        raise KafkaException(
                            f"Timed out clearing topic '{topic_partition.topic}' "
                            f"partition {topic_partition.partition} within {timeout}s."
                        ) from e
                    except Exception as e:
                        if KafkaClientCursor._is_retriable_clear_error(e):
                            logger.warning(
                                f"Transient error clearing topic '{topic_partition.topic}' "
                                f"partition {topic_partition.partition}: {e}. Retrying..."
                            )
                            retry_tps.append(topic_partition)
                            last_exc = e
                        else:
                            logger.error(
                                f"Failed to clear messages of topic '{topic_partition.topic}' "
                                f"partition {topic_partition.partition}."
                            )
                            raise e
                if not retry_tps:
                    return
                remaining_after = deadline - time.monotonic()
                if remaining_after <= 0.2:
                    logger.error(
                        f"Timed out retrying clear for {len(retry_tps)} partition(s)."
                    )
                    raise last_exc
                time.sleep(0.2)
                pending = retry_tps

    @property
    def topics(self) -> t.Dict[str, t.Any]:
        cluster_metadata = self._admin.list_topics(timeout=10.0)
        if cluster_metadata is None:
            logger.warning("list_topics returned None, cluster might be unavailable.")
            return {}

        return cluster_metadata.topics

    def filter_topics(self, patterns: t.List[str]) -> t.Dict[str, t.Any]:
        if not patterns:
            return {}
        all_topics = self.topics
        literal_names: t.Set[str] = set()
        compiled_patterns: t.List[re.Pattern] = []
        for pattern in patterns:
            if self._has_regex_meta(pattern):
                compiled_patterns.append(re.compile(pattern))
            else:
                literal_names.add(pattern)

        return {
            topic_name: topic_metadata
            for topic_name, topic_metadata in all_topics.items()
            if topic_name in literal_names or any(p.fullmatch(topic_name) for p in compiled_patterns)
        }


class SparkKafkaConnection(SparkSessionConnection):
    def __init__(
        self,
        spark: SparkSession,
        bootstrap_servers: str,
        group_id: t.Optional[str] = None,
        starting_mode: t.Optional[str] = "earliest",
        kafka_config: t.Optional[t.Dict[str, t.Any]] = None,
        catalog: t.Optional[str] = None,
    ):
        super().__init__(spark, catalog)
        self.bootstrap_servers = bootstrap_servers
        self.group_id = group_id
        self.starting_mode = starting_mode or "earliest"
        self.kafka_config = dict(kafka_config) if kafka_config is not None else {}
        admin_config = merge_dicts(
            {'bootstrap.servers': bootstrap_servers},
            {
                k: v
                for k, v in self.kafka_config.items()
                if (k.startswith(_ADMIN_SAFE_PREFIXES) or k in _ADMIN_SAFE_KEYS)
                and k not in _JAVA_ONLY_ADMIN_CONFIG_KEYS
            },
        )
        self.admin = AdminClient(admin_config)

    def get_admin(self) -> AdminClient:
        return self.admin

    def ping(self, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        try:
            future = self.admin.describe_cluster(request_timeout=timeout)
            try:
                cluster_metadata = future.result(timeout=timeout)
            except (concurrent.futures.TimeoutError, TimeoutError) as e:
                raise KafkaException(f"Kafka ping timed out within {timeout}s.") from e

            if cluster_metadata is None:
                raise KafkaException("Ping failed: Cluster metadata returned None.")
            if not cluster_metadata.nodes:
                raise KafkaException("Ping failed: No brokers found in cluster metadata.")
            if cluster_metadata.controller is None:
                raise KafkaException("Ping failed: Cluster metadata returned no controller broker.")

            seen_endpoints: t.Set[t.Tuple[str, int]] = set()
            host_endpoints: t.List[t.Tuple[str, int]] = []
            for broker in cluster_metadata.nodes:
                endpoint = (broker.host, broker.port)
                if endpoint in seen_endpoints or KafkaClientConnection._is_ip_literal(broker.host):
                    continue
                seen_endpoints.add(endpoint)
                host_endpoints.append(endpoint)

            KafkaClientConnection._resolve_broker_addrs(host_endpoints, deadline, timeout)

            controller = cluster_metadata.controller
            logger.debug(
                f"Kafka ping successful. Controller ID: {controller.id}, Host: {controller.host}:{controller.port}"
            )
        except KafkaException:
            logger.error(f"Kafka ping failed within {timeout}s.", exc_info=True)
            raise
        except Exception:
            logger.error("An unexpected error occurred during Kafka ping.", exc_info=True)
            raise

    def cursor(self) -> SparkKafkaCursor:
        super().cursor()
        return SparkKafkaCursor(
            self.spark,
            self.admin,
            self.bootstrap_servers,
            self.group_id,
            self.starting_mode,
            self.kafka_config,
        )


def connection(
    spark: SparkSession,
    bootstrap_servers: str,
    group_id: t.Optional[str] = None,
    starting_mode: t.Optional[str] = "earliest",
    kafka_config: t.Optional[t.Dict[str, t.Any]] = None,
    catalog: t.Optional[str] = None,
) -> SparkKafkaConnection:
    return SparkKafkaConnection(spark, bootstrap_servers, group_id, starting_mode, kafka_config, catalog)
