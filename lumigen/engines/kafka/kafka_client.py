from __future__ import annotations
import typing as t
import logging
import re
import json
import time
import socket
import ipaddress
import uuid
import concurrent.futures
from datetime import datetime, timezone
from collections import defaultdict, OrderedDict
from threading import Lock, Thread
from sqlglot import exp
from sqlglot.helper import ensure_list
from pandas import DataFrame
from confluent_kafka import (
    Consumer,
    Producer,
    Message,
    KafkaError,
    KafkaException,
    TopicPartition,
    OFFSET_BEGINNING,
    OFFSET_END,
    TIMESTAMP_NOT_AVAILABLE,
)
try:
    from confluent_kafka import IsolationLevel
except ImportError:
    IsolationLevel = None
from confluent_kafka.admin import AdminClient, NewTopic
try:
    from confluent_kafka.admin import OffsetSpec
except ImportError:
    OffsetSpec = None

from utils import merge_dicts
from engines.kafka.request_parser import (
    KafkaRequestParser,
    RequestParseError,
    SQLParseError,
    _REGEX_META_CHARS,
)

logger = logging.getLogger(__name__)


MESSAGE_SCHEMA: t.Dict[str, exp.DataType] = OrderedDict([
    ('key', exp.DataType.build("binary")),
    ('value', exp.DataType.build("binary")),
    ('topic', exp.DataType.build("text")),
    ('partition', exp.DataType.build("int")),
    ('offset', exp.DataType.build("bigint")),
    ('timestamp', exp.DataType.build("timestamp")),
    ('timestampType', exp.DataType.build("int")),
    ('headers', exp.DataType.build("array")),
])

_SENSITIVE_CONFIG_KEYWORDS = (
    "password",
    "secret",
    "token",
    "credential",
    "key.pem",
    "keystore.key",
    "private.key",
    "sasl.jaas.config",
    "basic.auth.user.info",
    "sasl.oauthbearer.config",
)
_ADMIN_SAFE_PREFIXES = (
    "ssl.",
    "security.",
    "sasl.",
    "socket.",
    "broker.address.",
    "metadata.",
    "reconnect.backoff.",
    "retry.backoff.",
    "api.version.",
)
_ADMIN_SAFE_KEYS = frozenset((
    "client.id",
    "client.dns.lookup",
    "connections.max.idle.ms",
    "request.timeout.ms",
    "enable.ssl.certificate.verification",
    "debug",
    "error_cb",
    "stats_cb",
    "throttle_cb",
    "logger",
    "oauth_cb",
))
_CONSUMER_ONLY_CONFIG_KEYS = frozenset((
    "partition.assignment.strategy",
    "auto.offset.reset",
    "group.id",
    "group.instance.id",
    "group.protocol",
    "group.protocol.type",
    "group.remote.assignor",
    "enable.auto.commit",
    "enable.auto.offset.store",
    "auto.commit.interval.ms",
    "session.timeout.ms",
    "heartbeat.interval.ms",
    "max.poll.interval.ms",
    "coordinator.query.interval.ms",
    "isolation.level",
    "enable.partition.eof",
    "check.crcs",
    "allow.auto.create.topics",
    "max.partition.fetch.bytes",
    "max.poll.records",
    "exclude.internal.topics",
    "default.api.timeout.ms",
    "consume.callback.max.messages",
    "rebalance_cb",
    "offset_commit_cb",
    "on_commit",
    "consume_cb",
))
_CONSUMER_ONLY_CONFIG_PREFIXES = (
    "fetch.",
    "queued.",
)
_PRODUCER_ONLY_CONFIG_KEYS = frozenset((
    "acks",
    "request.required.acks",
    "compression.type",
    "compression.codec",
    "compression.level",
    "linger.ms",
    "batch.size",
    "batch.num.messages",
    "enable.idempotence",
    "transactional.id",
    "transaction.timeout.ms",
    "delivery.timeout.ms",
    "message.timeout.ms",
    "message.send.max.retries",
    "retries",
    "metadata.max.idle.ms",
    "buffer.memory",
    "max.block.ms",
    "max.request.size",
    "partitioner.class",
    "sticky.partitioning.linger.ms",
    "partitioner",
    "delivery.report.only.error",
    "on_delivery",
    "dr_cb",
    "dr_msg_cb",
))
_PRODUCER_ONLY_CONFIG_PREFIXES = (
    "queue.buffering.",
)


def _format_config_for_log(config: t.Dict[str, t.Any]) -> str:
    sanitized = {
        k: (
            "***REDACTED***"
            if any(marker in k.lower() for marker in _SENSITIVE_CONFIG_KEYWORDS)
            else v
        )
        for k, v in config.items()
    }
    return json.dumps(sanitized, indent=2, default=str)


def _generate_unique_id(prefix: str = "lumigen") -> str:
    return f"{prefix}-{uuid.uuid4()}"


class KafkaClientCursor:
    LATEST_OFFSET = -1
    EARLIEST_OFFSET = -2
    DEFAULT_FETCHONE_TIMEOUT = 300.0
    DEFAULT_ASSIGNMENT_TIMEOUT = 30.0
    _BATCH_POLL_TIMEOUT = 0.2
    _WAIT_POLL_TIMEOUT = 1.0
    _CONSUME_CHUNK_SIZE = 10_000
    _PRODUCE_BUFFER_RETRIES = 50
    _PRODUCE_BUFFER_POLL_TIMEOUT = 0.1
    _PRODUCE_POLL_INTERVAL = 1000

    def __init__(
        self,
        admin: AdminClient,
        bootstrap_servers: str,
        group_id: str,
        transactional_id: str,
        starting_mode: str,
        shared_config: t.Optional[t.Dict[str, t.Any]],
    ):
        self._admin = admin
        self._bootstrap_servers = bootstrap_servers
        self._group_id = group_id
        self._transactional_id = transactional_id
        self._starting_mode = starting_mode or "earliest"
        self._shared_config = dict(shared_config) if shared_config is not None else {}

        # Lazy initialization attributes and their corresponding thread locks
        self._consumer: t.Optional[Consumer] = None
        self._consumer_lock = Lock()

        self._producer: t.Optional[Producer] = None
        self._producer_lock = Lock()
        self._producer_is_transactional = False
        self._delivery_error: t.Optional[t.Any] = None
        self._delivery_lock = Lock()
        self._produced_since_poll = 0

        self._rebalance_lock = Lock()

        self._is_in_transaction = False
        self._producer_transaction_started = False
        self._transaction_poisoned = False
        self._is_rolling_back = False

        # Cursor state
        self._topic_patterns: t.List[str] = []
        self._subscribed_regex_patterns: t.Set[str] = set()
        self._all_patterns_regex = False
        self._assignments: t.Dict[str, t.List[int]] = defaultdict(list)
        self._last_consumed_offsets: t.Dict[str, t.Dict[int, int]] = defaultdict(dict)
        self._has_stored_offsets = False
        self._has_received_assignment = False
        self._received_first_msg = False
        self._sought_to_end: t.Set[t.Tuple[str, int]] = set()
        self._limit: t.Optional[int] = None
        self._fetched_count: int = 0
        self._last_msg_ts = time.time()
        self._no_msg_cnt = 0
        self._no_msg_log_interval = 3600

    def __enter__(self) -> KafkaClientCursor:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    @property
    def consumer(self) -> Consumer:
        if self._consumer is None:
            with self._consumer_lock:
                if self._consumer is None:
                    consumer_config = {
                        'bootstrap.servers': self._bootstrap_servers,
                        'group.id': self._group_id,
                        'auto.offset.reset': self._starting_mode,
                        'enable.auto.commit': False,
                        'isolation.level': 'read_committed',
                        'socket.keepalive.enable': True, # Enable TCP keepalives to prevent intermediate firewalls dropping idle sockets
                    }
                    filtered_shared = {
                        k: v
                        for k, v in self._shared_config.items()
                        if k not in _PRODUCER_ONLY_CONFIG_KEYS
                        and not k.startswith(_PRODUCER_ONLY_CONFIG_PREFIXES)
                    }
                    consumer_config = merge_dicts(consumer_config, filtered_shared)
                    logger.info("Consumer configuration: \n" + _format_config_for_log(consumer_config))
                    self._consumer = Consumer(consumer_config)
        return self._consumer

    def _build_producer(self, transactional: bool) -> Producer:
        base_config: t.Dict[str, t.Any] = {
            'bootstrap.servers': self._bootstrap_servers,
            'enable.idempotence': True,
        }
        if transactional:
            base_config['transactional.id'] = self._transactional_id

        filtered_shared = {
            k: v
            for k, v in self._shared_config.items()
            if k not in _CONSUMER_ONLY_CONFIG_KEYS
            and not k.startswith(_CONSUMER_ONLY_CONFIG_PREFIXES)
        }
        producer_config = merge_dicts(base_config, filtered_shared)
        if not transactional:
            producer_config.pop('transactional.id', None)

        logger.info("Producer configuration: \n" + _format_config_for_log(producer_config))
        producer = Producer(producer_config)

        if transactional:
            logger.info("Initializing producer transactions...")
            producer.init_transactions(30.0)
        return producer

    @property
    def producer(self) -> Producer:
        need_transactional = self._is_in_transaction
        if self._producer is None or (self._producer_is_transactional != need_transactional):
            with self._producer_lock:
                if self._producer is None:
                    self._producer = self._build_producer(transactional=need_transactional)
                    self._producer_is_transactional = need_transactional
                elif self._producer_is_transactional != need_transactional:
                    remaining = self._producer.flush(30.0)
                    self._produced_since_poll = 0
                    self._clear_delivery_error()
                    if remaining > 0:
                        raise KafkaException(
                            f"Producer flush timed out during mode switch with {remaining} undelivered message(s)."
                        )
                    self._producer = self._build_producer(transactional=need_transactional)
                    self._producer_is_transactional = need_transactional
        return self._producer

    @staticmethod
    def _is_fatal_kafka_error(err_obj: t.Any) -> bool:
        return err_obj is not None and hasattr(err_obj, "fatal") and bool(err_obj.fatal())

    @staticmethod
    def _is_purge_kafka_error(err_obj: t.Any) -> bool:
        if err_obj is None or not hasattr(err_obj, "code"):
            return False
        purge_codes = (
            getattr(KafkaError, "_PURGE_QUEUE", -152),
            getattr(KafkaError, "_PURGE_INFLIGHT", -151),
        )
        return err_obj.code() in purge_codes

    def _discard_producer(self) -> None:
        with self._producer_lock:
            self._producer = None
            self._producer_is_transactional = False
            self._produced_since_poll = 0
        self._producer_transaction_started = False
        if self._is_in_transaction:
            self._transaction_poisoned = True

    def _on_delivery(self, err: t.Any, msg: t.Any) -> None:
        if err is not None:
            if self._is_purge_kafka_error(err):
                if self._is_rolling_back:
                    logger.debug(f"Queued message purged during transaction rollback: {err}.")
                    return
                logger.warning(f"Message purged from producer queue: {err}.")
            elif self._is_fatal_kafka_error(err):
                logger.error(f"FATAL: Message delivery failed: {err}.")
            else:
                logger.error(f"Message delivery failed: {err}.")
            with self._delivery_lock:
                if self._delivery_error is None or (
                    self._is_fatal_kafka_error(err)
                    and not self._is_fatal_kafka_error(self._delivery_error)
                ):
                    self._delivery_error = err

    def _pop_delivery_error(self) -> t.Optional[t.Any]:
        with self._delivery_lock:
            err = self._delivery_error
            self._delivery_error = None
            return err

    def _clear_delivery_error(self) -> None:
        with self._delivery_lock:
            self._delivery_error = None

    def begin(self) -> None:
        if self._is_in_transaction:
            logger.debug("begin() called on an already active transaction. Ignoring.")
            return

        # Lazy Kafka Producer initialization
        self._is_in_transaction = True
        self._producer_transaction_started = False
        self._transaction_poisoned = False
        self._clear_delivery_error()
        logger.debug("Logical transaction started. Kafka producer transaction will start on first write.")

    def commit(self, timeout: float = 30.0) -> None:
        if not self._is_in_transaction:
            logger.warning("commit() called without an active transaction. Ignoring.")
            return

        if self._transaction_poisoned:
            self._is_in_transaction = False
            self._producer_transaction_started = False
            self._transaction_poisoned = False
            self._clear_delivery_error()
            raise KafkaException(
                "Cannot commit transaction: producer encountered a fatal error during this transaction."
            )

        if self._producer is not None and self._producer_transaction_started:
            err = self._pop_delivery_error()
            if err is not None:
                if self._is_fatal_kafka_error(err):
                    self._is_in_transaction = False
                    self._producer_transaction_started = False
                    self._transaction_poisoned = False
                    self._clear_delivery_error()
                    self._discard_producer()
                    raise KafkaException(err)
                try:
                    self.rollback(timeout)
                except Exception as rb_err:
                    logger.error("Failed to roll back after delivery error.", exc_info=rb_err)
                raise KafkaException(err)

            try:
                self.producer.commit_transaction(timeout)
                logger.debug("Kafka transaction committed successfully.")
            except KafkaException as e:
                err_obj = e.args[0] if e.args else None
                if err_obj is not None and hasattr(err_obj, "retriable") and err_obj.retriable():
                    logger.warning(f"Retriable error during commit within {timeout}s; transaction left active for retry.", exc_info=e)
                    raise
                logger.error(f"Failed to commit Kafka transaction within {timeout}s.", exc_info=e)
                if self._is_fatal_kafka_error(err_obj):
                    self._is_in_transaction = False
                    self._producer_transaction_started = False
                    self._transaction_poisoned = False
                    self._clear_delivery_error()
                    self._discard_producer()
                    raise
                try:
                    self.rollback(timeout)
                except Exception as rb_err:
                    logger.error("Failed to roll back after commit error.", exc_info=rb_err)
                raise

            self._is_in_transaction = False
            self._producer_transaction_started = False
            self._transaction_poisoned = False
            self._clear_delivery_error()
        else:
            logger.debug("No producer activity in this transaction. Nothing to commit.")
            self._is_in_transaction = False
            self._producer_transaction_started = False
            self._transaction_poisoned = False
            self._clear_delivery_error()

    def rollback(self, timeout: float = 10.0) -> None:
        if not self._is_in_transaction:
            logger.warning("rollback() called without an active transaction. Ignoring.")
            return

        self._is_rolling_back = True
        try:
            if self._producer is not None and self._producer_transaction_started:
                self.producer.abort_transaction(timeout)
                logger.warning("Kafka transaction rolled back.")
            else:
                logger.debug("No producer activity in this transaction. Nothing to roll back.")
        except Exception as e:
            self._discard_producer()
            logger.error("Exception during transaction abort; discarded producer.", exc_info=e)
            raise
        finally:
            self._is_rolling_back = False
            self._is_in_transaction = False
            self._producer_transaction_started = False
            self._transaction_poisoned = False
            self._clear_delivery_error()

    def _reset_subscription_state(self) -> None:
        with self._rebalance_lock:
            self._topic_patterns = []
            self._subscribed_regex_patterns = set()
            self._all_patterns_regex = False
            self._assignments = defaultdict(list)
            self._last_consumed_offsets = defaultdict(dict)
            self._has_stored_offsets = False
            self._has_received_assignment = False
            self._sought_to_end.clear()
            self._limit = None
            self._fetched_count = 0
        self._received_first_msg = False

    def close(self) -> None:
        first_exc: t.Optional[BaseException] = None
        producer_before_rollback = self._producer

        if self._is_in_transaction:
            logger.warning("Cursor closed with an active transaction. Attempting to roll back.")
            try:
                self.rollback()
            except Exception as e:
                first_exc = first_exc or e

        with self._consumer_lock:
            consumer = self._consumer
            self._consumer = None
        if consumer is not None:
            try:
                consumer.close()
                logger.info("Consumer terminated.")
            except Exception as e:
                first_exc = first_exc or e

        with self._producer_lock:
            producer = self._producer or producer_before_rollback
            self._producer = None
            self._producer_is_transactional = False
            self._produced_since_poll = 0
        self._reset_subscription_state()
        if producer is not None:
            try:
                remaining_messages = producer.flush(30.0)
                if remaining_messages > 0:
                    logger.warning(f"Producer flush timed out. {remaining_messages} messages may be lost.")
            except Exception as e:
                first_exc = first_exc or e

        if first_exc is not None:
            raise first_exc

    def execute(self, request: str, payload: t.Optional[t.Any] = None, **kwargs) -> None:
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
            message_payload = payload if payload is not None else (parsed_request.produce.messages or [])
            messages = ensure_list(message_payload)
            if not self._is_in_transaction:
                self._clear_delivery_error()
            try:
                msg: dict
                for msg in messages:
                    self._produce(
                        topic=parsed_request.produce.topic,
                        key=msg.get("key"),
                        value=msg.get("value")
                    )
            except Exception:
                if not self._is_in_transaction:
                    err = self._pop_delivery_error()
                    if self._is_fatal_kafka_error(err):
                        self._discard_producer()
                raise
            if not self._is_in_transaction and messages:
                remaining = self.producer.flush(30.0)
                self._produced_since_poll = 0
                err = self._pop_delivery_error()
                if err is not None:
                    if self._is_fatal_kafka_error(err):
                        self._discard_producer()
                    raise KafkaException(err)
                if remaining > 0:
                    raise KafkaException(
                        f"Producer flush timed out with {remaining} undelivered message(s)."
                    )
        elif parsed_request.create:
            self._create_topic(
                topic=parsed_request.create.topic,
                num_partitions=parsed_request.create.num_partitions,
                replication_factor=parsed_request.create.replication_factor,
            )
        elif parsed_request.delete:
            self._delete_topics(topics=parsed_request.delete.topics)
        elif parsed_request.clear:
            self._clear_topics(topics=parsed_request.clear.topics)
        else:
            raise NotImplementedError()

    @staticmethod
    def _normalize_subscribe_pattern(pattern: str) -> str:
        if not any(ch in _REGEX_META_CHARS for ch in pattern):
            return pattern
        inner = pattern[1:] if pattern.startswith("^") else pattern
        if inner.endswith("$"):
            backslashes = len(inner) - 1 - len(inner[:-1].rstrip("\\"))
            if backslashes % 2 == 0:
                inner = inner[:-1]
        if "|" in inner:
            return f"^({inner})$"
        return f"^{inner}$"

    def _effective_starting_mode(self) -> str:
        mode = str(self._shared_config.get("auto.offset.reset", self._starting_mode)).strip().lower()
        if mode in ("latest", "largest", "end"):
            return "latest"
        if mode in ("earliest", "smallest", "beginning"):
            return "earliest"
        return mode

    def _subscribe(
        self,
        topics: t.List[str],
        stored_offsets: t.Optional[t.Dict[str, dict]] = None,
        limit: t.Optional[int] = None,
    ):
        with self._rebalance_lock:
            had_subscription = bool(self._topic_patterns) or bool(self._assignments)
        if had_subscription and self._consumer is not None:
            self._consumer.unsubscribe()
            self._reset_subscription_state()

        new_offsets: t.Dict[str, t.Dict[int, int]] = defaultdict(dict)
        if stored_offsets:
            for topic_name, partitions in stored_offsets.items():
                if not partitions:
                    continue
                for partition_str, offset in partitions.items():
                    new_offsets[topic_name][int(partition_str)] = offset
        has_stored = bool(new_offsets)

        topic_patterns = list(topics)
        subscribe_topics = [self._normalize_subscribe_pattern(pattern) for pattern in topic_patterns]

        with self._rebalance_lock:
            self._topic_patterns = topic_patterns
            self._assignments = defaultdict(list)
            self._has_received_assignment = False
            self._sought_to_end.clear()
            self._last_consumed_offsets = new_offsets
            self._has_stored_offsets = has_stored
            self._subscribed_regex_patterns = {t_name for t_name in subscribe_topics if t_name.startswith("^")}
            self._all_patterns_regex = bool(subscribe_topics) and all(
                t_name.startswith("^") for t_name in subscribe_topics
            )
            self._limit = limit
            self._fetched_count = 0

        self._received_first_msg = False
        try:
            self.consumer.subscribe(
                subscribe_topics,
                on_assign=self._on_assign,
                on_revoke=self._on_revoke,
                on_lost=self._on_revoke,
            )
        except Exception:
            self._reset_subscription_state()
            raise
        logger.info("Subscribed to topic pattern(s): " + ", ".join(self._topic_patterns))

    def _resolve_start_offset(self, topic: str, partition: int) -> t.Tuple[int, bool]:
        """Determines the initial offset for a newly assigned partition without mutating state.
        Caller must hold _rebalance_lock.
        """
        last_consumed_offset = self._last_consumed_offsets.get(topic, {}).get(partition)
        if last_consumed_offset is None:
            if self._has_stored_offsets:
                # Newly added partition during an incremental run: read from beginning
                return OFFSET_BEGINNING, False
            if self._effective_starting_mode() == "latest":
                return OFFSET_END, True
            return OFFSET_BEGINNING, False
        if last_consumed_offset == self.EARLIEST_OFFSET:
            return OFFSET_BEGINNING, False
        if last_consumed_offset == self.LATEST_OFFSET:
            return OFFSET_END, True
        if last_consumed_offset >= 0:
            return last_consumed_offset + 1, False
        return last_consumed_offset, False

    def _assign_partitions(self, consumer: Consumer, partitions: t.List[TopicPartition]) -> None:
        prefer_incremental = "cooperative" in str(
            self._shared_config.get("partition.assignment.strategy", "")
        ).lower()
        primary = consumer.incremental_assign if prefer_incremental else consumer.assign
        fallback = consumer.assign if prefer_incremental else consumer.incremental_assign
        try:
            primary(partitions)
        except KafkaException as e:
            err = e.args[0] if e.args else None
            if err is not None and hasattr(err, "code") and err.code() == KafkaError._STATE:
                fallback(partitions)
            else:
                raise

    def _on_assign(self, consumer: Consumer, partitions: t.List[TopicPartition]):
        with self._rebalance_lock:
            logger.info(f"Rebalance: Partitions assigned: {[f'{p.topic}:{p.partition}' for p in partitions]}")
            assigned_tps: t.List[TopicPartition] = []
            newly_sought_to_end: t.Set[t.Tuple[str, int]] = set()
            for p in partitions:
                start_offset, sought_end = self._resolve_start_offset(p.topic, p.partition)
                logger.debug(f"Assigning partition {p.topic}:{p.partition} at offset {start_offset}")
                assigned_tps.append(TopicPartition(p.topic, p.partition, start_offset))
                if sought_end:
                    newly_sought_to_end.add((p.topic, p.partition))

        if assigned_tps:
            try:
                self._assign_partitions(consumer, assigned_tps)
            except KafkaException as e:
                logger.error("CRITICAL: assign() failed during rebalance callback.", exc_info=e)
                raise

        with self._rebalance_lock:
            for p in partitions:
                if p.partition not in self._assignments[p.topic]:
                    self._assignments[p.topic].append(p.partition)
            self._sought_to_end.update(newly_sought_to_end)
            self._has_received_assignment = True

    def _on_revoke(self, consumer: Consumer, partitions: t.List[TopicPartition]):
        with self._rebalance_lock:
            logger.info(f"Rebalance: Partitions revoked: {[f'{p.topic}:{p.partition}' for p in partitions]}")
            for p in partitions:
                self._sought_to_end.discard((p.topic, p.partition))
                assigned_parts = self._assignments.get(p.topic)
                if assigned_parts and p.partition in assigned_parts:
                    assigned_parts.remove(p.partition)
                    if not assigned_parts:
                        del self._assignments[p.topic]
            if not self._assignments and self._topic_patterns:
                self._has_received_assignment = False

    def _produce(
        self,
        topic: str,
        key: t.Optional[t.Union[str, bytes]] = None,
        value: t.Optional[t.Union[str, bytes]] = None,
    ):
        if self._is_in_transaction and self._transaction_poisoned:
            raise KafkaException(
                "Current transaction is poisoned after a fatal producer error; roll back before producing again."
            )

        if self._is_in_transaction and not self._producer_transaction_started:
            logger.debug("First write detected. Starting physical Kafka transaction.")
            try:
                self.producer.begin_transaction()
            except KafkaException as e:
                if self._is_fatal_kafka_error(e.args[0] if e.args else None):
                    self._discard_producer()
                raise
            self._producer_transaction_started = True

        for _ in range(self._PRODUCE_BUFFER_RETRIES):
            try:
                self.producer.produce(topic, value=value, key=key, callback=self._on_delivery)
                self._produced_since_poll += 1
                if self._produced_since_poll >= self._PRODUCE_POLL_INTERVAL:
                    self.producer.poll(0)
                    self._produced_since_poll = 0
                return
            except BufferError:
                self.producer.poll(self._PRODUCE_BUFFER_POLL_TIMEOUT)
                self._produced_since_poll = 0
            except KafkaException as e:
                if self._is_fatal_kafka_error(e.args[0] if e.args else None):
                    self._discard_producer()
                raise

        # Final attempt propagates BufferError if the local queue remains full
        try:
            self.producer.produce(topic, value=value, key=key, callback=self._on_delivery)
        except KafkaException as e:
            if self._is_fatal_kafka_error(e.args[0] if e.args else None):
                self._discard_producer()
            raise
        self._produced_since_poll += 1
        if self._produced_since_poll >= self._PRODUCE_POLL_INTERVAL:
            self.producer.poll(0)
            self._produced_since_poll = 0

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

    @staticmethod
    def _is_retriable_clear_error(exc: Exception) -> bool:
        if not isinstance(exc, KafkaException):
            return False
        err = exc.args[0] if exc.args else None
        if err is None:
            return False
        if hasattr(err, "code") and err.code() in (
            KafkaError.NOT_LEADER_FOR_PARTITION,
            KafkaError.LEADER_NOT_AVAILABLE,
        ):
            return True
        if hasattr(err, "retriable") and err.retriable():
            return True
        return False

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
                        if self._is_retriable_clear_error(e):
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
            if any(ch in _REGEX_META_CHARS for ch in pattern):
                compiled_patterns.append(re.compile(pattern))
            else:
                literal_names.add(pattern)

        return {
            topic_name: topic_metadata
            for topic_name, topic_metadata in all_topics.items()
            if topic_name in literal_names or any(p.fullmatch(topic_name) for p in compiled_patterns)
        }

    @property
    def subscriptions(self) -> t.List[str]:
        return list(topic for topic in self.filter_topics(self._topic_patterns))

    def _get_partitions(self, topic: str) -> t.Dict[int, t.Any]:
        return self.topics[topic].partitions

    def _get_watermark_offsets(self, topic: str, partition: int) -> t.Tuple[int, int]:
        topic_partition = TopicPartition(topic=topic, partition=partition)
        result = self.consumer.get_watermark_offsets(topic_partition, timeout=30.0)
        if result is None:
            raise KafkaException(f"Timed out fetching watermark offsets for {topic}:{partition}.")
        return result

    def _get_last_offset(self, topic: str, partition: int) -> int:
        low, high = self._get_watermark_offsets(topic, partition)
        return high - 1

    def _get_last_offsets(self, topic: str) -> t.Dict[int, int]:
        partitions = list(self._get_partitions(topic))
        if not partitions:
            return {}
        watermarks = self._get_watermark_offsets_batch([(topic, partition) for partition in partitions])
        return {partition: watermarks[(topic, partition)][1] - 1 for partition in partitions}

    def _match_unmatched_regex_pattern(self, msg: Message, err: t.Any) -> t.Optional[str]:
        if not self._subscribed_regex_patterns:
            return None
        if not (hasattr(err, "code") and err.code() == KafkaError.UNKNOWN_TOPIC_OR_PART):
            return None
        msg_topic = msg.topic()
        if msg_topic:
            return msg_topic if msg_topic in self._subscribed_regex_patterns else None
        err_str = str(err)
        for pat in sorted(self._subscribed_regex_patterns, key=len, reverse=True):
            if pat in err_str:
                return pat
        return None

    def _is_unmatched_regex_error(self, msg: Message, err: t.Any) -> bool:
        return self._match_unmatched_regex_pattern(msg, err) is not None

    @staticmethod
    def _extract_message_data(msg: Message) -> t.Tuple[t.Tuple, t.Tuple[str, int, int]]:
        topic = msg.topic()
        partition = msg.partition()
        offset = msg.offset()

        ts_type, ts_ms = msg.timestamp()
        dt_object = None
        if ts_type != TIMESTAMP_NOT_AVAILABLE and ts_ms is not None and ts_ms >= 0:
            dt_object = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
        data = (msg.key(), msg.value(), topic, partition, offset, dt_object, ts_type, msg.headers())
        return data, (topic, partition, offset)

    def _parse_message(
        self,
        msg: Message,
        unmatched_regex_patterns: t.Optional[t.Set[str]] = None,
    ) -> t.Tuple[t.Optional[t.Tuple], t.Optional[t.Tuple[str, int, int]]]:
        err = msg.error()
        if err:
            if hasattr(err, "code") and err.code() == KafkaError._PARTITION_EOF:
                logger.debug(f"Reached end of partition {msg.topic()}:{msg.partition()} at offset {msg.offset()}.")
                return None, None
            matched_pattern = self._match_unmatched_regex_pattern(msg, err)
            if matched_pattern is not None:
                if unmatched_regex_patterns is not None:
                    unmatched_regex_patterns.add(matched_pattern)
                logger.debug(f"Subscribed regex pattern matched no available topics: {err}")
                return None, None
            logger.error(f"Consumer error: {err}")
            raise KafkaException(err)

        return self._extract_message_data(msg)

    def _load_message(self, msg: t.Optional[Message]) -> t.Optional[t.Tuple]:
        if msg is None:
            self._no_msg_cnt += 1
            if self._no_msg_cnt == 1:
                self._last_msg_ts = time.time()
            elif self._no_msg_cnt % self._no_msg_log_interval == 0:
                logger.info(f"No message consumed during last {(time.time() - self._last_msg_ts):.6f} seconds")
            return None

        self._no_msg_cnt = 0
        data, offset_info = self._parse_message(msg)
        if offset_info is None:
            return None

        topic, partition, offset = offset_info
        if not self._received_first_msg:
            logger.debug("First Kafka message received successfully")
            self._received_first_msg = True
        with self._rebalance_lock:
            self._last_consumed_offsets[topic][partition] = offset
            self._sought_to_end.discard((topic, partition))
        return data

    @staticmethod
    def _is_timeout_kafka_error(exc: Exception) -> bool:
        if not isinstance(exc, KafkaException):
            return False
        err = exc.args[0] if exc.args else None
        if err is None or not hasattr(err, "code"):
            return False
        timeout_codes = (
            getattr(KafkaError, "_TIMED_OUT", -185),
            getattr(KafkaError, "REQUEST_TIMED_OUT", 7),
        )
        return err.code() in timeout_codes

    def _get_watermark_offsets_batch(
        self, assigned_pairs: t.List[t.Tuple[str, int]]
    ) -> t.Dict[t.Tuple[str, int], t.Tuple[int, int]]:
        if assigned_pairs and OffsetSpec is not None and isinstance(self._admin, AdminClient):
            batch_timeout = 30.0
            deadline = time.monotonic() + batch_timeout
            try:
                tps = [TopicPartition(t_name, p_id) for t_name, p_id in assigned_pairs]
                list_kwargs: t.Dict[str, t.Any] = {"request_timeout": batch_timeout}
                if IsolationLevel is not None:
                    configured_level = str(
                        self._shared_config.get("isolation.level", "read_committed")
                    ).strip().lower()
                    list_kwargs["isolation_level"] = (
                        IsolationLevel.READ_UNCOMMITTED
                        if configured_level == "read_uncommitted"
                        else IsolationLevel.READ_COMMITTED
                    )
                earliest_futs = self._admin.list_offsets(
                    {tp: OffsetSpec.earliest() for tp in tps}, **list_kwargs
                )
                latest_futs = self._admin.list_offsets(
                    {tp: OffsetSpec.latest() for tp in tps}, **list_kwargs
                )
                low_map = {
                    (tp.topic, tp.partition): fut.result(timeout=max(0.0, deadline - time.monotonic())).offset
                    for tp, fut in earliest_futs.items()
                }
                high_map = {
                    (tp.topic, tp.partition): fut.result(timeout=max(0.0, deadline - time.monotonic())).offset
                    for tp, fut in latest_futs.items()
                }
                if all(pair in low_map and pair in high_map for pair in assigned_pairs):
                    return {pair: (low_map[pair], high_map[pair]) for pair in assigned_pairs}
            except (concurrent.futures.TimeoutError, TimeoutError) as e:
                raise KafkaException(
                    f"Timed out fetching batched watermark offsets within {batch_timeout}s."
                ) from e
            except Exception as e:
                if self._is_timeout_kafka_error(e):
                    raise
                logger.debug(f"Batched list_offsets failed, falling back to get_watermark_offsets: {e}")

        return {
            (topic, partition): self._get_watermark_offsets(topic, partition)
            for topic, partition in assigned_pairs
        }

    def _consumed_all(self) -> bool:
        with self._rebalance_lock:
            assigned_pairs = [
                (topic, partition)
                for topic, partitions in self._assignments.items()
                for partition in partitions
            ]
            waiting_for_assignment = bool(self._topic_patterns) and not self._has_received_assignment
            sought_to_end = set(self._sought_to_end)
            last_consumed_snapshot = {
                t_name: dict(parts) for t_name, parts in self._last_consumed_offsets.items()
            }

        if not assigned_pairs:
            return not waiting_for_assignment

        positions: t.Dict[t.Tuple[str, int], int] = {}
        try:
            pos_list = self.consumer.position([TopicPartition(t_name, p_id) for t_name, p_id in assigned_pairs])
            if isinstance(pos_list, list):
                for tp in pos_list:
                    if tp.offset is not None and tp.offset >= 0:
                        positions[(tp.topic, tp.partition)] = tp.offset
        except Exception:
            pass

        watermarks = self._get_watermark_offsets_batch(assigned_pairs)
        effective_mode = self._effective_starting_mode()
        for topic, partition in assigned_pairs:
            low_offset, high_offset = watermarks[(topic, partition)]
            if low_offset >= high_offset:
                continue

            consumed_offset = last_consumed_snapshot.get(topic, {}).get(partition)
            pos = positions.get((topic, partition))

            if consumed_offset == self.LATEST_OFFSET or (topic, partition) in sought_to_end:
                if pos is None or pos >= high_offset:
                    continue
                return False

            if (
                consumed_offset is not None
                and consumed_offset >= 0
                and consumed_offset < low_offset - 1
                and effective_mode == "latest"
            ):
                if pos is None or pos >= high_offset:
                    continue
                return False

            if pos is not None and pos >= high_offset:
                continue

            if consumed_offset is None or (
                consumed_offset >= high_offset and effective_mode != "latest"
            ):
                effective_consumed = low_offset - 1
            else:
                effective_consumed = consumed_offset
            if effective_consumed < high_offset - 1:
                return False

        return True

    def fetchmany(
        self,
        size: t.Optional[int] = 1,
        at_least_one: bool = False,
        timeout: t.Optional[float] = None,
    ) -> t.List[t.Tuple]:
        is_unbounded = size is None or size == float('inf')
        if not is_unbounded and size <= 0:
            return []

        if self._limit is not None:
            remaining_limit = self._limit - self._fetched_count
            if remaining_limit <= 0:
                return []
            if is_unbounded or size > remaining_limit:
                size = remaining_limit
                is_unbounded = False

        batch: t.List[t.Tuple] = []
        current_msgs: t.Sequence[Message] = ()
        unmatched_regex_patterns: t.Set[str] = set()
        first_consumed_offsets: t.Dict[t.Tuple[str, int], int] = {}
        touched_prior_offsets: t.Dict[t.Tuple[str, int], t.Optional[int]] = {}
        touched_prior_sought: t.Dict[t.Tuple[str, int], bool] = {}
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        unassigned_deadline: t.Optional[float] = None
        base_poll_timeout = self._WAIT_POLL_TIMEOUT if at_least_one else self._BATCH_POLL_TIMEOUT

        def _should_stop_waiting_for_assignment(now: float) -> bool:
            nonlocal unassigned_deadline
            with self._rebalance_lock:
                has_received_assignment = self._has_received_assignment
                has_patterns = bool(self._topic_patterns)
            if not has_patterns or has_received_assignment:
                unassigned_deadline = None
                return False
            if unassigned_deadline is None:
                wait_window = (
                    max(0.0, deadline - now)
                    if deadline is not None
                    else self.DEFAULT_ASSIGNMENT_TIMEOUT
                )
                unassigned_deadline = now + wait_window
            return now >= unassigned_deadline

        try:
            while is_unbounded or len(batch) < size:
                poll_timeout = base_poll_timeout
                if deadline is not None:
                    remaining_time = deadline - time.monotonic()
                    if remaining_time <= 0:
                        break
                    poll_timeout = min(poll_timeout, remaining_time)

                chunk_size = (
                    self._CONSUME_CHUNK_SIZE
                    if is_unbounded
                    else min(int(size - len(batch)), self._CONSUME_CHUNK_SIZE)
                )
                msgs = self.consumer.consume(num_messages=chunk_size, timeout=poll_timeout)

                if not msgs:
                    self._load_message(None)
                    now = time.monotonic()
                    if deadline is not None and now >= deadline:
                        break
                    if at_least_one and len(batch) == 0:
                        continue
                    if _should_stop_waiting_for_assignment(now):
                        break
                    if self._consumed_all():
                        break
                    continue

                current_msgs = msgs
                chunk_rows: t.List[t.Tuple] = []
                chunk_offsets: t.List[t.Tuple[str, int, int]] = []
                for msg in msgs:
                    data, offset_info = self._parse_message(
                        msg, unmatched_regex_patterns=unmatched_regex_patterns
                    )
                    if offset_info is None:
                        continue
                    topic, partition, offset = offset_info
                    key = (topic, partition)
                    if key not in first_consumed_offsets and isinstance(offset, int) and offset >= 0:
                        first_consumed_offsets[key] = offset
                    chunk_rows.append(data)
                    chunk_offsets.append(offset_info)
                current_msgs = ()

                if chunk_rows:
                    unassigned_deadline = None
                    self._no_msg_cnt = 0
                    if not self._received_first_msg:
                        logger.debug("First Kafka message received successfully")
                        self._received_first_msg = True
                    with self._rebalance_lock:
                        for topic, partition, offset in chunk_offsets:
                            key = (topic, partition)
                            if key not in touched_prior_offsets:
                                touched_prior_offsets[key] = self._last_consumed_offsets.get(topic, {}).get(partition)
                                touched_prior_sought[key] = key in self._sought_to_end
                            self._last_consumed_offsets[topic][partition] = offset
                            self._sought_to_end.discard(key)
                    batch.extend(chunk_rows)
                else:
                    now = time.monotonic()
                    if deadline is not None and now >= deadline:
                        break
                    if at_least_one and len(batch) == 0:
                        continue
                    with self._rebalance_lock:
                        has_assignments = bool(self._assignments)
                    if (
                        self._all_patterns_regex
                        and not has_assignments
                        and self._subscribed_regex_patterns.issubset(unmatched_regex_patterns)
                    ):
                        break
                    if _should_stop_waiting_for_assignment(now):
                        break
                    if self._consumed_all():
                        break
        except BaseException:
            for remaining_msg in current_msgs:
                try:
                    if remaining_msg.error():
                        continue
                    rem_topic = remaining_msg.topic()
                    rem_partition = remaining_msg.partition()
                    rem_offset = remaining_msg.offset()
                except Exception:
                    continue
                if (
                    rem_topic is not None
                    and isinstance(rem_partition, int)
                    and isinstance(rem_offset, int)
                    and rem_offset >= 0
                ):
                    rem_key = (rem_topic, rem_partition)
                    if rem_key not in first_consumed_offsets or rem_offset < first_consumed_offsets[rem_key]:
                        first_consumed_offsets[rem_key] = rem_offset
            if touched_prior_offsets:
                with self._rebalance_lock:
                    for key, prior_offset in touched_prior_offsets.items():
                        topic, partition = key
                        if prior_offset is None:
                            topic_offsets = self._last_consumed_offsets.get(topic)
                            if topic_offsets is not None:
                                topic_offsets.pop(partition, None)
                                if not topic_offsets:
                                    del self._last_consumed_offsets[topic]
                        else:
                            self._last_consumed_offsets[topic][partition] = prior_offset
                        if touched_prior_sought[key]:
                            self._sought_to_end.add(key)
                        else:
                            self._sought_to_end.discard(key)
            if first_consumed_offsets and self._consumer is not None:
                with self._rebalance_lock:
                    assigned_set = {
                        (t_name, p_id)
                        for t_name, p_ids in self._assignments.items()
                        for p_id in p_ids
                    }
                for key, first_offset in first_consumed_offsets.items():
                    if key in assigned_set:
                        topic, partition = key
                        try:
                            self._consumer.seek(TopicPartition(topic, partition, first_offset))
                        except Exception as seek_err:
                            logger.warning(
                                f"Failed to rewind consumer position for {topic}:{partition} to {first_offset}: {seek_err}"
                            )
            raise

        self._fetched_count += len(batch)
        return batch

    def fetchone(self, timeout: t.Optional[float] = DEFAULT_FETCHONE_TIMEOUT) -> t.Optional[t.Tuple]:
        batch = self.fetchmany(size=1, at_least_one=True, timeout=timeout)
        return batch[0] if batch else None

    def fetchall(self) -> t.List[t.Tuple]:
        return self.fetchmany(size=None, at_least_one=False)

    def fetchdf(self) -> t.Optional[DataFrame]:
        batch = self.fetchall()
        return DataFrame(batch, columns=list(MESSAGE_SCHEMA.keys()))

    def fetchstream(self, size: int = 1) -> t.Iterator[t.List[t.Tuple]]:
        while True:
            batch = self.fetchmany(size=size, at_least_one=True)
            if not batch:
                break

            yield batch

    def fetchstreamdf(self, size: int = 1) -> t.Iterator[t.Optional[DataFrame]]:
        for batch in self.fetchstream(size=size):
            yield DataFrame(batch, columns=list(MESSAGE_SCHEMA.keys()))


class KafkaClientConnection:
    _SHARED_RANDOM_GROUP_ID = _generate_unique_id()

    def __init__(
        self,
        bootstrap_servers: str,
        group_id: t.Optional[str] = None,
        starting_mode: t.Optional[str] = "earliest",
        config: t.Optional[t.Dict[str, t.Any]] = None,
    ):
        self.bootstrap_servers = bootstrap_servers
        #self.group_id = group_id or KafkaClientConnection._SHARED_RANDOM_GROUP_ID
        self.group_id = KafkaClientConnection._SHARED_RANDOM_GROUP_ID # NOTE: Not using provided group id for now
        self.starting_mode = starting_mode or "earliest"
        self.config = dict(config) if config is not None else {}

        self._admin: t.Optional[AdminClient] = None
        self._admin_lock = Lock()

    def __enter__(self) -> KafkaClientConnection:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    @property
    def admin(self) -> AdminClient:
        if self._admin is None:
            with self._admin_lock:
                if self._admin is None:
                    admin_config = merge_dicts(
                        {'bootstrap.servers': self.bootstrap_servers},
                        {
                            k: v
                            for k, v in (self.config or {}).items()
                            if k.startswith(_ADMIN_SAFE_PREFIXES) or k in _ADMIN_SAFE_KEYS
                        },
                    )
                    self._admin = AdminClient(admin_config)
        return self._admin

    def get_admin(self) -> AdminClient:
        return self.admin

    @staticmethod
    def _is_ip_literal(host: str) -> bool:
        try:
            ipaddress.ip_address(host.strip("[]"))
            return True
        except ValueError:
            return False

    @staticmethod
    def _resolve_broker_addr(host: str, port: int, timeout: float) -> None:
        outcome: t.Dict[str, BaseException] = {}

        def _lookup() -> None:
            try:
                socket.getaddrinfo(host, port)
            except BaseException as exc:
                outcome["error"] = exc

        thread = Thread(target=_lookup, daemon=True)
        thread.start()
        thread.join(timeout=max(timeout, 0.001))
        if thread.is_alive():
            raise KafkaException(
                f"Kafka connection ping timed out resolving advertised broker '{host}:{port}'."
            )
        if "error" in outcome:
            err = outcome["error"]
            if isinstance(err, socket.gaierror):
                raise KafkaException(
                    f"Kafka connection ping failed: Failed to resolve advertised broker "
                    f"'{host}:{port}'. Name or service not known."
                ) from err
            raise err

    @classmethod
    def _resolve_broker_addrs(
        cls,
        endpoints: t.List[t.Tuple[str, int]],
        deadline: float,
        total_timeout: float,
    ) -> None:
        if not endpoints:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise KafkaException(f"Kafka ping timed out within {total_timeout}s.")
        if len(endpoints) == 1:
            host, port = endpoints[0]
            cls._resolve_broker_addr(host, port, remaining)
            return

        outcomes: t.List[t.Optional[BaseException]] = [None] * len(endpoints)
        threads: t.List[Thread] = []

        def _lookup(idx: int, host: str, port: int) -> None:
            try:
                socket.getaddrinfo(host, port)
            except BaseException as exc:
                outcomes[idx] = exc

        for idx, (host, port) in enumerate(endpoints):
            thread = Thread(target=_lookup, args=(idx, host, port), daemon=True)
            thread.start()
            threads.append(thread)

        for idx, (thread, (host, port)) in enumerate(zip(threads, endpoints)):
            remaining = deadline - time.monotonic()
            if remaining > 0:
                thread.join(timeout=remaining)
            if thread.is_alive():
                raise KafkaException(
                    f"Kafka connection ping timed out resolving advertised broker '{host}:{port}'."
                )
            err = outcomes[idx]
            if err is not None:
                if isinstance(err, socket.gaierror):
                    raise KafkaException(
                        f"Kafka connection ping failed: Failed to resolve advertised broker "
                        f"'{host}:{port}'. Name or service not known."
                    ) from err
                raise err

    def ping(self, timeout: float = 1.0) -> None:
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
                if endpoint in seen_endpoints or self._is_ip_literal(broker.host):
                    continue
                seen_endpoints.add(endpoint)
                host_endpoints.append(endpoint)

            self._resolve_broker_addrs(host_endpoints, deadline, timeout)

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

    def cursor(self) -> KafkaClientCursor:
        """Creates a new cursor, which will manage its own consumer and producer."""
        return KafkaClientCursor(
            admin=self.admin,
            bootstrap_servers=self.bootstrap_servers,
            group_id=self.group_id,
            transactional_id=_generate_unique_id(),
            starting_mode=self.starting_mode,
            shared_config=self.config,
        )

    def close(self) -> None:
        """Closes the connection object. Cursors must be closed separately."""
        with self._admin_lock:
            self._admin = None


def connection(
    bootstrap_servers: str,
    group_id: t.Optional[str] = None,
    starting_mode: t.Optional[str] = "earliest",
    config: t.Optional[t.Dict[str, t.Any]] = None,
) -> KafkaClientConnection:
    return KafkaClientConnection(bootstrap_servers, group_id, starting_mode, config)
