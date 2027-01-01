import contextlib
import datetime
import json
import os
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd
import pyspark.sql as pyspark_sql
from sqlmesh.utils.connection_pool import SingletonConnectionPool

from core.config.job import DataLoadMode, DataSaveMode, JobMode, JobPropertiesModel
from core.engine_adapter.fs import FileSystemEngineAdapter
from core.engine_adapter.kafka import KafkaEngineAdapter
from core.pipeline.watermark_tracker import WatermarkTracker, _compute_batch_metrics
from utils.errors import UnsupportedDataFrameError


class _SQLiteTestAdapter:
    """Minimal transactional SQLite adapter matching EngineAdapter.transaction()/close()."""

    SUPPORTS_TRANSACTIONS = True

    def __init__(self, db_path: str):
        self._connection_pool = SingletonConnectionPool(lambda: sqlite3.connect(db_path))

    @contextlib.contextmanager
    def transaction(self, condition=None):
        if (
            self._connection_pool.is_transaction_active
            or not self.SUPPORTS_TRANSACTIONS
            or (condition is not None and not condition)
        ):
            yield
            return

        self._connection_pool.begin()
        try:
            yield
        except Exception:
            self._connection_pool.rollback()
            raise
        else:
            self._connection_pool.commit()

    def execute(self, sql: str, params=()):
        cur = self._connection_pool.get_cursor()
        cur.execute(sql, params)
        return cur

    def fetchone(self, sql: str, params=()):
        return self.execute(sql, params).fetchone()

    def commit(self):
        self._connection_pool.get().commit()

    def close(self):
        self._connection_pool.close_all()


class _SQLiteAuditManager:
    """Minimal AuditManager backed by _SQLiteTestAdapter for watermark state tests."""

    def __init__(self, adapter: _SQLiteTestAdapter):
        self.adapter = adapter
        self.adapter.execute(
            "CREATE TABLE IF NOT EXISTS lumigen_job_state ("
            "job_id TEXT PRIMARY KEY, watermark_value TEXT)"
        )
        self.adapter.commit()
        self.adapter.close()

    def get_high_watermark_by_id(self, job_id: str):
        try:
            row = self.adapter.fetchone(
                "SELECT watermark_value FROM lumigen_job_state WHERE job_id = ?",
                (job_id,),
            )
            return json.loads(row[0]) if row else None
        finally:
            self.adapter.close()

    def get_validated_high_watermark(self, context, silent=False):
        if context.job_props_model.data_load_mode == DataLoadMode.FULL:
            return None
        return self.get_high_watermark_by_id(context.job_props_model.job_id)

    def update_high_watermark(self, context, new_watermark_value, record_exists: bool):
        job_id = context.job_props_model.job_id
        encoded = json.dumps(new_watermark_value)
        if not record_exists:
            self.adapter.execute(
                "INSERT INTO lumigen_job_state (job_id, watermark_value) VALUES (?, ?)",
                (job_id, encoded),
            )
        else:
            self.adapter.execute(
                "UPDATE lumigen_job_state SET watermark_value = ? WHERE job_id = ?",
                (encoded, job_id),
            )


def _make_context(
    audit_manager,
    *,
    job_id: str = "job_1",
    source_watermark: str = "id",
    data_load_mode: DataLoadMode = DataLoadMode.INCREMENTAL,
    data_save_mode: DataSaveMode = DataSaveMode.APPEND,
    job_mode: JobMode = JobMode.BATCH,
    source_adapter=None,
):
    job_props_model = JobPropertiesModel(
        job_id=job_id,
        source_watermark=source_watermark,
        data_load_mode=data_load_mode,
        data_save_mode=data_save_mode,
        job_mode=job_mode,
    )
    return SimpleNamespace(
        audit_manager=audit_manager,
        source_adapter=source_adapter if source_adapter is not None else MagicMock(),
        job_props_model=job_props_model,
    )


class TestWatermarkTracker(unittest.TestCase):
    def _make_sqlite_audit(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        db_path = os.path.join(tmpdir.name, "audit.db")
        adapter = _SQLiteTestAdapter(db_path)
        # Register close after tmpdir.cleanup so LIFO cleanup closes SQLite before deleting the file.
        self.addCleanup(adapter.close)
        return _SQLiteAuditManager(adapter)

    def test_append_mode_callback_failure_does_not_corrupt_in_memory_watermark_state(self):
        with self.subTest("retry_same_batch_after_failure"):
            audit = self._make_sqlite_audit()
            ctx = _make_context(audit, job_id="job_retry")
            wt = WatermarkTracker(ctx)

            attempts = []

            def flaky_sink(frame):
                attempts.append(len(frame))
                if len(attempts) == 1:
                    raise RuntimeError("sink failed")
                return frame

            wt.add_callback(flaky_sink)
            batch1 = pd.DataFrame({"id": [10, 20]})

            with self.assertRaises(RuntimeError):
                wt.transform_and_callback(batch1)

            self.assertIsNone(audit.get_high_watermark_by_id("job_retry"))
            self.assertFalse(wt.watermark_exists)
            self.assertIsNone(wt.high_watermark_max)

            wt.transform_and_callback(batch1)
            self.assertEqual(audit.get_high_watermark_by_id("job_retry"), 20)

        with self.subTest("subsequent_higher_batch_after_failure_inserts_state"):
            audit = self._make_sqlite_audit()
            ctx = _make_context(audit, job_id="job_next")
            wt = WatermarkTracker(ctx)

            attempts = []

            def flaky_sink(frame):
                attempts.append(len(frame))
                if len(attempts) == 1:
                    raise RuntimeError("sink failed")
                return frame

            wt.add_callback(flaky_sink)

            with self.assertRaises(RuntimeError):
                wt.transform_and_callback(pd.DataFrame({"id": [10, 20]}))

            wt.transform_and_callback(pd.DataFrame({"id": [30]}))
            self.assertEqual(audit.get_high_watermark_by_id("job_next"), 30)

    def test_append_mode_commit_failure_does_not_corrupt_in_memory_watermark_state(self):
        audit = MagicMock()
        audit.get_high_watermark_by_id.return_value = None
        audit.get_validated_high_watermark.return_value = None

        @contextlib.contextmanager
        def failing_commit_txn():
            yield
            raise RuntimeError("commit failed")

        audit.adapter.transaction.side_effect = failing_commit_txn
        ctx = _make_context(audit, job_id="job_commit_fail")
        wt = WatermarkTracker(ctx)

        with self.assertRaises(RuntimeError):
            wt.transform_and_callback(pd.DataFrame({"id": [10, 20]}))

        self.assertFalse(wt.watermark_exists)
        self.assertIsNone(wt.high_watermark_max)

    def test_finally_does_not_close_audit_adapter_during_active_outer_transaction(self):
        audit = self._make_sqlite_audit()
        ctx = _make_context(
            audit,
            job_id="job_full",
            data_load_mode=DataLoadMode.FULL,
            data_save_mode=DataSaveMode.APPEND,
            job_mode=JobMode.BATCH,
        )
        wt = WatermarkTracker(ctx)

        with audit.adapter.transaction():
            wt.transform_and_callback(pd.DataFrame({"id": [1, 2]}))
            wt.transform_and_callback(pd.DataFrame({"id": [3, 4]}))

        self.assertEqual(audit.get_high_watermark_by_id("job_full"), 4)

    def test_watermark_strategy_mixin_skips_update_on_unchanged_or_empty_batch(self):
        with self.subTest("fs_older_batch_does_not_update"):
            audit = MagicMock()
            audit.get_high_watermark_by_id.return_value = datetime.datetime(2025, 1, 10)
            audit.get_validated_high_watermark.return_value = datetime.datetime(2025, 1, 10)
            fs_adapter = FileSystemEngineAdapter(lambda: None, file_options={})
            ctx = _make_context(
                audit,
                source_watermark="_metadata_file_modification_time",
                source_adapter=fs_adapter,
            )
            wt = WatermarkTracker(ctx)

            wt.transform_and_callback(
                pd.DataFrame(
                    {"_metadata_file_modification_time": [datetime.datetime(2025, 1, 5)]}
                )
            )
            audit.update_high_watermark.assert_not_called()

        with self.subTest("kafka_empty_batch_with_no_prior_watermark"):
            audit = MagicMock()
            audit.get_high_watermark_by_id.return_value = None
            audit.get_validated_high_watermark.return_value = None
            kafka_adapter = KafkaEngineAdapter(lambda: None)
            ctx = _make_context(
                audit,
                source_watermark="offset",
                source_adapter=kafka_adapter,
            )
            wt = WatermarkTracker(ctx)

            wt.transform_and_callback(pd.DataFrame(columns=["topic", "partition", "offset"]))
            audit.update_high_watermark.assert_not_called()
            self.assertFalse(wt.watermark_exists)

        with self.subTest("kafka_older_offset_does_not_update"):
            audit = MagicMock()
            stored = {"orders": {"0": 5}}
            audit.get_high_watermark_by_id.return_value = stored
            audit.get_validated_high_watermark.return_value = stored
            kafka_adapter = KafkaEngineAdapter(lambda: None)
            ctx = _make_context(
                audit,
                source_watermark="offset",
                source_adapter=kafka_adapter,
            )
            wt = WatermarkTracker(ctx)

            wt.transform_and_callback(
                pd.DataFrame({"topic": ["orders"], "partition": [0], "offset": [3]})
            )
            audit.update_high_watermark.assert_not_called()

    def test_transform_accepts_positional_checkpoint_and_trigger_args(self):
        audit = MagicMock()
        audit.get_high_watermark_by_id.return_value = None
        audit.get_validated_high_watermark.return_value = None
        ctx = _make_context(audit, job_mode=JobMode.STREAMING)
        wt = WatermarkTracker(ctx)

        mock_df = MagicMock(spec=pyspark_sql.DataFrame)
        mock_df.isStreaming = True
        writer = MagicMock()
        query = MagicMock()
        query.name = "wm_query"
        mock_df.writeStream = writer
        writer.option.return_value = writer
        writer.outputMode.return_value = writer
        writer.trigger.return_value = writer
        writer.foreachBatch.return_value = writer
        writer.start.return_value = query

        wt.transform(mock_df, None, "file:///tmp/ckpt", 10)

        writer.option.assert_called_with("checkpointLocation", "file:///tmp/ckpt")
        writer.trigger.assert_called_with(processingTime="10 seconds")

    def test_spark_unpersist_error_does_not_mask_primary_error_or_skip_audit_close(self):
        audit = MagicMock()
        audit.get_high_watermark_by_id.return_value = None
        audit.get_validated_high_watermark.return_value = None
        ctx = _make_context(audit)
        wt = WatermarkTracker(ctx)

        def failing_cb(frame):
            raise ValueError("sink failed")

        wt.add_callback(failing_cb)

        mock_df = MagicMock(spec=pyspark_sql.DataFrame)
        mock_df.isStreaming = False
        mock_df.unpersist.side_effect = RuntimeError("jvm dead")

        with (
            patch(
                "core.pipeline.watermark_tracker._compute_batch_metrics",
                return_value={"count": 1, "min": 1, "max": 1},
            ),
            self.assertRaisesRegex(ValueError, "sink failed"),
        ):
            wt.transform_and_callback(mock_df)

        audit.adapter.close.assert_called_once()

    def test_append_mode_skips_audit_transaction_when_watermark_does_not_advance(self):
        audit = self._make_sqlite_audit()
        ctx = _make_context(audit, job_id="job_noop")
        with audit.adapter.transaction():
            audit.update_high_watermark(ctx, 10, record_exists=False)
        audit.adapter.close()

        wt = WatermarkTracker(ctx)
        self.assertEqual(wt.high_watermark_max, 10)

        seen_rows = []
        wt.add_callback(lambda frame: (seen_rows.append(len(frame)) or frame))

        with patch.object(
            audit.adapter._connection_pool,
            "begin",
            wraps=audit.adapter._connection_pool.begin,
        ) as spy_begin:
            wt.transform_and_callback(pd.DataFrame({"id": [5, 10]}))
            wt.transform_and_callback(pd.DataFrame({"id": pd.Series([], dtype="int64")}))

        self.assertEqual(seen_rows, [2, 0])
        spy_begin.assert_not_called()


class TestComputeBatchMetrics(unittest.TestCase):
    def test_pandas_handles_nulls_in_string_and_date_watermark_columns(self):
        with self.subTest("string_with_none"):
            df_str = pd.DataFrame({"wm": ["2025-01-02", None, "2025-01-01"]})
            self.assertEqual(
                _compute_batch_metrics(df_str, "wm"),
                {"count": 3, "min": "2025-01-01", "max": "2025-01-02"},
            )

        with self.subTest("date_with_none"):
            df_date = pd.DataFrame(
                {"wm": [datetime.date(2025, 1, 2), None, datetime.date(2025, 1, 1)]}
            )
            self.assertEqual(
                _compute_batch_metrics(df_date, "wm"),
                {
                    "count": 3,
                    "min": datetime.date(2025, 1, 1),
                    "max": datetime.date(2025, 1, 2),
                },
            )

    def test_unsupported_dataframe_raises_unsupported_dataframe_error(self):
        with self.assertRaises(UnsupportedDataFrameError):
            _compute_batch_metrics({"wm": [1, 2]}, "wm")

    def test_spark_quotes_dotted_watermark_column(self):
        mock_df = MagicMock(spec=pyspark_sql.DataFrame)
        mock_df.schema = [SimpleNamespace(name="meta.updated_at")]
        mock_df.agg.return_value.collect.return_value = [{"count": 2, "min": 1, "max": 2}]

        with (
            patch("core.pipeline.watermark_tracker.F.col", return_value=MagicMock()) as mock_col,
            patch("core.pipeline.watermark_tracker.F.count", return_value=MagicMock()),
            patch("core.pipeline.watermark_tracker.F.min", return_value=MagicMock()),
            patch("core.pipeline.watermark_tracker.F.max", return_value=MagicMock()),
        ):
            _compute_batch_metrics(mock_df, "meta.updated_at")

        mock_col.assert_called_with("`meta.updated_at`")


if __name__ == "__main__":
    unittest.main()
