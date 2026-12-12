import os
import shutil
import traceback
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import pandas as pd
import pyarrow as pa
from pyiceberg.conversions import to_bytes
from pyiceberg.exceptions import NoSuchTableError
from pyiceberg.expressions import AlwaysFalse, EqualTo
from pyiceberg.manifest import DataFileContent, ManifestContent, ManifestFile
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.table import ALWAYS_TRUE
from pyiceberg.transforms import IdentityTransform, TruncateTransform
from pyiceberg.typedef import Record
from pyiceberg.types import DoubleType, IntegerType, NestedField, StringType, StructType

from engines.iceberg.arrow import SpillableArrowBuffer, align_arrow_table_to_schema
from engines.iceberg.transaction import (
    DMLOperation,
    StagedOperation,
    TableTxnState,
    WAPTransactionManager,
    _normalize_staged_op,
)
from tests.engines.iceberg.helpers import IcebergTestCase


def _pa_rows(ids, vals=None):
    if vals is None:
        vals = [f"v{i}" for i in ids]
    return pa.table({
        "id": pa.array(ids, type=pa.int32()),
        "val": pa.array(vals, type=pa.string()),
    })


class TestWAPTransactionManager(IcebergTestCase):
    def setUp(self):
        super().setUp()
        self.schema = Schema(
            NestedField(1, "id", IntegerType(), required=False),
            NestedField(2, "val", StringType(), required=False),
        )
        self.tbl = self.catalog.create_table("db.txn_tbl", self.schema)

    # ── TableTxnState & coalesce_ops ─────────────────────────────────────────

    def test_table_txn_state_enqueue_and_empty_op_normalization(self):
        state = TableTxnState(table_name="db.txn_tbl", initial_snapshot_id=1)

        # 0-row APPEND and DYNAMIC_OVERWRITE are skipped
        state.enqueue(StagedOperation(DMLOperation.APPEND, "db.txn_tbl", data=_pa_rows([])))
        state.enqueue(StagedOperation(DMLOperation.DYNAMIC_OVERWRITE, "db.txn_tbl", data=None))
        self.assertEqual(state.ops_queue, [])
        self.assertEqual(state.queued_memory_bytes, 0)

        # 0-row OVERWRITE normalizes to TRUNCATE (full wipe clears prior appends)
        state.enqueue(StagedOperation(DMLOperation.APPEND, "db.txn_tbl", data=_pa_rows([1])))
        self.assertGreater(state.queued_memory_bytes, 0)
        state.enqueue(StagedOperation(DMLOperation.OVERWRITE, "db.txn_tbl", data=_pa_rows([])))
        self.assertEqual(len(state.ops_queue), 1)
        self.assertEqual(state.ops_queue[0].action, DMLOperation.TRUNCATE)
        self.assertIsNone(state.ops_queue[0].data)
        self.assertEqual(state.queued_memory_bytes, 0)

    def test_coalesce_ops_patterns(self):
        # Consecutive APPENDs coalesce into one
        ops1 = [
            StagedOperation(DMLOperation.APPEND, "db.t", data=_pa_rows([1])),
            StagedOperation(DMLOperation.APPEND, "db.t", data=_pa_rows([])),
            StagedOperation(DMLOperation.APPEND, "db.t", data=_pa_rows([2, 3])),
        ]
        c1 = WAPTransactionManager.coalesce_ops(ops1)
        self.assertEqual(len(c1), 1)
        self.assertEqual(c1[0].action, DMLOperation.APPEND)
        self.assertEqual(c1[0].data["id"].to_pylist(), [1, 2, 3])

        # TRUNCATE(filter) + APPEND -> OVERWRITE(filter); OVERWRITE + APPEND -> OVERWRITE
        filt = EqualTo("id", 1)
        ops2 = [
            StagedOperation(DMLOperation.APPEND, "db.t", data=_pa_rows([99])),
            StagedOperation(DMLOperation.TRUNCATE, "db.t", overwrite_filter=filt),
            StagedOperation(DMLOperation.APPEND, "db.t", data=_pa_rows([1])),
            StagedOperation(DMLOperation.APPEND, "db.t", data=_pa_rows([2])),
        ]
        c2 = WAPTransactionManager.coalesce_ops(ops2)
        self.assertEqual(len(c2), 2)
        self.assertEqual(c2[1].action, DMLOperation.OVERWRITE)
        self.assertEqual(c2[1].overwrite_filter, filt)
        self.assertEqual(c2[1].data["id"].to_pylist(), [1, 2])

        # Full wipe shadows earlier ops; 0-row OVERWRITE(filter) becomes TRUNCATE(filter)
        ops3 = [
            StagedOperation(DMLOperation.APPEND, "db.t", data=_pa_rows([1])),
            StagedOperation(DMLOperation.TRUNCATE, "db.t", overwrite_filter=ALWAYS_TRUE),
            StagedOperation(DMLOperation.OVERWRITE, "db.t", data=_pa_rows([]), overwrite_filter=filt),
        ]
        c3 = WAPTransactionManager.coalesce_ops(ops3)
        self.assertEqual(len(c3), 2)
        self.assertEqual(c3[0].action, DMLOperation.TRUNCATE)
        self.assertEqual(c3[1].action, DMLOperation.TRUNCATE)
        self.assertEqual(c3[1].overwrite_filter, filt)

        # Empty ops list doesn't touch table
        self.assertEqual(WAPTransactionManager.coalesce_ops([StagedOperation(DMLOperation.APPEND, "db.t", data=_pa_rows([]))]), [])

    # ── Single-table fast path & concurrent conflict detection ───────────────

    def test_single_table_fast_path_detects_fast_conflict_after_cache_clear(self):
        self.cursor.execute("INSERT INTO db.txn_tbl VALUES (1, 'init')")

        other = self.make_cursor()
        try:
            self.cursor.begin()
            self.cursor.execute("INSERT INTO db.txn_tbl VALUES (2, 'mine')")
            # Clearing caches (e.g., via SELECT) reloads table < 1s later
            self.cursor.execute("SELECT 1")

            # Concurrent writer commits before self.cursor.commit()
            other.execute("INSERT INTO db.txn_tbl VALUES (3, 'concurrent')")

            with self.assertRaises(RuntimeError) as ctx:
                self.cursor.commit()
            self.assertIn("Concurrent commit conflict", str(ctx.exception))
        finally:
            other.close()

    # ── Threshold WAP branch spill, JIT flush, rollback ──────────────────────

    def test_wap_branch_spill_read_your_own_writes_commit_and_rollback(self):
        self.cursor.execute("INSERT INTO db.txn_tbl VALUES (1, 'base')")

        low_cur = self.make_cursor(flush_threshold_bytes=1)
        try:
            low_cur.begin()
            txn_id = low_cur.txn_id
            low_cur.execute("INSERT INTO db.txn_tbl VALUES (2, 'spilled')")
            state = low_cur._txn.get_state("db.txn_tbl")
            self.assertTrue(state.wap_branch_created)
            self.assertIsNotNone(self.catalog.load_table("db.txn_tbl").metadata.snapshot_by_name(txn_id))

            # Main table still sees only row 1; cursor sees both 1 and 2
            self.cursor.execute("SELECT id FROM db.txn_tbl ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1,)])
            low_cur.execute("SELECT id FROM db.txn_tbl ORDER BY id")
            self.assertEqual(low_cur.fetchall(), [(1,), (2,)])

            # Rollback removes orphaned WAP branch and leaves main clean
            low_cur.rollback()
            self.assertIsNone(self.catalog.load_table("db.txn_tbl").metadata.snapshot_by_name(txn_id))
            self.cursor.execute("SELECT id FROM db.txn_tbl ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(1,)])

            # Repeat with commit -> branch fast-forwarded to main and removed
            low_cur.begin()
            txn_id2 = low_cur.txn_id
            low_cur.execute("INSERT INTO db.txn_tbl VALUES (3, 'committed')")
            low_cur.execute("DELETE FROM db.txn_tbl WHERE id = 1")
            low_cur.commit()
            self.assertIsNone(self.catalog.load_table("db.txn_tbl").metadata.snapshot_by_name(txn_id2))
            self.cursor.execute("SELECT id FROM db.txn_tbl ORDER BY id")
            self.assertEqual(self.cursor.fetchall(), [(3,)])
        finally:
            low_cur.close()

    def test_flush_if_partial_ops_jit(self):
        self.cursor.execute("INSERT INTO db.txn_tbl VALUES (1, 'a'), (2, 'b')")
        self.cursor.begin()
        self.cursor.execute("DELETE FROM db.txn_tbl WHERE id = 1")
        state = self.cursor._txn.get_state("db.txn_tbl")
        self.assertFalse(state.wap_branch_created)

        # Reading the table with partial delete queued triggers JIT WAP flush
        self.cursor.execute("SELECT id FROM db.txn_tbl ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(2,)])
        self.assertTrue(state.wap_branch_created)
        self.cursor.commit()

    # ── Multi-table 2-phase commit & compensating rollback ───────────────────

    def test_multi_table_commit_and_compensating_rollback(self):
        t_nonempty = self.catalog.create_table("db.t_nonempty", self.schema)
        t_nonempty.append(align_arrow_table_to_schema(_pa_rows([1]), t_nonempty))
        self.catalog.create_table("db.t_nonempty2", self.schema).append(
            align_arrow_table_to_schema(_pa_rows([10]), self.catalog.load_table("db.t_nonempty2"))
        )
        self.catalog.create_table("db.t_empty", self.schema)

        # Normal multi-table commit across branchable + empty tables
        self.cursor.begin()
        self.cursor.execute("INSERT INTO db.t_nonempty VALUES (2, 'two')")
        self.cursor.execute("INSERT INTO db.t_empty VALUES (100, 'hundred')")
        self.cursor.commit()

        self.cursor.execute("SELECT id FROM db.t_nonempty ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1,), (2,)])
        self.cursor.execute("SELECT id FROM db.t_empty ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(100,)])

        # Simulate Phase 2 failure after first table published -> reverts published main & cleans branches
        t_empty2 = self.catalog.create_table("db.t_empty2", self.schema)
        self.cursor.begin()
        self.cursor.execute("INSERT INTO db.t_nonempty VALUES (3, 'three')")
        self.cursor.execute("INSERT INTO db.t_nonempty2 VALUES (20, 'twenty')")
        self.cursor.execute("INSERT INTO db.t_empty2 VALUES (200, 'twohundred')")

        real_load = self.cursor._query.load_table
        call_count = {"n": 0}

        def failing_load(name, refresh=False):
            tbl = real_load(name, refresh)
            # Fail on Phase 2 lookup of db.t_nonempty2 after db.t_nonempty has been fast-forwarded
            if "t_nonempty2" in name:
                call_count["n"] += 1
                if call_count["n"] == 2:
                    raise RuntimeError("Simulated Phase 2 outage")
            return tbl

        self.cursor._txn._load_table = failing_load
        with self.assertRaises(RuntimeError):
            self.cursor.commit()

        # Reverted db.t_nonempty back to [1, 2], db.t_nonempty2 still [10], db.t_empty2 cleaned back to []
        self.cursor._txn._load_table = real_load
        self.cursor.execute("SELECT id FROM db.t_nonempty ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1,), (2,)])
        self.cursor.execute("SELECT id FROM db.t_nonempty2 ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(10,)])
        self.assertEqual(t_empty2.scan().to_arrow().num_rows, 0)

    def test_compensating_rollback_logs_empty_table_cleanup_error(self):
        empty_tbl = self.catalog.create_table("db.t_err_empty", self.schema)
        self.cursor.begin()
        self.cursor._txn.ensure_table("db.t_err_empty", empty_tbl)
        state = self.cursor._txn.get_state("db.t_err_empty")
        state.flushed_to_main = True

        self.cursor._txn._load_table = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom"))
        with self.assertLogs("engines.iceberg.transaction", level="ERROR") as logs:
            self.cursor.rollback()
        self.assertTrue(any("Failed to revert flushed writes" in msg for msg in logs.output))

    def test_idempotent_begin_commit_rollback(self):
        self.cursor._txn.commit()
        self.cursor._txn.rollback()
        self.cursor.begin()
        txn_id = self.cursor.txn_id
        self.cursor.begin()  # ignored while active
        self.assertEqual(self.cursor.txn_id, txn_id)
        self.cursor.rollback()
        self.assertFalse(self.cursor._txn.is_active)

    # ── Optimistic concurrency edge cases ────────────────────────────────────

    def test_single_table_fast_path_detects_concurrent_conflict_without_cache_clear(self):
        self.cursor.execute("INSERT INTO db.txn_tbl VALUES (1, 'init')")
        other = self.make_cursor()
        try:
            self.cursor.begin()
            self.cursor.execute("INSERT INTO db.txn_tbl VALUES (2, 'mine')")
            other.execute("INSERT INTO db.txn_tbl VALUES (3, 'concurrent')")
            with self.assertRaises(RuntimeError) as ctx:
                self.cursor.commit()
            self.assertIn("Concurrent commit conflict", str(ctx.exception))
        finally:
            other.close()

    def test_zero_row_untouched_table_uses_single_table_fast_path(self):
        self.cursor.execute("CREATE TABLE db.txn_other (id INT, val STRING)")
        self.cursor.execute("INSERT INTO db.txn_tbl VALUES (1, 'base')")
        self.cursor.execute("INSERT INTO db.txn_other VALUES (10, 'other')")

        self.cursor.begin()
        self.cursor.execute("INSERT INTO db.txn_tbl VALUES (2, 'dirty')")
        self.cursor.execute("INSERT INTO db.txn_other SELECT 99, 'none' WHERE 1 = 0")
        with patch.object(self.cursor._txn, "flush_table", side_effect=AssertionError("WAP flush should not run")):
            self.cursor.commit()

        self.cursor.execute("SELECT id FROM db.txn_tbl ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1,), (2,)])

    def test_composite_bucket_and_day_dynamic_partition_overwrite(self):
        self.cursor.execute(
            "CREATE TABLE db.dyn_comp (id INT, ts TIMESTAMP_NTZ, val STRING) "
            "PARTITIONED BY (days(ts), bucket(4, id))"
        )
        self.cursor.execute(
            "INSERT INTO db.dyn_comp VALUES "
            "(1, TIMESTAMP '2026-01-01 10:00:00', 'p1_old'), "
            "(4, TIMESTAMP '2026-01-01 10:00:00', 'p2_keep'), "
            "(1, TIMESTAMP '2026-01-02 10:00:00', 'p3_keep')"
        )
        dyn_cur = self.make_cursor(partition_overwrite_mode="dynamic")
        try:
            dyn_cur.execute("INSERT OVERWRITE db.dyn_comp VALUES (1, TIMESTAMP '2026-01-01 18:00:00', 'p1_new')")
            dyn_cur.execute("SELECT id, val FROM db.dyn_comp ORDER BY val")
            self.assertEqual(dyn_cur.fetchall(), [(1, "p1_new"), (4, "p2_keep"), (1, "p3_keep")])
        finally:
            dyn_cur.close()

    def test_dynamic_partition_overwrite_rejects_unpartitioned_before_pyiceberg_call(self):
        with self.tbl.transaction() as tx:
            with patch.object(
                tx,
                "dynamic_partition_overwrite",
                side_effect=AssertionError("dynamic_partition_overwrite should not be called on unpartitioned table"),
            ):
                with self.assertRaises(ValueError):
                    WAPTransactionManager._apply_dynamic_partition_overwrite(tx, self.tbl, _pa_rows([1]), None)

    def test_failed_stage_flush_does_not_poison_ops_queue(self):
        self.cursor.execute("CREATE TABLE db.tx_poison (id INT NOT NULL, v STRING)")
        self.cursor.execute("INSERT INTO db.tx_poison VALUES (1, 'base')")
        low_cur = self.make_cursor(flush_threshold_bytes=1)
        try:
            low_cur.begin()
            low_cur.execute("INSERT INTO db.tx_poison VALUES (2, 'good')")
            with self.assertRaises(Exception):
                low_cur.execute("INSERT INTO db.tx_poison VALUES (NULL, 'bad')")
            self.assertEqual(len(low_cur._txn.get_state("db.tx_poison").ops_queue), 0)
            low_cur.commit()
        finally:
            low_cur.close()
        self.cursor.execute("SELECT id, v FROM db.tx_poison ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1, "base"), (2, "good")])

    def test_dynamic_partition_overwrite_non_identity_prunes_unrelated_manifests(self):
        self.cursor.execute("CREATE TABLE db.dyn_prune (id INT, ts TIMESTAMP_NTZ) PARTITIONED BY (days(ts))")
        self.cursor.execute("INSERT INTO db.dyn_prune VALUES (1, TIMESTAMP '2026-01-01 10:00:00')")
        self.cursor.execute("INSERT INTO db.dyn_prune VALUES (2, TIMESTAMP '2026-01-05 10:00:00')")

        dyn_cur = self.make_cursor(partition_overwrite_mode="dynamic")
        try:
            orig_fetch = ManifestFile.fetch_manifest_entry
            dyn_fetch_calls = []

            def _spy_fetch(manifest_self, *args, **kwargs):
                if any(frame.name == "_apply_dynamic_partition_overwrite" for frame in traceback.extract_stack()):
                    dyn_fetch_calls.append(manifest_self)
                return orig_fetch(manifest_self, *args, **kwargs)

            with patch.object(ManifestFile, "fetch_manifest_entry", _spy_fetch):
                dyn_cur.execute("INSERT OVERWRITE db.dyn_prune VALUES (10, TIMESTAMP '2026-01-01 15:00:00')")
            self.assertEqual(len(dyn_fetch_calls), 1)
            dyn_cur.execute("SELECT id FROM db.dyn_prune ORDER BY id")
            self.assertEqual(dyn_cur.fetchall(), [(2,), (10,)])
        finally:
            dyn_cur.close()

    def test_failed_empty_table_spill_rollback_does_not_wipe_concurrent_commit(self):
        self.cursor.execute("CREATE TABLE db.emp_nn (id INT NOT NULL, v STRING)")
        cur1 = self.make_cursor(flush_threshold_bytes=1)
        cur2 = self.make_cursor()
        try:
            cur1.begin()
            with self.assertRaises(Exception):
                cur1.execute("INSERT INTO db.emp_nn VALUES (NULL, 'bad')")

            cur2.execute("INSERT INTO db.emp_nn VALUES (1, 'from_cur2')")
            cur1.rollback()

            cur2.execute("SELECT id, v FROM db.emp_nn")
            self.assertEqual(cur2.fetchall(), [(1, "from_cur2")])
        finally:
            cur1.close()
            cur2.close()

    def test_failed_multibatch_spill_on_empty_table_reverts_main_in_autocommit_and_txn(self):
        low_cur = self.make_cursor(flush_threshold_bytes=1)
        low_cur.BATCH_SIZE = 2048
        low_cur._dml.batch_size = 2048
        low_cur._query.batch_size = 2048
        try:
            # 1. Auto-commit partitioned empty table mid-statement spill failure
            low_cur.execute("CREATE TABLE db.part_emp (id INT, p STRING) PARTITIONED BY (p)")
            with self.assertRaises(Exception):
                low_cur.execute(
                    "INSERT INTO db.part_emp "
                    "SELECT CASE WHEN i < 2048 THEN i ELSE 9999999999 END, 'a' "
                    "FROM range(5000) AS r(i)"
                )
            low_cur.execute("SELECT COUNT(*) FROM db.part_emp")
            self.assertEqual(low_cur.fetchone()[0], 0)

            # 2. Explicit transaction rollback on empty table after mid-statement spill failure
            low_cur.execute("CREATE TABLE db.emp_txn (id INT, val STRING)")
            low_cur.begin()
            with self.assertRaises(Exception):
                low_cur.execute(
                    "INSERT INTO db.emp_txn "
                    "SELECT CASE WHEN i < 2048 THEN i ELSE 9999999999 END, 'ok' "
                    "FROM range(5000) AS r(i)"
                )
            low_cur.rollback()
            low_cur.execute("SELECT COUNT(*) FROM db.emp_txn")
            self.assertEqual(low_cur.fetchone()[0], 0)

            # 3. Explicit transaction commit after stmt1 spills to main and stmt2 fails mid-spill
            low_cur.execute("CREATE TABLE db.emp_stmt2 (id INT, tag STRING)")
            low_cur.begin()
            low_cur.execute("INSERT INTO db.emp_stmt2 SELECT CAST(i AS INT), 'stmt1' FROM range(10) AS r(i)")
            with self.assertRaises(Exception):
                low_cur.execute(
                    "INSERT INTO db.emp_stmt2 "
                    "SELECT CASE WHEN i < 2048 THEN i ELSE 9999999999 END, 'stmt2' "
                    "FROM range(5000) AS r(i)"
                )
            low_cur.commit()
            low_cur.execute("SELECT tag, COUNT(*) FROM db.emp_stmt2 GROUP BY tag ORDER BY tag")
            self.assertEqual(low_cur.fetchall(), [("stmt1", 10)])
        finally:
            low_cur.close()

    def test_failed_stage_flush_does_not_leak_orphaned_wap_branch(self):
        self.cursor.execute("CREATE TABLE db.t_orph (id INT)")
        self.cursor.execute("INSERT INTO db.t_orph VALUES (1)")

        cur = self.make_cursor(flush_threshold_bytes=1)
        try:
            cur.begin()
            txn_id = cur.txn_id
            with patch.object(cur._txn, "_apply_ops_to_table", side_effect=RuntimeError("boom during df write")):
                with self.assertRaises(RuntimeError):
                    cur.execute("INSERT INTO db.t_orph", df=pd.DataFrame({"id": [2]}))

            state = cur._txn.get_state("db.t_orph")
            self.assertTrue(state is None or not state.wap_branch_created)
            tbl = self.catalog.load_table("db.t_orph")
            self.assertIsNone(tbl.metadata.snapshot_by_name(txn_id))
        finally:
            cur.close()

    def test_multitable_commit_checks_spilled_table_conflict_before_writing_empty_table_to_main(self):
        self.cursor.execute("CREATE TABLE db.mt1 (id INT)")
        self.cursor.execute("INSERT INTO db.mt1 VALUES (1)")
        self.cursor.execute("CREATE TABLE db.mt2 (id INT)")

        cur = self.make_cursor(flush_threshold_bytes=1)
        other = self.make_cursor()
        try:
            cur.begin()
            cur.execute("INSERT INTO db.mt1 VALUES (2)")  # spills to WAP branch, ops_queue now empty

            # Concurrent commit on mt1 makes cur's initial_snapshot_id stale
            other.execute("INSERT INTO db.mt1 VALUES (99)")

            # Keep mt2 write in ops_queue so commit() exercises Phase 1 -> Phase 2
            cur._txn.flush_threshold_bytes = 128 * 1024 * 1024
            cur.execute("INSERT INTO db.mt2 VALUES (10)")

            with self.assertRaises(RuntimeError):
                cur.commit()

            mt2_tbl = self.catalog.load_table("db.mt2")
            self.assertEqual(len(mt2_tbl.metadata.snapshots), 0)
        finally:
            cur.close()
            other.close()

    def test_compensating_rollback_does_not_clobber_concurrent_post_publish_commit(self):
        self.cursor.execute("CREATE TABLE db.pub1 (id INT)")
        self.cursor.execute("INSERT INTO db.pub1 VALUES (1)")
        self.cursor.execute("CREATE TABLE db.pub2 (id INT)")
        self.cursor.execute("INSERT INTO db.pub2 VALUES (10)")

        cur = self.make_cursor(flush_threshold_bytes=1)
        other = self.make_cursor()
        try:
            cur.begin()
            cur.execute("INSERT INTO db.pub1 VALUES (2)")
            cur.execute("INSERT INTO db.pub2 VALUES (20)")

            orig_load = cur._txn._load_table

            def _racing_load(table_name, refresh=True):
                if table_name == "db.pub2" and not refresh:
                    # A third writer commits on top of pub1 after pub1 was published, before pub2 publishes
                    other.execute("INSERT INTO db.pub1 VALUES (99)")
                    raise RuntimeError("boom after concurrent commit on pub1")
                return orig_load(table_name, refresh)

            with patch.object(cur._txn, "_load_table", side_effect=_racing_load):
                with self.assertRaises(RuntimeError):
                    cur._txn.commit(refresh=True)

            cur.execute("SELECT id FROM db.pub1 ORDER BY id")
            self.assertEqual(cur.fetchall(), [(1,), (2,), (99,)])
            cur.execute("SELECT id FROM db.pub2 ORDER BY id")
            self.assertEqual(cur.fetchall(), [(10,)])
        finally:
            cur.close()
            other.close()

    def test_empty_table_spill_rollback_does_not_clobber_concurrent_commit(self):
        self.cursor.execute("CREATE TABLE db.emp_conc_rb (id INT)")
        cur1 = self.make_cursor(flush_threshold_bytes=1)
        cur2 = self.make_cursor()
        try:
            cur1.begin()
            cur1.execute("INSERT INTO db.emp_conc_rb VALUES (1)")
            cur2.execute("INSERT INTO db.emp_conc_rb VALUES (999)")
            cur1.rollback()

            cur2.execute("SELECT id FROM db.emp_conc_rb ORDER BY id")
            rows = [r[0] for r in cur2.fetchall()]
            self.assertIn(999, rows)
        finally:
            cur1.close()
            cur2.close()

    def test_normalize_staged_op_elides_and_simplifies_always_false(self):
        self.assertIsNone(
            _normalize_staged_op(
                StagedOperation(action=DMLOperation.TRUNCATE, table="db.t", overwrite_filter=AlwaysFalse())
            )
        )
        empty = pa.table({"id": pa.array([], type=pa.int32())})
        self.assertIsNone(
            _normalize_staged_op(
                StagedOperation(action=DMLOperation.OVERWRITE, table="db.t", data=empty, overwrite_filter=AlwaysFalse())
            )
        )
        non_empty = pa.table({"id": pa.array([1, 2], type=pa.int32())})
        simplified = _normalize_staged_op(
            StagedOperation(action=DMLOperation.OVERWRITE, table="db.t", data=non_empty, overwrite_filter=AlwaysFalse())
        )
        self.assertIsNotNone(simplified)
        self.assertEqual(simplified.action, DMLOperation.APPEND)
        self.assertEqual(simplified.data, non_empty)

    def test_empty_table_noop_flush_rollback_does_not_wipe_concurrent_commit(self):
        self.cursor.execute("CREATE TABLE db.emp_noop_rb (id INT, v STRING)")
        cur1 = self.make_cursor()
        cur2 = self.make_cursor()
        try:
            cur1.begin()
            cur1.execute("DELETE FROM db.emp_noop_rb WHERE id = 1")
            cur1.execute("SELECT * FROM db.emp_noop_rb")  # triggers flush_if_partial_ops on empty table

            # Concurrent session commits data to the previously empty table
            cur2.execute("INSERT INTO db.emp_noop_rb VALUES (42, 'committed_by_c2')")

            # Rolling back cur1 must NOT wipe cur2's committed rows
            cur1.rollback()
            cur2.execute("SELECT id, v FROM db.emp_noop_rb ORDER BY id")
            self.assertEqual(cur2.fetchall(), [(42, "committed_by_c2")])
        finally:
            cur1.close()
            cur2.close()

    def test_empty_table_noop_flush_commit_detects_concurrent_conflict(self):
        self.cursor.execute("CREATE TABLE db.emp_noop_cc (id INT, v STRING)")
        cur1 = self.make_cursor()
        cur2 = self.make_cursor()
        try:
            cur1.begin()
            cur1.execute("DELETE FROM db.emp_noop_cc WHERE id = 1")
            cur1.execute("SELECT * FROM db.emp_noop_cc")  # no-op flush on empty table

            cur2.execute("INSERT INTO db.emp_noop_cc VALUES (42, 'committed_by_c2')")
            cur1.execute("INSERT INTO db.emp_noop_cc VALUES (99, 'by_c1')")
            with self.assertRaises(RuntimeError):
                cur1.commit()
        finally:
            cur1.close()
            cur2.close()

    def test_failed_dml_in_explicit_transaction_does_not_leak_table_state_or_block_alter(self):
        self.cursor.execute("CREATE TABLE db.t_ok (id INT)")
        self.cursor.execute("CREATE TABLE db.t_untouched (id INT NOT NULL)")
        self.cursor.begin()
        try:
            self.cursor.execute("INSERT INTO db.t_ok VALUES (1)")
            with self.assertRaises(ValueError):
                self.cursor.execute("INSERT INTO db.t_untouched (nonexistent_col) VALUES (1)")
            self.assertFalse(self.cursor._txn.has_table("db.t_untouched"))
            self.cursor.execute("ALTER TABLE db.t_untouched ADD COLUMN extra STRING")
        finally:
            self.cursor.rollback()

    def test_multi_table_phase2_commit_failure_reverts_published_properties(self):
        self.cursor.execute(
            "CREATE TABLE db.p2_a (id INT) TBLPROPERTIES ('orig_k' = 'orig_v', 'drop_k' = 'bye')"
        )
        self.cursor.execute("INSERT INTO db.p2_a VALUES (1)")
        self.cursor.execute("CREATE TABLE db.p2_b (id INT)")
        self.cursor.execute("INSERT INTO db.p2_b VALUES (1)")

        cur1 = self.make_cursor()
        try:
            cur1.begin()
            cur1.execute(
                "CREATE OR REPLACE TABLE db.p2_a (id INT) TBLPROPERTIES ('orig_k' = 'new_v', 'added_k' = 'hi') "
                "AS SELECT 2 AS id"
            )
            cur1.execute("INSERT INTO db.p2_b VALUES (2)")

            real_load = cur1._txn._load_table
            b_loads = {"n": 0}

            def _failing_phase2_load(name, refresh=False):
                tbl = real_load(name, refresh)
                if "p2_b" in name:
                    b_loads["n"] += 1
                    if b_loads["n"] == 2:
                        raise RuntimeError("Simulated Phase 2 outage after p2_a published props")
                return tbl

            cur1._txn._load_table = _failing_phase2_load
            with self.assertRaises(RuntimeError):
                cur1.commit()
            cur1._txn._load_table = real_load

            p2_a = self.catalog.load_table("db.p2_a")
            self.assertEqual(p2_a.properties.get("orig_k"), "orig_v")
            self.assertEqual(p2_a.properties.get("drop_k"), "bye")
            self.assertNotIn("added_k", p2_a.properties)
            self.assertEqual(p2_a.scan().to_arrow()["id"].to_pylist(), [1])
        finally:
            cur1.close()

    def test_manifest_may_match_partitions_does_not_skip_manifest_with_omitted_bounds(self):
        part_type = StructType(NestedField(1000, "p_bucket", IntegerType(), required=False))
        manifest = SimpleNamespace(
            partition_spec_id=0,
            partitions=[
                SimpleNamespace(
                    contains_null=False,
                    contains_nan=None,
                    lower_bound=None,
                    upper_bound=None,
                )
            ],
        )
        self.assertTrue(
            WAPTransactionManager._manifest_may_match_partitions(manifest, part_type, [(2,)], 0)
        )

    def test_failed_multi_table_truncate_in_transaction_is_atomic(self):
        self.cursor.execute("CREATE TABLE db.t1 (id INT)")
        self.cursor.execute("INSERT INTO db.t1 VALUES (1), (2)")

        self.cursor.begin()
        with self.assertRaises(NoSuchTableError):
            self.cursor.execute("TRUNCATE TABLE db.t1, db.does_not_exist")
        self.cursor.commit()

        self.cursor.execute("SELECT id FROM db.t1 ORDER BY id")
        self.assertEqual(self.cursor.fetchall(), [(1,), (2,)])

    def test_dynamic_partition_overwrite_deletes_existing_nan_partition_files(self):
        schema = Schema(
            NestedField(1, "s", StringType(), required=False),
            NestedField(2, "f", DoubleType(), required=False),
        )
        spec = PartitionSpec(
            PartitionField(source_id=1, field_id=1000, transform=TruncateTransform(2), name="s_trunc"),
            PartitionField(source_id=2, field_id=1001, transform=IdentityTransform(), name="f"),
        )
        old_file = SimpleNamespace(
            content=DataFileContent.DATA,
            spec_id=0,
            partition=Record("aa", float("nan")),
        )
        new_file = SimpleNamespace(
            content=DataFileContent.DATA,
            spec_id=0,
            partition=Record("aa", float("nan")),
        )
        manifest = SimpleNamespace(
            content=ManifestContent.DATA,
            partition_spec_id=0,
            partitions=[
                SimpleNamespace(contains_null=False, contains_nan=False, lower_bound=b"aa", upper_bound=b"aa"),
                SimpleNamespace(contains_null=False, contains_nan=True, lower_bound=None, upper_bound=None),
            ],
            fetch_manifest_entry=lambda io, discard_deleted=True: [SimpleNamespace(data_file=old_file)],
        )
        snap = SimpleNamespace(manifests=lambda io: [manifest])

        deleted_files = []
        appended_files = []

        class _OverwriteCtx:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                return False

            def delete_data_file(self, f):
                deleted_files.append(f)

            def append_data_file(self, f):
                appended_files.append(f)

        tx = SimpleNamespace(
            table_metadata=SimpleNamespace(
                schema=lambda: schema,
                spec=lambda: spec,
                default_spec_id=0,
                format_version=2,
                snapshot_by_name=lambda branch: snap,
            ),
            update_snapshot=lambda **kwargs: SimpleNamespace(overwrite=lambda **ow_kwargs: _OverwriteCtx()),
        )
        iceberg_tbl = SimpleNamespace(io=None)
        df = pa.table({"s": pa.array(["aaa"], type=pa.string()), "f": pa.array([float("nan")], type=pa.float64())})

        with patch("engines.iceberg.transaction._dataframe_to_data_files", return_value=[new_file]):
            WAPTransactionManager._apply_dynamic_partition_overwrite(tx, iceberg_tbl, df, branch=None)

        self.assertEqual(deleted_files, [old_file])
        self.assertEqual(appended_files, [new_file])

    def test_dynamic_partition_overwrite_on_nested_struct_identity_partition(self):
        schema = Schema(
            NestedField(1, "id", IntegerType(), required=False),
            NestedField(2, "s", StructType(NestedField(3, "p", StringType(), required=False)), required=False),
        )
        spec = PartitionSpec(PartitionField(source_id=3, field_id=1000, transform=IdentityTransform(), name="s_p"))
        self.catalog.create_table("db.t", schema, partition_spec=spec)

        cur = self.make_cursor(partition_overwrite_mode="dynamic")
        try:
            cur.execute("INSERT INTO db.t VALUES (1, STRUCT('a' AS p)), (2, STRUCT('b' AS p))")
            cur.execute("INSERT OVERWRITE db.t VALUES (10, STRUCT('a' AS p))")
            cur.execute("SELECT id FROM db.t ORDER BY id")
            self.assertEqual(cur.fetchall(), [(2,), (10,)])
        finally:
            cur.close()

    def test_stage_flush_failure_preserves_prior_op_data_buffer(self):
        self.cursor.execute("CREATE TABLE db.p_stage (id INT, p STRING) PARTITIONED BY (p)")
        self.cursor.execute("INSERT INTO db.p_stage VALUES (1, 'a')")

        txn = WAPTransactionManager(
            load_table=lambda name, refresh=False: self.catalog.load_table(name),
            flush_threshold_bytes=1024 * 1024,
        )
        txn.begin()
        tbl = self.catalog.load_table("db.p_stage")
        txn.ensure_table("db.p_stage", tbl)

        buf = SpillableArrowBuffer(threshold_bytes=1)
        buf.append(pa.table({"id": pa.array([2], type=pa.int32()), "p": pa.array(["a"], type=pa.string())}))
        buf.finalize()
        try:
            op1 = StagedOperation(action=DMLOperation.DYNAMIC_OVERWRITE, table="db.p_stage", data_buffer=buf)
            txn.stage("db.p_stage", op1)
            txn.flush_threshold_bytes = 0
            with patch.object(txn, "flush_table", side_effect=RuntimeError("simulated flush failure")):
                with self.assertRaisesRegex(RuntimeError, "simulated flush failure"):
                    txn.stage(
                        "db.p_stage",
                        StagedOperation(action=DMLOperation.TRUNCATE, table="db.p_stage", overwrite_filter=ALWAYS_TRUE),
                    )
            state = txn.get_state("db.p_stage")
            self.assertEqual(len(state.ops_queue), 1)
            self.assertIsNotNone(state.ops_queue[0].data_buffer)
            self.assertEqual(state.ops_queue[0].data_buffer.to_table().num_rows, 1)
        finally:
            buf.close()

    def test_drop_and_restore_table_state_close_spilled_buffers(self):
        self.cursor.execute("CREATE TABLE db.t_leak (id INT, p STRING) PARTITIONED BY (p)")
        tbl = self.catalog.load_table("db.t_leak")

        with self.subTest("drop_table_state"):
            txn = WAPTransactionManager(
                load_table=lambda name, refresh=False: self.catalog.load_table(name),
                flush_threshold_bytes=1024 * 1024,
            )
            txn.begin()
            txn.ensure_table("db.t_leak", tbl)
            buf1 = SpillableArrowBuffer(threshold_bytes=1)
            buf1.append(pa.table({"id": pa.array([1], type=pa.int32()), "p": pa.array(["a"], type=pa.string())}))
            buf1.finalize()
            dir1 = buf1._tmp_dir.name
            self.assertTrue(os.path.isdir(dir1))
            try:
                txn.stage("db.t_leak", StagedOperation(action=DMLOperation.DYNAMIC_OVERWRITE, table="db.t_leak", data_buffer=buf1))
                txn.drop_table_state("db.t_leak")
                self.assertFalse(os.path.exists(dir1))
            finally:
                buf1.close()
                shutil.rmtree(dir1, ignore_errors=True)

        with self.subTest("restore_table_state"):
            txn2 = WAPTransactionManager(
                load_table=lambda name, refresh=False: self.catalog.load_table(name),
                flush_threshold_bytes=1024 * 1024,
            )
            txn2.begin()
            txn2.ensure_table("db.t_leak", tbl)
            savepoint = txn2.snapshot_table_state("db.t_leak")
            buf2 = SpillableArrowBuffer(threshold_bytes=1)
            buf2.append(pa.table({"id": pa.array([2], type=pa.int32()), "p": pa.array(["b"], type=pa.string())}))
            buf2.finalize()
            dir2 = buf2._tmp_dir.name
            self.assertTrue(os.path.isdir(dir2))
            try:
                txn2.stage("db.t_leak", StagedOperation(action=DMLOperation.DYNAMIC_OVERWRITE, table="db.t_leak", data_buffer=buf2))
                txn2.restore_table_state("db.t_leak", savepoint)
                self.assertFalse(os.path.exists(dir2))
            finally:
                buf2.close()
                shutil.rmtree(dir2, ignore_errors=True)

    def test_staged_append_and_overwrite_with_data_buffer_are_not_silently_dropped(self):
        with self.subTest("append_with_data_buffer"):
            self.cursor.execute("CREATE TABLE db.buf_app (id INT, val STRING)")
            buf = SpillableArrowBuffer(threshold_bytes=1)
            tmp_dir = None
            try:
                buf.append(_pa_rows([1, 2, 3]))
                if buf._tmp_dir is not None:
                    tmp_dir = buf._tmp_dir.name
                self.cursor.begin()
                self.cursor._txn.ensure_table("db.buf_app", self.cursor._query.load_table("db.buf_app"))
                self.cursor._txn.stage(
                    "db.buf_app",
                    StagedOperation(action=DMLOperation.APPEND, table="db.buf_app", data_buffer=buf),
                )
                self.cursor.commit()
                self.cursor.execute("SELECT id, val FROM db.buf_app ORDER BY id")
                self.assertEqual(self.cursor.fetchall(), [(1, "v1"), (2, "v2"), (3, "v3")])
            finally:
                if self.cursor._txn.is_active:
                    self.cursor.rollback()
                buf.close()
                if tmp_dir:
                    shutil.rmtree(tmp_dir, ignore_errors=True)

        with self.subTest("overwrite_with_data_buffer"):
            self.cursor.execute("CREATE TABLE db.buf_ow (id INT, val STRING)")
            self.cursor.execute("INSERT INTO db.buf_ow VALUES (99, 'old')")
            buf = SpillableArrowBuffer(threshold_bytes=1)
            tmp_dir = None
            try:
                buf.append(_pa_rows([1, 2]))
                if buf._tmp_dir is not None:
                    tmp_dir = buf._tmp_dir.name
                self.cursor.begin()
                self.cursor._txn.ensure_table("db.buf_ow", self.cursor._query.load_table("db.buf_ow"))
                self.cursor._txn.stage(
                    "db.buf_ow",
                    StagedOperation(action=DMLOperation.OVERWRITE, table="db.buf_ow", data_buffer=buf),
                )
                self.cursor.commit()
                self.cursor.execute("SELECT id, val FROM db.buf_ow ORDER BY id")
                self.assertEqual(self.cursor.fetchall(), [(1, "v1"), (2, "v2")])
            finally:
                if self.cursor._txn.is_active:
                    self.cursor.rollback()
                buf.close()
                if tmp_dir:
                    shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_restore_table_state_none_savepoint_reverts_flushed_writes_and_removes_wap_branch(self):
        with self.subTest("empty_table_flushed_to_main_reverted"):
            self.cursor.execute("CREATE TABLE db.sp_none_empty (id INT, val STRING)")
            cur = self.make_cursor(flush_threshold_bytes=1)
            try:
                cur.begin()
                sp = cur._txn.snapshot_table_state("db.sp_none_empty")
                self.assertIsNone(sp)
                cur._txn.ensure_table("db.sp_none_empty", cur._query.load_table("db.sp_none_empty"))
                cur._txn.stage(
                    "db.sp_none_empty",
                    StagedOperation(action=DMLOperation.APPEND, table="db.sp_none_empty", data=_pa_rows([42])),
                )
                cur._txn.restore_table_state("db.sp_none_empty", sp)
                cur.rollback()
                self.cursor.execute("SELECT id, val FROM db.sp_none_empty")
                self.assertEqual(self.cursor.fetchall(), [])
            finally:
                cur.close()

        with self.subTest("non_empty_table_orphaned_wap_branch_removed"):
            self.cursor.execute("CREATE TABLE db.sp_none_nonempty (id INT, val STRING)")
            self.cursor.execute("INSERT INTO db.sp_none_nonempty VALUES (1, 'init')")
            cur = self.make_cursor(flush_threshold_bytes=1)
            try:
                cur.begin()
                txn_id = cur._txn.txn_id
                sp = cur._txn.snapshot_table_state("db.sp_none_nonempty")
                self.assertIsNone(sp)
                cur._txn.ensure_table("db.sp_none_nonempty", cur._query.load_table("db.sp_none_nonempty"))
                cur._txn.stage(
                    "db.sp_none_nonempty",
                    StagedOperation(action=DMLOperation.APPEND, table="db.sp_none_nonempty", data=_pa_rows([2])),
                )
                cur._txn.restore_table_state("db.sp_none_nonempty", sp)
                tbl = self.catalog.load_table("db.sp_none_nonempty")
                self.assertIsNone(tbl.metadata.snapshot_by_name(txn_id))
            finally:
                if cur._txn.is_active:
                    cur.rollback()
                cur.close()

    def test_ryow_reads_uncommitted_append_and_overwrite_staged_in_data_buffer(self):
        with self.subTest("append_data_buffer_ryow"):
            self.cursor.execute("CREATE TABLE db.ryow_buf_app (id INT, val STRING)")
            self.cursor.execute("INSERT INTO db.ryow_buf_app VALUES (1, 'v1')")
            buf = SpillableArrowBuffer(threshold_bytes=1024 * 1024)
            try:
                buf.append(_pa_rows([2, 3]))
                buf.finalize()
                self.cursor.begin()
                tbl = self.cursor._query.load_table("db.ryow_buf_app")
                self.cursor._txn.ensure_table("db.ryow_buf_app", tbl)
                self.cursor._txn.stage(
                    "db.ryow_buf_app",
                    StagedOperation(action=DMLOperation.APPEND, table="db.ryow_buf_app", data_buffer=buf),
                )
                self.cursor.execute("SELECT id FROM db.ryow_buf_app ORDER BY id")
                self.assertEqual(self.cursor.fetchall(), [(1,), (2,), (3,)])
                self.cursor.execute("SELECT COUNT(*) FROM db.ryow_buf_app")
                self.assertEqual(self.cursor.fetchall(), [(3,)])
            finally:
                if self.cursor._txn.is_active:
                    self.cursor.rollback()
                buf.close()

        with self.subTest("overwrite_data_buffer_ryow"):
            self.cursor.execute("CREATE TABLE db.ryow_buf_ow (id INT, val STRING)")
            self.cursor.execute("INSERT INTO db.ryow_buf_ow VALUES (99, 'old')")
            buf = SpillableArrowBuffer(threshold_bytes=1024 * 1024)
            try:
                buf.append(_pa_rows([1, 2]))
                buf.finalize()
                self.cursor.begin()
                tbl = self.cursor._query.load_table("db.ryow_buf_ow")
                self.cursor._txn.ensure_table("db.ryow_buf_ow", tbl)
                self.cursor._txn.stage(
                    "db.ryow_buf_ow",
                    StagedOperation(action=DMLOperation.OVERWRITE, table="db.ryow_buf_ow", data_buffer=buf),
                )
                self.cursor.execute("SELECT id FROM db.ryow_buf_ow ORDER BY id")
                self.assertEqual(self.cursor.fetchall(), [(1,), (2,)])
            finally:
                if self.cursor._txn.is_active:
                    self.cursor.rollback()
                buf.close()

    def test_restore_table_state_preserves_displaced_data_buffer_from_savepoint(self):
        self.cursor.execute("CREATE TABLE db.sp_disp (id INT, p STRING) PARTITIONED BY (p)")
        tbl = self.catalog.load_table("db.sp_disp")

        txn = WAPTransactionManager(
            load_table=lambda name, refresh=False: self.catalog.load_table(name),
            flush_threshold_bytes=1024 * 1024,
        )
        txn.begin()
        txn.ensure_table("db.sp_disp", tbl)

        buf = SpillableArrowBuffer(threshold_bytes=1)
        tmp_dir = None
        try:
            buf.append(pa.table({"id": pa.array([1], type=pa.int32()), "p": pa.array(["a"], type=pa.string())}))
            buf.finalize()
            if buf._tmp_dir is not None:
                tmp_dir = buf._tmp_dir.name
            txn.stage(
                "db.sp_disp",
                StagedOperation(action=DMLOperation.DYNAMIC_OVERWRITE, table="db.sp_disp", data_buffer=buf),
            )
            sp = txn.snapshot_table_state("db.sp_disp")
            txn.stage(
                "db.sp_disp",
                StagedOperation(action=DMLOperation.TRUNCATE, table="db.sp_disp", overwrite_filter=ALWAYS_TRUE),
            )
            txn.restore_table_state("db.sp_disp", sp)
            restored_state = txn.get_state("db.sp_disp")
            self.assertEqual(restored_state.ops_queue[0].data_buffer.to_table().num_rows, 1)
        finally:
            buf.close()
            if tmp_dir:
                shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_manifest_may_match_partitions_prunes_all_null_and_uses_sorted_single_col_bounds(self):
        part_type = StructType(NestedField(1000, "p_id", IntegerType(), required=False))
        all_null_manifest = SimpleNamespace(
            partition_spec_id=0,
            partitions=[
                SimpleNamespace(
                    contains_null=True,
                    contains_nan=False,
                    lower_bound=None,
                    upper_bound=None,
                )
            ],
        )
        self.assertFalse(
            WAPTransactionManager._manifest_may_match_partitions(all_null_manifest, part_type, [(5,)], 0)
        )
        self.assertTrue(
            WAPTransactionManager._manifest_may_match_partitions(all_null_manifest, part_type, [(None,)], 0)
        )

        ranged_manifest = SimpleNamespace(
            partition_spec_id=0,
            partitions=[
                SimpleNamespace(
                    contains_null=False,
                    contains_nan=False,
                    lower_bound=to_bytes(IntegerType(), 10),
                    upper_bound=to_bytes(IntegerType(), 20),
                )
            ],
        )
        self.assertFalse(
            WAPTransactionManager._manifest_may_match_partitions(ranged_manifest, part_type, [(1,), (9,), (21,)], 0)
        )
        self.assertTrue(
            WAPTransactionManager._manifest_may_match_partitions(ranged_manifest, part_type, [(1,), (15,), (99,)], 0)
        )

    def test_stage_flush_failure_restores_deferred_close_buffers(self):
        self.cursor.execute("CREATE TABLE db.txn_stage_disp (id INT)")
        self.cursor.execute("INSERT INTO db.txn_stage_disp VALUES (1)")
        tbl = self.catalog.load_table("db.txn_stage_disp")

        txn = WAPTransactionManager(
            load_table=lambda name, refresh=False: self.catalog.load_table(name),
            flush_threshold_bytes=100,
        )
        txn.begin()
        st = txn.ensure_table("db.txn_stage_disp", tbl)
        buf1 = SpillableArrowBuffer(1024)
        try:
            buf1.append(pa.table({"id": pa.array([10], type=pa.int32())}))
            txn.stage("db.txn_stage_disp", StagedOperation(action=DMLOperation.APPEND, table="db.txn_stage_disp", data_buffer=buf1))

            # Advance main concurrently so the next auto-flush fails with a conflict error
            self.cursor.execute("INSERT INTO db.txn_stage_disp VALUES (2)")
            big_tbl = pa.table({"id": pa.array(list(range(100)), type=pa.int32())})
            with self.assertRaises(RuntimeError):
                txn.stage(
                    "db.txn_stage_disp",
                    StagedOperation(
                        action=DMLOperation.OVERWRITE,
                        table="db.txn_stage_disp",
                        data=big_tbl,
                        overwrite_filter=ALWAYS_TRUE,
                    ),
                )

            self.assertTrue(any(op.data_buffer is buf1 for op in st.ops_queue))
            self.assertNotIn(buf1, st.deferred_close_buffers)
        finally:
            txn.rollback()
            buf1.close()

    def test_dynamic_partition_overwrite_uuid_column_replaces_existing_partition_without_duplication(self):
        self.cursor.execute("CREATE TABLE db.uuid_dyn_tx (id INT, u UUID) PARTITIONED BY (u)")
        tbl = self.catalog.load_table("db.uuid_dyn_tx")
        u1 = uuid.UUID("11111111-1111-1111-1111-111111111111").bytes
        u2 = uuid.UUID("22222222-2222-2222-2222-222222222222").bytes
        tbl.append(pa.table({"id": pa.array([1, 2], type=pa.int32()), "u": pa.array([u1, u2], type=pa.binary(16))}))

        txn = WAPTransactionManager(
            load_table=lambda name, refresh=False: self.catalog.load_table(name),
            flush_threshold_bytes=128 * 1024 * 1024,
        )
        txn.begin()
        txn.ensure_table("db.uuid_dyn_tx", self.catalog.load_table("db.uuid_dyn_tx"))
        txn.stage(
            "db.uuid_dyn_tx",
            StagedOperation(
                action=DMLOperation.DYNAMIC_OVERWRITE,
                table="db.uuid_dyn_tx",
                data=pa.table({"id": pa.array([10], type=pa.int32()), "u": pa.array([u1], type=pa.binary(16))}),
            ),
        )
        txn.commit(refresh=True)
        rows = sorted(self.catalog.load_table("db.uuid_dyn_tx").scan().to_arrow()["id"].to_pylist())
        self.assertEqual(rows, [2, 10])

    def test_multi_table_commit_detects_concurrent_conflict_on_properties_only_table(self):
        self.cursor.execute("CREATE TABLE db.p_a_tx (id INT)")
        self.cursor.execute("CREATE TABLE db.p_b_tx (id INT)")
        self.cursor.begin()
        try:
            self.cursor.execute("INSERT INTO db.p_a_tx VALUES (1)")
            self.cursor._txn.ensure_table("db.p_b_tx", self.catalog.load_table("db.p_b_tx"))
            self.cursor._txn.stage_property_updates("db.p_b_tx", {"k": "v"}, [])

            other = self.make_cursor()
            try:
                other.execute("INSERT INTO db.p_b_tx VALUES (99)")
            finally:
                other.close()

            with self.assertRaises(RuntimeError):
                self.cursor.commit()
        finally:
            if self.cursor._txn.is_active:
                self.cursor.rollback()


if __name__ == "__main__":
    unittest.main()
