"""Unit tests for ``HadoopCatalog``."""

from __future__ import annotations

import os
import pickle
import shutil
import tempfile
import threading
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import MagicMock, patch

import pyarrow as pa
from pyiceberg.exceptions import (
    CommitFailedException,
    NamespaceAlreadyExistsError,
    NamespaceNotEmptyError,
    NoSuchNamespaceError,
    NoSuchTableError,
    NoSuchViewError,
    TableAlreadyExistsError,
    ValidationException,
)
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.table import TableProperties
from pyiceberg.table.sorting import NullOrder, SortDirection, SortField, SortOrder
from pyiceberg.table.statistics import StatisticsFile
from pyiceberg.table.update import (
    AssertTableUUID,
    SetLocationUpdate,
    SetPropertiesUpdate,
    SetStatisticsUpdate,
)
from pyiceberg.transforms import BucketTransform, IdentityTransform
from pyiceberg.types import IntegerType, LongType, NestedField, StringType

from engines.iceberg.catalog.hadoop import (
    HadoopCatalog,
    HadoopFileSystem,
    InMemoryLockManager,
    LockManager,
    MetadataCodec,
)
from engines.iceberg.catalog.hadoop.filesystem import join_uri, strip_scheme


BASE_SCHEMA = Schema(
    NestedField(1, "id", IntegerType(), required=True, doc="unique ID"),
    NestedField(2, "data", StringType(), required=True),
)

SIMPLE_SCHEMA = Schema(NestedField(1, "id", IntegerType(), required=True))

BUCKET_SPEC = PartitionSpec(
    PartitionField(source_id=2, field_id=1000, transform=BucketTransform(16), name="data_bucket")
)


class _AlwaysFailLockManager(LockManager):
    def initialize(self, properties) -> None:
        pass

    def acquire(self, entity_id: str, owner_id: str) -> bool:
        return False

    def release(self, entity_id: str, owner_id: str) -> bool:
        return False


class _RecordingLockManager(InMemoryLockManager):
    def __init__(self) -> None:
        super().__init__({"lock.acquire-timeout-ms": "200", "lock.acquire-interval-ms": "10"})
        self.acquired: list[tuple[str, str]] = []
        self.released: list[tuple[str, str]] = []

    def acquire(self, entity_id: str, owner_id: str) -> bool:
        ok = super().acquire(entity_id, owner_id)
        if ok:
            self.acquired.append((entity_id, owner_id))
        return ok

    def release(self, entity_id: str, owner_id: str) -> bool:
        ok = super().release(entity_id, owner_id)
        if ok:
            self.released.append((entity_id, owner_id))
        return ok


class TestHadoopCatalog(unittest.TestCase):

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="lumigen_hadoop_test_")
        self.warehouse_path = Path(self.tmpdir) / "warehouse"
        self.warehouse_uri = str(self.warehouse_path)
        self.catalog = HadoopCatalog("hadoop", warehouse=self.warehouse_uri)

    def tearDown(self) -> None:
        self.catalog.close()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_init_requires_non_empty_warehouse(self):
        for bad in ("", "   ", None):
            with self.assertRaises(ValueError):
                HadoopCatalog("bad", warehouse=bad)  # type: ignore[arg-type]

    def test_list_namespaces_empty_uninitialized_root_and_missing_non_empty(self):
        self.assertEqual(self.catalog.list_namespaces(), [])
        with self.assertRaises(NoSuchNamespaceError):
            self.catalog.list_namespaces("missing")
        with self.assertRaises(ValueError):
            self.catalog.list_tables(())

    def test_create_and_drop_table_without_namespace(self):
        tbl = self.catalog.create_table(("tbl",), BASE_SCHEMA)
        self.assertEqual(tbl.name(), ("tbl",))
        self.assertTrue(self.catalog.table_exists(("tbl",)))
        table_dir = self.warehouse_path / "tbl"
        self.assertTrue(table_dir.is_dir())
        self.assertTrue((table_dir / "metadata" / "v1.metadata.json").is_file())
        self.assertEqual((table_dir / "metadata" / "version-hint.text").read_text().strip(), "1")

        self.catalog.drop_table(("tbl",))
        self.assertFalse(table_dir.exists())
        self.assertFalse(self.catalog.table_exists(("tbl",)))

    def test_create_table_multilevel_and_sort_order_and_props(self):
        ident = ("db", "ns1", "ns2", "tbl")
        sort_order = SortOrder(
            SortField(source_id=1, transform=IdentityTransform(), direction=SortDirection.ASC, null_order=NullOrder.NULLS_FIRST)
        )
        tbl = self.catalog.create_table(
            ident,
            BASE_SCHEMA,
            partition_spec=BUCKET_SPEC,
            sort_order=sort_order,
            properties={"key1": "value1", "format-version": "2"},
        )
        self.assertEqual(tbl.metadata.format_version, 2)
        self.assertEqual(len(tbl.spec().fields), 1)
        self.assertEqual(len(tbl.sort_order().fields), 1)
        self.assertEqual(tbl.sort_order().fields[0].direction, SortDirection.ASC)
        self.assertEqual(tbl.sort_order().fields[0].null_order, NullOrder.NULLS_FIRST)
        self.assertEqual(tbl.properties["key1"], "value1")

        # Duplicate create fails
        with self.assertRaises(TableAlreadyExistsError):
            self.catalog.create_table(ident, BASE_SCHEMA)

    def test_table_props_default_and_override_precedence(self):
        with HadoopCatalog(
            "hadoop",
            warehouse=self.warehouse_uri,
            **{
                "table-default.key1": "catalog-default-key1",
                "table-default.key2": "catalog-default-key2",
                "table-default.key3": "catalog-default-key3",
                "table-override.key3": "catalog-override-key3",
                "table-override.key4": "catalog-override-key4",
            },
        ) as cat:
            tbl = cat.create_table(
                "db.props_tbl",
                BASE_SCHEMA,
                properties={"key2": "table-key2", "key3": "table-key3", "key5": "table-key5"},
            )
            self.assertEqual(tbl.properties["key1"], "catalog-default-key1")
            self.assertEqual(tbl.properties["key2"], "table-key2")
            self.assertEqual(tbl.properties["key3"], "catalog-override-key3")
            self.assertEqual(tbl.properties["key4"], "catalog-override-key4")
            self.assertEqual(tbl.properties["key5"], "table-key5")

    def test_create_table_rejects_mismatched_custom_location_and_metadata_path(self):
        ident = ("db", "tbl")
        default_loc = self.catalog.default_warehouse_location(ident)
        with self.assertRaises(ValueError):
            self.catalog.create_table(ident, BASE_SCHEMA, location=f"{self.warehouse_uri}/other")
        with self.assertRaises(ValueError):
            self.catalog.create_table_transaction(ident, BASE_SCHEMA, location=f"{self.warehouse_uri}/other")
        with self.assertRaises(ValueError):
            self.catalog.create_table(ident, BASE_SCHEMA, properties={TableProperties.WRITE_METADATA_PATH: f"{self.warehouse_uri}/meta"})

        # Exact matching location (with trailing slash) succeeds
        tbl = self.catalog.create_table(ident, BASE_SCHEMA, location=default_loc + "/")
        self.assertEqual(tbl.location().rstrip("/"), default_loc.rstrip("/"))

    def test_create_table_transaction_and_format_version_conversion(self):
        pa_schema = pa.schema([("id", pa.int64()), ("name", pa.string())])
        txn = self.catalog.create_table_transaction(
            "db.txn_tbl",
            pa_schema,
            properties={"format-version": "1", "k": "v"},
        )
        tbl = txn.commit_transaction()
        self.assertEqual(tbl.metadata.format_version, 1)
        loaded = self.catalog.load_table("db.txn_tbl")
        self.assertEqual(loaded.properties["k"], "v")

        # Duplicate create_table_transaction fails upfront
        with self.assertRaises(TableAlreadyExistsError):
            self.catalog.create_table_transaction("db.txn_tbl", BASE_SCHEMA)

    def test_table_named_metadata_classification(self):
        # Directly mirrors TestHadoopCatalog.testListTables / testListNamespace
        for ident in [
            ("db", "tbl1"),
            ("db", "tbl2"),
            ("db", "ns1", "tbl3"),
            ("db", "ns1", "ns2", "metadata"),
            ("db", "ns2", "ns3", "tbl2"),
            ("db", "ns3", "tbl4"),
            ("db", "metadata"),
            ("db2", "metadata"),
        ]:
            self.catalog.create_table(ident, BASE_SCHEMA)

        tbls_db = set(self.catalog.list_tables("db"))
        self.assertEqual(tbls_db, {("db", "tbl1"), ("db", "tbl2"), ("db", "metadata")})

        tbls_ns1 = set(self.catalog.list_tables("db.ns1"))
        self.assertEqual(tbls_ns1, {("db", "ns1", "tbl3")})

        ns_root = set(self.catalog.list_namespaces())
        self.assertEqual(ns_root, {("db",), ("db2",)})

        ns_db = set(self.catalog.list_namespaces("db"))
        self.assertEqual(ns_db, {("db", "ns1"), ("db", "ns2"), ("db", "ns3")})

        self.assertTrue(self.catalog.namespace_exists("db"))
        self.assertTrue(self.catalog.namespace_exists("db.ns1.ns2"))
        self.assertFalse(self.catalog.namespace_exists("db.metadata"))
        self.assertFalse(self.catalog.namespace_exists(()))
        self.assertFalse(self.catalog.namespace_exists("db.nonexistent"))

        props = self.catalog.load_namespace_properties("db")
        self.assertEqual(props, {"location": join_uri(self.warehouse_uri, "db")})

        with self.assertRaises(NoSuchNamespaceError):
            self.catalog.load_namespace_properties("db.missing")

    def test_namespace_crud_and_properties_rejected(self):
        with self.assertRaises(NotImplementedError):
            self.catalog.create_namespace("db_meta", properties={"owner": "me"})

        self.catalog.create_namespace("db.ns1.ns2")
        self.assertTrue(self.catalog.namespace_exists("db.ns1.ns2"))

        with self.assertRaises(NamespaceAlreadyExistsError):
            self.catalog.create_namespace("db.ns1.ns2")

        with self.assertRaises(NotImplementedError):
            self.catalog.update_namespace_properties("db.ns1.ns2", updates={"a": "b"})

        with self.assertRaises(NamespaceNotEmptyError):
            self.catalog.drop_namespace("db")

        self.catalog.drop_namespace("db.ns1.ns2")
        self.catalog.drop_namespace("db.ns1")
        self.catalog.drop_namespace("db")
        self.assertFalse(self.catalog.namespace_exists("db"))

        with self.assertRaises(NoSuchNamespaceError):
            self.catalog.drop_namespace("db")
        with self.assertRaises(NoSuchNamespaceError):
            self.catalog.drop_namespace(())

    def test_create_namespace_colliding_with_table_raises(self):
        self.catalog.create_table("db.tbl", BASE_SCHEMA)
        with self.assertRaises(NamespaceAlreadyExistsError):
            self.catalog.create_namespace("db.tbl")

    def test_rename_table_raises_not_implemented(self):
        self.catalog.create_table("db.tbl1", BASE_SCHEMA)
        with self.assertRaisesRegex(NotImplementedError, "Cannot rename Hadoop tables"):
            self.catalog.rename_table("db.tbl1", "db.tbl2")

    def test_drop_non_iceberg_directory_refused(self):
        non_iceberg = self.warehouse_path / "db" / "plain_dir"
        non_iceberg.mkdir(parents=True)
        with self.assertRaises(NoSuchTableError):
            self.catalog.drop_table("db.plain_dir")
        self.assertTrue(non_iceberg.is_dir())

    def test_invalid_identifiers_rejected(self):
        for bad in ("", "db..tbl", "db/../other", "db/tbl", ("db", " ")):
            with self.assertRaises(ValueError):
                self.catalog.create_table(bad, BASE_SCHEMA)
            self.assertFalse(self.catalog.table_exists(bad))

    def test_version_hint_stale_empty_corrupt_deleted_and_missing_metadata(self):
        tbl = self.catalog.create_table("db.vh_tbl", BASE_SCHEMA)
        meta_dir = self.warehouse_path / "db" / "vh_tbl" / "metadata"
        hint = meta_dir / "version-hint.text"

        with tbl.update_schema() as u:
            u.add_column("c2", StringType())
        with tbl.update_schema() as u:
            u.add_column("c3", LongType())

        ops = self.catalog.new_table_ops("db.vh_tbl")
        # Stale hint (1) must forward-scan to v3
        hint.write_text("1")
        self.assertEqual(ops.find_version(), 1)
        reloaded = self.catalog.load_table("db.vh_tbl")
        self.assertIn("c3", reloaded.schema().column_names)

        # Empty hint recovers max version (3)
        hint.write_text("")
        self.assertEqual(self.catalog.new_table_ops("db.vh_tbl").find_version(), 3)

        # Corrupt hint recovers max version (3)
        hint.write_text("not-an-int")
        self.assertEqual(self.catalog.new_table_ops("db.vh_tbl").find_version(), 3)

        # Deleted hint + missing v1 still recovers v3
        hint.unlink()
        (meta_dir / "v1.metadata.json").unlink()
        self.assertEqual(self.catalog.new_table_ops("db.vh_tbl").find_version(), 3)
        self.assertIn("c3", self.catalog.load_table("db.vh_tbl").schema().column_names)

        # Hinted v3 deleted -> ValidationException
        hint.write_text("3")
        (meta_dir / "v3.metadata.json").unlink()
        with self.assertRaises(ValidationException):
            self.catalog.load_table("db.vh_tbl")

        # All metadata files removed -> find_version returns 0 and load_table raises NoSuchTableError
        hint.unlink()
        (meta_dir / "v2.metadata.json").unlink()
        self.assertEqual(self.catalog.new_table_ops("db.vh_tbl").find_version(), 0)
        with self.assertRaises(NoSuchTableError):
            self.catalog.load_table("db.vh_tbl")

    def test_gzip_and_legacy_gzip_metadata(self):
        tbl = self.catalog.create_table(
            "db.gz_tbl",
            BASE_SCHEMA,
            properties={TableProperties.METADATA_COMPRESSION if hasattr(TableProperties, "METADATA_COMPRESSION") else "write.metadata.compression-codec": "gzip"},
        )
        meta_dir = self.warehouse_path / "db" / "gz_tbl" / "metadata"
        self.assertTrue((meta_dir / "v1.gz.metadata.json").is_file())

        with tbl.update_schema() as u:
            u.add_column("extra", StringType())
        self.assertTrue((meta_dir / "v2.gz.metadata.json").is_file())

        reloaded = self.catalog.load_table("db.gz_tbl")
        self.assertIn("extra", reloaded.schema().column_names)

        # Convert to legacy .metadata.json.gz extensions
        for name in ("v1.gz.metadata.json", "v2.gz.metadata.json"):
            old_name = name.replace(".gz.metadata.json", ".metadata.json.gz")
            (meta_dir / name).rename(meta_dir / old_name)

        legacy_loaded = self.catalog.load_table("db.gz_tbl")
        self.assertIn("extra", legacy_loaded.schema().column_names)
        self.assertTrue(legacy_loaded.metadata_location.endswith("v2.metadata.json.gz"))

        # Verify invalid codec raises
        with self.assertRaises(ValueError):
            MetadataCodec.from_name("zstd")

    def test_commit_conflict_preexisting_version_and_cleanup(self):
        tbl = self.catalog.create_table("db.fail_tbl", BASE_SCHEMA)
        ops = self.catalog.new_table_ops("db.fail_tbl")
        current = ops.refresh()
        meta_dir = self.warehouse_path / "db" / "fail_tbl" / "metadata"
        (meta_dir / "v2.metadata.json").write_text("{}")

        updated = current.model_copy(update={"last_column_id": 99})
        with self.assertRaisesRegex(CommitFailedException, "Version 2 already exists"):
            ops.commit(current, updated)

        # No leftover temp files
        names = sorted(p.name for p in meta_dir.glob("*.metadata.json"))
        self.assertEqual(names, ["v1.metadata.json", "v2.metadata.json"])

    def test_stale_table_handle_conflict_and_noop_commit(self):
        t1 = self.catalog.create_table("db.stale_tbl", BASE_SCHEMA)
        t2 = self.catalog.load_table("db.stale_tbl")

        # No-op commit does not create v2
        resp = self.catalog.commit_table(t1, (), ())
        self.assertEqual(resp.metadata_location, t1.metadata_location)
        meta_dir = self.warehouse_path / "db" / "stale_tbl" / "metadata"
        self.assertFalse((meta_dir / "v2.metadata.json").exists())

        with t1.update_schema() as u:
            u.add_column("n", IntegerType())

        with self.assertRaises(CommitFailedException):
            self.catalog.commit_table(
                t2,
                (AssertTableUUID(uuid=uuid.uuid4()),),
                (SetPropertiesUpdate(updates={"a": "b"}),),
            )

        with self.assertRaises(CommitFailedException):
            with t2.update_schema() as u:
                u.add_column("m", IntegerType())

    def test_commit_rejects_relocation_and_metadata_path(self):
        tbl = self.catalog.create_table("db.reloc_tbl", BASE_SCHEMA)
        with self.assertRaises(ValueError):
            self.catalog.commit_table(
                tbl,
                (),
                (SetLocationUpdate(location=f"{self.warehouse_uri}/elsewhere"),),
            )
        with self.assertRaises(ValueError):
            self.catalog.commit_table(
                tbl,
                (),
                (SetPropertiesUpdate(updates={TableProperties.WRITE_METADATA_PATH: f"{self.warehouse_uri}/meta"}),),
            )

    def test_uuid_mismatch_on_refresh_raises_validation_exception(self):
        t1 = self.catalog.create_table("db.uuid_tbl", BASE_SCHEMA)
        ops = self.catalog.new_table_ops("db.uuid_tbl")
        ops.refresh()

        # Overwrite with a different table UUID in v2
        different_meta = t1.metadata.model_copy(update={"table_uuid": uuid.uuid4()})
        meta_dir = self.warehouse_path / "db" / "uuid_tbl" / "metadata"
        (meta_dir / "v2.metadata.json").write_text(different_meta.model_dump_json(exclude_none=True))
        (meta_dir / "version-hint.text").write_text("2")

        with self.assertRaisesRegex(ValidationException, "Table UUID does not match"):
            ops.refresh()

    def test_custom_failing_lock_manager_and_temp_cleanup(self):
        self.catalog.create_table("db.lock_tbl", BASE_SCHEMA)
        lock_impl = f"{_AlwaysFailLockManager.__module__}.{_AlwaysFailLockManager.__qualname__}"
        with HadoopCatalog("locked", warehouse=self.warehouse_uri, **{"py-lock-impl": lock_impl}) as cat:
            tbl = cat.load_table("db.lock_tbl")
            with self.assertRaisesRegex(CommitFailedException, "Failed to acquire lock"):
                with tbl.update_schema() as u:
                    u.add_column("x", IntegerType())

        meta_dir = self.warehouse_path / "db" / "lock_tbl" / "metadata"
        self.assertEqual([p.name for p in meta_dir.glob("*.metadata.json")], ["v1.metadata.json"])

    def test_concurrent_appends_with_in_memory_lock(self):
        tbl = self.catalog.create_table(
            "db.conc_tbl",
            pa.schema([("id", pa.int64())]),
            properties={
                TableProperties.COMMIT_NUM_RETRIES: "30",
                TableProperties.COMMIT_MIN_RETRY_WAIT_MS: "5",
                TableProperties.COMMIT_MAX_RETRY_WAIT_MS: "100",
            },
        )
        num_threads = 4
        appends_per_thread = 5
        barrier = threading.Barrier(num_threads)

        def _worker(worker_id: int) -> None:
            local_tbl = self.catalog.load_table("db.conc_tbl")
            barrier.wait()
            for i in range(appends_per_thread):
                batch = pa.table({"id": pa.array([worker_id * 100 + i], type=pa.int64())})
                local_tbl.append(batch)

        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            futs = [pool.submit(_worker, i) for i in range(num_threads)]
            for f in as_completed(futs):
                f.result()

        reloaded = self.catalog.load_table("db.conc_tbl")
        self.assertEqual(len(reloaded.metadata.snapshots), num_threads * appends_per_thread)
        rows = reloaded.scan().to_arrow()
        self.assertEqual(rows.num_rows, num_threads * appends_per_thread)

        # Ensure no leftover temp metadata files
        meta_dir = self.warehouse_path / "db" / "conc_tbl" / "metadata"
        for p in meta_dir.glob("*.metadata.json"):
            self.assertRegex(p.name, r"^v\d+\.metadata\.json$")

    def test_delete_after_commit_removes_old_metadata(self):
        tbl = self.catalog.create_table(
            "db.gc_meta",
            BASE_SCHEMA,
            properties={
                TableProperties.METADATA_DELETE_AFTER_COMMIT_ENABLED: "true",
                TableProperties.METADATA_PREVIOUS_VERSIONS_MAX: "1",
            },
        )
        for col in ("c1", "c2", "c3"):
            with tbl.update_schema() as u:
                u.add_column(col, IntegerType())

        meta_dir = self.warehouse_path / "db" / "gc_meta" / "metadata"
        self.assertFalse((meta_dir / "v1.metadata.json").exists())
        self.assertTrue((meta_dir / "v4.metadata.json").is_file())

    def test_register_table_new_existing_and_overwrite(self):
        t1 = self.catalog.create_table("a.t1", BASE_SCHEMA, properties={"src": "t1"})
        t2 = self.catalog.register_table("a.t2", t1.metadata_location)
        self.assertEqual(t2.properties["src"], "t1")

        with self.assertRaises(TableAlreadyExistsError):
            self.catalog.register_table("a.t2", t1.metadata_location)

        t3 = self.catalog.create_table("a.t3", BASE_SCHEMA, properties={"src": "t3"})
        overwritten = self.catalog.register_table("a.t2", t3.metadata_location, overwrite=True)
        self.assertEqual(overwritten.properties["src"], "t3")

        with self.assertRaises(ValueError):
            self.catalog.register_table("a.bad", "")

    def test_purge_table_external_data_and_gc_disabled(self):
        ext_data = Path(self.tmpdir) / "external_data"
        ext_data.mkdir()
        ext_uri = str(ext_data)

        tbl = self.catalog.create_table(
            "db.purge_on",
            pa.schema([("id", pa.int64())]),
            properties={TableProperties.WRITE_DATA_PATH: ext_uri},
        )
        tbl.append(pa.table({"id": pa.array([1, 2, 3], type=pa.int64())}))
        data_files = list(ext_data.rglob("*.parquet"))
        self.assertGreaterEqual(len(data_files), 1)

        # Attach a fake statistics file to confirm purge deletes it
        stat_file = Path(self.tmpdir) / "stats.puffin"
        stat_file.write_bytes(b"stats")
        stat_obj = StatisticsFile(
            **{
                "snapshot-id": tbl.metadata.current_snapshot_id,
                "statistics-path": str(stat_file),
                "file-size-in-bytes": 5,
                "file-footer-size-in-bytes": 0,
                "blob-metadata": [],
            }
        )
        meta_with_stat = tbl.metadata.model_copy(update={"statistics": [stat_obj]})
        meta_dir = self.warehouse_path / "db" / "purge_on" / "metadata"
        (meta_dir / "v3.metadata.json").write_text(meta_with_stat.model_dump_json(exclude_none=True))
        (meta_dir / "version-hint.text").write_text("3")

        self.catalog.purge_table("db.purge_on")
        self.assertFalse((self.warehouse_path / "db" / "purge_on").exists())
        self.assertEqual(list(ext_data.rglob("*.parquet")), [])
        self.assertFalse(stat_file.exists())

        # gc.enabled=false preserves external data files on purge
        ext_data2 = Path(self.tmpdir) / "external_data_gc_off"
        ext_data2.mkdir()
        tbl2 = self.catalog.create_table(
            "db.purge_off",
            pa.schema([("id", pa.int64())]),
            properties={
                TableProperties.WRITE_DATA_PATH: str(ext_data2),
                "gc.enabled": "false",
            },
        )
        tbl2.append(pa.table({"id": pa.array([42], type=pa.int64())}))
        self.assertGreaterEqual(len(list(ext_data2.rglob("*.parquet"))), 1)

        self.catalog.purge_table("db.purge_off")
        self.assertFalse((self.warehouse_path / "db" / "purge_off").exists())
        self.assertGreaterEqual(len(list(ext_data2.rglob("*.parquet"))), 1)

    def test_suppress_permission_error(self):
        self.catalog.create_table("db.perm_tbl", BASE_SCHEMA)
        with HadoopCatalog("perm", warehouse=self.warehouse_uri, **{"suppress-permission-error": "true"}) as cat:
            with patch.object(cat._hadoop_fs, "list_dir", side_effect=PermissionError("denied")):
                self.assertFalse(cat._is_table_dir(join_uri(self.warehouse_uri, "db", "perm_tbl")))

        with patch.object(self.catalog._hadoop_fs, "list_dir", side_effect=PermissionError("denied")):
            with self.assertRaises(PermissionError):
                self.catalog._is_table_dir(join_uri(self.warehouse_uri, "db", "perm_tbl"))

    def test_views_and_planning(self):
        self.catalog.create_namespace("db")
        self.assertFalse(self.catalog.view_exists("db.v"))
        self.assertEqual(self.catalog.list_views("db"), [])
        with self.assertRaises(NoSuchNamespaceError):
            self.catalog.list_views("missing")
        with self.assertRaises(NoSuchViewError):
            self.catalog.load_view("db.v")
        with self.assertRaises(NoSuchViewError):
            self.catalog.drop_view("db.v")
        with self.assertRaises(NotImplementedError):
            self.catalog.create_view("db.v", BASE_SCHEMA, MagicMock())
        with self.assertRaises(NotImplementedError):
            self.catalog.register_view("db.v", "file:///v.json")
        self.assertFalse(self.catalog.supports_server_side_planning())

    def test_file_uri_scheme_metadata_ops(self):
        # Verify file:/// URIs (including Windows file:///C:/...) work for catalog metadata ops.
        file_wh = (Path(self.tmpdir) / "file_uri_wh").as_uri()
        with HadoopCatalog("file_uri_cat", warehouse=file_wh) as cat:
            tbl = cat.create_table("db.uri_tbl", BASE_SCHEMA)
            self.assertTrue(tbl.metadata_location.startswith("file://"))
            with tbl.update_schema() as u:
                u.add_column("extra", StringType())
            reloaded = cat.load_table("db.uri_tbl")
            self.assertIn("extra", reloaded.schema().column_names)
            cat.drop_table("db.uri_tbl")
            self.assertFalse(cat.table_exists("db.uri_tbl"))

    def test_repr_and_lock_release_symmetry(self):
        rec = _RecordingLockManager()
        self.catalog.lock_manager = rec
        tbl = self.catalog.create_table("db.rec_tbl", BASE_SCHEMA)
        with tbl.update_schema() as u:
            u.add_column("extra", IntegerType())
        self.assertEqual(len(rec.acquired), 2)
        self.assertEqual(len(rec.released), 2)
        self.assertIn("HadoopCatalog", repr(self.catalog))


class TestHadoopCatalogOperations(unittest.TestCase):

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="lumigen_hadoop_cat_bugs_")
        self.wh_path = Path(self.tmpdir) / "wh"
        self.catalog = HadoopCatalog("cat_bugs", warehouse=str(self.wh_path))

    def tearDown(self) -> None:
        self.catalog.close()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_register_table_overwrite_must_not_delete_previous_source_table_metadata(self):
        """Bug 2: register_table(overwrite=True) deletes prior source table's metadata files."""
        src1 = self.catalog.create_table("a.src1", SIMPLE_SCHEMA)
        with src1.update_schema() as u:
            u.add_column("c2", IntegerType())
        with src1.update_schema() as u:
            u.add_column("c3", IntegerType())

        src1_reloaded = self.catalog.load_table("a.src1")
        self.catalog.register_table("a.alias", src1_reloaded.metadata_location)

        src2 = self.catalog.create_table(
            "a.src2",
            SIMPLE_SCHEMA,
            properties={
                "write.metadata.delete-after-commit.enabled": "true",
                "write.metadata.previous-versions-max": "1",
            },
        )
        self.catalog.register_table("a.alias", src2.metadata_location, overwrite=True)

        src1_v1 = self.wh_path / "a" / "src1" / "metadata" / "v1.metadata.json"
        src1_v2 = self.wh_path / "a" / "src1" / "metadata" / "v2.metadata.json"
        self.assertTrue(src1_v1.exists(), "a.src1 v1.metadata.json was deleted by register_table(overwrite=True)")
        self.assertTrue(src1_v2.exists(), "a.src1 v2.metadata.json was deleted by register_table(overwrite=True)")

    def test_purge_table_drops_table_even_when_file_io_delete_raises_non_oserror(self):
        """Bug 6: purge_table crashes and leaves table undropped if io.delete raises non-OSError."""
        tbl = self.catalog.create_table("db.purge_err", pa.schema([("id", pa.int64())]))
        tbl.append(pa.table({"id": pa.array([1], type=pa.int64())}))

        real_io = self.catalog.file_io

        class _BoomIO:
            def __getattr__(self, name):
                return getattr(real_io, name)

            def delete(self, location):
                raise RuntimeError("S3 transient 503")

        with patch.object(self.catalog, "_load_file_io", return_value=_BoomIO()):
            self.catalog.purge_table("db.purge_err")

        self.assertFalse(self.catalog.table_exists("db.purge_err"))

    def test_failed_create_table_on_local_fs_must_not_leave_ghost_namespace(self):
        """Bug: failed create_table on local FS leaves empty db/ghost/metadata dirs acting as a namespace."""
        self.catalog.create_namespace("db")
        self.catalog.lock_manager = _AlwaysFailLockManager()
        with self.assertRaises(Exception):
            self.catalog.create_table("db.ghost", SIMPLE_SCHEMA)

        self.assertFalse(self.catalog.namespace_exists("db.ghost"))
        self.assertEqual(self.catalog.list_namespaces("db"), [])
        self.catalog.drop_namespace("db")

    def test_create_table_lock_failure_raises_commit_failed_not_already_exists(self):
        """Bug: create_table wraps every CommitFailedException (including lock failure) as TableAlreadyExistsError."""
        self.catalog.lock_manager = _AlwaysFailLockManager()
        with self.assertRaises(CommitFailedException):
            self.catalog.create_table("db.lock_fail", SIMPLE_SCHEMA)
        with self.assertRaises(CommitFailedException):
            self.catalog.create_table_if_not_exists("db.lock_fail", SIMPLE_SCHEMA)

    def test_create_table_transaction_with_table_override_format_version_does_not_pollute_properties(self):
        """Bug: commit_table blindly merges reserved 'format-version' from table-override.* into properties."""
        with HadoopCatalog(
            "ov_fv",
            warehouse=str(self.wh_path / "ov"),
            **{"table-override.format-version": "2"},
        ) as cat:
            t_txn = cat.create_table_transaction("db.t_txn", SIMPLE_SCHEMA).commit_transaction()
            self.assertNotIn(
                "format-version",
                t_txn.properties,
                "table-override.format-version leaked into table properties on create_table_transaction",
            )
            self.assertEqual(t_txn.metadata.format_version, 2)

            # Also verify committing format-version=1 enforces format_version==2 without storing it in properties
            import uuid
            from pyiceberg.partitioning import UNPARTITIONED_PARTITION_SPEC
            from pyiceberg.table.sorting import UNSORTED_SORT_ORDER
            from pyiceberg.table.update import (
                AddPartitionSpecUpdate,
                AddSchemaUpdate,
                AddSortOrderUpdate,
                AssertCreate,
                AssignUUIDUpdate,
                SetCurrentSchemaUpdate,
                SetDefaultSortOrderUpdate,
                SetDefaultSpecUpdate,
                SetLocationUpdate,
                UpgradeFormatVersionUpdate,
            )

            t_dummy = cat.create_table("db.t_dummy", SIMPLE_SCHEMA)
            fake_ident = ("db", "t_override_create")
            fake_tbl = t_dummy.model_copy(deep=True) if hasattr(t_dummy, "model_copy") else t_dummy
            fake_tbl._identifier = fake_ident  # type: ignore[attr-defined]
            loc = cat.default_warehouse_location(fake_ident)
            resp = cat.commit_table(
                fake_tbl,
                (AssertCreate(),),
                (
                    AssignUUIDUpdate(uuid=uuid.uuid4()),
                    UpgradeFormatVersionUpdate(format_version=1),
                    AddSchemaUpdate(schema=SIMPLE_SCHEMA),
                    SetCurrentSchemaUpdate(schema_id=-1),
                    AddPartitionSpecUpdate(spec=UNPARTITIONED_PARTITION_SPEC),
                    SetDefaultSpecUpdate(spec_id=-1),
                    AddSortOrderUpdate(sort_order=UNSORTED_SORT_ORDER),
                    SetDefaultSortOrderUpdate(sort_order_id=-1),
                    SetLocationUpdate(location=loc),
                ),
            )
            self.assertEqual(resp.metadata.format_version, 2)
            self.assertNotIn("format-version", resp.metadata.properties)

    def test_create_table_and_register_table_must_not_overwrite_existing_namespace(self):
        """Bug: create_table/register_table can collide with a non-empty namespace and drop_table deletes its children."""
        self.catalog.create_table("db.ns.important", SIMPLE_SCHEMA)
        with self.assertRaises((TableAlreadyExistsError, ValueError)):
            self.catalog.create_table("db.ns", SIMPLE_SCHEMA)

        src = self.catalog.create_table("db.src", SIMPLE_SCHEMA)
        self.catalog.create_table("db.ns2.important", SIMPLE_SCHEMA)
        with self.assertRaises((TableAlreadyExistsError, ValueError)):
            self.catalog.register_table("db.ns2", src.metadata_location)

    def test_create_namespace_and_table_must_not_nest_under_existing_table(self):
        """Bug: create_namespace/create_table allow nesting namespaces and tables inside an existing table directory."""
        self.catalog.create_table("db.parent_tbl", SIMPLE_SCHEMA)
        with self.assertRaises((NamespaceAlreadyExistsError, ValueError)):
            self.catalog.create_namespace("db.parent_tbl.sub")

        self.catalog.create_table("db.parent_tbl2", SIMPLE_SCHEMA)
        with self.assertRaises((TableAlreadyExistsError, ValueError)):
            self.catalog.create_table("db.parent_tbl2.child", SIMPLE_SCHEMA)

    def test_create_table_transaction_commit_must_not_overwrite_namespace_or_nest_under_table(self):
        """Bug: commit_table(AssertCreate) skips namespace-collision and ancestor-table checks."""
        txn = self.catalog.create_table_transaction("db.ns_race", SIMPLE_SCHEMA)
        self.catalog.create_table("db.ns_race.important", SIMPLE_SCHEMA)
        with self.assertRaises((ValueError, TableAlreadyExistsError, CommitFailedException)):
            txn.commit_transaction()

        txn2 = self.catalog.create_table_transaction("db.anc_race.child", SIMPLE_SCHEMA)
        self.catalog.create_table("db.anc_race", SIMPLE_SCHEMA)
        with self.assertRaises((ValueError, TableAlreadyExistsError, CommitFailedException)):
            txn2.commit_transaction()

    def test_register_table_concurrent_create_raises_table_already_exists(self):
        """Bug: register_table(overwrite=False) leaks VersionAlreadyExistsError instead of TableAlreadyExistsError."""
        src = self.catalog.create_table("a.src", SIMPLE_SCHEMA)
        ops_cls = type(self.catalog.new_table_ops("a.t2"))
        orig_refresh = ops_cls.refresh
        triggered = [False]

        def _racy_refresh(ops_self):
            res = orig_refresh(ops_self)
            if not triggered[0] and ops_self.location.endswith("t2") and res is None:
                triggered[0] = True
                self.catalog.create_table("a.t2", SIMPLE_SCHEMA)
            return res

        with patch.object(ops_cls, "refresh", _racy_refresh):
            with self.assertRaises(TableAlreadyExistsError):
                self.catalog.register_table("a.t2", src.metadata_location, overwrite=False)

    @unittest.skipUnless(os.name == "nt", "Windows backslash vs forward-slash local path normalization")
    def test_create_table_accepts_same_local_location_with_forward_slashes(self):
        """Bug: _validate_table_location rejects identical Windows local path with forward slashes."""
        fwd_loc = str(self.wh_path / "db" / "slash_tbl").replace("\\", "/")
        self.catalog.create_table("db.slash_tbl", SIMPLE_SCHEMA, location=fwd_loc)
        self.assertTrue(self.catalog.table_exists("db.slash_tbl"))

    def test_create_table_transaction_with_snapshot_must_not_clobber_namespace_containing_data_table(self):
        """Bug: commit_table(AssertCreate) only checks child_names.issubset({'data', 'metadata'}) and clobbers db.race.data."""
        txn = self.catalog.create_table_transaction("db.race", pa.schema([("id", pa.int64())]))
        self.catalog.create_table("db.race.data", SIMPLE_SCHEMA)
        txn.append(pa.table({"id": pa.array([1], type=pa.int64())}))
        with self.assertRaises((ValueError, TableAlreadyExistsError, CommitFailedException)):
            txn.commit_transaction()
        self.assertTrue(self.catalog.table_exists("db.race.data"))
        self.assertTrue(self.catalog.namespace_exists("db.race"))

    def test_register_table_strips_whitespace_from_metadata_location(self):
        """Bug: register_table validates metadata_location.strip() but passes the unstripped string to I/O."""
        src = self.catalog.create_table("a.ws_src", SIMPLE_SCHEMA)
        reg = self.catalog.register_table("a.ws_reg", f"  {src.metadata_location}  ")
        self.assertEqual(reg.metadata.table_uuid, src.metadata.table_uuid)

    def test_file_uri_append_preserves_file_uri_scheme_in_manifest_path(self):
        """Bug: _FileUriFileIO.new_output strips file:// from output location, persisting raw OS path in manifest_path."""
        wh_uri = (Path(self.tmpdir) / "wh_uri").as_uri()
        with HadoopCatalog("uri_manifest", warehouse=wh_uri) as cat:
            tbl = cat.create_table("db.uri_manifest", pa.schema([("id", pa.int64())]))
            tbl.append(pa.table({"id": pa.array([1, 2], type=pa.int64())}))
            reloaded = cat.load_table("db.uri_manifest")
            snap = reloaded.current_snapshot()
            self.assertIsNotNone(snap)
            manifests = snap.manifests(reloaded.io)
            self.assertGreaterEqual(len(manifests), 1)
            self.assertTrue(
                manifests[0].manifest_path.startswith("file://"),
                f"Expected file:// URI for manifest_path, got: {manifests[0].manifest_path!r}",
            )

    def test_create_table_transaction_with_snapshot_must_not_clobber_deeply_nested_table_under_data(self):
        """Bug: commit_table(AssertCreate) only checks 2 levels under data/ and clobbers db.race_deep.data.sub.important."""
        txn = self.catalog.create_table_transaction("db.race_deep", pa.schema([("id", pa.int64())]))
        self.catalog.create_table("db.race_deep.data.sub.important", SIMPLE_SCHEMA)
        txn.append(pa.table({"id": pa.array([1], type=pa.int64())}))
        with self.assertRaises((ValueError, TableAlreadyExistsError, CommitFailedException)):
            txn.commit_transaction()
        self.assertTrue(self.catalog.namespace_exists("db.race_deep"))
        self.assertTrue(self.catalog.table_exists("db.race_deep.data.sub.important"))

    def test_create_table_transaction_with_snapshot_must_not_clobber_empty_data_subnamespace(self):
        """Bug: commit_table(AssertCreate) clobbers an existing namespace containing empty sub-namespace data/."""
        txn = self.catalog.create_table_transaction("db.race_empty", pa.schema([("id", pa.int64())]))
        self.catalog.create_namespace("db.race_empty.data")
        txn.append(pa.table({"id": pa.array([1], type=pa.int64())}))
        with self.assertRaises((ValueError, TableAlreadyExistsError, CommitFailedException)):
            txn.commit_transaction()
        self.assertTrue(self.catalog.namespace_exists("db.race_empty"))

    def test_is_table_dir_must_not_misclassify_namespace_with_metadata_json_subdirectory(self):
        """Bug: _is_table_dir uses list_dir(detail=False) without checking entry['type'] == 'file'."""
        self.catalog.create_namespace(("db_dir", "metadata", "v1.metadata.json"))
        self.assertTrue(
            self.catalog.namespace_exists("db_dir"),
            "Subdirectory db_dir/metadata/v1.metadata.json caused db_dir to be misclassified as a table",
        )
        self.assertIn(("db_dir",), self.catalog.list_namespaces())

    def test_validate_table_location_accepts_equivalent_uri_scheme_and_windows_drive_case(self):
        """Bug: _validate_table_location compares URI strings verbatim instead of normalizing scheme/drive case."""
        wh_uri = (Path(self.tmpdir) / "wh_case").as_uri()
        with HadoopCatalog("uri_case", warehouse=wh_uri) as cat:
            default_loc = cat.default_warehouse_location("db.t1")
            upper_scheme_loc = "FILE://" + default_loc[len("file://") :]
            cat.create_table("db.t1", SIMPLE_SCHEMA, location=upper_scheme_loc)
            self.assertTrue(cat.table_exists("db.t1"))

            if os.name == "nt":
                default_loc_2 = cat.default_warehouse_location("db.t2")
                parts = default_loc_2.split("/", 4)
                drive_flipped = "/".join(parts[:3] + [parts[3].swapcase()] + parts[4:])
                cat.create_table("db.t2", SIMPLE_SCHEMA, location=drive_flipped)
                self.assertTrue(cat.table_exists("db.t2"))

    def test_purge_table_on_s3_already_empty_prefix_must_not_raise_file_not_found(self):
        """Bug (mocked S3): HadoopFileSystem.delete(..., recursive=True) raises FileNotFoundError when prefix is empty."""
        import io
        from engines.iceberg.catalog.hadoop.filesystem import strip_scheme

        objects: dict[str, bytes] = {}
        mock_fs = MagicMock()

        def _ls(path, detail=False):
            prefix = path.rstrip("/")
            if prefix != "mybucket" and not any(k == prefix or k.startswith(prefix + "/") for k in objects):
                raise FileNotFoundError(path)
            children: dict[str, str] = {}
            for k in list(objects):
                if not k.startswith(prefix + "/"):
                    continue
                rem = k[len(prefix) + 1 :]
                if "/" in rem:
                    children[f"{prefix}/{rem.split('/', 1)[0]}"] = "directory"
                elif rem:
                    children.setdefault(f"{prefix}/{rem}", "file")
            if detail:
                return [{"name": k, "type": v} for k, v in sorted(children.items())]
            return sorted(children.keys())

        def _open(path, mode="rb"):
            if "w" in mode:
                buf = io.BytesIO()
                orig_close = buf.close

                def _close():
                    objects[path] = buf.getvalue()
                    orig_close()

                buf.close = _close
                return buf
            if path not in objects:
                raise FileNotFoundError(path)
            return io.BytesIO(objects[path])

        def _call_s3(method, **kw):
            if method == "copy_object":
                src = f"{kw['CopySource']['Bucket']}/{kw['CopySource']['Key']}"
                dst = f"{kw['Bucket']}/{kw['Key']}"
                objects[dst] = objects[src]
            elif method == "delete_object":
                objects.pop(f"{kw['Bucket']}/{kw['Key']}", None)

        def _rm(path, recursive=False):
            prefix = path.rstrip("/")
            matched = [k for k in list(objects) if k == prefix or (recursive and k.startswith(prefix + "/"))]
            if not matched:
                raise FileNotFoundError([prefix])
            for k in matched:
                objects.pop(k, None)

        mock_fs.ls.side_effect = _ls
        mock_fs.open.side_effect = _open
        mock_fs.call_s3.side_effect = _call_s3
        mock_fs.rm.side_effect = _rm

        class _FakeIO:
            properties: dict = {}

            def new_input(self, loc):
                m = MagicMock()
                m.location = loc
                m.open.return_value = _open(strip_scheme(loc), "rb")
                return m

            def delete(self, loc):
                objects.pop(strip_scheme(loc), None)

        with patch("s3fs.S3FileSystem", return_value=mock_fs), patch(
            "engines.iceberg.catalog.hadoop.catalog.load_file_io",
            return_value=_FakeIO(),
        ):
            cat = HadoopCatalog("s3_purge_empty", warehouse="s3a://mybucket/wh", **{"s3.anonymous": "true"})
            try:
                cat.create_table("db.no_hint", SIMPLE_SCHEMA)
                objects.pop("mybucket/wh/db/no_hint/metadata/version-hint.text", None)
                cat.purge_table("db.no_hint")
                self.assertFalse(cat.table_exists("db.no_hint"))
            finally:
                cat.close()

    def test_create_table_transaction_append_must_not_pollute_existing_empty_namespace(self):
        """Bug: staged CreateTableTransaction writes data/metadata files into an existing empty namespace."""
        txn = self.catalog.create_table_transaction("db.race_pollute", pa.schema([("id", pa.int64())]))
        self.catalog.create_namespace("db.race_pollute")
        collision_raised = False
        try:
            txn.append(pa.table({"id": pa.array([1], type=pa.int64())}))
        except (ValueError, TableAlreadyExistsError, CommitFailedException):
            collision_raised = True
        if not collision_raised:
            with self.assertRaises((ValueError, TableAlreadyExistsError, CommitFailedException)):
                txn.commit_transaction()
        self.catalog.drop_namespace("db.race_pollute")
        self.assertFalse(self.catalog.namespace_exists("db.race_pollute"))

    def test_create_table_transaction_with_staged_statistics_file_commits_cleanly(self):
        """Bug: _verify_create_target_has_only_staged_files only checks AddSnapshotUpdate, rejecting SetStatisticsUpdate."""
        txn = self.catalog.create_table_transaction("db.t_stat", pa.schema([("id", pa.int64())]))
        stat_path = self.wh_path / "db" / "t_stat" / "metadata" / "00001.stats"
        stat_path.parent.mkdir(parents=True, exist_ok=True)
        stat_path.write_bytes(b"puffin")
        stat_file = StatisticsFile(
            **{
                "snapshot-id": 1,
                "statistics-path": str(stat_path),
                "file-size-in-bytes": 6,
                "file-footer-size-in-bytes": 0,
                "blob-metadata": [],
            }
        )
        txn._apply((SetStatisticsUpdate(**{"snapshot-id": 1, "statistics": stat_file}),))
        tbl = txn.commit_transaction()
        self.assertTrue(self.catalog.table_exists("db.t_stat"))
        self.assertEqual(len(tbl.metadata.statistics), 1)

    def test_create_namespace_on_or_under_regular_file_raises_catalog_error_not_raw_oserror(self):
        """Bug: create_namespace leaks raw FileExistsError / FileNotFoundError when blocked by a regular file."""
        self.wh_path.mkdir(parents=True, exist_ok=True)
        (self.wh_path / "blocker").write_text("not a dir")

        with self.assertRaises((NamespaceAlreadyExistsError, ValueError)):
            self.catalog.create_namespace("blocker")
        with self.assertRaises((NamespaceAlreadyExistsError, ValueError)):
            self.catalog.create_namespace("blocker.sub")

    def test_create_table_transaction_cleans_up_staged_files_on_concurrent_subnamespace_and_lock_failure(self):
        """Bug: failed CreateTableTransaction leaks staged parquet/avro files and ghost namespaces."""
        # Case A: concurrent sub-namespace created after txn.append()
        txn = self.catalog.create_table_transaction("db.race_after", pa.schema([("id", pa.int64())]))
        txn.append(pa.table({"id": pa.array([1], type=pa.int64())}))
        self.catalog.create_namespace("db.race_after.sub")
        with self.assertRaises((ValueError, TableAlreadyExistsError, CommitFailedException)):
            txn.commit_transaction()
        self.catalog.drop_namespace("db.race_after.sub")
        self.catalog.drop_namespace("db.race_after")

        # Case B: lock failure during txn.commit_transaction()
        self.catalog.create_namespace("db2")
        txn2 = self.catalog.create_table_transaction("db2.ghost_txn", pa.schema([("id", pa.int64())]))
        txn2.append(pa.table({"id": pa.array([1], type=pa.int64())}))
        self.catalog.lock_manager = _AlwaysFailLockManager()
        with self.assertRaises(CommitFailedException):
            txn2.commit_transaction()
        self.assertFalse(self.catalog.namespace_exists("db2.ghost_txn"))
        self.assertEqual(self.catalog.list_namespaces("db2"), [])

    def test_create_table_transaction_committed_table_io_is_unwrapped_and_picklable(self):
        """Bug: CreateTableTransaction leaks _StagedTableCreationFileIO (holding thread.local) onto committed Table.io."""
        tbl = self.catalog.create_table_transaction("db.txn_pickle", pa.schema([("id", pa.int64())])).commit_transaction()
        pickle.dumps(tbl.io)

    def test_create_table_transaction_cleans_up_staged_files_on_concurrent_create(self):
        """Bug: concurrent create before txn.commit_transaction() skips staged_io cleanup, leaking data/avro files."""
        schema = pa.schema([("id", pa.int64())])
        txn = self.catalog.create_table_transaction("db.race_leak", schema)
        self.catalog.create_table("db.race_leak", schema)
        txn.append(pa.table({"id": pa.array([99], type=pa.int64())}))
        with self.assertRaises(CommitFailedException):
            txn.commit_transaction()

        data_files = list((self.wh_path / "db" / "race_leak" / "data").glob("*.parquet"))
        avro_files = list((self.wh_path / "db" / "race_leak" / "metadata").glob("*.avro"))
        self.assertEqual(data_files, [], f"Leaked staged parquet files: {data_files}")
        self.assertEqual(avro_files, [], f"Leaked staged avro files: {avro_files}")

    def test_create_table_transaction_cleans_up_external_write_data_path_on_failure(self):
        """Bug: _StagedTableCreationFileIO only tracks writes under table_location, leaking external write.data.path files."""
        ext_dir = Path(self.tmpdir) / "ext_data_leak"
        ext_dir.mkdir()
        schema = pa.schema([("id", pa.int64())])
        txn = self.catalog.create_table_transaction(
            "db.ext_leak",
            schema,
            properties={"write.data.path": str(ext_dir)},
        )
        txn.append(pa.table({"id": pa.array([1], type=pa.int64())}))
        self.catalog.lock_manager = _AlwaysFailLockManager()
        with self.assertRaises(CommitFailedException):
            txn.commit_transaction()

        leaked = list(ext_dir.rglob("*.parquet"))
        self.assertEqual(leaked, [], f"Leaked external parquet files on failed CreateTableTransaction: {leaked}")

    def test_create_subnamespace_succeeds_when_parent_shares_name_with_s3_object(self):
        """Bug (mocked S3): create_namespace checks is_file() which returns True when a same-name object coexists with dir prefix."""
        touched: list[str] = []
        mock_fs = MagicMock()

        def _ls(path, detail=False):
            prefix = path.rstrip("/")
            if prefix == "mybucket/wh":
                entries = [
                    {"name": "mybucket/wh/coll_db", "type": "file"},
                    {"name": "mybucket/wh/coll_db", "type": "directory"},
                ]
                return entries if detail else [e["name"] for e in entries]
            if prefix == "mybucket/wh/coll_db":
                return []
            raise FileNotFoundError(path)

        mock_fs.ls.side_effect = _ls
        mock_fs.touch.side_effect = lambda p: touched.append(p)

        with patch("s3fs.S3FileSystem", return_value=mock_fs), patch(
            "engines.iceberg.catalog.hadoop.catalog.load_file_io",
            return_value=MagicMock(),
        ):
            cat = HadoopCatalog("s3_coll_sub", warehouse="s3a://mybucket/wh", **{"s3.anonymous": "true"})
            try:
                cat.create_namespace("coll_db.sub")
                self.assertIn("mybucket/wh/coll_db/sub/", touched)
            finally:
                cat.close()

    def test_validate_table_location_accepts_equivalent_percent_encoded_file_uris(self):
        """Bug: _canonicalize_table_location compares raw percent-encoded vs unencoded file:// paths."""
        wh_space = Path(self.tmpdir) / "space wh"
        wh_space.mkdir()
        with HadoopCatalog("enc_loc", warehouse=wh_space.as_uri()) as cat:
            unencoded_loc = wh_space.as_uri().replace("%20", " ") + "/db/t1"
            cat.create_table("db.t1", SIMPLE_SCHEMA, location=unencoded_loc)
            self.assertTrue(cat.table_exists("db.t1"))

    def test_create_table_txn_and_register_on_or_under_regular_file_raise_value_error(self):
        """Bug: create_table/register_table raise CommitFailedException and txn succeeds on/under regular files."""
        wh_path = Path(self.tmpdir) / "wh_reg_file"
        wh_path.mkdir()
        (wh_path / "file_ns").write_text("not a dir")
        (wh_path / "db").mkdir()
        (wh_path / "db" / "file_tbl").write_text("not a dir")

        with HadoopCatalog("reg_file", warehouse=str(wh_path)) as cat:
            orig = cat.create_table("src.orig", SIMPLE_SCHEMA)
            with self.assertRaises(ValueError):
                cat.create_table("file_ns.t", SIMPLE_SCHEMA)
            with self.assertRaises(ValueError):
                cat.create_table("db.file_tbl", SIMPLE_SCHEMA)
            with self.assertRaises(ValueError):
                cat.create_table_transaction("db.file_tbl", SIMPLE_SCHEMA)
            with self.assertRaises(ValueError):
                cat.create_table_transaction("file_ns.t", SIMPLE_SCHEMA)
            with self.assertRaises(ValueError):
                cat.register_table("db.file_tbl", orig.metadata_location)

    def test_create_table_transaction_override_fv1_with_upgrade_fv2_must_not_commit_corrupt_v2_manifests_in_v1_table(self):
        """Bug: table-override.format-version=1 silently downgrades metadata while keeping v2 Avro manifests."""
        from pyiceberg.avro.file import AvroFile

        wh_path = Path(self.tmpdir) / "wh_fv_mismatch"
        with HadoopCatalog(
            "fv_mismatch",
            warehouse=str(wh_path),
            **{"table-override.format-version": "1"},
        ) as cat:
            txn = cat.create_table_transaction("db.fv_mismatch", pa.schema([("id", pa.int64())]))
            txn.upgrade_table_version(2)
            txn.append(pa.table({"id": pa.array([1, 2], type=pa.int64())}))
            try:
                txn.commit_transaction()
            except ValueError:
                return

            reloaded = cat.load_table("db.fv_mismatch")
            table_fv = str(reloaded.metadata.format_version)
            snap = reloaded.metadata.snapshots[0]
            with AvroFile(reloaded.io.new_input(snap.manifest_list)) as af:
                ml_fv = af.header.meta.get("format-version")
            manifest = snap.manifests(reloaded.io)[0]
            with AvroFile(reloaded.io.new_input(manifest.manifest_path)) as af:
                manifest_fv = af.header.meta.get("format-version")

            self.assertEqual(
                table_fv,
                ml_fv,
                f"Table format-version ({table_fv}) does not match manifest-list format-version ({ml_fv})",
            )
            self.assertEqual(
                table_fv,
                manifest_fv,
                f"Table format-version ({table_fv}) does not match manifest format-version ({manifest_fv})",
            )

    def test_commit_table_create_rejects_toctou_file_collision_on_local_fs(self):
        """Bug: commit_table(is_create=True) skips _check_no_file_collision, raising CommitFailedException instead of ValueError."""
        txn = self.catalog.create_table_transaction("db.race_file", SIMPLE_SCHEMA)
        (self.wh_path / "db").mkdir(parents=True, exist_ok=True)
        (self.wh_path / "db" / "race_file").write_text("regular file")
        with self.assertRaises(ValueError):
            txn.commit_transaction()

        txn2 = self.catalog.create_table_transaction("anc_file.tbl", SIMPLE_SCHEMA)
        (self.wh_path / "anc_file").write_text("ancestor regular file")
        with self.assertRaises(ValueError):
            txn2.commit_transaction()

    def test_list_tables_and_namespaces_on_unc_file_uri_warehouse_do_not_double_host(self):
        """Bug: list_namespaces()/list_tables() pass doubled-host URIs via to_uri() on UNC file:// warehouses."""
        with HadoopCatalog("unc_cat", warehouse="file://fileserver/share/wh") as cat:
            def _fake_list_dir(uri: str, *, detail: bool = False, refresh: bool = True):
                if uri == "file://fileserver/share/wh":
                    return [{"name": "//fileserver/share/wh/db", "type": "directory"}]
                if uri == "file://fileserver/share/wh/db":
                    return [{"name": "//fileserver/share/wh/db/tbl", "type": "directory"}]
                if uri == "file://fileserver/share/wh/db/tbl/metadata":
                    return [{"name": "//fileserver/share/wh/db/tbl/metadata/v1.metadata.json", "type": "file"}]
                raise FileNotFoundError(uri)

            with patch.object(cat._hadoop_fs, "is_directory", return_value=True), patch.object(
                cat._hadoop_fs, "list_dir", side_effect=_fake_list_dir
            ):
                self.assertEqual(cat.list_namespaces(), [("db",)])
                self.assertEqual(cat.list_tables("db"), [("db", "tbl")])


class TestHadoopCatalogMockedS3(unittest.TestCase):

    def _make_mock_s3_store(self):
        objects: dict[str, bytes] = {}
        exists_calls: list[str] = []
        invalidate_calls: list[str | None] = []

        mock_fs = MagicMock()

        def _exists(path):
            exists_calls.append(path)
            raise AssertionError(f"S3 .exists() MUST NOT be called (called for {path})")

        def _invalidate(path=None):
            invalidate_calls.append(path)

        def _ls(path, detail=False):
            prefix = path.rstrip("/")
            if prefix not in ("mybucket",):
                has_prefix = any(k == prefix or k.startswith(prefix + "/") for k in objects)
                if not has_prefix:
                    raise FileNotFoundError(path)
            children: dict[str, str] = {}
            for key in list(objects):
                if not key.startswith(prefix + "/"):
                    continue
                rem = key[len(prefix) + 1 :]
                if not rem:
                    continue
                if "/" in rem:
                    name = f"{prefix}/{rem.split('/', 1)[0]}"
                    children[name] = "directory"
                else:
                    name = f"{prefix}/{rem}"
                    children.setdefault(name, "file")
            if detail:
                return [{"name": k, "type": v} for k, v in sorted(children.items())]
            return sorted(children.keys())

        def _touch(path):
            objects[path] = b""

        def _open(path, mode="rb"):
            import io

            if "w" in mode:
                buf = io.BytesIO()
                orig_close = buf.close

                def _close():
                    objects[path] = buf.getvalue()
                    orig_close()

                buf.close = _close
                return buf
            if path not in objects:
                raise FileNotFoundError(path)
            return io.BytesIO(objects[path])

        def _copy(src, dst):
            if src not in objects:
                raise FileNotFoundError(src)
            objects[dst] = objects[src]

        def _rm(path, recursive=False):
            if recursive:
                prefix = path.rstrip("/")
                for k in list(objects):
                    if k == prefix or k.startswith(prefix + "/"):
                        objects.pop(k, None)
            else:
                objects.pop(path, None)

        def _call_s3(method, **kwargs):
            if method == "copy_object":
                src = kwargs["CopySource"]
                src_key = f"{src['Bucket']}/{src['Key']}"
                dst_key = f"{kwargs['Bucket']}/{kwargs['Key']}"
                if src_key not in objects:
                    raise FileNotFoundError(src_key)
                objects[dst_key] = objects[src_key]
            elif method == "delete_object":
                key = f"{kwargs['Bucket']}/{kwargs['Key']}"
                objects.pop(key, None)
            elif method == "head_object":
                raise AssertionError(f"S3 head_object MUST NOT be called (kwargs={kwargs})")

        mock_fs.exists.side_effect = _exists
        mock_fs.invalidate_cache.side_effect = _invalidate
        mock_fs.ls.side_effect = _ls
        mock_fs.touch.side_effect = _touch
        mock_fs.open.side_effect = _open
        mock_fs.copy.side_effect = _copy
        mock_fs.rm.side_effect = _rm
        mock_fs.call_s3.side_effect = _call_s3
        return mock_fs, objects, exists_calls, invalidate_calls

    def test_s3_config_forwarding(self):
        captured: dict = {}

        def _fake_s3fs(**kwargs):
            captured.update(kwargs)
            return MagicMock()

        with patch("s3fs.S3FileSystem", side_effect=_fake_s3fs):
            HadoopFileSystem(
                "s3a://mybucket/wh",
                {
                    "s3.endpoint": "http://localhost:4566",
                    "client.region": "eu-west-1",
                    "client.access-key-id": "ak",
                    "client.secret-access-key": "sk",
                    "s3.path-style-access": "1",
                    "s3.connect-timeout": "12",
                    "s3.request-timeout": "34",
                    "s3.proxy-uri": "http://proxy:8080",
                    "s3.sse.type": "aws:kms",
                    "s3.sse.key": "kms-id",
                },
            )

        self.assertEqual(captured["anon"], False)
        self.assertEqual(captured["key"], "ak")
        self.assertEqual(captured["secret"], "sk")
        self.assertEqual(captured["client_kwargs"]["endpoint_url"], "http://localhost:4566")
        self.assertEqual(captured["client_kwargs"]["region_name"], "eu-west-1")
        self.assertEqual(captured["config_kwargs"]["connect_timeout"], 12.0)
        self.assertEqual(captured["config_kwargs"]["read_timeout"], 34.0)
        self.assertEqual(captured["config_kwargs"]["s3"], {"addressing_style": "path"})
        self.assertEqual(captured["config_kwargs"]["proxies"]["http"], "http://proxy:8080")
        self.assertEqual(captured["s3_additional_kwargs"]["ServerSideEncryption"], "aws:kms")
        self.assertEqual(captured["s3_additional_kwargs"]["SSEKMSKeyId"], "kms-id")

    def test_s3_never_calls_exists_and_invalidates_cache(self):
        mock_fs, objects, exists_calls, invalidate_calls = self._make_mock_s3_store()

        class _FakeIO:
            def __init__(self, properties=None, location=None):
                self.properties = properties or {}

            def new_input(self, loc):
                m = MagicMock()
                m.location = loc
                m.open.return_value = mock_fs.open(strip_scheme(loc), "rb")
                return m

            def delete(self, loc):
                mock_fs.rm(strip_scheme(loc))

        with patch("s3fs.S3FileSystem", return_value=mock_fs), patch(
            "engines.iceberg.catalog.hadoop.catalog.load_file_io",
            side_effect=lambda props, loc=None: _FakeIO(props, loc),
        ):
            cat = HadoopCatalog("s3cat", warehouse="s3a://mybucket/wh", **{"s3.anonymous": "true"})
            cat.create_namespace("db")
            self.assertTrue(cat.namespace_exists("db"))
            self.assertEqual(cat.list_namespaces(), [("db",)])

            tbl = cat.create_table("db.t1", BASE_SCHEMA)
            self.assertTrue(tbl.metadata_location.startswith("s3a://"))
            self.assertTrue(cat.table_exists("db.t1"))
            self.assertEqual(cat.list_tables("db"), [("db", "t1")])

            with tbl.update_schema() as u:
                u.add_column("c2", StringType())

            reloaded = cat.load_table("db.t1")
            self.assertIn("c2", reloaded.schema().column_names)

            cat.drop_table("db.t1")
            self.assertFalse(cat.table_exists("db.t1"))

        self.assertEqual(exists_calls, [])
        self.assertGreater(len(invalidate_calls), 0)

    def test_s3_conditional_writes_maps_412_to_commit_failed(self):
        mock_fs, objects, _, _ = self._make_mock_s3_store()

        class _PreconditionError(Exception):
            response = {
                "ResponseMetadata": {"HTTPStatusCode": 412},
                "Error": {"Code": "PreconditionFailed"},
            }

        def _call_s3(method, **kwargs):
            if method == "put_object":
                assert kwargs.get("IfNoneMatch") == "*"
                key = f"{kwargs['Bucket']}/{kwargs['Key']}"
                if key in objects:
                    raise _PreconditionError("PreconditionFailed")
                objects[key] = kwargs["Body"]
            elif method == "copy_object":
                src = kwargs["CopySource"]
                src_key = f"{src['Bucket']}/{src['Key']}"
                dst_key = f"{kwargs['Bucket']}/{kwargs['Key']}"
                if src_key not in objects:
                    raise FileNotFoundError(src_key)
                objects[dst_key] = objects[src_key]
            elif method == "delete_object":
                key = f"{kwargs['Bucket']}/{kwargs['Key']}"
                objects.pop(key, None)

        mock_fs.call_s3.side_effect = _call_s3

        class _FakeIO:
            def __init__(self, properties=None, location=None):
                self.properties = properties or {}

            def new_input(self, loc):
                m = MagicMock()
                m.location = loc
                m.open.return_value = mock_fs.open(strip_scheme(loc), "rb")
                return m

        with patch("s3fs.S3FileSystem", return_value=mock_fs), patch(
            "engines.iceberg.catalog.hadoop.catalog.load_file_io",
            side_effect=lambda props, loc=None: _FakeIO(props, loc),
        ):
            cat = HadoopCatalog(
                "s3cond",
                warehouse="s3a://mybucket/wh",
                **{"s3.conditional-writes.enabled": "true", "s3.anonymous": "true"},
            )
            tbl = cat.create_table("db.cond_t", BASE_SCHEMA)
            self.assertTrue(any(k.endswith("v1.metadata.json") for k in objects))

            # Simulate another writer inserting v2 directly after our ops refreshed at v1
            ops = cat.new_table_ops("db.cond_t")
            ops.refresh()
            objects["mybucket/wh/db/cond_t/metadata/v2.metadata.json"] = b"{}"
            with self.assertRaises(CommitFailedException):
                ops.commit(tbl.metadata, tbl.metadata.model_copy(update={"last_column_id": 99}))

            # Also verify raw 412 from call_s3 when ls didn't see the object yet
            with patch.object(cat._hadoop_fs, "list_dir", return_value=[]):
                ops2 = cat.new_table_ops("db.cond_t")
                ops2._version = 1
                ops2._current_metadata = tbl.metadata
                with self.assertRaises(CommitFailedException):
                    ops2.commit(tbl.metadata, tbl.metadata.model_copy(update={"last_column_id": 99}))


if __name__ == "__main__":
    unittest.main()
