"""Unit tests for ``HadoopTableOperations``."""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from pyiceberg.exceptions import CommitFailedException, ValidationException
from pyiceberg.io import FileIO
from pyiceberg.schema import Schema
from pyiceberg.table import TableProperties
from pyiceberg.table.update import SetLocationUpdate
from pyiceberg.types import IntegerType, NestedField

from engines.iceberg.catalog.hadoop import (
    HadoopCatalog,
    InMemoryLockManager,
    LockManager,
)
from engines.iceberg.catalog.hadoop.operations import METADATA_COMPRESSION


BASE_SCHEMA = Schema(NestedField(1, "id", IntegerType(), required=True))


class _AlwaysFailLockManager(LockManager):
    def initialize(self, properties) -> None:
        pass

    def acquire(self, entity_id: str, owner_id: str) -> bool:
        return False

    def release(self, entity_id: str, owner_id: str) -> bool:
        return False


class _BarrierLockManager(InMemoryLockManager):
    """Synchronizes concurrent threads after lock acquire to expose codec-scoped lock keys."""

    def __init__(self) -> None:
        super().__init__({"lock.acquire-timeout-ms": "2000", "lock.acquire-interval-ms": "10"})
        self.barrier = threading.Barrier(2, timeout=1.0)

    def acquire(self, entity_id: str, owner_id: str) -> bool:
        ok = super().acquire(entity_id, owner_id)
        if ok:
            try:
                self.barrier.wait()
            except threading.BrokenBarrierError:
                pass
        return ok


class TestHadoopTableOperations(unittest.TestCase):

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="lumigen_hadoop_ops_bugs_")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_concurrent_commits_with_different_codecs_must_serialize_and_reject_one(self):
        """Bug 5: locking by codec-specific dst allows both v2.metadata.json and v2.gz.metadata.json."""
        wh_path = Path(self.tmpdir) / "wh"
        with HadoopCatalog("codec_race", warehouse=str(wh_path)) as cat:
            cat.create_table("db.codec_race", BASE_SCHEMA)
            barrier_lock = _BarrierLockManager()
            cat.lock_manager = barrier_lock

            ops_a = cat.new_table_ops("db.codec_race")
            ops_b = cat.new_table_ops("db.codec_race")
            base_a = ops_a.refresh()
            base_b = ops_b.refresh()

            meta_none = base_a.model_copy(
                update={
                    "properties": {**base_a.properties, METADATA_COMPRESSION: "none", "writer": "a"},
                }
            )
            meta_gzip = base_b.model_copy(
                update={
                    "properties": {**base_b.properties, METADATA_COMPRESSION: "gzip", "writer": "b"},
                }
            )

            outcomes: dict[str, str] = {}

            def _commit(label: str, ops, base, meta) -> None:
                try:
                    ops.commit(base, meta)
                    outcomes[label] = "ok"
                except CommitFailedException:
                    outcomes[label] = "conflict"
                except Exception as exc:
                    outcomes[label] = f"error:{type(exc).__name__}:{exc}"

            t_a = threading.Thread(target=_commit, args=("a", ops_a, base_a, meta_none))
            t_b = threading.Thread(target=_commit, args=("b", ops_b, base_b, meta_gzip))
            t_a.start()
            t_b.start()
            t_a.join(timeout=5)
            t_b.join(timeout=5)

            meta_dir = wh_path / "db" / "codec_race" / "metadata"
            v2_files = sorted(p.name for p in meta_dir.glob("v2*metadata.json*"))
            self.assertEqual(
                sorted(outcomes.values()),
                ["conflict", "ok"],
                f"Expected exactly one success and one conflict, got {outcomes}; v2 files={v2_files}",
            )
            self.assertEqual(len(v2_files), 1, f"Found multiple v2 metadata files: {v2_files}")

    def test_non_positive_version_hint_recovers_existing_table(self):
        """Bug: version-hint.text set to 0 makes table invisible and -1 raises ValidationException."""
        wh_path = Path(self.tmpdir) / "wh_hint"
        with HadoopCatalog("hint_bug", warehouse=str(wh_path)) as cat:
            tbl = cat.create_table("db.t", BASE_SCHEMA)
            with tbl.update_schema() as u:
                u.add_column("c2", IntegerType())

            hint = wh_path / "db" / "t" / "metadata" / "version-hint.text"
            hint.write_text("0")
            self.assertTrue(cat.table_exists("db.t"), "hint=0 hid an existing table")
            self.assertIn("c2", cat.load_table("db.t").schema().column_names)

            hint.write_text("-1")
            self.assertIn("c2", cat.load_table("db.t").schema().column_names)

    def test_table_ops_refresh_and_register_table_use_configured_file_io(self):
        """Bug: read_table_metadata(..., fs=...) bypasses the configured FileIO."""
        wh_path = Path(self.tmpdir) / "wh_io"
        with HadoopCatalog("io_bug", warehouse=str(wh_path)) as cat:
            src = cat.create_table("db.t", BASE_SCHEMA)
            real_io = cat.file_io
            read_calls: list[str] = []

            class _SpyIO(FileIO):
                def __init__(self) -> None:
                    super().__init__(properties={})

                def new_input(self, loc: str):
                    read_calls.append(loc)
                    return real_io.new_input(loc)

                def new_output(self, loc: str):
                    return real_io.new_output(loc)

                def delete(self, loc) -> None:
                    real_io.delete(loc)

            spy_io = _SpyIO()
            ops = cat.new_table_ops("db.t", io=spy_io)
            ops.refresh()
            self.assertGreaterEqual(len(read_calls), 1, "ops.refresh() bypassed provided FileIO")

            reg_read_calls: list[str] = []

            class _RegSpyIO(FileIO):
                def __init__(self) -> None:
                    super().__init__(properties={})

                def new_input(self, loc: str):
                    reg_read_calls.append(loc)
                    return real_io.new_input(loc)

                def new_output(self, loc: str):
                    return real_io.new_output(loc)

                def delete(self, loc) -> None:
                    real_io.delete(loc)

            with patch.object(cat, "_load_file_io", return_value=_RegSpyIO()):
                cat.register_table("db.alias", src.metadata_location)
            self.assertGreaterEqual(
                len(reg_read_calls),
                1,
                "register_table() bypassed FileIO when reading source metadata",
            )

    def test_register_table_rejects_metadata_with_write_metadata_path(self):
        """Bug: WRITE_METADATA_PATH check is skipped when allow_location_change=True."""
        wh_path = Path(self.tmpdir) / "wh_reg_meta"
        with HadoopCatalog("reg_meta_bug", warehouse=str(wh_path)) as cat:
            src = cat.create_table("db.src", BASE_SCHEMA)
            ext_meta = src.metadata.model_copy(
                update={
                    "properties": {
                        **src.metadata.properties,
                        TableProperties.WRITE_METADATA_PATH: str(wh_path / "ext_meta"),
                    }
                }
            )
            ext_file = Path(self.tmpdir) / "ext.metadata.json"
            ext_file.write_text(ext_meta.model_dump_json(exclude_none=True))

            with self.assertRaises(ValueError):
                cat.register_table("db.reg", str(ext_file))

    def test_failed_multilevel_create_table_on_local_fs_must_not_leak_ancestor_namespaces(self):
        """Bug: failed multi-level create_table leaves newly created ancestor namespace dirs behind."""
        wh_path = Path(self.tmpdir) / "wh_anc"
        with HadoopCatalog("ghost_anc", warehouse=str(wh_path)) as cat:
            cat.lock_manager = _AlwaysFailLockManager()
            with self.assertRaises(CommitFailedException):
                cat.create_table("new_db.new_ns.ghost", BASE_SCHEMA)

            self.assertEqual(
                cat.list_namespaces(),
                [],
                "Failed multi-level create_table leaked ancestor namespace directories",
            )
            self.assertFalse(cat.namespace_exists("new_db"))
            self.assertFalse(cat.namespace_exists("new_db.new_ns"))

    def test_concurrent_commits_via_bare_path_and_file_uri_must_share_lock_key(self):
        """Bug: lock_entity uses uncanonicalized URI string, so bare path and file:// do not serialize."""
        wh_path = Path(self.tmpdir) / "wh_lock_canon"
        cat_bare = HadoopCatalog("bare", warehouse=str(wh_path))
        cat_uri = HadoopCatalog("uri", warehouse=wh_path.as_uri())
        try:
            cat_bare.create_table("db.t", BASE_SCHEMA)
            barrier_lock = _BarrierLockManager()
            cat_bare.lock_manager = barrier_lock
            cat_uri.lock_manager = barrier_lock

            ops_a = cat_bare.new_table_ops("db.t")
            ops_b = cat_uri.new_table_ops("db.t")
            base_a = ops_a.refresh()
            base_b = ops_b.refresh()

            meta_none = base_a.model_copy(
                update={"properties": {**base_a.properties, METADATA_COMPRESSION: "none", "w": "a"}}
            )
            meta_gzip = base_b.model_copy(
                update={"properties": {**base_b.properties, METADATA_COMPRESSION: "gzip", "w": "b"}}
            )

            outcomes: dict[str, str] = {}

            def _commit(label: str, ops, base, meta) -> None:
                try:
                    ops.commit(base, meta)
                    outcomes[label] = "ok"
                except CommitFailedException:
                    outcomes[label] = "conflict"
                except Exception as exc:
                    outcomes[label] = f"error:{type(exc).__name__}:{exc}"

            t_a = threading.Thread(target=_commit, args=("a", ops_a, base_a, meta_none))
            t_b = threading.Thread(target=_commit, args=("b", ops_b, base_b, meta_gzip))
            t_a.start()
            t_b.start()
            t_a.join(timeout=5)
            t_b.join(timeout=5)

            meta_dir = wh_path / "db" / "t" / "metadata"
            v2_files = sorted(p.name for p in meta_dir.glob("v2*metadata.json*"))
            self.assertEqual(
                sorted(outcomes.values()),
                ["conflict", "ok"],
                f"Expected one success and one conflict, got {outcomes}; v2 files={v2_files}",
            )
            self.assertEqual(len(v2_files), 1, f"Found multiple v2 metadata files: {v2_files}")
        finally:
            cat_bare.close()
            cat_uri.close()

    def test_version_hint_with_pep515_underscore_recovers_as_corrupt_hint(self):
        """Bug: int('1_0') accepts PEP 515 underscores as 10 instead of rejecting and recovering v2."""
        wh_path = Path(self.tmpdir) / "wh_us"
        with HadoopCatalog("hint_us", warehouse=str(wh_path)) as cat:
            tbl = cat.create_table("db.t", BASE_SCHEMA)
            with tbl.update_schema() as u:
                u.add_column("c2", IntegerType())

            hint = wh_path / "db" / "t" / "metadata" / "version-hint.text"
            hint.write_text("1_0")
            self.assertEqual(cat.new_table_ops("db.t").find_version(), 2)
            self.assertIn("c2", cat.load_table("db.t").schema().column_names)

    def test_non_s3_object_store_refresh_and_commit_invalidate_fsspec_cache(self):
        """Bug: refresh() / get_metadata_file() never invalidate fsspec cache on non-S3 object stores like gs://."""
        import io
        from unittest.mock import MagicMock
        from pyiceberg.partitioning import UNPARTITIONED_PARTITION_SPEC
        from pyiceberg.table.metadata import new_table_metadata
        from pyiceberg.table.sorting import UNSORTED_SORT_ORDER
        from engines.iceberg.catalog.hadoop.filesystem import strip_scheme

        v1_meta = new_table_metadata(
            schema=BASE_SCHEMA,
            partition_spec=UNPARTITIONED_PARTITION_SPEC,
            sort_order=UNSORTED_SORT_ORDER,
            location="gs://mybucket/wh/db/t",
            properties={},
        )
        v2_meta = v1_meta.model_copy(update={"properties": {"rev": "2"}})
        remote_objects: dict[str, bytes] = {
            "mybucket/wh/db/t/metadata/version-hint.text": b"1",
            "mybucket/wh/db/t/metadata/v1.metadata.json": v1_meta.model_dump_json(exclude_none=True).encode("utf-8"),
        }
        cached_objects: dict[str, bytes] = dict(remote_objects)
        inv_calls: list[str | None] = []

        mock_gs = MagicMock()

        def _invalidate(path=None):
            inv_calls.append(path)
            cached_objects.clear()
            cached_objects.update(remote_objects)

        def _exists(path):
            return path in cached_objects

        def _open(path, mode="rb"):
            if path not in cached_objects:
                raise FileNotFoundError(path)
            return io.BytesIO(cached_objects[path])

        mock_gs.invalidate_cache.side_effect = _invalidate
        mock_gs.exists.side_effect = _exists
        mock_gs.isfile.side_effect = _exists
        mock_gs.open.side_effect = _open

        class _FakeIO:
            properties: dict = {}

            def new_input(self, loc):
                m = MagicMock()
                m.location = loc
                m.open.return_value = _open(strip_scheme(loc), "rb")
                return m

        with patch("pyiceberg.io.fsspec.FsspecFileIO.get_fs", return_value=mock_gs), patch(
            "engines.iceberg.catalog.hadoop.catalog.load_file_io",
            return_value=_FakeIO(),
        ):
            cat_gs = HadoopCatalog("gs_cache", warehouse="gs://mybucket/wh")
            try:
                ops = cat_gs.new_table_ops("db.t")
                self.assertIsNotNone(ops.refresh())
                self.assertEqual(ops.version, 1)

                # Simulate external writer committing v2 (visible only after cache invalidation)
                remote_objects["mybucket/wh/db/t/metadata/v2.metadata.json"] = v2_meta.model_dump_json(
                    exclude_none=True
                ).encode("utf-8")
                remote_objects["mybucket/wh/db/t/metadata/version-hint.text"] = b"2"
                inv_calls.clear()

                refreshed = ops.refresh()
                self.assertIsNotNone(refreshed)
                self.assertGreater(
                    len(inv_calls),
                    0,
                    "Expected refresh() on gs:// to invalidate fsspec cache before checking v2",
                )
                self.assertEqual(ops.version, 2)
            finally:
                cat_gs.close()

    def test_local_metadata_subdirectory_named_v2_metadata_json_does_not_break_load_table(self):
        """Bug: get_metadata_file matches directories named v2.metadata.json, crashing load_table."""
        wh_path = Path(self.tmpdir) / "wh_dir_v2"
        with HadoopCatalog("dir_v2_local", warehouse=str(wh_path)) as cat:
            cat.create_table("db.t", BASE_SCHEMA)
            (wh_path / "db" / "t" / "metadata" / "v2.metadata.json").mkdir()
            tbl = cat.load_table("db.t")
            self.assertTrue(tbl.metadata_location.endswith("v1.metadata.json"))

    def test_delete_old_metadata_continues_after_non_oserror_on_first_file(self):
        """Bug: _delete_old_metadata delegates to Catalog._delete_old_metadata, aborting on the first non-OSError."""
        from pyiceberg.table.update import SetPropertiesUpdate, update_table_metadata

        wh_path = Path(self.tmpdir) / "wh_del_old"
        with HadoopCatalog("del_old_bug", warehouse=str(wh_path)) as cat:
            tbl = cat.create_table(
                "db.t",
                BASE_SCHEMA,
                properties={
                    "write.metadata.delete-after-commit.enabled": "false",
                    "write.metadata.previous-versions-max": "10",
                },
            )
            for i in range(4):
                with tbl.update_schema() as u:
                    u.add_column(f"c{i}", IntegerType())

            ops = cat.new_table_ops("db.t")
            cur = ops.refresh()
            deleted: list[str] = []
            first = [True]
            orig_del = ops._io.delete

            def _flaky_delete(loc):
                if first[0]:
                    first[0] = False
                    raise RuntimeError("transient S3 503 on first file")
                deleted.append(loc)
                orig_del(loc)

            ops._io.delete = _flaky_delete
            nxt = update_table_metadata(
                cur,
                (
                    SetPropertiesUpdate(
                        updates={
                            "write.metadata.delete-after-commit.enabled": "true",
                            "write.metadata.previous-versions-max": "1",
                        }
                    ),
                ),
                metadata_location=ops.current_metadata_location,
            )
            ops.commit(cur, nxt)
            self.assertGreaterEqual(
                len(deleted),
                2,
                f"Expected remaining old metadata files to be deleted after first RuntimeError, got: {deleted}",
            )

    def test_s3_commit_succeeds_when_next_version_prefix_directory_exists_mocked(self):
        """Bug (mocked S3): rename_if_absent calls exists() which matches directory prefix v2.metadata.json/."""
        import io
        from unittest.mock import MagicMock
        from engines.iceberg.catalog.hadoop.filesystem import strip_scheme

        objects: dict[str, bytes] = {}
        mock_fs = MagicMock()

        def _ls(path, detail=False):
            prefix = path.rstrip("/")
            if prefix != "mybucket" and not any(k == prefix or k.startswith(prefix + "/") for k in objects):
                raise FileNotFoundError(path)
            children: list[tuple[str, str]] = []
            seen: set[tuple[str, str]] = set()
            for k in list(objects):
                if not k.startswith(prefix + "/"):
                    continue
                rem = k[len(prefix) + 1 :]
                if "/" in rem:
                    pair = (f"{prefix}/{rem.split('/', 1)[0]}", "directory")
                elif rem:
                    pair = (f"{prefix}/{rem}", "file")
                else:
                    continue
                if pair not in seen:
                    seen.add(pair)
                    children.append(pair)
            children.sort()
            if detail:
                return [{"name": k, "type": v} for k, v in children]
            return [k for k, _ in children]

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

        mock_fs.ls.side_effect = _ls
        mock_fs.open.side_effect = _open
        mock_fs.call_s3.side_effect = _call_s3
        mock_fs.rm.side_effect = lambda p, recursive=False: objects.pop(p, None)

        class _FakeIO:
            properties: dict = {}

            def new_input(self, loc):
                m = MagicMock()
                m.location = loc
                m.open.return_value = _open(strip_scheme(loc), "rb")
                return m

        with patch("s3fs.S3FileSystem", return_value=mock_fs), patch(
            "engines.iceberg.catalog.hadoop.catalog.load_file_io",
            return_value=_FakeIO(),
        ):
            cat = HadoopCatalog("s3_dir_v2", warehouse="s3a://mybucket/wh", **{"s3.anonymous": "true"})
            try:
                cat.create_table("db.v2_dir", BASE_SCHEMA)
                objects["mybucket/wh/db/v2_dir/metadata/v2.metadata.json/dummy"] = b""
                tbl = cat.load_table("db.v2_dir")
                with tbl.update_schema() as u:
                    u.add_column("x", IntegerType())
                self.assertIn("x", cat.load_table("db.v2_dir").schema().column_names)
            finally:
                cat.close()

    def test_non_s3_object_store_rename_if_absent_must_not_fail_on_directory_prefix(self):
        """Bug: rename_if_absent calls exists() instead of is_file() for non-S3 object stores like gs://."""
        from unittest.mock import MagicMock
        from engines.iceberg.catalog.hadoop.filesystem import HadoopFileSystem

        mock_gs = MagicMock()
        mock_gs.exists.side_effect = lambda p: p.rstrip("/") == "mybucket/wh/db/t/metadata/v2.metadata.json"
        mock_gs.isfile.return_value = False
        mock_gs.isdir.side_effect = lambda p: p.rstrip("/") == "mybucket/wh/db/t/metadata/v2.metadata.json"

        with patch("pyiceberg.io.fsspec.FsspecFileIO.get_fs", return_value=mock_gs):
            hfs = HadoopFileSystem("gs://mybucket/wh", {})
            ok = hfs.rename_if_absent(
                "gs://mybucket/wh/db/t/metadata/tmp.metadata.json",
                "gs://mybucket/wh/db/t/metadata/v2.metadata.json",
            )

        self.assertTrue(ok)
        mock_gs.mv.assert_called_once_with(
            "mybucket/wh/db/t/metadata/tmp.metadata.json",
            "mybucket/wh/db/t/metadata/v2.metadata.json",
        )

    def test_rename_to_final_cleans_up_temp_metadata_when_lock_acquire_raises(self):
        """Bug: _rename_to_final leaks temp metadata file (creating a ghost table) if lock_manager.acquire() raises."""

        class _RaisingLockManager(LockManager):
            def initialize(self, properties) -> None:
                pass

            def acquire(self, entity_id: str, owner_id: str) -> bool:
                raise RuntimeError("lock backend unavailable")

            def release(self, entity_id: str, owner_id: str) -> bool:
                return False

        wh_path = Path(self.tmpdir) / "wh_lock_raise"
        with HadoopCatalog("lock_raise", warehouse=str(wh_path)) as cat:
            cat.lock_manager = _RaisingLockManager()
            cat.create_namespace("db")
            with self.assertRaises(RuntimeError):
                cat.create_table("db.ghost", BASE_SCHEMA)

            meta_dir = wh_path / "db" / "ghost" / "metadata"
            leaked = list(meta_dir.glob("*.metadata.json")) if meta_dir.exists() else []
            self.assertEqual(leaked, [], f"Leaked temp metadata files: {leaked}")
            self.assertEqual(cat.list_tables("db"), [])
            cat.drop_namespace("db")

    def test_rename_to_final_cleans_up_temp_metadata_when_existence_check_raises(self):
        """Bug: _rename_to_final leaks temp metadata file (creating a ghost table) if get_metadata_file() raises."""
        from pyiceberg.partitioning import UNPARTITIONED_PARTITION_SPEC
        from pyiceberg.table.metadata import new_table_metadata
        from pyiceberg.table.sorting import UNSORTED_SORT_ORDER

        wh_path = Path(self.tmpdir) / "wh_exists_raise"
        with HadoopCatalog("exists_raise", warehouse=str(wh_path)) as cat:
            cat.create_namespace("db")
            ops = cat.new_table_ops("db.ghost2")
            meta = new_table_metadata(BASE_SCHEMA, UNPARTITIONED_PARTITION_SPEC, UNSORTED_SORT_ORDER, ops.location)
            with patch.object(cat._hadoop_fs, "is_file", side_effect=OSError("transient IO failure")):
                with self.assertRaises(OSError):
                    ops.commit(None, meta)

            meta_dir = wh_path / "db" / "ghost2" / "metadata"
            leaked = list(meta_dir.glob("*.metadata.json")) if meta_dir.exists() else []
            self.assertEqual(leaked, [], f"Leaked temp metadata files: {leaked}")
            self.assertEqual(cat.list_tables("db"), [])

    def test_commit_allows_canonical_equivalent_table_location_slash_and_scheme_case(self):
        """Bug: commit() compares raw location strings instead of canonical equivalence (slash/scheme case)."""
        wh_local = Path(self.tmpdir) / "wh_loc_equiv"
        with HadoopCatalog("loc_equiv", warehouse=str(wh_local)) as cat:
            tbl = cat.create_table("db.t", BASE_SCHEMA)
            if os.name == "nt":
                alt_loc = tbl.location().replace("\\", "/")
                cat.commit_table(tbl, (), (SetLocationUpdate(location=alt_loc),))

        file_wh = (Path(self.tmpdir) / "wh_file_equiv").as_uri()
        with HadoopCatalog("file_equiv", warehouse=file_wh) as fcat:
            ftbl = fcat.create_table("db.t", BASE_SCHEMA)
            alt_file_loc = "FILE://" + ftbl.location()[len("file://") :]
            fcat.commit_table(ftbl, (), (SetLocationUpdate(location=alt_file_loc),))


if __name__ == "__main__":
    unittest.main()
