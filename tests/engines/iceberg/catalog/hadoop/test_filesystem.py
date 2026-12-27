"""Unit tests for ``HadoopFileSystem`` and URI/config helpers."""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pyarrow as pa
from pyiceberg.exceptions import CommitFailedException
from pyiceberg.schema import Schema
from pyiceberg.types import IntegerType, NestedField

from engines.iceberg.catalog.hadoop import HadoopCatalog, LockManager
from engines.iceberg.catalog.hadoop.filesystem import (
    HadoopFileSystem,
    _build_hdfs_filesystem,
    canonical_lock_key,
    extract_scheme,
    join_uri,
    normalize_file_io_properties,
    normalize_warehouse_location,
    parent_uri,
    strip_scheme,
    to_uri,
)


BASE_SCHEMA = Schema(NestedField(1, "id", IntegerType(), required=True))


class _AlwaysFailLockManager(LockManager):
    def initialize(self, properties) -> None:
        pass

    def acquire(self, entity_id: str, owner_id: str) -> bool:
        return False

    def release(self, entity_id: str, owner_id: str) -> bool:
        return False


class TestHadoopUriAndConfigHelpers(unittest.TestCase):
    def test_normalize_warehouse_location(self):
        with self.assertRaises(ValueError):
            normalize_warehouse_location(None)
        with self.assertRaises(ValueError):
            normalize_warehouse_location("")
        with self.assertRaises(ValueError):
            normalize_warehouse_location("   ")
        self.assertEqual(normalize_warehouse_location("/"), "/")
        self.assertEqual(normalize_warehouse_location("file:///"), "file:///")
        self.assertEqual(normalize_warehouse_location("file:///tmp/wh///"), "file:///tmp/wh")
        self.assertEqual(normalize_warehouse_location("s3a://bucket/wh/"), "s3a://bucket/wh")
        self.assertEqual(normalize_warehouse_location("s3a://bucket/"), "s3a://bucket")
        self.assertEqual(normalize_warehouse_location("C:\\wh\\"), "C:\\wh")
        self.assertEqual(normalize_warehouse_location("C:\\"), "C:\\")
        self.assertEqual(normalize_warehouse_location("file:///C:/"), "file:///C:/")

    def test_scheme_helpers_preserve_exact_scheme_and_windows_paths(self):
        self.assertEqual(extract_scheme("s3a://bucket/wh"), "s3a")
        self.assertEqual(extract_scheme("s3://bucket/wh"), "s3")
        self.assertEqual(extract_scheme("file:///tmp/wh"), "file")
        self.assertEqual(extract_scheme("/tmp/wh"), "")
        self.assertEqual(extract_scheme("C:\\Users\\test\\wh"), "")
        self.assertEqual(extract_scheme("C:/Users/test/wh"), "")

        self.assertEqual(strip_scheme("s3a://bucket/wh/db"), "bucket/wh/db")
        self.assertEqual(join_uri("s3a://bucket/wh", "db", "tbl"), "s3a://bucket/wh/db/tbl")
        self.assertEqual(to_uri("s3a://bucket/wh", "bucket/wh/db/tbl"), "s3a://bucket/wh/db/tbl")
        self.assertEqual(parent_uri("s3a://bucket/wh/db"), "s3a://bucket/wh")
        self.assertIsNone(parent_uri("s3a://bucket"))

    def test_normalize_file_io_properties_path_style(self):
        props = normalize_file_io_properties({"s3.path-style-access": "1", "s3.anonymous": " YES "})
        self.assertEqual(props["s3.path-style-access"], "true")
        self.assertEqual(props["s3.force-virtual-addressing"], "false")
        self.assertEqual(props["s3.anonymous"], "true")

        props_virtual = normalize_file_io_properties({"s3.path-style-access": "false"})
        self.assertEqual(props_virtual["s3.force-virtual-addressing"], "true")


class TestHadoopFilesystem(unittest.TestCase):

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="lumigen_hadoop_fs_bugs_")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_s3_delete_non_recursive_deletes_file_without_trailing_slash(self):
        """Bug 1: non-recursive S3 delete appends '/' even for regular files, leaking temp metadata."""
        deleted_keys: list[str] = []
        mock_fs = MagicMock()

        def _call_s3(method, **kwargs):
            if method == "delete_object":
                deleted_keys.append(kwargs["Key"])

        mock_fs.call_s3.side_effect = _call_s3
        mock_fs.rm.side_effect = lambda p, recursive=False: deleted_keys.append(f"RM:{p}")

        with patch("s3fs.S3FileSystem", return_value=mock_fs):
            hfs = HadoopFileSystem("s3a://mybucket/wh", {"s3.anonymous": "true"})
            hfs.delete("s3a://mybucket/wh/db/t/metadata/temp.metadata.json", recursive=False)

        self.assertEqual(deleted_keys, ["wh/db/t/metadata/temp.metadata.json"])

    @unittest.skipUnless(os.name == "nt", "Windows file:///C:/... PyArrowFileIO bug")
    def test_windows_file_uri_append_and_delete_after_commit(self):
        """Bug 4: Windows file:///C:/... URI breaks table append and delete-after-commit."""
        wh_path = Path(self.tmpdir) / "wh_uri"
        with HadoopCatalog("win_uri", warehouse=wh_path.as_uri()) as cat:
            tbl = cat.create_table("db.u", pa.schema([("id", pa.int64())]))
            tbl.append(pa.table({"id": pa.array([1, 2], type=pa.int64())}))
            self.assertEqual(tbl.scan().to_arrow().num_rows, 2)

            tbl_gc = cat.create_table(
                "db.u_gc",
                BASE_SCHEMA,
                properties={
                    "write.metadata.delete-after-commit.enabled": "true",
                    "write.metadata.previous-versions-max": "1",
                },
            )
            for col in ("c1", "c2", "c3"):
                with tbl_gc.update_schema() as u:
                    u.add_column(col, IntegerType())
            v1_path = wh_path / "db" / "u_gc" / "metadata" / "v1.metadata.json"
            self.assertFalse(v1_path.exists())

    def test_suppress_permission_error_does_not_swallow_non_permission_error_with_403_in_path(self):
        """Bug 7: '403' substring match falsely suppresses non-permission errors."""
        wh_path = os.path.join(self.tmpdir, "wh_403")
        with HadoopCatalog("cs", warehouse=wh_path, **{"suppress-permission-error": "true"}) as cat:
            cat.create_table("db.tbl_403", BASE_SCHEMA)
            loc = cat.default_warehouse_location("db.tbl_403")
            with patch.object(
                cat._hadoop_fs,
                "list_dir",
                side_effect=RuntimeError("Connection reset on .../wh_403/db/tbl_403/metadata"),
            ):
                with self.assertRaises(RuntimeError):
                    cat._is_table_dir(loc)

    def test_normalize_warehouse_location_rejects_empty_authority_remote_uris(self):
        """Bug 8: normalize_warehouse_location accepts empty-authority remote URIs."""
        for bad_uri in ("s3a://", "s3a:///", "s3://", "gs://", "hdfs://"):
            with self.subTest(bad_uri=bad_uri):
                with self.assertRaises(ValueError):
                    normalize_warehouse_location(bad_uri)

    def test_file_uri_with_hash_in_warehouse_path_lists_namespaces_and_tables(self):
        """Bug: to_uri() does not percent-encode '#', truncating file:// paths during urlparse()."""
        wh_path = Path(self.tmpdir) / "dir#1"
        wh_path.mkdir()
        with HadoopCatalog("hash_wh", warehouse=wh_path.as_uri()) as cat:
            cat.create_table("db.t1", BASE_SCHEMA)
            self.assertEqual(cat.list_namespaces(), [("db",)])
            self.assertEqual(cat.list_tables("db"), [("db", "t1")])

    def test_normalize_warehouse_location_rejects_empty_path_file_uris(self):
        """Bug: normalize_warehouse_location silently turns 'file://' and 'file:' into 'file:///'."""
        for bad_uri in ("file://", "file:"):
            with self.subTest(bad_uri=bad_uri):
                with self.assertRaises(ValueError):
                    normalize_warehouse_location(bad_uri)

    def test_s3_is_directory_succeeds_when_file_and_dir_prefix_share_name_mocked(self):
        """Bug: is_directory returns False on the first matching name when S3 has both a file and directory prefix."""
        mock_fs = MagicMock()
        mock_fs.ls.return_value = [
            {"name": "mybucket/wh/coll_db", "type": "file"},
            {"name": "mybucket/wh/coll_db", "type": "directory"},
        ]

        with patch("s3fs.S3FileSystem", return_value=mock_fs):
            hfs = HadoopFileSystem("s3a://mybucket/wh", {"s3.anonymous": "true"})
            self.assertTrue(
                hfs.is_directory("s3a://mybucket/wh/coll_db"),
                "is_directory() returned False when a same-name file entry preceded the directory entry",
            )

    def test_s3_anonymous_true_strips_stale_static_credentials_for_file_io(self):
        """Bug: normalize_file_io_properties keeps static S3 creds when s3.anonymous='true', crashing PyArrowFileIO."""
        with patch("s3fs.S3FileSystem", return_value=MagicMock()):
            cat = HadoopCatalog(
                "anon_stale",
                warehouse="s3a://mybucket/wh",
                **{
                    "s3.endpoint": "http://localhost:4566",
                    "s3.region": "us-east-1",
                    "s3.path-style-access": "true",
                    "s3.anonymous": "true",
                    "s3.access-key-id": "stale",
                    "s3.secret-access-key": "stale",
                },
            )
            try:
                inp = cat.file_io.new_input("s3a://mybucket/wh/db/t/metadata/v1.metadata.json")
                self.assertIsNotNone(inp)
            finally:
                cat.close()

    def test_posix_file_uri_with_percent_encoded_hash_unquotes_for_file_io(self):
        """Bug: _load_file_io only unquotes file:// URIs on Windows, leaving '%23' literal on POSIX."""
        wh_hash = Path(self.tmpdir) / "dir#1"
        wh_hash.mkdir()
        with HadoopCatalog("posix_hash", warehouse=wh_hash.as_uri()) as cat:
            with patch("engines.iceberg.catalog.hadoop.catalog.os.name", "posix"):
                io_posix = cat._load_file_io(location="file:///tmp/dir%231")
                inp = io_posix.new_input("file:///tmp/dir%231/db/t1/metadata/v1.metadata.json")
                resolved_path = getattr(inp, "_path", inp.location)
                self.assertIn("dir#1", resolved_path)
                self.assertNotIn("dir%231", resolved_path)

    def test_normalize_warehouse_location_preserves_uppercase_file_and_windows_drive_root(self):
        """Bug: normalize_warehouse_location mishandles 'FILE:///' and 'file:///C:///'."""
        self.assertEqual(normalize_warehouse_location("FILE:///"), "file:///")
        self.assertEqual(normalize_warehouse_location("file:///C:///"), "file:///C:/")

    def test_s3_anonymous_true_strips_stale_role_arn_for_file_io(self):
        """Bug: normalize_file_io_properties keeps role_arn/session_name when s3.anonymous='true', crashing PyArrowFileIO."""
        with patch("s3fs.S3FileSystem", return_value=MagicMock()):
            cat = HadoopCatalog(
                "anon_role",
                warehouse="s3a://mybucket/wh",
                **{
                    "s3.endpoint": "http://localhost:4566",
                    "s3.region": "us-east-1",
                    "s3.path-style-access": "true",
                    "s3.anonymous": "true",
                    "s3.role-arn": "arn:aws:iam::123456789012:role/stale",
                    "s3.role-session-name": "stale-session",
                },
            )
            try:
                inp = cat.file_io.new_input("s3a://mybucket/wh/db/t/metadata/v1.metadata.json")
                self.assertIsNotNone(inp)
            finally:
                cat.close()

    def test_s3_rename_temp_cleanup_error_after_copy_must_not_fail_committed_table(self):
        """Bug: S3 delete_object failure after copy_object raises CommitFailedException even though dst is committed."""
        import io

        objects: dict[str, bytes] = {}
        mock_fs = MagicMock()

        def _ls(p, detail=False):
            prefix = p.rstrip("/")
            return [k for k in objects if k.startswith(prefix + "/")]

        def _open(p, mode="rb"):
            if "w" in mode:
                buf = io.BytesIO()
                orig_close = buf.close

                def _close():
                    objects[p] = buf.getvalue()
                    orig_close()

                buf.close = _close
                return buf
            if p not in objects:
                raise FileNotFoundError(p)
            return io.BytesIO(objects[p])

        def _call_s3(method, **kw):
            if method == "copy_object":
                src = f"{kw['CopySource']['Bucket']}/{kw['CopySource']['Key']}"
                dst = f"{kw['Bucket']}/{kw['Key']}"
                objects[dst] = objects[src]
            elif method == "delete_object":
                raise OSError("transient 503 during temp cleanup")

        mock_fs.ls.side_effect = _ls
        mock_fs.open.side_effect = _open
        mock_fs.call_s3.side_effect = _call_s3
        mock_fs.rm.side_effect = lambda p, recursive=False: objects.pop(p, None)

        with patch("s3fs.S3FileSystem", return_value=mock_fs), patch(
            "engines.iceberg.catalog.hadoop.catalog.load_file_io",
            return_value=MagicMock(),
        ):
            cat = HadoopCatalog(
                "s3del",
                warehouse="s3a://mybucket/wh",
                **{"s3.anonymous": "true", "s3.region": "us-east-1"},
            )
            try:
                tbl = cat.create_table("db.t1", BASE_SCHEMA)
                self.assertEqual(
                    tbl.metadata_location,
                    "s3a://mybucket/wh/db/t1/metadata/v1.metadata.json",
                )
                self.assertIn("mybucket/wh/db/t1/metadata/v1.metadata.json", objects)
            finally:
                cat.close()

    def test_s3_put_and_copy_forward_sse_additional_kwargs(self):
        """Bug: put_bytes_if_absent_s3, rename_if_absent, and replace_file drop s3_additional_kwargs (SSE)."""
        s3_calls: list[tuple[str, dict]] = []
        mock_fs = MagicMock()
        mock_fs.s3_additional_kwargs = {"ServerSideEncryption": "aws:kms", "SSEKMSKeyId": "kms-123"}
        mock_fs.ls.return_value = []
        mock_fs.call_s3.side_effect = lambda method, **kw: s3_calls.append((method, kw))

        with patch("s3fs.S3FileSystem", return_value=mock_fs):
            hfs = HadoopFileSystem(
                "s3a://mybucket/wh",
                {"s3.sse.type": "aws:kms", "s3.sse.key": "kms-123", "s3.anonymous": "true"},
            )
            hfs.put_bytes_if_absent_s3("s3a://mybucket/wh/db/t/metadata/v1.metadata.json", b"{}")
            hfs.rename_if_absent(
                "s3a://mybucket/wh/db/t/metadata/tmp.metadata.json",
                "s3a://mybucket/wh/db/t/metadata/v2.metadata.json",
            )
            hfs.replace_file(
                "s3a://mybucket/wh/db/t/metadata/tmp.hint",
                "s3a://mybucket/wh/db/t/metadata/version-hint.text",
            )

        write_calls = [(m, kw) for m, kw in s3_calls if m in ("put_object", "copy_object")]
        self.assertEqual(len(write_calls), 3, f"Expected 3 put/copy calls, got {write_calls}")
        for method, kw in write_calls:
            self.assertEqual(kw.get("ServerSideEncryption"), "aws:kms", f"{method} dropped ServerSideEncryption: {kw}")
            self.assertEqual(kw.get("SSEKMSKeyId"), "kms-123", f"{method} dropped SSEKMSKeyId: {kw}")

    def test_s3_custom_signers_do_not_collide_in_s3fs_instance_cache(self):
        """Bug: _build_s3_filesystem omits skip_instance_cache=True when registering custom signers."""
        import s3fs
        from engines.iceberg.catalog.hadoop.filesystem import _build_s3_filesystem

        s3fs.S3FileSystem.clear_instance_cache()
        fs_a = _build_s3_filesystem(
            {"s3.signer": "S3V4RestSigner", "s3.signer.uri": "http://signer-a", "s3.endpoint": "http://localhost:4566"}
        )
        fs_b = _build_s3_filesystem(
            {"s3.signer": "S3V4RestSigner", "s3.signer.uri": "http://signer-b", "s3.endpoint": "http://localhost:4566"}
        )
        self.assertIsNot(
            fs_a,
            fs_b,
            "Distinct s3.signer.uri configs collided in s3fs instance cache and overwrote each other's signer",
        )

    def test_table_level_s3_anonymous_true_strips_catalog_static_credentials(self):
        """Bug: _load_file_io normalizes before merging, leaving static creds when table sets s3.anonymous='true'."""
        with patch("s3fs.S3FileSystem", return_value=MagicMock()):
            cat = HadoopCatalog(
                "anon_merge",
                warehouse="s3a://mybucket/wh",
                **{
                    "s3.endpoint": "http://localhost:4566",
                    "s3.region": "us-east-1",
                    "s3.access-key-id": "ak",
                    "s3.secret-access-key": "sk",
                },
            )
            try:
                io = cat._load_file_io(properties={"s3.anonymous": "true"}, location="s3a://mybucket/wh/db/t")
                inp = io.new_input("s3a://mybucket/wh/db/t/metadata/v1.metadata.json")
                self.assertIsNotNone(inp)
            finally:
                cat.close()

    def test_posix_bare_warehouse_load_file_io_decodes_file_uri_locations(self):
        """Bug: _load_file_io skips _FileUriFileIO wrapping on POSIX when target_scheme is ''."""
        wh_bare = Path(self.tmpdir) / "wh_bare"
        with HadoopCatalog("posix_bare", warehouse=str(wh_bare)) as cat:
            with patch("engines.iceberg.catalog.hadoop.catalog.os.name", "posix"):
                io_posix = cat._load_file_io(
                    properties={"write.data.path": "file:///tmp/ext%231"},
                    location=str(wh_bare / "db" / "t"),
                )
                inp = io_posix.new_input("file:///tmp/ext%231/part-0.parquet")
                resolved_path = getattr(inp, "_path", inp.location)
                self.assertIn("ext#1", resolved_path)
                self.assertNotIn("ext%231", resolved_path)

    def test_s3_anonymous_true_strips_stale_profile_name_for_fsspec_file_io(self):
        """Bug: normalize_file_io_properties omits s3.profile-name / client.profile-name when s3.anonymous='true'."""
        with patch(
            "engines.iceberg.catalog.hadoop.filesystem._build_s3_filesystem",
            return_value=MagicMock(),
        ):
            cat = HadoopCatalog(
                "anon_profile",
                warehouse="s3a://mybucket/wh",
                **{
                    "py-io-impl": "pyiceberg.io.fsspec.FsspecFileIO",
                    "s3.anonymous": "true",
                    "s3.profile-name": "nonexistent-profile-xyz",
                    "client.profile-name": "nonexistent-profile-xyz",
                    "s3.endpoint": "http://localhost:4566",
                    "s3.region": "us-east-1",
                },
            )
            try:
                self.assertNotIn("s3.profile-name", cat._io_properties)
                self.assertNotIn("client.profile-name", cat._io_properties)
                inp = cat.file_io.new_input("s3a://mybucket/wh/db/t/metadata/v1.metadata.json")
                self.assertIsNotNone(inp)
            finally:
                cat.close()

    def test_table_level_s3_path_style_access_override_updates_force_virtual_addressing(self):
        """Bug: _load_file_io leaves stale catalog s3.force-virtual-addressing when table overrides s3.path-style-access."""
        with patch("s3fs.S3FileSystem", return_value=MagicMock()):
            cat = HadoopCatalog(
                "h3",
                warehouse="s3a://mybucket/wh",
                **{"s3.path-style-access": "true", "s3.anonymous": "true"},
            )
            try:
                io = cat._load_file_io(
                    properties={"s3.path-style-access": "false"},
                    location="s3a://mybucket/wh/db/t",
                )
                self.assertEqual(io.properties.get("s3.path-style-access"), "false")
                self.assertEqual(io.properties.get("s3.force-virtual-addressing"), "true")
            finally:
                cat.close()

    def test_hdfs_uri_strip_scheme_to_uri_and_catalog_listing_preserve_authority(self):
        """Bug: strip_scheme and to_uri drop/corrupt HDFS authority (host:port), breaking list_tables."""
        self.assertEqual(strip_scheme("hdfs://namenode:8020/wh/db"), "/wh/db")
        self.assertEqual(to_uri("hdfs://namenode:8020/wh", "/wh/db"), "hdfs://namenode:8020/wh/db")

        mock_hdfs = MagicMock()

        def _ls(path, detail=False):
            if path == "/wh":
                return [{"name": "/wh/db", "type": "directory"}] if detail else ["/wh/db"]
            if path == "/wh/db":
                return [{"name": "/wh/db/t1", "type": "directory"}] if detail else ["/wh/db/t1"]
            if path == "/wh/db/t1/metadata":
                return (
                    [{"name": "/wh/db/t1/metadata/v1.metadata.json", "type": "file"}]
                    if detail
                    else ["/wh/db/t1/metadata/v1.metadata.json"]
                )
            raise FileNotFoundError(path)

        mock_hdfs.ls.side_effect = _ls
        mock_hdfs.isdir.side_effect = lambda p: p in ("/wh", "/wh/db", "/wh/db/t1", "/wh/db/t1/metadata")
        with patch(
            "engines.iceberg.catalog.hadoop.filesystem._build_hdfs_filesystem",
            return_value=mock_hdfs,
        ), patch("engines.iceberg.catalog.hadoop.catalog.load_file_io", return_value=MagicMock()):
            cat = HadoopCatalog("hdfs_cat", warehouse="hdfs://namenode:8020/wh")
            try:
                self.assertEqual(cat.list_namespaces(), [("db",)])
                self.assertEqual(cat.list_tables("db"), [("db", "t1")])
            finally:
                cat.close()

    def test_abfs_uri_strip_scheme_to_uri_and_catalog_listing_preserve_authority(self):
        """Bug: to_uri drops ABFS account authority (@acct.dfs.core.windows.net), breaking list_tables."""
        self.assertEqual(
            to_uri("abfs://container@acct.dfs.core.windows.net/wh", "container/wh/db"),
            "abfs://container@acct.dfs.core.windows.net/wh/db",
        )

        mock_abfs = MagicMock()

        def _ls(path, detail=False):
            if path == "container/wh":
                return [{"name": "container/wh/db", "type": "directory"}] if detail else ["container/wh/db"]
            if path == "container/wh/db":
                return [{"name": "container/wh/db/t1", "type": "directory"}] if detail else ["container/wh/db/t1"]
            if path == "container/wh/db/t1/metadata":
                return (
                    [{"name": "container/wh/db/t1/metadata/v1.metadata.json", "type": "file"}]
                    if detail
                    else ["container/wh/db/t1/metadata/v1.metadata.json"]
                )
            raise FileNotFoundError(path)

        mock_abfs.ls.side_effect = _ls
        mock_abfs.isdir.side_effect = lambda p: p in (
            "container/wh",
            "container/wh/db",
            "container/wh/db/t1",
            "container/wh/db/t1/metadata",
        )
        with patch("pyiceberg.io.fsspec.FsspecFileIO.get_fs", return_value=mock_abfs), patch(
            "engines.iceberg.catalog.hadoop.catalog.load_file_io",
            return_value=MagicMock(),
        ):
            cat = HadoopCatalog("abfs_cat", warehouse="abfs://container@acct.dfs.core.windows.net/wh")
            try:
                self.assertEqual(cat.list_namespaces(), [("db",)])
                self.assertEqual(cat.list_tables("db"), [("db", "t1")])
            finally:
                cat.close()

    def test_whitespace_only_numeric_s3_and_hdfs_properties_treated_as_unset(self):
        """Bug: whitespace-only numeric s3/hdfs properties raise ValueError instead of being treated as unset."""
        with patch("s3fs.S3FileSystem", return_value=MagicMock()):
            HadoopFileSystem(
                "s3a://mybucket/wh",
                {"s3.connect-timeout": "   ", "s3.request-timeout": "  ", "s3.anonymous": "true"},
            )
        with patch("fsspec.filesystem", return_value=MagicMock()) as mock_fsspec_fs:
            _build_hdfs_filesystem({"hdfs.host": "namenode", "hdfs.port": "   "})
            mock_fsspec_fs.assert_called_once_with("hdfs", host="namenode")

    def test_hdfs_abfs_and_unencoded_file_uri_preserve_hash_and_query(self):
        """Bug: urlparse truncates '#' fragments and '?' queries in HDFS/ABFS/file URIs."""
        self.assertEqual(strip_scheme("hdfs://namenode:8020/wh/db/tbl#1"), "/wh/db/tbl#1")
        self.assertEqual(strip_scheme("hdfs://namenode:8020/wh/db/tbl?v=1"), "/wh/db/tbl?v=1")
        self.assertEqual(
            strip_scheme("abfs://container@acct.dfs.core.windows.net/wh/db/tbl#1"),
            "container/wh/db/tbl#1",
        )
        self.assertNotEqual(
            canonical_lock_key("hdfs://namenode:8020/wh/db/tbl#1"),
            canonical_lock_key("hdfs://namenode:8020/wh/db/tbl"),
        )
        self.assertNotEqual(
            canonical_lock_key("abfs://container@acct.dfs.core.windows.net/wh/db/tbl#1"),
            canonical_lock_key("abfs://container@acct.dfs.core.windows.net/wh/db/tbl"),
        )
        norm_file = normalize_warehouse_location("file:///tmp/wh#1")
        self.assertTrue(
            "wh#1" in norm_file or "wh%231" in norm_file,
            f"normalize_warehouse_location dropped '#1': {norm_file!r}",
        )
        parent = parent_uri("file:///tmp/wh#1/db")
        self.assertIsNotNone(parent)
        self.assertTrue(
            "wh#1" in parent or "wh%231" in parent,
            f"parent_uri dropped '#1': {parent!r}",
        )

    def test_hdfs_write_bytes_creates_missing_parent_directories(self):
        """Bug: write_bytes skips makedirs for non-local schemes, failing on HDFS when parent is missing."""
        mock_hdfs = MagicMock()
        existing_dirs = {"/wh", "/wh/db"}

        def _makedirs(path, exist_ok=True):
            cur = path.rstrip("/")
            while cur and cur not in existing_dirs:
                existing_dirs.add(cur)
                cur = cur.rsplit("/", 1)[0]

        def _open(path, mode="rb"):
            parent = path.rsplit("/", 1)[0]
            if "w" in mode and parent not in existing_dirs:
                raise FileNotFoundError(f"Parent dir missing on HDFS: {parent}")
            buf = MagicMock()
            buf.__enter__.return_value = buf
            return buf

        mock_hdfs.exists.return_value = False
        mock_hdfs.makedirs.side_effect = _makedirs
        mock_hdfs.open.side_effect = _open

        with patch(
            "engines.iceberg.catalog.hadoop.filesystem._build_hdfs_filesystem",
            return_value=mock_hdfs,
        ):
            hfs = HadoopFileSystem("hdfs://namenode:8020/wh", {})
            hfs.write_bytes("hdfs://namenode:8020/wh/db/t1/metadata/tmp.metadata.json", b"{}")

        mock_hdfs.makedirs.assert_called_with("/wh/db/t1/metadata", exist_ok=True)
        self.assertIn("/wh/db/t1/metadata", existing_dirs)

    def test_hdfs_drop_namespace_uses_rmdir_instead_of_non_recursive_rm(self):
        """Bug: non-recursive delete on HDFS calls fs.rm(..., recursive=False) instead of fs.rmdir(...)."""
        mock_hdfs = MagicMock()
        existing_dirs = {"/wh", "/wh/db"}

        def _rm(path, recursive=False):
            if not recursive and path in existing_dirs:
                raise IsADirectoryError(path)
            existing_dirs.discard(path)

        def _rmdir(path):
            if path not in existing_dirs:
                raise FileNotFoundError(path)
            existing_dirs.remove(path)

        mock_hdfs.rm.side_effect = _rm
        mock_hdfs.rmdir.side_effect = _rmdir
        mock_hdfs.isdir.side_effect = lambda p: p in existing_dirs
        mock_hdfs.ls.side_effect = lambda p, detail=False: (
            [] if p in existing_dirs else (_ for _ in ()).throw(FileNotFoundError(p))
        )

        with patch(
            "engines.iceberg.catalog.hadoop.filesystem._build_hdfs_filesystem",
            return_value=mock_hdfs,
        ), patch(
            "engines.iceberg.catalog.hadoop.catalog.load_file_io",
            return_value=MagicMock(),
        ):
            cat = HadoopCatalog("hdfs_drop", warehouse="hdfs://namenode:8020/wh")
            try:
                cat.drop_namespace("db")
            finally:
                cat.close()

        mock_hdfs.rmdir.assert_called_once_with("/wh/db")
        self.assertNotIn("/wh/db", existing_dirs)

    def test_posix_not_a_directory_error_returns_false_in_is_directory_and_is_table_dir(self):
        """Bug: is_directory and _is_table_dir only catch FileNotFoundError, crashing on NotADirectoryError (ENOTDIR)."""
        wh_path = os.path.join(self.tmpdir, "wh_enotdir")
        os.makedirs(wh_path, exist_ok=True)
        with HadoopCatalog("enotdir", warehouse=wh_path) as cat:
            with patch(
                "engines.iceberg.catalog.hadoop.filesystem.os.stat",
                side_effect=NotADirectoryError("ENOTDIR"),
            ):
                self.assertFalse(cat._hadoop_fs.is_directory(os.path.join(wh_path, "file", "sub")))
            with patch.object(
                cat._hadoop_fs,
                "list_dir",
                side_effect=NotADirectoryError("ENOTDIR"),
            ):
                self.assertFalse(cat._is_table_dir(os.path.join(wh_path, "file")))

    def test_whitespace_only_s3_string_properties_treated_as_unset(self):
        """Bug: _build_s3_filesystem forwards whitespace-only strings as endpoint/proxy/region/creds/SSE."""
        from engines.iceberg.catalog.hadoop.filesystem import _build_s3_filesystem

        captured: dict = {}
        with patch("s3fs.S3FileSystem", side_effect=lambda **kw: captured.update(kw) or MagicMock()):
            _build_s3_filesystem(
                {
                    "s3.endpoint": "   ",
                    "s3.proxy-uri": "  ",
                    "s3.region": "  ",
                    "s3.access-key-id": "  ",
                    "s3.secret-access-key": "  ",
                    "s3.session-token": "  ",
                    "s3.profile-name": "  ",
                    "s3.sse.type": "  ",
                    "s3.sse.key": "  ",
                    "ca_cert": "  ",
                }
            )

        self.assertEqual(captured["client_kwargs"], {})
        self.assertEqual(captured["config_kwargs"], {})
        self.assertNotIn("key", captured)
        self.assertNotIn("secret", captured)
        self.assertNotIn("token", captured)
        self.assertNotIn("profile", captured)
        self.assertNotIn("s3_additional_kwargs", captured)

    def test_file_uri_join_and_to_uri_round_trip_colon_consistently(self):
        """Bug: join_uri encodes ':' as '%3A' while to_uri leaves ':' unencoded, breaking canonical equality."""
        from engines.iceberg.catalog.hadoop.catalog import _canonicalize_table_location
        from engines.iceberg.catalog.hadoop.filesystem import join_uri

        u1 = join_uri("file:///tmp/wh", "ns:1", "t:1")
        u2 = to_uri("file:///tmp/wh", strip_scheme(u1))
        self.assertEqual(_canonicalize_table_location(u1), _canonicalize_table_location(u2))
        self.assertEqual(u1, u2)

    def test_hdfs_uri_authority_forwarded_and_viewfs_supported(self):
        """Bug: _build_hdfs_filesystem ignores host/port from URI and viewfs raises ValueError."""
        captured: list[tuple[str, dict]] = []

        def _fake_fs(proto: str, **kw):
            captured.append((proto, kw))
            return MagicMock()

        with patch("engines.iceberg.catalog.hadoop.filesystem.fsspec.filesystem", side_effect=_fake_fs):
            hfs = HadoopFileSystem("hdfs://nn1.example.com:8020/wh", {})
            self.assertGreaterEqual(len(captured), 1)
            self.assertEqual(captured[0][0], "hdfs")
            self.assertEqual(captured[0][1].get("host"), "nn1.example.com")
            self.assertEqual(captured[0][1].get("port"), 8020)

            fs1 = hfs.get_fs_for_uri("hdfs://nn1.example.com:8020/wh")
            fs2 = hfs.get_fs_for_uri("hdfs://nn2.example.com:9000/other")
            self.assertIsNot(fs1, fs2)
            self.assertEqual(captured[-1][1].get("host"), "nn2.example.com")
            self.assertEqual(captured[-1][1].get("port"), 9000)

            hfs_viewfs = HadoopFileSystem("viewfs://cluster1/wh", {})
            self.assertIsNotNone(hfs_viewfs.fs)

    def test_normalize_file_io_properties_strips_whitespace_timeout_role_and_retry_keys(self):
        """Bug: normalize_file_io_properties leaves whitespace-only timeout/role/retry keys intact."""
        from engines.iceberg.catalog.hadoop.filesystem import normalize_file_io_properties

        keys = (
            "s3.connect-timeout",
            "s3.request-timeout",
            "s3.role-arn",
            "client.role-arn",
            "s3.role-session-name",
            "client.role-session-name",
            "s3.retry-strategy-impl",
        )
        normalized = normalize_file_io_properties(
            {
                "s3.connect-timeout": "   ",
                "s3.request-timeout": "  ",
                "s3.role-arn": "   ",
                "client.role-arn": " ",
                "s3.role-session-name": "  ",
                "client.role-session-name": "  ",
                "s3.retry-strategy-impl": "   ",
            }
        )
        for key in keys:
            self.assertNotIn(key, normalized)

    def test_strip_scheme_and_canonical_lock_key_preserve_unc_file_uri_host(self):
        """Bug: strip_scheme() and canonical_lock_key() drop the host/authority of file://host/share URIs."""
        self.assertIn("fileserver", strip_scheme("file://fileserver/share/wh"))
        self.assertNotEqual(
            canonical_lock_key("file://hostA/share/wh"),
            canonical_lock_key("file://hostB/share/wh"),
        )

    def test_hdfs_and_viewfs_authorityless_warehouse_uris_supported(self):
        """Bug: normalize_warehouse_location rejects hdfs:/// and viewfs:/// and parent_uri emits 'hdfs://'."""
        self.assertEqual(normalize_warehouse_location("hdfs:///warehouse"), "hdfs:///warehouse")
        self.assertEqual(normalize_warehouse_location("viewfs:///warehouse"), "viewfs:///warehouse")
        self.assertEqual(parent_uri("hdfs:///wh"), "hdfs:///")

    def test_normalize_file_io_properties_strips_surrounding_whitespace(self):
        """Bug: normalize_file_io_properties leaves leading/trailing whitespace in S3 endpoint/region/creds."""
        from engines.iceberg.catalog.hadoop.filesystem import normalize_file_io_properties

        normalized = normalize_file_io_properties(
            {
                "s3.endpoint": " http://localhost:4566 ",
                "s3.region": " us-east-1 ",
                "s3.access-key-id": " floci ",
                "s3.secret-access-key": " floci ",
            }
        )
        self.assertEqual(normalized["s3.endpoint"], "http://localhost:4566")
        self.assertEqual(normalized["s3.region"], "us-east-1")
        self.assertEqual(normalized["s3.access-key-id"], "floci")
        self.assertEqual(normalized["s3.secret-access-key"], "floci")

    def test_wasb_and_wasbs_treated_as_object_stores_for_cache_and_rename(self):
        """Bug: wasb/wasbs are omitted from _OBJECT_STORE_SCHEMES, skipping cache invalidation and using exists()."""
        from engines.iceberg.catalog.hadoop.filesystem import is_object_store_scheme

        self.assertTrue(is_object_store_scheme("wasb"))
        self.assertTrue(is_object_store_scheme("wasbs"))

        mock_adlfs = MagicMock()
        mock_adlfs.exists.side_effect = (
            lambda p: p.rstrip("/") == "container/wh/db/t/metadata/v2.metadata.json"
        )
        mock_adlfs.isfile.return_value = False
        mock_adlfs.isdir.side_effect = (
            lambda p: p.rstrip("/") == "container/wh/db/t/metadata/v2.metadata.json"
        )

        with patch("pyiceberg.io.fsspec.FsspecFileIO.get_fs", return_value=mock_adlfs):
            hfs = HadoopFileSystem("wasbs://container@account.blob.core.windows.net/wh", {})
            ok = hfs.rename_if_absent(
                "wasbs://container@account.blob.core.windows.net/wh/db/t/metadata/tmp.metadata.json",
                "wasbs://container@account.blob.core.windows.net/wh/db/t/metadata/v2.metadata.json",
            )
            self.assertTrue(ok)
            mock_adlfs.invalidate_cache.assert_called()

    def test_to_uri_round_trips_unc_file_uri_without_doubling_host(self):
        """Bug: to_uri() doubles the host when reconstructing a UNC file:// URI from strip_scheme()."""
        base = "file://fileserver/share/wh"
        child = "file://fileserver/share/wh/db"
        self.assertEqual(to_uri(base, strip_scheme(child)), child)

    def test_canonical_lock_key_matches_bare_unc_path_and_file_unc_uri(self):
        """Bug: canonical_lock_key() emits different keys for bare UNC paths and equivalent file:// UNC URIs."""
        self.assertEqual(
            canonical_lock_key(r"\\fileserver\share\wh\db\t"),
            canonical_lock_key("file://fileserver/share/wh/db/t"),
        )

    def test_join_uri_preserves_triple_slash_for_authorityless_hdfs_and_viewfs_roots(self):
        """Bug: join_uri() collapses authorityless hdfs:/// and viewfs:/// roots to single-slash URIs."""
        for scheme in ("hdfs", "viewfs"):
            root = normalize_warehouse_location(f"{scheme}:///")
            self.assertEqual(join_uri(root, "db", "tbl"), f"{scheme}:///db/tbl")

    def test_list_dir_filters_self_entry_on_windows_despite_slash_mismatch(self):
        """Bug: list_dir() leaks a regular file as its own child when fs.ls() uses '/' and path uses '\\'."""
        regular_file = Path(self.tmpdir) / "regular.txt"
        regular_file.write_text("hi")
        hfs = HadoopFileSystem(self.tmpdir, {})
        if os.name == "nt":
            self.assertEqual(hfs.list_dir(str(regular_file), detail=True), [])
            self.assertEqual(hfs.list_dir(str(regular_file), detail=False), [])
        else:
            mock_local = MagicMock()
            mock_local.ls.return_value = [{"name": "C:/wh/regular.txt", "type": "file"}]
            with patch.object(hfs, "get_fs_for_uri", return_value=mock_local):
                self.assertEqual(hfs.list_dir(r"C:\wh\regular.txt", detail=True), [])

    def test_normalize_file_io_properties_drops_whitespace_only_s3_bool_keys(self):
        """Bug: normalize_file_io_properties() leaves whitespace-only S3 bool strings intact, blocking derivation."""
        normalized = normalize_file_io_properties(
            {
                "s3.anonymous": "   ",
                "s3.force-virtual-addressing": "   ",
                "s3.path-style-access": "true",
                "s3.resolve-region": "   ",
            }
        )
        self.assertNotIn("s3.anonymous", normalized)
        self.assertNotIn("s3.resolve-region", normalized)
        self.assertEqual(normalized.get("s3.force-virtual-addressing"), "false")


if __name__ == "__main__":
    unittest.main()
