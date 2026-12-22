import unittest
from unittest.mock import MagicMock, patch

from engines.fs.clients import HDFSConnection, S3Connection


class TestHDFSConnection(unittest.TestCase):
    def test_hdfs_fs_passes_dfs_replication_in_extra_conf(self):
        caller_extra_conf = {"dfs.blocksize": "134217728"}
        with patch("engines.fs.clients.HadoopFileSystem") as mock_hdfs:
            conn = HDFSConnection(
                host="nn",
                port=8020,
                replication=5,
                extra_conf=caller_extra_conf,
            )
            _ = conn.fs

        kwargs = mock_hdfs.call_args.kwargs
        self.assertEqual(kwargs["extra_conf"]["dfs.replication"], "5")
        self.assertEqual(kwargs["extra_conf"]["dfs.blocksize"], "134217728")
        self.assertEqual(caller_extra_conf, {"dfs.blocksize": "134217728"})

    def test_hdfs_exists_handles_files_empty_dirs_schemes_and_empty_path(self):
        conn = HDFSConnection()
        mock_fs = MagicMock()

        def fake_ls(path, detail=False):
            if path == "/data/a.csv":
                raise OSError("Not a directory")
            if path == "/empty":
                return []
            if path == "/":
                return ["/user"]
            if path == "/data/b.csv":
                return ["/data/b.csv"]
            raise FileNotFoundError(path)

        def fake_info(path):
            if path in ("/data/a.csv", "/empty", "/"):
                return {"name": path, "type": "file" if path == "/data/a.csv" else "directory"}
            raise FileNotFoundError(path)

        mock_fs.ls.side_effect = fake_ls
        mock_fs.info.side_effect = fake_info
        conn._fs = mock_fs

        self.assertTrue(conn.exists("hdfs://nn:8020/data/a.csv"))
        self.assertTrue(conn.exists("hdfs://nn:8020/empty"))
        self.assertTrue(conn.exists("HDFS://nn:8020/data/b.csv"))
        self.assertFalse(conn.exists("hdfs://nn:8020/missing.csv"))
        self.assertFalse(conn.exists(""))
        self.assertFalse(conn.exists("   "))


class TestS3Connection(unittest.TestCase):
    def test_s3_fs_forwards_client_config_credentials_without_mutating_caller_config(self):
        caller_cfg_kwargs = {"connect_timeout": 10}
        client_config = {
            "aws_access_key_id": "AK",
            "aws_secret_access_key": "SK",
            "endpoint_url": "http://cfg-endpoint:9000",
            "config_kwargs": caller_cfg_kwargs,
        }
        with patch("engines.fs.clients.S3FileSystem") as mock_s3:
            conn = S3Connection(endpoint_url="http://explicit:9000", client_config=client_config)
            _ = conn.fs

        kwargs = mock_s3.call_args.kwargs
        self.assertEqual(kwargs["key"], "AK")
        self.assertEqual(kwargs["secret"], "SK")
        self.assertEqual(kwargs["endpoint_url"], "http://explicit:9000")
        self.assertIs(kwargs["anon"], False)
        self.assertIs(kwargs["skip_instance_cache"], True)
        self.assertEqual(caller_cfg_kwargs, {"connect_timeout": 10})

        with patch("engines.fs.clients.S3FileSystem") as mock_s3_none:
            conn_none = S3Connection(client_config={"config_kwargs": None})
            _ = conn_none.fs
            self.assertTrue(mock_s3_none.called)
            self.assertIs(mock_s3_none.call_args.kwargs["anon"], True)

    def test_s3_fs_honors_explicit_anon_token_and_profile(self):
        with self.subTest("explicit_anon_false"):
            with patch("engines.fs.clients.S3FileSystem") as mock_s3:
                conn = S3Connection(client_config={"anon": False})
                _ = conn.fs
                self.assertIs(mock_s3.call_args.kwargs["anon"], False)

        with self.subTest("session_token"):
            with patch("engines.fs.clients.S3FileSystem") as mock_s3:
                conn = S3Connection(client_config={"aws_session_token": "TOK"})
                _ = conn.fs
                kwargs = mock_s3.call_args.kwargs
                self.assertIs(kwargs["anon"], False)
                self.assertEqual(kwargs["token"], "TOK")

        with self.subTest("profile"):
            with patch("engines.fs.clients.S3FileSystem") as mock_s3:
                conn = S3Connection(client_config={"profile": "my-prof"})
                _ = conn.fs
                kwargs = mock_s3.call_args.kwargs
                self.assertIs(kwargs["anon"], False)
                self.assertEqual(kwargs["profile"], "my-prof")

    def test_s3_exists_handles_schemes_empty_dirs_missing_keys_and_empty_path(self):
        conn = S3Connection()
        mock_fs = MagicMock()

        def fake_ls(path, detail=False):
            if path == "bucket/a.csv":
                return ["bucket/a.csv"]
            if path == "bucket/empty":
                return []
            if path == "":
                return ["my-bucket"]
            raise FileNotFoundError(path)

        def fake_info(path):
            if path == "bucket/empty":
                return {"name": path, "type": "directory"}
            raise FileNotFoundError(path)

        mock_fs.ls.side_effect = fake_ls
        mock_fs.info.side_effect = fake_info
        conn._fs = mock_fs

        self.assertTrue(conn.exists("S3A://bucket/a.csv"))
        self.assertTrue(conn.exists("s3://bucket/empty"))
        self.assertFalse(conn.exists("s3://bucket/missing.csv"))
        self.assertFalse(conn.exists(""))
        self.assertFalse(conn.exists("s3://"))

    def test_s3_close_clears_fs_and_invokes_session_cleanup(self):
        with self.subTest("close_method"):
            conn = S3Connection()
            mock_fs = MagicMock()
            conn._fs = mock_fs
            conn.close()
            self.assertIsNone(conn._fs)
            mock_fs.close.assert_called_once()

        with self.subTest("close_session_fallback"):
            conn = S3Connection()
            mock_fs = MagicMock(spec=["close_session", "loop", "_s3creator", "_s3"])
            mock_fs.loop = object()
            creator = object()
            mock_fs._s3creator = creator
            mock_fs._s3 = object()
            conn._fs = mock_fs

            conn.close()
            self.assertIsNone(conn._fs)
            mock_fs.close_session.assert_called_once_with(mock_fs.loop, creator)
            self.assertIsNone(mock_fs._s3creator)
            self.assertIsNone(mock_fs._s3)

    def test_s3_fs_strips_hadoop_s3a_keys_from_client_kwargs_and_honors_overrides(self):
        caller_cfg = {
            "fs.s3a.endpoint": "http://localhost:4566",
            "fs.s3a.access.key": "ak",
            "fs.s3a.secret.key": "sk",
            "fs.s3a.endpoint.region": "us-east-1",
            "fs.s3a.path.style.access": "true",
        }
        snapshot = dict(caller_cfg)
        with patch("engines.fs.clients.S3FileSystem") as mock_s3:
            conn = S3Connection(
                endpoint_url="https://s3.us-east-1.amazonaws.com",
                client_config=caller_cfg,
            )
            _ = conn.fs

        kwargs = mock_s3.call_args.kwargs
        self.assertEqual(kwargs["endpoint_url"], "http://localhost:4566")
        self.assertEqual(kwargs["key"], "ak")
        self.assertEqual(kwargs["secret"], "sk")
        self.assertIs(kwargs["anon"], False)
        self.assertEqual(kwargs["client_kwargs"].get("region_name"), "us-east-1")
        self.assertFalse(
            any(k.startswith("fs.s3a.") for k in kwargs["client_kwargs"]),
            msg=f"Unexpected Hadoop keys leaked into client_kwargs: {kwargs['client_kwargs']}",
        )
        self.assertEqual(caller_cfg, snapshot)
