from __future__ import annotations
import typing as t
import re
from abc import ABC, abstractmethod
from fsspec.implementations.arrow import HadoopFileSystem
from s3fs import S3FileSystem

if t.TYPE_CHECKING:
    from fsspec import AbstractFileSystem

from engines.fs.cursor import FileSystemCursor
from utils.ssl import TrustStoreManager


class FileSystemConnection(ABC):
    def __init__(self):
        if type(self) is FileSystemConnection:
            raise TypeError("FileSystemConnection is an abstract class and cannot be instantiated directly.")
        self._fs: t.Optional[AbstractFileSystem] = None

    @property
    @abstractmethod
    def fs(self) -> AbstractFileSystem:
        # Reference: https://filesystem-spec.readthedocs.io/en/latest/api.html#built-in-implementations
        pass

    def get_fs(self) -> AbstractFileSystem:
        return self.fs

    @abstractmethod
    def ping(self) -> None:
        pass

    @abstractmethod
    def exists(self, file_path: str) -> bool:
        pass

    def cursor(self) -> FileSystemCursor:
        return FileSystemCursor(fs=self.fs)
    
    def commit(self) -> None:
        """
        Satisfies PEP-249 DB-API requirements for Pandas.
        Filesystem connections do not manage multi-statement transactions, so this is a no-op.
        """
        pass

    def rollback(self) -> None:
        """
        Satisfies PEP-249 DB-API requirements for Pandas error-handling.
        Filesystem connections do not manage multi-statement transactions, so this is a no-op.
        """
        pass

    def close(self) -> None:
        """Closes the connection object and releases the underlying filesystem reference."""
        fs = self._fs
        self._fs = None
        if fs is None:
            return
        if hasattr(fs, "close"):
            try:
                fs.close()
            except Exception:
                pass
        elif hasattr(fs, "close_session") and getattr(fs, "_s3creator", None) is not None:
            try:
                fs.close_session(fs.loop, fs._s3creator)
                fs._s3creator = None
                fs._s3 = None
            except Exception:
                pass

class HDFSConnection(FileSystemConnection):
    def __init__(self, host: str = "default", port: int = 0,
                 user: t.Optional[str] = None, kerb_ticket: t.Optional[str] = None,
                 replication: int = 3,
                 extra_conf: t.Optional[t.Dict[str, t.Any]] = None):
        super().__init__()
        self.host = host
        self.port = port
        self.user = user
        self.kerb_ticket = kerb_ticket
        self.replication = replication
        self.extra_conf = extra_conf

        self._fs: t.Optional[HadoopFileSystem] = None

    @property
    def fs(self) -> HadoopFileSystem:
        if self._fs is None:
            extra_conf = dict(self.extra_conf or {})
            if self.replication:
                extra_conf.setdefault("dfs.replication", str(self.replication))
            self._fs = HadoopFileSystem(
                host=self.host,
                port=self.port,
                user=self.user,
                kerb_ticket=self.kerb_ticket,
                replication=self.replication,
                extra_conf=extra_conf,
            )

        return self._fs
    
    def ping(self) -> None:
        self.fs.ls("/", detail=False)

    def exists(self, file_path: str) -> bool:
        if not file_path or not file_path.strip():
            return False
        cleaned_path = re.sub(r'^hdfs://(?:[^/]+)?', '', file_path, flags=re.IGNORECASE) or '/'
        try:
            if len(self.fs.ls(cleaned_path, detail=False)) > 0:
                return True
        except FileNotFoundError:
            return False
        except OSError:
            pass
        try:
            self.fs.info(cleaned_path)
            return True
        except (FileNotFoundError, OSError):
            return False

class S3Connection(FileSystemConnection):
    def __init__(self, endpoint_url: t.Optional[str] = None,
                 s3_access_key_id: t.Optional[str] = None, s3_secret_access_key: t.Optional[str] = None,
                 client_config: t.Optional[t.Dict[str, t.Any]] = None,
                 ca_cert: t.Optional[str] = None):
        super().__init__()
        self.endpoint_url = endpoint_url
        self.s3_access_key_id = s3_access_key_id
        self.s3_secret_access_key = s3_secret_access_key
        self.client_config = client_config or {}
        self.ca_cert = ca_cert

        self._fs: t.Optional[S3FileSystem] = None

    @property
    def fs(self) -> S3FileSystem:
        if self._fs is None:
            client_kwargs = dict(self.client_config)
            s3a_kwargs = {k: client_kwargs.pop(k) for k in list(client_kwargs) if k.startswith("fs.s3a.")}
            cfg_key = client_kwargs.pop("aws_access_key_id", None)
            cfg_secret = client_kwargs.pop("aws_secret_access_key", None)
            cfg_endpoint = client_kwargs.pop("endpoint_url", None)
            cfg_anon = client_kwargs.pop("anon", None)
            cfg_profile = client_kwargs.pop("profile", None)
            cfg_token = client_kwargs.pop("token", None)
            cfg_aws_session_token = client_kwargs.pop("aws_session_token", None)
            cfg_session_token = client_kwargs.pop("session_token", None)

            key = s3a_kwargs.get("fs.s3a.access.key") or self.s3_access_key_id or cfg_key
            secret = s3a_kwargs.get("fs.s3a.secret.key") or self.s3_secret_access_key or cfg_secret
            endpoint_url = s3a_kwargs.get("fs.s3a.endpoint") or self.endpoint_url or cfg_endpoint
            token = s3a_kwargs.get("fs.s3a.session.token") or cfg_token or cfg_aws_session_token or cfg_session_token
            s3a_region = s3a_kwargs.get("fs.s3a.endpoint.region")
            if s3a_region and "region_name" not in client_kwargs:
                client_kwargs["region_name"] = s3a_region
            if cfg_anon is not None:
                anon = cfg_anon if isinstance(cfg_anon, bool) else str(cfg_anon).lower() == "true"
            else:
                anon = not (key and secret) and not token and not cfg_profile

            if self.ca_cert and "verify" not in client_kwargs:
                client_kwargs["verify"] = TrustStoreManager.get_or_create_pem_bundle([self.ca_cert])

            # Enforce path-style access and socket resilience for SeaweedFS/MinIO
            raw_config_kwargs = client_kwargs.pop("config_kwargs", None)
            config_kwargs: t.Dict[str, t.Any] = dict(raw_config_kwargs) if raw_config_kwargs else {}
            config_kwargs.setdefault("max_pool_connections", 50)
            config_kwargs.setdefault("connect_timeout", 60)
            config_kwargs.setdefault("read_timeout", 60)
            config_kwargs.setdefault("retries", {"max_attempts": 5, "mode": "adaptive"})
            config_kwargs.setdefault("s3", {"addressing_style": "path"})

            fs_kwargs: t.Dict[str, t.Any] = {
                "endpoint_url": endpoint_url,
                "key": key,
                "secret": secret,
                "anon": anon,
                "use_listings_cache": False,
                "version_aware": False,
                "skip_instance_cache": True,
                "default_cache_type": "readahead",  # Avoids erratic micro-range requests
                "client_kwargs": client_kwargs,
                "config_kwargs": config_kwargs,
            }
            if token is not None:
                fs_kwargs["token"] = token
            if cfg_profile is not None:
                fs_kwargs["profile"] = cfg_profile

            self._fs = S3FileSystem(**fs_kwargs)

        return self._fs
    
    def ping(self) -> None:
        self.fs.call_s3('list_buckets')

    def exists(self, file_path: str) -> bool:
        if not file_path or not file_path.strip():
            return False
        stripped_path = re.sub(r'^s3[a-z]?://', '', file_path, flags=re.IGNORECASE)
        if not stripped_path or not stripped_path.strip("/"):
            return False
        try:
            # Fast existence check avoiding 404 HEAD retries on SeaweedFS/MinIO
            if len(self.fs.ls(stripped_path, detail=False)) > 0:
                return True
        except (FileNotFoundError, OSError):
            return False
        try:
            self.fs.info(stripped_path)
            return True
        except (FileNotFoundError, OSError):
            return False