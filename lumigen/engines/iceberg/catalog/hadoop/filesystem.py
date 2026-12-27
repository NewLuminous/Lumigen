"""Multi-scheme filesystem adapter and URI/property helpers for HadoopCatalog."""

from __future__ import annotations

import errno
import logging
import os
import posixpath
import threading
import typing as t
from functools import lru_cache
from urllib.parse import quote, unquote, urlparse
from urllib.request import url2pathname

import fsspec
from fsspec.implementations.local import LocalFileSystem
from pyiceberg.io import (
    AWS_ACCESS_KEY_ID,
    AWS_PROFILE_NAME,
    AWS_REGION,
    AWS_ROLE_ARN,
    AWS_ROLE_SESSION_NAME,
    AWS_SECRET_ACCESS_KEY,
    AWS_SESSION_TOKEN,
    HDFS_HOST,
    HDFS_KERB_TICKET,
    HDFS_PORT,
    HDFS_USER,
    S3_ACCESS_KEY_ID,
    S3_ANONYMOUS,
    S3_CONNECT_TIMEOUT,
    S3_ENDPOINT,
    S3_FORCE_VIRTUAL_ADDRESSING,
    S3_PROFILE_NAME,
    S3_PROXY_URI,
    S3_REGION,
    S3_REQUEST_TIMEOUT,
    S3_RESOLVE_REGION,
    S3_RETRY_STRATEGY_IMPL,
    S3_ROLE_ARN,
    S3_ROLE_SESSION_NAME,
    S3_SECRET_ACCESS_KEY,
    S3_SERVER_SIDE_ENCRYPTION,
    S3_SESSION_TOKEN,
    S3_SIGNER,
    S3_SSE_KMS_KEY_ID,
)
from pyiceberg.utils.properties import get_first_property_value

logger = logging.getLogger(__name__)

_TRUE_STRINGS = frozenset({"true", "1", "yes", "y", "t", "on"})
_FALSE_STRINGS = frozenset({"false", "0", "no", "n", "f", "off"})
_S3_SCHEMES = frozenset({"s3", "s3a", "s3n"})
_LOCAL_SCHEMES = frozenset({"", "file"})
_OBJECT_STORE_SCHEMES = frozenset({"s3", "s3a", "s3n", "gs", "gcs", "abfs", "abfss", "wasb", "wasbs"})
_ADLS_SCHEMES = frozenset({"abfs", "abfss", "wasb", "wasbs"})

S3_PATH_STYLE_ACCESS = "s3.path-style-access"
S3_SSE_TYPE = "s3.sse.type"
S3_SSE_KEY = "s3.sse.key"


def parse_bool(value: t.Any, default: bool = False) -> bool:
    """Parse Iceberg/Spark-style boolean configuration values flexibly."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    raw = str(value).strip().lower()
    if not raw:
        return default
    if raw in _TRUE_STRINGS:
        return True
    if raw in _FALSE_STRINGS:
        return False
    return default


def parse_bool_optional(value: t.Any) -> bool | None:
    """Parse a boolean value, returning None if unset or unrecognized."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    raw = str(value).strip().lower()
    if raw in _TRUE_STRINGS:
        return True
    if raw in _FALSE_STRINGS:
        return False
    return None


def _is_windows_drive_path(path: str) -> bool:
    """Detect Windows drive-letter paths (e.g., ``C:\\wh`` or ``C:/wh``) on any OS."""
    if len(path) >= 2 and path[0].isalpha() and path[1] == ":":
        return len(path) == 2 or path[2] in ("\\", "/")
    drive, _ = os.path.splitdrive(path)
    return drive != ""


def extract_scheme(uri: str) -> str:
    """Return lowercase URI scheme, ``'file'`` for file URIs, or ``''`` for bare local paths."""
    if not uri or _is_windows_drive_path(uri):
        return ""
    parsed = urlparse(uri)
    scheme = parsed.scheme.lower()
    if len(scheme) == 1 and uri[1:2] == ":":
        return ""
    return scheme


def is_local_scheme(scheme: str) -> bool:
    return scheme.lower() in _LOCAL_SCHEMES


def is_s3_scheme(scheme: str) -> bool:
    return scheme.lower() in _S3_SCHEMES


def is_object_store_scheme(scheme: str) -> bool:
    return scheme.lower() in _OBJECT_STORE_SCHEMES


def _split_uri_authority_and_path(uri: str) -> tuple[str, str, str]:
    """Split a URI into ``(scheme, netloc, path)`` without truncating ``#`` or ``?``."""
    idx = uri.find("://")
    if idx == -1:
        scheme = extract_scheme(uri)
        return scheme, "", uri[len(scheme) + 1 :] if scheme else uri
    scheme = uri[:idx].lower()
    rest = uri[idx + 3 :]
    slash = rest.find("/")
    if slash == -1:
        return scheme, rest, ""
    return scheme, rest[:slash], rest[slash:]


def _split_abfs_netloc(netloc: str) -> tuple[str | None, str]:
    """Split an ABFS netloc into ``(username, host)`` without invoking ``urlparse``."""
    if "@" in netloc:
        user, host = netloc.split("@", 1)
        return user, host
    return None, netloc


def normalize_warehouse_location(raw: t.Any) -> str:
    """Validate and strip trailing slashes from warehouse without corrupting root paths."""
    if raw is None or not isinstance(raw, str):
        raise ValueError("Warehouse location must be provided in properties.")
    loc = raw.strip()
    if not loc:
        raise ValueError("Warehouse location must be provided in properties.")

    if _is_windows_drive_path(loc):
        stripped = loc.rstrip("/\\")
        if len(stripped) == 2 and stripped[1] == ":":
            sep = "\\" if "\\" in loc else "/"
            return stripped + sep
        return stripped

    scheme = extract_scheme(loc)
    if scheme == "":
        stripped = loc.rstrip("/")
        return stripped if stripped else "/"

    if scheme == "file":
        # Preserve file:/// and file:///C:/ roots, normalize scheme casing, and reject empty paths.
        _, netloc, path = _split_uri_authority_and_path(loc)
        if not path:
            raise ValueError(f"Warehouse location must include a path: {raw!r}")
        path = path.replace("#", "%23").replace("?", "%3F")
        path_stripped = path.rstrip("/")
        if not path_stripped:
            return f"file://{netloc}/"
        if (
            len(path_stripped) == 3
            and path_stripped[0] == "/"
            and path_stripped[1].isalpha()
            and path_stripped[2] == ":"
        ):
            return f"file://{netloc}{path_stripped}/"
        return f"file://{netloc}{path_stripped}"

    # Remote URI schemes (s3a://bucket/, hdfs://host:port/, etc.)
    _, netloc, path = _split_uri_authority_and_path(loc)
    prefix = f"{scheme}://"
    if scheme in ("hdfs", "viewfs"):
        if not netloc and not path:
            raise ValueError(f"Warehouse location must include a bucket or host: {raw!r}")
        if loc.lower().startswith(prefix):
            rest = loc[len(prefix) :]
        else:
            rest = loc
        if any(ch in rest for ch in ("#", "?")):
            raise ValueError(f"Warehouse location must not contain '#' or '?': {raw!r}")
        if not netloc:
            path_stripped = path.rstrip("/") or "/"
            return f"{scheme}://{path_stripped}"
        return f"{prefix}{rest.rstrip('/')}" if loc.lower().startswith(prefix) else rest.rstrip("/")
    if not netloc:
        raise ValueError(f"Warehouse location must include a bucket or host: {raw!r}")
    if loc.lower().startswith(prefix):
        rest = loc[len(prefix) :].rstrip("/")
        if any(ch in rest for ch in ("#", "?")):
            raise ValueError(f"Warehouse location must not contain '#' or '?': {raw!r}")
        return f"{prefix}{rest}"
    if any(ch in loc for ch in ("#", "?")):
        raise ValueError(f"Warehouse location must not contain '#' or '?': {raw!r}")
    return loc.rstrip("/")


def _parse_optional_float(properties: t.Mapping[str, t.Any], key: str) -> float | None:
    raw = properties.get(key)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    if isinstance(raw, bool):
        raise ValueError(f"Expected float for {key}, got boolean {raw!r}")
    return float(str(raw).strip())


def _parse_optional_int(properties: t.Mapping[str, t.Any], key: str) -> int | None:
    raw = properties.get(key)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    if isinstance(raw, bool):
        raise ValueError(f"Expected integer for {key}, got boolean {raw!r}")
    return int(str(raw).strip())


def _parse_optional_str(properties: t.Mapping[str, t.Any], key: str) -> str | None:
    raw = properties.get(key)
    if raw is None:
        return None
    text = str(raw).strip()
    return text if text else None


def strip_scheme(uri: str) -> str:
    """Strip URI scheme to produce the path accepted by the underlying fsspec filesystem."""
    if _is_windows_drive_path(uri):
        return uri
    scheme = extract_scheme(uri)
    if scheme == "":
        return uri
    if scheme == "file":
        _, netloc, path = _split_uri_authority_and_path(uri)
        local_path = url2pathname(path)
        if netloc and netloc.lower() != "localhost":
            rel_path = local_path.lstrip("/\\")
            if os.name == "nt":
                return f"\\\\{netloc}\\{rel_path}"
            return f"//{netloc}/{rel_path}"
        return local_path
    if scheme in ("hdfs", "viewfs"):
        _, _, path = _split_uri_authority_and_path(uri)
        return path.rstrip("/") or "/"
    if scheme in _ADLS_SCHEMES:
        _, netloc, path = _split_uri_authority_and_path(uri)
        username, _ = _split_abfs_netloc(netloc)
        if username:
            return f"{username}{path}".rstrip("/")
        return f"{netloc}{path}".rstrip("/")
    prefix = f"{scheme}://"
    if uri.lower().startswith(prefix):
        return uri[len(prefix) :].rstrip("/")
    return uri.rstrip("/")


def join_uri(base_uri: str, *parts: str) -> str:
    """Join path segments onto ``base_uri`` while preserving its exact scheme."""
    clean_parts = [p.strip("/\\") for p in parts if p and p.strip("/\\")]
    if not clean_parts:
        return base_uri

    if _is_windows_drive_path(base_uri):
        sep = "\\" if ("\\" in base_uri and "/" not in base_uri) else "/"
        base = base_uri.rstrip("/\\")
        return sep.join([base, *clean_parts])

    scheme = extract_scheme(base_uri)
    if scheme == "":
        base = base_uri.rstrip("/")
        if not base:
            return "/" + "/".join(clean_parts)
        return "/".join([base, *clean_parts])

    if scheme == "file":
        encoded_parts = [quote(p, safe="") for p in clean_parts]
        base = base_uri.rstrip("/")
        if base in ("file:", "file://"):
            return "file:///" + "/".join(encoded_parts)
        return "/".join([base, *encoded_parts])

    if scheme in ("hdfs", "viewfs"):
        base = base_uri.rstrip("/")
        if base in (f"{scheme}:", f"{scheme}://"):
            return f"{scheme}:///" + "/".join(clean_parts)
        return "/".join([base, *clean_parts])

    base = base_uri.rstrip("/")
    return "/".join([base, *clean_parts])


def parent_uri(uri: str) -> str | None:
    """Return parent URI/path, or None if already at filesystem/bucket root."""
    if _is_windows_drive_path(uri):
        norm = uri.rstrip("/\\")
        if len(norm) <= 2:
            return None
        parent = os.path.dirname(norm)
        if not parent or parent == norm:
            return None
        return parent

    scheme = extract_scheme(uri)
    if scheme == "":
        norm = uri.rstrip("/")
        if not norm:
            return None
        parent = posixpath.dirname(norm)
        return parent if parent != norm else None

    if scheme == "file":
        _, netloc, raw_path = _split_uri_authority_and_path(uri)
        path = raw_path.rstrip("/")
        if not path:
            return None
        # Windows drive root inside file URI: file:///C:
        if len(path) == 3 and path[0] == "/" and path[1].isalpha() and path[2] == ":":
            return None
        parent = posixpath.dirname(path)
        if not parent or parent == path:
            return None
        if len(parent) == 3 and parent[0] == "/" and parent[1].isalpha() and parent[2] == ":":
            parent = parent + "/"
        return f"file://{netloc}{parent}" if netloc else f"file://{parent}"

    if scheme in ("hdfs", "viewfs"):
        _, netloc, raw_path = _split_uri_authority_and_path(uri)
        path = raw_path.rstrip("/")
        if not path:
            return None
        parent = posixpath.dirname(path)
        if not netloc:
            return f"{scheme}://{parent}"
        return f"{scheme}://{netloc}" if parent == "/" else f"{scheme}://{netloc}{parent}"

    prefix = f"{scheme}://"
    rest = uri[len(prefix) :].rstrip("/")
    if "/" not in rest:
        return None
    parent_rest = rest.rsplit("/", 1)[0]
    return f"{prefix}{parent_rest}"


def to_uri(base_uri: str, stripped_path: str) -> str:
    """Reconstruct a full URI from a filesystem-stripped path using ``base_uri``'s scheme."""
    scheme = extract_scheme(base_uri)
    if scheme == "":
        return stripped_path
    if scheme == "file":
        # Preserve original file:// prefix style (file:///... vs file://localhost/...)
        # and percent-encode URI-reserved characters consistently with join_uri,
        # preserving ':' only for a leading Windows drive prefix (/C:).
        _, netloc, _ = _split_uri_authority_and_path(base_uri)
        norm = stripped_path.replace("\\", "/")
        if norm.startswith("//"):
            unc_rest = norm[2:]
            if "/" in unc_rest:
                unc_host, unc_sub = unc_rest.split("/", 1)
                unc_path = "/" + unc_sub
            else:
                unc_host, unc_path = unc_rest, ""
            return f"file://{unc_host}{quote(unc_path, safe='/')}"
        if not norm.startswith("/"):
            norm = "/" + norm
        if len(norm) >= 3 and norm[0] == "/" and norm[1].isalpha() and norm[2] == ":":
            encoded = norm[:3] + quote(norm[3:], safe="/")
        else:
            encoded = quote(norm, safe="/")
        return f"file://{netloc}{encoded}" if netloc else f"file://{encoded}"
    if scheme in ("hdfs", "viewfs"):
        _, netloc, _ = _split_uri_authority_and_path(base_uri)
        norm_path = stripped_path if stripped_path.startswith("/") else "/" + stripped_path
        return f"{scheme}://{netloc}{norm_path}"
    if scheme in _ADLS_SCHEMES:
        _, netloc, _ = _split_uri_authority_and_path(base_uri)
        username, hostname = _split_abfs_netloc(netloc)
        clean = stripped_path.lstrip("/")
        if username and hostname:
            if clean == username:
                return f"{scheme}://{netloc}"
            if clean.startswith(username + "/"):
                return f"{scheme}://{netloc}{clean[len(username) :]}"
            if "@" in clean.split("/", 1)[0]:
                return f"{scheme}://{clean}"
            return f"{scheme}://{netloc}/{clean}"
        return f"{scheme}://{clean}"
    return f"{scheme}://{stripped_path.lstrip('/')}"


def child_basename(path: str) -> str:
    """Extract the final path segment regardless of slash direction or trailing slash."""
    cleaned = path.rstrip("/\\")
    if "/" in cleaned and "\\" in cleaned:
        idx = max(cleaned.rfind("/"), cleaned.rfind("\\"))
        return cleaned[idx + 1 :]
    if "\\" in cleaned:
        return cleaned.rsplit("\\", 1)[-1]
    return cleaned.rsplit("/", 1)[-1]


def canonical_lock_key(uri: str) -> str:
    """Canonicalize equivalent URIs/paths so ``InMemoryLockManager`` shares a single key."""
    scheme = extract_scheme(uri)
    if is_local_scheme(scheme):
        if scheme == "file":
            _, netloc, path = _split_uri_authority_and_path(uri)
            if netloc and netloc.lower() != "localhost":
                decoded = url2pathname(path).replace("\\", "/")
                norm = posixpath.normpath(decoded)
                if not norm.startswith("/"):
                    norm = "/" + norm
                if os.name == "nt":
                    norm = norm.lower()
                return f"file://{netloc.lower()}{norm}"
        if scheme == "" and uri.startswith(("\\\\", "//")):
            unc_rest = uri.replace("\\", "/")[2:]
            if "/" in unc_rest:
                host, sub = unc_rest.split("/", 1)
                norm = posixpath.normpath("/" + sub)
            else:
                host, norm = unc_rest, ""
            if os.name == "nt":
                norm = norm.lower()
            return f"file://{host.lower()}{norm}"
        norm = os.path.normpath(os.path.abspath(strip_scheme(uri)))
        is_win = os.name == "nt" or _is_windows_drive_path(norm)
        norm = norm.replace("\\", "/")
        if is_win:
            norm = norm.lower()
        return f"file://{norm}"
    if is_s3_scheme(scheme):
        return f"s3://{strip_scheme(uri).rstrip('/')}"
    if scheme in ("hdfs", "viewfs") or scheme in _ADLS_SCHEMES:
        _, netloc, path = _split_uri_authority_and_path(uri)
        return f"{scheme}://{netloc.lower()}{path.rstrip('/')}"
    return f"{scheme}://{strip_scheme(uri).rstrip('/')}"


def canonicalize_table_location(location: str) -> str:
    """Canonicalize URI scheme, trailing slashes, and Windows drive-letter casing for comparison."""
    scheme = extract_scheme(location)
    if scheme == "":
        norm = os.path.normpath(location)
        if os.name == "nt" or _is_windows_drive_path(norm):
            norm = os.path.normcase(norm.replace("\\", "/"))
        return norm
    normalized = normalize_warehouse_location(location)
    if scheme == "file":
        _, netloc, path = _split_uri_authority_and_path(normalized)
        decoded = unquote(path)
        if len(decoded) >= 3 and decoded[0] == "/" and decoded[1].isalpha() and decoded[2] == ":":
            drive_char = decoded[1].lower() if os.name == "nt" else decoded[1]
            canon_path = f"/{drive_char}:{quote(decoded[3:], safe='/')}"
        else:
            canon_path = quote(decoded, safe="/")
        return f"file://{netloc.lower()}{canon_path}"
    return normalized


def normalize_file_io_properties(properties: dict[str, t.Any]) -> dict[str, t.Any]:
    """Normalize S3 boolean flags so PyIceberg FileIO (including PyArrowFileIO) honors them."""
    normalized = dict(properties)
    for key in (S3_ANONYMOUS, S3_PATH_STYLE_ACCESS, S3_FORCE_VIRTUAL_ADDRESSING, S3_RESOLVE_REGION):
        if key in normalized:
            val = normalized[key]
            if isinstance(val, str) and not val.strip():
                normalized.pop(key, None)
                continue
            parsed = parse_bool_optional(val)
            if parsed is not None:
                normalized[key] = "true" if parsed else "false"

    # PyArrowFileIO checks s3.force-virtual-addressing rather than s3.path-style-access.
    if S3_PATH_STYLE_ACCESS in normalized and S3_FORCE_VIRTUAL_ADDRESSING not in normalized:
        path_style = parse_bool_optional(normalized[S3_PATH_STYLE_ACCESS])
        if path_style is not None:
            normalized[S3_FORCE_VIRTUAL_ADDRESSING] = "false" if path_style else "true"

    # Treat whitespace-only S3 string configuration values as unset.
    for str_key in (
        S3_ENDPOINT,
        S3_PROXY_URI,
        S3_REGION,
        AWS_REGION,
        S3_ACCESS_KEY_ID,
        AWS_ACCESS_KEY_ID,
        S3_SECRET_ACCESS_KEY,
        AWS_SECRET_ACCESS_KEY,
        S3_SESSION_TOKEN,
        AWS_SESSION_TOKEN,
        S3_PROFILE_NAME,
        AWS_PROFILE_NAME,
        S3_CONNECT_TIMEOUT,
        S3_REQUEST_TIMEOUT,
        S3_ROLE_ARN,
        AWS_ROLE_ARN,
        S3_ROLE_SESSION_NAME,
        AWS_ROLE_SESSION_NAME,
        S3_RETRY_STRATEGY_IMPL,
        S3_SERVER_SIDE_ENCRYPTION,
        S3_SSE_TYPE,
        S3_SSE_KMS_KEY_ID,
        S3_SSE_KEY,
        S3_SIGNER,
        "ca_cert",
        "ssl.cabundle",
        "s3.ssl.ca-bundle",
    ):
        if str_key in normalized and isinstance(normalized[str_key], str):
            stripped_val = normalized[str_key].strip()
            if not stripped_val:
                normalized.pop(str_key, None)
            else:
                normalized[str_key] = stripped_val

    # PyArrow S3FileSystem rejects anonymous=True combined with static credentials, role_arn, or profile_name.
    if parse_bool_optional(normalized.get(S3_ANONYMOUS)) is True:
        for cred_key in (
            S3_ACCESS_KEY_ID,
            S3_SECRET_ACCESS_KEY,
            S3_SESSION_TOKEN,
            S3_ROLE_ARN,
            S3_ROLE_SESSION_NAME,
            S3_PROFILE_NAME,
            AWS_ACCESS_KEY_ID,
            AWS_SECRET_ACCESS_KEY,
            AWS_SESSION_TOKEN,
            AWS_ROLE_ARN,
            AWS_ROLE_SESSION_NAME,
            AWS_PROFILE_NAME,
        ):
            normalized.pop(cred_key, None)

    return normalized


def _is_permission_error(exc: BaseException) -> bool:
    """Return True for OS/cloud permission denied errors."""
    if isinstance(exc, PermissionError):
        return True
    if isinstance(exc, OSError) and exc.errno in (errno.EACCES, errno.EPERM):
        return True
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        meta = response.get("ResponseMetadata", {})
        status = meta.get("HTTPStatusCode") if isinstance(meta, dict) else None
        err = response.get("Error", {})
        code = err.get("Code") if isinstance(err, dict) else None
        if status == 403 or code in ("AccessDenied", "Forbidden", "AuthorizationPermissionMismatch"):
            return True
    msg = str(exc)
    return "AccessDenied" in msg or "AuthorizationPermissionMismatch" in msg or "HTTP 403" in msg


def _is_conditional_write_conflict(exc: BaseException) -> bool:
    """Return True if an S3 error represents HTTP 412 PreconditionFailed or 409 Conflict."""
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        meta = response.get("ResponseMetadata", {})
        status = meta.get("HTTPStatusCode") if isinstance(meta, dict) else None
        err = response.get("Error", {})
        code = err.get("Code") if isinstance(err, dict) else None
        if status in (409, 412) or code in ("PreconditionFailed", "ConditionalRequestConflict"):
            return True
    msg = str(exc)
    return "PreconditionFailed" in msg or "ConditionalRequestConflict" in msg or "(412)" in msg


def _build_s3_filesystem(properties: dict[str, t.Any]) -> fsspec.AbstractFileSystem:
    """Construct an ``s3fs.S3FileSystem`` forwarding full S3/client catalog properties."""
    import s3fs

    anon = parse_bool(properties.get(S3_ANONYMOUS), False)
    client_kwargs: dict[str, t.Any] = {}
    config_kwargs: dict[str, t.Any] = {}
    s3_additional_kwargs: dict[str, t.Any] = {}
    register_events: dict[str, t.Callable[..., t.Any]] = {}

    if endpoint := _parse_optional_str(properties, S3_ENDPOINT):
        client_kwargs["endpoint_url"] = endpoint

    region = _parse_optional_str(properties, S3_REGION) or _parse_optional_str(properties, AWS_REGION)
    if region:
        client_kwargs["region_name"] = region

    # SSL verification / CA bundle support
    ca_bundle = (
        _parse_optional_str(properties, "ca_cert")
        or _parse_optional_str(properties, "ssl.cabundle")
        or _parse_optional_str(properties, "s3.ssl.ca-bundle")
    )
    ssl_verify = parse_bool_optional(properties.get("s3.ssl.verify"))
    if ca_bundle:
        client_kwargs["verify"] = ca_bundle
    elif ssl_verify is not None:
        client_kwargs["verify"] = ssl_verify

    if proxy_uri := _parse_optional_str(properties, S3_PROXY_URI):
        config_kwargs["proxies"] = {"http": proxy_uri, "https": proxy_uri}

    if (connect_timeout := _parse_optional_float(properties, S3_CONNECT_TIMEOUT)) is not None:
        config_kwargs["connect_timeout"] = connect_timeout

    if (request_timeout := _parse_optional_float(properties, S3_REQUEST_TIMEOUT)) is not None:
        config_kwargs["read_timeout"] = request_timeout

    path_style = parse_bool_optional(properties.get(S3_PATH_STYLE_ACCESS))
    force_virtual = parse_bool_optional(properties.get(S3_FORCE_VIRTUAL_ADDRESSING))
    if path_style is True:
        config_kwargs["s3"] = {"addressing_style": "path"}
    elif force_virtual is True:
        config_kwargs["s3"] = {"addressing_style": "virtual"}
    elif path_style is False or force_virtual is False:
        config_kwargs["s3"] = {"addressing_style": "virtual" if path_style is False else "path"}

    if sse_type := (
        _parse_optional_str(properties, S3_SERVER_SIDE_ENCRYPTION)
        or _parse_optional_str(properties, S3_SSE_TYPE)
    ):
        s3_additional_kwargs["ServerSideEncryption"] = sse_type
    if sse_key := (
        _parse_optional_str(properties, S3_SSE_KMS_KEY_ID)
        or _parse_optional_str(properties, S3_SSE_KEY)
    ):
        s3_additional_kwargs["SSEKMSKeyId"] = sse_key

    if signer_name := _parse_optional_str(properties, S3_SIGNER):
        from botocore import UNSIGNED
        from pyiceberg.io.fsspec import SIGNERS

        signer_cls = SIGNERS.get(signer_name)
        if signer_cls is None:
            raise ValueError(f"Signer not available: {signer_name}")
        register_events["before-sign.s3"] = signer_cls(properties)
        config_kwargs["signature_version"] = UNSIGNED

    fs_kwargs: dict[str, t.Any] = {
        "anon": anon,
        "client_kwargs": client_kwargs,
        "config_kwargs": config_kwargs,
    }
    if not anon:
        key = _parse_optional_str(properties, S3_ACCESS_KEY_ID) or _parse_optional_str(properties, AWS_ACCESS_KEY_ID)
        secret = (
            _parse_optional_str(properties, S3_SECRET_ACCESS_KEY)
            or _parse_optional_str(properties, AWS_SECRET_ACCESS_KEY)
        )
        token = (
            _parse_optional_str(properties, S3_SESSION_TOKEN)
            or _parse_optional_str(properties, AWS_SESSION_TOKEN)
        )
        if key:
            fs_kwargs["key"] = key
        if secret:
            fs_kwargs["secret"] = secret
        if token:
            fs_kwargs["token"] = token
        if profile_name := (
            _parse_optional_str(properties, S3_PROFILE_NAME)
            or _parse_optional_str(properties, AWS_PROFILE_NAME)
        ):
            fs_kwargs["profile"] = profile_name

    if s3_additional_kwargs:
        fs_kwargs["s3_additional_kwargs"] = s3_additional_kwargs

    if register_events:
        fs_kwargs["skip_instance_cache"] = True

    fs = s3fs.S3FileSystem(**fs_kwargs)

    for event_name, event_fn in register_events.items():
        fs.s3.meta.events.unregister(event_name, unique_id=1925)
        fs.s3.meta.events.register_last(event_name, event_fn, unique_id=1925)

    return fs


def _parse_hdfs_authority(netloc: str | None) -> tuple[str | None, int | None]:
    """Parse an HDFS/ViewFS URI authority into ``(host, port)``."""
    if not netloc or not netloc.strip():
        return None, None
    authority = netloc.strip()
    if "@" in authority:
        _, authority = authority.rsplit("@", 1)
    if not authority:
        return None, None
    if authority.startswith("["):
        end_bracket = authority.find("]")
        if end_bracket != -1:
            host = authority[1:end_bracket] or None
            rest = authority[end_bracket + 1 :]
            if rest.startswith(":") and rest[1:].strip():
                return host, int(rest[1:].strip())
            return host, None
    if ":" in authority:
        host_part, port_part = authority.rsplit(":", 1)
        host = host_part.strip() or None
        port = int(port_part.strip()) if port_part.strip() else None
        return host, port
    return authority, None


def _build_hdfs_filesystem(
    properties: dict[str, t.Any],
    *,
    host: str | None = None,
    port: int | None = None,
) -> fsspec.AbstractFileSystem:
    kwargs: dict[str, t.Any] = {}
    resolved_host = host or _parse_optional_str(properties, HDFS_HOST)
    resolved_port = port if port is not None else _parse_optional_int(properties, HDFS_PORT)
    if resolved_host:
        kwargs["host"] = resolved_host
    if resolved_port is not None:
        kwargs["port"] = resolved_port
    if user := _parse_optional_str(properties, HDFS_USER):
        kwargs["user"] = user
    if kerb_ticket := _parse_optional_str(properties, HDFS_KERB_TICKET):
        kwargs["kerb_ticket"] = kerb_ticket
    return fsspec.filesystem("hdfs", **kwargs)


class HadoopFileSystem:
    """Multi-scheme filesystem wrapper with SeaweedFS-safe S3 semantics."""

    def __init__(
        self,
        warehouse_location: str,
        properties: dict[str, t.Any],
        *,
        suppress_permission_error: bool = False,
    ) -> None:
        self.warehouse_location = warehouse_location
        self.scheme = extract_scheme(warehouse_location)
        self.properties = normalize_file_io_properties(properties)
        self.suppress_permission_error = suppress_permission_error
        self._thread_locals = threading.local()
        self._primary_fs = self.get_fs_for_uri(warehouse_location)

    @property
    def fs(self) -> fsspec.AbstractFileSystem:
        """Primary ``fsspec.AbstractFileSystem`` for the warehouse scheme."""
        return self._primary_fs

    def get_fs_for_uri(self, uri: str) -> fsspec.AbstractFileSystem:
        scheme = extract_scheme(uri)
        hostname = None
        if scheme in _ADLS_SCHEMES:
            _, netloc, _ = _split_uri_authority_and_path(uri)
            _, hostport = _split_abfs_netloc(netloc)
            hostname = hostport.split(":", 1)[0] if hostport else None
        elif scheme in ("hdfs", "viewfs"):
            _, netloc, _ = _split_uri_authority_and_path(uri)
            hostname = netloc or None
        return self.get_fs(scheme, hostname)

    def get_fs(self, scheme: str, hostname: str | None = None) -> fsspec.AbstractFileSystem:
        if not hasattr(self._thread_locals, "get_fs_cached"):
            self._thread_locals.get_fs_cached = lru_cache(self._create_fs)
        return self._thread_locals.get_fs_cached(scheme.lower(), hostname)

    def _create_fs(self, scheme: str, hostname: str | None = None) -> fsspec.AbstractFileSystem:
        if is_local_scheme(scheme):
            return LocalFileSystem(auto_mkdir=False)
        if is_s3_scheme(scheme):
            return _build_s3_filesystem(self.properties)
        if scheme in ("hdfs", "viewfs"):
            uri_host, uri_port = _parse_hdfs_authority(hostname)
            return _build_hdfs_filesystem(self.properties, host=uri_host, port=uri_port)

        from pyiceberg.io.fsspec import FsspecFileIO

        fsspec_io = FsspecFileIO(self.properties)
        return fsspec_io.get_fs(scheme, hostname)

    def _should_suppress(self, exc: BaseException) -> bool:
        return self.suppress_permission_error and _is_permission_error(exc)

    def invalidate_cache(self, uri: str | None = None) -> None:
        fs = self.get_fs_for_uri(uri) if uri else self._primary_fs
        if not hasattr(fs, "invalidate_cache"):
            return
        try:
            if uri:
                fs.invalidate_cache(strip_scheme(uri))
            else:
                fs.invalidate_cache()
        except Exception:
            logger.debug("Ignoring invalidate_cache failure for %s", uri, exc_info=True)

    def list_dir(
        self,
        uri: str,
        *,
        detail: bool = False,
        refresh: bool = True,
    ) -> list[t.Any]:
        """List immediate children of ``uri``, filtering out S3 self-entries."""
        scheme = extract_scheme(uri)
        fs = self.get_fs_for_uri(uri)
        stripped = strip_scheme(uri)
        if refresh and is_object_store_scheme(scheme):
            self.invalidate_cache(uri)

        entries = fs.ls(stripped, detail=detail)
        fold_case = is_local_scheme(scheme) and os.name == "nt"

        def _norm_entry(val: str) -> str:
            text = val.replace("\\", "/").rstrip("/")
            return text.lower() if fold_case else text

        norm_self = _norm_entry(stripped)
        if detail:
            return [
                entry
                for entry in entries
                if _norm_entry(str(entry.get("name", "")) if isinstance(entry, dict) else str(entry)) != norm_self
            ]
        return [entry for entry in entries if _norm_entry(str(entry)) != norm_self]

    def exists(self, uri: str, *, refresh: bool = True) -> bool:
        """Check path existence; on S3 uses single parent LIST instead of HEAD/.exists()."""
        scheme = extract_scheme(uri)
        if is_s3_scheme(scheme):
            parent = parent_uri(uri)
            if parent is None:
                try:
                    self.list_dir(uri, detail=False, refresh=refresh)
                    return True
                except FileNotFoundError:
                    return False
                except Exception as exc:
                    if self._should_suppress(exc):
                        logger.warning("Unable to list %s: %s", uri, exc)
                        return False
                    raise
            target_norm = strip_scheme(uri).rstrip("/")
            try:
                entries = self.list_dir(parent, detail=False, refresh=refresh)
            except FileNotFoundError:
                return False
            except Exception as exc:
                if self._should_suppress(exc):
                    logger.warning("Unable to list parent directory %s: %s", parent, exc)
                    return False
                raise
            return any(str(e).rstrip("/") == target_norm for e in entries)

        fs = self.get_fs_for_uri(uri)
        stripped = strip_scheme(uri)
        if is_local_scheme(scheme):
            return os.path.exists(stripped)
        if refresh and is_object_store_scheme(scheme):
            self.invalidate_cache(uri)
        return bool(fs.exists(stripped))

    def is_directory(self, uri: str, *, refresh: bool = True) -> bool:
        """Return True if ``uri`` is a directory (never calls ``.exists()`` on S3)."""
        scheme = extract_scheme(uri)
        stripped = strip_scheme(uri)

        if is_local_scheme(scheme):
            try:
                st = os.stat(stripped)
                import stat

                return stat.S_ISDIR(st.st_mode)
            except (FileNotFoundError, NotADirectoryError):
                return False
            except OSError as exc:
                if self._should_suppress(exc):
                    logger.warning("Unable to stat directory %s: %s", uri, exc)
                    return False
                raise

        if is_s3_scheme(scheme):
            parent = parent_uri(uri)
            if parent is None:
                # Bucket root
                try:
                    self.list_dir(uri, detail=False, refresh=refresh)
                    return True
                except FileNotFoundError:
                    return False
                except Exception as exc:
                    if self._should_suppress(exc):
                        logger.warning("Unable to list directory %s: %s", uri, exc)
                        return False
                    raise

            target_norm = stripped.rstrip("/")
            try:
                entries = self.list_dir(parent, detail=True, refresh=refresh)
                return any(
                    isinstance(entry, dict)
                    and str(entry.get("name", "")).rstrip("/") == target_norm
                    and entry.get("type") == "directory"
                    for entry in entries
                )
            except FileNotFoundError:
                return False
            except Exception as exc:
                if self._should_suppress(exc):
                    logger.warning("Unable to list directory %s: %s", parent, exc)
                    return False
                raise

        fs = self.get_fs_for_uri(uri)
        if refresh and is_object_store_scheme(scheme):
            self.invalidate_cache(uri)
        try:
            return bool(fs.isdir(stripped))
        except (FileNotFoundError, NotADirectoryError):
            return False
        except Exception as exc:
            if self._should_suppress(exc):
                logger.warning("Unable to inspect directory %s: %s", uri, exc)
                return False
            raise

    def is_file(self, uri: str, *, refresh: bool = True) -> bool:
        """Return True if ``uri`` is a regular file (never calls ``.exists()`` on S3)."""
        scheme = extract_scheme(uri)
        stripped = strip_scheme(uri)

        if is_local_scheme(scheme):
            return os.path.isfile(stripped)

        if is_s3_scheme(scheme):
            parent = parent_uri(uri)
            if parent is None:
                return False
            target_norm = stripped.rstrip("/")
            try:
                entries = self.list_dir(parent, detail=True, refresh=refresh)
                return any(
                    (
                        isinstance(entry, dict)
                        and str(entry.get("name", "")).rstrip("/") == target_norm
                        and entry.get("type") == "file"
                    )
                    or (isinstance(entry, str) and entry.rstrip("/") == target_norm)
                    for entry in entries
                )
            except FileNotFoundError:
                return False
            except Exception as exc:
                if self._should_suppress(exc):
                    logger.warning("Unable to list directory %s: %s", parent, exc)
                    return False
                raise

        fs = self.get_fs_for_uri(uri)
        if refresh and is_object_store_scheme(scheme):
            self.invalidate_cache(uri)
        try:
            return bool(fs.isfile(stripped))
        except (FileNotFoundError, NotADirectoryError):
            return False
        except Exception as exc:
            if self._should_suppress(exc):
                logger.warning("Unable to inspect file %s: %s", uri, exc)
                return False
            raise

    def mkdirs(self, uri: str) -> None:
        """Create directory (and parents on POSIX/HDFS), or 0-byte markers on S3."""
        scheme = extract_scheme(uri)
        fs = self.get_fs_for_uri(uri)
        stripped = strip_scheme(uri)
        if is_s3_scheme(scheme):
            # Bypass fsspec mkdir's internal exists() check to avoid SeaweedFS hangs.
            # Also create markers for intermediate directories under warehouse so dropping
            # a child namespace never makes its parent disappear on S3.
            target_norm = stripped.rstrip("/")
            wh_norm = (
                strip_scheme(self.warehouse_location).rstrip("/")
                if is_s3_scheme(self.scheme)
                else ""
            )
            markers: list[str] = []
            if wh_norm and target_norm.startswith(wh_norm + "/"):
                rel = target_norm[len(wh_norm) + 1 :]
                acc = wh_norm
                for part in [p for p in rel.split("/") if p]:
                    acc = f"{acc}/{part}"
                    markers.append(acc)
            else:
                markers.append(target_norm)

            for marker in markers:
                fs.touch(f"{marker}/")
                marker_uri = to_uri(uri, marker)
                parent = parent_uri(marker_uri)
                if parent:
                    self.invalidate_cache(parent)
                self.invalidate_cache(marker_uri)
        else:
            fs.makedirs(stripped, exist_ok=True)

    def delete(self, uri: str, *, recursive: bool = False, is_dir: bool = False) -> None:
        """Delete a file or directory (empty marker without ``.rmdir()`` on S3)."""
        scheme = extract_scheme(uri)
        fs = self.get_fs_for_uri(uri)
        stripped = strip_scheme(uri)

        if is_local_scheme(scheme):
            if recursive:
                fs.rm(stripped, recursive=True)
            elif is_dir or os.path.isdir(stripped):
                os.rmdir(stripped)
            else:
                os.unlink(stripped)
            return

        if is_s3_scheme(scheme):
            if recursive:
                try:
                    fs.rm(stripped, recursive=True)
                except FileNotFoundError:
                    pass
            elif is_dir:
                # s3fs.rm() strips trailing slashes, so delete the exact "<prefix>/" marker
                # key directly via S3 DeleteObject to avoid SeaweedFS hangs and Floci leftovers.
                marker_path = stripped.rstrip("/")
                if "/" in marker_path and hasattr(fs, "call_s3"):
                    bucket, key = marker_path.split("/", 1)
                    fs.call_s3("delete_object", Bucket=bucket, Key=f"{key}/")
                else:
                    fs.rm(f"{marker_path}/")
            else:
                if "/" in stripped and hasattr(fs, "call_s3"):
                    bucket, key = stripped.split("/", 1)
                    fs.call_s3("delete_object", Bucket=bucket, Key=key)
                else:
                    fs.rm(stripped)
            parent = parent_uri(uri)
            if parent:
                self.invalidate_cache(parent)
            self.invalidate_cache(uri)
            return

        if is_dir and not recursive and hasattr(fs, "rmdir"):
            fs.rmdir(stripped)
        else:
            fs.rm(stripped, recursive=recursive)
        if is_object_store_scheme(scheme):
            parent = parent_uri(uri)
            if parent:
                self.invalidate_cache(parent)
            self.invalidate_cache(uri)

    def read_bytes(self, uri: str) -> bytes:
        fs = self.get_fs_for_uri(uri)
        with fs.open(strip_scheme(uri), "rb") as f:
            return f.read()

    def read_text(self, uri: str, encoding: str = "utf-8") -> str:
        return self.read_bytes(uri).decode(encoding)

    def write_bytes(self, uri: str, data: bytes, *, overwrite: bool = False) -> None:
        """Write raw bytes to ``uri`` (atomic exclusive create on local FS)."""
        scheme = extract_scheme(uri)
        stripped = strip_scheme(uri)

        if is_local_scheme(scheme):
            parent = os.path.dirname(stripped)
            if parent:
                os.makedirs(parent, exist_ok=True)
            mode = "wb" if overwrite else "xb"
            with open(stripped, mode) as f:
                f.write(data)
            return

        if not overwrite:
            already_exists = (
                self.is_file(uri, refresh=True)
                if is_object_store_scheme(scheme)
                else self.exists(uri, refresh=True)
            )
            if already_exists:
                raise FileExistsError(f"File already exists: {uri}")

        fs = self.get_fs_for_uri(uri)
        if not is_object_store_scheme(scheme):
            parent = posixpath.dirname(stripped.rstrip("/"))
            if parent and parent != stripped:
                fs.makedirs(parent, exist_ok=True)
        with fs.open(stripped, "wb") as f:
            f.write(data)
        if is_object_store_scheme(scheme):
            parent = parent_uri(uri)
            if parent:
                self.invalidate_cache(parent)

    @staticmethod
    def _s3_extra_kwargs(fs: fsspec.AbstractFileSystem) -> dict[str, t.Any]:
        extra = getattr(fs, "s3_additional_kwargs", None)
        return dict(extra) if isinstance(extra, dict) else {}

    def put_bytes_if_absent_s3(self, dst_uri: str, data: bytes) -> None:
        """Atomically write an S3 object only if it does not already exist (``IfNoneMatch='*'``)."""
        fs = self.get_fs_for_uri(dst_uri)
        stripped = strip_scheme(dst_uri)
        if "/" not in stripped:
            raise ValueError(f"Invalid S3 object URI: {dst_uri}")
        bucket, key = stripped.split("/", 1)
        try:
            fs.call_s3(
                "put_object",
                Bucket=bucket,
                Key=key,
                Body=data,
                IfNoneMatch="*",
                **self._s3_extra_kwargs(fs),
            )
        except Exception as exc:
            if _is_conditional_write_conflict(exc):
                raise FileExistsError(f"Object already exists: {dst_uri}") from exc
            raise
        finally:
            parent = parent_uri(dst_uri)
            if parent:
                self.invalidate_cache(parent)

    def rename_if_absent(self, src_uri: str, dst_uri: str) -> bool:
        """Atomically move ``src_uri`` to ``dst_uri``, failing if ``dst_uri`` already exists."""
        scheme = extract_scheme(dst_uri)
        src = strip_scheme(src_uri)
        dst = strip_scheme(dst_uri)

        if is_local_scheme(scheme):
            parent = os.path.dirname(dst)
            if parent:
                os.makedirs(parent, exist_ok=True)
            if os.name == "nt":
                # Windows os.rename fails with FileExistsError if dst already exists.
                os.rename(src, dst)
                return True
            try:
                # POSIX atomic fail-if-exists rename via hard link + unlink.
                os.link(src, dst)
            except OSError as exc:
                if exc.errno == errno.EEXIST:
                    raise FileExistsError(f"Destination already exists: {dst_uri}") from exc
                if exc.errno in (errno.EXDEV, errno.ENOTSUP, errno.EPERM):
                    if os.path.exists(dst):
                        raise FileExistsError(f"Destination already exists: {dst_uri}") from exc
                    os.rename(src, dst)
                    return True
                raise
            try:
                os.unlink(src)
            except Exception as exc:
                logger.warning("Failed to remove temporary source file %s after link to %s: %s", src_uri, dst_uri, exc)
            return True

        fs = self.get_fs_for_uri(dst_uri)
        if is_s3_scheme(scheme):
            if self.is_file(dst_uri, refresh=True):
                raise FileExistsError(f"Destination already exists: {dst_uri}")
            if hasattr(fs, "call_s3") and "/" in src and "/" in dst:
                src_bucket, src_key = src.split("/", 1)
                dst_bucket, dst_key = dst.split("/", 1)
                fs.call_s3(
                    "copy_object",
                    Bucket=dst_bucket,
                    Key=dst_key,
                    CopySource={"Bucket": src_bucket, "Key": src_key},
                    **self._s3_extra_kwargs(fs),
                )
                try:
                    fs.call_s3("delete_object", Bucket=src_bucket, Key=src_key)
                except Exception as exc:
                    logger.warning("Failed to delete temporary S3 object %s after commit to %s: %s", src_uri, dst_uri, exc)
            else:
                fs.copy(src, dst)
                try:
                    fs.rm(src)
                except Exception as exc:
                    logger.warning("Failed to delete temporary S3 object %s after commit to %s: %s", src_uri, dst_uri, exc)
            parent = parent_uri(dst_uri)
            if parent:
                self.invalidate_cache(parent)
            return True

        already_exists = (
            self.is_file(dst_uri, refresh=True)
            if is_object_store_scheme(scheme)
            else self.exists(dst_uri, refresh=True)
        )
        if already_exists:
            raise FileExistsError(f"Destination already exists: {dst_uri}")
        fs.mv(src, dst)
        if is_object_store_scheme(scheme):
            parent = parent_uri(dst_uri)
            if parent:
                self.invalidate_cache(parent)
        return True

    def replace_file(self, src_uri: str, dst_uri: str) -> None:
        """Replace ``dst_uri`` with ``src_uri`` (used for best-effort version-hint updates)."""
        scheme = extract_scheme(dst_uri)
        src = strip_scheme(src_uri)
        dst = strip_scheme(dst_uri)

        if is_local_scheme(scheme):
            os.replace(src, dst)
            return

        fs = self.get_fs_for_uri(dst_uri)
        if is_s3_scheme(scheme):
            if hasattr(fs, "call_s3") and "/" in src and "/" in dst:
                src_bucket, src_key = src.split("/", 1)
                dst_bucket, dst_key = dst.split("/", 1)
                fs.call_s3(
                    "copy_object",
                    Bucket=dst_bucket,
                    Key=dst_key,
                    CopySource={"Bucket": src_bucket, "Key": src_key},
                    **self._s3_extra_kwargs(fs),
                )
                try:
                    fs.call_s3("delete_object", Bucket=src_bucket, Key=src_key)
                except Exception as exc:
                    logger.warning("Failed to delete temporary S3 object %s after replace of %s: %s", src_uri, dst_uri, exc)
            else:
                fs.copy(src, dst)
                try:
                    fs.rm(src)
                except Exception as exc:
                    logger.warning("Failed to delete temporary S3 object %s after replace of %s: %s", src_uri, dst_uri, exc)
            parent = parent_uri(dst_uri)
            if parent:
                self.invalidate_cache(parent)
            return

        try:
            fs.rm(dst)
        except FileNotFoundError:
            pass
        fs.mv(src, dst)
        if is_object_store_scheme(scheme):
            parent = parent_uri(dst_uri)
            if parent:
                self.invalidate_cache(parent)
