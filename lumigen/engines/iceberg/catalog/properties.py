from __future__ import annotations
import os
import typing as t

from pyiceberg.catalog import CatalogType, PY_CATALOG_IMPL, TYPE
from pyiceberg.io import (
    AWS_ACCESS_KEY_ID,
    AWS_PROFILE_NAME,
    AWS_REGION,
    AWS_ROLE_ARN,
    AWS_SECRET_ACCESS_KEY,
    AWS_SESSION_TOKEN,
    S3_ACCESS_KEY_ID,
    S3_ANONYMOUS,
    S3_FORCE_VIRTUAL_ADDRESSING,
    S3_PROFILE_NAME,
    S3_REGION,
    S3_ROLE_ARN,
    S3_SECRET_ACCESS_KEY,
    S3_SESSION_TOKEN,
    S3_SIGNER,
    S3_SIGNER_URI,
)

try:
    from pyiceberg.io import AWS_ROLE_SESSION_NAME, S3_ROLE_SESSION_NAME
except ImportError:
    AWS_ROLE_SESSION_NAME = "client.role-session-name"
    S3_ROLE_SESSION_NAME = "s3.role-session-name"

try:
    from pyiceberg.catalog.rest import SIGV4
except ImportError:
    SIGV4 = "rest.sigv4-enabled"

from utils.connections import HadoopS3PropertiesSyncer

_DELEGATION_HEADER_LOWER = "header.x-iceberg-access-delegation"
_TRUE_STRINGS = frozenset({"true", "1", "yes", "y", "t", "on"})
_FALSE_STRINGS = frozenset({"false", "0", "no", "n", "f", "off"})
_ANON_HADOOP_PROVIDERS = frozenset(
    {
        "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider",
        "software.amazon.awssdk.auth.credentials.AnonymousCredentialsProvider",
    }
)
_AWS_ENV_AUTH_VARS = (
    "AWS_PROFILE",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
    "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
    "AWS_CONTAINER_CREDENTIALS_FULL_URI",
)

_CLIENT_TO_S3_MAP: dict[str, str] = {
    AWS_REGION: S3_REGION,
    AWS_ACCESS_KEY_ID: S3_ACCESS_KEY_ID,
    AWS_SECRET_ACCESS_KEY: S3_SECRET_ACCESS_KEY,
    AWS_SESSION_TOKEN: S3_SESSION_TOKEN,
    AWS_ROLE_ARN: S3_ROLE_ARN,
    AWS_ROLE_SESSION_NAME: S3_ROLE_SESSION_NAME,
    AWS_PROFILE_NAME: S3_PROFILE_NAME,
}
_CLIENT_STATIC_CRED_KEYS = (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_SESSION_TOKEN)
_S3_STATIC_CRED_KEYS = (S3_ACCESS_KEY_ID, S3_SECRET_ACCESS_KEY, S3_SESSION_TOKEN, *_CLIENT_STATIC_CRED_KEYS)
_S3_ROLE_KEYS = (S3_ROLE_ARN, AWS_ROLE_ARN)
_S3_ROLE_SESSION_KEYS = (S3_ROLE_SESSION_NAME, AWS_ROLE_SESSION_NAME)
_S3_NON_SIGV4_PROFILE_KEYS = (S3_PROFILE_NAME, "profile_name", "aws.profile")
_S3_PROFILE_KEYS = (*_S3_NON_SIGV4_PROFILE_KEYS, AWS_PROFILE_NAME)
_S3_SIGNER_KEYS = (S3_SIGNER, S3_SIGNER_URI, "s3.remote-signing-enabled")
_ALL_S3_AUTH_KEYS = (
    *_S3_STATIC_CRED_KEYS,
    *_S3_ROLE_KEYS,
    *_S3_ROLE_SESSION_KEYS,
    *_S3_PROFILE_KEYS,
    *_S3_SIGNER_KEYS,
)
_SIGV4_CLIENT_KEYS = frozenset(
    {AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_SESSION_TOKEN, AWS_REGION, AWS_PROFILE_NAME}
)
_FS_PROXY_KEYS = ("fs.s3a.proxy.host", "fs.s3a.proxy.port", "fs.s3a.proxy.username", "fs.s3a.proxy.password")
_BOOL_S3_KEYS = ("s3.path-style-access", S3_FORCE_VIRTUAL_ADDRESSING, S3_ANONYMOUS)
_BOOL_HADOOP_KEYS = ("fs.s3a.path.style.access", "fs.s3a.connection.ssl.enabled")
_EMPTY_STR_REPLACE_KEYS = ("s3.proxy-uri", "s3.endpoint")

_CLIENT_ALL_AUTH_KEYS = (*_CLIENT_STATIC_CRED_KEYS, AWS_ROLE_ARN, AWS_ROLE_SESSION_NAME, AWS_PROFILE_NAME)
# Client keys to discard for each dominant single-dict S3 auth mode.
_SINGLE_DICT_CONFLICT_CLIENT_KEYS: dict[str, tuple[str, ...]] = {
    "anonymous": _CLIENT_ALL_AUTH_KEYS,
    "static": (AWS_SESSION_TOKEN, AWS_ROLE_ARN, AWS_ROLE_SESSION_NAME, AWS_PROFILE_NAME),
    "role": (*_CLIENT_STATIC_CRED_KEYS, AWS_PROFILE_NAME),
    "profile": (*_CLIENT_STATIC_CRED_KEYS, AWS_ROLE_ARN, AWS_ROLE_SESSION_NAME),
    "signer": _CLIENT_ALL_AUTH_KEYS,
}


def parse_bool_optional(value: t.Any) -> t.Optional[bool]:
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


def _is_nonempty(val: t.Any) -> bool:
    return val is not None and (bool(val.strip()) if isinstance(val, str) else bool(val))


def _is_whitespace_only(val: t.Any) -> bool:
    return isinstance(val, str) and val != "" and not val.strip()


def _is_blank_str(props: t.Mapping[str, t.Any], key: str) -> bool:
    val = props.get(key)
    return isinstance(val, str) and not val.strip()


def _is_cleared(props: t.Mapping[str, t.Any], key: str) -> bool:
    return key in props and not _is_nonempty(props.get(key))


def _has_any_nonempty(props: t.Mapping[str, t.Any], keys: t.Iterable[str]) -> bool:
    return any(_is_nonempty(props.get(k)) for k in keys)


def _static_keys(sigv4_enabled: bool) -> tuple[str, ...]:
    if sigv4_enabled:
        return (S3_ACCESS_KEY_ID, S3_SECRET_ACCESS_KEY)
    return (S3_ACCESS_KEY_ID, S3_SECRET_ACCESS_KEY, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY)


def _profile_keys(sigv4_enabled: bool) -> tuple[str, ...]:
    return _S3_NON_SIGV4_PROFILE_KEYS if sigv4_enabled else _S3_PROFILE_KEYS


def _has_signer(props: t.Mapping[str, t.Any]) -> bool:
    return (
        _is_nonempty(props.get(S3_SIGNER))
        or _is_nonempty(props.get(S3_SIGNER_URI))
        or str(props.get("s3.remote-signing-enabled", "")).strip().lower() == "true"
    )


def _pop_delegation_headers(props: dict[str, t.Any], *, keep: t.Optional[str] = None) -> None:
    for existing_k in [k for k in props if k.lower() == _DELEGATION_HEADER_LOWER and k != keep]:
        props.pop(existing_k, None)


def _set_prop(target: dict[str, t.Any], key: str, value: t.Any) -> None:
    if key.lower() == _DELEGATION_HEADER_LOWER:
        _pop_delegation_headers(target, keep=key)
    target[key] = value


def _clear_both(env: dict[str, t.Any], props: dict[str, t.Any], *keys: str) -> None:
    for key in keys:
        env.pop(key, None)
        props.pop(key, None)


def _pop_env_key(env: dict[str, t.Any], key: str, sigv4_enabled: bool) -> None:
    if not (sigv4_enabled and key in _SIGV4_CLIENT_KEYS):
        env.pop(key, None)


def _pop_env_keys(
    env: dict[str, t.Any],
    keys: t.Iterable[str],
    sigv4_enabled: bool,
    *,
    skip: t.Container[str] = (),
) -> None:
    for key in keys:
        if key not in skip:
            _pop_env_key(env, key, sigv4_enabled)


def merge_properties(lhs: t.Dict[str, t.Any], rhs: t.Dict[str, t.Any]) -> t.Dict[str, t.Any]:
    """Deep-merges property dicts so explicit falsy rhs values (False, 0, '') override lhs."""
    merged = lhs.copy()
    for key, val in rhs.items():
        if val is None:
            continue
        if key.lower() == _DELEGATION_HEADER_LOWER:
            _set_prop(merged, key, val)
            continue
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(val, dict):
            auth_switched = key == "auth" and (
                ("type" in val and val.get("type") != existing.get("type"))
                or ("impl" in val and val.get("impl") != existing.get("impl"))
            )
            if auth_switched:
                replaced = dict(val)
                if "type" not in replaced and existing.get("type") == "custom":
                    replaced["type"] = "custom"
                merged[key] = replaced
            else:
                merged[key] = merge_properties(existing, val)
        else:
            merged[key] = val
    return merged


def _normalize_before_sync(hadoop_props: t.Dict[str, t.Any], iceberg_props: t.Dict[str, t.Any]) -> None:
    """Normalizes flexible booleans and blank URIs before Hadoop->S3 property syncing."""
    for b_key in _BOOL_S3_KEYS:
        if b_key in iceberg_props:
            parsed = parse_bool_optional(iceberg_props[b_key])
            if parsed is not None:
                iceberg_props[b_key] = "true" if parsed else "false"
            elif _is_blank_str(iceberg_props, b_key):
                iceberg_props.pop(b_key, None)
    for b_key in _BOOL_HADOOP_KEYS:
        if b_key in hadoop_props:
            parsed = parse_bool_optional(hadoop_props[b_key])
            if parsed is not None:
                hadoop_props[b_key] = "true" if parsed else "false"
    for k in _EMPTY_STR_REPLACE_KEYS:
        if _is_blank_str(iceberg_props, k):
            iceberg_props[k] = ""


def _single_dict_dominant_mode(iceberg_props: t.Mapping[str, t.Any], *, is_anon: bool) -> t.Optional[str]:
    has_static = _is_nonempty(iceberg_props.get(S3_ACCESS_KEY_ID)) and _is_nonempty(
        iceberg_props.get(S3_SECRET_ACCESS_KEY)
    )
    has_role = _is_nonempty(iceberg_props.get(S3_ROLE_ARN))
    has_profile = _has_any_nonempty(iceberg_props, _S3_NON_SIGV4_PROFILE_KEYS)
    has_signer = _has_signer(iceberg_props)

    if is_anon:
        return "anonymous"
    if has_static and not has_role:
        return "static"
    if has_role and not has_static:
        return "role"
    if has_profile and not has_static and not has_role:
        return "profile"
    if has_signer and not has_static and not has_role and not has_profile:
        return "signer"
    return None


_NATIVE_HADOOP_KEY_PREFIXES = (
    "hadoop.kms.",
    "hadoop.security.",
    "hadoop.rpc.",
    "hadoop.http.",
    "hadoop.ssl.",
    "hadoop.tmp.",
    "hadoop.proxyuser.",
    "hadoop.caller.",
    "hadoop.registry.",
    "hadoop.util.",
    "hadoop.common.",
)


def _strip_hadoop_wrapper(key: str) -> str:
    """Strips spark.hadoop./hadoop. wrappers while preserving native hadoop.* config keys."""
    if key.startswith("spark.hadoop."):
        return key[len("spark.hadoop.") :]
    if key.startswith("hadoop.") and not key.startswith(_NATIVE_HADOOP_KEY_PREFIXES):
        return key[len("hadoop.") :]
    return key


class SparkPropertiesTranslator:
    """Cleans and translates PySpark/Hadoop catalog properties for native PyIceberg."""

    CLIENT_TO_S3_MAP = _CLIENT_TO_S3_MAP

    @classmethod
    def _strip_prefixes(cls, catalog_name: str, properties: t.Dict[str, t.Any]) -> t.Dict[str, t.Any]:
        """Strips spark/hadoop prefixes with precedence: hadoop < catalog < direct."""
        catalog_prefix = f"spark.sql.catalog.{catalog_name}."
        hadoop_layer: t.Dict[str, t.Any] = {}
        catalog_layer: t.Dict[str, t.Any] = {}
        direct_layer: t.Dict[str, t.Any] = {}
        for k, v in properties.items():
            if v is None:
                continue
            if k.startswith(catalog_prefix):
                clean_k = _strip_hadoop_wrapper(k.replace(catalog_prefix, "", 1))
                target = catalog_layer
            elif k.startswith("spark.hadoop.") or (
                k.startswith("hadoop.") and not k.startswith(_NATIVE_HADOOP_KEY_PREFIXES)
            ):
                clean_k = _strip_hadoop_wrapper(k)
                target = hadoop_layer
            else:
                clean_k = k
                target = direct_layer
            _set_prop(target, clean_k, v)

        merged: t.Dict[str, t.Any] = {}
        for layer in (hadoop_layer, catalog_layer, direct_layer):
            for k, v in layer.items():
                _set_prop(merged, k, v)
        return merged

    @staticmethod
    def _has_aws_credentials_file() -> bool:
        creds_path = os.environ.get("AWS_SHARED_CREDENTIALS_FILE") or os.path.expanduser("~/.aws/credentials")
        try:
            return os.path.isfile(creds_path) and os.path.getsize(creds_path) > 0
        except OSError:
            return False

    @staticmethod
    def _normalize_anonymous_bool(iceberg_props: t.Dict[str, t.Any]) -> None:
        if isinstance(iceberg_props.get(S3_ANONYMOUS), bool):
            iceberg_props[S3_ANONYMOUS] = "true" if iceberg_props[S3_ANONYMOUS] else "false"

    @classmethod
    def _get_last_header_delegation(cls, props: t.Dict[str, t.Any]) -> str:
        """Returns the last case-insensitive header.X-Iceberg-Access-Delegation value."""
        value: t.Any = None
        for k, v in props.items():
            if k.lower() == _DELEGATION_HEADER_LOWER:
                value = v
        return str(value).strip() if value is not None else ""

    @staticmethod
    def _is_nonempty(val: t.Any) -> bool:
        return _is_nonempty(val)

    @classmethod
    def _has_explicit_s3_auth(
        cls, iceberg_props: t.Dict[str, t.Any], *, ignore_sigv4_client_keys: bool = False
    ) -> bool:
        """Returns True if explicit S3 credentials or non-env auth mechanisms are present."""
        delegation_val = cls._get_last_header_delegation(iceberg_props)
        has_vended = bool(delegation_val) and delegation_val.lower() not in _FALSE_STRINGS
        ak_keys = (S3_ACCESS_KEY_ID,) if ignore_sigv4_client_keys else (S3_ACCESS_KEY_ID, AWS_ACCESS_KEY_ID)
        sk_keys = (S3_SECRET_ACCESS_KEY,) if ignore_sigv4_client_keys else (S3_SECRET_ACCESS_KEY, AWS_SECRET_ACCESS_KEY)
        role_profile_keys = (*_profile_keys(ignore_sigv4_client_keys), *_S3_ROLE_KEYS)
        return (
            (_has_any_nonempty(iceberg_props, ak_keys) and _has_any_nonempty(iceberg_props, sk_keys))
            or has_vended
            or _has_signer(iceberg_props)
            or _has_any_nonempty(iceberg_props, role_profile_keys)
        )

    @classmethod
    def apply_anonymous_fallback(cls, iceberg_props: t.Dict[str, t.Any]) -> None:
        """Forces `s3.anonymous = "true"` when no explicit S3, delegated, env, or file auth exists."""
        cls._normalize_anonymous_bool(iceberg_props)
        has_env_aws_auth = bool(
            (os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SECRET_ACCESS_KEY"))
            or any(os.environ.get(var) for var in _AWS_ENV_AUTH_VARS)
            or cls._has_aws_credentials_file()
        )
        has_explicit_anonymous = (
            S3_ANONYMOUS in iceberg_props
            and iceberg_props[S3_ANONYMOUS] is not None
            and str(iceberg_props[S3_ANONYMOUS]).strip() != ""
        )
        if not cls._has_explicit_s3_auth(iceberg_props) and not has_env_aws_auth and not has_explicit_anonymous:
            for conflict_key in (*_S3_STATIC_CRED_KEYS, *_S3_ROLE_KEYS, *_S3_PROFILE_KEYS):
                if iceberg_props.get(conflict_key):
                    iceberg_props.pop(conflict_key, None)
            iceberg_props[S3_ANONYMOUS] = "true"

    @classmethod
    def translate_to_pyiceberg(
        cls,
        catalog_name: str,
        properties: t.Dict[str, t.Any],
        apply_anonymous_fallback: bool = True,
        sigv4_enabled: t.Optional[bool] = None,
    ) -> t.Dict[str, t.Any]:
        """Strips spark/hadoop prefixes, syncs storage configs, and returns PyIceberg properties."""
        cleaned = cls._strip_prefixes(catalog_name, properties)
        hadoop_props: t.Dict[str, t.Any] = {}
        iceberg_props: t.Dict[str, t.Any] = {}
        for k, v in cleaned.items():
            (hadoop_props if k.startswith("fs.s3a.") else iceberg_props)[k] = v

        _normalize_before_sync(hadoop_props, iceberg_props)

        had_explicit_anon = S3_ANONYMOUS in iceberg_props and iceberg_props[S3_ANONYMOUS] is not None
        anon_bool = parse_bool_optional(iceberg_props.get(S3_ANONYMOUS)) if had_explicit_anon else None
        explicit_anon_false, explicit_anon_true = anon_bool is False, anon_bool is True
        effective_sigv4 = (parse_bool_optional(cleaned.get(SIGV4)) is True) if sigv4_enabled is None else sigv4_enabled
        had_hadoop_anon = hadoop_props.get("fs.s3a.aws.credentials.provider") in _ANON_HADOOP_PROVIDERS
        has_non_static_pre = (
            _has_any_nonempty(iceberg_props, (*_S3_ROLE_KEYS, *_profile_keys(effective_sigv4)))
            or _has_signer(iceberg_props)
        )
        had_s3_ak, had_s3_sk = S3_ACCESS_KEY_ID in iceberg_props, S3_SECRET_ACCESS_KEY in iceberg_props
        has_complete_s3_pre = _is_nonempty(iceberg_props.get(S3_ACCESS_KEY_ID)) and _is_nonempty(
            iceberg_props.get(S3_SECRET_ACCESS_KEY)
        )
        if (explicit_anon_true or has_non_static_pre) and not has_complete_s3_pre:
            for h_cred_k in ("fs.s3a.access.key", "fs.s3a.secret.key", "fs.s3a.session.token"):
                hadoop_props.pop(h_cred_k, None)

        HadoopS3PropertiesSyncer.sync_inplace(hadoop_props, iceberg_props)

        # Undo empty/anonymous placeholders injected by the syncer when caller opted out or passed role/profile/signer.
        if explicit_anon_false or (had_hadoop_anon and has_non_static_pre and not had_explicit_anon):
            if not had_explicit_anon and iceberg_props.get(S3_ANONYMOUS) == "true":
                iceberg_props.pop(S3_ANONYMOUS, None)
            if not had_s3_ak and iceberg_props.get(S3_ACCESS_KEY_ID) == "":
                iceberg_props.pop(S3_ACCESS_KEY_ID, None)
            if not had_s3_sk and iceberg_props.get(S3_SECRET_ACCESS_KEY) == "":
                iceberg_props.pop(S3_SECRET_ACCESS_KEY, None)

        has_s3_static = _is_nonempty(iceberg_props.get(S3_ACCESS_KEY_ID)) and _is_nonempty(
            iceberg_props.get(S3_SECRET_ACCESS_KEY)
        )
        anon_provider_active = not explicit_anon_false and not has_non_static_pre and had_hadoop_anon and not has_s3_static
        if anon_provider_active:
            iceberg_props[S3_ACCESS_KEY_ID] = ""
            iceberg_props[S3_SECRET_ACCESS_KEY] = ""
            iceberg_props.pop(S3_SESSION_TOKEN, None)
            _pop_env_keys(iceberg_props, _CLIENT_STATIC_CRED_KEYS, effective_sigv4)

        dominant_mode = _single_dict_dominant_mode(iceberg_props, is_anon=anon_provider_active or explicit_anon_true)
        blocked_client_keys = _SINGLE_DICT_CONFLICT_CLIENT_KEYS.get(dominant_mode, ()) if dominant_mode else ()
        if blocked_client_keys:
            _pop_env_keys(iceberg_props, blocked_client_keys, effective_sigv4)

        explicit_blank_s3_keys = {k for k in _CLIENT_TO_S3_MAP.values() if _is_whitespace_only(iceberg_props.get(k))}
        for k in explicit_blank_s3_keys:
            iceberg_props.pop(k, None)
        for k in _CLIENT_TO_S3_MAP:
            if _is_whitespace_only(iceberg_props.get(k)):
                iceberg_props.pop(k, None)

        for client_k, s3_k in _CLIENT_TO_S3_MAP.items():
            if effective_sigv4 and client_k in _SIGV4_CLIENT_KEYS:
                continue
            if client_k in blocked_client_keys or s3_k in explicit_blank_s3_keys or _is_whitespace_only(cleaned.get(client_k)):
                continue
            if client_k in cleaned and cleaned[client_k] is not None and s3_k not in iceberg_props:
                iceberg_props[s3_k] = cleaned[client_k]

        if dominant_mode in (None, "profile") and S3_PROFILE_NAME not in iceberg_props:
            for alias_k in ("profile_name", "aws.profile"):
                if _is_nonempty(cleaned.get(alias_k)):
                    iceberg_props[S3_PROFILE_NAME] = cleaned[alias_k]
                    break

        cls._normalize_anonymous_bool(iceberg_props)
        if apply_anonymous_fallback:
            cls.apply_anonymous_fallback(iceberg_props)
        return iceberg_props


def _carry_cross_layer_hadoop_props(
    clean_env: t.Dict[str, t.Any], clean_props: t.Dict[str, t.Any]
) -> t.Tuple[t.Dict[str, t.Any], bool]:
    """Preserves cross-layer fs.s3a.* pairs (endpoint<->ssl, proxy host/port/auth) across env & caller."""
    props_for_translation = dict(clean_props)
    if (
        "fs.s3a.endpoint" in clean_props
        and "fs.s3a.connection.ssl.enabled" not in clean_props
        and "fs.s3a.connection.ssl.enabled" in clean_env
    ):
        props_for_translation["fs.s3a.connection.ssl.enabled"] = clean_env["fs.s3a.connection.ssl.enabled"]
    if (
        "fs.s3a.connection.ssl.enabled" in clean_props
        and "fs.s3a.endpoint" not in clean_props
        and "s3.endpoint" not in clean_props
        and "s3.endpoint" not in clean_env
        and "fs.s3a.endpoint" in clean_env
    ):
        props_for_translation["fs.s3a.endpoint"] = clean_env["fs.s3a.endpoint"]

    caller_proxy_host = str(clean_props["fs.s3a.proxy.host"]).strip() if "fs.s3a.proxy.host" in clean_props else None
    env_proxy_host = str(clean_env["fs.s3a.proxy.host"]).strip() if "fs.s3a.proxy.host" in clean_env else None
    caller_cleared_proxy = caller_proxy_host is not None and not caller_proxy_host
    caller_changed_proxy_host = bool(caller_proxy_host) and (
        env_proxy_host is None or caller_proxy_host.lower() != env_proxy_host.lower()
    )
    if (
        not caller_cleared_proxy
        and not caller_changed_proxy_host
        and "s3.proxy-uri" not in clean_props
        and any(k in clean_props for k in _FS_PROXY_KEYS)
        and ("fs.s3a.proxy.host" in clean_props or "s3.proxy-uri" not in clean_env)
    ):
        for proxy_key in _FS_PROXY_KEYS:
            if proxy_key not in props_for_translation and proxy_key in clean_env:
                props_for_translation[proxy_key] = clean_env[proxy_key]
    return props_for_translation, caller_cleared_proxy


def _clear_cred_and_signer_overrides(
    clean_props: t.Dict[str, t.Any],
    translated_env: t.Dict[str, t.Any],
    translated_props: t.Dict[str, t.Any],
    sigv4_enabled: bool,
) -> None:
    """Clears stale session tokens, static credential halves, client.* rotations, and signer keys."""
    s3_token_check = (S3_SESSION_TOKEN,) if sigv4_enabled else (S3_SESSION_TOKEN, AWS_SESSION_TOKEN)
    if any(k in translated_props for k in _static_keys(sigv4_enabled)) and not any(
        k in clean_props or k in translated_props for k in s3_token_check
    ):
        _pop_env_keys(translated_env, (S3_SESSION_TOKEN, AWS_SESSION_TOKEN), sigv4_enabled)
    if _is_cleared(clean_props, S3_SESSION_TOKEN):
        _clear_both(translated_env, translated_props, S3_SESSION_TOKEN)
        _pop_env_key(translated_env, AWS_SESSION_TOKEN, sigv4_enabled)
    if _is_cleared(clean_props, AWS_SESSION_TOKEN):
        _clear_both(translated_env, translated_props, AWS_SESSION_TOKEN)

    has_s3_ak = _is_nonempty(translated_props.get(S3_ACCESS_KEY_ID))
    has_s3_sk = _is_nonempty(translated_props.get(S3_SECRET_ACCESS_KEY))
    for s3_k, aws_k, fs_k, has_other in (
        (S3_ACCESS_KEY_ID, AWS_ACCESS_KEY_ID, "fs.s3a.access.key", has_s3_sk),
        (S3_SECRET_ACCESS_KEY, AWS_SECRET_ACCESS_KEY, "fs.s3a.secret.key", has_s3_ak),
    ):
        cleared = (
            s3_k in clean_props or s3_k in translated_props or (fs_k in clean_props and s3_k not in clean_props)
        ) and not _is_nonempty(translated_props.get(s3_k))
        if cleared:
            translated_env.pop(s3_k, None)
            _pop_env_key(translated_env, aws_k, sigv4_enabled)
            if not has_other:
                _pop_env_keys(translated_env, _S3_STATIC_CRED_KEYS, sigv4_enabled)
            if translated_props.get(s3_k):
                translated_props.pop(s3_k, None)
        if _is_cleared(clean_props, aws_k):
            for k in _CLIENT_STATIC_CRED_KEYS:
                translated_env.pop(k, None)
            if translated_props.get(aws_k):
                translated_props.pop(aws_k, None)

    # Explicit client.* rotation clears conflicting stale env client.* even when SigV4 is enabled.
    caller_client_static_nonempty = _has_any_nonempty(clean_props, (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY))
    if any(k in clean_props for k in (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY)) and AWS_SESSION_TOKEN not in clean_props:
        translated_env.pop(AWS_SESSION_TOKEN, None)
    if caller_client_static_nonempty and AWS_PROFILE_NAME not in clean_props:
        translated_env.pop(AWS_PROFILE_NAME, None)
    if _is_nonempty(clean_props.get(AWS_PROFILE_NAME)) and not caller_client_static_nonempty:
        for k in _CLIENT_STATIC_CRED_KEYS:
            if k not in clean_props:
                translated_env.pop(k, None)

    if _is_cleared(clean_props, S3_SIGNER):
        _clear_both(translated_env, translated_props, S3_SIGNER)
        for extra_k in (S3_SIGNER_URI, "s3.remote-signing-enabled"):
            if extra_k not in clean_props:
                translated_env.pop(extra_k, None)
    if _is_cleared(clean_props, S3_SIGNER_URI):
        _clear_both(translated_env, translated_props, S3_SIGNER_URI)


def _apply_explicit_clears(
    clean_props: t.Dict[str, t.Any],
    translated_env: t.Dict[str, t.Any],
    translated_props: t.Dict[str, t.Any],
    caller_cleared_proxy: bool,
    sigv4_enabled: bool,
) -> None:
    """Applies explicit empty/whitespace clears and s3.*<->client.* override clearing on translated_env."""
    for b_key in _BOOL_S3_KEYS:
        if _is_blank_str(clean_props, b_key):
            _clear_both(translated_env, translated_props, b_key)

    if caller_cleared_proxy and "s3.proxy-uri" not in clean_props:
        translated_env.pop("s3.proxy-uri", None)
    for k in _EMPTY_STR_REPLACE_KEYS:
        if _is_cleared(clean_props, k):
            _clear_both(translated_env, translated_props, k)
    if "s3.endpoint" not in clean_props and _is_cleared(clean_props, "fs.s3a.endpoint"):
        _clear_both(translated_env, translated_props, "s3.endpoint")

    for client_key, s3_key in _CLIENT_TO_S3_MAP.items():
        if client_key not in clean_props and s3_key in translated_props:
            _pop_env_key(translated_env, client_key, sigv4_enabled)

    if _is_cleared(clean_props, S3_REGION) or (
        S3_REGION not in clean_props and _is_cleared(clean_props, "fs.s3a.endpoint.region")
    ):
        _clear_both(translated_env, translated_props, S3_REGION)
        _pop_env_key(translated_env, AWS_REGION, sigv4_enabled)
    for sess_k, other_sess_k in ((S3_ROLE_SESSION_NAME, AWS_ROLE_SESSION_NAME), (AWS_ROLE_SESSION_NAME, S3_ROLE_SESSION_NAME)):
        if _is_cleared(clean_props, sess_k):
            _clear_both(translated_env, translated_props, sess_k)
            translated_env.pop(other_sess_k, None)

    profile_keys = _profile_keys(sigv4_enabled)
    if any(k in clean_props for k in profile_keys):
        _pop_env_keys(translated_env, _S3_PROFILE_KEYS, sigv4_enabled, skip=clean_props)
    for pk in _S3_PROFILE_KEYS:
        val = clean_props.get(pk) if pk in clean_props else translated_props.get(pk)
        if (pk in clean_props or pk in translated_props) and not _is_nonempty(val):
            translated_env.pop(pk, None) if pk in clean_props else _pop_env_key(translated_env, pk, sigv4_enabled)
            if translated_props.get(pk):
                translated_props.pop(pk, None)

    _clear_cred_and_signer_overrides(clean_props, translated_env, translated_props, sigv4_enabled)


def _reconcile_env_auth_modes(
    clean_env: t.Dict[str, t.Any],
    clean_props: t.Dict[str, t.Any],
    translated_env: t.Dict[str, t.Any],
    translated_props: t.Dict[str, t.Any],
    sigv4_enabled: bool,
) -> None:
    """Clears conflicting env auth modes, addressing/retry aliases, and stale anonymous flags."""
    profile_keys = _profile_keys(sigv4_enabled)
    caller_role = _has_any_nonempty(translated_props, _S3_ROLE_KEYS)
    caller_static = _has_any_nonempty(translated_props, _static_keys(sigv4_enabled))
    caller_profile = _has_any_nonempty(translated_props, profile_keys)
    caller_signer = _has_signer(translated_props)

    # Clear conflicting env auth groups based on which auth mode(s) the caller provides.
    if caller_role and not caller_static:
        _pop_env_keys(translated_env, _S3_STATIC_CRED_KEYS, sigv4_enabled)
    elif (caller_profile or caller_signer) and not caller_static:
        _pop_env_keys(translated_env, _S3_STATIC_CRED_KEYS, sigv4_enabled, skip=clean_props)

    if (caller_static or any(k in clean_props for k in _S3_ROLE_KEYS)) and not caller_role:
        for role_k in _S3_ROLE_KEYS:
            translated_env.pop(role_k, None)
            if translated_props.get(role_k) and not _is_nonempty(translated_props.get(role_k)):
                translated_props.pop(role_k, None)
        _pop_env_keys(translated_env, _S3_ROLE_SESSION_KEYS, sigv4_enabled, skip=clean_props)
    elif (caller_profile or caller_signer) and not caller_role:
        _pop_env_keys(translated_env, (*_S3_ROLE_KEYS, *_S3_ROLE_SESSION_KEYS), sigv4_enabled, skip=clean_props)

    if (caller_static or caller_role) and not any(k in clean_props for k in profile_keys):
        _pop_env_keys(translated_env, _S3_PROFILE_KEYS, sigv4_enabled)
    elif caller_signer and not caller_static and not caller_role and not caller_profile:
        _pop_env_keys(translated_env, _S3_PROFILE_KEYS, sigv4_enabled, skip=clean_props)

    if (caller_static or caller_role or caller_profile) and not caller_signer:
        _pop_env_keys(translated_env, _S3_SIGNER_KEYS, sigv4_enabled, skip=clean_props)

    # Addressing-style and retry alias precedence.
    if S3_FORCE_VIRTUAL_ADDRESSING not in clean_props and parse_bool_optional(translated_props.get("s3.path-style-access")) is True:
        translated_env.pop(S3_FORCE_VIRTUAL_ADDRESSING, None)
    if (
        "s3.path-style-access" not in clean_props
        and "fs.s3a.path.style.access" not in clean_props
        and parse_bool_optional(translated_props.get(S3_FORCE_VIRTUAL_ADDRESSING)) is True
    ):
        translated_env.pop("s3.path-style-access", None)
    if "s3.max-attempts" not in clean_props and "s3.connect.max-retries" in translated_props:
        translated_env.pop("s3.max-attempts", None)

    # Anonymous mode reconciliation.
    has_explicit_caller_auth = SparkPropertiesTranslator._has_explicit_s3_auth(
        translated_props, ignore_sigv4_client_keys=sigv4_enabled
    )
    if parse_bool_optional(translated_props.get(S3_ANONYMOUS)) is True and not has_explicit_caller_auth:
        _pop_env_keys(translated_env, _ALL_S3_AUTH_KEYS, sigv4_enabled)
        _pop_delegation_headers(translated_env)
        for conflict_key in (*_S3_STATIC_CRED_KEYS, *_S3_ROLE_KEYS, *_S3_PROFILE_KEYS):
            if not (sigv4_enabled and conflict_key in _SIGV4_CLIENT_KEYS) and translated_props.get(conflict_key):
                translated_props.pop(conflict_key, None)
    if S3_ANONYMOUS not in clean_props and has_explicit_caller_auth:
        translated_env.pop(S3_ANONYMOUS, None)

    if clean_env.get("fs.s3a.aws.credentials.provider") in _ANON_HADOOP_PROVIDERS:
        replaced_provider = (
            "fs.s3a.aws.credentials.provider" in clean_props
            and clean_props.get("fs.s3a.aws.credentials.provider") not in _ANON_HADOOP_PROVIDERS
            and S3_ANONYMOUS not in clean_props
        )
        if replaced_provider:
            translated_env.pop(S3_ANONYMOUS, None)
        if replaced_provider or parse_bool_optional(clean_props.get(S3_ANONYMOUS)) is False:
            for empty_k in (S3_ACCESS_KEY_ID, S3_SECRET_ACCESS_KEY):
                if empty_k not in clean_props and translated_env.get(empty_k) == "":
                    translated_env.pop(empty_k, None)


def _reconcile_catalog_meta(
    clean_props: t.Dict[str, t.Any],
    translated_env: t.Dict[str, t.Any],
    translated_props: t.Dict[str, t.Any],
) -> None:
    """Reconciles py-catalog-impl vs type and auth dict vs legacy token/credential."""
    caller_raw_impl = clean_props.get(PY_CATALOG_IMPL)
    caller_has_impl = isinstance(caller_raw_impl, str) and bool(caller_raw_impl.strip())
    caller_raw_type = clean_props.get(TYPE)
    caller_has_type = isinstance(caller_raw_type, CatalogType) or (
        isinstance(caller_raw_type, str) and bool(caller_raw_type.strip())
    )
    if (caller_has_impl or TYPE in clean_props) and not caller_has_type:
        translated_env.pop(TYPE, None)
    if (caller_has_type or PY_CATALOG_IMPL in clean_props) and not caller_has_impl:
        translated_env.pop(PY_CATALOG_IMPL, None)
    if PY_CATALOG_IMPL in translated_props and not caller_has_impl:
        translated_props.pop(PY_CATALOG_IMPL, None)
    if TYPE in translated_props and not caller_has_type:
        translated_props.pop(TYPE, None)

    caller_auth = clean_props.get("auth")
    caller_has_nonempty_auth = isinstance(caller_auth, dict) and bool(caller_auth)
    if "auth" in clean_props and isinstance(caller_auth, dict) and not caller_auth:
        _clear_both(translated_env, translated_props, "auth")
    if not caller_has_nonempty_auth and _has_any_nonempty(clean_props, ("token", "credential")):
        translated_env.pop("auth", None)
    elif caller_has_nonempty_auth:
        for legacy_key in ("token", "credential"):
            if legacy_key not in clean_props:
                translated_env.pop(legacy_key, None)

    has_tok, has_cred = _is_nonempty(clean_props.get("token")), _is_nonempty(clean_props.get("credential"))
    if has_tok and not has_cred:
        translated_env.pop("credential", None)
    if has_cred and "token" not in clean_props:
        translated_env.pop("token", None)
    for legacy_key in ("token", "credential"):
        if _is_cleared(clean_props, legacy_key):
            _clear_both(translated_env, translated_props, legacy_key)


def resolve_catalog_properties(
    catalog_name: str,
    raw_env: t.Dict[str, t.Any],
    raw_props: t.Dict[str, t.Any],
) -> t.Dict[str, t.Any]:
    """Translates and merges env and caller catalog properties with full override reconciliation."""
    clean_env = SparkPropertiesTranslator._strip_prefixes(catalog_name, raw_env)
    clean_props = SparkPropertiesTranslator._strip_prefixes(catalog_name, raw_props)
    props_for_translation, caller_cleared_proxy = _carry_cross_layer_hadoop_props(clean_env, clean_props)

    raw_sigv4 = clean_props.get(SIGV4) if SIGV4 in clean_props else clean_env.get(SIGV4)
    sigv4_enabled = parse_bool_optional(raw_sigv4) is True

    translated_env = SparkPropertiesTranslator.translate_to_pyiceberg(
        catalog_name, clean_env, apply_anonymous_fallback=False, sigv4_enabled=sigv4_enabled
    )
    translated_props = SparkPropertiesTranslator.translate_to_pyiceberg(
        catalog_name, props_for_translation, apply_anonymous_fallback=False, sigv4_enabled=sigv4_enabled
    )
    _apply_explicit_clears(clean_props, translated_env, translated_props, caller_cleared_proxy, sigv4_enabled)
    _reconcile_env_auth_modes(clean_env, clean_props, translated_env, translated_props, sigv4_enabled)
    _reconcile_catalog_meta(clean_props, translated_env, translated_props)
    return merge_properties(translated_env, translated_props)
