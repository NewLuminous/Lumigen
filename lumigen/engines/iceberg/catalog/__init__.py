from __future__ import annotations
import importlib
import typing as t
import os

# Defensive default for S3-compatible gateways (e.g. older SeaweedFS versions) that
# reject or mishandle `aws-chunked` transfer encoding and CRC64NVME checksum trailers.
# Use setdefault so explicit caller/environment configuration is respected.
os.environ.setdefault("AWS_REQUEST_CHECKSUM_CALCULATION", "WHEN_REQUIRED")
os.environ.setdefault("AWS_RESPONSE_CHECKSUM_VALIDATION", "WHEN_REQUIRED")

from pyiceberg.catalog import (
    AVAILABLE_CATALOGS,
    Catalog,
    CatalogType,
    PY_CATALOG_IMPL,
    TYPE,
    _check_required_catalog_properties,
    _import_catalog,
    infer_catalog_type,
)
from pyiceberg.catalog import load_catalog as load_base_catalog
from pyiceberg.utils.config import Config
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
from pyiceberg.exceptions import NotInstalledError

if t.TYPE_CHECKING:
    from pyiceberg.typedef import Properties, RecursiveDict

from utils.connections import HadoopS3PropertiesSyncer

_ENV_CONFIG = Config()
_CANONICAL_DELEGATION_HEADER = "header.X-Iceberg-Access-Delegation"
_TRUE_STRINGS = frozenset({"true", "1", "yes", "y", "t", "on"})
_FALSE_STRINGS = frozenset({"false", "0", "no", "n", "f", "off"})
_ANON_HADOOP_PROVIDERS = frozenset(
    {
        "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider",
        "software.amazon.awssdk.auth.credentials.AnonymousCredentialsProvider",
    }
)
_S3_STATIC_CRED_KEYS = (
    S3_ACCESS_KEY_ID,
    S3_SECRET_ACCESS_KEY,
    S3_SESSION_TOKEN,
    AWS_ACCESS_KEY_ID,
    AWS_SECRET_ACCESS_KEY,
    AWS_SESSION_TOKEN,
)
_S3_ROLE_SESSION_KEYS = (S3_ROLE_SESSION_NAME, AWS_ROLE_SESSION_NAME)
_S3_SIGNER_KEYS = (S3_SIGNER, S3_SIGNER_URI, "s3.remote-signing-enabled")
_SIGV4_CLIENT_KEYS = frozenset(
    {
        AWS_ACCESS_KEY_ID,
        AWS_SECRET_ACCESS_KEY,
        AWS_SESSION_TOKEN,
        AWS_REGION,
        AWS_PROFILE_NAME,
    }
)


def _parse_bool_optional(value: t.Any) -> t.Optional[bool]:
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


def load_rest(name: str, conf: Properties) -> Catalog:
    from engines.iceberg.catalog.rest import RestCatalog

    return RestCatalog(name, **conf)

def load_hive(name: str, conf: Properties) -> Catalog:
    try:
        from engines.iceberg.catalog.hive import HiveCatalog

        return HiveCatalog(name, **conf)
    except ImportError as exc:
        raise NotInstalledError("Apache Hive support not installed: pip install 'pyiceberg[hive]'") from exc

def load_glue(name: str, conf: Properties) -> Catalog:
    try:
        from engines.iceberg.catalog.glue import GlueCatalog

        return GlueCatalog(name, **conf)
    except ImportError as exc:
        raise NotInstalledError("AWS glue support not installed: pip install 'pyiceberg[glue]'") from exc

def load_dynamodb(name: str, conf: Properties) -> Catalog:
    try:
        from engines.iceberg.catalog.dynamodb import DynamoDbCatalog

        return DynamoDbCatalog(name, **conf)
    except ImportError as exc:
        raise NotInstalledError("AWS DynamoDB support not installed: pip install 'pyiceberg[dynamodb]'") from exc
    
def load_bigquery(name: str, conf: Properties) -> Catalog:
    try:
        from engines.iceberg.catalog.bigquery_metastore import BigQueryMetastoreCatalog

        return BigQueryMetastoreCatalog(name, **conf)
    except ImportError as exc:
        raise NotInstalledError("BigQuery support not installed: pip install 'pyiceberg[bigquery]'") from exc
    
def load_hadoop(name: str, conf: Properties) -> Catalog:
    from engines.iceberg.catalog.hadoop import HadoopCatalog

    return HadoopCatalog(name, **conf)

def load_jdbc(name: str, conf: Properties) -> Catalog:
    from engines.iceberg.catalog.jdbc import JDBCCatalog

    return JDBCCatalog(name, **conf)

def load_nessie(name: str, conf: Properties) -> Catalog:
    from engines.iceberg.catalog.nessie import NessieCatalog

    return NessieCatalog(name, **conf)


EXTENDED_CATALOGS: dict[str, t.Callable[[str, Properties], Catalog]] = {
    CatalogType.REST.value: load_rest,
    CatalogType.HIVE.value: load_hive,
    CatalogType.GLUE.value: load_glue,
    CatalogType.DYNAMODB.value: load_dynamodb,
    CatalogType.SQL.value: load_jdbc,
    CatalogType.BIGQUERY.value: load_bigquery,
    "hadoop": load_hadoop,
    "jdbc": load_jdbc,
    "nessie": load_nessie,
}


def _is_rest_catalog_impl(catalog_impl: str) -> bool:
    """Returns True if `catalog_impl` resolves to PyIceberg's RestCatalog or a subclass."""
    try:
        from pyiceberg.catalog.rest import RestCatalog as BaseRestCatalog

        module_path, class_name = catalog_impl.rsplit(".", 1)
        module = importlib.import_module(module_path)
        catalog_cls = getattr(module, class_name)
        return isinstance(catalog_cls, type) and issubclass(catalog_cls, BaseRestCatalog)
    except Exception:
        return False


def _merge_properties(lhs: t.Dict[str, t.Any], rhs: t.Dict[str, t.Any]) -> t.Dict[str, t.Any]:
    """Deep-merges property dicts so explicit falsy rhs values (False, 0, '') override lhs."""
    merged = lhs.copy()
    for key, val in rhs.items():
        if val is None:
            continue
        if key.lower() == "header.x-iceberg-access-delegation":
            for existing_k in [k for k in merged if k.lower() == "header.x-iceberg-access-delegation" and k != _CANONICAL_DELEGATION_HEADER]:
                merged.pop(existing_k, None)
            merged[_CANONICAL_DELEGATION_HEADER] = val
            continue
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(val, dict):
            if key == "auth" and "type" in val and val.get("type") != existing.get("type"):
                merged[key] = dict(val)
            else:
                merged[key] = _merge_properties(existing, val)
        else:
            merged[key] = val
    return merged


def load_catalog(name: t.Optional[str] = None, **properties: t.Optional[str]) -> Catalog:
    if name is None:
        name = _ENV_CONFIG.get_default_catalog_name()

    clean_env = SparkPropertiesTranslator._strip_prefixes(
        name, t.cast(t.Dict[str, t.Any], _ENV_CONFIG.get_catalog_config(name) or {})
    )
    clean_props = SparkPropertiesTranslator._strip_prefixes(
        name, t.cast(t.Dict[str, t.Any], properties)
    )

    # Preserve cross-layer fs.s3a.* pairs (endpoint <-> ssl, proxy host/port/auth)
    # when translating env and caller dicts separately.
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

    _FS_PROXY_KEYS = (
        "fs.s3a.proxy.host",
        "fs.s3a.proxy.port",
        "fs.s3a.proxy.username",
        "fs.s3a.proxy.password",
    )
    caller_proxy_host = (
        str(clean_props["fs.s3a.proxy.host"]).strip() if "fs.s3a.proxy.host" in clean_props else None
    )
    env_proxy_host = (
        str(clean_env["fs.s3a.proxy.host"]).strip() if "fs.s3a.proxy.host" in clean_env else None
    )
    caller_cleared_proxy = caller_proxy_host is not None and not caller_proxy_host
    caller_changed_proxy_host = (
        caller_proxy_host is not None
        and bool(caller_proxy_host)
        and (env_proxy_host is None or caller_proxy_host.lower() != env_proxy_host.lower())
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

    # Translate env and caller dicts separately so caller's fs.s3a.* / client.* overrides
    # always beat stale s3.* keys from _ENV_CONFIG.
    translated_env = SparkPropertiesTranslator.translate_to_pyiceberg(
        name, t.cast(t.Dict[str, t.Any], clean_env), apply_anonymous_fallback=False
    )
    translated_props = SparkPropertiesTranslator.translate_to_pyiceberg(
        name, t.cast(t.Dict[str, t.Any], props_for_translation), apply_anonymous_fallback=False
    )

    if caller_cleared_proxy and "s3.proxy-uri" not in clean_props:
        translated_env.pop("s3.proxy-uri", None)

    # Determine effective SigV4 state so client.* keys required by PyIceberg's SigV4Adapter
    # are not stripped from translated_env when caller overrides S3 storage properties.
    raw_sigv4 = clean_props.get(SIGV4) if SIGV4 in clean_props else clean_env.get(SIGV4)
    sigv4_enabled = _parse_bool_optional(raw_sigv4) is True

    def _pop_env(key: str) -> None:
        if sigv4_enabled and key in _SIGV4_CLIENT_KEYS:
            return
        translated_env.pop(key, None)

    # Prevent stale client.* keys from env surviving when the caller explicitly overrides
    # (or clears with "" / AnonymousAWSCredentialsProvider) the corresponding s3.* key.
    _CLIENT_TO_S3_OVERRIDE_PAIRS: tuple[tuple[str, str], ...] = (
        (AWS_ACCESS_KEY_ID, S3_ACCESS_KEY_ID),
        (AWS_SECRET_ACCESS_KEY, S3_SECRET_ACCESS_KEY),
        (AWS_SESSION_TOKEN, S3_SESSION_TOKEN),
        (AWS_REGION, S3_REGION),
        (AWS_ROLE_ARN, S3_ROLE_ARN),
        (AWS_ROLE_SESSION_NAME, S3_ROLE_SESSION_NAME),
        (AWS_PROFILE_NAME, S3_PROFILE_NAME),
    )
    for client_key, s3_key in _CLIENT_TO_S3_OVERRIDE_PAIRS:
        if client_key not in clean_props and s3_key in translated_props:
            _pop_env(client_key)

    _PROFILE_KEYS = (S3_PROFILE_NAME, AWS_PROFILE_NAME, "profile_name", "aws.profile")
    if any(k in clean_props for k in _PROFILE_KEYS):
        for profile_key in _PROFILE_KEYS:
            if profile_key not in clean_props:
                _pop_env(profile_key)

    # Clear stale env session tokens when caller overrides static credentials without a token.
    caller_overrode_static_creds = any(
        k in translated_props for k in (S3_ACCESS_KEY_ID, S3_SECRET_ACCESS_KEY, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY)
    )
    caller_set_token = any(
        k in clean_props or k in translated_props for k in (S3_SESSION_TOKEN, AWS_SESSION_TOKEN)
    )
    if caller_overrode_static_creds and not caller_set_token:
        _pop_env(S3_SESSION_TOKEN)
        _pop_env(AWS_SESSION_TOKEN)

    # Clear conflicting env auth modes so PyArrowFileIO / FsspecFileIO do not clash.
    caller_set_role_arn = SparkPropertiesTranslator._is_nonempty(
        translated_props.get(S3_ROLE_ARN)
    ) or SparkPropertiesTranslator._is_nonempty(translated_props.get(AWS_ROLE_ARN))
    caller_set_nonempty_static_creds = any(
        SparkPropertiesTranslator._is_nonempty(translated_props.get(k))
        for k in (S3_ACCESS_KEY_ID, S3_SECRET_ACCESS_KEY, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY)
    )
    caller_set_profile = any(
        SparkPropertiesTranslator._is_nonempty(translated_props.get(k)) for k in _PROFILE_KEYS
    )
    caller_set_signer = (
        SparkPropertiesTranslator._is_nonempty(translated_props.get(S3_SIGNER))
        or SparkPropertiesTranslator._is_nonempty(translated_props.get(S3_SIGNER_URI))
        or str(translated_props.get("s3.remote-signing-enabled", "")).strip().lower() == "true"
    )
    if caller_set_role_arn and not caller_set_nonempty_static_creds:
        for cred_key in _S3_STATIC_CRED_KEYS:
            _pop_env(cred_key)
        if not caller_set_signer:
            for signer_key in _S3_SIGNER_KEYS:
                if signer_key not in clean_props:
                    translated_env.pop(signer_key, None)
    if (
        caller_set_nonempty_static_creds
        and not caller_set_role_arn
        and S3_ROLE_ARN not in clean_props
        and AWS_ROLE_ARN not in clean_props
    ):
        translated_env.pop(S3_ROLE_ARN, None)
        translated_env.pop(AWS_ROLE_ARN, None)
        for sess_key in _S3_ROLE_SESSION_KEYS:
            if sess_key not in clean_props:
                translated_env.pop(sess_key, None)
    if caller_set_nonempty_static_creds and not caller_set_signer:
        for signer_key in _S3_SIGNER_KEYS:
            if signer_key not in clean_props:
                translated_env.pop(signer_key, None)
    if (caller_set_nonempty_static_creds or caller_set_role_arn) and not any(
        k in clean_props for k in _PROFILE_KEYS
    ):
        for profile_key in _PROFILE_KEYS:
            _pop_env(profile_key)

    if caller_set_profile and not caller_set_nonempty_static_creds and not caller_set_role_arn:
        for cred_key in (
            *_S3_STATIC_CRED_KEYS,
            S3_ROLE_ARN,
            AWS_ROLE_ARN,
            *_S3_ROLE_SESSION_KEYS,
        ):
            if cred_key not in clean_props:
                _pop_env(cred_key)
        if not caller_set_signer:
            for signer_key in _S3_SIGNER_KEYS:
                if signer_key not in clean_props:
                    translated_env.pop(signer_key, None)

    if (
        caller_set_signer
        and not caller_set_nonempty_static_creds
        and not caller_set_role_arn
        and not caller_set_profile
    ):
        for cred_key in (
            *_S3_STATIC_CRED_KEYS,
            S3_ROLE_ARN,
            AWS_ROLE_ARN,
            *_S3_ROLE_SESSION_KEYS,
            *_PROFILE_KEYS,
        ):
            if cred_key not in clean_props:
                _pop_env(cred_key)

    # Prevent conflicting addressing-style or retry keys from env overriding explicit caller choice.
    if (
        S3_FORCE_VIRTUAL_ADDRESSING not in clean_props
        and _parse_bool_optional(translated_props.get("s3.path-style-access")) is True
    ):
        translated_env.pop(S3_FORCE_VIRTUAL_ADDRESSING, None)
    if (
        "s3.path-style-access" not in clean_props
        and "fs.s3a.path.style.access" not in clean_props
        and _parse_bool_optional(translated_props.get(S3_FORCE_VIRTUAL_ADDRESSING)) is True
    ):
        translated_env.pop("s3.path-style-access", None)
    if "s3.max-attempts" not in clean_props and "s3.connect.max-retries" in translated_props:
        translated_env.pop("s3.max-attempts", None)

    # Clear stale env credentials/auth when caller explicitly requests s3.anonymous=true
    # (PyArrow S3FileSystem rejects anonymous=True combined with access_key/secret_key).
    if (
        _parse_bool_optional(translated_props.get(S3_ANONYMOUS)) is True
        and not SparkPropertiesTranslator._has_explicit_s3_auth(translated_props)
    ):
        for auth_key in (
            *_S3_STATIC_CRED_KEYS,
            S3_PROFILE_NAME,
            AWS_PROFILE_NAME,
            S3_ROLE_ARN,
            AWS_ROLE_ARN,
            *_S3_ROLE_SESSION_KEYS,
            "profile_name",
            "aws.profile",
            *_S3_SIGNER_KEYS,
            _CANONICAL_DELEGATION_HEADER,
        ):
            _pop_env(auth_key)
        # Drop partial non-empty static credential keys from caller props so PyArrowFileIO
        # does not raise ValueError for an orphan access_key/secret_key when anonymous=True.
        for static_key in (
            S3_ACCESS_KEY_ID,
            S3_SECRET_ACCESS_KEY,
            S3_SESSION_TOKEN,
            AWS_ACCESS_KEY_ID,
            AWS_SECRET_ACCESS_KEY,
            AWS_SESSION_TOKEN,
        ):
            if SparkPropertiesTranslator._is_nonempty(translated_props.get(static_key)):
                translated_props.pop(static_key, None)

    # Prevent stale env s3.anonymous="true" (e.g. from AnonymousAWSCredentialsProvider)
    # from overriding explicit caller S3 credentials/auth when caller omits s3.anonymous.
    if S3_ANONYMOUS not in clean_props and SparkPropertiesTranslator._has_explicit_s3_auth(translated_props):
        translated_env.pop(S3_ANONYMOUS, None)

    # Allow caller's py-catalog-impl and type to override whichever one came only from _ENV_CONFIG,
    # while letting empty/whitespace py-catalog-impl clear an env py-catalog-impl value.
    caller_raw_impl = clean_props.get(PY_CATALOG_IMPL)
    caller_has_impl_key = PY_CATALOG_IMPL in clean_props
    caller_has_impl = isinstance(caller_raw_impl, str) and bool(caller_raw_impl.strip())
    caller_raw_type = clean_props.get(TYPE)
    caller_has_type_key = TYPE in clean_props
    caller_has_type = isinstance(caller_raw_type, CatalogType) or (
        isinstance(caller_raw_type, str) and bool(caller_raw_type.strip())
    )
    if (caller_has_impl or caller_has_type_key) and not caller_has_type:
        translated_env.pop(TYPE, None)
    if (caller_has_type or caller_has_impl_key) and not caller_has_impl:
        translated_env.pop(PY_CATALOG_IMPL, None)
    if PY_CATALOG_IMPL in translated_props and not caller_has_impl:
        translated_props.pop(PY_CATALOG_IMPL, None)
    if TYPE in translated_props and not caller_has_type:
        translated_props.pop(TYPE, None)

    # Prevent stale env auth dict from shadowing caller legacy token/credential (or vice versa),
    # and treat explicit caller auth={} as clearing env auth.
    caller_auth = clean_props.get("auth")
    caller_has_nonempty_auth = isinstance(caller_auth, dict) and bool(caller_auth)
    caller_cleared_auth = "auth" in clean_props and isinstance(caller_auth, dict) and not caller_auth
    if caller_cleared_auth:
        translated_env.pop("auth", None)
        translated_props.pop("auth", None)
    if not caller_has_nonempty_auth and any(
        SparkPropertiesTranslator._is_nonempty(clean_props.get(k)) for k in ("token", "credential")
    ):
        translated_env.pop("auth", None)
    elif caller_has_nonempty_auth:
        for legacy_key in ("token", "credential"):
            if legacy_key not in clean_props:
                translated_env.pop(legacy_key, None)

    conf: t.Dict[str, t.Any] = _merge_properties(translated_env, translated_props)

    raw_catalog_impl = conf.get(PY_CATALOG_IMPL)
    catalog_impl = raw_catalog_impl.strip() if isinstance(raw_catalog_impl, str) else raw_catalog_impl
    if catalog_impl:
        conf[PY_CATALOG_IMPL] = catalog_impl
        raw_type = conf.get(TYPE)
        has_type = isinstance(raw_type, CatalogType) or (
            isinstance(raw_type, str) and bool(raw_type.strip())
        )
        if has_type:
            raise ValueError(
                "Must not set both catalog type and py-catalog-impl configurations, "
                f"but found type {raw_type} and py-catalog-impl {catalog_impl}"
            )
        conf.pop(TYPE, None)
        if not _is_rest_catalog_impl(catalog_impl):
            SparkPropertiesTranslator.apply_anonymous_fallback(conf)
        if catalog := _import_catalog(name, catalog_impl, conf):
            return catalog
        raise ValueError(f"Could not initialize Catalog: {catalog_impl}")
    conf.pop(PY_CATALOG_IMPL, None)

    provided_catalog_type = conf.get(TYPE)
    if isinstance(provided_catalog_type, CatalogType):
        catalog_type_str: t.Optional[str] = provided_catalog_type.value.lower()
        conf[TYPE] = provided_catalog_type.value
    elif isinstance(provided_catalog_type, str) and provided_catalog_type.strip():
        catalog_type_str = provided_catalog_type.strip().lower()
        conf[TYPE] = catalog_type_str
    elif provided_catalog_type is None or (
        isinstance(provided_catalog_type, str) and not provided_catalog_type.strip()
    ):
        conf.pop(TYPE, None)
        inferred = infer_catalog_type(name, t.cast("RecursiveDict", conf))
        catalog_type_str = inferred.value.lower() if inferred is not None else None
    else:
        catalog_type_str = None

    # Skip anonymous fallback for REST catalogs so /v1/config defaults/overrides and
    # per-table vended credentials returned by BaseRestCatalog are not shadowed.
    if catalog_type_str != CatalogType.REST.value:
        SparkPropertiesTranslator.apply_anonymous_fallback(conf)

    builtin_type: t.Optional[CatalogType] = None
    if catalog_type_str:
        try:
            builtin_type = CatalogType(catalog_type_str)
        except ValueError:
            builtin_type = None
        if builtin_type is not None:
            _check_required_catalog_properties(name, builtin_type, t.cast("RecursiveDict", conf))

    if catalog_type_str and catalog_type_str in EXTENDED_CATALOGS:
        return EXTENDED_CATALOGS[catalog_type_str](name, t.cast(dict[str, str], conf))

    if builtin_type is not None and builtin_type in AVAILABLE_CATALOGS:
        return AVAILABLE_CATALOGS[builtin_type](name, t.cast(dict[str, str], conf))

    return load_base_catalog(name, **t.cast(dict[str, t.Any], conf))

    
class SparkPropertiesTranslator:
    """
    Utility class dedicated to cleaning and interpreting properties originally 
    defined in a PySpark/Java environment for native PyIceberg consumption.
    """

    CLIENT_TO_S3_MAP = {
        AWS_REGION: S3_REGION,
        AWS_ACCESS_KEY_ID: S3_ACCESS_KEY_ID,
        AWS_SECRET_ACCESS_KEY: S3_SECRET_ACCESS_KEY,
        AWS_SESSION_TOKEN: S3_SESSION_TOKEN,
        AWS_ROLE_ARN: S3_ROLE_ARN,
        AWS_ROLE_SESSION_NAME: S3_ROLE_SESSION_NAME,
        AWS_PROFILE_NAME: S3_PROFILE_NAME,
    }

    @classmethod
    def _strip_prefixes(cls, catalog_name: str, properties: t.Dict[str, t.Any]) -> t.Dict[str, t.Any]:
        """Strips spark/hadoop prefixes with precedence: hadoop < catalog < direct."""
        catalog_prefix = f"spark.sql.catalog.{catalog_name}."
        hadoop_prefixed: t.Dict[str, t.Any] = {}
        catalog_prefixed: t.Dict[str, t.Any] = {}
        direct: t.Dict[str, t.Any] = {}
        for k, v in properties.items():
            if v is None:
                continue
            clean_k = k
            if clean_k.startswith(catalog_prefix):
                clean_k = clean_k.replace(catalog_prefix, "", 1)
                if clean_k.startswith("spark.hadoop."):
                    clean_k = clean_k.replace("spark.hadoop.", "hadoop.", 1)
                if clean_k.startswith("hadoop."):
                    clean_k = clean_k.replace("hadoop.", "", 1)
                target = catalog_prefixed
            elif clean_k.startswith("spark.hadoop.") or clean_k.startswith("hadoop."):
                if clean_k.startswith("spark.hadoop."):
                    clean_k = clean_k.replace("spark.hadoop.", "hadoop.", 1)
                if clean_k.startswith("hadoop."):
                    clean_k = clean_k.replace("hadoop.", "", 1)
                target = hadoop_prefixed
            else:
                target = direct
            if clean_k.lower() == "header.x-iceberg-access-delegation":
                clean_k = _CANONICAL_DELEGATION_HEADER
            target[clean_k] = v
        merged = dict(hadoop_prefixed)
        merged.update(catalog_prefixed)
        merged.update(direct)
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
        if S3_ANONYMOUS in iceberg_props and isinstance(iceberg_props[S3_ANONYMOUS], bool):
            iceberg_props[S3_ANONYMOUS] = "true" if iceberg_props[S3_ANONYMOUS] else "false"

    @classmethod
    def _get_last_header_delegation(cls, props: t.Dict[str, t.Any]) -> str:
        """Returns the last case-insensitive header.X-Iceberg-Access-Delegation value."""
        value: t.Any = None
        for k, v in props.items():
            if k.lower() == "header.x-iceberg-access-delegation":
                value = v
        return str(value).strip() if value is not None else ""

    @staticmethod
    def _is_nonempty(val: t.Any) -> bool:
        return val is not None and (bool(val.strip()) if isinstance(val, str) else bool(val))

    @classmethod
    def _has_explicit_s3_auth(cls, iceberg_props: t.Dict[str, t.Any]) -> bool:
        """Returns True if explicit S3 credentials or non-env auth mechanisms are present."""
        delegation_val = cls._get_last_header_delegation(iceberg_props)
        has_vended_delegation = bool(delegation_val) and delegation_val.lower() != "false"
        has_access_key = cls._is_nonempty(iceberg_props.get(S3_ACCESS_KEY_ID)) or cls._is_nonempty(
            iceberg_props.get(AWS_ACCESS_KEY_ID)
        )
        has_secret_key = cls._is_nonempty(iceberg_props.get(S3_SECRET_ACCESS_KEY)) or cls._is_nonempty(
            iceberg_props.get(AWS_SECRET_ACCESS_KEY)
        )
        has_explicit_creds = has_access_key and has_secret_key
        return (
            has_explicit_creds
            or has_vended_delegation
            or cls._is_nonempty(iceberg_props.get(S3_SIGNER))
            or cls._is_nonempty(iceberg_props.get(S3_SIGNER_URI))
            or str(iceberg_props.get("s3.remote-signing-enabled", "")).strip().lower() == "true"
            or any(
                cls._is_nonempty(iceberg_props.get(k))
                for k in (
                    S3_PROFILE_NAME,
                    AWS_PROFILE_NAME,
                    S3_ROLE_ARN,
                    AWS_ROLE_ARN,
                    "profile_name",
                    "aws.profile",
                )
            )
        )

    @classmethod
    def apply_anonymous_fallback(cls, iceberg_props: t.Dict[str, t.Any]) -> None:
        """
        Forces `s3.anonymous = "true"` only when no explicit S3 credentials,
        delegated/vended credentials, signer, profile, role ARN, or AWS env/file auth exist.
        """
        cls._normalize_anonymous_bool(iceberg_props)

        has_env_aws_auth = bool(
            (os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SECRET_ACCESS_KEY"))
            or os.environ.get("AWS_PROFILE")
            or os.environ.get("AWS_WEB_IDENTITY_TOKEN_FILE")
            or os.environ.get("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI")
            or os.environ.get("AWS_CONTAINER_CREDENTIALS_FULL_URI")
            or cls._has_aws_credentials_file()
        )
        has_explicit_anonymous = (
            S3_ANONYMOUS in iceberg_props
            and iceberg_props[S3_ANONYMOUS] is not None
            and str(iceberg_props[S3_ANONYMOUS]).strip() != ""
        )
        if not cls._has_explicit_s3_auth(iceberg_props) and not has_env_aws_auth and not has_explicit_anonymous:
            for static_key in _S3_STATIC_CRED_KEYS:
                if iceberg_props.get(static_key):
                    iceberg_props.pop(static_key, None)
            iceberg_props[S3_ANONYMOUS] = "true"

    @classmethod
    def translate_to_pyiceberg(
        cls,
        catalog_name: str,
        properties: t.Dict[str, t.Any],
        apply_anonymous_fallback: bool = True,
    ) -> t.Dict[str, t.Any]:
        """
        Cleans spark/hadoop prefixes from a raw mixed dictionary, segregates properties,
        syncs storage configs, and returns a fully compliant PyIceberg dictionary.
        """
        cleaned = cls._strip_prefixes(catalog_name, properties)

        hadoop_props: t.Dict[str, t.Any] = {}
        iceberg_props: t.Dict[str, t.Any] = {}

        # 2. Segregate properties (explicit s3.* first, then fs.s3a.* sync, then client.* fallbacks)
        for k, v in cleaned.items():
            if k.startswith("fs."):
                hadoop_props[k] = v
            else:
                iceberg_props[k] = v

        # Normalize flexible boolean strings before syncing so values like "1"/"yes"/"on" propagate cleanly.
        for b_key in ("s3.path-style-access", S3_FORCE_VIRTUAL_ADDRESSING, S3_ANONYMOUS):
            if b_key in iceberg_props:
                parsed = _parse_bool_optional(iceberg_props[b_key])
                if parsed is not None:
                    iceberg_props[b_key] = "true" if parsed else "false"
        for b_key in ("fs.s3a.path.style.access", "fs.s3a.connection.ssl.enabled"):
            if b_key in hadoop_props:
                parsed = _parse_bool_optional(hadoop_props[b_key])
                if parsed is not None:
                    hadoop_props[b_key] = "true" if parsed else "false"

        # 3. Synchronize storage configurations before applying client.* fallbacks so empty or
        # default client.* keys never block explicit fs.s3a.* values.
        had_explicit_s3_anonymous = (
            S3_ANONYMOUS in iceberg_props and iceberg_props[S3_ANONYMOUS] is not None
        )
        explicit_s3_anonymous_false = (
            had_explicit_s3_anonymous
            and _parse_bool_optional(iceberg_props.get(S3_ANONYMOUS)) is False
        )
        had_s3_ak = S3_ACCESS_KEY_ID in iceberg_props
        had_s3_sk = S3_SECRET_ACCESS_KEY in iceberg_props
        HadoopS3PropertiesSyncer.sync_inplace(hadoop_props, iceberg_props)

        # If caller explicitly opted out of anonymous mode, undo empty placeholders injected by
        # HadoopS3PropertiesSyncer for AnonymousAWSCredentialsProvider so client.* creds apply.
        if explicit_s3_anonymous_false:
            if not had_s3_ak and iceberg_props.get(S3_ACCESS_KEY_ID) == "":
                iceberg_props.pop(S3_ACCESS_KEY_ID, None)
            if not had_s3_sk and iceberg_props.get(S3_SECRET_ACCESS_KEY) == "":
                iceberg_props.pop(S3_SECRET_ACCESS_KEY, None)

        anon_provider_active = (
            not explicit_s3_anonymous_false
            and hadoop_props.get("fs.s3a.aws.credentials.provider") in _ANON_HADOOP_PROVIDERS
            and not cls._is_nonempty(iceberg_props.get(S3_ACCESS_KEY_ID))
            and not cls._is_nonempty(iceberg_props.get(S3_SECRET_ACCESS_KEY))
        )
        if anon_provider_active:
            for client_cred_k in (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_SESSION_TOKEN):
                iceberg_props.pop(client_cred_k, None)

        for client_k, s3_k in cls.CLIENT_TO_S3_MAP.items():
            if anon_provider_active and client_k in (
                AWS_ACCESS_KEY_ID,
                AWS_SECRET_ACCESS_KEY,
                AWS_SESSION_TOKEN,
            ):
                continue
            if client_k in cleaned and cleaned[client_k] is not None and s3_k not in iceberg_props:
                iceberg_props[s3_k] = cleaned[client_k]

        cls._normalize_anonymous_bool(iceberg_props)

        # 4. Optional anonymous fallback (deferred in load_catalog until after env/server config merge)
        if apply_anonymous_fallback:
            cls.apply_anonymous_fallback(iceberg_props)

        return iceberg_props