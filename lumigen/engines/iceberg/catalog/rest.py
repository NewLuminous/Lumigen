from __future__ import annotations
import typing as t
from requests import Session
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from pyiceberg.catalog.rest import RestCatalog as BaseRestCatalog
from pyiceberg.exceptions import NoSuchTableError

try:
    from pyiceberg.io import S3_CONNECT_TIMEOUT, S3_REQUEST_TIMEOUT
except ImportError:
    S3_CONNECT_TIMEOUT = "s3.connect-timeout"
    S3_REQUEST_TIMEOUT = "s3.request-timeout"

try:
    from pyiceberg.catalog.rest import (
        OAUTH2_SERVER_URI,
        REST_CLIENT_MAX_RETRIES,
        REST_CLIENT_RETRY_BACKOFF_FACTOR,
        SIGV4,
        SIGV4_MAX_RETRIES,
    )
except ImportError:
    OAUTH2_SERVER_URI = "oauth2-server-uri"
    REST_CLIENT_MAX_RETRIES = "rest.client.max-retries"
    REST_CLIENT_RETRY_BACKOFF_FACTOR = "rest.client.retry-backoff-factor"
    SIGV4 = "rest.sigv4-enabled"
    SIGV4_MAX_RETRIES = "rest.sigv4-max-retries"

if t.TYPE_CHECKING:
    from pyiceberg.table import Table
    from pyiceberg.typedef import Identifier


_CONNECTION_RETRY_STATUS_FORCELIST = (429, 500, 502, 503, 504)
# Only retry idempotent read methods so transient 5xx/drops never replay mutations (POST/DELETE).
_CONNECTION_RETRY_ALLOWED_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_TRUE_STRINGS = frozenset({"true", "1", "yes", "y", "t", "on"})
_FALSE_STRINGS = frozenset({"false", "0", "no", "n", "f", "off"})


def _setdefault_nonempty(props: dict[str, t.Any], key: str, default: str) -> None:
    val = props.get(key)
    if val is None or (isinstance(val, str) and not val.strip()):
        props[key] = default


def _parse_int(value: t.Any, default: t.Optional[int]) -> t.Optional[int]:
    if value is None or isinstance(value, bool) or (isinstance(value, str) and not value.strip()):
        return default
    return int(value)


def _parse_float(value: t.Any, default: t.Optional[float]) -> t.Optional[float]:
    if value is None or isinstance(value, bool) or (isinstance(value, str) and not value.strip()):
        return default
    return float(value)


def _parse_bool(value: t.Any, default: bool = False) -> bool:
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


def _extract_delegation_header(props: t.Mapping[str, t.Any]) -> t.Optional[t.Any]:
    value: t.Any = None
    for k, v in props.items():
        if k.lower() == "header.x-iceberg-access-delegation":
            value = v
    return value


class RestCatalog(BaseRestCatalog):
    def __init__(self, name: str, **properties: str):
        # Call super().__init__ first so /v1/config defaults take precedence over local fallbacks.
        # Leave py-io-impl unset so PyIceberg selects its native default (PyArrowFileIO).
        super().__init__(name, **properties)

        _setdefault_nonempty(self.properties, REST_CLIENT_MAX_RETRIES, "5")
        _setdefault_nonempty(self.properties, REST_CLIENT_RETRY_BACKOFF_FACTOR, "1.5")
        _setdefault_nonempty(self.properties, S3_CONNECT_TIMEOUT, "60")
        _setdefault_nonempty(self.properties, S3_REQUEST_TIMEOUT, "60")

    def _oauth_token_prefixes(self) -> set[str]:
        prefixes: set[str] = set()
        uri = getattr(self, "uri", None)
        if isinstance(uri, str) and uri.strip():
            prefixes.add(f"{uri.rstrip('/')}/v1/oauth/tokens")
        oauth_uri = self.properties.get(OAUTH2_SERVER_URI)
        if isinstance(oauth_uri, str) and oauth_uri.strip():
            prefixes.add(oauth_uri.strip())
        return prefixes

    def _matches_catalog_mutation_prefix(self, prefix: str) -> bool:
        uri_base_lower = self.uri.rstrip("/").lower() if isinstance(getattr(self, "uri", None), str) else ""
        if not uri_base_lower:
            return False
        p_lower = prefix.lower()
        if f"{uri_base_lower}/v1/".startswith(p_lower):
            return True
        catalog_prefix = self.properties.get("prefix")
        if isinstance(catalog_prefix, str) and catalog_prefix.strip():
            norm_prefix = catalog_prefix.strip().strip("/").lower()
            if norm_prefix and f"{uri_base_lower}/v1/{norm_prefix}/".startswith(p_lower):
                return True
        return False

    def _build_retry_strategy(
        self, allow_post: bool = False, retries_override: t.Optional[int] = None
    ) -> Retry:
        raw_retries = (
            retries_override
            if retries_override is not None
            else _parse_int(self.properties.get(REST_CLIENT_MAX_RETRIES), 5)
        )
        retries = max(0, raw_retries if raw_retries is not None else 5)
        raw_backoff = _parse_float(self.properties.get(REST_CLIENT_RETRY_BACKOFF_FACTOR), 1.5)
        backoff = max(0.0, raw_backoff if raw_backoff is not None else 1.5)
        allowed_methods = (
            _CONNECTION_RETRY_ALLOWED_METHODS | {"POST"}
            if allow_post
            else _CONNECTION_RETRY_ALLOWED_METHODS
        )
        return Retry(
            total=retries,
            connect=retries,
            read=retries,
            status=retries,
            backoff_factor=backoff,
            status_forcelist=list(_CONNECTION_RETRY_STATUS_FORCELIST),
            allowed_methods=allowed_methods,
            raise_on_status=False,
        )

    def _config_headers(self, session: Session) -> None:
        super()._config_headers(session)

        # Opt-in X-Iceberg-Access-Delegation: disable PyIceberg's default vended-credentials header
        # unless a truthy header.X-Iceberg-Access-Delegation property is configured.
        explicit_delegation = _extract_delegation_header(self.properties)
        delegation_val = str(explicit_delegation).strip() if explicit_delegation is not None else ""
        if not delegation_val or delegation_val.lower() in _FALSE_STRINGS:
            session.headers.pop("X-Iceberg-Access-Delegation", None)
        else:
            session.headers["X-Iceberg-Access-Delegation"] = delegation_val

        # Mount retry-enabled adapters before super()._create_session() fetches OAuth tokens
        # so transient 5xx/connection drops are retried without replaying mutation POSTs.
        adapter = HTTPAdapter(
            max_retries=self._build_retry_strategy(allow_post=False),
            pool_connections=10,
            pool_maxsize=20,
        )
        session.mount("http://", adapter)
        session.mount("https://", adapter)

        sigv4_enabled = _parse_bool(self.properties.get(SIGV4), False)
        uri_base = self.uri.rstrip("/") if isinstance(getattr(self, "uri", None), str) else ""
        uri_base_lower = uri_base.lower()
        for token_prefix in self._oauth_token_prefixes():
            # Never mount allow_post=True on any prefix that requests.Session.get_adapter()
            # would match for catalog URLs under self.uri (e.g. same host on default port,
            # /v1, or non-slash path prefix), and never shadow SigV4Adapter.
            tp_lower = token_prefix.lower()
            tp_base_lower = tp_lower.rstrip("/")
            if uri_base_lower and (
                self._matches_catalog_mutation_prefix(token_prefix)
                or (
                    sigv4_enabled
                    and (tp_base_lower == uri_base_lower or tp_base_lower.startswith(f"{uri_base_lower}/"))
                )
            ):
                continue
            oauth_adapter = HTTPAdapter(
                max_retries=self._build_retry_strategy(allow_post=True),
                pool_connections=4,
                pool_maxsize=8,
            )
            session.mount(token_prefix, oauth_adapter)

    def _create_session(self) -> Session:
        session = super()._create_session()

        # Apply retry policy uniformly across every mounted adapter (including SigV4Adapter),
        # allowing POST retries only on OAuth2 token endpoints and honoring rest.sigv4-max-retries.
        oauth_prefixes_lower = {p.lower() for p in self._oauth_token_prefixes()}
        sigv4_enabled = _parse_bool(self.properties.get(SIGV4), False)
        sigv4_retries = _parse_int(self.properties.get(SIGV4_MAX_RETRIES), None)
        uri_base_lower = self.uri.rstrip("/").lower() if isinstance(getattr(self, "uri", None), str) else ""
        for prefix, adapter in session.adapters.items():
            if hasattr(adapter, "max_retries"):
                p_lower = prefix.lower()
                p_base_lower = p_lower.rstrip("/")
                is_sigv4 = type(adapter).__name__ == "SigV4Adapter" or (
                    sigv4_enabled and uri_base_lower and p_base_lower == uri_base_lower
                )
                matches_catalog_mutations = self._matches_catalog_mutation_prefix(prefix)
                retries_override = sigv4_retries if (is_sigv4 and sigv4_retries is not None) else None
                adapter.max_retries = self._build_retry_strategy(
                    allow_post=(
                        not is_sigv4
                        and not matches_catalog_mutations
                        and p_lower in oauth_prefixes_lower
                    ),
                    retries_override=retries_override,
                )

        return session

    def table_exists(self, identifier: str | Identifier) -> bool:
        try:
            return super().table_exists(identifier)
        except NoSuchTableError:
            return False
        except NotImplementedError:
            # Server returned 501 for HEAD; fall back to GET / load_table.
            try:
                self.load_table(identifier)
                return True
            except NoSuchTableError:
                return False

    def rename_table(
        self, from_identifier: t.Union[str, Identifier], to_identifier: t.Union[str, Identifier]
    ) -> Table:
        try:
            return super().rename_table(from_identifier, to_identifier)
        except NoSuchTableError as e:
            # Older REST catalogs (e.g. older SeaweedFS versions) may return a raw/unrouted 404
            # for the /tables/rename endpoint itself, which PyIceberg wraps as NoSuchTableError.
            # Avoid matching requests' generic "Not Found for url" on e.__cause__,
            # which appears on every HTTP 404 including real missing-table errors.
            err_msg = str(e)
            if "NoSuchTableException" not in err_msg and (
                "Path not found" in err_msg
                or "Could not decode json payload" in err_msg
                or "Received unexpected JSON Payload" in err_msg
                or "404 page not found" in err_msg.lower()
            ):
                raise NotImplementedError(
                    "The underlying REST catalog does not natively support the table rename operation. "
                    "Please use 'CREATE TABLE ... AS SELECT' followed by 'DROP TABLE' instead."
                ) from e
            raise