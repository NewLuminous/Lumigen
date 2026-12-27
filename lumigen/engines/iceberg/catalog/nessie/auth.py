"""Authentication providers mirroring Project Nessie's Java client.

Mirrors:
- ``org.projectnessie.client.auth.NessieAuthenticationProvider``
- ``org.projectnessie.client.auth.BasicAuthenticationProvider``
- ``org.projectnessie.client.auth.BearerAuthenticationProvider``
- ``org.projectnessie.client.auth.AwsAuthenticationProvider`` (default region: ``us-east-1``)
- ``org.projectnessie.client.auth.oauth2.*`` (non-interactive flows:
  ``client_credentials``, ``password``, ``refresh_token``, ``token_exchange``, ``impersonation``)
"""

from __future__ import annotations

import base64
import json
import logging
import math
import threading
import time
import typing as t
from urllib.parse import urlparse

import requests
from requests.auth import AuthBase
from pyiceberg.exceptions import OAuthError
from pyiceberg.io import AWS_REGION, S3_REGION

from .models import parse_bool, parse_iso_duration

logger = logging.getLogger(__name__)

DEFAULT_AWS_REGION = "us-east-1"
URN_ACCESS_TOKEN = "urn:ietf:params:oauth:token-type:access_token"
URN_REFRESH_TOKEN = "urn:ietf:params:oauth:token-type:refresh_token"
GRANT_TYPE_TOKEN_EXCHANGE = "urn:ietf:params:oauth:grant-type:token-exchange"
_SUPPORTED_OAUTH2_GRANT_TYPES = frozenset({"client_credentials", "password", "token_exchange"})
_WELL_KNOWN_PATHS = (
    "/.well-known/openid-configuration",
    "/.well-known/oauth-authorization-server",
)
_SCOPES_INHERIT = "\\inherit\\"
_CURRENT_ACCESS_TOKEN = "current_access_token"
_CURRENT_REFRESH_TOKEN = "current_refresh_token"
_NO_TOKEN = "no_token"
_UNSET: t.Any = object()


def _nonempty_str(value: t.Any) -> str | None:
    if value is None:
        return None
    raw = str(value).strip()
    return raw if raw else None


def _parse_extra_params(text: str | None) -> dict[str, str]:
    """Port of ``OAuth2AuthenticatorConfig.parseExtraParams``."""
    if not text or not text.strip():
        return {}
    result: dict[str, str] = {}
    for pair in text.split(","):
        if not pair.strip():
            continue
        key_val = pair.split("=", 1)
        key = key_val[0].strip()
        val = key_val[1].strip() if len(key_val) > 1 else ""
        if not key:
            raise ValueError(
                "OAuth2 authentication has configuration errors: "
                "extra parameter name must not be empty (authentication.oauth2.extra-params)"
            )
        if key in result:
            raise ValueError(
                "OAuth2 authentication has configuration errors: "
                f"extra parameter {key!r} is defined multiple times (authentication.oauth2.extra-params)"
            )
        result[key] = val
    return result


def _extract_jwt_exp(token: str) -> float | None:
    """Extract numeric ``exp`` claim from a JWT without verifying signature (mirrors ``JwtToken``)."""
    parts = token.split(".")
    if len(parts) != 3 or not parts[1]:
        return None
    try:
        padded = parts[1] + "=" * (-len(parts[1]) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        exp = payload.get("exp") if isinstance(payload, dict) else None
        if isinstance(exp, (int, float)) and not isinstance(exp, bool):
            parsed_exp = float(exp)
            if math.isfinite(parsed_exp):
                return parsed_exp
    except Exception:
        return None
    return None


def _compute_expiry(
    token: str,
    expires_in: t.Any,
    default_lifespan: float,
    safety_window: float,
    now: float,
) -> float:
    if expires_in is not None and not isinstance(expires_in, bool):
        try:
            parsed = float(str(expires_in).strip())
            if math.isfinite(parsed) and parsed >= 0:
                return now + parsed - safety_window
        except (TypeError, ValueError):
            pass
    jwt_exp = _extract_jwt_exp(token)
    if jwt_exp is not None:
        return jwt_exp - safety_window
    return now + default_lifespan - safety_window


class NessieAWSSigV4Auth(AuthBase):
    """Requests Auth plugin to sign Nessie API calls using AWS SigV4 (execute-api)."""

    def __init__(self, region: str, profile: str | None = None):
        import botocore.session

        clean_region = _nonempty_str(region)
        if not clean_region:
            raise ValueError("AWS region must be a non-empty string for AWS authentication")
        self.region = clean_region
        self.profile = _nonempty_str(profile)
        self.service = "execute-api"
        session = (
            botocore.session.Session(profile=self.profile)
            if self.profile
            else botocore.session.get_session()
        )
        self.credentials = session.get_credentials()

    def __call__(self, r: requests.PreparedRequest) -> requests.PreparedRequest:
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest

        stale_sigv4_headers = (
            "authorization",
            "x-amz-date",
            "x-amz-security-token",
            "x-amz-content-sha256",
        )
        for header_name in [k for k in list(r.headers.keys()) if k.lower() in stale_sigv4_headers]:
            del r.headers[header_name]

        req = AWSRequest(method=r.method, url=r.url, data=r.body, headers=dict(r.headers))
        creds = (
            self.credentials.get_frozen_credentials()
            if self.credentials is not None and hasattr(self.credentials, "get_frozen_credentials")
            else self.credentials
        )
        SigV4Auth(creds, self.service, self.region).add_auth(req)
        r.headers.update(dict(req.headers))
        return r


class NessieOAuth2Auth(AuthBase):
    """Thread-safe OAuth2 authenticator mirroring Nessie's non-interactive OAuth2 client.

    Supports ``client_credentials``, ``password``, ``refresh_token`` renewal,
    RFC 8693 ``token_exchange``, and ``impersonation`` chaining.
    """

    def __init__(
        self,
        token_endpoint: str | None,
        issuer_url: str | None,
        client_id: str | None,
        client_secret: str | None,
        username: str | None = None,
        password: str | None = None,
        scope: str | None = None,
        grant_type: str | None = None,
        verify: t.Union[bool, str] = True,
        *,
        extra_params: dict[str, str] | None = None,
        default_access_token_lifespan: float = 60.0,
        default_refresh_token_lifespan: float = 1800.0,
        refresh_safety_window: float = 10.0,
        token_exchange_config: dict[str, t.Any] | None = None,
        impersonation_config: dict[str, t.Any] | None = None,
        timeout: tuple[float, float] = (5.0, 10.0),
    ):
        self.token_endpoint = _nonempty_str(token_endpoint)
        self.issuer_url = _nonempty_str(issuer_url)
        if self.token_endpoint:
            parsed_ep = urlparse(self.token_endpoint)
            if parsed_ep.query:
                raise ValueError("Token endpoint must not have a query part (authentication.oauth2.token-endpoint)")
            if parsed_ep.fragment:
                raise ValueError("Token endpoint must not have a fragment part (authentication.oauth2.token-endpoint)")
        if self.issuer_url:
            parsed_iss = urlparse(self.issuer_url)
            if parsed_iss.query:
                raise ValueError("Issuer URL must not have a query part (authentication.oauth2.issuer-url)")
            if parsed_iss.fragment:
                raise ValueError("Issuer URL must not have a fragment part (authentication.oauth2.issuer-url)")
        self.client_id = _nonempty_str(client_id)
        self.client_secret = _nonempty_str(client_secret)
        self.username = _nonempty_str(username)
        self.password = password if password is not None else None
        self.scope = _nonempty_str(scope)
        raw_grant_type = (
            grant_type.strip().lower()
            if isinstance(grant_type, str) and grant_type.strip()
            else None
        )
        self.grant_type = raw_grant_type or ("password" if self.username else "client_credentials")
        if self.grant_type not in _SUPPORTED_OAUTH2_GRANT_TYPES:
            raise ValueError(
                f"Unsupported OAuth2 grant type {self.grant_type!r}. "
                f"Supported non-interactive grant types: {sorted(_SUPPORTED_OAUTH2_GRANT_TYPES)}"
            )
        self.verify = verify
        self.extra_params: dict[str, str] = dict(extra_params or {})
        self.default_access_token_lifespan = float(default_access_token_lifespan)
        self.default_refresh_token_lifespan = float(default_refresh_token_lifespan)
        self.refresh_safety_window = float(refresh_safety_window)
        if not math.isfinite(self.default_access_token_lifespan) or self.default_access_token_lifespan <= 0:
            raise ValueError(
                "authentication.oauth2.default-access-token-lifespan must be positive"
            )
        if not math.isfinite(self.default_refresh_token_lifespan) or self.default_refresh_token_lifespan <= 0:
            raise ValueError(
                "authentication.oauth2.default-refresh-token-lifespan must be positive"
            )
        if not math.isfinite(self.refresh_safety_window) or self.refresh_safety_window <= 0:
            raise ValueError(
                "authentication.oauth2.refresh-safety-window must be positive"
            )
        if self.refresh_safety_window >= self.default_access_token_lifespan:
            raise ValueError(
                "authentication.oauth2.refresh-safety-window must be less than "
                "authentication.oauth2.default-access-token-lifespan"
            )
        if self.refresh_safety_window >= self.default_refresh_token_lifespan:
            raise ValueError(
                "authentication.oauth2.refresh-safety-window must be less than "
                "authentication.oauth2.default-refresh-token-lifespan"
            )
        self.token_exchange_config: dict[str, t.Any] = dict(token_exchange_config or {})
        self.impersonation_config: dict[str, t.Any] = dict(impersonation_config or {})
        if imp_iss := _nonempty_str(self.impersonation_config.get("issuer_url")):
            parsed_imp_iss = urlparse(imp_iss)
            if parsed_imp_iss.query:
                raise ValueError(
                    "Issuer URL must not have a query part "
                    "(authentication.oauth2.impersonation.issuer-url)"
                )
            if parsed_imp_iss.fragment:
                raise ValueError(
                    "Issuer URL must not have a fragment part "
                    "(authentication.oauth2.impersonation.issuer-url)"
                )
        if imp_ep := _nonempty_str(self.impersonation_config.get("token_endpoint")):
            parsed_imp_ep = urlparse(imp_ep)
            if parsed_imp_ep.query:
                raise ValueError(
                    "Token endpoint must not have a query part "
                    "(authentication.oauth2.impersonation.token-endpoint)"
                )
            if parsed_imp_ep.fragment:
                raise ValueError(
                    "Token endpoint must not have a fragment part "
                    "(authentication.oauth2.impersonation.token-endpoint)"
                )
        if self.impersonation_config.get("enabled") and self.grant_type == "token_exchange":
            raise ValueError("impersonation cannot be enabled when grant-type is 'token_exchange'")
        if self.grant_type == "token_exchange":
            raw_subject = _nonempty_str(self.token_exchange_config.get("subject_token"))
            if not raw_subject or raw_subject.lower() in (
                _CURRENT_ACCESS_TOKEN,
                _CURRENT_REFRESH_TOKEN,
                _NO_TOKEN,
            ):
                raise ValueError(
                    "authentication.oauth2.token-exchange.subject-token must be configured "
                    "to a static token when grant-type is 'token_exchange'"
                )
        self.timeout = timeout

        self._lock = threading.Lock()
        self._endpoint_cache: dict[str, str] = {}
        self._access_token: str | None = None
        self._expires_at: float = 0.0
        self._refresh_token_value: str | None = None
        self._refresh_expires_at: float = 0.0

    def _discover_token_endpoint(self, issuer_url: str) -> str:
        cached = self._endpoint_cache.get(issuer_url)
        if cached:
            return cached
        base = issuer_url.rstrip("/")
        for suffix in _WELL_KNOWN_PATHS:
            try:
                r = requests.get(base + suffix, timeout=self.timeout, verify=self.verify)
                if r.status_code != 200:
                    continue
                data = r.json()
                endpoint = data.get("token_endpoint") if isinstance(data, dict) else None
                if isinstance(endpoint, str) and endpoint.strip():
                    clean_ep = endpoint.strip()
                    self._endpoint_cache[issuer_url] = clean_ep
                    return clean_ep
            except Exception:
                continue
        fallback = base + "/protocol/openid-connect/token"
        return fallback

    def _resolve_token_endpoint(
        self,
        *,
        token_endpoint: str | None = None,
        issuer_url: str | None = None,
    ) -> str:
        if ep := _nonempty_str(token_endpoint):
            return ep
        if iss := _nonempty_str(issuer_url):
            return self._discover_token_endpoint(iss)
        if self.token_endpoint:
            return self.token_endpoint
        if self.issuer_url:
            return self._discover_token_endpoint(self.issuer_url)
        raise ValueError(
            "Either 'authentication.oauth2.token-endpoint' or 'authentication.oauth2.issuer-url' "
            "must be configured for OAUTH2"
        )

    def _post_token_request(
        self,
        endpoint: str,
        data: dict[str, str],
        *,
        client_id: str | None = _UNSET,
        client_secret: str | None = _UNSET,
    ) -> dict[str, t.Any]:
        cid = self.client_id if client_id is _UNSET else client_id
        csec = self.client_secret if client_secret is _UNSET else client_secret

        # RFC 6749 §2.3.1 / AbstractFlow: confidential clients authenticate via Basic header ONLY;
        # public clients omit Basic auth and send client_id in form body.
        payload = dict(data)
        if cid and csec:
            auth: tuple[str, str] | None = (cid, csec)
            payload.pop("client_id", None)
            payload.pop("client_secret", None)
        else:
            auth = None
            if cid:
                payload["client_id"] = cid

        r = requests.post(endpoint, data=payload, auth=auth, timeout=self.timeout, verify=self.verify)
        if r.status_code >= 400:
            err_msg = f"OAuth2 token request to {endpoint} failed with HTTP {r.status_code}"
            try:
                body = r.json()
                if isinstance(body, dict) and body.get("error"):
                    err_code = body["error"]
                    err_desc = body.get("error_description")
                    err_msg = f"{err_msg} ({err_code})" + (f": {err_desc}" if err_desc else "")
            except Exception:
                text = getattr(r, "text", "") or ""
                if text:
                    err_msg = f"{err_msg}: {text}"
            raise OAuthError(err_msg)
        r.raise_for_status()
        try:
            res = r.json()
        except Exception as exc:
            raise OAuthError(f"OAuth2 token response from {endpoint} was not valid JSON: {exc}") from exc
        access_token = res.get("access_token") if isinstance(res, dict) else None
        if not isinstance(access_token, str) or not access_token.strip():
            raise OAuthError(f"OAuth2 token response from {endpoint} missing 'access_token'")
        token_type = res.get("token_type")
        if token_type is not None and str(token_type).strip().lower() != "bearer":
            raise ValueError(
                f"OAuth2 token type returned from the authenticating server must be 'Bearer', but was: {token_type!r}"
            )
        return res

    def _apply_token_response(
        self,
        res: dict[str, t.Any],
        now: float | None = None,
        *,
        refresh_res: dict[str, t.Any] | None = None,
        preserve_existing_refresh: bool = False,
    ) -> None:
        ts = time.time() if now is None else now
        access_token = str(res["access_token"])
        self._access_token = access_token
        self._expires_at = _compute_expiry(
            access_token,
            res.get("expires_in"),
            self.default_access_token_lifespan,
            self.refresh_safety_window,
            ts,
        )
        rt_source = refresh_res if refresh_res is not None else res
        refresh_token = rt_source.get("refresh_token")
        if isinstance(refresh_token, str) and refresh_token.strip():
            self._refresh_token_value = refresh_token
            self._refresh_expires_at = _compute_expiry(
                self._refresh_token_value,
                rt_source.get("refresh_expires_in"),
                self.default_refresh_token_lifespan,
                self.refresh_safety_window,
                ts,
            )
        elif not preserve_existing_refresh:
            self._refresh_token_value = None
            self._refresh_expires_at = 0.0

    def _build_token_exchange_payload(
        self,
        *,
        current_access_token: str | None = None,
        current_refresh_token: str | None = None,
        scope: str | None = None,
    ) -> dict[str, str]:
        cfg = self.token_exchange_config
        raw_subject = _nonempty_str(cfg.get("subject_token"))
        raw_subject_type = _nonempty_str(cfg.get("subject_token_type"))
        if raw_subject is None or raw_subject.lower() == _CURRENT_ACCESS_TOKEN:
            subject_token = current_access_token
            subject_token_type = raw_subject_type or URN_ACCESS_TOKEN
        elif raw_subject.lower() == _CURRENT_REFRESH_TOKEN:
            subject_token = current_refresh_token
            subject_token_type = raw_subject_type or URN_REFRESH_TOKEN
        else:
            subject_token = raw_subject
            subject_token_type = raw_subject_type or URN_ACCESS_TOKEN

        if not subject_token:
            raise ValueError("Cannot execute OAuth2 token exchange: missing required subject token")

        data: dict[str, str] = {
            **self.extra_params,
            "grant_type": GRANT_TYPE_TOKEN_EXCHANGE,
            "subject_token": subject_token,
            "subject_token_type": subject_token_type,
            "requested_token_type": _nonempty_str(cfg.get("requested_token_type")) or URN_ACCESS_TOKEN,
        }
        raw_actor = _nonempty_str(cfg.get("actor_token"))
        raw_actor_type = _nonempty_str(cfg.get("actor_token_type"))
        if raw_actor and raw_actor.lower() != _NO_TOKEN:
            if raw_actor.lower() == _CURRENT_ACCESS_TOKEN:
                if current_access_token:
                    data["actor_token"] = current_access_token
                    data["actor_token_type"] = raw_actor_type or URN_ACCESS_TOKEN
            elif raw_actor.lower() == _CURRENT_REFRESH_TOKEN:
                if current_refresh_token:
                    data["actor_token"] = current_refresh_token
                    data["actor_token_type"] = raw_actor_type or URN_REFRESH_TOKEN
            else:
                data["actor_token"] = raw_actor
                data["actor_token_type"] = raw_actor_type or URN_ACCESS_TOKEN
        if resource := _nonempty_str(cfg.get("resource")):
            data["resource"] = resource
        if audience := _nonempty_str(cfg.get("audience")):
            data["audience"] = audience
        if scope:
            data["scope"] = scope
        return data

    def _maybe_impersonate(
        self,
        res: dict[str, t.Any],
        *,
        fallback_refresh_token: str | None = None,
    ) -> dict[str, t.Any]:
        imp = self.impersonation_config
        if not imp.get("enabled"):
            return res
        imp_scopes = imp.get("scopes")
        if imp_scopes == _SCOPES_INHERIT or imp_scopes is None:
            effective_scope = self.scope
        else:
            effective_scope = _nonempty_str(imp_scopes)

        alt_client_id = _nonempty_str(imp.get("client_id"))
        if alt_client_id:
            # Mirror ImpersonationConfig: never inherit global secret when alternate client_id is set
            client_id = alt_client_id
            client_secret = _nonempty_str(imp.get("client_secret"))
        else:
            client_id = self.client_id
            client_secret = self.client_secret

        endpoint = self._resolve_token_endpoint(
            token_endpoint=imp.get("token_endpoint"),
            issuer_url=imp.get("issuer_url"),
        )
        data = self._build_token_exchange_payload(
            current_access_token=res.get("access_token"),
            current_refresh_token=res.get("refresh_token") or fallback_refresh_token,
            scope=effective_scope,
        )
        return self._post_token_request(
            endpoint,
            data,
            client_id=client_id,
            client_secret=client_secret,
        )

    def _fetch_initial_tokens(self) -> dict[str, t.Any]:
        endpoint = self._resolve_token_endpoint()
        if self.grant_type == "token_exchange":
            data = self._build_token_exchange_payload(scope=self.scope)
            return self._post_token_request(endpoint, data)

        data = {**self.extra_params, "grant_type": self.grant_type}
        if self.scope:
            data["scope"] = self.scope
        if self.grant_type == "password":
            if self.username:
                data["username"] = self.username
            if self.password is not None:
                data["password"] = self.password
        return self._post_token_request(endpoint, data)

    def _refresh_token(self) -> None:
        now = time.time()
        initial_res: dict[str, t.Any] | None = None
        used_refresh_grant = False
        if self._refresh_token_value and now < self._refresh_expires_at:
            try:
                endpoint = self._resolve_token_endpoint()
                data = {
                    **self.extra_params,
                    "grant_type": "refresh_token",
                    "refresh_token": self._refresh_token_value,
                }
                if self.scope:
                    data["scope"] = self.scope
                initial_res = self._post_token_request(endpoint, data)
                used_refresh_grant = True
            except Exception as exc:
                logger.debug("OAuth2 refresh_token grant failed, falling back to initial grant: %s", exc)
                initial_res = None

        if initial_res is None:
            initial_res = self._fetch_initial_tokens()

        final_res = self._maybe_impersonate(
            initial_res,
            fallback_refresh_token=self._refresh_token_value if used_refresh_grant else None,
        )
        self._apply_token_response(
            final_res,
            now=time.time(),
            refresh_res=initial_res,
            preserve_existing_refresh=used_refresh_grant,
        )

    def __call__(self, r: requests.PreparedRequest) -> requests.PreparedRequest:
        with self._lock:
            if not self._access_token or time.time() >= self._expires_at:
                self._refresh_token()
            token = self._access_token
        r.headers["Authorization"] = f"Bearer {token}"
        return r


def build_auth_from_properties(
    properties: dict[str, t.Any],
    *,
    verify: bool | str = True,
    timeout: tuple[float, float] = (5.0, 10.0),
) -> tuple[AuthBase | tuple[str, str] | None, dict[str, str]]:
    """Build HTTP auth object and extra headers from Nessie properties.

    Consumes authentication properties from ``properties`` in place.
    """
    raw_auth_type = properties.pop("authentication.type", None)
    if raw_auth_type is None:
        raw_auth_type = properties.pop("auth-type", None)
    auth_type = (
        str(raw_auth_type).strip().upper()
        if raw_auth_type is not None and str(raw_auth_type).strip()
        else "NONE"
    )
    headers: dict[str, str] = {}

    if auth_type == "NONE":
        return None, headers

    if auth_type == "BASIC":
        username = properties.pop("authentication.username", None)
        if username is None:
            username = properties.pop("username", None)
        password = properties.pop("authentication.password", None)
        if password is None:
            password = properties.pop("password", None)
        if not _nonempty_str(username) or password is None:
            raise ValueError(
                "username and password must be configured for authentication.type='BASIC'"
            )
        return (str(username), str(password)), headers

    if auth_type == "BEARER":
        token = _nonempty_str(properties.pop("authentication.token", None))
        if not token:
            raise ValueError(
                "authentication.token must be configured for authentication.type='BEARER'"
            )
        headers["Authorization"] = f"Bearer {token}"
        return None, headers

    if auth_type == "AWS":
        raw_aws_region = properties.pop("authentication.aws.region", None)
        aws_region = (
            _nonempty_str(raw_aws_region)
            or _nonempty_str(properties.get(S3_REGION))
            or _nonempty_str(properties.get(AWS_REGION))
            or DEFAULT_AWS_REGION
        )
        aws_profile = _nonempty_str(properties.pop("authentication.aws.profile", None))
        return NessieAWSSigV4Auth(aws_region, profile=aws_profile), headers

    if auth_type == "OAUTH2":
        token_endpoint = properties.pop("authentication.oauth2.token-endpoint", None)
        issuer_url = properties.pop("authentication.oauth2.issuer-url", None)
        client_id = properties.pop("authentication.oauth2.client-id", None)
        client_secret = properties.pop("authentication.oauth2.client-secret", None)
        username = properties.pop("authentication.oauth2.username", None)
        password = properties.pop("authentication.oauth2.password", None)
        # Official Nessie key is client-scopes; keep scope as alias
        client_scopes = properties.pop("authentication.oauth2.client-scopes", None)
        scope_alias = properties.pop("authentication.oauth2.scope", None)
        scope = _nonempty_str(client_scopes) or _nonempty_str(scope_alias)
        grant_type = properties.pop("authentication.oauth2.grant-type", None)
        extra_params = _parse_extra_params(
            properties.pop("authentication.oauth2.extra-params", None)
        )
        default_access_lifespan = parse_iso_duration(
            properties.pop("authentication.oauth2.default-access-token-lifespan", None),
            default=60.0,
        )
        default_refresh_lifespan = parse_iso_duration(
            properties.pop("authentication.oauth2.default-refresh-token-lifespan", None),
            default=1800.0,
        )
        refresh_safety_window = parse_iso_duration(
            properties.pop("authentication.oauth2.refresh-safety-window", None),
            default=10.0,
        )
        token_exchange_config = {
            "resource": properties.pop("authentication.oauth2.token-exchange.resource", None),
            "audience": properties.pop("authentication.oauth2.token-exchange.audience", None),
            "subject_token": properties.pop("authentication.oauth2.token-exchange.subject-token", None),
            "subject_token_type": properties.pop(
                "authentication.oauth2.token-exchange.subject-token-type", None
            ),
            "actor_token": properties.pop("authentication.oauth2.token-exchange.actor-token", None),
            "actor_token_type": properties.pop(
                "authentication.oauth2.token-exchange.actor-token-type", None
            ),
        }
        imp_enabled = bool(
            parse_bool(properties.pop("authentication.oauth2.impersonation.enabled", None), False)
        )
        imp_scopes_raw = properties.pop("authentication.oauth2.impersonation.scopes", None)
        impersonation_config = {
            "enabled": imp_enabled,
            "issuer_url": properties.pop("authentication.oauth2.impersonation.issuer-url", None),
            "token_endpoint": properties.pop(
                "authentication.oauth2.impersonation.token-endpoint", None
            ),
            "client_id": properties.pop("authentication.oauth2.impersonation.client-id", None),
            "client_secret": properties.pop(
                "authentication.oauth2.impersonation.client-secret", None
            ),
            "scopes": _SCOPES_INHERIT if imp_scopes_raw is None else str(imp_scopes_raw),
        }

        if not _nonempty_str(token_endpoint) and not _nonempty_str(issuer_url):
            raise ValueError(
                "Either 'authentication.oauth2.token-endpoint' or 'authentication.oauth2.issuer-url' "
                "must be configured for authentication.type='OAUTH2'"
            )
        norm_grant = (
            grant_type.strip().lower()
            if isinstance(grant_type, str) and grant_type.strip()
            else ("password" if _nonempty_str(username) else "client_credentials")
        )
        if norm_grant not in _SUPPORTED_OAUTH2_GRANT_TYPES:
            raise ValueError(
                f"Unsupported OAuth2 grant type {norm_grant!r}. "
                f"Supported non-interactive grant types: {sorted(_SUPPORTED_OAUTH2_GRANT_TYPES)}"
            )
        if imp_enabled and norm_grant == "token_exchange":
            raise ValueError("impersonation cannot be enabled when grant-type is 'token_exchange'")
        if not _nonempty_str(client_id):
            raise ValueError(
                "authentication.oauth2.client-id must be configured for authentication.type='OAUTH2'"
            )
        if norm_grant == "client_credentials" and not _nonempty_str(client_secret):
            raise ValueError(
                "authentication.oauth2.client-secret must be configured for OAuth2 client_credentials grant"
            )
        if norm_grant == "password" and (not _nonempty_str(username) or password is None):
            raise ValueError(
                "authentication.oauth2.username and password must be configured for OAuth2 password grant"
            )

        return (
            NessieOAuth2Auth(
                token_endpoint=token_endpoint,
                issuer_url=issuer_url,
                client_id=client_id,
                client_secret=client_secret,
                username=username,
                password=password,
                scope=scope,
                grant_type=norm_grant,
                verify=verify,
                extra_params=extra_params,
                default_access_token_lifespan=default_access_lifespan,
                default_refresh_token_lifespan=default_refresh_lifespan,
                refresh_safety_window=refresh_safety_window,
                token_exchange_config=token_exchange_config,
                impersonation_config=impersonation_config,
                timeout=timeout,
            ),
            headers,
        )

    raise ValueError(
        f"Unsupported Nessie authentication.type {auth_type!r}. "
        "Valid values: 'NONE', 'BASIC', 'BEARER', 'AWS', 'OAUTH2'."
    )
