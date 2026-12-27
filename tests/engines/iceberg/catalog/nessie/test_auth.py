"""Unit tests for ``engines.iceberg.catalog.nessie.auth``."""

import math
import time
import unittest
from unittest.mock import MagicMock, patch

from botocore.credentials import Credentials
from pyiceberg.exceptions import OAuthError
import requests

from engines.iceberg.catalog.nessie.auth import (
    NessieAWSSigV4Auth,
    NessieOAuth2Auth,
    _parse_extra_params,
)


def _json_response(status_code: int, payload: dict) -> MagicMock:
    resp = MagicMock(status_code=status_code)
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


class TestNessieAuth(unittest.TestCase):
    def test_impersonation_issuer_url_used_when_primary_token_endpoint_is_set(self):
        """Bug: auth.py:249-260 checks self.token_endpoint before issuer_url.

        When primary token_endpoint and impersonation.issuer_url are both set
        (without impersonation.token_endpoint), impersonation ignores
        impersonation.issuer_url and posts to the primary token_endpoint instead.
        """
        post_urls: list[str] = []

        def fake_get(url, **kwargs):
            return _json_response(200, {"token_endpoint": "https://imp-idp.example/token"})

        def fake_post(url, **kwargs):
            post_urls.append(url)
            return _json_response(200, {"access_token": "tok", "token_type": "Bearer", "expires_in": 300})

        auth = NessieOAuth2Auth(
            token_endpoint="https://primary-idp.example/token",
            issuer_url=None,
            client_id="cid",
            client_secret="csec",
            impersonation_config={
                "enabled": True,
                "issuer_url": "https://imp-idp.example",
                "token_endpoint": None,
            },
        )
        with (
            patch("engines.iceberg.catalog.nessie.auth.requests.get", side_effect=fake_get),
            patch("engines.iceberg.catalog.nessie.auth.requests.post", side_effect=fake_post),
        ):
            auth._refresh_token()

        self.assertEqual(
            post_urls,
            ["https://primary-idp.example/token", "https://imp-idp.example/token"],
        )

    def test_impersonation_uses_preserved_refresh_token_when_not_rotated(self):
        """Bug: auth.py:424-431 passes initial_res.get('refresh_token') to _maybe_impersonate.

        When a refresh_token grant succeeds without rotating refresh_token,
        _maybe_impersonate receives current_refresh_token=None instead of the
        preserved self._refresh_token_value and raises ValueError.
        """
        captured_exchange: dict = {}

        def fake_post(url, data=None, **kwargs):
            if data and data.get("grant_type") == "refresh_token":
                return _json_response(200, {"access_token": "new_acc", "token_type": "Bearer", "expires_in": 300})
            captured_exchange.update(data or {})
            return _json_response(200, {"access_token": "imp_acc", "token_type": "Bearer", "expires_in": 300})

        auth = NessieOAuth2Auth(
            token_endpoint="https://idp.example/token",
            issuer_url=None,
            client_id="cid",
            client_secret="csec",
            token_exchange_config={"subject_token": "current_refresh_token"},
            impersonation_config={"enabled": True},
        )
        auth._refresh_token_value = "orig_rt"
        auth._refresh_expires_at = time.time() + 1000

        with patch("engines.iceberg.catalog.nessie.auth.requests.post", side_effect=fake_post):
            auth._refresh_token()

        self.assertEqual(captured_exchange.get("subject_token"), "orig_rt")

    def test_null_access_token_rejected_with_oauth_error(self):
        """Bug: auth.py:296-297 & 318 accept {'access_token': None} and store 'None'."""
        auth = NessieOAuth2Auth(
            token_endpoint="https://idp.example/token",
            issuer_url=None,
            client_id="cid",
            client_secret="csec",
        )
        resp = _json_response(200, {"access_token": None, "token_type": "Bearer", "expires_in": 300})
        with patch("engines.iceberg.catalog.nessie.auth.requests.post", return_value=resp):
            with self.assertRaises(OAuthError):
                auth._refresh_token()

    def test_empty_access_token_rejected_with_oauth_error(self):
        """Bug: auth.py:296-297 & 318 accept {'access_token': ''} instead of raising OAuthError."""
        auth = NessieOAuth2Auth(
            token_endpoint="https://idp.example/token",
            issuer_url=None,
            client_id="cid",
            client_secret="csec",
        )
        resp = _json_response(200, {"access_token": "", "token_type": "Bearer", "expires_in": 300})
        with patch("engines.iceberg.catalog.nessie.auth.requests.post", return_value=resp):
            with self.assertRaises(OAuthError):
                auth._refresh_token()

    def test_empty_string_expires_in_falls_back_to_default_lifespan(self):
        """Bug: auth.py:100-101 calls float('') and raises ValueError on empty expires_in."""
        auth = NessieOAuth2Auth(
            token_endpoint="https://idp.example/token",
            issuer_url=None,
            client_id="cid",
            client_secret="csec",
            default_access_token_lifespan=60.0,
            refresh_safety_window=10.0,
        )
        resp = _json_response(200, {"access_token": "tok123", "token_type": "Bearer", "expires_in": ""})
        before = time.time()
        with patch("engines.iceberg.catalog.nessie.auth.requests.post", return_value=resp):
            auth._refresh_token()
        self.assertGreaterEqual(auth._expires_at, before + 45.0)

    def test_sigv4_resign_clears_stale_security_token_header(self):
        """Bug: auth.py:130-141 copies r.headers without removing stale SigV4 headers.

        Re-signing a retried request with credentials that lack a session token
        retains and re-signs the old 'X-Amz-Security-Token' header.
        """
        auth = NessieAWSSigV4Auth.__new__(NessieAWSSigV4Auth)
        auth.region = "us-east-1"
        auth.profile = None
        auth.service = "execute-api"
        auth.credentials = Credentials(
            "AKIAIOSFODNN7EXAMPLE",
            "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        )
        req = requests.Request(
            "GET",
            "http://localhost:19120/api/v2/config",
            headers={
                "X-Amz-Date": "20200101T000000Z",
                "X-Amz-Security-Token": "STALE_TOKEN",
                "Authorization": (
                    "AWS4-HMAC-SHA256 Credential=OLD/20200101/us-east-1/execute-api/aws4_request, "
                    "SignedHeaders=host, Signature=dead"
                ),
            },
        ).prepare()
        signed = auth(req)
        self.assertNotIn("X-Amz-Security-Token", signed.headers)

    def test_infinite_expires_in_falls_back_to_default_lifespan(self):
        """Bug: auth.py:93-102 treats float('inf') >= 0 as valid expiry.

        Sets _expires_at=inf so the cached access token never expires or refreshes.
        """
        for val in ("inf", float("inf")):
            with self.subTest(expires_in=val):
                auth = NessieOAuth2Auth(
                    token_endpoint="https://idp.example/token",
                    issuer_url=None,
                    client_id="cid",
                    client_secret="csec",
                    default_access_token_lifespan=60.0,
                    refresh_safety_window=10.0,
                )
                resp = _json_response(
                    200,
                    {"access_token": "tok", "token_type": "Bearer", "expires_in": val},
                )
                with patch("engines.iceberg.catalog.nessie.auth.requests.post", return_value=resp):
                    auth._refresh_token()
                self.assertTrue(
                    math.isfinite(auth._expires_at),
                    f"Expected finite _expires_at for expires_in={val!r}, got {auth._expires_at!r}",
                )

    def test_non_string_access_token_rejected_with_oauth_error(self):
        """Bug: auth.py:304 coerces non-string access_token via _nonempty_str(str(...)).

        Accepts 123 as '123', True as 'True', and {'a': 1} as \"{'a': 1}\" instead
        of raising OAuthError.
        """
        for bad_token in (123, True, {"a": 1}):
            with self.subTest(access_token=bad_token):
                auth = NessieOAuth2Auth(
                    token_endpoint="https://idp.example/token",
                    issuer_url=None,
                    client_id="cid",
                    client_secret="csec",
                )
                resp = _json_response(
                    200,
                    {"access_token": bad_token, "token_type": "Bearer", "expires_in": 300},
                )
                with patch("engines.iceberg.catalog.nessie.auth.requests.post", return_value=resp):
                    with self.assertRaises(OAuthError):
                        auth._refresh_token()

    def test_nan_lifespan_and_safety_window_rejected(self):
        """Bug: auth.py:194-212 compares NaN with <= 0 / >=, which always evaluates False."""
        with self.assertRaises(ValueError):
            NessieOAuth2Auth(
                token_endpoint="https://idp.example/token",
                issuer_url=None,
                client_id="cid",
                client_secret="csec",
                default_access_token_lifespan=float("nan"),
            )
        with self.assertRaises(ValueError):
            NessieOAuth2Auth(
                token_endpoint="https://idp.example/token",
                issuer_url=None,
                client_id="cid",
                client_secret="csec",
                refresh_safety_window=float("nan"),
            )

    def test_token_endpoint_rejects_query_or_fragment(self):
        """Bug: auth.py:169 does not validate token_endpoint against query/fragment.

        Mirrors OAuth2ClientConfig.java:295-307 (RFC 6749 §3.1).
        """
        for endpoint in (
            "https://idp.example/token?foo=bar",
            "https://idp.example/token#frag",
        ):
            with self.subTest(endpoint=endpoint):
                with self.assertRaises(ValueError):
                    NessieOAuth2Auth(
                        token_endpoint=endpoint,
                        issuer_url=None,
                        client_id="cid",
                        client_secret="csec",
                    )

    def test_parse_extra_params_rejects_empty_key(self):
        """Bug: auth.py:51-69 accepts '=val' and inserts empty string key ''."""
        with self.assertRaises(ValueError):
            _parse_extra_params("=val")

    def test_init_rejects_token_exchange_with_impersonation(self):
        """Bug: auth.py:166-254 omits token_exchange + impersonation guard in __init__.

        build_auth_from_properties and upstream OAuth2ClientConfig.java:425 forbid
        enabling impersonation when grant_type is 'token_exchange'.
        """
        with self.assertRaises(ValueError):
            NessieOAuth2Auth(
                token_endpoint="https://idp.example/token",
                issuer_url=None,
                client_id="cid",
                client_secret="csec",
                grant_type="token_exchange",
                token_exchange_config={"subject_token": "tok"},
                impersonation_config={"enabled": True},
            )

    def test_init_rejects_issuer_url_with_query_or_fragment(self):
        """Bug: auth.py:187-244 does not reject query/fragment on issuer_url.

        Discovery appends '/.well-known/openid-configuration', corrupting the URL
        into 'https://idp.example/realms/x?foo=bar/.well-known/openid-configuration'.
        """
        for issuer in (
            "https://idp.example/realms/x?foo=bar",
            "https://idp.example/realms/x#frag",
        ):
            with self.subTest(issuer_url=issuer):
                with self.assertRaises(ValueError):
                    NessieOAuth2Auth(
                        token_endpoint=None,
                        issuer_url=issuer,
                        client_id="cid",
                        client_secret="csec",
                    )

    def test_init_rejects_refresh_lifespan_not_greater_than_safety_window(self):
        """Bug: auth.py:213-231 allows default_refresh_token_lifespan <= refresh_safety_window.

        Refresh tokens without explicit refresh_expires_in are immediately computed
        as expired (now + lifespan - safety_window <= now).
        """
        with self.assertRaises(ValueError):
            NessieOAuth2Auth(
                token_endpoint="https://idp.example/token",
                issuer_url=None,
                client_id="cid",
                client_secret="csec",
                default_refresh_token_lifespan=5.0,
                refresh_safety_window=10.0,
            )

    def test_discover_token_endpoint_ignores_blank_or_non_string_endpoint(self):
        """Bug: auth.py:265-282 caches blank ('   ') or non-string (123) token_endpoint."""
        for bad_endpoint in ("   ", 123):
            with self.subTest(token_endpoint=bad_endpoint):
                auth = NessieOAuth2Auth(
                    token_endpoint=None,
                    issuer_url="https://idp.example/realms/test",
                    client_id="cid",
                    client_secret="csec",
                )
                with patch(
                    "engines.iceberg.catalog.nessie.auth.requests.get",
                    return_value=_json_response(200, {"token_endpoint": bad_endpoint}),
                ):
                    resolved = auth._discover_token_endpoint("https://idp.example/realms/test")
                self.assertEqual(
                    resolved,
                    "https://idp.example/realms/test/protocol/openid-connect/token",
                )

    def test_post_token_request_raises_oauth_error_on_non_json_200(self):
        """Bug: auth.py:338-346 leaks raw JSON decode ValueError on non-JSON HTTP 200."""
        auth = NessieOAuth2Auth(
            token_endpoint="https://idp.example/token",
            issuer_url=None,
            client_id="cid",
            client_secret="csec",
        )
        resp = MagicMock(status_code=200)
        resp.raise_for_status.return_value = None
        resp.json.side_effect = ValueError("No JSON object could be decoded")
        resp.text = "<html>oops</html>"
        with patch("engines.iceberg.catalog.nessie.auth.requests.post", return_value=resp):
            with self.assertRaises(OAuthError):
                auth._refresh_token()

    def test_confidential_client_omits_client_credentials_from_extra_params_body(self):
        """Bug: auth.py:310-322 lets extra_params send client_id/client_secret with Basic auth.

        Violates RFC 6749 §2.3.1 (multiple client authentication methods in one request).
        """
        captured: dict = {}

        def fake_post(url, data=None, auth=None, **kwargs):
            captured["auth"] = auth
            captured["data"] = data
            return _json_response(200, {"access_token": "tok", "token_type": "Bearer", "expires_in": 300})

        auth = NessieOAuth2Auth(
            token_endpoint="https://idp.example/token",
            issuer_url=None,
            client_id="cid",
            client_secret="csec",
            extra_params={"client_id": "dup_id", "client_secret": "dup_sec"},
        )
        with patch("engines.iceberg.catalog.nessie.auth.requests.post", side_effect=fake_post):
            auth._refresh_token()

        self.assertEqual(captured["auth"], ("cid", "csec"))
        self.assertNotIn("client_id", captured["data"])
        self.assertNotIn("client_secret", captured["data"])


if __name__ == "__main__":
    unittest.main()
