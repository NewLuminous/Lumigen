from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from pyiceberg.io import AWS_PROFILE_NAME, AWS_ROLE_ARN, S3_PROFILE_NAME, S3_ROLE_ARN
from pyiceberg.io.fsspec import FsspecFileIO
from pyiceberg.io.pyarrow import PyArrowFileIO
from pyiceberg.utils.properties import get_first_property_value

from engines.iceberg.catalog.properties import (
    SparkPropertiesTranslator,
    merge_properties,
    parse_bool_optional,
    resolve_catalog_properties,
)


class TestIcebergCatalogProperties(unittest.TestCase):
    def test_auth_type_override_does_not_leak_custom_impl_from_env(self):
        env = {
            "type": "rest",
            "uri": "http://example",
            "auth": {"type": "custom", "impl": "pkg.MyAuth", "custom": {"k": "v"}},
        }
        caller = {
            "auth": {
                "type": "oauth2",
                "oauth2": {
                    "client_id": "id",
                    "client_secret": "sec",
                    "token_url": "http://example/v1/oauth/tokens",
                },
            }
        }
        resolved = resolve_catalog_properties("mycat", env, caller)
        self.assertEqual(resolved["auth"]["type"], "oauth2")
        self.assertNotIn("impl", resolved["auth"])

    def test_same_auth_type_still_deep_merges(self):
        env = {
            "type": "rest",
            "uri": "http://example",
            "auth": {"type": "oauth2", "oauth2": {"scope": "catalog"}},
        }
        caller = {
            "auth": {
                "type": "oauth2",
                "oauth2": {
                    "client_id": "id",
                    "client_secret": "sec",
                    "token_url": "http://example/v1/oauth/tokens",
                },
            }
        }
        resolved = resolve_catalog_properties("mycat", env, caller)
        self.assertEqual(
            resolved["auth"]["oauth2"],
            {
                "scope": "catalog",
                "client_id": "id",
                "client_secret": "sec",
                "token_url": "http://example/v1/oauth/tokens",
            },
        )

    def test_caller_anonymous_provider_clears_env_client_credentials(self):
        env = {
            "type": "rest",
            "uri": "http://example",
            "client.access-key-id": "env-secret-ak",
            "client.secret-access-key": "env-secret-sk",
        }
        caller = {
            "fs.s3a.aws.credentials.provider": "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider",
        }
        resolved = resolve_catalog_properties("mycat", env, caller)
        self.assertNotIn("client.access-key-id", resolved)
        self.assertNotIn("client.secret-access-key", resolved)
        self.assertEqual(resolved.get("s3.anonymous"), "true")
        self.assertEqual(resolved.get("s3.access-key-id"), "")
        self.assertEqual(resolved.get("s3.secret-access-key"), "")

    def test_explicit_empty_s3_key_not_overwritten_by_client_key(self):
        out = SparkPropertiesTranslator.translate_to_pyiceberg(
            "mycat",
            {
                "client.access-key-id": "old-ak",
                "s3.access-key-id": "",
                "client.region": "us-east-1",
                "s3.region": "",
            },
            apply_anonymous_fallback=False,
        )
        self.assertEqual(out["s3.access-key-id"], "")
        self.assertEqual(out["s3.region"], "")

    def test_ssl_flag_override_does_not_clobber_explicit_env_s3_endpoint(self):
        env = {
            "type": "rest",
            "uri": "http://example",
            "s3.endpoint": "https://explicit-s3.example.com",
            "fs.s3a.endpoint": "stale-hadoop.example.com:9000",
        }
        resolved = resolve_catalog_properties("mycat", env, {"fs.s3a.connection.ssl.enabled": "false"})
        self.assertEqual(resolved["s3.endpoint"], "https://explicit-s3.example.com")

    def test_ssl_flag_override_still_rewrites_hadoop_only_env_endpoint(self):
        env = {
            "type": "rest",
            "uri": "http://example",
            "fs.s3a.endpoint": "minio.example.com:9000",
        }
        resolved = resolve_catalog_properties("mycat", env, {"fs.s3a.connection.ssl.enabled": "false"})
        self.assertEqual(resolved["s3.endpoint"], "http://minio.example.com:9000")

    def test_clearing_proxy_host_does_not_build_corrupt_proxy_uri(self):
        env = {
            "type": "rest",
            "uri": "http://example",
            "fs.s3a.proxy.host": "corp-proxy",
            "fs.s3a.proxy.port": "8080",
        }
        resolved = resolve_catalog_properties("mycat", env, {"fs.s3a.proxy.host": ""})
        self.assertNotIn("s3.proxy-uri", resolved)

    def test_mixed_case_delegation_header_caller_beats_env(self):
        env = {
            "type": "rest",
            "uri": "http://example",
            "header.x-iceberg-access-delegation": "vended-credentials",
        }
        resolved = resolve_catalog_properties(
            "mycat", env, {"header.X-Iceberg-Access-Delegation": "false"}
        )
        self.assertEqual(resolved.get("header.X-Iceberg-Access-Delegation"), "false")
        self.assertNotIn("header.x-iceberg-access-delegation", resolved)

    def test_profile_name_and_aws_profile_detected_as_explicit_auth(self):
        for key in ("profile_name", "aws.profile"):
            with self.subTest(key=key):
                self.assertTrue(SparkPropertiesTranslator._has_explicit_s3_auth({key: "my-prof"}))

    def test_caller_path_style_access_overrides_env_virtual_addressing(self):
        env = {
            "type": "rest",
            "uri": "http://example",
            "s3.force-virtual-addressing": "true",
        }
        resolved = resolve_catalog_properties("mycat", env, {"s3.path-style-access": "true"})
        self.assertEqual(resolved.get("s3.path-style-access"), "true")
        self.assertNotIn("s3.force-virtual-addressing", resolved)

    def test_s3_connect_max_retries_beats_env_max_attempts(self):
        env = {
            "type": "rest",
            "uri": "http://example",
            "s3.max-attempts": "9",
        }
        resolved = resolve_catalog_properties("mycat", env, {"s3.connect.max-retries": "1"})
        self.assertNotIn("s3.max-attempts", resolved)
        self.assertEqual(resolved.get("s3.connect.max-retries"), "1")

    def test_new_proxy_host_does_not_leak_env_proxy_credentials(self):
        env = {
            "type": "rest",
            "uri": "http://example",
            "fs.s3a.proxy.host": "corp-proxy.internal",
            "fs.s3a.proxy.port": "8080",
            "fs.s3a.proxy.username": "corp_user",
            "fs.s3a.proxy.password": "corp_secret",
        }
        resolved_new = resolve_catalog_properties(
            "proxy_new", env, {"fs.s3a.proxy.host": "unauth-proxy.local", "fs.s3a.proxy.port": "3128"}
        )
        self.assertEqual(resolved_new.get("s3.proxy-uri"), "http://unauth-proxy.local:3128")

        resolved_same = resolve_catalog_properties(
            "proxy_same", env, {"fs.s3a.proxy.host": "corp-proxy.internal", "fs.s3a.proxy.port": "9090"}
        )
        self.assertEqual(
            resolved_same.get("s3.proxy-uri"), "http://corp_user:corp_secret@corp-proxy.internal:9090"
        )

    def test_explicit_anonymous_clears_env_signer_delegation_and_partial_creds(self):
        env = {
            "type": "rest",
            "uri": "http://example",
            "s3.access-key-id": "env_ak",
            "s3.secret-access-key": "env_sk",
            "s3.signer": "S3V4RestSigner",
            "s3.signer.uri": "http://signer:8181",
            "s3.remote-signing-enabled": "true",
            "header.X-Iceberg-Access-Delegation": "vended-credentials",
        }
        resolved = resolve_catalog_properties(
            "anon_clear", env, {"s3.anonymous": "true", "s3.access-key-id": "partial_ak"}
        )
        self.assertIsNone(resolved.get("s3.signer"))
        self.assertIsNone(resolved.get("s3.signer.uri"))
        self.assertIsNone(resolved.get("s3.remote-signing-enabled"))
        self.assertIsNone(resolved.get("s3.access-key-id"))
        self.assertIsNone(resolved.get("s3.secret-access-key"))
        self.assertFalse(any(k.lower() == "header.x-iceberg-access-delegation" for k in resolved))

    def test_whitespace_creds_not_treated_as_explicit_auth(self):
        with (
            patch.dict("os.environ", {}, clear=True),
            patch.object(SparkPropertiesTranslator, "_has_aws_credentials_file", return_value=False),
        ):
            props = SparkPropertiesTranslator.translate_to_pyiceberg(
                "ws_creds", {"s3.access-key-id": "   ", "s3.secret-access-key": "   "}
            )
            self.assertFalse(SparkPropertiesTranslator._has_explicit_s3_auth(props))
            self.assertEqual(props.get("s3.anonymous"), "true")

    def test_catalog_specific_fs_prop_beats_global_spark_hadoop_prop(self):
        props = SparkPropertiesTranslator.translate_to_pyiceberg(
            "mycat",
            {
                "spark.sql.catalog.mycat.fs.s3a.endpoint": "http://catalog-specific:9000",
                "spark.hadoop.fs.s3a.endpoint": "http://global-hadoop:9000",
            },
        )
        self.assertEqual(props.get("s3.endpoint"), "http://catalog-specific:9000")

    def test_caller_client_role_and_profile_override_env_s3_keys(self):
        env = {
            "type": "rest",
            "uri": "http://example",
            "s3.role-arn": "arn:aws:iam::111111111111:role/stale-env-role",
            "s3.profile-name": "stale-env-profile",
        }
        resolved = resolve_catalog_properties(
            "role_profile_override",
            env,
            {
                "client.role-arn": "arn:aws:iam::222222222222:role/caller-role",
                "client.profile-name": "caller-profile",
            },
        )
        self.assertEqual(
            get_first_property_value(resolved, S3_ROLE_ARN, AWS_ROLE_ARN),
            "arn:aws:iam::222222222222:role/caller-role",
        )
        self.assertEqual(
            get_first_property_value(resolved, S3_PROFILE_NAME, AWS_PROFILE_NAME),
            "caller-profile",
        )

    def test_clearing_role_arn_and_overriding_profile_clears_stale_env_keys(self):
        env = {
            "type": "rest",
            "uri": "http://example",
            "client.role-arn": "arn:aws:iam::111111111111:role/stale-env-role",
            "s3.profile-name": "stale-env-profile",
        }
        resolved = resolve_catalog_properties(
            "clear_role_override_profile",
            env,
            {
                "s3.role-arn": "",
                "profile_name": "caller-profile",
                "s3.access-key-id": "ak",
                "s3.secret-access-key": "sk",
            },
        )
        self.assertNotIn("client.role-arn", resolved)
        self.assertNotIn("s3.profile-name", resolved)
        self.assertEqual(resolved.get("profile_name"), "caller-profile")
        self.assertNotIn("py-io-impl", resolved)

    def test_role_arn_clears_stale_static_creds_in_env(self):
        env = {
            "type": "rest",
            "uri": "http://example",
            "s3.access-key-id": "env_ak",
            "s3.secret-access-key": "env_sk",
        }
        resolved = resolve_catalog_properties(
            "role_clears_static",
            env,
            {"s3.role-arn": "arn:aws:iam::123456789012:role/caller", "s3.region": "us-east-1"},
        )
        self.assertFalse(resolved.get("s3.access-key-id"))
        self.assertFalse(resolved.get("s3.secret-access-key"))

    def test_caller_static_creds_or_role_arn_clear_stale_env_profile(self):
        env = {
            "type": "rest",
            "uri": "http://example",
            "s3.profile-name": "nonexistent_env_profile_xyz",
            "s3.region": "us-east-1",
            "s3.endpoint": "http://127.0.0.1:1",
        }
        resolved_static = resolve_catalog_properties(
            "static_clears_profile",
            env,
            {"s3.access-key-id": "caller_ak", "s3.secret-access-key": "caller_sk"},
        )
        self.assertNotIn("s3.profile-name", resolved_static)

        resolved_role = resolve_catalog_properties(
            "role_clears_profile",
            env,
            {"s3.role-arn": "arn:aws:iam::123456789012:role/caller-role"},
        )
        self.assertNotIn("s3.profile-name", resolved_role)

    def test_half_cleared_static_creds_with_anonymous_fallback_works_with_pyarrow(self):
        with (
            patch.dict("os.environ", {"AWS_EC2_METADATA_DISABLED": "true"}, clear=True),
            patch.object(SparkPropertiesTranslator, "_has_aws_credentials_file", return_value=False),
        ):
            env = {
                "type": "in-memory",
                "s3.access-key-id": "env_ak",
                "s3.secret-access-key": "env_sk",
                "s3.region": "us-east-1",
                "s3.endpoint": "http://127.0.0.1:1",
            }
            resolved = resolve_catalog_properties("half_cleared", env, {"s3.access-key-id": ""})
            SparkPropertiesTranslator.apply_anonymous_fallback(resolved)
            self.assertEqual(resolved.get("s3.anonymous"), "true")
            self.assertFalse(resolved.get("s3.secret-access-key"))
            PyArrowFileIO(resolved)._initialize_s3_fs("bucket")

    def test_anonymous_provider_with_same_dict_client_creds_works_with_pyarrow(self):
        translated = SparkPropertiesTranslator.translate_to_pyiceberg(
            "anon_provider_client_creds",
            {
                "fs.s3a.aws.credentials.provider": "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider",
                "client.access-key-id": "stale_ak",
                "client.secret-access-key": "stale_sk",
                "s3.region": "us-east-1",
                "s3.endpoint": "http://127.0.0.1:1",
            },
        )
        self.assertEqual(translated.get("s3.anonymous"), "true")
        self.assertNotIn("client.access-key-id", translated)
        self.assertNotIn("client.secret-access-key", translated)
        PyArrowFileIO(translated)._initialize_s3_fs("bucket")

    def test_env_s3_signer_cleared_by_caller_static_creds(self):
        env = {
            "type": "rest",
            "uri": "http://mock-rest:8181",
            "s3.signer": "S3V4RestSigner",
            "s3.signer.uri": "http://env-signer:8181",
            "s3.remote-signing-enabled": "true",
        }
        resolved = resolve_catalog_properties(
            "c", env, {"s3.access-key-id": "caller_ak", "s3.secret-access-key": "caller_sk"}
        )
        self.assertIsNone(resolved.get("s3.signer"))
        self.assertIsNone(resolved.get("s3.signer.uri"))
        self.assertIsNone(resolved.get("s3.remote-signing-enabled"))

    def test_explicit_s3_anonymous_false_preserves_client_creds_with_hadoop_anon_provider(self):
        res = SparkPropertiesTranslator.translate_to_pyiceberg(
            "c",
            {
                "fs.s3a.aws.credentials.provider": "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider",
                "s3.anonymous": "false",
                "client.access-key-id": "my_ak",
                "client.secret-access-key": "my_sk",
            },
        )
        self.assertEqual(res.get("s3.access-key-id"), "my_ak")
        self.assertEqual(res.get("s3.secret-access-key"), "my_sk")

    def test_caller_client_role_session_name_overrides_env_s3_role_session_name(self):
        env = {
            "type": "rest",
            "uri": "http://mock-rest:8181",
            "s3.role-arn": "arn:aws:iam::123:role/r",
            "s3.role-session-name": "env-session",
        }
        resolved = resolve_catalog_properties("c", env, {"client.role-session-name": "caller-session"})
        self.assertEqual(
            get_first_property_value(resolved, "s3.role-session-name", "client.role-session-name"),
            "caller-session",
        )

    def test_caller_empty_auth_plus_token_clears_env_auth(self):
        env = {
            "type": "rest",
            "uri": "http://mock-rest:8181",
            "auth": {
                "type": "oauth2",
                "oauth2": {
                    "client_id": "env-cid",
                    "client_secret": "env-csec",
                    "token_url": "http://idp/tok",
                },
            },
        }
        resolved = resolve_catalog_properties("c", env, {"auth": {}, "token": "my_tok"})
        self.assertNotIn("auth", resolved)
        self.assertEqual(resolved.get("token"), "my_tok")

    def test_sigv4_caller_client_creds_with_s3_anonymous_clears_env_s3_static_creds(self):
        env = {
            "type": "rest",
            "uri": "http://mock:8181",
            "s3.access-key-id": "env_ak",
            "s3.secret-access-key": "env_sk",
            "s3.region": "us-east-1",
        }
        caller = {
            "rest.sigv4-enabled": "true",
            "client.access-key-id": "sigv4_ak",
            "client.secret-access-key": "sigv4_sk",
            "client.region": "us-east-1",
            "s3.anonymous": "true",
        }
        resolved = resolve_catalog_properties("sigv4_anon", env, caller)
        self.assertNotIn("s3.access-key-id", resolved)
        self.assertNotIn("s3.secret-access-key", resolved)
        self.assertEqual(resolved.get("client.access-key-id"), "sigv4_ak")

    def test_sigv4_caller_client_creds_with_s3_role_profile_signer_clears_env_s3_static_creds(self):
        base_env = {
            "type": "rest",
            "uri": "http://mock:8181",
            "rest.sigv4-enabled": "true",
            "s3.access-key-id": "env_ak",
            "s3.secret-access-key": "env_sk",
            "s3.region": "us-east-1",
        }
        sigv4_caller = {
            "client.access-key-id": "sigv4_ak",
            "client.secret-access-key": "sigv4_sk",
            "client.region": "us-east-1",
        }
        for label, extra in (
            ("role_arn", {"s3.role-arn": "arn:aws:iam::123456789012:role/caller"}),
            ("profile", {"s3.profile-name": "caller-prof"}),
            ("signer", {"s3.signer": "S3V4RestSigner", "s3.signer.uri": "http://signer:8181"}),
        ):
            with self.subTest(mode=label):
                resolved = resolve_catalog_properties(
                    f"sigv4_{label}", base_env, {**sigv4_caller, **extra}
                )
                self.assertNotIn("s3.access-key-id", resolved)
                self.assertNotIn("s3.secret-access-key", resolved)
                self.assertEqual(resolved.get("client.access-key-id"), "sigv4_ak")

    def test_translate_static_s3_creds_ignores_profile_alias_for_fsspec(self):
        res = SparkPropertiesTranslator.translate_to_pyiceberg(
            "static_profile_alias",
            {
                "s3.access-key-id": "ak",
                "s3.secret-access-key": "sk",
                "profile_name": "nonexistent_prof_xyz",
                "s3.region": "us-east-1",
                "s3.endpoint": "http://127.0.0.1:1",
            },
        )
        self.assertNotIn("s3.profile-name", res)
        fs = FsspecFileIO(res).get_fs("s3")
        _ = fs.s3

    def test_apply_anonymous_fallback_clears_whitespace_profile_name(self):
        props = {"s3.profile-name": "   ", "s3.region": "us-east-1", "s3.endpoint": "http://127.0.0.1:1"}
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(SparkPropertiesTranslator, "_has_aws_credentials_file", return_value=False),
        ):
            SparkPropertiesTranslator.apply_anonymous_fallback(props)
        self.assertEqual(props.get("s3.anonymous"), "true")
        self.assertNotIn("s3.profile-name", props)
        fs = FsspecFileIO(props).get_fs("s3")
        _ = fs.s3

    def test_hadoop_anon_provider_with_orphan_s3_access_key_works_with_pyarrow(self):
        res = SparkPropertiesTranslator.translate_to_pyiceberg(
            "orphan_ak_anon",
            {
                "fs.s3a.aws.credentials.provider": "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider",
                "s3.access-key-id": "orphan_ak",
                "s3.region": "us-east-1",
                "s3.endpoint": "http://127.0.0.1:1",
            },
        )
        self.assertEqual(res.get("s3.anonymous"), "true")
        self.assertEqual(res.get("s3.access-key-id"), "")
        self.assertEqual(res.get("s3.secret-access-key"), "")
        PyArrowFileIO(res)._initialize_s3_fs("bucket")

    def test_whitespace_s3_proxy_uri_clears_env_proxy_for_pyarrow(self):
        env = {
            "type": "rest",
            "uri": "http://mock:8181",
            "s3.proxy-uri": "http://env-proxy:8080",
            "s3.region": "us-east-1",
        }
        resolved = resolve_catalog_properties("ws_proxy", env, {"s3.proxy-uri": "   "})
        self.assertNotIn("s3.proxy-uri", resolved)
        PyArrowFileIO(resolved)._initialize_s3_fs("bucket")

    def test_whitespace_s3_access_key_clears_env_key_without_crashing_pyarrow(self):
        env = {
            "type": "rest",
            "uri": "http://mock-rest:8181",
            "s3.access-key-id": "env_ak",
            "s3.secret-access-key": "env_sk",
            "s3.region": "us-east-1",
        }
        for clear_key in ("s3.access-key-id", "s3.secret-access-key"):
            with self.subTest(clear_key=clear_key):
                resolved = resolve_catalog_properties("c", env, {clear_key: "   "})
                self.assertFalse(resolved.get("s3.access-key-id"))
                self.assertFalse(resolved.get("s3.secret-access-key"))
                PyArrowFileIO(resolved)._initialize_s3_fs("bucket")

    def test_sigv4_client_creds_plus_s3_role_arn_does_not_copy_client_creds_to_s3(self):
        caller = {
            "type": "rest",
            "uri": "http://mock-rest:8181",
            "rest.sigv4-enabled": "true",
            "client.access-key-id": "sigv4_ak",
            "client.secret-access-key": "sigv4_sk",
            "client.region": "us-east-1",
            "s3.role-arn": "arn:aws:iam::123456789012:role/MyRole",
        }
        resolved = resolve_catalog_properties("c", {}, caller)
        self.assertNotIn("s3.access-key-id", resolved)
        self.assertNotIn("s3.secret-access-key", resolved)
        self.assertEqual(resolved.get("client.access-key-id"), "sigv4_ak")
        self.assertEqual(resolved.get("s3.role-arn"), "arn:aws:iam::123456789012:role/MyRole")

    def test_sigv4_client_creds_plus_s3_profile_or_signer_does_not_leak_s3_static_creds(self):
        res_prof = SparkPropertiesTranslator.translate_to_pyiceberg(
            "c",
            {
                "rest.sigv4-enabled": "true",
                "client.access-key-id": "sigv4_ak",
                "client.secret-access-key": "sigv4_sk",
                "client.region": "us-east-1",
                "s3.profile-name": "storage-prof",
            },
        )
        self.assertNotIn("s3.access-key-id", res_prof)
        self.assertNotIn("s3.secret-access-key", res_prof)
        self.assertEqual(res_prof.get("s3.profile-name"), "storage-prof")

        res_signer = SparkPropertiesTranslator.translate_to_pyiceberg(
            "c",
            {
                "rest.sigv4-enabled": "true",
                "client.access-key-id": "sigv4_ak",
                "client.secret-access-key": "sigv4_sk",
                "client.region": "us-east-1",
                "s3.signer": "S3V4RestSigner",
                "s3.signer.uri": "http://signer:8181",
            },
        )
        self.assertNotIn("s3.access-key-id", res_signer)
        self.assertNotIn("s3.secret-access-key", res_signer)
        self.assertEqual(res_signer.get("s3.signer"), "S3V4RestSigner")

    def test_non_sigv4_s3_anonymous_true_does_not_copy_client_creds_to_s3(self):
        res = SparkPropertiesTranslator.translate_to_pyiceberg(
            "c",
            {
                "s3.anonymous": "true",
                "client.access-key-id": "ak",
                "client.secret-access-key": "sk",
                "s3.region": "us-east-1",
            },
        )
        self.assertNotIn("s3.access-key-id", res)
        self.assertNotIn("s3.secret-access-key", res)

    def test_whitespace_profile_cleared_without_crashing_fsspec_file_io(self):
        env = {
            "type": "rest",
            "uri": "http://mock-rest:8181",
            "s3.profile-name": "env-prof",
            "s3.region": "us-east-1",
        }
        resolved = resolve_catalog_properties("c", env, {"s3.profile-name": "   ", "s3.anonymous": "true"})
        self.assertNotIn("s3.profile-name", resolved)
        fs = FsspecFileIO(resolved).get_fs("s3")
        _ = fs.s3

    def test_anonymous_mode_strips_whitespace_static_creds_and_role_arn_for_pyarrow(self):
        for bad_key in ("s3.access-key-id", "s3.role-arn"):
            with self.subTest(bad_key=bad_key):
                resolved = resolve_catalog_properties(
                    "anon_ws",
                    {},
                    {
                        "type": "rest",
                        "uri": "http://mock-rest:8181",
                        "s3.anonymous": "true",
                        bad_key: "   ",
                        "s3.region": "us-east-1",
                        "s3.endpoint": "http://127.0.0.1:1",
                    },
                )
                self.assertNotIn(bad_key, resolved)
                fs = PyArrowFileIO(resolved)._initialize_s3_fs("bucket")
                self.assertIsNotNone(fs)

        with (
            patch.dict("os.environ", {}, clear=True),
            patch.object(SparkPropertiesTranslator, "_has_aws_credentials_file", return_value=False),
        ):
            props = SparkPropertiesTranslator.translate_to_pyiceberg(
                "nonrest_anon_ws",
                {
                    "s3.role-arn": "   ",
                    "s3.region": "us-east-1",
                    "s3.endpoint": "http://127.0.0.1:1",
                },
                apply_anonymous_fallback=True,
            )
            self.assertEqual(props.get("s3.anonymous"), "true")
            self.assertNotIn("s3.role-arn", props)
            fs = PyArrowFileIO(props)._initialize_s3_fs("bucket")
            self.assertIsNotNone(fs)

    def test_clearing_role_arn_with_static_creds_clears_env_role_session_name(self):
        env = {
            "type": "rest",
            "uri": "http://mock-rest:8181",
            "s3.role-arn": "arn:aws:iam::123456789012:role/env-role",
            "s3.role-session-name": "env-session",
            "client.role-session-name": "env-client-session",
        }
        resolved_empty = resolve_catalog_properties(
            "clear_role_empty",
            env,
            {
                "s3.role-arn": "",
                "s3.access-key-id": "caller_ak",
                "s3.secret-access-key": "caller_sk",
                "s3.region": "us-east-1",
                "s3.endpoint": "http://127.0.0.1:1",
            },
        )
        self.assertNotIn("s3.role-session-name", resolved_empty)
        self.assertNotIn("client.role-session-name", resolved_empty)

        resolved_ws = resolve_catalog_properties(
            "clear_role_ws",
            env,
            {
                "s3.role-arn": "   ",
                "s3.access-key-id": "caller_ak",
                "s3.secret-access-key": "caller_sk",
                "s3.region": "us-east-1",
                "s3.endpoint": "http://127.0.0.1:1",
            },
        )
        self.assertNotIn("s3.role-session-name", resolved_ws)
        self.assertNotIn("client.role-session-name", resolved_ws)
        self.assertNotIn("s3.role-arn", resolved_ws)
        fs = PyArrowFileIO(resolved_ws)._initialize_s3_fs("bucket")
        self.assertIsNotNone(fs)

    def test_anon_provider_with_role_arn_does_not_crash_pyarrow(self):
        for role_key in ("s3.role-arn", "client.role-arn"):
            with self.subTest(role_key=role_key):
                res = SparkPropertiesTranslator.translate_to_pyiceberg(
                    "c",
                    {
                        "fs.s3a.aws.credentials.provider": "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider",
                        role_key: "arn:aws:iam::123456789012:role/MyRole",
                        "s3.region": "us-east-1",
                        "s3.endpoint": "http://127.0.0.1:1",
                    },
                )
                self.assertNotEqual(res.get("s3.anonymous"), "true")
                self.assertNotIn("s3.access-key-id", res)
                self.assertNotIn("s3.secret-access-key", res)
                with patch("pyarrow.fs.S3FileSystem") as mock_s3fs:
                    PyArrowFileIO(res)._initialize_s3_fs("bucket")
                    mock_s3fs.assert_called_once()
                    self.assertNotEqual(mock_s3fs.call_args.kwargs.get("anonymous"), True)

    def test_clearing_only_secret_key_clears_orphan_access_key(self):
        env = {
            "type": "rest",
            "uri": "http://mock-rest:8181",
            "s3.access-key-id": "env_ak",
            "s3.secret-access-key": "env_sk",
            "s3.region": "us-east-1",
        }
        resolved = resolve_catalog_properties("c", env, {"s3.secret-access-key": ""})
        self.assertFalse(resolved.get("s3.access-key-id"))
        self.assertFalse(resolved.get("s3.secret-access-key"))
        PyArrowFileIO(resolved)._initialize_s3_fs("bucket")

    def test_custom_auth_impl_change_does_not_leak_previous_impl_config(self):
        env = {
            "type": "rest",
            "uri": "http://mock-rest:8181",
            "auth": {"type": "custom", "impl": "pkg.AuthA", "custom": {"secret_a": "leaked", "shared": "old"}},
        }
        resolved = resolve_catalog_properties(
            "c", env, {"auth": {"type": "custom", "impl": "pkg.AuthB", "custom": {"token_b": "new"}}}
        )
        self.assertEqual(resolved["auth"]["impl"], "pkg.AuthB")
        self.assertNotIn("secret_a", resolved["auth"]["custom"])
        self.assertNotIn("shared", resolved["auth"]["custom"])
        self.assertEqual(resolved["auth"]["custom"], {"token_b": "new"})

    def test_profile_name_and_aws_profile_map_to_s3_profile_name(self):
        env = {
            "type": "rest",
            "uri": "http://mock-rest:8181",
            "s3.access-key-id": "env_ak",
            "s3.secret-access-key": "env_sk",
        }
        for alias_k in ("profile_name", "aws.profile"):
            with self.subTest(alias_k=alias_k):
                resolved = resolve_catalog_properties(
                    "c",
                    env,
                    {alias_k: "my-prof", "py-io-impl": "pyiceberg.io.fsspec.FsspecFileIO"},
                )
                self.assertEqual(resolved.get("s3.profile-name"), "my-prof")
                io = FsspecFileIO(resolved)
                self.assertEqual(io.get_fs("s3").storage_options.get("profile"), "my-prof")

    def test_translate_s3_static_creds_does_not_leak_client_session_token_role_or_profile(self):
        res = SparkPropertiesTranslator.translate_to_pyiceberg(
            "c",
            {
                "s3.access-key-id": "storage_ak",
                "s3.secret-access-key": "storage_sk",
                "s3.region": "us-east-1",
                "client.session-token": "stale-sts-token",
                "client.role-arn": "arn:aws:iam::123:role/other",
                "client.role-session-name": "other-session",
                "client.profile-name": "other_prof",
            },
        )
        for key in (
            "s3.session-token",
            "s3.role-arn",
            "s3.role-session-name",
            "s3.profile-name",
            "client.session-token",
            "client.role-arn",
            "client.role-session-name",
            "client.profile-name",
        ):
            self.assertNotIn(key, res)
        PyArrowFileIO(res)._initialize_s3_fs("bucket")

    def test_translate_s3_role_arn_clears_conflicting_client_static_creds_non_sigv4(self):
        res = SparkPropertiesTranslator.translate_to_pyiceberg(
            "c",
            {
                "s3.role-arn": "arn:aws:iam::123:role/myrole",
                "s3.region": "us-east-1",
                "client.access-key-id": "stale_ak",
                "client.secret-access-key": "stale_sk",
                "client.session-token": "stale_tok",
            },
        )
        self.assertNotIn("client.access-key-id", res)
        self.assertNotIn("client.secret-access-key", res)
        self.assertNotIn("client.session-token", res)
        with patch("pyarrow.fs.S3FileSystem") as mock_s3fs:
            PyArrowFileIO(res)._initialize_s3_fs("bucket")
            kwargs = mock_s3fs.call_args.kwargs
            self.assertEqual(kwargs.get("role_arn"), "arn:aws:iam::123:role/myrole")
            self.assertIsNone(kwargs.get("access_key"))
            self.assertIsNone(kwargs.get("secret_key"))
            self.assertIsNone(kwargs.get("session_token"))

    def test_translate_s3_anonymous_true_clears_conflicting_client_static_creds_non_sigv4(self):
        res = SparkPropertiesTranslator.translate_to_pyiceberg(
            "c",
            {
                "s3.anonymous": "true",
                "s3.region": "us-east-1",
                "client.access-key-id": "stale_ak",
                "client.secret-access-key": "stale_sk",
                "client.session-token": "stale_tok",
            },
        )
        self.assertNotIn("client.access-key-id", res)
        self.assertNotIn("client.secret-access-key", res)
        self.assertNotIn("client.session-token", res)
        PyArrowFileIO(res)._initialize_s3_fs("bucket")

    def test_merge_properties_auth_impl_override_preserves_custom_auth_type(self):
        env = {"auth": {"type": "custom", "impl": "pkg.OldAuth", "custom": {"k": "old"}}}
        merged = merge_properties(env, {"auth": {"impl": "pkg.NewAuth", "custom": {"k": "new"}}})
        self.assertEqual(merged["auth"]["type"], "custom")
        self.assertEqual(merged["auth"]["impl"], "pkg.NewAuth")

    def test_hadoop_anon_provider_with_explicit_s3_profile_or_signer_clears_anonymous(self):
        res_prof = SparkPropertiesTranslator.translate_to_pyiceberg(
            "c",
            {
                "fs.s3a.aws.credentials.provider": "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider",
                "s3.profile-name": "myprof",
                "s3.region": "us-east-1",
            },
        )
        self.assertNotEqual(res_prof.get("s3.anonymous"), "true")
        self.assertNotIn("s3.access-key-id", res_prof)
        self.assertNotIn("s3.secret-access-key", res_prof)

        res_sig = SparkPropertiesTranslator.translate_to_pyiceberg(
            "c",
            {
                "fs.s3a.aws.credentials.provider": "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider",
                "s3.signer": "S3V4RestSigner",
                "s3.signer.uri": "http://signer:8181",
            },
        )
        self.assertNotEqual(res_sig.get("s3.anonymous"), "true")
        self.assertNotIn("s3.access-key-id", res_sig)
        self.assertNotIn("s3.secret-access-key", res_sig)

    def test_sigv4_caller_rotates_client_creds_preserves_env_s3_storage_creds_and_region(self):
        env = {
            "type": "rest",
            "uri": "http://mock-rest:8181",
            "rest.sigv4-enabled": "true",
            "client.access-key-id": "old_sigv4_ak",
            "client.secret-access-key": "old_sigv4_sk",
            "client.region": "us-east-1",
            "s3.access-key-id": "storage_ak",
            "s3.secret-access-key": "storage_sk",
            "s3.session-token": "storage_sts_tok",
            "s3.region": "us-west-2",
        }
        caller = {
            "client.access-key-id": "new_sigv4_ak",
            "client.secret-access-key": "new_sigv4_sk",
            "client.region": "eu-west-1",
        }
        resolved = resolve_catalog_properties("c", env, caller)
        self.assertEqual(resolved.get("client.access-key-id"), "new_sigv4_ak")
        self.assertEqual(resolved.get("s3.access-key-id"), "storage_ak")
        self.assertEqual(resolved.get("s3.secret-access-key"), "storage_sk")
        self.assertEqual(resolved.get("s3.session-token"), "storage_sts_tok")
        self.assertEqual(resolved.get("s3.region"), "us-west-2")

    def test_sigv4_caller_client_creds_preserves_env_s3_role_arn_and_anonymous(self):
        env = {
            "type": "rest",
            "uri": "http://mock-rest:8181",
            "rest.sigv4-enabled": "true",
            "s3.role-arn": "arn:aws:iam::123:role/storage",
            "s3.region": "us-west-2",
        }
        caller = {
            "client.access-key-id": "sigv4_ak",
            "client.secret-access-key": "sigv4_sk",
            "client.region": "us-east-1",
        }
        resolved = resolve_catalog_properties("c", env, caller)
        self.assertEqual(resolved.get("s3.role-arn"), "arn:aws:iam::123:role/storage")
        self.assertNotIn("s3.access-key-id", resolved)

    def test_sigv4_caller_client_profile_preserves_env_s3_storage_creds(self):
        env = {
            "type": "rest",
            "uri": "http://mock-rest:8181",
            "rest.sigv4-enabled": "true",
            "s3.access-key-id": "storage_ak",
            "s3.secret-access-key": "storage_sk",
            "s3.region": "us-west-2",
        }
        resolved = resolve_catalog_properties("c", env, {"client.profile-name": "sigv4-prof"})
        self.assertEqual(resolved.get("client.profile-name"), "sigv4-prof")
        self.assertEqual(resolved.get("s3.access-key-id"), "storage_ak")
        self.assertEqual(resolved.get("s3.secret-access-key"), "storage_sk")
        self.assertNotIn("s3.profile-name", resolved)

    def test_sigv4_caller_clearing_client_ak_preserves_env_s3_storage_creds(self):
        env = {
            "type": "rest",
            "uri": "http://mock-rest:8181",
            "rest.sigv4-enabled": "true",
            "client.access-key-id": "old_sigv4_ak",
            "client.secret-access-key": "old_sigv4_sk",
            "client.region": "us-east-1",
            "s3.access-key-id": "storage_ak",
            "s3.secret-access-key": "storage_sk",
        }
        resolved = resolve_catalog_properties(
            "c", env, {"client.access-key-id": "", "client.profile-name": "sigv4-prof"}
        )
        self.assertEqual(resolved.get("s3.access-key-id"), "storage_ak")
        self.assertEqual(resolved.get("s3.secret-access-key"), "storage_sk")

    def test_sigv4_client_profile_with_hadoop_anon_provider_keeps_anonymous(self):
        res = SparkPropertiesTranslator.translate_to_pyiceberg(
            "c",
            {
                "rest.sigv4-enabled": "true",
                "client.profile-name": "sigv4-prof",
                "fs.s3a.aws.credentials.provider": "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider",
            },
            apply_anonymous_fallback=False,
        )
        self.assertEqual(res.get("s3.anonymous"), "true")
        self.assertEqual(res.get("client.profile-name"), "sigv4-prof")
        self.assertNotIn("s3.profile-name", res)

    def test_whitespace_s3_endpoint_clears_env_endpoint_for_pyarrow_and_fsspec(self):
        env = {
            "type": "rest",
            "uri": "http://mock-rest:8181",
            "s3.endpoint": "http://env-s3:9000",
            "s3.region": "us-east-1",
            "s3.anonymous": "true",
        }
        self.assertFalse(resolve_catalog_properties("c", env, {"s3.endpoint": "   "}).get("s3.endpoint"))
        self.assertFalse(resolve_catalog_properties("c", env, {"fs.s3a.endpoint": "   "}).get("s3.endpoint"))

    def test_hadoop_s3a_creds_do_not_pollute_explicit_s3_anonymous_or_role_arn(self):
        out_anon = SparkPropertiesTranslator.translate_to_pyiceberg(
            "c",
            {
                "hadoop.fs.s3a.access.key": "cluster_ak",
                "hadoop.fs.s3a.secret.key": "cluster_sk",
                "s3.anonymous": "true",
                "s3.region": "us-east-1",
            },
        )
        self.assertNotIn("s3.access-key-id", out_anon)
        self.assertNotIn("s3.secret-access-key", out_anon)
        PyArrowFileIO(out_anon)._initialize_s3_fs("bucket")

        out_role = SparkPropertiesTranslator.translate_to_pyiceberg(
            "c",
            {
                "hadoop.fs.s3a.access.key": "cluster_ak",
                "hadoop.fs.s3a.secret.key": "cluster_sk",
                "s3.role-arn": "arn:aws:iam::123456789012:role/MyRole",
                "s3.region": "us-east-1",
            },
        )
        self.assertNotIn("s3.access-key-id", out_role)
        self.assertNotIn("s3.secret-access-key", out_role)
        with patch("pyarrow.fs.S3FileSystem") as mock_s3fs:
            PyArrowFileIO(out_role)._initialize_s3_fs("bucket")
            self.assertEqual(mock_s3fs.call_args.kwargs.get("role_arn"), "arn:aws:iam::123456789012:role/MyRole")
            self.assertIsNone(mock_s3fs.call_args.kwargs.get("access_key"))
            self.assertIsNone(mock_s3fs.call_args.kwargs.get("secret_key"))

    def test_clearing_env_s3_signer_with_whitespace_or_empty_clears_signer_keys(self):
        env = {
            "type": "rest",
            "uri": "http://mock-rest:8181",
            "s3.signer": "S3V4RestSigner",
            "s3.signer.uri": "http://env-signer:8181",
            "s3.remote-signing-enabled": "true",
        }
        for clear_val in ("", "   "):
            with self.subTest(clear_val=clear_val):
                resolved = resolve_catalog_properties("c", env, {"s3.signer": clear_val})
                self.assertFalse(resolved.get("s3.signer"))
                self.assertNotIn("s3.signer.uri", resolved)
                self.assertNotIn("s3.remote-signing-enabled", resolved)
                FsspecFileIO(resolved).get_fs("s3")

    def test_overriding_env_hadoop_anon_provider_with_iam_provider_clears_s3_anonymous(self):
        env = {
            "type": "rest",
            "uri": "http://mock-rest:8181",
            "fs.s3a.aws.credentials.provider": "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider",
        }
        resolved = resolve_catalog_properties(
            "c", env, {"fs.s3a.aws.credentials.provider": "org.apache.hadoop.fs.s3a.IAMInstanceCredentialsProvider"}
        )
        self.assertNotEqual(resolved.get("s3.anonymous"), "true")

    def test_lowercase_delegation_header_cleared_when_s3_anonymous_true(self):
        env = {
            "type": "rest",
            "uri": "http://mock-rest:8181",
            "header.x-iceberg-access-delegation": "vended-credentials",
        }
        resolved = resolve_catalog_properties("anon_delegation", env, {"s3.anonymous": "true"})
        self.assertFalse(any(k.lower() == "header.x-iceberg-access-delegation" for k in resolved))

    def test_whitespace_bool_props_do_not_crash_pyarrow(self):
        anon_props = resolve_catalog_properties(
            "ws_bool_anon",
            {},
            {
                "type": "in-memory",
                "s3.anonymous": "   ",
                "s3.access-key-id": "ak",
                "s3.secret-access-key": "sk",
                "s3.region": "us-east-1",
            },
        )
        PyArrowFileIO(anon_props)._initialize_s3_fs("bucket")

        virt_props = resolve_catalog_properties(
            "ws_bool_virt",
            {},
            {
                "type": "in-memory",
                "s3.force-virtual-addressing": "   ",
                "s3.anonymous": "true",
                "s3.region": "us-east-1",
            },
        )
        PyArrowFileIO(virt_props)._initialize_s3_fs("bucket")

    def test_whitespace_s3_keys_do_not_shadow_client_keys_or_leak_session_token(self):
        translated = SparkPropertiesTranslator.translate_to_pyiceberg(
            "ws_role_fallback",
            {"s3.role-arn": "   ", "client.role-arn": "arn:aws:iam::123456789012:role/real"},
        )
        self.assertEqual(
            get_first_property_value(translated, "s3.role-arn", "client.role-arn"),
            "arn:aws:iam::123456789012:role/real",
        )

        env = {
            "type": "in-memory",
            "s3.access-key-id": "env_ak",
            "s3.secret-access-key": "env_sk",
            "s3.session-token": "env_tok",
            "s3.region": "us-east-1",
        }
        resolved = resolve_catalog_properties("ws_session_tok", env, {"s3.session-token": "   "})
        self.assertFalse(resolved.get("s3.session-token"))

    def test_s3_anonymous_false_clears_env_anon_provider_empty_creds(self):
        env = {
            "type": "in-memory",
            "fs.s3a.aws.credentials.provider": "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider",
            "s3.region": "us-east-1",
        }
        resolved = resolve_catalog_properties("anon_false", env, {"s3.anonymous": "false"})
        self.assertNotIn("s3.access-key-id", resolved)
        self.assertNotIn("s3.secret-access-key", resolved)

    def test_whitespace_profile_clears_env_profile(self):
        env = {"type": "rest", "uri": "http://mock:8181", "s3.profile-name": "env-prof"}
        resolved = resolve_catalog_properties("ws_profile", env, {"s3.profile-name": "   "})
        self.assertIsNone(resolved.get("s3.profile-name"))

    def test_whitespace_region_and_role_session_name_clear_env(self):
        env = {
            "type": "rest",
            "uri": "http://mock:8181",
            "s3.region": "us-east-1",
            "s3.role-arn": "arn:aws:iam::123:role/r",
            "s3.role-session-name": "env-sess",
        }
        resolved = resolve_catalog_properties(
            "ws_region_sess", env, {"s3.region": "   ", "s3.role-session-name": "   "}
        )
        self.assertIsNone(resolved.get("s3.region"))
        self.assertIsNone(resolved.get("s3.role-session-name"))

    def test_whitespace_s3_ak_with_new_sk_does_not_mix_env_ak(self):
        env = {
            "type": "rest",
            "uri": "http://mock:8181",
            "s3.access-key-id": "env_ak",
            "s3.secret-access-key": "env_sk",
        }
        resolved = resolve_catalog_properties(
            "ws_ak_new_sk", env, {"s3.access-key-id": "   ", "s3.secret-access-key": "new_sk"}
        )
        self.assertNotEqual(resolved.get("s3.access-key-id"), "env_ak")

    def test_whitespace_hadoop_access_key_clears_env_s3_creds(self):
        env = {
            "type": "rest",
            "uri": "http://mock:8181",
            "s3.access-key-id": "env_ak",
            "s3.secret-access-key": "env_sk",
        }
        resolved = resolve_catalog_properties("ws_hadoop_ak", env, {"fs.s3a.access.key": "   "})
        self.assertIsNone(resolved.get("s3.access-key-id"))
        self.assertIsNone(resolved.get("s3.secret-access-key"))

    def test_whitespace_s3_key_blocks_stale_client_key_fallback(self):
        out = SparkPropertiesTranslator.translate_to_pyiceberg(
            "ws_blocks_client",
            {"s3.access-key-id": "   ", "client.access-key-id": "stale_ak"},
            apply_anonymous_fallback=False,
        )
        self.assertNotEqual(out.get("s3.access-key-id"), "stale_ak")

    def test_whitespace_client_creds_not_copied_to_s3_creds(self):
        out = SparkPropertiesTranslator.translate_to_pyiceberg(
            "ws_client_creds",
            {"client.access-key-id": "   ", "client.secret-access-key": "   "},
            apply_anonymous_fallback=False,
        )
        self.assertIsNone(out.get("s3.access-key-id"))
        self.assertIsNone(out.get("s3.secret-access-key"))
        self.assertIsNone(out.get("client.access-key-id"))
        self.assertIsNone(out.get("client.secret-access-key"))

    def test_sigv4_caller_client_profile_and_s3_creds_clears_env_s3_profile(self):
        env = {
            "type": "rest",
            "uri": "http://mock:8181",
            "rest.sigv4-enabled": "true",
            "s3.profile-name": "stale-env-s3-profile",
            "client.region": "us-east-1",
        }
        caller = {
            "client.profile-name": "sigv4-profile",
            "s3.access-key-id": "caller_ak",
            "s3.secret-access-key": "caller_sk",
        }
        resolved = resolve_catalog_properties("sigv4_prof_s3_creds", env, caller)
        self.assertNotIn("s3.profile-name", resolved)

    def test_auth_impl_override_over_oauth2_does_not_inherit_oauth2_type(self):
        env = {
            "type": "rest",
            "uri": "http://mock:8181",
            "auth": {
                "type": "oauth2",
                "oauth2": {"client_id": "c", "client_secret": "s", "token_url": "http://t"},
            },
        }
        resolved = resolve_catalog_properties(
            "auth_impl_override", env, {"auth": {"impl": "pkg.NewAuth", "custom": {"k": "v"}}}
        )
        self.assertEqual(resolved.get("auth"), {"impl": "pkg.NewAuth", "custom": {"k": "v"}})

    def test_parse_bool_optional_handles_flexible_strings_and_none(self):
        self.assertIs(parse_bool_optional(True), True)
        self.assertIs(parse_bool_optional(False), False)
        self.assertIs(parse_bool_optional("yes"), True)
        self.assertIs(parse_bool_optional("0"), False)
        self.assertIsNone(parse_bool_optional(None))
        self.assertIsNone(parse_bool_optional("   "))
        self.assertIsNone(parse_bool_optional("maybe"))


if __name__ == "__main__":
    unittest.main()
