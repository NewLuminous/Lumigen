import hashlib
import importlib.util
import os
import shutil
import ssl
import struct
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from utils.ssl import (
    TrustStoreManager,
    build_jks_bytes,
    extract_pem_certificates,
    pem_to_der_list,
)


def _load_sql_context_manager():
    module_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "lumigen", "core", "engine_context.py")
    )
    spec = importlib.util.spec_from_file_location("lumigen_engine_context_isolated", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.SQLContextManager


def _make_pem(payload: bytes) -> str:
    return ssl.DER_cert_to_PEM_cert(payload)


def _parse_jks(data: bytes, password: str):
    assert len(data) >= 32
    body, digest = data[:-20], data[-20:]

    md = hashlib.sha1()
    md.update(password.encode("utf-16-be"))
    md.update(b"Mighty Aphrodite")
    md.update(body)
    expected_digest = md.digest()

    magic, version, count = struct.unpack_from(">III", body, 0)
    offset = 12
    entries = []
    for _ in range(count):
        (tag,) = struct.unpack_from(">I", body, offset)
        offset += 4

        (alias_len,) = struct.unpack_from(">H", body, offset)
        offset += 2
        alias = body[offset : offset + alias_len].decode("utf-8")
        offset += alias_len

        (ts_ms,) = struct.unpack_from(">q", body, offset)
        offset += 8

        (ctype_len,) = struct.unpack_from(">H", body, offset)
        offset += 2
        ctype = body[offset : offset + ctype_len].decode("utf-8")
        offset += ctype_len

        (der_len,) = struct.unpack_from(">I", body, offset)
        offset += 4
        der = body[offset : offset + der_len]
        offset += der_len

        entries.append((tag, alias, ts_ms, ctype, der))

    assert offset == len(body)
    return magic, version, count, entries, digest, expected_digest


class TestSSLUtils(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="lumigen_test_ssl_")
        TrustStoreManager.cleanup()

    def tearDown(self):
        TrustStoreManager.cleanup()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _write_pem(self, name: str, contents: str) -> str:
        path = os.path.join(self.temp_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(contents)
        return path

    def test_extract_pem_certificates_single_and_bundle(self):
        cert_a = _make_pem(b"\x30\x05certA")
        cert_b = _make_pem(b"\x30\x05certB")
        p_single = self._write_pem("single.pem", cert_a)
        p_bundle = self._write_pem("bundle.pem", f"# comment\n{cert_a}\nmiddle\n{cert_b}\n")

        self.assertEqual(len(extract_pem_certificates(p_single)), 1)
        self.assertEqual(len(extract_pem_certificates(p_bundle)), 2)

    def test_extract_pem_certificates_invalid_raises(self):
        p_empty = self._write_pem("empty.pem", "not a cert")
        with self.assertRaises(ValueError):
            extract_pem_certificates(p_empty)

    def test_extract_pem_certificates_ignores_begin_marker_inside_comment(self):
        der_a = b"\x30\x05certA"
        path = self._write_pem(
            "commented.pem",
            "# Example marker: -----BEGIN CERTIFICATE-----\n" + _make_pem(der_a),
        )
        self.assertEqual(pem_to_der_list([path], include_default_cas=False), [der_a])

    def test_extract_pem_certificates_handles_utf8_bom(self):
        der_a = b"\x30\x05certA"
        path = os.path.join(self.temp_dir, "bom.pem")
        with open(path, "wb") as f:
            f.write(b"\xef\xbb\xbf" + _make_pem(der_a).encode("utf-8"))
        self.assertEqual(pem_to_der_list([path], include_default_cas=False), [der_a])

    def test_build_jks_bytes_format_and_integrity(self):
        der_list = [b"\x30\x04one!", b"\x30\x04two!"]
        password = "test-jks-password"
        jks = build_jks_bytes(der_list, password)

        magic, version, count, entries, digest, expected_digest = _parse_jks(jks, password)
        self.assertEqual(magic, 0xFEEDFEED)
        self.assertEqual(version, 2)
        self.assertEqual(count, 2)
        self.assertEqual(digest, expected_digest)

        for idx, (tag, alias, ts_ms, ctype, der) in enumerate(entries):
            self.assertEqual(tag, 2)
            self.assertEqual(alias, f"lumigen_ca_{idx}")
            self.assertGreater(ts_ms, 0)
            self.assertEqual(ctype, "X.509")
            self.assertEqual(der, der_list[idx])

    def test_pem_to_der_list_deduplicates(self):
        der_a = b"\x30\x05certA"
        der_b = b"\x30\x05certB"
        p1 = self._write_pem("c1.pem", _make_pem(der_a) + _make_pem(der_b))
        p2 = self._write_pem("c2.pem", _make_pem(der_a))

        result = pem_to_der_list([p1, p2], include_default_cas=False)
        self.assertEqual(result, [der_a, der_b])

    def test_truststore_manager_jks_cache_invalidation_and_cleanup(self):
        p1 = self._write_pem("a.pem", _make_pem(b"\x30\x05certA"))
        p2 = self._write_pem("b.pem", _make_pem(b"\x30\x05certA") + _make_pem(b"\x30\x05certB"))

        path1, pwd1, stype1 = TrustStoreManager.get_or_create_jks(
            [p1, p2], include_default_cas=False
        )
        self.assertEqual(stype1, "JKS")
        self.assertTrue(os.path.isfile(path1))
        with open(path1, "rb") as f:
            raw = f.read()
        _, _, count, entries, digest, expected_digest = _parse_jks(raw, pwd1)
        self.assertEqual(count, 2)
        self.assertEqual(digest, expected_digest)
        self.assertEqual([e[4] for e in entries], [b"\x30\x05certA", b"\x30\x05certB"])

        # Same paths & mtime hit cache
        path1_cached, pwd1_cached, _ = TrustStoreManager.get_or_create_jks(
            [p1, p2], include_default_cas=False
        )
        self.assertEqual(path1_cached, path1)
        self.assertEqual(pwd1_cached, pwd1)

        # Updating mtime invalidates cache
        future = time.time() + 10
        os.utime(p1, (future, future))
        path2, pwd2, _ = TrustStoreManager.get_or_create_jks(
            [p1, p2], include_default_cas=False
        )
        self.assertNotEqual(path2, path1)
        self.assertNotEqual(pwd2, pwd1)

        # Cleanup removes all generated temp files
        TrustStoreManager.cleanup()
        self.assertFalse(os.path.exists(path1))
        self.assertFalse(os.path.exists(path2))

    def test_truststore_manager_pem_bundle_deduplicates_and_cleans_up(self):
        p1 = self._write_pem("a.pem", _make_pem(b"\x30\x05certA"))
        p2 = self._write_pem("b.pem", _make_pem(b"\x30\x05certA") + _make_pem(b"\x30\x05certB"))

        bundle = TrustStoreManager.get_or_create_pem_bundle([p1, p2], include_default_cas=False)
        self.assertTrue(os.path.isfile(bundle))
        self.assertEqual(len(extract_pem_certificates(bundle)), 2)

        TrustStoreManager.cleanup()
        self.assertFalse(os.path.exists(bundle))

    def test_truststore_manager_ignores_whitespace_only_ca_cert_entry(self):
        p1 = self._write_pem("a.pem", _make_pem(b"\x30\x05certA"))
        bundle = TrustStoreManager.get_or_create_pem_bundle(
            ["   ", p1], include_default_cas=False
        )
        self.assertTrue(os.path.isfile(bundle))
        self.assertEqual(len(extract_pem_certificates(bundle)), 1)

    def test_spark_apply_truststore_conf_and_redaction(self):
        store = {}
        spark_conf = MagicMock()
        spark_conf.get.side_effect = lambda k, default="": store.get(k, default)
        spark_conf.set.side_effect = lambda k, v: store.__setitem__(k, v)

        SQLContextManager = _load_sql_context_manager()
        ts_path = os.path.join(self.temp_dir, "truststore.jks")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PYSPARK_SUBMIT_ARGS", None)
            SQLContextManager._apply_truststore_conf(
                spark_conf,
                truststore_path=ts_path,
                truststore_password="secret-password",
                truststore_type="JKS",
            )
            submit_args = os.environ["PYSPARK_SUBMIT_ARGS"]

        self.assertIn(f"-Djavax.net.ssl.trustStore={ts_path}", store["spark.driver.extraJavaOptions"])
        self.assertIn("-Djavax.net.ssl.trustStore=./truststore.jks", store["spark.executor.extraJavaOptions"])
        self.assertIn("-Djavax.net.ssl.trustStorePassword=secret-password", store["spark.driver.extraJavaOptions"])
        self.assertIn("-Djavax.net.ssl.trustStoreType=JKS", store["spark.driver.extraJavaOptions"])
        self.assertEqual(store["spark.files"], ts_path)
        self.assertIn("--driver-java-options", submit_args)
        self.assertTrue(submit_args.endswith("pyspark-shell"))
        self.assertIn("credential", store["spark.redaction.regex"])
        self.assertIn("extraJavaOptions", store["spark.redaction.regex"])

    def test_build_spark_submit_args_injects_truststore(self):
        from types import SimpleNamespace
        from runners import spark_runner

        ts_path = os.path.join(self.temp_dir, "truststore.jks")

        def _make_runner(submit_opts, exec_cfg=None, sink_ca=None, truststore=None):
            exec_obj = SimpleNamespace(
                truststore_path=truststore[0] if truststore else None,
                truststore_password=truststore[1] if truststore else None,
                truststore_type=truststore[2] if truststore else None,
                config=exec_cfg or {},
            )
            cfg = SimpleNamespace(
                source=None,
                sink=SimpleNamespace(ca_cert=sink_ca) if sink_ca else None,
                executor=exec_obj,
                job_properties={"spark_submit_options": submit_opts},
            )
            return SimpleNamespace(config=cfg)

        with self.subTest("local_mode_generates_jks_from_sink_ca"):
            pem_path = self._write_pem("ca.pem", _make_pem(b"\x30\x05certA"))
            runner = _make_runner({"master": "local[*]"}, sink_ca=pem_path)
            with patch.object(
                spark_runner.TrustStoreManager,
                "get_or_create_jks",
                return_value=(ts_path, "pw123", "JKS"),
            ) as mock_jks:
                args = spark_runner._build_spark_submit_args(runner)
            mock_jks.assert_called_once_with([pem_path])
            self.assertIn("--driver-java-options", args)
            d_idx = args.index("--driver-java-options")
            self.assertEqual(
                args[d_idx + 1],
                f"-Djavax.net.ssl.trustStore={ts_path} -Djavax.net.ssl.trustStorePassword=pw123 -Djavax.net.ssl.trustStoreType=JKS",
            )
            f_idx = args.index("--files")
            self.assertEqual(args[f_idx + 1], ts_path)
            c_idx = args.index("--conf")
            self.assertEqual(
                args[c_idx + 1],
                "spark.executor.extraJavaOptions=-Djavax.net.ssl.trustStore=./truststore.jks -Djavax.net.ssl.trustStorePassword=pw123 -Djavax.net.ssl.trustStoreType=JKS",
            )

        with self.subTest("cluster_mode_uses_relative_driver_path"):
            runner = _make_runner(
                {"master": "yarn", "deploy-mode": "cluster"},
                truststore=(ts_path, "pw456", "JKS"),
            )
            args = spark_runner._build_spark_submit_args(runner)
            d_idx = args.index("--driver-java-options")
            self.assertIn("-Djavax.net.ssl.trustStore=./truststore.jks", args[d_idx + 1])

        with self.subTest("merges_existing_opts_and_files_without_duplicating"):
            runner = _make_runner(
                {
                    "driver-java-options": "-Xmx2g",
                    "files": "a.txt,b.txt",
                    "conf": ["spark.executor.extraJavaOptions=-XX:+UseG1GC"],
                },
                truststore=(ts_path, "pw789", "JKS"),
            )
            args = spark_runner._build_spark_submit_args(runner)
            d_idx = args.index("--driver-java-options")
            self.assertTrue(args[d_idx + 1].startswith("-Xmx2g -Djavax.net.ssl.trustStore="))
            f_idx = args.index("--files")
            self.assertEqual(args[f_idx + 1], f"a.txt,b.txt,{ts_path}")
            c_idx = args.index("--conf")
            self.assertTrue(
                args[c_idx + 1].startswith(
                    "spark.executor.extraJavaOptions=-XX:+UseG1GC -Djavax.net.ssl.trustStore=./truststore.jks"
                )
            )

        with self.subTest("no_ca_cert_leaves_args_unchanged"):
            runner = _make_runner({"master": "local[*]"})
            args = spark_runner._build_spark_submit_args(runner)
            self.assertEqual(args, ["--master", "local[*]"])


if __name__ == "__main__":
    unittest.main()
