from __future__ import annotations

import atexit
import hashlib
import logging
import os
import re
import secrets
import shutil
import ssl
import struct
import tempfile
import threading
import time
import typing as t

logger = logging.getLogger(__name__)

_PEM_CERT_PATTERN = re.compile(
    r"^[ \t]*-----BEGIN CERTIFICATE-----[ \t]*\r?\n"
    r"(?:(?!^[ \t]*-----BEGIN CERTIFICATE-----)[\s\S])+?"
    r"^[ \t]*-----END CERTIFICATE-----[ \t]*$",
    re.MULTILINE,
)
_JKS_MAGIC = 0xFEEDFEED
_JKS_VERSION_2 = 2
_JKS_TRUSTED_CERT_TAG = 2
_JKS_WHITENER = b"Mighty Aphrodite"


def _write_utf(value: str) -> bytes:
    """Encodes a string in Java DataOutput.writeUTF format (2-byte big-endian length + UTF-8)."""
    encoded = value.encode("utf-8")
    if len(encoded) > 0xFFFF:
        raise ValueError(f"UTF string too long for JKS format: {len(encoded)} bytes.")
    return struct.pack(">H", len(encoded)) + encoded


def extract_pem_certificates(pem_path: str) -> t.List[str]:
    """Reads a PEM file and extracts all X.509 certificate blocks."""
    with open(pem_path, "r", encoding="utf-8-sig") as f:
        content = f.read()

    blocks = [m.group(0).strip() for m in _PEM_CERT_PATTERN.finditer(content)]
    if not blocks:
        raise ValueError(f"No valid PEM certificate blocks found in '{pem_path}'.")
    return blocks


def _get_default_ca_bundle_path() -> t.Optional[str]:
    """Returns certifi's CA bundle path if certifi is installed, otherwise None."""
    try:
        import certifi

        ca_path = certifi.where()
        if ca_path and os.path.isfile(ca_path):
            return ca_path
    except Exception:
        logger.debug("certifi not available; skipping default CA bundle.", exc_info=True)
    return None


def pem_to_der_list(
    pem_paths: t.Sequence[str],
    include_default_cas: bool = True,
) -> t.List[bytes]:
    """Loads PEM certificate files, converts each cert to DER, and deduplicates preserving order."""
    source_paths: t.List[str] = []
    if include_default_cas:
        default_bundle = _get_default_ca_bundle_path()
        if default_bundle:
            source_paths.append(default_bundle)
    source_paths.extend(pem_paths)

    seen_der: t.Set[bytes] = set()
    der_certs: t.List[bytes] = []
    for path in source_paths:
        for block in extract_pem_certificates(path):
            der = ssl.PEM_cert_to_DER_cert(block)
            if der not in seen_der:
                seen_der.add(der)
                der_certs.append(der)

    if not der_certs:
        raise ValueError("No certificates available to build truststore.")
    return der_certs


def build_jks_bytes(der_certs: t.Sequence[bytes], password: str) -> bytes:
    """Serializes X.509 DER certificates into a Java KeyStore v2 (JKS) truststore."""
    chunks: t.List[bytes] = [struct.pack(">III", _JKS_MAGIC, _JKS_VERSION_2, len(der_certs))]
    ts_ms = int(time.time() * 1000)

    for idx, der in enumerate(der_certs):
        chunks.append(struct.pack(">I", _JKS_TRUSTED_CERT_TAG))
        chunks.append(_write_utf(f"lumigen_ca_{idx}"))
        chunks.append(struct.pack(">q", ts_ms))
        chunks.append(_write_utf("X.509"))
        chunks.append(struct.pack(">I", len(der)))
        chunks.append(der)

    body = b"".join(chunks)

    md = hashlib.sha1()
    md.update(password.encode("utf-16-be"))
    md.update(_JKS_WHITENER)
    md.update(body)
    return body + md.digest()


def _normalize_cert_paths(ca_certs: t.Sequence[str]) -> t.List[str]:
    seen: t.Set[str] = set()
    normalized: t.List[str] = []
    for raw in ca_certs:
        if not raw or not raw.strip():
            continue
        expanded = os.path.abspath(os.path.expandvars(os.path.expanduser(raw.strip())))
        if not os.path.isfile(expanded):
            raise FileNotFoundError(f"CA certificate file not found: '{expanded}'")
        if expanded not in seen:
            seen.add(expanded)
            normalized.append(expanded)
    return normalized


class TrustStoreManager:
    """Thread-safe cache and lifecycle manager for generated JKS truststores and PEM CA bundles."""

    _lock = threading.Lock()
    _jks_cache: t.Dict[t.Tuple[t.Any, ...], t.Tuple[str, str, str]] = {}
    _pem_cache: t.Dict[t.Tuple[t.Any, ...], str] = {}
    _temp_dirs: t.List[str] = []

    @classmethod
    def _cache_key(
        cls, norm_paths: t.Sequence[str], include_default_cas: bool
    ) -> t.Tuple[t.Any, ...]:
        return tuple((p, os.path.getmtime(p)) for p in norm_paths) + (include_default_cas,)

    @classmethod
    def _make_temp_dir(cls) -> str:
        temp_dir = tempfile.mkdtemp(prefix="lumigen_truststore_")
        cls._temp_dirs.append(temp_dir)
        return temp_dir

    @classmethod
    def _write_secure_file(cls, path: str, data: bytes) -> None:
        with open(path, "wb") as f:
            f.write(data)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass

    @classmethod
    def get_or_create_jks(
        cls,
        ca_certs: t.Sequence[str],
        include_default_cas: bool = True,
    ) -> t.Tuple[str, str, str]:
        """Builds (or returns cached) pure-Python JKS truststore containing the given CA certs.

        Returns:
            Tuple of (jks_path, password, "JKS").
        """
        norm_paths = _normalize_cert_paths(ca_certs)
        if not norm_paths:
            raise ValueError("At least one CA certificate path is required.")

        key = cls._cache_key(norm_paths, include_default_cas)
        with cls._lock:
            cached = cls._jks_cache.get(key)
            if cached and os.path.isfile(cached[0]):
                return cached

            der_certs = pem_to_der_list(norm_paths, include_default_cas=include_default_cas)
            password = secrets.token_hex(16)
            jks_bytes = build_jks_bytes(der_certs, password)

            temp_dir = cls._make_temp_dir()
            jks_path = os.path.join(temp_dir, "truststore.jks")
            cls._write_secure_file(jks_path, jks_bytes)

            result = (jks_path, password, "JKS")
            cls._jks_cache[key] = result
            logger.debug(
                "Generated JKS truststore at '%s' with %d certificate(s).",
                jks_path,
                len(der_certs),
            )
            return result

    @classmethod
    def get_or_create_pem_bundle(
        cls,
        ca_certs: t.Sequence[str],
        include_default_cas: bool = True,
    ) -> str:
        """Builds (or returns cached) merged PEM CA bundle with deduplicated certificates."""
        norm_paths = _normalize_cert_paths(ca_certs)
        if not norm_paths:
            raise ValueError("At least one CA certificate path is required.")

        key = cls._cache_key(norm_paths, include_default_cas)
        with cls._lock:
            cached = cls._pem_cache.get(key)
            if cached and os.path.isfile(cached):
                return cached

            der_certs = pem_to_der_list(norm_paths, include_default_cas=include_default_cas)
            pem_blocks = [ssl.DER_cert_to_PEM_cert(der).strip() for der in der_certs]
            bundle_bytes = ("\n".join(pem_blocks) + "\n").encode("utf-8")

            temp_dir = cls._make_temp_dir()
            bundle_path = os.path.join(temp_dir, "ca-bundle.pem")
            cls._write_secure_file(bundle_path, bundle_bytes)

            cls._pem_cache[key] = bundle_path
            logger.debug(
                "Generated merged PEM CA bundle at '%s' with %d certificate(s).",
                bundle_path,
                len(der_certs),
            )
            return bundle_path

    @classmethod
    def cleanup(cls) -> None:
        """Removes all temporary truststore/bundle directories and clears caches."""
        with cls._lock:
            for temp_dir in cls._temp_dirs:
                shutil.rmtree(temp_dir, ignore_errors=True)
            cls._temp_dirs.clear()
            cls._jks_cache.clear()
            cls._pem_cache.clear()


atexit.register(TrustStoreManager.cleanup)
