"""HTTP transport client for Project Nessie REST API v2 and API v1.

Mirrors:
- ``org.projectnessie.client.rest.v2.HttpApiV2``
- ``org.projectnessie.client.rest.v1.RestV1Client``
- ``org.projectnessie.client.http.NessieApiCompatibilityFilter``
"""

from __future__ import annotations

import logging
import typing as t
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .errors import (
    NessieApiCompatibilityError,
    NessieReferenceNotFoundError,
    decode_nessie_error,
    translate_http_error,
)
from .models import (
    ReferenceInfo,
    is_valid_hash,
    resolve_reference_path_element,
    to_path_string,
    to_path_string_escaped,
    to_path_string_ref,
)

logger = logging.getLogger(__name__)

_RETRY_ALLOWED_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_RETRY_STATUS_FORCELIST = (429, 500, 502, 503, 504)
NO_ANCESTOR_HASH = "2e1cfa82b035c26cbbbdae632cea070514eb8b773f616aaeaf668e2f0be8f10d"


def _parse_spec_version(spec_version: str | None) -> tuple[int, int]:
    if not spec_version:
        return (2, 0)
    parts: list[int] = []
    for piece in str(spec_version).split("."):
        try:
            parts.append(int(piece))
        except ValueError:
            break
    major = parts[0] if len(parts) >= 1 else 2
    minor = parts[1] if len(parts) >= 2 else 0
    return (major, minor)


def _infer_op_content_type(operations: t.Sequence[dict[str, t.Any]]) -> str | None:
    if not operations:
        return None
    types: set[str] = set()
    for op in operations:
        content = op.get("content")
        if isinstance(content, dict) and content.get("type"):
            types.add(str(content["type"]).upper())
    if len(types) == 1:
        return next(iter(types))
    return None


class NessieHttpClient:
    """Unified Nessie REST client supporting API v2 (default) and API v1 fallback."""

    def __init__(
        self,
        uri: str,
        api_version: int = 2,
        session: requests.Session | None = None,
        *,
        connect_timeout: float = 5.0,
        read_timeout: float = 25.0,
        enable_api_compatibility_check: bool = True,
        disable_compression: bool = False,
        max_retries: int = 3,
    ):
        self.uri = uri.rstrip("/")
        self.api_version = int(api_version)
        self.session = session if session is not None else requests.Session()
        self.timeout: tuple[float, float] = (float(connect_timeout), float(read_timeout))
        self.enable_api_compatibility_check = enable_api_compatibility_check
        self.disable_compression = disable_compression

        self._compat_checked = False
        self.is_spec_2_2_plus: bool = self.api_version >= 2
        self.default_branch: str | None = None
        self.spec_version: str | None = None
        self.no_ancestor_hash: str | None = None

        if disable_compression:
            self.session.headers["Accept-Encoding"] = "identity"

        # Mount retry adapter strictly for idempotent read methods (never replay commit POSTs).
        retry = Retry(
            total=max_retries,
            connect=max_retries,
            read=max_retries,
            status=max_retries,
            backoff_factor=0.3,
            status_forcelist=list(_RETRY_STATUS_FORCELIST),
            allowed_methods=_RETRY_ALLOWED_METHODS,
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=20)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    def close(self) -> None:
        self.session.close()

    def encode_key(self, elements: t.Sequence[str]) -> str:
        """Encode a ContentKey for URI path/query placement per negotiated API/spec version."""
        if self.api_version >= 2 and self.is_spec_2_2_plus:
            return to_path_string_escaped(elements)
        return to_path_string(elements)

    def _quote_key(self, elements: t.Sequence[str]) -> str:
        return quote(self.encode_key(elements), safe=".")

    @staticmethod
    def _quote_ref(ref_path: str) -> str:
        return quote(ref_path, safe="")

    def ensure_compatible(self) -> None:
        """Lazy one-time port of ``NessieApiCompatibilityFilter`` against ``GET /config``."""
        if self._compat_checked or not self.enable_api_compatibility_check:
            return
        compat_timeout = (min(self.timeout[0], 1.5), min(self.timeout[1], 5.0))
        try:
            resp = self.session.get(f"{self.uri}/config", timeout=compat_timeout)
        except requests.RequestException as exc:
            logger.warning("Nessie API compatibility check skipped (connection failed): %s", exc)
            return
        if resp.status_code >= 500:
            logger.warning(
                "Nessie API compatibility check: /config returned HTTP %s, will retry later",
                resp.status_code,
            )
            return
        if resp.status_code != 200:
            logger.warning(
                "Nessie API compatibility check: /config returned HTTP %s, proceeding without check",
                resp.status_code,
            )
            self._compat_checked = True
            return
        try:
            config = resp.json()
        except Exception as exc:
            logger.warning("Nessie API compatibility check: invalid /config JSON (%s)", exc)
            self._compat_checked = True
            return
        if not isinstance(config, dict):
            self._compat_checked = True
            return

        if config.get("defaultBranch"):
            self.default_branch = str(config["defaultBranch"])
        if config.get("noAncestorHash"):
            self.no_ancestor_hash = str(config["noAncestorHash"])
        if config.get("specVersion"):
            self.spec_version = str(config["specVersion"])
            major, minor = _parse_spec_version(self.spec_version)
            self.is_spec_2_2_plus = major > 2 or (major == 2 and minor >= 2)
        else:
            self.is_spec_2_2_plus = False

        min_ver = int(config.get("minSupportedApiVersion") or 1)
        max_ver_raw = config.get("maxSupportedApiVersion")
        if max_ver_raw is None:
            self._compat_checked = True
            return
        max_ver = int(max_ver_raw)
        actual_ver = int(config.get("actualApiVersion") or 1)
        if self.api_version < min_ver or self.api_version > max_ver or self.api_version != actual_ver:
            raise NessieApiCompatibilityError(
                f"Nessie API version mismatch: client uses v{self.api_version}, "
                f"server endpoint reports actual=v{actual_ver} (supported v{min_ver}..v{max_ver})"
            )
        self._compat_checked = True

    def _get(
        self,
        url: str,
        *,
        params: dict[str, t.Any] | None = None,
        entity_kind: str = "TABLE",
        allow_404_content: bool = False,
    ) -> requests.Response:
        if params:
            resp = self.session.get(url, params=params, timeout=self.timeout)
        else:
            resp = self.session.get(url, timeout=self.timeout)
        if resp.status_code == 404 and allow_404_content:
            err = decode_nessie_error(resp)
            if err.error_code == "CONTENT_NOT_FOUND":
                return resp
            raise translate_http_error(resp, entity_kind=entity_kind)
        if resp.status_code >= 400:
            raise translate_http_error(resp, entity_kind=entity_kind)
        return resp

    def _post(
        self,
        url: str,
        *,
        params: dict[str, t.Any] | None = None,
        json: t.Any = None,
        is_commit: bool = False,
        op_content_type: str | None = None,
        entity_kind: str = "TABLE",
    ) -> requests.Response:
        kwargs: dict[str, t.Any] = {"timeout": self.timeout}
        if params:
            kwargs["params"] = params
        if json is not None:
            kwargs["json"] = json
        resp = self.session.post(url, **kwargs)
        if resp.status_code >= 400:
            raise translate_http_error(
                resp,
                is_commit=is_commit,
                op_content_type=op_content_type,
                entity_kind=entity_kind,
            )
        return resp

    def _put(
        self,
        url: str,
        *,
        params: dict[str, t.Any] | None = None,
        json: t.Any = None,
    ) -> requests.Response:
        kwargs: dict[str, t.Any] = {"timeout": self.timeout}
        if params:
            kwargs["params"] = params
        if json is not None:
            kwargs["json"] = json
        resp = self.session.put(url, **kwargs)
        if resp.status_code >= 400:
            raise translate_http_error(resp)
        return resp

    def _delete(
        self,
        url: str,
        *,
        params: dict[str, t.Any] | None = None,
    ) -> requests.Response:
        kwargs: dict[str, t.Any] = {"timeout": self.timeout}
        if params:
            kwargs["params"] = params
        resp = self.session.delete(url, **kwargs)
        if resp.status_code >= 400:
            raise translate_http_error(resp)
        return resp

    # ------------------------------------------------------------------
    # Config & Reference operations
    # ------------------------------------------------------------------

    def get_config(self) -> dict[str, t.Any]:
        resp = self._get(f"{self.uri}/config")
        data = resp.json()
        if isinstance(data, dict):
            if data.get("defaultBranch"):
                self.default_branch = str(data["defaultBranch"])
            if data.get("noAncestorHash"):
                self.no_ancestor_hash = str(data["noAncestorHash"])
            if data.get("specVersion"):
                self.spec_version = str(data["specVersion"])
                major, minor = _parse_spec_version(self.spec_version)
                self.is_spec_2_2_plus = major > 2 or (major == 2 and minor >= 2)
            else:
                self.is_spec_2_2_plus = False
        return data

    def get_default_branch(self) -> ReferenceInfo:
        self.ensure_compatible()
        if self.api_version >= 2:
            data = self._get(f"{self.uri}/trees/-").json()
            return ReferenceInfo.from_dict(data["reference"])
        data = self._get(f"{self.uri}/trees/tree").json()
        return ReferenceInfo.from_dict(data)

    def _resolve_default_branch_name(self, ref_name: str) -> str:
        """Resolve v2's ``'-'`` default-branch shorthand to an explicit branch name."""
        if ref_name == "-":
            self.ensure_compatible()
            if self.default_branch:
                return self.default_branch
            return self.get_default_branch().name
        return ref_name

    def _resolve_v1_ref_name(self, ref_name: str) -> str:
        """Resolve v2's ``'-'`` default-branch shorthand for API v1 endpoints."""
        if self.api_version < 2 and ref_name == "-":
            return self._resolve_default_branch_name(ref_name)
        return ref_name

    def _split_ref_and_hash(self, ref_name: str, hash_on_ref: str | None) -> tuple[str, str | None]:
        """Split combined ``name@hash`` / ``name~1`` / ``@hash`` strings cleanly."""
        if any(ch in ref_name for ch in ("@", "~", "^", "*")):
            parsed = resolve_reference_path_element(ref_name, default_branch="-")
            base_ref = (
                "DETACHED"
                if (parsed.name is None or parsed.name.upper() == "DETACHED")
                else parsed.name
            )
            parsed_spec = parsed.hash_with_relative_spec
            if hash_on_ref is None:
                combined_hash = parsed_spec
            elif parsed_spec is None:
                combined_hash = hash_on_ref
            elif hash_on_ref.startswith(("~", "^", "*")):
                combined_hash = f"{parsed_spec}{hash_on_ref}"
            else:
                combined_hash = hash_on_ref
            return base_ref, combined_hash
        return ref_name, hash_on_ref

    def get_reference(self, ref_name: str, *, fetch_all: bool = False) -> ReferenceInfo:
        if not ref_name or not ref_name.strip() or ref_name.strip().upper() == "DETACHED":
            raise ValueError("Cannot fetch reference 'DETACHED' without a commit hash")
        self.ensure_compatible()
        params = {"fetch": "ALL"} if fetch_all else None
        if self.api_version >= 2:
            enc = self._quote_ref(to_path_string_ref(ref_name))
            data = self._get(f"{self.uri}/trees/{enc}", params=params).json()
            return ReferenceInfo.from_dict(data["reference"])
        resolved_ref = self._resolve_v1_ref_name(ref_name)
        enc = self._quote_ref(resolved_ref)
        data = self._get(f"{self.uri}/trees/tree/{enc}", params=params).json()
        return ReferenceInfo.from_dict(data)

    def resolve_commit_hash(self, ref_name: str, hash_on_ref: str) -> str:
        """Resolve an absolute or relative commit spec (e.g. ``~1``) to an exact commit hash."""
        if is_valid_hash(hash_on_ref):
            return hash_on_ref
        self.ensure_compatible()
        if self.api_version >= 2:
            enc_ref = self._quote_ref(to_path_string_ref(ref_name, hash_on_ref))
            data = self._get(f"{self.uri}/trees/{enc_ref}/entries", params={"max-records": 1}).json()
            eff = data.get("effectiveReference")
            if isinstance(eff, dict) and eff.get("hash"):
                return str(eff["hash"])
            raise ValueError(f"Could not resolve commit hash for {ref_name!r} at {hash_on_ref!r}")
        resolved_ref = self._resolve_v1_ref_name(ref_name)
        enc_ref = self._quote_ref(resolved_ref)
        data = self._get(
            f"{self.uri}/trees/tree/{enc_ref}/log",
            params={"endHash": hash_on_ref, "maxRecords": 1},
        ).json()
        log_entries = data.get("logEntries") or []
        if log_entries and isinstance(log_entries[0], dict):
            cm = log_entries[0].get("commitMeta") or {}
            if cm.get("hash"):
                return str(cm["hash"])
        if not log_entries:
            return self.no_ancestor_hash or NO_ANCESTOR_HASH
        raise ValueError(f"Could not resolve commit hash for {ref_name!r} at {hash_on_ref!r}")

    def get_all_references(
        self,
        *,
        filter_expr: str | None = None,
        fetch_all: bool = False,
        max_records: int | None = None,
    ) -> list[ReferenceInfo]:
        self.ensure_compatible()
        refs: list[ReferenceInfo] = []
        page_token: str | None = None
        url = f"{self.uri}/trees"
        while True:
            params: dict[str, t.Any] = {}
            if fetch_all:
                params["fetch"] = "ALL"
            if filter_expr:
                params["filter"] = filter_expr
            if max_records is not None:
                params["max-records" if self.api_version >= 2 else "maxRecords"] = max_records
            if page_token:
                params["page-token" if self.api_version >= 2 else "pageToken"] = page_token
            data = self._get(url, params=params or None).json()
            for item in data.get("references", []):
                refs.append(ReferenceInfo.from_dict(item))
            if data.get("hasMore") and data.get("token"):
                page_token = data["token"]
            else:
                break
        return refs

    def create_reference(
        self,
        name: str,
        ref_type: str = "BRANCH",
        *,
        source_ref_name: str | None = None,
        source_hash: str | None = None,
    ) -> ReferenceInfo:
        self.ensure_compatible()
        if source_ref_name is not None:
            source_ref_name = self._resolve_default_branch_name(source_ref_name)
        if source_hash is not None and not is_valid_hash(source_hash):
            source_hash = self.resolve_commit_hash(source_ref_name or "DETACHED", source_hash)
        rtype = ref_type.upper()
        if self.api_version >= 2:
            body: dict[str, t.Any] | None
            if source_ref_name is not None:
                body = {"type": "BRANCH", "name": source_ref_name}
                if source_hash:
                    body["hash"] = source_hash
            elif source_hash is not None:
                body = {"type": "DETACHED", "hash": source_hash}
            else:
                body = None
            resp = self._post(
                f"{self.uri}/trees",
                params={"name": name, "type": rtype},
                json=body,
            )
            return ReferenceInfo.from_dict(resp.json()["reference"])

        payload: dict[str, t.Any] = {"type": rtype, "name": name}
        if source_hash:
            payload["hash"] = source_hash
        resolved_src = self._resolve_v1_ref_name(source_ref_name) if source_ref_name else None
        params = {"sourceRefName": resolved_src} if resolved_src else None
        resp = self._post(f"{self.uri}/trees/tree", params=params, json=payload)
        return ReferenceInfo.from_dict(resp.json())

    def delete_reference(
        self,
        name: str,
        expected_hash: str,
        ref_type: str = "BRANCH",
    ) -> None:
        self.ensure_compatible()
        rtype = ref_type.upper()
        if self.api_version >= 2:
            enc = self._quote_ref(to_path_string_ref(name, expected_hash))
            self._delete(f"{self.uri}/trees/{enc}", params={"type": rtype})
            return
        enc = self._quote_ref(self._resolve_v1_ref_name(name))
        self._delete(
            f"{self.uri}/trees/{rtype.lower()}/{enc}",
            params={"expectedHash": expected_hash},
        )

    def assign_reference(
        self,
        name: str,
        expected_hash: str,
        target_ref: ReferenceInfo,
        ref_type: str = "BRANCH",
    ) -> ReferenceInfo:
        self.ensure_compatible()
        rtype = ref_type.upper()
        if self.api_version >= 2:
            enc = self._quote_ref(to_path_string_ref(name, expected_hash))
            resp = self._put(
                f"{self.uri}/trees/{enc}",
                params={"type": rtype},
                json=target_ref.to_dict(),
            )
            return ReferenceInfo.from_dict(resp.json()["reference"])
        resolved_name = self._resolve_v1_ref_name(name)
        enc = self._quote_ref(resolved_name)
        self._put(
            f"{self.uri}/trees/{rtype.lower()}/{enc}",
            params={"expectedHash": expected_hash},
            json=target_ref.to_dict(),
        )
        return self.get_reference(resolved_name)

    def merge_reference(
        self,
        target_branch: str,
        expected_hash: str,
        from_ref_name: str,
        from_hash: str,
        *,
        message: str | None = None,
        default_merge_mode: str | None = None,
        dry_run: bool = False,
        fetch_additional_info: bool = False,
        return_conflict_as_result: bool = False,
    ) -> dict[str, t.Any]:
        self.ensure_compatible()
        resolved_from_ref = self._resolve_default_branch_name(from_ref_name)
        resolved_from_hash = (
            self.resolve_commit_hash(resolved_from_ref, from_hash)
            if from_hash and not is_valid_hash(from_hash)
            else from_hash
        )
        payload: dict[str, t.Any] = {
            "fromRefName": resolved_from_ref,
            "fromHash": resolved_from_hash,
            "isDryRun": dry_run,
            "isFetchAdditionalInfo": fetch_additional_info,
            "isReturnConflictAsResult": return_conflict_as_result,
        }
        if message:
            if self.api_version >= 2:
                payload["commitMeta"] = {"message": message}
            else:
                payload["message"] = message
        if default_merge_mode:
            payload["defaultKeyMergeMode"] = default_merge_mode

        if self.api_version >= 2:
            enc = self._quote_ref(to_path_string_ref(target_branch, expected_hash))
            return self._post(
                f"{self.uri}/trees/{enc}/history/merge",
                json=payload,
                is_commit=not dry_run,
            ).json()

        enc = self._quote_ref(self._resolve_v1_ref_name(target_branch))
        return self._post(
            f"{self.uri}/trees/branch/{enc}/merge",
            params={"expectedHash": expected_hash},
            json=payload,
            is_commit=not dry_run,
        ).json()

    def get_commit_log(
        self,
        ref_name: str,
        *,
        hash_on_ref: str | None = None,
        filter_expr: str | None = None,
        limit_hash: str | None = None,
        max_records: int | None = None,
        fetch_all: bool = False,
    ) -> list[dict[str, t.Any]]:
        self.ensure_compatible()
        ref_name, hash_on_ref = self._split_ref_and_hash(ref_name, hash_on_ref)
        entries: list[dict[str, t.Any]] = []
        page_token: str | None = None
        if self.api_version >= 2:
            enc = self._quote_ref(to_path_string_ref(ref_name, hash_on_ref))
            url = f"{self.uri}/trees/{enc}/history"
        else:
            enc = self._quote_ref(self._resolve_v1_ref_name(ref_name))
            url = f"{self.uri}/trees/tree/{enc}/log"
        while True:
            params: dict[str, t.Any] = {}
            if fetch_all:
                params["fetch"] = "ALL"
            if filter_expr:
                params["filter"] = filter_expr
            if limit_hash:
                params["limit-hash" if self.api_version >= 2 else "startHash"] = limit_hash
            if hash_on_ref and self.api_version < 2:
                params["endHash"] = hash_on_ref
            if max_records is not None:
                params["max-records" if self.api_version >= 2 else "maxRecords"] = max_records
            if page_token:
                params["page-token" if self.api_version >= 2 else "pageToken"] = page_token
            data = self._get(url, params=params or None).json()
            entries.extend(data.get("logEntries", []))
            if data.get("hasMore") and data.get("token"):
                page_token = data["token"]
            else:
                break
        return entries

    def get_diff(
        self,
        from_ref: str,
        to_ref: str,
        *,
        from_hash: str | None = None,
        to_hash: str | None = None,
        prefix_key: t.Sequence[str] | None = None,
        filter_expr: str | None = None,
        max_records: int | None = None,
    ) -> list[dict[str, t.Any]]:
        self.ensure_compatible()
        from_ref, from_hash = self._split_ref_and_hash(from_ref, from_hash)
        to_ref, to_hash = self._split_ref_and_hash(to_ref, to_hash)
        diffs: list[dict[str, t.Any]] = []
        page_token: str | None = None
        pfx = tuple(prefix_key) if prefix_key else None
        if self.api_version >= 2:
            enc_from = self._quote_ref(to_path_string_ref(from_ref, from_hash))
            enc_to = self._quote_ref(to_path_string_ref(to_ref, to_hash))
            url = f"{self.uri}/trees/{enc_from}/diff/{enc_to}"
        else:
            resolved_from = self._resolve_v1_ref_name(from_ref)
            resolved_to = self._resolve_v1_ref_name(to_ref)
            enc_from = self._quote_ref(resolved_from) + (
                f"*{self._quote_ref(from_hash)}" if from_hash else ""
            )
            enc_to = self._quote_ref(resolved_to) + (
                f"*{self._quote_ref(to_hash)}" if to_hash else ""
            )
            url = f"{self.uri}/diffs/{enc_from}...{enc_to}"
        while True:
            params: dict[str, t.Any] = {}
            if self.api_version >= 2:
                if prefix_key:
                    params["prefix-key"] = self.encode_key(prefix_key)
                if filter_expr:
                    params["filter"] = filter_expr
                if max_records is not None:
                    params["max-records"] = max_records
                if page_token:
                    params["page-token"] = page_token
            data = self._get(url, params=params or None).json()
            page_diffs = data.get("diffs", [])
            if self.api_version < 2 and pfx:
                page_diffs = [
                    d
                    for d in page_diffs
                    if tuple((d.get("key") or {}).get("elements") or ())[: len(pfx)] == pfx
                ]
            diffs.extend(page_diffs)
            if self.api_version >= 2 and data.get("hasMore") and data.get("token"):
                page_token = data["token"]
            else:
                break
        return diffs

    # ------------------------------------------------------------------
    # Content, Entries & Commit operations
    # ------------------------------------------------------------------

    def get_content(
        self,
        elements: t.Sequence[str],
        ref_name: str,
        *,
        hash_on_ref: str | None = None,
        for_write: bool = False,
    ) -> tuple[dict[str, t.Any] | None, ReferenceInfo | None]:
        self.ensure_compatible()
        key_str = self._quote_key(elements)
        if self.api_version >= 2:
            enc_ref = self._quote_ref(to_path_string_ref(ref_name, hash_on_ref))
            params = {"for-write": "true"} if for_write else None
            resp = self._get(
                f"{self.uri}/trees/{enc_ref}/contents/{key_str}",
                params=params,
                allow_404_content=True,
            )
            if resp.status_code == 404:
                return None, None
            data = resp.json()
            eff = (
                ReferenceInfo.from_dict(data["effectiveReference"])
                if isinstance(data.get("effectiveReference"), dict)
                else None
            )
            return data.get("content"), eff

        params_v1: dict[str, str] = {"ref": self._resolve_v1_ref_name(ref_name)}
        if hash_on_ref:
            params_v1["hashOnRef"] = hash_on_ref
        resp = self._get(
            f"{self.uri}/contents/{key_str}",
            params=params_v1,
            allow_404_content=True,
        )
        if resp.status_code == 404:
            return None, None
        return resp.json(), None

    def get_multiple_contents(
        self,
        keys: t.Sequence[t.Sequence[str]],
        ref_name: str,
        *,
        hash_on_ref: str | None = None,
        for_write: bool = False,
    ) -> tuple[dict[tuple[str, ...], dict[str, t.Any]], ReferenceInfo | None]:
        self.ensure_compatible()
        if not keys:
            return {}, None
        if self.api_version >= 2:
            enc_ref = self._quote_ref(to_path_string_ref(ref_name, hash_on_ref))
            params = {"for-write": "true"} if for_write else None
            body = {"requestedKeys": [{"elements": list(k)} for k in keys]}
            data = self._post(
                f"{self.uri}/trees/{enc_ref}/contents",
                params=params,
                json=body,
            ).json()
            eff = (
                ReferenceInfo.from_dict(data["effectiveReference"])
                if isinstance(data.get("effectiveReference"), dict)
                else None
            )
            contents: dict[tuple[str, ...], dict[str, t.Any]] = {}
            for item in data.get("contents", []):
                elems = tuple(item["key"]["elements"])
                contents[elems] = item["content"]
            return contents, eff

        # API v1 fallback: per-key GET preserves compatibility with minimal v1 fakes/servers.
        resolved_ref = self._resolve_v1_ref_name(ref_name)
        contents_v1: dict[tuple[str, ...], dict[str, t.Any]] = {}
        for k in keys:
            content, _ = self.get_content(k, resolved_ref, hash_on_ref=hash_on_ref, for_write=for_write)
            if content is not None:
                contents_v1[tuple(k)] = content
        return contents_v1, None

    def list_entries(
        self,
        ref_name: str,
        *,
        hash_on_ref: str | None = None,
        prefix_key: t.Sequence[str] | None = None,
        filter_expr: str | None = None,
        with_content: bool = False,
        max_records: int | None = None,
        limit: int | None = None,
    ) -> tuple[list[dict[str, t.Any]], ReferenceInfo | None]:
        self.ensure_compatible()
        ref_name, hash_on_ref = self._split_ref_and_hash(ref_name, hash_on_ref)
        entries: list[dict[str, t.Any]] = []
        eff_ref: ReferenceInfo | None = None
        page_token: str | None = None
        pfx = tuple(prefix_key) if prefix_key else None
        if self.api_version >= 2:
            enc_ref = self._quote_ref(to_path_string_ref(ref_name, hash_on_ref))
            entries_url = f"{self.uri}/trees/{enc_ref}/entries"
        else:
            enc_ref = self._quote_ref(self._resolve_v1_ref_name(ref_name))
            entries_url = f"{self.uri}/trees/tree/{enc_ref}/entries"

        while True:
            params: dict[str, t.Any] = {}
            if self.api_version >= 2:
                if prefix_key:
                    params["prefix-key"] = self.encode_key(prefix_key)
                if filter_expr:
                    params["filter"] = filter_expr
                if with_content:
                    params["content"] = "true"
                if max_records is not None:
                    params["max-records"] = max_records
                if page_token:
                    params["page-token"] = page_token
            else:
                if hash_on_ref:
                    params["hashOnRef"] = hash_on_ref
                if filter_expr:
                    params["filter"] = filter_expr
                if max_records is not None:
                    params["maxRecords"] = max_records
                if page_token:
                    params["pageToken"] = page_token

            data = self._get(entries_url, params=params or None).json()
            if isinstance(data.get("effectiveReference"), dict):
                eff_ref = ReferenceInfo.from_dict(data["effectiveReference"])
            page_entries = data.get("entries", [])
            if self.api_version < 2 and pfx:
                page_entries = [
                    e
                    for e in page_entries
                    if tuple((e.get("name") or {}).get("elements") or ())[: len(pfx)] == pfx
                ]
            entries.extend(page_entries)
            if limit is not None and len(entries) >= limit:
                entries = entries[:limit]
                break
            if data.get("hasMore") and data.get("token"):
                page_token = data["token"]
            else:
                break
        return entries, eff_ref

    def commit_operations(
        self,
        branch_name: str,
        expected_hash: str,
        message: str,
        operations: list[dict[str, t.Any]],
        *,
        authors: list[str] | None = None,
        properties: dict[str, list[str]] | None = None,
        signed_off_by: list[str] | None = None,
    ) -> tuple[ReferenceInfo, dict[tuple[str, ...], str]]:
        """Commit one or more operations atomically onto ``branch_name``."""
        self.ensure_compatible()
        op_content_type = _infer_op_content_type(operations)

        if self.api_version >= 2:
            commit_meta: dict[str, t.Any] = {
                "message": message,
                "authors": authors if authors is not None else ["PyIceberg Native Client"],
            }
            if properties:
                commit_meta["allProperties"] = properties
            if signed_off_by:
                commit_meta["allSignedOffBy"] = signed_off_by
            payload = {"commitMeta": commit_meta, "operations": operations}
            enc_ref = self._quote_ref(to_path_string_ref(branch_name, expected_hash))
            resp = self._post(
                f"{self.uri}/trees/{enc_ref}/history/commit",
                json=payload,
                is_commit=True,
                op_content_type=op_content_type,
            )
            data = resp.json()
            target_branch = ReferenceInfo.from_dict(data["targetBranch"])
            added_map: dict[tuple[str, ...], str] = {}
            for added in data.get("addedContents") or []:
                key_elems = tuple(added["key"]["elements"])
                added_map[key_elems] = str(added["contentId"])
            return target_branch, added_map

        commit_meta_v1: dict[str, t.Any] = {
            "message": message,
            "author": authors[0] if authors else "PyIceberg Native Client",
        }
        if properties:
            commit_meta_v1["properties"] = {k: v[0] for k, v in properties.items() if v}
        if signed_off_by:
            commit_meta_v1["signedOffBy"] = signed_off_by[0]
        payload_v1 = {"commitMeta": commit_meta_v1, "operations": operations}
        enc_branch = self._quote_ref(self._resolve_v1_ref_name(branch_name))
        resp = self._post(
            f"{self.uri}/trees/branch/{enc_branch}/commit",
            params={"expectedHash": expected_hash},
            json=payload_v1,
            is_commit=True,
            op_content_type=op_content_type,
        )
        data = resp.json()
        return ReferenceInfo.from_dict(data), {}
