"""PyIceberg Catalog backed directly by Project Nessie's REST API (v2 default, v1 fallback).

Mirrors Project Nessie's Java client and Iceberg catalog implementation from ``var/nessie-main``:
- Native API v2 with ``/config`` compatibility check & spec 2.2.0 key escaping
- Full API v1 fallback when configured with a ``/v1`` URI or ``client-api-version=1``
- Structured ``ErrorCode`` and ``ReferenceConflicts`` exception translation
- Tables, Namespaces (with ``update_namespace_properties`` and ancestor ``location`` inheritance),
  and Iceberg Views (``ICEBERG_VIEW``)
- Nessie Git-like helper methods (branches, tags, commit log, diff, merge, ``with_ref``)
"""

from __future__ import annotations

import copy
import logging
import math
import time
import typing as t
from typing_extensions import override
from urllib.parse import quote, urlparse, urlunparse
import uuid

import pyarrow as pa
import requests

from pyiceberg.catalog import (
    Catalog,
    LOCATION,
    MANIFEST,
    MANIFEST_LIST,
    METADATA,
    MetastoreCatalog,
    PREVIOUS_METADATA,
    PropertiesUpdateSummary,
    WAREHOUSE_LOCATION,
    delete_data_files,
    delete_files,
)
from pyiceberg.exceptions import (
    CommitFailedException,
    NamespaceAlreadyExistsError,
    NamespaceNotEmptyError,
    NoSuchNamespaceError,
    NoSuchTableError,
    NoSuchViewError,
    TableAlreadyExistsError,
    ViewAlreadyExistsError,
)
from pyiceberg.io import (
    S3_ANONYMOUS,
    S3_FORCE_VIRTUAL_ADDRESSING,
    load_file_io,
)
from pyiceberg.partitioning import UNPARTITIONED_PARTITION_SPEC, PartitionSpec
from pyiceberg.schema import Schema, assign_fresh_schema_ids
from pyiceberg.serializers import Compressor, FromInputFile, ToOutputFile
from pyiceberg.table import (
    CommitTableResponse,
    CreateTableTransaction,
    StagedTable,
    Table,
    TableProperties,
)
from pyiceberg.table.locations import load_location_provider
from pyiceberg.table.metadata import TableMetadata, TableMetadataV1, new_table_metadata
from pyiceberg.table.sorting import UNSORTED_SORT_ORDER, SortOrder
from pyiceberg.table.update import (
    AssertCreate,
    TableRequirement,
    TableUpdate,
    update_table_metadata,
)
from pyiceberg.typedef import EMPTY_DICT, Identifier, Properties, UTF8
from pyiceberg.types import ListType, MapType, StructType
from pyiceberg.view import View
from pyiceberg.view.metadata import ViewHistoryEntry, ViewMetadata, ViewVersion

from .auth import build_auth_from_properties
from .client import NessieHttpClient
from .errors import DEFINITE_COMMIT_REJECTION_ERRORS, NessieReferenceNotFoundError
from .models import (
    ParsedReference,
    ReferenceInfo,
    TableReference,
    escape_cel_string,
    is_valid_detached_hash,
    is_valid_hash,
    is_valid_hash_or_relative_spec,
    is_valid_identifier,
    parse_bool,
    resolve_reference_path_element,
    to_path_string,
    validate_key_elements,
)

logger = logging.getLogger(__name__)

_GC_ENABLED = "gc.enabled"
_DEFAULT_CONNECT_TIMEOUT_MS = 5000
_DEFAULT_READ_TIMEOUT_MS = 25000
_S3_BOOL_KEYS = ("s3.path-style-access", S3_ANONYMOUS, S3_FORCE_VIRTUAL_ADDRESSING)

_NESSIE_CONFIG_KEYS = (
    "uri",
    "ref",
    "ref.hash",
    "client-api-version",
    "enable-api-compatibility-check",
    "transport.connect-timeout",
    "transport.read-timeout",
    "transport.disable-compression",
    "ssl.no-certificate-verification",
    "commit-meta.message",
    "commit-meta.authors",
    "commit-meta.signed-off-by",
    "authentication.type",
    "auth-type",
    "authentication.username",
    "authentication.password",
    "authentication.token",
    "authentication.aws.region",
    "authentication.aws.profile",
    "authentication.oauth2.token-endpoint",
    "authentication.oauth2.issuer-url",
    "authentication.oauth2.client-id",
    "authentication.oauth2.client-secret",
    "authentication.oauth2.username",
    "authentication.oauth2.password",
    "authentication.oauth2.scope",
    "authentication.oauth2.client-scopes",
    "authentication.oauth2.grant-type",
    "authentication.oauth2.extra-params",
    "authentication.oauth2.default-access-token-lifespan",
    "authentication.oauth2.default-refresh-token-lifespan",
    "authentication.oauth2.refresh-safety-window",
    "authentication.oauth2.token-exchange.resource",
    "authentication.oauth2.token-exchange.audience",
    "authentication.oauth2.token-exchange.subject-token",
    "authentication.oauth2.token-exchange.subject-token-type",
    "authentication.oauth2.token-exchange.actor-token",
    "authentication.oauth2.token-exchange.actor-token-type",
    "authentication.oauth2.impersonation.enabled",
    "authentication.oauth2.impersonation.issuer-url",
    "authentication.oauth2.impersonation.token-endpoint",
    "authentication.oauth2.impersonation.client-id",
    "authentication.oauth2.impersonation.client-secret",
    "authentication.oauth2.impersonation.scopes",
)


def _normalize_nessie_properties(raw_props: dict[str, t.Any]) -> dict[str, t.Any]:
    """Accept both unprefixed and ``nessie.``-prefixed config keys."""
    props: dict[str, t.Any] = {}
    prefixed: dict[str, t.Any] = {}
    for key, val in raw_props.items():
        if key.startswith("nessie."):
            prefixed[key[len("nessie.") :]] = val
        else:
            props[key] = val
    for key, val in prefixed.items():
        props.setdefault(key, val)
    return props


def _resolve_uri_and_api_version(
    raw_uri: t.Any,
    explicit_api_version: t.Any,
) -> tuple[str, int]:
    if not isinstance(raw_uri, str) or not raw_uri.strip():
        raise ValueError("Nessie URI is required (e.g., http://host:port/api/v2)")
    cleaned = raw_uri.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Nessie URI must be a valid http or https URL, got: {raw_uri!r}")

    api_version: int | None = None
    if explicit_api_version is not None and str(explicit_api_version).strip():
        try:
            api_version = int(str(explicit_api_version).strip())
        except ValueError as exc:
            raise ValueError(f"Invalid client-api-version: {explicit_api_version!r}") from exc
        if api_version not in (1, 2):
            raise ValueError(f"Unsupported Nessie API version: {api_version}. Must be 1 or 2.")

    path = parsed.path.rstrip("/")
    if path.endswith("/v2"):
        if api_version == 1:
            return urlunparse(parsed._replace(path=path[:-3] + "/v1")), 1
        return urlunparse(parsed._replace(path=path)), 2
    if path.endswith("/v1"):
        if api_version == 2:
            return urlunparse(parsed._replace(path=path[:-3] + "/v2")), 2
        return urlunparse(parsed._replace(path=path)), 1
    target_version = api_version if api_version is not None else 2
    if path.endswith("/api"):
        return urlunparse(parsed._replace(path=f"{path}/v{target_version}")), target_version
    return urlunparse(parsed._replace(path=f"{path}/api/v{target_version}")), target_version


def _parse_timeout_ms(value: t.Any, default_ms: int) -> float:
    if value is None or (isinstance(value, str) and not value.strip()):
        return default_ms / 1000.0
    ms = float(str(value).strip())
    if not math.isfinite(ms) or ms <= 0:
        raise ValueError(f"Timeout must be positive (milliseconds), got: {value!r}")
    return ms / 1000.0


def _table_metadata_equivalent(current: TableMetadata, updated: TableMetadata) -> bool:
    """Compare two TableMetadata objects ignoring timestamp and metadata_log churn."""
    normalized = updated.model_copy(
        update={
            "last_updated_ms": current.last_updated_ms,
            "metadata_log": current.metadata_log,
        }
    )
    return normalized == current


def _read_view_metadata(io: t.Any, metadata_location: str) -> ViewMetadata:
    input_file = io.new_input(metadata_location)
    compressor = Compressor.get_compressor(metadata_location)
    with input_file.open() as inp:
        with compressor.stream_decompressor(inp) as stream:
            raw_bytes = stream.read()
    text = raw_bytes.decode(UTF8) if isinstance(raw_bytes, (bytes, bytearray)) else raw_bytes
    return ViewMetadata.model_validate_json(text)


def _write_view_metadata(io: t.Any, metadata: ViewMetadata, metadata_location: str) -> None:
    json_bytes = metadata.model_dump_json(exclude_none=True).encode(UTF8)
    compressed = Compressor.get_compressor(metadata_location).bytes_compressor()(json_bytes)
    with io.new_output(metadata_location).create(overwrite=False) as out:
        out.write(compressed)


def _new_view_metadata(
    *,
    schema: Schema,
    view_version: ViewVersion,
    location: str,
    properties: Properties,
) -> ViewMetadata:
    fresh_schema = assign_fresh_schema_ids(schema)
    version_id = view_version.version_id
    version = view_version.model_copy(update={"schema_id": fresh_schema.schema_id})
    now_ms = version.timestamp_ms or int(time.time() * 1000)
    return ViewMetadata(
        view_uuid=str(uuid.uuid4()),
        format_version=1,
        location=location,
        schemas=[fresh_schema],
        current_version_id=version_id,
        versions=[version],
        version_log=[ViewHistoryEntry(timestamp_ms=now_ms, version_id=version_id)],
        properties={str(k): str(v) for k, v in (properties or {}).items()},
    )


def _has_unassigned_field_ids(schema: Schema) -> bool:
    """Return True if any field (including nested struct/list/map fields) has id <= 0 or duplicates."""
    seen: set[int] = set()

    def _visit_field(field: t.Any) -> bool:
        fid = getattr(field, "field_id", 0)
        if fid <= 0 or fid in seen:
            return True
        seen.add(fid)
        ftype = field.field_type
        if isinstance(ftype, StructType):
            return any(_visit_field(sub) for sub in ftype.fields)
        if isinstance(ftype, ListType):
            return _visit_field(ftype.element_field)
        if isinstance(ftype, MapType):
            return _visit_field(ftype.key_field) or _visit_field(ftype.value_field)
        return False

    return any(_visit_field(f) for f in schema.fields)


def _append_view_version(
    current: ViewMetadata,
    *,
    schema: Schema,
    view_version: ViewVersion,
    location: str | None = None,
    properties: Properties = EMPTY_DICT,
) -> ViewMetadata:
    next_schema_id = max((s.schema_id for s in current.schemas), default=-1) + 1
    if _has_unassigned_field_ids(schema):
        assigned = assign_fresh_schema_ids(schema)
        fresh_schema = Schema(
            *assigned.fields,
            schema_id=next_schema_id,
            identifier_field_ids=assigned.identifier_field_ids,
        )
    else:
        fresh_schema = Schema(
            *schema.fields,
            schema_id=next_schema_id,
            identifier_field_ids=schema.identifier_field_ids,
        )
    next_version_id = max((v.version_id for v in current.versions), default=0) + 1
    now_ms = int(time.time() * 1000)
    new_version = view_version.model_copy(
        update={"version_id": next_version_id, "schema_id": fresh_schema.schema_id, "timestamp_ms": now_ms}
    )
    merged_props = dict(current.properties)
    if properties:
        merged_props.update({str(k): str(v) for k, v in properties.items()})
    new_location = location.strip().rstrip("/") if isinstance(location, str) and location.strip() else current.location
    return ViewMetadata(
        view_uuid=current.view_uuid,
        format_version=1,
        location=new_location,
        schemas=[*current.schemas, fresh_schema],
        current_version_id=next_version_id,
        versions=[*current.versions, new_version],
        version_log=[*current.version_log, ViewHistoryEntry(timestamp_ms=now_ms, version_id=next_version_id)],
        properties=merged_props,
    )


def _table_content_payload(metadata: TableMetadata, metadata_location: str, content_id: str | None = None) -> dict[str, t.Any]:
    payload: dict[str, t.Any] = {
        "type": "ICEBERG_TABLE",
        "metadataLocation": metadata_location,
        "snapshotId": metadata.current_snapshot_id if metadata.current_snapshot_id is not None else -1,
        "schemaId": metadata.current_schema_id,
        "specId": metadata.default_spec_id,
        "sortOrderId": metadata.default_sort_order_id,
    }
    if content_id is not None:
        payload["id"] = content_id
    return payload


def _view_content_payload(metadata: ViewMetadata, metadata_location: str, content_id: str | None = None) -> dict[str, t.Any]:
    payload: dict[str, t.Any] = {
        "type": "ICEBERG_VIEW",
        "metadataLocation": metadata_location,
        "versionId": metadata.current_version_id,
        "schemaId": next(
            (v.schema_id for v in metadata.versions if v.version_id == metadata.current_version_id),
            metadata.schemas[-1].schema_id if metadata.schemas else 0,
        ),
    }
    if content_id is not None:
        payload["id"] = content_id
    return payload


class NessieCatalog(Catalog):
    """Native PyIceberg Catalog communicating directly with Project Nessie's Core REST API."""

    def __init__(self, name: str, **properties: t.Any):
        props = _normalize_nessie_properties(dict(properties))

        raw_uri = props.pop("uri", None)
        explicit_api_ver = props.pop("client-api-version", None)
        self.uri, self.api_version = _resolve_uri_and_api_version(raw_uri, explicit_api_ver)

        # Reference & optional pinned hash / relative spec
        raw_ref = props.pop("ref", None)
        raw_ref_hash = props.pop("ref.hash", None)
        clean_ref_hash = (
            raw_ref_hash.strip() if isinstance(raw_ref_hash, str) and raw_ref_hash.strip() else None
        )
        if clean_ref_hash is not None and not is_valid_hash_or_relative_spec(clean_ref_hash):
            raise ValueError(
                f"Invalid ref.hash value {clean_ref_hash!r}: must be a valid commit hash "
                "(8-64 hex chars) or relative commit spec."
            )
        if isinstance(raw_ref, str) and raw_ref.strip():
            parsed_ref = resolve_reference_path_element(raw_ref.strip(), default_branch="-")
            if parsed_ref.name is None or parsed_ref.name.upper() == "DETACHED":
                self.ref = "DETACHED"
            else:
                self.ref = parsed_ref.name
            self.ref_hash: str | None = clean_ref_hash or parsed_ref.hash_with_relative_spec
            if self.ref == "DETACHED" and (
                not self.ref_hash or not is_valid_detached_hash(self.ref_hash)
            ):
                raise ValueError(
                    f"Detached reference requires a starting commit hash, got: {self.ref_hash!r}"
                )
        else:
            self.ref = "main"
            self.ref_hash = clean_ref_hash

        # SSL verification (explicit False / "false" must disable verification!)
        ssl_cfg = props.get("ssl")
        raw_ca_cert = props.pop("ca_cert", None)
        if raw_ca_cert is None and isinstance(ssl_cfg, dict) and "cabundle" in ssl_cfg:
            raw_ca_cert = ssl_cfg.get("cabundle")
        no_cert_verify = parse_bool(props.pop("ssl.no-certificate-verification", None), False)
        verify: bool | str = True
        if no_cert_verify:
            verify = False
        elif isinstance(raw_ca_cert, bool):
            verify = raw_ca_cert
        elif isinstance(raw_ca_cert, str) and raw_ca_cert.strip():
            lower_ca = raw_ca_cert.strip().lower()
            if lower_ca == "false":
                verify = False
            elif lower_ca == "true":
                verify = True
            else:
                verify = raw_ca_cert.strip()

        connect_timeout = _parse_timeout_ms(
            props.pop("transport.connect-timeout", None), _DEFAULT_CONNECT_TIMEOUT_MS
        )
        read_timeout = _parse_timeout_ms(
            props.pop("transport.read-timeout", None), _DEFAULT_READ_TIMEOUT_MS
        )
        disable_compression = bool(parse_bool(props.pop("transport.disable-compression", None), False))
        enable_compat = parse_bool(props.pop("enable-api-compatibility-check", None), True)
        if enable_compat is None:
            enable_compat = True

        # Optional commit-meta override HTTP headers (NessieConfigConstants)
        commit_headers: dict[str, str] = {}
        if (cm_msg := props.pop("commit-meta.message", None)) is not None and str(cm_msg).strip():
            commit_headers["Nessie-Commit-Message"] = str(cm_msg).strip()
        if (cm_authors := props.pop("commit-meta.authors", None)) is not None and str(cm_authors).strip():
            commit_headers["Nessie-Commit-Authors"] = str(cm_authors).strip()
        if (cm_signed := props.pop("commit-meta.signed-off-by", None)) is not None and str(cm_signed).strip():
            commit_headers["Nessie-Commit-SignedOffBy"] = str(cm_signed).strip()

        # Authentication setup (consumes authentication.* keys from props)
        auth_obj, auth_headers = build_auth_from_properties(
            props,
            verify=verify,
            timeout=(connect_timeout, read_timeout),
        )

        # Strip remaining Nessie/catalog-dispatch keys before passing to Catalog base / FileIO
        for key in _NESSIE_CONFIG_KEYS:
            props.pop(key, None)
        props.pop("catalog-impl", None)
        props.pop("type", None)

        # Validate warehouse location
        raw_warehouse = props.get(WAREHOUSE_LOCATION)
        if not isinstance(raw_warehouse, str) or not raw_warehouse.strip():
            raise ValueError("Warehouse location must be provided in properties.")
        self.warehouse_location = raw_warehouse.strip().rstrip("/")
        props[WAREHOUSE_LOCATION] = self.warehouse_location

        # Normalize flexible S3 boolean flags so PyIceberg's load_file_io honors "1", " true ", True, etc.
        for b_key in _S3_BOOL_KEYS:
            if b_key in props:
                parsed_b = parse_bool(props[b_key], None)
                if parsed_b is not None:
                    props[b_key] = "true" if parsed_b else "false"

        super().__init__(name, **props)

        self.session = requests.Session()
        self.session.verify = verify
        if auth_obj is not None:
            self.session.auth = auth_obj
        if auth_headers:
            self.session.headers.update(auth_headers)
        if commit_headers:
            self.session.headers.update(commit_headers)

        self._client = NessieHttpClient(
            uri=self.uri,
            api_version=self.api_version,
            session=self.session,
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            enable_api_compatibility_check=enable_compat,
            disable_compression=disable_compression,
        )
        self._owns_client = True
        self.file_io = load_file_io(self.properties)

    @override
    def close(self) -> None:
        if getattr(self, "_owns_client", True):
            self._client.close()

    def _scoped_catalog(self, ref_name: str, ref_hash: str | None) -> NessieCatalog:
        """Return a lightweight catalog view scoped to ``ref_name`` / ``ref_hash``."""
        if ref_name == self.ref and ref_hash == self.ref_hash:
            return self
        scoped = copy.copy(self)
        scoped.ref = ref_name
        scoped.ref_hash = ref_hash
        scoped._owns_client = False
        return scoped

    def with_ref(self, ref: str, hash_on_ref: str | None = None) -> NessieCatalog:
        """Return a new ``NessieCatalog`` instance pointing at another branch, tag, or commit."""
        new_props: dict[str, t.Any] = {
            **self.properties,
            "uri": self.uri,
            "ref": ref,
            "client-api-version": str(self.api_version),
            "enable-api-compatibility-check": "true"
            if self._client.enable_api_compatibility_check
            else "false",
            "transport.connect-timeout": str(self._client.timeout[0] * 1000.0),
            "transport.read-timeout": str(self._client.timeout[1] * 1000.0),
            "transport.disable-compression": "true"
            if self._client.disable_compression
            else "false",
        }
        if hash_on_ref:
            new_props["ref.hash"] = hash_on_ref
        clone = NessieCatalog(self.name, **new_props)
        # Preserve active session auth, headers, verify, and negotiated server metadata
        clone.session.auth = self.session.auth
        clone.session.verify = self.session.verify
        for h_key in (
            "Authorization",
            "Nessie-Commit-Message",
            "Nessie-Commit-Authors",
            "Nessie-Commit-SignedOffBy",
        ):
            if h_key in self.session.headers:
                clone.session.headers[h_key] = self.session.headers[h_key]
        clone._client.is_spec_2_2_plus = self._client.is_spec_2_2_plus
        clone._client.default_branch = self._client.default_branch
        clone._client.spec_version = self._client.spec_version
        clone._client.no_ancestor_hash = self._client.no_ancestor_hash
        clone._client._compat_checked = self._client._compat_checked
        return clone

    # ------------------------------------------------------------------
    # Backwards-compatible internal helpers
    # ------------------------------------------------------------------

    def _active_ref(self) -> str:
        """Resolve ``'-'`` lazily to the server's configured ``defaultBranch``."""
        if self.ref == "-":
            self._client.ensure_compatible()
            if self._client.default_branch:
                self.ref = self._client.default_branch
            else:
                self.ref = self._client.get_default_branch().name
        return self.ref

    def _encoded_ref(self) -> str:
        return quote(self._active_ref(), safe="")

    def _encode_key(self, elements: t.Sequence[str]) -> str:
        return quote(self._client.encode_key(elements), safe=".")

    def _get_reference_info(self) -> ReferenceInfo:
        if self.ref.upper() == "DETACHED":
            return ReferenceInfo(type="DETACHED", name="DETACHED", hash=self.ref_hash or "")
        return self._client.get_reference(self._active_ref())

    def _get_reference(self) -> str:
        """Fetch the current HEAD commit hash of the target branch."""
        return self._get_reference_info().hash

    def _require_writable_branch(self, ref_info: ReferenceInfo | None = None) -> ReferenceInfo:
        if self.ref_hash is not None:
            raise ValueError(
                f"Cannot write to pinned commit {self.ref_hash!r} on reference {self.ref!r}. "
                "Target a mutable branch without a pinned hash."
            )
        info = ref_info if ref_info is not None else self._get_reference_info()
        if not info.is_branch:
            raise ValueError(
                f"Can only commit against a BRANCH, but reference {self.ref!r} is {info.type}"
            )
        return info

    @staticmethod
    def _is_valid_identifier(elements: t.Sequence[str]) -> bool:
        return is_valid_identifier(elements)

    def _validate_namespace(self, namespace: str | Identifier, err: type[Exception] = ValueError) -> Identifier:
        namespace_tuple = self.identifier_to_tuple(namespace) if namespace else ()
        try:
            return validate_key_elements(namespace_tuple, kind="Namespace", is_namespace=True)
        except ValueError as exc:
            raise err(str(exc)) from exc

    def _parse_read_identifier(self, identifier: str | Identifier) -> tuple[Identifier, str, str | None] | None:
        """Parse an identifier optionally containing ``@ref#hashOrTimestamp`` syntax."""
        active_ref = self._active_ref()
        if isinstance(identifier, str) and ("@" in identifier or "#" in identifier):
            try:
                table_ref = TableReference.parse(identifier)
            except ValueError:
                return None
            ident = self.identifier_to_tuple(table_ref.name) if table_ref.name else ()
            if not is_valid_identifier(ident):
                return None
            ref_name = table_ref.reference if table_ref.has_reference else active_ref
            if table_ref.has_hash or table_ref.has_timestamp:
                try:
                    spec = table_ref.effective_hash_or_spec()
                except ValueError:
                    return None
                if (
                    not table_ref.has_reference
                    and ref_name.upper() == "DETACHED"
                    and self.ref_hash
                    and spec is not None
                    and not is_valid_detached_hash(spec)
                ):
                    ref_hash: str | None = f"{self.ref_hash}{spec}"
                else:
                    ref_hash = spec
            elif table_ref.has_reference:
                ref_hash = None
            else:
                ref_hash = self.ref_hash
            return ident, ref_name, ref_hash
        if (
            isinstance(identifier, tuple)
            and identifier
            and isinstance(identifier[-1], str)
            and ("@" in identifier[-1] or "#" in identifier[-1])
        ):
            try:
                table_ref = TableReference.parse(identifier[-1])
            except ValueError:
                return None
            ident = identifier[:-1] + (table_ref.name,)
            if not is_valid_identifier(ident):
                return None
            ref_name = table_ref.reference if table_ref.has_reference else active_ref
            if table_ref.has_hash or table_ref.has_timestamp:
                try:
                    spec = table_ref.effective_hash_or_spec()
                except ValueError:
                    return None
                if (
                    not table_ref.has_reference
                    and ref_name.upper() == "DETACHED"
                    and self.ref_hash
                    and spec is not None
                    and not is_valid_detached_hash(spec)
                ):
                    ref_hash = f"{self.ref_hash}{spec}"
                else:
                    ref_hash = spec
            elif table_ref.has_reference:
                ref_hash = None
            else:
                ref_hash = self.ref_hash
            return ident, ref_name, ref_hash
        ident = self.identifier_to_tuple(identifier) if identifier else ()
        if not is_valid_identifier(ident):
            return None
        return ident, active_ref, self.ref_hash

    def _resolve_read_content(
        self, identifier: str | Identifier
    ) -> tuple[Identifier, str, str | None, dict[str, t.Any] | None] | None:
        """Resolve content checking literal identifiers containing ``@``/``#`` before TableReference parsing."""
        active_ref = self._active_ref()
        literal_ident = (
            identifier
            if isinstance(identifier, tuple)
            else (self.identifier_to_tuple(identifier) if identifier else ())
        )
        has_ref_syntax = (
            isinstance(identifier, str) and ("@" in identifier or "#" in identifier)
        ) or (
            isinstance(identifier, tuple)
            and bool(identifier)
            and isinstance(identifier[-1], str)
            and ("@" in identifier[-1] or "#" in identifier[-1])
        )
        if not has_ref_syntax:
            if not is_valid_identifier(literal_ident):
                return None
            content, _ = self._client.get_content(list(literal_ident), active_ref, hash_on_ref=self.ref_hash)
            return literal_ident, active_ref, self.ref_hash, content

        parsed = self._parse_read_identifier(identifier)
        if is_valid_identifier(literal_ident):
            try:
                literal_content, _ = self._client.get_content(
                    list(literal_ident), active_ref, hash_on_ref=self.ref_hash
                )
            except NessieReferenceNotFoundError:
                if parsed is not None and parsed[1] != active_ref:
                    literal_content = None
                else:
                    raise
            if literal_content is not None:
                return literal_ident, active_ref, self.ref_hash, literal_content

        if parsed is None:
            return None
        ident, ref_name, ref_hash = parsed
        content, _ = self._client.get_content(list(ident), ref_name, hash_on_ref=ref_hash)
        return ident, ref_name, ref_hash, content

    def _get_content(
        self,
        elements: list[str],
        hash_on_ref: str | None = None,
        ref_name: str | None = None,
        for_write: bool = False,
    ) -> dict | None:
        if not is_valid_identifier(elements):
            return None
        effective_hash = hash_on_ref if hash_on_ref is not None else self.ref_hash
        content, _ = self._client.get_content(
            elements,
            ref_name or self._active_ref(),
            hash_on_ref=effective_hash,
            for_write=for_write,
        )
        return content

    def _commit_operations(
        self,
        message: str,
        operations: list[dict[str, t.Any]],
        expected_hash: str | None = None,
    ) -> str:
        if self.ref_hash is not None:
            raise ValueError(
                f"Cannot write to pinned commit {self.ref_hash!r} on reference {self.ref!r}."
            )
        active_ref = self._active_ref()
        if expected_hash is None:
            ref_info = self._require_writable_branch()
            current_hash = ref_info.hash
        else:
            current_hash = expected_hash
        target_branch, _ = self._client.commit_operations(
            active_ref, current_hash, message, operations
        )
        return target_branch.hash

    def _commit_operation(
        self,
        message: str,
        operation_type: str,
        elements: list[str],
        content: dict | None = None,
        expected_hash: str | None = None,
    ) -> str:
        operation: dict[str, t.Any] = {
            "type": operation_type,
            "key": {"elements": elements},
        }
        if content:
            operation["content"] = content
        return self._commit_operations(message, [operation], expected_hash=expected_hash)

    def _list_entries(
        self,
        *,
        prefix_key: t.Sequence[str] | None = None,
        filter_expr: str | None = None,
        with_content: bool = False,
        limit: int | None = None,
    ) -> list[dict]:
        entries, _ = self._client.list_entries(
            self._active_ref(),
            hash_on_ref=self.ref_hash,
            prefix_key=prefix_key,
            filter_expr=filter_expr,
            with_content=with_content,
            limit=limit,
        )
        return entries

    def _get_table_dir(self, identifier: t.Tuple[str, ...]) -> str:
        return f"{self.warehouse_location}/{'/'.join(identifier)}"

    def _resolve_table_dir(
        self,
        identifier: t.Tuple[str, ...],
        location: str | None = None,
        hash_on_ref: str | None = None,
    ) -> str:
        """Resolve table/view base location with multi-level ancestor namespace inheritance.

        Mirrors ``CatalogServiceImpl.locationForEntity()``.
        """
        if isinstance(location, str) and location.strip():
            return location.strip().rstrip("/")
        if len(identifier) > 1:
            ancestor_keys = [identifier[:i] for i in range(1, len(identifier))]
            effective_hash = hash_on_ref if hash_on_ref is not None else self.ref_hash
            contents, _ = self._client.get_multiple_contents(
                ancestor_keys, self._active_ref(), hash_on_ref=effective_hash
            )
            # Walk from nearest parent namespace outward to root
            for idx in range(len(ancestor_keys) - 1, -1, -1):
                anc_key = ancestor_keys[idx]
                anc_content = contents.get(anc_key)
                if anc_content and anc_content.get("type") == "NAMESPACE":
                    anc_loc = (anc_content.get("properties") or {}).get(LOCATION)
                    if isinstance(anc_loc, str) and anc_loc.strip():
                        remaining = identifier[idx + 1 :]
                        return f"{anc_loc.strip().rstrip('/')}/{'/'.join(remaining)}"
        return self._get_table_dir(identifier)

    # ------------------------------------------------------------------
    # Table operations
    # ------------------------------------------------------------------

    def _load_table_literal(self, ident: Identifier) -> Table:
        active_ref = self._active_ref()
        content, _ = self._client.get_content(list(ident), active_ref, hash_on_ref=self.ref_hash)
        if not content or content.get("type") != "ICEBERG_TABLE":
            raise NoSuchTableError(f"Table does not exist: {ident}")
        metadata_location = content["metadataLocation"]
        io = self._load_file_io(location=metadata_location)
        metadata = FromInputFile.table_metadata(io.new_input(metadata_location))
        table_io = self._load_file_io(properties=metadata.properties, location=metadata_location)
        return Table(
            identifier=ident,
            metadata=metadata,
            metadata_location=metadata_location,
            io=table_io,
            catalog=self._scoped_catalog(active_ref, self.ref_hash),
        )

    @override
    def load_table(self, identifier: str | Identifier) -> Table:
        resolved = self._resolve_read_content(identifier)
        if resolved is None:
            raise NoSuchTableError(f"Table does not exist: {identifier}")
        ident, ref_name, ref_hash, content = resolved
        if not content or content.get("type") != "ICEBERG_TABLE":
            raise NoSuchTableError(f"Table does not exist: {identifier}")

        metadata_location = content["metadataLocation"]
        io = self._load_file_io(location=metadata_location)
        metadata = FromInputFile.table_metadata(io.new_input(metadata_location))
        table_io = self._load_file_io(properties=metadata.properties, location=metadata_location)
        return Table(
            identifier=ident,
            metadata=metadata,
            metadata_location=metadata_location,
            io=table_io,
            catalog=self._scoped_catalog(ref_name, ref_hash),
        )

    @override
    def create_table(
        self,
        identifier: str | Identifier,
        schema: Schema | pa.Schema,
        location: str | None = None,
        partition_spec: PartitionSpec = UNPARTITIONED_PARTITION_SPEC,
        sort_order: SortOrder = UNSORTED_SORT_ORDER,
        properties: Properties = EMPTY_DICT,
    ) -> Table:
        ident = self.identifier_to_tuple(identifier) if identifier else ()
        ident = validate_key_elements(ident, kind="Table identifier")
        ref_info = self._require_writable_branch()
        current_hash = ref_info.hash
        if self._get_content(list(ident), hash_on_ref=current_hash):
            raise TableAlreadyExistsError(f"Table {ident} already exists")

        table_props = dict(properties) if properties else {}
        table_props.setdefault(_GC_ENABLED, "false")
        format_version = int(
            table_props.get(TableProperties.FORMAT_VERSION, TableProperties.DEFAULT_FORMAT_VERSION)
        )
        schema = self._convert_schema_if_needed(schema, format_version=format_version)
        table_dir = self._resolve_table_dir(ident, location=location, hash_on_ref=current_hash)

        metadata = new_table_metadata(
            schema=schema,
            partition_spec=partition_spec,
            sort_order=sort_order,
            location=table_dir,
            properties=table_props,
        )
        provider = load_location_provider(table_dir, metadata.properties)
        metadata_location = provider.new_table_metadata_file_location(0)
        io = self._load_file_io(properties=table_props, location=metadata_location)
        ToOutputFile.table_metadata(metadata, io.new_output(metadata_location))

        # Omit ID for new content objects.
        content = _table_content_payload(metadata, metadata_location)
        try:
            self._commit_operation(
                f"Create table {'.'.join(ident)}",
                "PUT",
                list(ident),
                content,
                expected_hash=current_hash,
            )
        except DEFINITE_COMMIT_REJECTION_ERRORS:
            try:
                io.delete(metadata_location)
            except Exception as del_exc:
                logger.warning("Failed to clean up uncommitted metadata file %s: %s", metadata_location, del_exc)
            raise
        return self._load_table_literal(ident)

    @override
    def commit_table(
        self,
        table: Table,
        requirements: tuple[TableRequirement, ...],
        updates: tuple[TableUpdate, ...],
    ) -> CommitTableResponse:
        ident = table.name()
        ref_info = self._require_writable_branch()
        current_hash = ref_info.hash
        existing_content = self._get_content(list(ident), hash_on_ref=current_hash, for_write=True)
        has_assert_create = any(isinstance(r, AssertCreate) for r in requirements)
        is_create = False
        current_metadata_location: str | None = None
        if existing_content is None:
            if has_assert_create:
                is_create = True
                current_metadata = None
            else:
                raise NoSuchTableError(f"Table does not exist: {ident}")
        else:
            if existing_content.get("type") != "ICEBERG_TABLE":
                if has_assert_create:
                    raise CommitFailedException(
                        f"Key {ident} already exists with type {existing_content.get('type')}"
                    )
                raise NoSuchTableError(f"Table does not exist: {ident}")
            current_metadata_location = existing_content["metadataLocation"]
            current_io = self._load_file_io(location=current_metadata_location)
            current_metadata = FromInputFile.table_metadata(current_io.new_input(current_metadata_location))

        for requirement in requirements:
            requirement.validate(current_metadata)

        if is_create:
            base_metadata = TableMetadataV1.model_construct(last_column_id=-1, schema=Schema())
            new_metadata = update_table_metadata(base_metadata, updates, enforce_validation=True)
            new_version = 0
        else:
            assert current_metadata is not None and current_metadata_location is not None
            if not updates:
                return CommitTableResponse(
                    metadata=current_metadata,
                    metadata_location=current_metadata_location,
                )
            new_metadata = update_table_metadata(
                current_metadata, updates, metadata_location=current_metadata_location
            )
            if _table_metadata_equivalent(current_metadata, new_metadata):
                return CommitTableResponse(
                    metadata=current_metadata,
                    metadata_location=current_metadata_location,
                )
            new_version = MetastoreCatalog._parse_metadata_version(current_metadata_location) + 1

        table_dir = (new_metadata.location or self._get_table_dir(ident)).rstrip("/")
        provider = load_location_provider(table_dir, new_metadata.properties)
        metadata_location = provider.new_table_metadata_file_location(new_version)

        io = self._load_file_io(properties=new_metadata.properties, location=metadata_location)
        ToOutputFile.table_metadata(new_metadata, io.new_output(metadata_location))

        new_content = _table_content_payload(
            new_metadata,
            metadata_location,
            content_id=None if is_create else existing_content["id"],
        )
        commit_action = "Create" if is_create else "Update"
        try:
            self._commit_operation(
                f"{commit_action} table {'.'.join(ident)}",
                "PUT",
                list(ident),
                new_content,
                expected_hash=current_hash,
            )
        except DEFINITE_COMMIT_REJECTION_ERRORS:
            try:
                io.delete(metadata_location)
            except Exception as del_exc:
                logger.warning("Failed to clean up uncommitted metadata file %s: %s", metadata_location, del_exc)
            raise
        return CommitTableResponse(metadata=new_metadata, metadata_location=metadata_location)

    def _drop_table_literal(self, ident: Identifier) -> None:
        if not is_valid_identifier(ident):
            raise NoSuchTableError(f"Table does not exist: {ident}")
        ref_info = self._require_writable_branch()
        current_hash = ref_info.hash
        content = self._get_content(list(ident), hash_on_ref=current_hash, for_write=True)
        if not content or content.get("type") != "ICEBERG_TABLE":
            raise NoSuchTableError(f"Table {ident} does not exist")
        self._commit_operation(
            f"Drop table {'.'.join(ident)}", "DELETE", list(ident), expected_hash=current_hash
        )

    @override
    def drop_table(self, identifier: str | Identifier) -> None:
        has_ref_syntax = (
            isinstance(identifier, str) and ("@" in identifier or "#" in identifier)
        ) or (
            isinstance(identifier, tuple)
            and bool(identifier)
            and isinstance(identifier[-1], str)
            and ("@" in identifier[-1] or "#" in identifier[-1])
        )
        literal_ident = (
            identifier
            if isinstance(identifier, tuple)
            else (self.identifier_to_tuple(identifier) if identifier else ())
        )
        if not has_ref_syntax:
            self._drop_table_literal(literal_ident)
            return

        parsed = self._parse_read_identifier(identifier)
        if is_valid_identifier(literal_ident):
            active_ref = self._active_ref()
            try:
                content = self._get_content(list(literal_ident), ref_name=active_ref)
            except NessieReferenceNotFoundError:
                if parsed is not None and parsed[1] != active_ref:
                    content = None
                else:
                    raise
            if content and content.get("type") == "ICEBERG_TABLE":
                self._drop_table_literal(literal_ident)
                return

        if parsed is None:
            raise NoSuchTableError(f"Table does not exist: {identifier}")
        ident, ref_name, ref_hash = parsed
        self._scoped_catalog(ref_name, ref_hash)._drop_table_literal(ident)

    @override
    def purge_table(self, identifier: str | Identifier) -> None:
        table = self.load_table(identifier)
        if isinstance(table.catalog, NessieCatalog):
            table.catalog._drop_table_literal(table.name())
        else:
            self.drop_table(identifier)

        io = table.io
        metadata = table.metadata
        manifest_lists_to_delete: set[str] = set()
        manifests_to_delete = []
        for snapshot in metadata.snapshots:
            manifests_to_delete += snapshot.manifests(io)
            manifest_lists_to_delete.add(snapshot.manifest_list)

        manifest_paths_to_delete = {manifest.manifest_path for manifest in manifests_to_delete}
        prev_metadata_files = {log.metadata_file for log in metadata.metadata_log}

        delete_data_files(io, manifests_to_delete)
        delete_files(io, manifest_paths_to_delete, MANIFEST)
        delete_files(io, manifest_lists_to_delete, MANIFEST_LIST)
        delete_files(io, prev_metadata_files, PREVIOUS_METADATA)
        delete_files(io, {table.metadata_location}, METADATA)

    @override
    def create_table_transaction(
        self,
        identifier: str | Identifier,
        schema: Schema | pa.Schema,
        location: str | None = None,
        partition_spec: PartitionSpec = UNPARTITIONED_PARTITION_SPEC,
        sort_order: SortOrder = UNSORTED_SORT_ORDER,
        properties: Properties = EMPTY_DICT,
    ) -> CreateTableTransaction:
        ident = self.identifier_to_tuple(identifier) if identifier else ()
        ident = validate_key_elements(ident, kind="Table identifier")
        table_props = dict(properties) if properties else {}
        table_props.setdefault(_GC_ENABLED, "false")
        format_version = int(
            table_props.get(TableProperties.FORMAT_VERSION, TableProperties.DEFAULT_FORMAT_VERSION)
        )
        schema = self._convert_schema_if_needed(schema, format_version=format_version)
        table_dir = self._resolve_table_dir(ident, location=location)
        metadata = new_table_metadata(
            schema=schema,
            partition_spec=partition_spec,
            sort_order=sort_order,
            location=table_dir,
            properties=table_props,
        )
        provider = load_location_provider(table_dir, metadata.properties)
        metadata_location = provider.new_table_metadata_file_location(0)
        io = self._load_file_io(properties=table_props, location=metadata_location)
        staged_table = StagedTable(
            identifier=ident,
            metadata=metadata,
            metadata_location=metadata_location,
            io=io,
            catalog=self,
        )
        return CreateTableTransaction(staged_table)

    @override
    def register_table(self, identifier: str | Identifier, metadata_location: str, overwrite: bool = False) -> Table:
        ident = self.identifier_to_tuple(identifier) if identifier else ()
        ident = validate_key_elements(ident, kind="Table identifier")
        ref_info = self._require_writable_branch()
        current_hash = ref_info.hash
        existing_content = self._get_content(list(ident), hash_on_ref=current_hash, for_write=True)
        if existing_content:
            if not overwrite or existing_content.get("type") != "ICEBERG_TABLE":
                raise TableAlreadyExistsError(f"Table {ident} already exists")

        io = self._load_file_io(location=metadata_location)
        metadata = FromInputFile.table_metadata(io.new_input(metadata_location))
        content = _table_content_payload(
            metadata,
            metadata_location,
            content_id=existing_content["id"] if existing_content else None,
        )
        self._commit_operation(
            f"Register table {'.'.join(ident)}",
            "PUT",
            list(ident),
            content,
            expected_hash=current_hash,
        )
        return self._load_table_literal(ident)

    def _rename_content(
        self,
        from_identifier: str | Identifier,
        to_identifier: str | Identifier,
        expected_type: str,
    ) -> Identifier:
        from_ident = self.identifier_to_tuple(from_identifier) if from_identifier else ()
        if not is_valid_identifier(from_ident):
            if expected_type == "ICEBERG_VIEW":
                raise NoSuchViewError(f"View does not exist: {from_identifier}")
            raise NoSuchTableError(f"Table does not exist: {from_identifier}")
        to_ident = self.identifier_to_tuple(to_identifier) if to_identifier else ()
        to_ident = validate_key_elements(
            to_ident,
            kind="View identifier" if expected_type == "ICEBERG_VIEW" else "Table identifier",
        )
        ref_info = self._require_writable_branch()
        current_hash = ref_info.hash
        contents, _ = self._client.get_multiple_contents(
            [from_ident, to_ident], self._active_ref(), hash_on_ref=current_hash, for_write=True
        )
        content = contents.get(from_ident)
        if not content or content.get("type") != expected_type:
            if expected_type == "ICEBERG_VIEW":
                raise NoSuchViewError(f"View {from_ident} does not exist")
            raise NoSuchTableError(f"Table {from_ident} does not exist")
        if contents.get(to_ident) is not None:
            if expected_type == "ICEBERG_VIEW":
                raise ViewAlreadyExistsError(f"View {to_ident} already exists")
            raise TableAlreadyExistsError(f"Table {to_ident} already exists")

        label = "view" if expected_type == "ICEBERG_VIEW" else "table"
        self._commit_operations(
            f"Rename {label} {'.'.join(from_ident)} to {'.'.join(to_ident)}",
            [
                {"type": "DELETE", "key": {"elements": list(from_ident)}},
                {"type": "PUT", "key": {"elements": list(to_ident)}, "content": content},
            ],
            expected_hash=current_hash,
        )
        return to_ident

    @override
    def rename_table(self, from_identifier: str | Identifier, to_identifier: str | Identifier) -> Table:
        to_ident = self._rename_content(from_identifier, to_identifier, "ICEBERG_TABLE")
        return self._load_table_literal(to_ident)

    @override
    def table_exists(self, identifier: str | Identifier) -> bool:
        resolved = self._resolve_read_content(identifier)
        if resolved is None:
            return False
        _, _, _, content = resolved
        return content is not None and content.get("type") == "ICEBERG_TABLE"

    @override
    def list_tables(self, namespace: str | Identifier) -> list[Identifier]:
        namespace_tuple = self.identifier_to_tuple(namespace) if namespace else ()
        if namespace_tuple and not self.namespace_exists(namespace_tuple):
            raise NoSuchNamespaceError(f"Namespace {namespace} does not exist")
        return self._list_keys_in_namespace(namespace_tuple, "ICEBERG_TABLE")

    # ------------------------------------------------------------------
    # Namespace operations
    # ------------------------------------------------------------------

    def _list_keys_in_namespace(self, namespace_tuple: Identifier, content_type: str) -> list[Identifier]:
        if self.api_version >= 2:
            target_len = len(namespace_tuple) + 1
            cel = f"entry.contentType == '{content_type}' && size(entry.keyElements) == {target_len}"
            if namespace_tuple:
                enc_ns = escape_cel_string(to_path_string(namespace_tuple))
                cel += f" && entry.encodedKey.startsWith('{enc_ns}.')"
            entries = self._list_entries(
                prefix_key=namespace_tuple or None,
                filter_expr=cel,
            )
            results: list[Identifier] = []
            for entry in entries:
                if entry.get("type") == content_type:
                    elems = tuple(entry["name"]["elements"])
                    if len(elems) == target_len and elems[:-1] == namespace_tuple:
                        results.append(elems)
            return results

        results_v1: list[Identifier] = []
        for entry in self._list_entries():
            if entry.get("type") == content_type:
                elems = tuple(entry["name"]["elements"])
                if namespace_tuple:
                    if len(elems) == len(namespace_tuple) + 1 and elems[:-1] == namespace_tuple:
                        results_v1.append(elems)
                elif len(elems) == 1:
                    results_v1.append(elems)
        return results_v1

    @override
    def create_namespace(self, namespace: str | Identifier, properties: Properties = EMPTY_DICT) -> None:
        namespace_tuple = self._validate_namespace(namespace, err=ValueError)
        ref_info = self._require_writable_branch()
        current_hash = ref_info.hash
        if self._get_content(list(namespace_tuple), hash_on_ref=current_hash, for_write=True):
            raise NamespaceAlreadyExistsError(f"Namespace {namespace} already exists")

        content: dict[str, t.Any] = {
            "type": "NAMESPACE",
            "elements": list(namespace_tuple),
        }
        if properties:
            content["properties"] = {str(k): str(v) for k, v in properties.items()}
        self._commit_operation(
            f"Create namespace {'.'.join(namespace_tuple)}",
            "PUT",
            list(namespace_tuple),
            content,
            expected_hash=current_hash,
        )

    @override
    def drop_namespace(self, namespace: str | Identifier) -> None:
        namespace_tuple = self._validate_namespace(namespace, err=NoSuchNamespaceError)
        ref_info = self._require_writable_branch()
        current_hash = ref_info.hash

        if self.api_version >= 2:
            # Mirror IcebergApiV1NamespaceResource.dropNamespace: single prefix-key probe (limit=2)
            entries, eff_ref = self._client.list_entries(
                self._active_ref(),
                hash_on_ref=current_hash,
                prefix_key=namespace_tuple,
                limit=2,
            )
            effective_hash = eff_ref.hash if eff_ref and eff_ref.hash else current_hash
            if not entries:
                raise NoSuchNamespaceError(f"Namespace {namespace} does not exist")
            exact = next(
                (e for e in entries if tuple(e["name"]["elements"]) == namespace_tuple),
                None,
            )
            if exact is None or exact.get("type") != "NAMESPACE":
                raise NoSuchNamespaceError(f"Namespace {namespace} does not exist")
            if any(
                tuple(e["name"]["elements"])[: len(namespace_tuple)] == namespace_tuple
                and tuple(e["name"]["elements"]) != namespace_tuple
                for e in entries
            ):
                raise NamespaceNotEmptyError(f"Namespace {namespace} is not empty")
            self._commit_operation(
                f"Drop namespace {'.'.join(namespace_tuple)}",
                "DELETE",
                list(namespace_tuple),
                expected_hash=effective_hash,
            )
            return

        content = self._get_content(list(namespace_tuple), hash_on_ref=current_hash)
        if not content or content.get("type") != "NAMESPACE":
            raise NoSuchNamespaceError(f"Namespace {namespace} does not exist")
        for entry in self._list_entries():
            elems = tuple(entry["name"]["elements"])
            if len(elems) > len(namespace_tuple) and elems[: len(namespace_tuple)] == namespace_tuple:
                raise NamespaceNotEmptyError(f"Namespace {namespace} is not empty")
        self._commit_operation(
            f"Drop namespace {'.'.join(namespace_tuple)}",
            "DELETE",
            list(namespace_tuple),
            expected_hash=current_hash,
        )

    @override
    def namespace_exists(self, namespace: str | Identifier) -> bool:
        namespace_tuple = self.identifier_to_tuple(namespace) if namespace else ()
        if not namespace_tuple:
            return True
        if not is_valid_identifier(namespace_tuple):
            return False
        content = self._get_content(list(namespace_tuple))
        return content is not None and content.get("type") == "NAMESPACE"

    @override
    def list_namespaces(self, namespace: str | Identifier = ()) -> list[Identifier]:
        namespace_tuple = self.identifier_to_tuple(namespace) if namespace else ()
        if namespace_tuple and not self.namespace_exists(namespace_tuple):
            raise NoSuchNamespaceError(f"Namespace {namespace} does not exist")
        return self._list_keys_in_namespace(namespace_tuple, "NAMESPACE")

    @override
    def load_namespace_properties(self, namespace: str | Identifier) -> Properties:
        namespace_tuple = self.identifier_to_tuple(namespace) if namespace else ()
        if not namespace_tuple:
            return {}
        content = self._get_content(list(namespace_tuple))
        if not content or content.get("type") != "NAMESPACE":
            raise NoSuchNamespaceError(f"Namespace {namespace} does not exist")
        return dict(content.get("properties") or {})

    @override
    def update_namespace_properties(
        self,
        namespace: str | Identifier,
        removals: set[str] | None = None,
        updates: Properties = EMPTY_DICT,
    ) -> PropertiesUpdateSummary:
        MetastoreCatalog._check_for_overlap(removals=removals, updates=updates)
        namespace_tuple = self._validate_namespace(namespace, err=NoSuchNamespaceError)
        ref_info = self._require_writable_branch()
        current_hash = ref_info.hash
        content = self._get_content(list(namespace_tuple), hash_on_ref=current_hash, for_write=True)
        if not content or content.get("type") != "NAMESPACE":
            raise NoSuchNamespaceError(f"Namespace {namespace} does not exist")

        current_props = dict(content.get("properties") or {})
        updated_props = dict(current_props)
        removed: list[str] = []
        updated: list[str] = []
        missing: list[str] = []

        if removals:
            for key in removals:
                if key in updated_props:
                    updated_props.pop(key)
                    removed.append(key)
                else:
                    missing.append(key)
        if updates:
            for key, value in updates.items():
                str_key = str(key)
                str_val = str(value)
                updated_props[str_key] = str_val
                updated.append(str_key)

        if updated_props != current_props:
            new_content: dict[str, t.Any] = {
                "type": "NAMESPACE",
                "id": content["id"],
                "elements": list(namespace_tuple),
            }
            if updated_props:
                new_content["properties"] = updated_props
            self._commit_operation(
                f"Update namespace {'.'.join(namespace_tuple)}",
                "PUT",
                list(namespace_tuple),
                new_content,
                expected_hash=current_hash,
            )
        return PropertiesUpdateSummary(removed=removed, updated=updated, missing=missing)

    # ------------------------------------------------------------------
    # Iceberg View operations (ICEBERG_VIEW)
    # ------------------------------------------------------------------

    @override
    def view_exists(self, identifier: str | Identifier) -> bool:
        resolved = self._resolve_read_content(identifier)
        if resolved is None:
            return False
        _, _, _, content = resolved
        return content is not None and content.get("type") == "ICEBERG_VIEW"

    @override
    def list_views(self, namespace: str | Identifier) -> list[Identifier]:
        namespace_tuple = self.identifier_to_tuple(namespace) if namespace else ()
        if namespace_tuple and not self.namespace_exists(namespace_tuple):
            raise NoSuchNamespaceError(f"Namespace {namespace} does not exist")
        return self._list_keys_in_namespace(namespace_tuple, "ICEBERG_VIEW")

    def _load_view_literal(self, ident: Identifier) -> View:
        content, _ = self._client.get_content(list(ident), self._active_ref(), hash_on_ref=self.ref_hash)
        if not content or content.get("type") != "ICEBERG_VIEW":
            raise NoSuchViewError(f"View does not exist: {ident}")
        metadata_location = content["metadataLocation"]
        io = self._load_file_io(location=metadata_location)
        metadata = _read_view_metadata(io, metadata_location)
        return View(identifier=ident, metadata=metadata)

    @override
    def load_view(self, identifier: str | Identifier) -> View:
        resolved = self._resolve_read_content(identifier)
        if resolved is None:
            raise NoSuchViewError(f"View does not exist: {identifier}")
        ident, _, _, content = resolved
        if not content or content.get("type") != "ICEBERG_VIEW":
            raise NoSuchViewError(f"View does not exist: {identifier}")
        metadata_location = content["metadataLocation"]
        io = self._load_file_io(location=metadata_location)
        metadata = _read_view_metadata(io, metadata_location)
        return View(identifier=ident, metadata=metadata)

    @override
    def create_view(
        self,
        identifier: str | Identifier,
        schema: Schema | pa.Schema,
        view_version: ViewVersion,
        location: str | None = None,
        properties: Properties = EMPTY_DICT,
    ) -> View:
        ident = self.identifier_to_tuple(identifier) if identifier else ()
        ident = validate_key_elements(ident, kind="View identifier")
        ref_info = self._require_writable_branch()
        current_hash = ref_info.hash
        existing = self._get_content(list(ident), hash_on_ref=current_hash, for_write=True)
        if existing:
            if existing.get("type") == "ICEBERG_VIEW":
                raise ViewAlreadyExistsError(f"View {ident} already exists")
            raise TableAlreadyExistsError(f"Content {ident} already exists with type {existing.get('type')}")

        iceberg_schema = self._convert_schema_if_needed(schema)
        view_dir = self._resolve_table_dir(ident, location=location, hash_on_ref=current_hash)
        metadata = _new_view_metadata(
            schema=iceberg_schema,
            view_version=view_version,
            location=view_dir,
            properties=properties,
        )
        metadata_location = f"{view_dir}/metadata/00000-{uuid.uuid4()}.metadata.json"
        io = self._load_file_io(properties=properties, location=metadata_location)
        _write_view_metadata(io, metadata, metadata_location)

        content = _view_content_payload(metadata, metadata_location)
        try:
            self._commit_operation(
                f"Create view {'.'.join(ident)}",
                "PUT",
                list(ident),
                content,
                expected_hash=current_hash,
            )
        except DEFINITE_COMMIT_REJECTION_ERRORS:
            try:
                io.delete(metadata_location)
            except Exception as del_exc:
                logger.warning("Failed to clean up uncommitted view metadata %s: %s", metadata_location, del_exc)
            raise
        return View(identifier=ident, metadata=metadata)

    def replace_view(
        self,
        identifier: str | Identifier,
        schema: Schema | pa.Schema,
        view_version: ViewVersion,
        location: str | None = None,
        properties: Properties = EMPTY_DICT,
    ) -> View:
        """Atomically replace an existing Iceberg view with a new version and schema."""
        ident = self.identifier_to_tuple(identifier) if identifier else ()
        if not is_valid_identifier(ident):
            raise NoSuchViewError(f"View does not exist: {identifier}")
        ref_info = self._require_writable_branch()
        current_hash = ref_info.hash
        existing = self._get_content(list(ident), hash_on_ref=current_hash, for_write=True)
        if not existing or existing.get("type") != "ICEBERG_VIEW":
            raise NoSuchViewError(f"View does not exist: {identifier}")

        current_meta_loc = existing["metadataLocation"]
        current_io = self._load_file_io(location=current_meta_loc)
        current_metadata = _read_view_metadata(current_io, current_meta_loc)

        iceberg_schema = self._convert_schema_if_needed(schema)
        new_metadata = _append_view_version(
            current_metadata,
            schema=iceberg_schema,
            view_version=view_version,
            location=location,
            properties=properties,
        )
        new_version_num = MetastoreCatalog._parse_metadata_version(current_meta_loc) + 1
        view_dir = new_metadata.location.rstrip("/")
        metadata_location = f"{view_dir}/metadata/{new_version_num:05d}-{uuid.uuid4()}.metadata.json"
        io = self._load_file_io(properties=new_metadata.properties, location=metadata_location)
        _write_view_metadata(io, new_metadata, metadata_location)

        content = _view_content_payload(new_metadata, metadata_location, content_id=existing["id"])
        try:
            self._commit_operation(
                f"Update view {'.'.join(ident)}",
                "PUT",
                list(ident),
                content,
                expected_hash=current_hash,
            )
        except DEFINITE_COMMIT_REJECTION_ERRORS:
            try:
                io.delete(metadata_location)
            except Exception as del_exc:
                logger.warning("Failed to clean up uncommitted view metadata %s: %s", metadata_location, del_exc)
            raise
        return View(identifier=ident, metadata=new_metadata)

    @override
    def register_view(self, identifier: str | Identifier, metadata_location: str) -> View:
        ident = self.identifier_to_tuple(identifier) if identifier else ()
        ident = validate_key_elements(ident, kind="View identifier")
        ref_info = self._require_writable_branch()
        current_hash = ref_info.hash
        existing = self._get_content(list(ident), hash_on_ref=current_hash, for_write=True)
        if existing:
            if existing.get("type") == "ICEBERG_VIEW":
                raise ViewAlreadyExistsError(f"View {ident} already exists")
            raise TableAlreadyExistsError(f"Content {ident} already exists with type {existing.get('type')}")

        io = self._load_file_io(location=metadata_location)
        metadata = _read_view_metadata(io, metadata_location)
        content = _view_content_payload(metadata, metadata_location)
        self._commit_operation(
            f"Register view {'.'.join(ident)}",
            "PUT",
            list(ident),
            content,
            expected_hash=current_hash,
        )
        return View(identifier=ident, metadata=metadata)

    def _drop_view_literal(self, ident: Identifier) -> None:
        if not is_valid_identifier(ident):
            raise NoSuchViewError(f"View does not exist: {ident}")
        ref_info = self._require_writable_branch()
        current_hash = ref_info.hash
        content = self._get_content(list(ident), hash_on_ref=current_hash, for_write=True)
        if not content or content.get("type") != "ICEBERG_VIEW":
            raise NoSuchViewError(f"View {ident} does not exist")
        self._commit_operation(
            f"Drop view {'.'.join(ident)}", "DELETE", list(ident), expected_hash=current_hash
        )

    @override
    def drop_view(self, identifier: str | Identifier) -> None:
        has_ref_syntax = (
            isinstance(identifier, str) and ("@" in identifier or "#" in identifier)
        ) or (
            isinstance(identifier, tuple)
            and bool(identifier)
            and isinstance(identifier[-1], str)
            and ("@" in identifier[-1] or "#" in identifier[-1])
        )
        literal_ident = (
            identifier
            if isinstance(identifier, tuple)
            else (self.identifier_to_tuple(identifier) if identifier else ())
        )
        if not has_ref_syntax:
            self._drop_view_literal(literal_ident)
            return

        parsed = self._parse_read_identifier(identifier)
        if is_valid_identifier(literal_ident):
            active_ref = self._active_ref()
            try:
                content = self._get_content(list(literal_ident), ref_name=active_ref)
            except NessieReferenceNotFoundError:
                if parsed is not None and parsed[1] != active_ref:
                    content = None
                else:
                    raise
            if content and content.get("type") == "ICEBERG_VIEW":
                self._drop_view_literal(literal_ident)
                return

        if parsed is None:
            raise NoSuchViewError(f"View does not exist: {identifier}")
        ident, ref_name, ref_hash = parsed
        self._scoped_catalog(ref_name, ref_hash)._drop_view_literal(ident)

    def rename_view(self, from_identifier: str | Identifier, to_identifier: str | Identifier) -> View:
        """Atomically rename an Iceberg view within or across namespaces."""
        to_ident = self._rename_content(from_identifier, to_identifier, "ICEBERG_VIEW")
        return self._load_view_literal(to_ident)

    @override
    def supports_server_side_planning(self) -> bool:
        return False

    # ------------------------------------------------------------------
    # Nessie Git-like Version-Control Helpers
    # ------------------------------------------------------------------

    def list_references(
        self,
        *,
        filter_expr: str | None = None,
        fetch_all: bool = False,
        max_records: int | None = None,
    ) -> list[ReferenceInfo]:
        """List branches and tags in the Nessie repository."""
        return self._client.get_all_references(
            filter_expr=filter_expr, fetch_all=fetch_all, max_records=max_records
        )

    def get_reference(self, ref_name: str | None = None, *, fetch_all: bool = False) -> ReferenceInfo:
        """Return metadata for a branch or tag (defaults to the catalog's active ref)."""
        if ref_name is None:
            if self.ref.upper() == "DETACHED":
                return ReferenceInfo(type="DETACHED", name="DETACHED", hash=self.ref_hash or "")
            return self._client.get_reference(self._active_ref(), fetch_all=fetch_all)
        return self._client.get_reference(ref_name, fetch_all=fetch_all)

    def _resolve_source_ref_and_hash(
        self,
        source_ref: str | None,
        source_hash: str | None,
    ) -> tuple[str | None, str]:
        if source_ref is None:
            src_is_detached = self.ref.upper() == "DETACHED"
            src_name = "DETACHED" if src_is_detached else self._active_ref()
            spec = source_hash if source_hash is not None else self.ref_hash
        else:
            parsed = resolve_reference_path_element(source_ref.strip(), default_branch="-")
            src_is_detached = parsed.name is None or parsed.name.upper() == "DETACHED"
            src_name = "DETACHED" if src_is_detached else parsed.name
            spec = source_hash if source_hash is not None else parsed.hash_with_relative_spec

        if spec is None:
            if src_is_detached:
                raise ValueError("Detached source reference requires a starting commit hash")
            info = self._client.get_reference(src_name)
            return info.name, info.hash

        if not is_valid_hash(spec):
            spec = self._client.resolve_commit_hash(src_name, spec)
        return (None if src_is_detached else src_name), spec

    def create_branch(
        self,
        name: str,
        *,
        source_ref: str | None = None,
        source_hash: str | None = None,
    ) -> ReferenceInfo:
        """Create a new branch from ``source_ref`` (defaults to active ref) and optional hash."""
        effective_src, resolved_hash = self._resolve_source_ref_and_hash(source_ref, source_hash)
        return self._client.create_reference(
            name, "BRANCH", source_ref_name=effective_src, source_hash=resolved_hash
        )

    def create_tag(
        self,
        name: str,
        *,
        source_ref: str | None = None,
        source_hash: str | None = None,
    ) -> ReferenceInfo:
        """Create a new tag at ``source_ref`` (defaults to active ref) and optional hash."""
        effective_src, resolved_hash = self._resolve_source_ref_and_hash(source_ref, source_hash)
        return self._client.create_reference(
            name, "TAG", source_ref_name=effective_src, source_hash=resolved_hash
        )

    def delete_reference(
        self,
        name: str,
        *,
        expected_hash: str | None = None,
        ref_type: str | None = None,
    ) -> None:
        """Delete a branch or tag."""
        if not name or not name.strip() or name.strip().upper() == "DETACHED":
            raise ValueError(f"Cannot modify detached reference {name!r}")
        if expected_hash is None or ref_type is None:
            info = self._client.get_reference(name)
            expected_hash = expected_hash or info.hash
            ref_type = ref_type or info.type
        self._client.delete_reference(name, expected_hash, ref_type=ref_type)

    def assign_reference(
        self,
        name: str,
        target_ref: str | ReferenceInfo,
        *,
        expected_hash: str | None = None,
        ref_type: str | None = None,
    ) -> ReferenceInfo:
        """Reassign a branch or tag to point at another reference/commit."""
        if not name or not name.strip() or name.strip().upper() == "DETACHED":
            raise ValueError(f"Cannot modify detached reference {name!r}")
        if expected_hash is None or ref_type is None:
            current = self._client.get_reference(name)
            expected_hash = expected_hash or current.hash
            ref_type = ref_type or current.type
        if isinstance(target_ref, ReferenceInfo):
            target = target_ref
        else:
            parsed = resolve_reference_path_element(target_ref.strip(), default_branch="-")
            is_detached = parsed.name is None or parsed.name.upper() == "DETACHED"
            if is_detached or parsed.hash_with_relative_spec is not None:
                target_spec = parsed.hash_with_relative_spec
                if not target_spec:
                    raise ValueError(
                        f"Detached target reference requires a starting commit hash, got: {target_ref!r}"
                    )
                resolved_hash = (
                    target_spec
                    if is_valid_hash(target_spec)
                    else self._client.resolve_commit_hash(
                        "DETACHED" if is_detached else (parsed.name or "DETACHED"),
                        target_spec,
                    )
                )
                target = ReferenceInfo(type="DETACHED", name="DETACHED", hash=resolved_hash)
            else:
                target = self._client.get_reference(parsed.name or "-")
        return self._client.assign_reference(name, expected_hash, target, ref_type=ref_type)

    def merge_reference(
        self,
        from_ref: str,
        *,
        into_branch: str | None = None,
        from_hash: str | None = None,
        expected_hash: str | None = None,
        message: str | None = None,
        default_merge_mode: str | None = None,
        dry_run: bool = False,
        fetch_additional_info: bool = False,
        return_conflict_as_result: bool = False,
    ) -> dict[str, t.Any]:
        """Merge commits from ``from_ref`` into ``into_branch`` (defaults to active ref)."""
        if into_branch is None and not dry_run and self.ref_hash is not None:
            raise ValueError(
                f"Cannot merge into pinned commit {self.ref_hash!r} on reference {self.ref!r}. "
                "Target a mutable branch without a pinned hash."
            )
        target = into_branch or self._active_ref()
        if not target or not target.strip() or target.strip().upper() == "DETACHED":
            raise ValueError("Merge target cannot be 'DETACHED'; target must be a mutable BRANCH")
        if expected_hash is None:
            target_info = self._client.get_reference(target)
            if not target_info.is_branch:
                raise ValueError(f"Merge target {target!r} must be a BRANCH, got {target_info.type}")
            expected_hash = target_info.hash
        parsed_from = resolve_reference_path_element(from_ref.strip(), default_branch="-")
        from_is_detached = parsed_from.name is None or parsed_from.name.upper() == "DETACHED"
        effective_from_ref = "DETACHED" if from_is_detached else (parsed_from.name or "-")
        effective_from_hash = from_hash if from_hash is not None else parsed_from.hash_with_relative_spec
        if effective_from_hash is None:
            if from_is_detached:
                raise ValueError("Detached merge source requires a starting commit hash")
            src_info = self._client.get_reference(effective_from_ref)
            effective_from_ref = src_info.name
            effective_from_hash = src_info.hash
        elif not is_valid_hash(effective_from_hash):
            effective_from_hash = self._client.resolve_commit_hash(
                effective_from_ref, effective_from_hash
            )
        return self._client.merge_reference(
            target,
            expected_hash,
            effective_from_ref,
            effective_from_hash,
            message=message,
            default_merge_mode=default_merge_mode,
            dry_run=dry_run,
            fetch_additional_info=fetch_additional_info,
            return_conflict_as_result=return_conflict_as_result,
        )

    def get_commit_log(
        self,
        ref_name: str | None = None,
        *,
        hash_on_ref: str | None = None,
        filter_expr: str | None = None,
        limit_hash: str | None = None,
        max_records: int | None = None,
        fetch_all: bool = False,
    ) -> list[dict[str, t.Any]]:
        """Retrieve commit log entries for ``ref_name`` (defaults to active ref)."""
        return self._client.get_commit_log(
            ref_name or self._active_ref(),
            hash_on_ref=hash_on_ref if ref_name is not None else (hash_on_ref or self.ref_hash),
            filter_expr=filter_expr,
            limit_hash=limit_hash,
            max_records=max_records,
            fetch_all=fetch_all,
        )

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
        """Retrieve content diffs between two references."""
        return self._client.get_diff(
            from_ref,
            to_ref,
            from_hash=from_hash,
            to_hash=to_hash,
            prefix_key=prefix_key,
            filter_expr=filter_expr,
            max_records=max_records,
        )
