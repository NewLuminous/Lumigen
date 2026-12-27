"""Structured Nessie error decoding and mapping to PyIceberg exceptions.

Mirrors:
- ``org.projectnessie.error.ErrorCode``
- ``org.projectnessie.error.ReferenceConflicts``
- ``org.projectnessie.model.Conflict``
- ``org.projectnessie.client.rest.ResponseCheckFilter``
- ``org.projectnessie.catalog.service.rest.IcebergErrorMapper``
"""

from __future__ import annotations

from dataclasses import dataclass, field
import typing as t

from pyiceberg.exceptions import (
    BadRequestError,
    CommitFailedException,
    CommitStateUnknownException,
    ForbiddenError,
    NamespaceAlreadyExistsError,
    NamespaceNotEmptyError,
    NoSuchNamespaceError,
    NoSuchTableError,
    NoSuchViewError,
    RESTError,
    ServerError,
    ServiceUnavailableError,
    TableAlreadyExistsError,
    TooManyRequestsError,
    UnauthorizedError,
    ViewAlreadyExistsError,
)

if t.TYPE_CHECKING:
    import requests


class NessieClientError(RESTError):
    """Raised for non-Iceberg Nessie HTTP 4xx errors."""


class NessieReferenceNotFoundError(NessieClientError):
    """Raised when a Nessie reference (branch/tag/commit) does not exist."""


class NessieApiCompatibilityError(NessieClientError):
    """Raised when the Nessie client API version is incompatible with the server."""


DEFINITE_COMMIT_REJECTION_ERRORS: tuple[type[BaseException], ...] = (
    CommitFailedException,
    TableAlreadyExistsError,
    ViewAlreadyExistsError,
    NamespaceAlreadyExistsError,
    NoSuchNamespaceError,
    NamespaceNotEmptyError,
    NoSuchTableError,
    NoSuchViewError,
    BadRequestError,
    ForbiddenError,
    UnauthorizedError,
    NessieClientError,
)


@dataclass(frozen=True)
class ConflictInfo:
    """Mirror of ``org.projectnessie.model.Conflict``."""

    conflict_type: str
    key: str | None = None
    message: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, t.Any]) -> ConflictInfo:
        ctype = str(data.get("conflictType") or "UNKNOWN").upper()
        raw_key = data.get("key")
        if isinstance(raw_key, dict) and isinstance(raw_key.get("elements"), list):
            key_str: str | None = ".".join(str(e) for e in raw_key["elements"])
        elif isinstance(raw_key, str):
            key_str = raw_key
        else:
            key_str = None
        return cls(
            conflict_type=ctype,
            key=key_str,
            message=str(data.get("message") or ""),
        )


@dataclass(frozen=True)
class NessieError:
    """Mirror of ``org.projectnessie.error.NessieError``."""

    status: int
    reason: str = ""
    message: str = ""
    error_code: str = ""
    error_details: dict[str, t.Any] | None = None
    conflicts: tuple[ConflictInfo, ...] = field(default_factory=tuple)


def decode_nessie_error(resp: requests.Response) -> NessieError:
    """Decode a Nessie HTTP error response into a structured ``NessieError``."""
    status = int(getattr(resp, "status_code", 0) or 0)
    reason = str(getattr(resp, "reason", "") or "")
    text = str(getattr(resp, "text", "") or "")
    try:
        payload = resp.json()
    except Exception:
        payload = None

    if not isinstance(payload, dict):
        return NessieError(status=status, reason=reason, message=text or reason or f"HTTP {status}")

    error_code = str(payload.get("errorCode") or "").upper()
    message = str(payload.get("message") or text or reason or f"HTTP {status}")
    details = payload.get("errorDetails") if isinstance(payload.get("errorDetails"), dict) else None
    conflicts: list[ConflictInfo] = []
    if details and str(details.get("type") or "").upper() == "REFERENCE_CONFLICTS":
        raw_conflicts = details.get("conflicts")
        if isinstance(raw_conflicts, list):
            for item in raw_conflicts:
                if isinstance(item, dict):
                    conflicts.append(ConflictInfo.from_dict(item))
    return NessieError(
        status=status,
        reason=str(payload.get("reason") or reason),
        message=message,
        error_code=error_code,
        error_details=details,
        conflicts=tuple(conflicts),
    )


def _already_exists_for_type(op_content_type: str | None, msg: str) -> Exception:
    if op_content_type == "NAMESPACE":
        return NamespaceAlreadyExistsError(f"Nessie Conflict: {msg}")
    if op_content_type == "ICEBERG_VIEW":
        return ViewAlreadyExistsError(f"Nessie Conflict: {msg}")
    return TableAlreadyExistsError(f"Nessie Conflict: {msg}")


def _not_found_for_entity(entity_kind: str, msg: str) -> Exception:
    kind = entity_kind.upper()
    if kind == "NAMESPACE":
        return NoSuchNamespaceError(f"Nessie Error: {msg}")
    if kind == "VIEW":
        return NoSuchViewError(f"Nessie Error: {msg}")
    return NoSuchTableError(f"Nessie Error: {msg}")


def _map_structured_conflict(
    conflict: ConflictInfo,
    err_msg: str,
    op_content_type: str | None,
) -> Exception:
    ctype = conflict.conflict_type
    detail = conflict.message or err_msg
    if ctype in ("NAMESPACE_ABSENT", "NOT_A_NAMESPACE"):
        return NoSuchNamespaceError(f"Nessie Conflict: {detail}")
    if ctype == "NAMESPACE_NOT_EMPTY":
        return NamespaceNotEmptyError(f"Nessie Conflict: {detail}")
    if ctype == "KEY_EXISTS":
        return _already_exists_for_type(op_content_type, detail)
    # KEY_DOES_NOT_EXIST, VALUE_DIFFERS, CONTENT_ID_DIFFERS, PAYLOAD_DIFFERS,
    # UNEXPECTED_HASH, KEY_CONFLICT, DOCUMENTATION_DIFFERS, UNKNOWN
    return CommitFailedException(f"Nessie Commit failed due to conflict: {detail}")


def _map_conflict_message(
    err_msg: str,
    op_content_type: str | None,
) -> Exception:
    """Fallback conflict classifier for API v1 responses lacking ``errorDetails``.

    Uses anchored prefix checks and the caller's operation content type rather than
    substring matching for ``"namespace"``, which misclassifies identifiers like
    ``my_namespace.tbl`` or ``demo.namespace_tbl``.
    """
    msg_lower = err_msg.strip().lower()
    if msg_lower.startswith("namespace "):
        if (
            "must exist" in msg_lower
            or "does not exist" in msg_lower
            or "is not a namespace" in msg_lower
        ):
            return NoSuchNamespaceError(f"Nessie Conflict: {err_msg}")
        if "not empty" in msg_lower:
            return NamespaceNotEmptyError(f"Nessie Conflict: {err_msg}")
        if "already exists" in msg_lower:
            return NamespaceAlreadyExistsError(f"Nessie Conflict: {err_msg}")
    if "already exists" in msg_lower:
        return _already_exists_for_type(op_content_type, err_msg)
    return CommitFailedException(f"Nessie Commit failed due to conflict: {err_msg}")


def translate_http_error(
    resp: requests.Response,
    *,
    is_commit: bool = False,
    op_content_type: str | None = None,
    entity_kind: str = "TABLE",
) -> Exception:
    """Translate a non-2xx Nessie HTTP response into the appropriate PyIceberg exception."""
    err = decode_nessie_error(resp)
    status = err.status
    code = err.error_code
    msg = err.message
    msg_lower = msg.lower()

    if code == "REFERENCE_NOT_FOUND":
        return NessieReferenceNotFoundError(f"Nessie reference not found: {msg}")
    if code == "NAMESPACE_NOT_FOUND":
        return NoSuchNamespaceError(f"Nessie Error: {msg}")
    if code == "NAMESPACE_ALREADY_EXISTS":
        return NamespaceAlreadyExistsError(f"Nessie Conflict: {msg}")
    if code == "NAMESPACE_NOT_EMPTY":
        return NamespaceNotEmptyError(f"Nessie Conflict: {msg}")
    if code == "CONTENT_NOT_FOUND":
        return _not_found_for_entity(entity_kind, msg)
    if code == "REFERENCE_ALREADY_EXISTS":
        return NessieClientError(f"Nessie reference already exists: {msg}")

    if code == "REFERENCE_CONFLICT" or status == 409:
        if len(err.conflicts) == 1:
            return _map_structured_conflict(err.conflicts[0], msg, op_content_type)
        if len(err.conflicts) > 1:
            # Prefer specific namespace errors only if explicitly reported as structured ConflictType
            for c in err.conflicts:
                if c.conflict_type in ("NAMESPACE_ABSENT", "NOT_A_NAMESPACE"):
                    return NoSuchNamespaceError(f"Nessie Conflict: {msg}")
                if c.conflict_type == "NAMESPACE_NOT_EMPTY":
                    return NamespaceNotEmptyError(f"Nessie Conflict: {msg}")
            if all(c.conflict_type == "KEY_EXISTS" for c in err.conflicts):
                return _already_exists_for_type(op_content_type, msg)
            return CommitFailedException(f"Nessie Commit failed due to conflict: {msg}")
        return _map_conflict_message(msg, op_content_type)

    if code == "BAD_REQUEST" or status == 400:
        if "has no content id" in msg_lower and "existing key" in msg_lower:
            return _already_exists_for_type(op_content_type, msg)
        return BadRequestError(f"Nessie bad request (HTTP {status}): {msg}")

    if status == 401:
        return UnauthorizedError(f"Nessie unauthorized (HTTP {status}): {msg}")
    if code == "FORBIDDEN" or status == 403:
        return ForbiddenError(f"Nessie forbidden (HTTP {status}): {msg}")
    if code == "TOO_MANY_REQUESTS" or status == 429:
        return TooManyRequestsError(f"Nessie throttled (HTTP {status}): {msg}")

    if code == "SERVICE_UNAVAILABLE" or status >= 500:
        if is_commit:
            return CommitStateUnknownException(
                f"Nessie commit failed with unknown state (HTTP {status}): {msg}"
            )
        if code == "SERVICE_UNAVAILABLE" or status == 503:
            return ServiceUnavailableError(f"Nessie unavailable (HTTP {status}): {msg}")
        return ServerError(f"Nessie server error (HTTP {status}): {msg}")

    if 400 <= status < 500:
        return NessieClientError(f"Nessie request failed (HTTP {status}): {msg}")

    return ServerError(f"Nessie request failed (HTTP {status}): {msg}")
