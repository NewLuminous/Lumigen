"""Nessie data models, validation, encoding, and parsing utilities.

Mirrors Project Nessie's Java model classes:
- ``org.projectnessie.model.Util``
- ``org.projectnessie.model.Elements``
- ``org.projectnessie.model.Validation``
- ``org.projectnessie.model.Reference``
- ``org.projectnessie.model.TableReference``
- ``org.projectnessie.api.v2.params.ReferenceResolver``
- ``org.projectnessie.catalog.service.rest.TimestampParser``
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import math
import re
import typing as t

MAX_KEY_ELEMENTS = 20
MAX_KEY_LENGTH = 500
FIRST_ALLOWED_KEY_CHAR = 0x20
GROUP_SEPARATOR = "\x1d"
ZERO_BYTE = "\x00"
REF_HASH_SEPARATOR = "@"
DEFAULT_REF_IN_PATH = "-"

_TRUE_STRINGS = frozenset({"true", "1", "yes", "y", "t", "on"})
_FALSE_STRINGS = frozenset({"false", "0", "no", "n", "f", "off"})

# Regexes ported from org.projectnessie.model.Validation
HASH_RAW_REGEX = r"(?:[0-9a-fA-F]{2}){4,32}"
HASH_REGEX = rf"^{HASH_RAW_REGEX}$"

RELATIVE_COMMIT_SPEC_RAW_REGEX = (
    r"([~*^])([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,9})?Z|[0-9]+)"
)
HASH_OR_RELATIVE_COMMIT_SPEC_RAW_REGEX = rf"({HASH_RAW_REGEX})?((?:{RELATIVE_COMMIT_SPEC_RAW_REGEX})*)"
HASH_OR_RELATIVE_COMMIT_SPEC_REGEX = rf"^{HASH_OR_RELATIVE_COMMIT_SPEC_RAW_REGEX}$"

REF_NAME_RAW_REGEX = r"(?:[A-Za-z](?:(?:(?![.][.])[A-Za-z0-9./_-])*[A-Za-z0-9_-])?)|-"
REF_NAME_REGEX = rf"^{REF_NAME_RAW_REGEX}$"
REF_NAME_PATH_REGEX = (
    rf"^({REF_NAME_RAW_REGEX})?(?:@({HASH_RAW_REGEX})?)?((?:{RELATIVE_COMMIT_SPEC_RAW_REGEX})+)?$"
)

HASH_PATTERN = re.compile(HASH_REGEX)
HASH_OR_RELATIVE_COMMIT_SPEC_PATTERN = re.compile(HASH_OR_RELATIVE_COMMIT_SPEC_REGEX)
_DETACHED_HASH_PATTERN = re.compile(rf"^{HASH_RAW_REGEX}(?:{RELATIVE_COMMIT_SPEC_RAW_REGEX})*$")
REF_NAME_PATTERN = re.compile(REF_NAME_REGEX)
REF_NAME_PATH_PATTERN = re.compile(REF_NAME_PATH_REGEX)

_ISO_INSTANT_RE = re.compile(
    r"^(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})"
    r"[T ](?P<hour>\d{2}):(?P<min>\d{2}):(?P<sec>\d{2})"
    r"(?:\.(?P<frac>\d{1,9}))?"
    r"(?P<tz>[Zz]|[+-]\d{2}:?\d{2})?$"
)

_TABLE_REFERENCE_PATTERN = re.compile(r"^([^@#]+)(?:@([^@#]+))?(?:#([^@#]+))?$")
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")

_ISO_DURATION_RE = re.compile(
    r"^(?P<sign>[-+]?)P(?:(?P<days>\d+(?:\.\d+)?)D)?"
    r"(?:T(?:(?P<hours>\d+(?:\.\d+)?)H)?(?:(?P<minutes>\d+(?:\.\d+)?)M)?(?:(?P<seconds>\d+(?:\.\d+)?)S)?)?$",
    re.IGNORECASE,
)

# RFC 8693 / Git-style date fallback format for TimestampParser
_GIT_DATE_RE = re.compile(
    r"^(?:[A-Za-z]{3}\s+)?(?P<mon>[A-Za-z]{3})\s+(?P<day>\d{1,2})\s+"
    r"(?P<hour>\d{2}):(?P<min>\d{2})(?::(?P<sec>\d{2})(?:\.(?P<frac>\d{1,9}))?)?\s+"
    r"(?P<year>\d{4})(?:\s+(?P<tz>Z|GMT|UTC|[+-]\d{2}:?\d{2}))?$",
    re.IGNORECASE,
)
_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def parse_bool(value: t.Any, default: bool | None = None) -> bool | None:
    """Parse flexible boolean configuration values consistently with rest.py."""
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


def parse_iso_duration(value: t.Any, default: float | None = None) -> float:
    """Parse an ISO-8601 duration (e.g. ``PT1M``, ``PT10S``) or numeric seconds."""
    if value is None or (isinstance(value, str) and not value.strip()):
        if default is not None:
            return default
        raise ValueError(f"Invalid duration value: {value!r}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        num = float(value)
        if not math.isfinite(num):
            raise ValueError(f"Invalid duration value: {value!r}")
        return num
    raw = str(value).strip()
    try:
        num = float(raw)
    except ValueError:
        pass
    else:
        if not math.isfinite(num):
            raise ValueError(f"Invalid duration value: {value!r}")
        return num
    match = _ISO_DURATION_RE.match(raw)
    if not match or raw.upper() in ("P", "PT", "+P", "-P", "+PT", "-PT"):
        raise ValueError(f"Invalid ISO-8601 duration: {value!r}")
    days = float(match.group("days") or 0)
    hours_grp = match.group("hours")
    minutes_grp = match.group("minutes")
    seconds_grp = match.group("seconds")
    if "T" in raw.upper() and hours_grp is None and minutes_grp is None and seconds_grp is None:
        raise ValueError(f"Invalid ISO-8601 duration: {value!r}")
    hours = float(hours_grp or 0)
    minutes = float(minutes_grp or 0)
    seconds = float(seconds_grp or 0)
    total = days * 86400.0 + hours * 3600.0 + minutes * 60.0 + seconds
    return -total if match.group("sign") == "-" else total


def is_valid_identifier(elements: t.Sequence[t.Any]) -> bool:
    """Non-throwing identifier validity check for ContentKey / Namespace tuples."""
    if not elements or len(elements) > MAX_KEY_ELEMENTS:
        return False
    total = 0
    for elem in elements:
        if not isinstance(elem, str) or not elem.strip():
            return False
        for ch in elem:
            code = ord(ch)
            if code < FIRST_ALLOWED_KEY_CHAR or code == 0x7F:
                return False
        total += len(elem)
    return total <= MAX_KEY_LENGTH


def validate_key_elements(
    elements: t.Sequence[t.Any],
    kind: str = "Content key",
    *,
    is_namespace: bool = False,
) -> tuple[str, ...]:
    """Validate ContentKey or Namespace elements following Nessie's Elements.validate()."""
    if not elements:
        raise ValueError(f"{kind} must not be empty")
    if len(elements) > MAX_KEY_ELEMENTS:
        raise ValueError(f"{kind} too long, max allowed number of elements: {MAX_KEY_ELEMENTS}")
    result: list[str] = []
    total = 0
    for elem in elements:
        if elem is None:
            raise ValueError(f"{kind} {list(elements)!r} must not contain a null element")
        if not isinstance(elem, str) or not elem.strip():
            raise ValueError(f"{kind} {list(elements)!r} must not contain an empty or blank element")
        for ch in elem:
            code = ord(ch)
            if code < FIRST_ALLOWED_KEY_CHAR:
                raise ValueError(
                    f"{kind} {list(elements)!r} must not contain characters less than 0x{FIRST_ALLOWED_KEY_CHAR:02x}"
                )
            if code == 0x7F:
                raise ValueError(f"{kind} {list(elements)!r} must not contain the character 0x7F")
        total += len(elem)
        result.append(elem)
    if total > MAX_KEY_LENGTH:
        raise ValueError(f"{kind} too long, max allowed length: {MAX_KEY_LENGTH}")
    if is_namespace and result[-1] == ".":
        raise ValueError(f"Namespace {result!r} must not contain a '.' element")
    return tuple(result)


def to_path_string(elements: t.Sequence[str]) -> str:
    """Legacy Nessie path encoding (API v1 / spec < 2.2 / CEL entry.encodedKey).

    Replaces literal ``.`` and ``\\x00`` inside elements with ASCII GS (``\\x1d``)
    and joins elements with ``.``.
    """
    return ".".join(
        elem.replace(".", GROUP_SEPARATOR).replace(ZERO_BYTE, GROUP_SEPARATOR)
        for elem in elements
    )


def to_path_string_escaped(elements: t.Sequence[str]) -> str:
    """Nessie spec >= 2.2.0 URI-safe path encoding (Util.toPathStringEscaped)."""
    needs_escape = any(
        ch in (".", "/", "\\", "%") for elem in elements for ch in elem
    )
    if not needs_escape:
        return ".".join(elements)
    parts: list[str] = []
    for elem in elements:
        out: list[str] = []
        for ch in elem:
            if ch == ".":
                out.append("*.")
            elif ch == "*":
                out.append("**")
            elif ch == "/":
                out.append("*{")
            elif ch == "\\":
                out.append("*}")
            elif ch == "%":
                out.append("*[")
            else:
                out.append(ch)
        parts.append("." + "".join(out))
    return "".join(parts)


def to_canonical_string(elements: t.Sequence[str]) -> str:
    """Canonical Nessie key encoding (Util.toCanonicalString)."""
    needs_escape = any("." in elem for elem in elements)
    if not needs_escape:
        return ".".join(elements)
    parts: list[str] = []
    for elem in elements:
        out = elem.replace("*", "**").replace(".", "*.")
        parts.append("." + out)
    return "".join(parts)


def from_path_string(encoded: str) -> list[str]:
    """Decode either escaped (leading ``.``) or legacy (``\\x1d``/``\\x00``) Nessie path strings."""
    elements: list[str] = []
    buf: list[str] = []
    length = len(encoded)
    for i, ch in enumerate(encoded):
        if ch == ".":
            if not buf:
                return _from_path_string_escaped(elements, encoded, i + 1)
            elements.append("".join(buf))
            buf.clear()
        elif ch in (GROUP_SEPARATOR, ZERO_BYTE):
            buf.append(".")
        else:
            buf.append(ch)
    if buf:
        elements.append("".join(buf))
    return elements


def _from_path_string_escaped(elements: list[str], encoded: str, start: int) -> list[str]:
    buf: list[str] = []
    i = start
    length = len(encoded)
    while i < length:
        ch = encoded[i]
        if ch == ".":
            elements.append("".join(buf))
            buf.clear()
        elif ch == "*":
            i += 1
            if i >= length:
                raise ValueError(f"Illegal escaping sequence at the end of encoded path: {encoded}")
            esc = encoded[i]
            if esc == ".":
                buf.append(".")
            elif esc == "{":
                buf.append("/")
            elif esc == "}":
                buf.append("\\")
            elif esc == "[":
                buf.append("%")
            elif esc == "*":
                buf.append("*")
            else:
                raise ValueError(f"Illegal escaping sequence *{esc} in encoded path: {encoded}")
        else:
            buf.append(ch)
        i += 1
    if buf:
        elements.append("".join(buf))
    return elements


def escape_cel_string(value: str) -> str:
    """Escape a string for inclusion inside single quotes in a Nessie CEL filter."""
    return value.replace("\\", "\\\\").replace("'", "\\'")


def is_valid_hash(value: str) -> bool:
    return bool(HASH_PATTERN.match(value))


def is_valid_hash_or_relative_spec(value: str) -> bool:
    return bool(value) and bool(HASH_OR_RELATIVE_COMMIT_SPEC_PATTERN.match(value))


def is_valid_detached_hash(value: str) -> bool:
    return bool(value) and bool(_DETACHED_HASH_PATTERN.match(value))


def is_valid_reference_name(value: str) -> bool:
    return bool(REF_NAME_PATTERN.match(value))


def to_path_string_ref(name: str | None, hash_or_spec: str | None = None) -> str:
    """Port of ``org.projectnessie.model.Util.toPathStringRef(name, hash)``."""
    parts: list[str] = []
    is_detached = name is None or name.strip().upper() == "DETACHED"
    if is_detached and (not hash_or_spec or not is_valid_detached_hash(hash_or_spec)):
        raise ValueError(
            f"Detached reference requires a starting commit hash, got: {hash_or_spec!r}"
        )
    if not is_detached and (not name or not name.strip()):
        raise ValueError("Reference name must not be empty")
    separator_required = is_detached and bool(hash_or_spec)
    if not is_detached and name is not None:
        parts.append(name)
        separator_required = (
            separator_required
            or (bool(hash_or_spec) and hash_or_spec[0] in _HEX_CHARS)
            or ("/" in name)
        )
    if separator_required:
        parts.append(REF_HASH_SEPARATOR)
    if hash_or_spec is not None:
        parts.append(hash_or_spec)
    return "".join(parts)


@dataclass(frozen=True)
class ParsedReference:
    """Parsed Nessie v2 reference path element (name + optional hash/relative spec)."""

    name: str | None
    hash_with_relative_spec: str | None = None
    ref_type: str | None = None

    def to_path_string(self) -> str:
        return to_path_string_ref(self.name, self.hash_with_relative_spec)


def resolve_reference_path_element(
    ref_path: str,
    default_branch: str = "main",
    ref_type: str | None = None,
) -> ParsedReference:
    """Port of ``ReferenceResolver.resolveReferencePathElement``."""
    if not isinstance(ref_path, str):
        raise ValueError(f"Invalid reference: {ref_path!r}")
    stripped = ref_path.strip()
    if not stripped:
        return ParsedReference(name=default_branch, hash_with_relative_spec=None, ref_type=ref_type)
    match = REF_NAME_PATH_PATTERN.match(stripped)
    if not match:
        raise ValueError(
            "Reference name must start with a letter, followed by letters, digits, or ./_- "
            f"(no trailing slash/dot, no '..'), optionally followed by '@hash' - got: {ref_path!r}"
        )
    raw_name = match.group(1)
    ref_hash = match.group(2)
    relative_spec = match.group(3)
    if ref_hash and relative_spec:
        combined_hash: str | None = ref_hash + relative_spec
    elif relative_spec:
        combined_hash = relative_spec
    else:
        combined_hash = ref_hash
    if raw_name == DEFAULT_REF_IN_PATH:
        name: str | None = default_branch
    elif raw_name is None:
        if combined_hash is None:
            raise ValueError(f"Invalid reference: {ref_path!r}")
        name = None
    else:
        name = raw_name
    return ParsedReference(
        name=name,
        hash_with_relative_spec=combined_hash,
        ref_type=ref_type if name is not None else None,
    )


@dataclass(frozen=True)
class ReferenceInfo:
    """Lightweight Python mirror of ``org.projectnessie.model.Reference``."""

    type: str
    name: str
    hash: str
    metadata: dict[str, t.Any] | None = None

    @property
    def is_branch(self) -> bool:
        return self.type.upper() == "BRANCH"

    @property
    def is_tag(self) -> bool:
        return self.type.upper() == "TAG"

    @property
    def is_detached(self) -> bool:
        return self.type.upper() == "DETACHED"

    @classmethod
    def from_dict(cls, data: dict[str, t.Any]) -> ReferenceInfo:
        ref_type = str(data.get("type", "BRANCH")).upper()
        name = str(data.get("name", ""))
        ref_hash = str(data.get("hash", ""))
        metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else None
        return cls(type=ref_type, name=name, hash=ref_hash, metadata=metadata)

    def to_dict(self) -> dict[str, t.Any]:
        out: dict[str, t.Any] = {"type": self.type}
        if not self.is_detached:
            out["name"] = self.name
        out["hash"] = self.hash
        if self.metadata is not None:
            out["metadata"] = self.metadata
        return out


def _format_utc_instant(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    if dt.microsecond:
        frac = f"{dt.microsecond:06d}".rstrip("0")
        return dt.strftime("%Y-%m-%dT%H:%M:%S") + f".{frac}Z"
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_tz_offset(tz_str: str | None) -> timezone:
    if not tz_str or tz_str.upper() in ("Z", "GMT", "UTC"):
        return timezone.utc
    sign = -1 if tz_str[0] == "-" else 1
    clean = tz_str[1:].replace(":", "")
    hours = int(clean[:2])
    minutes = int(clean[2:4]) if len(clean) >= 4 else 0
    if hours >= 24 or minutes >= 60:
        raise ValueError(f"Invalid timezone offset: {tz_str!r}")
    from datetime import timedelta
    return timezone(timedelta(minutes=sign * (hours * 60 + minutes)))


def timestamp_to_nessie(timestamp: str) -> str:
    """Port of ``org.projectnessie.catalog.service.rest.TimestampParser.timestampToNessie``.

    Returns a relative commit spec starting with ``*``.
    """
    raw = str(timestamp).strip()
    if not raw:
        raise ValueError("Timestamp must not be empty")
    if re.fullmatch(r"[0-9]+", raw):
        return f"*{raw}"
    # ISO-8601 instant / offset datetime (supports 1-9 fractional digits & compact ±HHMM offsets)
    iso_match = _ISO_INSTANT_RE.match(raw)
    if iso_match:
        try:
            tzinfo = _parse_tz_offset(iso_match.group("tz"))
            dt = datetime(
                year=int(iso_match.group("year")),
                month=int(iso_match.group("month")),
                day=int(iso_match.group("day")),
                hour=int(iso_match.group("hour")),
                minute=int(iso_match.group("min")),
                second=int(iso_match.group("sec")),
                tzinfo=tzinfo,
            ).astimezone(timezone.utc)
            frac = (iso_match.group("frac") or "").rstrip("0")
            base = dt.strftime("%Y-%m-%dT%H:%M:%S")
            return f"*{base}.{frac}Z" if frac else f"*{base}Z"
        except ValueError:
            pass
    iso_candidate = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        dt = datetime.fromisoformat(iso_candidate)
        return f"*{_format_utc_instant(dt)}"
    except ValueError:
        pass
    # RFC 1123 datetime
    try:
        dt = parsedate_to_datetime(raw)
        return f"*{_format_utc_instant(dt)}"
    except (TypeError, ValueError):
        pass
    # Lenient git date format (e.g. "Mon Apr 07 14:42:25 2021 +0000")
    match = _GIT_DATE_RE.match(raw)
    if match:
        month = _MONTHS.get(match.group("mon").lower())
        if month is not None:
            frac = match.group("frac") or "0"
            microsecond = int((frac + "000000")[:6])
            tzinfo = _parse_tz_offset(match.group("tz"))
            dt = datetime(
                year=int(match.group("year")),
                month=month,
                day=int(match.group("day")),
                hour=int(match.group("hour")),
                minute=int(match.group("min")),
                second=int(match.group("sec") or 0),
                microsecond=microsecond,
                tzinfo=tzinfo,
            )
            return f"*{_format_utc_instant(dt)}"
    raise ValueError(
        f"Invalid timestamp value {timestamp!r}, must be an ISO 8601 instant, "
        "an ISO instant with zone offset, RFC 1123 date, or milliseconds since epoch."
    )


def _unquote_table_ref(raw: str) -> str:
    if (
        len(raw) >= 2
        and raw[0] in ("`", "'")
        and raw[-1] == raw[0]
        and raw[0] not in raw[1:-1]
    ):
        return raw[1:-1]
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch in ("`", "'"):
            close = raw.find(ch, i + 1)
            if close != -1 and (close + 1 == n or raw[close + 1] in (".", "@", "#")):
                out.append(raw[i + 1 : close])
                if close + 1 == n:
                    i = n
                elif raw[close + 1] == ".":
                    out.append(".")
                    i = close + 2
                else:
                    out.append(raw[close + 1 :])
                    break
                continue
        dot = raw.find(".", i)
        if dot == -1:
            out.append(raw[i:])
            break
        out.append(raw[i : dot + 1])
        i = dot + 1
    return "".join(out)


@dataclass(frozen=True)
class TableReference:
    """Port of ``org.projectnessie.model.TableReference``.

    Syntax: ``table-identifier ( '@' reference-name )? ( '#' hashOrTimestamp )?``
    optionally enclosed by backticks or single quotes.
    """

    name: str
    reference: str | None = None
    hash: str | None = None
    timestamp: str | None = None

    @property
    def has_reference(self) -> bool:
        return self.reference is not None

    @property
    def has_hash(self) -> bool:
        return self.hash is not None

    @property
    def has_timestamp(self) -> bool:
        return self.timestamp is not None

    def effective_hash_or_spec(self) -> str | None:
        if self.hash is not None:
            return self.hash
        if self.timestamp is not None:
            return timestamp_to_nessie(self.timestamp)
        return None

    @classmethod
    def parse(cls, table_reference: str) -> TableReference:
        unquoted = _unquote_table_ref(table_reference)
        match = _TABLE_REFERENCE_PATTERN.match(unquoted)
        if not match:
            raise ValueError(
                f"Illegal table reference syntax, {table_reference!r} must match "
                "'table-identifier ( '@' reference-name )? ( '#' hashOrTimestamp )?'."
            )
        table_name = match.group(1)
        ref_name = match.group(2)
        hash_or_ts = match.group(3)
        if ref_name is not None and not is_valid_reference_name(ref_name):
            raise ValueError(f"Invalid reference name in table reference: {ref_name!r}")
        ref_hash: str | None = None
        timestamp: str | None = None
        if hash_or_ts is not None:
            if is_valid_hash_or_relative_spec(hash_or_ts):
                ref_hash = hash_or_ts
            else:
                timestamp = hash_or_ts
        return cls(name=table_name, reference=ref_name, hash=ref_hash, timestamp=timestamp)

    def __str__(self) -> str:
        if self.has_reference or self.has_hash or self.has_timestamp:
            suffix = ""
            if self.has_reference:
                suffix += f"@{self.reference}"
            if self.has_hash:
                suffix += f"#{self.hash}"
            elif self.has_timestamp:
                suffix += f"#{self.timestamp}"
            return f"`{self.name}{suffix}`"
        return self.name
