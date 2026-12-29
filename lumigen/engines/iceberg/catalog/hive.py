from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import threading
import typing as t
import zipfile
from urllib.parse import unquote, urlparse

from pyiceberg.catalog import (
    MANIFEST,
    MANIFEST_LIST,
    METADATA,
    PREVIOUS_METADATA,
    WAREHOUSE_LOCATION,
)
from pyiceberg.catalog.hive import HiveCatalog as BaseHiveCatalog
from pyiceberg.io import PY_IO_IMPL, FileIO, load_file_io
from pyiceberg.io.pyarrow import PyArrowFileIO
from pyiceberg.typedef import EMPTY_DICT, Identifier, Properties
from pyiceberg.utils.properties import property_as_bool

try:
    from pyiceberg.io import HDFS_HOST, HDFS_KERB_TICKET, HDFS_PORT, HDFS_USER
except ImportError:
    HDFS_HOST = "hdfs.host"
    HDFS_KERB_TICKET = "hdfs.kerberos_ticket"
    HDFS_PORT = "hdfs.port"
    HDFS_USER = "hdfs.user"

if t.TYPE_CHECKING:
    from pyarrow.fs import FileSystem
    from pyiceberg.manifest import ManifestFile


logger = logging.getLogger(__name__)
_CLASSPATH_LOCK = threading.Lock()
_BOOTSTRAPPED_CLASSPATHS: set[str] = set()
_NON_RUNTIME_JAR_SUFFIXES = ("-tests.jar", "-sources.jar", "-javadoc.jar", "-test-sources.jar")
_HADOOP_JAR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("common", re.compile(r"^hadoop-common-(\d+)(?:\.(\d+))?")),
    ("hdfs_client", re.compile(r"^hadoop-hdfs-client-(\d+)(?:\.(\d+))?")),
    ("hdfs_server", re.compile(r"^hadoop-hdfs-(\d+)(?:\.(\d+))?")),
    ("auth", re.compile(r"^hadoop-auth-(\d+)(?:\.(\d+))?")),
    ("client_api", re.compile(r"^hadoop-client-api-(\d+)(?:\.(\d+))?")),
    ("client_runtime", re.compile(r"^hadoop-client-runtime-(\d+)(?:\.(\d+))?")),
    ("legacy_client", re.compile(r"^hadoop-client-(\d+)(?:\.(\d+))?")),
)
_UNSHADED_HADOOP_ROLES = frozenset({"common", "hdfs_client", "hdfs_server"})
_DEP_JAR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("lang3", re.compile(r"^commons-lang3-\d")),
    ("lang2", re.compile(r"^commons-lang-\d")),
    ("slf4j", re.compile(r"^slf4j-api-\d")),
    ("jcl", re.compile(r"^(?:commons-logging|jcl-over-slf4j)-\d")),
    ("woodstox", re.compile(r"^woodstox-core(?:-[a-z]+)?-\d")),
    ("stax2", re.compile(r"^stax2-api-\d")),
    ("shaded_guava", re.compile(r"^hadoop-shaded-guava-\d")),
    ("guava", re.compile(r"^guava-\d")),
    ("collections3", re.compile(r"^commons-collections-\d")),
    ("collections4", re.compile(r"^commons-collections4-\d")),
    ("shaded_protobuf", re.compile(r"^hadoop-shaded-protobuf(?:_[\d_]+)?-\d")),
    ("protobuf_java", re.compile(r"^protobuf-java-\d")),
    ("config2", re.compile(r"^commons-configuration2-\d")),
    ("config1", re.compile(r"^commons-configuration-\d")),
    ("compress", re.compile(r"^commons-compress-\d")),
)
_CLASS_MARKERS: dict[str, tuple[str, ...]] = {
    "conf": ("org/apache/hadoop/conf/Configuration.class",),
    "hdfs_fs": (
        "org/apache/hadoop/hdfs/DistributedFileSystem.class",
        "org/apache/hadoop/hdfs/DFSClient.class",
    ),
    "lang3": ("org/apache/commons/lang3/exception/ExceptionUtils.class",),
    "lang2": ("org/apache/commons/lang/exception/ExceptionUtils.class",),
    "slf4j": ("org/slf4j/LoggerFactory.class",),
    "jcl": ("org/apache/commons/logging/LogFactory.class",),
    "woodstox": ("com/ctc/wstx/io/InputBootstrapper.class",),
    "stax2": ("org/codehaus/stax2/XMLStreamReader2.class",),
    "guava": ("com/google/common/base/Preconditions.class",),
    "shaded_guava": ("org/apache/hadoop/thirdparty/com/google/common/base/Preconditions.class",),
    "collections3": ("org/apache/commons/collections/map/UnmodifiableMap.class",),
    "collections4": ("org/apache/commons/collections4/map/UnmodifiableMap.class",),
    "protobuf_java": ("com/google/protobuf/Message.class",),
    "shaded_protobuf": ("org/apache/hadoop/thirdparty/protobuf/Message.class",),
    "auth": ("org/apache/hadoop/security/authentication/util/KerberosName.class",),
    "config2": ("org/apache/commons/configuration2/Configuration.class",),
    "config1": ("org/apache/commons/configuration/Configuration.class",),
    "compress": ("org/apache/commons/compress/compressors/CompressorStreamFactory.class",),
    "shaded_runtime": ("org/apache/hadoop/shaded/com/google/common/base/Preconditions.class",),
}
_HDFS_SCHEMES = frozenset({"hdfs", "viewfs"})
_HDFS_CONN_PROP_KEYS = (HDFS_HOST, HDFS_PORT, HDFS_USER, HDFS_KERB_TICKET)
_HADOOP_CONF_PREFIXES = (
    "dfs.",
    "fs.",
    "hadoop.",
    "ipc.",
    "io.",
    "ha.",
    "net.",
    "yarn.",
    "mapreduce.",
    "kms.",
)
_EXCLUDED_HADOOP_CONF_PREFIXES = (
    "fs.s3.",
    "fs.s3a.",
    "fs.s3n.",
    "fs.azure.",
    "fs.abfs.",
    "fs.abfss.",
    "fs.wasb.",
    "fs.wasbs.",
    "fs.gs.",
    "fs.oss.",
    "fs.cosn.",
    "fs.obs.",
    "fs.tos.",
    "io.manifest.",
)
HADOOP_PYARROW_FILE_IO = f"{__name__}.HadoopPyArrowFileIO"


def _min_idx(current: int | None, candidate: int) -> int:
    return candidate if current is None else min(current, candidate)


def _match_hadoop_jar(filename: str) -> tuple[str, tuple[int, int]] | None:
    """Returns `(role, (major, minor))` for a runtime Hadoop JAR filename, or None."""
    name = filename.lower()
    if not name.endswith(".jar") or name.endswith(_NON_RUNTIME_JAR_SUFFIXES):
        return None
    for role, pattern in _HADOOP_JAR_PATTERNS:
        if m := pattern.match(name):
            return role, (int(m.group(1)), int(m.group(2) or 0))
    return None


def _is_valid_zip(full_path: str) -> bool:
    try:
        return zipfile.is_zipfile(full_path)
    except OSError:
        return False


def _iter_classpath_entries(classpath: str, *, include_dirs: bool = False) -> t.Iterator[tuple[int, str, str]]:
    """Yields `(entry_idx, kind, path)` for JARs (and optionally directories) on `classpath`."""
    for entry_idx, entry in enumerate(classpath.split(os.pathsep)):
        if not entry:
            continue
        if entry == "*" or entry.endswith("/*") or entry.endswith("\\*"):
            dir_path = "." if entry == "*" else entry[:-1]
            try:
                if not os.path.isdir(dir_path):
                    continue
                for filename in os.listdir(dir_path):
                    full_path = os.path.join(dir_path, filename)
                    if filename.lower().endswith(".jar") and os.path.isfile(full_path):
                        yield entry_idx, "jar", full_path
            except OSError:
                continue
        elif entry.lower().endswith(".jar") and os.path.isfile(entry):
            yield entry_idx, "jar", entry
        elif include_dirs and os.path.isdir(entry):
            yield entry_idx, "dir", entry


def _collect_class_tags(has_entry: t.Callable[[str], bool], found: set[str]) -> None:
    for tag, classes in _CLASS_MARKERS.items():
        if tag not in found and any(has_entry(cls) for cls in classes):
            found.add(tag)


def _has_unshaded_3_deps(found: set[str], is_33plus: bool) -> bool:
    has_guava = "shaded_guava" in found if is_33plus else ("guava" in found or "shaded_guava" in found)
    has_protobuf = (
        {"protobuf_java", "shaded_protobuf"} <= found if is_33plus else "protobuf_java" in found
    )
    has_collections = "collections3" in found or "collections4" in found
    return (
        {"woodstox", "stax2", "config2", "compress"} <= found
        and has_guava
        and has_protobuf
        and has_collections
    )


def _has_unshaded_2_deps(found: set[str]) -> bool:
    return {"guava", "collections3", "protobuf_java", "config1"} <= found


def _shaded_api_unshadowed(first_client_api_3_idx: int | None, first_unshaded_idx: int | None) -> bool:
    return first_client_api_3_idx is not None and (
        first_unshaded_idx is None or first_client_api_3_idx < first_unshaded_idx
    )


def _classpath_has_hadoop_jars(classpath: str) -> bool:
    """Returns True if `classpath` references valid runtime Hadoop common/HDFS and required dep JARs."""
    versions: dict[str, set[tuple[int, int]]] = {role: set() for role, _ in _HADOOP_JAR_PATTERNS}
    found: set[str] = set()
    first_client_api_3_idx: int | None = None
    first_unshaded_idx: int | None = None

    for entry_idx, _, jar_path in _iter_classpath_entries(classpath):
        filename = os.path.basename(jar_path)
        name = filename.lower()
        if name.endswith(_NON_RUNTIME_JAR_SUFFIXES):
            continue

        if match := _match_hadoop_jar(filename):
            role, ver = match
            if _is_valid_zip(jar_path):
                versions[role].add(ver)
                if role in _UNSHADED_HADOOP_ROLES:
                    first_unshaded_idx = _min_idx(first_unshaded_idx, entry_idx)
                elif role == "client_api" and ver[0] >= 3:
                    first_client_api_3_idx = _min_idx(first_client_api_3_idx, entry_idx)
            continue

        for tag, pattern in _DEP_JAR_PATTERNS:
            if pattern.match(name):
                if tag not in found and _is_valid_zip(jar_path):
                    found.add(tag)
                break

    has_logging = {"slf4j", "jcl"} <= found
    has_shaded_hadoop_3plus = (
        _shaded_api_unshadowed(first_client_api_3_idx, first_unshaded_idx)
        and any(v[0] >= 3 for v in versions["client_runtime"])
        and "lang3" in found
        and has_logging
    )
    is_33plus = any(v >= (3, 3) for v in (*versions["common"], *versions["hdfs_client"]))
    has_unshaded_hadoop_3plus = (
        any(v[0] >= 3 for v in versions["common"])
        and any(v[0] >= 3 for v in versions["hdfs_client"])
        and any(v[0] >= 3 for v in versions["auth"])
        and "lang3" in found
        and has_logging
        and _has_unshaded_3_deps(found, is_33plus)
    )
    has_any_hadoop_3plus = any(v[0] >= 3 for vers in versions.values() for v in vers)
    has_hadoop_2 = (
        any(v[0] == 2 for v in versions["common"])
        and any(v[0] == 2 for v in (*versions["hdfs_client"], *versions["hdfs_server"]))
        and any(v[0] == 2 for v in versions["auth"])
        and not has_any_hadoop_3plus
        and "lang2" in found
        and has_logging
        and _has_unshaded_2_deps(found)
    )
    return has_shaded_hadoop_3plus or has_unshaded_hadoop_3plus or has_hadoop_2


def _classpath_contains_libhdfs_classes(classpath: str) -> bool:
    """Checks JARs/directories on `classpath` for the core classes required by libhdfs."""
    found: set[str] = set()
    has_hadoop_3plus = False
    has_unshaded_common_3plus = False
    has_unshaded_hdfs_3plus = False
    has_unshaded_33plus = False
    has_unshaded_common_2 = False
    has_client_api_3plus = False
    first_client_api_3_idx: int | None = None
    first_unshaded_idx: int | None = None

    for entry_idx, kind, path in _iter_classpath_entries(classpath, include_dirs=True):
        if kind == "dir":
            _collect_class_tags(lambda cls, d=path: os.path.isfile(os.path.join(d, cls)), found)
            continue

        try:
            with zipfile.ZipFile(path, "r") as zf:
                names = set(zf.namelist())
        except (OSError, zipfile.BadZipFile):
            continue

        _collect_class_tags(names.__contains__, found)
        if match := _match_hadoop_jar(os.path.basename(path)):
            role, ver = match
            if ver[0] >= 3:
                has_hadoop_3plus = True
            if role in _UNSHADED_HADOOP_ROLES:
                first_unshaded_idx = _min_idx(first_unshaded_idx, entry_idx)
            if role == "common":
                if ver[0] >= 3:
                    has_unshaded_common_3plus = True
                    has_unshaded_33plus = has_unshaded_33plus or ver >= (3, 3)
                elif ver[0] == 2:
                    has_unshaded_common_2 = True
            elif role == "hdfs_client" and ver[0] >= 3:
                has_unshaded_hdfs_3plus = True
                has_unshaded_33plus = has_unshaded_33plus or ver >= (3, 3)
            elif role == "hdfs_server" and ver[0] >= 3:
                has_unshaded_hdfs_3plus = True
            elif role == "client_api" and ver[0] >= 3:
                has_client_api_3plus = True
                first_client_api_3_idx = _min_idx(first_client_api_3_idx, entry_idx)

    has_required_lang = "lang3" in found or ("lang2" in found and not has_hadoop_3plus)
    has_required_logging = {"slf4j", "jcl"} <= found
    has_shaded_runtime = "shaded_runtime" in found
    has_valid_shaded_3plus = (
        has_client_api_3plus
        and has_shaded_runtime
        and _shaded_api_unshadowed(first_client_api_3_idx, first_unshaded_idx)
    )
    if has_valid_shaded_3plus:
        has_required_runtime = True
    elif has_client_api_3plus and not has_shaded_runtime:
        has_required_runtime = (
            has_unshaded_common_3plus and "auth" in found and _has_unshaded_3_deps(found, has_unshaded_33plus)
        )
    elif has_unshaded_common_3plus or has_unshaded_hdfs_3plus:
        has_required_runtime = (
            has_unshaded_common_3plus and "auth" in found and _has_unshaded_3_deps(found, has_unshaded_33plus)
        )
    elif has_unshaded_common_2:
        has_required_runtime = (not has_hadoop_3plus) and "auth" in found and _has_unshaded_2_deps(found)
    else:
        has_required_runtime = True

    return {"conf", "hdfs_fs"} <= found and has_required_lang and has_required_logging and has_required_runtime


def _is_jar_or_wildcard_entry(entry: str) -> bool:
    return entry == "*" or entry.endswith("/*") or entry.endswith("\\*") or entry.lower().endswith(".jar")


def _classpath_is_cacheable(classpath: str) -> bool:
    """Returns True only when every non-empty classpath entry is an absolute path."""
    entries = [e for e in classpath.split(os.pathsep) if e]
    return bool(entries) and all(os.path.isabs(e) for e in entries)


def _find_hadoop_bin() -> str | None:
    if hadoop_bin := shutil.which("hadoop"):
        return hadoop_bin
    hadoop_home = os.environ.get("HADOOP_HOME", "").strip()
    if hadoop_home:
        candidate = os.path.join(hadoop_home, "bin", "hadoop")
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _normalize_cp_entry(entry: str) -> str:
    stripped = entry.strip()
    return entry if stripped != entry and os.path.exists(entry) else stripped


def _dedupe_entries(entries: t.Iterable[str]) -> list[str]:
    return list(dict.fromkeys(entries))


def _is_valid_classpath(cp: str) -> bool:
    return bool(cp) and (_classpath_has_hadoop_jars(cp) or _classpath_contains_libhdfs_classes(cp))


def _fallback_validate_existing_classpath(raw_cp: str | None) -> None:
    """Prevents libhdfs from aborting the process with SIGABRT on an empty or incomplete CLASSPATH."""
    if raw_cp is None:
        return
    if raw_cp.strip() and _classpath_contains_libhdfs_classes(raw_cp):
        if _classpath_is_cacheable(raw_cp):
            _BOOTSTRAPPED_CLASSPATHS.add(raw_cp)
        return
    raise OSError(
        "HDFS connection failed: CLASSPATH does not contain required Hadoop runtime JARs "
        "and `hadoop classpath --glob` is unavailable."
    )


def _ensure_hadoop_classpath() -> None:
    """Ensures Hadoop common/HDFS JARs are on CLASSPATH before libhdfs initializes the JVM.

    Leaves CLASSPATH untouched when it already contains Hadoop JARs or a valid shaded uber-JAR.
    When CLASSPATH is unset, empty, or lacks Hadoop JARs, merges `hadoop classpath --glob`
    (keeping existing conf/directory entries first, then Hadoop runtime entries, then compatible
    pre-existing JAR/wildcard entries, deduplicated) and validates the result before exporting it
    to avoid libhdfs JVM segfaults.
    """
    raw_cp = os.environ.get("CLASSPATH")
    has_nonblank_cp = bool(raw_cp and raw_cp.strip())
    if has_nonblank_cp and (raw_cp in _BOOTSTRAPPED_CLASSPATHS or _classpath_has_hadoop_jars(raw_cp)):
        return

    with _CLASSPATH_LOCK:
        raw_cp = os.environ.get("CLASSPATH")
        has_nonblank_cp = bool(raw_cp and raw_cp.strip())
        if has_nonblank_cp and (raw_cp in _BOOTSTRAPPED_CLASSPATHS or _classpath_has_hadoop_jars(raw_cp)):
            return
        if has_nonblank_cp and _classpath_contains_libhdfs_classes(raw_cp):
            if _classpath_is_cacheable(raw_cp):
                _BOOTSTRAPPED_CLASSPATHS.add(raw_cp)
            return

        hadoop_bin = _find_hadoop_bin()
        if not hadoop_bin:
            _fallback_validate_existing_classpath(raw_cp)
            return

        try:
            output = subprocess.check_output(
                [hadoop_bin, "classpath", "--glob"],
                text=True,
                timeout=15,
                stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            _fallback_validate_existing_classpath(raw_cp)
            return

        lines = [line.strip() for line in output.splitlines() if line.strip()]
        hadoop_cp = lines[-1] if lines else ""
        if not hadoop_cp:
            _fallback_validate_existing_classpath(raw_cp)
            return

        existing_entries = (
            [_normalize_cp_entry(e) for e in raw_cp.split(os.pathsep) if e.strip()] if has_nonblank_cp else []
        )
        existing_conf_entries = [e for e in existing_entries if not _is_jar_or_wildcard_entry(e)]
        existing_jar_entries = [e for e in existing_entries if _is_jar_or_wildcard_entry(e)]
        hadoop_entries = [_normalize_cp_entry(e) for e in hadoop_cp.split(os.pathsep) if e.strip()]

        base_entries = _dedupe_entries((*existing_conf_entries, *hadoop_entries))
        if not _is_valid_classpath(os.pathsep.join(base_entries)):
            raise OSError(
                "HDFS connection failed: `hadoop classpath --glob` did not return required Hadoop runtime JARs."
            )

        merged_entries = _dedupe_entries((*base_entries, *existing_jar_entries))
        merged_cp = os.pathsep.join(merged_entries)
        if _is_valid_classpath(merged_cp):
            new_cp = merged_cp
        else:
            kept_entries = list(base_entries)
            kept_set = set(kept_entries)
            for entry in existing_jar_entries:
                if entry in kept_set:
                    continue
                if _is_valid_classpath(os.pathsep.join((*kept_entries, entry))):
                    kept_entries.append(entry)
                    kept_set.add(entry)
            new_cp = os.pathsep.join(kept_entries)

        os.environ["CLASSPATH"] = new_cp
        if _classpath_is_cacheable(new_cp):
            _BOOTSTRAPPED_CLASSPATHS.add(new_cp)


def _clean_optional_str(val: t.Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, str):
        return val.strip() or None
    return str(val)


def _parse_hdfs_authority(authority: str) -> tuple[str | None, str, int | None]:
    """Parses `[user[:pass]@]host[:port]` without lowercasing case-sensitive host names."""
    user: str | None = None
    hostport = authority
    if "@" in authority:
        userinfo, hostport = authority.rsplit("@", 1)
        if raw_user := userinfo.split(":", 1)[0]:
            user = unquote(raw_user)

    port: int | None = None
    if hostport.startswith("[") and "]" in hostport:
        end_bracket = hostport.index("]")
        host_part = hostport[: end_bracket + 1]
        rest = hostport[end_bracket + 1 :]
        if rest.startswith(":") and rest[1:]:
            port = int(rest[1:])
    elif hostport.count(":") == 1:
        host_part, port_str = hostport.rsplit(":", 1)
        port = int(port_str) if port_str else None
    else:
        host_part = hostport

    return user, host_part, port


def _parse_hdfs_netloc(netloc: str) -> tuple[str | None, str, int]:
    """Parses `[user[:pass]@]host[:port]` without lowercasing case-sensitive host names."""
    user, host_part, parsed_port = _parse_hdfs_authority(netloc)
    return user, host_part, parsed_port or 0


def _location_scheme(location: t.Any) -> str:
    if isinstance(location, str) and location.strip():
        return urlparse(location.strip()).scheme.lower()
    return ""


def _is_hdfs_location(location: t.Any) -> bool:
    return _location_scheme(location) in _HDFS_SCHEMES


def _normalize_explicit_io_impl(properties: dict[str, t.Any]) -> bool:
    """Strips an explicit `py-io-impl`, or pops None/blank values; returns True if explicit."""
    raw_io_impl = properties.get(PY_IO_IMPL)
    if raw_io_impl is None:
        properties.pop(PY_IO_IMPL, None)
        return False
    if isinstance(raw_io_impl, str):
        stripped = raw_io_impl.strip()
        if not stripped:
            properties.pop(PY_IO_IMPL, None)
            return False
        properties[PY_IO_IMPL] = stripped
    return True


def _extract_hadoop_extra_conf(properties: t.Mapping[str, t.Any]) -> dict[str, str]:
    """Extracts scalar Hadoop/HDFS properties for in-memory `HadoopFileSystem(extra_conf=...)`."""
    extra_conf: dict[str, str] = {}
    for key, val in properties.items():
        if not isinstance(key, str) or val is None:
            continue
        if key.startswith(_EXCLUDED_HADOOP_CONF_PREFIXES) or not key.startswith(_HADOOP_CONF_PREFIXES):
            continue
        if isinstance(val, (dict, list, tuple, set)):
            continue
        extra_conf[key] = ("true" if val else "false") if isinstance(val, bool) else str(val)
    return extra_conf


def _has_hdfs_properties(properties: t.Mapping[str, t.Any]) -> bool:
    return bool(_extract_hadoop_extra_conf(properties)) or any(
        _clean_optional_str(properties.get(k)) is not None for k in _HDFS_CONN_PROP_KEYS
    )


def _bracket_ipv6(host_part: str) -> str:
    return f"[{host_part}]" if ":" in host_part and not host_part.startswith("[") else host_part


def _default_host_for_scheme(scheme: str) -> str:
    return "viewfs://default" if scheme == "viewfs" else "default"


def _empty_authority_host_for_scheme(scheme: str, extra_conf: t.Mapping[str, str]) -> str:
    if scheme == "viewfs" and _location_scheme(extra_conf.get("fs.defaultFS")) != "viewfs":
        return "viewfs://default"
    return "default"


def _resolve_hdfs_host(
    scheme: str,
    host_part: str,
    extra_conf: t.Mapping[str, str],
    *,
    allow_bare_hdfs: bool = False,
) -> str:
    if not host_part:
        return _empty_authority_host_for_scheme(scheme, extra_conf)
    if host_part.lower() == "default":
        return _default_host_for_scheme(scheme)
    bracketed = _bracket_ipv6(host_part)
    if allow_bare_hdfs and scheme == "hdfs":
        return bracketed
    return f"{scheme}://{bracketed}"


def delete_files(io: FileIO, files_to_delete: set[str], file_type: str) -> None:
    """Deletes files, logging warnings instead of aborting cleanup on any deletion error."""
    for file in files_to_delete:
        try:
            io.delete(file)
        except Exception:
            logger.warning(
                "Failed to delete %s file %s",
                file_type,
                file,
                exc_info=logger.isEnabledFor(logging.DEBUG),
            )


def _delete_data_files_safely(
    io: FileIO, manifests_to_delete: list[ManifestFile], identifier: str | Identifier
) -> None:
    """Deletes data files referenced by manifests in a single pass with cross-manifest deduplication."""
    deleted_files: set[str] = set()
    for manifest in manifests_to_delete:
        try:
            entries = manifest.fetch_manifest_entry(io, discard_deleted=False)
        except Exception:
            logger.warning(
                "Failed to read manifest while purging data files for %s: %s",
                identifier,
                manifest.manifest_path,
                exc_info=logger.isEnabledFor(logging.DEBUG),
            )
            continue
        for entry in entries:
            path = entry.data_file.file_path
            if path in deleted_files:
                continue
            deleted_files.add(path)
            try:
                io.delete(path)
            except Exception:
                logger.warning(
                    "Failed to delete data file %s",
                    path,
                    exc_info=logger.isEnabledFor(logging.DEBUG),
                )


class HadoopPyArrowFileIO(PyArrowFileIO):
    """PyArrowFileIO subclass passing per-catalog Hadoop config via `extra_conf` in memory."""

    def _initialize_hdfs_fs(self, scheme: str, netloc: str | None) -> FileSystem:
        from pyarrow.fs import HadoopFileSystem

        scheme = scheme.lower()
        _ensure_hadoop_classpath()
        extra_conf = _extract_hadoop_extra_conf(self.properties)
        hdfs_kwargs: dict[str, t.Any] = {}

        prop_host = _clean_optional_str(self.properties.get(HDFS_HOST))
        raw_port = self.properties.get(HDFS_PORT)
        has_prop_port = raw_port is not None and not (isinstance(raw_port, str) and not raw_port.strip())
        prop_user = _clean_optional_str(self.properties.get(HDFS_USER))
        kerb_ticket = _clean_optional_str(self.properties.get(HDFS_KERB_TICKET))

        parsed_user, host_part, parsed_port = _parse_hdfs_authority(netloc) if netloc else (None, "", None)

        if host_part:
            hdfs_kwargs["host"] = _resolve_hdfs_host(scheme, host_part, extra_conf)
            hdfs_kwargs["port"] = 0 if scheme == "viewfs" else (parsed_port or 0)
            user = parsed_user or prop_user
        else:
            effective_scheme = scheme
            host_user: str | None = None
            host_port: int | None = None
            if prop_host is None:
                hdfs_kwargs["host"] = _empty_authority_host_for_scheme(scheme, extra_conf)
            elif prop_host.lower() == "default":
                hdfs_kwargs["host"] = _default_host_for_scheme(scheme)
            elif "://" in prop_host:
                prop_scheme, prop_rest = prop_host.split("://", 1)
                effective_scheme = prop_scheme.lower()
                host_user, prop_host_part, host_port = _parse_hdfs_authority(prop_rest.split("/", 1)[0])
                hdfs_kwargs["host"] = _resolve_hdfs_host(effective_scheme, prop_host_part, extra_conf)
            else:
                host_user, prop_host_part, host_port = _parse_hdfs_authority(prop_host)
                hdfs_kwargs["host"] = _resolve_hdfs_host(
                    scheme, prop_host_part, extra_conf, allow_bare_hdfs=True
                )

            if effective_scheme == "viewfs":
                hdfs_kwargs["port"] = 0
            elif parsed_port is not None:
                hdfs_kwargs["port"] = parsed_port
            elif has_prop_port:
                hdfs_kwargs["port"] = int(raw_port)
            else:
                hdfs_kwargs["port"] = host_port or 0
            user = parsed_user or host_user or prop_user

        if user:
            hdfs_kwargs["user"] = user
        if kerb_ticket:
            hdfs_kwargs["kerb_ticket"] = kerb_ticket
        if extra_conf:
            hdfs_kwargs["extra_conf"] = extra_conf

        return HadoopFileSystem(**hdfs_kwargs)


class HiveCatalog(BaseHiveCatalog):
    """PyIceberg HiveCatalog with thread-safe, in-memory per-catalog Hadoop configuration."""

    def __init__(self, name: str, **properties: str):
        self._explicit_io_impl = _normalize_explicit_io_impl(properties)
        if not self._explicit_io_impl:
            warehouse_scheme = _location_scheme(properties.get(WAREHOUSE_LOCATION))
            if warehouse_scheme in _HDFS_SCHEMES or (
                not warehouse_scheme and _has_hdfs_properties(properties)
            ):
                properties[PY_IO_IMPL] = HADOOP_PYARROW_FILE_IO

        super().__init__(name, **properties)

    def _load_file_io(self, properties: Properties = EMPTY_DICT, location: str | None = None) -> FileIO:
        cleaned_props = dict(properties)
        table_explicit_io = _normalize_explicit_io_impl(cleaned_props)
        merged = {**self.properties, **cleaned_props}

        if self._explicit_io_impl or table_explicit_io:
            _normalize_explicit_io_impl(merged)
        elif _is_hdfs_location(location or merged.get(WAREHOUSE_LOCATION)):
            merged[PY_IO_IMPL] = HADOOP_PYARROW_FILE_IO
        else:
            merged.pop(PY_IO_IMPL, None)

        file_io = load_file_io(merged, location)
        if not self._explicit_io_impl and not table_explicit_io and type(file_io) is PyArrowFileIO:
            return HadoopPyArrowFileIO(file_io.properties)
        return file_io

    def purge_table(self, identifier: str | Identifier) -> None:
        table = self.load_table(identifier)
        metadata = table.metadata
        if not property_as_bool(metadata.properties, "gc.enabled", True):
            self.drop_table(identifier)
            logger.warning(
                "Skipping file deletion while purging %s because gc.enabled is false",
                identifier,
            )
            return

        io = self._load_file_io(metadata.properties, table.metadata_location)
        manifest_lists_to_delete: set[str] = set()
        manifests_by_path: dict[str, ManifestFile] = {}
        for snapshot in metadata.snapshots:
            if not snapshot.manifest_list:
                continue
            manifest_lists_to_delete.add(snapshot.manifest_list)
            try:
                for manifest in snapshot.manifests(io):
                    manifests_by_path.setdefault(manifest.manifest_path, manifest)
            except FileNotFoundError:
                logger.warning(
                    "Manifest list not found while purging %s: %s",
                    identifier,
                    snapshot.manifest_list,
                )
            except OSError:
                raise
            except Exception:
                logger.warning(
                    "Failed to parse manifest list while purging %s: %s",
                    identifier,
                    snapshot.manifest_list,
                    exc_info=logger.isEnabledFor(logging.DEBUG),
                )

        self.drop_table(identifier)

        prev_metadata_files = {log.metadata_file for log in metadata.metadata_log if log.metadata_file}
        stats_files = {
            s.statistics_path
            for s in (getattr(metadata, "statistics", None) or ())
            if getattr(s, "statistics_path", None)
        }
        partition_stats_files = {
            s.statistics_path
            for s in (getattr(metadata, "partition_statistics", None) or ())
            if getattr(s, "statistics_path", None)
        }

        _delete_data_files_safely(io, list(manifests_by_path.values()), identifier)
        delete_files(io, set(manifests_by_path), MANIFEST)
        delete_files(io, manifest_lists_to_delete, MANIFEST_LIST)
        if stats_files:
            delete_files(io, stats_files, "statistics")
        if partition_stats_files:
            delete_files(io, partition_stats_files, "partition statistics")
        delete_files(io, prev_metadata_files, PREVIOUS_METADATA)
        delete_files(io, {table.metadata_location}, METADATA)
