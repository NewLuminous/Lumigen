import os
import re
from pathlib import Path

def coalesce(*arg):
    for el in arg:
        if el is not None:
            return el
    return None

def get_system_timezone() -> str:
    def _clean(val: str) -> str:
        cleaned = val.strip().lstrip(":").strip()
        if "zoneinfo/" in cleaned:
            cleaned = cleaned.split("zoneinfo/")[-1]
        cleaned = cleaned.strip().lstrip("/")
        for prefix in ("posix/", "right/"):
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix):]
                break
        return cleaned.strip().lstrip("/")

    # Use TZ if already set in environment
    if tz := os.getenv("TZ"):
        cleaned = _clean(tz)
        if cleaned:
            return cleaned

    # Check /etc/timezone (Debian / Ubuntu)
    tz_file = Path("/etc/timezone")
    if tz_file.is_file():
        try:
            content = _clean(tz_file.read_text())
            if content:
                return content
        except Exception:
            pass

    # Check /etc/localtime symlink (RHEL / CentOS / Arch / systemd)
    localtime = Path("/etc/localtime")
    if localtime.is_symlink():
        try:
            target = os.readlink(localtime)
            if "zoneinfo/" in target:
                cleaned = _clean(target.split("zoneinfo/")[-1])
                if cleaned:
                    return cleaned
        except Exception:
            pass

    # Check /etc/sysconfig/clock (Older RHEL / CentOS)
    clock_file = Path("/etc/sysconfig/clock")
    if clock_file.is_file():
        try:
            for match in re.finditer(
                r'^\s*ZONE\s*=\s*(?:"([^"\n]*)"|\'([^\'\n]*)\'|([^#\n]+))',
                clock_file.read_text(),
                re.MULTILINE,
            ):
                raw_zone = next(g for g in match.groups() if g is not None)
                cleaned = _clean(raw_zone)
                if cleaned:
                    return cleaned
        except Exception:
            pass

    # Use tzlocal (Cross-platform / Windows / macOS / Binary tzfiles)
    try:
        import tzlocal
        if tz_name := tzlocal.get_localzone_name():
            cleaned = _clean(tz_name)
            if cleaned:
                return cleaned
    except Exception:
        pass

    return "UTC"