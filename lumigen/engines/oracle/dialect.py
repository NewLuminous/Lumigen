from __future__ import annotations

import re
import typing as t
from sqlglot import exp
from sqlglot.dialects.oracle import Oracle as BaseOracle

if t.TYPE_CHECKING:
    from sqlglot.generator import Generator


_TZ_OFFSET_RE = re.compile(r"[+-]\d{2}:?\d{2}$")


def _timestrtotime_sql(self: Generator, expression: exp.TimeStrToTime) -> str:
    """Render SQLGlot's TimeStrToTime using Oracle TO_TIMESTAMP / TO_TIMESTAMP_TZ."""
    value_sql = self.sql(expression, "this")
    if isinstance(expression.this, exp.Literal):
        has_fraction = "." in expression.this.name
        fmt = "YYYY-MM-DD HH24:MI:SS.FF" if has_fraction else "YYYY-MM-DD HH24:MI:SS"
    else:
        fmt = "YYYY-MM-DD HH24:MI:SS.FF"

    zone = expression.args.get("zone")
    if zone:
        if isinstance(expression.this, exp.Literal) and _TZ_OFFSET_RE.search(expression.this.name):
            return f"TO_TIMESTAMP_TZ({value_sql}, '{fmt} TZH:TZM')"
        return f"FROM_TZ(TO_TIMESTAMP({value_sql}, '{fmt}'), {self.sql(zone)})"

    return f"TO_TIMESTAMP({value_sql}, '{fmt}')"


class Oracle(BaseOracle):
    """Custom SQLGlot Oracle dialect extending BaseOracle with missing transforms."""

    class Generator(BaseOracle.Generator):
        TRANSFORMS = {
            **BaseOracle.Generator.TRANSFORMS,
            exp.TimeStrToTime: _timestrtotime_sql,
        }
