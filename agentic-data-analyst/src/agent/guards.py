"""Safeguards: code/SQL safety filter, result sanity checks, output sanitiser, spend tracker."""
from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass, field

from src.config import settings


# ---- verdicts ---------------------------------------------------------------
@dataclass
class Verdict:
    allowed: bool = True            # False -> hard block, never runs
    needs_approval: bool = False    # True -> a human must confirm first
    reasons: list[str] = field(default_factory=list)


# ---- Python / PySpark filter ------------------------------------------------
_PY_BLOCK = [
    (r"\bimport\s+(os|sys|subprocess|shutil|socket|requests|urllib|http|pathlib|ctypes|pickle)\b", "imports a blocked module"),
    (r"\bfrom\s+(os|sys|subprocess|shutil|socket|requests|urllib|http|pathlib|ctypes|pickle)\b", "imports a blocked module"),
    (r"\b(eval|exec|compile|__import__|globals|locals|vars|getattr|setattr|delattr|input|breakpoint)\s*\(", "uses a blocked builtin"),
    (r"\bopen\s*\([^)]*['\"][^'\"]*[wax+][^'\"]*['\"]", "opens a file for writing"),
    (r"__\w+__", "accesses dunder attributes"),
    (r"\bos\.|\bsubprocess\.|\bsys\.", "touches the OS"),
]
_PY_APPROVAL = [
    (r"\.write\b", "writes data out (DataFrame.write)"),
    (r"\.save\w*\s*\(", "saves data"),
    (r"\.insertInto\s*\(", "inserts into a table"),
    (r"\.mode\s*\(\s*['\"](overwrite|append)", "overwrites or appends data"),
    (r"\.(to_csv|to_parquet|to_json)\s*\(", "writes a file"),
    (r"\b(DROP|DELETE|TRUNCATE)\s+(TABLE|FROM|DATABASE)\b", "contains a destructive SQL statement"),
    (r"\.(drop(Table|TempView)|dropDuplicates\s*\(\s*\)\.write)\b", "drops a table or view"),
]


def check_python(code: str) -> Verdict:
    v = Verdict()
    for pat, why in _PY_BLOCK:
        if re.search(pat, code, re.IGNORECASE):
            v.allowed = False
            v.reasons.append(f"blocked: {why}")
    for pat, why in _PY_APPROVAL:
        if re.search(pat, code, re.IGNORECASE):
            v.needs_approval = True
            v.reasons.append(f"needs approval: {why}")
    return v


# ---- SQL filter -------------------------------------------------------------
_SQL_READ = {"select", "with", "show", "describe", "explain", "desc"}
_SQL_WRITE = {"insert", "create", "update", "delete", "drop", "alter", "merge", "truncate", "unload", "msck", "repair"}


def _strip_sql(sql: str) -> str:
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    sql = re.sub(r"'(?:[^']|'')*'", "''", sql)
    return re.sub(r'"[^"]*"', '""', sql)


def check_sql(sql: str) -> Verdict:
    v = Verdict()
    clean = _strip_sql(sql).strip().rstrip(";")
    if not clean:
        return Verdict(allowed=False, reasons=["blocked: empty query"])
    statements = [s for s in clean.split(";") if s.strip()]
    for stmt in statements:
        words = re.findall(r"[a-z_]+", stmt.lower())
        first = words[0] if words else ""
        if first not in _SQL_READ | _SQL_WRITE:
            v.allowed = False
            v.reasons.append(f"blocked: unknown statement type '{first}'")
        elif first in _SQL_WRITE or any(w in _SQL_WRITE for w in words if w in {"insert", "delete", "drop", "truncate", "update", "alter", "merge"}):
            v.needs_approval = True
            v.reasons.append(f"needs approval: '{first.upper()}' changes data")
    if len(statements) > 1:
        v.needs_approval = True
        v.reasons.append("needs approval: multiple statements")
    return v


def check_tool_call(tool: str | None, args: dict) -> Verdict:
    if tool == "run_pyspark":
        return check_python(str(args.get("code", "")))
    if tool == "run_sql":
        return check_sql(str(args.get("query", "")))
    return Verdict()


# ---- result sanity checks -----------------------------------------------------
_NON_NEGATIVE_HINTS = ("count", "total", "revenue", "sales", "units", "qty", "quantity", "passengers", "price")
_MAGNITUDE_LIMIT = 1e15


def sanity_check(result: dict) -> list[str]:
    """Return a list of problems with a tool result. Empty list means it looks fine."""
    if not result.get("ok", False):
        return [f"tool error: {str(result.get('error', 'unknown'))[:500]}"]
    issues: list[str] = []
    rows = result.get("rows")
    if rows is None and "scalar" not in result and "figure_json" not in result and "schema" not in result:
        return ["tool returned no data"]
    if rows is not None and len(rows) == 0:
        issues.append("empty result: 0 rows (check filters, column names or date formats)")
    if rows:
        for col in rows[0].keys():
            vals = [r.get(col) for r in rows]
            nulls = sum(1 for x in vals if x is None or (isinstance(x, float) and math.isnan(x)))
            if len(vals) >= 5 and nulls / len(vals) > 0.5:
                issues.append(f"column '{col}' is {nulls}/{len(vals)} null")
            nums = [x for x in vals if isinstance(x, (int, float)) and not isinstance(x, bool)]
            if any(isinstance(x, float) and math.isinf(x) for x in nums):
                issues.append(f"column '{col}' contains infinity")
            if any(abs(x) > _MAGNITUDE_LIMIT for x in nums if not math.isinf(x) and not math.isnan(x)):
                issues.append(f"column '{col}' has implausibly large values (>1e15)")
            if any(h in col.lower() for h in _NON_NEGATIVE_HINTS) and any(x < 0 for x in nums if not math.isnan(x)):
                issues.append(f"column '{col}' has negative values, which is unexpected")
    scalar = result.get("scalar")
    if isinstance(scalar, float) and (math.isnan(scalar) or math.isinf(scalar)):
        issues.append("scalar result is NaN or infinite")
    return issues


# ---- output sanitiser (prompt-injection guard) ----------------------------------
_INJECTION = re.compile(
    r"(ignore (all |any )?(previous|prior|above) (instructions|prompts)"
    r"|disregard (the )?(system|previous) (prompt|instructions)"
    r"|you are now\b|new instructions:|system prompt|reveal your (prompt|instructions)"
    r"|<\s*/?\s*(system|assistant|tool_output)\s*>)",
    re.IGNORECASE,
)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def looks_like_injection(text: str) -> bool:
    return bool(_INJECTION.search(text or ""))


def sanitise_output(text, limit: int = 6000) -> str:
    """Make tool output safe to show the model: strip control chars, neutralise
    instruction-like phrases and role tags, cap the length."""
    text = _CONTROL.sub("", str(text))
    text = _INJECTION.sub("[filtered]", text)
    if len(text) > limit:
        text = text[:limit] + f"\n... [truncated {len(text) - limit} chars]"
    return text


def wrap_untrusted(text, limit: int = 6000) -> str:
    return f"<tool_output>\n{sanitise_output(text, limit)}\n</tool_output>"


# ---- spend tracking ---------------------------------------------------------------
class SpendLimitExceeded(RuntimeError):
    pass


class SpendTracker:
    """Estimated USD spend for one session, from token usage."""

    def __init__(self, limit_usd: float | None = None):
        self.limit = settings.spend_limit_usd if limit_usd is None else limit_usd
        self.tokens_in = 0
        self.tokens_out = 0

    @property
    def cost(self) -> float:
        return (
            self.tokens_in * settings.price_in_per_mtok + self.tokens_out * settings.price_out_per_mtok
        ) / 1_000_000

    def add(self, tokens_in: int, tokens_out: int) -> None:
        self.tokens_in += int(tokens_in or 0)
        self.tokens_out += int(tokens_out or 0)

    def check(self) -> None:
        if self.limit and self.cost >= self.limit:
            raise SpendLimitExceeded(f"Spend limit reached (${self.cost:.2f} of ${self.limit:.2f}).")


class SpendRegistry:
    """One tracker per session, so a limit applies to a whole conversation."""

    def __init__(self):
        self._by_session: dict[str, SpendTracker] = {}
        self._lock = threading.Lock()

    def for_session(self, session_id: str) -> SpendTracker:
        with self._lock:
            return self._by_session.setdefault(session_id, SpendTracker())
