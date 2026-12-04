"""Progress-based repair budget: continue repairing while making progress, stop when stuck.

A repair round is granted while the run makes PROGRESS since the last round:
at least one id that was open in the previous round is no longer open.  New
findings alone are not progress (that is churn).  A hard safety cap (a knob)
bounds the total rounds.

STUCK means: no previously-open finding was closed, or the same finding id came
back "not fixed" twice (the two-strike rule in `delta_review`).

When a run stops without passing it ends as a DRAFT: the package and work are
kept, with a summary of what passes and what is still open.

Both full modes (design, create, edit) and fast modes (design_fast, create_fast,
edit_fast) use the same logic; each has its own cap knob.

Facts
~~~~~
- ``repair_open_findings``: the finding ids open at the end of the last round.
- ``repair_rounds_used``: how many repair rounds have been used so far.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

#: The fact recording the open finding ids after each repair round.
OPEN_FINDINGS_FACT = "repair_open_findings"

#: The fact counting repair rounds used.
ROUNDS_USED_FACT = "repair_rounds_used"

#: Default hard cap for full modes.
FULL_CAP_DEFAULT = 5

#: Default base limit for fast modes (the ``repair_attempts`` knob's default).
FAST_BASE_DEFAULT = 2

#: Maximum rounds fast modes may reach while making progress.
FAST_CAP_DEFAULT = 4


def rounds_used(facts: dict[str, Any]) -> int:
    """How many repair rounds have been used."""
    try:
        return int(facts.get(ROUNDS_USED_FACT) or 0)
    except (TypeError, ValueError):
        return 0


def _prior_findings(facts: dict[str, Any]) -> set[str]:
    raw = facts.get(OPEN_FINDINGS_FACT)
    if isinstance(raw, (list, tuple)):
        return {str(f) for f in raw}
    return set()


def has_progress(prior: set[str], current: set[str]) -> bool:
    """Whether the current set of open findings shows progress over the prior set.

    Progress means at least one id that was open in the previous round is no
    longer open.  New findings alone are not progress — that is churn.
    """
    if not prior:
        return True
    return bool(prior - current)


def record_round(ctx: Any, finding_ids: list[str]) -> None:
    """Record a repair round: its open findings and the round count."""
    ctx.set_fact(OPEN_FINDINGS_FACT, list(finding_ids))
    ctx.set_fact(ROUNDS_USED_FACT, rounds_used(ctx.facts) + 1)


def allows_repair(ctx: Any, current_findings: list[str], *,
                  cap: int) -> tuple[bool, str]:
    """Whether a repair round is allowed.

    Returns (allowed, reason).  The caller must also check the two-strike rule
    separately (``delta_review.is_unresolved``).
    """
    used = rounds_used(ctx.facts)
    if used >= cap:
        return False, f"repair cap ({cap}) reached after {used} round(s)"
    prior = _prior_findings(ctx.facts)
    current = set(current_findings)
    if prior and not has_progress(prior, current):
        return False, (f"no progress: the same {len(current)} finding(s) remain open "
                       f"after {used} round(s)")
    return True, ""


_PYTEST_NODE = re.compile(r"[\w./-]+\.py::[\w\[\]./:-]+")

_DURATION = re.compile(r"\b\d+(\.\d+)?\s*[sm]s?\b")
_HEX_ID = re.compile(r"\b0x[0-9a-fA-F]+\b")
_TEMP_PATH = re.compile(r"(/tmp|/var/tmp|/private/tmp)[/\w._-]*")
_LINE_NUMBER = re.compile(r"(?<=:)\d+(?=:|\b)")


def _normalize_failure_line(line: str) -> str:
    """Strip volatile parts from a failure line so repeated failures match."""
    line = _DURATION.sub("", line)
    line = _HEX_ID.sub("", line)
    line = _TEMP_PATH.sub("", line)
    line = _LINE_NUMBER.sub("", line)
    return " ".join(line.split()).strip()


def content_id(text: str) -> str:
    """A short, stable id derived from a finding's text content.

    Normalises whitespace so position and formatting changes don't
    alter the id.  Used where no real finding_id exists (check-failure
    round findings, review prose).
    """
    normalised = " ".join(text.split()).strip()
    return hashlib.sha256(normalised.encode()).hexdigest()[:12]


def finding_ids_from_text(text: str, *, source: str) -> list[str]:
    """Extract stable finding ids from a check or review failure message.

    For check failures, pytest node ids (``path.py::test_name``) are used
    directly.  When there are none, the normalized first failure line
    (durations, hex ids, temp paths and line numbers stripped) gives a
    stable id.
    *source* is a short prefix (``chk``, ``rev``) so check and judge
    rounds never accidentally collide.
    """
    test_ids = sorted(set(_PYTEST_NODE.findall(text)))
    if test_ids:
        return [f"{source}:{tid}" for tid in test_ids]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return [f"{source}:{content_id(text)}"]
    normalized = _normalize_failure_line(lines[0])
    return [f"{source}:{content_id(normalized)}"]


def narrate_round(round_number: int, fixed: int, open_count: int) -> None:
    """Print one progress line for the repair round."""
    parts = []
    if fixed:
        parts.append(f"{fixed} finding(s) fixed")
    parts.append(f"{open_count} open")
    status = "continuing" if open_count else "all fixed"
    print(f"refactory: repair round {round_number}: {', '.join(parts)}; {status}")
