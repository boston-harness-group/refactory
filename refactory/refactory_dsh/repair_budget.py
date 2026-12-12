"""Progress-based repair budget: continue repairing while making progress, stop when stuck.

A repair round is granted while the run makes PROGRESS since the last round:
at least one id that was open in the previous round is no longer open.  New
findings alone are not progress (that is churn).  A hard safety cap (a knob)
bounds the total rounds.

STUCK means: no previously-open finding was closed, or the same finding id came
back "not fixed" twice (the two-strike rule in `delta_review`).

When a run stops without passing it ends as a DRAFT: the package and work are
kept, with a summary of what passes and what is still open.

The authoring modes (design, create, edit) use the same logic; each has its own cap knob.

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


def rounds_used(facts: dict[str, Any]) -> int:
    """How many repair rounds have been used."""
    try:
        return int(facts.get(ROUNDS_USED_FACT) or 0)
    except (TypeError, ValueError):
        return 0


def _source_of(finding_id: str) -> str:
    return finding_id.split(":")[0] if ":" in finding_id else ""


def _prior_findings(facts: dict[str, Any], source: str | None = None) -> set[str]:
    raw = facts.get(OPEN_FINDINGS_FACT)
    if isinstance(raw, dict):
        if source is not None:
            return {str(f) for f in raw.get(source, [])}
        return {str(f) for ids in raw.values() for f in ids}
    if isinstance(raw, (list, tuple)):
        ids = {str(f) for f in raw}
        if source is not None:
            return {f for f in ids if _source_of(f) == source}
        return ids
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
    """Record a repair round: its open findings and the round count.

    Findings are stored per-source so a check round's ids only close against
    the last check round, and a judge round only against the last judge round.
    """
    prior_raw = ctx.facts.get(OPEN_FINDINGS_FACT)
    by_source: dict[str, list[str]] = {}
    if isinstance(prior_raw, dict):
        by_source = dict(prior_raw)
    for fid in finding_ids:
        src = _source_of(fid)
        by_source.setdefault(src, [])
        if fid not in by_source[src]:
            by_source[src].append(fid)
    sources_this_round = {_source_of(fid) for fid in finding_ids}
    for src in sources_this_round:
        by_source[src] = [fid for fid in finding_ids if _source_of(fid) == src]
    ctx.set_fact(OPEN_FINDINGS_FACT, by_source)
    ctx.set_fact(ROUNDS_USED_FACT, rounds_used(ctx.facts) + 1)


def allows_repair(ctx: Any, current_findings: list[str], *,
                  cap: int) -> tuple[bool, str]:
    """Whether a repair round is allowed.

    Returns (allowed, reason).  Progress is checked per-source: a check
    round's ids compare only with the last check round's ids.  The caller
    must also check the two-strike rule separately
    (``delta_review.is_unresolved``).
    """
    used = rounds_used(ctx.facts)
    if used >= cap:
        return False, f"repair cap ({cap}) reached after {used} round(s)"
    sources = {_source_of(fid) for fid in current_findings}
    for src in sources:
        prior = _prior_findings(ctx.facts, source=src)
        current = {fid for fid in current_findings if _source_of(fid) == src}
        if prior and not has_progress(prior, current):
            return False, (f"no progress: the same {len(current)} finding(s) remain open "
                           f"after {used} round(s)")
    return True, ""


_PYTEST_NODE = re.compile(r"[\w./-]+\.py::[\w\[\]./:-]+")

#: An adversarial case name in a verdict: ``the case 'name'``.
_ADV_CASE = re.compile(r"the case '([^']+)'")

_DURATION = re.compile(r"\b\d+(\.\d+)?\s*[sm]s?\b")
_HEX_ID = re.compile(r"\b0x[0-9a-fA-F]+\b")
_TEMP_PATH = re.compile(r"(/tmp|/var/tmp|/private/tmp)[/\w._-]*")
_LINE_NUMBER = re.compile(r"(?<=:)\d+(?=:|\b)")

_BOILERPLATE = re.compile(
    r"^(the package check found |[=-]{3,}|\d+ (failed|passed|error)|"
    r"short test summary|FAILURES?$|={5,} )",
    re.IGNORECASE,
)


def _normalize_failure_line(line: str) -> str:
    """Strip volatile parts from a failure line so repeated failures match."""
    line = _DURATION.sub("", line)
    line = _HEX_ID.sub("", line)
    line = _TEMP_PATH.sub("", line)
    line = _LINE_NUMBER.sub("", line)
    return " ".join(line.split()).strip()


def _is_boilerplate(line: str) -> bool:
    return bool(_BOILERPLATE.match(line))


def content_id(text: str) -> str:
    """A short, stable id derived from a finding's text content.

    Normalises whitespace so position and formatting changes don't
    alter the id.  Used where no real finding_id exists (check-failure
    round findings, review prose).
    """
    normalised = " ".join(text.split()).strip()
    return hashlib.sha256(normalised.encode()).hexdigest()[:12]


#: One finding of a package-check send-back that lists several
#: (`package_check.findings_text`): its number and own text, up to its evidence line.
LISTED = re.compile(r"^\d+\. (.+?)\n {3}evidence: [^\n]*$", re.DOTALL | re.MULTILINE)


def finding_ids_from_text(text: str, *, source: str) -> list[str]:
    """Extract stable finding ids from a check or review failure message.

    A package-check send-back that lists several findings (`LISTED`) gives each
    finding the ids its own text gives when it is told alone, so fixing one of two shows
    progress, fixing none shows none, and a finding keeps its ids from round to round
    whatever is listed beside it.

    For adversarial case findings, the case name (``the case 'name'``) is
    used directly — one id per case — so fixing one of two cases shows
    progress.  For check failures, pytest node ids
    (``path.py::test_name``) are used.  When there are neither, each
    distinct normalized non-boilerplate line gives a stable id.

    *source* is a short prefix (``chk``, ``rev``) so check and judge
    rounds never accidentally collide.
    """
    listed = LISTED.findall(text)
    if listed:
        return sorted({found for own in listed
                       for found in finding_ids_from_text(own, source=source)})
    adv_cases = sorted(set(_ADV_CASE.findall(text)))
    if adv_cases and "adversarial case check" in text:
        return [f"{source}:adv:{name}" for name in adv_cases]
    test_ids = sorted(set(_PYTEST_NODE.findall(text)))
    if test_ids:
        return [f"{source}:{tid}" for tid in test_ids]
    seen: set[str] = set()
    ids: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or _is_boilerplate(line):
            continue
        normalized = _normalize_failure_line(line)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        ids.append(f"{source}:{content_id(normalized)}")
    if not ids:
        return [f"{source}:{content_id(text)}"]
    return sorted(ids)


def narrate_round(round_number: int, fixed: int, open_count: int) -> None:
    """Print one progress line for the repair round."""
    parts = []
    if fixed:
        parts.append(f"{fixed} finding(s) fixed")
    parts.append(f"{open_count} open")
    status = "continuing" if open_count else "all fixed"
    print(f"refactory: repair round {round_number}: {', '.join(parts)}; {status}")
