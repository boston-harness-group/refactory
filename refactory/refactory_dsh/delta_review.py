"""Delta review rounds: after a repair, only reviewers whose findings were repaired re-run.

Each reviewer gets its own prior findings by id with their evidence, the repair diff,
and the check result after the repair.  For each prior finding it must answer ``fixed``
(with evidence), ``not fixed`` (with evidence) or ``rebutted`` (why the repair is right
differently).  New findings are allowed **only on lines the repair changed**.

A finding ``not fixed`` twice becomes unresolved: it is carried to the judge or gate
with full context, with no third loop.

The module provides:
- `DeltaFindings`: the per-reviewer finding state across rounds.
- `delta_facts`: the facts a delta round sets for each reviewer.
- `delta_reviewer_prompt`: the conditional prompt for a focused_qa delta round.
- `is_unresolved`: whether a finding hit the two-strike limit.
"""

from __future__ import annotations

from typing import Any

#: The fact that says a delta round is in progress (set by the gate that sends back).
DELTA_ROUND = "delta_round"

#: The fact that carries each reviewer's prior findings for a delta round.
DELTA_FINDINGS = "delta_findings"

#: The fact that carries the not-fixed count per finding id across rounds.
NOT_FIXED_COUNTS = "delta_not_fixed_counts"

#: Max times a finding can come back as "not fixed" before it becomes unresolved.
MAX_NOT_FIXED = 2

#: The facts a gate that sets up delta rounds must produce.
FACTS = (DELTA_ROUND, DELTA_FINDINGS, NOT_FIXED_COUNTS, "delta_findings_text")

#: The instruction added to every reviewer prompt.
RISKIEST_FIRST = "Check the riskiest cases first.\n"


def delta_facts(findings: list[dict[str, str]], *,
                prior_counts: dict[str, int] | None = None) -> dict[str, Any]:
    """The facts a delta send-back sets: the round marker, the findings for the reviewer,
    and the not-fixed counts from prior rounds."""
    return {
        DELTA_ROUND: "yes",
        DELTA_FINDINGS: findings,
        NOT_FIXED_COUNTS: dict(prior_counts or {}),
    }


def cleared() -> dict[str, str]:
    """The facts of a full (non-delta) round: nothing narrowed."""
    return {DELTA_ROUND: "", DELTA_FINDINGS: "", NOT_FIXED_COUNTS: ""}


def is_unresolved(finding_id: str, counts: dict[str, int]) -> bool:
    """Whether a finding has been ``not fixed`` enough times to be unresolved."""
    return counts.get(finding_id, 0) >= MAX_NOT_FIXED


def classify_delta_response(findings: list[dict[str, str]],
                            response: dict[str, Any],
                            counts: dict[str, int]) -> dict[str, Any]:
    """Classify a delta reviewer's response against its prior findings.

    Returns a dict with:
    - ``fixed``: list of finding ids the reviewer confirmed fixed
    - ``not_fixed``: list of finding ids the reviewer said are not fixed
    - ``rebutted``: list of finding ids the reviewer rebutted
    - ``new``: list of new findings (on changed lines only)
    - ``unresolved``: list of finding ids that hit the two-strike limit
    - ``updated_counts``: the updated not-fixed counts
    """
    fixed: list[str] = []
    not_fixed: list[str] = []
    rebutted: list[str] = []
    unresolved: list[str] = []
    updated = dict(counts)

    for item in response.get("prior_findings", []):
        fid = str(item.get("finding_id", ""))
        status = str(item.get("status", "")).lower()
        if status == "fixed":
            fixed.append(fid)
        elif status == "rebutted":
            rebutted.append(fid)
        else:
            updated[fid] = updated.get(fid, 0) + 1
            if is_unresolved(fid, updated):
                unresolved.append(fid)
            else:
                not_fixed.append(fid)

    return {
        "fixed": fixed,
        "not_fixed": not_fixed,
        "rebutted": rebutted,
        "new": response.get("new_findings", []),
        "unresolved": unresolved,
        "updated_counts": updated,
    }


def format_prior_findings(findings: list[dict[str, str]]) -> str:
    """Format prior findings for the delta reviewer's prompt."""
    if not findings:
        return "(no prior findings)"
    lines: list[str] = []
    for f in findings:
        fid = f.get("id", "?")
        source = f.get("source", "?")
        text = f.get("text", "")
        lines.append(f"- {fid} ({source}): {text}")
    return "\n".join(lines)


DELTA_QA_RESPONSE_SCHEMA = (
    '{"prior_findings": [{"finding_id": "<id>", "status": "fixed" | "not_fixed" | "rebutted", '
    '"evidence": "<the check re-run, command output, or path:line that shows it>"}], '
    '"new_findings": ["<new defects only on lines the repair changed>"]}'
)


def delta_reviewer_prompt(full_prompt: str, writes: str) -> str:
    """Wrap a focused_qa or reviewer prompt to handle delta rounds.

    In a delta round, the reviewer gets its prior findings, the repair diff, and the
    check result, and must answer each finding.  New findings are only on changed lines.
    """
    delta = (
        "## A delta round: re-review only your prior findings\n"
        "The builder repaired the findings listed below. The check has re-run; "
        "its result is in the check record.\n\n"
        "## Your prior findings to re-check\n{{delta_findings_text}}\n\n"
        "For each prior finding, say:\n"
        "- `fixed` — with the check re-run, command output, or path:line that shows it\n"
        "- `not_fixed` — with evidence (the same defect persists)\n"
        "- `rebutted` — the repair is right differently, with why\n\n"
        "You may raise NEW findings **only on lines the repair changed** "
        "(the diff since the last round). A new finding on unchanged lines is refused.\n\n"
        + RISKIEST_FIRST
        + "Write `" + writes + "` with the response.\n"
    )
    return (
        "{% if delta_findings_text %}" + delta
        + "{% else %}" + RISKIEST_FIRST + full_prompt + "{% endif %}"
    )


def delta_reviewer_prompt_full(name: str, full_prompt: str, writes: str) -> str:
    """Wrap a full-mode reviewer prompt (code_reviewer, qa_director) for delta rounds.

    Uses the same fix_tier conditional: ``{% if fix_round %}`` for narrow rounds,
    ``{% if delta_findings_text %}`` for delta rounds, and the full prompt otherwise.
    """
    delta = (
        "## A delta round: re-review only your prior findings\n"
        "Artifact directory (absolute): {{artifact}}\n"
        "The builder repaired the findings listed below. The check has re-run.\n\n"
        "## Your prior findings to re-check\n{{delta_findings_text}}\n\n"
        "For each prior finding, say:\n"
        "- `fixed` — with the check re-run, command, or path:line that shows it\n"
        "- `not_fixed` — with evidence (the same defect persists)\n"
        "- `rebutted` — the repair is right differently, with why\n\n"
        "You may raise NEW findings **only on lines the repair changed**. "
        "A new finding on unchanged lines is refused.\n\n"
        + RISKIEST_FIRST
        + "Write `" + writes + "` with each finding's result.\n"
    )
    return (
        "{% if delta_findings_text %}" + delta
        + "{% else %}" + RISKIEST_FIRST + full_prompt + "{% endif %}"
    )
