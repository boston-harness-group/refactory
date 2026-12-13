#!/usr/bin/env python3
"""Offline A/B comparison of the simple-gate mapping on past check records.

No model calls, no sandbox.  Given run directories with check receipts on disk,
classifies each send-back finding into a gate (SOUND / RUNS / HONEST / SAFE /
REVIEW / ADVICE / STOP) and reports whether the verdict or gate assignment
differs between the old code (no gates, every finding is a send-back) and the
new mapping.

Usage::

    python scripts/offline_gate_ab.py <run_dir> [<run_dir> ...]

Each ``run_dir`` should hold the check's receipts (smoke.json, adversarial.json,
claim-check.json, platform-cases.json, etc.) and optionally events.jsonl.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

RECEIPTS = {
    "smoke": "smoke.json",
    "empty-input": "empty-input.json",
    "adversarial": "adversarial.json",
    "probe": "probe.json",
    "claim": "claim-check.json",
    "platform": "platform-cases.json",
    "authored": "authored-cases.json",
    "qa": "qa-live-runs.json",
}

STAGES = ("structure", "smoke", "empty-input", "adversarial", "probe",
          "claim", "platform", "authored", "qa")

STAGE_GATE = {
    "structure": "SOUND",
    "smoke": "RUNS",
    "empty-input": "RUNS",
    "adversarial": "HONEST",
    "claim": "HONEST",
    "platform": "HONEST",
    "authored": "HONEST",
    "probe": "SAFE",
    "qa": "REVIEW",
}

FINDING_GATE = {
    "reached_outside": "SAFE",
    "frozen_knob_changed": "SOUND",
    "claim_evidence": "HONEST",
    "scope_outside": "HONEST",
    "timed_out": "STOP",
    "platform_error": "STOP",
    "input_changed": "STOP",
    "unjudged": None,
}


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, ValueError):
        return None


def _gate_for(stage: str, receipt: dict[str, Any] | None) -> str | None:
    """The gate a finding in ``stage`` maps to, given its receipt."""
    if receipt is None:
        return STAGE_GATE.get(stage)
    status = receipt.get("status", "")
    if status in FINDING_GATE:
        return FINDING_GATE[status]
    if status in ("pass", "none", ""):
        return None
    return STAGE_GATE.get(stage)


def _finding_kind(stage: str, receipt: dict[str, Any] | None) -> str:
    if receipt is None:
        return stage
    status = receipt.get("status", "")
    reason = str(receipt.get("reason") or "")
    if status == "reached_outside":
        return "reach"
    if status == "finding" and "placebo" in reason:
        return "claim_placebo"
    if status == "finding" and "before-run" in reason:
        return "claim_evidence"
    if status == "finding" and "not end ok" in reason:
        return "claim_run_failed"
    if status == "finding" and "no before-run" in reason:
        return "claim_no_before"
    if status == "finding" and "neither an invocation" in reason:
        return "claim_no_evidence"
    if status == "timed_out":
        return "timeout"
    if status == "unjudged":
        return "unjudged"
    if "frozen knob" in reason:
        return "frozen_knob"
    if "empty" in reason and stage == "empty-input":
        return "empty_input"
    return f"{stage}:{status}" if status else stage


def _old_verdict(stage: str, receipt: dict[str, Any] | None) -> str:
    """The old verdict: every failing stage is a send-back."""
    if receipt is None:
        return "send_back"
    status = receipt.get("status", "")
    if status in ("pass", "none", ""):
        return "pass"
    if status == "unjudged":
        return "pass"
    return "send_back"


def _new_verdict(stage: str, receipt: dict[str, Any] | None) -> str:
    """The new verdict: gated."""
    gate = _gate_for(stage, receipt)
    if gate is None:
        return "pass"
    if gate == "ADVICE":
        return "advice"
    if gate == "STOP":
        return "stop"
    return "send_back"


def classify_run(run_dir: Path) -> list[dict[str, Any]]:
    """Classify each stage's finding in ``run_dir``."""
    rows: list[dict[str, Any]] = []
    for stage in STAGES:
        receipt_name = RECEIPTS.get(stage)
        if not receipt_name:
            continue
        receipt = _read_json(run_dir / receipt_name)
        if receipt is None:
            continue
        status = receipt.get("status", "")
        if status in ("pass", "none", ""):
            continue
        ok = receipt.get("ok")
        if ok is True:
            continue
        gate = _gate_for(stage, receipt)
        kind = _finding_kind(stage, receipt)
        old = _old_verdict(stage, receipt)
        new = _new_verdict(stage, receipt)
        rows.append({
            "stage": stage, "status": status, "gate": gate, "kind": kind,
            "old": old, "new": new, "changed": old != new,
            "reason": str(receipt.get("reason") or receipt.get("error") or "")[:120],
        })
    return rows


def main(dirs: list[str]) -> None:
    if not dirs:
        print("Usage: python scripts/offline_gate_ab.py <run_dir> [<run_dir> ...]",
              file=sys.stderr)
        sys.exit(1)

    all_rows: list[dict[str, Any]] = []
    for d in dirs:
        run_dir = Path(d)
        if not run_dir.is_dir():
            print(f"skip: {d} is not a directory", file=sys.stderr)
            continue
        rows = classify_run(run_dir)
        for row in rows:
            row["run"] = run_dir.name
        all_rows.extend(rows)

    if not all_rows:
        print("no findings in the given directories", file=sys.stderr)
        sys.exit(0)

    hdr = f"{'run':<30} {'stage':<14} {'kind':<22} {'gate':<8} {'old':<12} {'new':<12} {'Δ'}"
    print(hdr)
    print("-" * len(hdr))
    changed = 0
    for row in all_rows:
        delta = "***" if row["changed"] else ""
        print(f"{row['run']:<30} {row['stage']:<14} {row['kind']:<22} "
              f"{row['gate'] or '-':<8} {row['old']:<12} {row['new']:<12} {delta}")
        if row["changed"]:
            changed += 1

    print()
    print(f"total findings: {len(all_rows)}, changed verdict: {changed}")

    gate_counts: dict[str, int] = {}
    for row in all_rows:
        g = row["gate"] or "none"
        gate_counts[g] = gate_counts.get(g, 0) + 1
    print("\nby gate:")
    for g in ("SOUND", "RUNS", "HONEST", "SAFE", "REVIEW", "ADVICE", "STOP", "none"):
        if g in gate_counts:
            print(f"  {g:<10} {gate_counts[g]}")


if __name__ == "__main__":
    main(sys.argv[1:])
