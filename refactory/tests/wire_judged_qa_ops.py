"""Stub ops for the wire_judged_qa end-to-end test.

These mimic the shape of the real ops and gates (same return values and written
files) but do no real work, so the walker can run a toy graph that exercises
the subgraph's wiring: the two judges in parallel, a read gate in each branch, and
one gate after them (C52).

Every stub appends to ``.refactory/visit-log.jsonl`` so the test can assert
the walker's visit order.
"""

from __future__ import annotations

import json
from typing import Any


def _log_visit(ctx: Any, node: str) -> None:
    """Append a visit record to the run's visit log."""
    log_path = ctx.path(".refactory/visit-log.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as f:
        f.write(json.dumps({"node": node}) + "\n")


def _once(ctx: Any, name: str) -> bool:
    """True the first time ``name`` is asked about in this run, False after."""
    marker = ctx.path(f".refactory/{name}-done")
    if marker.exists():
        return False
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("done")
    return True


def stub_rerun_probes(ctx: Any) -> dict[str, Any]:
    _log_visit(ctx, "rerun_probes")
    ctx.write_text("reviews/probe-results.md", "no probes\n")
    ctx.write_json("reviews/probe-results.json", {"probes": []})
    return {"probe_results": "no probes"}


def stub_synthesize_qa(ctx: Any) -> dict[str, Any]:
    _log_visit(ctx, "synthesize_qa")
    ctx.write_text("reviews/qa-synthesized.md", "synthesized\n")
    return {"qa": "synthesized", "qa_missing": "", "qa_judge_rereads": 0,
            "qa_judge_reread": "", "overwatch_rereads": 0, "overwatch_reread": "",
            "correction_audit": ""}


def stub_audit_corrections(ctx: Any) -> dict[str, Any]:
    _log_visit(ctx, "audit_corrections")
    ctx.write_json("reviews/correction-sites.json", {"requirements": []})
    ctx.write_json("correction-audit.json", [])
    ctx.write_json("site-revert-results.json", {"sites": []})
    return {"correction_audit": "{}"}


def _read_gate(ctx: Any, node: str, status: str, fact: str) -> Any:
    """A read gate: ``reread`` once when the run's fact asks for it, else ``proceed``."""
    from refactory_dsh.nn import Verdict

    _log_visit(ctx, node)
    ctx.write_text(status, "stub\n")
    if ctx.facts.get(fact) == "reread" and _once(ctx, node):
        return Verdict("reread", reason=f"stub {node} reread")
    return Verdict("proceed")


def stub_read_qa_judge(ctx: Any) -> Any:
    return _read_gate(ctx, "read_qa_judge", "reviews/qa-gate.txt", "qa_read")


def stub_read_overwatch(ctx: Any) -> Any:
    return _read_gate(ctx, "read_overwatch", "reviews/overwatch-gate.txt", "overwatch_read")


def stub_gate_judges(ctx: Any) -> Any:
    """Reloop once when the run's ``judges_verdict`` fact says so, else proceed."""
    from refactory_dsh.nn import Verdict

    _log_visit(ctx, "gate_judges")
    for name in ("reviews/qa-gate.txt", "reviews/overwatch-gate.txt"):
        ctx.write_text(name, "stub\n")
    ctx.write_json("reviews/follow-ups.json", [])
    ctx.write_text("reviews/follow-ups.md", "")
    if ctx.facts.get("judges_verdict") == "reloop" and _once(ctx, "gate_judges"):
        return Verdict("reloop", reason="stub reloop")
    return Verdict("proceed")


def stub_report(ctx: Any) -> dict[str, Any]:
    _log_visit(ctx, "report")
    ctx.write_json("design.json", {"designed": True})
    return {"designed": True}


def stub_back_to(ctx: Any) -> dict[str, Any]:
    """Write all required files and log a visit for back_to."""
    _log_visit(ctx, "back_to")
    return stub_start(ctx)


def stub_start(ctx: Any) -> dict[str, Any]:
    """Write all the files the QA subgraph's nodes declare as reads."""
    for name in ("brief.json", "design.md", "reviews/qa-synthesized.md",
                 "reviews/health-check.md", "reviews/code-review.md",
                 "reviews/qa.md", "reviews/verification.md",
                 "check-record.json", "changed-functions.json",
                 "intent-audit.json", "changes.diff",
                 "reviews/probe-results.md", "reviews/probe-results.json"):
        path = ctx.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith(".json"):
            path.write_text(json.dumps({}))
        elif name.endswith(".md") or name.endswith(".diff"):
            path.write_text("")
    ctx.path("authoring-evidence.json").write_text(json.dumps({
        "identity": {"root": str(ctx.workdir)},
        "requirements": [],
    }))
    return {}
