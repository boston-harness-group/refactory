"""Operations for the explicit fast modes; full-mode review is never invoked."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

from refactory_dsh import create_ops, design_ops, repo_change, sandbox, unbuilt_check, worktree
from refactory_dsh.run import BuildLoopStop
from refactory_dsh import authoring_evidence as evidence
from refactory_dsh.nn import Verdict

#: A fast mode runs no full review gate or overwatch, so the prompts that show those
#: verdicts say so; "nothing refused yet" would read as a promise of a later review.
FAST_UNREFUSED = {
    "qa_gate": "(fast mode runs no full review gate)",
    "overwatch_review": "(fast mode runs no overwatch audit)",
}

#: Where emit writes when the run copies ``source_project``: the copy is kept as it is,
#: and only the files the change adds or rewrites are written.
COPY_SCOPE = (
    "Paths are relative to the artifact's own directory, which starts as a copy of {source} "
    "(read it there; never write to it). Write only the files this change adds or rewrites, "
    "each as a block introduced by a line of exactly ===FILE: <relative path>=== followed by "
    "its full contents; the rest of the copy is kept as it is. The copy holds: {files}"
)


def prepare_package(ctx: Any) -> dict[str, Any]:
    prepared = create_ops.prepare_create(ctx)
    ctx.write_text("repair.txt", "(initial implementation; no repair requested)\n")
    ctx.write_text("validation.txt", "(structural admission not run)\n")
    return {**prepared, **FAST_UNREFUSED, "repair_feedback": "(initial implementation)", "repairs_used": 0}


def adopt_design_inputs(ctx: Any) -> dict[str, Any]:
    """Adopt the short design's declared inputs and samples into brief.json.

    The short front end has no strategy-review gate, so ``_adopt_strategy_inputs``
    never runs.  This op reads the strategy JSON from ``strategy.json`` (the short
    design's output) and adopts its inputs and samples the same way full create's
    ``review_design`` does, so the smoke and the empty-input check see the brief's
    sample target.

    Also auto-answers ``gate_strategy`` with ``proceed`` so that headless runs do
    not hang: the fast modes had no user gate before the short front end, and the
    design card is printed by the gate even when it is auto-answered.
    """
    raw = ctx.read_text("strategy.json") if ctx.exists("strategy.json") else ""
    if raw.strip():
        create_ops._adopt_strategy_inputs(ctx, raw)
    from refactory_dsh.steering import Ledger
    from refactory_dsh.front_end import APPROVAL

    ledger = Ledger(ctx.workdir)
    gate_reads = ledger.gate_reads(APPROVAL)
    if gate_reads is not None:
        ledger.verdict(
            APPROVAL, "proceed",
            review=ledger.review(APPROVAL, gate_reads),
            reason="fast mode auto-proceeds: the design card is shown at the gate",
        )
    return {"requires_input": str(ctx.facts.get("requires_input") or "")}


def survey_package(ctx: Any) -> dict[str, Any]:
    """Fast authoring has a selected source, not a package-discovery stage."""
    selected = str(ctx.facts.get("revision_of") or ctx.facts.get("extends") or "")
    package = selected.split("/", 1)[0] if selected else ""
    packages = [{"package": package, "reference": selected}] if package else []
    ctx.write_json("survey.json", {"packages": packages})
    return {"existing": [package] if package else [],
            "survey": (f"Use the supplied source for {selected}; no other package survey is needed."
                       if selected else "No reference package requested; implement from the supplied API and brief.")}


from refactory_dsh.paths import _source_manifest  # moved to paths.py; re-exported for callers  # noqa: E402


_DESIGN_FRONT_FACTS = {
    "claims_check_feedback": "",
    "design_review_status": "",
    "gate_strategy_feedback": "",
    "gate_revision_instruction": "",
    "design_review_feedback": "(no design review has run yet)",
}


def prepare_artifact(ctx: Any) -> dict[str, Any]:
    """design's prepare, without delivery: fast mode has no approval gate to show one at.

    With ``source_project`` the run copies that directory rather than working in a
    worktree (`materialise_artifact`), so it takes none of the knobs that place one.
    """
    task = dict(getattr(ctx, "task", {}) or {})
    source = str(task.get("source_project") or ctx.knob("source_project", "") or "").strip()
    manifest: dict[str, str] = {}
    if source:
        given = [knob for knob in ("target", "base", "setup")
                 if str(task.get(knob) or ctx.knob(knob, "") or "").strip()]
        if given:
            raise ValueError(f"source_project copies a directory into the artifact, and {', '.join(given)} "
                             "place the run in a worktree of a repository instead; pass one or the other")
        root = Path(source).expanduser().resolve()
        if not root.is_dir():
            raise ValueError("source_project must be an existing directory")
        source = str(root)
        manifest = _source_manifest(root)
    # deliver=False tells prepare_design to omit pitfalls facts and writes
    # that this graph does not declare.
    prepared = design_ops.prepare_design(ctx, deliver=False, in_worktree=False if source else None)
    if source:
        prepared.update(source=source,
                        emit_scope=COPY_SCOPE.format(source=source, files=json.dumps(sorted(manifest))))
    ctx.write_text("repair.txt", "(initial implementation; no repair requested)\n")
    ctx.write_json("source-manifest.json", {"source_project": source, "files": manifest})
    return {**prepared, **_DESIGN_FRONT_FACTS,
            "source_project": source, "source_files": json.dumps(sorted(manifest)),
            **FAST_UNREFUSED, "repair_feedback": "(initial implementation)", "repairs_used": 0}


def materialise_artifact(ctx: Any) -> dict[str, Any]:
    """`repo_change.materialise`; with ``source_project``, onto a copy of it."""
    source = str(ctx.facts.get("source_project") or "")
    if not source:
        return repo_change.materialise(ctx)
    expected = ctx.read_json("source-manifest.json", {}).get("files", {})
    if _source_manifest(Path(source)) != expected:
        raise ValueError("source project changed; restart preparation to invalidate dependent results")
    return repo_change.materialise(ctx, source=Path(source), files=tuple(sorted(expected)))


def _checked_files(root: Path) -> dict[str, str]:
    """What focused QA is bound to: a run worktree's committed attempt, which is what its
    branch delivers, or every file of a package or artifact directory."""
    return evidence.source_files(root) if worktree.is_run_worktree(root) else _source_manifest(root)


def _report(ctx: Any, status: str, findings: list[str]) -> dict[str, Any]:
    check = ctx.read_json("focused-check.json", None)
    # A package run's structure and smoke are its focused check's (`_package_focused_check`).
    packaged = design_ops._package(ctx) and isinstance(check, dict)
    admitted = (check.get("stage") == "pass" if packaged else
                bool(ctx.facts.get("package_path"))
                and ctx.facts.get("validation") == "(structural admission passed)")
    smoked = (bool((ctx.read_json("smoke.json", {}) or {}).get("ok")) if packaged
              else bool(ctx.facts.get("smoke_ok")))
    return {
        "schema": 1, "status": status, "repair_limit": int(ctx.knob("repair_attempts", 2)),
        "repairs_used": int(ctx.facts.get("repairs_used", 0)), "research": "not requested/run",
        "structural_admission": "passed" if admitted else "not applicable or pending",
        "focused_qa": ctx.read_json("focused-qa.json", None),
        "runtime_check": check,
        "canonical_smoke": "passed" if smoked else "not run",
        "findings": findings,
        "resources": ctx.budget.snapshot() if getattr(ctx, "budget", None) is not None else None,
    }


#: How the fast report marks a non-core finding the run delivered with.
FOLLOW_UP = "follow-up: "


def _advisories(ctx: Any) -> list[str]:
    """The advisory notes and follow-ups gate_qa recorded, carried into the final report."""
    findings = ctx.read_json("fast-report.json", {}).get("findings") or []
    return [f for f in findings if str(f).startswith(
        (evidence.ADVISORY_REPO_QUESTIONS, evidence.ADVISORY_CORRECTION_AUDIT, FOLLOW_UP))]


def _repair(ctx: Any, findings: list[str], *, kind: str = "check",
            early_stop: bool = False) -> str:
    """`_repair_fast`, and a stop that ends the run names any input damage it found."""
    from refactory_dsh import input_guard
    try:
        return _repair_fast(ctx, findings, kind=kind, early_stop=early_stop)
    except BuildLoopStop as exc:
        notice = input_guard.stop_notice(ctx.workdir)
        if not notice:
            raise
        raise BuildLoopStop(f"{notice}{exc}") from exc


def _repair_fast(ctx: Any, findings: list[str], *, kind: str = "check",
                 early_stop: bool = False) -> str:
    from refactory_dsh import finish, repair_budget

    used = int(ctx.facts.get("repairs_used", 0))
    limit = int(ctx.knob("repair_attempts", 2))
    progress_cap = repair_budget.FAST_CAP_DEFAULT
    feedback = "\n".join(findings)
    ctx.write_text("repair.txt", feedback + "\n")
    ctx.set_fact("repair_feedback", feedback)

    if kind == "check":
        kind_used = int(ctx.facts.get("check_repairs_used", 0))
        ctx.set_fact("check_repairs_used", kind_used + 1)
    else:
        kind_used = int(ctx.facts.get("review_repairs_used", 0))
        ctx.set_fact("review_repairs_used", kind_used + 1)

    if kind == "check":
        import re
        test_ids = sorted(set(re.findall(
            r"[\w./-]+\.py::[\w\[\]./:-]+", feedback)))
        finding_ids = test_ids if test_ids else [f"F{i}" for i in range(1, len(findings) + 1)]
    else:
        finding_ids = [f"F{i}" for i in range(1, len(findings) + 1)]

    if used >= limit:
        # R6: rolling convergence for check failures — independent mechanism
        # with its own cap (check_attempt_cap), checked before the progress
        # extension so it can stop or grant rounds on its own terms.
        if kind == "check":
            if not early_stop:
                from refactory_dsh import base_check as _bc
                history = list(ctx.facts.get("check_failures_history", []))
                extras_used = int(ctx.facts.get("convergence_extras_used", 0))
                cap = int(ctx.knob("check_attempt_cap", 8))
                kind_used = int(ctx.facts.get("check_repairs_used", 0))
                if cap > limit and kind_used < cap and len(history) >= 2:
                    current = set(history[-1])
                    previous = set(history[-2])
                    blocker_history = list(ctx.facts.get("check_blocker_history", []))
                    if blocker_history:
                        blocker = blocker_history[-1]
                    else:
                        check_command = str(ctx.facts.get("check") or "").strip()
                        blocker = _bc.excusal_blocker(
                            check_command, feedback, current
                        ) if current else "empty failure set"
                    all_prior = set().union(*(set(h) for h in history[:-1]))
                    if (current
                            and current < previous
                            and current <= all_prior
                            and blocker is None
                            and finish.allows_round(ctx, finding_ids)):
                        ctx.set_fact("convergence_extras_used", extras_used + 1)
                        ctx.set_fact("convergence_granted", True)
                        ctx.set_fact("repairs_used", used + 1)
                        ctx.write_json("fast-report.json", _report(ctx, "repairing", findings))
                        return finish.sent_back(ctx, Verdict("reloop", feedback), finding_ids)
                if cap > limit and kind_used >= cap:
                    ctx.write_json("fast-report.json", _report(ctx, "unresolved", findings))
                    raise BuildLoopStop(
                        f"check attempt cap ({cap}) reached after {kind_used} "
                        f"repair(s) (check failure): {feedback}"
                    )
            else:
                kind_used = int(ctx.facts.get("check_repairs_used", 0))
                ctx.write_json("fast-report.json", _report(ctx, "unresolved", findings))
                raise BuildLoopStop(
                    f"check attempts exhausted after {kind_used} "
                    f"repair(s) (check failure): {feedback}"
                )

        # Progress-based extension: grant extra rounds while making progress,
        # up to progress_cap total rounds.
        if used >= progress_cap:
            ctx.write_json("fast-report.json", _report(ctx, "unresolved", findings))
            raise BuildLoopStop(
                f"repair cap ({progress_cap}) reached after {used} "
                f"repair(s): {feedback}"
            )
        allowed, reason = repair_budget.allows_repair(
            ctx, finding_ids, cap=progress_cap)
        if not allowed:
            ctx.write_json("fast-report.json", _report(ctx, "unresolved", findings))
            raise BuildLoopStop(f"{reason}: {feedback}")
        if not repair_budget._prior_findings(ctx.facts):
            ctx.write_json("fast-report.json", _report(ctx, "unresolved", findings))
            raise BuildLoopStop(
                f"repair attempts ({limit}) exhausted, findings unresolved: {feedback}"
            )

        # Progress confirmed: allow the extra round.
        ctx.set_fact("repairs_used", used + 1)
        ctx.write_json("fast-report.json", _report(ctx, "repairing", findings))
        repair_budget.record_round(ctx, finding_ids)
        repair_budget.narrate_round(used + 1, 0, len(findings))
        return finish.sent_back(ctx, Verdict("reloop", feedback), finding_ids)

    if not finish.allows_round(ctx):
        ctx.write_json("fast-report.json", _report(ctx, "unresolved", findings))
        raise BuildLoopStop(
            f"{finish.round_spent_reason(ctx)}: {feedback}"
        )
    ctx.set_fact("repairs_used", used + 1)
    ctx.write_json("fast-report.json", _report(ctx, "repairing", findings))
    ctx.set_fact(repair_budget.OPEN_FINDINGS_FACT, list(finding_ids))
    return finish.sent_back(ctx, Verdict("reloop", feedback), finding_ids)


def gate_emit(ctx: Any) -> str:
    """Send an emission materialise could not apply back to emit (#330 E5).

    A refused emission is not a code failure, so it does not spend a repair attempt.
    The gate's own max_iterations still bounds retries. Classifies the empty
    emission as reuse, specific_failure, or stuck rather than unconditionally
    retrying.
    """
    refused = repo_change.refused(ctx)
    if not refused:
        return "proceed"

    from refactory_dsh.failfast import classify_empty_emission, is_no_change_refusal
    from refactory_dsh.run import BuildLoopStop

    check_record = ctx.read_json("check-record.json", {})
    corrections_pending: list[str] = []  # fast mode has no corrections picker
    consecutive_refusals = int(ctx.facts.get("consecutive_refusals", 0))
    current_commit = str(ctx.facts.get("commit", ""))
    review_findings: list[str] = []  # fast mode has no QA/overwatch/early-asks
    # Only track fingerprints for genuine empty/no-change emissions.
    no_change = is_no_change_refusal(refused)
    prev_fingerprint = ctx.facts.get("empty_emission_fingerprint") if no_change else None
    send_back_reason = ctx.facts.get("validation", "")
    brief_asks = list(ctx.facts.get("brief", {}).get("asks", []) if isinstance(ctx.facts.get("brief"), dict) else [])

    decision = classify_empty_emission(
        check_record=check_record,
        corrections_pending=corrections_pending,
        consecutive_refusals=consecutive_refusals,
        current_commit=current_commit,
        review_findings=review_findings,
        prev_fingerprint=prev_fingerprint,
        send_back_reason=send_back_reason,
        brief_asks=brief_asks,
    )

    # Record fingerprint only for no-change refusals.
    if no_change:
        ctx.set_fact("empty_emission_fingerprint", decision.fingerprint)

    if decision.case == "reuse":
        # Case 1: evidence still valid — proceed to check.
        return "proceed"

    if decision.case == "stuck":
        # Case 3: same fingerprint, no progress — stop.
        raise BuildLoopStop(
            f"empty emission stuck: {decision.detail}"
        )

    # Case 2: specific failure — reloop with specific feedback.
    detail = (
        f"materialise could not apply emit.txt, so nothing was checked: {refused}\n"
        f"{decision.detail}"
    )
    ctx.set_fact("repair_feedback", detail)
    return Verdict("reloop", detail)


def focused_check(ctx: Any) -> dict[str, Any]:
    # Initialise pre-pass state so names are always defined (correction item 7).
    from refactory_dsh.failfast import PrepassResult, targeted_prepass, detect_stuck, record_check_history
    prepass = PrepassResult(
        ran=False, early_stop=False, targeted_command=None,
        check_mode="full", result=None, digest_text="", runners=[], raw_tail="",
    )
    prev_record: dict[str, Any] = {}

    # R2: clear base_unavailable at the start of each attempt so the PR
    # reflects the final attempt's base comparison.
    # Read base_unavailable before clearing (correction item 8).
    _saved_base_unavailable = ctx.facts.get("base_unavailable") or ""
    ctx.set_fact("base_unavailable", "")

    output = str(ctx.facts.get("artifact") or ctx.facts.get("package_path") or "")
    if not output:
        raise ValueError("focused QA needs the materialised output path")
    if design_ops._package(ctx):
        return _package_focused_check(ctx, output)
    command = str(ctx.facts.get("check") or ctx.knob("check", "") or "").strip()
    payload: dict[str, Any] = {"command": command or None, "status": "not_requested", "stdout": None, "stderr": None}
    if command:
        budget = getattr(ctx, "budget", None)
        timeout = float(ctx.knob("check_timeout_s", 60))
        if budget is not None:
            budget.checkpoint()
            remaining = budget.remaining_s()
            if remaining is not None:
                timeout = min(timeout, remaining)
        if ctx.facts.get("artifact"):
            # ── Targeted pre-pass ──────────────────────────────────────
            prev_record = ctx.read_json("check-record.json", {})

            prepass = targeted_prepass(
                prev_record, command,
                lambda cmd, t: repo_change.run_check(ctx, cmd, t, triage_prep=False),
                timeout,
                root=(worktree.recorded(ctx.workdir).path
                      if worktree.recorded(ctx.workdir) is not None else None),
            )

            if prepass.early_stop:
                payload.update(
                    status="fail", returncode=prepass.result.returncode,
                    stdout=prepass.result.stdout, stderr=prepass.result.stderr,
                    timed_out=prepass.result.timed_out, elapsed_s=prepass.result.elapsed_s,
                )
                payload["digest"] = prepass.digest_text
                payload["runners"] = prepass.runners
                payload["check_mode"] = "targeted"
                payload["targeted_command"] = prepass.targeted_command

                # R5: keep design-constraint lines (correction item 10)
                from refactory_dsh import design_contract as _dc
                _run_name = str(ctx.facts.get("name") or "")
                _parsed = _dc.parse(
                    ctx.read_text("design.md") if ctx.exists("design.md") else "", _run_name
                )
                _left_lines = [
                    f"Design constraint: {_site['path']} [left: {_site['reason']}] "
                    "— do not change this; fix the tests or callers instead."
                    for _site in _parsed.rule_sites
                    if _site.get("status") == "left" and _site.get("reason")
                ]
                if _left_lines:
                    payload["robustness_notes"] = "\n".join(_left_lines)

                # base_unavailable note (correction item 8: read before cleared)
                _base_note = _saved_base_unavailable
                if _base_note:
                    existing_notes = payload.get("robustness_notes", "")
                    payload["robustness_notes"] = (existing_notes + "\n\n" + _base_note).strip()

                # Stuck detection on early-stop path (correction items 4, 11)
                found_wt = worktree.recorded(ctx.workdir)
                stuck_notice = detect_stuck(
                    prev_record, prepass.runners,
                    "\n".join(filter(None, [
                        getattr(prepass.result, "stdout", None) or "",
                        getattr(prepass.result, "stderr", None) or "",
                    ])).strip(),
                    found_wt.path if found_wt else None,
                    prev_record.get("commit"),
                    str(ctx.facts.get("commit", "")),
                )
                if stuck_notice:
                    existing_notes = payload.get("robustness_notes", "")
                    payload["robustness_notes"] = (stuck_notice + "\n\n" + existing_notes).strip()

                ctx.write_json("focused-check.json", payload)
                _prepass_cr = {
                    "status": "fail",
                    "command": prepass.targeted_command,
                    "digest": prepass.digest_text,
                    "validation": prepass.digest_text[:4000],
                    "runners": prepass.runners,
                    "check_mode": "targeted",
                    "targeted_command": prepass.targeted_command,
                    "inherited": list(prev_record.get("inherited", [])),
                    "commit": str(ctx.facts.get("commit", "")),
                }
                ctx.write_json("check-record.json", _prepass_cr)
                ctx.set_fact("validation", _prepass_cr["validation"])
                outcome = {"status": "code_failure", "focused_check": payload,
                            "check_mode": "targeted", "targeted_command": prepass.targeted_command}
                evidence.record(ctx, outcome)
                # Compute review_files inside the early-stop return (correction item 1).
                if worktree.recorded(ctx.workdir) is not None:
                    review_files = sorted(ctx.facts.get("files") or [])
                else:
                    review_files = sorted(create_ops.parse_files(ctx.read_text("emit.txt")))
                # Write focused-source.json for completeness.
                ctx.write_json("focused-source.json", {"root": output, "files": _checked_files(Path(output)),
                                                       "review_files": review_files})
                # Do NOT write focused-source.json here; it is written after this block.
                # Return immediately — no convergence history append.
                return {"focused_check": json.dumps(evidence.check_summary(payload)), "output_path": output,
                        "review_files": json.dumps(review_files)}

            # Where design checks: the run's worktree, in its own environment, or the
            # artifact directory. A chain runs step by step from the start, so the base
            # comparison reads each step's result from this run (`base_check.run_chain`).
            result = repo_change.check_steps(ctx, command, lambda script: repo_change.run_check(
                ctx, script, timeout), beside_reviews=False)
        else:
            # An artifact built for refactory: its check imports refactory_dsh.
            result = sandbox.run_command(command, workdir=Path(output), timeout_s=timeout,
                                         budget=budget, env=sandbox.refactory_env(), exact_env=True)
        payload.update(status="pass" if result.ok else "fail", returncode=result.returncode,
                       stdout=result.stdout, stderr=result.stderr, timed_out=result.timed_out,
                       elapsed_s=result.elapsed_s)
        design_ops.apply_cwd_escaped(result, payload)
        if budget is not None:
            budget.checkpoint()
    # Bind the check and later QA verdict to these exact materialized files: in a worktree,
    # its committed attempt, and every file its branch changes.
    if worktree.recorded(ctx.workdir) is not None:
        review_files = sorted(ctx.facts.get("files") or [])
    else:
        review_files = sorted(create_ops.parse_files(ctx.read_text("emit.txt")))
    ctx.write_json("focused-source.json", {"root": output, "files": _checked_files(Path(output)),
                                          "review_files": review_files})
    # Build digest when check fails
    if payload.get("status") == "fail":
        from refactory_dsh.check_digest import digest_check_output, format_digest
        raw = (payload.get("stderr") or "") + "\n" + (payload.get("stdout") or "")
        digest = digest_check_output(raw)
        digest_text = format_digest(digest)
        payload["digest"] = digest_text
        payload["runners"] = digest.to_dict().get("runners", [])
    ctx.write_json("focused-check.json", payload)
    # Write check-record.json every run
    cr_status = "pass" if payload.get("status") != "fail" else "fail"
    cr_record: dict[str, Any] = {
        "status": cr_status,
        "command": command or None,
        "check_mode": "full",
        "targeted_command": prepass.targeted_command if prepass.ran else None,
    }
    if payload.get("digest"):
        cr_record["digest"] = payload["digest"]
        cr_record["validation"] = payload["digest"][:4000]
        cr_record["runners"] = payload.get("runners", [])
    elif cr_status == "pass":
        cr_record["validation"] = "(the check passed)"
    ctx.write_json("check-record.json", cr_record)
    ctx.set_fact("validation", cr_record.get("validation") or f"check {cr_status} (exit {payload.get('returncode')})")

    from refactory_dsh import base_check
    guardedness = None
    if ctx.facts.get("artifact") and worktree.recorded(ctx.workdir) is not None:
        ctx.set_fact("inherited_failures", [])
        try:
            guardedness = base_check.compute_test_guardedness(
                ctx, command, float(ctx.knob("check_timeout_s", 60)),
            )
        except Exception as exc:  # evidence, not a gate: say why it is missing
            guardedness = {"unavailable": f"the new tests could not be run on the base: {exc}"}
        if guardedness is not None:
            ctx.write_json("test-guardedness.json", guardedness)
    # ── enforce test guardedness in fast mode (R3, #384 item 1) ──
    from refactory_dsh.design_ops import enforce_guardedness
    if payload.get("status") != "fail" and ctx.facts.get("artifact") and worktree.recorded(ctx.workdir) is not None:
        unexempted = enforce_guardedness(ctx)
        if unexempted:
            detail = (
                "BLOCKING: these new tests pass without the change: "
                + ", ".join(unexempted)
                + ". Make them fail without the change, or explain in the "
                "PR why each test pins existing behaviour."
            )
            ctx.write_text("check.txt", detail + "\n")
            payload["guardedness_blocked"] = True
            ctx.write_json("focused-check.json", payload)

    if payload["status"] == "fail":
        detail = f"requested runtime check failed (exit {payload.get('returncode')}): {payload.get('stderr') or payload.get('stdout')}"
        kind = evidence.check_failure_kind(result, budget=getattr(ctx, "budget", None))
        if kind == "check_timeout":
            # Intercept check_timeout before stop_unrepairable (brief item 5, PIT-004).
            # Preserve the output of both streams and stop with a descriptive message.
            _reason = f"Check did not finish (stopped: {result.stop_reason()})"
            _tail = sandbox.output_tail(result.stdout, result.stderr, 20)
            evidence.record(ctx, {**payload, "status": "check_timeout"})
            ctx.write_json("check-record.json", {
                "status": "check_timeout", "validation": _reason,
                "check_mode": "full", "command": command,
            })
            # Write timeout-output.txt alongside the check record.
            ctx.write_text("timeout-output.txt", sandbox.timeout_output(result))
            _detail = f"{_reason}\n\nLast output:\n{_tail}" if _tail else _reason
            raise ValueError(f"validation check_timeout: {_detail}")
        if kind != "code_failure":
            evidence.record(ctx, {**payload, "status": kind})
            evidence.stop_unrepairable(kind, detail)

        # Route change-caused preparation failures to the builder for repair.
        _ccp = getattr(result, "change_caused_prep", None)
        if _ccp:
            from refactory_dsh.check_digest import _clean as _strip_noise
            _error_text = _strip_noise(_ccp["error_text"])
            _prep_detail = (
                f"the {_ccp['step_label']} command `{_ccp['command']}` "
                f"failed (exit {_ccp['returncode']}):\n{_error_text}"
            )
            payload["status"] = "fail"
            payload["prep_triage"] = True
            payload["digest"] = _prep_detail
            payload["validation"] = _prep_detail[:4000]
            ctx.write_json("focused-check.json", payload)
            _check_cmd = str(ctx.facts.get("check") or "").strip()
            record_check_history(ctx, "full", _prep_detail, _check_cmd)
            ctx.write_json("check-record.json", {
                "status": "fail",
                "validation": _prep_detail[:4000],
                "check_mode": "prep_triage",
                "command": _ccp.get("command"),
                "commit": str(ctx.facts.get("commit", "")),
            })
            ctx.set_fact("validation", _prep_detail[:4000])
            if worktree.recorded(ctx.workdir) is not None:
                _review_files = sorted(ctx.facts.get("files") or [])
            else:
                _review_files = sorted(create_ops.parse_files(ctx.read_text("emit.txt")))
            ctx.write_json("focused-source.json", {
                "root": output, "files": _checked_files(Path(output)),
                "review_files": _review_files,
            })
            _outcome = {"status": "code_failure", "focused_check": payload,
                        "check_mode": "prep_triage"}
            evidence.record(ctx, _outcome)
            return {"focused_check": json.dumps(evidence.check_summary(payload)), "output_path": output,
                    "review_files": json.dumps(_review_files)}

        # A failure the unchanged base has too is not the attempt's.
        found = worktree.recorded(ctx.workdir) if ctx.facts.get("artifact") else None
        if found is not None:
            filtered = base_check.filter_check(
                ctx, result, command,
                float(ctx.knob("check_timeout_s", 60)),
                guardedness=guardedness,
            )
            if filtered.base_environment_failure:
                if filtered.base_crashed:
                    # R2: a crash — continue without excusals, with the note.
                    note = (f"base comparison unavailable: {filtered.base_environment_failure}; "
                            "the attempt's results stand without excusals")
                    ctx.set_fact("base_unavailable", note)
                else:
                    # A deterministic failure — stop as today's base_environment_failure.
                    evidence.stop_unrepairable(
                        'unavailable',
                        f"the base check could not run: {filtered.base_environment_failure}",
                    )

            # Diagnose unbuilt packages from the worktree's own manifests.
            wt_path = Path(found.path)
            unbuilt = unbuilt_check.scan_unbuilt_packages(wt_path, found.base, found.head)
            unbuilt_msg = unbuilt_check.format_unbuilt_diagnosis(unbuilt) if unbuilt else ""

            if filtered.all_excused:
                payload["status"] = "pass"
                payload["inherited_failures"] = sorted(filtered.inherited)
                ctx.set_fact("inherited_failures", sorted(filtered.inherited))
                if unbuilt_msg:
                    ctx.write_text("check.txt", f"(the check passed; inherited failures excused)\n\n{unbuilt_msg}\n")
                # Rewrite check-record.json so the next reloop sees status=pass (correction item 2).
                cr_record.update({
                    "status": "pass",
                    "validation": "(the check passed)",
                    "inherited": sorted(filtered.inherited),
                    "commit": str(ctx.facts.get("commit", "")),
                })
                ctx.write_json("check-record.json", cr_record)
                ctx.set_fact("validation", "(the check passed)")
                ctx.write_json("focused-check.json", payload)
                # ── enforce guardedness on excused pass too (R3) ──
                unexempted = enforce_guardedness(ctx)
                if unexempted:
                    detail = (
                        "BLOCKING: these new tests pass without the change: "
                        + ", ".join(unexempted)
                        + ". Make them fail without the change, or explain in the "
                        "PR why each test pins existing behaviour."
                    )
                    ctx.write_text("check.txt", detail + "\n")
                    payload["guardedness_blocked"] = True
                    ctx.write_json("focused-check.json", payload)
            else:
                # New failures exist — wire unbuilt diagnosis the same way
                # as design_ops.check_artifact does.
                if filtered.new_failures and filtered.inherited:
                    detail = filtered.new_failure_detail
                if filtered.inherited_detail:
                    inherited_part = filtered.inherited_detail
                    if unbuilt_msg:
                        inherited_part = inherited_part + "\n\n" + unbuilt_msg
                    ctx.write_text("check.txt", detail + "\n\n" + inherited_part + "\n")
                elif unbuilt_msg:
                    ctx.write_text("check.txt", detail + "\n\n" + unbuilt_msg + "\n")
                # When every new failure names an exact missing entry-point
                # path, stop without spending a builder attempt.
                if unbuilt and unbuilt_check.failures_explained_by_unbuilt(detail, unbuilt):
                    raise ValueError(
                        f"check failed because of unbuilt packages; code repair was not attempted.\n{unbuilt_msg}"
                    )
                # Otherwise store the diagnosis so gate_qa prepends it to
                # the builder's feedback.
                if unbuilt_msg:
                    payload["unbuilt_diagnosis"] = unbuilt_msg
                # R5: augment feedback with [left] sites and broken guarantees.
                from refactory_dsh import design_contract as _dc
                _run_name = str(ctx.facts.get("name") or "")
                _parsed = _dc.parse(
                    ctx.read_text("design.md") if ctx.exists("design.md") else "", _run_name
                )
                _left_lines: list[str] = []
                for _site in _parsed.rule_sites:
                    if _site.get("status") == "left" and _site.get("reason"):
                        _left_lines.append(
                            f"Design constraint: {_site['path']} [left: {_site['reason']}] "
                            "— do not change this; fix the tests or callers instead."
                        )
                _guarantee_lines: list[str] = []
                if (filtered is not None
                        and not filtered.base_environment_failure
                        and filtered.base_complete
                        and filtered.base_failures is not None):
                    from refactory_dsh import base_check as _bc
                    _attempt_output = "\n".join((result.stdout or "", result.stderr or "")).strip()
                    _attempt_failures = _bc.parse_test_failures(_attempt_output)
                    _changed_files = set(_bc._all_changed_files(Path(found.path), found.base))
                    for _failure in sorted(_attempt_failures):
                        if _failure not in filtered.base_failures:
                            _tf = _bc._test_file(_failure)
                            if _tf and _tf not in _changed_files:
                                _guarantee_lines.append(
                                    f"Broken guarantee: {_failure} passes on the base but "
                                    "fails on this attempt — the attempt must not break it."
                                )
                if _left_lines or _guarantee_lines:
                    _notes_text = "\n".join(_left_lines + _guarantee_lines)
                    payload["robustness_notes"] = _notes_text

                # Stuck detection on the full-check path (correction item 11 — after R5).
                _stuck_notice = detect_stuck(
                    prev_record, digest.to_dict()["runners"],
                    "\n".join((result.stdout or "", result.stderr or "")).strip(),
                    found.path if found else None,
                    prev_record.get("commit"),
                    str(ctx.facts.get("commit", "")),
                )
                if _stuck_notice:
                    payload["robustness_notes"] = (
                        _stuck_notice + "\n\n" + (payload.get("robustness_notes") or "")
                    ).strip()

                # Write inherited and commit to check-record.json (correction item 2).
                _base_reset_list = getattr(ctx, '_base_reset', [])
                cr_record.update({
                    "inherited": sorted(filtered.inherited),
                    "commit": str(ctx.facts.get("commit", "")),
                })
                if filtered.reasons:
                    cr_record["reasons"] = filtered.reasons
                if _base_reset_list:
                    cr_record["base_reset"] = _base_reset_list
                ctx.write_json("check-record.json", cr_record)

                # R6: store failure history and blocker for convergence detection.
                _attempt_out_r6 = "\n".join((result.stdout or "", result.stderr or "")).strip()
                _check_cmd = str(ctx.facts.get("check") or "").strip()
                record_check_history(ctx, "full", _attempt_out_r6, _check_cmd)

                # Write base_unavailable note into check.txt (R2 correction 5).
                _base_note = ctx.facts.get("base_unavailable")
                if _base_note:
                    _check_txt = ctx.read_text("check.txt") if ctx.exists("check.txt") else ""
                    if _base_note not in _check_txt:
                        ctx.write_text("check.txt", _check_txt.rstrip() + "\n\n" + _base_note + "\n")

                ctx.write_json("focused-check.json", payload)
    if ctx.facts.get("package_path"):
        problems = evidence.current_problems(ctx)
        if problems:
            raise ValueError("; ".join(problems))
    outcome = {"status": "pass" if payload["status"] != "fail" else "code_failure",
               "focused_check": payload}
    if ctx.facts.get("package_path"):
        outcome["smoke"] = ctx.read_json("smoke.json", {})
        outcome["revision"] = ctx.read_json("revision.json", None)
    evidence.record(ctx, outcome)
    return {"focused_check": json.dumps(evidence.check_summary(payload)), "output_path": output,
            "review_files": json.dumps(review_files)}


def _package_focused_check(ctx: Any, output: str) -> dict[str, Any]:
    """`focused_check` on a package run (``acceptance`` ``package``): the package check on
    the attempt's commit (`package_check.check`: its structure, its smoke and its
    empty-input run) instead of a command, with no targeted pass, test guardedness or base
    comparison, which only a test suite has. An explicit ``check`` knob still runs, in the
    run's worktree, once the package check passed. Then the focused QA's round is opened
    (`package_check.open_review_window`): its project view, and the baseline of the
    person's input that `gate_qa` judges it against."""
    from refactory_dsh import package_check

    attempt = str(ctx.facts.get("commit") or "")[:12] or "attempt"
    result = package_check.check(ctx, attempt=attempt)
    payload: dict[str, Any] = {
        "command": package_check.COMMAND, "status": "pass" if result.ok else "fail",
        "returncode": result.returncode, "stdout": result.stdout, "stderr": "",
        "timed_out": False, "elapsed_s": result.elapsed_s,
        "stage": result.payload.get("stage")}
    extra = str(ctx.knob("check", "") or "").strip()
    if result.ok and extra:
        ran = repo_change.run_check(ctx, extra, float(ctx.knob("check_timeout_s", 60)))
        payload["requested_check"] = {"command": extra, "status": "pass" if ran.ok else "fail",
                                      "returncode": ran.returncode}
        if not ran.ok:
            payload.update(status="fail", returncode=ran.returncode,
                           stdout=ran.stdout, stderr=ran.stderr, timed_out=ran.timed_out)
    if payload["status"] == "fail":
        payload["digest"] = (payload["stdout"] or payload["stderr"] or "").strip()
    review_files = sorted(ctx.facts.get("files") or [])
    ctx.write_json("focused-source.json", {"root": output, "files": _checked_files(Path(output)),
                                          "review_files": review_files})
    ctx.write_json("focused-check.json", payload)
    record: dict[str, Any] = {"status": payload["status"], "command": payload["command"],
                              "check_mode": "full", "commit": str(ctx.facts.get("commit", ""))}
    if payload.get("digest"):
        record.update(digest=payload["digest"], validation=payload["digest"][:4000])
    else:
        record["validation"] = "(the check passed)"
    ctx.write_json("check-record.json", record)
    ctx.set_fact("validation", record.get("validation") or f"check {payload['status']}")
    ctx.write_text("check.txt", (payload.get("digest") or "(the check passed)") + "\n")
    evidence.record(ctx, {"status": "pass" if payload["status"] == "pass" else "code_failure",
                          "focused_check": payload, "smoke": ctx.read_json("smoke.json", {}),
                          "revision": ctx.read_json("revision.json", None)})
    view = package_check.open_review_window(ctx, attempt) if result.ok else ""
    return {"focused_check": json.dumps(evidence.check_summary(payload)), "output_path": output,
            "review_files": json.dumps(review_files), "package_view": view}


def gate_qa(ctx: Any) -> str:
    qa = ctx.read_json("focused-qa.json", None)
    check = ctx.read_json("focused-check.json", {})
    findings = []
    non_core: list[str] = []
    non_core_checks: list[str] = []
    checked_source = ctx.read_json("focused-source.json", {})
    output = str(ctx.facts.get("artifact") or ctx.facts.get("package_path") or "")
    try:
        unchanged = (checked_source.get("root") == output and
                     checked_source.get("files") == _checked_files(Path(output)))
    except (OSError, ValueError):
        unchanged = False
    if not unchanged:
        findings.append("focused QA changed the checked output; implementation and runtime checks must repeat within the repair bound")
    if not isinstance(qa, dict):
        findings.append("focused QA did not deliver a JSON report")
    else:
        unavailable = re.search(r"UNAVAILABLE:[^\n\"]*", json.dumps(qa), re.I)
        if unavailable:
            evidence.stop_unrepairable("unavailable", unavailable[0])
        checks = qa.get("checks")
        if not isinstance(checks, list) or not checks:
            findings.append("focused QA recorded no checks")
        else:
            for entry in checks:
                if not isinstance(entry, dict) or not all(entry.get(key) for key in ("name", "command", "status", "evidence")):
                    findings.append("focused QA check lacks its command/status/evidence")
                elif entry["status"] != "pass":
                    failed = f"focused QA check did not pass: {entry['name']}"
                    # A check of something outside the core is named with its tag.
                    (non_core_checks if create_ops.is_non_core(str(entry["name"]))
                     else findings).append(failed)
        listed = isinstance(qa.get("findings"), list) and isinstance(qa.get("not_run"), list)
        core, non_core = create_ops.split_core(
            [str(item) for item in qa["findings"] if str(item).strip()] if listed else [])
        non_core = non_core_checks + non_core
        # A fail that rests only on non-core findings is no core defect.
        if qa.get("status") != "pass" and (core or not non_core):
            findings.append("focused QA did not pass")
        if not listed:
            findings.append("focused QA must explicitly list findings and checks not run")
        else:
            findings.extend(core)
    check_failed = check.get("status") == "fail"
    if check_failed:
        check_output = check.get("stderr") or check.get("stdout") or ""
        findings.append(f"requested runtime check failed (exit {check.get('returncode')}): {check_output}")
    findings.extend(evidence.current_problems(ctx, ("focused_qa",)))
    findings.extend(evidence.audit_problems(ctx))
    correction_problems = evidence.correction_audit_problems(ctx)
    # Prepend robustness notes ([left] sites, broken guarantees) so the builder
    # sees them first — they were stored in the payload by focused_check (R5).
    robustness_notes = check.get("robustness_notes", "")
    if robustness_notes:
        findings.insert(0, robustness_notes)
    # Prepend unbuilt-package diagnosis so the builder sees it first.
    unbuilt_diag = check.get("unbuilt_diagnosis", "")
    if unbuilt_diag:
        findings.insert(0, unbuilt_diag)
    # ── per-changed-function entry validation in focused-qa.json ──
    deliverable_kind_value = str(ctx.facts.get("deliverable_kind", ""))
    if isinstance(qa, dict) and deliverable_kind_value == "repository_change":
        from refactory_dsh.authoring_evidence import validate_repo_questions
        from refactory_dsh.changed_functions import review_functions
        import json as _json

        changed_fns: list[str] = []
        if ctx.exists("changed-functions.json"):
            try:
                changed_fns = review_functions(_json.loads(ctx.read_text("changed-functions.json")))
            except ValueError:
                pass

        if changed_fns:
            repo_questions = qa.get("repo_questions")
            if repo_questions is None:
                findings.append("[repo-questions] focused_qa: no 'repo_questions' key in focused-qa.json")
            elif not isinstance(repo_questions, list):
                findings.append("[repo-questions] focused_qa: repo_questions is not a list")
            else:
                findings.extend(validate_repo_questions(repo_questions, changed_fns, "focused_qa"))

    findings.extend(correction_problems)
    # ── C18: check that QA runs did not modify the person's input ──
    from refactory_dsh import input_guard
    # The input-change finding quotes the person's file paths, which are target text: it
    # must never be word-scanned by `evidence.failure_kind` (a path such as
    # ``credentials/keys.json`` would otherwise stop the run as unavailable).
    input_changed_finding: str | None = None
    try:
        input_guard.check(ctx.workdir)
    except input_guard.InputChanged as exc:
        if exc.repeated:
            paths = [inp.path for inp in input_guard._load_inputs(ctx.workdir)]
            path_str = ", ".join(str(p) for p in paths[:3])
            # A run-ending limit, never retried by either runtime: a retry would
            # find nothing new (the damage is recorded) and let the gate pass.
            raise BuildLoopStop(
                f"{input_guard.stop_notice(ctx.workdir)}"
                f"your input {path_str} was written again after the build went back for a "
                f"fix ({'; '.join(exc.changes[:3])}), so the fix did not stop it (or "
                "something else wrote there); restore it from your own copy and rerun"
            ) from exc
        input_changed_finding = (
            f"a QA run modified the person's input: {'; '.join(exc.changes[:3])}. "
            "A created mode must never write into its input folders"
        )
        findings.append(input_changed_finding)
    if design_ops._package(ctx) and input_changed_finding is None:
        # A package run's focused QA is judged against its own window
        # (`_package_focused_check`); a repeated write stops the run there.
        from refactory_dsh import package_check

        input_changed_finding = package_check.review_window_damage(
            ctx, str(ctx.facts.get("commit") or "")[:12] or "attempt") or None
        if input_changed_finding:
            findings.append(input_changed_finding)
    advisory: list[str] = []
    rq_findings = [f for f in findings if f.startswith("[repo-questions]")]
    non_rq_findings = [f for f in findings if not f.startswith("[repo-questions]")]
    # Unanswered repository questions are the reviewer's bookkeeping, not the builder's
    # to fix: they never send the build back or re-run the review, and the pull request
    # lists them.
    if rq_findings:
        advisory = [evidence.advisory_repo_questions(rq_findings)]
        findings = non_rq_findings
    # ── verifier advisory handling (design_fast only) ──
    from refactory_dsh.verification import parse_verification_findings
    verifier_raw = parse_verification_findings(ctx) if ctx.exists("reviews/verification.md") else []
    verifier_filtered = [f for f in verifier_raw
                         if f != "reviews/verification.md is empty or missing"]
    verifier_text = "\n".join(verifier_filtered) if verifier_filtered else ""

    # Case 1: QA blocking + verifier findings → combine into one repair round
    if findings and verifier_text:
        # Only design_fast has a verifier, and its builder works in a workspace.
        findings.append("[verifier] " + verifier_text + "\n\n" + create_ops.VERIFIER_RESPONSE_WORKSPACE)

    if findings:
        # Classify only refactory's own text; check stderr/stdout is target text
        # and must not be word-scanned (correction 1: gate_qa classifies target text).
        # robustness_notes contain target test IDs and must not be classified
        # (a test ID with "credentials" would incorrectly stop the run as
        # unavailable — the b30b regression).
        if check_failed:
            refactory_findings = [
                f for f in findings
                if not f.startswith("requested runtime check failed")
                and not f.startswith("[repo-questions]")
                and not f.startswith("[verifier]")
                and f != robustness_notes
                and f != input_changed_finding
                and f not in correction_problems
            ]
        else:
            refactory_findings = [f for f in non_rq_findings
                                  if f != robustness_notes and f not in correction_problems
                                  and f != input_changed_finding
                                  and not f.startswith("[verifier]")]
        if refactory_findings:
            refactory_detail = "\n".join(refactory_findings)
            evidence.stop_unrepairable(evidence.failure_kind(refactory_detail), refactory_detail)
        _write_finding_sources_fast(ctx, qa, verifier_filtered)
        if non_core:
            findings.append(create_ops.non_core_ride_along(non_core))
        # ── delta round: set findings with IDs for the next focused_qa ──
        _set_delta_facts(ctx, findings, check_failed=check_failed)
        return _repair(ctx, findings, kind='check' if check_failed else 'review')

    # Case 2: Only verifier findings, QA passed. The verifier never gets a builder
    # round of its own; the pull request lists what it found.
    verifier_rebuttals = _parse_verifier_rebuttals(ctx) if verifier_filtered else []
    create_ops.record_verification_unresolved(ctx, verifier_filtered, verifier_rebuttals)

    # Case 3: No core defect — proceed, with any non-core findings as follow-ups
    _clear_delta_facts(ctx)
    create_ops.record_follow_ups(ctx, "focused_qa", non_core)
    not_measured = evidence.correction_audit_advisories(ctx)
    if not_measured:
        advisory.append(evidence.advisory_correction_audit(not_measured))
    ctx.set_fact("qa_passed", True)
    _write_finding_sources_fast(ctx, qa, verifier_filtered,
                                rebuttals=verifier_rebuttals, proceeding=True)
    ctx.write_json("fast-report.json", _report(
        ctx, "qa_passed", advisory + [FOLLOW_UP + finding for finding in non_core]))
    return "proceed"


def _set_delta_facts(ctx: Any, findings: list[str], *, check_failed: bool) -> None:
    """Set delta-round facts so the next focused_qa gets its prior findings by ID."""
    from refactory_dsh import delta_review

    prior_counts: dict[str, int] = {}
    raw = ctx.facts.get(delta_review.NOT_FIXED_COUNTS)
    if isinstance(raw, dict):
        prior_counts = {str(k): int(v) for k, v in raw.items()}

    # Assign stable IDs to this round's findings (F1, F2, ...).
    labelled: list[dict[str, str]] = []
    for i, text in enumerate(findings, 1):
        labelled.append({"id": f"F{i}", "source": "focused_qa", "text": text})

    # Check for two-strike unresolved findings.
    unresolved: list[str] = []
    for item in labelled:
        if delta_review.is_unresolved(item["id"], prior_counts):
            unresolved.append(f"UNRESOLVED (not fixed {delta_review.MAX_NOT_FIXED} times): {item['text']}")

    if unresolved:
        raise BuildLoopStop(
            "findings unresolved after repeated repair attempts: "
            + "; ".join(unresolved)
        )

    facts = delta_review.delta_facts(labelled, prior_counts=prior_counts)
    ctx.set_fact(delta_review.DELTA_ROUND, facts[delta_review.DELTA_ROUND])
    ctx.set_fact(delta_review.DELTA_FINDINGS, facts[delta_review.DELTA_FINDINGS])
    ctx.set_fact(delta_review.NOT_FIXED_COUNTS, facts[delta_review.NOT_FIXED_COUNTS])
    ctx.set_fact("delta_findings_text", delta_review.format_prior_findings(labelled))


def _clear_delta_facts(ctx: Any) -> None:
    """Clear delta-round facts when proceeding (no more delta rounds)."""
    from refactory_dsh import delta_review

    for key, value in delta_review.cleared().items():
        ctx.set_fact(key, value)
    ctx.set_fact("delta_findings_text", "")


def _finding_description(finding: str) -> str:
    """Strip the optional file:line: prefix from a verifier finding for matching."""
    m = re.match(r'\S+:\d+:\s*', finding)
    return finding[m.end():] if m else finding


def _parse_verifier_rebuttals(ctx: Any) -> list[str]:
    """The builder's rebuttals of the verifier's findings (`create_ops.verifier_rebuttals`)."""
    return create_ops.verifier_rebuttals(ctx)


def _write_finding_sources_fast(ctx: Any, qa: Any, verifier_findings: list[str],
                                rebuttals: list[str] | None = None,
                                proceeding: bool = False) -> None:
    """Write reviews/finding-sources.json on every gate_qa visit (fast mode)."""
    existing: list[dict[str, Any]] = []
    if ctx.exists("reviews/finding-sources.json"):
        try:
            existing = json.loads(ctx.read_text("reviews/finding-sources.json"))
        except (json.JSONDecodeError, ValueError):
            existing = []

    round_num = max((e.get("last_round", 0) for e in existing), default=0) + 1
    rebuttals = rebuttals or []

    # Current QA findings from focused-qa.json
    current: dict[tuple[str, str], str] = {}
    if isinstance(qa, dict):
        for check_entry in (qa.get("checks") or []):
            if isinstance(check_entry, dict) and check_entry.get("status") != "pass":
                finding_text = f"focused QA check did not pass: {check_entry.get('name', '')}"
                current[("focused_qa", finding_text)] = "focused-qa.json"
        for finding_text in (qa.get("findings") or []):
            if str(finding_text).strip():
                current[("focused_qa", str(finding_text))] = "focused-qa.json"

    for finding in verifier_findings:
        current[("verifier", finding)] = "reviews/verification.md"

    entries: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for entry in existing:
        key = (entry["source"], entry["finding"])
        seen.add(key)
        entry = dict(entry)
        if key in current:
            entry["last_round"] = round_num
            if entry["source"] == "verifier" and any(_finding_description(entry["finding"]).lower() in r.lower() for r in rebuttals):
                entry["fate"] = "rebutted"
            else:
                entry["fate"] = "unresolved"
        else:
            entry["fate"] = "fixed"
        entries.append(entry)

    for key, review_path in current.items():
        if key not in seen:
            source, finding = key
            fate = "unresolved"
            if source == "verifier" and any(_finding_description(finding).lower() in r.lower() for r in rebuttals):
                fate = "rebutted"
            entries.append({
                "source": source, "review_path": review_path,
                "finding": finding, "first_round": round_num,
                "last_round": round_num, "fate": fate,
            })

    ctx.write_text("reviews/finding-sources.json",
                   json.dumps(create_ops.classify_finding_sources(entries, round_num, proceeding),
                              indent=2) + "\n")


def report_package(ctx: Any) -> dict[str, Any]:
    """create_fast's report: create's (`package_delivery.report_created`), with the fast
    completion rule (`authoring_evidence.require_completion`) and the fast report."""
    from refactory_dsh import package_delivery
    from refactory_dsh.authoring_evidence import require_completion

    result = package_delivery.report_created(ctx, require=require_completion)
    report = _report(ctx, "completed", _advisories(ctx))
    ctx.write_json("fast-report.json", report)
    payload = json.loads(result["created"])
    payload["fast"] = report
    ctx.write_json("create.json", payload)
    return {"created": json.dumps(payload)}


def gate_check(ctx: Any) -> str:
    """Route check failures and guardedness blocks before the review fork.

    Handles two cases from focused_check (an op node that cannot return Verdicts):

    1. **Check failure** — the check failed; route to _repair with the check
       failure detail so a repair_attempts slot is spent and emit receives the
       check failure.
    2. **Guardedness block** — new tests pass on the base; route to _repair
       with kind='check'.

    When neither applies, proceed to the review fork.
    """
    check_data = ctx.read_json("focused-check.json", {})

    # 1. Check failure → _repair (spends a repair_attempts slot).
    if check_data.get("status") == "fail":
        # Change-caused preparation failure: use the prep detail directly,
        # matching the format design_ops.check_artifact sends to repair().
        if check_data.get("prep_triage"):
            _pt_detail = check_data.get("digest") or ""
            findings = [_pt_detail.strip()] if _pt_detail.strip() else [
                f"preparation failed (exit {check_data.get('returncode')})"]
        else:
            # Use the digest from check-record.json when available
            cr_path = ctx.workdir / "check-record.json" if hasattr(ctx, 'workdir') else None
            digest_text = check_data.get("digest", "")
            if not digest_text and cr_path:
                try:
                    cr = json.loads(cr_path.read_text()) if cr_path and cr_path.is_file() else {}
                    digest_text = cr.get("digest", "")
                except (json.JSONDecodeError, OSError):
                    pass
            if digest_text:
                detail = f"requested runtime check failed (exit {check_data.get('returncode')}):\n{digest_text}"
            else:
                check_output = check_data.get("stderr") or check_data.get("stdout") or ""
                detail = f"requested runtime check failed (exit {check_data.get('returncode')}): {check_output}"
            findings = [detail.strip()]
        # R5: prepend robustness_notes ([left] sites and broken guarantees)
        # so the builder sees them first.  Kept out of anything failure_kind
        # classifies — _repair's feedback is never word-scanned.
        robustness_notes = check_data.get("robustness_notes", "")
        if robustness_notes:
            findings.insert(0, robustness_notes)
        early_stop = check_data.get("check_mode") == "targeted"
        return _repair(ctx, findings, kind="check", early_stop=early_stop)

    # 2. Guardedness block → _repair (spends a repair_attempts slot).
    if check_data.get("guardedness_blocked"):
        detail = ctx.read_text("check.txt") if ctx.exists("check.txt") else "non-guarding tests"
        return _repair(ctx, [detail.strip()], kind="check")

    return "proceed"


def report_artifact(ctx: Any) -> dict[str, Any]:
    if ctx.read_json("focused-check.json", {}).get("status") != "pass":
        from refactory_dsh.authoring_evidence import _check_skip_provenance
        prov = _check_skip_provenance(ctx.workdir)
        if prov is not None and prov['source'] != 'person':
            raise ValueError(
                f"artifact has no passing required runtime check "
                f"(skipped by {prov['source']}; only a person's skip is accepted)"
            )
        raise ValueError("artifact has no passing required runtime check")
    result = design_ops.report_artifact(ctx)
    report = _report(ctx, "completed", _advisories(ctx))
    ctx.write_json("fast-report.json", report)
    payload = json.loads(result["designed"])
    payload["fast"] = report
    payload["source_project"] = ctx.facts.get("source_project") or None
    ctx.write_json("design.json", payload)
    return {"designed": json.dumps(payload)}
