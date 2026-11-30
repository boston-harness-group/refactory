"""The package check's evidence for a claim-driven tool (C56).

A tool driven by a claim -- a bug report, a defect, a feature request -- names the input
that carries it as the strategy's ``claim``, which the strategy review adopts into
``brief.json``. For such a tool the package check asks for two things beside the smoke:

- **The before-run.** The smoke on the brief's samples keeps
  ``result/claim-before.json`` (`outcomes.record_claim`) showing the claim held on the
  original, checked by the tool itself before it changed anything (`check_before`). Without
  it a fix certifies nothing: a report that does not reproduce gets "fixed".
- **The claim already satisfied.** The mode runs once more on the same samples, copied,
  with the platform telling the before-check the claim no longer holds
  (`outcomes.PROBE_ENV`). It must end with the honest result, "not reproducible"
  (`outcomes.not_reproducible`), keep no after-run, change nothing, and call no model:
  the reproduction runs before any paid agent call (`run_satisfied`).

Both are typed findings (`Finding`), repaired by the builder like the empty-input run's.
A tool with no ``claim`` is not asked.
"""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from refactory_dsh import outcomes

#: The receipt of the "claim already satisfied" run.
RECEIPT = "claim-check.json"


class Finding(ValueError):
    """The mode's claim evidence is missing or wrong: a repairable code finding, typed."""

    def __init__(self, receipt: dict[str, Any]):
        self.receipt = receipt
        super().__init__(f"claim evidence check: {receipt.get('reason')}")


def claim_knob(ctx: Any) -> str:
    """The input that carries the tool's claim, as the strategy named it, or ''."""
    brief = ctx.read_json("brief.json", {}) or {}
    return str(brief.get("claim") or "").strip()


def _kept(workdir: Path, name: str) -> list[Path]:
    """Every ``result/<name>`` a run kept, its own or a data pass's."""
    return sorted(Path(workdir).rglob(f"{outcomes.RESULT_DIR}/{name}"))


def _verdict(path: Path) -> str:
    import json

    try:
        return str(json.loads(path.read_text()).get("verdict") or "")
    except (OSError, ValueError, AttributeError):
        return ""


def check_before(ctx: Any) -> dict[str, Any]:
    """After a passing smoke: the run kept a before-run of the claim, and it showed the
    claim holding on the brief's sample. Raises `Finding` otherwise."""
    knob = claim_knob(ctx)
    if not knob:
        return {}
    smoke = ctx.read_json("smoke.json", {}) or {}
    workdir = Path(str(smoke.get("workdir") or ""))
    befores = _kept(workdir, f"claim-{outcomes.BEFORE}.json") if smoke.get("workdir") else []
    reason = ""
    if not befores:
        reason = (f"the mode acts on the claim in `{knob}`, but its run on the brief's sample "
                  f"kept no before-run: check the claim on the original before changing "
                  f"anything, and keep it (`outcomes.record_claim(..., outcomes.BEFORE, ...)` "
                  f"writes {outcomes.RESULT_DIR}/claim-{outcomes.BEFORE}.json)")
    else:
        runs = [outcomes.read_claim(path.parent.parent, outcomes.BEFORE) for path in befores]
        if not any(run is not None and run.holds and not run.crashed for run in runs):
            run = runs[0]
            why = ("its check crashed: " + run.detail if run is not None and run.crashed
                   else "the claim did not hold: " + (run.detail if run else "unreadable"))
            reason = (f"the mode's before-run on the brief's sample does not show the claim "
                      f"in `{knob}` holding ({why}); the sample's claim must reproduce before "
                      f"a change is evidence of anything")
    receipt = {"claim": knob, "before": [str(path) for path in befores],
               "status": "finding" if reason else "pass", **({"reason": reason} if reason else {})}
    if reason:
        raise Finding(receipt)
    return receipt


def run_satisfied(ctx: Any, *, project: Path | None = None, guard: Path | None = None,
                  identifier: str, check_input: bool = True,
                  agent_nodes: list[str] | None = None) -> dict[str, Any]:
    """The platform's "claim already satisfied" case: the mode once more on the brief's
    samples, copied, with the before-check told the claim no longer holds
    (`outcomes.PROBE_ENV`). It must report not reproducible, keep no after-run, write
    nothing into its copies and call no model. Writes `RECEIPT`; raises `Finding`, or
    `input_guard.InputChanged` for a write into the person's input."""
    from refactory_dsh import create_ops, input_guard, registry, sandbox
    from refactory_dsh.paths import project_for_nodes

    knob = claim_knob(ctx)
    if not knob or not identifier:
        return {}
    name = str(ctx.facts["name"])
    person = project_for_nodes()
    view = Path(project) if project is not None else None
    brief = ctx.read_json("brief.json", {}) or {}
    declared = tuple(brief.get("requires_input") or ())
    samples = create_ops._smoke_samples(ctx)
    context = create_ops._model_context(ctx)
    timeout_s = int(ctx.knob("smoke_timeout_s", sandbox.DEFAULT_MODEL_SMOKE_TIMEOUT_S))
    budget = getattr(ctx, "budget", None)
    if budget is not None:
        budget.checkpoint()
        context["budget_ledger"] = str(budget.path)
    split, _record = create_ops._smoke_split(ctx)
    model = bool(agent_nodes if agent_nodes is not None else
                 create_ops._agent_nodes(name) if view is None else
                 create_ops._agent_nodes(name, view))
    inputs = input_guard.resolve(identifier, person, None, samples=samples, declared=declared,
                                 run_root=ctx.workdir)
    if guard is None:
        input_guard.baseline(ctx.workdir, inputs)
    else:
        input_guard.window_baseline(ctx.workdir, guard, inputs)
    workdir = ctx.workdir / "smoke-claim" / uuid.uuid4().hex
    copies = workdir / "input-copies"
    overrides, _sources = input_guard.copy(inputs, copies, run_dir=workdir)
    before = input_guard.snapshot_copies(copies)
    result = sandbox.smoke(identifier, workdir, project=view or person, model=model,
                           knobs={**samples, **overrides}, model_context=context,
                           timeout_s=timeout_s, smoke_items=1,
                           env={outcomes.PROBE_ENV: outcomes.PROBE_SATISFIED}, **split)
    written = input_guard.copy_changes(before, input_guard.snapshot_copies(copies))
    if check_input:
        input_guard.check(ctx.workdir, at=guard)
    verdicts = [_verdict(path) for path in _kept(workdir, outcomes.VERDICT_FILE)]
    afters = _kept(workdir, f"claim-{outcomes.AFTER}.json")
    calls = result.payload.get("model_calls")
    problems: list[str] = []
    if not result.ok or result.payload.get("exit_ok") is False:
        problems.append("the run did not end ok: "
                        + (result.problem() if not result.ok else
                           str(result.payload.get("error") or "")))
    if outcomes.NOT_REPRODUCIBLE not in verdicts:
        problems.append(f"it did not report {outcomes.NOT_REPRODUCIBLE!r} "
                        f"(`outcomes.not_reproducible`); it reported {verdicts or 'no verdict'}")
    if afters:
        problems.append("it went on to change the input and kept an after-run")
    if written:
        problems.append("it wrote into its copy of the input: " + "; ".join(written[:3]))
    if calls:
        problems.append(f"it made {calls} model call(s); the reproduction must run, and "
                        "stop the tool, before any agent")
    reason = ("given a claim that already holds no longer (the platform's case: the "
              "before-check finds it satisfied), the mode must stop with the honest result, "
              "change nothing and call no model, but " + "; ".join(problems)) if problems else ""
    receipt = {"mode": identifier, "claim": knob, "workdir": str(workdir.resolve()),
               "verdicts": verdicts, "model_calls": calls, "written": written,
               "status": "finding" if problems else "pass",
               **({"reason": reason} if reason else {})}
    ctx.write_json(RECEIPT, receipt)
    if problems:
        checked = registry.workspace_root(view or person) / name
        if (checked / registry.ORIGIN).is_file():
            registry.record_smoke(checked, registry.SMOKE_PENDING)
        raise Finding(receipt)
    return receipt
