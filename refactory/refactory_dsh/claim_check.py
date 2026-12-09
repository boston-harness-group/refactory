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
  (`outcomes.not_reproducible`), keep no after-run and change nothing; when its
  reproduction is a test or a script, it must also call no model, so it runs before any
  paid agent call (`run_satisfied`). Only agent nodes' calls are counted: a call an op
  makes to a model API itself is not seen.
- **The checks are the tool's own.** Under the package check, `outcomes` signs the claim
  files (`outcomes.KEY_ENV`): one written by hand is refused. A deterministic before-run
  (and after-run, while its folder is there) is run again and must agree; one that
  cannot be run again is advice for the reviewers (`hygiene.advise`), not a refusal.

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
    """Every ``result/<name>`` a run kept in its own folders (its own or a data pass's),
    never one inside its copies of the input."""
    return sorted(path for path in Path(workdir).rglob(f"{outcomes.RESULT_DIR}/{name}")
                  if "input-copies" not in path.relative_to(workdir).parts)


def _verdict(path: Path) -> str:
    import json

    try:
        return str(json.loads(path.read_text()).get("verdict") or "")
    except (OSError, ValueError, AttributeError):
        return ""


def new_key() -> str:
    """A key for one package check's runs of the mode (`outcomes.KEY_ENV`)."""
    import secrets

    return secrets.token_hex(16)


def _hand_written(paths: list[Path], key: str) -> list[str]:
    """The claim files among ``paths`` that `outcomes` did not write under ``key``."""
    import json

    found = []
    for path in paths:
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            data = {}
        if not isinstance(data, dict) or not outcomes.signed_by(data, key):
            found.append(path.name)
    return found


def _original_of(invocation: dict[str, Any], copies: Path, knob: str) -> Path:
    """The input copy (``copies/knob-<k>``) the check's folder was made from (see
    `_redirect_to_immutable`): the claim's own unless another shares more top-level
    entries with the folder as it was when the check ran."""
    own = copies / f"knob-{knob}"
    listing = {str(name) for name in (invocation.get("listing") or ())}
    if not listing or not copies.is_dir():
        return own

    def shared(copy: Path) -> int:
        try:
            return len(listing & {entry.name for entry in copy.iterdir()})
        except OSError:
            return -1

    best, best_score = own, shared(own) if own.is_dir() else -1
    for copy in sorted(copies.glob("knob-*")):
        score = shared(copy)
        if copy.is_dir() and score > best_score:
            best, best_score = copy, score
    return best


def _redirect_to_immutable(invocation: dict[str, Any], smoke_workdir: Path,
                           knob: str) -> dict[str, Any]:
    """Replace a mutable worktree cwd (and matching command arguments) with the immutable
    input copy or the claim-time snapshot, so the re-run sees the state the claim was
    recorded on, not the agent's patches.

    When both ``input-copies/knob-<k>`` and ``claim-baseline`` exist, the redirect target
    is a merged scratch directory: the input copy plus any files the mode added before the
    claim (present in baseline but absent from the input copy).  Files that exist in the
    input copy are never overwritten by baseline versions.

    The script files the check ran (``invocation["files"]``, kept by
    `outcomes.run_script` while they existed) are added the same way: a check the mode
    wrote in a throwaway copy it has since removed still runs, on the original files.

    The original is the input the check's folder was copied from: the input copy whose
    top-level entries best match the folder's (``invocation["listing"]``), which need not
    be the claim's own input (D2: the claim names the defect report, the check runs in a
    copy of the repository). The claim's input is kept on a tie."""
    import shutil

    old_cwd = str(invocation.get("cwd") or "")
    input_copy = _original_of(invocation, smoke_workdir / "input-copies", knob)
    baseline = smoke_workdir / "claim-baseline"
    kept = {str(rel): str(text) for rel, text in (invocation.get("files") or {}).items()
            if isinstance(text, str) and not Path(str(rel)).is_absolute()
            and ".." not in Path(str(rel)).parts}
    missing = {rel: text for rel, text in kept.items() if not (input_copy / rel).exists()}

    if input_copy.is_dir() and (baseline.is_dir() or missing):
        merged = smoke_workdir / "merged-claim" / input_copy.name
        if not merged.is_dir():
            shutil.copytree(str(input_copy), str(merged))
            for src in (baseline.rglob("*") if baseline.is_dir() else ()):
                if not src.is_file():
                    continue
                rel = src.relative_to(baseline)
                dst = merged / rel
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
            for rel, text in missing.items():
                dst = merged / rel
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(text, encoding="utf-8")
        new_cwd = str(merged)
    elif input_copy.is_dir():
        new_cwd = str(input_copy)
    elif baseline.is_dir():
        new_cwd = str(baseline)
    else:
        return invocation

    if new_cwd == old_cwd:
        return invocation
    invocation = {**invocation, "cwd": new_cwd}
    cmd = invocation.get("cmd")
    if old_cwd and "/.refactory/worktrees/" in old_cwd and isinstance(cmd, list):
        invocation["cmd"] = [arg.replace(old_cwd, new_cwd) if old_cwd in arg else arg
                             for arg in cmd]
    return invocation


def _rerun(invocation: dict[str, Any], workdir: Path) -> dict[str, Any] | None:
    """The kept check run again, in a sandbox as the smoke ran it (`outcomes.rerun`)."""
    import json
    import os

    from refactory_dsh import sandbox

    code = ("import json\nfrom refactory_dsh import outcomes\n"
            f"run = outcomes.rerun({invocation!r}, inactivity_s=120)\n"
            "print(json.dumps(run.to_json() if run else None))\n")
    workdir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    inv_cwd = str(invocation.get("cwd") or "")
    if inv_cwd:
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{inv_cwd}:{existing}" if existing else inv_cwd
    result = sandbox.run_sandboxed(code, workdir=workdir, env=env, timeout_s=300)
    try:
        return json.loads((result.stdout or "").strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None


def check_before(ctx: Any, *, key: str = "") -> list[str]:
    """After a passing smoke: the run kept, through `outcomes`, a before-run showing the
    claim held on the brief's sample, and a deterministic check of it says the same when
    run again (the after-run too, while its folder is there). Raises `Finding` for what
    is sure; returns advice for what is not (a check that cannot be run again)."""
    knob = claim_knob(ctx)
    if not knob:
        return []
    smoke = ctx.read_json("smoke.json", {}) or {}
    workdir = Path(str(smoke.get("workdir") or ""))
    befores = _kept(workdir, f"claim-{outcomes.BEFORE}.json") if smoke.get("workdir") else []
    afters = _kept(workdir, f"claim-{outcomes.AFTER}.json") if befores else []
    advice: list[str] = []
    reason = ""
    by_hand = _hand_written([*befores, *afters, *_kept(workdir, outcomes.VERDICT_FILE)],
                            key) if key else []
    if not befores:
        reason = (f"the mode acts on the claim in `{knob}`, but its run on the brief's sample "
                  f"kept no before-run: check the claim on the original before changing "
                  f"anything, and keep it (`outcomes.record_claim(..., outcomes.BEFORE, ...)` "
                  f"writes {outcomes.RESULT_DIR}/claim-{outcomes.BEFORE}.json)")
    elif by_hand:
        reason = (f"{', '.join(sorted(set(by_hand)))} were not written by `outcomes`: keep "
                  "the claim's checks with `outcomes.record_claim` and `not_reproducible` only")
    else:
        runs = [outcomes.read_claim(path.parent.parent, outcomes.BEFORE) for path in befores]
        holding = [run for run in runs if run is not None and run.holds and not run.crashed]
        if not holding:
            run = runs[0]
            why = ("its check crashed: " + run.detail if run is not None and run.crashed
                   else "the claim did not hold: " + (run.detail if run else "unreadable"))
            reason = (f"the mode's before-run on the brief's sample does not show the claim "
                      f"in `{knob}` holding ({why}); the sample's claim must reproduce before "
                      f"a change is evidence of anything")
        else:
            reason, advice = _confirm(ctx, holding[0], afters, knob,
                                        smoke_workdir=workdir)
    receipt = {"claim": knob, "before": [str(path) for path in befores],
               "status": "finding" if reason else "pass", "advice": advice,
               **({"reason": reason} if reason else {})}
    if reason:
        raise Finding(receipt)
    from refactory_dsh import hygiene
    hygiene.advise(ctx, advice)
    return advice


def _confirm(ctx: Any, before: outcomes.ClaimRun, afters: list[Path],
             knob: str, *, smoke_workdir: Path | None = None) -> tuple[str, list[str]]:
    """Run the kept checks again and compare: a mismatch is a finding; a check that cannot
    be run again (not a test or a script, or its folder gone) is advice.

    The before-run's cwd and command arguments may point to a worktree that the agent
    patched after recording the claim. The re-run redirects them to the immutable input
    copy (``smoke_workdir/input-copies/knob-…``) or the claim-time snapshot
    (``smoke_workdir/claim-baseline``), so it reproduces the state the claim was made on."""
    if not before.deterministic or not before.invocation:
        return "", [f"the before-run of the claim in `{knob}` names no check to run again "
                    "(it is not from claim_from_tests or claim_from_script): confirm it ran"]
    invocation = dict(before.invocation)
    if smoke_workdir is not None:
        invocation = _redirect_to_immutable(invocation, smoke_workdir, knob)
    scratch = ctx.workdir / "claim-rerun"
    again = _rerun(invocation, scratch / "before")
    if again is None:
        return "", [f"the before-run's check of the claim in `{knob}` could not be run again "
                    "(its folder is gone): confirm it ran"]
    if bool(again.get("holds")) != before.holds or again.get("crashed"):
        return (f"the before-run the mode kept says the claim in `{knob}` held, but its check "
                f"run again on the original says it does not ({again.get('detail')}): keep "
                "the check's real outcome"), []
    advice = []
    for path in afters:
        after = outcomes.read_claim(path.parent.parent, outcomes.AFTER)
        if after is None or not after.deterministic or not after.invocation:
            continue
        again = _rerun(after.invocation, scratch / "after")
        if again is None:
            advice.append("the after-run's check could not be run again (its folder is "
                          "gone): confirm the result was checked")
        elif bool(again.get("holds")) != after.holds:
            return (f"the after-run the mode kept says the claim held: {after.holds}, but "
                    f"its check run again says {bool(again.get('holds'))}"), []
    return "", advice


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
    key = new_key()
    overrides, _sources = input_guard.copy(inputs, copies, run_dir=workdir)
    before = input_guard.snapshot_copies(copies)
    result = sandbox.smoke(identifier, workdir, project=view or person, model=model,
                           knobs={**samples, **overrides}, model_context=context,
                           timeout_s=timeout_s, smoke_items=1,
                           env={outcomes.PROBE_ENV: outcomes.PROBE_SATISFIED,
                                outcomes.KEY_ENV: key}, **split)
    written = input_guard.copy_changes(before, input_guard.snapshot_copies(copies))
    # Confinement (`run_confine`) re-copies inputs into the run; a write there is the same
    # offence (`run_inputs.copy_changes` checks those copies against the same baseline).
    from refactory_dsh import run_inputs
    written = written or run_inputs.copy_changes(workdir, before)
    if check_input:
        input_guard.check(ctx.workdir, at=guard)
    verdict_files = _kept(workdir, outcomes.VERDICT_FILE)
    verdicts = [_verdict(path) for path in verdict_files]
    afters = _kept(workdir, f"claim-{outcomes.AFTER}.json")
    befores = _kept(workdir, f"claim-{outcomes.BEFORE}.json")
    deterministic = any(run is not None and run.deterministic for run in (
        outcomes.read_claim(path.parent.parent, outcomes.BEFORE) for path in befores))
    calls = result.payload.get("model_calls")
    problems: list[str] = []
    by_hand = _hand_written([*befores, *afters, *verdict_files], key)
    if by_hand:
        problems.append(f"{', '.join(sorted(set(by_hand)))} were not written by `outcomes`")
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
    # A deterministic reproduction (a test or a script) runs, and stops the tool, before any
    # agent; a claim only a model can judge (a feature request) may cost a call.
    if calls and deterministic:
        problems.append(f"it made {calls} model call(s); its reproduction is a test or a "
                        "script, so it must run, and stop the tool, before any agent")
    reason = ("given a claim that already holds no longer (the platform's case: the "
              "before-check finds it satisfied), the mode must stop with the honest result "
              "and change nothing, but " + "; ".join(problems)) if problems else ""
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
