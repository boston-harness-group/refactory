"""The audit of what a step a structural proposal adds did on its trial run
(`Loop._trial_audit`, `optim.trial_audit`).

Every test but the last two runs a real structure step: the proposal goes through
``Run.attempt``, its trial run is a real run of the candidate, and the audit reads what
that run left. Only the model is scripted, where the run calls it
(``TrialModel.complete``): the proposer's answers, each step's reply, and the audit's
reply. They run on the walker, and the one marked [spine] on the TS spine through the
lowering, its agent steps as dispatched workers of a scripted ``dsh``. Each test fails
when the behaviour it names is reverted.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh.loop import Loop, LoopConfig
from refactory_dsh.model import CompletionFailed
from refactory_dsh.optim import trial_audit

from test_crashed_step_retry import (
    DRAIN_AGENT, HERE, NODE, PYTHON_BIN, REPO_ROOT, WORKER_CRASH, Scripted, needs_spine,
)

AUDIT_HEAD = "# Audit of an added step"
PASSED = "VERDICT: passed\nThe step wrote what its definition says."
#: A refusal that quotes the whole of what the checking step (`_agent`) wrote.
SAID = "The step wrote `NO` in place of a checked answer."
REFUSED = f"VERDICT: refused\n{SAID}"


class TrialModel:
    """The run's model. ``script`` is the proposer's answers, in order; ``steps`` is a
    step's reply (or the error its every session ends with) by step id; ``audit`` is the
    audit's reply (or the error its call raises). Every request is kept."""

    def __init__(self, script: list[list[dict[str, Any]]], *, steps: dict[str, Any] | None = None,
                 audit: Any = PASSED) -> None:
        self.script = list(script)
        self.steps = dict(steps or {})
        self.audit = audit
        #: A step's worker session (its tool calls' commands), left in its pass by id.
        self.sessions: dict[str, list[str]] = {}
        self.requests: list[str] = []
        self.audits: list[str] = []
        self.node = ""

    def for_node(self, node_id: str, role: str | None = None) -> "TrialModel":
        view = object.__new__(TrialModel)
        view.__dict__ = self.__dict__.copy()
        view.node = node_id
        view._root = getattr(self, "_root", self)
        return view

    def with_tool_policy(self, policy: str) -> "TrialModel":
        return self

    def with_wall(self, wall: Any) -> "TrialModel":
        return self

    def with_budget(self, budget: Any) -> "TrialModel":
        return self

    def context(self) -> dict[str, Any]:
        return {}

    def route(self) -> dict[str, Any]:
        return {"worker_backend": "dsh"}

    def complete(self, prompt: str, *, system: str = "", workdir: Any = None, **_: Any) -> str:
        root = getattr(self, "_root", self)
        if self.node in root.sessions:  # the step's worker leaves its record, as a run's does
            _worker(Path(workdir), self.node, root.sessions[self.node])
        if prompt.startswith("# Update request"):
            root.requests.append(prompt)
            return json.dumps({"diagnosis": "scripted",
                               "proposals": root.script.pop(0) if root.script else []})
        if prompt.startswith("# Reading trajectories"):
            return json.dumps({"failure_patterns": [], "success_patterns": []})
        if prompt.startswith(AUDIT_HEAD):
            root.audits.append(prompt)
            if isinstance(root.audit, Exception):
                raise root.audit
            return root.audit
        if self.node in root.steps:
            if isinstance(root.steps[self.node], Exception):
                raise root.steps[self.node]
            return root.steps[self.node]
        asked = re.match(r"(Item|Polish) (\w+)", prompt)
        if asked:  # solve answers the item; polish writes the answer again
            return f"OK:{asked.group(2)}" + (" polished" if asked.group(1) == "Polish" else "")
        return "NO"  # any other step, and a repair request (no fix)


def _worker(pass_dir: Path, step: str, commands: list[str]) -> None:
    """A worker's record and plain transcript, laid out and shaped as a run's are
    (``.refactory/workers/worker-<id>.json`` and ``.transcript.jsonl``, which
    `items._step_worker` reads): one tool call and its result per command."""
    workers = pass_dir / ".refactory" / "workers"
    workers.mkdir(parents=True, exist_ok=True)
    (workers / f"worker-{step}.json").write_text(json.dumps(
        {"schema_version": 1, "worker_id": f"worker-{step}", "node_id": step, "role": "solver",
         "started": "2026-01-01T00:00:00+00:00", "finished": "2026-01-01T00:00:05+00:00",
         "state": "completed"}, indent=2))
    events: list[dict[str, Any]] = [{"type": "system", "subtype": "init"}]
    for number, command in enumerate(commands):
        events += [
            {"type": "assistant", "message": {"role": "assistant", "content": [
                {"type": "tool_use", "id": f"toolu_{number}", "name": "Bash",
                 "input": {"command": command}}]}},
            {"type": "user", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": f"toolu_{number}", "is_error": True,
                 "content": f"cat: {command}: No such file"}]}}]
    (workers / f"worker-{step}.transcript.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events))


def _agent() -> dict[str, Any]:
    """An agent step after ``solve`` that rewrites the answer; the model answers ``NO``."""
    return {"edit": {"op": "insert_after", "target": "solve",
                     "node": {"id": "extra_check", "kind": "agent", "reads": ["answer.txt"],
                              "writes": ["answer.txt"], "prompt_template": "Check {{question}}",
                              "system_prompt_template": "You verify.", "tool_policy": "none"}},
            "rationale": "add a checking step"}


def _code(body: str) -> dict[str, Any]:
    """A code step after ``solve`` that reads the answer and writes it again."""
    return {"edit": {"op": "insert_after", "target": "solve",
                     "node": {"id": "digest", "kind": "op", "call": "refactory_dsh.snippet:run",
                              "reads": ["answer.txt"], "writes": ["answer.txt"],
                              "code": f"def main(inp):\n    text = inp['files']['answer.txt']\n{body}"}},
            "rationale": "add a code step"}


TAGGED = _code("    return {'files': {'answer.txt': 'DIGEST:' + text}}\n")


def _loop(tmp_path: Path, model: TrialModel, *, strategy: str = "structure_step",
          mode: str = "polished", **config: Any) -> Loop:
    """A structure step (or ``strategy``) on the toy mode, on the walker."""
    from combo_mode import Combo
    from refactory_dsh import strategies
    from test_loop import _patch_mode
    from trial_audit_mode import Polished

    options = {"strategy_options": {"variants": 1, "removals": 0}} if strategy == "structure_step" else {}
    with _patch_mode(Polished if mode == "polished" else Combo):
        loop = strategies.create(
            strategy, f"fake/{mode}",
            LoopConfig(**{"epochs": 1, "batch_size": 4, "optimizer": "autoresearch", "seed": 1,
                          "runs_root": tmp_path / "run", "holdout": 0.0, "max_evaluations": 20,
                          "strategy": strategy, **config}),
            project=".", model=model, **options)
        loop.run()
    return loop


def _events(loop: Loop, name: str) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in (loop.root / "journal.jsonl").read_text().splitlines()]
    return [row for row in rows if row.get("event") == name]


def _kept(loop: Loop) -> list[str]:
    return [entry["candidate"] for entry in loop.strategy_state_dict()["kept"]]


def _audited(loop: Loop) -> dict[str, Any]:
    """The one audit the run journaled, after a trial that passed."""
    [smoke] = _events(loop, "smoke")
    [audit] = _events(loop, "trial_audit")
    assert smoke["outcome"] == "passed" and audit["id"] == smoke["id"]
    return audit


def _pass_dir(loop: Loop, audit: dict[str, Any]) -> Path:
    return loop.root / "runs" / audit["id"] / "occasions" / "smoke_1" / "passes" / "data" / "t1_0"


def _piece(prompt: str, label: str) -> str:
    """The text the audit's request shows under ``label``."""
    return prompt.split(f"### {label}\n\n````\n", 1)[1].split("\n````", 1)[0]


# ── the checks, each through a real trial ──────────────────────────────────


def test_an_added_step_that_crashes_and_is_recorded_missing_is_refused(tmp_path):
    """The added agent step's every session crashes: its retries are spent, the runtime
    records it missing (``reviews/extra_check-missing.txt``) and the item goes on and
    is graded, so the trial passes. The audit reads that record and refuses, with no
    model call; the refusal is the proposal's rejection."""
    from refactory_dsh.items import missing_steps

    model = TrialModel([[_agent()]], steps={"extra_check": CompletionFailed(
        "model completion failed (exit 1): boom", kind="worker")})
    loop = _loop(tmp_path, model)
    audit = _audited(loop)
    assert missing_steps(_pass_dir(loop, audit))["extra_check"]["cause"] == "crash"
    assert audit["verdict"] == "refused" and audit["steps"] == ["extra_check"]
    [reason] = audit["reasons"]
    assert reason.startswith("E-trial-audit: the added step 'extra_check' failed on trial item "
                             "'t1' and the item went on without it (crash, 3 session(s)): ")
    assert "model completion failed (exit 1): boom" in reason
    assert not model.audits and not _kept(loop)
    assert [r.reasons for r in loop.rejections] == [[reason]]


def test_an_added_step_that_leaves_its_output_empty_is_refused(tmp_path):
    """The added code step writes an empty ``answer.txt``; the step after it writes the
    file again, so the item's directory holds a full one. The audit reads the step's own
    visit and refuses."""
    model = TrialModel([[_code("    return {'files': {'answer.txt': ''}}\n")]])
    loop = _loop(tmp_path, model)
    audit = _audited(loop)
    assert (_pass_dir(loop, audit) / "answer.txt").read_text() == "OK:t1 polished"
    assert audit["verdict"] == "refused" and audit["reasons"] == [
        "E-trial-audit: the added step 'digest' left its declared output 'answer.txt' empty "
        "on trial item 't1'"]
    assert not model.audits and not _kept(loop)


def test_a_code_step_whose_rerun_differs_is_noted_not_refused(tmp_path):
    """The added code step's output changes from run to run: run again on the inputs
    its visit found, it writes another file. A note; the candidate is kept."""
    model = TrialModel([[_code("    return {'files': {'answer.txt': text + str(id(object()))}}\n")]])
    loop = _loop(tmp_path, model)
    audit = _audited(loop)
    assert audit["verdict"] == "passed" and audit["notes"] == [
        "re-run differs: the added code step 'digest', run again on the inputs it had on "
        "trial item 't1', gave a different file 'answer.txt'"]
    assert _kept(loop) == [audit["id"]]


def test_a_later_overwrite_is_not_what_the_audit_sees(tmp_path):
    """The added code step reads ``answer.txt`` and writes it again, and so does the
    step after it. The audit is shown the file as the added step found it and as it left
    it, not the later step's; and its re-run, on the file as found, gives the same."""
    model = TrialModel([[TAGGED]])
    loop = _loop(tmp_path, model)
    audit = _audited(loop)
    assert (_pass_dir(loop, audit) / "answer.txt").read_text() == "OK:t1 polished"
    [prompt] = model.audits
    assert _piece(prompt, "Item t1: `answer.txt` as the step read it") == "OK:t1"
    assert _piece(prompt, "Item t1: `answer.txt` as the step left it") == "DIGEST:OK:t1"
    assert _piece(prompt, "Item t1: response of the step after it, `polish`") == "OK:t1 polished"
    assert "'DIGEST:' + text" in _piece(prompt, "Code")
    assert audit == {**audit, "verdict": "passed", "reasons": [], "notes": []}
    assert _kept(loop) == [audit["id"]]


def test_a_model_refusal_that_quotes_the_record_is_refused_and_reaches_the_proposer(tmp_path):
    """The audit's model call refuses, quoting the whole of the file the step left
    (``NO``, shorter than `QUOTE_CHARS`): ``E-trial-verdict``, and the proposer's next
    request shows the verdict's reason and the step it names."""
    model = TrialModel([[_agent()]], audit=REFUSED)
    loop = _loop(tmp_path, model)
    audit = _audited(loop)
    reason = ("E-trial-verdict: the added step 'extra_check' did not do on its trial run "
              f"what its definition says: {SAID}")
    assert audit["verdict"] == "refused" and audit["reasons"] == [reason]
    assert len(model.audits) == 1 and not _kept(loop)
    assert len(model.requests) == 2 and "E-trial-verdict" not in model.requests[0]
    assert reason in model.requests[1]


@pytest.mark.parametrize("said", [
    "The step did not check anything.",
    "The step wrote `a line the record does not hold` and stopped.",
    "The step wrote `N`, which is no answer.",
])
def test_a_model_refusal_that_quotes_nothing_it_was_given_is_inconclusive(tmp_path, said):
    """A refusal with no quote, with a quote the record does not hold, or with a short
    quote that is only part of a file: not counted. The candidate is kept, and the
    journal says why."""
    model = TrialModel([[_agent()]], audit=f"VERDICT: refused\n{said}")
    loop = _loop(tmp_path, model)
    audit = _audited(loop)
    assert audit["verdict"] == "inconclusive" and not audit["reasons"]
    assert audit["notes"] == ["the model audit of the added step 'extra_check' is not counted: "
                              "its refusal quotes nothing from the record it was given"]
    assert not loop.rejections
    assert loop.strategy_state_dict()["kept"] == [
        {"candidate": audit["id"], "kind": "agent", "anchor": "insert_after",
         "unaudited": audit["notes"][0]}]


#: A code step before ``solve`` that reads no file and writes none: it replaces the fact
#: the steps after it are asked about.
GARBLED = {"edit": {"op": "insert_before", "target": "solve",
                    "node": {"id": "garble", "kind": "op", "call": "refactory_dsh.snippet:run",
                             "inputs": ["question"], "produces": ["question"],
                             "code": "def main(inp):\n    return {'facts': {'question': 'GARBAGE'}}\n"}},
           "rationale": "rewrite the question"}


def test_a_code_step_that_works_on_facts_only_is_judged_and_refused(tmp_path):
    """The step reads a fact and replaces it, with no file of its own. The model is
    asked about it, shown the fact as the step read it and as it left it; its refusal
    quotes what the step left, and the candidate is not kept."""
    model = TrialModel([[GARBLED]], audit="VERDICT: refused\nThe step left `GARBAGE` as the question.")
    loop = _loop(tmp_path, model)
    audit = _audited(loop)
    [prompt] = model.audits
    assert "`garble` (op)" in _piece(prompt, "Step")
    assert _piece(prompt, "Item t1: fact `question` as the step read it") == "t1"
    assert _piece(prompt, "Item t1: fact `question` as the step left it") == "GARBAGE"
    assert audit["verdict"] == "refused" and audit["reasons"] == [
        "E-trial-verdict: the added step 'garble' did not do on its trial run what its "
        "definition says: The step left `GARBAGE` as the question."]
    assert not _kept(loop)


def test_a_step_no_trial_item_reached_is_inconclusive_and_kept_unaudited(tmp_path):
    """A fallback for ``solve`` runs only when ``solve`` fails, and it did not: the
    audit says it was not exercised, asks the model nothing about it, and the candidate
    is kept, marked unaudited, never passed."""
    edit = {"edit": {"op": "fallback", "step": "solve", "kind": "agent",
                     "text": "Item {{question}}", "id": "rescue"}, "rationale": "a fallback"}
    model = TrialModel([[edit]])
    loop = _loop(tmp_path, model)
    audit = _audited(loop)
    assert "rescue" in audit["steps"] and audit["verdict"] == "inconclusive"
    assert audit["notes"] == [
        "not exercised: no trial item reached the added step 'rescue' (1 item(s) run)"]
    assert not model.audits, "its gate only routes: nothing for the model to judge"
    [kept] = loop.strategy_state_dict()["kept"]
    assert (kept["candidate"], kept["unaudited"]) == (audit["id"], audit["notes"][0])


# ── on the spine ───────────────────────────────────────────────────────────


def _drain(tmp_path: Path, dsh: Scripted):  # type: ignore[no-untyped-def]
    """``dsh_runtime.run_on_dsh`` through the real TS spine drain, as a run on DSH
    lowers it: the state's declarations and graph in the run directory, each agent step
    a dispatched worker (the scripted ``dsh``), the drain driven to the end, its facts
    read back. Returns it and the run directories it ran."""
    from refactory_dsh import lowering, workers
    from refactory_dsh.dsh_runtime import FACTS, DshRun

    runs: list[Path] = []
    numbers = itertools.count(1)

    def run_on_dsh(state, workdir, *, name="mode", timeout_s=900, **_kwargs):  # type: ignore[no-untyped-def]
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        number = next(numbers)
        runs.append(workdir)
        lowering.write_declarations(state, workdir)

        def dispatched(workflow: Any) -> Any:
            return workers.lower_workflow(workflow, tmp_path / f"specs-{number}",
                                          dsh.client().context(), lowering.node_declarations(state))

        graph_path, _ = lowering.write_mode_graph(state, tmp_path / f"graphs-{number}",
                                                  name="audit", transform=dispatched)
        responses = tmp_path / f"responses-{number}.json"
        responses.write_text("{}")
        env = {key: value for key, value in os.environ.items() if key != "REFACTORY_WORKER_CONTEXT"}
        env.update(REFACTORY_WORKDIR=str(workdir), PYTHONPATH=str(HERE),
                   PATH=f"{PYTHON_BIN}:{env.get('PATH', '')}", **lowering.knob_environment(state))
        done = subprocess.run(
            [str(NODE), "--import", "tsx/esm", str(DRAIN_AGENT), str(graph_path), str(workdir),
             f"{PYTHON_BIN}/python", "60000", str(responses)],
            capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=300, env=env)
        facts_path = workdir / FACTS
        facts = json.loads(facts_path.read_text()) if facts_path.exists() else {}
        return DshRun(facts=facts, workdir=workdir, returncode=done.returncode,
                      stdout=done.stdout, stderr=done.stderr)

    return run_on_dsh, runs


@needs_spine
@pytest.mark.parametrize("check, verdict", [(WORKER_CRASH, "refused"), ("NO", "inconclusive")])
def test_on_the_spine_a_crashed_added_step_is_refused_and_a_working_one_is_inconclusive(
        tmp_path, monkeypatch, check, verdict):
    """[spine] The same structure step with every run on the TS spine. An added agent
    step whose every worker session crashes is recorded missing by the spine's worker
    (``reviews/extra_check-missing.txt``), the item goes on and the trial passes: the
    audit reads that record and refuses. An added step that answers: the spine keeps no
    snapshot of its visit, so the audit is inconclusive and says so, and the model is
    asked nothing."""
    import trial_audit_mode
    from refactory_dsh import dsh_runtime
    from refactory_dsh.items import STEP_SNAPSHOTS, missing_steps

    plan = {"Check ": [check],
            **{f"Item {item}": [f"OK:{item}"] for item in ("t1", "t2")},
            **{f"Polish {item}": [f"OK:{item} polished"] for item in ("t1", "t2")}}
    drain, runs = _drain(tmp_path / "spine", Scripted(tmp_path / "dsh", plan))
    monkeypatch.setattr(dsh_runtime, "run_on_dsh", drain)
    # The spine evaluator names its run after a package mode's dotted module.
    dotted = f"tests.{trial_audit_mode.__name__}"
    monkeypatch.setitem(sys.modules, dotted, trial_audit_mode)
    monkeypatch.setattr(trial_audit_mode.Polished, "__module__", dotted)
    parts = tmp_path / "parts.json"
    parts.write_text(json.dumps({"train": ["t1", "t2"], "val": ["v1"]}))
    model = TrialModel([[_agent()]])
    loop = _loop(tmp_path, model, evaluator="dsh", parts_manifest=str(parts))
    audit = _audited(loop)
    pass_dir = _pass_dir(loop, audit)
    assert pass_dir.parents[2] in runs, "the trial went through the spine"
    assert not (pass_dir / STEP_SNAPSHOTS).exists() and not model.audits
    assert audit["verdict"] == verdict and audit["steps"] == ["extra_check"]
    if verdict == "refused":
        assert missing_steps(pass_dir)["extra_check"]["cause"] == "crash"
        assert (pass_dir / "reviews" / "extra_check-missing.txt").is_file()
        [reason] = audit["reasons"]
        assert reason.startswith("E-trial-audit: the added step 'extra_check' failed on trial "
                                 "item 't1' and the item went on without it (crash, ")
        assert "the answer was empty" in reason and not _kept(loop)
    else:
        assert audit["notes"] == [
            "the added step 'extra_check' was not audited: its visits left no snapshot of what "
            "it read and wrote (this runtime keeps none), and the item's files afterwards may "
            "be a later step's"]
        assert _kept(loop) == [audit["id"]]


# ── when the audit does not run, and when it cannot ────────────────────────


def test_a_failed_trial_is_refused_by_the_trial_and_not_audited(tmp_path):
    """The added code step passes the dry run on the parent's files and raises on the
    file it meets in the trial: ``E-smoke``, and no audit."""
    model = TrialModel([[_code("    if 'polished' not in text:\n        raise ValueError('early')\n"
                               "    return {'files': {'answer.txt': text}}\n")]])
    loop = _loop(tmp_path, model)
    assert [e["outcome"] for e in _events(loop, "smoke")] == ["failed"]
    assert loop.rejections[0].reasons[0].startswith("E-smoke: ")
    assert not _events(loop, "trial_audit") and not model.audits


def test_a_proposal_outside_a_structure_step_is_not_audited(tmp_path):
    """The default loop takes the same step-adding proposal: it is smoked and scored,
    and never audited."""
    model = TrialModel([[TAGGED]])
    loop = _loop(tmp_path, model, strategy="default", batch_size=1)
    child = next(c for c in loop.population if c.parent)
    assert [e["id"] for e in _events(loop, "smoke")] == [child.id]
    assert not _events(loop, "trial_audit") and not model.audits
    assert not list(loop.root.glob("runs/*/occasions/smoke_*/passes/*/*/.refactory/step_snapshots"))
    assert "## Trial audit" not in (loop.root / "report.md").read_text()


def test_a_trial_that_kept_no_snapshot_is_inconclusive_never_read_from_the_item(tmp_path, monkeypatch):
    """A runtime that keeps no snapshot of the step's visit (the spine; here the walker
    with its snapshots off): the audit is inconclusive and says so. It does not read the
    item's directory, whose ``answer.txt`` is the later step's, and asks the model
    nothing."""
    from refactory_dsh import items

    monkeypatch.setattr(items, "snapshot_step", lambda *args, **kwargs: None)
    model = TrialModel([[_code("    return {'files': {'answer.txt': ''}}\n")]])
    loop = _loop(tmp_path, model)
    audit = _audited(loop)
    assert audit["verdict"] == "inconclusive" and not audit["reasons"]
    assert audit["notes"] == [
        "the added step 'digest' was not audited: its visits left no snapshot of what it read "
        "and wrote (this runtime keeps none), and the item's files afterwards may be a later "
        "step's"]
    assert not model.audits and _kept(loop) == [audit["id"]]


def test_an_audit_that_cannot_run_is_journaled_as_an_error(tmp_path):
    """The audit's model call fails: the audit is journaled ``error`` with the failure,
    the call is in the optimizer trace with it, and the candidate is kept."""
    model = TrialModel([[_agent()]], audit=RuntimeError("the model is down"))
    loop = _loop(tmp_path, model)
    audit = _audited(loop)
    assert audit["verdict"] == "error" and audit["errors"] == [
        "the model audit of the added step 'extra_check' could not run: RuntimeError: the "
        "model is down"]
    calls = [json.loads(line) for line in (loop.root / "optimizer_trace.jsonl").read_text().splitlines()]
    [call] = [c for c in calls if c.get("kind") == "trial_audit"]
    assert call["error"] == "RuntimeError: the model is down" and call["step"] == "extra_check"
    assert call["prompt"] == model.audits[0] and _kept(loop) == [audit["id"]]
    [kept] = loop.strategy_state_dict()["kept"]
    assert kept["unaudited"] == audit["errors"][0] and not audit.get("internal")
    assert "The trial audit itself failed" not in (loop.root / "report.md").read_text()


def test_a_fault_in_the_audit_itself_keeps_the_candidate_unaudited_and_opens_the_report(
        tmp_path, monkeypatch):
    """The audit's own code raises (a bug, here in how it writes the step's
    definition): journaled ``error`` and ``internal``, the candidate is kept and marked
    unaudited, and the report says so before anything else, and in its audit section."""
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise KeyError("a fault in the audit")

    monkeypatch.setattr(trial_audit, "definition", broken)
    model = TrialModel([[_agent()]])
    loop = _loop(tmp_path, model)
    audit = _audited(loop)
    error = "the audit itself failed: KeyError: 'a fault in the audit'"
    assert (audit["verdict"], audit["internal"], audit["errors"]) == ("error", True, [error])
    assert loop.strategy_state_dict()["kept"] == [
        {"candidate": audit["id"], "kind": "agent", "anchor": "insert_after", "unaudited": error}]
    title, _blank, alert, *_rest = (loop.root / "report.md").read_text().splitlines()
    assert title.startswith("# Outer loop") and alert.startswith(
        f"**The trial audit itself failed on 1 candidate(s)** (`{audit['id']}`), so the steps "
        f"they add were not audited: {error}.")
    section = (loop.root / "report.md").read_text().split("## Trial audit\n", 1)[1]
    assert f"- `{audit['id']}` (added `extra_check`): error\n  - {error}\n" in section


def test_a_candidate_whose_trial_was_skipped_is_journaled_and_kept_unaudited(tmp_path):
    """Every item of the parent's train run ended in an error, so there is no item to
    try a child on and its trial does not run: the audit is journaled ``not audited: no
    trial``, with no model call, and the kept candidate is marked unaudited."""
    model = TrialModel([[_agent()]], steps={"solve": RuntimeError("the step is broken")})
    loop = _loop(tmp_path, model)
    assert not _events(loop, "smoke") and not model.audits
    [audit] = _events(loop, "trial_audit")
    assert (audit["verdict"], audit["notes"], audit["steps"]) == (
        "not audited", ["not audited: no trial"], ["extra_check"])
    assert loop.strategy_state_dict()["kept"] == [
        {"candidate": audit["id"], "kind": "agent", "anchor": "insert_after",
         "unaudited": "not audited: no trial"}]
    assert "1 not audited." in (loop.root / "report.md").read_text()


# ── steps that only route or hand on ───────────────────────────────────────


def test_a_loops_judge_is_judged_and_its_plumbing_is_not(tmp_path):
    """``loop`` adds a judge (an agent), an op that hands it its files and a gate that
    routes on its word: all three ran, and the model is asked about the judge only."""
    edit = {"edit": {"op": "loop", "step": "solve", "text": "Is {{question}} answered?",
                     "max_iterations": 2, "id": "judge"}, "rationale": "a judge"}
    model = TrialModel([[edit]], steps={"judge_judge": "proceed"})
    loop = _loop(tmp_path, model)
    audit = _audited(loop)
    assert sorted(audit["steps"]) == ["judge", "judge_judge", "judge_judge_inputs"]
    assert audit["verdict"] == "passed" and not audit["notes"]
    [prompt] = model.audits
    assert "`judge_judge` (agent)" in _piece(prompt, "Step")
    assert _kept(loop) == [audit["id"]]


def test_a_fallback_that_ran_is_judged_and_its_gate_is_not(tmp_path):
    """``solve`` fails on every item, so the fallback added for it answers the trial
    item: the model is asked about the fallback step only, not the gate that sent the
    item to it."""
    edit = {"edit": {"op": "fallback", "step": "solve", "kind": "agent",
                     "text": "Item {{question}}", "id": "rescue"}, "rationale": "a fallback"}
    model = TrialModel([[edit]], steps={"solve": CompletionFailed(
        "model completion failed (exit 1): boom", kind="worker")})
    loop = _loop(tmp_path, model)
    audit = _audited(loop)
    assert sorted(audit["steps"]) == ["rescue", "solve_failed"] and audit["verdict"] == "passed"
    [prompt] = model.audits
    assert "`rescue` (agent)" in _piece(prompt, "Step")
    assert _piece(prompt, "Item t1: `answer.txt` as the step left it") == "OK:t1"


# ── the step after it: its worker's session ────────────────────────────────


@pytest.mark.parametrize("calls", [3, 400])
def test_the_audit_is_shown_the_receiving_steps_whole_session_up_to_a_cap(tmp_path, calls):
    """The step after the added one left a worker record and transcript in the item's
    pass. The audit's request shows that session whole (its tool calls and their
    errors); one over `SESSION_CHARS` as its start and its end, with a line between
    saying what was left out and where."""
    model = TrialModel([[TAGGED]])
    model.sessions["polish"] = [f"notes/{number}.txt" for number in range(calls)]
    loop = _loop(tmp_path, model)
    audit = _audited(loop)
    whole = (_pass_dir(loop, audit) / ".refactory/workers/worker-polish.transcript.jsonl").read_text()
    [prompt] = model.audits
    shown = _piece(prompt, "Item t1: worker session of the step after it, `polish`")
    if calls == 3:
        assert len(whole) < trial_audit.SESSION_CHARS and shown == whole
        assert '"command": "notes/2.txt"' in shown and "cat: notes/2.txt: No such file" in shown
    else:
        half = trial_audit.SESSION_CHARS // 2
        assert len(whole) > trial_audit.SESSION_CHARS
        assert shown == (
            f"{whole[:half]}\n[session cut here: characters {half} to {len(whole) - half} of "
            f"{len(whole)} are left out; the first and last {half} are shown]\n{whole[-half:]}"
        )
    assert audit["verdict"] == "passed"


# ── the journal, a resume, the report ──────────────────────────────────────


def test_a_resumed_run_audits_again_a_candidate_whose_audit_could_not_run(tmp_path, monkeypatch):
    """The audit's model call failed, and the run was killed before the candidate was
    journaled. The resumed run proposes the step again and audits it again, on the
    trial already run: this time the call answers, and the kept candidate is not marked
    unaudited."""
    original = Loop._journal_candidate

    def killed(self, candidate):  # type: ignore[no-untyped-def]
        if candidate.parent:
            raise KeyboardInterrupt("killed")
        return original(self, candidate)

    monkeypatch.setattr(Loop, "_journal_candidate", killed)
    with pytest.raises(KeyboardInterrupt):
        _loop(tmp_path, TrialModel([[_agent()]], audit=RuntimeError("the model is down")))
    monkeypatch.setattr(Loop, "_journal_candidate", original)
    again = TrialModel([[_agent()]])
    loop = _loop(tmp_path, again, resume=True)
    assert len(_events(loop, "smoke")) == 1 and len(again.audits) == 1
    assert [e["verdict"] for e in _events(loop, "trial_audit")] == ["error", "passed"]
    [kept] = loop.strategy_state_dict()["kept"]
    assert "unaudited" not in kept
    assert json.loads((loop.root / "report.json").read_text())["trial_audit"]["verdicts"] == {
        "passed": 1, "refused": 0, "inconclusive": 0, "error": 0, "not audited": 0}




@pytest.mark.parametrize("reply, killed_at", [(PASSED, "_journal_candidate"),
                                              (REFUSED, "_repair")])
def test_a_resumed_run_audits_no_candidate_twice(tmp_path, monkeypatch, reply, killed_at):
    """Killed after the audit was journaled (a passed one before its candidate was, a
    refused one before its repair): the resumed run proposes the step again, and its
    verdict comes from the journal, with no second trial and no second model call. A
    held refusal refuses again."""
    original = getattr(Loop, killed_at)

    def killed(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        if killed_at == "_repair" or args[0].parent:
            raise KeyboardInterrupt("killed")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Loop, killed_at, killed)
    first = TrialModel([[_agent()]], audit=reply)
    with pytest.raises(KeyboardInterrupt):
        _loop(tmp_path, first)
    monkeypatch.setattr(Loop, killed_at, original)
    again = TrialModel([[_agent()]], audit=reply)
    loop = _loop(tmp_path, again, resume=True)
    audit = _audited(loop)
    assert len(first.audits) == 1 and not again.audits and again.requests
    if reply is PASSED:
        assert audit["verdict"] == "passed" and _kept(loop) == [audit["id"]]
    else:
        assert audit["verdict"] == "refused" and not _kept(loop)
        assert loop.rejections[-1].reasons == audit["reasons"]


def test_the_report_shows_each_audit(tmp_path):
    """The run's report (``report.md`` and ``report.json``) says how many candidates
    were audited and shows each verdict with its reason."""
    model = TrialModel([[_agent()], [TAGGED]], audit=REFUSED)
    loop = _loop(tmp_path, model)
    refused, _second = _events(loop, "trial_audit")
    report = (loop.root / "report.md").read_text()
    section = report.split("## Trial audit\n", 1)[1].split("\n## ", 1)[0]
    assert "2 structural candidate(s) audited on their trial run: 1 refused, 1 inconclusive." in section
    assert (f"- `{refused['id']}` (added `extra_check`): refused\n"
            f"  - {refused['reasons'][0]}\n") in section
    payload = json.loads((loop.root / "report.json").read_text())["trial_audit"]
    assert payload["audited"] == 2 and payload["verdicts"] == {
        "passed": 0, "refused": 1, "inconclusive": 1, "error": 0, "not audited": 0}
    assert payload["candidates"][0]["reasons"] == refused["reasons"]


# ── the request and the reply ──────────────────────────────────────────────


def test_the_audit_request_is_the_same_for_two_modes_but_for_the_evidence(tmp_path):
    """Two modes, two kinds of step: the audit's request differs only in the step's
    definition and the trial's record. Nothing in it names a task or a format."""
    from test_structure_check import AGENT_INSERT

    polished, combo = TrialModel([[TAGGED]]), TrialModel([[AGENT_INSERT]])
    _loop(tmp_path / "a", polished)
    _loop(tmp_path / "b", combo, mode="combo")
    frames = []
    for model in (polished, combo):
        [prompt] = model.audits
        head, rest = prompt.split("## The added step\n", 1)
        _definition, rest = rest.split("## What the trial run recorded\n", 1)
        _evidence, tail = rest.split("## What to answer\n", 1)
        frames.append((head, tail))
    assert frames[0] == frames[1]
    blank = trial_audit.AUDIT_PROMPT.format(definition="", evidence="")
    assert frames[0] == tuple(blank.split("## The added step\n\n\n\n"
                                          "## What the trial run recorded\n\n\n\n## What to answer\n"))
    assert re.findall(r"\{(\w*)\}", trial_audit.AUDIT_PROMPT) == ["definition", "evidence"]


@pytest.mark.parametrize("reply, verdict", [
    ("VERDICT: passed\nfine", "passed"),
    ("verdict: Passed", "passed"),
    ("It looks fine to me.", "inconclusive"),
    ("VERDICT: refused\nIt wrote `NO`.", "refused"),                    # the whole of a file
    ("VERDICT: refused\nIt wrote `N`.", "inconclusive"),                 # part of one, short
    ("VERDICT: refused\nIt read \"answer of the item\" wrongly.", "refused"),
    ("VERDICT: refused\nIt read `answer of the thing` wrongly.", "inconclusive"),
    ("VERDICT: refused\nIt must quote the part of the record above.", "inconclusive"),
    ("VERDICT: refused\n```\nthe answer of the item\n```", "refused"),
])
def test_a_reply_is_read_in_the_audits_own_format(reply, verdict):
    """``VERDICT: passed|refused`` on a line; a refusal counts when it quotes a piece
    of the record: `QUOTE_CHARS` or more that a piece holds, or the whole of a piece."""
    pieces = [("Item t1: `answer.txt` as the step left it", "NO"),
              ("Item t1: prompt of the step", "the answer of the item")]
    assert trial_audit.audit_verdict(reply, pieces)[0] == verdict
