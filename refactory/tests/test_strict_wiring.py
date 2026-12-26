"""The runtime enforces the wiring a structural proposal declares.

1. **Declared facts**: a code op that declares a fact and does not return it is refused,
   as a declared file it does not write is.
2. **Unfilled slots**: on a structure step's trial run, an unfilled ``{{slot}}`` in the
   prompt of a step the proposal added or changed fails the trial, naming the slot and
   the step that declares the fact. Any other run keeps the warning.
3. **Writes-only steps**: a new step that declares the files it writes and no fact makes
   no fact; the step that receives its work reads each file and is told of it in one line.
4. **Route reasons**: a route's reason reaches the step its way chose, as a loop's
   reaches the step it goes back to.

The run tests go through a real run of the toy mode on the walker and, marked [spine],
on the TS spine through the lowering with each agent step a dispatched worker of a
scripted ``dsh``. The trial tests run a real structure step; only the model is scripted.
Both trial errors come back as ``E-smoke``, go to the slim repair call once, and the
repaired proposal is tried again and kept. Each test fails when the behaviour it names
is reverted.
"""

from __future__ import annotations

import dataclasses

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import snippet
from refactory_dsh.items import STRICT_SLOTS
from refactory_dsh import task as task_module
from refactory_dsh.nn import ExecutionError, execute
from refactory_dsh.nn import edits as nn_edits
from refactory_dsh.nn.graph import Graph

from refactory_dsh.model import CompletionFailed

from test_crashed_step_retry import WORKER_CRASH, Scripted, needs_spine
from test_trial_audit import TrialModel, _drain, _events, _kept, _loop

RUNTIMES = ["walker", pytest.param("spine", marks=needs_spine)]
REPAIR_HEAD = "# Repair a refused proposal"
FEEDBACK = "## Feedback for this visit"


# ── running the toy mode ──────────────────────────────────────────────────


def _seed() -> dict[str, Any]:
    from trial_audit_mode import Polished

    return Polished().state_dict()


def _knobs(state: dict[str, Any]) -> dict[str, Any]:
    return {name: entry["value"] for name, entry in (state.get("knobs") or {}).items()
            if isinstance(entry, dict) and "value" in entry}


def _run(runtime: str, state: dict[str, Any], tmp_path: Path, plan: dict[str, list[str]]
         ) -> tuple[Scripted, Path, Any]:
    """Run ``state`` on item ``t1`` on ``runtime``, its agent steps answered by a scripted
    ``dsh`` (``plan``: answers by a piece of the prompt): the ``dsh`` (it keeps each
    prompt it was sent, `_sent`), the item's directory, and its error text or None."""
    dsh = Scripted(tmp_path / "dsh", plan)
    run = tmp_path / runtime
    task_module.make_manifest(run, train_ids=["t1"])
    task_module.write_subset(run, task_module.TRAIN, 0.0)
    if runtime == "walker":
        result = execute(Graph.from_state(state["graph"]), run, model=dsh.client(),
                         knobs=_knobs(state), max_steps=400)
        scores = result.facts.get("item_scores") or []
    else:
        drain, _runs = _drain(tmp_path / "lowered", dsh)
        done = drain(state, run)
        scores = done.facts.get("item_scores") or []
    [item] = list(run.glob("passes/data/t1_*"))
    [score] = scores
    return dsh, item, score.get("error_text") or score.get("error")


def _sent(dsh: Scripted, key: str) -> list[str]:
    """The prompts item ``t1``'s step whose prompt holds ``key`` was sent."""
    return [prompt for prompt in dsh.prompts(key) if f"{key}t1" in prompt]


def _trial(tmp_path: Path, monkeypatch: Any, runtime: str, model: TrialModel,
           answers: dict[str, list[str]] | None = None, train: tuple[str, ...] = ("t1", "t2")) -> Any:
    """One structure step on the toy mode on ``runtime``, as ``test_trial_audit`` runs it
    (``answers``: more of the spine's scripted replies, by a piece of the prompt;
    ``train``: the spine run's train items)."""
    if runtime == "walker":
        return _loop(tmp_path, model)
    import trial_audit_mode
    from refactory_dsh import dsh_runtime

    plan = {**(answers or {}), "Check ": ["OK:t1 checked"], "Item ": ["OK:t1"],
            "Polish ": ["OK:t1 polished"]}
    drain, _runs = _drain(tmp_path / "spine", Scripted(tmp_path / "dsh", plan))
    monkeypatch.setattr(dsh_runtime, "run_on_dsh", drain)
    dotted = f"tests.{trial_audit_mode.__name__}"
    monkeypatch.setitem(sys.modules, dotted, trial_audit_mode)
    monkeypatch.setattr(trial_audit_mode.Polished, "__module__", dotted)
    parts = tmp_path / "parts.json"
    parts.write_text(json.dumps({"train": list(train), "val": ["v1"]}))
    return _loop(tmp_path, model, evaluator="dsh", parts_manifest=str(parts))


class RepairingModel(TrialModel):
    """`TrialModel` whose slim repair call answers with ``fix`` (the fixed edits); each
    repair request is kept."""

    def __init__(self, script: list[list[dict[str, Any]]], fix: list[dict[str, Any]]) -> None:
        super().__init__(script)
        self.fix = fix
        self.repairs: list[str] = []

    def for_node(self, node_id: str, role: str | None = None) -> "RepairingModel":
        view = super().for_node(node_id, role)
        view.__class__ = RepairingModel
        return view  # type: ignore[return-value]

    def complete(self, prompt: str, **kwargs: Any) -> str:
        root = getattr(self, "_root", self)
        if prompt.startswith(REPAIR_HEAD):
            root.repairs.append(prompt)
            return json.dumps({"edits": root.fix, "why": "fixed"})
        return super().complete(prompt, **kwargs)


def _sent_back_once_and_kept(loop: Any, model: RepairingModel, error: str) -> None:
    """The proposal's trial failed with ``error`` and nothing else, it went to the slim
    repair call once with that reason, the repaired proposal was tried again and passed,
    and it is the candidate kept."""
    smokes = _events(loop, "smoke")
    assert [smoke["outcome"] for smoke in smokes] == ["failed", "passed"], (
        [r.reasons for r in loop.rejections], model.repairs[-1:] and model.repairs[-1][-1500:])
    failed, passed = smokes
    assert failed["id"] != passed["id"]
    [request] = model.repairs
    refusal = next(r for r in loop.rejections if r.reasons[0].startswith("E-smoke: "))
    assert refusal.reasons[0].endswith(error), refusal.reasons[0]
    assert refusal.reasons[0] in request
    assert refusal.repaired == passed["id"]
    assert _kept(loop) == [passed["id"]]


# ── 1. declared facts ─────────────────────────────────────────────────────


@pytest.mark.parametrize("result", [None, {}, {"facts": {}}, {"facts": {"other": 1}}])
def test_a_code_op_held_to_its_facts_is_refused_one_it_does_not_return(result):
    """The check the code op and the attempt path's dry run share. Held to every declared
    fact (a structure step's trial, for a step its proposal added or changed), a declared
    fact that is not returned is refused, by name; anywhere else it is left unset."""
    declared = ["note", *((result or {}).get("facts") or {})]
    with pytest.raises(ExecutionError, match=r"declares the fact\(s\) \['note'\] and did not "
                                             r"return them"):
        snippet.checked_result("maker", result, [], declared, every_fact=True)
    assert snippet.checked_result("maker", result, [], declared) == (
        dict((result or {}).get("facts") or {}), {})
    assert snippet.checked_result("maker", {"facts": {"note": "n"}}, [], ["note"],
                                  every_fact=True) == ({"note": "n"}, {})


def _maker(body: str) -> dict[str, Any]:
    """A code step before ``solve`` that reads the question and declares the fact ``note``,
    slotted into ``solve``'s prompt."""
    return {"edit": {"op": "insert", "before": "solve", "kind": "code", "id": "maker",
                     "text": f"def main(inp):\n{body}", "produces": ["note"], "to": "solve"},
            "rationale": "add a note"}


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_declared_fact_not_returned_fails_the_trial_and_is_repaired(
        tmp_path, monkeypatch, runtime):
    """[walker] / [spine] The added code step declares ``note`` and returns no fact. Its
    trial run fails at that step with the runtime's own error; the proposal is sent back
    once with it, the repaired step returns the fact, is tried again and kept."""
    fixed = _maker("    return {'facts': {'note': inp['facts']['question']}}\n")["edit"]
    model = RepairingModel([[_maker("    return {'facts': {}}\n")]], [fixed])
    loop = _trial(tmp_path, monkeypatch, runtime, model)
    _sent_back_once_and_kept(
        loop, model, "ExecutionError at node maker (item t1): code op 'maker' declares the "
                     "fact(s) ['note'] and did not return them; returned facts: []")


@needs_spine
def test_on_the_spine_a_trial_whose_one_item_fails_still_says_what_failed(tmp_path, monkeypatch):
    """[spine] With one train item the run ends before it gathers its items' records; the
    refusal still carries the step's own error, read from the item's step errors."""
    fixed = _maker("    return {'facts': {'note': inp['facts']['question']}}\n")["edit"]
    model = RepairingModel([[_maker("    return {'facts': {}}\n")]], [fixed])
    loop = _trial(tmp_path, monkeypatch, "spine", model, train=("t1",))
    _sent_back_once_and_kept(
        loop, model, "ExecutionError at node maker (item t1): code op 'maker' declares the "
                     "fact(s) ['note'] and did not return them; returned facts: []")


def _with_quiet(monkeypatch: Any) -> None:
    """The toy mode with a code step of its own before ``solve``, ``quiet``: it declares
    the fact ``hint`` and returns none, as a mode built before this rule may."""
    from refactory_dsh import nn
    from trial_audit_mode import Polished

    build = Polished.build

    def quiet(self: Any) -> nn.Graph:
        graph = build(self)
        graph.add(nn.Node("quiet", "op", call=snippet.RUN, produces=("hint",),
                          code="def main(inp):\n    return {}\n"))
        graph.edges = [edge for edge in graph.edges if (edge.source, edge.target) != ("prep", "solve")]
        graph.connect("prep", "quiet")
        graph.connect("quiet", "solve")
        return graph

    monkeypatch.setattr(Polished, "build", quiet)


def _kept_first_time(loop: Any) -> dict[str, Any]:
    """The proposal passed its trial at once and is the candidate kept; its audit event."""
    smokes = _events(loop, "smoke")
    assert [smoke["outcome"] for smoke in smokes] == ["passed"], (
        smokes, [r.reasons for r in loop.rejections])
    [smoke] = smokes
    assert _kept(loop) == [smoke["id"]]
    [audit] = _events(loop, "trial_audit")
    return audit


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_code_step_the_proposal_left_alone_is_not_held_to_its_facts(
        tmp_path, monkeypatch, runtime):
    """[walker] / [spine] The mode's own code step declares a fact and returns none. A
    proposal that adds a working step elsewhere passes its trial and is kept: only a code
    step the proposal added or changed is held to the facts it declares. Any run of the
    mode goes on as before, too."""
    _with_quiet(monkeypatch)
    _dsh, _item, error = _run(runtime, _seed(), tmp_path / "plain", {
        "Item ": ["OK:t1"], "Polish ": ["OK:t1 polished"]})
    assert error is None, error
    _kept_first_time(_trial(tmp_path, monkeypatch, runtime, TrialModel([[_checker("Check {{question}}")]])))


def _with_draft(monkeypatch: Any) -> None:
    """The toy mode whose ``solve`` also makes the fact ``draft``, which ``polish`` reads."""
    from trial_audit_mode import Polished

    build = Polished.build

    def drafted(self: Any) -> Any:
        graph = build(self)
        graph.nodes["solve"] = dataclasses.replace(graph.nodes["solve"], produces=("draft",))
        graph.nodes["polish"] = dataclasses.replace(
            graph.nodes["polish"], prompt_template="Polish {{question}} draft: {{draft}}")
        return graph

    monkeypatch.setattr(Polished, "build", drafted)


class CrashingOnTrial(RepairingModel):
    """`RepairingModel` whose ``solve`` crashes in every session of a trial run."""

    def for_node(self, node_id: str, role: str | None = None) -> "CrashingOnTrial":
        view = super().for_node(node_id, role)
        view.__class__ = CrashingOnTrial
        return view  # type: ignore[return-value]

    def complete(self, prompt: str, *, workdir: Any = None, **kwargs: Any) -> str:
        if self.node == "solve" and "smoke_" in str(workdir):
            raise CompletionFailed("model completion failed (exit 1): boom", kind="worker")
        return super().complete(prompt, workdir=workdir, **kwargs)


def _fallback(body: str) -> dict[str, Any]:
    return {"edit": {"op": "fallback", "step": "solve", "kind": "code",
                     "text": f"def main(inp):\n{body}"}, "rationale": "answer when solve cannot"}


_FILE_ONLY = "    return {'files': {'answer.txt': 'OK:' + inp['facts']['question']}}\n"
_FILE_AND_FACT = ("    answer = 'OK:' + inp['facts']['question']\n"
                  "    return {'files': {'answer.txt': answer}, 'facts': {'draft': answer}}\n")
#: On the spine the scripted ``dsh`` answers ``solve`` once, for the parent's own run of
#: the one train item, and crashes in every session after it: the trial's.
_TRIAL_CRASH = {"Item t1": ["OK:t1", WORKER_CRASH]}


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_an_added_fallback_that_fails_is_the_trials_failure(tmp_path, monkeypatch, runtime):
    """[walker] / [spine] ``solve`` crashes on the trial, so the fallback the proposal added
    runs; its code writes the file and does not return the fact it took over. That is the
    fallback's failure and the trial's, naming it -- not an item with no answer because
    ``solve`` crashed. The proposal is sent back once; the repaired fallback returns the
    fact, is tried again and kept."""
    _with_draft(monkeypatch)
    model = CrashingOnTrial([[_fallback(_FILE_ONLY)]], [_fallback(_FILE_AND_FACT)["edit"]])
    loop = _trial(tmp_path, monkeypatch, runtime, model, answers=_TRIAL_CRASH, train=("t1",))
    _sent_back_once_and_kept(
        loop, model, "ExecutionError at node solve_fallback (item t1): code op 'solve_fallback' "
                     "declares the fact(s) ['draft'] and did not return them; returned facts: []")


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_an_added_fallback_that_answers_is_kept(tmp_path, monkeypatch, runtime):
    """[walker] / [spine] The same crash with a fallback that keeps its contract: the trial
    passes and the candidate is kept; on the walker, which keeps what each added step read
    and wrote, the audit saw the fallback run."""
    _with_draft(monkeypatch)
    model = CrashingOnTrial([[_fallback(_FILE_AND_FACT)]], [])
    loop = _trial(tmp_path, monkeypatch, runtime, model, answers=_TRIAL_CRASH, train=("t1",))
    audit = _kept_first_time(loop)
    assert audit["verdict"] == ("passed" if runtime == "walker" else "inconclusive"), audit


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_an_added_step_whose_input_a_crashed_step_made_is_not_at_fault(
        tmp_path, monkeypatch, runtime):
    """[walker] / [spine] ``solve`` crashes on the trial item, so the fact the added code
    step reads is not there and its code fails over it. The step is correct: the item has
    no answer, as it has for any step after a crashed one, and the candidate is kept."""
    _with_draft(monkeypatch)
    reader = {"edit": {"op": "insert", "after": "solve", "kind": "code", "id": "reader",
                       "sees": ["draft"], "to": "polish",
                       "text": "def main(inp):\n    return {'facts': {'reader': 'saw ' + "
                               "inp['facts']['draft']}}\n"},
              "rationale": "read the draft"}
    loop = _trial(tmp_path, monkeypatch, runtime, CrashingOnTrial([[reader]], []),
                  answers=_TRIAL_CRASH, train=("t1",))
    audit = _kept_first_time(loop)
    assert audit["verdict"] == "inconclusive", audit


def _with_mids(monkeypatch: Any) -> None:
    """The toy mode with two code steps of its own between ``solve`` and ``polish``:
    ``mid1`` makes ``m1.txt`` from the answer and ``mid2`` makes ``m2.txt`` from that, each
    writing nothing when its input is not there."""
    from refactory_dsh import nn
    from trial_audit_mode import Polished

    build = Polished.build

    def copy(source: str, target: str) -> str:
        return ("def main(inp):\n"
                f"    text = inp['files'].get({source!r})\n"
                f"    return {{'files': {{{target!r}: text}}}} if text else {{}}\n")

    def with_mids(self: Any) -> nn.Graph:
        graph = build(self)
        graph.add(nn.Node("mid1", "op", call=snippet.RUN, reads=("answer.txt",),
                          writes=("m1.txt",), code=copy("answer.txt", "m1.txt")))
        graph.add(nn.Node("mid2", "op", call=snippet.RUN, reads=("m1.txt",),
                          writes=("m2.txt",), code=copy("m1.txt", "m2.txt")))
        graph.edges = [edge for edge in graph.edges if (edge.source, edge.target) != ("solve", "polish")]
        graph.connect("solve", "mid1")
        graph.connect("mid1", "mid2")
        graph.connect("mid2", "polish")
        return graph

    monkeypatch.setattr(Polished, "build", with_mids)


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_an_added_step_is_not_at_fault_for_a_crash_further_back(tmp_path, monkeypatch, runtime):
    """[walker] / [spine] ``solve`` crashes on the trial item; two of the mode's own steps
    later, the added code step's input is not there and its code fails over it. What it
    reads goes back to ``solve`` through the steps between, so the item has no answer and
    the candidate is kept."""
    _with_mids(monkeypatch)
    reader = {"edit": {"op": "insert", "after": "mid2", "kind": "code", "id": "reader",
                       "sees": ["m2.txt"], "to": "polish",
                       "text": "def main(inp):\n    return {'facts': {'reader': 'saw ' + "
                               "inp['files']['m2.txt']}}\n"},
              "rationale": "read what mid2 made"}
    loop = _trial(tmp_path, monkeypatch, runtime, CrashingOnTrial([[reader]], []),
                  answers=_TRIAL_CRASH, train=("t1",))
    _kept_first_time(loop)


def _reporter(body: str) -> dict[str, Any]:
    return {"edit": {"op": "insert", "after": "solve", "kind": "code", "id": "reporter",
                     "writes": ["report.md"], "to": "polish", "text": f"def main(inp):\n{body}"},
            "rationale": "write a report"}


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_declared_file_not_written_fails_the_trial_and_is_repaired(
        tmp_path, monkeypatch, runtime):
    """[walker] / [spine] The added code step declares a file and returns none: the trial
    fails at that step, in the same words on both runtimes. Sent back once; the repaired
    step writes the file and is kept."""
    model = RepairingModel([[_reporter("    return {}\n")]],
                           [_reporter("    return {'files': {'report.md': 'fine'}}\n")["edit"]])
    loop = _trial(tmp_path, monkeypatch, runtime, model)
    _sent_back_once_and_kept(
        loop, model, "ExecutionError at node reporter (item t1): code op 'reporter' declares "
                     "the file(s) ['report.md'] and did not return them; returned files: []")


def test_only_a_held_code_step_is_refused_a_declared_file_it_does_not_return():
    assert snippet.checked_result("quiet", {}, ["report.md"], []) == ({}, {})
    assert snippet.checked_result("sealed", {}, ["report.md"], [], every_fact=True,
                                  written=["report.md"]) == ({}, {})
    with pytest.raises(ExecutionError, match="declares the file"):
        snippet.checked_result("held", {}, ["report.md"], [], every_fact=True)


# ── 2. unfilled slots ─────────────────────────────────────────────────────


def _with_hinter(monkeypatch: Any) -> None:
    """The toy mode with one more op before ``solve``, ``hinter``: it declares the fact
    ``hint`` and sets none (``strict_wiring_ops.silent``)."""
    from refactory_dsh import nn
    from trial_audit_mode import Polished

    build = Polished.build

    def hinted(self: Any) -> nn.Graph:
        graph = build(self)
        graph.add(nn.Node("hinter", "op", call="strict_wiring_ops:silent", produces=("hint",)))
        graph.edges = [edge for edge in graph.edges if (edge.source, edge.target) != ("prep", "solve")]
        graph.connect("prep", "hinter")
        graph.connect("hinter", "solve")
        return graph

    monkeypatch.setattr(Polished, "build", hinted)


def _checker(text: str, *sees: str) -> dict[str, Any]:
    """An agent step after ``solve`` that sees the question and ``sees``."""
    return {"edit": {"op": "insert", "after": "solve", "kind": "agent", "id": "checker",
                     "text": text, "sees": ["question", *sees], "to": "polish"},
            "rationale": "check the answer"}


SLOT_ERROR = ("unfilled slot the proposal put into the prompt of the step 'checker': {{hint}} "
              "(the step 'hinter' declares the fact 'hint' and had not set it)")


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_an_unfilled_slot_fails_the_trial_and_is_repaired(tmp_path, monkeypatch, runtime):
    """[walker] / [spine] The mode's op ``hinter`` declares ``hint`` and sets no fact. The
    proposal adds a step whose prompt has a slot for it, so on the trial the slot is
    unfilled: the trial fails at the added step, naming the slot and the op. The proposal
    is sent back once with that reason; the repaired step's prompt has no such slot, is
    tried again and kept."""
    _with_hinter(monkeypatch)
    model = RepairingModel([[_checker("Check {{question}} against {{hint}}", "hint")]],
                           [_checker("Check {{question}}")["edit"]])
    loop = _trial(tmp_path, monkeypatch, runtime, model)
    kind = "ExecutionError" if runtime == "walker" else "ValueError"
    _sent_back_once_and_kept(loop, model, f"{kind} at node checker (item t1): {SLOT_ERROR}")


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_outside_a_structure_trial_an_unfilled_slot_does_not_fail_the_run(
        tmp_path, monkeypatch, runtime):
    """[walker] / [spine] The same graph run as any run: the step is sent its prompt with
    the slot as written and the item is scored, as before."""
    _with_hinter(monkeypatch)
    state = nn_edits.apply(_checker("Check {{question}} against {{hint}}", "hint")["edit"], _seed())
    dsh, _item, error = _run(runtime, state, tmp_path, {
        "Check ": ["OK:t1 checked"], "Item ": ["OK:t1"], "Polish ": ["OK:t1 polished"]})
    [check] = _sent(dsh, "Check ")
    assert error is None and "Check t1 against {{hint}}" in check


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_slot_the_parent_already_left_unfilled_does_not_fail_the_trial(
        tmp_path, monkeypatch, runtime):
    """[walker] / [spine] ``polish``'s own prompt has a slot the mode's op never sets. A
    proposal that changes ``polish`` (a new step's output is put into its prompt) passes
    its trial and is kept: the slot was there before the proposal, so it stays a warning."""
    from trial_audit_mode import Polished

    _with_hinter(monkeypatch)
    build = Polished.build

    def hinted(self: Any) -> Any:
        graph = build(self)
        graph.nodes["polish"] = dataclasses.replace(
            graph.nodes["polish"], prompt_template="Polish {{question}} {{hint}}")
        return graph

    monkeypatch.setattr(Polished, "build", hinted)
    loop = _trial(tmp_path, monkeypatch, runtime, TrialModel([[_checker("Check {{question}}")]]))
    _kept_first_time(loop)
    kept = loop.candidates[_kept(loop)[0]].state if hasattr(loop, "candidates") else None
    if kept is not None:
        assert "{{checker}}" in kept["knobs"]["polish__task"]["value"]


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_slot_the_platform_copied_to_the_new_step_does_not_fail_the_trial(
        tmp_path, monkeypatch, runtime):
    """[walker] / [spine] ``polish`` reads ``{{hint}}``, which the mode's op never sets. A
    step put before it with its own text only is given what ``polish`` is given, that
    slot too: the platform wrote it there, not the proposal, so the trial passes and the
    candidate is kept. The same slot written by the proposal is refused
    (`test_an_unfilled_slot_fails_the_trial_and_is_repaired`)."""
    from trial_audit_mode import Polished

    _with_hinter(monkeypatch)
    build = Polished.build

    def hinted(self: Any) -> Any:
        graph = build(self)
        graph.nodes["polish"] = dataclasses.replace(
            graph.nodes["polish"], prompt_template="Polish {{question}} {{hint}}")
        return graph

    monkeypatch.setattr(Polished, "build", hinted)
    bare = {"edit": {"op": "insert", "before": "polish", "kind": "agent", "id": "checker",
                     "text": "Check the answer.", "to": "polish"}, "rationale": "check"}
    loop = _trial(tmp_path, monkeypatch, runtime, TrialModel([[bare]]),
                  answers={"Check the answer.": ["OK:t1 checked"]})
    _kept_first_time(loop)
    [kept] = [row["state"] for row in _events(loop, "candidate") if row["id"] == _kept(loop)[0]]
    assert "{{hint}}" in kept["knobs"]["checker__task"]["value"]


ROUTE = {"op": "route", "after": "solve", "judge": "code",
         "text": "def main(inp):\n    return {'verdict': 'proceed', 'reason': 'fine'}\n",
         "to": {"proceed": "polish",
                "revise": {"kind": "agent", "text": "Revise the answer.", "to": "polish"}}}


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_new_way_no_trial_item_takes_is_kept_as_not_exercised(tmp_path, monkeypatch, runtime):
    """[walker] / [spine] The proposal adds a route with a new way, and no trial item
    takes it. ``polish`` is given a slot for the way's output inside a condition; the
    condition is not met, so the slot is not unfilled, the trial passes and the candidate
    is kept, its way noted as not exercised."""
    loop = _trial(tmp_path, monkeypatch, runtime,
                  TrialModel([[{"edit": ROUTE, "rationale": "revise where needed"}]]))
    audit = _kept_first_time(loop)
    assert audit["verdict"] != "refused", audit
    assert any("not exercised" in note and "solve_revise" in note
               for note in [*audit.get("notes", ()), *audit.get("unsure", ()),
                            *audit.get("reasons", ())]), audit


def test_a_slot_inside_a_condition_that_is_not_met_is_not_unfilled():
    """The one scan of both runtimes asks the renderer: a slot in a branch it drops is
    not unfilled; one in a branch it keeps, or outside any, is."""
    from refactory_dsh.items import unfilled_slots

    template = "{% if way %}## Way\n{{way}}{% endif %}\n{% if q %}{{missing}}{% endif %} {{bare}} {{q}}"
    assert unfilled_slots(template, {"q": "x"}) == ["missing", "bare"]
    assert unfilled_slots(template, {"q": "x"}, ["bare"]) == ["missing"]
    assert unfilled_slots(template, {"q": "x", "way": "w", "missing": 1, "bare": 2}) == []


def test_the_delivery_bridge_refuses_a_slot_the_proposal_put_there(tmp_path, monkeypatch, capsys):
    """The spine's delivery bridge (``agent_delivery`` ``begin``) holds a trial the same
    way: a step's unfilled slot the trial's mark lists is refused, with no delivery begun;
    with no mark the step is begun and the slot reported as before."""
    import io

    from refactory_dsh import agent_delivery
    from refactory_dsh.items import hold_trial
    from refactory_dsh.steering import Ledger

    (tmp_path / "facts.json").write_text(json.dumps({"question": "t1"}))
    Ledger.seed(tmp_path, "test")
    payload = json.dumps({"action": "begin", "node": "checker", "writes": ["out.txt"], "reads": [],
                          "prompt": "Check {{question}} against {{hint}}"})
    monkeypatch.chdir(tmp_path)
    hold_trial(tmp_path, {"slots": {"checker": ["hint"]}, "fillers": {"hint": "hinter"}})
    monkeypatch.setattr("sys.stdin", io.StringIO(payload))
    assert agent_delivery.main() != 0
    assert SLOT_ERROR in "".join(capsys.readouterr())
    assert not list((tmp_path / ".refactory/agent-delivery/pending").glob("*.json"))
    (tmp_path / STRICT_SLOTS).unlink()
    monkeypatch.setattr("sys.stdin", io.StringIO(payload))
    assert agent_delivery.main() == 0
    assert json.loads(capsys.readouterr().out)["unresolved_keys"] == ["hint"]


def test_only_a_slot_the_proposal_put_there_is_refused_on_the_trial(tmp_path):
    """The refusal names only slots the trial's mark lists for the step: none for another
    step, for a slot that was in the prompt before, or for a run with no mark."""
    from refactory_dsh.items import hold_trial, strict_code, strict_gate, unfilled_slots_refusal

    assert unfilled_slots_refusal(tmp_path, "checker", ["hint"]) is None
    assert not strict_code(tmp_path, "maker") and not strict_gate(tmp_path, "check")
    hold_trial(tmp_path, {"slots": {"checker": ["hint", "other"]}, "fillers": {"hint": "hinter"},
                          "code": ["maker"], "gates": ["check"]})
    assert unfilled_slots_refusal(tmp_path, "checker", ["hint", "old"]) == SLOT_ERROR
    assert unfilled_slots_refusal(tmp_path, "polish", ["hint"]) is None
    assert unfilled_slots_refusal(tmp_path, "checker", ["old"]) is None
    assert unfilled_slots_refusal(tmp_path, "checker", ["other"]).endswith(
        "{{other}} (no step declares a fact of that name)")
    assert strict_code(tmp_path, "maker") and not strict_code(tmp_path, "quiet")
    assert strict_gate(tmp_path, "check") and not strict_gate(tmp_path, "old_gate")


def test_a_trial_holds_a_proposal_to_what_it_introduced():
    """The slots a proposal put into a prompt, the code steps it added or changed and the
    gates it added; nothing for what the parent already had."""
    from refactory_dsh.optim.feedback import trial_holds

    seed = _seed()
    assert trial_holds(seed, seed) == {"slots": {}, "fillers": trial_holds(seed, seed)["fillers"],
                                       "code": [], "needs": {}, "gates": []}
    state = nn_edits.apply(_maker("    return {'facts': {'note': 'n'}}\n")["edit"], seed)
    holds = trial_holds(seed, state)
    assert holds["slots"] == {"solve": ["note"]} and holds["code"] == ["maker"]
    assert holds["needs"] == {"maker": sorted(holds["needs"]["maker"])} and holds["needs"]["maker"]
    assert holds["fillers"]["note"] == "maker"
    assert trial_holds(state, state)["code"] == []
    review = {"op": "insert", "after": "solve", "kind": "agent", "id": "review",
              "text": "Review {{question}}", "to": "polish"}
    added = nn_edits.apply(review, seed)
    slots = trial_holds(seed, added, [review])["slots"]
    assert slots["polish"] == ["review"] and slots["review"] == ["question", "review_inputs"]
    # Of an added step, only what the proposal named (a slot of its text, a 'sees') or a
    # step it added makes: not an input the platform copied to it from the parent's steps.
    plain = {**review, "text": "Review."}
    copied = nn_edits.apply(plain, seed)
    assert "{{question}}" in copied["knobs"]["review__task"]["value"]
    assert trial_holds(seed, copied, [plain])["slots"]["review"] == ["review_inputs"]
    # ... in every form 'sees' takes: a list, one name alone, a step id, "task".
    from refactory_dsh.nn.validate import template_names

    for sees in (["question"], "question", "prep", ["task"]):
        seen = {**review, "text": "Review.", "sees": sees}
        state = nn_edits.apply(seen, seed)
        given = sorted(template_names(state["knobs"]["review__task"]["value"]))
        assert given and trial_holds(seed, state, [seen])["slots"]["review"] == given, sees
    both = [_maker("    return {'facts': {'note': 'n'}}\n")["edit"],
            {**review, "text": "Review.", "after": "maker"}]
    chained = nn_edits.apply(both[1], nn_edits.apply(both[0], seed))
    assert "note" in trial_holds(seed, chained, both)["slots"].get("review", [])
    looped = nn_edits.apply({"op": "loop", "step": "solve", "judge": "agent", "text": "ok?"}, seed)
    assert trial_holds(seed, looped)["gates"] == ["solve_check"]
    assert trial_holds(looped, looped)["gates"] == []


# ── 3. writes-only steps ──────────────────────────────────────────────────


def _nodes(state: dict[str, Any]) -> dict[str, Any]:
    return Graph.from_state(state["graph"]).nodes


LINE = "Read the file `{}`, written by the step `{}`."


@pytest.mark.parametrize("kind", ["agent", "code"])
def test_an_inserted_step_that_declares_only_files_makes_no_fact(kind):
    """The new step declares ``writes`` and no ``produces``: it makes no fact named after
    itself, the step after it reads the file, and its prompt says so in one line, with no
    slot for a fact. With neither declared, the default is one fact, as before."""
    seed = _seed()
    state = nn_edits.apply({"op": "insert", "after": "solve", "kind": kind, "id": "review",
                            "writes": ["review.md"]}, seed)
    nodes = _nodes(state)
    assert nodes["review"].produces == () and nodes["review"].writes == ("review.md",)
    assert "review.md" in nodes["polish"].reads
    prompt = _knobs(state)["polish__task"]
    assert prompt.endswith(LINE.format("review.md", "review")) and "{{review}}" not in prompt
    plain = nn_edits.apply({"op": "insert", "after": "solve", "kind": kind, "id": "review"}, seed)
    assert _nodes(plain)["review"].produces == ("review",)
    declared = nn_edits.apply({"op": "insert", "after": "solve", "kind": kind, "id": "review",
                               "writes": ["review.md"], "produces": ["verdict"]}, seed)
    assert _nodes(declared)["review"].produces == ("verdict",)


def test_a_branch_a_map_and_a_route_way_that_declare_only_files_make_no_fact():
    """The same default for the other operators that add a step: a branch beside a fork's
    branches, a map's combine step, and a route's ways (the line names every way's step)."""
    seed = _seed()
    forked = nn_edits.apply({"op": "parallelize", "steps": ["solve"], "copies": 2}, seed)
    fork = next(n.id for n in _nodes(forked).values() if n.kind == "fork")
    branched = nn_edits.apply({"op": "branch", "fork": fork, "kind": "agent", "id": "extra",
                               "text": "Look again at {{question}}", "writes": ["extra.md"]},
                              forked)
    assert _nodes(branched)["extra"].produces == ()
    reader = next(n for n in _nodes(branched).values() if "extra.md" in n.reads)
    assert LINE.format("extra.md", "extra") in _knobs(branched)[f"{reader.id}__task"]

    routed = nn_edits.apply({"op": "route", "after": "solve", "judge": "code", "to": {
        "short": {"kind": "agent", "id": "brief", "text": "Shorten.", "writes": ["note.md"]},
        "long": {"kind": "agent", "id": "full", "text": "Expand.", "writes": ["note.md"]}}}, seed)
    nodes = _nodes(routed)
    assert nodes["brief"].produces == () and nodes["full"].produces == ()
    assert "note.md" in nodes["polish"].reads
    assert _knobs(routed)["polish__task"].endswith(
        "Read the file `note.md`, written by one of the steps `brief`, `full`.")


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_writes_only_steps_file_is_named_to_the_step_after_it(tmp_path, runtime):
    """[walker] / [spine] On a run, the step after the new one is sent the generated line
    and the file is there for it: the new step's reply, under the name it declared."""
    state = nn_edits.apply({"op": "insert", "after": "solve", "kind": "agent", "id": "review",
                            "text": "Review {{question}}", "writes": ["review.md"]}, _seed())
    dsh, item, error = _run(runtime, state, tmp_path, {
        "Review ": ["REVIEWED"], "Item ": ["OK:t1"], "Polish ": ["OK:t1 polished"]})
    assert error is None
    assert (item / "review.md").read_text().strip() == "REVIEWED"
    [polish] = _sent(dsh, "Polish ")
    assert LINE.format("review.md", "review") in polish


# ── 4. route reasons ──────────────────────────────────────────────────────


REASON = "the answer names no unit"
JUDGE = f"def main(inp):\n    return {{'verdict': 'redo', 'reason': {REASON!r}}}\n"


def _routed(judge: str = JUDGE) -> dict[str, Any]:
    """The toy mode with a route after ``solve``: ``keep`` goes on to ``polish``, ``redo``
    to a new step first."""
    return nn_edits.apply({"op": "route", "after": "solve", "judge": "code", "text": judge,
                           "to": {"keep": "polish",
                                  "redo": {"kind": "agent", "id": "again",
                                           "text": "Again {{question}}"}}}, _seed())


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_routes_reason_reaches_the_step_it_chose(tmp_path, runtime):
    """[walker] / [spine] The judge answers ``redo`` with a reason: the step that way
    leads to is sent the reason, under the heading a loop's reason travels under, and
    with no "previous output" (it has not run before). The step after it is sent none."""
    dsh, _item, error = _run(runtime, _routed(), tmp_path, {
        "Again ": ["OK:t1 again"], "Item ": ["OK:t1"], "Polish ": ["OK:t1 polished"]})
    assert error is None
    [again] = _sent(dsh, "Again ")
    assert again.startswith(f"{FEEDBACK}\n\n{REASON}\n\n")
    assert "previous visit" not in again
    [polish] = _sent(dsh, "Polish ")
    assert REASON not in polish and FEEDBACK not in polish


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_routes_reason_reaches_an_existing_step_it_chose(tmp_path, runtime):
    """[walker] / [spine] The way chosen leads to a step the mode already had, which reads
    and rewrites a file an earlier step wrote: it is sent the reason, and that file is not
    shown to it as its own output from a previous visit."""
    judge = JUDGE.replace("'redo'", "'keep'")
    dsh, _item, error = _run(runtime, _routed(judge), tmp_path, {
        "Again ": ["OK:t1 again"], "Item ": ["OK:t1"], "Polish ": ["OK:t1 polished"]})
    assert error is None and not _sent(dsh, "Again ")
    [polish] = _sent(dsh, "Polish ")
    assert polish.startswith(f"{FEEDBACK}\n\n{REASON}\n\n") and "previous visit" not in polish


def test_only_a_routes_ways_hand_their_reason_on():
    """Which gates hand a reason forward, and to whom: each way of a route, to the first
    agent it leads to (through its collect step); never ``proceed``, a loop's ``reloop``
    (the runtime's retry hands that one back), or a gate no code or model judge answers.
    The lowering gives the spine the same table."""
    from refactory_dsh import lowering
    from refactory_dsh.nn.loops import reason_receivers

    routed = _routed()
    graph = Graph.from_state(routed["graph"])
    gate = next(n.id for n in graph.nodes.values() if n.kind == "gate")
    assert reason_receivers(graph, gate) == {"keep": "polish", "redo": "again"}
    lowered = lowering.to_workflow(routed, name="routed")
    assert lowered.nodes[gate].reason_to == {"keep": "polish", "redo": "again"}
    looped = nn_edits.apply({"op": "loop", "step": "solve", "judge": "code"}, _seed())
    graph = Graph.from_state(looped["graph"])
    gate = next(n.id for n in graph.nodes.values() if n.kind == "gate")
    assert reason_receivers(graph, gate) == {}


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_code_step_that_declares_only_its_reply_file_makes_no_fact(tmp_path, runtime):
    """[walker] / [spine] A code step whose one declared write is ``<id>.txt`` and that
    declares no fact gets no default fact: it returns the file, runs, and the step after
    it reads the file."""
    state = nn_edits.apply({"op": "insert", "after": "solve", "kind": "code", "id": "notes",
                            "text": "def main(inp):\n    return {'files': {'notes.txt': 'MARK-notes'}}\n",
                            "writes": ["notes.txt"], "to": "polish"}, _seed())
    node = _nodes(state)["notes"]
    assert not node.produces and list(node.writes) == ["notes.txt"]
    assert "notes.txt" in _nodes(state)["polish"].reads
    dsh, _item, error = _run(runtime, state, tmp_path, {
        "Item ": ["OK:t1"], "Polish ": ["OK:t1 polished"]})
    assert error is None, error
    [polish] = _sent(dsh, "Polish ")
    assert "MARK-notes" in polish and "Read the file `notes.txt`, written by the step `notes`." in polish


# ── a file made on one way of a route, on a trial ─────────────────────────


def _with_route(monkeypatch: Any) -> None:
    """The toy mode with a route of its own after ``solve``: its code gate sends every
    item the ``revise`` way (an agent step), and both ways meet at ``polish``."""
    from refactory_dsh import nn
    from trial_audit_mode import Polished

    build = Polished.build

    def routed(self: Any) -> nn.Graph:
        graph = build(self)
        graph.add(nn.Node("pick", "gate", evaluator=snippet.GATE,
                          code="def main(inp):\n    return {'verdict': 'revise', 'reason': 'redo'}\n"))
        graph.add(nn.Node("revise", "agent", prompt_template="Revise {{question}}",
                          system_prompt_template="You revise answers.", reads=("answer.txt",),
                          writes=("answer.txt",), tool_policy="none"))
        graph.edges = [edge for edge in graph.edges if (edge.source, edge.target) != ("solve", "polish")]
        graph.connect("solve", "pick")
        graph.connect("pick", "polish", condition="proceed")
        graph.connect("pick", "revise", condition="revise")
        graph.connect("revise", "polish")
        return graph

    monkeypatch.setattr(Polished, "build", routed)


def _echo(body: str) -> dict[str, Any]:
    """A code step on the ``revise`` way that only writes a file, handed to ``polish``."""
    return {"edit": {"op": "insert", "after": "revise", "kind": "code", "id": "echo",
                     "writes": ["echo.txt"], "to": "polish", "text": f"def main(inp):\n{body}"},
            "rationale": "hand a report on"}


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_file_made_on_one_way_passes_its_trial_and_a_wrong_file_fails_it(
        tmp_path, monkeypatch, runtime):
    """[walker] / [spine] The code step declares one file and returns another: the trial
    fails at that step, naming both. Sent back once; the repaired step writes the file it
    declares, the trial passes and the candidate is kept."""
    _with_route(monkeypatch)
    model = RepairingModel([[_echo("    return {'files': {'other.txt': 'MARK-echo'}}\n")]],
                           [_echo("    return {'files': {'echo.txt': 'MARK-echo'}}\n")["edit"]])
    model.steps["revise"] = "OK:t1"
    loop = _trial(tmp_path, monkeypatch, runtime, model, answers={"Revise ": ["OK:t1"]})
    smokes = _events(loop, "smoke")
    assert [smoke["outcome"] for smoke in smokes][-1:] == ["passed"], (
        smokes, [r.reasons for r in loop.rejections])
    refused = [r.reasons[0] for r in loop.rejections]
    assert len(refused) == 1 and refused[0].endswith(
        "at node echo (item t1): code op 'echo' returned the file 'other.txt', which it does "
        "not declare; declared writes: ['echo.txt']"), refused
    assert [smoke["outcome"] for smoke in smokes] == ["failed", "passed"]
    assert _kept(loop) == [smokes[-1]["id"]]
