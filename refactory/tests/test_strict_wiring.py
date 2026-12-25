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

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import snippet
from refactory_dsh import task as task_module
from refactory_dsh.nn import ExecutionError, execute
from refactory_dsh.nn import edits as nn_edits
from refactory_dsh.nn.graph import Graph

from test_crashed_step_retry import Scripted, needs_spine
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
           answers: dict[str, list[str]] | None = None) -> Any:
    """One structure step on the toy mode on ``runtime``, as ``test_trial_audit`` runs it
    (``answers``: more of the spine's scripted replies, by a piece of the prompt)."""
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
    parts.write_text(json.dumps({"train": ["t1", "t2"], "val": ["v1"]}))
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
def test_a_code_op_that_does_not_return_a_declared_fact_is_refused(result):
    """The check the code op and the attempt path's dry run share: a declared fact that is
    not returned is refused, by name; one that is returned passes."""
    with pytest.raises(ExecutionError, match=r"declares the fact\(s\) \['note'\] and did not "
                                             r"return them"):
        snippet.checked_result("maker", result, [], ["note", *((result or {}).get("facts") or {})])
    assert snippet.checked_result("maker", {"facts": {"note": "n"}}, [], ["note"]) == (
        {"note": "n"}, {})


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


SLOT_ERROR = ("unfilled slot in the prompt of the step 'checker', which the proposal added "
              "or changed: {{hint}} (the step 'hinter' declares the fact 'hint' and had not "
              "set it)")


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


def test_an_untouched_steps_unfilled_slot_is_not_refused_on_the_trial(tmp_path):
    """Only the steps the proposal added or changed are held to filled prompts: the
    refusal names none for a step the trial's marker does not list, or a run without one."""
    from refactory_dsh.items import require_filled_slots, unfilled_slots_refusal

    assert unfilled_slots_refusal(tmp_path, "checker", ["hint"]) is None
    require_filled_slots(tmp_path, ["checker"], {"hint": "hinter"})
    assert unfilled_slots_refusal(tmp_path, "checker", ["hint"]) == SLOT_ERROR
    assert unfilled_slots_refusal(tmp_path, "polish", ["hint"]) is None
    assert unfilled_slots_refusal(tmp_path, "checker", []) is None
    assert unfilled_slots_refusal(tmp_path, "checker", ["other"]).endswith(
        "{{other}} (no step declares a fact of that name)")


def test_the_steps_a_proposal_touched_are_the_added_and_the_changed_ones():
    """A step is touched when the proposal added it, changed its declaration, or changed
    the prompt it sends; the other steps are not."""
    from refactory_dsh.optim.feedback import touched_steps

    seed = _seed()
    assert touched_steps(seed, seed)[0] == []
    state = nn_edits.apply(_maker("    return {'facts': {'note': 'n'}}\n")["edit"], seed)
    steps, fillers = touched_steps(seed, state)
    assert steps == ["solve"] and fillers["note"] == "maker"
    added = nn_edits.apply({"op": "insert", "after": "solve", "kind": "agent", "id": "review",
                            "text": "Review {{question}}", "writes": ["review.md"]}, seed)
    assert sorted(touched_steps(seed, added)[0]) == ["polish", "review"]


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
