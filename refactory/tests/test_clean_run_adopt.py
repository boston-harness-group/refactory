"""What a clean run carries from round to round is the pipeline that was scored.

Each round of ``scripts/clean_run.py`` adopts a submitted change, tunes it, adopts the
tuned winner and starts the next round's propose search from that. Each of those must
build the same graph and knob values as the candidate it came from (`pipeline_hashes`),
for every operator and for changes made on top of each other. Here that chain is walked
with the real ``spreadsheetbench_v2/steps`` mode, with no model: each adoption is the
real `adopt.adopt` of a recorded candidate, each start the adopted mode as it builds.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from conftest import seed_candidate
from refactory_dsh import adopt, registry
from refactory_dsh.optim import Candidate, Optimizer, Proposal
from refactory_packages.spreadsheetbench_v2 import steps_mode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import clean_run  # noqa: E402
import clean_run_check  # noqa: E402

ORIGINAL = "spreadsheetbench_v2/steps"
TOOLS = {"tools": ["bash"]}
#: The three changes one real propose search submitted, as it submitted them.
SUBMITTED = json.loads((Path(__file__).parent / "fixtures" / "clean_run_submitted.json").read_text())


def _new(step: str, **more: Any) -> dict[str, Any]:
    return {"kind": "agent", "id": step, "text": f"Do the work of {step}.", **TOOLS, **more}


_TWO = {"op": "parallelize", "after": "plan", "new": [_new("n1"), _new("n2")]}
#: One change of every operator, on the original mode.
OPERATORS: dict[str, list[dict[str, Any]]] = {
    "insert": [{"op": "insert", "after": "plan", **_new("n1")}],
    "remove": [{"op": "insert", "after": "plan", **_new("n1")}, {"op": "remove", "step": "n1"}],
    "parallelize": [_TWO],
    "serialize": [_TWO, {"op": "serialize", "fork": "<fork>"}],
    "branch": [_TWO, {"op": "branch", "fork": "<fork>", **_new("n3")}],
    "rewire": [{"op": "insert", "after": "plan", **_new("n1")},
               {"op": "rewire", "step": "n1", "sees": ["plan.md", "inspect_notes.md"]}],
    "loop": [{"op": "loop", "step": "implement", "judge": "agent", "text": "Check.", **TOOLS}],
    "route": [{"op": "route", "after": "verify", "judge": "agent", "text": "Good?",
               "to": {"proceed": "finalize", "repair": {**_new("fix"), "takes_over": "verify"}}}],
    "split": [{"op": "split", "step": "verify", "into": [
        {"kind": "agent", "text": "The first part."}, {"kind": "agent", "text": "The second part."}]}],
    "merge": [{"op": "merge", "steps": ["plan", "implement"], "text": "Both.", **TOOLS}],
    "fallback": [{"op": "fallback", "step": "plan", "kind": "agent", "text": "Simpler.", **TOOLS}],
    "map": [{"op": "map", "after": "plan", "over": "plan", "text": "Do one.", **TOOLS,
             "combine": _new("comb")}],
}
#: A second round's change, made on what the first round carried on.
LATER = [{"op": "insert", "after": "inspect", **_new("late")},
         {"op": "loop", "step": "inspect", "judge": "agent", "text": "Check again.", **TOOLS}]


def _apply(mode: Any, candidate: Candidate, edits: list[dict[str, Any]]) -> Candidate:
    """``candidate`` after ``edits``, each applied as the outer loop applies a proposal."""
    for edit in edits:
        if edit.get("fork") == "<fork>":
            nodes = candidate.state["graph"]["nodes"]
            edit = {**edit, "fork": next(k for k, v in nodes.items() if v["kind"] == "fork")}
        optimizer = Optimizer()
        optimizer.sealed_tools = (True, "")
        candidate = optimizer.attempt(Proposal(edits=[edit]), candidate, mode.invariants(), True,
                                      (), protected=mode.edit_protected(), record=False)
        assert isinstance(candidate, Candidate), (edit, candidate)
    return candidate


def _tuned(mode: Any, candidate: Candidate) -> Candidate:
    """A tuning search's winner: knob values moved, of a step of the mode and of the
    newest knob, and of every knob the platform made (`Knob.platform`)."""
    knobs = candidate.state["knobs"]
    texts = sorted(k for k, v in knobs.items() if v["spec"]["kind"] == "str" and not v["spec"].get("frozen"))
    made = [k for k in texts if knobs[k]["spec"].get("platform")]
    for name in dict.fromkeys([texts[0], texts[-1], *made]):
        candidate = _apply(mode, candidate, [{"op": "set_knob", "name": name, "patch": [
            {"kind": "append", "content": "\nBe exact."}]}])
    return candidate


class Chain:
    """Adoptions into one project, each from a search's folder holding the candidate."""

    def __init__(self, folder: Path) -> None:
        self.folder, self.project = folder, folder / "project"
        self.project.mkdir(parents=True)

    def adopt(self, searched: str, candidate: Candidate, name: str) -> tuple[str, Any]:
        run = self.folder / f"search-{name}"
        run.mkdir()
        (run / "config.json").write_text(json.dumps({"strategy": "structure_step", "mode": searched}))
        (run / "journal.jsonl").write_text("".join(json.dumps(event) + "\n" for event in (
            {"event": "start", "mode": searched},
            {"event": "candidate", "id": candidate.id, "state": candidate.state, "edits": []})))
        made = adopt.adopt(run, as_name=name, project=self.project, candidate=candidate.id)["mode"]
        _package, mode_class = registry.resolve(self.project, made)
        return made, mode_class()

    def rounds(self, tag: str, *changes: list[dict[str, Any]]) -> list[bool]:
        """Each of ``changes`` in its round: made on the round's start, adopted, tuned,
        the tuned winner adopted, and that the next round's start. Asserts every adopted
        mode builds the pipeline it was adopted from; returns per round whether the
        pipeline held a knob the platform made."""
        name, mode, made = ORIGINAL, steps_mode.Steps(), []
        for number, edits in enumerate(changes, 1):
            start = seed_candidate(mode)
            change = _apply(mode, start, edits)
            name, mode = self.adopt(name, change, f"{tag}_r{number}_change")
            # What is tuned is the submitted change, graph and knob values.
            adopted = seed_candidate(mode)
            assert clean_run.pipeline_hashes(adopted.state) == clean_run.pipeline_hashes(change.state)
            winner = _tuned(mode, adopted)
            assert (clean_run.pipeline_hashes(winner.state)["graph"]
                    == clean_run.pipeline_hashes(change.state)["graph"])
            assert (clean_run.pipeline_hashes(winner.state)["knobs"]
                    != clean_run.pipeline_hashes(change.state)["knobs"])
            name, mode = self.adopt(name, winner, f"{tag}_r{number}_next")
            # The next round's propose search starts from the tuned winner, exactly.
            assert (clean_run.pipeline_hashes(seed_candidate(mode).state)
                    == clean_run.pipeline_hashes(winner.state))
            made.append(any(v["spec"].get("platform") for v in winner.state["knobs"].values()))
            # No step with tools outside a sealed workspace, by the check's own rule.
            assert clean_run_check.unsealed_tool_steps(winner.state) == []
        return made


@pytest.mark.parametrize("change", sorted(SUBMITTED))
def test_a_submitted_change_is_adopted_tuned_and_carried_on_as_it_is(change, tmp_path):
    Chain(tmp_path).rounds("sub", SUBMITTED[change])


@pytest.mark.parametrize("operator", sorted(OPERATORS))
@pytest.mark.parametrize("later", range(len(LATER)))
def test_a_change_of_every_operator_is_carried_through_two_rounds(operator, later, tmp_path):
    Chain(tmp_path).rounds("op", OPERATORS[operator], [LATER[later]])


def test_two_submitted_changes_on_top_of_each_other(tmp_path):
    first, second = (SUBMITTED[name] for name in ("d3c8fdcf9c4e", "a36611812feb"))
    Chain(tmp_path).rounds("two", first, second)


def test_a_knob_the_platform_made_is_adopted_as_one():
    """A knob the platform made to deliver an added step's output (`Knob.platform`) is
    written with that mark, so the adopted mode's knob is the winner's knob."""
    from refactory_dsh.nn.knob import Knob
    from refactory_dsh.render_mode import render_declare

    spec = Knob("Item {{question}}", "str", description="task text (prompt) for solve",
                platform=True).spec()
    source = render_declare({"knobs": {"solve__task": {"spec": spec, "value": "Item {{question}}"}}})
    assert "platform=True" in source
    scope: dict[str, Any] = {"Knob": Knob}
    exec("class Mode:\n" + source, scope)  # noqa: S102 - the generated declare()
    (built,) = scope["Mode"].declare().values()
    assert built.spec() == spec
    plain = render_declare({"knobs": {"k": {"spec": Knob("x", "str").spec(), "value": "x"}}})
    assert "platform" not in plain


_PLAIN_MODE = '''from __future__ import annotations
from refactory_dsh import nn
from refactory_dsh import task as task_module
TASK_REF = "plain_pack_task"
class PlainTask(task_module.Task):
    name = TASK_REF
    metrics = {"score": nn.Metric("1 when right, else 0", "maximize")}
    def instances(self, *, part=None, seed=None):
        return [task_module.TaskInstance(id="a")]
    def verify(self, instance, workspace, *, part=None, seed=None):
        return task_module.VerifyResult(passed=True, score=1.0)
task_module.register_task(TASK_REF, PlainTask)
class Plain(nn.Mode):
    name = "plain"
    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("data", "data", subgraph_entry="prep", subgraph_exit="solve",
                          task_ref=TASK_REF, writes=("current_item.json",), produces=("item_scores",)))
        graph.add(nn.Node("prep", "op", call="refactory_packages.plain_pack.ops:prep",
                          reads=("current_item.json",), produces=("question",)))
        graph.add(nn.Node("solve", "agent", prompt_template="Item {{question}}",
                          writes=("answer.txt",), tool_policy="none"))
        graph.add(nn.Node("finish", "op", call="refactory_packages.plain_pack.ops:finish", produces=("done",)))
        graph.connect("prep", "solve"); graph.connect("data", "finish")
        return graph
    def score(self, run):
        return 1.0
'''


def test_a_change_that_makes_the_platform_add_a_knob_is_carried_through_a_round(tmp_path):
    """A mode that declares no knob for a step's prompt: a step inserted before it has its
    output delivered through a knob the platform makes. Adopted, tuned and adopted again,
    the pipeline is the one that was scored."""
    chain = Chain(tmp_path)
    package = chain.project / ".factory" / "packages" / "plain_pack"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "from refactory_dsh.nn import Package\nfrom .mode import Plain\n"
        "PACKAGE = Package(name='plain_pack', description='', modes=(Plain,), "
        "ops=('refactory_packages.plain_pack.ops',))\n")
    (package / "ops.py").write_text(
        "def prep(ctx):\n    return {'question': 'q'}\ndef finish(ctx):\n    return {'done': True}\n")
    (package / "mode.py").write_text(_PLAIN_MODE)
    registry.install_workspace(chain.project)
    _package, mode_class = registry.resolve(chain.project, "plain_pack/plain")
    mode = mode_class()
    change = _apply(mode, seed_candidate(mode), [
        {"op": "insert", "after": "prep", "kind": "agent", "id": "look", "text": "Look at {{question}}"}])
    made = [k for k, v in change.state["knobs"].items() if v["spec"].get("platform")]
    assert made == ["solve__task"]
    name, adopted = chain.adopt("plain_pack/plain", change, "plain_change")
    start = seed_candidate(adopted)
    assert clean_run.pipeline_hashes(start.state) == clean_run.pipeline_hashes(change.state)
    assert start.state["knobs"]["solve__task"]["spec"]["platform"] is True
    winner = _tuned(adopted, start)
    name, carried = chain.adopt(name, winner, "plain_next")
    assert (clean_run.pipeline_hashes(seed_candidate(carried).state)
            == clean_run.pipeline_hashes(winner.state))


def test_the_original_mode_has_no_step_with_tools_outside_a_sealed_workspace():
    state = seed_candidate(steps_mode.Steps()).state
    assert clean_run_check.unsealed_tool_steps(state) == []
    nodes = state["graph"]["nodes"]
    sealed = [name for name, node in nodes.items() if node["kind"] == "agent"]
    assert sealed
    # The same rule names a step whose workspace is taken away.
    loose = json.loads(json.dumps(state))
    loose["graph"]["nodes"]["implement"]["workspace"] = None
    assert clean_run_check.unsealed_tool_steps(loose) == ["implement"]
