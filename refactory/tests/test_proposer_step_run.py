"""Running one added code step alone, on what reached its place in the parent's run
(`optim.step_run`, the agentic workspace's ``refactory-run-step``).

The first tests run a real loop on the walker with a scripted agent in a sealed
workspace: the parent's train run is a real run, the snapshots are the ones it kept, and
the step's code runs in the real sandbox. Only the model is scripted. The last ones
build an item's folder as a run leaves it and read the state at a place from it. Each
fails when the behaviour it names is reverted.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from refactory_dsh import nn, strategies
from refactory_dsh.items import STEP_SNAPSHOTS
from refactory_dsh.loop import Loop, LoopConfig
from refactory_dsh.optim import step_run
from refactory_dsh.optim.agentic_workspace import GRAPH_OP, OK, RESET, RUN_STEP, USAGE

from test_agentic_proposer import AgentModel, Script, Shell, _journal, _session_ok
from test_loop import _patch_mode
from test_sealed_tools import _sealable
from trial_audit_mode import Polished

MODE = "fake/polished"
#: A code step after ``solve`` and before ``polish``, which writes ``answer.txt`` again:
#: it reads that file and the fact ``prep`` produced, and says what it was given.
CHECK = ("def main(inp):\n"
         "    return {'facts': {'check': inp['files']['answer.txt'] + '|' + inp['facts']['question']}}\n")
ADD_CHECK = {"after": "solve", "kind": "code", "id": "check", "sees": ["answer.txt", "question"],
             "text": CHECK, "to": "polish"}
#: The same step returning a string, which no code step may.
BAD = {"name": "check__code", "value": "def main(inp):\n    return 'looks fine'\n"}
ADD_AGENT = {"after": "solve", "kind": "agent", "id": "note", "text": "Note {{question}}",
             "to": "polish"}


class PolishedModel(AgentModel):
    """``solve`` writes ``draft:<item>`` and ``polish`` writes ``final:<item>`` over it,
    so the file a step between them reads is not the file the run left."""

    def for_node(self, node_id: str, role: str | None = None) -> "PolishedModel":
        view = object.__new__(PolishedModel)
        view.__dict__ = self.__dict__.copy()
        view.node = node_id
        view._root = getattr(self, "_root", self)
        return view

    def complete(self, prompt: str, *, system: str = "", **kwargs: Any) -> str:
        for head, said in (("Item ", "draft"), ("Polish ", "final")):
            if prompt.startswith(head):
                return f"{said}:{prompt[len(head):].split()[0]}"
        return super().complete(prompt, system=system, **kwargs)


def _loop(tmp_path: Path, script: Script) -> tuple[Loop, PolishedModel]:
    _sealable()
    model = PolishedModel(script)
    with _patch_mode(Polished):
        loop = strategies.create(
            "default", MODE,
            LoopConfig(epochs=1, batch_size=1, optimizer="agentic", seed=3,
                       runs_root=tmp_path / "run", holdout=0.0, max_evaluations=20,
                       strategy="default", integrity_judge="off"),
            project=Path("."), model=model)
        loop.run()
    return loop, model


def _run_dir(shell: Shell) -> Path:
    """The run a session belongs to (its folder is ``<run>/proposer/sessions/<n>``)."""
    return shell.workdir.parents[2]


def test_an_added_step_runs_alone_on_what_reached_its_place(tmp_path):
    """The step sits before a step that rewrites the file it reads, and reads a fact:
    it gets the file as the step before it left it and the item's own fact, both from
    what the parent's train run kept; an item with no record of that place is said to
    be unknown and not run; nothing else runs, no try is spent, nothing is refused."""
    seen: dict[str, Any] = {}

    def checks(shell: Shell) -> str:
        assert shell.run(GRAPH_OP, MODE, "insert", "--args", json.dumps(ADD_CHECK)).returncode == OK
        # The folder of each item holds the file as the run left it: polish's.
        assert (shell.cwd / "parent/t1/files/answer.txt").read_text() == "final:t1"
        # One item's record of what its steps read and wrote is gone.
        (lost,) = _run_dir(shell).glob(f"runs/*/passes/data/t3_*/{STEP_SNAPSHOTS}")
        shutil.rmtree(lost)
        ran = shell.run(RUN_STEP, "check", "t1", "t3")
        assert ran.returncode == OK, ran.stderr
        seen["said"] = ran.stdout
        seen["t1"] = shell.json("step_runs/1/t1.json")
        seen["t3"] = shell.json("step_runs/1/t3.json")
        seen["summary"] = shell.json("step_runs/1/summary.json")
        # A step whose code returns what no code step may: the error, per item, in seconds.
        assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(BAD)).returncode == OK
        bad = shell.run(RUN_STEP, "check", "t1")
        assert bad.returncode == OK, bad.stderr
        seen["bad"], seen["bad_t1"] = bad.stdout, shell.json("step_runs/2/t1.json")
        # With no item named it takes the training items, at most eight.
        every = shell.run(RUN_STEP, "check")
        assert every.returncode == OK and len(shell.json("step_runs/3/summary.json")["items"]) == step_run.MAX_ITEMS
        # What it does not run, said plainly.
        seen["parent_step"] = shell.run(RUN_STEP, "solve", "t1")
        seen["other_part"] = shell.run(RUN_STEP, "check", "no-such-item")
        assert shell.run(RESET).returncode == OK
        assert shell.run(GRAPH_OP, MODE, "insert", "--args", json.dumps(ADD_AGENT)).returncode == OK
        seen["agent_step"] = shell.run(RUN_STEP, "note", "t1")
        assert shell.run(RESET).returncode == OK
        return "looked"

    loop, model = _loop(tmp_path, checks)
    _session_ok(model)
    t1 = seen["t1"]
    assert t1["inputs"] == {"files": {"answer.txt": "draft:t1"}, "facts": {"question": "t1"}}
    assert t1["sources"] == {"answer.txt": "as 'solve' left it", "question": "as 'prep' left it"}
    assert t1["returned"] == {"facts": {"check": "draft:t1|t1"}, "files": {}} and "error" not in t1
    assert "t1: went in: answer.txt as 'solve' left it; question as 'prep' left it" in seen["said"]
    assert "facts check: draft:t1|t1" in seen["said"]
    assert set(seen["t3"]) == {"item", "unknown"} and "did not get to this place" in seen["t3"]["unknown"][0]
    assert "t3: not run: what reached this place is not known" in seen["said"]
    assert seen["summary"]["items"] == [{"id": "t1", "outcome": "ran"},
                                        {"id": "t3", "outcome": "unknown"}]
    assert "returned" not in seen["bad_t1"] and "'looks fine'" in seen["bad_t1"]["error"]
    assert "main(inp) returns {'facts': {...}, 'files': {...}}" in seen["bad"]
    for name, why in (("parent_step", "is not a step your edits added; they added: check"),
                      ("other_part", "not a training item of this run: no-such-item"),
                      ("agent_step", "'note' is an agent step, and this command runs code "
                                     "steps and code gates only")):
        assert seen[name].returncode == USAGE and why in seen[name].stderr, seen[name].stderr
    # Information only: no try, no rollout beyond the seed's own runs, no refusal.
    (session,) = _journal(loop, "agentic_session")
    assert session["tries"] == 0 and session["step_runs"] == 3 and session["budget_hit"] == []
    assert "step_runs.json" in session["kept"]
    assert _journal(loop, "try") == [] and loop.rejections == []
    assert RUN_STEP in model.sessions[0]["prompt"]


# ── the state at a place, from what a run leaves ───────────────────────────


def _graph(*, merge: bool = False) -> tuple[nn.Graph, set[str]]:
    """``prep -> solve -> check -> polish`` in a pass, ``check`` added. With ``merge``, a
    second way into ``check`` (from ``other``), so no one step ran right before it."""
    graph = nn.Graph()
    graph.add(nn.Node("data", "data", subgraph_entry="prep", subgraph_exit="polish",
                      task_ref="combo_mode:ComboTask", writes=("current_item.json",),
                      produces=("item_scores",)))
    graph.add(nn.Node("prep", "op", call="combo_ops:prep", reads=("current_item.json",),
                      produces=("question",)))
    graph.add(nn.Node("solve", "agent", prompt_template="Item {{question}}",
                      writes=("answer.txt",), tool_policy="none"))
    graph.add(nn.Node("check", "op", call="refactory_dsh.snippet:run", code=CHECK,
                      reads=("answer.txt", "notes.txt"), inputs=("question",),
                      produces=("check",)))
    graph.add(nn.Node("polish", "agent", prompt_template="Polish {{question}}",
                      reads=("answer.txt",), writes=("answer.txt",), tool_policy="none"))
    graph.connect("prep", "solve")
    graph.connect("solve", "check")
    graph.connect("check", "polish")
    parents = {"data", "prep", "solve", "polish"}
    if merge:
        graph.add(nn.Node("other", "agent", prompt_template="Other", writes=("other.txt",),
                          tool_policy="none"))
        graph.connect("prep", "other")
        graph.connect("other", "check")
        parents.add("other")
    return graph, parents


def _item(folder: Path, snapshots: dict[str, dict[str, Any]]) -> Path:
    """An item's folder as a run leaves it: its last files, and each step's snapshot."""
    folder.mkdir(parents=True)
    (folder / "answer.txt").write_text("final")
    (folder / "notes.txt").write_text("notes")
    for step, held in snapshots.items():
        home = folder / STEP_SNAPSHOTS / step
        for side in ("before", "after"):
            (home / side).mkdir(parents=True)
            for name, text in (held.get(side) or {}).items():
                (home / side / name).write_text(text)
            (home / f"{side}_facts.json").write_text(json.dumps(held.get(f"{side}_facts") or {}))
    return folder


def test_a_file_a_later_step_rewrites_is_never_taken_from_the_items_folder(tmp_path):
    graph, parents = _graph(merge=True)
    body = graph.data_body("data")
    # No one step ran right before the place, and the step after it kept nothing: the
    # folder's answer.txt is polish's, so the state there is unknown, and said so.
    folder = _item(tmp_path / "a", {"solve": {"after": {"answer.txt": "draft"}},
                                    "other": {"after": {"other.txt": "x"}},
                                    "prep": {"after_facts": {"question": "a"}}})
    found = step_run.inputs_at(graph, parents, body, "check", folder)
    assert list(found) == ["unknown"]
    assert found["unknown"] == ["the file 'answer.txt' is written later in the pass by 'polish', "
                               "and the parent's run kept no copy of it from this place"]
    # A file no later step writes is the folder's; the fact is its one maker's.
    present, path, where = step_run.state_at(graph, parents, body, "check", folder, "notes.txt")
    assert present and Path(path).read_text() == "notes" and where == "as the parent's run left it"
    assert step_run.state_at(graph, parents, body, "check", folder, "question", fact=True) == (
        True, "a", "as 'prep' left it")


def test_the_step_after_the_place_says_what_reached_it_when_no_step_before_does(tmp_path):
    graph, parents = _graph()
    body = graph.data_body("data")
    # ``solve`` kept no snapshot here, ``polish`` (fed only through this place) did.
    folder = _item(tmp_path / "a", {"prep": {"after_facts": {"question": "a"}},
                                    "polish": {"before": {"answer.txt": "draft"},
                                               "after": {"answer.txt": "final"}}})
    assert step_run.reached(graph, parents, body, "check", folder) is False
    present, path, where = step_run.state_at(graph, parents, body, "check", folder, "answer.txt")
    assert present and Path(path).read_text() == "draft"
    assert where == "as 'polish', the step after this place, found it"


def test_what_another_added_step_makes_is_unknown_from_the_parents_run(tmp_path):
    graph, parents = _graph()
    body = graph.data_body("data")
    folder = _item(tmp_path / "a", {"solve": {"after": {"answer.txt": "draft"}},
                                    "prep": {"after_facts": {"question": "a"}}})
    parents.discard("solve")  # ``solve`` is the session's own step too
    found = step_run.inputs_at(graph, parents, body, "check", folder)
    assert found == {"unknown": ["the file 'answer.txt' is made by 'solve', a step this session "
                                "added, and the parent's run has no such step"]}
