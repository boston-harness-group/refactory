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

import pytest

from refactory_dsh import nn, seal, strategies
from refactory_dsh.items import STEP_SNAPSHOTS
from refactory_dsh.nn import edits as nn_edits
from refactory_dsh.nn.graph import Graph
from refactory_dsh.loop import Loop, LoopConfig
from refactory_dsh.loop.workbench import STEP_RUNS
from refactory_dsh.optim import step_run
from refactory_dsh.task import ToolEnvironment
from refactory_dsh.optim.agentic_workspace import GRAPH_OP, OK, RESET, RUN_STEP, USAGE

from test_agentic_proposer import AgentModel, Script, Shell, _journal, _session_ok
from combo_mode import ComboTask
import item_files_ops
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


#: The run every test here makes.
CONFIG: dict[str, Any] = {"epochs": 1, "batch_size": 1, "seed": 3, "holdout": 0.0,
                          "max_evaluations": 20, "strategy": "default",
                          "integrity_judge": "off"}


def _loop(tmp_path: Path, script: Script, **config: Any) -> tuple[Loop, PolishedModel]:
    _sealable()
    model = PolishedModel(script)
    with _patch_mode(Polished):
        loop = strategies.create(
            "default", MODE,
            LoopConfig(**{**CONFIG, "optimizer": "agentic", "runs_root": tmp_path / "run",
                          **config}),
            project=Path("."), model=model)
        loop.run()
    return loop, model


def test_a_start_from_another_runs_results_measures_train_so_the_step_run_can_answer(
        tmp_path, capsys):
    """A run started from ``--seed-results`` of a run that kept no step records: the
    train part is not reused but measured here, journaled as a miss with the reason
    and said once in the run's output, so the session's step run has the parent's
    records and answers."""
    from refactory_dsh import seed_cache
    from refactory_dsh.outerloop import Run

    with _patch_mode(Polished):
        source = Loop(MODE, LoopConfig(**{**CONFIG, "optimizer": "random",
                                          "runs_root": tmp_path / "source"}),
                      project=Path("."), model=PolishedModel(lambda shell: ""))
        source.init()
        Run(_loop=source).evaluate(source.population[0], seed=3)
        cache = seed_cache.export(tmp_path / "source", project=Path("."))
    assert not list((tmp_path / "source").glob(f"runs/*/passes/data/*/{STEP_SNAPSHOTS}"))
    cache["parts"]["train"]["result"]["score"] = 0.125  # a cached score would show
    path = tmp_path / "seed-results.json"
    path.write_text(json.dumps(cache))
    seen: dict[str, Any] = {}

    def checks(shell: Shell) -> str:
        seen["readme"] = (shell.cwd / "README.md").read_text()
        assert shell.run(GRAPH_OP, MODE, "insert", "--args", json.dumps(ADD_CHECK)).returncode == OK
        seen["ran"] = shell.run(RUN_STEP, "check", "t1")
        seen["t1"] = shell.json("step_runs/1/t1.json")
        assert shell.run(RESET).returncode == OK
        return "looked"

    loop, model = _loop(tmp_path, checks, seed_results=str(path))
    _session_ok(model)
    (miss,) = [row for row in _journal(loop, "seed_cache_miss") if row["part"] == "train"]
    assert miss["reason"].startswith("the cached train run kept no record of what its steps")
    assert not [row for row in _journal(loop, "seed_cache_hit") if row["part"] == "train"]
    assert loop.population[0].score != 0.125
    said = capsys.readouterr().err
    assert said.count("the seed's train part is measured here, not reused from --seed-results") == 1
    assert seen["ran"].returncode == OK, seen["ran"].stderr
    assert seen["t1"]["inputs"] == {"files": {"answer.txt": "draft:t1"}, "facts": {"question": "t1"}}
    assert f"bin/{RUN_STEP} <step>" in seen["readme"] and RUN_STEP in model.sessions[0]["prompt"]


def test_where_the_parents_run_kept_no_step_records_the_command_says_so_and_is_not_offered(
        tmp_path, monkeypatch):
    """A parent whose train run kept nothing of what its steps read and wrote (here:
    nothing asked it to): the README and the instructions do not offer the step run,
    and the command says why once, for the whole call, and runs nothing."""
    from refactory_dsh import items

    monkeypatch.setattr(items, "snapshot_step", lambda *args, **kwargs: None)
    seen: dict[str, Any] = {}

    def asks(shell: Shell) -> str:
        seen["readme"] = (shell.cwd / "README.md").read_text()
        assert shell.run(GRAPH_OP, MODE, "insert", "--args", json.dumps(ADD_CHECK)).returncode == OK
        seen["ran"] = shell.run(RUN_STEP, "check", "t1", "t2")
        assert shell.run(RESET).returncode == OK
        return "looked"

    loop, model = _loop(tmp_path, asks)
    _session_ok(model)
    assert seen["ran"].returncode == USAGE
    assert seen["ran"].stderr.count("kept no record of what its steps read and wrote") == 1
    assert "no step can be run alone in this session" in seen["ran"].stderr
    assert RUN_STEP not in seen["readme"].replace("refactory-run-step,", "")
    assert RUN_STEP not in model.sessions[0]["prompt"]
    (session,) = _journal(loop, "agentic_session")
    assert session["step_runs"] == 0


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
    assert seen["t3"] == {"item": "t3", "unknown": [
        "the parent's run kept no record of what its steps read and wrote on this item"]}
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


def _one_item(tmp_path: Path) -> tuple[dict, dict, Path]:
    """The parent, the parent with a code step that reads nothing after ``solve``, and
    an item's folder in which ``solve`` ran."""
    parent = Polished().state_dict()
    state = nn_edits.apply({"op": "insert", "after": "solve", "kind": "code", "id": "check",
                            "sees": [], "produces": ["seen"], "to": "polish",
                            "text": "def main(inp):\n    return {'facts': {'seen': 1}}\n"}, parent)
    folder = tmp_path / "run" / "passes" / "data" / "t1_0"
    for side in ("before", "after"):
        (folder / STEP_SNAPSHOTS / "solve" / side).mkdir(parents=True)
    return parent, state, folder


def test_the_code_of_a_step_run_alone_cannot_see_the_parents_folder(tmp_path, monkeypatch):
    """The sandbox hides the item's folder in the parent's run from the step's code, as
    a run hides the pass (`snippet._hide`): it gets ``inp`` and nothing else of the item."""
    from refactory_dsh import snippet

    parent, state, folder = _one_item(tmp_path)
    hidden: list[Any] = []

    def execute(code, inp, hide=()):  # type: ignore[no-untyped-def]
        hidden.append(tuple(hide))
        return {"facts": {"seen": 1}}

    monkeypatch.setattr(snippet, "execute", execute)
    (row,) = step_run.run_step(parent, state, "check", {"t1": folder}, ["t1"], sandbox=(True, ""))
    assert row.get("returned") == {"facts": {"seen": 1}, "files": {}}, row
    assert len(hidden) == 1 and str(folder) in hidden[0]


def test_a_step_run_stops_when_the_session_ends(tmp_path, monkeypatch):
    """An item whose turn comes after the session's end is not run and says so; a
    sealed step is given no longer than the session has left."""
    import time

    from refactory_dsh import snippet

    parent, state, folder = _one_item(tmp_path)
    monkeypatch.setattr(snippet, "execute", lambda *a, **k: pytest.fail("the step ran"))
    rows = step_run.run_step(parent, state, "check", {"t1": folder, "t2": folder}, ["t1", "t2"],
                             sandbox=(True, ""), until=time.monotonic() - 1.0)
    assert [set(row) for row in rows] == [{"item", "stopped"}] * 2
    assert "the session's time ended" in rows[0]["stopped"]
    walls: list[float] = []
    monkeypatch.setattr(snippet, "sealed_execute",
                        lambda code, inp, **kw: walls.append(kw["timeout_s"]) or {})
    node = Graph.from_state(state["graph"]).nodes["check"]
    step_run._sealed(node, {"code": "x"}, {}, tmp_path, time.monotonic() + 20.0)
    step_run._sealed(node, {"code": "x"}, {}, tmp_path)
    assert 1.0 <= walls[0] <= 20.0 and walls[1] == snippet.SEALED_WALL_S


# ── sealed steps ──────────────────────────────────────────────────────────
#: A file that is not text: what the sealed step finds at its place.
BYTES = bytes(range(256))
#: A sealed step after ``solve``: opens the file it reads by name, as bytes, and writes
#: another file of bytes.
SEALED = ("def main(inp):\n"
          "    data = open('answer.txt', 'rb').read()\n"
          "    with open('copy.bin', 'wb') as out:\n"
          "        out.write(data[::-1])\n"
          "    with open('note.txt', 'w') as out:\n"
          "        out.write('seen %d' % len(data))\n"
          "    return {'facts': {'size': len(data), 'in_inp': sorted(inp['files'])}}\n")
ADD_SEALED = {"after": "solve", "kind": "code", "id": "copy", "sealed": True,
              "sees": ["answer.txt"], "writes": ["copy.bin", "note.txt"],
              "produces": ["size", "in_inp"], "text": SEALED, "to": "polish"}
FAILS = {"name": "copy__code",
         "value": "def main(inp):\n    raise ValueError('no rows in ' + open('answer.txt').read())\n"}
#: A sealed code gate around ``solve``: it opens the file its step wrote.
SEALED_GATE = {"step": "solve", "judge": "code", "sealed": True, "max_iterations": 1,
               "text": ("def main(inp):\n"
                        "    return {'verdict': 'proceed', 'reason': open('answer.txt').read()}\n")}

needs_seal = pytest.mark.skipif(not seal.available()[0],
                                reason=f"no seal on this machine: {seal.available()[1]}")


def _with_interpreter(monkeypatch) -> None:
    """The toy Task declares a tool environment, as a Task whose sealed steps run does."""
    monkeypatch.setattr(ComboTask, "tool_environment",
                        ToolEnvironment(summary=item_files_ops.TOOL_SUMMARY,
                                        python=item_files_ops.test_interpreter),
                        raising=False)


@needs_seal
def test_a_sealed_step_runs_alone_on_the_real_files_text_or_not(tmp_path, monkeypatch):
    """A sealed step runs through the command as a run runs it: the file it reads is
    laid in a folder of its own as it was at the step's place, bytes that are not text
    included; what it wrote is shown, a file that is not text by size and a path in the
    workspace that holds its bytes; a sealed step that fails says its error; the
    parent's own folder is not written."""
    _with_interpreter(monkeypatch)
    seen: dict[str, Any] = {}

    def checks(shell: Shell) -> str:
        run = _run_dir(shell)
        (pass_dir,) = run.glob("runs/*/passes/data/t1_*")
        # What ``solve`` left for this item is not text.
        (pass_dir / STEP_SNAPSHOTS / "solve" / "after" / "answer.txt").write_bytes(BYTES)
        before = sorted(p.name for p in pass_dir.iterdir())
        assert shell.run(GRAPH_OP, MODE, "insert", "--args", json.dumps(ADD_SEALED)).returncode == OK
        ran = shell.run(RUN_STEP, "copy", "t1", "t2")
        assert ran.returncode == OK, ran.stderr
        seen["said"] = ran.stdout
        seen["t1"], seen["t2"] = shell.json("step_runs/1/t1.json"), shell.json("step_runs/1/t2.json")
        seen["copy"] = (shell.cwd / "step_runs/1/t1/copy.bin").read_bytes()
        assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FAILS)).returncode == OK
        bad = shell.run(RUN_STEP, "copy", "t2")
        assert bad.returncode == OK, bad.stderr
        seen["bad"], seen["bad_t2"] = bad.stdout, shell.json("step_runs/2/t2.json")
        # A step that leaves a file it declares unwritten is refused as a run refuses it.
        assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(
            {"name": "copy__code", "value": "def main(inp):\n    return {}\n"})).returncode == OK
        assert shell.run(RUN_STEP, "copy", "t2").returncode == OK
        seen["unwritten"] = shell.json("step_runs/3/t2.json")
        # The parent's folder of the item is as it was, and the run's own folders are gone.
        assert sorted(p.name for p in pass_dir.iterdir()) == before
        assert (pass_dir / "answer.txt").read_text() == "final:t1"
        assert list((run / STEP_RUNS).iterdir()) == []
        assert shell.run(RESET).returncode == OK
        return "looked"

    loop, model = _loop(tmp_path, checks)
    _session_ok(model)
    t1, t2 = seen["t1"], seen["t2"]
    assert t1["inputs"] == {"files": {}, "facts": {}} and "not text" in t1["sources"]["answer.txt"]
    assert t1["returned"] == {"facts": {"size": 256, "in_inp": []}, "files": {}}, t1
    assert seen["copy"] == BYTES[::-1]
    assert t1["written"]["copy.bin"] == {"size": 256, "files": 1, "path": "step_runs/1/t1/copy.bin"}
    assert t1["written"]["note.txt"]["text"] == "seen 256"
    assert ("wrote copy.bin: not text, 256 bytes in 1 file(s); open it at "
            "step_runs/1/t1/copy.bin") in seen["said"]
    assert "wrote note.txt: seen 256" in seen["said"]
    # A text file is in ``inp`` and on disk both, as in a run.
    assert t2["inputs"]["files"] == {"answer.txt": "draft:t2"}
    assert t2["returned"]["facts"] == {"size": len("draft:t2"), "in_inp": ["answer.txt"]}
    assert "returned" not in seen["bad_t2"]
    assert "ValueError: no rows in draft:t2" in seen["bad_t2"]["error"]
    assert "error: " in seen["bad"] and "ValueError: no rows in draft:t2" in seen["bad"]
    (session,) = _journal(loop, "agentic_session")
    assert "returned" not in seen["unwritten"]
    assert "declared write 'copy.bin' was not produced" in seen["unwritten"]["error"]
    assert session["tries"] == 0 and session["step_runs"] == 3


@needs_seal
def test_a_sealed_gate_runs_alone_and_says_its_verdict(tmp_path, monkeypatch):
    """A sealed code gate runs through the command: it opens the file its step wrote
    and its verdict and reason come back."""
    _with_interpreter(monkeypatch)
    seen: dict[str, Any] = {}

    def checks(shell: Shell) -> str:
        made = shell.run(GRAPH_OP, MODE, "loop", "--args", json.dumps(SEALED_GATE))
        assert made.returncode == OK, made.stderr
        nodes = shell.json("pipeline/state.json")["graph"]["nodes"]
        (gate,) = [name for name, node in nodes.items()
                   if node.get("kind") == "gate" and node.get("sealed_script")]
        ran = shell.run(RUN_STEP, gate, "t1")
        assert ran.returncode == OK, ran.stderr
        seen["said"], seen["t1"] = ran.stdout, shell.json("step_runs/1/t1.json")
        assert shell.run(RESET).returncode == OK
        return "looked"

    _loop(tmp_path, checks)
    assert seen["t1"]["returned"] == {"verdict": "proceed", "reason": "draft:t1"}, seen["t1"]
    assert "verdict: proceed" in seen["said"] and "reason: draft:t1" in seen["said"]


def test_a_sealed_step_is_refused_plainly_where_no_seal_runs(tmp_path, monkeypatch):
    """On a machine that cannot seal a step, the command says so and runs nothing."""
    monkeypatch.setattr(seal, "available", lambda: (False, "no user namespaces"))
    parent = Polished().state_dict()
    state = nn_edits.apply({"op": "insert", **ADD_SEALED}, parent)
    with pytest.raises(step_run.StepRunRefused, match="cannot seal one \\(no user namespaces\\)"):
        step_run.run_step(parent, state, "copy", {}, ["t1"], work=tmp_path)


def test_a_file_no_step_changed_is_kept_once_across_a_passes_snapshots(tmp_path):
    """A file handed on unchanged is stored once: each later snapshot of it is a link
    to the first copy. A file a step rewrote is a copy of its own, and the pass's own
    file is never a link."""
    from refactory_dsh import items

    pass_dir = tmp_path / "run" / "passes" / "data" / "a_0"
    (pass_dir / ".refactory").mkdir(parents=True)
    (pass_dir / items.PASS_MARKER).write_text(json.dumps({"node": "data", "item": "a", "index": 0}))
    big = pass_dir / "big.bin"
    with items.watching_steps(tmp_path / "run", ["one", "two", "three"]):
        items.snapshot_step(pass_dir, "one", [], "before", {})
        big.write_bytes(BYTES * 16)
        items.snapshot_step(pass_dir, "one", ["big.bin"], "after", {})
        items.snapshot_step(pass_dir, "two", ["big.bin"], "before", {})
        items.snapshot_step(pass_dir, "two", [], "after", {})
        items.snapshot_step(pass_dir, "three", ["big.bin"], "before", {})
        big.write_bytes(BYTES[::-1] * 16)  # same size, other bytes
        items.snapshot_step(pass_dir, "three", ["big.bin"], "after", {})
    held = {f"{step}/{side}": pass_dir / STEP_SNAPSHOTS / step / side / "big.bin"
            for step, side in (("one", "after"), ("two", "before"), ("three", "before"),
                               ("three", "after"))}
    first = held["one/after"].stat().st_ino
    assert held["two/before"].stat().st_ino == held["three/before"].stat().st_ino == first
    assert held["three/after"].stat().st_ino != first
    assert held["three/before"].read_bytes() == BYTES * 16
    assert held["three/after"].read_bytes() == BYTES[::-1] * 16
    assert big.stat().st_nlink == 1


def test_a_sealed_runs_folder_is_marked_as_the_parents_pass_and_knows_its_environment(tmp_path):
    """The folder a sealed step runs in carries what the seal reads to find the step's
    interpreter: the parent pass's marker (its Task) and the run's record of its
    package's environment, both copied; the parent's folder is left as it was."""
    from refactory_dsh.items import PASS_MARKER
    from refactory_dsh.package_env import RUN_RECORD

    run = tmp_path / "runs" / "c1"
    folder = run / "passes" / "data" / "t1_0"
    (folder / ".refactory").mkdir(parents=True)
    (folder / PASS_MARKER).write_text(json.dumps({"task": "combo_mode:ComboTask"}))
    (run / RUN_RECORD).parent.mkdir()
    (run / RUN_RECORD).write_text(json.dumps({"package": "p", "env": None}))
    (folder / "in.bin").write_bytes(BYTES)
    before = sorted(str(p.relative_to(folder)) for p in folder.rglob("*"))
    work = tmp_path / "work"
    fresh = step_run._fresh_pass(work, folder, {"in.bin": folder / "in.bin"})
    assert fresh == work / "passes" / "data" / "t1_0" and fresh != folder
    assert json.loads((fresh / PASS_MARKER).read_text()) == {"task": "combo_mode:ComboTask"}
    assert json.loads((work / RUN_RECORD).read_text()) == {"package": "p", "env": None}
    assert (fresh / "in.bin").read_bytes() == BYTES
    assert sorted(str(p.relative_to(folder)) for p in folder.rglob("*")) == before
