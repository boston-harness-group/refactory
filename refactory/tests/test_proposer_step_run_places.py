"""What ``refactory-run-step`` shows an added step, against what a try of the changed
pipeline really gives it, place by place (`optim.step_run`).

One real loop on the walker with a scripted agent in a sealed workspace. For each case
the session applies its edits, runs the added step alone, then tries the changed
pipeline on the same items; the step writes what it was given, so the try's own file
says what a real run gave it. A step run may decline an item (unknown, or not on the
item's way); what it does show must be what the real run gave. Only the model is
scripted.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import seal, strategies
from refactory_dsh.loop import LoopConfig
from refactory_dsh.optim import step_run
from refactory_dsh.optim.agentic_workspace import GRAPH_OP, OK, RESET, RUN_STEP, TRY

from step_places_mode import Places
from test_agentic_proposer import AgentModel, Script, Shell, _session_ok
from test_loop import _patch_mode
from test_sealed_tools import _sealable

MODE = "fake/places"
ITEMS = ("t1", "t2")  # t1 goes the odd way, t2 the even way


class PlacesModel(AgentModel):
    """Each agent step answers ``<its word>:<item>``; a system prompt that says LOUD
    is heard, so a changed step answers something else."""

    def for_node(self, node_id: str, role: str | None = None) -> "PlacesModel":
        view = object.__new__(PlacesModel)
        view.__dict__ = self.__dict__.copy()
        view.node = node_id
        view._root = getattr(self, "_root", self)
        return view

    def complete(self, prompt: str, *, system: str = "", **kwargs: Any) -> str:
        for head, said in (("Item ", "draft"), ("A ", "a"), ("B ", "b"), ("Polish ", "final")):
            if prompt.startswith(head):
                return (f"{said}:{prompt[len(head):].split()[0]}"
                        + ("!LOUD" if "LOUD" in system else ""))
        return super().complete(prompt, system=system, **kwargs)


def echo(*sees: str, **more: Any) -> dict[str, Any]:
    """A code step that writes what it was given."""
    return {"kind": "code", "id": "echo", "sees": list(sees), "writes": ["echo.txt"],
            "text": ("import json\ndef main(inp):\n"
                     "    return {'files': {'echo.txt': json.dumps(inp, sort_keys=True)}}\n"),
            **more}


#: A sealed step that writes what it was given and what it finds beside it: ``inp``,
#: the names in its folder, and the bytes of the file it reads.
SEALED_ECHO = {
    "kind": "code", "id": "echo", "sealed": True, "sees": ["answer.txt", "left.txt"],
    "writes": ["echo.txt"],
    "text": ("import json, os\ndef main(inp):\n"
             "    beside = sorted(os.listdir('.'))\n"
             "    read = open('answer.txt', 'rb').read().hex()\n"
             "    return {'files': {'echo.txt': json.dumps({'inp': inp, 'beside': beside,\n"
             "                                              'read': read}, sort_keys=True)}}\n")}

RAN, UNKNOWN, OTHER_WAY = "ran", "unknown", "not this way"
LOUD = ("set_knob", {"name": "draft__system_prompt", "value": "You draft. LOUD"})
#: name, edits, what the step run does on t1 and on t2, a word of each said reason.
CASES: list[tuple[str, list[tuple[str, dict[str, Any]]], tuple[str, str], str]] = [
    ("before a step that rewrites the file",
     [("insert", {"after": "draft", "to": "polish", **echo("answer.txt", "question")})],
     (RAN, RAN), ""),
    ("after a step only odd items reach",
     [("insert", {"after": "a", "to": "polish", **echo("answer.txt")})],
     (RAN, UNKNOWN), "did not get to this place"),
    ("on the odd way of a gate",
     [("insert", {"before": "a", "to": "polish", **echo("answer.txt")})],
     (RAN, OTHER_WAY), "'route' did not answer 'odd'"),
    ("on the even way of a gate",
     [("insert", {"before": "b", "to": "polish", **echo("answer.txt")})],
     (OTHER_WAY, RAN), "'route' did not answer 'even'"),
    ("where two ways that write the file meet",
     [("insert", {"after": "mid", "to": "polish", **echo("answer.txt")})],
     (RAN, RAN), ""),
    ("inside a loop",
     [("insert", {"after": "work", "to": "draft", **echo("loop.txt", "n")})],
     (RAN, RAN), ""),
    ("after a loop",
     [("insert", {"before": "prep", "to": "draft", **echo("g.txt", "loop.txt", "n")})],
     (RAN, RAN), ""),
    ("first in the pass",
     [("insert", {"before": "work", "to": "draft", **echo("current_item.json")})],
     (RAN, RAN), ""),
    ("before a fork",
     [("insert", {"before": "split", "to": "draft", **echo("question", "loop.txt")})],
     (RAN, RAN), ""),
    ("after a fork's join, with a file only odd items have",
     [("insert", {"after": "merge", "to": "draft", **echo("left.txt", "odd.txt", "r")})],
     (RAN, RAN), ""),
    ("after a step the session changed",
     [LOUD, ("insert", {"after": "draft", "to": "polish", **echo("answer.txt")})],
     (UNKNOWN, UNKNOWN), "'draft', which this session changed"),
    ("reading what an unchanged step makes from a changed step's file",
     [LOUD, ("insert", {"after": "mid", "to": "polish", **echo("mid.txt")})],
     (UNKNOWN, UNKNOWN), "the file 'mid.txt' is made by 'mid'"),
    ("reading what an unchanged step makes",
     [("insert", {"after": "mid", "to": "polish", **echo("mid.txt")})],
     (RAN, RAN), ""),
    ("reading what a changed step does not make",
     [LOUD, ("insert", {"after": "draft", "to": "polish", **echo("left.txt", "question")})],
     (RAN, RAN), ""),
    ("after a gate whose step before it the session removed",
     [("remove", {"step": "late"}),
      ("insert", {"before": "prep", "to": "draft", **echo("loop.txt")})],
     (UNKNOWN, UNKNOWN), "the gate 'check' before this place is new or changed"),
    ("a sealed step, beside the files it reads",
     [("insert", {"after": "draft", "to": "polish", **SEALED_ECHO})],
     (RAN, RAN), ""),
]


def _loop(tmp_path: Path, script: Script) -> PlacesModel:
    _sealable()
    model = PlacesModel(script)
    with _patch_mode(Places):
        loop = strategies.create(
            "default", MODE,
            LoopConfig(epochs=1, batch_size=1, optimizer="agentic", seed=3,
                       runs_root=tmp_path / "run", holdout=0.0, max_evaluations=60,
                       strategy="default", integrity_judge="off",
                       optimizer_options={"max_tries": len(CASES)}),
            project=Path("."), model=model)
        loop.run()
    return model


@pytest.mark.skipif(not seal.available()[0], reason=f"no seal here: {seal.available()[1]}")
def test_what_a_step_run_shows_is_what_a_real_run_gives_the_step(tmp_path):
    """Place by place: where the step run runs an item, the step got exactly what a
    try of the changed pipeline gave it on that item (a sealed step: its ``inp``, the
    files beside it and their bytes); where the real run differs or cannot be known
    from the parent's run, the item is not run and the reason is said."""
    seen: list[dict[str, Any]] = []

    def cases(shell: Shell) -> str:
        for number, (name, edits, _, _) in enumerate(CASES, start=1):
            assert shell.run(RESET).returncode == OK
            for op, args in edits:
                made = shell.run(GRAPH_OP, MODE, op, "--args", json.dumps(args))
                assert made.returncode == OK, (name, made.stderr)
            ran = shell.run(RUN_STEP, "echo", *ITEMS)
            assert ran.returncode == OK, (name, ran.stderr)
            tried = shell.run(TRY, *ITEMS)
            assert tried.returncode == OK, (name, tried.stderr)
            row: dict[str, Any] = {"name": name, "said": ran.stdout, "try": tried.stdout,
                                   "summary": shell.json(f"step_runs/{number}/summary.json")}
            for item in ITEMS:
                row[item] = shell.json(f"step_runs/{number}/{item}.json")
                real = shell.cwd / f"tries/{number}/{item}/files/echo.txt"
                row[f"real {item}"] = json.loads(real.read_text()) if real.exists() else None
            seen.append(row)
        assert shell.run(RESET).returncode == OK
        return "looked"

    model = _loop(tmp_path, cases)
    _session_ok(model)
    assert len(seen) == len(CASES)
    for (name, _, outcomes, reason), row in zip(CASES, seen):
        assert tuple(entry["outcome"] for entry in row["summary"]["items"]) == outcomes, (name, row)
        assert reason in row["said"], (name, row["said"])
        for item, outcome in zip(ITEMS, outcomes):
            shown, real = row[item], row[f"real {item}"]
            if outcome == OTHER_WAY:
                assert real is None, (name, item, "the real run ran the step on this item")
            if outcome != RAN:
                assert "inputs" not in shown and "returned" not in shown, (name, item, shown)
                continue
            assert "error" not in shown, (name, item, shown)
            gave = shown["returned"]["files"]["echo.txt"]
            assert json.loads(gave) == real, (name, item, shown, real, row["try"])
            if name.startswith("a sealed step"):
                assert real["inp"] == shown["inputs"] and "answer.txt" in real["beside"]
                assert bytes.fromhex(real["read"]).decode() == f"draft:{item}"
            else:
                assert real == shown["inputs"], (name, item)
    by_name = {row["name"]: row for row in seen}
    # In a loop the visit shown is named.
    assert by_name["inside a loop"]["t1"]["sources"] == {
        "loop.txt": "as 'work' left it (visit 2 of 2)", "n": "as 'work' left it (visit 2 of 2)"}
    # A file the item does not have is said to be absent, and is not in ``inp``.
    absent = by_name["after a fork's join, with a file only odd items have"]
    assert absent["t1"]["absent"] == [] and "odd.txt" in absent["t1"]["inputs"]["files"]
    assert absent["t2"]["absent"] == ["odd.txt"] and "odd.txt" not in absent["t2"]["inputs"]["files"]
    assert "not there: odd.txt" in absent["said"]


def test_a_place_after_a_gate_the_parents_run_says_nothing_of_is_unknown(tmp_path):
    """When a gate before the place is new, changed, or given what a changed step makes,
    which way the item goes is not known, and the item is not run."""
    parent = Places().state_dict()
    from refactory_dsh.nn import edits as nn_edits
    from refactory_dsh.nn.graph import Graph

    state = nn_edits.apply({"op": "insert", "before": "a", "to": "polish", **echo("answer.txt")},
                           parent)
    graph = Graph.from_state(state["graph"])
    body = graph.data_body("data")
    ids = set(parent["graph"]["nodes"])
    # The new step, and the step its output was handed to (its node reads one more file).
    assert step_run.changed(parent, state, graph, body) == ({"echo", "polish"}, set())
    went, why = step_run.way(parent, graph, ids, body, "echo", tmp_path, {"route"})
    assert went == "unknown" and "the gate 'route' before this place is new or changed" in why
    found = step_run.inputs_at(graph, ids, body, "echo", tmp_path, bad={"route"},
                               parent_state=parent)
    assert set(found) == {"unknown"}
