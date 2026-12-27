"""SpreadsheetBench V2's steps pipeline after one change a structure step's ``reshape``
option allows -- a split, a merge whose step has tools, a rewire -- taken through the
checks a proposal passes (`Optimizer.attempt`, `structure_check.check_structure`) and
then run whole on one item with a scripted model, on the walker and on the spine, up to
the item's grade."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

import test_spreadsheetbench_v2_steps as sb
from refactory_dsh.nn import edits as nn_edits
from refactory_dsh.optim import Candidate
from refactory_dsh.optim.structure_check import check_structure
from refactory_dsh.workspace import SEALED_SESSION
from refactory_packages.spreadsheetbench_v2 import steps_mode, steps_port, swe_port
from test_judge_tools import _attempt
from test_spreadsheetbench_v2_steps import (  # noqa: F401 - fixtures
    AGENT_ROUTE, STEPS, VAL, fake_lo, needs_linux, needs_spine, office, sb2_data, sb2_env,
    sb_python)
from test_spreadsheetbench_v2_swe import ROUTE

#: What each replaced step is made into.
MADE = {"split": {"plan": ["plan_a", "plan_b"]}, "merge": {"inspect": ["both"], "plan": ["both"]}}
#: A step's own text: the one thing a step made from it does not share with it.
TEXT = ("prompt_template", "system_prompt_template")


def _runs_with(node: dict[str, Any]) -> dict[str, Any]:
    """Every binding and setting ``node`` runs with, its own text aside."""
    bound = {field: knob for field, knob in node.get("field_bindings") or () if field not in TEXT}
    own = {knob for field, knob in node.get("field_bindings") or () if field in TEXT}
    return {"bindings": bound, "knobs": sorted(set(node.get("knobs") or ()) - own),
            **{key: node.get(key) for key in (
                "role", "route", "retry", "timeout_s", "tools", "tool_policy", "workspace",
                "keeps_tool_markup", "resource_role")}}


@pytest.mark.parametrize("shape", sorted(MADE))
def test_a_made_step_runs_with_every_binding_of_the_step_it_replaces(shape):
    """Side by side on the real graph: each replaced step's bindings and settings, and
    those of each step made from it. The edit names none of them."""
    seed = steps_mode.Steps()
    before = seed.state_dict()
    out = _attempt([EDITS[shape]], mode=seed)
    assert isinstance(out, Candidate), out
    after = out.state["graph"]["nodes"]
    rows = [(old, new, _runs_with(before["graph"]["nodes"][old]), _runs_with(after[new]))
            for old, made in MADE[shape].items() for new in made]
    assert rows and all(old not in after for old, *_ in rows)
    for old, new, had, has in rows:
        assert has == had, (old, new)
        assert had["bindings"] == {"route.max_turns": "max_turns",
                                   "route.bash_timeout_ms": "bash_timeout_ms",
                                   "route.bash_output_chars": "bash_output_chars"}
        assert (had["retry"], had["timeout_s"], had["tools"], had["role"]) == (
            {"on": ["crash"], "times": 1, "timeout_factor": 2}, 900, ["Bash"], "solver")
        # Its text is its own: a task and a system prompt knob named after it, the
        # system prompt starting as the replaced step's; no knob of that step is left.
        own = dict(after[new]["field_bindings"])
        assert (own["prompt_template"], own["system_prompt_template"]) == (
            f"{new}__task", f"{new}__system_prompt")
        knobs = out.state["knobs"]
        assert knobs[f"{new}__system_prompt"]["value"] == swe_port.SYSTEM_TEMPLATE
        assert not knobs[f"{new}__task"]["spec"].get("frozen")
        assert not [name for name in knobs if name.startswith(f"{old}__")]
    # The frozen limits are the ones the seed froze, at their values.
    for name in ("max_turns", "bash_timeout_ms", "bash_output_chars"):
        assert out.state["knobs"][name] == before["knobs"][name]


@pytest.mark.parametrize("step", STEPS)
def test_a_split_without_into_of_a_step_that_writes_files_is_refused(step):
    """The copy's files would reach no step: the refusal says to name the two pieces."""
    out = _attempt([{"op": "split", "step": step}], mode=steps_mode.Steps())
    assert out == [f"E-precondition: {step!r} writes its files with tools, and a split "
                   "without 'into' reviews a copy of it, whose files no step would keep; "
                   "name the two pieces in 'into'"]


def test_a_split_hands_the_first_piece_s_file_to_the_second():
    out = _attempt([EDITS["split"]], mode=steps_mode.Steps())
    assert isinstance(out, Candidate), out
    nodes = out.state["graph"]["nodes"]
    assert nodes["plan_a"]["writes"] == ["plan_a.txt", "draft.md"]
    assert "draft.md" in nodes["plan_b"]["reads"]
    assert "`draft.md`" in out.state["knobs"]["plan_b__task"]["value"]


class OwnRoute(steps_mode.Steps):
    """The steps mode with a route of their own on ``inspect`` and ``plan``."""

    def build(self):
        import dataclasses

        graph = super().build()
        for step in ("inspect", "plan"):
            graph.nodes[step] = dataclasses.replace(graph.nodes[step], route={"model": "other"})
        return graph


@pytest.mark.parametrize("shape", ["split", "merge"])
def test_a_step_with_its_own_route_is_split_and_merged_with_it(shape):
    """The made steps keep the route of the step they replace, which is no new route; a
    step that sets that route anew is still refused."""
    out = _attempt([EDITS[shape]], mode=OwnRoute())
    assert isinstance(out, Candidate), out
    made = [n for old, new in MADE[shape].items() for n in new]
    assert [out.state["graph"]["nodes"][n]["route"] for n in made] == [{"model": "other"}] * len(made)
    added = _attempt([{"op": "insert", "after": "plan", "kind": "agent", "id": "more",
                       "text": "Look again.", "route": {"model": "other"}, "to": "implement"}],
                     mode=OwnRoute())
    assert isinstance(added, list) and any(r.startswith("E-route") for r in added), added


def test_two_steps_that_ran_differently_merge_to_the_looser_limit_or_are_refused():
    """The merged step keeps the longer timeout, the retry with more tries and the
    larger of two bound limits; steps on different backends are not merged."""
    seed = steps_mode.Steps().state_dict()

    def merged(**changes: Any) -> Any:
        state = json.loads(json.dumps(seed))
        state["graph"]["nodes"]["plan"].update(changes)
        return state

    state = merged(timeout_s=1200, retry={"on": ["crash"], "times": 3})
    state = nn_edits.apply({"op": "add_knob", "name": "plan_turns",
                            "spec": {"kind": "int", "default": 80, "frozen": True}}, state)
    plan = state["graph"]["nodes"]["plan"]
    plan["field_bindings"] = [[f, "plan_turns" if f == "route.max_turns" else k]
                              for f, k in plan["field_bindings"]]
    plan["knobs"] = [*plan["knobs"], "plan_turns"]
    node = nn_edits.apply(EDITS["merge"], state)["graph"]["nodes"]["both"]
    assert (node["timeout_s"], node["retry"]) == (
        1200, {"on": ["crash"], "times": 3, "timeout_factor": 2})
    assert dict(node["field_bindings"])["route.max_turns"] == "plan_turns"
    assert dict(node["field_bindings"])["route.bash_timeout_ms"] == "bash_timeout_ms"
    # A split of the step that alone holds a frozen setting carries it to its pieces.
    pieces = nn_edits.apply(EDITS["split"], state)
    assert "plan_turns" in pieces["knobs"]
    assert [dict(pieces["graph"]["nodes"][n]["field_bindings"])["route.max_turns"]
            for n in MADE["split"]["plan"]] == ["plan_turns"] * 2
    for changes, what in (({"role": "ceo"}, "role"), ({"route": {"model": "other"}}, "route")):
        with pytest.raises(nn_edits.EditError) as refused:
            nn_edits.apply(EDITS["merge"], merged(**changes))
        assert str(refused.value) == (
            f"'inspect' and 'plan' run on different backends ({what}), and one step runs "
            "on one; merge steps that run alike")
    # A setting each holds in a knob of its own that is no number: neither is the looser.
    worded = nn_edits.apply({"op": "add_knob", "name": "plan_effort",
                             "spec": {"kind": "str", "default": "high", "frozen": True}}, seed)
    worded = nn_edits.apply({"op": "add_knob", "name": "inspect_effort",
                             "spec": {"kind": "str", "default": "low", "frozen": True}}, worded)
    for step in ("inspect", "plan"):
        node = worded["graph"]["nodes"][step]
        node["field_bindings"] = [*node["field_bindings"], ["route.effort", f"{step}_effort"]]
        node["knobs"] = [*node["knobs"], f"{step}_effort"]
    with pytest.raises(nn_edits.EditError) as refused:
        nn_edits.apply(EDITS["merge"], worded)
    assert "run on different backends (route.effort)" in str(refused.value)
    # The resource role they share stays the made step's; one they do not share is not.
    for roles, kept in ((("work", "work"), "work"), (("work", None), None)):
        state = json.loads(json.dumps(seed))
        for step, role in zip(("inspect", "plan"), roles):
            if role:
                state["graph"]["nodes"][step]["resource_role"] = role
        assert nn_edits.apply(EDITS["merge"], state)["graph"]["nodes"]["both"].get(
            "resource_role") == kept
        if roles[1]:
            split = nn_edits.apply(EDITS["split"], state)["graph"]["nodes"]
            assert [split[n].get("resource_role") for n in MADE["split"]["plan"]] == [kept] * 2


A, B, M, R = "PLAN-PART-A", "PLAN-PART-B", "BOTH-STEPS", "PLAN-AGAIN"
MARKS = [A, B, M, R]
EDITS = {
    # Neither names tools, a route or a limit: a step made from another runs as it did.
    "split": {"op": "split", "step": "plan", "into": [
        {"kind": "agent", "id": "plan_a", "text": f"{A}: draft it.",
         "writes": ["plan_a.txt", "draft.md"]},
        {"kind": "agent", "id": "plan_b", "text": f"{B}: write plan.md."}]},
    "merge": {"op": "merge", "steps": ["inspect", "plan"], "id": "both",
              "text": f"{M}: note the sheets, then write plan.md."},
    "rewire": {"op": "rewire", "step": "plan", "sees": ["task", "prepare", "inspect"],
               "text": f"{R}: plan from the notes."},
}
_BASE = sb._commands(implement=8, verify=7)  # noqa: SLF001
COMMANDS = {**_BASE,
            # The second piece makes the plan from the file the first one wrote.
            A: ["echo 'set B1' > draft.md"], B: ["cp draft.md plan.md && echo PLANNED"],
            M: [*_BASE["inspect"], *_BASE["plan"]],
            R: _BASE["plan"]}
ORDER = {"split": ["inspect", A, B, "implement", "verify"],
         "merge": [M, "implement", "verify"],
         "rewire": ["inspect", R, "implement", "verify"]}
#: The files of the pass each new or rewired step wrote, with what the test's commands put there.
WROTE = {"split": {"plan.md": "set B1\n", "plan_reply.txt": f"{B} done."},
         "merge": {"plan.md": "set B1\n", "plan_reply.txt": f"{M} done."},
         "rewire": {"plan.md": "set B1\n", "plan_reply.txt": f"{R} done."}}


def _step_of(prompt: str) -> str:
    # The step's own text comes first; a later step's prompt may carry its reply.
    found = sorted((prompt.index(mark), mark) for mark in MARKS if mark in prompt)
    if found:
        return found[0][1]
    (n,) = re.findall(r"This is step (\d) of 4", prompt)
    return STEPS[int(n) - 1]


@pytest.fixture
def reshaped(request, monkeypatch):
    """The steps mode's state after the edit, as a proposal of it is taken: applied and
    checked by the optimizer, then by the structure step's check with ``reshape``."""
    edit = EDITS[request.param]
    seed = steps_mode.Steps()
    out = _attempt([edit], mode=seed)
    assert isinstance(out, Candidate), out
    assert check_structure(out.own_edits(), seed.state_dict(), out.state,
                           protected=seed.edit_protected(), reshape=True) == []
    state = sb._state  # noqa: SLF001
    monkeypatch.setattr(sb, "_state", lambda **knobs: nn_edits.apply(edit, state(**knobs)))
    monkeypatch.setattr(sb, "_step_of", _step_of)
    assert sb._state()["graph"]["nodes"] == {  # noqa: SLF001
        **sb._state()["graph"]["nodes"], **out.state["graph"]["nodes"]}  # noqa: SLF001
    return request.param


def _checked(shape: str, calls: list[dict[str, Any]], record: dict[str, Any], work: Path,
             limits: list[Any]) -> None:
    assert (record["id"], record["passed"]) == (VAL, True), record
    assert [c["step"] for c in calls] == ORDER[shape]
    # Every call, of a made step as of a kept one, runs under the frozen turn cap and
    # bash limits, with Bash and the system prompt the steps had.
    assert limits == [(ROUTE, ["Bash"], swe_port.SYSTEM_TEMPLATE)] * len(calls)
    by = {c["step"]: c for c in calls}
    for step in ("implement", "verify"):
        assert by[step]["prompt"].strip() == steps_port.render(step, "Put 7 in B1.").strip()
        # The steps after the change read what its step wrote in the replaced steps' place.
        assert {"plan.md", "inspect_notes.md"} <= set(by[step]["files"])
    assert not [c["step"] for c in calls if SEALED_SESSION in c["prompt"]]
    assert "B1 IS 8" in by["verify"]["seen"][0], by["verify"]["seen"]
    (final_path,) = work.rglob("final.json")
    pass_dir, final = final_path.parent, json.loads(final_path.read_text())
    for name, text in WROTE[shape].items():
        assert (pass_dir / name).read_text().strip() == text.strip(), name
    assert "Sheet1" in (pass_dir / "inspect_notes.md").read_text()
    # Graded as before; a replaced step ran no session, so its turns are unknown.
    assert final["fail_reason"] == ""
    assert final.get("steps_without_reply") == (["inspect"] if shape == "merge" else None)
    replaced = {"split": ["plan"], "merge": ["inspect", "plan"], "rewire": []}[shape]
    assert all(final["step_turns"][step] is None for step in replaced)
    assert record["prediction"].startswith("## Eval Result: PASS")
    # Known limit: the merged step answers once, saved as the second step's reply file,
    # so the mode's own count names the first step as silent. It changes neither the
    # item's pass nor its score, and no field of the record a proposer is shown says it.
    assert (record["passed"], record["score"], record["error_text"], record["error_kind"]) == (
        True, 1.0, None, None)
    said = " ".join(str(record.get(key) or "") for key in ("prediction", "details"))
    assert "reply" not in said and "steps_without_reply" not in said


@needs_linux
@pytest.mark.parametrize("reshaped", sorted(EDITS), indirect=True)
def test_a_reshaped_pipeline_runs_and_scores_on_the_walker(tmp_path, sb2_env, office, reshaped):
    model = sb.StepsStub(COMMANDS)
    (record,) = sb._walk(tmp_path, model).item_records  # noqa: SLF001
    calls = [{**c, "files": sorted(c["files"])} for c in model.calls]
    assert len(model.routes) == len(calls)
    limits = [(route, list(c["tools"]), c["system"]) for route, c in zip(model.routes, calls)]
    _checked(reshaped, calls, record, tmp_path / "walk", limits)


@needs_linux
@needs_spine
@pytest.mark.parametrize("reshaped", sorted(EDITS), indirect=True)
def test_a_reshaped_pipeline_runs_and_scores_on_the_spine(tmp_path, sb2_env, office, reshaped):
    from refactory_dsh.model import DshModelClient

    root = tmp_path / "dsh"
    root.mkdir()
    log, script = root / "calls.jsonl", root / "steps_dsh.py"
    text = sb.STEPS_DSH.format(log=str(log), steps=list(STEPS), commands=COMMANDS)
    choose = (f"step = min((m for m in {MARKS!r} if m in prompt), key=prompt.index, "
              f"default=None) or {list(STEPS)!r}"
              '[int(re.findall(r"This is step (\\d) of 4", prompt)[0]) - 1]')
    text, changed = re.subn(r"^step = .*$", lambda _m: choose, text, flags=re.M)
    assert changed == 1
    script.write_text(text)
    cli = root / "dsh"
    cli.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{script}" "$@"\n')
    cli.chmod(0o755)
    client = DshModelClient(**AGENT_ROUTE, dsh_cli=str(cli), attempts=1, timeout_s=120)
    record = sb._drain(tmp_path, client)  # noqa: SLF001
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    envs = [c["config"]["env"] for c in calls]
    limits = [({"max_turns": env["REFACTORY_MAX_TURNS"],
                "bash_timeout_ms": env["REFACTORY_BASH_TIMEOUT_MS"],
                "bash_output_chars": env["REFACTORY_BASH_OUTPUT_CHARS"]},
               env["REFACTORY_SEALED_TOOLS"].split(","), env["REFACTORY_SYSTEM_PROMPT"])
              for env in envs]
    _checked(reshaped, calls, record, tmp_path / "spine", limits)
