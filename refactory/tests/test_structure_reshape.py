"""The structure step's ``reshape`` option: one proposal may be one ``split``, ``merge`` or
``rewire`` (`structure_check.RESHAPE_OPS`), beside the additions. The checks, what a
request and a session's reference list, and the rest of the step for a change that
replaces a step: the trial and its audit, a step run, memory, the kept candidates, the
write-back to code and a resumed run. Each test fails when the behaviour it names is
reverted."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import strategies
from refactory_dsh.loop import Loop, LoopConfig
from refactory_dsh.nn import edits as nn_edits
from refactory_dsh.optim import Candidate
from refactory_dsh.optim.structure_check import (
    RESHAPE_OPS, change_place, check_structure, refused_ops, trial_steps)
from test_judge_tools import _attempt, _code_mode
from test_loop import _patch_mode
from test_structure_check import StructureModel

# ── SpreadsheetBench V2's steps graph: inspect → plan → implement → verify ─────────

SPLIT_CODE = {"op": "split", "step": "plan", "into": [{"kind": "code"}, {"kind": "code"}]}
SPLIT_AGENTS = {"op": "split", "step": "plan", "into": [
    {"kind": "agent", "tools": ["Bash"], "text": "Read the notes."},
    {"kind": "agent", "tools": ["Bash"], "text": "Write plan.md."}]}
MERGE = {"op": "merge", "steps": ["inspect", "plan"]}
REWIRE = {"op": "rewire", "step": "plan", "sees": ["task", "prepare", "inspect"],
          "text": "Plan the change."}
V2 = {"split": SPLIT_CODE, "merge": MERGE, "rewire": REWIRE}


def _steps():
    from refactory_packages.spreadsheetbench_v2 import steps_mode

    return steps_mode.Steps()


def _made(edit: dict[str, Any], mode: Any = None) -> Candidate:
    out = _attempt([edit], mode=mode or _steps())
    assert isinstance(out, Candidate), out
    return out


def _made_all(edits: list[dict[str, Any]]) -> Candidate:
    out = _attempt(edits, mode=_steps())
    assert isinstance(out, Candidate), out
    return out


def _check(edit: dict[str, Any], *, state: dict | None = None, **given: Any) -> list[str]:
    seed, out = _steps().state_dict(), _made(edit)
    given.setdefault("protected", _steps().edit_protected())
    return check_structure(out.own_edits(), seed, state or out.state, **given)


@pytest.mark.parametrize("name", sorted(V2))
def test_a_reshape_is_one_legal_change_only_with_the_option(name):
    """Off, as before: each is refused as no addition. On: each passes."""
    (off,) = _check(V2[name])
    assert off.startswith("E-structure: an addition must"), off
    assert _check(V2[name], reshape=True) == []
    assert RESHAPE_OPS == {"split", "merge", "rewire"}


def test_the_option_lets_in_no_other_operator_and_keeps_the_additions_rules():
    """`serialize` and `remove` stay out, an insert is still an addition, and two
    changes are still two."""
    seed = _steps().state_dict()
    removed = nn_edits.apply({"op": "remove", "step": "verify"}, seed)
    (reason,) = check_structure([{"op": "remove", "step": "verify"}], seed, removed, reshape=True)
    assert reason.startswith("E-structure: an addition must add at least one step")
    insert = {"op": "insert", "after": "plan", "kind": "agent", "text": "Check the plan."}
    assert _check(insert, reshape=True) == []
    both = [SPLIT_CODE, {"op": "rewire", "step": "verify", "text": "Check it."}]
    state = nn_edits.apply(both[1], nn_edits.apply(both[0], seed))
    (reason,) = check_structure(both, seed, state, reshape=True)
    assert reason == "E-structure: a structure step allows exactly one logical change, got 2"


def test_a_reshape_replaces_no_protected_step_and_loses_no_output_a_kept_step_reads():
    (reason,) = _check(SPLIT_CODE, reshape=True, protected=("data", "plan"))
    assert reason == "E-structure: cannot replace protected step(s): plan"
    assert _check(REWIRE, reshape=True, protected=("data", "plan")) == [], "a rewire replaces none"
    state = copy.deepcopy(_made(SPLIT_CODE).state)
    state["graph"]["nodes"]["plan_b"]["writes"].remove("plan.md")
    (reason,) = _check(SPLIT_CODE, reshape=True, state=state)
    assert reason == ("E-structure: every output a later step reads must still be made, but no "
                      "step makes what implement reads plan.md; verify reads plan.md "
                      "(anchor: split)")


def test_each_step_a_reshape_makes_has_a_text_knob_of_its_own_and_so_has_a_rewired_one():
    """One made step with no open text knob is refused though the other has one; a
    rewire is held to the step it rewires."""
    state = copy.deepcopy(_made(SPLIT_CODE).state)
    state["knobs"]["plan_a__code"]["spec"]["frozen"] = True
    (reason,) = _check(SPLIT_CODE, reshape=True, state=state)
    assert reason == ("E-structure: the new step(s) plan_a have no unfrozen text knob to tune "
                      "(anchor: split)")
    state = copy.deepcopy(_made(REWIRE).state)
    assert _check(REWIRE, reshape=True, state=state) == []
    for knob in ("plan__task", "plan__system_prompt"):
        state["knobs"][knob]["spec"]["frozen"] = True
    (reason,) = _check(REWIRE, reshape=True, state=state)
    assert reason == ("E-structure: the rewired step plan has no unfrozen text knob to tune "
                      "(anchor: rewire)")


def test_a_reshape_s_place_is_the_steps_it_works_on():
    """A split's and a merge's place is the steps replaced and its kind what it makes;
    a rewire's place is its step, whatever it gives it. The same operator at the same
    place making the same kind is refused next to a kept one; anything else passes."""
    seed = _steps().state_dict()

    def place(edit: dict) -> dict:
        out = _made(edit)
        return change_place(out.own_edits(), seed, out.state)

    assert place(SPLIT_CODE) == {"op": "split", "at": [["plan"]], "kind": ["code"],
                                 "said": "`split` (in place of `plan`, adding code)"}
    assert place(MERGE) == {"op": "merge", "at": [["inspect", "plan"]], "kind": ["agent"],
                            "said": "`merge` (in place of `inspect` and `plan`, adding agent)"}
    assert place(REWIRE) == {"op": "rewire", "at": [["plan"]], "kind": [],
                             "said": "`rewire` (of `plan`)"}

    def refused(edit: dict, kept: dict) -> bool:
        reasons = _check(edit, reshape=True, kept_places=[{**place(kept), "candidate": "c1"}])
        assert not reasons or reasons[0].startswith(
            f"E-structure-place: this round already keeps a change by {place(kept)['said']}: "
            "candidate `c1`."), reasons
        return bool(reasons)

    other_code = {"op": "split", "step": "plan", "into": [{"kind": "code", "id": "only"}]}
    assert refused(other_code, SPLIT_CODE)
    assert not refused(SPLIT_AGENTS, SPLIT_CODE), "another kind in the same step's place"
    assert not refused({**SPLIT_CODE, "step": "inspect"}, SPLIT_CODE), "another step"
    assert refused({**MERGE, "text": "Do both."}, MERGE)
    assert not refused({"op": "merge", "steps": ["implement", "verify"]}, MERGE)
    assert refused({"op": "rewire", "step": "plan", "sees": ["task", "prepare"],
                    "text": "Plan from the task alone."}, REWIRE)
    assert place({**REWIRE, "sees": ["task", "prepare"]})["at"] == [["plan"]]
    assert not refused({**REWIRE, "step": "verify"}, REWIRE)
    assert not refused(REWIRE, SPLIT_CODE) and not refused(SPLIT_CODE, REWIRE)
    insert = {"op": "insert", "after": "inspect", "kind": "agent", "text": "Check the notes."}
    assert not refused(insert, SPLIT_CODE) and not refused(SPLIT_CODE, insert)


def test_the_trial_watches_what_a_reshape_makes_and_the_step_a_rewire_rewires():
    seed = _steps().state_dict()

    def steps(edit: dict) -> list[str]:
        out = _made(edit)
        return trial_steps(out.own_edits(), seed, out.state)

    assert steps(SPLIT_CODE) == ["plan_a", "plan_b"]
    assert steps(MERGE) == ["inspect_plan"]
    assert steps(REWIRE) == ["plan"]
    assert steps({"op": "insert", "after": "plan", "kind": "agent", "id": "new",
                  "tools": ["Bash"], "text": "Check."}) == ["new"]


# ── merge and split: what tools change ───────────────────────────────────────────

def test_a_merged_agent_with_tools_writes_the_first_steps_files_later_steps_read():
    """`implement`, `verify` and `finalize` read what `inspect` writes. The merged step
    keeps the sealed steps' tools, so it is given those files to write beside `plan`'s:
    each a declared write, never a session log."""
    from refactory_dsh.workspace import is_session_log

    nodes = _made(MERGE).state["graph"]["nodes"]
    merged = nodes["inspect_plan"]
    assert merged["tools"] == ["Bash"]
    assert merged["writes"] == ["plan_reply.txt", "plan.md", "inspect_reply.txt",
                                "inspect_notes.md"]
    assert not [name for name in merged["writes"] if is_session_log(name)]
    assert "inspect_notes.md" in nodes["implement"]["reads"]
    late = _made({"op": "merge", "steps": ["implement", "verify"], "tools": ["Bash"],
                  "text": "Do both."}).state["graph"]["nodes"]["implement_verify"]
    assert late["writes"] == ["verify_reply.txt", "verify_report.md", "output.xlsx",
                              "implement_reply.txt"]


def test_a_merge_without_tools_stays_refused_and_says_what_to_do():
    """Code cannot write another step's files for it; an agent without tools writes its
    reply only. A fact of the first step is made by no merged step, tools or not."""
    out = _attempt([{**MERGE, "kind": "code"}], mode=_steps())
    assert out == [
        "E-precondition: finalize, implement, verify read(s) what 'inspect' makes, which a "
        "merged step would no longer make: an agent with 'tools' writes inspect_reply.txt, "
        "inspect_notes.md too, so merge them into one (\"kind\": \"agent\" and \"tools\")"]
    from reshape_mode import Chain

    edit = {"op": "merge", "steps": ["prep", "note"]}
    for tools in ({}, {"tools": ["bash"]}):
        out = _attempt([{**edit, **tools}], mode=Chain())
        assert out == ["E-precondition: draft, solve read(s) what 'prep' makes, which a merged "
                       "step would no longer make"], out


def test_a_split_that_names_no_tools_keeps_the_sealed_step_s_own():
    """The halves of a sealed step are sealed as it was, so the last writes each of its
    files: no 'tools' needs naming."""
    out = _made({"op": "split", "step": "plan", "into": [
        {"kind": "agent", "text": "First."}, {"kind": "agent", "text": "Then."}]})
    nodes = out.state["graph"]["nodes"]
    assert [nodes[n]["tools"] for n in ("plan_a", "plan_b")] == [["Bash"], ["Bash"]]
    assert nodes["plan_b"]["writes"] == ["plan_reply.txt", "plan.md"]
    assert isinstance(_attempt([SPLIT_AGENTS], mode=_steps()), Candidate)


def test_a_rewire_that_names_neither_sees_nor_text_is_refused():
    """What a step should read is said, never guessed from its prompt: the refusal lists
    what it reads now. On the steps pipeline and on a plain graph."""
    from reshape_mode import Chain

    for step, reads in (
            ("verify", "SKILL.md, input.xlsx, inspect_notes.md, instruction, output.xlsx, "
                       "output_path, plan.md, skill_section, spreadsheet_path"),
            ("plan", "SKILL.md, input.xlsx, inspect_notes.md, instruction, output_path, "
                     "skill_section, spreadsheet_path")):
        assert _attempt([{"op": "rewire", "step": step}], mode=_steps()) == [
            f"E-precondition: a rewire names in 'sees' everything {step!r} should read; it "
            f"reads now: {reads}"]
    assert _attempt([{"op": "rewire", "step": "draft"}], mode=Chain()) == [
        "E-precondition: a rewire names in 'sees' everything 'draft' should read; it reads "
        "now: note, question"]


def test_a_rewire_that_leaves_an_input_out_says_so_and_a_refusal_names_the_source():
    """Leaving out what the step reads now is a rewire's point, and the candidate's notes
    say what it no longer reads. A slot of the kept prompt that would go unfilled is
    refused with the step that makes it."""
    out = _made({"op": "rewire", "step": "verify", "sees": ["task", "prepare", "inspect", "plan"]})
    assert "output.xlsx" not in out.state["graph"]["nodes"]["verify"]["reads"]
    assert any("took output.xlsx away from verify" in note for note in out.notes), out.notes
    (refused,) = _attempt([{"op": "rewire", "step": "plan", "sees": ["task", "inspect"]}],
                          mode=_steps())
    assert refused.startswith(
        "E-precondition: the prompt of step 'plan' names {{skill_section}}, which the step "
        "will not receive (not in its reads or available facts); name its source in 'sees' "
        "({{skill_section}} is made by prepare), or ")
    (refused,) = _attempt([{"op": "rewire", "step": "plan", "sees": ["inspect"]}], mode=_steps())
    assert refused.startswith(
        "E-precondition: the prompt of step 'plan' names {{instruction}}, {{output_path}}, "
        "{{skill_section}}, {{spreadsheet_path}}, which the step will not receive")


def test_the_pieces_of_an_unsealed_tool_step_keep_its_tools_unless_one_says_otherwise():
    from structure_fuzz_graphs import ToolStep

    seed = ToolStep().state_dict()["graph"]["nodes"]["gather"]
    assert (seed.get("tool_policy"), seed["workspace"]["kind"]) == (None, "scratch")
    pieces = [{"kind": "agent", "id": "g1", "text": "Look: {{brief}}"},
              {"kind": "agent", "id": "g2", "text": "Write found.txt."}]
    out = _attempt([{"op": "split", "step": "gather", "into": pieces}], mode=ToolStep(),
                   sealed=False)
    assert isinstance(out, Candidate), out
    nodes = out.state["graph"]["nodes"]
    for piece in ("g1", "g2"):
        assert (nodes[piece].get("tool_policy"), nodes[piece].get("tools") or [],
                nodes[piece]["workspace"]) == (None, [], seed["workspace"])
    out = _attempt([{"op": "split", "step": "gather", "into": [
        {**pieces[0], "tools": ["bash"]}, pieces[1]]}], mode=ToolStep())
    assert isinstance(out, Candidate), out
    nodes = out.state["graph"]["nodes"]
    assert nodes["g1"]["tools"] == ["bash"] and not nodes["g2"].get("tools")
    # A step with a tool list of its own: the piece that names tools has those.
    state = ToolStep().state_dict()
    state["graph"]["nodes"]["gather"]["tools"] = ["web_search"]
    nodes = nn_edits.apply({"op": "split", "step": "gather", "into": [
        {**pieces[0], "tools": ["bash"]}, pieces[1]]}, state)["graph"]["nodes"]
    assert (nodes["g1"]["tools"], nodes["g2"]["tools"]) == (["bash"], ["web_search"])


# ── what a proposer is shown ───────────────────────────────────────────────────

def test_the_operators_listed_are_the_ones_the_step_takes():
    assert refused_ops("addition") == {"remove", "remove_node", "bypass", "reorder",
                                       "serialize", "split", "merge", "rewire"}
    assert refused_ops("addition", True) == refused_ops("addition") - RESHAPE_OPS
    out = refused_ops("removal")
    assert "remove" not in out and RESHAPE_OPS <= out and {"insert", "loop", "route"} <= out
    assert refused_ops("removal", True) == out
    for phase in ("addition", "removal"):
        assert not refused_ops(phase) & {"add_edge", "remove_edge", "add_knob", "set_knob",
                                         "remove_knob"}


@pytest.mark.parametrize("name", sorted(V2))
def test_a_reshaped_candidate_is_written_back_to_code_that_builds_it(name):
    """Adopt writes the candidate into the mode's own code; the code builds the
    candidate's graph (`writeback.verify_round_trip`, inside `_code_mode`)."""
    out = _made(V2[name])
    built = _code_mode(out, _steps())
    assert set(built.state_dict()["graph"]["nodes"]) == set(out.state["graph"]["nodes"])


# ── a structure step with the option, on a small chain: prep → note → draft → solve ──

CHAIN_SPLIT = {"edit": {"op": "split", "step": "draft", "into": [
    {"kind": "agent", "id": "d1", "text": "First {{question}}"},
    {"kind": "agent", "id": "d2", "text": "Then."}]}, "rationale": "two halves"}
CHAIN_SPLIT_AGAIN = {"edit": {"op": "split", "step": "draft", "into": [
    {"kind": "agent", "id": "e1", "text": "One {{question}}"}]}, "rationale": "one step"}
CHAIN_MERGE = {"edit": {"op": "merge", "steps": ["note", "draft"], "id": "nd"},
               "rationale": "one step for both"}
CHAIN_REWIRE = {"edit": {"op": "rewire", "step": "solve", "sees": ["prep", "note", "draft"]},
                "rationale": "solve sees the note too"}
CHAIN = [[CHAIN_SPLIT], [CHAIN_MERGE], [CHAIN_REWIRE], [CHAIN_SPLIT_AGAIN]]


def _chain_loop(tmp_path: Path, model: StructureModel, *, variants: int = 4, removals: int = 0,
                resume: bool = False, **options: Any) -> Loop:
    from reshape_mode import Chain

    with _patch_mode(Chain):
        config = LoopConfig(epochs=1, batch_size=4, optimizer="autoresearch", seed=1,
                            runs_root=tmp_path / "run", holdout=0.0, max_evaluations=20,
                            strategy="structure_step", resume=resume)
        loop = strategies.create(
            "structure_step", "fake/chain", config, project=".", model=model,
            strategy_options={"variants": variants, "removals": removals, **options})
        loop.run()
    return loop


def _events(loop: Loop, event: str) -> list[dict[str, Any]]:
    lines = (loop.root / "journal.jsonl").read_text().splitlines()
    return [entry for entry in map(json.loads, lines) if entry.get("event") == event]


def _listed(request: str) -> set[str]:
    """The operators a request lists: its one-line forms and its table of edits."""
    return set(re.findall(r"^- `(\w+)` \(", request, re.M)) | {
        op for op in re.findall(r"^\| (\w+) \| \w+ \| (?:true|false) \|", request, re.M)}


@pytest.fixture
def reshaped(tmp_path):
    model = StructureModel(CHAIN)
    return _chain_loop(tmp_path / "reshaped", model, reshape=True), model


def test_a_split_a_merge_and_a_rewire_are_each_tried_audited_and_kept(reshaped):
    """One slot each: the candidate passes the checks and its trial, the audit judges
    the steps it made (a rewire's: the step it rewired), and it is kept with its
    operator and kind. A second split of the same step into the same kind is refused."""
    loop, _model = reshaped
    state = loop.strategy_state_dict()
    assert [(k["anchor"], k["kind"]) for k in state["kept"]] == [
        ("split", "agent"), ("merge", "agent"), ("rewire", "rewire")]
    assert (state["additions_wanted"], state["additions_kept"]) == (4, 3)
    split, merge, rewire = (k["candidate"] for k in state["kept"])
    assert not [k for k in state["kept"] if "unaudited" in k or "trial_reach" in k]
    nodes = {c.id: set(c.state["graph"]["nodes"]) for c in loop.population}
    seed = nodes[loop.population[0].id]
    assert nodes[split] == (seed - {"draft"}) | {"d1", "d2"}
    assert nodes[merge] == (seed - {"note", "draft"}) | {"nd"}
    assert nodes[rewire] == seed
    assert [(a["id"], a["steps"], a["verdict"]) for a in _events(loop, "trial_audit")] == [
        (split, ["d1", "d2"], "passed"), (merge, ["nd"], "passed"), (rewire, ["solve"], "passed")]
    assert [(s["id"], s["outcome"]) for s in _events(loop, "smoke")] == [
        (split, "passed"), (merge, "passed"), (rewire, "passed")]
    assert loop.rejections and all(
        r.edit["op"] == "split" and r.reasons[0].startswith(
            "E-structure-place: this round already keeps a change by `split` (in place of "
            f"`draft`, adding agent): candidate `{split}`.") for r in loop.rejections)


def test_the_request_states_the_rules_whole_and_the_kept_changes_on_their_own_line(reshaped):
    """The purpose is what the checks allow, with no operator named; the changes kept
    are a line of their own, so neither is cut; memory has one line per change with the
    steps it added and removed."""
    loop, model = reshaped
    split, merge, rewire = (k["candidate"] for k in loop.strategy_state_dict()["kept"])
    purpose = f"- purpose: {strategies.StructureStep._NEUTRAL_RESHAPE}"
    assert len(strategies.StructureStep._NEUTRAL_RESHAPE) < 600
    assert not re.search(r"`\w+`", strategies.StructureStep._NEUTRAL_RESHAPE)
    first, fourth = model.requests[0], model.requests[3]
    assert purpose in first.splitlines() and purpose in fourth.splitlines()
    assert "kept so far in this round" not in first
    assert (f"- kept so far in this round: `split` (in place of `draft`, adding agent), "
            f"candidate `{split}`; `merge` (in place of `draft` and `note`, adding agent), "
            f"candidate `{merge}`; `rewire` (of `solve`), candidate `{rewire}`. A change by the "
            "same operator at the same place that adds the same kind of step as one already "
            "kept is refused; `insert`, `insert_after` and `insert_before` count as one "
            "operator.") in fourth.splitlines()
    status = "Status: passed the trial on 1 item(s); kept by the structure step; not scored (trial run only)."
    for line in (
            f"- candidate `{split}`: split step `draft`. Steps added: `d1` (agent), `d2` (agent). "
            f"Steps removed: `draft` (agent). {status}",
            f"- candidate `{merge}`: merge `nd`. Steps added: `nd` (agent). Steps removed: "
            f"`draft` (agent), `note` (agent). {status}",
            f"- candidate `{rewire}`: rewire step `solve`. {status}"):
        assert line in fourth.splitlines(), line


def test_a_request_lists_only_the_operators_the_step_takes(reshaped, tmp_path):
    """With the option the three are listed; without, none of them; `serialize` and
    `remove` in neither. The removal phase lists `remove` and no adding operator. What
    a refused operator would answer is the check's own refusal."""
    _loop, model = reshaped
    always_out = {"serialize", "remove", "remove_node", "bypass", "reorder"}
    adding = {"insert", "insert_after", "insert_before", "add_node", "loop", "route", "branch",
              "map", "fallback", "parallelize", "parallel", "wrap", "duplicate"}
    for request in model.requests:
        assert RESHAPE_OPS <= _listed(request) and adding <= _listed(request)
        assert not _listed(request) & always_out
    plain = StructureModel([[CHAIN_SPLIT], []])
    off = _chain_loop(tmp_path, plain, variants=2, removals=1)
    addition, removal = plain.requests[0], plain.requests[-1]
    assert "Propose exactly one removal" in removal
    assert adding <= _listed(addition) and not _listed(addition) & (always_out | RESHAPE_OPS)
    assert "remove" in _listed(removal)
    assert not _listed(removal) & (adding | RESHAPE_OPS | (always_out - {"remove"}))
    for request in plain.requests:
        assert {"add_edge", "remove_edge", "add_knob", "set_knob", "remove_knob"} <= _listed(request)
    assert off.rejections[0].reasons == [
        "E-structure: an addition must not remove any of the parent's steps, but removed: draft"]
    assert off.strategy_state_dict()["kept"] == []


def test_without_the_option_the_request_is_the_one_before_but_for_the_operators_listed(
        tmp_path, monkeypatch):
    """Off, the only difference from listing every operator is the lines of the
    operators the step refuses, and the examples that used one: the purpose and every
    other line are the same bytes."""
    from refactory_dsh.optim import structure_check

    asked = StructureModel([[]])
    _chain_loop(tmp_path / "now", asked, variants=1)
    monkeypatch.setattr(structure_check, "refused_ops", lambda phase, reshape=False: frozenset())
    before = StructureModel([[]])
    _chain_loop(tmp_path / "before", before, variants=1)
    now, was = asked.requests[0].splitlines(), before.requests[0].splitlines()
    assert f"- purpose: {strategies.StructureStep._NEUTRAL_ADDITION}" in now
    out = r"\b(split|merge|rewire|serialize|remove|remove_node|bypass|reorder)\b"
    gone = [line for line in was if line not in now]
    new = [line for line in now if line not in was]
    assert len(gone) > len(new) and all(re.search(out + "|removing", line) for line in gone)

    def without(line: str) -> str:
        return line.replace("`split`, `merge`, ", "").replace(
            ", removing, rewiring or merging steps", "")

    # A line that names operators in passing is the same line without the refused ones;
    # a worked example that was written with a refused operator is written without it.
    passing = [without(old) for old in gone]
    examples = [line for line in new if line not in passing]
    assert new != examples and all(
        re.match("- an? ", line) and '{"op": "insert"' in line and not re.search(out, line)
        for line in examples), examples
    assert [line for line in now if line in was] == [line for line in was if line in now]


def test_the_option_is_a_switch_that_needs_the_neutral_rules(tmp_path):
    with pytest.raises(ValueError, match="reshape must be true or false"):
        _chain_loop(tmp_path / "a", StructureModel([]), reshape="yes")
    with pytest.raises(ValueError, match="reshape needs the neutral rules"):
        _chain_loop(tmp_path / "b", StructureModel([]), reshape=True, neutral_rules=False)
    assert strategies.StructureStep.reshape is False


def test_a_resumed_run_keeps_what_it_kept_and_goes_on(tmp_path, monkeypatch):
    """Killed as the second slot's trial was about to run. The resumed run asks its
    slots again, as it does for additions: it keeps a split, the merge and the rewire,
    each audited, and the split kept before the kill stays in the run, tried once."""
    check = Loop._smoke_check
    calls: list[str] = []

    def killed(self, parent, candidate, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(candidate.id)
        if len(calls) == 2:
            raise KeyboardInterrupt("killed")
        return check(self, parent, candidate, **kwargs)

    monkeypatch.setattr(Loop, "_smoke_check", killed)
    with pytest.raises(KeyboardInterrupt):
        _chain_loop(tmp_path, StructureModel(CHAIN), reshape=True)
    monkeypatch.setattr(Loop, "_smoke_check", check)
    model = StructureModel([[CHAIN_SPLIT_AGAIN], [CHAIN_MERGE], [CHAIN_REWIRE]])
    loop = _chain_loop(tmp_path, model, resume=True, reshape=True)
    state = loop.strategy_state_dict()
    assert [(k["anchor"], k["kind"]) for k in state["kept"]] == [
        ("split", "agent"), ("merge", "agent"), ("rewire", "rewire")]
    kept = [k["candidate"] for k in state["kept"]]
    audits = {a["id"]: (a["steps"], a["verdict"]) for a in _events(loop, "trial_audit")}
    assert [audits[cid] for cid in kept] == [
        (["e1"], "passed"), (["nd"], "passed"), (["solve"], "passed")]
    # The split kept before the kill is still a candidate of the run: nothing is lost.
    first = calls[0]
    assert first in [c.id for c in loop.population] and audits[first] == (["d1", "d2"], "passed")
    assert len([s for s in _events(loop, "smoke") if s["id"] == first]) == 1, "not tried again"


# ── an agentic session: its reference, its tries, its step runs ──────────────────

SESSION_SPLIT = {"step": "solve", "into": [
    {"kind": "agent", "id": "s1", "text": "First {{question}}"},
    {"kind": "agent", "id": "s2", "text": "Item {{question}}"}]}


def _session(seen: dict[str, Any]):
    from refactory_dsh.optim.agentic_workspace import GRAPH_OP, OK, REFERENCE, TRY
    from test_agentic_proposer import MODE

    def run(shell: Any) -> str:
        seen["reference"] = (shell.cwd / REFERENCE).read_text()
        seen["readme"] = (shell.cwd / "README.md").read_text()
        seen["applied"] = shell.run(GRAPH_OP, MODE, "split", "--args", json.dumps(SESSION_SPLIT))
        if seen["applied"].returncode != OK:
            return "refused"
        assert shell.run(TRY, "t4").returncode == OK
        shell.submit(addresses="scripted", flow_change="solve in two steps",
                     prediction="no item breaks")
        return ""
    return run


@pytest.mark.parametrize("reshape", [True, False])
def test_a_session_s_reference_lists_what_is_taken_and_its_split_is_kept_or_refused(
        tmp_path, reshape):
    """The session's reference and README list the three only with the option. With it,
    the split the session tried is kept, and the trial adds the item its try ran the
    two new steps on. Without, the session's own command refuses the split with the
    check's reason, and nothing is changed."""
    from test_agentic_proposer import _journal, _loop, _session_ok

    seen: dict[str, Any] = {}
    loop, model = _loop(tmp_path, _session(seen), strategy="structure_step", batch_size=4,
                        strategy_options={"variants": 1, "removals": 0, "reshape": reshape})
    _session_ok(model)
    for text in (seen["reference"], seen["readme"]):
        assert (RESHAPE_OPS <= _listed(text)) is reshape
        assert bool(RESHAPE_OPS & _listed(text)) is reshape
        assert "insert" in _listed(text) and not {"serialize", "remove"} & _listed(text)
    kept = loop.strategy_state_dict()["kept"]
    if not reshape:
        assert kept == [] and len(loop.population) == 1
        assert seen["applied"].stderr.splitlines()[:2] == [
            "refactory-graph-op: split on fake/combo was refused; nothing was changed:",
            "- E-structure: an addition must not remove any of the parent's steps, but "
            "removed: solve"]
        return
    assert seen["applied"].returncode == 0, seen["applied"].stderr
    assert [(k["anchor"], k["kind"]) for k in kept] == [("split", "agent")] and (
        "trial_reach" not in kept[0])
    (smoke,) = _journal(loop, "smoke")
    assert smoke["outcome"] == "passed" and smoke["items"][-1] == "t4"
    assert smoke["reach"] == {"item": "t4", "steps": 2, "of": 2}
    (audit,) = _journal(loop, "trial_audit")
    assert (audit["steps"], audit["verdict"]) == (["s1", "s2"], "passed")


def test_a_step_run_of_a_split_s_halves_says_what_the_parents_run_knows(tmp_path):
    """The first half runs on what reached the replaced step's place in the parent's
    run. The second reads what the first makes, of which the parent's run has no
    record: unknown, with the reason, and nothing runs."""
    from refactory_dsh.optim.agentic_workspace import GRAPH_OP, OK, RESET, RUN_STEP
    from test_agentic_proposer import _session_ok
    from test_proposer_step_run import MODE, _loop

    first = "def main(inp):\n    return {'facts': {'c1': 'seen ' + inp['facts']['question']}}\n"
    second = "def main(inp):\n    return {'files': {'answer.txt': inp['facts']['c1']}}\n"
    split = {"step": "solve", "into": [
        {"kind": "code", "id": "c1", "text": first, "sees": ["question"]},
        {"kind": "code", "id": "c2", "text": second}]}
    seen: dict[str, Any] = {}

    def runs(shell: Any) -> str:
        assert shell.run(GRAPH_OP, MODE, "split", "--args", json.dumps(split)).returncode == OK
        for number, step in enumerate(("c1", "c2"), 1):
            assert shell.run(RUN_STEP, step, "t1").returncode == OK
            seen[step] = shell.json(f"step_runs/{number}/t1.json")
        seen["kept"] = shell.run(RUN_STEP, "polish", "t1")
        assert shell.run(RESET).returncode == OK
        return "looked"

    _loop_, model = _loop(tmp_path, runs)
    _session_ok(model)
    assert seen["c1"] == {
        "item": "t1", "inputs": {"files": {}, "facts": {"question": "t1"}},
        "sources": {"question": "as 'prep' left it"}, "absent": [],
        "returned": {"facts": {"c1": "seen t1"}, "files": {}}}
    assert seen["c2"] == {"item": "t1", "unknown": [
        "the fact 'c1' is made by 'c1', a step this session added, and the parent's run has "
        "no such step"]}
    assert seen["kept"].returncode != OK and "they added: c1, c2" in seen["kept"].stderr


# ── the merged step is held to the first step's files, as any step to its writes ──

#: A stand-in DSH CLI: writes the named files through the seal's runner, then replies.
_CLI = """\
import json, pathlib, subprocess, sys
cwd = pathlib.Path.cwd()
last = max(i for i, arg in enumerate(sys.argv) if arg == '--patch')
patch = json.loads(pathlib.Path(sys.argv[last + 1]).read_text())
runner = next(row['config']['runnerCommand'] for row in patch if row.get('id') == 'sandbox')
for name in FILES:
    subprocess.run([*runner, '--ro-bind', '/', '/', '--', 'bash', '-c', 'echo made > ' + name],
                   cwd=cwd, capture_output=True, text=True, timeout=60)
print('the reply')
"""


def _merged_run(tmp_path: Path, runtime: str, files: list[str]) -> tuple[Path, str | None]:
    """Two sealed steps ``a → b`` merged, where a later step reads ``a.txt``: the merged
    step run on ``runtime`` by a scripted agent that leaves ``files`` beside its reply.
    The run's folder and the error the step failed with, if it failed."""
    import shlex
    import sys

    from refactory_dsh import lowering, workers
    from refactory_dsh.model import DshModelClient
    from refactory_dsh.nn import Graph, Node
    from refactory_dsh.nn.executor import Executor, RunContext
    from test_sealed_tools import _sealable

    _sealable()
    run = tmp_path / "run"
    run.mkdir(parents=True)
    (run / "input.txt").write_text("THE-INPUT")
    script = tmp_path / "agent-cli"
    script.write_text(f"#!{sys.executable}\n" + _CLI.replace("FILES", repr(files)))
    script.chmod(0o755)
    client = DshModelClient(worker_backend="dsh", dsh_cli=str(script), attempts=1)
    graph = Graph()
    for name, reads in (("a", ("input.txt",)), ("b", ("a.txt",))):
        graph.add(Node(name, "agent", prompt_template=f"Do {name}.", reads=reads,
                       writes=(f"{name}.txt",), tools=("bash",), workspace="scratch"))
    graph.add(Node("c", "op", call="combo_ops:finish", reads=("a.txt", "b.txt"),
                   produces=("done",)))
    graph.connect("a", "b")
    graph.connect("b", "c")
    state = nn_edits.apply({"op": "merge", "steps": ["a", "b"], "id": "ab", "text": "Do both."},
                           {"graph": graph.to_state(), "knobs": {}})
    merged = state["graph"]["nodes"]["ab"]
    assert (merged["writes"], merged["tools"]) == (["b.txt", "a.txt"], ["bash"])
    if runtime == "walker":
        ctx = RunContext(run, facts={}, task={},
                         knobs={name: knob["value"] for name, knob in state["knobs"].items()})
        ctx.model = client
        return run, Executor(nn_edits._graph(state), ctx).run().error
    from refactory_dsh import worker_node

    lowered = workers.lower_workflow(lowering.to_workflow(state), run, client.context(),
                                     lowering.node_declarations(state))
    spec = json.loads(Path(shlex.split(lowered.nodes["ab"].dispatch_command)[-1]).read_text())
    assert spec["writes"] == ["b.txt", "a.txt"]
    try:
        worker_node.execute(spec, run)
    except ValueError as error:
        return run, str(error)
    return run, None


@pytest.mark.parametrize("runtime", ["walker", "spine"])
def test_a_merged_step_that_leaves_out_a_file_a_later_step_reads_fails_naming_it(
        tmp_path, runtime):
    """The first step's file is a declared write of the merged step, so the delivery
    check every step's writes go through holds it to it on both runtimes: left out, the
    step fails and the error names the file; written, the step delivers both."""
    run, error = _merged_run(tmp_path / "out", runtime, [])
    assert error is not None and (
        "agent 'ab' did not deliver required outputs: a.txt (missing or unchanged from "
        "before dispatch)") in error, error
    assert not (run / "a.txt").exists()
    run, error = _merged_run(tmp_path / "in", runtime, ["a.txt"])
    assert error is None
    assert ((run / "a.txt").read_text(), (run / "b.txt").read_text().strip()) == (
        "made\n", "the reply")


def test_a_sealed_claude_code_step_s_files_stay_optional_merged_or_not():
    """SpreadsheetBench V2's steps are sealed Claude Code sessions, whose files after the
    reply the platform lets a session leave out (`workspace.optional_writes`), and whose
    readers run without them. The merged step is such a step: its files, the first
    step's among them, are declared and collected, and optional as the originals' are."""
    from refactory_dsh.workspace import is_sealed, optional_reads, sealed_backend

    seed = nn_edits._graph(_steps().state_dict())
    merged = nn_edits._graph(_made(MERGE).state)
    for graph, step in ((seed, "inspect"), (seed, "plan"), (merged, "inspect_plan")):
        assert is_sealed(graph.nodes[step]) and sealed_backend(graph.nodes[step].tools) == "claude_code"
    for graph in (seed, merged):
        assert "inspect_notes.md" in optional_reads(graph, "implement")
        assert "plan.md" in optional_reads(graph, "implement")


# ── a session log is never handed to another step ─────────────────────────────

@pytest.mark.parametrize("edit", [
    {"op": "rewire", "step": "verify", "sees": ["implement"], "text": "Check it."},
    {"op": "rewire", "step": "verify", "sees": ["task", "prepare", "implement"]},
    {"op": "loop", "step": "verify", "judge": "agent", "tools": ["Bash"], "text": "Is it right?",
     "sees": ["implement", "verify"]},
], ids=["rewire-text", "rewire", "loop"])
def test_sees_naming_a_step_never_hands_over_its_session_log(edit):
    """`sees` with a step's name gives the step's outputs, never the platform's record
    of its session; the rewired step keeps writing its own."""
    from refactory_dsh.workspace import is_session_log

    seed = _steps().state_dict()["graph"]["nodes"]
    nodes = _made(edit).state["graph"]["nodes"]
    changed = {key: node for key, node in nodes.items() if node != seed.get(key)}
    assert changed
    reads = [name for node in changed.values() for name in (node.get("reads") or ())]
    assert "output.xlsx" in reads and "implement_reply.txt" in reads, reads
    assert not [name for name in reads if is_session_log(name)], reads
    assert [w for w in nodes["verify"]["writes"] if is_session_log(w)] == [
        "verify/.refactory-session.json"]


def test_sees_naming_a_session_log_is_refused():
    out = _attempt([{"op": "rewire", "step": "verify", "text": "Check it.",
                     "sees": ["implement/.refactory-session.json", "implement"]}], mode=_steps())
    assert out == ["E-precondition: 'sees' names 'implement/.refactory-session.json', the "
                   "platform's record of one step's own session, which is handed to no other "
                   "step; name the step, or a file or fact it makes"]


# ── what a reshape must be ────────────────────────────────────────────────

def test_a_rewire_that_changes_no_input_is_knob_tuning_not_a_structural_change():
    """New text alone, or `sees` naming what the step already has, changes nothing a
    knob could not: refused. One input more or fewer is a change."""
    for edit in ({"op": "rewire", "step": "plan", "text": "Plan the change."},
                 {"op": "rewire", "step": "plan", "text": "Plan the change.",
                  "sees": ["instruction", "output_path", "skill_section", "spreadsheet_path",
                           "SKILL.md", "input.xlsx", "inspect_notes.md"]}):
        (reason,) = _check(edit, reshape=True)
        assert reason == (
            "E-structure: this rewire gives plan the inputs it already has, so it changes "
            "only its text: that is a knob's tuning, not a structural change (anchor: rewire)")
    assert _check(REWIRE, reshape=True) == []
    assert _check({"op": "rewire", "step": "verify", "sees": ["task", "prepare", "implement"]},
                  reshape=True) == []


def test_a_rewire_makes_no_step_and_a_split_replaces_and_makes_one():
    """The graph the change made is what is judged, whatever its operator is called."""
    seed = _steps().state_dict()
    extra = {"id": "extra", "kind": "agent", "prompt_template": "More.", "tool_policy": "none",
             "writes": ["extra.txt"]}
    rewired = nn_edits.apply({"op": "add_node", "node": extra, "position": {"after": "verify"}},
                             _made(REWIRE).state)
    (reason,) = check_structure([REWIRE], seed, rewired, reshape=True)
    assert reason == ("E-structure: a rewire makes and replaces no step, but this one made "
                      "extra and replaced none")
    added = nn_edits.apply({"op": "add_node", "node": extra, "position": {"after": "verify"}},
                           seed)
    (reason,) = check_structure([SPLIT_CODE], seed, added, reshape=True)
    assert reason == ("E-structure: a split replaces steps of the parent with steps it makes, "
                      "but this one made extra and replaced none")
    # A step taken out with nothing in its place, and no reader left of what it made.
    gone = copy.deepcopy(seed)
    graph = gone["graph"]
    del graph["nodes"]["plan"]
    graph["edges"] = [e for e in graph["edges"] if "plan" not in (e["source"], e["target"])]
    graph["edges"].append({"source": "inspect", "target": "implement", "condition": None})
    for node in graph["nodes"].values():
        node["reads"] = [name for name in node.get("reads") or ()
                         if name not in ("plan.md", "plan_reply.txt")]
    (reason,) = check_structure([SPLIT_CODE], seed, gone, reshape=True)
    assert reason == ("E-structure: a split replaces steps of the parent with steps it makes, "
                      "but this one made none and replaced plan")


def test_the_trial_item_is_one_a_try_ran_the_rewired_step_on(tmp_path):
    """A rewire adds no step: the item the trial adds is one on which a try of the
    session ran the step it rewired, not "added steps not reached"."""
    from types import SimpleNamespace

    from refactory_dsh.items import PASS_MARKER, STEP_SNAPSHOTS

    seed = _steps().state_dict()
    out = _made(REWIRE)
    parent = SimpleNamespace(id="p", state=seed)
    folder = tmp_path / "runs" / out.id / "occasions" / "try_1" / "passes" / "data" / "0"
    (folder / STEP_SNAPSHOTS / "plan").mkdir(parents=True)
    (folder / PASS_MARKER).parent.mkdir(parents=True, exist_ok=True)
    (folder / PASS_MARKER).write_text(json.dumps({"item": "t7"}))
    loop = SimpleNamespace(structure_step="addition", neutral_rules=True, root=tmp_path,
                           optimizer=SimpleNamespace(uses_tools=True),
                           _train_item_records={}, NOT_REACHED=Loop.NOT_REACHED)
    assert Loop._reach_item(loop, parent, out) == {"item": "t7", "steps": 1, "of": 1}


# ── every edit a request writes out is one the step takes ────────────────────────

class _Answering(StructureModel):
    """Answers each request of the phase ``when`` names with ``proposals``, any other
    with none."""

    def __init__(self, when: str = "", proposals: list[dict[str, Any]] | None = None) -> None:
        super().__init__()
        self.when, self.proposals = when, proposals or []

    def for_node(self, node_id, role=None):
        view = super().for_node(node_id, role)
        view.__class__ = _Answering
        return view

    def complete(self, prompt, *, system="", **rest):
        root = getattr(self, "_root", self)
        if prompt.startswith("# Update request"):
            root.requests.append(prompt)
            answer = root.proposals if root.when and root.when in prompt else []
            return json.dumps({"diagnosis": "scripted", "proposals": answer})
        return super().complete(prompt, system=system, **rest)


ADDS, REMOVES = "- purpose: Propose exactly one structural change", "- purpose: Propose exactly one removal"


def _shown(request: str, steps: set[str]) -> list[list[dict[str, Any]]]:
    """Every edit ``request`` writes out whole on this graph: each JSON object in it
    with an ``op`` or ``edits``, whose every step named is one of ``steps`` (a form with
    a ``<step>`` to fill in is no edit yet)."""
    found, decoder, at = [], json.JSONDecoder(), 0
    while (at := request.find('{"', at)) >= 0:
        try:
            value, end = decoder.raw_decode(request, at)
        except ValueError:
            at += 1
            continue
        at = end
        edits = value.get("edits") if isinstance(value.get("edits"), list) else (
            [value] if "op" in value else [])
        named = [name for edit in edits for key in ("step", "after", "before", "fork")
                 if isinstance(name := edit.get(key), str)]
        named += [name for edit in edits for name in edit.get("steps") or ()]
        if edits and named and set(named) <= steps | {e.get("id") for e in edits}:
            found.append(edits)
    return found


@pytest.mark.parametrize("reshape", [True, False])
def test_every_edit_a_request_writes_out_is_taken_by_the_step(tmp_path, reshape):
    """Each worked example and each edit a refusal names, in the request of an addition
    and of a removal, submitted as it stands: none is refused, with the option or
    without."""
    from reshape_mode import Chain

    options = {"reshape": True} if reshape else {}
    seen = _Answering()
    _chain_loop(tmp_path / "seen", seen, variants=2, removals=1, **options)
    steps = set(Chain().state_dict()["graph"]["nodes"])
    by_phase = {phase: [r for r in seen.requests if phase in r][0] for phase in (ADDS, REMOVES)}
    shown = {phase: _shown(request, steps) for phase, request in by_phase.items()}
    # The worked examples: an agent step, a fork, a loop, a route, a code op, a tool step.
    assert len(shown[ADDS]) >= 5
    # None is written with an operator the step's list leaves out: the example that
    # rewires the next step is shown only where rewire is offered.
    for phase, name in ((ADDS, "addition"), (REMOVES, "removal")):
        used = {e["op"] for edits in shown[phase] for e in edits}
        assert not used & refused_ops(name, reshape), (phase, used)
    assert ("rewire" in {e["op"] for edits in shown[ADDS] for e in edits}) == reshape
    for phase, examples in shown.items():
        for index, edits in enumerate(examples):
            model = _Answering(phase, [{"edits": edits, "rationale": "as the request shows"}])
            loop = _chain_loop(tmp_path / f"{'ar'[phase == REMOVES]}{index}", model,
                               variants=2, removals=1, **options)
            # Taken: it went on to its trial run. Whether a scripted model's answers pass
            # that run (a judge's verdict) is not the step's check of the edit.
            refused = [(r.edit, r.reasons) for r in loop.rejections
                       if not all(reason.startswith("E-smoke") for reason in r.reasons)]
            assert not refused, (phase, edits, refused)
            assert _events(loop, "smoke"), (phase, edits)


@pytest.mark.parametrize("reshape", [True, False])
def test_a_rewire_that_only_hands_on_what_the_addition_makes_is_part_of_it(reshape):
    """With the option, an insert and the rewire giving the step after it the new step's
    output are one change, as a request's example writes it; a rewire that also takes an
    input away, or adds one the proposal did not make, is a change of its own. Without
    it a rewire is a second change, as before the option."""
    from reshape_mode import Chain

    seed = Chain().state_dict()
    insert = {"op": "insert", "before": "draft", "kind": "agent", "text": "Look first.",
              "id": "look"}

    def reasons(rewire: dict[str, Any]) -> list[str]:
        out = _attempt([insert, rewire], mode=Chain())
        assert isinstance(out, Candidate), out
        return check_structure(out.own_edits(), seed, out.state, reshape=reshape)

    two = ["E-structure: a structure step allows exactly one logical change, got 2"]
    one = [] if reshape else two
    assert reasons({"op": "rewire", "step": "draft", "sees": ["note", "question", "look"]}) == one
    assert reasons({"op": "rewire", "step": "draft", "sees": ["question", "look"],
                    "text": "Draft from {{question}} and {{look}}."}) == two
    # On the steps pipeline, where a step reads files a rewire can take away.
    look = {"op": "insert", "after": "inspect", "kind": "agent", "text": "Look.", "id": "look"}
    facts = ["instruction", "output_path", "skill_section", "spreadsheet_path"]
    for sees, expected in ((["SKILL.md", "input.xlsx", "inspect_notes.md", "look"], one),
                           (["inspect_notes.md", "look"], two)):
        out = _made_all([look, {"op": "rewire", "step": "plan", "sees": [*facts, *sees]}])
        assert check_structure(out.own_edits(), _steps().state_dict(), out.state,
                               protected=_steps().edit_protected(), reshape=reshape) == expected
    assert reasons({"op": "rewire", "step": "solve",
                    "sees": ["prep", "note", "draft", "look"]}) == two


def test_each_piece_of_a_split_reads_the_knobs_its_prompt_names():
    """A split without 'into' copies the step: the copy's prompt names the step's knob,
    so the copy reads it (it is the first piece, not the last)."""
    from structure_fuzz_graphs import ForkJoin

    out = _attempt([{"op": "split", "step": "decide"}], mode=ForkJoin())
    assert isinstance(out, Candidate), out
    nodes = out.state["graph"]["nodes"]
    assert "{{style}}" in out.state["knobs"]["decide_a__task"]["value"]
    assert "style" in nodes["decide_a"]["knobs"] and "style" not in nodes["decide_b"]["knobs"]
    # Frozen, the knob is carried by the piece that names it, whichever piece that is.
    state = ForkJoin().state_dict()
    state["knobs"]["style"]["spec"]["frozen"] = True
    kept = nn_edits.apply({"op": "split", "step": "decide"}, state)
    assert "style" in kept["knobs"] and "style" in kept["graph"]["nodes"]["decide_a"]["knobs"]
