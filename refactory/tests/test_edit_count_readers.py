"""The per-proposal cap counts changes (`optim.edit_count`): a structural change and
the set_knob edits that make the steps reading its output use it count as one, decided
from the graph after the proposal is applied; unrelated text tunes count one each; and
a raw-edit ceiling (`MAX_RAW_EDITS_PER_PROPOSAL`) guards against runaway bundles."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import structure_fuzz as sf
from refactory_dsh.code_edits import Refusal, apply_code_op
from refactory_dsh.optim.base import (MAX_EDITS_PER_PROPOSAL, MAX_RAW_EDITS_PER_PROPOSAL,
                                      Proposal, proposal_refusal)
from refactory_dsh.optim.edit_count import count, owners, readers

BRANCH = {"op": "branch", "fork": "step_fork", "kind": "agent",
          "text": "Check the units of each choice."}
INSERT = {"op": "insert", "after": "hypotheses", "kind": "agent",
          "text": "List the hypotheses each option needs."}


def _seed(name: str) -> Any:
    """A fuzz seed as a candidate: its mode's code and what that code builds."""
    return sf.Applier(sf.seeds()[name]).seed_candidate()


def _s4() -> Any:
    return _seed("livemath_skill_graph")


def _applied(edit: dict[str, Any], parent: Any) -> Any:
    """``edit`` made as a patch of ``parent``'s code: the code and what it builds."""
    out = apply_code_op(parent.source, parent.class_name, edit, package=parent.package)
    assert not isinstance(out, Refusal), out
    return SimpleNamespace(state=out.state, source=out.source,
                           class_name=parent.class_name, package=parent.package)


def _count(edits: list[dict[str, Any]], parent: Any) -> dict[str, Any]:
    return count(edits, parent.state, source=parent.source, class_name=parent.class_name,
                 package=parent.package)


def _refusal(edits: list[dict[str, Any]], parent: Any) -> list[str]:
    return proposal_refusal(Proposal(edit={"edits": edits}), max_edits=MAX_EDITS_PER_PROPOSAL,
                            parent_state=parent.state, parent_source=parent.source,
                            parent_class_name=parent.class_name,
                            parent_package=parent.package)


def _tune(parent: Any, edit: dict[str, Any], line: str) -> dict[str, Any]:
    """A set_knob of the knob of the step that reads ``edit``'s new step, found from the
    graph its code builds after it is applied, adding ``line`` (which names no new step or
    output)."""
    state = parent.state
    out = _applied(edit, parent).state
    new = set(out["graph"]["nodes"]) - set(state["graph"]["nodes"])
    reader = sorted(readers(out, new))[0]
    knob = next(name for name in out["knobs"] if reader in owners(out, name)
                and isinstance(out["knobs"][name].get("value"), str))
    return {"op": "set_knob", "name": knob, "value": out["knobs"][knob]["value"] + "\n" + line}


def _unrelated(name: str, parent: Any) -> dict[str, Any]:
    return {"op": "set_knob", "name": name,
            "value": str(parent.state["knobs"][name]["value"]) + "\nBe precise."}


def test_a_branch_and_the_tuning_of_its_reader_are_one_change():
    """S4: a new branch, `decide_task` tuned to use it (its op reads the branch's fact),
    and one unrelated prompt tune: 2 changes."""
    parent = _s4()
    tune = _tune(parent, BRANCH, "Give the units check the most weight.")
    assert tune["name"] == "decide_task"
    tally = _count([BRANCH, tune, _unrelated("compare_task", parent)], parent)
    assert tally["logical"] == 2 and tally["groups"] == [[0, 1], [2]]


def test_two_structural_changes_with_their_readers_and_two_tunes_fit_the_cap():
    parent = _s4()
    after_branch = _applied(BRANCH, parent)
    edits = [BRANCH, _tune(parent, BRANCH, "Weigh the units check."),
             INSERT, _tune(after_branch, INSERT, "Use the hypotheses list."),
             _unrelated("compare__system_prompt", parent),
             _unrelated("precision__system_prompt", parent)]
    assert _count(edits, parent)["logical"] == 4 == MAX_EDITS_PER_PROPOSAL
    assert _refusal(edits, parent) == []


def test_five_unrelated_text_tunes_are_still_refused():
    parent = _s4()
    names = ["compare_task", "compare__system_prompt", "precision__system_prompt",
             "hypotheses__system_prompt", "decide__system_prompt"]
    edits = [_unrelated(name, parent) for name in names]
    tally = _count(edits, parent)
    assert tally["logical"] == 5 and tally["chars"] > 0, "each tune applied to the code"
    (refusal,) = _refusal(edits, parent)
    assert refusal.startswith("E-too-many-edits: the proposal makes 5 changes")
    assert "The limit counts changes, not edits" in refusal


def test_no_proposal_carries_more_than_the_raw_ceiling():
    parent = _s4()
    tune = _tune(parent, BRANCH, "Weigh the units check.")
    edits = [BRANCH, *[{**tune, "value": tune["value"] + f"\n{n}"}
                       for n in range(MAX_RAW_EDITS_PER_PROPOSAL)]]
    assert _count(edits, parent)["logical"] == 1, "every tune folds into the branch"
    (refusal,) = _refusal(edits, parent)
    assert f"no proposal may carry more than {MAX_RAW_EDITS_PER_PROPOSAL}" in refusal


def test_an_edit_that_adds_no_step_folds_no_downstream_tune():
    """fuzz_fork_join: a reorder (`right_b` and the join; no step added) plus "Be
    precise." on `style` and `decide__system_prompt` -- knobs of `decide`, which reads
    right_b's output -- is three changes, not one: only a new step's readers fold."""
    parent = _seed("fuzz_fork_join")
    reorder = {"op": "reorder", "first": "right_b", "second": "merge"}
    out = _applied(reorder, parent).state
    assert set(out["graph"]["nodes"]) == set(parent.state["graph"]["nodes"])
    assert readers(out, {"right_b"}) == {"decide"}
    edits = [reorder, _unrelated("style", parent), _unrelated("decide__system_prompt", parent)]
    tally = _count(edits, parent)
    assert tally["logical"] == 3 and tally["chars"] > 0, "every edit applied to the code"


def test_a_knob_a_non_reader_binds_too_counts_on_its_own():
    """S4 with `decide_task` also bound by `compare` (to its notes, so it reads nothing
    through it): `compare` does not read a new branch, so tuning `decide_task` beside the
    branch is its own change; on the real S4, where only the branch's reader
    `decide_prompt` has it, the same tune folds."""
    import copy

    from conftest import candidate_with_source

    state = copy.deepcopy(_s4().state)
    compare = state["graph"]["nodes"]["compare"]
    compare["knobs"] = [*compare.get("knobs", []), "decide_task"]
    compare["field_bindings"] = [*compare.get("field_bindings", []), ["notes", "decide_task"]]
    shared = candidate_with_source(state)  # the test's graph, adopted as code once
    assert owners(shared.state, "decide_task") == {"compare", "decide_prompt"}
    tune = _tune(_s4(), BRANCH, "Give the units check the most weight.")
    assert _count([BRANCH, tune], _s4())["logical"] == 1
    out = _applied(BRANCH, shared).state
    new = set(out["graph"]["nodes"]) - set(shared.state["graph"]["nodes"])
    assert readers(out, new) == {"decide_prompt"}
    assert _count([BRANCH, tune], shared)["logical"] == 2
