"""A tuning proposal cannot lose what the platform wired into a step's text.

An operator writes placeholders into the texts of the steps it touches: the reply of an
added step in the step that receives it (``{{plan_review}}``), the quote of what a
neighbour was asked to do (``{{plan__task | filled}}``), the sentence naming the files a
step must write (``{% writes %}``). A ``set_knob`` that leaves one out would unwire a
sound change, and the change would then be judged on a pipeline it is not. Such a
proposal is refused, for a step an edit added and a step of the original alike; the
operators' own rewrites of a text are no proposals and go on as before.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

import test_hand_on as hand_on
import test_spreadsheetbench_v2_steps as steps
from conftest import seed_candidate
from refactory_dsh.nn import edits as nn_edits
from refactory_dsh.optim import Candidate, Optimizer, Proposal
from refactory_packages.spreadsheetbench_v2 import steps_mode
from test_hand_on import run, sdk  # noqa: F401 - fixtures
from test_spreadsheetbench import sb_python  # noqa: F401 - fixture
from test_spreadsheetbench_v2 import fake_lo, sb2_data, sb2_env  # noqa: F401 - fixtures
from test_spreadsheetbench_v2_swe import office  # noqa: F401 - fixture

SUBMITTED = json.loads((Path(__file__).parent / "fixtures" / "clean_run_submitted.json").read_text())
REVIEWER, CHECKER = SUBMITTED["a36611812feb"], SUBMITTED["d3c8fdcf9c4e"]
NOTES = [{"op": "insert", "after": "plan", "kind": "agent", "id": "notes", "tools": ["bash"],
          "text": "Write notes on the plan.", "writes": ["notes.md"]}]
QUOTE = re.compile(r"\n*## What `\w+` was asked to do.*?----------\n.*?----------\n*", re.S)


def _attempt(candidate: Candidate, *edits: dict[str, Any]) -> Candidate | list[str]:
    mode = steps_mode.Steps()
    optimizer = Optimizer()
    optimizer.sealed_tools = (True, "")
    return optimizer.attempt(Proposal(edits=list(edits)), candidate, mode.invariants(), True,
                             (), protected=mode.edit_protected(), record=False)


def _changed(edits: list[dict[str, Any]]) -> Candidate:
    candidate = seed_candidate(steps_mode.Steps())
    for edit in edits:
        candidate = _attempt(candidate, edit)
        assert isinstance(candidate, Candidate), candidate
    return candidate


def _text(candidate: Candidate, knob: str) -> str:
    return str(candidate.state["knobs"][knob]["value"])


#: (the change, the knob a tuning proposal sets, what its new text leaves out, the tags lost)
LOSSES = [
    (REVIEWER, "plan_review__task", lambda text: QUOTE.sub("\n", text),
     ["{{plan__system_prompt | filled}}", "{{plan__task | filled}}"]),
    (REVIEWER, "plan_review__task", lambda text: "Review the plan.",
     ["{{plan__system_prompt | filled}}", "{{plan__task | filled}}"]),
    (REVIEWER, "implement__task", lambda text: text.replace("{{plan_review}}", "the review"),
     ["{{plan_review}}"]),
    (CHECKER, "implement_check_judge__task", lambda text: QUOTE.sub("\n", text),
     ["{{implement__system_prompt | filled}}", "{{implement__task | filled}}"]),
    (NOTES, "notes__task", lambda text: text.replace("{% writes %}", "Write notes.md."),
     ["{% writes %}"]),
]


@pytest.mark.parametrize("case", range(len(LOSSES)))
@pytest.mark.parametrize("form", ["value", "patch"])
def test_a_tuning_proposal_that_loses_a_placeholder_is_refused(case, form):
    change, knob, lose, lost = LOSSES[case]
    candidate = _changed(change)
    old = _text(candidate, knob)
    assert all(tag in old for tag in lost)
    new = lose(old)
    edit = ({"op": "set_knob", "name": knob, "value": new} if form == "value" else
            {"op": "set_knob", "name": knob,
             "patch": [{"kind": "delete", "target": tag} for tag in lost]})
    refused = _attempt(candidate, edit)
    assert refused == [
        f"E-knob: knob {knob!r}: the new text leaves out {', '.join(lost)}, which the text "
        "holds; a new text keeps each of them"], refused


@pytest.mark.parametrize("change, knob", [(REVIEWER, "plan_review__task"),
                                          (REVIEWER, "implement__task"),
                                          (CHECKER, "implement_check_judge__task"),
                                          (NOTES, "notes__task"), ([], "implement__task")])
def test_a_tuning_proposal_that_keeps_them_is_taken(change, knob):
    candidate = _changed(change)
    old = _text(candidate, knob)
    for edit in ({"op": "set_knob", "name": knob, "value": "Be exact.\n\n" + old},
                 {"op": "set_knob", "name": knob, "patch": [{"kind": "append", "content": "\nBe exact."}]},
                 # Moved, spaced differently, said twice: still there.
                 {"op": "set_knob", "name": knob, "value": "\n".join(reversed(old.split("\n")))
                  .replace("{{", "{{ ").replace("}}", " }}")}):
        tuned = _attempt(candidate, edit)
        assert isinstance(tuned, Candidate), tuned
        assert nn_edits.template_tags(_text(tuned, knob)) >= nn_edits.template_tags(old)


def test_the_original_is_refused_as_before():
    candidate = _changed([])
    old = _text(candidate, "plan__task")
    assert _attempt(candidate, {"op": "set_knob", "name": "plan__task",
                                "value": old.replace("{{instruction}}", "the task")}) == [
        "E-knob: knob 'plan__task': template slot(s) ['instruction'] required by node "
        "'plan''s prompt_template are missing from the new value"]


def test_an_operators_own_rewrite_of_a_text_is_no_proposal():
    """Removing the added step takes its placeholder out of the receiver's text: the
    operator's step, not a tuning proposal's."""
    candidate = _changed(REVIEWER)
    assert "{{plan_review}}" in _text(candidate, "implement__task")
    removed = _attempt(candidate, {"op": "remove", "step": "plan_review"})
    assert isinstance(removed, Candidate), removed
    assert "{{plan_review}}" not in _text(removed, "implement__task")


def test_template_tags():
    tags = nn_edits.template_tags("a {{ x }} b {{y|filled}} {% writes %} {{x}} {single}")
    assert tags == {"{{x}}", "{{y | filled}}", "{% writes %}"}
    assert nn_edits.lost_tags("{{x}} {% writes %}", "{{ x }}") == ["{% writes %}"]
    assert nn_edits.lost_tags(3, 4) == [] and nn_edits.lost_tags("{{x}}", "{{x}} {{y}}") == []


def test_a_tuned_change_still_delivers_on_both_runtimes(run, sdk):  # noqa: F811
    """The reviewer's change, tuned in the reviewer's text and the receiver's: the
    reviewer is still shown what `plan` was asked, and `implement` still gets its reply."""
    candidate = _changed(REVIEWER)
    for knob in ("plan_review__task", "implement__task"):
        candidate = _attempt(candidate, {"op": "set_knob", "name": knob, "patch": [
            {"kind": "append", "content": "\nBe exact."}]})
        assert isinstance(candidate, Candidate), candidate
    from refactory_dsh.nn.edits import configure

    record = sdk({"plan_review": []}, hand_on._REVIEWER)
    run(configure(candidate.state, "data_parallelism", 1))
    sent = hand_on._sent(record)
    review, implement = sent[("plan_review", 1)]["prompt"], sent[("implement", 1)]["prompt"]
    assert "Be exact." in review and "Be exact." in implement
    assert hand_on.MARKERS["plan"] in review.split("## What `plan` was asked to do", 1)[1]
    assert "plan_review done (visit 1)." in implement.split("## Plan review", 1)[1]
    assert "{{" not in review and "{{" not in implement
