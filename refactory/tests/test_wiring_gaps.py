"""Three wiring gaps of a structural proposal, each on the walker and the spine: a map
over fewer elements than its most, a loop's reason after a step is put in front of the
step it judges, and a judge that names no verdict on the trial of the gate it was added
with."""
from __future__ import annotations

from typing import Any

import pytest

from test_crashed_step_retry import needs_spine
from test_strict_wiring import RepairingModel, _sent_back_once_and_kept, _trial
from test_trial_audit import TrialModel, _events, _kept

RUNTIMES = ["walker", pytest.param("spine", marks=needs_spine)]


def _proposal(*edits: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"edit": edit, "rationale": "change the structure"} for edit in edits]


# ── a map over fewer elements than its most ───────────────────────────────

MAP = {"op": "map", "after": "solve", "over": "solve", "text": "Check this line.",
       "to": "polish", "combine": {"kind": "agent", "text": "Combine."}}


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_map_over_fewer_elements_than_its_most_passes_its_trial(tmp_path, monkeypatch, runtime):
    """[walker] / [spine] ``solve`` answers one line, so the map (most: four) runs one
    element and its elements step writes one element file. The trial audit expects the
    files of the elements the list had, and the candidate is kept."""
    model = TrialModel([_proposal(MAP)])
    loop = _trial(tmp_path, monkeypatch, runtime, model,
                  {"Check this line": ["a checked line"], "Combine.": ["combined"]})
    [audit] = _events(loop, "trial_audit")
    assert audit["verdict"] != "refused", (audit.get("reasons"), audit.get("notes"))
    assert not [r.reasons for r in loop.rejections if "E-trial-audit" in r.reasons[0]]
    [smoke] = _events(loop, "smoke")
    assert smoke["outcome"] == "passed" and smoke["id"] in _kept(loop)


# ── a loop's reason, after a step is put in front of the step it judges ──

LOOP = {"op": "loop", "step": "polish", "judge": "agent", "text": "Is it ok?"}
BEFORE = {"op": "insert", "before": "polish", "kind": "agent", "text": "Label check.",
          "to": "polish"}


def _edited(*edits: dict[str, Any]) -> dict[str, Any]:
    import structure_fuzz as sf
    from trial_audit_mode import Polished

    applier = sf.Applier(sf.Seed("polished", Polished))
    current = applier.seed_candidate()
    for edit in edits:
        current = applier.attempt(current, edit, set())
        assert not isinstance(current, list), current
    return current.state


@pytest.mark.parametrize("runtime", RUNTIMES)
@pytest.mark.parametrize("edits", [(LOOP, BEFORE), (LOOP, {**BEFORE, "sees": ["question"]}),
                                   (LOOP,)], ids=["step-in-front", "step-is-target", "loop-alone"])
def test_a_loops_reason_reaches_the_step_it_judged(tmp_path, runtime, edits):
    """[walker] / [spine] A loop judges ``polish`` and sends it back with a reason. With a
    step put in front of ``polish`` afterwards the loop goes back to that step (its
    collect step); the reason still reaches ``polish`` on its second visit, as it does
    with the loop alone."""
    from test_strict_wiring import _run, _sent

    state = _edited(*edits)
    plan = {"Is it ok?": ["reloop\nMARK-REASON", "proceed\nfine"],
            "Label check": ["a label", "a label again"], "Item ": ["OK:t1"],
            "Polish ": ["OK:t1 polished", "OK:t1 polished again"]}
    dsh, item, error = _run(runtime, state, tmp_path, plan)
    assert error is None, error
    first, second = _sent(dsh, "Polish ")
    assert "MARK-REASON" not in first
    assert "## Feedback for this visit\n\nMARK-REASON" in second, second
    if len(edits) == 2:  # the step in front runs again too; as the loop's target it has the reason
        labels = dsh.prompts("Label check")
        assert len(labels) == 2
        assert ("MARK-REASON" in labels[1]) is ("sees" in edits[1])
    assert (item / "answer.txt").read_text().strip() == "OK:t1 polished again"


def test_the_step_a_gate_judged_is_found_behind_its_judge():
    from refactory_dsh.nn import edits as nn_edits
    from refactory_dsh.nn.loops import loop_edges, reason_receivers

    graph = nn_edits._graph(_edited(LOOP, BEFORE))
    assert reason_receivers(graph, "polish_check", loop_edges(graph)) == {"reloop": "polish"}
    alone = nn_edits._graph(_edited(LOOP))
    assert reason_receivers(alone, "polish_check", loop_edges(alone)) == {}
    # A step in front that reads no file is the loop's target itself: both get the reason.
    direct = nn_edits._graph(_edited(LOOP, {**BEFORE, "sees": ["question"]}))
    assert [e.target for e in direct.out_edges("polish_check") if e.condition == "reloop"] == [
        "polish_prep"]
    assert reason_receivers(direct, "polish_check", loop_edges(direct)) == {"reloop": "polish"}


# ── a judge that names no verdict, on the trial of the gate it came with ──

JUDGED = {"op": "loop", "step": "solve", "judge": "agent", "text": "Is it right?"}
CODE_JUDGED = {"op": "loop", "step": "solve", "judge": "code",
               "text": "def main(inp):\n    return {'verdict': 'proceed', 'reason': 'fine'}\n"}


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_judge_that_names_no_verdict_fails_the_trial_and_is_repaired(
        tmp_path, monkeypatch, runtime):
    """[walker] / [spine] The added loop's judge answers neither ``proceed`` nor
    ``reloop``, also when asked again. On the trial its gate fails with the gate's own
    error instead of going on; the proposal is sent back once with it, and the repaired
    one (a code judge) is tried again and kept."""
    model = RepairingModel([_proposal(JUDGED)], [CODE_JUDGED])
    loop = _trial(tmp_path, monkeypatch, runtime, model, {"Is it right?": ["maybe so"]})
    refusal = next(r.reasons[0] for r in loop.rejections if r.reasons[0].startswith("E-smoke: "))
    assert "verdict gate 'solve_check'" in refusal and "is one of its answers" in refusal, refusal
    _sent_back_once_and_kept(loop, model, refusal.removeprefix("E-smoke: "))


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_outside_a_trial_a_judge_that_names_no_verdict_takes_the_gates_way_on(tmp_path, runtime):
    from test_strict_wiring import _run, _sent

    plan = {"Is it right?": ["maybe so"], "Item ": ["OK:t1"], "Polish ": ["OK:t1 polished"]}
    dsh, item, error = _run(runtime, _edited(JUDGED), tmp_path, plan)
    assert error is None, error
    assert len(_sent(dsh, "Item ")) == 1 and len(_sent(dsh, "Polish ")) == 1
    assert (item / "answer.txt").read_text().strip() == "OK:t1 polished"


@pytest.mark.parametrize("runtime", RUNTIMES)
@pytest.mark.parametrize("held", ["solve_check", "another_gate"])
def test_only_a_gate_the_proposal_added_is_held_to_a_verdict(tmp_path, runtime, held):
    """[walker] / [spine] A run held as a trial is (`items.hold_trial`), its judge naming
    no verdict: the gate the mark lists fails the item with the gate's own error; with
    another gate listed, this one (a gate the parent already had) takes its way on."""
    from refactory_dsh.items import hold_trial
    from test_strict_wiring import _run, _sent

    hold_trial(tmp_path / runtime, {"gates": [held]})
    plan = {"Is it right?": ["maybe so"], "Item ": ["OK:t1"], "Polish ": ["OK:t1 polished"]}
    dsh, item, error = _run(runtime, _edited(JUDGED), tmp_path, plan)
    if held == "solve_check":
        # The spine's item record carries no error text; its step error does.
        said = error or "".join(path.read_text() for path in item.glob(".refactory/step-errors/*.txt"))
        assert "verdict gate 'solve_check'" in said, said
        assert not _sent(dsh, "Polish ")
    else:
        assert error is None, error
        assert (item / "answer.txt").read_text().strip() == "OK:t1 polished"
