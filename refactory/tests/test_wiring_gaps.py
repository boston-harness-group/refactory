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
@pytest.mark.parametrize("edits", [(LOOP, BEFORE), (LOOP,)], ids=["step-in-front", "loop-alone"])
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
    assert (item / "answer.txt").read_text().strip() == "OK:t1 polished again"


def test_the_step_a_gate_judged_is_found_behind_its_judge():
    from refactory_dsh.nn import edits as nn_edits
    from refactory_dsh.nn.loops import loop_edges, reason_receivers

    graph = nn_edits._graph(_edited(LOOP, BEFORE))
    assert reason_receivers(graph, "polish_check", loop_edges(graph)) == {"reloop": "polish"}
    alone = nn_edits._graph(_edited(LOOP))
    assert reason_receivers(alone, "polish_check", loop_edges(alone)) == {}
