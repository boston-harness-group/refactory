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
