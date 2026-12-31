"""The report's ``resources`` count every model call the run made before the report.

The integrity judge's final audit (`loop.evaluate._integrity_audit`) is a run's last
model call, made while the report is built. The report reads the ledger after it, so
``report.json`` names the same workers, tokens and cost as the run's final
``resource-usage.json``.
"""

from __future__ import annotations

import json
from typing import Any

from refactory_dsh.budgets import LEDGER
from refactory_dsh.outerloop import ValidationGate

from test_gate_aware_context import Recording, _passes_by_level, _val
from test_integrity_judge import CLEAN, PLAN, Judge
from test_skillopt import _patch_mode
from test_val_gate import LevelProbe, _loop


class MeteredJudge(Judge):
    """A scripted judge charged to the run's ledger as the optimizer's metered route
    is: each call is one worker, recorded when it answers."""

    def __init__(self, loop: Any, *replies: Any) -> None:
        super().__init__(*replies)
        self.loop = loop

    def complete(self, prompt: str, **options: Any) -> str:
        reply = super().complete(prompt, **options)
        self.loop.budget.record_usage(f"judge-{len(self.prompts)}", 100,
                                      estimated_cost_usd=0.25)
        return reply


def test_the_report_counts_the_final_audits_call(tmp_path, monkeypatch):
    monkeypatch.setattr(ValidationGate, "val_score", staticmethod(_val))
    monkeypatch.setattr("refactory_dsh.loop.Loop._seed_population", lambda self, seed: None)
    _passes_by_level(monkeypatch)
    with _patch_mode(LevelProbe):
        loop = _loop(tmp_path, epochs=len(PLAN), val_gate=False, max_evaluations=50,
                     integrity_judge="flag")
        loop.optimizer = Recording(list(PLAN))
        loop.integrity_client = judge = MeteredJudge(loop, CLEAN)
        loop.run()
    assert judge.prompts[-1].startswith("# Integrity review of a search's result"), \
        "the run's last model call is the final audit"
    ledger = json.loads((loop.root / LEDGER).read_text())
    report = json.loads((loop.root / "report.json").read_text())
    resources = report["resources"]
    assert sorted(ledger["workers"]) == ["judge-1", "judge-2", "judge-3"]
    assert resources["workers"] == ledger["workers"], "the final audit's worker is in the report"
    assert resources["tokens"] == ledger["tokens"] == 300
    assert resources["estimated_cost_usd"] == ledger["estimated_cost_usd"] == 0.75
    assert report["selection"]["budget"]["tokens"] == 300
