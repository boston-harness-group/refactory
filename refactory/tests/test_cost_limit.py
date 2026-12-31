"""The cost limit end to end: receipts priced into the shared ledger, unpriced calls
refused before they start, and nothing priced without a limit."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from refactory_dsh import nn, workers
from refactory_dsh.budgets import BudgetExhausted, ResourceLimits, RunBudget
from refactory_dsh.model import DshModelClient

ROUTE = {"worker_backend": "dsh", "provider": "anthropic", "model": "claude-sonnet-5-5"}


def _receipt(worker="worker-1", route=ROUTE, input_tokens=1_000_000, output_tokens=100_000):
    usage = {"status": "measured", "tokens": input_tokens + output_tokens, "calls": 1,
             "input_tokens": input_tokens, "output_tokens": output_tokens,
             "cache_write_tokens": 0, "cache_read_tokens": 0}
    return {"worker_id": worker, "node_id": "", "actual_route": route, "usage": usage,
            "session_usage": usage}


def test_under_a_cost_limit_each_receipt_is_priced_into_the_ledger(tmp_path):
    budget = RunBudget.open(tmp_path, ResourceLimits(max_cost_usd=5.0))
    workers.account_usage(budget, _receipt("worker-1"))  # $2 input + $1 output
    workers.account_usage(budget, _receipt("worker-1"))  # the same total again: replaced
    summary = budget.snapshot()
    assert summary["workers"]["worker-1"]["estimated_cost_usd"] == pytest.approx(3.0)
    assert summary["estimated_cost_usd"] == pytest.approx(3.0)
    assert summary["cost_status"] == "estimated"
    budget.checkpoint()
    workers.account_usage(budget, _receipt("worker-2"))
    with pytest.raises(BudgetExhausted, match="^cost budget exhausted$"):
        budget.checkpoint()


def test_without_a_cost_limit_nothing_is_priced(tmp_path):
    budget = RunBudget.open(tmp_path, ResourceLimits(max_tokens=10_000_000))
    workers.account_usage(budget, _receipt())
    summary = budget.snapshot()
    assert summary["workers"]["worker-1"] == {"tokens": 1_100_000, "status": "measured",
                                              "estimated_cost_usd": None,
                                              "largest_request_tokens": 1_100_000}
    assert summary["estimated_cost_usd"] is None and summary["cost_status"] == "unavailable"


def test_an_unpriced_receipt_stops_a_cost_limited_run(tmp_path):
    budget = RunBudget.open(tmp_path, ResourceLimits(max_cost_usd=5.0))
    route = {**ROUTE, "provider": "deepseek-official", "model": "deepseek-v4-pro"}
    workers.account_usage(budget, _receipt(route=route))
    assert budget.snapshot()["workers"]["worker-1"]["estimated_cost_usd"] is None
    with pytest.raises(BudgetExhausted, match="cost unavailable"):
        budget.checkpoint()


def test_a_dsh_call_on_an_unpriced_route_is_refused_before_its_receipt(tmp_path):
    budget = RunBudget.open(tmp_path / "ledger", ResourceLimits(max_cost_usd=5.0))
    client = DshModelClient(provider="deepseek-official", model="deepseek-v4-pro")
    client = client.with_tool_policy("none").with_budget(budget)
    with pytest.raises(BudgetExhausted, match="deepseek-official/deepseek-v4-pro has no price"):
        client.complete("hello", workdir=tmp_path / "run")
    assert not (tmp_path / "run" / ".refactory" / "workers").exists()


def test_a_cost_limited_graph_coordinator_on_an_unpriced_route_never_starts(tmp_path):
    budget = RunBudget.open(tmp_path / "ledger", ResourceLimits(max_cost_usd=5.0))
    marker = tmp_path / "started"
    script = f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')"
    context = {**DshModelClient(provider="deepseek-official", model="deepseek-v4-pro").context(),
               "budget_ledger": str(budget.path)}
    with pytest.raises(BudgetExhausted, match="cost-limited launch refused"):
        workers.run_graph_command([sys.executable, "-c", script, "--profile", "graph"],
                                  workdir=tmp_path / "run", context=context)
    assert not marker.exists()
    receipt = json.loads(next((tmp_path / "run" / ".refactory" / "workers").glob("*.json")).read_text())
    assert receipt["state"] == "budget_exhausted"


def test_a_client_without_receipts_is_refused_before_the_walker_calls_it(tmp_path):
    class Custom:
        calls = 0

        def complete(self, prompt, *, system=""):
            self.calls += 1
            return "an answer nobody priced"

    class Agent(nn.Mode):
        name = "agent"

        def build(self):
            graph = nn.Graph()
            graph.add(nn.Node("agent", "agent", prompt_template="write answer",
                              writes=("answer.txt",)))
            return graph

    model = Custom()
    result = Agent().run(tmp_path, model=model, resource_limits={"max_cost_usd": 1.0})
    assert not result.exit_ok and "keeps no worker receipts" in result.error
    assert model.calls == 0
