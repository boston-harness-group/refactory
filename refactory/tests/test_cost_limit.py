"""The cost limit end to end: receipts priced into the shared ledger, unpriced calls
refused before they start, and nothing priced without a limit."""
from __future__ import annotations

import json
import sys
import threading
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


# Reservations: work about to start holds part of the cost limit, so concurrent
# starters cannot all begin when only one more fits.

def _hold_all(budget_for, count, usd):
    """``count`` threads reserve ``usd`` each at once; the holds they got."""
    barrier = threading.Barrier(count)
    holds: list[str | None] = []
    lock = threading.Lock()

    def reserve(index):
        budget = budget_for(index)
        barrier.wait()
        hold = budget.reserve_cost(usd)
        with lock:
            holds.append(hold)

    threads = [threading.Thread(target=reserve, args=(index,)) for index in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return holds


@pytest.mark.parametrize("shared", [True, False], ids=["one handle", "a handle per thread"])
def test_concurrent_reservations_never_hold_more_than_the_limit(tmp_path, shared):
    budget = RunBudget.open(tmp_path, ResourceLimits(max_cost_usd=1.0))
    holds = _hold_all(lambda index: budget if shared else RunBudget.from_path(budget.path), 32, 0.1)
    granted = [hold for hold in holds if hold is not None]
    assert len(granted) == 10 and len(set(granted)) == 10
    assert sum(budget.snapshot()["cost_holds"].values()) == pytest.approx(1.0)
    assert budget.remaining_cost_usd() == pytest.approx(0.0)
    assert budget.reserve_cost(0.01) is None


def test_concurrent_settles_release_every_hold(tmp_path):
    budget = RunBudget.open(tmp_path, ResourceLimits(max_cost_usd=1.0))
    holds = [budget.reserve_cost(0.1) for _ in range(10)]
    barrier = threading.Barrier(len(holds))
    released: list[float] = []

    def settle(hold):
        mine = RunBudget.from_path(budget.path)
        barrier.wait()
        released.append(mine.settle_cost(hold))

    threads = [threading.Thread(target=settle, args=(hold,)) for hold in holds]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sum(released) == pytest.approx(1.0)
    assert "cost_holds" not in budget.snapshot()
    assert budget.remaining_cost_usd() == pytest.approx(1.0)


def test_settling_releases_what_the_work_did_not_spend(tmp_path):
    budget = RunBudget.open(tmp_path, ResourceLimits(max_cost_usd=1.0))
    hold = budget.reserve_cost(0.5)
    # The work spends $0.20; its receipt is in the ledger, and its hold still counts.
    budget.record_usage("build-1", 1000, estimated_cost_usd=0.2, status="measured")
    assert budget.remaining_cost_usd() == pytest.approx(0.3)
    assert budget.settle_cost(hold) == pytest.approx(0.5)
    # The $0.30 it did not use is free again; the $0.20 it spent stays spent.
    assert budget.remaining_cost_usd() == pytest.approx(0.8)
    assert budget.reserve_cost(0.81) is None
    assert budget.reserve_cost(0.8) is not None


def test_a_hold_settles_once(tmp_path):
    budget = RunBudget.open(tmp_path, ResourceLimits(max_cost_usd=1.0))
    hold = budget.reserve_cost(0.25)
    budget.settle_cost(hold)
    with pytest.raises(ValueError, match="no such cost hold"):
        budget.settle_cost(hold)
    with pytest.raises(ValueError, match="no such cost hold"):
        budget.settle_cost("not-a-hold")


@pytest.mark.parametrize("usd", [-0.1, float("nan"), float("inf"), True, "0.1"])
def test_a_hold_must_be_a_dollar_amount(tmp_path, usd):
    budget = RunBudget.open(tmp_path, ResourceLimits(max_cost_usd=1.0))
    with pytest.raises(ValueError, match="finite nonnegative number of dollars"):
        budget.reserve_cost(usd)


def test_without_a_cost_limit_every_hold_fits_and_nothing_is_recorded(tmp_path):
    budget = RunBudget.open(tmp_path, ResourceLimits(max_tokens=1000))
    before = {k: v for k, v in budget.snapshot().items() if k != "elapsed_s"}
    hold = budget.reserve_cost(1e9)
    assert hold is not None and budget.remaining_cost_usd() is None
    assert budget.settle_cost(hold) == 0.0
    assert {k: v for k, v in budget.snapshot().items() if k != "elapsed_s"} == before


def test_unpriced_spend_or_an_exhausted_ledger_fits_no_hold(tmp_path):
    budget = RunBudget.open(tmp_path / "unpriced", ResourceLimits(max_cost_usd=1.0))
    budget.record_usage("worker-1", 1000, status="measured")  # no price
    assert budget.reserve_cost(0.0) is None and budget.remaining_cost_usd() == 0.0
    spent = RunBudget.open(tmp_path / "spent", ResourceLimits(max_cost_usd=1.0))
    spent.record_usage("worker-1", 1000, estimated_cost_usd=1.5, status="measured")
    with pytest.raises(BudgetExhausted):
        spent.checkpoint()
    assert spent.reserve_cost(0.0) is None


def test_resume_clears_holds_a_stopped_run_left(tmp_path):
    budget = RunBudget.open(tmp_path, ResourceLimits(max_cost_usd=1.0))
    budget.reserve_cost(0.9)
    budget.pause()
    budget.resume()
    assert "cost_holds" not in budget.snapshot()
    assert budget.remaining_cost_usd() == pytest.approx(1.0)
