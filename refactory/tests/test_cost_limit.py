"""The cost limit end to end: receipts priced into the shared ledger, unpriced calls
refused before they start, and nothing priced without a limit."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import CancelledError
from pathlib import Path

import pytest

from refactory_dsh import nn, tasks, workers
from refactory_dsh.budgets import (
    CANCELLED_UNBOUNDED, PARTIAL_BASIS, PEER_BASIS, RESERVE_PART_SPENT, RESERVE_RETAINED, RESERVE_SPENT,
    STARTUP_BASIS, BudgetExhausted, ResourceLimits, RunBudget, cost_estimates, reserve_spent_at_line,
)
from refactory_dsh.loop.report import _undercount_lines
from refactory_dsh.model import (
    DECLARED_TIMEOUT_TEXT, STARTUP_FAILED_LINE, CompletionFailed, CompletionTimeout, DeclaredTimeout,
    DshModelClient, HarnessBackstop,
)

ROUTE = {"worker_backend": "dsh", "provider": "anthropic", "model": "claude-sonnet-5-5"}
#: The stop at a dollar work line with a reserve held back.
STOP_AT_THE_LINE = "cost budget exhausted" + RESERVE_RETAINED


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


def test_a_worker_the_cost_stop_ends_mid_request_leaves_the_reason_cost_exhausted(tmp_path):
    """The cap stops the run, and a worker it ends mid-request has no price (its usage was
    never reported). What is priced already reaching the limit exhausts it, whatever is
    unknown, so the reason stays "cost budget exhausted" (seen in a real capped run: the
    later checkpoints said "cost unavailable" and the report and final scoring with them).
    Below the limit an unknown cost still stops the run as unavailable."""
    budget = RunBudget.open(tmp_path, ResourceLimits(max_cost_usd=5.0))
    workers.account_usage(budget, _receipt("worker-1"))  # $3
    workers.account_usage(budget, _receipt("worker-2"))  # $6: at the limit
    with pytest.raises(BudgetExhausted, match="^cost budget exhausted$"):
        budget.checkpoint()
    budget.record_usage("worker-3", None, status="unavailable")  # ended mid-request
    with pytest.raises(BudgetExhausted, match="^cost budget exhausted$"):
        budget.checkpoint()
    assert budget.snapshot()["reason"] == "cost budget exhausted"

    below = RunBudget.open(tmp_path / "below", ResourceLimits(max_cost_usd=5.0))
    workers.account_usage(below, _receipt("worker-1"))  # $3
    below.record_usage("worker-2", None, status="unavailable")
    with pytest.raises(BudgetExhausted, match="cost unavailable"):
        below.checkpoint()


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


# What a cost-limited worker's receipt says its calls are priced by (``workers.price_facts``).

DECLARED = {"anthropic": {"apiKeyEnv": "ANTHROPIC_API_KEY"}}
VERTEX = {"worker_backend": "dsh", "provider": "google-vertex", "model": "claude-opus-5-5"}


def test_a_declared_provider_is_composed_for_short_retention():
    assert workers.price_facts(ROUTE, DECLARED, environment={}) == {
        "cache_retention": "short", "location": None}


@pytest.mark.parametrize("config, environment, retention", [
    ({}, {}, None),
    ({"google-vertex": {}}, {}, None),
    ({"anthropic": {"cacheRetention": "long"}}, {}, "long"),
    (DECLARED, {"PI_CACHE_RETENTION": "long"}, None),
], ids=["no provider declared", "another provider declared", "declared long",
        "the environment asks for long"])
def test_retention_is_short_only_when_declared_and_not_overridden(config, environment, retention):
    assert workers.price_facts(ROUTE, config, environment=environment)["cache_retention"] == retention


def test_the_vertex_location_is_the_one_a_confined_run_grants():
    """A confined worker gets the location refactory resolved (DSH's sign-in record first,
    as pi-ai reads it); a worker that inherits this process's environment may be answered
    at a sign-in record's location instead, so its location is unknown."""
    granted = workers.price_facts(VERTEX, {}, environment={},
                                  granted={"GOOGLE_CLOUD_LOCATION": "global"})
    assert granted["location"] == "global"
    inherited = workers.price_facts(VERTEX, {}, environment={"GOOGLE_CLOUD_LOCATION": "global"})
    assert inherited["location"] is None


def _answering(monkeypatch, usage, route=ROUTE):  # type: ignore[no-untyped-def]
    """``DshModelClient._complete`` without DSH: the receipt measures ``usage`` on ``route``."""
    def answer(self, prompt, *, system="", workdir=None, target_workdir=None):  # type: ignore[no-untyped-def]
        receipt = json.loads(self._worker_receipt.read_text())
        receipt.update(actual_route=dict(route), usage=usage, session_usage=usage)
        self._worker_receipt.write_text(json.dumps(receipt))
        return "answer"

    monkeypatch.delenv("PI_CACHE_RETENTION", raising=False)
    monkeypatch.setattr(DshModelClient, "_complete", answer)


def _receipt_of(run: Path) -> dict:
    return json.loads(next((run / ".refactory" / "workers").glob("*.json")).read_text())


def test_a_cost_limited_call_records_its_price_facts_and_is_priced_by_them(tmp_path, monkeypatch):
    usage = {"status": "measured", "tokens": 2_000_000, "calls": 1, "input_tokens": 1_000_000,
             "output_tokens": 0, "cache_write_tokens": 1_000_000, "cache_read_tokens": 0}
    _answering(monkeypatch, usage)
    client = DshModelClient(provider="anthropic", model="claude-sonnet-5-5", provider_config=DECLARED)
    budget = RunBudget.open(tmp_path / "ledger", ResourceLimits(max_cost_usd=50.0))
    client.with_tool_policy("none").with_budget(budget).complete("hello", workdir=tmp_path / "run")
    assert _receipt_of(tmp_path / "run")["price_facts"] == {"cache_retention": "short", "location": None}
    # $2 input, and the cache writes at the 5-minute rate, $2.50, not the 1-hour $4.
    assert budget.snapshot()["estimated_cost_usd"] == pytest.approx(4.50)

    undeclared = DshModelClient(provider="anthropic", model="claude-sonnet-5-5")
    again = RunBudget.open(tmp_path / "ledger-2", ResourceLimits(max_cost_usd=50.0))
    undeclared.with_tool_policy("none").with_budget(again).complete("hello", workdir=tmp_path / "run-2")
    assert _receipt_of(tmp_path / "run-2")["price_facts"]["cache_retention"] is None
    assert again.snapshot()["estimated_cost_usd"] == pytest.approx(6.00)


def test_a_confined_vertex_call_is_priced_at_the_location_its_run_grants(tmp_path, monkeypatch):
    """The location a confined run grants its worker is recorded and prices the call: the
    global endpoint without the premium. An unconfined call inherits this process's
    environment, where a DSH sign-in record could name another location: the premium."""
    from refactory_dsh import run_confine

    usage = {"status": "measured", "tokens": 1_000_000, "calls": 1, "input_tokens": 1_000_000,
             "output_tokens": 0, "cache_write_tokens": 0, "cache_read_tokens": 0}
    _answering(monkeypatch, usage, VERTEX)
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    client = DshModelClient(provider="google-vertex", model="claude-opus-5-5").with_tool_policy("none")
    unconfined = RunBudget.open(tmp_path / "unconfined", ResourceLimits(max_cost_usd=50.0))
    client.with_budget(unconfined).complete("hello", workdir=tmp_path / "plain")
    assert _receipt_of(tmp_path / "plain")["price_facts"]["location"] is None
    assert unconfined.snapshot()["estimated_cost_usd"] == pytest.approx(4.40)

    monkeypatch.setattr(run_confine, "find", lambda workdir: object())
    monkeypatch.setattr(run_confine, "apply", lambda confinement, **how: run_confine.Call(
        cwd=how["workdir"], confine=False, env={"GOOGLE_CLOUD_LOCATION": "global"}, fence=None,
        in_run=True))
    confined = RunBudget.open(tmp_path / "confined", ResourceLimits(max_cost_usd=50.0))
    client.with_budget(confined).complete("hello", workdir=tmp_path / "built")
    assert _receipt_of(tmp_path / "built")["price_facts"]["location"] == "global"
    assert confined.snapshot()["estimated_cost_usd"] == pytest.approx(4.00)


@pytest.mark.parametrize("limits", [None, ResourceLimits(max_tokens=10_000_000)],
                         ids=["no budget", "a token limit"])
def test_a_call_without_a_cost_limit_records_what_it_did_before(tmp_path, monkeypatch, limits):
    """Only a cost limit adds the facts: every other receipt holds the fields it held."""
    _answering(monkeypatch, {"status": "measured", "tokens": 10, "calls": 1, "input_tokens": 10,
                             "output_tokens": 0, "cache_write_tokens": 0, "cache_read_tokens": 0})
    client = DshModelClient(provider="anthropic", model="claude-sonnet-5-5",
                            provider_config=DECLARED).with_tool_policy("none")
    capped = client.with_budget(RunBudget.open(tmp_path / "capped", ResourceLimits(max_cost_usd=5.0)))
    capped.complete("hello", workdir=tmp_path / "capped-run")
    if limits is not None:
        client = client.with_budget(RunBudget.open(tmp_path / "ledger", limits))
    client.complete("hello", workdir=tmp_path / "run")
    receipt = _receipt_of(tmp_path / "run")
    assert "price_facts" not in receipt
    assert set(_receipt_of(tmp_path / "capped-run")) - set(receipt) == {"price_facts"}


def test_a_graph_coordinator_records_price_facts_only_under_a_cost_limit(tmp_path, monkeypatch):
    monkeypatch.delenv("PI_CACHE_RETENTION", raising=False)
    context = DshModelClient(provider="anthropic", model="claude-sonnet-5-5",
                             provider_config=DECLARED).context()
    capped = RunBudget.open(tmp_path / "capped", ResourceLimits(max_cost_usd=5.0))
    tokens = RunBudget.open(tmp_path / "tokens", ResourceLimits(max_tokens=1000))
    receipts = {name: json.loads(workers.GraphTelemetry(tmp_path / name, context, budget).path.read_text())
                for name, budget in (("capped", capped), ("tokens", tokens), ("none", None))}
    assert receipts["capped"]["price_facts"] == {"cache_retention": "short", "location": None}
    assert "price_facts" not in receipts["tokens"] and "price_facts" not in receipts["none"]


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


def test_a_hold_fits_under_the_work_line_not_the_whole_limit(tmp_path):
    """Outside final validation a hold may count on ``max_cost_usd`` less
    ``validation_reserve_usd`` only: the reserve is for the end-of-run scoring and the work
    running at the line, so work about to start never counts on it."""
    budget = RunBudget.open(tmp_path, ResourceLimits(max_cost_usd=1.2, validation_reserve_usd=0.55))
    assert budget.remaining_cost_usd() == pytest.approx(0.65)
    assert budget.reserve_cost(0.66) is None
    assert budget.reserve_cost(0.65) is not None


def test_a_context_notes_the_workers_its_calls_begin_and_no_other(tmp_path):
    """``noting_workers``: every receipt begun in the block, on its thread, is noted, in
    order; one begun outside it or on another thread is not. Nothing else changes."""
    noted: list[str] = []
    outside = workers.begin(tmp_path, ROUTE).stem
    elsewhere: list[str] = []
    with workers.noting_workers(noted):
        first = workers.begin(tmp_path, ROUTE, node="solve").stem
        thread = threading.Thread(target=lambda: elsewhere.append(workers.begin(tmp_path, ROUTE).stem))
        thread.start()
        thread.join()
        second = workers.begin(tmp_path, ROUTE).stem
    after = workers.begin(tmp_path, ROUTE).stem
    assert noted == [first, second]
    assert not {outside, after, *elsewhere} & set(noted)


def test_a_set_of_workers_costs_what_the_ledger_charges_them(tmp_path):
    """Measured and estimated alike; unknown when one of them has no price or is not in the
    ledger at all, never $0 for it."""
    budget = RunBudget.open(tmp_path, ResourceLimits(max_cost_usd=5.0))
    workers.account_usage(budget, _solve("solve-1", 100_000, 10_000), final=True)  # $0.30
    workers.account_usage(budget, _cut("solve-2"), final=True, ended_by="cost")  # peer max $0.30
    workers.account_usage(budget, _cut("unknown", node="other"), final=True, ended_by="cost")
    assert budget.workers_cost(["solve-1", "solve-2"]) == pytest.approx(0.60)
    assert budget.workers_cost([]) == 0.0
    assert budget.workers_cost(["solve-1", "unknown"]) is None
    assert budget.workers_cost(["solve-1", "never-recorded"]) is None


@pytest.mark.parametrize("limits, spent, said", [
    ({"max_cost_usd": 1.2, "validation_reserve_usd": 0.55}, 1.0, STOP_AT_THE_LINE),
    ({"max_cost_usd": 1.2, "validation_reserve_usd": 0.55}, 1.25,
     "cost budget exhausted" + RESERVE_SPENT.format(spent=0.60)),
    ({"max_cost_usd": 1.2}, 1.25, "cost budget exhausted"),
    ({}, 1.25, None),
], ids=["with a dollar reserve", "past the whole limit", "without one", "no cost limit"])
def test_the_work_lines_reason_is_the_one_its_stop_gives(tmp_path, limits, spent, said):
    """What a strategy that will not start work the line cannot fit ends on: the very reason
    the budget's own stop gives, at the line and past the whole limit."""
    budget = RunBudget.open(tmp_path, ResourceLimits(**limits))
    if said is not None:
        budget.record_usage("w", 1, estimated_cost_usd=spent)
        with pytest.raises(BudgetExhausted) as stopped:
            budget.checkpoint()
        assert str(stopped.value) == said
    assert budget.work_line_reason() == said


def test_while_a_spend_has_no_price_the_line_refuses_as_the_stop_does(tmp_path):
    """No hold fits while a spend has no price, so a strategy that ends because none does
    names the stop's own reason: cost unavailable, short of the line; the line's, once what
    is priced reaches it whatever else is unknown."""
    budget = RunBudget.open(tmp_path, ResourceLimits(max_cost_usd=1.2, validation_reserve_usd=0.55))
    budget.record_usage("priced", 1, estimated_cost_usd=0.5)
    budget.record_usage("unpriced", 1, estimated_cost_usd=None)
    assert budget.reserve_cost(0.01) is None and budget.remaining_cost_usd() == 0.0
    for said in ("cost unavailable; cost-limited work cannot continue", STOP_AT_THE_LINE):
        assert budget.work_line_reason() == said
        with pytest.raises(BudgetExhausted) as stopped:
            budget.checkpoint()
        assert str(stopped.value) == said
        budget.record_usage("priced", 1, estimated_cost_usd=0.7)


def test_a_run_reaches_its_budgets_holds_and_without_one_holds_nothing(tmp_path):
    """``Run``'s reservations are the run's ledger's; a run without a budget holds nothing,
    settles nothing and knows no cost or line."""
    from types import SimpleNamespace

    from refactory_dsh.outerloop import Run

    budget = RunBudget.open(tmp_path, ResourceLimits(max_cost_usd=1.2, validation_reserve_usd=0.55))
    run = Run(_loop=SimpleNamespace(budget=budget))
    hold = run.reserve_cost(0.5)
    assert hold and budget.snapshot()["cost_holds"] == {hold: 0.5}
    assert run.remaining_cost_usd() == pytest.approx(0.15) and run.reserve_cost(0.2) is None
    assert run.settle_cost(hold) == 0.5 and "cost_holds" not in budget.snapshot()
    budget.record_usage("w", 1, estimated_cost_usd=0.1)
    assert run.workers_cost(["w"]) == pytest.approx(0.1)
    assert run.work_line_reason() == STOP_AT_THE_LINE
    assert run.cost_limit() == (1.2, 0.55)
    unreserved = RunBudget.open(tmp_path / "unreserved", ResourceLimits(max_cost_usd=1.2))
    assert Run(_loop=SimpleNamespace(budget=unreserved)).cost_limit() == (1.2, 0.0)
    bare = Run(_loop=SimpleNamespace(budget=None))
    assert (bare.remaining_cost_usd(), bare.reserve_cost(1.0), bare.settle_cost(""),
            bare.workers_cost(["w"]), bare.work_line_reason(),
            bare.cost_limit()) == (None, "", 0.0, None, None, None)


@pytest.mark.parametrize("route, where", [
    ({"provider": "deepseek-official", "model": "deepseek-v4-pro"}, "the run's route"),
    ({**ROUTE, "role_routes": {"optimizer": {"provider": "deepseek-official",
                                              "model": "deepseek-v4-pro"}}},
     "role optimizer's route"),
], ids=["the run's route", "a role's route"])
def test_a_cost_limit_on_an_unpriced_route_is_refused_before_the_seed_is_scored(
        tmp_path, route, where):
    """The limit would refuse the first model call anyway (``require_priced_route``), after
    the seed's scoring had spent its time; so the run is refused as it starts, for every
    strategy, naming the route and what to do, before the seed is scored or any worker
    starts. Nothing of the run is written: no ledger, no journal, no receipt."""
    from refactory_dsh.loop import Loop, LoopConfig, LoopError

    loop = Loop("circle_packing/adaptive", LoopConfig(epochs=1, batch_size=2, optimizer="random", seed=5,
                                                      runs_root=tmp_path, max_cost_usd=1.0),
                project=Path("."), model=DshModelClient(**route))
    with pytest.raises(LoopError, match=re.escape(
            f"max_cost_usd is set, but {where} cannot be priced: deepseek-official/deepseek-v4-pro "
            "has no price") + r".*" + re.escape(
            "Use a priced Claude route (the Anthropic API, or Opus or Sonnet 5.5 on Vertex), or "
            "drop max_cost_usd from the profile")):
        loop.run()
    assert list(tmp_path.iterdir()) == []


# The search setting: ``max_cost_usd`` in a profile, as ``max_tokens`` is.

def test_a_search_stops_when_its_cost_limit_is_spent(tmp_path, monkeypatch):
    from refactory_dsh.budgets import LEDGER
    from refactory_dsh.loop import Loop, LoopConfig

    def spend(self, run):  # type: ignore[no-untyped-def]
        # The probe: the last epoch's end spends past the cost limit.
        if len(self.epochs) >= self.config.epochs:
            self.budget.record_usage("probe", 1000, estimated_cost_usd=2.0)

    monkeypatch.setattr(Loop, "on_epoch_end", spend)
    # The toy calls no model, so its scoring would never be refused: it counts as one that does.
    _calling_a_model(monkeypatch)
    loop = Loop("circle_packing/adaptive", LoopConfig(epochs=2, batch_size=4, optimizer="random", seed=5,
                                                      runs_root=tmp_path, max_cost_usd=1.0), project=Path("."))
    report = loop.run()
    assert "cost budget exhausted" in str(report["bound"])
    assert report["unevaluated"], "the last batch was scored after the budget was spent"
    ledger = RunBudget.from_path(loop.root / LEDGER).snapshot()
    assert ledger["exhausted"] and ledger["limits"]["max_cost_usd"] == 1.0
    assert json.loads((loop.root / "config.json").read_text())["max_cost_usd"] == 1.0
    snapshot = json.loads((loop.root / "resolved-profile.json").read_text())
    assert snapshot["settings"]["max_cost_usd"] == 1.0
    assert snapshot["contract"]["termination"]["max_cost_usd"] == 1.0


def test_a_search_without_a_cost_limit_records_none(tmp_path):
    from refactory_dsh.loop import Loop, LoopConfig

    loop = Loop("circle_packing/adaptive", LoopConfig(epochs=1, batch_size=2, optimizer="random", seed=5,
                                                      runs_root=tmp_path, max_tokens=10_000_000), project=Path("."))
    report = loop.run()
    written = [loop.root / name for name in ("config.json", "resolved-profile.json", "report.json",
                                             "journal.jsonl", ".refactory/resource-usage.json")]
    for path in written:
        for name in ("max_cost_usd", "validation_reserve_usd", "largest_request_usd", "cost_basis",
                     "cost_estimates", "past_line_usd", "reserve_spent_at_line"):
            assert name not in path.read_text(), (path, name)
    assert "cost" not in report["resources"]["enforcement"]


def test_the_cost_limit_is_a_profile_setting():
    from refactory_dsh import profiles

    assert "max_cost_usd" not in profiles.defaults()
    assert "max_cost_usd" not in profiles.normalize({})
    assert profiles.normalize({"max_cost_usd": 2.5})["max_cost_usd"] == 2.5
    for bad in (0, -1, float("inf"), float("nan")):
        with pytest.raises(profiles.ProfileError, match="max_cost_usd must be a positive number"):
            profiles.normalize({"max_cost_usd": bad})
    with pytest.raises(profiles.ProfileError, match="max_cost_usd must be"):
        profiles.normalize({"max_cost_usd": "5"})
    # A bound, as max_tokens is: raising it on resume keeps the run's evidence.
    assert (profiles._evaluation_fields({**profiles.defaults(), "max_cost_usd": 3.0})
            == profiles._evaluation_fields(profiles.defaults()))


def test_the_console_takes_the_cost_limit_and_optimize_names_its_profile_key(capsys):
    import argparse

    from refactory_dsh import profiles

    console = argparse.ArgumentParser()
    profiles.add_arguments(console)
    assert profiles.cli_overrides(console.parse_args(["--max-cost-usd", "2.5"])) == {"max_cost_usd": 2.5}
    assert profiles.cli_overrides(console.parse_args([])) == {}
    optimize = argparse.ArgumentParser(prog="refactory optimize")
    profiles.add_cli_arguments(optimize)
    with pytest.raises(SystemExit) as refused:
        optimize.parse_args(["--max-cost-usd", "5"])
    assert refused.value.code == 2
    err = capsys.readouterr().err
    assert "--max-cost-usd is not a command-line flag; it is the profile setting 'max_cost_usd'" in err
    assert '{"settings": {"max_cost_usd": 5}}' in err


def test_a_resumed_search_keeps_its_cost_limit():
    from refactory_dsh import profiles
    from refactory_dsh.loop import LoopConfig

    recorded = LoopConfig(max_cost_usd=4.0).to_dict()
    assert recorded["max_cost_usd"] == 4.0
    assert LoopConfig.from_dict(recorded).max_cost_usd == 4.0
    assert "max_cost_usd" in profiles.known_settings()
    assert "max_cost_usd" not in LoopConfig().to_dict()


# The dollar validation reserve: part of the cost limit kept for the end-of-run scoring,
# as ``validation_reserve_tokens`` is of ``max_tokens``.

def test_work_stops_at_the_limit_less_the_reserve_and_final_scoring_may_spend_the_rest(tmp_path):
    import re

    from refactory_dsh.budgets import RESERVE_RETAINED

    budget = RunBudget.open(tmp_path, ResourceLimits(max_cost_usd=5.0, validation_reserve_usd=2.0))
    budget.record_usage("work", 1000, estimated_cost_usd=2.9)
    budget.checkpoint()
    assert budget.remaining_cost_usd() == pytest.approx(0.1)
    budget.record_usage("work", 1000, estimated_cost_usd=3.0)
    with pytest.raises(BudgetExhausted, match="^" + re.escape("cost budget exhausted" + RESERVE_RETAINED) + "$"):
        budget.checkpoint()
    assert budget.reserve_cost(0.01) is None, "work cannot hold the reserve"
    # The final scoring has the whole limit: $3 spent of $5.
    budget.checkpoint("final_validation")
    assert budget.remaining_cost_usd() == pytest.approx(2.0)
    assert budget.reserve_cost(1.5) is not None
    budget.record_usage("final", 1000, estimated_cost_usd=1.9)
    budget.checkpoint("final_validation")
    budget.record_usage("final", 1000, estimated_cost_usd=2.0)
    with pytest.raises(BudgetExhausted, match="^cost budget exhausted$"):
        budget.checkpoint("final_validation")


def test_a_cost_limit_without_a_reserve_stops_work_at_the_whole_limit(tmp_path):
    budget = RunBudget.open(tmp_path, ResourceLimits(max_cost_usd=5.0, validation_reserve_usd=0))
    budget.record_usage("work", 1000, estimated_cost_usd=4.9)
    budget.checkpoint()
    budget.record_usage("work", 1000, estimated_cost_usd=5.0)
    with pytest.raises(BudgetExhausted, match="^cost budget exhausted$"):
        budget.checkpoint()


def test_a_cost_stop_says_the_reserve_was_kept_only_while_spend_is_short_of_the_whole_limit(
        tmp_path):
    """The real run this follows (cap $0.40, reserve $0.15): past the whole limit, the
    work-phase stop still said "final validation reserve retained" while the final scoring's
    said the reserve went to work running at the line. One rule says it for every stop of
    the same ledger, and for the reason a search ends on (``work_line_reason``): retained
    only while what is priced is short of the whole limit; past it, what work running at
    the line spent of the reserve."""
    budget = RunBudget.open(tmp_path, ResourceLimits(max_cost_usd=0.40, validation_reserve_usd=0.15))
    budget.record_usage("research", 1, estimated_cost_usd=0.20)
    budget.record_usage("build", 1, estimated_cost_usd=0.10)  # $0.30: past the $0.25 line
    assert budget.work_line_reason() == STOP_AT_THE_LINE
    with pytest.raises(BudgetExhausted, match=r"reserve retained\)$"):
        budget.checkpoint("work")
    budget.record_usage("build", 1, estimated_cost_usd=0.45)  # $0.65: past the whole $0.40
    said = "cost budget exhausted" + RESERVE_SPENT.format(spent=0.40)
    assert budget.work_line_reason() == said
    for phase in ("work", "final_validation"):
        with pytest.raises(BudgetExhausted) as stopped:
            budget.checkpoint(phase)
        assert str(stopped.value) == said and stopped.value.limit == "cost"
    bare = RunBudget.open(tmp_path / "bare", ResourceLimits(max_cost_usd=0.40))
    bare.record_usage("build", 1, estimated_cost_usd=0.65)
    assert bare.work_line_reason() == "cost budget exhausted"


def test_work_that_calls_no_model_is_never_refused_by_the_cost_limit(tmp_path):
    """Only a model call costs dollars. The real run this follows ended over its whole
    limit ($0.635 of $0.40), and its winner's test scoring, a sealed program run with no
    model, was refused. A check of work that calls no model (``spends=False``) passes over
    the whole limit, in the work phase and in final validation, and with a spend that has
    no price, while a model call's check (the default) is refused; the ledger records the
    stop either way. The time and token limits still refuse such work."""
    budget = RunBudget.open(tmp_path / "over", ResourceLimits(max_cost_usd=0.4,
                                                              validation_reserve_usd=0.15))
    budget.record_usage("build", 1000, estimated_cost_usd=0.635)
    for phase in (None, "final_validation"):
        budget.checkpoint(phase, spends=False)
        budget.checkpoint_node(phase, spends=False)
        ledger = budget.snapshot()
        assert ledger["exhausted"] and ledger["reason"].startswith("cost budget exhausted")
        with pytest.raises(BudgetExhausted) as refused:
            budget.checkpoint(phase)
        assert refused.value.limit == "cost"
    unknown = RunBudget.open(tmp_path / "unknown", ResourceLimits(max_cost_usd=1.0))
    unknown.record_usage("unpriced", 1000, estimated_cost_usd=None)
    unknown.checkpoint(spends=False)
    with pytest.raises(BudgetExhausted, match="^cost unavailable"):
        unknown.checkpoint()
    both = RunBudget.open(tmp_path / "both", ResourceLimits(max_cost_usd=0.4, max_tokens=10))
    both.record_usage("build", 20, estimated_cost_usd=1.0)
    with pytest.raises(BudgetExhausted) as tokens:
        both.checkpoint(spends=False)
    assert tokens.value.limit == "tokens" and str(tokens.value) == "token budget exhausted"


def test_a_graph_spends_only_when_a_node_of_it_calls_a_model():
    """What ``spends`` is told: an agent node, or a gate an agent answers, can call a
    model; an op, a data node, a fork, a join and a gate a function or a person answers
    cannot (an op's own ``ctx.model`` call is refused by its client's check)."""
    graph = nn.Graph()
    graph.add(nn.Node("run", "op", call="ops:run", writes=("out.json",)))
    graph.add(nn.Node("check", "gate", evaluator="ops:check", reads=("out.json",)))
    graph.connect("run", "check")
    assert not graph.calls_model() and not any(n.calls_model for n in graph.nodes.values())
    for node in (nn.Node("judge", "agent", prompt_template="Judge it."),
                 nn.Node("ask", "gate", gate_kind="agent")):
        assert node.calls_model
        bigger = graph.copy()
        bigger.add(node)
        assert bigger.calls_model()


@pytest.mark.parametrize("limits, message", [
    ({"validation_reserve_usd": 0.5}, "part of a cost limit; set max_cost_usd with it"),
    ({"validation_reserve_usd": 0}, "part of a cost limit; set max_cost_usd with it"),
    ({"max_cost_usd": 1.0, "validation_reserve_usd": 1.0}, "less than max_cost_usd"),
    ({"max_cost_usd": 1.0, "validation_reserve_usd": 2.0}, "less than max_cost_usd"),
    ({"max_cost_usd": 1.0, "validation_reserve_usd": -0.1}, "finite nonnegative number of dollars"),
    ({"max_cost_usd": 1.0, "validation_reserve_usd": float("nan")}, "finite nonnegative"),
    ({"max_cost_usd": 1.0, "validation_reserve_usd": float("inf")}, "finite nonnegative"),
    ({"max_cost_usd": 1.0, "validation_reserve_usd": True}, "finite nonnegative"),
    ({"max_cost_usd": 1.0, "validation_reserve_usd": "0.5"}, "finite nonnegative"),
])
def test_the_dollar_reserve_is_a_part_of_the_cost_limit(limits, message):
    with pytest.raises(ValueError, match=message):
        ResourceLimits(**limits)


def test_the_dollar_reserve_is_recorded_only_while_set():
    assert "validation_reserve_usd" not in ResourceLimits(max_tokens=10).to_dict()
    assert "validation_reserve_usd" not in ResourceLimits(max_cost_usd=1.0).to_dict()
    assert ResourceLimits(max_cost_usd=1.0, validation_reserve_usd=0.25).to_dict()["validation_reserve_usd"] == 0.25


def test_the_dollar_reserve_is_a_profile_setting(capsys):
    import argparse

    from refactory_dsh import profiles
    from refactory_dsh.loop import LoopConfig

    assert "validation_reserve_usd" not in profiles.defaults()
    assert "validation_reserve_usd" in profiles.known_settings()
    assert "validation_reserve_usd" not in profiles.normalize({"max_cost_usd": 2.0})
    assert profiles.normalize({"max_cost_usd": 2.0, "validation_reserve_usd": 0.5})["validation_reserve_usd"] == 0.5
    for settings, message in (({"validation_reserve_usd": 0.5}, "set max_cost_usd with it"),
                              ({"max_cost_usd": 2.0, "validation_reserve_usd": 2.0}, "less than max_cost_usd"),
                              ({"max_cost_usd": 2.0, "validation_reserve_usd": -1}, "finite nonnegative")):
        with pytest.raises(profiles.ProfileError, match=message):
            profiles.normalize(settings)
    # A bound, as the token reserve is: changing it keeps the run's evidence.
    assert (profiles._evaluation_fields({**profiles.defaults(), "max_cost_usd": 3.0,
                                         "validation_reserve_usd": 1.0})
            == profiles._evaluation_fields(profiles.defaults()))
    console = argparse.ArgumentParser()
    profiles.add_arguments(console)
    assert profiles.cli_overrides(console.parse_args(["--max-cost-usd", "2", "--validation-reserve-usd", "0.5"])) \
        == {"max_cost_usd": 2.0, "validation_reserve_usd": 0.5}
    optimize = argparse.ArgumentParser(prog="refactory optimize")
    profiles.add_cli_arguments(optimize)
    with pytest.raises(SystemExit):
        optimize.parse_args(["--validation-reserve-usd", "0.5"])
    assert "it is the profile setting 'validation_reserve_usd'" in capsys.readouterr().err
    recorded = LoopConfig(max_cost_usd=4.0, validation_reserve_usd=1.0).to_dict()
    assert LoopConfig.from_dict(recorded).validation_reserve_usd == 1.0
    assert "validation_reserve_usd" not in LoopConfig(max_cost_usd=4.0).to_dict()


def _spend_after_training(monkeypatch, level: int, usd: float) -> None:  # type: ignore[no-untyped-def]
    """The train run of the candidate at ``level`` spends ``usd`` (a probe's receipt)."""
    from refactory_dsh.loop import Loop
    from test_val_gate import _level

    original = Loop._measure

    def measure(self, candidate, workdir, part, **kwargs):  # type: ignore[no-untyped-def]
        result = original(self, candidate, workdir, part, **kwargs)
        if part == "train" and _level(candidate) == level:
            self.budget.record_usage("probe", 1000, estimated_cost_usd=usd)
        return result

    monkeypatch.setattr(Loop, "_measure", measure)


def _calling_a_model(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """The toy's candidates counted as graphs that call a model (``Loop._spends``), so the
    cost limit refuses their scoring as it refuses any work that can spend."""
    from refactory_dsh.loop import Loop

    monkeypatch.setattr(Loop, "_spends", staticmethod(lambda candidate: True))


@pytest.mark.parametrize("reserve, model", [(False, False), (True, False), (False, True),
                                            (True, True)],
                         ids=["no reserve, no model", "a reserve, no model",
                              "no reserve, a model", "a reserve, a model"])
def test_a_search_the_cost_limit_stops_keeps_its_test_score_unless_its_scoring_could_spend(
        tmp_path, monkeypatch, no_smoke, reserve, model):
    """A gated search whose spend crosses the work line ($0.60) when its first child is
    scored. With a $0.40 reserve under a $1 limit it stops there with the reserve retained,
    and the end-of-run scoring runs on the rest: the winner has its test score. Without
    one, under a $0.60 limit, the scoring of a mode that calls a model is not run (the limit
    is spent); the toy calls none, so its scoring spends nothing, the limit never refuses
    it, and the winner has its test score and its holdout audit all the same."""
    from refactory_dsh.budgets import LEDGER, RESERVE_RETAINED
    from refactory_dsh.loop import Loop
    from test_val_gate import _gated

    monkeypatch.setattr(Loop, "_seed_population", lambda self, seed: None)
    if model:
        _calling_a_model(monkeypatch)
    _spend_after_training(monkeypatch, 7, 0.7)
    limits = ({"max_cost_usd": 1.0, "validation_reserve_usd": 0.4} if reserve
              else {"max_cost_usd": 0.6})
    # A third epoch: a toy that calls no model is not stopped by its scoring, so the loop's
    # own check before the next epoch (as a model proposer's next call would) ends it.
    loop, _, report = _gated(tmp_path, monkeypatch, [[(5, 7)], [(7, 8)], []], epochs=3,
                             **limits)
    final = report["strategy_report"]
    assert report["bound"] == "cost budget exhausted" + (RESERVE_RETAINED if reserve else "")
    if reserve or not model:
        assert final["test_eval"] == "done", final
        assert report["holdout"].get("test") is not None, report["holdout"]
    else:
        assert final["test_eval"] == "skipped", final
        assert "cost budget exhausted" in final["test_eval_reason"]
    ledger = RunBudget.from_path(loop.root / LEDGER).snapshot()
    assert ledger["estimated_cost_usd"] == pytest.approx(0.7)


@pytest.mark.parametrize("settings, warned", [
    ({"max_cost_usd": 50.0}, True),
    ({"max_cost_usd": 50.0, "validation_reserve_usd": 0}, True),
    ({"max_cost_usd": 50.0, "validation_reserve_usd": 5.0}, False),
    ({"max_tokens": 10_000_000}, False),
], ids=["a cost limit alone", "a zero reserve", "a reserve", "no cost limit"])
def test_a_cost_limit_without_a_reserve_warns_as_the_search_starts_and_in_its_report(
        tmp_path, capsys, settings, warned):
    """The warning names what a person loses (the test score, and adopt with it) and the
    setting that keeps it; a run with a reserve, or with no cost limit, says nothing new."""
    from refactory_dsh.loop import Loop, LoopConfig
    from refactory_dsh.loop.config import NO_COST_RESERVE
    from refactory_dsh.target_guard import WARNING

    assert "without a test score" in NO_COST_RESERVE and "adopt refuses" in NO_COST_RESERVE
    assert "set validation_reserve_usd" in NO_COST_RESERVE
    loop = Loop("circle_packing/adaptive", LoopConfig(epochs=1, batch_size=2, optimizer="random", seed=5,
                                                      runs_root=tmp_path, **settings), project=Path("."))
    report = loop.run()
    assert (f"{WARNING}{NO_COST_RESERVE}" in capsys.readouterr().err) == warned
    assert report.get("cost_limit_without_reserve") == (NO_COST_RESERVE if warned else None)
    assert ("cost_limit_without_reserve" in (loop.root / "report.json").read_text()) == warned
    assert (f"**Warning: {NO_COST_RESERVE}.**" in (loop.root / "report.md").read_text()) == warned


# A worker a limit's stop ends mid-request: its node's measured workers price it.

#: The stop the real run this follows ended its rollouts with: a $1.20 limit, $0.55 of it
#: kept for the end-of-run scoring. It names the cost limit (``BudgetExhausted.limit``),
#: the ``ended_by`` the model client passes for a worker it ends mid-request.
STOP = "cost budget exhausted" + RESERVE_RETAINED


def _solve(worker: str, input_tokens: int, output_tokens: int, node: str = "solve") -> dict:
    """A receipt of ``node`` that measured these tokens ($2 and $10 a million)."""
    return {**_receipt(worker, input_tokens=input_tokens, output_tokens=output_tokens), "node_id": node}


def _cut(worker: str, node: str = "solve") -> dict:
    """A receipt of ``node`` that measured nothing: its first request was in flight."""
    return {"worker_id": worker, "node_id": node, "actual_route": ROUTE,
            "usage": {"status": "unavailable", "tokens": None}}


def test_a_worker_the_stop_ends_before_it_measured_anything_is_charged_its_nodes_costliest(tmp_path):
    """Its node's costliest measured worker prices it, never another node's; its tokens stay
    unknown, and the end-of-run scoring may go on."""
    budget = RunBudget.open(tmp_path, ResourceLimits(max_cost_usd=5.0, validation_reserve_usd=2.0))
    workers.account_usage(budget, _solve("solve-1", 100_000, 10_000), final=True)  # $0.30
    workers.account_usage(budget, _solve("solve-2", 100_000, 20_000), final=True)  # $0.40
    workers.account_usage(budget, _solve("build-1", 1_000_000, 100_000, node="build"), final=True)  # $3
    workers.account_usage(budget, _cut("solve-3"), final=True, ended_by="cost")
    entry = budget.snapshot()["workers"]["solve-3"]
    assert entry["estimated_cost_usd"] == pytest.approx(0.40) and entry["cost_basis"] == PEER_BASIS
    assert entry["tokens"] is None and entry["status"] == "unavailable"
    budget.checkpoint("final_validation")
    assert budget.snapshot()["estimated_cost_usd"] == pytest.approx(4.10)
    assert cost_estimates(budget.snapshot()) == [
        {"worker_id": "solve-3", "node_id": "solve", "basis": PEER_BASIS, "usd": pytest.approx(0.40)}]


def test_a_worker_the_stop_ends_after_measured_requests_is_charged_one_more_of_its_nodes_costliest(tmp_path):
    """What it measured, plus one request as costly as its node's costliest: the most a
    worker's priced total rose between two of its recordings. Another node's requests,
    however costly, do not count."""
    budget = RunBudget.open(tmp_path, ResourceLimits(max_cost_usd=5.0))
    workers.account_usage(budget, _solve("solve-1", 50_000, 10_000))  # its first request, $0.20
    workers.account_usage(budget, _solve("solve-1", 150_000, 20_000), final=True)  # $0.50: $0.30 more
    workers.account_usage(budget, _solve("build-1", 1_000_000, 100_000, node="build"), final=True)  # $3
    assert budget.snapshot()["workers"]["solve-1"]["largest_request_usd"] == pytest.approx(0.30)
    workers.account_usage(budget, _solve("solve-2", 25_000, 5_000))  # one $0.10 request, polled
    workers.account_usage(budget, _solve("solve-2", 25_000, 5_000), final=True, ended_by="cost")
    entry = budget.snapshot()["workers"]["solve-2"]
    assert entry["estimated_cost_usd"] == pytest.approx(0.40) and entry["cost_basis"] == PARTIAL_BASIS
    assert entry["tokens"] == 30_000 and entry["status"] == "measured"
    # A worker with no node has only its own requests to go by.
    workers.account_usage(budget, _solve("alone", 25_000, 5_000, node=""))
    workers.account_usage(budget, _solve("alone", 75_000, 10_000, node=""), final=True, ended_by="cost")
    assert budget.snapshot()["workers"]["alone"]["estimated_cost_usd"] == pytest.approx(0.25 + 0.15)


def test_a_worker_the_stop_ends_with_no_measured_worker_of_its_node_leaves_its_cost_unknown(tmp_path):
    """Nothing of its own node bounds it, so nothing prices it: the end-of-run scoring is
    refused as before, as "cost unavailable"."""
    budget = RunBudget.open(tmp_path, ResourceLimits(max_cost_usd=5.0, validation_reserve_usd=2.0))
    workers.account_usage(budget, _solve("build-1", 100_000, 10_000, node="build"), final=True)
    workers.account_usage(budget, _cut("solve-1"), final=True, ended_by="cost")
    workers.account_usage(budget, _cut("alone", node=""), final=True, ended_by="cost")
    entries = budget.snapshot()["workers"]
    for worker in ("solve-1", "alone"):
        assert entries[worker]["estimated_cost_usd"] is None and "cost_basis" not in entries[worker]
    with pytest.raises(BudgetExhausted, match="^cost unavailable"):
        budget.checkpoint("final_validation")
    assert cost_estimates(budget.snapshot()) == []


def _refusals(tmp_path: Path) -> dict[str, BudgetExhausted]:
    """Every refusal of the budget's that is not a limit reaching its line, as raised."""
    refused: dict[str, BudgetExhausted] = {}

    def catch(name: str, refuse) -> None:  # type: ignore[no-untyped-def]
        with pytest.raises(BudgetExhausted) as error:
            refuse()
        refused[name] = error.value

    cost = RunBudget.open(tmp_path / "cost", ResourceLimits(max_cost_usd=5.0))
    cost.record_usage("w", None, status="unavailable")
    catch("cost unavailable", cost.checkpoint)
    tokens = RunBudget.open(tmp_path / "tokens", ResourceLimits(max_tokens=1000))
    tokens.record_usage("w", None, status="unavailable")
    catch("token usage unavailable", tokens.checkpoint)
    telemetry = RunBudget.open(tmp_path / "telemetry", ResourceLimits(max_tokens=1000))
    catch("no token telemetry", lambda: telemetry.require_usage_capability(False))
    priced = RunBudget.open(tmp_path / "priced", ResourceLimits(max_cost_usd=5.0))
    catch("an unpriced route", lambda: priced.require_priced_route(
        {**ROUTE, "provider": "deepseek-official", "model": "deepseek-v4-pro"}))
    from refactory_dsh.budgets import _UnmeteredModel
    catch("a client without receipts", lambda: _UnmeteredModel(object(), priced).complete("hello"))
    return refused


def test_the_budgets_other_refusals_name_no_limit(tmp_path):
    """A refusal that is not a limit reaching its line names none, whatever it says."""
    refused = _refusals(tmp_path)
    assert sorted(refused) == ["a client without receipts", "an unpriced route", "cost unavailable",
                               "no token telemetry", "token usage unavailable"]
    assert {name: error.limit for name, error in refused.items()} == dict.fromkeys(refused)


def test_a_worker_ended_any_other_way_keeps_the_cost_it_measured(tmp_path):
    """Only a limit's own stop is estimated: a worker another refusal, or no stop, ended
    stays unknown when it measured nothing, and is charged what it measured otherwise."""
    for name, error in {"no stop": None, **_refusals(tmp_path / "refusals")}.items():
        budget = RunBudget.open(tmp_path / name, ResourceLimits(max_cost_usd=5.0))
        workers.account_usage(budget, _solve("solve-1", 100_000, 10_000), final=True)
        ended_by = getattr(error, "limit", None)
        workers.account_usage(budget, _cut("solve-2"), final=True, ended_by=ended_by)
        workers.account_usage(budget, _solve("solve-3", 25_000, 5_000), final=True, ended_by=ended_by)
        entries = budget.snapshot()["workers"]
        assert entries["solve-2"]["estimated_cost_usd"] is None, name
        assert entries["solve-3"]["estimated_cost_usd"] == pytest.approx(0.10), name
        assert not any("cost_basis" in entry for entry in entries.values()), name


@pytest.mark.parametrize("limits, usage, limit, reason", [
    ({"max_elapsed_s": 0.001}, {}, "time", "elapsed-time budget exhausted"),
    ({"max_elapsed_s": 10, "validation_reserve_s": 9.999}, {}, "time",
     "elapsed-time budget exhausted" + RESERVE_RETAINED),
    ({"max_tokens": 10}, {"tokens": 20}, "tokens", "token budget exhausted"),
    ({"max_tokens": 10, "validation_reserve_tokens": 5}, {"tokens": 6}, "tokens",
     "token budget exhausted" + RESERVE_RETAINED),
    ({"max_cost_usd": 1.0}, {"cost": 2.0}, "cost", "cost budget exhausted"),
    ({"max_cost_usd": 1.0, "validation_reserve_usd": 0.5}, {"cost": 0.6}, "cost",
     "cost budget exhausted" + RESERVE_RETAINED),
])
def test_each_limit_reaching_its_line_names_itself_on_its_stop(tmp_path, limits, usage, limit, reason):
    """The stop names its limit for code (``limit``, what an estimate keys off) and says
    its reason for people, built from the same constants the stop uses; the name survives
    a trip through pickle, as to a pool's process."""
    import pickle

    budget = RunBudget.open(tmp_path, ResourceLimits(**limits))
    if usage:
        budget.record_usage("w", usage.get("tokens", 1), estimated_cost_usd=usage.get("cost"))
    time.sleep(0.01)
    with pytest.raises(BudgetExhausted) as stopped:
        budget.checkpoint()
    assert (stopped.value.limit, str(stopped.value)) == (limit, reason)
    again = pickle.loads(pickle.dumps(stopped.value))
    assert (again.limit, str(again)) == (limit, reason)


def test_an_estimate_follows_the_stops_name_not_its_words(tmp_path, monkeypatch):
    """Reword the stop's reasons and the whole limit still cuts the rollouts running at it,
    and they are still estimated: nothing reads the reason to decide."""
    from refactory_dsh import budgets

    monkeypatch.setattr(budgets, "RESERVE_RETAINED", " (reworded: kept for the end)")
    monkeypatch.setattr(budgets, "RESERVE_SPENT", " (reworded: spent at the line)")
    rollouts = _Rollouts(monkeypatch)
    budget = RunBudget.open(tmp_path / "ledger", ResourceLimits(**SOFT))
    outcomes = _at_the_line(rollouts, budget, tmp_path / "run", CUT_AT_THE_LIMIT, ["f"])
    assert outcomes[CUT_AT_THE_LIMIT[0]] == "cost budget exhausted (reworded: spent at the line)"
    assert sorted((e["basis"], round(e["usd"], 6)) for e in cost_estimates(budget.snapshot())) == [
        (PARTIAL_BASIS, 0.65), (PEER_BASIS, 0.60)]


@pytest.mark.parametrize("limits", [ResourceLimits(), ResourceLimits(max_tokens=10_000_000)],
                         ids=["no limit", "a token limit"])
def test_without_a_cost_limit_a_stopped_worker_records_what_it_did_before(tmp_path, limits):
    budget = RunBudget.open(tmp_path, limits)
    workers.account_usage(budget, _solve("solve-1", 100_000, 10_000), final=True)
    workers.account_usage(budget, _cut("solve-2"), final=True, ended_by="tokens")
    workers.account_usage(budget, _solve("solve-3", 25_000, 5_000))
    workers.account_usage(budget, _solve("solve-3", 25_000, 5_000), final=True, ended_by="tokens")
    expected = {
        "solve-1": {"tokens": 110_000, "status": "measured", "estimated_cost_usd": None},
        "solve-2": {"tokens": None, "status": "unavailable", "estimated_cost_usd": None},
        "solve-3": {"tokens": 30_000, "status": "measured", "estimated_cost_usd": None},
    }
    if limits.max_tokens is not None:
        # The token limit's own estimate (test_budget_ended_workers.py), in tokens; never
        # in dollars.
        expected = {
            "solve-1": {**expected["solve-1"], "largest_request_tokens": 110_000},
            "solve-2": {"tokens": 110_000, "status": "estimated", "estimated_cost_usd": None,
                        "token_basis": PEER_BASIS},
            "solve-3": {"tokens": 140_000, "status": "estimated", "estimated_cost_usd": None,
                        "largest_request_tokens": 30_000, "token_basis": PARTIAL_BASIS},
        }
    assert budget.snapshot()["workers"] == expected
    assert cost_estimates(budget.snapshot()) == [] and reserve_spent_at_line(budget.snapshot()) is None


@pytest.mark.parametrize("limits", [ResourceLimits(), ResourceLimits(max_tokens=10_000_000),
                                    ResourceLimits(max_cost_usd=5.0, validation_reserve_usd=1.0)],
                         ids=["no limit", "a token limit", "a cost line never reached"])
def test_a_running_check_writes_what_a_start_check_writes_until_the_dollar_line(tmp_path, limits):
    """Without a cost limit, or below its line, the running check records the very ledger
    the start check does: no new bytes."""
    def ledger(name: str, running: bool) -> dict:
        budget = RunBudget.open(tmp_path / name, limits)
        workers.account_usage(budget, _solve("solve-1", 100_000, 10_000), final=True)
        budget.checkpoint(running=True) if running else budget.checkpoint()
        state = json.loads(budget.path.read_text())
        return {key: value for key, value in state.items()
                if key not in ("started_at", "_last_active", "elapsed_s")}

    assert ledger("start", False) == ledger("running", True)
    assert "past_line_usd" not in json.dumps(ledger("again", True))


# The dollar work line refuses starts and lets running calls finish on the reserve.

#: A $1.20 limit with $0.55 of it kept for the end-of-run scoring: the work line is $0.65.
SOFT = {"max_cost_usd": 1.2, "validation_reserve_usd": 0.55}


def test_a_running_check_goes_on_past_the_dollar_work_line_and_a_start_does_not(tmp_path):
    """Past the line a start is refused and the line is recorded as reached; a running
    call's check goes on until the whole limit, which cuts it."""
    budget = RunBudget.open(tmp_path, ResourceLimits(**SOFT))
    budget.record_usage("w", 1, estimated_cost_usd=0.70)
    budget.checkpoint(running=True)
    assert (budget.snapshot()["exhausted"], budget.snapshot()["reason"]) == (True, STOP)
    with pytest.raises(BudgetExhausted, match=f"^{STOP}$".replace("(", r"\(").replace(")", r"\)")):
        budget.checkpoint()
    budget.record_usage("w", 1, estimated_cost_usd=1.25)
    with pytest.raises(BudgetExhausted, match="^cost budget exhausted"):
        budget.checkpoint(running=True)


@pytest.mark.parametrize("limits, usage", [
    ({"max_elapsed_s": 10, "validation_reserve_s": 9.999}, {}),
    ({"max_tokens": 10, "validation_reserve_tokens": 5}, {"tokens": 6}),
    ({"max_elapsed_s": 10, "validation_reserve_s": 9.999, **SOFT}, {"cost": 0.70}),
    ({"max_tokens": 10, "validation_reserve_tokens": 5, **SOFT}, {"tokens": 6, "cost": 0.70}),
], ids=["time", "tokens", "time beside a cost line", "tokens beside a cost line"])
def test_the_time_and_token_reserves_still_cut_running_work(tmp_path, limits, usage):
    """Their lines cut a running call as before, also when the dollar line alone would let
    it go on."""
    budget = RunBudget.open(tmp_path, ResourceLimits(**limits))
    budget.record_usage("w", usage.get("tokens", 1), estimated_cost_usd=usage.get("cost"))
    time.sleep(0.01)
    with pytest.raises(BudgetExhausted, match="budget exhausted"):
        budget.checkpoint(running=True)


def test_what_running_work_spends_past_the_line_is_kept_worker_by_worker(tmp_path):
    """Of each rise of a worker's cost, the part beyond the $0.65 line is its own: the call
    that crosses it, and those that finish after, are told apart, and their parts add up to
    what the run spent beyond the line. The end-of-run scoring's spend is not counted, and
    without a reserve nothing is."""
    budget = RunBudget.open(tmp_path, ResourceLimits(**SOFT))
    workers.account_usage(budget, _solve("solve-1", 100_000, 20_000))  # $0.40
    workers.account_usage(budget, _solve("solve-2", 50_000, 10_000))  # $0.20, $0.60 in all
    assert reserve_spent_at_line(budget.snapshot()) is None
    workers.account_usage(budget, _solve("solve-3", 50_000, 10_000), final=True)  # crosses: $0.15 past
    workers.account_usage(budget, _solve("solve-1", 125_000, 25_000), final=True)  # $0.10 more, all past
    workers.account_usage(budget, _solve("solve-2", 75_000, 15_000), final=True)  # $0.10 more, all past
    spent = reserve_spent_at_line(budget.snapshot())
    assert spent is not None
    assert spent["usd"] == pytest.approx(1.00 - 0.65) and spent["reserve_usd"] == 0.55
    assert [(w["worker_id"], w["node_id"], round(w["usd"], 6)) for w in spent["workers"]] == [
        ("solve-1", "solve", 0.10), ("solve-2", "solve", 0.10), ("solve-3", "solve", 0.15)]
    budget.checkpoint("final_validation")
    workers.account_usage(budget, _solve("scoring", 25_000, 5_000, node="score"), final=True)
    assert reserve_spent_at_line(budget.snapshot())["usd"] == pytest.approx(0.35)

    none = RunBudget.open(tmp_path / "no-reserve", ResourceLimits(max_cost_usd=0.5))
    workers.account_usage(none, _solve("solve-1", 100_000, 20_000), final=True)
    assert "past_line_usd" not in none.snapshot()["workers"]["solve-1"]


@pytest.mark.parametrize("spent_usd, said", [(0.70, RESERVE_SPENT.format(spent=0.70, reserve=0.55)),
                                              (0.20, RESERVE_PART_SPENT.format(spent=0.20, reserve=0.55))],
                         ids=["the whole reserve", "part of it"])
def test_the_final_scorings_refusal_says_what_the_reserve_went_to(tmp_path, spent_usd, said):
    """Work running at the line spends the reserve, or part of it, and final validation then
    meets the whole limit: its refusal says where the reserve went, not "cost
    unavailable" and not a bare "cost budget exhausted"."""
    budget = RunBudget.open(tmp_path, ResourceLimits(**SOFT))
    budget.record_usage("work", 1, estimated_cost_usd=0.60)
    budget.record_usage("running", 1, estimated_cost_usd=0.05 + spent_usd)  # spent_usd past the line
    try:
        budget.checkpoint("final_validation")
    except BudgetExhausted:
        pass
    budget.record_usage("scoring", 1, estimated_cost_usd=0.40)  # the final scoring's own
    budget.record_usage("cut", None, status="unavailable")
    with pytest.raises(BudgetExhausted) as refused:
        budget.checkpoint("final_validation")
    assert (str(refused.value), refused.value.limit) == ("cost budget exhausted" + said, "cost")

    plain = RunBudget.open(tmp_path / "plain", ResourceLimits(**SOFT))
    plain.checkpoint("final_validation")
    plain.record_usage("scoring", 1, estimated_cost_usd=1.3)
    with pytest.raises(BudgetExhausted, match="^cost budget exhausted$"):
        plain.checkpoint()


@pytest.mark.parametrize("limits, costs, alone", [
    (SOFT, [0.70], True),
    ({**SOFT, "max_elapsed_s": 10, "validation_reserve_s": 9.999}, [0.70], False),
    (SOFT, [1.25], False),
    ({"max_cost_usd": 1.2}, [0.70], False),
    ({"max_cost_usd": 1.2}, [1.25], False),
    (SOFT, [0.70, None], False),
    (SOFT, [0.10, None], False),
    (SOFT, [0.10], False),
    ({}, [0.70], False),
], ids=["the line alone", "the line and the time line", "the whole limit", "no reserve, under the limit",
        "no reserve, at the limit", "the line and an unknown cost", "cost unavailable", "under the line",
        "no cost limit"])
def test_the_dollar_work_line_alone_is_what_the_last_check_found(tmp_path, limits, costs, alone):
    """``at_work_line``: the check found the priced total past the line, short of the whole
    limit, with no other limit reached and every cost known -- whether it was a start's
    check or a running call's. It is the run's too (``Run.at_work_line``), and only then is
    it written to the ledger."""
    from types import SimpleNamespace

    from refactory_dsh.outerloop import Run

    budget = RunBudget.open(tmp_path, ResourceLimits(**limits))
    for n, cost in enumerate(costs):
        budget.record_usage(f"w{n}", 1 if cost is not None else None, estimated_cost_usd=cost,
                            status="measured" if cost is not None else "unavailable")
    time.sleep(0.01)
    for running in (False, True):
        try:
            budget.checkpoint(running=running)
        except BudgetExhausted:
            pass
        assert budget.at_work_line() is alone, running
    assert Run(_loop=SimpleNamespace(budget=budget)).at_work_line() is alone
    assert ("at_work_line" in json.loads(budget.path.read_text())) is alone


def test_the_dollar_work_line_reads_false_once_running_work_reaches_the_whole_limit(tmp_path):
    """It follows the latest check, never the reason's words: running work that spends the
    reserve ends it, the stop then saying so, and final validation is never at it. A run
    without a budget is not either."""
    from types import SimpleNamespace

    from refactory_dsh.outerloop import Run

    budget = RunBudget.open(tmp_path, ResourceLimits(**SOFT))
    budget.record_usage("w", 1, estimated_cost_usd=0.70)
    budget.checkpoint(running=True)
    assert budget.at_work_line() and budget.snapshot()["reason"] == STOP
    budget.record_usage("w", 1, estimated_cost_usd=1.25)
    with pytest.raises(BudgetExhausted) as cut:
        budget.checkpoint(running=True)
    assert str(cut.value) == "cost budget exhausted" + RESERVE_SPENT.format(spent=0.60)
    assert not budget.at_work_line()

    scoring = RunBudget.open(tmp_path / "scoring", ResourceLimits(**SOFT))
    scoring.record_usage("w", 1, estimated_cost_usd=0.70)
    scoring.checkpoint("final_validation")
    assert not scoring.at_work_line()
    assert Run(_loop=SimpleNamespace(budget=None)).at_work_line() is False


def _measure(client: DshModelClient, given: int, written: int) -> None:  # type: ignore[no-untyped-def]
    """``client``'s receipt measures these tokens on the route (nothing when ``given`` is 0)."""
    if not given:
        return
    usage = {"status": "measured", "tokens": given + written, "calls": 1, "input_tokens": given,
             "output_tokens": written, "cache_write_tokens": 0, "cache_read_tokens": 0}
    receipt = json.loads(client._worker_receipt.read_text())
    receipt.update(actual_route=dict(ROUTE), usage=usage, session_usage=usage)
    client._worker_receipt.write_text(json.dumps(receipt))


_WRITER = """import json, sys, time
receipt, *steps = sys.argv[1:]
for pause, given, written in zip(steps[::3], steps[1::3], steps[2::3]):
    time.sleep(float(pause))
    record = json.load(open(receipt))
    usage = {"status": "measured", "tokens": int(given) + int(written), "calls": 1, "input_tokens": int(given),
             "output_tokens": int(written), "cache_write_tokens": 0, "cache_read_tokens": 0}
    record.update(actual_route=%r, usage=usage, session_usage=usage)
    json.dump(record, open(receipt + ".tmp", "w")); __import__("os").replace(receipt + ".tmp", receipt)
time.sleep(0.3)
print("answer")
""" % ROUTE


@pytest.mark.parametrize("limits, steps, outcome", [
    (SOFT, ["0.3", "175000", "35000", "0.4", "200000", "40000"], "answer"),  # $0.70, then $0.80
    (SOFT, ["0.3", "325000", "65000"],  # $1.30: the whole limit, $0.65 past the line
     "cost budget exhausted" + RESERVE_SPENT.format(spent=0.65)),
    ({"max_tokens": 100_000, "validation_reserve_tokens": 50_000}, ["0.3", "50000", "10000"],
     "token budget exhausted" + RESERVE_RETAINED),
], ids=["past the dollar line", "at the whole limit", "past the token line"])
def test_the_model_clients_poll_lets_a_call_finish_only_past_the_dollar_line(tmp_path, limits, steps, outcome):
    """The real poll of a running completion (a process writing its receipt as DSH's
    observer does): past the dollar work line it goes on, and the call is measured in full,
    the part past the line recorded; the whole limit cuts it, and so does a token line."""
    budget = RunBudget.open(tmp_path / "ledger", ResourceLimits(**limits))
    client = DshModelClient(provider="anthropic", model="claude-sonnet-5-5").for_node("solve").with_budget(budget)
    client._worker_receipt = workers.begin(tmp_path / "run", client.route(), node="solve")
    command = [sys.executable, "-c", _WRITER, str(client._worker_receipt), *steps]
    try:
        result = client._run_completion(command, tmp_path / "run").stdout.strip()
    except BudgetExhausted as error:
        result = str(error)
    assert result == outcome
    if outcome == "answer":
        client._checkpoint(final=True, running=True)
        entry = budget.snapshot()["workers"][client._worker_receipt.stem]
        assert entry["estimated_cost_usd"] == pytest.approx(0.80)
        assert entry["past_line_usd"] == pytest.approx(0.15)


class _Rollouts:
    """``DshModelClient._complete`` as scripted ``solve`` rollouts, by prompt:
    "answer:<input>:<output>" measures those tokens and answers; "run:<name>:<input>:<output>:
    <input>:<output>" measures the first pair, polls as the client does while a call runs
    (``_checkpoint(running=True)``, whose real poll the test above runs) until ``finish(name)``,
    then measures the second pair, its total, and answers. The poll raises when a stop cuts it."""

    def __init__(self, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        self.running = threading.Semaphore(0)
        self.released: dict[str, threading.Event] = {}
        rollouts = self

        def complete(self, prompt, *, system="", workdir=None, target_workdir=None):  # type: ignore[no-untyped-def]
            how, *rest = prompt.split(":")
            if how == "answer":
                _measure(self, int(rest[0]), int(rest[1]))
                return "answer"
            name, given, written, total_given, total_written = rest
            _measure(self, int(given), int(written))
            self._checkpoint(running=True)
            rollouts.running.release()
            deadline = time.monotonic() + 30
            while not rollouts.released.setdefault(name, threading.Event()).is_set():
                assert time.monotonic() < deadline, f"rollout {name} was neither cut nor finished"
                self._checkpoint(running=True)
                time.sleep(0.01)
            _measure(self, int(total_given), int(total_written))
            return "answer"

        monkeypatch.setattr(DshModelClient, "_complete", complete)

    def finish(self, *names: str) -> None:
        for name in names:
            self.released.setdefault(name, threading.Event()).set()


def _solve_call(budget: RunBudget, workdir: Path, prompt: str) -> str:
    """A ``solve`` call's answer, or the stop that refused or cut it."""
    client = DshModelClient(provider="anthropic", model="claude-sonnet-5-5").for_node("solve")
    try:
        return client.with_tool_policy("none").with_budget(budget).complete(prompt, workdir=workdir)
    except BudgetExhausted as error:
        return str(error)


def _at_the_line(rollouts: _Rollouts, budget: RunBudget, workdir: Path, running: list[str],
                 finished: list[str]) -> dict[str, str]:
    """The ``running`` rollouts start; once each runs, three $0.20 answers follow, the last
    crossing the $0.65 work line with the running ones' measured spend, and a fourth start
    after them; then the ``finished`` ones are let finish. What each call came to."""
    outcomes: dict[str, str] = {}

    def roll(prompt: str) -> None:
        outcomes[prompt] = _solve_call(budget, workdir, prompt)

    threads = [threading.Thread(target=roll, args=(prompt,)) for prompt in running]
    for thread in threads:
        thread.start()
    for _ in running:
        assert rollouts.running.acquire(timeout=30)
    outcomes["answers"] = ",".join(_solve_call(budget, workdir, "answer:50000:10000") for _ in range(3))
    outcomes["a start past the line"] = _solve_call(budget, workdir, "answer:50000:10000")
    rollouts.finish(*finished)
    for thread in threads:
        thread.join(timeout=60)
    return outcomes


#: Two rollouts running at the line, one before any request of it was measured and one after
#: a $0.10 request; each finishes at $0.20.
FINISHING = ["run:c:0:0:50000:10000", "run:d:25000:5000:50000:10000"]
#: The same two, never let finish, and a third ($0.05 so far) that finishes at $0.60 and takes
#: the run past the whole $1.20 limit.
CUT_AT_THE_LIMIT = ["run:c:0:0:0:0", "run:d:25000:5000:0:0", "run:f:12500:2500:150000:30000"]


def test_rollouts_running_at_the_work_line_finish_on_the_reserve(tmp_path, monkeypatch):
    """The real run this follows, at the model client: the answer that crosses the line keeps
    it, the next start is refused with the reserve retained, and the rollouts running at the
    line finish and are measured in full, each one's spend past the line recorded. Nothing
    is estimated, and final validation goes on."""
    rollouts = _Rollouts(monkeypatch)
    budget = RunBudget.open(tmp_path / "ledger", ResourceLimits(**SOFT))
    outcomes = _at_the_line(rollouts, budget, tmp_path / "run", FINISHING, ["c", "d"])
    assert outcomes == {"answers": "answer,answer,answer", "a start past the line": STOP,
                        **{prompt: "answer" for prompt in FINISHING}}
    assert cost_estimates(budget.snapshot()) == []
    spent = reserve_spent_at_line(budget.snapshot())
    assert spent["usd"] == pytest.approx(1.00 - 0.65)
    assert sorted(round(w["usd"], 6) for w in spent["workers"]) == [0.05, 0.10, 0.20]
    budget.checkpoint("final_validation")
    assert budget.snapshot()["estimated_cost_usd"] == pytest.approx(1.00)


def test_rollouts_running_when_the_whole_limit_is_reached_are_cut_and_estimated(tmp_path, monkeypatch):
    """A rollout running at the line finishes past the whole limit: its answer is refused
    there, and the rollouts still running are cut and estimated from their node (the
    costliest worker for the one that measured nothing, its $0.10 plus the costliest request
    for the other). Each stop past the whole limit says the reserve went to work running at
    the line, with what was spent there when it stopped (the estimates of the cut ones come
    in as they end), and final validation is then refused, saying where the reserve went."""
    rollouts = _Rollouts(monkeypatch)
    budget = RunBudget.open(tmp_path / "ledger", ResourceLimits(**SOFT))
    outcomes = _at_the_line(rollouts, budget, tmp_path / "run", CUT_AT_THE_LIMIT, ["f"])
    spent_wording = "cost budget exhausted" + RESERVE_SPENT.split("$")[0] + "$"
    assert {key: outcomes.pop(key) for key in ("answers", "a start past the line")} == {
        "answers": "answer,answer,answer", "a start past the line": STOP}
    assert sorted(outcomes) == sorted(CUT_AT_THE_LIMIT)
    assert all(said.startswith(spent_wording) for said in outcomes.values()), outcomes
    assert sorted((e["basis"], round(e["usd"], 6)) for e in cost_estimates(budget.snapshot())) == [
        (PARTIAL_BASIS, 0.65), (PEER_BASIS, 0.60)]
    with pytest.raises(BudgetExhausted) as refused:
        budget.checkpoint("final_validation")
    assert str(refused.value) == "cost budget exhausted" + RESERVE_SPENT.format(spent=2.45 - 0.65, reserve=0.55)


def test_an_answer_at_the_work_line_is_kept_and_the_next_call_refused(tmp_path, monkeypatch):
    """The call whose answer takes the run past the line keeps it (the check after an answer
    is a running one); the next call is refused before it starts, with no receipt."""
    rollouts = _Rollouts(monkeypatch)
    budget = RunBudget.open(tmp_path / "ledger", ResourceLimits(**SOFT))
    assert _solve_call(budget, tmp_path / "run", "answer:175000:35000") == "answer"  # $0.70
    assert _solve_call(budget, tmp_path / "run", "answer:50000:10000") == STOP
    (receipt,) = (tmp_path / "run" / ".refactory" / "workers").glob("*.json")
    assert json.loads(receipt.read_text())["state"] == "completed"
    assert reserve_spent_at_line(budget.snapshot())["usd"] == pytest.approx(0.05)
    del rollouts


# A call refactory cancels, or its own time cuts, mid-request is estimated, never "measured".


def _ending(monkeypatch, ending: BaseException) -> None:  # type: ignore[no-untyped-def]
    """``DshModelClient._complete`` as scripted ``solve`` calls, by prompt:
    "answer:<input>:<output>" measures those tokens and answers; "end:<input>:<output>:
    <input>:<output>" measures the first pair, polls as a running call does, measures the
    second, its total, polls again, and is then ended by ``ending`` with a request in flight:
    refactory's own cancel (``with_cancellation``), a person's Ctrl-C, its own timeout or
    wall, the harness backstop, or a failure."""
    def complete(self, prompt, *, system="", workdir=None, target_workdir=None):  # type: ignore[no-untyped-def]
        how, *tokens = prompt.split(":")
        _measure(self, int(tokens[0]), int(tokens[1]))
        if how == "answer":
            return "answer"
        self._checkpoint(running=True)
        _measure(self, int(tokens[2]), int(tokens[3]))
        self._checkpoint(running=True)
        raise ending

    monkeypatch.setattr(DshModelClient, "_complete", complete)


def _ended(budget: RunBudget, workdir: Path, prompt: str) -> str:
    """A ``solve`` call's answer, or the name of what ended it."""
    client = DshModelClient(provider="anthropic", model="claude-sonnet-5-5").for_node("solve")
    try:
        return client.with_tool_policy("none").with_budget(budget).complete(prompt, workdir=workdir)
    except BaseException as error:  # noqa: BLE001 - Ctrl-C included
        return type(error).__name__


ESTIMATED = ((0.70, PARTIAL_BASIS), (0.40, PEER_BASIS))
MEASURED = ((0.30, None), (None, None))


@pytest.mark.parametrize("ending, state, charged_as", [
    (CancelledError("model completion cancelled; not retried"), "cancelled", ESTIMATED),
    (KeyboardInterrupt(), "cancelled", ESTIMATED),
    (CompletionTimeout("model completion timed out after 600s; requested runtime shutdown"),
     "timed_out", ESTIMATED),
    (DeclaredTimeout(f"{DECLARED_TIMEOUT_TEXT} (1800s) after 1800s; requested runtime shutdown"),
     "timed_out", ESTIMATED),
    (HarnessBackstop("model session reached the harness backstop after 3600s"), "harness_backstop",
     ESTIMATED),
    (RuntimeError("the provider failed"), "failed", MEASURED),
    (RuntimeError("the provider's gateway timed out"), "timed_out", MEASURED),
], ids=["refactory's cancel", "Ctrl-C", "its timeout", "its node's wall", "the harness backstop",
        "a failure", "a failure that says timed out"])
def test_a_call_cut_short_mid_request_is_estimated_never_measured(tmp_path, monkeypatch, ending, state,
                                                                  charged_as):
    """cap6's build 9: a call refactory cancels in flight, or its own timeout, its node's wall
    (a team build's) or the harness backstop ends, has a receipt that misses the request in
    flight. It is charged what it measured ($0.30, its costliest request $0.20) plus one
    request as costly as its node's costliest ($0.40), or, having measured nothing, its
    node's costliest worker, each with its basis -- never the partial cost as measured. A
    call that failed on its own keeps what it measured, also when its words say it timed
    out: the error's type says what ended it, not its message."""
    partial, nothing = charged_as
    _ending(monkeypatch, ending)
    budget = RunBudget.open(tmp_path / "ledger", ResourceLimits(max_cost_usd=5.0))
    run = tmp_path / "run"
    assert _ended(budget, run, "answer:100000:20000") == "answer"  # $0.40, one request
    assert _ended(budget, run, "end:25000:5000:75000:15000") == type(ending).__name__  # $0.10, then $0.30
    assert _ended(budget, run, "end:0:0:0:0") == type(ending).__name__  # nothing measured
    entries = {entry["tokens"]: entry for entry in budget.snapshot()["workers"].values()}

    def charged(entry: dict) -> tuple:
        cost = entry["estimated_cost_usd"]
        return (None if cost is None else round(cost, 6), entry.get("cost_basis"))

    assert (charged(entries[90_000]), charged(entries[None])) == (partial, nothing)
    assert entries[90_000]["status"] == "measured", "its tokens stay as measured"
    states = sorted(json.loads(path.read_text())["state"]
                    for path in (run / ".refactory" / "workers").glob("*.json"))
    assert states == sorted(["completed", state, state])
    listed = sorted(e["basis"] for e in cost_estimates(budget.snapshot()))
    assert listed == sorted(basis for _, basis in (partial, nothing) if basis)


def test_a_call_cancelled_with_nothing_of_its_node_to_bound_it_keeps_its_measured_cost_marked(
        tmp_path, monkeypatch):
    """A fork ends its sibling branches as routine work. Cancelled before a request of its
    own finished (its receipt measured nothing), or having measured $0, with no measured
    request of its node (another node's never counts), a worker keeps $0, marked as possibly
    short by the request in flight (``CANCELLED_UNBOUNDED``), as a token-limited ledger keeps
    its measured tokens: the run goes on to its end-of-run scoring, nothing lists it as an
    estimate, and the report says the dollar total may be low. The cost stop's own cut with
    nothing to bound it is still unknown, and the end-of-run scoring is refused as "cost
    unavailable"."""
    _ending(monkeypatch, CancelledError("model completion cancelled; not retried"))
    budget = RunBudget.open(tmp_path / "ledger", ResourceLimits(max_cost_usd=5.0, validation_reserve_usd=1.0))
    workers.account_usage(budget, _solve("build-1", 100_000, 10_000, node="build"), final=True)
    assert _ended(budget, tmp_path / "run", "end:0:0:0:0") == "CancelledError"
    workers.account_usage(budget, _solve("zero", 0, 0, node="score"), final=True, ended_by="cancelled")
    entries = budget.snapshot()["workers"]
    cut = [entry for worker, entry in entries.items() if worker != "build-1"]
    assert len(cut) == 2
    assert all((entry["estimated_cost_usd"], entry["cost_basis"]) == (0.0, CANCELLED_UNBOUNDED)
               for entry in cut)
    budget.checkpoint()
    budget.checkpoint("final_validation")
    assert cost_estimates(budget.snapshot()) == []
    assert _undercount_lines(budget.snapshot()) == [
        "2 worker(s) were cancelled mid-request with nothing to estimate from; the dollar total "
        "may be low by up to one in-flight request per worker.", ""]
    workers.account_usage(budget, _solve("stopped", 0, 0, node="score"), final=True, ended_by="cost")
    stopped = budget.snapshot()["workers"]["stopped"]
    assert stopped["estimated_cost_usd"] is None and "cost_basis" not in stopped
    with pytest.raises(BudgetExhausted, match="^cost unavailable"):
        budget.checkpoint("final_validation")


def test_under_both_limits_a_cancel_keeps_its_partial_tokens_and_cost_and_one_line_says_so(tmp_path):
    """Under a token and a cost limit, a cancel with nothing to estimate from keeps both what
    it measured, each marked, and one line of the report says both. A cancel its node's
    measured workers bound is estimated and marks nothing, so the report has no line."""
    budget = RunBudget.open(tmp_path, ResourceLimits(max_tokens=10_000_000, max_cost_usd=5.0))
    workers.account_usage(budget, _solve("build-1", 100_000, 10_000, node="build"), final=True)
    assert _undercount_lines(budget.snapshot()) == []
    workers.account_usage(budget, _solve("solve-1", 0, 0), final=True, ended_by="cancelled")
    entry = budget.snapshot()["workers"]["solve-1"]
    assert (entry["tokens"], entry["token_basis"], entry["estimated_cost_usd"], entry["cost_basis"]) == (
        0, CANCELLED_UNBOUNDED, 0.0, CANCELLED_UNBOUNDED)
    budget.checkpoint()
    assert _undercount_lines(budget.snapshot()) == [
        "1 worker(s) were cancelled mid-request with nothing to estimate from; their tokens may be "
        "undercounted, and the dollar total may be low by up to one in-flight request per worker.", ""]
    bounded = RunBudget.open(tmp_path / "bounded", ResourceLimits(max_tokens=10_000_000, max_cost_usd=5.0))
    workers.account_usage(bounded, _solve("solve-1", 100_000, 10_000), final=True)
    workers.account_usage(bounded, _solve("solve-2", 0, 0), final=True, ended_by="cancelled")
    assert bounded.snapshot()["workers"]["solve-2"]["cost_basis"] == PARTIAL_BASIS
    assert _undercount_lines(bounded.snapshot()) == []


# A worker whose DSH failed to start made no request: $0, not an unknown cost.


def _fails_to_start(monkeypatch, seen: str) -> None:  # type: ignore[no-untyped-def]
    """``DshModelClient._run_completion`` as a DSH that exits saying it failed to start
    (``STARTUP_FAILED_LINE``). ``seen``: what its receipt shows besides -- nothing, the
    route the worker observer records at a session's first request (``route``), or a
    session a client retry ran before (``retry``)."""
    def run(self, cmd, run_dir, stop_at=None, budget_s=None, task=None, target_workdir=None):  # type: ignore[no-untyped-def]
        receipt = json.loads(self._worker_receipt.read_text())
        if seen == "route":
            receipt["actual_route"] = ROUTE
        elif seen == "retry":
            receipt["earlier_sessions"] = [{"usage": {"status": "measured", "tokens": 1000}}]
        self._worker_receipt.write_text(json.dumps(receipt))
        return subprocess.CompletedProcess(cmd, 1, "", STARTUP_FAILED_LINE + "1 required plugin did not activate\n")

    monkeypatch.setattr(DshModelClient, "_run_completion", run)


def _start(budget: RunBudget, workdir: Path) -> dict:
    """The ledger entry of a ``solve`` call whose DSH failed to start, once it has failed."""
    client = DshModelClient(provider="anthropic", model="claude-sonnet-5-5", attempts=1).for_node("solve")
    with pytest.raises(CompletionFailed, match="dsh: startup failed"):
        client.with_tool_policy("none").with_budget(budget).complete("task", workdir=workdir)
    worker = json.loads(next((workdir / ".refactory" / "workers").glob("*.json")).read_text())["worker_id"]
    return budget.snapshot()["workers"][worker]


def test_a_worker_whose_dsh_failed_to_start_costs_nothing_and_the_run_goes_on(tmp_path, monkeypatch):
    """#1086's guard, under a cost limit: DSH said it failed to start and the receipt shows
    no request (no route, no session of an earlier client retry), so the worker costs $0 on
    its basis, rather than an unknown that stops a cost-limited run; nothing lists it as an
    estimate or marks it as short."""
    _fails_to_start(monkeypatch, "")
    budget = RunBudget.open(tmp_path / "ledger", ResourceLimits(max_cost_usd=5.0, validation_reserve_usd=1.0))
    workers.account_usage(budget, _solve("solve-1", 100_000, 10_000), final=True)  # $0.30
    entry = _start(budget, tmp_path / "run")
    assert (entry["estimated_cost_usd"], entry["cost_basis"]) == (0.0, STARTUP_BASIS)
    assert budget.snapshot()["estimated_cost_usd"] == pytest.approx(0.30)
    budget.checkpoint()
    budget.checkpoint("final_validation")
    assert cost_estimates(budget.snapshot()) == [] and _undercount_lines(budget.snapshot()) == []


@pytest.mark.parametrize("seen", ["route", "retry"], ids=["after a request", "after a retry's session"])
def test_a_start_that_failed_after_a_request_is_unknown_and_stops_a_cost_limited_run(tmp_path, monkeypatch,
                                                                                     seen):
    """The startup line, but the receipt shows a request was made (the route, or a session of
    an earlier client retry): what it spent is not known, and a failure is not a cut, so
    nothing estimates it. Its cost is unknown, as before, and the run stops as "cost
    unavailable"."""
    _fails_to_start(monkeypatch, seen)
    budget = RunBudget.open(tmp_path / "ledger", ResourceLimits(max_cost_usd=5.0, validation_reserve_usd=1.0))
    workers.account_usage(budget, _solve("solve-1", 100_000, 10_000), final=True)
    entry = _start(budget, tmp_path / "run")
    assert entry["estimated_cost_usd"] is None and "cost_basis" not in entry
    with pytest.raises(BudgetExhausted, match="^cost unavailable"):
        budget.checkpoint()


@pytest.mark.parametrize("marks, said", [
    ({"a": ("token_basis",)}, "their tokens may be undercounted"),
    ({"a": ("cost_basis",), "b": ("cost_basis",)},
     "the dollar total may be low by up to one in-flight request per worker"),
    ({"a": ("token_basis", "cost_basis")},
     "their tokens may be undercounted, and the dollar total may be low by up to one in-flight "
     "request per worker"),
    ({"a": ("token_basis", "cost_basis"), "b": ("cost_basis",)},
     "the tokens of 1 may be undercounted, and the dollar total may be low by up to one in-flight "
     "request for each of 2"),
], ids=["tokens, as before", "cost", "both, the same workers", "both, other workers"])
def test_one_report_line_says_what_cancels_left_short(marks, said):
    """The report's line counts the marked workers once and says what each kind of mark
    leaves short; with only token marks it is the line it always was."""
    snapshot = {"workers": {worker: {basis: CANCELLED_UNBOUNDED for basis in bases}
                            for worker, bases in marks.items()}}
    assert _undercount_lines(snapshot) == [
        f"{len(marks)} worker(s) were cancelled mid-request with nothing to estimate from; {said}.", ""]


def _during_level_7(monkeypatch, running: list[str], finished: list[str]) -> None:  # type: ignore[no-untyped-def]
    """When the candidate at level 7 has trained, the scripted rollouts run at the work line."""
    from refactory_dsh.loop import Loop
    from test_val_gate import _level

    rollouts = _Rollouts(monkeypatch)
    original = Loop._measure

    def measure(self, candidate, workdir, part, **kwargs):  # type: ignore[no-untyped-def]
        result = original(self, candidate, workdir, part, **kwargs)
        if part == "train" and _level(candidate) == 7:
            _at_the_line(rollouts, self.budget, workdir.parent / "rollouts", running, finished)
        return result

    monkeypatch.setattr(Loop, "_measure", measure)


def test_a_search_whose_rollouts_finish_on_the_reserve_scores_the_winner(tmp_path, monkeypatch, no_smoke):
    """The real run this follows, as a search: the rollouts running at the line finish, the
    end-of-run scoring gives the winner its test score, and the report says what the
    reserve paid for, call by call, to size it by."""
    from refactory_dsh.budgets import LEDGER
    from refactory_dsh.loop import Loop
    from test_val_gate import _gated

    monkeypatch.setattr(Loop, "_seed_population", lambda self, seed: None)
    _during_level_7(monkeypatch, FINISHING, ["c", "d"])
    # The toy's scoring calls no model, so the line does not refuse it: the next round's
    # start (a check of work that can spend) is what meets the line.
    loop, _, report = _gated(tmp_path, monkeypatch, [[(5, 7)], [(7, 8)], []], epochs=3, **SOFT)
    assert report["bound"] == STOP
    assert report["strategy_report"]["test_eval"] == "done", report["strategy_report"]
    assert report["holdout"].get("test") is not None, report["holdout"]
    assert "cost_estimates" not in report
    spent = report["reserve_spent_at_line"]
    assert spent["usd"] == pytest.approx(0.35) and len(spent["workers"]) == 3
    assert json.loads((loop.root / "report.json").read_text())["reserve_spent_at_line"] == spent
    written = (loop.root / "report.md").read_text()
    assert f"finished on the reserve: ${spent['usd']:.4f} of the $0.55 reserve" in written
    assert all(f"`{w['worker_id']}` (solve): ${w['usd']:.4f}" in written for w in spent["workers"])
    assert RunBudget.from_path(loop.root / LEDGER).snapshot()["estimated_cost_usd"] == pytest.approx(1.00)


def test_a_search_whose_running_work_spent_the_reserve_says_so_when_scoring_is_refused(
        tmp_path, monkeypatch, no_smoke):
    """Work running at the line takes the run past the whole limit: the rollouts still running
    are cut and estimated, and the end-of-run scoring of a mode that calls a model is refused
    with a reason that says the reserve went to that work. The report lists the estimates
    and the reserve's use."""
    from refactory_dsh.loop import Loop
    from test_val_gate import _gated

    monkeypatch.setattr(Loop, "_seed_population", lambda self, seed: None)
    _calling_a_model(monkeypatch)
    _during_level_7(monkeypatch, CUT_AT_THE_LIMIT, ["f"])
    loop, _, report = _gated(tmp_path, monkeypatch, [[(5, 7)], [(7, 8)]], epochs=2, **SOFT)
    said = RESERVE_SPENT.format(spent=2.45 - 0.65, reserve=0.55)
    # The search stopped at the line; the refused scoring's reason is the last bound.
    assert report["bound"] == "cost budget exhausted" + said
    final = report["strategy_report"]
    assert final["test_eval"] != "done", final
    assert said in final["test_eval_reason"], final
    assert "cost unavailable" not in final["test_eval_reason"]
    assert sorted(e["basis"] for e in report["cost_estimates"]) == [PARTIAL_BASIS, PEER_BASIS]
    assert report["reserve_spent_at_line"]["usd"] == pytest.approx(2.45 - 0.65)
    written = (loop.root / "report.md").read_text()
    assert "The cost of 2 worker(s) is an estimate" in written
    assert said.strip() in written, "report.md says where the reserve went"


def test_over_the_whole_limit_a_scoring_that_calls_no_model_completes_and_a_model_call_is_refused(
        tmp_path, monkeypatch, no_smoke):
    """The real run this follows: work running at the line took the run past its whole
    limit, the cut rollouts were charged estimates, and the winner's test scoring -- a
    sealed program run, no model -- was refused, so the run ended without a test score.
    Only a model call costs dollars: over the limit the toy's scoring (no node of it calls
    a model) runs through the loop and the walker to its end, the winner gets its test
    score and its holdout audit, and the reason the search stopped is still the limit's.
    A model call is still refused, before it starts."""
    from refactory_dsh.budgets import LEDGER
    from refactory_dsh.loop import Loop
    from test_val_gate import _gated

    monkeypatch.setattr(Loop, "_seed_population", lambda self, seed: None)
    _during_level_7(monkeypatch, CUT_AT_THE_LIMIT, ["f"])
    # A third epoch: the loop's own check before it (as a model proposer's next call would)
    # ends the search on the limit; the toy's scoring stops nothing.
    loop, _, report = _gated(tmp_path, monkeypatch, [[(5, 7)], [(7, 8)], []], epochs=3,
                             **SOFT)
    budget = RunBudget.from_path(loop.root / LEDGER)
    assert budget.snapshot()["estimated_cost_usd"] > SOFT["max_cost_usd"], "over the limit"
    final = report["strategy_report"]
    assert final["test_eval"] == "done", final
    assert final.get("best_test") is not None and report["holdout"].get("test") is not None
    assert str(report["bound"]).startswith("cost budget exhausted")
    assert sorted(e["basis"] for e in report["cost_estimates"]) == [PARTIAL_BASIS, PEER_BASIS]
    assert _solve_call(budget, tmp_path / "after", "answer:1000:100").startswith(
        "cost budget exhausted"), "a model call is refused before it starts"
    assert not list((tmp_path / "after").glob(".refactory/workers/*.json")), "no receipt"


# A graph with no agent node may still score by asking a model: a Task scorer that asks a
# judge (`pairwise_judge.judge_scorer`), which builds its own client in the walker's process.
# The search counts such a graph as one that calls no model (`Loop._spends`), so the judge's
# own client must check the run's limits before each call.

class _Asked(tasks.Dataset):
    inputs = ("question",)

    def __init__(self) -> None:
        self.rows = [{"id": f"q{n}", "question": "Greet the reader.", "baseline": "hi"}
                     for n in (1, 2)]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:  # type: ignore[type-arg]
        return self.rows[index]


class _JudgedTask(tasks.Task):
    """Each item scored by the pairwise judge on its default client (`DshModelClient()`)."""

    name = "judged_by_a_model"

    def __init__(self) -> None:
        from refactory_dsh.pairwise_judge import judge_scorer

        super().__init__(_Asked(), scorer=judge_scorer("Prefer a warm greeting.", reference="baseline"))


def _judged_graph(parallelism: int) -> "nn.Graph":
    graph = nn.Graph()
    graph.add(nn.Node("data", "data", subgraph_entry="work", subgraph_exit="work",
                      writes=("current_item.json",), produces=("item_scores",),
                      task_ref=_JudgedTask.name, parallelism=parallelism))
    graph.add(nn.Node("work", "op", call="loop_ops:record_item", reads=("current_item.json",),
                      writes=("seen.json",), produces=("seen",)))
    return graph


def _judge_calls(monkeypatch) -> list[str]:  # type: ignore[no-untyped-def]
    """Every judge call that reached its provider: each measures $0.003 (1,000 tokens in, 100
    out) on the route, and answers a tie."""
    from refactory_dsh.task import register_task

    register_task(_JudgedTask.name, _JudgedTask)
    monkeypatch.setenv("REFACTORY_MODEL_PROVIDER", ROUTE["provider"])
    monkeypatch.setenv("REFACTORY_MODEL_ID", ROUTE["model"])
    monkeypatch.delenv("REFACTORY_WORKER_CONTEXT", raising=False)
    monkeypatch.delenv("REFACTORY_BUDGET_LEDGER", raising=False)
    calls: list[str] = []

    def complete(self, prompt, *, system="", workdir=None, target_workdir=None):  # type: ignore[no-untyped-def]
        calls.append(self._node_id)
        _measure(self, 1000, 100)
        return '{"winner": "tie"}'

    monkeypatch.setattr(DshModelClient, "_complete", complete)
    return calls


@pytest.mark.parametrize("parallelism", [1, 2], ids=["in turn", "in parallel"])
def test_a_judge_a_scorer_builds_is_charged_to_the_run_and_refused_at_its_line(
        tmp_path, monkeypatch, parallelism):
    """The judge scorer's own client, built in the walker's process with no ledger in its
    environment, was the run's to no one: its calls were never checked or charged, so past
    the dollar line, and past the whole limit, they went on. Every client the run's code
    builds during a walk is bound to the walk's ledger (`budgets.charging`), on the walker's
    thread and on the threads a data pass starts: below the line each call is charged to
    the run, and at the line the first is refused before it reaches the provider."""
    from refactory_dsh.nn.executor import execute

    calls = _judge_calls(monkeypatch)
    budget = RunBudget.open(tmp_path / "ledger", ResourceLimits(**SOFT))
    result = execute(_judged_graph(parallelism), tmp_path / "below", shared_budget=budget)
    assert result.exit_ok, result.error
    judged = {worker: entry for worker, entry in budget.snapshot()["workers"].items()
              if budget.snapshot()["node_workers"].get(worker) == "judge"}
    assert len(calls) == 4 and len(judged) == 4, "each item's two calls, charged to the run"
    assert sum(entry["estimated_cost_usd"] for entry in judged.values()) == pytest.approx(0.012)

    calls.clear()
    budget.record_usage("earlier", 1, estimated_cost_usd=0.70)  # past the $0.65 line
    spent = budget.snapshot()["estimated_cost_usd"]
    with pytest.raises(BudgetExhausted) as stopped:  # a budget stop ends the walk, as ever
        execute(_judged_graph(parallelism), tmp_path / "at-the-line", shared_budget=budget)
    assert str(stopped.value) == STOP
    assert calls == [], "no judge call reached its provider past the line"
    assert budget.snapshot()["estimated_cost_usd"] == pytest.approx(spent)
