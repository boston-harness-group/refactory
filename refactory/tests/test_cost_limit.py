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


# The search setting: ``max_cost_usd`` in a profile, as ``max_tokens`` is.

def test_a_search_stops_when_its_cost_limit_is_spent(tmp_path, monkeypatch):
    from refactory_dsh.budgets import LEDGER
    from refactory_dsh.loop import Loop, LoopConfig

    def spend(self, run):  # type: ignore[no-untyped-def]
        # The probe: the last epoch's end spends past the cost limit.
        if len(self.epochs) >= self.config.epochs:
            self.budget.record_usage("probe", 1000, estimated_cost_usd=2.0)

    monkeypatch.setattr(Loop, "on_epoch_end", spend)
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
        assert "max_cost_usd" not in path.read_text(), path
        assert "validation_reserve_usd" not in path.read_text(), path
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


@pytest.mark.parametrize("reserve", [False, True], ids=["no reserve", "a reserve"])
def test_a_search_the_cost_limit_stops_keeps_its_test_score_only_with_a_reserve(
        tmp_path, monkeypatch, no_smoke, reserve):
    """A gated search whose spend crosses the work line ($0.60) when its first child is
    scored. With a $0.40 reserve under a $1 limit it stops there with the reserve retained,
    and the end-of-run scoring runs on the rest: the winner has its test score. Without
    one, under a $0.60 limit, the scoring is refused at the limit, and there is none."""
    from refactory_dsh.budgets import LEDGER, RESERVE_RETAINED
    from refactory_dsh.loop import Loop
    from test_val_gate import _gated

    monkeypatch.setattr(Loop, "_seed_population", lambda self, seed: None)
    _spend_after_training(monkeypatch, 7, 0.7)
    limits = ({"max_cost_usd": 1.0, "validation_reserve_usd": 0.4} if reserve
              else {"max_cost_usd": 0.6})
    loop, _, report = _gated(tmp_path, monkeypatch, [[(5, 7)], [(7, 8)]], epochs=2, **limits)
    final = report["strategy_report"]
    if reserve:
        assert report["bound"] == "cost budget exhausted" + RESERVE_RETAINED
        assert final["test_eval"] == "done", final
        assert report["holdout"].get("test") is not None, report["holdout"]
    else:
        assert report["bound"] == "cost budget exhausted"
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
