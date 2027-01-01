from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json

import pytest

from refactory_dsh.budgets import BudgetExhausted, ResourceLimits, RunBudget
from refactory_dsh import nn
from refactory_dsh.op_model import uses_run_model


def test_shared_nested_usage_is_idempotent_and_reserves_validation(tmp_path):
    budget = RunBudget.open(tmp_path, ResourceLimits(max_tokens=100, validation_reserve_tokens=20))
    with ThreadPoolExecutor() as pool:
        list(pool.map(lambda index: RunBudget.from_path(budget.path).record_usage(f"worker-{index}", 10), range(8)))
    budget.record_usage("worker-0", 10)
    assert budget.snapshot()["tokens"] == 80
    with pytest.raises(BudgetExhausted, match="validation reserve"):
        budget.checkpoint("work")
    budget.checkpoint("final_validation")
    budget.record_usage("holdout", 20)
    with pytest.raises(BudgetExhausted, match="token budget"):
        budget.checkpoint()


def test_missing_usage_and_pricing_are_not_zero(tmp_path):
    budget = RunBudget.open(tmp_path, ResourceLimits(max_tokens=100))
    assert budget.snapshot()["tokens"] is None
    with pytest.raises(BudgetExhausted, match="no token telemetry"):
        budget.require_usage_capability(False)
    budget.record_usage("nested", 30)
    budget.record_usage("parent", None)
    summary = budget.snapshot()
    assert summary["tokens"] is None and summary["known_tokens"] == 30
    assert summary["estimated_cost_usd"] is None
    assert summary["token_status"] == summary["cost_status"] == "unavailable"
    with pytest.raises(BudgetExhausted, match="usage unavailable"):
        budget.checkpoint()


def test_elapsed_pause_resume_preserves_consumption_and_explicit_extension(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("refactory_dsh.budgets.time.time", lambda: clock[0])
    budget = RunBudget.open(tmp_path, ResourceLimits(max_elapsed_s=10, validation_reserve_s=2))
    clock[0] = 108
    with pytest.raises(BudgetExhausted, match="elapsed-time"):
        budget.checkpoint()
    budget.pause()
    clock[0] = 1000
    assert budget.snapshot()["elapsed_s"] == 8
    budget.resume(ResourceLimits(max_elapsed_s=20, validation_reserve_s=2))
    clock[0] = 1003
    assert budget.snapshot()["elapsed_s"] == 11
    assert json.loads(budget.path.read_text())["limits"]["max_elapsed_s"] == 20


def test_fresh_owner_cannot_reuse_paused_old_usage(tmp_path):
    budget = RunBudget.create(tmp_path, ResourceLimits(max_tokens=100))
    budget.record_usage("old-worker", 25)
    budget.pause()
    with pytest.raises(ValueError, match="new run directory or explicit resume"):
        RunBudget.create(tmp_path, ResourceLimits(max_tokens=100))
    assert budget.snapshot()["tokens"] == 25


@pytest.mark.parametrize("values", [{"max_tokens": -1}, {"max_elapsed_s": float("inf")},
                                    {"max_tokens": 10, "validation_reserve_tokens": 10},
                                    {"max_tokens": 1.5}])
def test_invalid_limits_refused(values):
    with pytest.raises(ValueError):
        ResourceLimits(**values)


def spend(ctx):
    ctx.append_text("first.txt", "completed once\n")
    ctx.budget.record_usage("first", 10)


def finish(ctx):
    ctx.write_text("second.txt", "complete\n")


class BudgetedMode(nn.Mode):
    name = "budgeted"

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("first", "op", call=f"{__name__}:spend", writes=("first.txt",)))
        graph.add(nn.Node("second", "op", call=f"{__name__}:finish", writes=("second.txt",)))
        graph.connect("first", "second")
        return graph


def test_resume_retains_completed_stage_after_budget_boundary(tmp_path):
    result = BudgetedMode().run(tmp_path, resource_limits=ResourceLimits(max_tokens=10))
    assert not result.exit_ok
    progress = json.loads((tmp_path / ".refactory/progress.json").read_text())
    assert progress["node"] == "second" and progress["outcome"] == "pending"
    resumed = BudgetedMode.resume(tmp_path, resource_limits=ResourceLimits(max_tokens=20))
    assert resumed.exit_ok, resumed.error
    assert (tmp_path / "first.txt").read_text() == "completed once\n"
    assert (tmp_path / "second.txt").exists()
    events = [json.loads(line) for line in (tmp_path / ".refactory/events.jsonl").read_text().splitlines()]
    assert [event["node_id"] for event in events if event["kind"] == "node_completed"] == ["first", "second"]


def test_fresh_graph_run_cannot_reuse_a_prior_budget(tmp_path):
    result = BudgetedMode().run(tmp_path, resource_limits=ResourceLimits(max_tokens=10))
    assert not result.exit_ok
    with pytest.raises(ValueError, match="explicit resume"):
        BudgetedMode().run(tmp_path, resource_limits=ResourceLimits(max_tokens=20))


def test_unknown_inflight_outcome_is_not_replayed(tmp_path):
    (tmp_path / ".refactory").mkdir()
    (tmp_path / ".refactory/progress.json").write_text(json.dumps({"node": "first", "outcome": "unknown"}))
    with pytest.raises(ValueError, match="automatic replay refused"):
        BudgetedMode.resume(tmp_path)


def test_partial_fork_is_not_silently_replayed(tmp_path):
    (tmp_path / ".refactory").mkdir()
    (tmp_path / ".refactory/progress.json").write_text(json.dumps({
        "node": "fork", "branches": {"left": {"status": "completed"}, "right": {"status": "failed"}},
    }))
    with pytest.raises(ValueError, match="partial fork recovery"):
        BudgetedMode.resume(tmp_path)


def test_budgeted_shell_check_stops_owned_children(tmp_path):
    import shlex
    import sys
    import time
    from refactory_dsh.sandbox import run_command

    # The child would publish a marker after one second if only its shell died.
    marker = tmp_path / "leaked.txt"
    code = f"import time; from pathlib import Path; time.sleep(1); Path({str(marker)!r}).write_text('leaked')"
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"
    budget = RunBudget.open(tmp_path, ResourceLimits(max_elapsed_s=0.15))
    with pytest.raises(BudgetExhausted):
        run_command(command, workdir=tmp_path, timeout_s=5, budget=budget)
    time.sleep(1.05)
    assert not marker.exists()


def test_candidate_validation_cannot_release_outer_search_holdout(tmp_path):
    budget = RunBudget.create(tmp_path, ResourceLimits(max_tokens=100, validation_reserve_tokens=20))
    budget.set_validation_owner("search")
    budget.record_usage("training", 80)
    with pytest.raises(BudgetExhausted, match="reserve retained"):
        budget.checkpoint_node("final_validation")
    assert budget.snapshot()["phase"] == "work"
    budget.checkpoint("final_validation")
    assert budget.snapshot()["phase"] == "final_validation"


def test_nested_validation_holds_compose_and_restore(tmp_path):
    budget = RunBudget.create(tmp_path, ResourceLimits(max_tokens=100, validation_reserve_tokens=20))
    with budget.retain_validation_reserve():
        with RunBudget.from_path(budget.path).retain_validation_reserve():
            budget.checkpoint_node("final_validation")
        assert budget.snapshot()["validation_holds"] == 1
        assert budget.snapshot()["phase"] == "work"
    assert budget.snapshot()["validation_holds"] == 0
    budget.checkpoint_node("final_validation")
    assert budget.snapshot()["phase"] == "final_validation"


# ── the cost limit (max_cost_usd) ──────────────────────────────────────────

#: What a ledger recorded as its limits before the cost limit existed.
LIMIT_KEYS = {"max_elapsed_s", "max_tokens", "validation_reserve_s", "validation_reserve_tokens",
              "warn_tokens"}
ENFORCEMENT = ("elapsed: node boundaries and owned process polling; tokens: usage boundaries, "
               "one in-flight request per worker may overshoot")


def test_without_a_cost_limit_the_ledger_records_what_it_did_before(tmp_path):
    assert set(ResourceLimits().to_dict()) == LIMIT_KEYS
    assert ResourceLimits(max_tokens=5).to_dict() == {
        "max_elapsed_s": None, "max_tokens": 5, "validation_reserve_s": 0,
        "validation_reserve_tokens": 0, "warn_tokens": None}
    budget = RunBudget.open(tmp_path, ResourceLimits(max_tokens=100))
    budget.record_usage("worker", 10)
    on_disk = json.loads(budget.path.read_text())
    assert set(on_disk["limits"]) == LIMIT_KEYS
    assert on_disk["enforcement"] == ENFORCEMENT
    assert on_disk["estimated_cost_usd"] is None and on_disk["cost_status"] == "unavailable"
    assert on_disk["workers"] == {"worker": {"tokens": 10, "status": "measured",
                                             "estimated_cost_usd": None,
                                             "largest_request_tokens": 10}}


def test_a_ledger_from_before_the_cost_limit_opens_with_the_same_limits(tmp_path):
    ledger = tmp_path / ".refactory" / "resource-usage.json"
    ledger.parent.mkdir()
    ledger.write_text(json.dumps({"schema": 1, "limits": {key: None for key in LIMIT_KEYS} | {
        "max_tokens": 100, "validation_reserve_s": 0, "validation_reserve_tokens": 0},
        "started_at": None, "elapsed_before_s": 0.0, "workers": {}, "phase": "work",
        "exhausted": False, "reason": None}))
    budget = RunBudget.open(tmp_path, ResourceLimits(max_tokens=100))
    assert budget.limits.max_cost_usd is None


def test_a_cost_limit_stops_the_run_once_its_priced_spend_reaches_it(tmp_path):
    budget = RunBudget.open(tmp_path, ResourceLimits(max_cost_usd=1.0))
    budget.record_usage("first", 100, estimated_cost_usd=0.6)
    budget.checkpoint()
    budget.record_usage("second", 100, estimated_cost_usd=0.4)
    with pytest.raises(BudgetExhausted, match="^cost budget exhausted$") as stopped:
        budget.checkpoint()
    assert stopped.value.limit == "cost"
    summary = budget.snapshot()
    assert summary["exhausted"] and summary["reason"] == "cost budget exhausted"
    assert summary["estimated_cost_usd"] == pytest.approx(1.0)
    assert summary["limits"]["max_cost_usd"] == 1.0
    assert summary["enforcement"].endswith("; cost: the same boundaries, at list prices, "
                                           "unpriced calls refused")
    # Raised explicitly on resume, the run goes on.
    budget.resume(ResourceLimits(max_cost_usd=5.0))
    assert not budget.snapshot()["exhausted"]


def test_unpriced_spend_stops_a_cost_limited_run_rather_than_counting_zero(tmp_path):
    budget = RunBudget.open(tmp_path, ResourceLimits(max_cost_usd=100.0))
    budget.record_usage("priced", 10, estimated_cost_usd=0.01)
    budget.record_usage("unpriced", 10)
    with pytest.raises(BudgetExhausted, match="cost unavailable; cost-limited work cannot continue") as refused:
        budget.checkpoint()
    assert refused.value.limit is None


def test_a_cost_limited_run_refuses_an_unpriced_route_before_it_spends(tmp_path):
    route = {"worker_backend": "dsh", "provider": "deepseek-official", "model": "deepseek-v4-pro"}
    RunBudget.open(tmp_path / "free", ResourceLimits(max_tokens=100)).require_priced_route(route)
    budget = RunBudget.open(tmp_path, ResourceLimits(max_cost_usd=1.0))
    budget.require_priced_route({**route, "provider": "anthropic", "model": "claude-opus-5-5"})
    with pytest.raises(BudgetExhausted, match="deepseek-official/deepseek-v4-pro has no price.*"
                                              "cost-limited launch refused"):
        budget.require_priced_route(route)
    summary = budget.snapshot()
    assert summary["exhausted"] and "cost-limited launch refused" in summary["reason"]
    assert summary["workers"] == {}


def test_a_client_without_receipts_cannot_spend_under_a_cost_limit(tmp_path):
    class Custom:
        def complete(self, prompt, **kwargs):  # pragma: no cover - must not be reached
            raise AssertionError("an unpriceable call ran")

    free = RunBudget.open(tmp_path / "free", ResourceLimits(max_elapsed_s=60))
    assert isinstance(free.bind_model(Custom()), Custom)
    budget = RunBudget.open(tmp_path, ResourceLimits(max_cost_usd=1.0))
    with pytest.raises(BudgetExhausted, match="keeps no worker receipts"):
        budget.bind_model(Custom()).complete("hello")


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan"), True, "5"])
def test_an_invalid_cost_limit_is_refused(value):
    with pytest.raises(ValueError, match="max_cost_usd"):
        ResourceLimits(max_cost_usd=value)


def spend_dollars(ctx):
    ctx.append_text("first.txt", "completed once\n")
    ctx.budget.record_usage("first", 10, estimated_cost_usd=2.0)


class CostlyMode(nn.Mode):
    """An op that spends $2, then a node that asks a model."""

    name = "costly"

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("first", "op", call=f"{__name__}:spend_dollars", writes=("first.txt",)))
        graph.add(nn.Node("second", "agent", prompt_template="Say done.", writes=("second.txt",),
                          tool_policy="none"))
        graph.connect("first", "second")
        return graph


class CostlyThenFreeMode(nn.Mode):
    """An op that spends $2, then an op that calls no model."""

    name = "costly_then_free"

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("first", "op", call=f"{__name__}:spend_dollars", writes=("first.txt",)))
        graph.add(nn.Node("second", "op", call=f"{__name__}:finish", writes=("second.txt",)))
        graph.connect("first", "second")
        return graph


class _Done:
    def complete(self, prompt, *, system=""):
        return "done\n"

    def with_tool_policy(self, policy):
        return self


def test_a_cost_limit_stops_a_graph_run_at_the_next_node_that_calls_a_model(tmp_path):
    result = CostlyMode().run(tmp_path, resource_limits=ResourceLimits(max_cost_usd=1.0))
    assert not result.exit_ok and "cost budget exhausted" in str(result.error)
    progress = json.loads((tmp_path / ".refactory/progress.json").read_text())
    # Refused before it started: the op that spent is done, the agent never ran.
    assert progress["node"] == "second" and progress["completed"] == ["first"]
    assert not (tmp_path / "second.txt").exists()
    resumed = CostlyMode.resume(tmp_path, model=_Done(),
                                resource_limits=ResourceLimits(max_elapsed_s=600))
    assert resumed.exit_ok, resumed.error
    assert (tmp_path / "first.txt").read_text() == "completed once\n"


@uses_run_model
def ask_the_run_model(ctx):  # pragma: no cover - the cost limit refuses it before it runs
    ctx.write_text("second.txt", "asked\n")


class CostlyThenDeclaredMode(nn.Mode):
    """An op that spends $2, then an op that declares it calls the run's model."""

    name = "costly_then_declared"

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("first", "op", call=f"{__name__}:spend_dollars", writes=("first.txt",)))
        graph.add(nn.Node("second", "op", call=f"{__name__}:ask_the_run_model",
                          writes=("second.txt",)))
        graph.connect("first", "second")
        return graph


def test_a_cost_limit_stops_an_op_that_declares_it_calls_the_run_model(tmp_path):
    """An op that calls the run's model says so (`op_model.uses_run_model`); the dollar limit
    reads the same declaration, so it refuses that op as it refuses an agent node."""
    result = CostlyThenDeclaredMode().run(tmp_path, resource_limits=ResourceLimits(max_cost_usd=1.0))
    assert not result.exit_ok and "cost budget exhausted" in str(result.error)
    assert not (tmp_path / "second.txt").exists()


_DECLARING = """\
from refactory_dsh import op_model
from refactory_dsh.op_model import uses_run_model as declare
import refactory_dsh.op_model as om


@declare
def aliased(ctx): ...


@op_model.uses_run_model
def by_module(ctx): ...


@om.uses_run_model
def by_module_alias(ctx): ...


def _assigned(ctx): ...


assigned = declare(_assigned)


class Ops:
    @declare
    def method(self, ctx): ...


def plain(ctx): ...


@other
def decorated_otherwise(ctx): ...
"""


def test_an_ops_declaration_is_read_from_its_source_without_importing_it(tmp_path, monkeypatch):
    """`Node.calls_model` reads the declaration from the op's source: the walker's own process
    and the outer loop's never import a package's op code."""
    import sys

    from refactory_dsh.op_model import declared_at

    (tmp_path / "declaring_ops.py").write_text(_DECLARING)
    monkeypatch.syspath_prepend(str(tmp_path))
    for name, said in [("aliased", True), ("by_module", True), ("by_module_alias", True),
                       ("assigned", True), ("Ops.method", True), ("plain", False),
                       ("decorated_otherwise", False), ("missing", False)]:
        assert declared_at(f"declaring_ops:{name}") is said, name
    assert declared_at("declaring_ops.aliased") and not declared_at("no_such_module:op")
    assert "declaring_ops" not in sys.modules
    # Another test in this process may have imported it: read it as if none had.
    monkeypatch.delitem(sys.modules, "refactory_packages.team_design.ops", raising=False)
    build = nn.Node("team", "op", call="refactory_packages.team_design.ops:team_build")
    assert build.calls_model and "refactory_packages.team_design.ops" not in sys.modules
    assert not nn.Node("seed", "op", call="refactory_packages.team_design.ops:run_request").calls_model
    assert nn.Graph.from_state(CostlyThenDeclaredMode().build().to_state()).calls_model()


def test_a_cost_limit_never_stops_a_node_that_calls_no_model(tmp_path):
    # Spending is a model's: past the limit, an op that calls none still runs.
    result = CostlyThenFreeMode().run(tmp_path, resource_limits=ResourceLimits(max_cost_usd=1.0))
    assert result.exit_ok, result.error
    assert (tmp_path / "second.txt").read_text() == "complete\n"
    assert "cost budget exhausted" in RunBudget.open(tmp_path).snapshot()["reason"]
