"""What a token-limited ledger records for a worker that ended before it answered.

A worker whose DSH failed to start made no model request, so it counts 0 measured
tokens rather than making the run's usage unknown. A worker that a limit's stop or
refactory's own cancel ended mid-request misses the request in flight in its receipt,
so its tokens are estimated, never "measured". With nothing to estimate from, a limit's
stop leaves them unknown, and a cancel keeps what it measured, marked as possibly short.
Every other unknown usage still stops a token-limited run, and without a token limit
the ledger records what it did before.
All model calls here are scripted: ``_run_completion`` is replaced, no process starts.
"""

from __future__ import annotations

from concurrent.futures import CancelledError
import json
from pathlib import Path
import subprocess
import threading

import pytest

from refactory_dsh.budgets import BudgetExhausted, ResourceLimits, RunBudget
from refactory_dsh.model import CompletionFailed, DshModelClient


@pytest.fixture(autouse=True)
def _no_model_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """No provider is reachable: every model call is the scripted one."""
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_VERTEX_PROJECT_ID", "CLAUDE_CODE_USE_VERTEX",
                 "CLOUD_ML_REGION", "GOOGLE_APPLICATION_CREDENTIALS"):
        monkeypatch.delenv(name, raising=False)


#: What DSH's launcher writes when a required plugin does not activate (its StartupError
#: report), as a real run saw it when the profile's cordis.yml was half written.
STARTUP_STDERR = ("dsh: startup failed: 1 required plugin did not activate\n\n"
                  "Failed plugins (1):\n  observer (required)\n    Package: some-plugin\n"
                  "    YAMLException: unexpected end of the stream within a flow collection\n\n"
                  "Full diagnostics: dsh-home/logs/startup-1.log\n")
ROUTE = {"worker_backend": "dsh", "provider": "p", "model": "m", "effort": None,
         "source": "runtime-request"}


def _client(budget: RunBudget, node: str = "solve") -> DshModelClient:
    return DshModelClient(provider="p", model="m", attempts=1).for_node(node).with_budget(budget)


def _exits(code: int, stderr: str, *, requested: bool = False):
    """A scripted DSH run that exits ``code`` with ``stderr``; ``requested``: the worker
    observer saw a model request first (it records the route at a session's first one)."""
    def run(self, cmd, run_dir, stop_at=None, budget_s=None, task=None, target_workdir=None):
        if requested:
            receipt = json.loads(self._worker_receipt.read_text())
            receipt["actual_route"] = ROUTE
            self._worker_receipt.write_text(json.dumps(receipt))
        return subprocess.CompletedProcess(cmd, code, "", stderr)
    return run


def _measured(client: DshModelClient, tokens: int) -> None:
    """The observer measured the worker's finished requests: ``tokens`` in all. The client
    records it at its next poll, as `_run_completion` does every tenth of a second."""
    receipt = json.loads(client._worker_receipt.read_text())
    receipt["actual_route"] = ROUTE
    receipt["usage"] = {"status": "measured", "tokens": tokens}
    client._worker_receipt.write_text(json.dumps(receipt))
    client._checkpoint()


def _entry(budget: RunBudget, workdir: Path) -> dict:
    """The ledger entry of the one worker that ran in ``workdir``."""
    receipt = next((workdir / ".refactory/workers").glob("*.json"))
    return budget.snapshot()["workers"][json.loads(receipt.read_text())["worker_id"]]


# ── a worker whose DSH failed to start ─────────────────────────────────────────


def test_a_worker_whose_dsh_failed_to_start_counts_no_tokens(monkeypatch, tmp_path):
    budget = RunBudget.open(tmp_path, ResourceLimits(max_tokens=1000))
    budget.record_usage("worker-before", 100, node_id="solve")
    monkeypatch.setattr(DshModelClient, "_run_completion", _exits(1, STARTUP_STDERR))
    with pytest.raises(CompletionFailed, match="dsh: startup failed"):
        _client(budget).complete("task", workdir=tmp_path / "work")
    entry = _entry(budget, tmp_path / "work")
    assert (entry["tokens"], entry["status"]) == (0, "measured")
    assert budget.snapshot()["token_status"] == "measured"
    assert budget.snapshot()["tokens"] == 100
    budget.checkpoint()  # the run goes on


def test_a_resumed_run_keeps_the_failed_start_at_no_tokens(monkeypatch, tmp_path):
    limits = ResourceLimits(max_tokens=1000)
    budget = RunBudget.open(tmp_path, limits)
    budget.record_usage("worker-before", 100, node_id="solve")
    monkeypatch.setattr(DshModelClient, "_run_completion", _exits(1, STARTUP_STDERR))
    with pytest.raises(CompletionFailed):
        _client(budget).complete("task", workdir=tmp_path / "work")
    budget.pause()
    resumed = RunBudget.open(tmp_path, limits)
    resumed.resume()  # checks the reloaded ledger; raised "usage unavailable" before
    assert resumed.snapshot()["token_status"] == "measured"


@pytest.mark.parametrize("stderr, requested", [
    # The startup line, but the observer saw a request: the usage is unknown.
    (STARTUP_STDERR, True),
    # A worker that failed some other way, with no usage: unknown.
    ("dsh: worker failed: the session ended unexpectedly\n", False),
    ("dsh: worker failed: the session ended unexpectedly\n", True),
], ids=["startup-line-after-a-request", "no-startup-signal", "failed-after-a-request"])
def test_any_other_unknown_usage_still_stops_a_token_limited_run(monkeypatch, tmp_path, stderr, requested):
    limits = ResourceLimits(max_tokens=1000)
    budget = RunBudget.open(tmp_path, limits)
    budget.record_usage("worker-before", 100, node_id="solve")
    monkeypatch.setattr(DshModelClient, "_run_completion", _exits(1, stderr, requested=requested))
    with pytest.raises(CompletionFailed):
        _client(budget).complete("task", workdir=tmp_path / "work")
    entry = _entry(budget, tmp_path / "work")
    assert (entry["tokens"], entry["status"]) == (None, "unavailable")
    assert budget.snapshot()["token_status"] == "unavailable"
    with pytest.raises(BudgetExhausted, match="usage unavailable"):
        budget.checkpoint()
    budget.pause()
    with pytest.raises(BudgetExhausted, match="usage unavailable"):
        RunBudget.open(tmp_path, limits).resume()


@pytest.mark.parametrize("limits", [ResourceLimits(), ResourceLimits(max_elapsed_s=1000)],
                         ids=["no-limits", "time-limit-only"])
def test_a_failed_start_without_a_token_limit_is_recorded_as_before(monkeypatch, tmp_path, limits):
    budget = RunBudget.open(tmp_path, limits)
    monkeypatch.setattr(DshModelClient, "_run_completion", _exits(1, STARTUP_STDERR))
    with pytest.raises(CompletionFailed):
        _client(budget).complete("task", workdir=tmp_path / "work")
    assert _entry(budget, tmp_path / "work") == {"tokens": None, "status": "unavailable",
                                                 "estimated_cost_usd": None}
    assert budget.snapshot()["token_status"] == "unavailable"
    budget.checkpoint()


# ── a worker a limit's stop or refactory's own cancel ended mid-request ─────────


def _cancel(event: threading.Event):
    def end(client: DshModelClient) -> None:
        event.set()
        client._raise_if_cancelled()
    return end


def _ctrl_c(client: DshModelClient) -> None:
    raise KeyboardInterrupt


def _token_stop(client: DshModelClient) -> None:
    # Another worker's usage reaches the limit; this one's next poll stops it.
    RunBudget.from_path(client._budget.path).record_usage("worker-elsewhere", 10_000, node_id="other")
    client._checkpoint()


@pytest.mark.parametrize("ending, raised", [
    ("cancel", CancelledError), ("ctrl-c", KeyboardInterrupt), ("token-stop", BudgetExhausted),
])
def test_a_call_ended_mid_request_is_estimated_not_measured(monkeypatch, tmp_path, ending, raised):
    budget = RunBudget.open(tmp_path, ResourceLimits(max_tokens=10_000))
    event = threading.Event()
    end = {"cancel": _cancel(event), "ctrl-c": _ctrl_c, "token-stop": _token_stop}[ending]

    def run(self, cmd, run_dir, stop_at=None, budget_s=None, task=None, target_workdir=None):
        _measured(self, 300)  # one request of 300
        _measured(self, 500)  # one of 200
        end(self)             # the third is in flight
    monkeypatch.setattr(DshModelClient, "_run_completion", run)
    with pytest.raises(raised):
        _client(budget).with_cancellation(event).complete("task", workdir=tmp_path / "work")
    entry = _entry(budget, tmp_path / "work")
    # What it measured, and one more request as large as its node's largest.
    assert (entry["tokens"], entry["status"]) == (800, "estimated")
    assert entry["token_basis"] == "partial + one request"


def test_a_call_cancelled_before_it_measured_anything_is_charged_its_nodes_peer_max(monkeypatch, tmp_path):
    budget = RunBudget.open(tmp_path, ResourceLimits(max_tokens=10_000))
    budget.record_usage("worker-peer", 400, node_id="solve")
    budget.record_usage("worker-small-peer", 150, node_id="solve")
    budget.record_usage("worker-elsewhere", 5000, node_id="build")
    event = threading.Event()

    def run(self, cmd, run_dir, stop_at=None, budget_s=None, task=None, target_workdir=None):
        _cancel(event)(self)
    monkeypatch.setattr(DshModelClient, "_run_completion", run)
    with pytest.raises(CancelledError):
        _client(budget).with_cancellation(event).complete("task", workdir=tmp_path / "work")
    entry = _entry(budget, tmp_path / "work")
    assert (entry["tokens"], entry["status"], entry["token_basis"]) == (400, "estimated", "peer max")
    budget.checkpoint()


def test_a_call_cancelled_with_nothing_to_estimate_from_keeps_its_old_count_marked(monkeypatch, tmp_path):
    # A fork ends its sibling branches as routine work: with no measured request of its
    # own and no measured peer on its node, a cancelled worker keeps what it measured (as
    # before estimates existed), marked, and the run goes on; the report says so.
    budget = RunBudget.open(tmp_path, ResourceLimits(max_tokens=10_000))
    budget.record_usage("worker-elsewhere", 5000, node_id="build")  # another node never bounds it
    event = threading.Event()

    def run(self, cmd, run_dir, stop_at=None, budget_s=None, task=None, target_workdir=None):
        _measured(self, 0)
        _cancel(event)(self)
    monkeypatch.setattr(DshModelClient, "_run_completion", run)
    with pytest.raises(CancelledError):
        _client(budget).with_cancellation(event).complete("task", workdir=tmp_path / "work")
    entry = _entry(budget, tmp_path / "work")
    assert (entry["tokens"], entry["status"]) == (0, "measured")
    assert entry["token_basis"] == "cancelled, partial only"
    budget.checkpoint()  # the run goes on
    from refactory_dsh.loop.report import _undercount_lines
    assert _undercount_lines(budget.snapshot()) == [
        "1 worker(s) were cancelled mid-request with nothing to estimate from; their tokens "
        "may be undercounted.", ""]
    # No mark, no line: the report is as it was.
    unmarked = RunBudget.open(tmp_path / "unmarked", ResourceLimits(max_tokens=10_000))
    unmarked.record_usage("worker", 5, node_id="solve")
    assert _undercount_lines(unmarked.snapshot()) == _undercount_lines(None) == []


def test_a_call_cancelled_before_any_usage_with_nothing_to_estimate_from_stays_unknown_as_before(
        monkeypatch, tmp_path):
    # Its receipt had no usage at all: unavailable, unmarked, exactly as before.
    budget = RunBudget.open(tmp_path, ResourceLimits(max_tokens=10_000))
    budget.record_usage("worker-elsewhere", 5000, node_id="build")
    event = threading.Event()

    def run(self, cmd, run_dir, stop_at=None, budget_s=None, task=None, target_workdir=None):
        _cancel(event)(self)
    monkeypatch.setattr(DshModelClient, "_run_completion", run)
    with pytest.raises(CancelledError):
        _client(budget).with_cancellation(event).complete("task", workdir=tmp_path / "work")
    assert _entry(budget, tmp_path / "work") == {"tokens": None, "status": "unavailable",
                                                 "estimated_cost_usd": None}


def test_a_limit_stop_with_nothing_to_estimate_from_is_unknown(monkeypatch, tmp_path):
    budget = RunBudget.open(tmp_path, ResourceLimits(max_tokens=10_000))

    def run(self, cmd, run_dir, stop_at=None, budget_s=None, task=None, target_workdir=None):
        _measured(self, 0)
        _token_stop(self)
    monkeypatch.setattr(DshModelClient, "_run_completion", run)
    with pytest.raises(BudgetExhausted, match="token budget exhausted"):
        _client(budget).complete("task", workdir=tmp_path / "work")
    entry = _entry(budget, tmp_path / "work")
    assert (entry["tokens"], entry["status"]) == (None, "unavailable")
    assert "token_basis" not in entry
    with pytest.raises(BudgetExhausted, match="usage unavailable"):
        budget.checkpoint()


def test_an_answered_call_stays_measured_when_the_limit_stops_it_after(monkeypatch, tmp_path):
    budget = RunBudget.open(tmp_path, ResourceLimits(max_tokens=400))

    def run(self, cmd, run_dir, stop_at=None, budget_s=None, task=None, target_workdir=None):
        receipt = json.loads(self._worker_receipt.read_text())
        receipt["actual_route"] = ROUTE
        receipt["usage"] = {"status": "measured", "tokens": 500}
        self._worker_receipt.write_text(json.dumps(receipt))
        return subprocess.CompletedProcess(cmd, 0, "the answer", "")
    monkeypatch.setattr(DshModelClient, "_run_completion", run)
    with pytest.raises(BudgetExhausted, match="token budget exhausted"):
        _client(budget).complete("task", workdir=tmp_path / "work")
    entry = _entry(budget, tmp_path / "work")
    assert (entry["tokens"], entry["status"]) == (500, "measured")
    assert "token_basis" not in entry


@pytest.mark.parametrize("limits", [ResourceLimits(), ResourceLimits(max_elapsed_s=1000)],
                         ids=["no-limits", "time-limit-only"])
def test_a_cancelled_call_without_a_token_limit_is_recorded_as_before(monkeypatch, tmp_path, limits):
    budget = RunBudget.open(tmp_path, limits)
    budget.record_usage("worker-peer", 400, node_id="solve")
    event = threading.Event()

    def run(self, cmd, run_dir, stop_at=None, budget_s=None, task=None, target_workdir=None):
        _measured(self, 300)
        _measured(self, 500)
        _cancel(event)(self)
    monkeypatch.setattr(DshModelClient, "_run_completion", run)
    with pytest.raises(CancelledError):
        _client(budget).with_cancellation(event).complete("task", workdir=tmp_path / "work")
    assert _entry(budget, tmp_path / "work") == {"tokens": 500, "status": "measured",
                                                 "estimated_cost_usd": None}


def test_a_limit_stop_names_its_limit_and_other_refusals_name_none(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("refactory_dsh.budgets.time.time", lambda: clock[0])
    tokens = RunBudget.open(tmp_path / "tokens", ResourceLimits(max_tokens=100))
    tokens.record_usage("worker", 100)
    with pytest.raises(BudgetExhausted) as stopped:
        tokens.checkpoint()
    assert stopped.value.limit == "tokens"
    elapsed = RunBudget.open(tmp_path / "elapsed", ResourceLimits(max_elapsed_s=10))
    clock[0] = 111
    with pytest.raises(BudgetExhausted) as stopped:
        elapsed.checkpoint()
    assert stopped.value.limit == "time"
    unknown = RunBudget.open(tmp_path / "unknown", ResourceLimits(max_tokens=100))
    unknown.record_usage("worker", None)
    with pytest.raises(BudgetExhausted) as stopped:
        unknown.checkpoint()
    assert stopped.value.limit is None
