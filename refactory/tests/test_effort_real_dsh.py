"""A run started with an effort gets past its first model request on the pinned DSH.

DSH 0.2.2 fixes a step's provider, model and reasoning effort before the
`agent/request` hook runs, and refuses a request whose effort differs from that
selection ("agent/request proposed reasoning effort ... after step preparation"). The
worker observer used to set the run's effort on the coordinator's requests from that
hook, so every `refactory run --effort <level>` died on its first request.

This test boots the real thing: `interactive.run` lowers a shipped mode and starts the
real `dsh --profile graph` coordinator from this checkout's bundle, with the worker
observer the run composes. The one stub is the model, a scripted route
(`effort_scripted_model.mjs`) in the throwaway profile's own patch layer, which records
the effort each request actually carried. Nothing leaves the machine.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from refactory_dsh import interactive
from refactory_dsh.paths import REPO_ROOT, dsh_command

HERE = Path(__file__).resolve().parent
SCRIPTED_MODEL = HERE / "effort_scripted_model.mjs"
GRAPH_BUNDLE = REPO_ROOT / "packages" / "bundle" / "graph"

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or not (GRAPH_BUNDLE / "lib").exists()
    or not (REPO_ROOT / "node_modules" / "@deepseek-ai" / "dsh").exists(),
    reason="the real coordinator needs Node, the installed workspace (pnpm install) and the build "
           "(pnpm run build)")


def _graph_profile(home: Path, log: Path) -> None:
    """A `graph` profile as install leaves it, answered by the scripted model."""
    env = {**os.environ, "DSH_HOME": str(home)}
    added = subprocess.run([*dsh_command(), "plugin", "--profile", "graph", "add", str(GRAPH_BUNDLE)],
                           env=env, capture_output=True, text=True, timeout=300)
    assert added.returncode == 0, added.stdout[-2000:] + added.stderr[-2000:]
    (home / "profiles" / "graph" / "cordis.patch.yml").write_text(json.dumps([
        {"insert": [{"id": "effort-scripted-model", "name": str(SCRIPTED_MODEL),
                     "config": {"log": str(log)}}]},
    ], indent=2) + "\n")


@pytest.mark.parametrize("effort", ["high", ""])
def test_a_run_with_an_effort_gets_past_its_first_request(tmp_path, monkeypatch, capfd, effort):
    home = tmp_path / "dsh-home"
    log = tmp_path / "requests.jsonl"
    _graph_profile(home, log)
    monkeypatch.setenv("DSH_HOME", str(home))
    monkeypatch.delenv("REFACTORY_MODEL_DSH_HOME", raising=False)
    monkeypatch.delenv("DSH_CLI", raising=False)
    workdir = tmp_path / "run"

    interactive.run("review_pack/review", workdir=workdir, intent="review this", project=REPO_ROOT,
                    headless=True, provider="scripted", model="scripted", effort=effort,
                    timeout_s=240)
    out = capfd.readouterr()
    output = out.out + out.err

    assert "after step preparation" not in output, output[-3000:]
    requests = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    turns = [request for request in requests if request["tools"] > 0]
    assert turns, f"the CEO made no model request; the run said:\n{output[-3000:]}"
    # The effort DSH actually sent is the run's own, from the first request on.
    assert turns[0]["effort"] == (effort or None)
    # And the observer records that effort as the coordinator's actual route.
    receipts = [json.loads(path.read_text()) for path in (workdir / ".refactory" / "workers").glob("*.json")]
    coordinator = [receipt for receipt in receipts if receipt.get("role") == "coordinator"]
    assert len(coordinator) == 1, [receipt.get("role") for receipt in receipts]
    assert coordinator[0]["requested_route"]["effort"] == effort
    assert coordinator[0]["actual_route"]["effort"] == (effort or None)
    assert coordinator[0]["actual_route"]["provider"] == "scripted"


def test_a_node_worker_runs_at_its_route_s_effort(tmp_path, monkeypatch):
    """A node's worker (`dsh --profile headless`) selects its route's effort with its
    model, in the `agent-default-model` row, so DSH sends it on the first request."""
    from refactory_dsh.model import DshModelClient

    home = tmp_path / "dsh-home"
    log = tmp_path / "requests.jsonl"
    monkeypatch.setenv("DSH_HOME", str(home))
    monkeypatch.delenv("REFACTORY_MODEL_DSH_HOME", raising=False)
    monkeypatch.delenv("DSH_CLI", raising=False)
    monkeypatch.setenv("REFACTORY_MODEL_SCRATCH", str(tmp_path / "scratch"))
    # The harness creates its own `headless` profile on first use.
    created = subprocess.run([*dsh_command(), "--profile", "headless", "--dump-config"],
                             env={**os.environ, "DSH_HOME": str(home)}, capture_output=True, text=True, timeout=300)
    assert created.returncode == 0, created.stderr[-2000:]
    (home / "profiles" / "headless" / "cordis.patch.yml").write_text(json.dumps([
        {"insert": [{"id": "effort-scripted-model", "name": str(SCRIPTED_MODEL), "config": {"log": str(log)}}]},
    ]) + "\n")
    client = DshModelClient(worker_backend="dsh", provider="scripted", model="scripted", effort="low",
                            dsh_home=str(home), attempts=1, timeout_s=240)
    assert client.complete("Say ready.").strip() == "ready"
    turns = [json.loads(line) for line in log.read_text().splitlines() if json.loads(line)["tools"] > 0]
    assert turns and turns[0]["effort"] == "low"
