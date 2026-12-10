"""A one-shot headless worker has no goal tools, and a finished turn is not lost to a late one.

In c1/d1/d2_rc4_1210_0550 the first `emit` builder called `create_goal`, completed its
turn without closing the goal, and DSH's goal-round driver started a round while the
headless runner wrapped up: the runner's summary then named no outcome (`reason: null`,
exit 1), the client failed the call ("no outcome recorded") and the step ran again
(5.5-10.6 min each). Now:

- every node completion composes DSH's headless profile without the goal tools, the
  `/goal` command and the goal-round driver (`patches/agent-node.yml`), on both runtimes;
  the interactive CEO keeps its goals;
- a ``--json`` run whose last turn completed, followed only by a turn that ran nothing,
  keeps that turn's answer (`model.completed_before_unstarted_turn`). The streams these
  tests use come from DSH's own runner (`headless_late_turn_test.mjs`).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from refactory_dsh import nn
from refactory_dsh.model import (LATE_TURN_EVENT, NODE_PATCH, CompletionFailed, DshModelClient,
                                 completed_before_unstarted_turn, from_json_events)
from refactory_dsh.nn.executor import CURRENT_ITEM
from test_crashed_step_retry import RIGHT, RUNTIMES, TASK, _events, _keys, _pass, _run, _sessions
from test_worker_teardown import Fake

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NODE = shutil.which("node")
GOAL_PLUGINS = ["@deepseek-ai/dsh-command-goal", "@deepseek-ai/dsh-goal-round-driver",
                "@deepseek-ai/dsh-tool-goal"]

needs_dsh = pytest.mark.skipif(
    NODE is None or not (ROOT / "node_modules/@deepseek-ai/dsh").exists(),
    reason="needs Node and the installed workspace (pnpm install)")


def _goal_plugins(patches: list[str]) -> dict[str, list[str]]:
    """The goal plugins DSH's headless profile mounts alone (``profile``) and under
    ``patches`` (``node``), composed by DSH's own loader."""
    done = subprocess.run([str(NODE), str(HERE / "node_goal_tools_test.mjs"), str(ROOT), *patches],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _patches(cmd: list[str]) -> list[str]:
    return [cmd[index + 1] for index, arg in enumerate(cmd[:-1]) if arg == "--patch"]


# ── no goal tools in a one-shot worker ───────────────────────────────────────


@needs_dsh
@pytest.mark.parametrize("tool_policy", ["", "none"])
@pytest.mark.parametrize("dispatched", [True, False])
def test_a_node_completion_composes_no_goal_tools(tmp_path, tool_policy, dispatched):
    """The command a node's completion runs (a dispatched worker with its own patch, or a
    call with only the model patch) composes no goal plugin, while DSH's headless profile
    alone mounts all three: the node patch is what removes them."""
    client = DshModelClient(provider="p", model="m", runtime_root=ROOT, dsh_home=tmp_path / "dsh",
                            routes_resolved=True).with_tool_policy(tool_policy)
    if dispatched:
        receipt = tmp_path / "worker.json"
        receipt.write_text("{}")
        client._worker_receipt = receipt
    seen: dict[str, Any] = {}

    def run(cmd, run_dir, stop_at=None, budget_s=None, task=None, target_workdir=None):  # type: ignore[no-untyped-def]
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, "answer", "")

    client._run_completion = run  # type: ignore[method-assign]
    client._complete("task", workdir=tmp_path)
    cmd = seen["cmd"]
    assert cmd[cmd.index("--profile") + 1] == "headless"
    assert str(NODE_PATCH) in _patches(cmd)
    plugins = _goal_plugins(_patches(cmd))
    assert plugins["profile"] == GOAL_PLUGINS
    assert plugins["node"] == []


GOAL_FAKE = '''import json, pathlib, subprocess, sys
sys.stdin.read()
patches = [sys.argv[i + 1] for i, arg in enumerate(sys.argv[:-1]) if arg == "--patch"]
done = subprocess.run([{node!r}, {script!r}, {root!r}, *patches], capture_output=True, text=True)
plugins = json.loads(done.stdout)
with open({log!r}, "a") as log:
    log.write(json.dumps(plugins) + "\\n")
if plugins["node"]:
    print("dsh: goal tools mounted: " + ", ".join(plugins["node"]), file=sys.stderr)
    sys.exit(1)
print("right")
'''


class GoalCheckingDsh:
    """A ``dsh`` that composes DSH's headless profile under the patches it is launched
    with, answers only when no goal plugin is mounted, and logs what it found."""

    def __init__(self, root: Path):
        root.mkdir(parents=True, exist_ok=True)
        self.log = root / "plugins.jsonl"
        script = root / "fake_dsh.py"
        script.write_text(GOAL_FAKE.format(node=str(NODE), script=str(HERE / "node_goal_tools_test.mjs"),
                                           root=str(ROOT), log=str(self.log)))
        self.cli = root / "dsh"
        self.cli.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{script}" "$@"\n')
        self.cli.chmod(0o755)

    def client(self, **route: str) -> DshModelClient:
        return DshModelClient(worker_backend="dsh", provider="p", model="m", dsh_cli=str(self.cli),
                              attempts=1, timeout_s=60)

    def compositions(self) -> list[dict[str, list[str]]]:
        return [json.loads(line) for line in self.log.read_text().splitlines()]


def _solving(tool_policy: str = "none") -> nn.Graph:
    """data -> [solve] -> report, with the solver's tool policy given."""
    graph = nn.Graph()
    graph.add(nn.Node("data", "data", subgraph_entry="solve", subgraph_exit="solve",
                      writes=(CURRENT_ITEM,), produces=("item_scores",), task_ref=TASK))
    graph.add(nn.Node("solve", "agent", prompt_template="Solve.", writes=("answer.txt",),
                      tool_policy=tool_policy, role="solver"))
    graph.add(nn.Node("report", "op", call="loop_ops:noop"))
    graph.connect("data", "report")
    return graph


@needs_dsh
@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_dispatched_worker_has_no_goal_tools_on_both_runtimes(tmp_path, runtime):
    """[both runtimes] Each item's solve session (the walker's executor, the spine's
    dispatched `worker_node`) launches DSH under patches that mount no goal plugin."""
    dsh = GoalCheckingDsh(tmp_path / "dsh")
    scores, _ = _run(runtime, _solving(), tmp_path, dsh)  # type: ignore[arg-type]
    assert _keys(scores) == RIGHT
    compositions = dsh.compositions()
    assert len(compositions) == 4
    assert all(c == {"profile": GOAL_PLUGINS, "node": []} for c in compositions), compositions


def test_the_interactive_ceo_keeps_its_goal_tools():
    """Only the one-shot worker loses its goals: the `ceo` preset the interactive session
    runs keeps the goal tool and the `/goal` command, and nothing outside the headless
    command reads the node patch."""
    class Loader(yaml.SafeLoader):
        pass

    # The preset's `!!js` expressions stay text: only the rows' names and flags matter here.
    Loader.add_constructor("tag:yaml.org,2002:js", lambda loader, node: loader.construct_scalar(node))
    rows = yaml.load((ROOT / "packages/bundle/refactory/presets/ceo.patch.yml").read_text(), Loader=Loader)
    [preset] = [row for entry in rows for row in entry.get("insert", []) if row.get("id") == "preset-ceo"]
    plugins = {row["id"]: row for row in preset["config"]["plugins"]}
    for row_id, name in (("tool-goal", "@deepseek-ai/dsh-tool-goal"),
                         ("command-goal", "@deepseek-ai/dsh-command-goal")):
        assert plugins[row_id]["name"] == name and not plugins[row_id].get("disabled"), row_id
    node_rows = {row["id"]: row for row in yaml.safe_load(NODE_PATCH.read_text())}
    for row_id in ("tool-goal", "command-goal", "goal-round-driver"):
        assert node_rows[row_id] == {"id": row_id, "disabled": True}, row_id


# ── a completed turn is kept when a turn that ran nothing follows it ─────────


def _stream(scenario: str, answer: str = "right") -> subprocess.CompletedProcess[str]:
    """What DSH's own headless runner prints with ``--json`` for ``scenario``."""
    return subprocess.run([str(NODE), str(HERE / "headless_late_turn_test.mjs"), str(ROOT), scenario, answer],
                          capture_output=True, text=True, timeout=60)


@needs_dsh
def test_dsh_prints_the_completed_turn_before_a_final_with_no_outcome():
    """The proof the rule rests on: DSH's runner, with a turn started during its wrap-up,
    exits 1 with ``final.reason`` null, after the completed turn's ``turn_end`` line and
    only that next turn's ``turn_start``; its disposal never reaches stdout."""
    done = _stream("late-round")
    assert done.returncode == 1
    events = [json.loads(line) for line in done.stdout.splitlines()]
    assert events[-1] == {"type": "final", "sessionId": "session-late-turn", "reason": None, "text": "right"}
    assert events[-3:-1] == [
        {"type": "status", "phase": "turn_end", "turn": 1, "reason": {"kind": "completed"}},
        {"type": "status", "phase": "turn_start", "turn": 2}]
    assert completed_before_unstarted_turn(done.stdout)
    clean = _stream("clean")
    assert clean.returncode == 0 and not completed_before_unstarted_turn(clean.stdout)


@needs_dsh
@pytest.mark.parametrize("scenario", ["late-step", "failed"])
def test_a_stream_whose_last_real_turn_did_not_complete_still_fails(tmp_path, scenario):
    """A next turn that ran a step, or a turn 1 that ended in an error, is not the case:
    the call fails as before, with the same diagnostic, and records no late-turn event."""
    done = _stream(scenario)
    assert done.returncode == 1
    assert not completed_before_unstarted_turn(done.stdout)
    assert "no outcome recorded" in from_json_events(done.stdout, "")[1]
    dsh = Fake(tmp_path / "dsh", [{"out": done.stdout.rstrip("\n"), "code": 1}])
    run = tmp_path / "run"
    with pytest.raises(CompletionFailed, match="no outcome recorded"):
        dsh.client().complete("Solve.", workdir=run)
    assert dsh.calls() == 1
    assert _events(run, LATE_TURN_EVENT) == []


@needs_dsh
def test_a_completed_turn_before_a_late_round_is_the_answer(tmp_path):
    """The lab case through the real client: the call answers turn 1's text, asks once,
    adds no failure line, and records a `model_late_turn_ignored` warning."""
    done = _stream("late-round", "the finished answer")
    text, stderr = from_json_events(done.stdout, "")
    assert text == "the finished answer\n" and stderr == ""
    dsh = Fake(tmp_path / "dsh", [{"out": done.stdout.rstrip("\n"), "code": 1}])
    run = tmp_path / "run"
    assert dsh.client().complete("Solve.", workdir=run).strip() == "the finished answer"
    assert dsh.calls() == 1
    [event] = _events(run, LATE_TURN_EVENT)
    assert event["state"] == "warning" and "answer is kept" in event["summary"]


@needs_dsh
@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_late_round_does_not_rerun_a_step_on_both_runtimes(tmp_path, runtime):
    """[both runtimes] Every solve completes its turn and DSH then exits 1 with no
    outcome, as in the lab: each answer is kept and scored, nothing is asked again, and
    each item's pass records the warning."""
    done = _stream("late-round")
    dsh = Fake(tmp_path / "dsh", [{"out": done.stdout.rstrip("\n"), "code": 1}])
    scores, run = _run(runtime, _solving(), tmp_path, dsh)  # type: ignore[arg-type]
    assert _keys(scores) == RIGHT
    assert dsh.calls() == 4, "a completed turn was asked again"
    for item in "0123":
        directory = _pass(run, item)
        [event] = _events(directory, LATE_TURN_EVENT)
        assert event["node_id"] == "solve" and event["state"] == "warning"
        assert _sessions(directory) == ["completed"]
