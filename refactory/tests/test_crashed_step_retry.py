"""A crashed agent step in a data pass is retried, and a spent one is missing, not failed.

On Countdown, about a third of Haiku 4.5's solves ran into Claude Code's output token cap
and came back as a product failure (``category: invalid-result``); the failure ended the
item, so a check-and-retry loop or a parallel fork could not recover it. Now:

- an agent step in a data pass gets `PASS_RETRY_TIMES` fresh sessions on a crash; after
  the output limit the retry is told so;
- when those crash too, the step is missing (and its item's record says so): a gate after it sees no answer and may
  reloop, a fork's join sees the branch without one, and the item is scored;
- outside a data pass nothing changes unless the node declares a retry.

Each runtime runs the same graph against a scripted ``dsh`` through the real model
client: the walker (`nn.executor`) in process, the spine through its real drain, whose
dispatched workers (`worker_node`) run the retry (`node_retry.deliver`).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import lowering, nn, node_retry, workers
from refactory_dsh.model import DshModelClient
from refactory_dsh.nn import graph as nn_graph
from refactory_dsh.nn.executor import CURRENT_ITEM, execute
from refactory_dsh.node_retry import RETRY_EVENT

# Read with defaults, so each test fails on a build without the rule for what it checks,
# not on the import.
PASS_RETRY_TIMES = getattr(nn_graph, "PASS_RETRY_TIMES", 2)
OUTPUT_LIMIT_NOTE = getattr(node_retry, "OUTPUT_LIMIT_NOTE", "ran out of output room")
TURN_CAP_NOTE = getattr(node_retry, "TURN_CAP_NOTE", "used its whole turn cap")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
NODE = shutil.which("node")
DRAIN_AGENT = REPO_ROOT / "packages/workflow/workflow-spine/tests/fixtures/data-drain-agent.mts"
PYTHON_BIN = str(REPO_ROOT / ".venv/bin")

needs_spine = pytest.mark.skipif(
    NODE is None
    or not (REPO_ROOT / "packages/workflow/workflow-spine/node_modules/@deepseek-ai/cordis").exists(),
    reason="the spine drain needs Node and the installed workspace (pnpm install)",
)

TASK = "loop_ops:ExhaustTask"  # items 0-3, scored from item_result.json, else answer.txt

#: What the Claude Code adapter now reports for a response cut off at the output cap.
OUTPUT_LIMIT = ("dsh: worker error: Product subagent failure (product: Claude Code; stage: "
                "query-run; category: output-limit; exit code: 1): output limit reached after "
                "128000 output tokens: each response is capped at 32000 tokens and the model "
                "had not answered when Claude Code stopped resuming it")
#: What the Claude Code adapter reports when the agent uses its whole turn cap
#: without ``maxTurns`` set (category: limit).
TURN_CAP = ("dsh: worker error: Product subagent failure (product: Claude Code; stage: "
            "query-run; category: limit; exit code: 1)")
#: What the real worker record produces when ``maxTurns`` IS set: the adapter emits
#: ``turn_limit_reached`` metadata and the process exits with ``category: unknown``.
#: This is the shape seen in production (spreadsheetbench_v2/steps, max_turns=50).
TURN_CAP_REAL = ("dsh: worker error: Product subagent failure (product: Claude Code; stage: "
                 "query-run; category: unknown; exit code: 1) turn_limit_reached:50")
#: A product failure that is not the output limit.
WORKER_CRASH = ("dsh: worker error: Product subagent failure (product: Claude Code; stage: "
                "query-run; category: invalid-result; exit code: 1): the answer was empty")

FAKE_DSH = '''import fcntl, json, os, pathlib, sys
root = pathlib.Path({root!r})
plans = json.loads((root / "plan.json").read_text())
prompt = sys.stdin.read()
# A key may match the node's system prompt too, which the client hands over in env.
seen = prompt + os.environ.get("REFACTORY_SYSTEM_PROMPT", "")
key = next((key for key in plans if key and key in seen), "")
with open(root / "lock", "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    counter = root / ("calls." + ("".join(c for c in key if c.isalnum()) or "all"))
    calls = json.loads(counter.read_text()) if counter.exists() else 0
    counter.write_text(json.dumps(calls + 1))
    with open(root / "prompts.jsonl", "a") as log:
        log.write(json.dumps({{"key": key, "prompt": prompt}}) + "\\n")
plan = plans[key]
step = plan[calls] if calls < len(plan) else plan[-1]
if step.startswith("dsh:"):
    # A step that names turn_limit_reached:<N> writes the metadata into the worker
    # receipt, as the real Claude Code adapter does via onRefactoryMetadata before the
    # process exits.
    import re as _re
    _m = _re.search(r"turn_limit_reached:(\\d+)", step)
    if _m:
        _receipt = os.environ.get("REFACTORY_WORKER_RECEIPT")
        if _receipt:
            _rp = pathlib.Path(_receipt)
            if _rp.exists():
                _rec = json.loads(_rp.read_text())
                _rec["turn_limit_reached"] = int(_m.group(1))
                _rp.write_text(json.dumps(_rec, indent=2) + "\\n")
    print(step, file=sys.stderr)
    sys.exit(1)
print(step)
'''


class Scripted:
    """A scripted ``dsh``: each prompt key's answers in order (the last repeats); an
    answer starting ``dsh:`` is a crash with that diagnostic."""

    def __init__(self, root: Path, plan: dict[str, list[str]]):
        root.mkdir(parents=True, exist_ok=True)
        self.root = root
        (root / "plan.json").write_text(json.dumps(plan))
        script = root / "fake_dsh.py"
        script.write_text(FAKE_DSH.format(root=str(root)))
        self.cli = root / "dsh"
        self.cli.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{script}" "$@"\n')
        self.cli.chmod(0o755)

    def calls(self, key: str = "") -> int:
        path = self.root / ("calls." + ("".join(c for c in key if c.isalnum()) or "all"))
        return json.loads(path.read_text()) if path.exists() else 0

    def prompts(self, key: str = "") -> list[str]:
        path = self.root / "prompts.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        return [row["prompt"] for row in rows if row["key"] == key]

    def client(self, **route: str) -> DshModelClient:
        """The client on the ``dsh`` backend, or on the route given (a claude_code one, for
        a step whose policy only Claude Code runs): the scripted ``dsh`` answers either."""
        route = route or {"worker_backend": "dsh", "provider": "p", "model": "m"}
        return DshModelClient(**route, dsh_cli=str(self.cli), attempts=1, timeout_s=60)


def _solver(node_id: str = "solve", prompt: str = "Solve.", writes: str = "answer.txt",
            **fields: Any) -> nn.Node:
    return nn.Node(node_id, "agent", prompt_template=prompt, writes=(writes,), tool_policy="none",
                   role="solver", **fields)


def _data(entry: str, exit_: str) -> nn.Node:
    return nn.Node("data", "data", subgraph_entry=entry, subgraph_exit=exit_,
                   writes=(CURRENT_ITEM,), produces=("item_scores",), task_ref=TASK)


def _straight(**solver: Any) -> nn.Graph:
    """data -> [solve] -> report: the solver is the whole pass."""
    graph = nn.Graph()
    graph.add(_data("solve", "solve"))
    graph.add(_solver(**solver))
    graph.add(nn.Node("report", "op", call="loop_ops:noop"))
    graph.connect("data", "report")
    return graph


def _looped() -> nn.Graph:
    """data -> [solve -> check (reloop solve | proceed score)] -> report."""
    graph = nn.Graph()
    graph.add(_data("solve", "score"))
    graph.add(_solver())
    graph.add(nn.Node("check", "gate", evaluator="crash_ops:check", reads=("answer.txt",),
                      max_iterations=2))
    graph.add(nn.Node("score", "op", call="crash_ops:score", reads=("answer.txt",),
                      writes=("item_result.json",)))
    graph.add(nn.Node("report", "op", call="loop_ops:noop"))
    graph.connect("solve", "check")
    graph.connect("check", "solve", condition="reloop")
    graph.connect("check", "score", condition="proceed")
    graph.connect("data", "report")
    return graph


def _forked(pick: str = "crash_ops:pick", reads: tuple[str, ...] = ()) -> nn.Graph:
    """data -> [entry -> fork (a, b) -> join -> pick] -> report: two attempts, one pick."""
    graph = nn.Graph()
    graph.add(_data("entry", "pick"))
    graph.add(nn.Node("entry", "op", call="loop_ops:noop"))
    graph.add(nn.Node("fork", "fork", targets=("a", "b")))
    graph.add(_solver("a", "Angle A.", "a.txt"))
    graph.add(_solver("b", "Angle B.", "b.txt"))
    graph.add(nn.Node("join", "join", sources=("a", "b")))
    graph.add(nn.Node("pick", "op", call=pick, reads=("a.txt", "b.txt", *reads),
                      writes=("item_result.json",)))
    graph.add(nn.Node("report", "op", call="loop_ops:noop"))
    graph.connect("entry", "fork")
    graph.connect("fork", "join")
    graph.connect("a", "join")
    graph.connect("b", "join")
    graph.connect("join", "pick")
    graph.connect("data", "report")
    return graph


def _walker(graph: nn.Graph, run: Path, dsh: Scripted) -> list[dict[str, Any]]:
    result = execute(graph, run, model=dsh.client(), max_steps=400)
    assert result.exit_ok and not result.halted, result.error
    return result.facts["item_scores"]


def _spine(graph: nn.Graph, run: Path, tmp_path: Path, dsh: Scripted) -> list[dict[str, Any]]:
    """Lower ``graph`` with dispatched workers, as a run on DSH does, and drive it through
    the real spine drain; return the run's item scores."""
    run.mkdir(parents=True, exist_ok=True)
    state = {"graph": graph.to_state()}
    lowering.write_declarations(state, run)

    def dispatched(workflow: Any) -> Any:
        return workers.lower_workflow(workflow, tmp_path / f"specs-{run.name}", dsh.client().context(),
                                      lowering.node_declarations(state))

    graph_path, _ = lowering.write_mode_graph(state, tmp_path / f"graphs-{run.name}", name="crash",
                                              transform=dispatched)
    responses = tmp_path / f"responses-{run.name}.json"
    responses.write_text("{}")
    env = {key: value for key, value in os.environ.items() if key != "REFACTORY_WORKER_CONTEXT"}
    env.update(REFACTORY_WORKDIR=str(run), PYTHONPATH=str(HERE),
               PATH=f"{PYTHON_BIN}:{env.get('PATH', '')}")
    done = subprocess.run(
        [str(NODE), "--import", "tsx/esm", str(DRAIN_AGENT), str(graph_path), str(run),
         f"{PYTHON_BIN}/python", "60000", str(responses)],
        capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=300, env=env)
    assert done.returncode == 0, f"stdout: {done.stdout[-2000:]}\nstderr: {done.stderr[-3000:]}"
    return json.loads((run / "facts.json").read_text())["item_scores"]


def _run(runtime: str, graph: nn.Graph, tmp_path: Path, dsh: Scripted) -> tuple[list, Path]:
    run = tmp_path / runtime
    if runtime == "walker":
        return _walker(graph, run, dsh), run
    return _spine(graph, run, tmp_path, dsh), run


def _keys(records: list[dict[str, Any]]) -> list[tuple[str, bool, float, Any]]:
    return sorted((str(r["id"]), bool(r["passed"]), float(r.get("score") or 0), r.get("error_kind"))
                  for r in records)


def _pass(run: Path, item: str) -> Path:
    [path] = list(run.glob(f"passes/data/{item}_*"))
    return path


def _events(directory: Path, kind: str) -> list[dict[str, Any]]:
    path = directory / ".refactory/events.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return [row for row in rows if row.get("kind") == kind]


def _sessions(directory: Path) -> list[str]:
    """The state of every model session the pass started, from its worker receipts."""
    return sorted(json.loads(path.read_text())["state"]
                  for path in (directory / ".refactory/workers").glob("worker-*.json"))


RIGHT = [(str(i), True, 1.0, None) for i in range(4)]
RUNTIMES = ["walker", pytest.param("spine", marks=needs_spine)]


# ── a crash is retried, and the item is scored ───────────────────────────────


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_crashed_step_is_retried_and_its_item_scored(tmp_path, runtime):
    """[both runtimes] Item 0's first session fails in the product (an empty result); its
    fresh retry answers. Every item is scored, and the retry is recorded and counted (one
    worker receipt per session). No output-limit note: it was not the output limit."""
    dsh = Scripted(tmp_path / "dsh", {"": [WORKER_CRASH, "right"]})
    scores, run = _run(runtime, _straight(), tmp_path, dsh)
    assert _keys(scores) == RIGHT
    assert dsh.calls() == 5
    assert not any(OUTPUT_LIMIT_NOTE in prompt for prompt in dsh.prompts())
    item = _pass(run, "0")
    [retried] = _events(item, RETRY_EVENT)
    assert retried["reason"] == "crash" and "crashed" in retried["summary"]
    assert "category: invalid-result" in retried["error"]
    assert _sessions(item) == ["completed", "failed"]


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_an_output_limit_is_not_retried_and_leaves_no_answer(tmp_path, runtime):
    """[both runtimes] Running out of output is the model failing the question: by default
    it is not retried. The step has no answer (cause ``output_limit``, one session), the
    item is graded without it, and its siblings are scored."""
    dsh = Scripted(tmp_path / "dsh", {"": [OUTPUT_LIMIT, "right"]})
    scores, run = _run(runtime, _straight(), tmp_path, dsh)
    assert _keys(scores) == [("0", False, 0.0, None), *RIGHT[1:]]
    assert dsh.calls() == 4
    item = _pass(run, "0")
    assert _events(item, RETRY_EVENT) == []
    [record] = [r for r in scores if str(r["id"]) == "0"]
    assert record["missing_steps"]["solve"]["cause"] == "output_limit"
    assert record["missing_steps"]["solve"]["sessions"] == 1
    assert "output limit reached after 128000 output tokens" in record["missing_steps"]["solve"]["error"]


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_an_opted_in_output_limit_is_retried_and_told_it_ran_out_of_room(tmp_path, runtime):
    """[both runtimes] A step that declares ``retry.on: ["output_limit"]`` gets a fresh
    session after the output limit, and that session's prompt says the last one ran out of
    room."""
    dsh = Scripted(tmp_path / "dsh", {"": [OUTPUT_LIMIT, "right"]})
    scores, run = _run(runtime, _straight(retry={"on": ["crash", "output_limit"], "times": 2}),
                       tmp_path, dsh)
    assert _keys(scores) == RIGHT
    assert dsh.calls() == 5
    first, second, *rest = dsh.prompts()
    assert OUTPUT_LIMIT_NOTE not in first and OUTPUT_LIMIT_NOTE in second
    assert not any(OUTPUT_LIMIT_NOTE in prompt for prompt in rest)
    [retried] = _events(_pass(run, "0"), RETRY_EVENT)
    assert retried["reason"] == "output_limit" and "output limit" in retried["summary"]


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_turn_cap_is_not_retried_and_leaves_no_answer(tmp_path, runtime):
    """[both runtimes] Using the whole turn cap is the model failing the question: by
    default it is not retried. The step has no answer (cause ``turn_cap``, one session),
    the item is graded without it, and its siblings are scored."""
    dsh = Scripted(tmp_path / "dsh", {"": [TURN_CAP, "right"]})
    scores, run = _run(runtime, _straight(), tmp_path, dsh)
    assert _keys(scores) == [("0", False, 0.0, None), *RIGHT[1:]]
    assert dsh.calls() == 4
    item = _pass(run, "0")
    assert _events(item, RETRY_EVENT) == []
    [record] = [r for r in scores if str(r["id"]) == "0"]
    assert record["missing_steps"]["solve"]["cause"] == "turn_cap"
    assert record["missing_steps"]["solve"]["sessions"] == 1
    assert "category: limit" in record["missing_steps"]["solve"]["error"]


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_an_opted_in_turn_cap_is_retried_and_told_it_ran_out_of_turns(tmp_path, runtime):
    """[both runtimes] A step that declares ``retry.on: ["turn_cap"]`` gets a fresh
    session after the turn cap, and that session's prompt says the last one ran out of
    turns."""
    dsh = Scripted(tmp_path / "dsh", {"": [TURN_CAP, "right"]})
    scores, run = _run(runtime, _straight(retry={"on": ["crash", "turn_cap"], "times": 2}),
                       tmp_path, dsh)
    assert _keys(scores) == RIGHT
    assert dsh.calls() == 5
    first, second, *rest = dsh.prompts()
    assert TURN_CAP_NOTE not in first and TURN_CAP_NOTE in second
    assert not any(TURN_CAP_NOTE in prompt for prompt in rest)
    [retried] = _events(_pass(run, "0"), RETRY_EVENT)
    assert retried["reason"] == "turn_cap" and "turn cap" in retried["summary"]


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_real_turn_cap_with_category_unknown_is_classified_by_receipt(tmp_path, runtime):
    """[both runtimes] The real production shape: ``category: unknown`` in the error text
    but ``turn_limit_reached`` in the worker receipt. The receipt wins: classified as
    ``turn_cap``, not retried, step has no answer."""
    dsh = Scripted(tmp_path / "dsh", {"": [TURN_CAP_REAL, "right"]})
    scores, run = _run(runtime, _straight(), tmp_path, dsh)
    assert _keys(scores) == [("0", False, 0.0, None), *RIGHT[1:]]
    assert dsh.calls() == 4
    item = _pass(run, "0")
    assert _events(item, RETRY_EVENT) == []
    [record] = [r for r in scores if str(r["id"]) == "0"]
    assert record["missing_steps"]["solve"]["cause"] == "turn_cap"
    assert record["missing_steps"]["solve"]["sessions"] == 1


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_step_whose_retries_all_crash_is_missing_and_its_item_still_scored(tmp_path, runtime):
    """[both runtimes] Every session of item 0 crashes: after `PASS_RETRY_TIMES` retries the
    step is missing, the item is graded without an answer (0, no error), and its siblings
    are scored. A product failure that is not the output limit adds no note."""
    dsh = Scripted(tmp_path / "dsh", {"": [WORKER_CRASH] * (1 + PASS_RETRY_TIMES) + ["right"]})
    scores, run = _run(runtime, _straight(), tmp_path, dsh)
    assert _keys(scores) == [("0", False, 0.0, None), *RIGHT[1:]]
    assert dsh.calls() == 1 + PASS_RETRY_TIMES + 3
    assert not any(OUTPUT_LIMIT_NOTE in prompt for prompt in dsh.prompts())
    item = _pass(run, "0")
    assert "solve crashed 3 times" in (item / "reviews/solve-missing.txt").read_text()
    [record] = [r for r in scores if str(r["id"]) == "0"]
    assert record["missing_steps"]["solve"]["cause"] == "crash"
    assert record["missing_steps"]["solve"]["sessions"] == 1 + PASS_RETRY_TIMES
    assert "solve crashed 3 times" in record["missing_steps"]["solve"]["error"]
    assert len(_events(item, RETRY_EVENT)) == PASS_RETRY_TIMES
    assert _sessions(item) == ["failed"] * (1 + PASS_RETRY_TIMES)


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_crash_in_a_loop_is_an_attempt_its_gate_relooops_on(tmp_path, runtime):
    """[both runtimes] Item 0's solver crashes through its retries; the checker gate sees
    no answer and sends it back, and the next visit answers. The reloop's prompt carries the
    gate's reason."""
    dsh = Scripted(tmp_path / "dsh", {"": [WORKER_CRASH] * (1 + PASS_RETRY_TIMES) + ["right"]})
    scores, run = _run(runtime, _looped(), tmp_path, dsh)
    assert _keys(scores) == RIGHT
    assert dsh.calls() == 1 + PASS_RETRY_TIMES + 4
    reloop = dsh.prompts()[1 + PASS_RETRY_TIMES]
    assert "there is no answer" in reloop and OUTPUT_LIMIT_NOTE not in reloop
    # It answered on the reloop, so it is no longer missing.
    assert not (_pass(run, "0") / "reviews/solve-missing.txt").exists()
    assert all("missing_steps" not in record for record in scores)


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_an_output_limit_in_a_loop_is_recovered_by_the_gate(tmp_path, runtime):
    """[both runtimes] The structure recovers what the runtime does not retry: item 0's
    solver runs out of output, the checker gate sees no answer and sends it back, and the
    second visit answers."""
    dsh = Scripted(tmp_path / "dsh", {"": [OUTPUT_LIMIT, "right"]})
    scores, run = _run(runtime, _looped(), tmp_path, dsh)
    assert _keys(scores) == RIGHT
    assert dsh.calls() == 5
    reloop = dsh.prompts()[1]
    assert "there is no answer" in reloop and OUTPUT_LIMIT_NOTE not in reloop


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_crashed_fork_branch_does_not_sink_its_sibling(tmp_path, runtime):
    """[both runtimes] Branch ``a`` crashes on every item, through its retries; branch ``b``
    answers. The join goes on with ``a`` missing, the pick sees one answer, and every item
    is scored."""
    dsh = Scripted(tmp_path / "dsh", {"Angle A.": [WORKER_CRASH], "Angle B.": ["right"], "": ["?"]})
    scores, run = _run(runtime, _forked(), tmp_path, dsh)
    assert _keys(scores) == RIGHT
    assert dsh.calls("Angle A.") == 4 * (1 + PASS_RETRY_TIMES)
    assert dsh.calls("Angle B.") == 4
    for item in "0123":
        assert json.loads((_pass(run, item) / "item_result.json").read_text())["answered"] == 1
        assert (_pass(run, item) / "reviews/a-missing.txt").exists()
    assert all(set(record["missing_steps"]) == {"a"} for record in scores)


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_genuine_error_after_a_missing_step_is_still_an_error(tmp_path, runtime):
    """[both runtimes] Branch ``a`` (``a.txt``) goes missing, and the pick then fails on its
    own bug, reading ``metadata.txt``. That error names no output of ``a`` -- ``a.txt`` is
    only a substring of ``metadata.txt`` -- so the item fails with it, not "no answer"."""
    dsh = Scripted(tmp_path / "dsh", {"Angle A.": [WORKER_CRASH], "Angle B.": ["right"], "": ["?"]})
    scores, _ = _run(runtime, _forked("crash_ops:pick_with_metadata", (CURRENT_ITEM,)), tmp_path, dsh)
    [buggy] = [r for r in scores if str(r["id"]) == "0"]
    assert buggy["error_kind"] is not None and "metadata.txt" in buggy["error_text"], buggy
    assert not str(buggy.get("fail_reason") or "").startswith("no answer")
    # The other items, with the same branch missing, are graded from b's answer.
    assert _keys([r for r in scores if str(r["id"]) != "0"]) == RIGHT[1:]


def test_a_missing_output_is_named_only_whole():
    from refactory_dsh.items import _names

    assert _names("FileNotFoundError: [Errno 2] No such file: '/tmp/p/a.txt'", "a.txt")
    assert _names("required input is missing: a.txt", "a.txt")
    assert not _names("No such file: '/tmp/p/metadata.txt'", "a.txt")
    assert not _names("No such file: 'draft_answer.txt'", "answer.txt")
    assert not _names("No such file: 'answer_a.txt'", "answer_a")


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_declared_times_zero_turns_the_default_off(tmp_path, runtime):
    """[both runtimes] ``retry: {"times": 0}`` restores the old behaviour: the crash is not
    retried and fails its item."""
    dsh = Scripted(tmp_path / "dsh", {"": [WORKER_CRASH, "right"]})
    scores, _ = _run(runtime, _straight(retry={"times": 0}), tmp_path, dsh)
    [(item, passed, score, kind), *rest] = _keys(scores)
    assert (item, passed, score) == ("0", False, 0.0) and kind is not None
    assert rest == RIGHT[1:]
    assert dsh.calls() == 4


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_transport_failure_is_not_a_crash_and_still_fails_its_item(tmp_path, runtime):
    """[both runtimes] A wire that keeps failing (a provider error, not an outage the
    client waits out) is not retried as a crash and does not become a missing step: the
    item fails with an error, as before."""
    dsh = Scripted(tmp_path / "dsh", {"": ["dsh: TRANSPORT: 500 Internal Server Error", "right"]})
    scores, run = _run(runtime, _straight(), tmp_path, dsh)
    [(item, passed, score, kind), *rest] = _keys(scores)
    assert (item, passed, score) == ("0", False, 0.0) and kind is not None
    assert rest == RIGHT[1:]
    assert dsh.calls() == 4
    assert _events(_pass(run, "0"), RETRY_EVENT) == []
    assert not (_pass(run, "0") / "reviews/solve-missing.txt").exists()


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_network_outage_is_waited_out_and_the_item_is_scored(tmp_path, runtime):
    """[both runtimes] The proxy drops the first session (an outage, not a model failure):
    the model client waits it out and asks again inside the same step, without using an
    attempt (the client has one) or a node retry, and the item is scored. The outage is
    traced in the item's pass (`model.NETWORK_WAIT_EVENT`)."""
    from refactory_dsh.model import NETWORK_WAIT_EVENT

    dsh = Scripted(tmp_path / "dsh", {"": ["dsh: TRANSPORT: socket hang up", "right"]})
    scores, run = _run(runtime, _straight(), tmp_path, dsh)
    assert _keys(scores) == RIGHT
    assert dsh.calls() == 5
    assert _events(_pass(run, "0"), RETRY_EVENT) == []
    states = [event["state"] for event in _events(_pass(run, "0"), NETWORK_WAIT_EVENT)]
    assert states == ["waiting", "recovered"]


RATE_LIMITED = ("dsh: worker error: Product subagent failure (product: Claude Code; stage: "
                "query-run; category: invalid-result; exit code: 1): the result was an error "
                'after 0 output tokens: API Error: 429 {"type":"error","error":{"type":'
                '"rate_limit_error","message":"rate limited"}}')


def test_a_product_detail_never_makes_the_client_replay_a_session_with_tools(tmp_path):
    """The product failure's detail may quote the provider's 429. On the dsh backend, where
    the client replays a transport failure, a session with tools must still run once:
    only the fixed facts and the wire's own errors decide a replay."""
    from refactory_dsh.model import is_retryable_failure

    assert not is_retryable_failure(RATE_LIMITED)
    assert is_retryable_failure("dsh: TRANSPORT: 429 rate limit")
    dsh = Scripted(tmp_path / "dsh", {"": [RATE_LIMITED, "right"]})
    client = DshModelClient(worker_backend="dsh", provider="p", model="m", dsh_cli=str(dsh.cli),
                            attempts=3, retry_window_s=0, timeout_s=60).with_tool_policy("")
    with pytest.raises(RuntimeError) as caught:
        client.complete("Edit the file", workdir=tmp_path / "run")
    assert dsh.calls() == 1
    assert getattr(caught.value, "kind", None) == "transport"


def test_the_optimizer_sees_no_answer_items_apart_from_wrong_ones():
    from refactory_dsh.optim.base import _item_evidence

    records = [
        {"id": "1", "passed": True, "score": 1.0, "error_text": None},
        {"id": "2", "passed": False, "score": 0.0, "error_text": None, "fail_reason": "B is wrong"},
        {"id": "3", "passed": False, "score": 0.0, "error_text": None, "fail_reason": "no answer",
         "missing_steps": {"solve": {"cause": "output_limit", "sessions": 3, "error": "x"}}},
    ]
    text = "\n".join(_item_evidence(records))
    assert "1 passed, 1 answered wrong, 1 had no answer (a step gave none; cause below), 0 failed" in text
    assert "| 3 | solve | ran out of output without answering | 3 |" in text
    assert "not a wrong answer" in text


def test_the_optimizer_sees_turn_cap_items_as_no_answer():
    from refactory_dsh.optim.base import _item_evidence

    records = [
        {"id": "1", "passed": True, "score": 1.0, "error_text": None},
        {"id": "2", "passed": False, "score": 0.0, "error_text": None, "fail_reason": "no answer",
         "missing_steps": {"solve": {"cause": "turn_cap", "sessions": 1, "error": "used its turn cap"}}},
    ]
    text = "\n".join(_item_evidence(records))
    assert "1 had no answer" in text
    assert "| 2 | solve | used its whole turn cap without finishing | 1 |" in text
    assert "not retried" in text


# ── outside a data pass: unchanged ──────────────────────────────────────────


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_outside_a_data_pass_a_crash_is_not_retried(tmp_path, runtime):
    """[both runtimes] A crashed agent step that is not in a data pass fails as before:
    one session, no retry, no missing record. (A guard: it passes on main too.)"""
    graph = _unpassed()
    dsh = Scripted(tmp_path / "dsh", {"": [WORKER_CRASH, "right"]})
    run = tmp_path / runtime
    run.mkdir()
    if runtime == "walker":
        result = execute(graph, run, model=dsh.client(), max_steps=50)
        assert not result.exit_ok and "category: invalid-result" in (result.error or "")
    else:
        state = {"graph": graph.to_state()}
        lowering.write_declarations(state, run)
        lowered = workers.lower_workflow(lowering.to_workflow(state), tmp_path / "specs",
                                         dsh.client().context(), lowering.node_declarations(state))
        assert lowered.nodes["solve"].retry is None
        assert getattr(lowered.nodes["solve"], "missing_on_crash", None) is None
        env = {key: value for key, value in os.environ.items() if key != "REFACTORY_WORKER_CONTEXT"}
        done = subprocess.run(lowered.nodes["solve"].dispatch_command.split(), cwd=run, env=env,
                              capture_output=True, text=True, timeout=120)
        assert done.returncode != 0 and "category: invalid-result" in done.stderr
    assert dsh.calls() == 1
    assert _events(run, RETRY_EVENT) == []
    assert not (run / "reviews/solve-missing.txt").exists()


def _unpassed() -> nn.Graph:
    graph = nn.Graph()
    graph.add(_solver())
    graph.add(nn.Node("after", "op", call="loop_ops:noop"))
    graph.connect("solve", "after")
    return graph


# ── the rule, as the lowering hands it to the spine ─────────────────────────


def test_the_rule_resolves_from_the_graph_and_lowers_to_the_spine():
    assert _unpassed().retry_rule("solve") is None and not _unpassed().missing_on_crash("solve")
    graph = _straight()
    assert graph.retry_rule("solve") == {"on": ["crash"], "times": PASS_RETRY_TIMES, "timeout_factor": 1}
    # A timeout is not retried by default: the node's bound stays its author's.
    assert _straight(timeout_s=30).retry_rule("solve")["on"] == ["crash"]
    # A declared rule wins; times 0 is none.
    declared = _straight(retry={"on": ["crash"], "times": 1})
    assert declared.retry_rule("solve") == {"on": ["crash"], "times": 1, "timeout_factor": 2}
    assert _straight(retry={"times": 0}).retry_rule("solve") is None
    assert not _straight(retry={"times": 0}).missing_on_crash("solve")
    # A tool-using step that may change shared state gets no default.
    shared = nn.Graph()
    shared.add(_data("solve", "solve"))
    shared.add(nn.Node("solve", "agent", prompt_template="Solve.", writes=("answer.txt",)))
    assert shared.retry_rule("solve") is None and not shared.missing_on_crash("solve")

    lowered = lowering.to_workflow({"graph": graph.to_state()}).to_dict()["nodes"]["solve"]
    assert lowered["retry"] == {"on": ["crash"], "times": PASS_RETRY_TIMES, "timeout_factor": 1}
    assert lowered["missing_on_crash"] is True
    declarations = lowering.node_declarations({"graph": graph.to_state()})["solve"]
    assert declarations["missing_on_crash"] is True and declarations["retry"]["on"] == ["crash"]


def test_a_crash_retry_without_a_node_bound_reserves_every_session_on_the_spine(tmp_path):
    """The spine's command outlasts every session a crash retry may start: each one's
    harness backstop (the session has no wall) plus the dispatch overhead, and one more
    for the session a no-tools solver whose reply writes out tool calls is asked again in."""
    from refactory_dsh.model import NODE_DISPATCH_OVERHEAD_S

    graph = _straight()
    state = {"graph": graph.to_state()}
    client = DshModelClient(worker_backend="dsh", provider="p", model="m", timeout_s=60, attempts=1,
                            backstop_s=500)
    lowered = workers.lower_workflow(lowering.to_workflow(state), tmp_path, client.context(),
                                     lowering.node_declarations(state))
    one = 500 + NODE_DISPATCH_OVERHEAD_S
    assert lowered.nodes["solve"].command_timeout_s == (2 + PASS_RETRY_TIMES) * one


def test_which_failures_are_crashes():
    from refactory_dsh.model import CompletionFailed, failure_kind as cause_kind
    from refactory_dsh.node_retry import failure_kind

    assert cause_kind(OUTPUT_LIMIT) == "output_limit"
    assert cause_kind("dsh: max-tokens: the model reached its output token limit") == "output_limit"
    assert cause_kind(WORKER_CRASH) == "worker"
    assert cause_kind("dsh: provider error: 401 authentication failed") == "setup"
    assert cause_kind("dsh: QUOTA: Insufficient Balance") == "setup"
    assert cause_kind("API Error: 402 Payment Required: exceeded your current quota") == "setup"
    assert cause_kind("dsh: worker error: Product subagent failure (product: Claude Code; "
                      "stage: query-run; category: invalid-result; exit code: 1): the result "
                      "was an error after 0 output tokens: Not logged in · Please run /login") == "setup"
    assert cause_kind("TRANSPORT: socket hang up") == "transport"
    # A provider failure a product result reports is the wire's, not a crash.
    assert cause_kind("dsh: worker error: Product subagent failure (product: Claude Code; "
                      "stage: query-run; category: invalid-result; exit code: 1): the result "
                      "was an error after 0 output tokens: API Error: 529 overloaded") == "transport"
    assert failure_kind(CompletionFailed("model completion failed on the wire 3 time(s)",
                                         kind="transport")) is None
    assert failure_kind(CompletionFailed("model completion failed (exit 1): x", kind="worker")) == "crash"
    assert failure_kind(CompletionFailed("model completion failed (exit 1): x", kind="output_limit")) == "output_limit"
    assert cause_kind(TURN_CAP) == "turn_cap"
    # The real production error text says category: unknown -- the error text alone
    # classifies it as a worker crash; the receipt's turn_limit_reached elevates it.
    real_error = TURN_CAP_REAL.split(" turn_limit_reached:")[0]
    assert cause_kind(real_error) == "worker", "category: unknown is a crash by text alone"
    assert failure_kind(CompletionFailed("model completion failed (exit 1): x", kind="turn_cap")) == "turn_cap"
    assert failure_kind(CompletionFailed("model completion failed (exit 1): x", kind="setup")) is None
    # A bare status code inside a token count is not an HTTP 429.
    from refactory_dsh.model import is_transport_failure
    assert not is_transport_failure("output limit reached after 142903 output tokens")
    assert is_transport_failure("status 429 too many requests")
    # DNS-level ENOTFOUND is transport; Python errors that contain it are not.
    assert is_transport_failure("getaddrinfo ENOTFOUND api.example.com")
    assert not is_transport_failure("ModuleNotFoundError: No module named 'foo'")
    assert not is_transport_failure("FileNotFoundError: [Errno 2] No such file or directory")
    # is_infrastructure_failure: enotfound must not match inside FileNotFoundError.
    from refactory_dsh.model import is_infrastructure_failure
    assert is_infrastructure_failure("getaddrinfo ENOTFOUND api.example.com")
    assert not is_infrastructure_failure("FileNotFoundError: [Errno 2] No such file or directory")

    # Rate limits (429) are transport, not setup — they are retried on the wire.
    # Both runtimes share model.failure_kind for classification.
    for rate_limit_msg in (
        "API Error: 429 rate_limit_error: This request would exceed the rate limit for your organization",
        "dsh: worker failed: 429 Too Many Requests",
        "Rate Limit Reached",
        "429 rate limit reached for requests",
        "Error code: 429 - Rate limit reached for requests on tokens per min (TPM)",
    ):
        assert cause_kind(rate_limit_msg) == "transport", f"rate limit must be transport: {rate_limit_msg}"
    # Billing failures stay setup (persistent, not retried).
    for billing_msg in (
        "dsh: QUOTA: Insufficient Balance",
        "insufficient_quota: you have exceeded your usage quota",
        "API Error: 402 Payment Required: exceeded your current quota",
        "out of credit: please top up your account",
    ):
        assert cause_kind(billing_msg) == "setup", f"billing must be setup: {billing_msg}"
    # A 429 CompletionFailed is transport — node_retry does not retry it (the wire does).
    assert failure_kind(CompletionFailed("model completion failed on the wire 3 time(s)",
                                         kind="transport")) is None


def test_the_optimizer_is_told_what_a_crash_does():
    from refactory_dsh.nn import edits as nn_edits
    from refactory_dsh.optim.base import composition_section

    state = _looped().to_state()
    nodes = [{"id": key, **value} for key, value in state["nodes"].items()]
    text = "\n".join(composition_section(nn_edits.catalogue(), nodes, state["edges"]))
    assert "**crashes**" in text and "fresh session" in text and "no answer" in text
    assert "**running out of output**" in text and "model failing that question" in text
    assert "**running out of turns**" in text
    assert "It is not retried" in text
    assert "vote" not in text and "Address it" not in text, "the fact, not a remedy"


# ── the outer loop: a flaky candidate is still scored on every item ─────────


class _Flaky:
    """A walker model whose every other session crashes the way the model client
    reports a product failure."""

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, prompt: str, **_: Any) -> str:
        from refactory_dsh import model

        self.calls += 1
        if self.calls % 2 == 0:
            crash = getattr(model, "CompletionFailed", RuntimeError)
            raise crash(f"model completion failed (exit 1): {WORKER_CRASH}")
        return "<answer>A</answer>"

    def for_node(self, node_id: str, role: str | None = None) -> "_Flaky":
        return self

    def with_tool_policy(self, policy: str) -> "_Flaky":
        return self

    def with_wall(self, seconds: Any) -> "_Flaky":
        return self

    def route(self) -> dict[str, Any]:
        return {"worker_backend": "dsh"}


def test_an_outer_loop_evaluation_scores_every_item_of_a_flaky_candidate(tmp_path, monkeypatch):
    """[outer loop, walker] Half the solver's sessions crash; each crash is retried, so the
    evaluation records a score and no error for every item, and the crashed sessions are
    counted among the model calls."""
    from refactory_dsh.loop import Loop, LoopConfig

    from test_search_shakedown import _all_a_items

    monkeypatch.setenv("LIVEMATH_DATA_PATH", str(_all_a_items(tmp_path)))
    model = _Flaky()
    config = LoopConfig(epochs=1, batch_size=1, max_evaluations=1, optimizer="random",
                        seed=42, runs_root=tmp_path / "run", holdout=0.0)
    Loop("livemath/solver", config, project=Path("."), model=model).run()
    records = [record for trial in sorted((tmp_path / "run" / "runs").iterdir())
               for record in json.loads((trial / "item_records.json").read_text())]
    assert records
    assert [record["error_kind"] for record in records] == [None] * len(records)
    assert all(record["score"] is not None for record in records)
    # Every item answered once, and every crash before it was a session of its own.
    assert model.calls == 2 * len(records) - 1


def test_outside_data_passes_the_shipped_modes_are_unchanged():
    """Every shipped mode: a node outside a data pass runs exactly its declared rule (design
    mode's builder and verifier) or none, and is never missing on a crash; only agent steps
    in a data pass get the default."""
    from test_lowering_smoke import _mode_classes

    defaulted: dict[str, list[str]] = {}
    for key, mode_cls in _mode_classes():
        graph = nn.Graph.from_state(mode_cls().state_dict()["graph"])
        for node_id, node in graph.nodes.items():
            rule = graph.retry_rule(node_id)
            if graph.in_data_pass(node_id):
                if node.retry is None and rule is not None:
                    defaulted.setdefault(key, []).append(node_id)
                continue
            assert rule == node.retry, (key, node_id)
            assert not graph.missing_on_crash(node_id), (key, node_id)
    # The no-tools solvers of the outer-loop task modes get it.
    assert "livemath-solver" in defaulted


# ── a step after a no-answer step: the item has no answer, the run goes on ──


def _required(parallelism: int = 1, requires: tuple[str, ...] = ("answer.txt",)) -> nn.Graph:
    """data -> [solve -> extract] -> report, where ``extract`` declares ``requires`` as
    required inputs: the Countdown seed's shape."""
    graph = nn.Graph()
    graph.add(nn.Node("data", "data", subgraph_entry="solve", subgraph_exit="extract",
                      writes=(CURRENT_ITEM,), produces=("item_scores",), task_ref=TASK,
                      parallelism=parallelism))
    graph.add(_solver())
    graph.add(nn.Node("extract", "op", call="crash_ops:extract", reads=requires,
                      required_reads=requires, writes=("item_result.json",)))
    graph.add(nn.Node("report", "op", call="loop_ops:noop"))
    graph.connect("solve", "extract")
    graph.connect("data", "report")
    return graph


@pytest.mark.parametrize("parallelism", [1, 2])
@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_required_input_its_missing_step_never_made_ends_the_item_not_the_run(
        tmp_path, runtime, parallelism):
    """[both runtimes, one and several items at once] One item's solve runs out of output;
    the next step declares ``answer.txt`` a required input, so it cannot run. That item has
    no answer (scored 0, no error); the run still succeeds, and its score is passed/total.
    Concurrent items once let that step's failure fail the whole run, so no candidate with
    a no-answer item could be ranked."""
    dsh = Scripted(tmp_path / "dsh", {"": [OUTPUT_LIMIT, "right"]})
    scores, _ = _run(runtime, _required(parallelism), tmp_path, dsh)
    assert dsh.calls() == 4
    [unanswered] = [r for r in scores if not r["passed"]]
    assert (unanswered["score"], unanswered["error_kind"], unanswered["error_text"]) == (0.0, None, None)
    assert unanswered["missing_steps"]["solve"]["cause"] == "output_limit"
    assert unanswered["fail_reason"] == "no answer: solve reached its output limit without answering"
    assert sorted((r["passed"], r["score"], r["error_kind"]) for r in scores) == [
        (False, 0.0, None), *[(True, 1.0, None)] * 3]
    assert sum(r["score"] for r in scores) / len(scores) == 0.75


@pytest.mark.parametrize("parallelism", [1, 2])
@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_required_input_nothing_went_missing_for_is_still_an_error(tmp_path, runtime, parallelism):
    """[both runtimes] Every solve answers, but the step before ``extract`` fails to write
    ``notes.txt``, which ``extract`` requires, on item 0: a bug, not a missing answer. That
    item fails with the error; the others are scored."""
    graph = nn.Graph()
    graph.add(nn.Node("data", "data", subgraph_entry="solve", subgraph_exit="extract",
                      writes=(CURRENT_ITEM,), produces=("item_scores",), task_ref=TASK,
                      parallelism=parallelism))
    graph.add(_solver())
    graph.add(nn.Node("note", "op", call="crash_ops:note_unless_first", reads=(CURRENT_ITEM,),
                      writes=("notes.txt",)))
    graph.add(nn.Node("extract", "op", call="crash_ops:extract", reads=("answer.txt", "notes.txt"),
                      required_reads=("answer.txt", "notes.txt"), writes=("item_result.json",)))
    graph.add(nn.Node("report", "op", call="loop_ops:noop"))
    graph.connect("solve", "note")
    graph.connect("note", "extract")
    graph.connect("data", "report")
    dsh = Scripted(tmp_path / "dsh", {"": ["right"]})
    scores, _ = _run(runtime, graph, tmp_path, dsh)
    [buggy] = [r for r in scores if str(r["id"]) == "0"]
    assert buggy["error_kind"] is not None and "notes.txt" in buggy["error_text"], buggy
    assert "missing_steps" not in buggy
    assert not str(buggy.get("fail_reason") or "").startswith("no answer")
    assert _keys([r for r in scores if str(r["id"]) != "0"]) == RIGHT[1:]


class _OutOfRoom:
    """A walker model whose first session runs out of output, as the model client
    reports it; every other session answers. Safe to share, so items run at once."""

    thread_safe = True

    def __init__(self) -> None:
        import threading

        self.calls = 0
        self._lock = threading.Lock()

    def complete(self, prompt: str, **_: Any) -> str:
        from refactory_dsh.model import CompletionFailed

        with self._lock:
            self.calls += 1
            first = self.calls == 1
        if first:
            raise CompletionFailed(f"model completion failed (exit 1): {OUTPUT_LIMIT}",
                                   kind="output_limit")
        return "right"

    def for_node(self, node_id: str, role: str | None = None) -> "_OutOfRoom":
        return self

    def with_tool_policy(self, policy: str) -> "_OutOfRoom":
        return self

    def with_wall(self, seconds: Any) -> "_OutOfRoom":
        return self

    def route(self) -> dict[str, Any]:
        return {"worker_backend": "dsh"}


class Required(nn.Mode):
    """Solve, then a step that requires its answer. At module level: the loop loads a mode
    from its own source file."""

    name = "required_probe"

    def build(self) -> nn.Graph:
        from test_parts import TASK_REF

        graph = nn.Graph()
        graph.add(nn.Node("data", "data", subgraph_entry="solve", subgraph_exit="extract",
                          task_ref=TASK_REF, writes=(CURRENT_ITEM,), produces=("item_scores",),
                          parallelism=2))
        graph.add(_solver())
        graph.add(nn.Node("extract", "op", call="crash_ops:extract", reads=("answer.txt",),
                          required_reads=("answer.txt",), writes=("item_result.json",)))
        graph.add(nn.Node("finish", "op", call="loop_ops:noop"))
        graph.connect("solve", "extract")
        graph.connect("data", "finish")
        return graph

    def score(self, run: nn.RunResult) -> float:
        scores = [entry["score"] for entry in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0


def test_an_outer_loop_ranks_and_exports_a_candidate_with_a_no_answer_item(tmp_path):
    """[outer loop, walker, items at once] The seed's solve runs out of output on one train
    item, and the next step requires its answer. The evaluation succeeds with that item
    scored 0 (score passed/total), so the candidate can win, and its result exports as a
    seed result."""
    from refactory_dsh import seed_cache
    from refactory_dsh.loop import Loop, LoopConfig
    from refactory_dsh.outerloop import Run

    from test_parts import _patch_mode

    manifest = tmp_path / "parts.json"
    manifest.write_text(json.dumps({"train": ["alpha", "beta", "gamma", "delta"],
                                    "val": ["epsilon"], "test": ["zeta"]}))
    root = tmp_path / "source"
    with _patch_mode(Required):
        loop = Loop("holdout_probe/probe", LoopConfig(
            epochs=1, batch_size=1, optimizer="random", seed=1, runs_root=root,
            parts_manifest=str(manifest)), project=Path("."), model=_OutOfRoom())
        loop.init()
        seed = loop.population[0]
        Run(_loop=loop).evaluate(seed)
        Run(_loop=loop).evaluate(seed, part="val")
        journal = [json.loads(line) for line in (root / "journal.jsonl").read_text().splitlines()]
        [scored] = [r for r in journal if r.get("event") == "score" and r.get("id") == seed.id]
        assert scored["exit_ok"] and scored["error"] is None, scored
        assert scored["raw_score"] == 0.75
        records = scored["facts"]["item_scores"]
        assert "data_parallelism_effective" not in scored["facts"]  # the items ran at once
        [unanswered] = [r for r in records if not r["passed"]]
        assert unanswered["error_kind"] is None and unanswered["missing_steps"]["solve"]["cause"] == "output_limit"
        cache = seed_cache.export(root, project=Path("."))
        assert set(cache["parts"]) == {"train", "val"}
        assert cache["parts"]["train"]["result"]["exit_ok"]


# ── a solver with no tools that writes out a tool call (D14) ─────────────────


#: A reply that "ran" a check the solver has no tool for: never its answer.
INVENTED = ('<tool_call>{"name": "python", "arguments": {"code": "solve()"}}</tool_call>\n'
            '<tool_result>right</tool_result>\nright')
TOLD = "This step has no tools"


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_an_invented_tool_call_in_a_pass_is_asked_again_and_its_item_scored(tmp_path, runtime):
    """[both runtimes] Item 0's solver writes out a call; told it has no tools, it answers.
    Every item is scored, and its one retry is the told one, not the pass's crash rule."""
    dsh = Scripted(tmp_path / "dsh", {"": [INVENTED, "right"], TOLD: ["right"]})
    scores, run = _run(runtime, _straight(), tmp_path, dsh)
    assert _keys(scores) == RIGHT
    assert (dsh.calls(), dsh.calls(TOLD)) == (4, 1)
    [retried] = _events(_pass(run, "0"), RETRY_EVENT)
    assert retried["reason"] == node_retry.INVENTED_TOOL_CALLS


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_second_invented_tool_call_leaves_the_item_without_an_answer(tmp_path, runtime):
    """[both runtimes] Told, it writes out a call again: the step is missing (two sessions),
    its item is graded without an answer, and its siblings are scored."""
    dsh = Scripted(tmp_path / "dsh", {"": [INVENTED, "right"], TOLD: [INVENTED]})
    scores, run = _run(runtime, _straight(), tmp_path, dsh)
    assert _keys(scores) == [("0", False, 0.0, None), *RIGHT[1:]]
    [record] = [r for r in scores if str(r["id"]) == "0"]
    assert record["missing_steps"]["solve"]["cause"] == node_retry.INVENTED_TOOL_CALLS
    assert record["missing_steps"]["solve"]["sessions"] == 2
