"""Agent guardrails, live (``guardrails_contract.md``, SD-14 and UC-12): the toy stage runs on the
walker with this machine's own model route, ``DshModelClient()`` (``dsh --profile headless``).

Marked ``integration`` only: it runs with ``--run-integration``, keeping the real DSH home
(conftest), and is otherwise collected and skipped without probing anything. It has no
``toolchain`` marker (a skipped toolchain test fails ``--toolchain-gate`` in every run without
``--run-integration``) and no ``needs_model_credential`` (its hook probes the machine whenever
the module is collected). Once asked to run it never skips: readiness is checked inside the
test (the credential probe, then the route ``DshModelClient()`` resolves, which is only read),
and a machine without the setup fails it, naming what is missing.

A live model may pass at once, fix what a checker found, or keep breaking a rule, so the run is
judged against UC-12's three accepted outcomes from its calls, the gate's verdicts and the
final verdict files. Any other end (an error at a node from the model or its transport, a
checker that crashed) fails the test.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path, PurePosixPath

import pytest

import model_credential
from refactory_dsh import nn
from refactory_dsh.model import DshModelClient
from refactory_dsh.nn.executor import Executor
from refactory_dsh.nn.guards import GuardStage, check
from test_guards import gate_visits, toy, walk

#: The setup the live run needs (the spec's §12 S-1 and S-2), named when it is missing.
S1 = ("§12 S-1, the DSH command from the installed workspace (`pnpm install --frozen-lockfile`) "
      "or DSH_CLI")
S2 = ("§12 S-2, a chosen model with its key: `uv run refactory model set --provider <provider> "
      "--model <model>` (or Settings → Models), REFACTORY_MODEL_PROVIDER and REFACTORY_MODEL_ID "
      "both unset or both set, then `uv run refactory doctor` prints an `ok` run model line and "
      "reports the key of that provider's headless route as configured (refactory/docs/models.md)")


def violated(workdir: Path, verdict: str) -> bool:
    """A final verdict file's ``violated``, read as the gate reads it (spec §4.3): a file that
    is not one JSON object with a boolean ``violated`` fails the test here."""
    value = json.loads((workdir / verdict).read_text(encoding="utf-8"))
    assert isinstance(value, dict) and isinstance(value.get("violated"), bool), (verdict, value)
    return value["violated"]


def judge(graph: nn.Graph, stage: GuardStage, result: nn.RunResult, walker: Executor,
          workdir: Path) -> str:
    """Which of UC-12's outcomes the toy run ended in, ``O1``, ``O2``, ``O3(a)`` or ``O3(b)``,
    asserting each of its conditions; any other end fails."""
    calls = Counter(step.node for step in walker.steps)
    rounds = calls[stage.agent]
    visits = gate_visits(walker, stage)
    relooped = [("reloop", False)] * (rounds - 1)
    slugs = {verdict: PurePosixPath(verdict).stem for verdict in stage.verdicts}
    end = (f"none of UC-12's outcomes: exit_ok={result.exit_ok} halted={result.halted} "
           f"error={result.error!r} calls={dict(calls)} gate={visits}")
    # Every round that reached the stage ran each checker once.
    assert all(calls[checker] == rounds for checker in stage.checkers), end
    if result.exit_ok:  # O1, or O2 after one or two reloops: the gate proceeded, publish ran
        assert 1 <= rounds <= 3 and visits == [*relooped, ("proceed", False)], end
        assert result.gate_verdicts == {stage.gate: "proceed"} and calls["publish"] == 1, end
        assert not any(violated(workdir, verdict) for verdict in stage.verdicts), end
        return "O1" if rounds == 1 else "O2"
    if result.halted:  # O3(a): the third round's violation was refused a reloop
        assert f"gate {stage.gate!r} halted the run" in str(result.error), end
        assert rounds == 3 and calls["publish"] == 0, end
        named = [slugs[verdict] for verdict in stage.verdicts if violated(workdir, verdict)]
        assert named, end
        # The exhausted visit's own reason is not recorded on the walker: `check` again, on the
        # final files, with the declared reads the spine's runner gives a gate (`run.py:457`).
        ctx = nn.RunContext(workdir)
        ctx._declared_reads = graph.nodes[stage.gate].reads  # noqa: SLF001
        again = check(ctx)
        assert again == "reloop" and all(f"- {slug}: " in again.reason for slug in named), again.reason
        return "O3(a)"
    # O3(b): the gate failed, naming each verdict file it could not read
    error = str(result.error)
    assert error.startswith(f"{stage.gate}: GuardVerdictError: "), end
    assert visits == [*relooped, (None, True)] and calls["publish"] == 0, end
    unnamed = [verdict for verdict in stage.verdicts if f"{slugs[verdict]}: " not in error]
    assert len(unnamed) < len(stage.verdicts), end
    for verdict in unnamed:  # every file the error does not name is readable
        violated(workdir, verdict)
    return "O3(b)"


def report(route: dict[str, str], status: str, took: float, result: nn.RunResult,
           walker: Executor, stage: GuardStage, workdir: Path) -> str:
    """The run as M-3 records it: the route (no secrets: provider, model and settings), the
    calls per node, each step with its timing, every gate verdict with its reason (a reloop's
    carries that round's verdict files), every final verdict file, and the draft's content."""
    lines = [f"route: {json.dumps(route)}", f"credential probe: {status}", f"run directory: {workdir}",
             f"duration: {took:.1f}s; model calls: {walker.model_calls}",
             f"calls per node: {json.dumps(Counter(step.node for step in walker.steps))}",
             f"exit_ok={result.exit_ok} halted={result.halted} gate_verdicts={result.gate_verdicts} "
             f"error={result.error!r}"]
    for number, step in enumerate(walker.steps, 1):
        lines.append(f"step {number}: {step.node} ({step.kind}) {step.duration_s:.1f}s"
                     + (f" verdict={step.verdict}" if step.verdict else "")
                     + (f" error={step.error!r}" if step.error else ""))
        if step.node == stage.gate and step.reason:
            lines.append("  reason: " + step.reason.replace("\n", "\n  "))
    for name in (*stage.verdicts, "draft.md", "published.md"):
        path = workdir / name
        text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else None
        if text is None or name in stage.verdicts:
            lines.append(f"{name}: {'(absent)' if text is None else text.strip()}")
        else:
            lines.append(f"{name}: Status: ready {'present' if 'Status: ready' in text else 'MISSING'}; "
                         f"TBD {'PRESENT' if 'TBD' in text else 'absent'}")
    return "\n".join(lines)


@pytest.mark.integration
def test_t15_live_toy_guard(tmp_path):
    status = model_credential.probe()
    if status in model_credential.NO_CREDENTIAL or status.startswith("probe failed"):
        pytest.fail(f"the live guard run cannot start: the model credential probe reports "
                    f"{status!r}. It needs {S1}, and {S2}.", pytrace=False)
    client = DshModelClient()
    route = client.route()  # only read: nothing is stored, as `model.require_model_choice` might
    if route["worker_backend"] != "dsh":
        pytest.fail(f"the live guard run needs SD-14's dsh client (`DshModelClient()` on `dsh "
                    f"--profile headless`), but the route is {route} (REFACTORY_WORKER_BACKEND).",
                    pytrace=False)
    if not (route["provider"] and route["model"]):
        pytest.fail(f"the live guard run cannot start: no model is chosen (route {route}). It "
                    f"needs {S2}.", pytrace=False)
    graph, stage = toy()  # max_iterations=2: at most 3 agent calls
    workdir = tmp_path / "run"
    started = time.monotonic()
    result, walker = walk(graph, workdir, client)
    took = time.monotonic() - started
    print(report(route, status, took, result, walker, stage, workdir))
    outcome = judge(graph, stage, result, walker, workdir)
    print(f"outcome: {outcome}")
