"""The platform's own cases on each runtime's real entry point (C58 v1).

A create run whose first build reads pytest's exit code as its verdict: the platform's
crash case, beside the smoke in the self-check, finds the crash it counts as a caught
defect, and the builder fixes it before any review. The walker runs it through
``python -m refactory_dsh.create``; the spine through ``refactory ceo --mode create``, each
node its own process, with the same scripted agents (`parity_dsh.py`).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import test_create_runtimes as runtimes
from test_create_runtimes import BRIEF, RUNTIMES, World
from test_platform_cases import (BUGGY, FIXED, NAIVE_DETECTOR, OUTCOMES_DETECTOR, _folder,
                                 tool_files)
from tests_support import render

pytestmark = runtimes.pytestmark
NAME = "suite_detector"
FIRST = tool_files(NAIVE_DETECTOR, case_repo=FIXED, name=NAME)
SCRIPT = {**runtimes.SCRIPT,
          "synthesize_strategy": [runtimes.strategy_answer(NAME)],
          "emit": [render(FIRST), render({"ops.py": OUTCOMES_DETECTOR})]}


def _knobs(world: World) -> list[str]:
    sample = _folder(world.base / "person-repo", BUGGY)
    return ["--knob", f"sample_knobs={json.dumps([f'repo={sample}'])}",
            "--knob", "requires_input=repo"]


def _flags(world: World) -> list[str]:
    return ["--name", NAME, "--single", "--workdir", str(world.run), "--omit-steering",
            *_knobs(world)]


@pytest.fixture(scope="module")
def worlds(tmp_path_factory: pytest.TempPathFactory) -> dict[str, World]:
    root = tmp_path_factory.mktemp("platform-cases")
    made = {}
    failures = []
    for runtime in RUNTIMES:
        world = made[runtime] = World(root / runtime)
        (world.dsh / "scenario.json").write_text(json.dumps(SCRIPT))
        if runtime == "walker":
            done = world.call([runtimes.PYTHON, "-m", "refactory_dsh.create", "--brief", BRIEF,
                               *_flags(world), "--verdict", "gate_strategy=proceed"])
        else:
            done = world.call([runtimes.REFACTORY, "ceo", BRIEF, "--mode", "create",
                               "--headless", *_flags(world)])
        if done.returncode != 0:
            log = world.base / "commands.log"
            failures.append(f"{runtime}: exit {done.returncode}\n"
                            f"{log.read_text()[-6000:] if log.exists() else ''}")
    if failures:
        pytest.fail("\n\n".join(failures), pytrace=False)
    return made


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_crash_counted_as_caught_is_a_self_check_fix_up_on_each_runtime(worlds, runtime):
    world = worlds[runtime]
    nodes = [call["node"] for call in world.calls()]
    assert nodes.count("emit") == 2, nodes
    # The fix-up came before any review: one review round, of the fixed build.
    for reviewer in ("health_checker", "code_reviewer", "qa_director"):
        assert nodes.count(reviewer) == 1, (reviewer, nodes)
    assert nodes.index("health_checker") > max(i for i, n in enumerate(nodes) if n == "emit")
    records = [json.loads(line) for line in
               (world.run / "self-check-record.jsonl").read_text().splitlines()]
    assert [(r["outcome"], r.get("stage")) for r in records] == [("fixup", "platform"),
                                                                 ("pass", "pass")]
    second = [call for call in world.calls() if call["node"] == "emit"][1]["prompt"]
    assert "platform case check: crash:" in second
    receipt = json.loads((world.run / "platform-cases.json").read_text())
    statuses = {case["family"]: case["status"] for case in receipt["cases"]}
    assert statuses["crash"] == "pass" and receipt["status"] == "pass", receipt
    # The cases ran outside the run directory.
    for case in receipt["cases"]:
        if case.get("workdir"):
            assert not Path(case["workdir"]).is_relative_to(world.run)
    created = json.loads((world.run / "create.json").read_text())
    assert created["installed"] is True
