"""The QA director's live runs (X29) on each runtime's real entry point.

A create run whose scripted QA director, as its first act, writes one case of its own in
the run directory (`qa_cases.FOLDER`) and ``ready``: the check beside the reviews runs the
built mode on it, end to end, behind the shield, and writes `qa_cases.RECEIPT` with the
run's folder. The walker runs it through ``python -m refactory_dsh.create``; the spine
through ``refactory run --mode create``, each node its own process, with the same scripted
agents (`parity_dsh.py`).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import test_create_runtimes as runtimes
from refactory_dsh import qa_cases, run_confine
from test_create_runtimes import BRIEF, NAME, RUNTIMES, World

pytestmark = runtimes.pytestmark

CASE = {"id": "readme-command", "knobs": {"target": 2},
        "expect": "the counter counts to 2 and stops"}
SCRIPT = {**runtimes.SCRIPT,
          "qa_director": [{"text": runtimes.REVIEW_ANSWERS[1], "repo_questions": True,
                           "run_files": {f"{qa_cases.FOLDER}/readme-command/case.json":
                                         json.dumps(CASE),
                                         f"{qa_cases.FOLDER}/{qa_cases.READY}": ""}}]}


@pytest.fixture(scope="module")
def worlds(tmp_path_factory: pytest.TempPathFactory) -> dict[str, World]:
    root = tmp_path_factory.mktemp("qa-cases")
    made, failures = {}, []
    for runtime in RUNTIMES:
        world = made[runtime] = World(root / runtime)
        (world.dsh / "scenario.json").write_text(json.dumps(SCRIPT))
        flags = ["--name", NAME, "--single", "--workdir", str(world.run), "--omit-steering"]
        if runtime == "walker":
            done = world.call([runtimes.PYTHON, "-m", "refactory_dsh.create", "--brief", BRIEF,
                               *flags, "--verdict", "gate_strategy=proceed"])
        else:
            done = world.call([runtimes.REFACTORY, "run", BRIEF, "--mode", "create",
                               "--headless", *flags])
        if done.returncode != 0:
            log = world.base / "commands.log"
            failures.append(f"{runtime}: exit {done.returncode}\n"
                            f"{log.read_text()[-6000:] if log.exists() else ''}")
    if failures:
        pytest.fail("\n\n".join(failures), pytrace=False)
    return made


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_qas_case_runs_beside_it_behind_the_shield_on_each_runtime(worlds, runtime):
    world = worlds[runtime]
    qa = next(call for call in world.calls() if call["node"] == "qa_director")
    assert "qa-cases/ready" in qa["prompt"] and "Do not call `refactory run`" in qa["prompt"]
    receipt = json.loads((world.run / qa_cases.RECEIPT).read_text())
    assert receipt["status"] == "ran", receipt
    [row] = receipt["cases"]
    assert (row["id"], row["status"], row["ok"]) == ("readme-command", "ran", True), row
    folder = Path(row["folder"])
    assert folder.parent == (world.run / qa_cases.RUNS).resolve() or \
        folder.parent == world.run / qa_cases.RUNS
    assert (folder / run_confine.RECORD).is_file() and row["confined"] is True
    # The judge was told to read it.
    judge = next(call for call in world.calls() if call["node"] == "overwatch")
    assert "qa-live-runs.json" in judge["prompt"]
    assert json.loads((world.run / "create.json").read_text())["installed"] is True
