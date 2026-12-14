"""A create run whose package brings its own Task, through each runtime's real entry point.

The scenario: a brief for a small per-item harness whose mode's data node is bound to a
Task that lives in the package being built (``refactory_packages.<name>.tasks``), the
person's approval, and one build. The build's check generates the package's contract
card from the folder it is built in and holds it to the approved contract; the card
reads the Task the mode binds, which is the package's own code, so it is read where the
package's code runs. The walker runs it through ``python -m refactory_dsh.create``; the
spine through ``refactory run --mode create``, each node its own process, with the same
scripted agents (`parity_dsh.py`).
"""
from __future__ import annotations

import json

import pytest

import test_create_runtimes as runtimes
from test_create_runtimes import BRIEF, RUNTIMES, World
from refactory_dsh import package_contract
from refactory_dsh.paths import REPO_ROOT
from tests_support import good_data_files, render, strategy_answer

pytestmark = runtimes.pytestmark
NAME = "own_task_chore"
TASK = f"refactory_packages.{NAME}.tasks:OwnTask"
#: The package's Task: the one `dataset_probe` ships, under the package's own name, with
#: a declared item field for the card to show.
TASKS = (REPO_ROOT / "refactory/refactory_packages/dataset_probe/tasks.py").read_text().replace(
    "class CountingTask(Task):", "class OwnTask(Task):").replace(
    "    item_fields: tuple[str, ...] = ()", '    item_fields: tuple[str, ...] = ("id",)')
assert "class OwnTask(Task):" in TASKS and '("id",)' in TASKS
FILES = {**good_data_files(NAME, TASK), "tasks.py": TASKS}
OPS = f"refactory_packages.{NAME}.ops"
STRATEGY = json.dumps({
    **json.loads(strategy_answer(NAME)),
    "considered": [{"approach": "one pass per item", "why_not": ""},
                   {"approach": "one pass over all items", "why_not": "items are scored apart"}],
    "chosen": "one pass per item",
    "knobs": [{"name": "min_items", "kind": "int", "default": 1, "lo": 1, "hi": 10,
               "description": "the fewest items a pass must record"}],
    "nodes": [
        {"id": "data", "kind": "data", "task_ref": TASK, "subgraph_entry": "work",
         "subgraph_exit": "work", "writes": ["current_item.json"], "produces": ["item_scores"]},
        {"id": "work", "kind": "op", "call": f"{OPS}:record", "reads": ["current_item.json"],
         "writes": ["seen.json"], "produces": ["value"], "knobs": ["min_items"]},
        {"id": "finish", "kind": "op", "call": f"{OPS}:done", "writes": ["done.json"],
         "produces": ["finished"]},
    ],
    "edges": [{"source": "data", "target": "finish", "condition": None}],
    "start": "data",
    "score": "the mean of the item scores",
    "findings": {
        "FND-api-surface-1": "data node handles the API surface",
        "FND-existing-modes-1": "work node handles existing modes",
        "FND-acceptance-1": "finish node handles acceptance criteria",
        "FND-simplest-1": "work node handles simplest perspective",
        "FND-criteria-1": "finish node handles criteria perspective",
    },
})
SCRIPT = {**runtimes.SCRIPT, "synthesize_strategy": [STRATEGY], "emit": [render(FILES)]}
SCRIPT.pop("repair_strategy", None)


@pytest.fixture(scope="module")
def worlds(tmp_path_factory: pytest.TempPathFactory) -> dict[str, World]:
    root = tmp_path_factory.mktemp("own-task")
    made = {}
    failures = []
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
        world.done = done
        if done.returncode != 0:
            log = world.base / "commands.log"
            failures.append(f"{runtime}: exit {done.returncode}\n"
                            f"{log.read_text()[-6000:] if log.exists() else ''}\n"
                            f"{runtimes._send_back_reason(world)}")
    if failures:
        pytest.fail("\n\n".join(failures), pytrace=False)
    return made


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_package_that_brings_its_own_task_is_built_once_and_installed(worlds, runtime):
    """One build: the check generated the card of the package it was building, Task and
    all, so nothing was sent back for a card that could not be generated."""
    world = worlds[runtime]
    nodes = [call["node"] for call in world.calls()]
    assert nodes.count("emit") == 1, (nodes, runtimes._send_back_reason(world))
    records = [json.loads(line) for line in
               (world.run / "self-check-record.jsonl").read_text().splitlines()]
    assert [(r["outcome"], r.get("stage")) for r in records] == [("pass", "pass")]
    assert (world.run / package_contract.DRAFT).is_file()
    created = json.loads((world.run / "create.json").read_text())
    assert created["installed"] is True and created["install_result"] == "installed"
    installed = world.project / ".factory" / "packages" / NAME
    assert (installed / "tasks.py").read_text() == TASKS
    # The delivered card shows the item field the package's own Task declares.
    card = (installed / package_contract.CARD_FILE).read_text()
    assert card.startswith(f"Contract for {NAME}/chore\n"), card
    assert "Item:\n  fields: id\n" in card, card
    assert "could not be generated" not in (world.run / "delivery.md").read_text()
