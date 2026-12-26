"""A step a proposal puts before a LiveMath agent, with no data field: the platform gives
the agent the step's output, on the walker and the spine.

Every LiveMath agent's prompt is a template an op's fact fills (``{{solver_prompt}}``,
``{{verify_prompt}}``, ...), not a knob. Each of the four solver modes gets a bare
``insert`` before its last agent, as an agent step and as a code step, and runs on the
fixture's items against a scripted ``dsh``: the agent's prompt holds what the new step
made, and every item is scored."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

import structure_fuzz as sf
from refactory_dsh import lowering, workers
from test_crashed_livemath import ITEMS, _mode
from test_crashed_step_retry import Scripted, needs_spine
from test_livemath_blocks import DRAIN_AGENT, FIXTURE_DIR, NODE, PYTHON_BIN, REPO_ROOT

RUNTIMES = ["walker", pytest.param("spine", marks=needs_spine)]
#: mode -> the agent the new step goes before, whose prompt is no knob.
RECEIVERS = {"solver": "solve", "solver_verify": "verify", "solver_judge": "judge",
             "solver_self_check": "self_check"}
NOTE = {
    "agent": {"op": "insert", "kind": "agent", "id": "note", "text": "Note the key hypothesis."},
    "code": {"op": "insert", "kind": "code", "id": "note",
             "text": "def main(inp):\n"
                     "    return {'facts': {'note': 'CODE-note saw %d inputs' % "
                     "len({**inp['facts'], **inp['files']})}}\n"},
}
MADE = {"agent": "MARK-note", "code": "CODE-note saw "}
#: The receiver is told apart by the section the platform gave it; the new agent by its text.
PLAN = {"## Note\n": ["<answer>B</answer>"], "Note the key hypothesis.": ["MARK-note"],
        "": ["<answer>B</answer>"]}


def _on_spine(state: dict, dsh: Scripted, tmp_path: Path) -> list[dict]:
    """``state`` on the spine drain with dispatched workers (`test_crashed_livemath`)."""
    run = tmp_path / "spine"

    def dispatched(workflow: Any) -> Any:
        return workers.lower_workflow(workflow, tmp_path / "specs", dsh.client().context(),
                                      lowering.node_declarations(state))

    run.mkdir()
    lowering.write_declarations(state, run)
    graph_path, _ = lowering.write_mode_graph(state, tmp_path / "graphs", name="bare-insert",
                                              transform=dispatched)
    env = {key: value for key, value in os.environ.items() if key != "REFACTORY_WORKER_CONTEXT"}
    env.update(REFACTORY_WORKDIR=str(run), PYTHONPATH=str(Path(__file__).resolve().parent),
               LIVEMATH_DATA_PATH=str(FIXTURE_DIR), PATH=f"{PYTHON_BIN}:{env.get('PATH', '')}")
    done = subprocess.run([str(NODE), "--import", "tsx/esm", str(DRAIN_AGENT), str(graph_path),
                           str(run), f"{PYTHON_BIN}/python", "120000"],
                          capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=300, env=env)
    assert done.returncode == 0, f"stdout: {done.stdout[-2000:]}\nstderr: {done.stderr[-3000:]}"
    return json.loads((run / "facts.json").read_text())["item_scores"]


@pytest.mark.parametrize("kind", list(NOTE))
@pytest.mark.parametrize("name", list(RECEIVERS))
@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_bare_insert_before_a_livemath_agent_reaches_it(tmp_path, runtime, name, kind):
    seed = sf.Seed(name, type(_mode(name)), livemath=True)
    applier = sf.Applier(seed)
    receiver = RECEIVERS[name]
    out = applier.attempt(applier.seed_candidate(), {**NOTE[kind], "before": receiver}, set())
    assert not isinstance(out, list), out
    state = out.state
    # The agent is the seed's, with the one knob the platform made for the new output.
    made = state["knobs"][f"{receiver}__task"]
    assert made["spec"]["platform"] is True
    assert made["value"] == f"{made['spec']['default']}\n\n## Note\n{{{{note}}}}"
    assert state["graph"]["nodes"][receiver]["prompt_template"] == made["spec"]["default"] \
        == applier.seed_state["graph"]["nodes"][receiver]["prompt_template"]

    dsh = Scripted(tmp_path / "dsh", PLAN)
    if runtime == "walker":
        result = sf.run_walker(seed, state, tmp_path / "walker", model=dsh.client())
        assert result.exit_ok, result.error
        records = result.facts["item_scores"]
    else:
        records = _on_spine(state, dsh, tmp_path)
    assert len(records) == ITEMS
    assert all(r["error_kind"] is None and r["error_text"] is None for r in records), records
    received = dsh.prompts("## Note\n")
    assert len(received) == ITEMS
    assert all(f"## Note\n{MADE[kind]}" in prompt for prompt in received), received[0]

    # Taking the step out again is the seed, knobs and all.
    back = applier.attempt(out, {"op": "remove", "step": "note"}, set())
    assert not isinstance(back, list), back
    assert back.state == applier.seed_state
