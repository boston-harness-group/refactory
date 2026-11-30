"""A create run on design's build loop, through each runtime's real entry point.

The scenario: a brief for a small counter package whose strategy has a form problem and
whose design lacks ## Changes (C42: both go to the person, not back), the person's
approval, one build that passes the package check (its structure, its smoke and its
empty-input run), passing reviews and judges, and the install. The walker runs it through
``python -m refactory_dsh.create``; the spine through ``refactory ceo --mode create``, each
node its own process. Both runtimes drive the same scripted agents (`parity_dsh.py`), and
the test checks that each builds once, in its workspace, and installs the same package.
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

from refactory_dsh.paths import REPO_ROOT
from tests_support import (DESIGN_ANSWER, PERSPECTIVES_ANSWER, RESEARCH_ANSWER, REVIEW_ANSWERS,
                           VERIFICATION_ANSWER, good_files, graph_profile, model_home_with_a_key,
                           render, strategy_answer)

HERE = Path(__file__).resolve().parent
FAKE_DSH = HERE / "parity_dsh.py"
OWNER = REPO_ROOT / "packages/workflow/workflow-spine/tests/fixtures/graph-owner.mjs"
NODE = shutil.which("node")
PYTHON = str(REPO_ROOT / ".venv/bin/python")
REFACTORY = str(REPO_ROOT / ".venv/bin/refactory")

pytestmark = [
    pytest.mark.skipif(
        NODE is None or not (REPO_ROOT / "packages/workflow/workflow-spine/node_modules/@deepseek-ai/cordis").exists()
        or not Path(REFACTORY).exists(),
        reason="the spine owner needs Node, the installed workspace (pnpm install) and the venv (uv sync)"),
    pytest.mark.slow,
]

NAME = "looped_counter"
BRIEF = "Count to a target."
#: C42: the reviews before the person's gate advise. A strategy with a form problem (one
#: approach considered) and a design without ## Changes each go to the gate, not back.
_ONE = {**json.loads(strategy_answer(NAME)), "considered": [{"approach": "count up", "why_not": ""}]}
#: C46: its first strategy also has two wiring gaps (V15): an agent reads {{brief}} and
#: {{count_plan}}, which no node of it produces; one small repair adds them to the start
#: node's produces (a wiring-only change), with no second synthesis.
UNWIRED = json.dumps({**_ONE, "nodes": [*_ONE["nodes"], {
    "id": "explain", "kind": "agent", "prompt_template": "Explain {{brief}} with {{count_plan}}",
    "writes": ["explain.md"], "produces": ["explanation"]}],
    "edges": [*_ONE["edges"], {"source": "finish", "target": "explain"}]})
ONE_APPROACH = json.dumps({**json.loads(UNWIRED), "nodes": [
    {**node, "produces": [*node.get("produces", []), "brief", "count_plan"]}
    if node["id"] == _ONE["start"]
    else node for node in json.loads(UNWIRED)["nodes"]]})
NO_CHANGES = DESIGN_ANSWER.split("## Changes")[0] + "## Tests\n\n- the package check\n"
QA_PROCEED = json.dumps({"verdict": "proceed", "must_fix": [], "follow_ups": [], "dismissed": []})

SCRIPT: dict[str, list[Any]] = {
    "research_director": [RESEARCH_ANSWER],
    "strategy_director": [{"text": PERSPECTIVES_ANSWER, "files": {
        "strategy/simplest.md": "### FND-simplest-1 — the simplest thing\n\n# simplest\n\nDetails.\n",
        "strategy/criteria.md": "### FND-criteria-1 — the criteria check\n\n# criteria\n\nDetails.\n"}}],
    "synthesize_strategy": [UNWIRED],
    "repair_strategy": [ONE_APPROACH],
    "design": [NO_CHANGES],
    "emit": [render(good_files(NAME))],
    "early_asks_check": [{"judge": "early_asks"}],
    "health_checker": [REVIEW_ANSWERS[0]],
    "code_reviewer": [REVIEW_ANSWERS[1]],
    "qa_director": [REVIEW_ANSWERS[2]],
    "verifier": [VERIFICATION_ANSWER],
    "qa_judge": [{"text": QA_PROCEED, "judge": "intent_audit"}],
    "overwatch": [{"judge": "correction_overwatch"}],
}


class World:
    """One runtime's sealed world: its DSH stand-in, its project and the run."""

    def __init__(self, base: Path) -> None:
        self.base = base
        base.mkdir(parents=True)
        home = base / "dsh-home"
        model_home_with_a_key(home)
        graph_profile(home, REPO_ROOT)
        self.dsh.mkdir()
        (self.dsh / "scenario.json").write_text(json.dumps(SCRIPT))
        (self.dsh / "owner-script.json").write_text(json.dumps({"answers": ["proceed"]}))
        launcher = self.dsh / "dsh"
        launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_DSH}" --scenario "{self.dsh}" '
                            f'--owner "{OWNER}" --node-bin "{NODE}" "$@"\n')
        launcher.chmod(0o755)
        self.project.mkdir()
        self.env = {key: value for key, value in os.environ.items()
                    if key not in ("GH_TOKEN", "GITHUB_TOKEN", "DSH_CLI", "REFACTORY_WORKDIR",
                                   "REFACTORY_PROJECT", "REFACTORY_WORKER_CONTEXT")}
        self.env.update({
            "DSH_HOME": str(home), "REFACTORY_MODEL_DSH_HOME": str(home),
            "REFACTORY_HOME": str(base / "refactory-home"),
            "REFACTORY_PROJECTS_DIR": str(base / "projects"),
            "REFACTORY_PROJECT": str(self.project),
            "DSH_CLI": str(launcher), "PYTHONDONTWRITEBYTECODE": "1",
        })

    @property
    def dsh(self) -> Path:
        return self.base / "dsh"

    @property
    def project(self) -> Path:
        return self.base / "project"

    @property
    def run(self) -> Path:
        return self.base / "run"

    def call(self, argv: list[str], timeout: int = 900) -> subprocess.CompletedProcess[str]:
        done = subprocess.run(argv, env=self.env, cwd=self.project, capture_output=True, text=True,
                              timeout=timeout)
        with (self.base / "commands.log").open("a") as log:
            log.write(f"$ {' '.join(argv)}\nexit {done.returncode}\n{done.stdout[-4000:]}\n"
                      f"{done.stderr[-8000:]}\n")
        return done

    def calls(self) -> list[dict[str, Any]]:
        return [json.loads(line) for line in (self.dsh / "calls.jsonl").read_text().splitlines()]


RUNTIMES = ("walker", "spine")
FLAGS = ["--name", NAME, "--single", "--workdir", None, "--omit-steering"]


def _flags(world: World) -> list[str]:
    return [str(world.run) if flag is None else flag for flag in FLAGS]


def _walker(world: World) -> subprocess.CompletedProcess[str]:
    return world.call([PYTHON, "-m", "refactory_dsh.create", "--brief", BRIEF, *_flags(world),
                       "--verdict", "gate_strategy=proceed"])


def _spine(world: World) -> subprocess.CompletedProcess[str]:
    return world.call([REFACTORY, "ceo", BRIEF, "--mode", "create", "--headless", *_flags(world)])


@pytest.fixture(scope="module")
def worlds(tmp_path_factory: pytest.TempPathFactory) -> dict[str, World]:
    root = tmp_path_factory.mktemp("create-loop")
    made = {runtime: World(root / runtime) for runtime in RUNTIMES}
    failures = []
    for runtime, world in made.items():
        try:
            done = (_walker if runtime == "walker" else _spine)(world)
            assert done.returncode == 0, done.stderr[-5000:]
        except BaseException as error:  # noqa: BLE001
            log = world.base / "commands.log"
            failures.append(f"{runtime}: {error}\n{log.read_text()[-6000:] if log.exists() else ''}")
    if failures:
        pytest.fail("\n\n".join(failures), pytrace=False)
    return made


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_create_run_builds_once_checks_reviews_and_installs(worlds, runtime):
    world = worlds[runtime]
    nodes = [call["node"] for call in world.calls()]
    assert nodes.count("emit") == 1, nodes
    for reviewer in ("health_checker", "code_reviewer", "qa_director", "qa_judge", "overwatch"):
        assert nodes.count(reviewer) == 1, (reviewer, nodes)
    # The builder worked in its workspace, a clone of the run's scratch repository.
    emit = next(call for call in world.calls() if call["node"] == "emit")
    assert "refactory-package-check" in emit["prompt"]
    assert (world.run / "package-repo" / ".git").is_dir()
    # The package check ran beside the reviews, and the reviewed package is installed.
    assert json.loads((world.run / "smoke.json").read_text())["status"] == "pass"
    installed = world.project / ".factory" / "packages" / NAME
    for relative, text in good_files(NAME).items():
        assert (installed / relative).read_text() == text, relative
    created = json.loads((world.run / "create.json").read_text())
    assert created["installed"] is True and created["install_result"] == "installed"
    assert created["smoke_score"] == 3.0


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_the_reviews_before_the_gate_advise_and_send_nothing_back(worlds, runtime):
    """C42 on both runtimes: one strategy pass and one design pass, though the strategy
    has a form problem and the design no ## Changes; both are on the person's card."""
    world = worlds[runtime]
    nodes = [call["node"] for call in world.calls()]
    assert nodes.count("synthesize_strategy") == 1 and nodes.count("design") == 1, nodes
    facts = json.loads((world.run / "facts.json").read_text())
    # C46: the real gap was repaired by one small call, not a second synthesis.
    assert nodes.count("repair_strategy") == 1, nodes
    repair = next(call for call in world.calls() if call["node"] == "repair_strategy")
    assert "V15 [explain]: needs {{brief}}, {{count_plan}}," in repair["prompt"]
    assert "repaired: brief, count_plan added to `start`'s produces" in \
        facts["strategy_review_advisory"]
    facts = json.loads((world.run / "facts.json").read_text())
    assert facts["strategy_review_status"].startswith("Strategy review: FAIL, 1 unresolved")
    assert facts["design_review_status"].startswith("Design review: FAIL, 1 unresolved")
