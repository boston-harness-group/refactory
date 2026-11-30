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


def _with_outcomes(files: dict[str, str]) -> dict[str, str]:
    """The counter, whose ``start`` decides whether its target is usable from a script's
    outcome (`refactory_dsh.outcomes.run_script`, C41), as a built package is told to: a
    package built from the template imports the helper and runs it on each runtime."""
    ops = files["ops.py"].replace('''def start(ctx):
    target = int(ctx.knob("target", 3))''', '''def start(ctx):
    import sys

    from refactory_dsh.outcomes import run_script

    target = int(ctx.knob("target", 3))
    probe = run_script([sys.executable, "-c", "import sys; sys.exit(int(sys.argv[1]) < 1)",
                        str(target)], cwd=ctx.workdir)
    if probe.crashed or probe.failed_on_purpose:
        raise ValueError(f"the target must be at least 1 ({probe.summary})")''').replace(
        '''    ctx.write_json("state.json", {"value": 0, "target": target})
    return {"value": 0}''', '''    ctx.write_json("state.json", {"value": 0, "target": target, "probe": probe.summary})
    return {"value": 0}''')
    assert ops != files["ops.py"]
    return {**files, "ops.py": ops}


FILES = _with_outcomes(good_files(NAME))
QA_PROCEED = json.dumps({"verdict": "proceed", "must_fix": [], "follow_ups": [], "dismissed": []})

#: d2_m6's probe shape (C50): it stands in an empty module for `refactory_dsh`, so the
#: package's mode fails on the stand-in at import, before reaching anything it checks.
BROKEN_PROBE = """# R1: the counter's mode builds a graph with a start node
import sys
import types

nn = types.ModuleType("refactory_dsh.nn")
sys.modules.setdefault("refactory_dsh", types.ModuleType("refactory_dsh"))
sys.modules["refactory_dsh"].nn = nn
sys.modules["refactory_dsh.nn"] = nn

import mode


def test_the_mode_builds():
    assert "start" in mode.Counter().build().nodes
"""
#: The verifier's repair: the real module, the same check.
REPAIRED_PROBE = """# R1: the counter's mode builds a graph with a start node
import mode


def test_the_mode_builds():
    assert "start" in mode.Counter().build().nodes
"""

SCRIPT: dict[str, list[Any]] = {
    "research_director": [RESEARCH_ANSWER],
    "strategy_director": [{"text": PERSPECTIVES_ANSWER, "files": {
        "strategy/simplest.md": "### FND-simplest-1 — the simplest thing\n\n# simplest\n\nDetails.\n",
        "strategy/criteria.md": "### FND-criteria-1 — the criteria check\n\n# criteria\n\nDetails.\n"}}],
    "synthesize_strategy": [UNWIRED],
    "repair_strategy": [ONE_APPROACH],
    "design": [NO_CHANGES],
    "emit": [render(FILES)],
    "early_asks_check": [{"judge": "early_asks"}],
    "health_checker": [REVIEW_ANSWERS[0]],
    "code_reviewer": [REVIEW_ANSWERS[1]],
    "qa_director": [REVIEW_ANSWERS[2]],
    "verifier": [{"text": VERIFICATION_ANSWER, "files": {"reviews/probes/R1-1.py": BROKEN_PROBE}}],
    "repair_probes": [{"text": "R1-1.py: imports the real refactory_dsh",
                       "files": {"reviews/probes/R1-1.py": REPAIRED_PROBE}}],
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
            done = world.done = (_walker if runtime == "walker" else _spine)(world)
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
    for relative, text in FILES.items():
        assert (installed / relative).read_text() == text, relative
    # The package imported `refactory_dsh.outcomes` and ran a script with it in its smoke.
    states = [json.loads(path.read_text()) for path in (world.run / "smoke").rglob("state.json")]
    assert states and all(state.get("probe") == "exited 0" for state in states), states
    created = json.loads((world.run / "create.json").read_text())
    assert created["installed"] is True and created["install_result"] == "installed"
    assert created["smoke_score"] == 3.0
    # The API, the reference and the survey are run-directory files the prompts point at
    # (C36-4): written before their first reader, which each runtime requires of a
    # declared read, and never pasted whole into a prompt.
    from refactory_dsh.create_ops import API, API_FILE, REFERENCE_FILE, SURVEY_FILE
    assert (world.run / API_FILE).read_text() == API
    assert (world.run / REFERENCE_FILE).is_file() and (world.run / SURVEY_FILE).is_file()
    for call in world.calls():
        assert "You are writing a package for the refactory mode library" not in call["prompt"]
    research = next(call for call in world.calls() if call["node"] == "research_director")
    assert f"`{API_FILE}`" in research["prompt"] and f"`{SURVEY_FILE}`" in research["prompt"]
    assert f"`{API_FILE}`" in emit["prompt"]
    # The self-check ran the mode on the brief's sample before the reviews, on each runtime
    # (`design_ops._package_self_check`): its record says its package check passed, and
    # the check beside the reviews, on the same commit, stood on its smoke.
    records = [json.loads(line) for line in
               (world.run / "self-check-record.jsonl").read_text().splitlines()]
    assert [(r["outcome"], r.get("stage")) for r in records] == [("pass", "pass")]
    reused = json.loads((world.run / "check-record.json").read_text()).get("reused_from", "")
    assert reused.endswith(".self"), reused
    evidence = json.loads((world.run / "authoring-evidence.json").read_text())
    assert evidence["validation"]["reused_from"] == reused
    # The adversarial cases ran in the self-check, beside its smoke, on each runtime: their
    # receipt holds a verdict for the package's case, their input window is the
    # self-check's (`<attempt>.self.guard/adversarial`), and the check beside the reviews
    # stood on them rather than running them again.
    from refactory_dsh import adversarial
    cases = json.loads((world.run / adversarial.RECEIPT).read_text())
    assert cases["status"] in ("pass", "inconclusive") and cases["cases"], cases
    assert all(case["status"] in ("pass", "inconclusive") for case in cases["cases"]), cases
    attempt = reused.removesuffix(".self")
    accept = world.run / "accept"
    assert (accept / f"{reused}.guard" / "adversarial").is_dir()
    assert not (accept / f"{attempt}.guard" / "adversarial").exists()



@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_probe_broken_by_its_own_stub_goes_back_to_the_verifier_not_the_builder(worlds, runtime):
    """C50 on each runtime: the verifier's probe stubs `refactory_dsh` (d2_m6) and crashes
    on the stand-in. That is the probe's error, not the package's: the verifier repairs it
    once, the repaired probe passes on the package's own interpreter, and the builder is
    never sent back for it."""
    world = worlds[runtime]
    nodes = [call["node"] for call in world.calls()]
    assert nodes.count("repair_probes") == 1 and nodes.count("emit") == 1, nodes
    repair = next(call for call in world.calls() if call["node"] == "repair_probes")
    assert "probe broken: it replaces refactory_dsh with a stand-in" in repair["prompt"]
    [probe] = json.loads((world.run / "reviews/probe-results.json").read_text())["probes"]
    assert (probe["file"], probe["status"]) == ("R1-1.py", "pass"), probe
    assert "probe rerun" not in (world.run / "reviews/qa-gate.txt").read_text()


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_headless_create_run_narrates_each_phase_once_and_ends_with_how_to_run_it(worlds, runtime):
    """While it runs, one line per phase change from the run's own journal
    (`narration`); at its end what it built, the command to run it from the project, where
    the results land and how its checks went (`ending`). The walker's main writes its JSON
    on stdout, so both go to stderr there; the spine's ending follows its report on stdout."""
    import re

    world = worlds[runtime]
    narrated = [line for line in world.done.stderr.splitlines()
                if re.match(r"refactory: (started: |\S+ done \()", line)]
    assert narrated, world.done.stderr[-4000:]
    joined = "\n".join(narrated)
    for said in (r"research done \([^)]+\) · now: design",
                 r"done \([^)]+\) · now: building, attempt 1$",
                 r"building done \([^)]+\) · now: reviews(, \d+ running)?$",
                 r"reviews done \([^)]+\) · now: delivery$"):
        assert re.search(said, joined, flags=re.MULTILINE), (said, joined)
    # Never more than one line per change: no phase is announced twice in a row.
    nows = [line.rsplit("now: ", 1)[-1].split(",")[0] for line in narrated if "now: " in line]
    assert all(one != two for one, two in zip(nows, nows[1:])), narrated
    assert not any("attempt 2" in line for line in narrated), narrated  # one build

    said = (world.done.stderr if runtime == "walker" else world.done.stdout).splitlines()
    start = next(i for i, line in enumerate(said) if line.startswith("refactory: finished -- "))
    ending = said[start:start + 4]
    installed = world.project / ".factory" / "packages" / NAME
    assert ending[0] == f"refactory: finished -- built the package {NAME} ({NAME}/counter), installed at {installed}"
    assert ending[1].startswith(f"  Run it: cd {world.project} && ")
    assert f" ceo {NAME}/counter" in ending[1]
    assert ending[2].startswith(f"  Results: each run writes to {world.project}/.factory/interactive/{NAME}-counter/")
    assert ending[3].startswith("  Checks: self-check passed on attempt 1 · the check passed"), ending
    # refactory's own create installed the package, so the project is trusted, in
    # refactory's own folder and never in the project (`trust`).
    from refactory_dsh import trust
    record = world.base / "refactory-home" / trust.TRUSTED
    assert str(world.project.resolve()) in json.loads(record.read_text())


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
