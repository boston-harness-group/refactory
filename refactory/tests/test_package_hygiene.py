"""The package check's hygiene (C59): a score that measures nothing, knobs nothing reads,
loop limits bound to no knob, a change outside the declared output scope, the 1-based
visit count both runtimes give an op, and the reviewers' probe of unbacked claims.

The packages are the plate modes of `test_empty_input_check`, real and run in the sandbox.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from refactory_dsh import hygiene, nn, package_check
from test_empty_input_check import _CONFIG_KNOBS, REFUSES, plate_files
from test_package_check import _run, plates, project  # noqa: F401  (fixtures)

NAME = "plate_pkg"


# ── a score that measures nothing ───────────────────────────────────────────────────

def _constant(files: dict[str, str], *, unscored: bool = False) -> dict[str, str]:
    mode = files["mode.py"].replace('return float(run.facts["rows"])', "return 1.0")
    if unscored:
        mode = mode.replace('    name = "plate"', '    name = "plate"\n'
                            '    unscored_reason = "a summary is judged by its reader"')
    return {**files, "mode.py": mode}


def test_a_score_that_is_the_same_on_an_empty_run_goes_back(tmp_path, project, plates,
                                                            monkeypatch):
    ctx = _run(tmp_path, monkeypatch, _constant(plate_files(NAME, REFUSES)), plates)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and result.payload["stage"] == "smoke"
    assert "score() gives 1.0 on the smoke's output and the same on an empty run" in \
        result.stdout


def test_a_score_that_reads_the_run_passes_and_an_unscored_mode_is_not_asked(
        tmp_path, project, plates, monkeypatch):
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    assert package_check.check(ctx, attempt="a1").ok
    smoke = ctx.read_json("smoke.json")
    assert smoke["score"] == 3.0 and smoke["degraded_score"] == "error: KeyError"
    assert smoke["scored"] is True and smoke["changed"] is None
    unscored = _run(tmp_path / "u", monkeypatch,
                    _constant(plate_files(NAME, REFUSES), unscored=True), plates)
    assert package_check.check(unscored, attempt="a2").ok


# ── knobs nothing reads, loop limits bound to no knob ────────────────────────────────

def test_a_knob_nothing_reads_goes_back_before_anything_runs(tmp_path, project, plates,
                                                            monkeypatch):
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES, knobs=_CONFIG_KNOBS), plates)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and result.payload["stage"] == "structure"
    assert "plate_pkg/plate: knob(s) config, reference are declared but nothing reads them" \
        in result.stdout


def _package(root: Path, ops: str) -> Path:
    root.mkdir(parents=True)
    (root / "ops.py").write_text(ops)
    return root


GATE = '''
def check(ctx):
    used = int(ctx.facts.get("attempts_used", 0)) + 1
    ctx.set_fact("attempts_used", used)
    return "proceed" if ctx.facts.get("ok") or LIMIT else "reloop"
'''


@pytest.mark.parametrize("limit, flagged", [
    ("used >= 3", True),                                   # a literal limit
    ("ctx.attempt >= 3", True),                            # the visit count, still literal
    ("used >= int(ctx.knob('attempts', 3))", False),       # bound to a knob
    ("ctx.attempt >= int(ctx.knob('attempts', 3))", False),
    ("ctx.facts.get('done')", False),                      # no counter: not a retry limit
])
def test_a_retry_limit_written_in_the_code_is_named(tmp_path, limit, flagged):
    root = _package(tmp_path / "pkg", GATE.replace("LIMIT", limit))
    use = {"pkg/m": {"knobs": ["attempts"], "bound": [],
                     "gates": [["check", "refactory_packages.pkg.ops:check"]]}}
    problems = [p for p in hygiene.knob_problems(root, use) if "gate" in p]
    assert bool(problems) == flagged, problems
    if flagged:
        assert "gate 'check' sends work back, but its limit is bound to no knob" in problems[0]


def test_a_knob_read_by_a_binding_a_prompt_or_the_code_is_read(tmp_path):
    root = _package(tmp_path / "pkg", "def run(ctx):\n    return ctx.knob('depth')\n")
    use = {"pkg/m": {"knobs": ["depth", "cap", "style", "idle", "agent__system_prompt"],
                     "bound": ["cap", "style"], "gates": []}}
    assert hygiene.knob_problems(root, use) == [
        "pkg/m: knob(s) idle are declared but nothing reads them (no ctx.knob, field "
        "binding or prompt slot): read each, or drop it"]


# ── the output scope ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("changed, scope, reason", [
    (["tests/test_bug.py"], ["tests/"], ""),
    (["tests/test_bug.py", "explanation.txt"], ["tests/*.py"], "explanation.txt, outside"),
    (["src/a.py"], [], "declares no `output_scope`"),
    (None, [], ""),
])
def test_a_change_stays_in_the_declared_output_scope(tmp_path, changed, scope, reason):
    ctx = nn.RunContext(tmp_path)
    ctx.write_json("smoke.json", {"score": 1.0, "degraded_score": "error: KeyError",
                                  "scored": True, "changed": changed, "output_scope": scope})
    if not reason:
        assert hygiene.check_smoke(ctx)["status"] == "pass"
        return
    with pytest.raises(hygiene.Finding, match=reason):
        hygiene.check_smoke(ctx)


# ── the visit count, on both runtimes ────────────────────────────────────────────────

_COUNTED = '''
def step(ctx):
    seen = list(ctx.facts.get("seen") or [])
    seen.append(ctx.attempt)
    ctx.set_fact("seen", seen)
    return {"seen": seen}


def again(ctx):
    return "proceed" if ctx.attempt >= int(ctx.knob("rounds", 3)) else "reloop"
'''


def test_the_walker_gives_each_node_its_visit_from_one(tmp_path, monkeypatch):
    import os

    # The walker runs each op in a child process, which imports the module itself.
    modules = tmp_path / "modules"
    modules.mkdir()
    (modules / "c59_counted.py").write_text(_COUNTED)
    monkeypatch.syspath_prepend(str(modules))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        filter(None, [str(modules), os.environ.get("PYTHONPATH", "")])))

    class Counted(nn.Mode):
        name = "counted"

        @classmethod
        def declare(cls):
            return {"rounds": nn.Knob(3, "int", lo=1, hi=5)}

        def build(self):
            graph = nn.Graph()
            graph.add(nn.Node("step", "op", call="c59_counted:step", produces=("seen",)))
            graph.add(nn.Node("again", "gate", evaluator="c59_counted:again",
                              knobs=("rounds",), max_iterations=5))
            graph.add(nn.Node("done", "op", call="c59_counted:step", produces=("seen",)))
            graph.connect("step", "again")
            graph.connect("again", "step", condition="reloop")
            graph.connect("again", "done", condition="proceed")
            return graph

        def score(self, run):
            return float(len(run.facts.get("seen") or []))

    run = Counted().run(tmp_path / "run")
    assert run.exit_ok, run.error
    # step's visits 1, 2, 3, then done's first.
    assert run.facts["seen"] == [1, 2, 3, 1]


def test_the_spines_node_runner_counts_visits_from_one(tmp_path, monkeypatch):
    from refactory_dsh.lowering import DECLARATIONS
    from refactory_dsh.nn.executor.context import ATTEMPTS_FILE, count_attempt
    from refactory_dsh.run import run_node

    modules = tmp_path / "modules"
    modules.mkdir()
    (modules / "c59_counted.py").write_text(_COUNTED)
    monkeypatch.syspath_prepend(str(modules))
    run = tmp_path / "run"
    (run / DECLARATIONS).parent.mkdir(parents=True, exist_ok=True)
    (run / DECLARATIONS).write_text(json.dumps(
        {"step": {"reads": [], "writes": [], "produces": ["seen"]}}))
    run_node("c59_counted:step", workdir=run, node_id="step")
    facts = run_node("c59_counted:step", workdir=run, node_id="step")
    assert facts["seen"] == [1, 2]
    assert [count_attempt(tmp_path, "check") for _ in range(3)] == [1, 2, 3]
    assert count_attempt(tmp_path, "other") == 1
    assert json.loads((tmp_path / ATTEMPTS_FILE).read_text()) == {"check": 3, "other": 1}


# ── the prompts ─────────────────────────────────────────────────────────────────────

def test_the_reviewers_probe_claims_and_the_builder_is_told():
    from refactory_dsh.create import CreateMode

    graph = CreateMode().build()
    assert "misses conftest.py or pytest config is unbacked" in \
        graph.nodes["qa_director"].prompt_template
    assert "declares `output_scope`" in graph.nodes["emit"].prompt_template
