"""A created package is marked in `refactory list` until its smoke passes (dm-264).

The walkthrough's create run stopped when readme_pack's smoke failed, and `refactory
list` still showed readme_pack like any other package. What the listing owes the person
is that it says a package has not been shown to run.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from refactory_dsh import create_ops, nn, registry
from tests_support import git_repo


def test_a_package_no_run_registered_is_not_marked(tmp_path):
    """Installed, added or adopted packages never went through a run's smoke."""
    root = registry.workspace_root(tmp_path) / "added_pkg_state"
    root.mkdir(parents=True)
    (root / "__init__.py").write_text(
        "from refactory_dsh.nn import Package\n\nPACKAGE = Package(name='added_pkg_state', "
        "description='added by hand')\n")
    (root / registry.ORIGIN).write_text(json.dumps({"origin": "/somewhere", "trust": "generated"}))
    listing = registry.render_catalogue(tmp_path)
    assert "added_pkg_state/  added by hand  [generated]" in listing
    assert "unverified" not in listing
    (root / registry.ORIGIN).write_text("not json")
    assert registry.smoke_state("added_pkg_state", tmp_path) == "passed"


def _runnable(project: Path, name: str, smoke: str) -> None:
    """A workspace package with one mode that runs, as a create run left it."""
    root = registry.workspace_root(project) / name
    root.mkdir(parents=True)
    (root / "__init__.py").write_text(
        "from refactory_dsh.nn import Package\n"
        "from refactory_packages.circle_packing.mode import CirclePacking\n\n"
        f"PACKAGE = Package(name={name!r}, description='fixed by hand', modes=(CirclePacking,),\n"
        "                  ops=('refactory_packages.circle_packing.ops',))\n")
    (root / registry.ORIGIN).write_text(json.dumps({"origin": "create-mode", "trust": "generated",
                                                    "smoke": smoke}))


def test_a_passing_package_smoke_clears_the_mark(tmp_path):
    """A person who fixes a package whose run's smoke failed, and smokes it, sees it verified."""
    _runnable(tmp_path, "hand_fixed_pkg", "pending")
    assert "unverified" in registry.render_catalogue(tmp_path)
    result = registry.smoke(tmp_path, "hand_fixed_pkg/adaptive")
    assert result["exit_ok"] is True
    assert registry.smoke_state("hand_fixed_pkg", tmp_path) == "passed"
    assert "unverified" not in registry.render_catalogue(tmp_path)


def test_a_failing_package_smoke_leaves_the_mark(tmp_path):
    root = registry.workspace_root(tmp_path) / "still_broken_pkg"
    root.mkdir(parents=True)
    (root / "__init__.py").write_text(
        "from refactory_dsh.nn import Package\n"
        "from refactory_dsh.nn.mode import RunResult\n"
        "from refactory_packages.circle_packing.mode import CirclePacking\n\n\n"
        "class Broken(CirclePacking):\n"
        "    def evaluate(self, workdir, model=None, **kwargs):\n"
        "        return RunResult(exit_ok=False, error='still broken')\n\n\n"
        "PACKAGE = Package(name='still_broken_pkg', description='not fixed yet', modes=(Broken,),\n"
        "                  ops=('refactory_packages.circle_packing.ops',))\n")
    (root / registry.ORIGIN).write_text(json.dumps({"origin": "create-mode", "smoke": "pending"}))
    assert registry.smoke(tmp_path, "still_broken_pkg/adaptive")["exit_ok"] is False
    assert registry.smoke_state("still_broken_pkg", tmp_path) == "pending"
    assert "still_broken_pkg/  not fixed yet  [unverified (smoke not passed)]" in (
        registry.render_catalogue(tmp_path))


def test_a_package_smoke_writes_nothing_for_a_package_with_no_record(tmp_path):
    _runnable(tmp_path, "unrecorded_pkg", "passed")
    origin = registry.workspace_root(tmp_path) / "unrecorded_pkg" / registry.ORIGIN
    origin.write_text(json.dumps({"origin": "/elsewhere", "trust": "generated"}))
    before = origin.read_bytes()
    assert registry.smoke(tmp_path, "unrecorded_pkg/adaptive")["exit_ok"] is True
    assert origin.read_bytes() == before, "a package nothing marked is not rewritten"


def test_the_json_catalogue_carries_the_smoke_state(tmp_path):
    """The GUI picker and the CEO read this catalogue; they can now see the mark."""
    from refactory_dsh import console

    _runnable(tmp_path, "catalogued_pkg", "pending")
    entries = {entry["id"]: entry for entry in console.catalogue(project=tmp_path)}
    assert entries["catalogued_pkg/adaptive"]["smoke"] == "pending"
    assert entries["circle_packing/adaptive"]["smoke"] == "passed"
    registry.record_smoke(registry.workspace_root(tmp_path) / "catalogued_pkg", "passed")
    entries = {entry["id"]: entry for entry in console.catalogue(project=tmp_path)}
    assert entries["catalogued_pkg/adaptive"]["smoke"] == "passed"


# ── a smoke that stops before its run ends is a halt, not a repair ──

QUIET = "quiet_smoke_pkg"

#: The created package: one mode whose only work goes quiet for a minute, so its smoke
#: is stopped for inactivity, an outcome the smoke cannot judge.
_QUIET_FILES = {
    "__init__.py": (
        "from refactory_dsh.nn import Package\n"
        "from .mode import Quiet\n\n"
        f"PACKAGE = Package(name={QUIET!r}, modes=(Quiet,), ops=('refactory_packages.{QUIET}.ops',))\n"
    ),
    "ops.py": (
        "import time\n\n"
        "def wait(ctx):\n"
        "    time.sleep(60)\n"
        "    ctx.write_json('best.json', {'best': 1.0})\n"
        "    return {'best': 1.0}\n"
    ),
    "mode.py": (
        "from refactory_dsh import nn\n\n"
        "class Quiet(nn.Mode):\n"
        "    name = 'quiet'\n"
        "    def build(self):\n"
        "        g = nn.Graph()\n"
        f"        g.add(nn.Node('wait', 'op', call='refactory_packages.{QUIET}.ops:wait',"
        " writes=('best.json',), produces=('best',)))\n"
        "        return g\n"
    ),
}

#: The reason the halt carries (`create_ops.smoke_failure`), as the person reads it.
_HALT = "smoke timed out (inactivity, limit 2s); code repair was not attempted"


def _quiet_project(tmp_path: Path, monkeypatch) -> Path:
    project = git_repo(tmp_path / "project")
    root = registry.workspace_root(project) / QUIET
    root.mkdir(parents=True)
    for filename, body in _QUIET_FILES.items():
        (root / filename).write_text(body)
    registry.install_workspace(project)
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    return project


def _smokes(run: Path) -> list[Path]:
    """The smoke runs a run made: `create_ops.smoke` gives each its own directory."""
    return sorted(path for path in (run / "smoke").glob("*") if path.is_dir())


def test_a_smoke_stopped_for_inactivity_is_a_halt_not_a_repair(tmp_path, monkeypatch):
    """The real smoke of a mode that goes quiet is stopped for inactivity, and
    `create_ops.smoke_failure` calls it a halt with the reason the person reads instead of
    a repair (the package check stops the build loop on it, `package_check.check`); the
    smoke ran once."""
    project = _quiet_project(tmp_path, monkeypatch)
    run = tmp_path / "run"
    run.mkdir()
    ctx = nn.RunContext(run, knobs={"smoke_timeout_s": 2, "smoke_items": 3},
                        facts={"name": QUIET, "brief": "smoke it",
                               "artifact": str(registry.where(QUIET, project))},
                        enforce_writes=False)
    ctx.write_json("brief.json", {"brief": "smoke it"})
    ctx.write_json("strategy.json", {"acceptance_criteria": ["it runs"]})
    with pytest.raises(Exception) as raised:
        create_ops.smoke(ctx)
    assert create_ops.smoke_failure(ctx, raised.value) == ("halt", _HALT)
    assert len(_smokes(run)) == 1
    assert json.loads((run / "smoke.json").read_text())["timeout_kind"] == "inactivity"


# ── a halt's reason reaches the walker's status from inside a fork or a data pass ──

def _fork_with_halting_branch() -> nn.Graph:
    """fork -> (body -> gate, side) -> join, the gate out of retries and declared ``halt``."""
    graph = nn.Graph()
    graph.add(nn.Node("fork", "fork", targets=("body", "side")))
    graph.add(nn.Node("body", "op", call="loop_ops:count_visit",
                      writes=("visits.json",), produces=("visits",)))
    graph.add(nn.Node("gate", "gate", evaluator="loop_ops:always_retry", max_iterations=2,
                      on_exhausted="halt"))
    graph.add(nn.Node("side", "op", call="loop_ops:noop"))
    graph.add(nn.Node("join", "join", sources=("gate", "side")))
    graph.add(nn.Node("done", "op", call="loop_ops:noop"))
    graph.connect("fork", "join")
    graph.connect("body", "gate")
    graph.connect("gate", "body", condition="retry")
    graph.connect("gate", "join", condition="proceed")
    graph.connect("side", "join")
    graph.connect("join", "done")
    return graph


@pytest.mark.parametrize("shape", ["fork", "pass", "pass-at-once"])
def test_a_halt_inside_a_fork_or_a_data_pass_keeps_its_reason_on_the_walker(tmp_path, shape):
    """The gate's reason -- here the cap that refused its retry -- is in the run's error
    and its status, wherever the halt happened, as the spine keeps it; not only which
    gate halted."""
    from refactory_dsh.nn.executor import execute
    from test_loop_exhaustion import _loop_graph

    graph = (_fork_with_halting_branch() if shape == "fork"
             else _loop_graph(parallelism=3 if shape == "pass-at-once" else 1, on_exhausted="halt"))
    run = tmp_path / "run"
    result = execute(graph, run, max_steps=400)
    assert result.halted, result.error
    assert "halted the run: max_iterations of 2" in str(result.error), result.error
    status = json.loads((run / ".refactory" / "spine-status.json").read_text())
    assert "max_iterations of 2" in status["error"], status
