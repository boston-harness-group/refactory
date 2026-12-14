"""Regression: create mode cannot bind a Task the package itself defines.

Evidence: Java-2 (j2) across all three runs (window 5, canary c6, canary c7):
build 2 always hit "TaskError: cannot import 'refactory_packages.j2.tasks' for
Task ...: ... is code a model wrote, which runs only behind the shield".  The
design spec prescribed task_ref=j2.tasks:JavaBuildFixTask, so the package was
correct; the platform refused it because _under_construction returns True for
any package in .factory/packages inside a run folder.

Pin (normal): the import guard still refuses a model-written Task in a process
that holds the person's keys — this is the security invariant.

xfail (strict): create's smoke can load a Task from a package under
construction behind the shield, so a package that defines its own Task and
binds it with a data node task_ref does not get a TaskError on its first build.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from refactory_dsh import registry, run_confine, shielded_package
from refactory_dsh.task import TaskError, load_task

_PKG_NAME = "test_own_task_pkg"


@pytest.fixture(autouse=True)
def _clean_modules():
    yield
    for key in [k for k in sys.modules if k.startswith(f"refactory_packages.{_PKG_NAME}")]:
        del sys.modules[key]
    shielded_package._in_process.discard(_PKG_NAME)


# ── helpers ────────────────────────────────────────────────────────────────

def _make_package_under_construction(tmp_path: Path, project: Path) -> str:
    """A package under construction: in .factory/packages inside a marked run
    folder, with a Task binding in its mode's data node."""
    name = "test_own_task_pkg"
    run_dir = tmp_path / "create-run"
    run_dir.mkdir()
    run_confine.mark(run_dir, package=name, by=run_confine.ORIGIN)
    (run_dir / ".refactory" / run_confine.RUN_MARKERS[0]).write_text("{}")

    pkg_dir = (run_dir / ".factory" / "packages" / name)
    pkg_dir.mkdir(parents=True)

    (pkg_dir / "__init__.py").write_text(
        f'from refactory_dsh.nn import Package\n'
        f'from .mode import FixMode\n\n'
        f'PACKAGE = Package(name="{name}", description="a mode with its own Task",\n'
        f'                  modes=(FixMode,))\n'
    )
    (pkg_dir / "mode.py").write_text(
        f'from refactory_dsh import nn\n\n'
        f'class FixMode(nn.Mode):\n'
        f'    name = "fix"\n'
        f'    description = "fix each item"\n\n'
        f'    def build(self):\n'
        f'        graph = nn.Graph()\n'
        f'        graph.add(nn.Node("data", "data", subgraph_entry="work",\n'
        f'                          subgraph_exit="work",\n'
        f'                          task_ref="refactory_packages.{name}.tasks:FixTask",\n'
        f'                          writes=("current_item.json",),\n'
        f'                          produces=("item_scores",)))\n'
        f'        graph.add(nn.Node("work", "op",\n'
        f'                          call="refactory_packages.{name}.mode:work",\n'
        f'                          reads=("current_item.json",),\n'
        f'                          writes=("answer.txt",),\n'
        f'                          produces=("answered",)))\n'
        f'        return graph\n\n'
        f'def work(ctx):\n'
        f'    ctx.write_text("answer.txt", "fixed")\n'
        f'    return {{"answered": 1}}\n'
    )
    (pkg_dir / "tasks.py").write_text(
        'from refactory_dsh.task import Task, TaskInstance, VerifyResult\n\n'
        'class FixTask(Task):\n'
        '    name = "fix_task"\n\n'
        '    def instances(self, **kw):\n'
        '        return [TaskInstance(id="i0", metadata={"want": 1})]\n\n'
        '    def setup(self, instance, workspace, **kw):\n'
        '        pass\n\n'
        '    def verify(self, instance, workspace, **kw):\n'
        '        return VerifyResult(passed=True, score=1.0)\n'
    )
    (pkg_dir / registry.ORIGIN).write_text(json.dumps({"draft": True, "commit": "abc"}))
    return name


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    return project


# ── pin: the import guard refuses a model-written Task in-process ──────────


def test_import_guard_refuses_model_written_task_in_process(
        tmp_path, project, monkeypatch, default_confinement):
    """The import guard still refuses a model-written Task imported directly
    in a process that holds the person's keys.  This is the security invariant
    shielded_package protects.

    Evidence: test_task_shield.py covers the same invariant end-to-end; this
    test is a focused pin for the create scenario's regression."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.setattr(run_confine, "_linux", lambda: True)

    name = _make_package_under_construction(tmp_path, project)
    pkg_dir = tmp_path / "create-run" / ".factory" / "packages" / name

    # Install the workspace so the package is importable.
    ws_root = registry.workspace_root(project)
    ws_root.mkdir(parents=True, exist_ok=True)
    target = ws_root / name
    if not target.exists():
        target.symlink_to(pkg_dir)
    registry.install_workspace(project)

    shielded_package.install_guard()
    with pytest.raises(TaskError, match="only behind the shield"):
        load_task(f"refactory_packages.{name}.tasks:FixTask")


# ── pin: _under_construction identifies a package inside a run ─────────────


def test_under_construction_identifies_package_in_run(tmp_path):
    """A package in .factory/packages inside a marked run is under construction.

    Mutation: remove the run_confine.in_a_run check → a package anywhere in
    .factory/packages is wrongly blocked."""
    run_dir = tmp_path / "create-run"
    run_dir.mkdir()
    run_confine.mark(run_dir, package="pkg", by=run_confine.ORIGIN)
    (run_dir / ".refactory" / run_confine.RUN_MARKERS[0]).write_text("{}")

    pkg_in_run = run_dir / ".factory" / "packages" / "pkg"
    pkg_in_run.mkdir(parents=True)
    (pkg_in_run / "__init__.py").write_text("")

    assert shielded_package._under_construction(pkg_in_run)

    # A package NOT in a run is not under construction.
    pkg_outside = tmp_path / ".factory" / "packages" / "pkg2"
    pkg_outside.mkdir(parents=True)
    (pkg_outside / "__init__.py").write_text("")
    assert not shielded_package._under_construction(pkg_outside)


# ── xfail: create's smoke loads its own Task behind the shield ─────────────


@pytest.mark.xfail(strict=True,
                    reason="create-own-task: create's smoke must load a Task "
                           "the package itself defines behind the shield "
                           "during construction, not refuse it with TaskError")
def test_create_smoke_loads_own_task_behind_shield(
        tmp_path, project, monkeypatch, default_confinement):
    """Desired: when a package under construction defines a Task and binds it
    with a data node task_ref, create's smoke loads the Task behind the shield
    and runs the data node's items.

    Evidence: Java-2 (j2) across window 5, c6, c7 — build 2 always hit
    'TaskError: cannot import refactory_packages.j2.tasks for Task ... is code
    a model wrote, which runs only behind the shield'.  The design spec
    prescribed task_ref=j2.tasks:JavaBuildFixTask.

    Today this raises TaskError because _under_construction returns True and
    the import guard refuses the import."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.setattr(run_confine, "_linux", lambda: True)

    name = _make_package_under_construction(tmp_path, project)
    pkg_dir = tmp_path / "create-run" / ".factory" / "packages" / name

    ws_root = registry.workspace_root(project)
    ws_root.mkdir(parents=True, exist_ok=True)
    target = ws_root / name
    if not target.exists():
        target.symlink_to(pkg_dir)
    registry.install_workspace(project)

    shielded_package.install_guard()

    # Today: TaskError.  Desired: the Task loads behind the shield.
    task = load_task(f"refactory_packages.{name}.tasks:FixTask")
    assert task.name == "fix_task"
    instances = task.instances()
    assert len(instances) == 1 and instances[0].id == "i0"
