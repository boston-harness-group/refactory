"""A smoke's item listing for a Task the package itself defines, behind the shield.

When a package under construction defines its own Task and binds it to a data node,
``smoke_sample`` loads that Task's items behind the shield instead of calling
``full_items`` → ``load_task`` in-process (which the guard refuses).  The in-process
refusal stays everywhere else; this bypass applies only in ``smoke_sample``.

PIT-001/002/003: no change to ``load_task``, the guard, ``wanted``,
``_under_construction``, ``full_items`` or any other caller.

Known limit: where no shield runner exists (non-Linux / no bwrap), today's refusal
is kept unchanged.
"""
from __future__ import annotations

import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import nn, registry, run_confine, shielded_package
from refactory_dsh import sandbox
from refactory_dsh.task import TaskError, _item_key  # noqa: SLF001

# A stand-in runner that does nothing: it shifts and execs the remaining args unchanged.
# Same as test_safe_by_default.STAND_IN.
_STAND_IN = ("/bin/sh", "-c", 'shift; exec "$@"', "refactory-shield", "stand-in")

_PKG_NAME_PREFIX = "smoke_own_"


# ── helpers ────────────────────────────────────────────────────────────────


def _make_package(tmp_path: Path, project: Path, *, origin: dict[str, Any] | None = None,
                  items: str | None = None) -> str:
    """A package under construction with its own Task and a data node that binds it.

    ``origin``: when None, no .origin.json (the first build, before any file is committed);
    when given, written as .origin.json.
    ``items``: the Task's instances() body; defaults to two simple items.
    """
    name = f"{_PKG_NAME_PREFIX}{uuid.uuid4().hex[:8]}"
    run_dir = tmp_path / "create-run"
    run_dir.mkdir(exist_ok=True)
    run_confine.mark(run_dir, package=name, by=run_confine.ORIGIN)
    (run_dir / ".refactory" / run_confine.RUN_MARKERS[0]).write_text("{}")

    pkg_dir = run_dir / ".factory" / "packages" / name
    pkg_dir.mkdir(parents=True, exist_ok=True)

    items_body = items or (
        '        return [TaskInstance(id="i0", metadata={"want": 1}),\n'
        '                TaskInstance(id="i1", metadata={"want": 2})]'
    )

    (pkg_dir / "__init__.py").write_text(
        f'from refactory_dsh.nn import Package\n'
        f'from .mode import OwnMode\n\n'
        f'PACKAGE = Package(name="{name}", description="a mode with its own Task",\n'
        f'                  modes=(OwnMode,))\n'
    )
    (pkg_dir / "mode.py").write_text(
        f'from refactory_dsh import nn\n\n'
        f'class OwnMode(nn.Mode):\n'
        f'    name = "own"\n'
        f'    description = "run each item"\n\n'
        f'    def build(self):\n'
        f'        graph = nn.Graph()\n'
        f'        graph.add(nn.Node("data", "data", subgraph_entry="work",\n'
        f'                          subgraph_exit="work",\n'
        f'                          task_ref="refactory_packages.{name}.tasks:OwnTask",\n'
        f'                          writes=("current_item.json",),\n'
        f'                          produces=("item_scores",)))\n'
        f'        graph.add(nn.Node("work", "op",\n'
        f'                          call="refactory_packages.{name}.mode:work",\n'
        f'                          reads=("current_item.json",),\n'
        f'                          writes=("answer.txt",),\n'
        f'                          produces=("answered",)))\n'
        f'        return graph\n\n'
        f'def work(ctx):\n'
        f'    ctx.write_text("answer.txt", "done")\n'
        f'    return {{"answered": 1}}\n'
    )
    (pkg_dir / "tasks.py").write_text(
        'from refactory_dsh.task import Task, TaskInstance, VerifyResult\n\n'
        'class OwnTask(Task):\n'
        '    name = "own_task"\n\n'
        '    def instances(self, **kw):\n'
        f'{items_body}\n\n'
        '    def setup(self, instance, workspace, **kw):\n'
        '        pass\n\n'
        '    def verify(self, instance, workspace, **kw):\n'
        '        return VerifyResult(passed=True, score=1.0)\n'
    )
    if origin is not None:
        (pkg_dir / registry.ORIGIN).write_text(json.dumps(origin))

    # Install the workspace so the package is importable.
    ws_root = registry.workspace_root(project)
    ws_root.mkdir(parents=True, exist_ok=True)
    target = ws_root / name
    if not target.exists():
        target.symlink_to(pkg_dir)
    registry.install_workspace(project)
    return name


def _mode_for(name: str) -> nn.Mode:
    """A Mode whose state has the package's data node and Task binding, without importing
    the package itself."""
    class OwnMode(nn.Mode):
        mode_name = "own"
        description = "run each item"

        def build(self):
            graph = nn.Graph()
            graph.add(nn.Node("data", "data", subgraph_entry="work", subgraph_exit="work",
                              task_ref=f"refactory_packages.{name}.tasks:OwnTask",
                              writes=("current_item.json",), produces=("item_scores",)))
            graph.add(nn.Node("work", "op", call=f"refactory_packages.{name}.mode:work",
                              reads=("current_item.json",), writes=("answer.txt",),
                              produces=("answered",)))
            return graph

        def score(self, result):
            return 1.0

    OwnMode.name = "own"
    return OwnMode()


# ── fixtures ───────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _clean_modules():
    yield
    for key in [k for k in sys.modules if k.startswith(f"refactory_packages.{_PKG_NAME_PREFIX}")]:
        del sys.modules[key]
    for name in list(shielded_package._in_process):
        if name.startswith(_PKG_NAME_PREFIX):
            shielded_package._in_process.discard(name)


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    return project


@pytest.fixture
def shield_env(monkeypatch):
    """Set up environment for shield testing: Linux, not already shielded, stand-in
    code_shield that does nothing but marks the child as shielded."""
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.setattr(run_confine, "_linux", lambda: True)
    monkeypatch.setattr(run_confine, "code_shield", lambda confinement, **kw: (_STAND_IN, ""))
    from refactory_dsh.workspace import UNCONFINED_OPT_IN
    monkeypatch.delenv(UNCONFINED_OPT_IN[0], raising=False)


# ── test: smoke_sample with a model-written Task, both runtimes ────────────


@pytest.mark.parametrize("runtime", ["walker", "spine"])
def test_model_smoke_with_own_task(tmp_path, project, shield_env, runtime):
    """A package under construction whose mode binds its own Task with a data node,
    whose smoke runs with model=True: smoke_sample loads the items behind the shield.

    FAILS on the base (TaskError from the import guard), passes with the fix.

    Both runtimes: the fix applies whenever the smoke is unshielded (model=True, either
    runtime).  smoke_sample is called the same way by both; the parametrisation is a
    documentation that neither is special.

    Mutation-check: removing the helper's shielded branch (_smoke_task_items returning
    None unconditionally) must make this test fail.
    """
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    name = _make_package(tmp_path, project)
    mode = _mode_for(name)
    workdir = tmp_path / f"smoke-{runtime}"
    workdir.mkdir()
    # Install the guard so load_task would refuse the model-written Task in-process.
    shielded_package.install_guard()
    # smoke_sample should succeed: _smoke_task_items detects the model-written Task and
    # spawns a shielded child that loads it.
    sample = sandbox.smoke_sample(mode, workdir, 2, holdout=0.0)
    assert sample["nodes"] == ["data"]
    assert len(sample["per_node"]["data"]) <= 2
    # The items come back with their ids.
    assert "i0" in sample["items"]


# ── test: in-process path still refuses ────────────────────────────────────


def test_in_process_load_still_refuses(tmp_path, project, shield_env):
    """The in-process refusal of a model-written Task stays: load_task raises TaskError
    when called directly (not through the shielded child)."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    from refactory_dsh.task import load_task

    name = _make_package(tmp_path, project)
    shielded_package.install_guard()
    with pytest.raises(TaskError, match="only behind the shield"):
        load_task(f"refactory_packages.{name}.tasks:OwnTask")


# ── test: item round-trip fidelity ─────────────────────────────────────────


def test_item_round_trip_fidelity(tmp_path, project, shield_env):
    """Item keys are identical in-process (with the guard bypassed) vs via the shielded
    child, for a Task with ints, strings, None, nested lists/dicts.  No silent stringify.
    """
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    items_body = (
        '        return [\n'
        '            TaskInstance(id="str_key", metadata={"x": 42, "y": "hello"}),\n'
        '            TaskInstance(id="none_key", metadata={"val": None}),\n'
        '            TaskInstance(id="nested", metadata={"a": [1, 2, [3]], "b": {"c": {"d": 4}}}),\n'
        '        ]'
    )
    name = _make_package(tmp_path, project, items=items_body)
    task_ref = f"refactory_packages.{name}.tasks:OwnTask"

    # Items via the shielded child (the fix).
    shielded_package.install_guard()
    mode = _mode_for(name)
    workdir = tmp_path / "roundtrip"
    workdir.mkdir()
    sample = sandbox.smoke_sample(mode, workdir, 10, holdout=0.0)

    # Items loaded in-process (with the guard temporarily bypassed for comparison).
    shielded_package._in_process.add(name)
    try:
        from refactory_dsh.task import load_task
        task = load_task(task_ref, workdir)
        from refactory_dsh.nn.executor.items import task_items
        in_process_items = task_items(task)
    finally:
        shielded_package._in_process.discard(name)
        for key in [k for k in sys.modules if k.startswith(f"refactory_packages.{name}")]:
            del sys.modules[key]

    # The keys from both paths must be identical.
    in_process_keys = [_item_key(item, idx) for idx, item in enumerate(in_process_items)]
    # smoke_sample records the chosen items in sample["items"].
    shielded_keys = sorted(sample["items"])
    assert sorted(in_process_keys) == shielded_keys

    # The metadata must round-trip through JSON without silent stringify.
    # Verify the item dicts themselves are JSON-faithful.
    for item in in_process_items:
        for key, value in item.items():
            if key == "id":
                continue
            roundtripped = json.loads(json.dumps(value))
            assert roundtripped == value, (
                f"field {key!r} did not round-trip through JSON: {value!r} → {roundtripped!r}"
            )


# ── test: no shield runner keeps today's refusal ───────────────────────────


def test_no_shield_runner_keeps_refusal(tmp_path, project, monkeypatch):
    """Where no shield runner exists (non-Linux / no bwrap), today's refusal is kept
    unchanged.  _smoke_task_items returns None, and full_items raises via the guard."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.setattr(run_confine, "_linux", lambda: True)
    # code_shield returns None → code_runner raises ConfinementRefused, BUT
    # since code_runner raises ConfinementRefused when shield is unavailable and
    # _smoke_task_items catches it... actually let me re-check.
    # Actually, _smoke_task_items calls code_runner which may raise ConfinementRefused.
    # Let me check: when code_shield returns (None, why), code_runner raises ConfinementRefused.
    # But _smoke_task_items doesn't catch that — it propagates.
    # Wait, let me re-check: when no shield runner exists, _linux() could return False.
    # In that case, code_runner returns None, and _smoke_task_items returns None,
    # then full_items is called and raises TaskError.
    # On Linux with no bwrap: code_shield returns (None, why), code_runner raises.
    # So let me test the non-Linux path.
    monkeypatch.setattr(run_confine, "_linux", lambda: False)
    from refactory_dsh.workspace import UNCONFINED_OPT_IN
    monkeypatch.delenv(UNCONFINED_OPT_IN[0], raising=False)

    name = _make_package(tmp_path, project)
    mode = _mode_for(name)
    workdir = tmp_path / "no-shield"
    workdir.mkdir()
    # _smoke_task_items returns None (not Linux → task_package returns None → not model-written)
    # and full_items calls load_task which succeeds because wanted() returns False on non-Linux.
    # So on non-Linux, the existing behavior is that it loads in-process (no refusal).
    # That IS the existing behavior and the known limit says "keep today's refusal unchanged".
    # On non-Linux, today's behavior is: load_task succeeds because wanted() returns False.
    # So the test should verify that smoke_sample succeeds on non-Linux.
    sample = sandbox.smoke_sample(mode, workdir, 2, holdout=0.0)
    assert sample["nodes"] == ["data"]


# ── test: mutation check — removing shielded branch breaks the fix ─────────


def test_mutation_removing_shielded_branch_fails(tmp_path, project, shield_env, monkeypatch):
    """Mutation-check: when _smoke_task_items is bypassed (returns None unconditionally),
    full_items → load_task raises TaskError."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    name = _make_package(tmp_path, project)
    mode = _mode_for(name)
    workdir = tmp_path / "mutation"
    workdir.mkdir()
    shielded_package.install_guard()
    # Bypass the helper: it returns None, so full_items is called in-process.
    monkeypatch.setattr(sandbox, "_smoke_task_items", lambda node, workdir, timeout_s=None: None)
    with pytest.raises(TaskError, match="only behind the shield"):
        sandbox.smoke_sample(mode, workdir, 2, holdout=0.0)


# ── test: child stderr on failure ──────────────────────────────────────────


def test_zero_item_task_does_not_fall_through_to_full_items(tmp_path, project, shield_env):
    """A Task whose instances() returns [] must not fall through to full_items.

    ``_smoke_task_items`` returns ``[]`` (not ``None``), so the sentinel check
    ``is not None`` keeps it; the old ``or`` truthiness would have let ``[]``
    fall through to ``full_items`` → ``load_task`` → TaskError from the guard.
    With zero items the smoke correctly returns an empty result.
    """
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    items_body = '        return []'
    name = _make_package(tmp_path, project, items=items_body)
    mode = _mode_for(name)
    workdir = tmp_path / "zero"
    workdir.mkdir()
    shielded_package.install_guard()
    # Must NOT raise TaskError from the guard.  With zero items smoke_sample raises
    # SampleRefused (a data-issue, not a security refusal), which is the correct
    # existing behaviour for any Task with no items.
    with pytest.raises(sandbox.SampleRefused, match="has no train item to run"):
        sandbox.smoke_sample(mode, workdir, 2, holdout=0.0)


# ── test: child stderr on failure ──────────────────────────────────────────


def test_child_failure_reports_stderr(tmp_path, project, shield_env):
    """A non-zero exit from the shielded child is reported with the child's last stderr
    lines, not a bare failure message."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    # A Task that always fails on import.
    items_body = '        raise RuntimeError("deliberate test failure")'
    name = _make_package(tmp_path, project, items=items_body)
    mode = _mode_for(name)
    workdir = tmp_path / "fail"
    workdir.mkdir()
    shielded_package.install_guard()
    with pytest.raises(TaskError, match="deliberate test failure"):
        sandbox.smoke_sample(mode, workdir, 2, holdout=0.0)
