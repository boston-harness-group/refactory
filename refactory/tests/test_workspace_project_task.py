"""A sealed agent step whose pass's Task lives in a project package.

An agent node's worker (`worker_node`) is its own process: a Task under the project's
``.factory/packages/`` is importable there only once that root is installed on
``refactory_packages``, as a node command installs it for its ops
(`run.install_workspace_packages`). `workspace._tool_path` must do the same before it
reads the Task's tool environment.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

from refactory_dsh import registry, workspace
from refactory_dsh.items import PASS_MARKER

_TASK = '''
import sys
from refactory_dsh.task import Task, ToolEnvironment


class ProjectTask(Task):
    name = "ws_project_task_probe"
    tool_environment = ToolEnvironment(summary="python3 = the tests' interpreter",
                                       python=lambda: sys.executable)
'''


def test_tool_path_imports_a_task_from_a_project_package(tmp_path, monkeypatch):
    """Mutation: dropping `install_workspace_packages()` from `_tool_path` → the worker
    cannot import ``refactory_packages.ws_project_task_probe`` and the step is refused
    (`WorkspaceError: ... No module named ...`)."""
    project = tmp_path / "project"
    pkg = project / registry.WORKSPACE / "ws_project_task_probe"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "tasks.py").write_text(_TASK)
    item = tmp_path / "run" / "passes" / "data" / "0_a"
    (item / PASS_MARKER).parent.mkdir(parents=True)
    (item / PASS_MARKER).write_text(
        json.dumps({"task": "refactory_packages.ws_project_task_probe.tasks:ProjectTask"}))
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    root = tmp_path / "ws"
    (root / "work").mkdir(parents=True)
    ws = SimpleNamespace(node="agent", root=root, path=root / "work", tool_environment=None)
    try:
        made = workspace._tool_path(ws, item)
        assert made is not None
        assert ws.tool_environment["task"].endswith(":ProjectTask")
    finally:
        registry.uninstall_workspace(project)
        for name in [m for m in sys.modules if m.startswith("refactory_packages.ws_project_task_probe")]:
            del sys.modules[name]
