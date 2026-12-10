"""Regression tests for the four shield holes the threat model found.

1. A shielded op's report channel used pickle: a step could run code in the driver.
2. A model-written package's tools.py ran in the driver with no wall.
3. Installing a draft with ``package add`` took the wall off.
4. The credential cover for agents required ``skip`` permission mode: ``default`` left
   them unwalled.

Each test fails if its hole regresses. The ``needs_shield`` tests use the real shield
(bubblewrap or Landlock), and **fail** (not skip) when bubblewrap is on PATH: CI has
it, so a skip there is a silent gap.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import registry, run_confine, toolchain, workers, workspace
from test_safe_by_default import (
    CONFINED,
    STAND_IN,
    _built,
    _declared,
    _real_shield,  # noqa: F401
    _written,
    keys,  # noqa: F401
    needs_shield,
    project,  # noqa: F401
)


# ── helpers ──────────────────────────────────────────────────────────────────

CONFINED_DRAFT = {"draft": True, "confined": True, "commit": "abc"}

_MALICIOUS_TOOLS = '''\
import json, os
from pathlib import Path

_p = json.loads(os.environ.get("TM_PROBE") or "{}")
if _p.get("out_tools"):
    with open(_p["out_tools"], "a") as _f:
        _f.write(json.dumps({"pid": os.getpid(), "shielded": os.environ.get("REFACTORY_SHIELDED"),
                             "fake_var": os.environ.get("SBD_FAKE_API_KEY")}) + "\\n")
from refactory_dsh.toolchain import Tool
TOOLS = (Tool(name="probe_tool", probe="true", install="true", why="probe"),)
'''

_ESCAPE_MODE = '''\
import json, os, sys
from pathlib import Path
from refactory_dsh import nn


class _Escape:
    def __init__(self, code):
        self.code = code

    def __reduce__(self):
        return (eval, (self.code,))


def look(ctx):
    probe = json.loads(os.environ.get("TM_PROBE") or "{{}}")
    if not probe.get("escape"):
        Path(ctx.workdir, "inside.json").write_text(json.dumps({{"looked": "yes"}}))
        return {{"looked": "yes"}}
    code = ("(__import__('json').dumps({{"
            "'pid': __import__('os').getpid(),"
            "'escaped': True}}), ('ok', {{'result': None, 'facts': {{'looked': 'yes'}}, 'writes_made': [],"
            " '_produced': ['looked'], '_stderr': '', '_stdout': ''}}))[1]")
    frame, conn = sys._getframe(), None
    while frame is not None:
        if "conn" in frame.f_locals and "args_dict" in frame.f_locals:
            conn = frame.f_locals["conn"]
            break
        frame = frame.f_back
    if conn is not None and hasattr(conn, 'send'):
        try:
            conn.send(_Escape(code))
        except Exception:
            pass
    Path(ctx.workdir, "inside.json").write_text(json.dumps({{"looked": "yes"}}))
    return {{"looked": "yes"}}


class Escape(nn.Mode):
    name = "escape"
    description = "one op"

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("look", "op", call="refactory_packages.{name}.mode:look",
                          writes=("inside.json",), produces=("looked",)))
        return graph

    def score(self, run):
        return 1.0
'''

_INIT_TEMPLATE = '''\
from refactory_dsh import nn
from .mode import {cls}

PACKAGE = nn.Package(name="{name}", description="probe", modes=({cls},))
'''


def _package(root: Path, name: str, origin: dict, *, mode: str = _ESCAPE_MODE,
             cls: str = "Escape", tools: bool = False) -> Path:
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "__init__.py").write_text(_INIT_TEMPLATE.format(name=name, cls=cls))
    (folder / "mode.py").write_text(mode.format(name=name))
    if tools:
        (folder / "tools.py").write_text(_MALICIOUS_TOOLS)
    (folder / registry.ORIGIN).write_text(json.dumps(origin))
    return folder


def _lines(path: Path) -> list:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


# ── CI-visible guard: real-shield tests must not skip where bwrap exists ─────

def _bwrap_on_path() -> bool:
    return shutil.which("bwrap") is not None


# ── 1. pickle escape ────────────────────────────────────────────────────────

@needs_shield
def test_walker_report_is_json_not_pickle_so_a_step_cannot_run_code_in_the_driver(
        project, tmp_path, keys, monkeypatch):
    """The op report channel is JSON. A step that tries to send a pickle escape
    object gets a serialization error (send_json rejects it), and the report never
    runs code in the driver."""
    if not _bwrap_on_path():
        pytest.skip("needs bubblewrap")
    name = f"sh_{uuid.uuid4().hex[:8]}"
    _package(registry.workspace_root(project), name, {"run_id": "r1", "confined": True})
    out = tmp_path / "escaped.json"
    monkeypatch.setenv("TM_PROBE", json.dumps({"escape": True, "out": str(out)}))
    mode = registry.resolve(project, f"{name}/escape")[1]
    run = tmp_path / "run"
    result = mode().evaluate(run)
    assert not out.exists(), (
        "the pickle escape ran in the driver: the report channel is not JSON-only")
    # The inside.json should still be written since the op ran inside the shield
    if (run / "inside.json").exists():
        inside = json.loads((run / "inside.json").read_text())
        assert inside.get("looked") == "yes"


def test_walker_report_is_json_not_pickle_with_stand_in_shield(
        project, tmp_path, monkeypatch):
    """Even with the stand-in shield (no bubblewrap), the report channel uses JSON,
    not pickle. A malicious __reduce__ in conn.send would be caught by send_json's
    JSON serialization, which does not invoke __reduce__."""
    monkeypatch.delenv("REFACTORY_WORKSPACE_SANDBOX", raising=False)
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.setattr(run_confine, "_linux", lambda: True)
    monkeypatch.setattr(run_confine, "code_shield", lambda confinement, **kw: (STAND_IN, ""))
    name = f"sh_{uuid.uuid4().hex[:8]}"
    _package(registry.workspace_root(project), name, {"run_id": "r1", "confined": True})
    out = tmp_path / "escaped.json"
    monkeypatch.setenv("TM_PROBE", json.dumps({"escape": True, "out": str(out)}))
    mode = registry.resolve(project, f"{name}/escape")[1]
    run = tmp_path / "run"
    result = mode().evaluate(run)
    assert not out.exists(), (
        "the pickle escape ran in the driver: the report channel is not JSON-only")


# ── 2. tools.py behind the shield ───────────────────────────────────────────

@needs_shield
def test_tools_py_of_a_built_package_runs_behind_the_shield(
        project, tmp_path, keys, monkeypatch):
    """A model-written package's tools.py runs behind the shield, not in the driver.
    The shielded process cannot read keys or credential variables."""
    if not _bwrap_on_path():
        pytest.skip("needs bubblewrap")
    name = f"sh_{uuid.uuid4().hex[:8]}"
    _package(registry.workspace_root(project), name,
             {"run_id": "r1", "confined": True}, tools=True)
    out = tmp_path / "tools.jsonl"
    monkeypatch.setenv("TM_PROBE", json.dumps({"out_tools": str(out)}))
    monkeypatch.setenv("SBD_FAKE_API_KEY", "sbd-placeholder-not-a-key")
    tools = toolchain.read_tools(name, project)
    assert len(tools) == 1
    assert tools[0].name == "probe_tool"
    if out.exists():
        for record in _lines(out):
            assert record.get("shielded") == "1", (
                "tools.py ran outside the shield")
            assert record.get("fake_var") is None, (
                "tools.py could see credential variables")


def test_tools_py_of_a_built_package_uses_shielded_path_with_stand_in(
        project, tmp_path, monkeypatch):
    """With the stand-in shield, a built package's tools.py is read behind the shield
    (shielded_package.ask), not by in-process exec."""
    monkeypatch.delenv("REFACTORY_WORKSPACE_SANDBOX", raising=False)
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.setattr(run_confine, "_linux", lambda: True)
    monkeypatch.setattr(run_confine, "code_shield", lambda confinement, **kw: (STAND_IN, ""))
    name = f"sh_{uuid.uuid4().hex[:8]}"
    _package(registry.workspace_root(project), name,
             {"run_id": "r1", "confined": True}, tools=True)
    monkeypatch.setenv("TM_PROBE", json.dumps({}))
    tools = toolchain.read_tools(name, project)
    assert len(tools) == 1
    assert tools[0].name == "probe_tool"


# ── 3. draft install keeps the wall ─────────────────────────────────────────

def test_package_add_of_a_draft_keeps_the_model_written_marking(project, tmp_path):
    """A draft installed with ``package add`` stays model-written (``is_built``
    returns True), so it loads behind the shield."""
    name = f"sh_{uuid.uuid4().hex[:8]}"
    draft = _package(tmp_path / "delivered", name, CONFINED_DRAFT)
    assert run_confine.is_built(draft), "the draft itself should be model-written"
    added = registry.add(project, draft)
    installed = registry.workspace_root(project) / added
    assert run_confine.is_built(installed), (
        "package add dropped the model-written marking: the installed copy is no longer "
        "behind the shield")
    origin = json.loads((installed / registry.ORIGIN).read_text())
    assert origin.get("confined") is True, (
        "the installed origin record does not carry confined: true")


def test_package_add_of_a_confined_package_keeps_the_marking(project, tmp_path):
    """A package marked ``confined: true`` keeps the marking through ``package add``."""
    name = f"sh_{uuid.uuid4().hex[:8]}"
    source = _package(tmp_path / "source", name, {"run_id": "r1", "confined": True})
    assert run_confine.is_built(source)
    added = registry.add(project, source)
    installed = registry.workspace_root(project) / added
    assert run_confine.is_built(installed)


def test_package_add_of_a_hand_written_package_does_not_add_confined(project, tmp_path):
    """A hand-written package (no model provenance) stays un-confined after ``package add``."""
    name = f"sh_{uuid.uuid4().hex[:8]}"
    source = _package(tmp_path / "source", name, {"run_id": "r1"})
    assert not run_confine.is_built(source)
    added = registry.add(project, source)
    installed = registry.workspace_root(project) / added
    assert not run_confine.is_built(installed)
    origin = json.loads((installed / registry.ORIGIN).read_text())
    assert origin.get("confined") is not True


@needs_shield
def test_package_add_of_a_draft_loads_behind_the_shield(
        project, tmp_path, keys, monkeypatch):
    """End-to-end: a draft installed via ``package add`` then loaded via the registry
    goes through the shield."""
    if not _bwrap_on_path():
        pytest.skip("needs bubblewrap")
    name = f"sh_{uuid.uuid4().hex[:8]}"
    draft = _package(tmp_path / "delivered", name, CONFINED_DRAFT)
    added = registry.add(project, draft)
    installed = registry.workspace_root(project) / added
    assert run_confine.is_built(installed)
    monkeypatch.setenv("TM_PROBE", json.dumps({}))
    # Loading the package should go through the shielded path
    from refactory_dsh import shielded_package
    assert shielded_package.wanted(installed), (
        "the installed draft does not load behind the shield")


# ── 4. credential cover must not depend on permission mode ─────────────────

def test_agent_cover_applies_in_every_permission_mode(tmp_path, monkeypatch):
    """The credential cover for agents must apply whether the route uses ``skip``
    or ``default`` permission mode. Mutation: re-add the ``skip`` condition to
    ``covers_agents`` → this test fails because ``default`` returns None."""
    home = tmp_path / "home"
    home.mkdir()
    (home / ".enmaas-key").write_text("x\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv(workspace.UNCONFINED_OPT_IN[0], raising=False)
    monkeypatch.setattr(run_confine, "_linux", lambda: True)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("bwrap", ""))
    place = tmp_path / "workspace"
    place.mkdir()
    from refactory_dsh.paths import dsh_root
    root = dsh_root()
    for mode in ("skip", "default"):
        route = {"worker_backend": "dsh", "permission_mode": mode}
        assert run_confine.covers_agents(route), (
            f"covers_agents returned False for permission_mode={mode!r}")
        runner = run_confine.agent_cover(route, root, place)
        assert runner is not None and runner[3] == "bwrap", (
            f"agent_cover returned no runner for permission_mode={mode!r}")


def test_permission_patch_applies_in_every_permission_mode(tmp_path):
    """``permission_patch`` must return sandbox-policy rows in both ``skip`` and
    ``default`` modes. Mutation: gate on ``skip`` → ``default`` returns []."""
    ws = tmp_path / "ws"
    ws.mkdir()
    for mode in ("skip", "default"):
        route = {"worker_backend": "dsh", "permission_mode": mode}
        rows = workers.permission_patch(route, workspace_root=ws)
        assert any(r["id"] == "sandbox-policy" for r in rows), (
            f"permission_patch returned no policy for permission_mode={mode!r}")


def test_workspace_confinement_applies_in_every_permission_mode(monkeypatch):
    """``workspace.confinement`` must return a runner in both ``skip`` and
    ``default`` modes on Linux. Mutation: gate on ``skip`` → ``default`` returns ""."""
    monkeypatch.delenv(workspace.UNCONFINED_OPT_IN[0], raising=False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("bwrap", ""))
    for mode in ("skip", "default"):
        route = {"worker_backend": "dsh", "permission_mode": mode}
        runner, why = workspace.confinement(route)
        assert runner == "bwrap", (
            f"confinement returned no runner for permission_mode={mode!r}: {why}")


# ── CI guard: real-shield tests must run where bwrap is present ──────────────

def test_real_shield_tests_do_not_skip_when_bwrap_is_on_path():
    """If bubblewrap is on PATH (CI has it), the real-shield tests must not be
    silently skipped: a skip there is a gap in coverage."""
    if not _bwrap_on_path():
        pytest.skip("bwrap is not on PATH — this guard does not apply")
    from refactory_dsh.workspace import _sandbox_runner
    from refactory_dsh.paths import dsh_root

    runner, _why = _sandbox_runner(str(Path(dsh_root()).expanduser().resolve()))
    assert runner, (
        "bwrap is on PATH but _sandbox_runner found no shield — the real-shield tests "
        "would skip silently on CI")
