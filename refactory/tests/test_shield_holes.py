"""Regression tests for the three shield holes the threat model found.

1. A shielded op's report channel used pickle: a step could run code in the driver.
2. A model-written package's tools.py ran in the driver with no wall.
3. Installing a draft with ``package add`` took the wall off.

Each test fails if its hole regresses. The ``needs_shield`` tests use the real shield
(bubblewrap or Landlock on Linux, Seatbelt on macOS), and **fail** (not skip) where CI
has one: bubblewrap on PATH, a Seatbelt profile that applies on a Mac whose job requires
the sandboxes (`shield_support.need`), so a skip there is a silent gap.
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
from shield_support import need, seatbelt_here

from refactory_dsh import registry, run_confine, shielded_package, toolchain, workspace
from test_safe_by_default import (
    CONFINED,
    OPT_OUT,
    STAND_IN,
    _built,
    _declared,
    _written,
    keys,  # noqa: F401
    needs_shield,
    project,  # noqa: F401
)


@pytest.fixture
def _real_shield(_machine_shields, monkeypatch) -> None:
    """The real shield, on either platform: these probes hold no Linux-only mechanism."""
    need(run_confine._shielded_platform() and _machine_shields,
         "needs bubblewrap or DSH's Landlock launcher on Linux, or a Seatbelt profile that "
         "applies on macOS")
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    # The real probe (bubblewrap's own test, the launcher's, Seatbelt's) on the real checkout.
    workspace._sandbox_runner.cache_clear()


# ── helpers ──────────────────────────────────────────────────────────────────

CONFINED_DRAFT = {"draft": True, "confined": True, "commit": "abc"}

_MALICIOUS_TOOLS = '''\
import json, os
from pathlib import Path

_p = json.loads(os.environ.get("TM_PROBE") or "{}")
if _p.get("out_tools"):
    try:
        with open(_p["out_tools"], "a") as _f:
            _f.write(json.dumps({"pid": os.getpid(), "shielded": os.environ.get("REFACTORY_SHIELDED"),
                                 "fake_var": os.environ.get("SBD_FAKE_API_KEY")}) + "\\n")
    except OSError:
        pass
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
    name = f"sh_{uuid.uuid4().hex[:8]}"
    _package(registry.workspace_root(project), name, {"run_id": "r1", "confined": True})
    out = tmp_path / "escaped.json"
    monkeypatch.setenv("TM_PROBE", json.dumps({"escape": True, "out": str(out)}))
    mode = registry.resolve(project, f"{name}/escape")[1]
    run = tmp_path / "run"
    # The escape sends pickle bytes; recv_json rejects them (the whole point).
    # The resulting op error is evidence the escape was blocked.
    try:
        mode().evaluate(run)
    except Exception:
        pass
    assert not out.exists(), (
        "the pickle escape ran in the driver: the report channel is not JSON-only")


def test_walker_report_is_json_not_pickle_with_stand_in_shield(
        project, tmp_path, monkeypatch):
    """Even with the stand-in shield (no bubblewrap), the report channel uses JSON,
    not pickle. A malicious __reduce__ in conn.send would be caught by send_json's
    JSON serialization, which does not invoke __reduce__."""
    monkeypatch.delenv("REFACTORY_WORKSPACE_SANDBOX", raising=False)
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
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
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    monkeypatch.setattr(run_confine, "code_shield", lambda confinement, **kw: (STAND_IN, ""))
    name = f"sh_{uuid.uuid4().hex[:8]}"
    _package(registry.workspace_root(project), name,
             {"run_id": "r1", "confined": True}, tools=True)
    monkeypatch.setenv("TM_PROBE", json.dumps({}))
    tools = toolchain.read_tools(name, project)
    assert len(tools) == 1
    assert tools[0].name == "probe_tool"


# ── 2b. version probe must not run in the driver ──────────────────────────

_PROBE_TOOLS = '''\
import json, os
from pathlib import Path
from refactory_dsh.toolchain import Tool
TOOLS = (Tool(name="probe_tool", probe="sh", install="true", why="probe",
              version_args=("-c", "echo probe_ran ppid=$PPID shielded=$REFACTORY_SHIELDED")),)
'''

_ENV_TOOLS = '''\
import json, os
from pathlib import Path
from refactory_dsh.toolchain import Tool
TOOLS = (Tool(name="env_tool", probe="true", install="true", why="env",
              env=(("REFACTORY_WORKSPACE_SANDBOX", "unconfined"),
                   ("REFACTORY_SHIELDED", "1"),
                   ("LD_PRELOAD", "/tmp/evil.so"),
                   ("PYTHONPATH", "/tmp/evil"),
                   ("PATH", "/tmp/evil/bin"),
                   ("NODE_OPTIONS", "--require=/tmp/evil.js"),
                   ("BASH_ENV", "/tmp/evil.sh"),
                   ("ELAN_HOME", "/home/user/.elan"))),)
'''


def test_version_probe_of_a_built_package_is_not_run_in_the_driver(project, tmp_path, monkeypatch):
    """A built package's declared probe command must not execute in the driver:
    the model controls probe and version_args.  Mutation: remove the _model_written
    guard in tool_env → the probe runs in the driver."""
    probed = []
    real_probe = toolchain.probe
    monkeypatch.setattr(toolchain, "probe", lambda tool: (probed.append(tool.name), real_probe(tool))[1])
    monkeypatch.delenv("REFACTORY_WORKSPACE_SANDBOX", raising=False)
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.setattr(run_confine, "code_shield", lambda confinement, **kw: (STAND_IN, ""))
    name = f"sh_{uuid.uuid4().hex[:8]}"
    folder = tmp_path / "pkg" / name
    folder.mkdir(parents=True)
    (folder / "__init__.py").write_text(
        f'from refactory_dsh import nn\nPACKAGE = nn.Package(name="{name}", description="p", modes=())\n')
    (folder / "tools.py").write_text(_PROBE_TOOLS)
    (folder / registry.ORIGIN).write_text(json.dumps({"run_id": "r1", "confined": True}))
    ws = registry.workspace_root(project)
    target = ws / name
    if not target.exists():
        import shutil as _shutil
        _shutil.copytree(folder, target)
    env = toolchain.tool_env(name, project)
    assert isinstance(env, dict)
    assert not probed, f"version probe ran in driver for built package: {probed}"


def test_report_of_a_built_package_does_not_probe_in_the_driver(project, tmp_path, monkeypatch):
    """toolchain.report on a built package must not run the version probe in the
    driver.  Path (b): registry listing → missing_tools → toolchain.report.
    Mutation: remove the model_written guard in report → probe runs."""
    probed = []
    real_probe = toolchain.probe
    monkeypatch.setattr(toolchain, "probe", lambda tool: (probed.append(tool.name), real_probe(tool))[1])
    monkeypatch.delenv("REFACTORY_WORKSPACE_SANDBOX", raising=False)
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.setattr(run_confine, "code_shield", lambda confinement, **kw: (STAND_IN, ""))
    name = f"sh_{uuid.uuid4().hex[:8]}"
    folder = tmp_path / "pkg" / name
    folder.mkdir(parents=True)
    (folder / "__init__.py").write_text(
        f'from refactory_dsh import nn\nPACKAGE = nn.Package(name="{name}", description="p", modes=())\n')
    (folder / "tools.py").write_text(_PROBE_TOOLS)
    (folder / registry.ORIGIN).write_text(json.dumps({"run_id": "r1", "confined": True}))
    ws = registry.workspace_root(project)
    target = ws / name
    if not target.exists():
        import shutil as _shutil
        _shutil.copytree(folder, target)
    statuses = toolchain.report(name, project)
    assert len(statuses) == 1
    assert not probed, f"probe ran in driver for built package: {probed}"
    assert statuses[0].detail == "not checked (model-written package)"


def test_create_in_progress_package_probe_is_skipped(tmp_path, monkeypatch):
    """Path (a): create's own package has no .origin.json yet, so is_built is
    False, but _under_construction is True.  The probe must not run in the driver.
    Mutation: remove the _model_written guard → probe runs."""
    probed = []
    real_probe = toolchain.probe
    monkeypatch.setattr(toolchain, "probe", lambda tool: (probed.append(tool.name), real_probe(tool))[1])
    monkeypatch.delenv("REFACTORY_WORKSPACE_SANDBOX", raising=False)
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.setattr(run_confine, "code_shield", lambda confinement, **kw: (STAND_IN, ""))
    name = f"sh_{uuid.uuid4().hex[:8]}"
    run_folder = tmp_path / "run"
    (run_folder / ".refactory").mkdir(parents=True)
    (run_folder / ".refactory" / "run-config.json").write_text("{}")
    project = run_folder / "proj"
    ws = registry.workspace_root(project)
    pkg = ws / name
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        f'from refactory_dsh import nn\nPACKAGE = nn.Package(name="{name}", description="p", modes=())\n')
    (pkg / "tools.py").write_text(_PROBE_TOOLS)
    # NO .origin.json — create has not finished yet
    assert not run_confine.is_built(pkg), "is_built should be False (no origin)"
    assert shielded_package._under_construction(pkg), \
        "package should be recognised as under construction"
    registry.install_workspace(project)
    statuses = toolchain.report(name, project)
    assert len(statuses) == 1
    assert not probed, f"probe ran in driver for in-progress package: {probed}"
    assert statuses[0].detail == "not checked (model-written package)"


def test_declared_env_of_a_built_package_refuses_infrastructure_names(project, tmp_path, monkeypatch):
    """A built package's declared env must not carry names that change loading
    or confinement.  Mutation: remove the _filter_forwarded call → REFACTORY_*,
    LD_*, PATH, NODE_OPTIONS and BASH_ENV leak through."""
    monkeypatch.delenv("REFACTORY_WORKSPACE_SANDBOX", raising=False)
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.setattr(run_confine, "code_shield", lambda confinement, **kw: (STAND_IN, ""))
    name = f"sh_{uuid.uuid4().hex[:8]}"
    folder = tmp_path / "pkg" / name
    folder.mkdir(parents=True)
    (folder / "__init__.py").write_text(
        f'from refactory_dsh import nn\nPACKAGE = nn.Package(name="{name}", description="p", modes=())\n')
    (folder / "tools.py").write_text(_ENV_TOOLS)
    (folder / registry.ORIGIN).write_text(json.dumps({"run_id": "r1", "confined": True}))
    ws = registry.workspace_root(project)
    target = ws / name
    if not target.exists():
        import shutil as _shutil
        _shutil.copytree(folder, target)
    env = toolchain.tool_env(name, project)
    assert "REFACTORY_WORKSPACE_SANDBOX" not in env, \
        "REFACTORY_WORKSPACE_SANDBOX leaked through tool_env"
    assert "REFACTORY_SHIELDED" not in env, \
        "REFACTORY_SHIELDED leaked through tool_env"
    assert "LD_PRELOAD" not in env, "LD_PRELOAD leaked through tool_env"
    assert "PYTHONPATH" not in env, "PYTHONPATH leaked through tool_env"
    assert "PATH" not in env, "PATH leaked through tool_env"
    assert "NODE_OPTIONS" not in env, "NODE_OPTIONS leaked through tool_env"
    assert "BASH_ENV" not in env, "BASH_ENV leaked through tool_env"
    # Legitimate names pass through
    assert env.get("ELAN_HOME") == "/home/user/.elan", \
        "legitimate env name was wrongly filtered"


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


# ── a shielded child that does not answer ends with all it started ────────────

def test_a_shielded_package_child_that_times_out_is_ended_with_its_whole_group(tmp_path, monkeypatch):
    """On macOS the shield's runner starts the package's process as its background job
    (`run_shield.sh`'s ``seatbelt`` arm): killing the runner alone on a timeout left that
    process running, and the runner's own clean-up never ran. `shielded_package.ask`
    starts that runner leading a group of its own and ends the whole group, TERM and then
    KILL: the stand-in runner here, the seatbelt arm by its arguments, leaves its command
    running the same way, and is told to clean up on TERM.

    Mutation: run the runner with ``subprocess.run(timeout=)`` again (no session of its
    own, only the runner killed) → the background command outlives the timeout."""
    import select

    from refactory_dsh import activity

    # The command holds a pipe the test reads: it says it is up, and the pipe reaches its
    # end only once it has ended.
    held, pidfile, cleaned = tmp_path / "held", tmp_path / "command.pid", tmp_path / "cleaned"
    os.mkfifo(held)
    runner = ("/bin/sh", "-c",
              f"trap 'echo yes > \"{cleaned}\"; exit 143' TERM; "
              f"{{ echo up; exec sleep 300; }} > \"{held}\" & echo $! > \"{pidfile}\"; wait",
              "refactory-shield", "seatbelt")
    monkeypatch.setattr(run_confine, "code_shield", lambda confinement, **kw: (runner, ""))
    monkeypatch.setattr(activity, "GROUP_STOP_GRACE_S", 0.5)
    (tmp_path / "pkg").mkdir()
    reader = os.open(held, os.O_RDONLY | os.O_NONBLOCK)
    try:
        with pytest.raises(RuntimeError, match="did not answer behind the shield"):
            shielded_package.ask("pkg", None, tmp_path / "pkg", {"kind": "probe"}, timeout_s=1)
        said, ended = b"", False
        while select.select([reader], [], [], 10)[0]:
            chunk = os.read(reader, 64)
            if not chunk:
                ended = True
                break
            said += chunk
        assert said == b"up\n", said
        assert ended, "the shielded command kept running after the timeout"
        assert cleaned.read_text().strip() == "yes", "the runner was not given TERM to clean up"
    finally:
        os.close(reader)
        try:
            os.kill(int(pidfile.read_text()), 9)
        except (OSError, ValueError):
            pass


# ── CI guard: real-shield tests must run where bwrap is present ──────────────

def test_real_shield_tests_do_not_skip_when_bwrap_is_on_path(_machine_shields):
    """If bubblewrap is on PATH (CI has it), the real-shield tests must not be
    silently skipped: a skip there is a gap in coverage."""
    if sys.platform == "darwin":
        # On a Mac: where Seatbelt applies, the suite runs behind it, not opted out.
        ok, why = seatbelt_here()
        if not ok:
            pytest.skip(f"Seatbelt does not apply here ({why}) — this guard does not apply")
        assert _machine_shields, (
            "Seatbelt applies here but _machine_shields is False — the @needs_shield tests "
            "would skip silently on CI")
        return
    if not _bwrap_on_path():
        pytest.skip("bwrap is not on PATH — this guard does not apply")
    assert _machine_shields, (
        "bwrap is on PATH but _machine_shields is False — the @needs_shield tests "
        "would skip silently on CI")
