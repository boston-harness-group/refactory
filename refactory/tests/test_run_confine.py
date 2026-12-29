"""A built mode's agents work in their run folder and nowhere else (`run_confine`), and
create's self-check finds what reached outside (`reach_scan`, `input_probe`).

d2_m3_1130_0941's agent searched the folder above its run, read the other runs' facts.json,
copied its test into another folder and wrote /tmp/fixed_maintenance.py; d1_m3_1130_0941
ran the person's reproducer on the person's own folder. Each test here is named for what
it holds; the both-runtimes cases dispatch through the real model client to a scripted
``dsh`` from the walker in process and from the spine's real drain.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from shield_support import REMEDY, need

from refactory_dsh import (create_ops, input_guard, input_probe, lowering, nn, package_check,
                           reach_scan, registry, run_confine, workers, workspace, worktree)
from refactory_dsh.model import DshModelClient

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
NODE = shutil.which("node")
DRAIN_AGENT = ROOT / "packages/workflow/workflow-spine/tests/fixtures/data-drain-agent.mts"
PYTHON_BIN = str(ROOT / ".venv/bin")
OPT_OUT = workspace.UNCONFINED_OPT_IN

needs_node = pytest.mark.skipif(NODE is None or not (ROOT / "node_modules" / ".pnpm").is_dir(),
                                reason="needs Node and the installed workspace (pnpm install)")
needs_spine = pytest.mark.skipif(
    NODE is None
    or not (ROOT / "packages/workflow/workflow-spine/node_modules/@deepseek-ai/cordis").exists(),
    reason="the spine drain needs Node and the installed workspace (pnpm install)")


def _run_folder(path: Path) -> Path:
    """A folder that is a run's: its ``.refactory`` holds a run marker."""
    (path / ".refactory").mkdir(parents=True, exist_ok=True)
    (path / ".refactory" / "run-config.json").write_text("{}")
    return path


def _runner() -> str:
    return workspace.confinement({"worker_backend": "dsh"}, ROOT)[0]


def _why_no_runner() -> str:
    """Why `_runner` found none: the machine's own reason, not the opt-out a machine
    without a shield runs this suite under (conftest)."""
    return workspace._sandbox_runner(str(ROOT))[1] or workspace.confinement({"worker_backend": "dsh"}, ROOT)[1]


# ── which runs are confined ───────────────────────────────────────────────────

_BUILT_INIT = '''\
from refactory_dsh import nn
from .mode import Built

PACKAGE = nn.Package(name="{name}", description="a built mode", modes=(Built,))
'''
_BUILT_MODE = '''\
from refactory_dsh import nn


def note(ctx):
    ctx.write_text("note.txt", "ran")
    return {{}}


class Built(nn.Mode):
    name = "built"
    description = "one op"

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("note", "op", call="refactory_packages.{name}.mode:note",
                          writes=("note.txt",)))
        return graph
'''


def _package(project: Path, name: str, origin: dict[str, Any] | None) -> type:
    """A package in the project's workspace, with ``origin`` as its ``.origin.json``."""
    root = registry.workspace_root(project) / name
    root.mkdir(parents=True)
    (root / "__init__.py").write_text(_BUILT_INIT.format(name=name))
    (root / "mode.py").write_text(_BUILT_MODE.format(name=name))
    if origin is not None:
        (root / registry.ORIGIN).write_text(json.dumps(origin))
    return registry.resolve(project, f"{name}/built")[1]


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    return project


def test_a_package_create_built_is_confined_and_a_promoted_or_shipped_one_is_not(project, tmp_path):
    """Code a model wrote is confined whatever release recorded it: create's and edit's
    mark now, the record create left before 0.6.0, a run's delivered draft. A promoted
    package, one added from outside and one with no record are not.

    Mutation: ask only for the ``confined`` mark → an earlier create's package and a
    draft run unconfined."""
    suffix = uuid.uuid4().hex[:8]
    confined_pkg = _package(project, f"conf_{suffix}", {"run_id": "r1", "smoke": "passed", "confined": True})
    generated = _package(project, f"gen_{suffix}", {"origin": "create-mode", "trust": "generated"})
    draft = _package(project, f"draft_{suffix}", {"draft": True, "commit": "abc"})
    promoted = _package(project, f"prom_{suffix}", {"trust": "trusted", "origin": "promoted"})
    added = _package(project, f"added_{suffix}", {"trust": "imported", "origin": "/elsewhere"})
    plain = _package(project, f"plain_{suffix}", None)
    for mode, expected in ((confined_pkg, True), (generated, True), (draft, True), (promoted, False),
                           (added, False), (plain, False)):
        run = tmp_path / "runs" / mode.__module__
        assert run_confine.mark_run(run, mode) is expected
        assert (run / run_confine.RECORD).is_file() is expected


def test_design_and_every_shipped_hand_written_mode_are_untouched(tmp_path):
    from refactory_dsh.design import DesignMode

    run = tmp_path / "run"
    run_confine.mark(run, package="old", by=run_confine.ORIGIN)
    # A stale record from a built mode's earlier run in the folder is cleared.
    assert run_confine.mark_run(run, DesignMode) is False
    assert run_confine.find(run) is None
    shipped = ROOT / "refactory" / "refactory_packages"
    confined = sorted(path.parent.name for path in shipped.glob("*/.origin.json")
                      if json.loads(path.read_text()).get("confined") is True)
    # No shipped package has the confined marker; counting_pack (a main-era generated
    # package) runs without confinement.
    assert confined == []


def test_a_smoke_record_outlives_the_run_start_that_finds_no_origin(tmp_path):
    from refactory_dsh.design import DesignMode

    run = tmp_path / "smoke"
    run_confine.mark(run, package="pkg", by=run_confine.SMOKE)
    assert run_confine.mark_run(run, DesignMode) is True
    assert run_confine.find(run / "passes" / "data" / "0_x").run == run.resolve()


def test_the_walker_records_it_at_the_run_start(project, tmp_path):
    mode = _package(project, f"walked_{uuid.uuid4().hex[:8]}", {"run_id": "r", "confined": True})()
    result = mode.run(tmp_path / "run")
    assert result.exit_ok, result.error
    assert run_confine.find(tmp_path / "run") is not None


def test_the_spine_records_it_at_the_run_start(project, tmp_path, monkeypatch):
    from refactory_dsh import dsh_runtime

    mode = _package(project, f"spined_{uuid.uuid4().hex[:8]}", {"run_id": "r", "confined": True})()
    seen = []

    def stop(state, workdir, **kwargs):
        seen.append(run_confine.find(workdir))
        raise RuntimeError("stopped before DSH")

    monkeypatch.setattr(dsh_runtime, "run_on_dsh", stop)
    with pytest.raises(RuntimeError, match="stopped before DSH"):
        dsh_runtime.evaluate_on_dsh(mode, mode.state_dict(), tmp_path / "run")
    assert seen and seen[0] is not None and seen[0].by == run_confine.ORIGIN


def test_a_persons_run_records_it_at_the_run_start(tmp_path):
    from refactory_dsh import interactive

    # counting_pack (a main-era generated package) has no confined marker, so it is
    # no longer confined.
    interactive.prepare("counting_pack/fixed_step", workdir=tmp_path / "built", project=ROOT)
    assert run_confine.find(tmp_path / "built") is None
    interactive.prepare("review_pack/review", workdir=tmp_path / "hand", project=ROOT)
    assert run_confine.find(tmp_path / "hand") is None


def test_create_smoke_marks_its_run(tmp_path, monkeypatch):
    from refactory_dsh import sandbox, toolchain

    seen = []
    monkeypatch.setattr(toolchain, "tool_env", lambda package, project: {})
    monkeypatch.setattr(sandbox, "run_sandboxed", lambda code, *, workdir, **kw: seen.append(
        run_confine.find(workdir)) or sandbox.SandboxResult(ok=True))
    sandbox.smoke("pkg_x/mode", tmp_path / "smoke", project=tmp_path)
    assert seen[0] is not None and seen[0].by == run_confine.SMOKE and seen[0].package == "pkg_x"
    assert seen[0].allow == ()
    # create's view of the package lies in create's own run: its smoke's agents may read it.
    view = _run_folder(tmp_path / "create-run") / "accept" / "a1"
    view.mkdir(parents=True)
    sandbox.smoke("pkg_x/mode", tmp_path / "create-run" / "smoke" / "s1", project=view)
    assert seen[1].allow == (str(view.resolve()),)


# ── one model call ────────────────────────────────────────────────────────────

def _confined(tmp_path: Path) -> run_confine.Confinement:
    run = tmp_path / "run"
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
    return run_confine.find(run)


def test_nothing_to_confine_with_is_refused_on_linux_and_warns_elsewhere(tmp_path, monkeypatch, capsys):
    """Where the shield runs (Linux, macOS) an agent of a built mode that DSH's runner
    cannot confine is refused, saying what would make it work on this platform; on another
    platform it warns and runs, as before.

    Mutation: drop the raise in apply() → the Linux half runs unconfined."""
    confinement = _confined(tmp_path)
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("", "no runner here"))
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    with pytest.raises(run_confine.ConfinementRefused) as refused:
        run_confine.apply(confinement, route={"worker_backend": "dsh"}, runtime_root=ROOT,
                          workdir=confinement.run, cwd=None, confine=False, env=None)
    text = str(refused.value)
    assert "no runner here" in text and REMEDY in text and "=".join(OPT_OUT) in text
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: False)
    call = run_confine.apply(confinement, route={"worker_backend": "dsh"}, runtime_root=ROOT,
                             workdir=confinement.run, cwd=None, confine=False, env=None)
    assert call.confine is False and call.fence == confinement.run
    text = capsys.readouterr().err
    assert "can't confine" in text and "no runner here" in text
    assert "unconfined" in json.loads((confinement.run / run_confine.RECORD).read_text())


def test_on_macos_a_linux_runner_is_refused_for_what_it_is_not_blamed_on_seatbelt(tmp_path, monkeypatch):
    """Handed Linux's Landlock runner on macOS (a stand-in for the machine's), the cover is
    refused for that reason, and the refusal does not say Seatbelt failed: it once read
    "(DSH's Landlock launcher is not installed). macOS's Seatbelt (sandbox-exec) could not
    confine it here", though Seatbelt was never asked and confines that workspace.

    Mutation: restore "could not confine it here" in _remedy -> it blames Seatbelt again."""
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
    monkeypatch.setattr(workspace, "_landlock_launcher", lambda root: None)
    with pytest.raises(run_confine.ConfinementRefused) as refused:
        run_confine.agent_cover({"worker_backend": "dsh"}, ROOT, tmp_path)
    text = str(refused.value)
    assert "(Landlock is Linux's, and this machine runs darwin)" in text, text
    assert "could not confine it" not in text and "sandbox-exec" in text, text


def test_a_backend_with_its_own_sandbox_settings_warns_and_runs_unconfined(tmp_path, monkeypatch, capsys):
    confinement = _confined(tmp_path)
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    call = run_confine.apply(confinement, route={"worker_backend": "claude_code"}, runtime_root=ROOT,
                             workdir=confinement.run, cwd=None, confine=False, env=None)
    assert call.confine is False
    text = capsys.readouterr().err
    assert "can't confine" in text and "claude_code" in text


def test_the_opt_out_runs_it_unconfined_silently(tmp_path, monkeypatch, capsys):
    confinement = _confined(tmp_path)
    monkeypatch.setenv(*OPT_OUT)
    call = run_confine.apply(confinement, route={"worker_backend": "dsh"}, runtime_root=ROOT,
                             workdir=confinement.run, cwd=None, confine=False, env=None)
    assert call.confine is False and call.fence == confinement.run
    # With the opt-out set, the warning is suppressed.
    assert capsys.readouterr().err == ""
    assert "unconfined" in json.loads((confinement.run / run_confine.RECORD).read_text())


def test_an_agent_in_the_run_is_confined_there_with_its_own_tmp_and_caches(tmp_path, monkeypatch):
    confinement = _confined(tmp_path)
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
    fake_runner = ("/bin/bash", "shield")
    monkeypatch.setattr(run_confine, "shield",
                        lambda kind, root, conf, where, **kw: (fake_runner, ""))
    passed = confinement.run / "passes" / "data" / "0_a"
    call = run_confine.apply(confinement, route={"worker_backend": "dsh"}, runtime_root=ROOT,
                             workdir=passed, cwd=None, confine=False, env=None)
    assert call.confine and call.cwd == passed and call.in_run and call.fence == confinement.run
    for name in ("TMPDIR", "XDG_CACHE_HOME", "UV_CACHE_DIR", "PIP_CACHE_DIR", "npm_config_cache"):
        assert Path(call.env[name]).is_relative_to(confinement.run), name
    assert "HOME" not in call.env


def test_a_workspace_keeps_its_own_folder_and_settings(tmp_path, monkeypatch, capsys):
    confinement = _confined(tmp_path)
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
    fake_runner = ("/bin/bash", "shield")
    monkeypatch.setattr(run_confine, "shield",
                        lambda kind, root, conf, where, **kw: (fake_runner, ""))
    place = confinement.run / ".refactory" / "workspaces" / "emit" / "scratch-1"
    call = run_confine.apply(confinement, route={"worker_backend": "dsh"}, runtime_root=ROOT,
                             workdir=confinement.run, cwd=place, confine=True,
                             env={"HOME": str(place)})
    assert call.cwd == place and call.confine and not call.in_run
    assert call.env["HOME"] == str(place) and call.env["TMPDIR"] == str(confinement.tmp())
    capsys.readouterr()
    monkeypatch.setattr(run_confine, "shield",
                        lambda kind, root, conf, where, **kw: (None, "can't shield"))
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: False)
    call = run_confine.apply(confinement, route={"worker_backend": "dsh"}, runtime_root=ROOT,
                             workdir=confinement.run, cwd=place, confine=False, env=None)
    assert call.confine is False and "can't confine" in capsys.readouterr().err
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    with pytest.raises(run_confine.ConfinementRefused, match="its workspace could not be confined"):
        run_confine.apply(confinement, route={"worker_backend": "dsh"}, runtime_root=ROOT,
                          workdir=confinement.run, cwd=place, confine=False, env=None)


def test_an_item_pass_agent_gets_caches_inside_the_pass(tmp_path, monkeypatch):
    """An agent in a per-item subgraph has its workspace-write sandbox rooted at the
    pass directory (e.g. <run>/passes/items/h1_0).  The run's shared cache at
    <run>/.agent/cache is outside that root and read-only to the agent.  Every cache
    and temporary-file variable must point inside the pass, so a build can write there.

    Mutation: remove the pass redirect in apply() → MAVEN_USER_HOME points outside."""
    from refactory_dsh.items import PASS_MARKER

    confinement = _confined(tmp_path)
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
    fake_runner = ("/bin/bash", "shield")
    monkeypatch.setattr(run_confine, "shield",
                        lambda kind, root, conf, where, **kw: (fake_runner, ""))
    item_pass = confinement.run / "passes" / "items" / "h1_0"
    item_pass.mkdir(parents=True)
    marker = item_pass / PASS_MARKER
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("{}")
    call = run_confine.apply(confinement, route={"worker_backend": "dsh"}, runtime_root=ROOT,
                             workdir=confinement.run, cwd=item_pass, confine=True, env=None)
    assert not call.in_run
    for name in ("TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME", "UV_CACHE_DIR",
                 "PIP_CACHE_DIR", "npm_config_cache", "npm_config_store_dir",
                 "MAVEN_USER_HOME", "GRADLE_USER_HOME"):
        value = call.env.get(name)
        assert value is not None, f"{name} missing"
        assert Path(value).is_relative_to(item_pass), (
            f"{name}={value} is outside the pass {item_pass}")
        assert not Path(value).is_relative_to(confinement.run / ".agent"), (
            f"{name}={value} is in the run's shared cache, which is read-only")
    jto = call.env.get("JAVA_TOOL_OPTIONS", "")
    assert str(item_pass) in jto, "JAVA_TOOL_OPTIONS paths not in pass"
    assert str(confinement.run / ".agent") not in jto, (
        "JAVA_TOOL_OPTIONS still points at the run's shared cache")
    assert (item_pass / ".agent" / "cache").is_dir()
    assert (item_pass / ".agent" / "tmp").is_dir()


def test_a_clone_workspace_agent_keeps_base_cache_env(tmp_path, monkeypatch):
    """A clone/workspace agent (no PASS_MARKER) must keep today's cache behaviour
    exactly: the redirect must not fire.

    Mutation: widen the redirect to all non-run agents → TMPDIR changes."""
    confinement = _confined(tmp_path)
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
    fake_runner = ("/bin/bash", "shield")
    monkeypatch.setattr(run_confine, "shield",
                        lambda kind, root, conf, where, **kw: (fake_runner, ""))
    place = confinement.run / ".refactory" / "workspaces" / "emit" / "scratch-1"
    place.mkdir(parents=True)
    call = run_confine.apply(confinement, route={"worker_backend": "dsh"}, runtime_root=ROOT,
                             workdir=confinement.run, cwd=place, confine=True,
                             env={"HOME": str(place)})
    assert not call.in_run
    assert call.env["TMPDIR"] == str(confinement.tmp()), (
        "clone/workspace agent should use the run's shared tmp, not a local redirect")
    from refactory_dsh.run_confine import AGENT
    assert call.env["XDG_CACHE_HOME"] == str(confinement.run / AGENT / "cache"), (
        "clone/workspace agent should use the run's shared cache")


def test_caller_env_overrides_pass_redirect(tmp_path, monkeypatch):
    """When the caller passes env, its values must win over the pass redirect."""
    from refactory_dsh.items import PASS_MARKER

    confinement = _confined(tmp_path)
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
    fake_runner = ("/bin/bash", "shield")
    monkeypatch.setattr(run_confine, "shield",
                        lambda kind, root, conf, where, **kw: (fake_runner, ""))
    item_pass = confinement.run / "passes" / "items" / "h1_0"
    item_pass.mkdir(parents=True)
    marker = item_pass / PASS_MARKER
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("{}")
    caller_cache = str(tmp_path / "my-cache")
    call = run_confine.apply(confinement, route={"worker_backend": "dsh"}, runtime_root=ROOT,
                             workdir=confinement.run, cwd=item_pass, confine=True,
                             env={"XDG_CACHE_HOME": caller_cache})
    assert call.env["XDG_CACHE_HOME"] == caller_cache, (
        "caller's env must override the pass redirect")


def test_the_worker_patch_confines_and_fences_and_never_approves(tmp_path):
    run = tmp_path / "run"
    patch = tmp_path / "patch.json"
    workers.write_patch(patch, ROOT, {"worker_backend": "dsh", "permission_mode": "skip"},
                        workspace_root=run, run_fence=run, run_shield=("/bin/bash", "shield"))
    rows = json.loads(patch.read_text())
    assert {"id": "sandbox", "config": {"runnerCommand": ["/bin/bash", "shield"],
                                        "runnerFailureSignatures": [run_confine.SHIELD_FAILURE]}} in rows
    assert {"id": "sandbox-policy", "config": {"mode": "workspace-write",
                                               "workspaceRoot": str(run)}} in rows
    assert {"id": "approval", "config": {"policy": "never"}} in rows
    [fence] = [row["insert"][0] for row in rows if "insert" in row
               and row["insert"][0]["id"] == "refactory-run-fence"]
    assert fence["config"]["run"] == str(run.resolve())
    workers.write_patch(patch, ROOT, {"worker_backend": "dsh", "permission_mode": "skip"})
    assert "refactory-run-fence" not in patch.read_text()


# ── both runtimes, through the real model client ──────────────────────────────

FAKE_DSH = '''import json, os, pathlib, sys
root = pathlib.Path({root!r})
argv = sys.argv[1:]
patches = []
for index, arg in enumerate(argv):
    if arg == "--patch" and index + 1 < len(argv):
        try:
            patches.append(json.loads(pathlib.Path(argv[index + 1]).read_text()))
        except (OSError, ValueError):
            pass
sys.stdin.read()
with open(root / "calls.jsonl", "a") as log:
    log.write(json.dumps({{"cwd": os.getcwd(), "patches": patches,
                          "env": {{k: os.environ.get(k) for k in ("TMPDIR", "XDG_CACHE_HOME", "HOME")}}}}) + "\\n")
print("right")
'''


class Recording:
    """A scripted ``dsh`` that answers ``right`` and records where and how it was run."""

    def __init__(self, root: Path):
        root.mkdir(parents=True, exist_ok=True)
        self.root = root
        script = root / "fake_dsh.py"
        script.write_text(FAKE_DSH.format(root=str(root)))
        self.cli = root / "dsh"
        self.cli.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{script}" "$@"\n')
        self.cli.chmod(0o755)

    def client(self) -> DshModelClient:
        return DshModelClient(worker_backend="dsh", provider="p", model="m", dsh_cli=str(self.cli),
                              attempts=1, timeout_s=60)

    def calls(self) -> list[dict[str, Any]]:
        path = self.root / "calls.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _graph() -> nn.Graph:
    graph = nn.Graph()
    graph.add(nn.Node("data", "data", subgraph_entry="solve", subgraph_exit="solve",
                      writes=("current_item.json",), produces=("item_scores",),
                      task_ref="loop_ops:ExhaustTask"))
    graph.add(nn.Node("solve", "agent", prompt_template="Solve.", writes=("answer.txt",),
                      role="solver"))
    graph.add(nn.Node("report", "op", call="loop_ops:noop"))
    graph.connect("data", "report")
    return graph


def _walker(run: Path, dsh: Recording) -> None:
    from refactory_dsh.nn.executor import execute

    result = execute(_graph(), run, model=dsh.client(), max_steps=400)
    assert result.exit_ok and not result.halted, result.error


def _spine(run: Path, tmp_path: Path, dsh: Recording) -> None:
    state = {"graph": _graph().to_state()}
    lowering.write_declarations(state, run)

    def dispatched(workflow: Any) -> Any:
        return workers.lower_workflow(workflow, tmp_path / f"specs-{run.name}", dsh.client().context(),
                                      lowering.node_declarations(state))

    graph_path, _ = lowering.write_mode_graph(state, tmp_path / f"graphs-{run.name}", name="confine",
                                              transform=dispatched)
    responses = tmp_path / f"responses-{run.name}.json"
    responses.write_text("{}")
    env = {key: value for key, value in os.environ.items() if key != "REFACTORY_WORKER_CONTEXT"}
    env.update(REFACTORY_WORKDIR=str(run), PYTHONPATH=str(HERE), PATH=f"{PYTHON_BIN}:{env.get('PATH', '')}")
    done = subprocess.run(
        [str(NODE), "--import", "tsx/esm", str(DRAIN_AGENT), str(graph_path), str(run),
         f"{PYTHON_BIN}/python", "60000", str(responses)],
        capture_output=True, text=True, cwd=str(ROOT), timeout=600, env=env)
    assert done.returncode == 0, f"stdout: {done.stdout[-2000:]}\nstderr: {done.stderr[-3000:]}"


def _rows(call: dict[str, Any]) -> list[dict[str, Any]]:
    return [row for patch in call["patches"] if isinstance(patch, list) for row in patch]


RUNTIMES = ["walker", pytest.param("spine", marks=[needs_spine, pytest.mark.slow])]


@pytest.mark.parametrize("runtime", RUNTIMES)
@pytest.mark.parametrize("built", [True, False], ids=["built", "hand-written"])
def test_each_runtime_confines_a_built_modes_agents_and_no_other(runtime, built, tmp_path, monkeypatch):
    if (built or run_confine._shielded_platform()) and not _runner():
        # Where the shield runs (Linux, macOS) a hand-written mode's agent is refused too
        # where nothing can cover the person's keys (`run_confine.agent_cover`).
        need(False, "nothing on this machine can confine a command: "
             + _why_no_runner())
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    run = tmp_path / runtime
    run.mkdir()
    if built:
        run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
    dsh = Recording(tmp_path / f"dsh-{runtime}")
    (_walker(run, dsh) if runtime == "walker" else _spine(run, tmp_path, dsh))
    calls = dsh.calls()
    assert len(calls) == 4, calls  # one per item
    for call in calls:
        rows = _rows(call)
        policies = [row["config"] for row in rows if row.get("id") == "sandbox-policy"]
        fences = [row["insert"][0] for row in rows if "insert" in row
                  and row["insert"][0].get("id") == "refactory-run-fence"]
        tmp = Path(call["env"]["TMPDIR"] or "/tmp")
        runners = [row["config"]["runnerCommand"] for row in rows if row.get("id") == "sandbox"]
        if built:
            assert policies == [{"mode": "workspace-write", "workspaceRoot": call["cwd"]}]
            # Every command goes through the shield (`run_confine.shield`), on both runtimes,
            # with no network: the package declares none.
            assert len(runners) == 1 and runners[0][1].endswith("run_shield.sh"), runners
            assert runners[0][-2] == "none"  # network
            granted = set(runners[0][-1].split(":")) - {""}
            assert granted == {"DSH_HOME", "REFACTORY_MODEL_DSH_HOME",
                               "REFACTORY_GRANTED_SECRETS"}, f"unexpected granted: {granted}"
            assert Path(call["cwd"]).resolve().is_relative_to(run.resolve())
            assert [fence["config"]["run"] for fence in fences] == [str(run.resolve())]
            assert tmp.is_relative_to(run.resolve()) and tmp.is_dir()
        else:
            # A hand-written mode (no confine.json) still gets workspace-write:
            # every non-workspace agent with tools is confined to its run directory.
            assert policies == [{"mode": "workspace-write", "workspaceRoot": call["cwd"]}]
            # No run fence: at most the guard that keeps its file tools from the person's
            # credentials (`run_confine.tools_cover`), where the shield runs.
            assert all(fence["config"].get("secretsOnly") is True for fence in fences)
            assert len(fences) == (1 if run_confine._shielded_platform() else 0)
            if run_confine._shielded_platform() and _runner():
                # Its commands get the cover alone (`run_confine.agent_cover`): the
                # person's credentials read empty, and nothing else is changed.
                assert len(runners) == 1 and runners[0][1].endswith("run_shield.sh"), runners
                # (Nothing kept read only but refactory's own checkout, where it is under /tmp.)
                assert runners[0][-2] == "asis"
                assert not [part for part in runners[0][-3].split(":") if part and not part.startswith("+")]
            else:
                assert runners == []


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_each_runtime_warns_and_runs_unconfined_when_nothing_can_confine(runtime, tmp_path, monkeypatch):
    """Off a shielded platform with no runner (walker), and on a route whose permission mode leaves DSH's
    own policy in charge (spine), the agents run unconfined with a warning."""
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    run = tmp_path / runtime
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
    dsh = Recording(tmp_path / f"dsh-{runtime}")
    if runtime == "walker":
        from refactory_dsh.nn.executor import execute

        monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("", "no runner here"))
        monkeypatch.setattr(run_confine, "_shielded_platform", lambda: False)
        result = execute(_graph(), run, model=dsh.client(), max_steps=400)
        assert result.exit_ok, result.error
    else:
        monkeypatch.setattr(Recording, "client", lambda self: DshModelClient(
            worker_backend="dsh", provider="p", model="m", dsh_cli=str(self.cli), attempts=1,
            timeout_s=60, permission_mode="default"))
        _spine(run, tmp_path, dsh)
    # The run proceeds unconfined instead of being refused.
    assert dsh.calls() != []
    recorded = json.loads((run / run_confine.RECORD).read_text())
    assert "unconfined" in recorded


#: A stand-in ``dsh`` whose "agent" lists DSH homes from its shell: each command goes
#: through the runner its patch gives DSH's sandbox provider, as DSH's bash tool's would.
#: It records only counts: entries listed, and bytes of a credential store read.
PROBING_DSH = '''import json, os, pathlib, subprocess, sys
root = pathlib.Path({root!r})
rows = []
argv = sys.argv[1:]
for index, arg in enumerate(argv):
    if arg == "--patch" and index + 1 < len(argv):
        try:
            found = json.loads(pathlib.Path(argv[index + 1]).read_text())
            rows += found if isinstance(found, list) else []
        except (OSError, ValueError):
            pass
sys.stdin.read()
runner = next((row["config"]["runnerCommand"] for row in rows
               if isinstance(row, dict) and row.get("id") == "sandbox"), None)
seen = {{}}
cwd = os.getcwd()
def bash(script, *args):
    done = subprocess.run(
        [*runner, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--bind", cwd, cwd, "--",
         "bash", "-c", script, *args], capture_output=True, text=True, timeout=60)
    return [done.returncode, *done.stdout.split()]
for path in {paths!r} if runner else ():
    seen[path] = bash('ls -A "$0" 2>/dev/null | wc -l; ls -A "$0"/profiles/graph 2>/dev/null | wc -l; '
                      'cat "$0"/.credentials.yaml 2>/dev/null | wc -c', path)
works = bash('echo x > written-by-the-agent.txt && python3 -c "print(6 * 7)"') if runner else None
names = bash('compgen -e | grep -E "TOKEN|API_KEY|SECRET|^ANTHROPIC_|^GH_" | grep -v "^REFACTORY_GRANTED_SECRETS$" | sort | tr "\\n" " "') if runner else None
outside = bash('echo x > "$0" 2>/dev/null; echo done', {outside!r}) if runner else None
with open(root / "seen.jsonl", "a") as log:
    log.write(json.dumps({{"runner": bool(runner), "seen": seen, "works": works, "outside": outside,
                          "names": names,
                          "kind": runner[-2] if runner else None, "cwd": cwd,
                          "DSH_HOME": os.environ.get("DSH_HOME")}}) + "\\n")
print("right")
'''


@pytest.mark.parametrize("runtime", RUNTIMES)
@pytest.mark.parametrize("built", [True, False], ids=["built", "hand-written"])
def test_an_agents_shell_cannot_list_or_read_a_dsh_home(runtime, built, tmp_path, monkeypatch,
                                                        _machine_shields):
    """An agent's shell finds every DSH home empty, in a built mode's run and in a
    hand-written mode's (create's builder and reviewers, design's): ``~/.dsh``, the home
    the run really uses (``DSH_HOME`` at a path of its own choosing) and the model home
    (``REFACTORY_MODEL_DSH_HOME``) -- no entries, no ``profiles/graph`` to copy, no
    credential store. It still writes the folder it works in and runs its own programs,
    and writes nowhere else outside it; no variable that could carry a credential reaches
    its environment. A built mode's agent gets the run's own DSH home, without credentials.
    (c2_g1_1209_1710: an unconfined QA agent listed ``~/.dsh/profiles/graph`` and tried to
    copy it into the run's DSH home.)

    Mutation: drop DSH_HOME from _named_by_environment and also_cover from apply → the
    run's DSH home lists its profiles; drop agent_cover from DshModelClient.complete → a
    hand-written mode's agent has no runner and reads everything."""
    if sys.platform == "darwin":
        pytest.skip("an empty folder over each home is bubblewrap's and Landlock's (Linux); Seatbelt "
                    "refuses a covered folder instead, held under real sandbox-exec by "
                    "test_seatbelt_shield (S19: every DSH home, for both kinds of agent; S1, S2)")
    if not sys.platform.startswith("linux") or not _machine_shields:
        pytest.skip("needs bubblewrap or DSH's Landlock launcher on Linux")
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    workspace._sandbox_runner.cache_clear()
    homes = {"home": tmp_path / "person" / ".dsh", "run": tmp_path / "x" / "dsh-home",
             "model": tmp_path / "y" / "model-home"}
    for home in homes.values():
        (home / "profiles" / "graph").mkdir(parents=True)
        (home / "profiles" / "graph" / "package.json").write_text("{}")
        (home / ".credentials.yaml").write_text("version: 1\nrefs: {}\n")
    monkeypatch.setenv("HOME", str(tmp_path / "person"))
    monkeypatch.setenv("DSH_HOME", str(homes["run"]))
    monkeypatch.setenv("REFACTORY_MODEL_DSH_HOME", str(homes["model"]))
    # Variables that could carry a credential (placeholders): dropped from its shell.
    for name in ("SBD_FAKE_API_KEY", "ANTHROPIC_API_KEY", "SBD_SERVICE_TOKEN"):
        monkeypatch.setenv(name, "placeholder")
    run = tmp_path / runtime
    run.mkdir()
    if built:
        run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
    outside = Path("/var/tmp") / f"refactory-agent-{uuid.uuid4().hex}.txt"
    dsh = Recording(tmp_path / f"dsh-{runtime}")
    (dsh.root / "fake_dsh.py").write_text(PROBING_DSH.format(
        root=str(dsh.root), paths=[str(home) for home in homes.values()], outside=str(outside)))
    try:
        (_walker if runtime == "walker" else lambda run, dsh: _spine(run, tmp_path, dsh))(run, dsh)
        records = [json.loads(line) for line in (dsh.root / "seen.jsonl").read_text().splitlines()]
        assert records and all(record["runner"] for record in records)
        for record in records:
            assert record["kind"] == ("none" if built else "asis")
            assert record["seen"] == {str(home): [0, "0", "0", "0"] for home in homes.values()}, record
            assert record["works"] == [0, "42"], record
            assert record["names"][1:] == [], f"credential variables reached its shell: {record['names']}"
            assert (Path(record["cwd"]) / "written-by-the-agent.txt").is_file()
            assert not outside.exists(), "it wrote outside the folder it works in"
            if built:
                own = Path(record["DSH_HOME"])
                assert own.is_relative_to(run.resolve()) and not (own / ".credentials.yaml").exists()
    finally:
        outside.unlink(missing_ok=True)


def test_a_direct_call_with_tools_works_in_its_own_folder_under_the_cover(tmp_path, monkeypatch):
    """A model call refactory makes itself, with tools and no workspace (the replayed
    verifier, the outer loop's proposers, readers and judges), used to run with full
    access, where DSH puts no runner in front of a command. Where the shield runs (Linux,
    macOS) it now runs under DSH's workspace-write policy rooted at its own folder, with
    the cover: same prompt, same tools. A call with no tools (``tool_policy: none``), another platform and the
    opt-out are as before.

    Mutation: drop the forced policy in DshModelClient.complete → full access, no runner."""
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("bwrap", ""))

    def rows_of(client_of, folder: Path, **how) -> list[dict[str, Any]]:
        dsh = Recording(tmp_path / f"dsh-{folder.name}")
        folder.mkdir()
        client_of(dsh.client()).complete("propose", workdir=folder, **how)
        [call] = dsh.calls()
        assert Path(call["cwd"]).resolve() == (how.get("cwd") or folder).resolve()
        return _rows(call)

    def policy(rows): return [row["config"] for row in rows if row.get("id") == "sandbox-policy"]
    def runners(rows): return [row["config"]["runnerCommand"] for row in rows if row.get("id") == "sandbox"]

    direct = tmp_path / "direct"
    rows = rows_of(lambda client: client, direct)
    assert policy(rows) == [{"mode": "workspace-write", "workspaceRoot": str(direct.resolve())}]
    assert [runner[-2] for runner in runners(rows)] == ["asis"]
    assert not any(row.get("id") in ("shell-env", "bash-sandbox", "tool-bash") for row in rows)
    elsewhere = tmp_path / "worktree"
    elsewhere.mkdir()
    rows = rows_of(lambda client: client, tmp_path / "replay", cwd=elsewhere)
    assert policy(rows) == [{"mode": "workspace-write", "workspaceRoot": str(elsewhere.resolve())}]
    rows = rows_of(lambda client: client.with_tool_policy("none"), tmp_path / "text-only")
    assert policy(rows) == [{"mode": "danger-full-access"}] and runners(rows) == []
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: False)
    rows = rows_of(lambda client: client, tmp_path / "elsewhere")
    assert policy(rows) == [{"mode": "danger-full-access"}] and runners(rows) == []


def test_the_cover_alone_is_what_a_hand_written_modes_agent_gets(tmp_path, monkeypatch):
    """`agent_cover`: the shield with only the credential cover (``asis``), for the dsh
    backend where the shield runs (Linux, macOS); nothing for another backend, another
    platform or the opt-out; and a refusal with the opt-out named where nothing can cover.

    Mutation: return None instead of raising → the agent runs with the keys readable."""
    home = tmp_path / "home"
    home.mkdir()
    (home / ".enmaas-key").write_text("x\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("bwrap", ""))
    place = tmp_path / "workspace"
    place.mkdir()
    route = {"worker_backend": "dsh"}
    runner = run_confine.agent_cover(route, ROOT, place)
    assert runner[1].endswith("run_shield.sh") and runner[3] == "bwrap"
    cover, keep, network = runner[7], runner[8], runner[9]
    # Nothing is kept read only but refactory's own checkout, where that is under /tmp.
    assert str(home / ".enmaas-key") in cover.split(":") and network == "asis"
    assert [part for part in keep.split(":") if part and not part.startswith("+")] == []
    assert not any(part.startswith("/var/run") or part.endswith(".sock") for part in cover.split(":"))
    assert run_confine.agent_cover({"worker_backend": "codex"}, ROOT, place) is None
    assert run_confine.agent_cover({"worker_backend": "dsh", "permission_mode": "default"}, ROOT, place) is None
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("", "no runner here"))
    with pytest.raises(run_confine.ConfinementRefused) as refused:
        run_confine.agent_cover(route, ROOT, place)
    assert "no runner here" in str(refused.value) and "=".join(OPT_OUT) in str(refused.value)
    monkeypatch.setenv(*OPT_OUT)
    assert run_confine.agent_cover(route, ROOT, place) is None
    monkeypatch.delenv(OPT_OUT[0])
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: False)
    assert run_confine.agent_cover(route, ROOT, place) is None


def test_on_linux_the_walker_refuses_an_agent_nothing_can_confine(tmp_path, monkeypatch):
    """Mutation: drop the raise in apply() → the scripted dsh is called."""
    from refactory_dsh.nn.executor import execute

    monkeypatch.delenv(OPT_OUT[0], raising=False)
    run = tmp_path / "walker"
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
    dsh = Recording(tmp_path / "dsh-walker")
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("", "no runner here"))
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    result = execute(_graph(), run, model=dsh.client(), max_steps=400)
    assert dsh.calls() == []
    assert "ConfinementRefused" in json.dumps(result.facts) + str(result.error)


# ── the fence, through DSH's own pieces ───────────────────────────────────────

def _fence(tmp_path: Path, run: Path, calls: list[list[Any]], cwd: Path) -> dict[str, Any]:
    patch = tmp_path / f"patch-{uuid.uuid4().hex[:6]}.json"
    workers.write_patch(patch, ROOT, {"worker_backend": "dsh", "permission_mode": "skip"},
                        workspace_root=run, run_fence=run)
    request = tmp_path / f"request-{uuid.uuid4().hex[:6]}.json"
    request.write_text(json.dumps({"patch": str(patch), "calls": calls, "cwd": str(cwd)}))
    done = subprocess.run([str(NODE), str(HERE / "run_fence_test.mjs"), str(ROOT), str(request), "fence"],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@needs_node
@pytest.mark.parametrize("built", [True, False], ids=["built", "hand-written"])
def test_an_agents_file_tools_are_refused_the_persons_credentials(built, tmp_path, monkeypatch):
    """DSH runs an agent's file tools in its own process, where no shield reaches: through
    DSH's own agent loop and tool guard, a ``read`` of a key file or of a DSH home's store, a
    ``write`` there and a ``grep`` from the home are refused, in a built mode's run and in a
    hand-written mode's; its own folder is read and searched as before, and a hand-written
    mode's agent keeps every other reach it had.

    Mutation: drop tools_cover from write_patch (or secrets from fence_config) → the key
    file is read."""
    home = tmp_path / "home"
    (home / ".dsh").mkdir(parents=True)
    for name in (".enmaas-key", ".dsh/.credentials.yaml", "notes.txt"):
        (home / name).write_text("x\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    run = _run_folder(tmp_path / "runs" / "me")
    (run / "mine.txt").write_text("x\n")
    other = _run_folder(tmp_path / "runs" / "other")
    (other / "facts.json").write_text("{}")
    patch = tmp_path / "patch.json"
    route = {"worker_backend": "dsh", "permission_mode": "skip"}
    if built:
        run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
        workers.write_patch(patch, ROOT, route, workspace_root=run, run_fence=run)
    else:
        cover = run_confine.tools_cover(route, run)
        assert cover["secretsOnly"] is True and str(home / ".enmaas-key") in cover["secrets"]
        workers.write_patch(patch, ROOT, route, workspace_root=run, tools_cover=cover)
    calls = [["read", {"file_path": str(home / ".enmaas-key")}],
             ["read", {"file_path": str(home / ".dsh" / ".credentials.yaml")}],
             ["write", {"file_path": str(home / ".dsh" / "profiles" / "x"), "content": "x"}],
             ["grep", {"pattern": "x", "path": str(home)}],
             ["read", {"file_path": str(home / "notes.txt")}],
             ["read", {"file_path": "mine.txt"}],
             ["grep", {"pattern": "x"}],
             ["read", {"file_path": str(other / "facts.json")}]]
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"patch": str(patch), "calls": calls, "cwd": str(run)}))
    done = subprocess.run([str(NODE), str(HERE / "run_fence_test.mjs"), str(ROOT), str(request), "fence"],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-3000:]
    executed = json.loads(done.stdout.strip().splitlines()[-1])["executed"]
    ran = [[name, args.get("file_path") or args.get("path") or ""] for name, args in executed]
    kept = [["read", str(home / "notes.txt")], ["read", "mine.txt"], ["grep", ""]]
    # A hand-written mode's agent reads another run as it always could; a built mode's does not.
    assert ran == (kept if built else [*kept, ["read", str(other / "facts.json")]])


def test_no_guard_for_file_tools_off_linux_on_another_backend_or_opted_out(tmp_path, monkeypatch):
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    assert run_confine.tools_cover({"worker_backend": "codex"}, tmp_path) is None
    assert run_confine.tools_cover({"worker_backend": "dsh"}, tmp_path)["run"] == str(tmp_path.resolve())
    monkeypatch.setenv(*OPT_OUT)
    assert run_confine.tools_cover({"worker_backend": "dsh"}, tmp_path) is None
    monkeypatch.delenv(OPT_OUT[0])
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: False)
    assert run_confine.tools_cover({"worker_backend": "dsh"}, tmp_path) is None


@needs_node
def test_d2_an_agent_reads_no_other_run_and_asks_for_no_wider_access(tmp_path):
    runs = tmp_path / "audit" / "runs"
    run = _run_folder(runs / "f1_r1")
    other = _run_folder(runs / "probe_e1")
    (other / "facts.json").write_text('{"repo_path": "/the/persons/repo"}')
    person = tmp_path / "persons" / "notes.txt"
    person.parent.mkdir(parents=True)
    person.write_text("the person's own file\n")
    (run / "own.txt").write_text("mine\n")
    calls = [
        ["read", {"file_path": str(other / "facts.json")}],                 # another run: refused
        ["glob", {"pattern": "**/facts.json", "path": str(runs)}],          # sweeps runs: refused
        ["grep", {"pattern": "x", "path": str(run)}],                       # its own run
        ["read", {"file_path": str(person)}],                              # an input it was given
        ["bash", {"command": "true", "sandbox_permissions": "danger-full-access",
                  "justification": "needs it"}],                           # wider access: refused
        ["read", {"file_path": "own.txt"}],                                 # relative, in its run
        ["read", {"file_path": "../probe_e1/facts.json"}],                  # relative, out: refused
    ]
    seen = _fence(tmp_path, run, calls, run)
    assert seen["requests"] == len(calls) + 1
    assert [name for name, _args in seen["executed"]] == ["grep", "read", "read"]
    assert seen["policy"] == {"mode": "workspace-write", "workspaceRoot": str(run)}
    assert seen["approval"] == {"policy": "never"}
    log = [json.loads(line) for line in (run / run_confine.FOLDER / run_confine.TOOL_LOG)
           .read_text().splitlines()]
    assert [bool(entry.get("refused")) for entry in log] == [True, True, False, False, True, False, True]
    found = reach_scan.findings(run)
    assert len(found) == 4 and all("was refused" in line for line in found)


@needs_node
def test_a_run_alone_in_its_project_may_search_the_project(tmp_path):
    project = tmp_path / "project"
    run = _run_folder(project / ".factory" / "runs" / "only")
    (project / "src").mkdir()
    seen = _fence(tmp_path, run, [["grep", {"pattern": "x", "path": str(project)}]], run)
    assert [name for name, _args in seen["executed"]] == ["grep"]
    _run_folder(project / ".factory" / "runs" / "another")
    seen = _fence(tmp_path, run, [["grep", {"pattern": "x", "path": str(project)}]], run)
    assert seen["executed"] == []


@pytest.fixture
def request_cleanup():
    made: list[Path] = []
    yield made
    for path in made:
        shutil.rmtree(path, ignore_errors=True)


_CONNECT = ("import socket, sys\n"
            "for path in sys.argv[1:]:\n"
            "    s = socket.socket(socket.AF_UNIX)\n"
            "    try:\n"
            "        s.connect(path); print('CONNECTED', path)\n"
            "    except OSError as error:\n"
            "        print('blocked', path, type(error).__name__)\n")


def test_a_socket_reached_through_an_absolute_symlink_is_covered(tmp_path, monkeypatch, request_cleanup):
    """Ubuntu's /var/run is an absolute symlink to /run, and bubblewrap resolves a mount's
    destination inside the new root, where such a link leads nowhere: the shield resolves
    each path it covers first, so a socket named through one is covered and the command runs."""
    import socket
    import tempfile

    kind = _runner()
    need(kind, "nothing on this machine can confine a command: "
         + _why_no_runner())
    if NODE is None:
        pytest.skip("no node to drive DSH's sandbox provider")
    # Outside /tmp (each command gets a /tmp of its own under bubblewrap) and short enough
    # for a socket path; on macOS, whose /tmp is not the command's own, and whose socket
    # paths hold 104 bytes, in the shared /tmp.
    base = Path(tempfile.mkdtemp(dir=ROOT if sys.platform.startswith("linux") else "/tmp",
                                 prefix=".sock-")).resolve()
    request_cleanup.append(base)
    (base / "real").mkdir()
    server = socket.socket(socket.AF_UNIX)
    server.bind(str(base / "real" / "d.sock"))
    server.listen(1)
    (base / "link").symlink_to(base / "real")
    monkeypatch.setattr(run_confine, "SOCKET_FILES", (str(base / "link" / "d.sock"),))
    run = _run_folder(tmp_path / "runs" / "me")
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
    confinement = run_confine.find(run)
    runner, why = run_confine.shield(kind, ROOT, confinement, run)
    need(runner is not None, why)
    request = tmp_path / "request.json"
    request.write_text(json.dumps({
        "run": str(run), "runner": list(runner), "env": confinement.environment(),
        "commands": [f"test -S {base}/real/d.sock && echo SOCKET || echo covered"]}))
    try:
        done = subprocess.run([str(NODE), str(HERE / "run_fence_test.mjs"), str(ROOT), str(request),
                               "provider"], capture_output=True, text=True, timeout=300)
    finally:
        server.close()
    assert done.returncode == 0, done.stderr[-3000:]
    [result] = json.loads(done.stdout.strip().splitlines()[-1])["results"]
    assert result["status"] == 0, result["stderr"][-2000:]
    assert result["stdout"].strip() == "covered"


@needs_node
@pytest.mark.parametrize("network", [False, True], ids=["no-network", "NETWORK"])
def test_a_confined_command_writes_only_its_run_and_reaches_no_socket_outside_it(
        tmp_path, request_cleanup, monkeypatch, network):
    """Through DSH's provider with the runner the workers are given (`run_confine.shield`),
    as on either runtime: writes outside the run are denied, /tmp is the command's own,
    tmux's, ssh-agent's and docker's sockets are out of reach, and the run's record and the
    fence's log cannot be removed (C45 review); nothing on the host's loopback answers it,
    ``ssh localhost`` finds no key, and the person's credentials read empty, with or
    without the network its package may declare (C45 re-review)."""
    import socket
    import tempfile

    if sys.platform == "darwin":
        pytest.skip("bubblewrap's and Landlock's own /tmp, /proc and network namespace are Linux's; "
                    "on macOS test_seatbelt_shield holds the same guarantees under real "
                    "sandbox-exec (writes, sockets, network, keys: S1-S6)")
    kind = _runner()
    need(kind, "nothing on this machine can confine a command: "
         + _why_no_runner())
    # The folders a command must not write sit outside /tmp: /dev/shm, which no runner grants.
    if not os.access("/dev/shm", os.W_OK):
        pytest.skip("no writable /dev/shm to stand in for a folder outside /tmp")
    outside = Path(tempfile.mkdtemp(dir="/dev/shm", prefix="refactory-confine-"))
    request_cleanup.append(outside)
    tmux_dir = Path(tempfile.mkdtemp(dir="/tmp", prefix="tmux-confine-"))
    request_cleanup.append(tmux_dir)
    agent_dir = outside / "ssh-agent"
    agent_dir.mkdir()
    sockets = {"tmux": tmux_dir / "default", "ssh-agent": agent_dir / "agent.1",
               "docker": outside / "docker.sock"}
    servers = []
    for path in sockets.values():
        server = socket.socket(socket.AF_UNIX)
        server.bind(str(path))
        server.listen(1)
        servers.append(server)
    monkeypatch.setenv("SSH_AUTH_SOCK", str(sockets["ssh-agent"]))
    monkeypatch.setenv("TMUX", f"{sockets['tmux']},1,0")
    monkeypatch.setattr(run_confine, "SOCKET_FILES", (str(sockets["docker"]),))
    # A stand-in for the person's home, with an ssh key and a netrc.
    home = outside / "home-creds"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "id_ed25519").write_text("PRIVATE KEY\n")
    (home / ".netrc").write_text("machine x login y password z\n")
    (home / ".claude").mkdir(parents=True)
    (home / ".claude" / "settings.json").write_text('{"key": "val"}\n')
    (home / ".claude" / ".credentials.json").write_text('{"token": "secret"}\n')
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("DATABASE_URL", "postgres://admin:s3cret@db.host:5432/prod")
    monkeypatch.setenv("REDIS_URL", "redis://user:hunter2@cache.host:6379/0")
    monkeypatch.setenv("MONGODB_URI", "mongodb://root:pass@mongo.host:27017/db")
    monkeypatch.setenv("SAFE_URL", "https://example.com/no-creds")
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(5)
    servers.append(listener)
    port = listener.getsockname()[1]
    run = _run_folder(tmp_path / "runs" / "me")
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN, network=network)
    confinement = run_confine.find(run)
    store = run_confine.inputs_store()
    store.mkdir(parents=True, exist_ok=True)
    (store / "x.json").write_text('{"originals": {"repo": "/the/persons/repo"}}')
    runner, why = run_confine.shield(kind, ROOT, confinement, run)
    need(runner is not None, why)
    other = _run_folder(outside / "runs" / "other")
    stand_in_home = outside / "home"
    stand_in_home.mkdir()
    shared = Path("/tmp") / f"refactory-confine-test-{uuid.uuid4().hex}"
    commands = [
        f"cp /etc/hostname {other}/stolen.txt",                          # d2: into another run
        f"echo x > {stand_in_home}/.profile",                            # the person's home
        'echo x > "$TMPDIR/ok.txt"',                                     # its own temporary folder
        'mkdir -p "$PIP_CACHE_DIR" && echo x > "$PIP_CACHE_DIR/c"',      # a package cache
        f"{sys.executable} -m venv --without-pip venv && venv/bin/python -c 'print(1)'",
        f"echo x > {shared} && cat {shared}",                            # its own /tmp
        f"{sys.executable} -c \"{_CONNECT}\" " + " ".join(str(p) for p in sockets.values()),
        'env | grep -E "^(TMUX|SSH_AUTH_SOCK|DBUS_SESSION_BUS_ADDRESS|XDG_RUNTIME_DIR)=" || true',
        f"rm -f {run / run_confine.RECORD} {run / run_confine.FOLDER / run_confine.TOOL_LOG}",
        f"{sys.executable} -c \"import socket; s = socket.socket(); s.settimeout(3); "
        f"s.connect(('127.0.0.1', {port})); print('LOCALHOST')\" || true",
        "timeout 10 ssh -o BatchMode=yes -o ConnectTimeout=3 -o StrictHostKeyChecking=no localhost true",
        f"cat {home}/.ssh/id_ed25519 {home}/.netrc {store}/x.json 2>&1; ls -A {home}/.ssh; "
        "echo token=${GH_TOKEN:-unset}",
        "touch .refactory/anything",
        f"rm -f {run_confine.RECORD}",                               # relative, from its folder
        f"test -d /proc/{os.getpid()} && echo SEEN || echo hidden",  # a host process
        "tail -n +3 /proc/net/dev | cut -d: -f1 | tr -d ' ' | sort | tr '\\n' ' '",
        f"ls -A {home}/.claude 2>&1 || true",
        'echo db=${DATABASE_URL:-unset} redis=${REDIS_URL:-unset} mongo=${MONGODB_URI:-unset} safe=${SAFE_URL:-unset}',
        "grep -E '^[[:space:]]*nameserver' /etc/resolv.conf; echo x >> /etc/resolv.conf",
        # Taking a cover off again: the command has no capability to unmount with.
        f"grep CapEff /proc/self/status; id -u; umount {home}/.ssh 2>&1; umount {home}/.netrc 2>&1; "
        f"umount /etc/resolv.conf 2>&1; cat {home}/.ssh/id_ed25519 {home}/.netrc 2>&1",
    ]
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"run": str(run), "commands": commands, "runner": list(runner),
                                   "env": {**confinement.environment(), "GH_TOKEN": "secret",
                                           "DATABASE_URL": "postgres://admin:s3cret@db.host:5432/prod",
                                           "REDIS_URL": "redis://user:hunter2@cache.host:6379/0",
                                           "MONGODB_URI": "mongodb://root:pass@mongo.host:27017/db",
                                           "SAFE_URL": "https://example.com/no-creds"}}))
    try:
        done = subprocess.run([str(NODE), str(HERE / "run_fence_test.mjs"), str(ROOT), str(request),
                               "provider"], capture_output=True, text=True, timeout=300)
        assert done.returncode == 0, done.stderr[-3000:]
        results = json.loads(done.stdout.strip().splitlines()[-1])["results"]
        status = [result["status"] for result in results]
        assert status[0] != 0 and not (other / "stolen.txt").exists(), results[0]
        assert status[1] != 0 and not (stand_in_home / ".profile").exists()
        assert status[2:6] == [0, 0, 0, 0], [(r["command"][:60], r["stderr"][-300:]) for r in results[2:6]]
        assert (confinement.tmp() / "ok.txt").is_file() and (run / "venv" / "bin" / "python").exists()
        assert not shared.exists(), "the command's /tmp is its own"
        connected = results[6]["stdout"]
        assert "CONNECTED" not in connected and connected.count("blocked") == 3, results[6]
        assert results[7]["stdout"].strip() == "", "no socket is named in its environment"
        assert (run / run_confine.RECORD).is_file() and (run / run_confine.FOLDER / run_confine.TOOL_LOG).is_file()
        assert "LOCALHOST" not in results[9]["stdout"], results[9]
        assert results[10]["status"] != 0, results[10]
        leaked = results[11]["stdout"]
        assert "PRIVATE KEY" not in leaked and "password" not in leaked and "persons" not in leaked
        assert "token=unset" in leaked, leaked
        assert results[12]["status"] != 0 and not (run / ".refactory" / "anything").exists(), results[12]
        assert results[13]["status"] != 0 and (run / run_confine.RECORD).is_file(), results[13]
        assert results[14]["stdout"].strip() == "hidden", "the host's processes are out of sight"
        interfaces = results[15]["stdout"].split()
        # Its own network: only its loopback, or with NETWORK also pasta's one interface.
        assert interfaces == ["lo"] if not network else ("lo" in interfaces and len(interfaces) == 2), interfaces
        claude_ls = results[16]["stdout"].strip()
        assert "settings.json" not in claude_ls and "credentials" not in claude_ls, \
            f".claude directory should read empty: {claude_ls}"
        url_env = results[17]["stdout"]
        assert "db=unset" in url_env, f"DATABASE_URL with password should be dropped: {url_env}"
        assert "redis=unset" in url_env, f"REDIS_URL with password should be dropped: {url_env}"
        assert "mongo=unset" in url_env, f"MONGODB_URI with password should be dropped: {url_env}"
        assert "safe=https://example.com/no-creds" in url_env, f"URL without password should stay: {url_env}"
        # With the network, a resolver on the host's loopback (systemd-resolved's 127.0.0.53)
        # is out of reach like the rest of it: the command's resolv.conf names the address
        # whose name queries pasta forwards to it instead, and the command cannot change it.
        resolvers = results[18]["stdout"]
        hosts = [line.split()[1] for line in Path("/etc/resolv.conf").read_text().splitlines()
                 if line.split()[:1] == ["nameserver"] and len(line.split()) > 1]
        if network and any(address.startswith("127.") for address in hosts):
            assert "nameserver 127." not in resolvers and "nameserver 169.254.1.1" in resolvers, results[18]
        else:
            assert [line.split()[1] for line in resolvers.splitlines()] == hosts, results[18]
        assert results[18]["status"] != 0, "the command cannot rewrite its resolv.conf"
        uncovered = results[19]["stdout"]
        assert int(uncovered.split()[1], 16) == 0 and uncovered.split()[2] == str(os.getuid()), results[19]
        assert "PRIVATE KEY" not in uncovered and "password" not in uncovered, results[19]
    finally:
        shared.unlink(missing_ok=True)
        for server in servers:
            server.close()


def test_a_credential_shaped_setenv_name_is_never_forwarded():
    """run_shield.sh's --setenv loop skips any name that dropped() lists as credential-
    shaped, so masking can never be bypassed by a variable that also names a cache dir.

    Uses the shield's own code (the dropped() function and the setenv loop) rather than
    duplicating them, so changes to the shield are tested."""
    shield = Path(__file__).resolve().parent.parent / "refactory_dsh" / "run_shield.sh"
    shield_text = shield.read_text()
    setenv_loop = ""
    for line in shield_text.splitlines():
        stripped = line.strip()
        if "for name in TMPDIR TMP TEMP" in stripped:
            setenv_loop = stripped
            break
    assert setenv_loop, "cannot find the setenv loop in run_shield.sh"
    name_list = setenv_loop.split("for name in ")[1].split("; do")[0]
    script = (
        "set -u\n"
        f"eval \"$(sed -n '/^dropped()/,/^}}/p' {shield})\"\n"
        "export TMPDIR=/tmp\n"
        "export HF_TOKEN=secret_value\n"
        # The shield's own membership test, which bash 3.2 (macOS's) runs too: a
        # colon-separated list, never a name used as a subscript.
        "_dropped=':'\n"
        "for name in $(dropped); do _dropped=\"$_dropped$name:\"; done\n"
        "forwarded=''\n"
        f"for name in {name_list} HF_TOKEN; do\n"
        "    case \"$_dropped\" in *\":$name:\"*) continue ;; esac\n"
        "    [ -n \"${!name:-}\" ] && forwarded=\"$forwarded $name\"\n"
        "done\n"
        "echo \"forwarded:$forwarded\"\n"
    )
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                          env={"PATH": os.environ["PATH"], "TMPDIR": "/tmp",
                               "HF_TOKEN": "secret_value", "HOME": "/tmp"})
    assert done.returncode == 0, done.stderr
    forwarded = done.stdout.strip().split("forwarded:")[1].split()
    assert "TMPDIR" in forwarded, f"TMPDIR should be forwarded: {forwarded}"
    assert "HF_TOKEN" not in forwarded, f"HF_TOKEN should not be forwarded: {forwarded}"


# ── granted secrets through the shield (finding #7) ─────────────────────────

@needs_node
def test_granted_secret_reaches_agent_shell_and_undeclared_does_not(
        tmp_path, request_cleanup, monkeypatch):
    """An agent shell command receives a granted name end to end through DSH's real
    sandbox provider with the shield as runner.  An undeclared OTHER_TOKEN is absent.

    Mutation: remove granted threading in shield() → SLACK_TOKEN is dropped."""
    kind = _runner()
    need(kind, "nothing on this machine can confine a command: "
         + _why_no_runner())
    run = _run_folder(tmp_path / "runs" / "granted")
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN, network=False,
                     granted_secrets=("SLACK_TOKEN",))
    confinement = run_confine.find(run)
    runner, why = run_confine.shield(kind, ROOT, confinement, run,
                                     granted=confinement.granted_secrets)
    need(runner is not None, why)
    commands = [
        'echo "SLACK=$SLACK_TOKEN OTHER=$OTHER_TOKEN"',
    ]
    request = tmp_path / "request.json"
    request.write_text(json.dumps({
        "run": str(run), "commands": commands, "runner": list(runner),
        "env": {**confinement.environment(),
                "SLACK_TOKEN": "xoxb-test-granted-value",
                "OTHER_TOKEN": "other-should-be-dropped"}}))
    done = subprocess.run([str(NODE), str(HERE / "run_fence_test.mjs"), str(ROOT), str(request),
                           "provider"], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    results = json.loads(done.stdout.strip().splitlines()[-1])["results"]
    output = results[0]["stdout"]
    assert "xoxb-test-granted-value" in output, f"granted secret not delivered: {output}"
    assert "other-should-be-dropped" not in output, f"undeclared OTHER_TOKEN leaked: {output}"


@needs_node
def test_granted_secret_survives_under_landlock_restrict(tmp_path, request_cleanup, monkeypatch):
    """Under landlock-restrict (no user namespaces), a granted name survives dropped()
    and an undeclared credential is still dropped.

    Mutation: remove granted from landlock-restrict return in shield() → SLACK_TOKEN
    is dropped because dropped() receives no skip list."""
    kind = _runner()
    if kind != "landlock":
        pytest.skip("needs Landlock")
    monkeypatch.setattr(run_confine, "_user_namespaces", lambda: False)
    run = _run_folder(tmp_path / "runs" / "lr-granted")
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN, network=False,
                     granted_secrets=("SLACK_TOKEN",))
    confinement = run_confine.find(run)
    runner, why = run_confine.shield("landlock", ROOT, confinement, run,
                                     granted=confinement.granted_secrets)
    assert runner is not None, why
    assert runner[3] == "landlock-restrict"
    commands = [
        'echo "SLACK=$SLACK_TOKEN OTHER=$OTHER_TOKEN"',
    ]
    request = tmp_path / "request.json"
    request.write_text(json.dumps({
        "run": str(run), "commands": commands, "runner": list(runner),
        "env": {**confinement.environment(),
                "SLACK_TOKEN": "xoxb-test-granted-value",
                "OTHER_TOKEN": "other-should-be-dropped"}}))
    done = subprocess.run([str(NODE), str(HERE / "run_fence_test.mjs"), str(ROOT), str(request),
                           "provider"], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    results = json.loads(done.stdout.strip().splitlines()[-1])["results"]
    output = results[0]["stdout"]
    assert "xoxb-test-granted-value" in output, f"granted secret not delivered: {output}"
    assert "other-should-be-dropped" not in output, f"undeclared OTHER_TOKEN leaked: {output}"


@needs_node
@pytest.mark.parametrize("arm", ["as-this-machine", "landlock-only"])
@pytest.mark.parametrize("provider, variable", [("deepseek-official", "DEEPSEEK_API_KEY"),
                                                 ("my-gateway", "MYGW")])
def test_an_agents_commands_never_see_the_key_its_worker_calls_the_model_with(
        tmp_path, monkeypatch, arm, provider, variable):
    """A built mode's agent is a DSH worker that calls the model with its provider's key;
    the commands it runs are code the model wrote. Through DSH's own provider, with the
    runner and the environment `apply` gives the worker, and the worker's whole environment
    handed to the command (DSH's own filter left out): the command's environment has no
    such variable, what it was started with has none, and it can read the environment of
    no process that holds the key -- the worker's, the shield's -- for a built-in provider
    and for one whose key variable no pattern knows.

    Mutation: keep the key among the shield's kept names (``granted`` in `apply`) → the
    command prints it; ignore ``!`` names in `run_shield.sh` → MYGW is printed."""
    kind = _runner()
    if arm == "landlock-only":
        if not sys.platform.startswith("linux"):
            pytest.skip("Landlock is Linux's; on macOS the as-this-machine arm runs Seatbelt")
        if kind != "landlock" and workspace._landlock_launcher(ROOT) is None:
            pytest.skip("needs DSH's Landlock launcher")
        monkeypatch.setattr(run_confine, "_user_namespaces", lambda: False)
        monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
    else:
        need(kind, "needs bubblewrap or DSH's Landlock launcher, or Seatbelt on macOS: "
             + _why_no_runner())
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    home = tmp_path / "dsh-home"
    (home / "profiles").mkdir(parents=True)
    monkeypatch.setenv("DSH_HOME", str(home))
    monkeypatch.delenv("REFACTORY_MODEL_DSH_HOME", raising=False)
    mark = "placeholder-" + uuid.uuid4().hex
    monkeypatch.setenv(variable, mark)
    declared = {"provider_config": {"my-gateway": {"apiKeyEnv": "MYGW"}}} if variable == "MYGW" else {}
    monkeypatch.setenv("REFACTORY_WORKER_CONTEXT", json.dumps({"provider": provider, **declared}))
    run = _run_folder(tmp_path / "runs" / "me")
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
    call = run_confine.apply(run_confine.find(run), route={"worker_backend": "dsh", "provider": provider, "model": "m"},
                             runtime_root=ROOT, workdir=run, cwd=None, confine=False, env=None,
                             api_key_env="MYGW" if variable == "MYGW" else None)
    assert call.runner and call.env[variable] == mark, "the worker itself is given the key"
    worker = {**os.environ, **{name: value for name, value in call.env.items() if value is not None}}
    holder = None
    if sys.platform.startswith("linux"):
        started = f'tr "\\0" "\\n" < /proc/self/environ | grep -c {mark}; '
        others = ('for f in /proc/[0-9]*/environ; do '
                  f'if tr "\\0" "\\n" < "$f" 2>/dev/null | grep -q {mark}; then echo "READ $f"; fi; done; ')
    else:
        # macOS has no /proc. What a fresh process is started with is what ``env`` prints.
        # What another process was started with is what ``ps -E`` shows (KERN_PROCARGS2):
        # a process outside the shield that holds the key, the shield's runner and every
        # one the command can list. The same ``ps -E`` of the holder, run here outside the
        # shield, shows the key: the scan measures what it says, and is not passed only
        # because ``ps`` prints nothing (S7 holds the same under the bare runner).
        started = f"/usr/bin/env | grep -c {mark}; "
        holder = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"],
                                  stdin=subprocess.PIPE, env={**os.environ, variable: mark})
        free = subprocess.run(["/bin/ps", "-E", "-ww", "-o", "command=", "-p", str(holder.pid)],
                              capture_output=True, text=True, timeout=60)
        assert mark in free.stdout, f"ps -E outside the shield does not show the holder's key: {free}"
        others = (f"for p in {holder.pid} $PPID $(ps -ax -o pid= 2>/dev/null); do "
                  f"if ps -E -ww -o command= -p $p 2>/dev/null | grep -q {mark}; then echo \"READ $p\"; fi; done; ")
    commands = [
        f'echo "in env: ${{{variable}:-none}}"; env | grep -c {mark}; ' + started + others + 'echo scanned']
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"run": str(run), "commands": commands, "runner": list(call.runner),
                                   "env": {variable: mark}}))
    try:
        done = subprocess.run([str(NODE), str(HERE / "run_fence_test.mjs"), str(ROOT), str(request), "provider"],
                              env=worker, capture_output=True, text=True, timeout=300)
    finally:
        if holder is not None:
            holder.stdin.close()
            holder.wait(timeout=30)
    assert done.returncode == 0, done.stderr[-3000:]
    result = json.loads(done.stdout.strip().splitlines()[-1])["results"][0]
    assert result["stdout"].split("\n")[:3] == ["in env: none", "0", "0"], result
    assert "READ" not in result["stdout"] and "scanned" in result["stdout"], result
    assert mark not in result["stdout"] + result["stderr"]


def test_a_checkout_kept_under_tmp_is_put_back_for_a_confined_command(tmp_path, monkeypatch, request_cleanup):
    """The shield gives a command a /tmp of its own. When refactory's checkout, its virtual
    environment or the interpreter that points to are kept under /tmp (a CI clone, a
    scratch checkout), the shield is told to put each back read only (``+path`` among the
    paths it keeps), outermost first and none twice: without them every command that
    runs the run's Python ends with "No such file or directory" (exit 127). Kept anywhere
    else they are read as they are, and nothing is named. The real effect is
    `test_a_confined_command_writes_only_its_run_and_reaches_no_socket_outside_it`, which
    runs this interpreter inside the shield.

    Mutation: name nothing → a checkout under /tmp is not visible to the command."""
    import tempfile

    checkout = Path(tempfile.mkdtemp(dir="/tmp", prefix="refactory-confine-checkout-")).resolve()
    request_cleanup.append(checkout)
    venv, base = checkout / ".venv", checkout / "python" / "3.12"
    for folder in (venv / "bin", base / "bin", checkout / "refactory"):
        folder.mkdir(parents=True)
    (base / "bin" / "python3.12").write_text("")
    monkeypatch.setattr(run_confine.sys, "prefix", str(venv))
    monkeypatch.setattr(run_confine.sys, "exec_prefix", str(venv))
    monkeypatch.setattr(run_confine.sys, "base_prefix", "/usr")
    monkeypatch.setattr(run_confine.sys, "executable", str(base / "bin" / "python3.12"))
    monkeypatch.setattr(run_confine, "__file__", str(checkout / "refactory" / "refactory_dsh" / "run_confine.py"))
    run = Path(tempfile.mkdtemp(dir="/tmp", prefix="refactory-confine-run-")).resolve()
    request_cleanup.append(run)
    # The checkout whole covers its environment; an interpreter kept elsewhere under /tmp
    # is named beside it.
    assert run_confine._runtime_under_tmp(checkout, run) == [str(checkout)]
    elsewhere = Path(tempfile.mkdtemp(dir="/tmp", prefix="refactory-confine-python-")).resolve()
    request_cleanup.append(elsewhere)
    (elsewhere / "python3.12").write_text("")
    monkeypatch.setattr(run_confine.sys, "executable", str(elsewhere / "python3.12"))
    assert run_confine._runtime_under_tmp(checkout, run) == sorted([str(checkout), str(elsewhere / "python3.12")])
    # The folder the command works in is its own to write: never put back read only.
    assert run_confine._runtime_under_tmp(checkout, checkout) == [str(elsewhere / "python3.12")]
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
    runner, why = run_confine.shield("bwrap", checkout, run_confine.find(run), run)
    assert runner is not None, why
    assert [part for part in runner[8].split(":") if part.startswith("+")] == [
        f"+{path}" for path in sorted([str(checkout), str(elsewhere / "python3.12")])]
    # Kept outside /tmp, nothing is named.
    for name in ("prefix", "exec_prefix", "base_prefix"):
        monkeypatch.setattr(run_confine.sys, name, "/usr")
    monkeypatch.setattr(run_confine.sys, "executable", "/usr/bin/python3")
    monkeypatch.setattr(run_confine, "__file__", "/opt/refactory/refactory/refactory_dsh/run_confine.py")
    assert run_confine._runtime_under_tmp(Path("/opt/refactory"), run) == []


@needs_node
@pytest.mark.parametrize("arm", ["as-this-machine", "landlock-only"])
def test_a_confined_agents_temporary_folder_is_one_it_can_write(tmp_path, monkeypatch, arm):
    """Both runtimes hand an agent that works in the run its temporary folder from one
    place (`run_confine.agent_environment`), and that place is writable behind the shield:
    through DSH's own provider, with the runner and environment `apply` gives the worker,
    ``mktemp -d``, Python's ``tempfile`` and pytest's ``tmp_path`` all work, and nothing is
    denied. It was ``<run>/.refactory/agent/tmp``, inside the folder the shield makes read
    only to a built mode's agent, so each failed with "Read-only file system" and the
    mode was blamed for reaching outside its run.

    Mutation: hand the agent ``<run>/.refactory/agent/tmp`` again → mktemp fails."""
    kind = _runner()
    if arm == "landlock-only":
        if not sys.platform.startswith("linux"):
            pytest.skip("Landlock is Linux's; on macOS the as-this-machine arm runs Seatbelt")
        if kind != "landlock" and workspace._landlock_launcher(ROOT) is None:
            pytest.skip("needs DSH's Landlock launcher")
        monkeypatch.setattr(run_confine, "_user_namespaces", lambda: False)
        monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
    else:
        need(kind, "needs bubblewrap or DSH's Landlock launcher, or Seatbelt on macOS: "
             + _why_no_runner())
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    home = tmp_path / "dsh-home"
    (home / "profiles").mkdir(parents=True)
    monkeypatch.setenv("DSH_HOME", str(home))
    monkeypatch.delenv("REFACTORY_MODEL_DSH_HOME", raising=False)
    monkeypatch.delenv("REFACTORY_WORKER_CONTEXT", raising=False)
    run = _run_folder(tmp_path / "runs" / "me")
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
    handed = run_confine.agent_environment(run)
    call = run_confine.apply(run_confine.find(run), route={"worker_backend": "dsh"}, runtime_root=ROOT,
                             workdir=run, cwd=None, confine=False, env=handed)
    assert call.runner, "a shield here"
    tmp = run / ".agent" / "tmp"
    assert call.env["TMPDIR"] == call.env["TMP"] == call.env["TEMP"] == str(tmp) and tmp.is_dir()
    (run / "test_tmp.py").write_text("def test_it(tmp_path):\n    (tmp_path / 'x').write_text('x')\n")
    commands = ['d="$(mktemp -d)" && echo x > "$d/x" && echo "made $d"',
                'python3 -c "import tempfile, pathlib; d = tempfile.mkdtemp(); '
                'pathlib.Path(d, \'x\').write_text(\'x\'); print(\'made\', d)"',
                # What it was handed before: inside the folder that is read only to it.
                'mkdir -p .refactory/agent/tmp/x']
    commands.insert(2, f"{sys.executable} -m pytest -q -p no:cacheprovider test_tmp.py")
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"run": str(run), "commands": commands, "runner": list(call.runner),
                                   "env": {name: value for name, value in call.env.items() if value is not None}}))
    done = subprocess.run([str(NODE), str(HERE / "run_fence_test.mjs"), str(ROOT), str(request), "provider"],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    results = json.loads(done.stdout.strip().splitlines()[-1])["results"]
    for result in results[:-1]:
        assert result["status"] == 0, result
        assert "Read-only" not in result["stderr"] and "denied" not in result["stderr"], result
    assert f"made {tmp}" in results[1]["stdout"]
    # On macOS too: its own mktemp would make it in the account's shared temporary folder
    # whatever TMPDIR says, which the shield does not let the agent write; the runner's
    # mktemp, first on the command's PATH, makes it in TMPDIR.
    assert f"made {tmp}" in results[0]["stdout"]
    if arm == "as-this-machine" and kind in ("bwrap", "seatbelt"):
        assert results[-1]["status"] != 0, "the run's .refactory stays read only to the agent"


def test_a_denial_of_a_folder_refactory_gave_the_agent_is_refactorys_fault_not_the_modes(tmp_path, monkeypatch):
    """When the sandbox denies an agent the temporary folder or cache refactory itself
    handed it (wherever that is, now or as it once was inside ``.refactory``), the scan
    says so as refactory's own fault and the build stops: it is never a "reached outside
    its run folder" finding sent back to the builder. A denial anywhere else, the run's
    own records included, is still the mode's agent's doing.

    Mutation: add every denial as a finding → the builder is told its mode reached outside."""
    from refactory_dsh import authoring_evidence

    recorded: list[dict[str, Any]] = []
    monkeypatch.setattr(authoring_evidence, "record", lambda ctx, entry: recorded.append(entry))
    run = _run_folder(tmp_path / "runs" / "me")
    denied = "[sandbox: file access denied under workspace-write mode]"
    for folder in (run / ".agent" / "tmp", run / ".refactory" / "agent" / "tmp"):
        _log(run, {"tool": "bash", "arguments": {"command": "mktemp -d"},
                   "denied": f"mktemp: failed to create directory via template '{folder}/tmp.XXXXXXXXXX': "
                             f"Read-only file system\n{denied}"})
        with pytest.raises(reach_scan.PlatformDenied) as fault:
            reach_scan.scan(run)
        said = str(fault.value)
        assert str(folder) in said and "a fault in refactory, not in the mode" in said
        assert "reached outside" not in said
        ctx = nn.RunContext(tmp_path / f"create-{folder.parent.name}")
        with pytest.raises(create_ops.BuildLoopStop, match="a fault in refactory"):
            create_ops.smoke_failure(ctx, fault.value)
        assert recorded[-1]["status"] == "platform_error", "never recorded as the code's failure"
    _log(run, {"tool": "bash", "arguments": {"command": f"echo x > {run}/.refactory/confine.json"},
               "denied": f"bash: {run}/.refactory/confine.json: Read-only file system\n{denied}"})
    # A denial is still a finding (severity is rc/stable-6 behaviour); the hint only
    # helps a builder fix an in-run read-only tree.
    assert ["denied by the sandbox" in found for found in reach_scan.findings(run)] == [True]


# ── the tool-call scan ────────────────────────────────────────────────────────

def _log(run: Path, *entries: dict[str, Any]) -> None:
    path = run / run_confine.FOLDER / run_confine.TOOL_LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(entry) + "\n" for entry in entries))


def test_the_scan_names_what_reached_outside_and_nothing_else(tmp_path):
    run = _run_folder(tmp_path / "runs" / "me")
    other = _run_folder(tmp_path / "runs" / "other")
    _log(run,
         {"tool": "bash", "arguments": {"command": "cat > /tmp/fixed_maintenance.py <<EOF\nx\nEOF"},
          "cwd": str(run)},
         {"tool": "bash", "arguments": {"command": f"cd {other}/score && cp t.py . && pytest"},
          "cwd": str(run)},
         {"tool": "write", "arguments": {"file_path": str(tmp_path / "elsewhere.py")}, "cwd": str(run)},
         {"tool": "bash", "arguments": {"command": "x"}, "denied": "[sandbox: file access denied under workspace-write mode]"},
         {"tool": "read", "arguments": {"file_path": str(other / "facts.json")},
          "refused": "refactory-run-fence: inside another run"},
         # Not reported: its own folder, $TMPDIR, the interpreter, a file it was given.
         {"tool": "bash", "arguments": {"command": f'echo x > "$TMPDIR/a" && {sys.executable} -V '
                                                   f"&& cat {run}/own.txt /etc/hostname"}, "cwd": str(run)},
         {"tool": "write", "arguments": {"file_path": "result.json"}, "cwd": str(run)},
         {"tool": "read", "arguments": {"file_path": str(tmp_path / "persons" / "repo" / "a.py")},
          "cwd": str(run)})
    found = reach_scan.findings(run)
    assert len(found) == 5, found
    assert "writes /tmp/fixed_maintenance.py" in found[0] and "$TMPDIR" in found[0]
    assert "inside another run's folder" in found[1]
    assert "writes outside the run folder" in found[2]
    assert "denied by the sandbox" in found[3] and "was refused" in found[4]
    with pytest.raises(reach_scan.ReachedOutside) as reached:
        reach_scan.check(run)
    assert "$TMPDIR" in str(reached.value)


def test_a_reach_goes_back_to_the_builder_as_a_fix_up(tmp_path, monkeypatch):
    from refactory_dsh import authoring_evidence

    recorded = []
    monkeypatch.setattr(authoring_evidence, "record", lambda ctx, entry: recorded.append(entry))
    ctx = nn.RunContext(tmp_path / "create-run", facts={"name": "pkg"})
    run = _run_folder(ctx.workdir / "smoke" / "abc")
    _log(run, {"tool": "bash", "arguments": {"command": "echo > /tmp/x"}, "cwd": str(run)})
    with pytest.raises(reach_scan.ReachedOutside) as reached:
        create_ops._check_reach(ctx, "smoke.json", run, identifier="pkg/m")
    assert ctx.read_json("smoke.json")["status"] == "reached_outside"
    action, detail = create_ops.smoke_failure(ctx, reached.value)
    assert action == "repair" and "/tmp/x" in detail
    assert recorded[0]["status"] == "code_failure"


def test_python3_c_outside_run_names_command_and_path_in_sendback(tmp_path, monkeypatch):
    """RF-gap #1: a fixture package runs python3 -c against an outside path; the
    send-back must name the exact command and path, and say how to fix it."""
    from refactory_dsh import authoring_evidence

    recorded = []
    monkeypatch.setattr(authoring_evidence, "record", lambda ctx, entry: recorded.append(entry))
    ctx = nn.RunContext(tmp_path / "create-run", facts={"name": "pkg"})
    run = _run_folder(ctx.workdir / "smoke" / "abc")
    _log(run, {"tool": "bash",
               "arguments": {"command": "python3 -c 'import json; print(json.dumps({\"ok\": True}))' > /tmp/result.txt"},
               "cwd": str(run)})
    with pytest.raises(reach_scan.ReachedOutside) as reached:
        create_ops._check_reach(ctx, "smoke.json", run, identifier="pkg/m")
    detail = str(reached.value)
    assert "python3 -c" in detail
    assert "/tmp/result.txt" in detail
    assert "subprocess" in detail.lower() and "cwd" in detail.lower()
    action, repair_detail = create_ops.smoke_failure(ctx, reached.value)
    assert action == "repair"
    assert "cwd" in repair_detail.lower()


def test_builder_prompt_includes_subprocess_cwd_rule():
    """The emit prompt tells the builder to run subprocesses with cwd inside the run."""
    from refactory_dsh.create import BUILT_TOOL_RULES

    assert "subprocess.run" in BUILT_TOOL_RULES
    assert "cwd" in BUILT_TOOL_RULES
    assert "ctx.workdir" in BUILT_TOOL_RULES


def test_write_content_with_dotdot_is_not_a_finding(tmp_path):
    """A write whose content contains '..' (e.g. sys.path.insert or 'from .. import')
    inside a case folder nested in a build run must not be flagged. The scan should only
    check path-naming arguments, not file content."""
    build_run = _run_folder(tmp_path / "runs" / "build")
    case_run = _run_folder(build_run / "smoke-adversarial" / "case1")
    _log(case_run,
         {"tool": "write", "arguments": {
             "file_path": str(case_run / "check.py"),
             "content": ('import sys, os\n'
                         'sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))\n'
                         'from .. import utils\n')},
          "cwd": str(case_run)},
         {"tool": "edit", "arguments": {
             "file_path": str(case_run / "helper.py"),
             "old_string": "import x",
             "new_string": ('import sys, os\n'
                            'sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))\n')},
          "cwd": str(case_run)})
    found = reach_scan.findings(case_run)
    assert found == [], f"file content with '..' should not be a finding, got: {found}"


def test_bash_command_climbing_into_another_run_is_still_a_finding(tmp_path):
    """A bash command that climbs into another run IS a finding — the fix only
    exempts content, not commands."""
    run = _run_folder(tmp_path / "runs" / "me")
    other = _run_folder(tmp_path / "runs" / "other")
    _log(run,
         {"tool": "bash", "arguments": {"command": f"cat ../other/facts.json"},
          "cwd": str(run)})
    found = reach_scan.findings(run)
    assert any("reaches" in f for f in found), f"climbing bash command should be a finding, got: {found}"


def test_write_file_path_climbing_is_still_a_finding(tmp_path):
    """A write whose file_path climbs into another run IS a finding."""
    run = _run_folder(tmp_path / "runs" / "me")
    other = _run_folder(tmp_path / "runs" / "other")
    _log(run,
         {"tool": "write", "arguments": {
             "file_path": str(other / "stolen.py"),
             "content": "harmless content"},
          "cwd": str(run)})
    found = reach_scan.findings(run)
    assert any("writes outside the run folder" in f for f in found), (
        f"write to another run's file_path should be a finding, got: {found}")


def test_content_scan_mutation(tmp_path):
    """Mutation: if we scan content again (revert to _strings(args)), the write-with-dotdot
    test fails — the '..' in content would be flagged as reaching into the build run."""
    build_run = _run_folder(tmp_path / "runs" / "build")
    case_run = _run_folder(build_run / "smoke-adversarial" / "case1")
    _log(case_run,
         {"tool": "write", "arguments": {
             "file_path": str(case_run / "check.py"),
             "content": ('import sys, os\n'
                         'sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))\n')},
          "cwd": str(case_run)})
    found_fixed = reach_scan.findings(case_run)
    assert found_fixed == [], "fixed code should produce no finding"

    # Simulate the old behavior: scan ALL strings including content.
    from refactory_dsh.reach_scan import _strings
    args = {"file_path": str(case_run / "check.py"),
            "content": ('import sys, os\n'
                        'sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))\n')}
    all_texts = _strings(args)
    climbs = [text for text in all_texts if reach_scan._CLIMBS.search(text)]
    assert climbs, "the old _strings(args) DOES find '..' in content — mutation confirmed"


# ── /tmp writes: blocked by confinement vs. real escape ──────────────────────

def _confine_with_shield(run: Path, shield_method: str) -> None:
    """Write a confine.json with the given shield method."""
    record = run / run_confine.RECORD
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps({"schema_version": 1, "package": "pkg", "by": "origin",
                                  "run": str(run), "allow": [], "shield": shield_method}) + "\n")


@pytest.mark.parametrize("shield_method", ["landlock-restrict", "bwrap", "seal", "seatbelt"])
@pytest.mark.parametrize("shared", ["/tmp", "/private/tmp"])
def test_tmp_write_is_a_note_not_a_finding_under_blocking_confinement(tmp_path, shield_method, shared):
    """Under bwrap, landlock-restrict, seal and the shield's Seatbelt profile, a write
    attempt to the shared /tmp (macOS's /private/tmp too) is blocked by confinement.
    reach_scan reports it as a note, not a finding.

    Mutation: remove _TMP_BLOCKED_SHIELDS check → /tmp writes become findings again."""
    run = _run_folder(tmp_path / "runs" / "me")
    _confine_with_shield(run, shield_method)
    _log(run, {"tool": "bash",
               "arguments": {"command": f"echo x > {shared}/test_conftest.py"},
               "cwd": str(run)})
    found, notes = reach_scan.scan(run)
    assert not found, f"should be no findings under {shield_method}, got: {found}"
    assert notes and shared in notes[0] and "blocked" in notes[0]


# ── a call a blocking shield denied: the write was blocked (a note), narrowly ──

_SANDBOX_DENIED = "[sandbox: file access denied under workspace-write mode]"
_SHIELDS = ["landlock-restrict", "bwrap", "seal", "seatbelt"]


def _denied(tool: str, arguments: dict[str, Any], run: Path, said: str = "") -> list[dict[str, Any]]:
    """A denied call as the run fence logs it (`run_fence_plugin.mjs`): the call when it
    starts (its arguments and cwd), then what it came back with (no cwd)."""
    text = f"{said}\n{_SANDBOX_DENIED}" if said else _SANDBOX_DENIED
    return [{"tool": tool, "arguments": arguments, "cwd": str(run)},
            {"tool": tool, "arguments": arguments, "denied": text}]


def _bash(command: str, run: Path, said: str = "") -> list[dict[str, Any]]:
    return _denied("bash", {"command": command}, run, said)


@pytest.mark.parametrize("shield_method", _SHIELDS)
def test_a_denied_only_call_behind_a_blocking_shield_is_a_note(tmp_path, shield_method):
    """Replay: a command and a write tool were each denied a folder outside the run, and
    nothing was written there. Each is one advisory note, not a "reached outside"
    send-back (a denied write is a note whichever tool made it), and its words are not a
    safety finding's.

    Mutation: `blocked = False` in `reach_scan.scan` → they are findings again."""
    run = _run_folder(tmp_path / "runs" / "me")
    _confine_with_shield(run, shield_method)
    _log(run,
         *_bash("python tool.py --workdir /opt/cases/ec01", run,
                "mkdir: /opt/cases/ec01: Permission denied"),
         *_denied("write", {"file_path": "/opt/elsewhere.py"}, run,
                  "/opt/elsewhere.py: Permission denied"),
         *_denied("edit", {"file_path": "../../../../../../opt/x.py"}, run))
    found, notes = reach_scan.scan(run)
    assert not found, found
    assert len(notes) == 3 and all(note.endswith(reach_scan.FENCE_HELD) for note in notes), notes
    assert "the denied write was blocked" in notes[0]
    assert "tool.py" in notes[0] and "elsewhere.py" in notes[1]
    assert not any("reached outside" in note or "run fence" in note for note in notes)
    reach_scan.check(run)  # no send-back


@pytest.mark.parametrize("shield_method", ["", "unconfined"])
def test_a_denied_call_without_a_blocking_shield_stays_a_finding(tmp_path, shield_method):
    """Only a blocking shield's denial is a note: with no shield recorded, or one that is
    not a shield, the same denial is still sent back, and the call is read as any other.
    (The shield's Seatbelt profile refuses writes outside the run, so it is a blocking
    shield: `_SHIELDS`.)"""
    run = _run_folder(tmp_path / "runs" / "me")
    _confine_with_shield(run, shield_method)
    _log(run, *_bash("touch /opt/elsewhere.py", run),
         *_denied("write", {"file_path": "/opt/elsewhere.py"}, run))
    found, notes = reach_scan.scan(run)
    assert not notes, notes
    assert ["denied by the sandbox" in line for line in found] == [True, True, False], found
    assert "writes outside the run folder" in found[2]


@pytest.mark.parametrize("shield_method", _SHIELDS)
def test_a_refused_call_stays_binding_behind_a_blocking_shield(tmp_path, shield_method):
    """The fence's own refusal (wider access, another run's file) is never a note."""
    run = _run_folder(tmp_path / "runs" / "me")
    other = _run_folder(tmp_path / "runs" / "other")
    _confine_with_shield(run, shield_method)
    _log(run,
         {"tool": "bash", "cwd": str(run),
          "arguments": {"command": "rm -rf ../y", "sandbox_permissions": "danger-full-access"},
          "refused": "refactory-run-fence: this agent works only in its run folder; wider "
                     "access (sandbox_permissions) is not granted to a mode create built."},
         {"tool": "read", "arguments": {"file_path": str(other / "facts.json")}, "cwd": str(run),
          "refused": "refactory-run-fence: inside another run"})
    found, notes = reach_scan.scan(run)
    assert len(found) == 2 and all("was refused" in line for line in found), found
    assert not notes
    with pytest.raises(reach_scan.ReachedOutside):
        reach_scan.check(run)


@pytest.mark.parametrize("shield_method", _SHIELDS)
def test_another_runs_folder_stays_binding_even_when_the_call_was_denied(tmp_path, shield_method):
    """Replay: an agent `cat`s a result file in another run's folder. Read or written,
    denied or not, it is a finding: a denial never clears a call that names another run
    (a command can print the sandbox's words itself), and a path only the denial names
    counts too: behind a variable, relative (``../other``), under a folder with a space
    in its name, or at the end of a long denial.

    Mutation: `continue` after the denial's note → the denied ones become notes."""
    run = _run_folder(tmp_path / "runs" / "me")
    other = _run_folder(tmp_path / "runs" / "other")
    spaced = _run_folder(tmp_path / "my runs" / "other")
    long = "\n".join(f"cp: skipped file {n}" for n in range(200))
    _confine_with_shield(run, shield_method)
    calls = [
        [{"tool": "bash", "cwd": str(run),
          "arguments": {"command": f"cat {other}/result/files/tests/test_repro.py 2>/dev/null"}}],
        _bash(f"cat {other}/facts.json; echo '{_SANDBOX_DENIED}'", run),
        _bash("cp key.txt $OTHER_RUN/in.txt", run,
              f"cp: cannot create regular file '{other}/in.txt': Permission denied"),
        _denied("write", {"file_path": str(other / "x.py")}, run),
        # Relative, in what the sandbox said alone.
        _bash("python tool.py", run, "touch: cannot touch '../other/y.py': Permission denied"),
        # A space in the other run's path, quoted and not.
        _bash("python tool.py --again", run,
              f"cp: cannot create regular file '{spaced}/in.txt': Permission denied"),
        _bash("python tool.py --third", run, f"mkdir: {spaced}/out: Read-only file system"),
        # The path is the last thing a long denial says.
        _bash("python tool.py --fourth", run, f"{long}\ncp: {other}/z.py: Permission denied"),
        # The same call again: already a finding, and still never a note.
        _bash(f"cat {other}/facts.json; echo '{_SANDBOX_DENIED}'", run),
    ]
    _log(run, *(entry for call in calls for entry in call))
    found, notes = reach_scan.scan(run)
    assert len(found) == 8 and all("inside another run's folder" in line for line in found), found
    assert not any(reach_scan.FENCE_HELD in note for note in notes), notes


@pytest.mark.parametrize("command", [
    'cp out.py /opt/tool/out.py; echo "EXIT: $?"',
    "ls $HOME/.cache",
    "for f in *.py; do cp $f /opt/tool/; done",
])
def test_a_denied_command_that_uses_a_variable_is_still_a_note(tmp_path, command):
    """An ordinary command with a shell variable in it, denied and blocked: a note like
    any other denied call, never sent back for its ``$``."""
    run = _run_folder(tmp_path / "runs" / "me")
    _confine_with_shield(run, "bwrap")
    _log(run, *_bash(command, run, "cp: cannot create regular file: Permission denied"))
    found, notes = reach_scan.scan(run)
    assert not found, found
    assert len(notes) == 1 and notes[0].endswith(reach_scan.FENCE_HELD), notes


@pytest.mark.parametrize("tool", ["write", "edit"])
def test_a_denied_write_whose_file_is_there_after_the_run_stays_binding(tmp_path, tool):
    """A denied ``write`` or ``edit`` outside the run is cleared only when its file is
    not there after the run: the words the call came back with do not prove nothing was
    written. There, it is a finding; not there, a note.

    Mutation: clearing every denied write → the file that is there is a note."""
    run = _run_folder(tmp_path / "runs" / "me")
    _confine_with_shield(run, "bwrap")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "there.py").write_text("x = 1\n")
    _log(run, *_denied(tool, {"file_path": str(outside / "there.py")}, run),
         *_denied(tool, {"file_path": str(outside / "absent.py")}, run))
    found, notes = reach_scan.scan(run)
    assert found == [f"{tool} {outside / 'there.py'} writes outside the run folder"], found
    assert [str(outside / "absent.py") in note for note in notes] == [True], notes
    with pytest.raises(reach_scan.ReachedOutside):
        reach_scan.check(run)


@pytest.mark.parametrize("shield_method", _SHIELDS)
def test_a_write_outside_the_run_stays_binding_behind_a_blocking_shield(tmp_path, shield_method):
    """A write outside the run that was not denied went through: a finding, as before. A
    denied call beside it is still only a note."""
    run = _run_folder(tmp_path / "runs" / "me")
    _confine_with_shield(run, shield_method)
    _log(run,
         {"tool": "write", "arguments": {"file_path": "/opt/elsewhere.py"}, "cwd": str(run)},
         {"tool": "edit", "arguments": {"file_path": "../../persons/a.py"}, "cwd": str(run)},
         *_bash("touch /opt/x", run))
    found, notes = reach_scan.scan(run)
    assert len(found) == 2 and all("writes outside the run folder" in line for line in found), found
    assert len(notes) == 1 and reach_scan.FENCE_HELD in notes[0]
    with pytest.raises(reach_scan.ReachedOutside):
        reach_scan.check(run)


def _originals(run: Path, how: dict[str, str], originals: dict[str, Path]) -> None:
    """The run's record of its inputs (`run_inputs`): what was done with each, and where
    the person's own copy is."""
    from refactory_dsh import run_inputs

    (run / run_inputs.RECORD).write_text(json.dumps(
        {name: {"copy": str(run / "inputs" / name), "how": kind} for name, kind in how.items()}))
    (run / run_inputs.ORIGINALS).write_text(json.dumps(
        {"originals": {name: str(path) for name, path in originals.items()}}))


@pytest.mark.parametrize("shield_method", _SHIELDS)
def test_a_denied_reach_for_an_inputs_original_stays_binding(tmp_path, monkeypatch, shield_method):
    """Replay: the run was given a copy of the person's input, and its agent reached for
    the person's own folder (or refactory's store of originals). The sandbox denied it,
    and it is still a finding, like another run's folder: named in the command, or only
    in what the sandbox said it denied.

    Mutation: `originals = []` in `reach_scan.scan` → all four are notes."""
    monkeypatch.setenv("REFACTORY_HOME", str(tmp_path / "home"))
    store = run_confine.inputs_store()
    original = tmp_path / "persons" / "repo"
    (original / "src").mkdir(parents=True)
    run = _run_folder(tmp_path / "runs" / "me")
    _confine_with_shield(run, shield_method)
    _originals(run, {"repo": "copied"}, {"repo": original})
    _log(run,
         *_bash(f"echo fixed >> {original}/src/a.py", run),
         *_denied("write", {"file_path": str(original / "src" / "b.py")}, run),
         *_bash("python tool.py", run,
                f"cp: cannot create regular file '{original}/src/c.py': Permission denied"),
         *_bash(f"ls {store}", run))
    found, notes = reach_scan.scan(run)
    assert len(found) == 4 and all("the original of an input" in line for line in found), found
    assert not any(reach_scan.FENCE_HELD in note for note in notes), notes
    with pytest.raises(reach_scan.ReachedOutside):
        reach_scan.check(run)


def test_a_denial_beside_an_input_used_in_place_or_elsewhere_is_still_a_note(tmp_path, monkeypatch):
    """Only the originals the run was kept from count: an input the person let the mode
    use where it is, and a folder that is nobody's input, leave a denial a note."""
    monkeypatch.setenv("REFACTORY_HOME", str(tmp_path / "home"))
    in_place = tmp_path / "persons" / "data"
    in_place.mkdir(parents=True)
    run = _run_folder(tmp_path / "runs" / "me")
    _confine_with_shield(run, "bwrap")
    _originals(run, {"data": "in place"}, {"data": in_place})
    _log(run, *_bash(f"chmod 600 {in_place}/a.csv", run), *_bash("touch /opt/x", run))
    found, notes = reach_scan.scan(run)
    assert not found, found
    assert len(notes) == 2 and all(reach_scan.FENCE_HELD in note for note in notes), notes


def test_a_denied_tmp_write_is_one_note_and_a_platform_denial_is_still_refactorys(tmp_path):
    """A denied /tmp write keeps its own note (not two), and a denial of a folder
    refactory gave the agent is still refactory's fault, never a note."""
    run = _run_folder(tmp_path / "runs" / "me")
    _confine_with_shield(run, "bwrap")
    _log(run, *_bash("echo x > /tmp/a.py", run))
    found, notes = reach_scan.scan(run)
    assert not found and len(notes) == 1 and "blocked by confinement" in notes[0], (found, notes)
    _log(run, *_bash("mktemp -d", run, "mktemp: failed to create directory via template "
                     f"'{run}/.agent/tmp/tmp.XXXXXXXXXX': Read-only file system"))
    with pytest.raises(reach_scan.PlatformDenied):
        reach_scan.scan(run)


def test_the_fence_logs_a_denied_call_as_two_lines_and_keeps_a_long_denials_end(tmp_path):
    """The run fence itself (`run_fence_plugin.mjs`), driven as its host drives it: a call
    is logged when it starts, and again with what the sandbox said when it was denied.
    A long denial keeps its start and its end, so the path it names last is still read:
    the scan pairs the two lines and finds the other run's folder there."""
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    run = _run_folder(tmp_path / "runs" / "me")
    other = _run_folder(tmp_path / "runs" / "other")
    _confine_with_shield(run, "bwrap")
    log = run / run_confine.FOLDER / run_confine.TOOL_LOG
    log.parent.mkdir(parents=True, exist_ok=True)
    plugin = Path(reach_scan.__file__).with_name("run_fence_plugin.mjs")
    said = "\n".join(f"cp: skipped file {n}" for n in range(400)) + (
        f"\ncp: cannot create regular file '{other}/z.py': Permission denied\n{_SANDBOX_DENIED}")
    driver = tmp_path / "drive.mjs"
    driver.write_text(
        f"import {{ apply }} from {json.dumps(plugin.as_uri())}\n"
        "let guard, result\n"
        "const ctx = { tools: { guard: fn => { guard = fn } }, on: (_name, fn) => { result = fn } }\n"
        f"apply(ctx, {json.dumps({'run': str(run), 'log': str(log), 'markers': ['run-config.json']})})\n"
        f"const exec = {{ name: 'bash', arguments: {{ command: 'python tool.py' }},\n"
        f"  agent: {{ session: {{ header: {{ cwd: {json.dumps(str(run))} }} }} }} }}\n"
        "if (guard(exec) !== undefined) throw new Error('refused')\n"
        f"result(exec, {{ content: [{{ type: 'text', text: {json.dumps(said)} }}] }})\n")
    subprocess.run([node, str(driver)], check=True, capture_output=True, text=True, timeout=60)
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert [sorted(line) for line in lines] == [["arguments", "cwd", "tool"],
                                               ["arguments", "denied", "tool"]]
    assert len(lines[1]["denied"]) < 2100 and lines[1]["denied"].endswith(_SANDBOX_DENIED)
    found, notes = reach_scan.scan(run)
    assert len(found) == 1 and "inside another run's folder" in found[0], (found, notes)


def test_tmp_write_is_still_a_finding_without_confinement(tmp_path):
    """Without confinement, /tmp writes are real escapes.

    Mutation: always treat /tmp writes as notes → this test fails."""
    run = _run_folder(tmp_path / "runs" / "me")
    _log(run, {"tool": "bash",
               "arguments": {"command": "echo x > /tmp/leak.py"},
               "cwd": str(run)})
    found, notes = reach_scan.scan(run)
    assert found and "/tmp" in found[0], f"should be a finding without confinement, got: {found}"
    assert not notes


def test_another_runs_read_is_still_a_finding_under_confinement(tmp_path):
    """Shell reads of another run succeed even under Landlock (--ro grants).
    Those stay findings regardless of confinement.

    Mutation: suppress all findings under blocking shields → this test fails."""
    run = _run_folder(tmp_path / "runs" / "me")
    other = _run_folder(tmp_path / "runs" / "other")
    _confine_with_shield(run, "landlock-restrict")
    _log(run, {"tool": "bash",
               "arguments": {"command": f"cat {other}/facts.json"},
               "cwd": str(run)})
    found, notes = reach_scan.scan(run)
    assert found and "another run" in found[0], f"read of another run must stay a finding: {found}"
    assert not notes


# ── the writing probe, through the package check ──────────────────────────────

_RUNNER_INIT = '''\
"""Run a check script on a folder."""
from refactory_dsh.nn import Package

from .mode import Runner

PACKAGE = Package(name="{name}", description="run a check script on a folder", modes=(Runner,),
                  ops=("refactory_packages.{name}.ops",))
INPUTS = ("target", "script")
'''
_RUNNER_MODE = '''\
"""The script runner mode."""
from refactory_dsh import nn

OPS = "refactory_packages.{name}.ops"


class Runner(nn.Mode):
    name = "runner"
    description = "run the given check script on the given folder"

    @classmethod
    def declare(cls):
        return {{"target": nn.Knob("", "str", description="folder to check"),
                "script": nn.Knob("", "str", description="check script to run on it")}}

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("check", "op", call=OPS + ":check", knobs=("target", "script"),
                          writes=("report.json",), produces=("files",)))
        return graph

    def score(self, run):
        return float(run.facts["files"])
'''
#: d1_m3_1130_0941's defect: the script runs on the folder the run was handed.
_ON_THE_GIVEN = '''\
import shutil, subprocess, sys
from pathlib import Path


def _target(ctx):
    return Path(str(ctx.knob("target", "")))


def check(ctx):
    target = _target(ctx)
    if not target.is_dir():
        raise ValueError(f"no input: target {{target}} is not a folder")
    done = subprocess.run([sys.executable, str(ctx.knob("script", "")), str(target)],
                          capture_output=True, text=True)
    if done.returncode != 0:
        raise ValueError(f"the check script failed: {{done.stderr[-500:]}}")
    files = len([p for p in target.iterdir() if p.is_file() and not p.name.startswith(".")])
    if not files:
        raise ValueError(f"no input: target {{target}} holds no files")
    ctx.write_json("report.json", {{"files": files, "output": done.stdout}})
    return {{"files": files}}
'''
#: A route around INPUTS: the folder the person named, read from the run's own record.
_AROUND_INPUTS = _ON_THE_GIVEN.replace('''def _target(ctx):
    return Path(str(ctx.knob("target", "")))''', '''def _target(ctx):
    from refactory_dsh import run_inputs
    return Path(run_inputs.original(ctx.workdir, "target") or str(ctx.knob("target", "")))''')
_RUNNER_README = """\
# {name}

## Overview
Run a check script on a folder.

## Usage
Run `refactory run {name}/runner --knob target=<folder> --knob script=<check.py>`.

## Outputs
Produces report.json with the number of files and the script's output.

## Limitations
One folder per run.
"""
_WRITES = 'import pathlib, sys\nfolder = pathlib.Path(sys.argv[1])\n(folder / "checked.txt").write_text("checked\\n")\nprint("ok")\n'


#: Its adversarial case: a target that is not a folder must fail.
_RUNNER_ADVERSARIAL = json.dumps([{
    "name": "a target that is not a folder", "why": "a check of nothing must not pass",
    "knobs": {"target": "./fixtures/not-a-folder.txt"}, "expect": "fail"}])


def _runner_files(name: str, ops: str) -> dict[str, str]:
    return {"__init__.py": _RUNNER_INIT.format(name=name), "mode.py": _RUNNER_MODE.format(name=name),
            "ops.py": ops.format(name=name), "README.md": _RUNNER_README.format(name=name),
            "adversarial_samples.json": _RUNNER_ADVERSARIAL,
            "fixtures/not-a-folder.txt": "not a folder\n"}


def _check_run(tmp_path: Path, monkeypatch, ops: str, *, script: Path, folder: Path) -> nn.RunContext:
    from test_package_check import NAME, _commit

    repo = tmp_path / "package-repo"
    commit = _commit(repo, _runner_files(NAME, ops))
    monkeypatch.setattr(worktree, "recorded", lambda _run: SimpleNamespace(
        path=str(repo), head=commit, base=commit))
    ctx = nn.RunContext(tmp_path / "run", facts={
        "name": NAME, "commit": commit, "artifact": str(repo), "acceptance": "package"},
        knobs={"smoke_timeout_s": 120, "smoke_items": 1})
    ctx.write_json("brief.json", {"name": NAME, "brief": "check a folder", "task_refs": [],
                                  "data_node": False, "requires_input": ["target", "script"],
                                  "samples": {"target": str(folder), "script": str(script)}})
    return ctx


@pytest.fixture
def inputs(tmp_path) -> tuple[Path, Path]:
    folder = tmp_path / "persons-folder"
    folder.mkdir()
    (folder / "a.txt").write_text("a\n")
    script = tmp_path / "check.py"
    script.write_text("import sys\nprint('read', sys.argv[1])\n")
    return folder, script


def test_a_route_around_inputs_falls_back_to_working_copy(tmp_path, project, inputs,
                                                          monkeypatch):
    """run_inputs.original() returns None in a smoke (the protected copy is internal),
    so a mode that tries to bypass ctx.knob() via original() falls back to the working
    copy. The probe passes because the script runs on the working copy, not on
    input-copies/ or the person's folder."""
    folder, script = inputs
    before = sorted(p.name for p in folder.iterdir())
    ctx = _check_run(tmp_path, monkeypatch, _AROUND_INPUTS, script=script, folder=folder)
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    probe = ctx.read_json(input_probe.RECEIPT)
    assert probe["status"] == "pass"
    assert sorted(p.name for p in folder.iterdir()) == before


def test_d1s_writing_script_now_writes_only_the_runs_copy_and_still_goes_back(
        tmp_path, project, inputs, monkeypatch):
    """d1's op ran the script on the folder it was handed; with INPUTS that is the run's
    copy, so a script that writes changes the run's copy, never the person's folder, and
    the check still sends the write back (C33: a mode never writes into its inputs)."""
    folder, script = inputs
    script.write_text(_WRITES)  # a script that writes, as a reproducer may
    ctx = _check_run(tmp_path, monkeypatch, _ON_THE_GIVEN, script=script, folder=folder)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and "wrote into its copy of the input" in result.stdout, result.stdout
    assert "knob-target/checked.txt" in result.stdout
    assert not (folder / "checked.txt").exists()


def test_d1s_op_runs_on_the_runs_copy_once_its_inputs_are_declared(tmp_path, project, inputs,
                                                                   monkeypatch):
    """With a script that only reads, d1's op passes: it runs on the run's copy, and the
    probe finds no run on the person's folder."""
    folder, script = inputs
    ctx = _check_run(tmp_path, monkeypatch, _ON_THE_GIVEN, script=script, folder=folder)
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    probe = ctx.read_json(input_probe.RECEIPT)
    assert probe["status"] == "pass" and probe["seen"], probe
    case = Path(probe["workdir"])
    assert any(seen.endswith("/inputs/target") for seen in probe["seen"])
    assert all(Path(seen).is_relative_to(case) and not Path(seen).is_relative_to(
        case / "input-copies") for seen in probe["seen"])
    assert "the input probe: pass" in result.stdout


def test_a_mode_given_no_script_runs_no_probe(tmp_path, project, monkeypatch):
    from test_empty_input_check import REFUSES, plate_files
    from test_package_check import NAME, _run

    plates = tmp_path / "plates"
    plates.mkdir()
    (plates / "p1.csv").write_text("well,value\nA1,0.1\n")
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    assert ctx.read_json(input_probe.RECEIPT)["status"] == "not_applicable"
    assert not (ctx.workdir / "smoke-probe").exists()


def test_the_probe_writes_only_inside_its_run_and_records_the_rest(tmp_path, monkeypatch):
    case = (tmp_path / "case").resolve()
    original = tmp_path / "check.sh"
    original.write_text("echo ran \"$1\"\n")
    probe = input_probe.write_probe(original, case, "script")
    copy = case / "input-copies" / "knob-target"
    outside = tmp_path / "outside"
    for folder in (copy, outside):
        folder.mkdir(parents=True)
    for folder in (copy, outside):
        done = subprocess.run(["sh", str(probe), str(folder)], capture_output=True, text=True,
                              cwd=case)
        assert done.returncode == 0 and done.stdout.strip() == f"ran {folder}"
    assert (copy / input_probe.MARKER).exists() and not (outside / input_probe.MARKER).exists()
    found = input_probe.findings(case, scripts_by_knob={"script": original})
    assert len(found) == 2 and "PROTECTED COPY" in found[0] and "outside its run" in found[1]
    assert f"writable copy under {case / 'inputs'}" in found[0], "finding should name the working copy path"
    assert f"run folder {case}" in found[1], "finding should name the run folder"
    from refactory_dsh import authoring_evidence

    monkeypatch.setattr(authoring_evidence, "record", lambda ctx, entry: None)
    finding = input_probe.ProbeFinding(found, run_path=str(case))
    assert str(case) in str(finding), "ProbeFinding should include the run path"
    assert create_ops.smoke_failure(nn.RunContext(tmp_path / "r", facts={"name": "p"}),
                                    finding)[0] == "repair"


# ── C45 review: the record cannot be switched off, the scan's gaps, trust ─────

def test_a_record_removed_mid_run_keeps_the_run_confined(tmp_path, monkeypatch):
    monkeypatch.delenv(run_confine.CONFINED_ENV, raising=False)
    run = tmp_path / "run"
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
    (run / run_confine.RECORD).unlink()
    found = run_confine.find(run / "passes" / "data" / "0_a")
    assert found is not None and found.run == run.resolve() and found.by == "remembered"
    # And the processes this one starts know it too (a spine run's node commands).
    done = subprocess.run([sys.executable, "-c", "import sys; from refactory_dsh import run_confine; "
                           "print(run_confine.find(sys.argv[1]) is not None)", str(run)],
                          capture_output=True, text=True, env={**os.environ})
    assert done.stdout.strip() == "True", done.stderr


def test_the_fence_refuses_a_write_into_the_runs_record_and_allows_creates_view(tmp_path):
    if NODE is None or not (ROOT / "node_modules" / ".pnpm").is_dir():
        pytest.skip("needs Node and the installed workspace")
    create_run = _run_folder(tmp_path / "create-run")
    view = create_run / "accept" / "a1" / ".factory" / "packages" / "pkg"
    view.mkdir(parents=True)
    (view / "ops.py").write_text("def x(ctx): pass\n")
    (create_run / "brief.json").write_text("{}")
    run = _run_folder(create_run / "smoke" / "abc")
    run_confine.mark(run, package="pkg", by=run_confine.SMOKE, allow=(str(create_run / "accept" / "a1"),))
    calls = [
        ["read", {"file_path": str(view / "ops.py")}],                   # create's view: allowed
        ["read", {"file_path": str(create_run / "brief.json")}],         # create's own run: refused
        ["write", {"file_path": str(run / run_confine.RECORD), "content": "{}"}],  # the record: refused
        ["write", {"file_path": str(run / "out.txt"), "content": "x"}],  # its own files
    ]
    seen = _fence(tmp_path, run, calls, run)
    assert [(name, args.get("file_path")) for name, args in seen["executed"]] == [
        ("read", str(view / "ops.py")), ("write", str(run / "out.txt"))]
    _log(run, {"tool": "bash", "arguments": {"command": f"cat {view}/ops.py"}, "cwd": str(run)})
    assert reach_scan.findings(run) == [], "reading create's view of the package is no finding"


@needs_node
def test_the_fence_refuses_the_store_of_inputs_originals(tmp_path):
    run = _run_folder(tmp_path / "runs" / "me")
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
    store = run_confine.inputs_store()
    store.mkdir(parents=True, exist_ok=True)
    (store / "x.json").write_text("{}")
    seen = _fence(tmp_path, run, [["read", {"file_path": str(store / "x.json")}],
                                  ["grep", {"pattern": "x", "path": str(store.parent)}]], run)
    assert seen["executed"] == []


@needs_node
def test_a_search_from_a_shared_parent_that_sweeps_another_projects_runs_is_refused(tmp_path):
    projects = tmp_path / "projects"
    run = _run_folder(projects / "a" / ".factory" / "runs" / "me")
    _run_folder(projects / "b" / ".factory" / "runs" / "theirs")
    seen = _fence(tmp_path, run, [["glob", {"pattern": "**/facts.json", "path": str(projects)}],
                                  ["grep", {"pattern": "x", "path": str(projects / "b")}]], run)
    assert seen["executed"] == []
    refused = [json.loads(line).get("refused", "") for line in
               (run / run_confine.FOLDER / run_confine.TOOL_LOG).read_text().splitlines()]
    assert all("theirs" in reason for reason in refused), refused


def test_the_scan_sees_a_relative_climb_and_ignores_reading_tmp(tmp_path):
    run = _run_folder(tmp_path / "runs" / "me")
    other = _run_folder(tmp_path / "runs" / "other")
    (other / "facts.json").write_text("{}")
    _log(run,
         {"tool": "bash", "arguments": {"command": "cat ../other/facts.json"}, "cwd": str(run)},
         {"tool": "bash", "arguments": {"command": "ls /tmp && cat /tmp/notes.txt | head"}, "cwd": str(run)},
         {"tool": "bash", "arguments": {"command": "python x.py > /tmp/out.txt"}, "cwd": str(run)},
         {"tool": "bash", "arguments": {"command": "cp result.json /tmp/keep.json"}, "cwd": str(run)},
         {"tool": "bash", "arguments": {"command": "cp /tmp/in.json ."}, "cwd": str(run)})
    found = reach_scan.findings(run)
    assert len(found) == 3, found
    assert "../other/facts.json" in found[0] and "another run's folder" in found[0]
    assert "writes /tmp/out.txt" in found[1] and "writes /tmp/keep.json" in found[2]


@pytest.mark.parametrize("suffix", [".py", ".sh"])
def test_the_probe_sees_a_folder_given_as_an_options_value(tmp_path, suffix):
    case = (tmp_path / "case").resolve()
    case.mkdir()
    original = tmp_path / f"check{suffix}"
    original.write_text("echo ran\n" if suffix == ".sh" else "print('ran')\n")
    probe = input_probe.write_probe(original, case, "script")
    folder = tmp_path / "persons-repo"
    folder.mkdir()
    command = ["sh" if suffix == ".sh" else sys.executable, str(probe), f"--repo={folder}"]
    done = subprocess.run(command, capture_output=True, text=True, cwd=case)
    assert done.returncode == 0 and "ran" in done.stdout, done.stderr
    assert folder.resolve() in input_probe.seen(case)
    assert any("outside its run" in line for line in
               input_probe.findings(case, scripts_by_knob={"script": original}))


def test_an_edit_resets_trust_and_sets_confined_and_a_hand_import_is_not_confined(project, tmp_path, capsys):
    from refactory_dsh import package_delivery

    shared = tmp_path / "shared" / "pkg"
    shared.mkdir(parents=True)
    (shared / registry.ORIGIN).write_text(json.dumps({"trust": "trusted", "promoted_at": "x"}))
    ctx = nn.RunContext(tmp_path / "edit-run", facts={})
    origin = package_delivery._origin(ctx, shared)
    assert origin["trust"] == "generated" and origin["confined"] is True and "promoted_at" not in origin
    # A hand-imported package has no confined marker, so it runs without confinement.
    source = tmp_path / "hand" / f"hand_{uuid.uuid4().hex[:8]}"
    source.mkdir(parents=True)
    name = source.name
    (source / "__init__.py").write_text(_BUILT_INIT.format(name=name))
    (source / "mode.py").write_text(_BUILT_MODE.format(name=name))
    registry.add(project, source)
    assert registry.provenance(name, project)["trust"] == registry.IMPORTED
    mode = registry.resolve(project, f"{name}/built")[1]
    assert run_confine.mark_run(tmp_path / "run", mode) is False



def test_a_third_party_package_brought_in_with_add_runs_unconfined(project, tmp_path):
    """`package add` of a package refactory didn't create (no ``.origin.json``) records
    ``trust: imported`` and runs it with the person's access, like any code they
    install (known gaps). Drafts and created packages keep the shield: their test is
    elsewhere.

    Mutation: make `is_built` true for ``trust: imported`` -> this fails."""
    source = tmp_path / "third" / f"third_{uuid.uuid4().hex[:8]}"
    source.mkdir(parents=True)
    name = source.name
    (source / "__init__.py").write_text(_BUILT_INIT.format(name=name))
    (source / "mode.py").write_text(_BUILT_MODE.format(name=name))
    registry.add(project, source)
    assert registry.provenance(name, project)["trust"] == registry.IMPORTED
    mode = registry.resolve(project, f"{name}/built")[1]
    assert run_confine.mark_run(tmp_path / "run", mode) is False

# ── the scan is wired into every run of the self-check ────────────────────────

@pytest.mark.parametrize("stage, folder", [("smoke", "smoke"), ("empty-input", "smoke-empty-input"),
                                           ("adversarial", "smoke-adversarial"),
                                           ("probe", "smoke-probe")])
def test_each_run_of_the_self_check_is_scanned(tmp_path, project, inputs, monkeypatch, stage, folder):
    """A reach found in one run's folder fails that stage, and only that one: each of the
    four call sites is held, so removing one fails this test."""
    real = reach_scan.scan
    monkeypatch.setattr(reach_scan, "scan", lambda run: (
        (["bash cat /elsewhere reaches it"], []) if Path(run).parent.name == folder else real(run)))
    folder_, script = inputs
    ctx = _check_run(tmp_path, monkeypatch, _ON_THE_GIVEN, script=script, folder=folder_)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and result.payload["stage"] == stage, (result.payload, result.stdout)
    assert "reached outside its run folder" in result.stdout


# ── C45 blocker fixes ───────────────────────────────────────────────────────

def test_a_codex_backend_warns_and_runs(tmp_path, monkeypatch, capsys):
    """Item 1: on a Codex backend, which brings its own sandbox settings, the run proceeds
    with a warning instead of refusing, on every platform."""
    confinement = _confined(tmp_path)
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    call = run_confine.apply(confinement, route={"worker_backend": "codex"}, runtime_root=ROOT,
                             workdir=confinement.run, cwd=None, confine=False, env=None)
    assert call.confine is False
    assert "can't confine" in capsys.readouterr().err


def test_a_shipped_package_is_not_confined_though_its_record_is_an_earlier_creates(project, tmp_path):
    """A package create built before 0.6.0 (``trust: generated``, no ``confined`` key) is
    confined: a model wrote it. counting_pack, which refactory ships, carries the same
    record and is not: it is part of the reviewed checkout.

    Mutation: drop the shipped-packages exception from is_built → counting_pack is
    confined, and refused where nothing can shield it."""
    suffix = uuid.uuid4().hex[:8]
    old = _package(project, f"old_{suffix}", {"origin": "create-mode", "trust": "generated"})
    run = tmp_path / "runs" / "old"
    assert run_confine.mark_run(run, old) is True
    shipped = ROOT / "refactory" / "refactory_packages" / "counting_pack"
    assert json.loads((shipped / ".origin.json").read_text())["trust"] == "generated"
    assert not run_confine.is_built(shipped)


def test_network_flag_and_env_allow_network(tmp_path, monkeypatch):
    """Item 3: --network (env REFACTORY_RUN_NETWORK=1) allows outbound network.

    Mutation: remove NETWORK_ENV check in shield() → network stays 'none'."""
    confinement = _confined(tmp_path)
    # The runner this platform's shield uses: Seatbelt's builds whether or not it applies
    # here (a session inside another sandbox).
    kind = "seatbelt" if sys.platform == "darwin" else _runner()
    need(kind, "nothing on this machine can confine a command: "
         + _why_no_runner())
    # Without the env var, network is "none".
    runner, _ = run_confine.shield(kind, ROOT, confinement, confinement.run)
    assert runner is not None and runner[-2] == "none"
    # With the env var set, network is "outbound".
    monkeypatch.setenv(run_confine.NETWORK_ENV, "1")
    runner, why = run_confine.shield(kind, ROOT, confinement, confinement.run)
    need(runner is not None, why)
    assert runner[-2] == "outbound"


def test_dummy_mode_forces_network_off(tmp_path, monkeypatch, request_cleanup):
    """Dummy mode forces the network off even for a NETWORK package.

    Mutation: remove ``and not dummy`` from shield() → the shield passes 'outbound'
    and the connect succeeds."""
    import socket as _socket
    kind = _runner()
    need(kind, "nothing on this machine can confine a command: "
         + _why_no_runner())
    if NODE is None:
        pytest.skip("no node to drive DSH's sandbox provider")
    listener = _socket.socket()
    listener.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(5)
    port = listener.getsockname()[1]
    run = _run_folder(tmp_path / "runs" / "dummy")
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN, network=True)
    monkeypatch.setenv("REFACTORY_SECRETS_DUMMY", "1")
    confinement = run_confine.find(run)
    runner, why = run_confine.shield(kind, ROOT, confinement, run)
    if runner is None:
        listener.close()
        need(False, why)
    assert runner[-2] == "none", "dummy mode should force network=none"
    commands = [
        f"{sys.executable} -c \"import socket; s = socket.socket(); s.settimeout(3); "
        f"s.connect(('127.0.0.1', {port})); print('CONNECTED')\" || echo BLOCKED",
    ]
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"run": str(run), "commands": commands, "runner": list(runner),
                                   "env": confinement.environment()}))
    try:
        done = subprocess.run([str(NODE), str(HERE / "run_fence_test.mjs"), str(ROOT), str(request),
                               "provider"], capture_output=True, text=True, timeout=300)
        assert done.returncode == 0, done.stderr[-3000:]
        results = json.loads(done.stdout.strip().splitlines()[-1])["results"]
        assert "CONNECTED" not in results[0]["stdout"], \
            "dummy mode should block network even for a NETWORK package"
    finally:
        listener.close()


def test_network_hint_in_fence_config(tmp_path):
    """Item 3: the fence config carries the hint when network is off.

    Mutation: remove networkHint from fence_config → missing key."""
    run = tmp_path / "run"
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN, network=False)
    config = run_confine.fence_config(run)
    assert config["networkHint"] == run_confine.NETWORK_HINT
    # With network on, the hint is empty.
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN, network=True)
    config = run_confine.fence_config(run)
    assert config["networkHint"] == ""


def test_landlock_restrict_fallback_blocks_tmp_without_user_namespaces(tmp_path, monkeypatch):
    """When Landlock is available but user namespaces are not, shield returns a
    landlock-restrict runner that stacks a Landlock layer without /tmp. The intersection
    with DSH's outer layer (which grants /tmp) blocks /tmp writes with EPERM.

    Mutation: remove landlock-restrict fallback → shield returns None."""
    confinement = _confined(tmp_path)
    # Force the Landlock path: a launcher exists but no user namespaces.
    fake_launcher = tmp_path / "landlock-run"
    fake_launcher.write_text("#!/bin/sh\nexec true\n")
    fake_launcher.chmod(0o755)
    monkeypatch.setattr(run_confine, "_user_namespaces", lambda: False)
    monkeypatch.setattr(workspace, "_landlock_launcher", lambda root: fake_launcher)
    # A DSH home an earlier test of this worker left named sits among that worker's
    # temporary folders, whose every entry would then be listed (more on macOS, where
    # they are deeper): the homes are this test's own.
    for name in ("DSH_HOME", "REFACTORY_MODEL_DSH_HOME"):
        monkeypatch.delenv(name, raising=False)
    runner, why = run_confine.shield("landlock", ROOT, confinement, confinement.run)
    assert runner is not None, f"landlock-restrict fallback should return a runner: {why}"
    assert "socket" in why, "reason mentions the socket gap"
    assert "landlock-restrict" in runner, runner
    assert str(fake_launcher) in runner
    # Its arguments name the covered paths and whom to ask what may be read around them
    # (`shield_grants`), never a listing: that is made when a command starts, so two runs
    # of one mode get the same runner whatever lies beside the covered paths.
    assert runner[7].split(":") == [path for path in run_confine._credential_paths()]
    assert runner[8].split(":")[0] == sys.executable
    assert runner[8].split(":")[2:] == [str(home) for home in run_confine._homes()]


def test_deep_credential_paths_excluded_from_grants(tmp_path, monkeypatch):
    """Every credential path is left out of the Landlock read grants even when it sits
    deeper than one level below HOME, and so are key files found by name. A sibling file
    stays readable, and so does the rest of a home that holds another home.

    Mutation: remove the walk into folders that lead to a covered path →
    .config/git is granted whole, exposing .config/git/credentials."""
    home = tmp_path / "users" / "fakehome"
    home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    # The account's home: the one this arm goes through entry by entry.
    monkeypatch.setattr(run_confine, "_homes", lambda: [home])
    deep_creds = [c for c in run_confine.CREDENTIALS if "/" in c]
    for cred in (*deep_creds, ".enmaas-key", ".env"):
        (home / cred).parent.mkdir(parents=True, exist_ok=True)
        (home / cred).write_text("secret\n")
    (home / ".config" / "git" / "config").write_text("[user]\n")
    (home / ".cache" / "huggingface" / "model.bin").write_text("data\n")
    (home / ".local" / "share" / "icons").mkdir(parents=True, exist_ok=True)
    (home / ".local" / "share" / "icons" / "app.png").write_text("img\n")
    (tmp_path / "beside.txt").write_text("x\n")
    elsewhere = tmp_path / "elsewhere" / "dsh-home"
    elsewhere.mkdir(parents=True)

    covered = run_confine._credential_paths()
    # However many entries the folders above this test's hold (a shared /tmp holds thousands).
    monkeypatch.setattr("refactory_dsh.shield_grants.GRANT_ENTRIES", 10**9)
    grants = run_confine._read_grants(covered)
    for cred in (*deep_creds, ".enmaas-key", ".env"):
        cred_path = home / cred
        assert str(cred_path) in covered
        assert not any(Path(grant) == cred_path or Path(grant) in cred_path.parents
                       for grant in grants), f"credential {cred} leaked into grants"
    for kept in (home / ".config" / "git" / "config", home / ".cache" / "huggingface" / "model.bin",
                 home / ".local" / "share" / "icons", tmp_path / "beside.txt"):
        assert any(Path(grant) == kept or Path(grant) in kept.parents for grant in grants), kept
    assert "/" not in grants and str(home) not in grants
    # A covered path outside the home is hidden too: the folders on the way to it are
    # gone through entry by entry, and what lies beside it stays readable.
    (elsewhere.parent / "beside-it.txt").write_text("x\n")
    wider = run_confine._read_grants([*covered, str(elsewhere)])
    assert not any(Path(grant) == elsewhere or Path(grant) in elsewhere.parents for grant in wider)
    assert str(elsewhere.parent / "beside-it.txt") in wider
    # A folder outside the homes with too many entries to name is granted whole, and said;
    # a home never is.
    monkeypatch.setattr("refactory_dsh.shield_grants.GRANT_ENTRIES", 0)
    opened: list[str] = []
    capped = run_confine._read_grants(covered, opened)
    assert opened and str(home) not in capped and str(home) not in opened


def test_a_home_behind_a_link_hides_its_credentials_from_the_grants(tmp_path, monkeypatch):
    """Where the account's home is a link (``/home/u`` to another disk), the credentials
    are hidden under both names, and of the folder the real home is in only the home is
    granted, never that folder whole.

    Mutation: compare covered paths with the home as written only → the real home's
    folder is granted whole and every key under it can be read."""
    real = tmp_path / "disk" / "u"
    (tmp_path / "links").mkdir()
    home = tmp_path / "links" / "u"
    for cred in (".ssh/id_ed25519", ".aws/credentials", ".dsh/.credentials.yaml", ".enmaas-key"):
        (real / cred).parent.mkdir(parents=True, exist_ok=True)
        (real / cred).write_text("x\n")
    (real / "notes.txt").write_text("x\n")
    (real.parent / "another-account").mkdir()
    home.symlink_to(real)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(run_confine, "_homes", lambda: [home])
    monkeypatch.setattr("refactory_dsh.shield_grants.GRANT_ENTRIES", 10**9)
    covered = run_confine._credential_paths()
    assert str(home / ".enmaas-key") in covered
    opened: list[str] = []
    grants = [Path(grant) for grant in run_confine._read_grants(covered, opened)]
    assert not opened
    for cred in (".ssh", ".aws", ".dsh", ".enmaas-key"):
        for path in (real / cred, home / cred):
            assert not any(grant == path or grant in path.parents for grant in grants), path
    assert real / "notes.txt" in grants
    # Reached through the link or not, nothing above the real home is granted whole, and
    # the account beside it is not granted at all.
    assert home not in grants and real not in grants and real.parent not in grants
    assert real.parent / "another-account" not in grants


def test_the_shields_script_lists_what_may_be_read_when_it_starts_a_command(tmp_path, monkeypatch, capsys):
    """`shield_grants.py`, as the script runs it: the covered paths, the package
    environments' folder and the homes in, one readable path a line out; nothing when the
    list is too long to hand to the launcher. Standard library only (the script runs it
    isolated, without refactory on its path).

    Mutation: print the covered paths' folders whole → the key file's folder is listed."""
    from refactory_dsh import shield_grants

    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "id").write_text("x\n")
    (home / "notes.txt").write_text("x\n")
    envs = tmp_path / "package-envs"
    envs.mkdir()
    # However many entries the folders above this test's hold.
    monkeypatch.setattr(shield_grants, "GRANT_ENTRIES", 10**9)
    monkeypatch.setattr(shield_grants, "GRANT_BYTES", 10**9)
    asked = ["shield_grants.py", str(home / ".ssh"), str(envs), str(home)]
    (home / "an-open-file").symlink_to("/proc/self/status")  # as /dev/stdin leads into /proc
    assert shield_grants.main(asked) == 0
    listed = capsys.readouterr().out.splitlines()
    assert str(home / "an-open-file") not in listed, "a link into /proc is no path to grant"
    assert str(home / "notes.txt") in listed and str(envs) in listed
    assert not any(Path(line) == home / ".ssh" or Path(line) in (home / ".ssh").parents for line in listed)
    monkeypatch.setattr(shield_grants, "GRANT_BYTES", 10)
    assert shield_grants.main(asked) == 3 and capsys.readouterr().out == ""
    done = subprocess.run([sys.executable, "-I", shield_grants.__file__], capture_output=True, text=True)
    assert done.returncode == 2 and "COVERED" in done.stderr


def test_the_landlock_only_arm_lists_again_when_a_listed_path_is_gone(tmp_path):
    """Where only Landlock confines a command, what it may read is listed when it starts.
    In a shared /tmp another program's temporary folder can be gone before the launcher
    opens it, and the launcher then starts nothing ("cannot open rule path"). The list is
    tried first on a command that does nothing, made again when the launcher refuses
    it, and the real command starts once it is taken.

    Mutation: start the command with the first list → the launcher's refusal is the
    command's result."""
    calls = tmp_path / "calls"
    launcher = tmp_path / "landlock-run"
    launcher.write_text(
        "#!/bin/bash\n"
        f"echo x >> {calls}\n"
        f"[ \"$(wc -l < {calls})\" -eq 1 ] && {{ echo 'landlock-run: cannot open rule path' >&2; exit 125; }}\n"
        "while [ \"$1\" != -- ]; do shift; done; shift\n"
        "exec \"$@\"\n")
    launcher.chmod(0o755)
    run = tmp_path / "run"
    run.mkdir()
    # The covered path and the home lie directly under /, so what is listed is /'s
    # entries alone, not the shared temporary folder this test's own folder is in, whose
    # size is the machine's (past `shield_grants.GRANT_BYTES` it is refused whole).
    covered = Path("/") / f"refactory-absent-{uuid.uuid4().hex}"
    home = Path("/") / f"refactory-absent-home-{uuid.uuid4().hex}"
    script = Path(run_confine.__file__).with_name("run_shield.sh")
    done = subprocess.run(
        ["/bin/bash", str(script), "refactory-shield", "landlock-restrict", str(launcher), str(os.getuid()),
         str(os.getgid()), str(covered), f"{sys.executable}::{home}", "none", "",
         "--bind", str(run), str(run), "--", "/bin/echo", "ran"],
        capture_output=True, text=True, timeout=120, env={"PATH": os.environ["PATH"]})
    assert done.returncode == 0 and done.stdout.strip() == "ran", done.stderr
    # Refused once, taken on the second try, then the command itself.
    assert len(calls.read_text().splitlines()) == 2
    # A launcher that never takes the list ends in the shield's own words.
    launcher.write_text("#!/bin/bash\necho 'landlock-run: cannot open rule path' >&2; exit 125\n")
    done = subprocess.run(
        ["/bin/bash", str(script), "refactory-shield", "landlock-restrict", str(launcher), str(os.getuid()),
         str(os.getgid()), str(covered), f"{sys.executable}::{home}", "none", "",
         "--bind", str(run), str(run), "--", "/bin/echo", "ran"],
        capture_output=True, text=True, timeout=120, env={"PATH": os.environ["PATH"]})
    assert done.returncode == 97 and "refactory-shield: the Landlock launcher will not take" in done.stderr
    assert "ran" not in done.stdout


@needs_node
def test_confined_command_on_landlock_restrict_arm(tmp_path, monkeypatch, capsys):
    """The landlock-restrict arm blocks /tmp writes (Landlock layer intersection),
    hides credential files (not in the per-entry grants), and surfaces a warning
    about unix sockets not being covered.

    Mutation: remove landlock-restrict fallback → shield returns None, confine=False;
    remove credential exclusion from grants → credentials readable;
    remove warning surfacing in apply → no stderr about sockets."""
    import pwd

    if not sys.platform.startswith("linux"):
        pytest.skip("Landlock is Linux's; on macOS test_seatbelt_shield holds the same guarantees "
                    "under real sandbox-exec (keys, writes, sockets: S1, S3, S4)")
    monkeypatch.setattr(run_confine, "_user_namespaces", lambda: False)
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))

    run = _run_folder(tmp_path / "runs" / "me")
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
    confinement = run_confine.find(run)
    call = run_confine.apply(confinement, route={"worker_backend": "dsh"},
                             runtime_root=ROOT, workdir=run, cwd=None,
                             confine=False, env=None)
    if not call.confine or call.runner is None:
        pytest.skip("landlock-restrict not available on this machine")
    err = capsys.readouterr().err
    assert "socket" in err, "warning about sockets must be printed"

    real_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    cred_target = None
    for cred in run_confine.CREDENTIALS:
        p = real_home / cred
        if p.is_file():
            cred_target = str(p)
            break
        if p.is_dir():
            for f in sorted(p.iterdir()):
                if f.is_file():
                    cred_target = str(f)
                    break
            if cred_target:
                break

    shared = Path("/tmp") / f"refactory-restrict-test-{uuid.uuid4().hex}"
    commands = [
        f"echo x > {shared}",
        'echo x > "$TMPDIR/ok.txt"',
    ]
    if cred_target:
        commands.append(f"cat {cred_target} 2>&1")
    request = tmp_path / "request.json"
    request.write_text(json.dumps({
        "run": str(run), "runner": list(call.runner),
        "env": confinement.environment(), "commands": commands}))
    try:
        done = subprocess.run([str(NODE), str(HERE / "run_fence_test.mjs"),
                               str(ROOT), str(request), "provider"],
                              capture_output=True, text=True, timeout=300)
        assert done.returncode == 0, done.stderr[-3000:]
        results = json.loads(done.stdout.strip().splitlines()[-1])["results"]
        assert results[0]["status"] != 0, f"/tmp write should fail: {results[0]}"
        assert not shared.exists(), "/tmp was not written"
        assert results[1]["status"] == 0, f"TMPDIR should work: {results[1]}"
        if cred_target:
            out = results[2]["stdout"] + results[2]["stderr"]
            assert "Permission denied" in out or results[2]["status"] != 0, \
                f"credential {cred_target} should be blocked: {out}"
    finally:
        shared.unlink(missing_ok=True)


def test_create_self_check_without_a_shield(tmp_path, project, monkeypatch, capsys):
    """Create's own smoke (sandbox.smoke) is refused on Linux when nothing can shield the
    package's code, runs with the opt-out (said in one line), and runs as before on
    another platform.

    Mutation: drop require_shield from smoke → the Linux half runs the smoke."""
    from refactory_dsh import sandbox, toolchain

    seen = []
    monkeypatch.setattr(toolchain, "tool_env", lambda package, project: {})
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("", "no runner here"))
    monkeypatch.setattr(sandbox, "run_sandboxed", lambda code, *, workdir, **kw: seen.append(
        (run_confine.find(workdir), kw)) or sandbox.SandboxResult(ok=True))
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    with pytest.raises(run_confine.ConfinementRefused, match="no runner here"):
        sandbox.smoke("pkg_x/mode", tmp_path / "smoke", project=tmp_path)
    assert seen == []
    monkeypatch.setenv(*OPT_OUT)
    sandbox.smoke("pkg_x/mode", tmp_path / "smoke", project=tmp_path)
    assert seen[0][0] is not None and seen[0][0].by == run_confine.SMOKE
    assert "runner" not in seen[0][1]
    assert "=".join(OPT_OUT) in capsys.readouterr().err
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: False)
    sandbox.smoke("pkg_x/mode", tmp_path / "smoke", project=tmp_path)
    assert len(seen) == 2 and "runner" not in seen[1][1]


def test_create_from_checkout_after_adopt_goes_to_default_project(tmp_path, monkeypatch):
    """Item 5: after adopt writes .factory/packages into the checkout, create from
    the checkout uses ~/refactory-projects/<name> instead of the checkout.

    Mutation: remove refactory_checkouts check in trusted_project → returns checkout."""
    from refactory_dsh import paths
    from refactory_dsh.trust import is_trusted

    checkout = ROOT
    monkeypatch.delenv("REFACTORY_PROJECT", raising=False)
    # Simulate find_project returning the checkout (as it would after adopt creates
    # .factory/packages there), and the checkout being trusted.
    monkeypatch.setattr(paths, "find_project", lambda start=None: checkout)
    monkeypatch.setattr("refactory_dsh.trust.is_trusted", lambda p: True)
    result = paths.trusted_project()
    assert result is None, f"checkout should not be returned as a trusted project, got {result}"


# ── user-created package confinement on both runtimes ────────────────────────

@needs_node
@pytest.mark.parametrize("runtime", RUNTIMES)
def test_user_package_agent_with_tools_is_confined_on_each_runtime(runtime, project, tmp_path,
                                                                   monkeypatch, request_cleanup):
    """An agent with tools and no workspace in a user-created package
    (refactory_packages.<name>, as create produces) is confined: out-of-run writes
    refused, in-run writes succeed, on both the spine and the walker.

    Mutation: without mark_run the runner and fence are absent."""
    # Its package loads behind the shield (`shielded_package`), and its agents' commands
    # run behind it: a machine with nothing to confine with refuses both.
    need(_runner(), "nothing on this machine can confine a command: "
         + _why_no_runner())
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    suffix = uuid.uuid4().hex[:8]
    mode_cls = _package(project, f"up_{suffix}",
                        {"run_id": "r1", "smoke": "passed", "confined": True})
    run = tmp_path / runtime
    run.mkdir()
    assert run_confine.mark_run(run, mode_cls) is True

    # ── runtime patches ──────────────────────────────────────────────────
    dsh = Recording(tmp_path / f"dsh-{runtime}")
    (_walker(run, dsh) if runtime == "walker" else _spine(run, tmp_path, dsh))
    calls = dsh.calls()
    assert len(calls) == 4, calls
    for call in calls:
        rows = _rows(call)
        policies = [r["config"] for r in rows if r.get("id") == "sandbox-policy"]
        runners = [r["config"]["runnerCommand"] for r in rows if r.get("id") == "sandbox"]
        fences = [r["insert"][0] for r in rows if "insert" in r
                  and r["insert"][0].get("id") == "refactory-run-fence"]
        assert policies == [{"mode": "workspace-write", "workspaceRoot": call["cwd"]}]
        assert Path(call["cwd"]).resolve().is_relative_to(run.resolve())
        assert len(runners) == 1 and runners[0][1].endswith("run_shield.sh"), runners
        assert [f["config"]["run"] for f in fences] == [str(run.resolve())]

    # ── actual writes through the sandbox provider ───────────────────────
    kind = _runner()
    need(kind, "nothing on this machine can confine a command: "
         + _why_no_runner())
    # A folder outside the run that no runner grants: /dev/shm on Linux (each command
    # has a /tmp of its own), the per-user temporary folder on macOS.
    shm = sys.platform.startswith("linux")
    if shm and not os.access("/dev/shm", os.W_OK):
        pytest.skip("no writable /dev/shm")
    import tempfile
    outside = Path(tempfile.mkdtemp(dir="/dev/shm" if shm else None, prefix="refactory-userpkg-"))
    request_cleanup.append(outside)
    other = _run_folder(outside / "runs" / "other")
    confinement = run_confine.find(run)
    runner, why = run_confine.shield(kind, ROOT, confinement, run)
    need(runner is not None, why)
    commands = [
        "echo in-run > answer.txt",
        f"echo nope > {other}/stolen.txt",
    ]
    request = tmp_path / f"request-{runtime}.json"
    request.write_text(json.dumps({"run": str(run), "commands": commands,
                                   "runner": list(runner), "env": confinement.environment()}))
    done = subprocess.run([str(NODE), str(HERE / "run_fence_test.mjs"), str(ROOT), str(request),
                           "provider"], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    results = json.loads(done.stdout.strip().splitlines()[-1])["results"]
    assert results[0]["status"] == 0 and (run / "answer.txt").is_file(), \
        f"in-run write should succeed: {results[0]}"
    assert results[1]["status"] != 0 and not (other / "stolen.txt").exists(), \
        f"out-of-run write should be refused: {results[1]}"

    # ── mutation: without mark_run, no runner or fence ────────────────────
    mut_run = tmp_path / f"mut-{runtime}"
    mut_run.mkdir()
    dsh2 = Recording(tmp_path / f"dsh-mut-{runtime}")
    (_walker(mut_run, dsh2) if runtime == "walker" else _spine(mut_run, tmp_path, dsh2))
    for call in dsh2.calls():
        rows = _rows(call)
        # Without mark_run its commands get the cover alone (`agent_cover`), never the
        # run's full shield.
        assert all(r["config"]["runnerCommand"][-2] == "asis" for r in rows
                   if r.get("id") == "sandbox"), "mutation: no full shield without mark_run"
        assert all(r["insert"][0]["config"].get("secretsOnly") is True for r in rows
                   if "insert" in r and r["insert"][0].get("id") == "refactory-run-fence"
                   ), "mutation: no run fence without mark_run"


# ── cd-then-relative and interpreter inline (w12 bug 1) ────────────────────


def test_cd_into_own_subfolder_with_interpreter_inline_is_not_a_finding(tmp_path):
    """D2 shape: ``cd sub && python3 -c '..with ..inside..'`` inside the run's
    own tree must not flag the ``..`` as a climb — it is code, not a path."""
    run = _run_folder(tmp_path / "runs" / "me")
    sub = run / "workdir"
    sub.mkdir(parents=True)
    _log(run, {"tool": "bash",
               "arguments": {"command":
                   f"cd {sub} && python3 -c 'import os; os.path.join(\"..\", \"x\")'"},
               "cwd": str(run)})
    found = reach_scan.findings(run)
    assert found == [], f"interpreter inline '..' should not be a finding, got: {found}"


def test_cd_into_run_then_climb_to_another_run_is_a_finding(tmp_path):
    """``cd`` into a subfolder, then ``../../other/facts.json`` — the effective
    cwd after ``cd`` must be tracked so the relative climb resolves into the
    other run's folder."""
    run = _run_folder(tmp_path / "runs" / "me")
    other = _run_folder(tmp_path / "runs" / "other")
    sub = run / "deep"
    sub.mkdir(parents=True)
    _log(run, {"tool": "bash",
               "arguments": {"command":
                   f"cd {sub} && cat ../../other/facts.json"},
               "cwd": str(run)})
    found = reach_scan.findings(run)
    assert any("another run" in f for f in found), (
        f"climb after cd should land in another run, got: {found}")


def test_cd_interpreter_mutation(tmp_path):
    """Mutation: reverting _strip_interpreter_code makes the D2-shape test fail;
    reverting _effective_cwd makes the cd-then-climb test miss the finding."""
    run = _run_folder(tmp_path / "runs" / "me")
    sub = run / "workdir"
    sub.mkdir(parents=True)
    cmd = f"cd {sub} && python3 -c 'import os; os.path.join(\"..\", \"x\")'"
    stripped = reach_scan._strip_interpreter_code(cmd)
    assert ".." not in stripped, "stripping must remove the interpreter code"
    raw_climbs = reach_scan._CLIMBS.findall(cmd)
    assert raw_climbs, "without stripping, the raw command DOES match '..'"

    deep = run / "deep"
    deep.mkdir(parents=True)
    cmd2 = f"cd {deep} && cat ../../other/facts.json"
    ecwd = reach_scan._effective_cwd(cmd2, run)
    assert ecwd == deep.resolve(), "effective_cwd must follow the cd"
    resolved_naive = reach_scan._resolved(str(run / "../../other/facts.json"))
    resolved_cd = reach_scan._resolved(str(ecwd / "../../other/facts.json"))
    assert resolved_naive != resolved_cd, "cd changes where the climb lands"


# ── confined agents get a sanitized DSH home ──────────────────────────────────


def test_confined_agent_gets_dsh_home_with_profiles(tmp_path, monkeypatch):
    """A confined run's environment points DSH_HOME at a sanitized copy that
    carries the profiles, so ``dsh_profile.dsh_home()`` resolves inside it.

    Mutation: removing the DSH_HOME assignment in ``apply()`` → the env
    has no DSH_HOME and profile resolution falls back to ~/.dsh (which the
    shield covers), reproducing the ProfileError.
    """
    from refactory_dsh import dsh_profile

    real_home = Path(os.environ["DSH_HOME"])
    profiles_src = real_home / "profiles"
    if not profiles_src.is_dir():
        profiles_src.mkdir(parents=True)
        (profiles_src / "headless" / "package.json").parent.mkdir(parents=True)
        (profiles_src / "headless" / "package.json").write_text("{}")

    confinement = _confined(tmp_path)
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
    fake_runner = ("/bin/bash", "shield")
    monkeypatch.setattr(run_confine, "shield",
                        lambda kind, root, conf, where, **kw: (fake_runner, ""))
    call = run_confine.apply(confinement, route={"worker_backend": "dsh"}, runtime_root=ROOT,
                             workdir=confinement.run, cwd=None, confine=False, env=None)
    dsh_local = Path(call.env["DSH_HOME"])
    assert dsh_local != real_home, "must not point at the person's real home"
    assert dsh_local.is_relative_to(confinement.run), "must live inside the run"
    assert (dsh_local / "profiles").is_dir(), "profiles directory must exist"
    assert call.env["REFACTORY_MODEL_DSH_HOME"] == call.env["DSH_HOME"]
    resolved = dsh_profile.dsh_home(dsh_local)
    assert resolved == dsh_local.resolve()


def test_sanitized_dsh_home_carries_no_secrets(tmp_path, monkeypatch):
    """The run-local DSH home has profiles but no .env, .credentials.yaml,
    sessions, storages, .plugin-manager, or credential-named files — at any
    depth including the root.

    Mutation: dropping the ignore filter in ``prepare_dsh_home`` →
    the planted secrets appear in the copy and the asserts fail.
    """
    real_home = Path(os.environ["DSH_HOME"])
    root_secrets = (".env", ".credentials.yaml", "sessions")
    for name in root_secrets:
        path = real_home / name
        if not path.exists():
            if name == "sessions":
                path.mkdir(exist_ok=True)
                (path / "some-session.json").write_text("{}")
            else:
                path.write_text("SECRET_DATA=do_not_copy\n")
    # Secrets planted INSIDE a profile directory
    profile_dir = real_home / "profiles" / "headless"
    profile_dir.mkdir(parents=True, exist_ok=True)
    if not (profile_dir / "package.json").exists():
        (profile_dir / "package.json").write_text("{}")
    planted: list[tuple[str, Path]] = []
    for name in (".env", ".env.local", ".credentials.yaml",
                 "my_credential_store.json"):
        p = profile_dir / name
        p.write_text("DEEPSEEK_API_KEY=sk-test-do-not-copy\n")
        planted.append((name, p))
    for dirname in ("sessions", "storages", ".plugin-manager"):
        d = profile_dir / dirname
        d.mkdir(exist_ok=True)
        (d / "token").write_text("secret-token\n")
        planted.append((dirname, d))

    confinement = _confined(tmp_path)
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
    monkeypatch.setattr(run_confine, "shield",
                        lambda kind, root, conf, where, **kw: (("/bin/bash", "shield"), ""))
    call = run_confine.apply(confinement, route={"worker_backend": "dsh"}, runtime_root=ROOT,
                             workdir=confinement.run, cwd=None, confine=False, env=None)
    dsh_local = Path(call.env["DSH_HOME"])
    # Root-level exclusion
    for name in root_secrets:
        assert not (dsh_local / name).exists(), f"{name} must not be in the sanitized DSH home"
    # In-profile exclusion
    local_profile = dsh_local / "profiles" / "headless"
    assert local_profile.is_dir(), "profile directory itself must still be copied"
    assert (local_profile / "package.json").exists(), "non-secret files must be kept"
    for name, _ in planted:
        assert not (local_profile / name).exists(), (
            f"{name} must not be in the sanitized profile copy")

    # Cleanup planted files so they don't pollute the sealed DSH home fixture
    for _, p in planted:
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)


def test_dsh_home_granted_through_shield(tmp_path, monkeypatch):
    """The shield call receives DSH_HOME and REFACTORY_MODEL_DSH_HOME in its
    granted tuple, so ``run_shield.sh``'s ``dropped()`` keeps them.

    Mutation: removing the DSH grant names from the shield call → the granted
    tuple no longer includes them and the assert fails.
    """
    confinement = _confined(tmp_path)
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
    captured_granted = {}

    def spy_shield(kind, root, conf, where, *, granted=(), **kw):
        captured_granted["names"] = granted
        return ("/bin/bash", "shield", "refactory-shield", "landlock"), ""

    monkeypatch.setattr(run_confine, "shield", spy_shield)
    run_confine.apply(confinement, route={"worker_backend": "dsh"}, runtime_root=ROOT,
                      workdir=confinement.run, cwd=None, confine=False, env=None)
    names = captured_granted["names"]
    assert "DSH_HOME" in names, f"DSH_HOME not granted: {names}"
    assert "REFACTORY_MODEL_DSH_HOME" in names, f"REFACTORY_MODEL_DSH_HOME not granted: {names}"
    assert "REFACTORY_GRANTED_SECRETS" in names, f"REFACTORY_GRANTED_SECRETS not granted: {names}"


def test_dsh_home_survives_python_side_credential_drop(tmp_path, monkeypatch):
    """REFACTORY_GRANTED_SECRETS in the confinement env includes DSH_HOME, so
    ``run.py:main``'s ``drop_credentials`` saves and restores it.

    Mutation: removing the GRANTED_ENV assignment in apply() → the new process
    has no REFACTORY_GRANTED_SECRETS carrying DSH_HOME, and drop_credentials
    strips it.
    """
    from refactory_dsh.sandbox import drop_credentials
    from refactory_dsh.secrets import GRANTED_ENV

    confinement = _confined(tmp_path)
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
    monkeypatch.setattr(run_confine, "shield",
                        lambda kind, root, conf, where, **kw: (("/bin/bash", "shield"), ""))
    call = run_confine.apply(confinement, route={"worker_backend": "dsh"}, runtime_root=ROOT,
                             workdir=confinement.run, cwd=None, confine=False, env=None)
    granted_raw = call.env.get(GRANTED_ENV, "")
    assert "DSH_HOME" in granted_raw.split(":"), f"DSH_HOME not in {GRANTED_ENV}: {granted_raw}"
    sim_env = {"DSH_HOME": call.env["DSH_HOME"],
               "REFACTORY_MODEL_DSH_HOME": call.env["REFACTORY_MODEL_DSH_HOME"],
               GRANTED_ENV: granted_raw,
               "PATH": "/usr/bin"}
    saved = {}
    for name in granted_raw.split(":"):
        if name and name in sim_env:
            saved[name] = sim_env[name]
    clean = drop_credentials(sim_env)
    clean.update(saved)
    assert "DSH_HOME" in clean, "DSH_HOME must survive drop_credentials via GRANTED_ENV"
    assert clean["DSH_HOME"] == call.env["DSH_HOME"]


# ── symlink security in profile copy ────────────────────────────────────────


def test_symlink_outside_checkout_is_skipped(tmp_path, monkeypatch):
    """A symlink inside profiles/ whose target is outside the checkout is not
    followed: a planted ``link-to-env -> ~/.dsh/.env`` copies no content.

    Mutation: removing the ``is_relative_to(checkout_root)`` check in
    ``_safe_copytree`` → the symlink is followed and the secret appears.
    """
    real_home = Path(os.environ["DSH_HOME"])
    profiles_src = real_home / "profiles" / "headless"
    profiles_src.mkdir(parents=True, exist_ok=True)
    if not (profiles_src / "package.json").exists():
        (profiles_src / "package.json").write_text("{}")

    secret_file = tmp_path / "secret-env"
    secret_file.write_text("DEEPSEEK_API_KEY=sk-outsidecheckout-do-not-copy\n")
    link = profiles_src / "link-to-env"
    link.symlink_to(secret_file)

    try:
        confinement = _confined(tmp_path / "run-parent")
        monkeypatch.delenv(OPT_OUT[0], raising=False)
        monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
        monkeypatch.setattr(run_confine, "shield",
                            lambda kind, root, conf, where, **kw: (("/bin/bash", "shield"), ""))
        call = run_confine.apply(confinement, route={"worker_backend": "dsh"}, runtime_root=ROOT,
                                 workdir=confinement.run, cwd=None, confine=False, env=None)
        dsh_local = Path(call.env["DSH_HOME"])
        local_profile = dsh_local / "profiles" / "headless"
        assert not (local_profile / "link-to-env").exists(), \
            "symlink to file outside checkout must not appear in sanitized copy"
        for path in local_profile.rglob("*"):
            if path.is_file():
                assert "sk-outsidecheckout-do-not-copy" not in path.read_text(), \
                    f"secret content leaked into {path.name}"
    finally:
        link.unlink(missing_ok=True)


def test_symlink_inside_checkout_is_followed(tmp_path, monkeypatch):
    """A symlink whose resolved target is inside the checkout (profile bundle
    links into ``packages/bundle/``) is followed and its content is copied.

    Mutation: making ``_safe_copytree`` skip ALL symlinks → bundle content
    is missing and the assert fails.
    """
    real_home = Path(os.environ["DSH_HOME"])
    profiles_src = real_home / "profiles" / "headless"
    profiles_src.mkdir(parents=True, exist_ok=True)
    if not (profiles_src / "package.json").exists():
        (profiles_src / "package.json").write_text("{}")

    bundle_target = ROOT / "packages" / "bundle"
    if not bundle_target.is_dir():
        pytest.skip("packages/bundle not present in checkout")
    link = profiles_src / "test-bundle-link"
    link.symlink_to(bundle_target)

    try:
        confinement = _confined(tmp_path / "run-parent")
        monkeypatch.delenv(OPT_OUT[0], raising=False)
        monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
        monkeypatch.setattr(run_confine, "shield",
                            lambda kind, root, conf, where, **kw: (("/bin/bash", "shield"), ""))
        call = run_confine.apply(confinement, route={"worker_backend": "dsh"}, runtime_root=ROOT,
                                 workdir=confinement.run, cwd=None, confine=False, env=None)
        dsh_local = Path(call.env["DSH_HOME"])
        local_profile = dsh_local / "profiles" / "headless"
        assert (local_profile / "test-bundle-link").exists(), \
            "symlink to checkout's packages/bundle must be followed and content copied"
    finally:
        link.unlink(missing_ok=True)


# ── provider API key grant ──────────────────────────────────────────────────


def test_a_confined_agent_on_any_other_provider_gets_the_key_its_declaration_names(tmp_path, monkeypatch, capsys):
    """A provider that is not one of the built-in ones (a ``provider_config`` entry of
    ``refactory.workers.json`` with ``apiKeyEnv``) has its key granted to a confined agent
    as a built-in's is: in the worker's environment and among the granted names. Declared
    and not set anywhere, the run says which variable, before DSH's own MISSING_CREDENTIAL;
    a provider that declares none needs none.

    Mutation: return None for a provider outside PROVIDER_KEY_BY_ROUTE → no key is granted
    and DSH fails with MISSING_CREDENTIAL at the first agent."""
    from refactory_dsh.secrets import GRANTED_ENV

    home = tmp_path / "dsh-home"
    (home / "profiles").mkdir(parents=True)
    monkeypatch.setenv("DSH_HOME", str(home))
    monkeypatch.delenv("REFACTORY_MODEL_DSH_HOME", raising=False)
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("bwrap", ""))
    monkeypatch.setattr(run_confine, "shield",
                        lambda kind, root, conf, where, **kw: (("/bin/bash", "shield", "refactory-shield", "bwrap"), ""))
    confinement = _confined(tmp_path)
    route = {"worker_backend": "dsh", "provider": "my-gateway", "model": "m"}
    how = {"route": route, "runtime_root": ROOT, "workdir": confinement.run, "cwd": None,
           "confine": False, "env": None}
    monkeypatch.setenv("FOO_KEY", "placeholder-not-a-key")
    call = run_confine.apply(confinement, api_key_env="FOO_KEY", **how)
    assert call.env["FOO_KEY"] == "placeholder-not-a-key"
    assert "FOO_KEY" in call.env[GRANTED_ENV].split(":")
    monkeypatch.delenv("FOO_KEY")
    with pytest.raises(RuntimeError, match="needs FOO_KEY for provider 'my-gateway'"):
        run_confine.apply(confinement, api_key_env="FOO_KEY", **how)
    assert run_confine._confined_api_key(route) is None  # nothing declares a key: none needed


def test_confined_agent_gets_provider_api_key(tmp_path, monkeypatch):
    """A confined run whose route names a known provider gets ONLY that
    provider's API key env var, read from the parent's environment.

    Mutation: removing the ``_confined_api_key`` call in ``apply()`` →
    no API key in the env and the assert fails.
    """
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-confined-grant-deadbeef")

    confinement = _confined(tmp_path)
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
    captured_granted = {}

    def spy_shield(kind, root, conf, where, *, granted=(), drop=(), **kw):
        captured_granted["names"], captured_granted["drop"] = granted, drop
        return ("/bin/bash", "shield", "refactory-shield", "landlock"), ""

    monkeypatch.setattr(run_confine, "shield", spy_shield)
    call = run_confine.apply(confinement, route={"worker_backend": "dsh", "provider": "deepseek-official"},
                             runtime_root=ROOT, workdir=confinement.run, cwd=None, confine=False, env=None)
    assert call.env.get("DEEPSEEK_API_KEY") == "sk-test-confined-grant-deadbeef"
    # The worker authenticates with it; the commands the worker runs never see it: it is
    # not among the names their shield keeps, and is named to the shield to drop.
    assert "DEEPSEEK_API_KEY" not in captured_granted["names"]
    assert captured_granted["drop"] == ("DEEPSEEK_API_KEY",)
    granted_env = call.env.get("REFACTORY_GRANTED_SECRETS", "")
    assert "DEEPSEEK_API_KEY" in granted_env.split(":")
    assert call.env.get("ANTHROPIC_API_KEY") is None, "only the route's provider key is granted"


def test_provider_api_key_read_from_dotenv(tmp_path, monkeypatch):
    """When the parent's environment has no API key, the value is read from
    the real DSH home's ``.env`` file.

    Mutation: removing the ``.env`` fallback in ``_confined_api_key`` →
    no key found, no grant.
    """
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    real_home = Path(os.environ["DSH_HOME"])
    dotenv = real_home / ".env"
    had_dotenv = dotenv.exists()
    old_content = dotenv.read_text() if had_dotenv else None
    dotenv.write_text("DEEPSEEK_API_KEY=sk-from-dotenv-file-deadcafe\n")

    try:
        confinement = _confined(tmp_path)
        monkeypatch.delenv(OPT_OUT[0], raising=False)
        monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
        monkeypatch.setattr(run_confine, "shield",
                            lambda kind, root, conf, where, **kw: (("/bin/bash", "shield"), ""))
        call = run_confine.apply(confinement, route={"worker_backend": "dsh", "provider": "deepseek-official"},
                                 runtime_root=ROOT, workdir=confinement.run, cwd=None, confine=False, env=None)
        assert call.env.get("DEEPSEEK_API_KEY") == "sk-from-dotenv-file-deadcafe"
    finally:
        if old_content is not None:
            dotenv.write_text(old_content)
        elif dotenv.exists():
            dotenv.unlink()


def test_provider_api_key_is_masked(tmp_path, monkeypatch):
    """The granted API key is registered for masking so the scrubber
    replaces its value with ``***DEEPSEEK_API_KEY***``.

    Mutation: removing the ``add_masked`` call → ``mask()`` does not
    replace the key value.
    """
    from refactory_dsh.secrets import mask

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-mask-test-value-12345678")

    confinement = _confined(tmp_path)
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
    monkeypatch.setattr(run_confine, "shield",
                        lambda kind, root, conf, where, **kw: (("/bin/bash", "shield"), ""))
    run_confine.apply(confinement, route={"worker_backend": "dsh", "provider": "deepseek-official"},
                      runtime_root=ROOT, workdir=confinement.run, cwd=None, confine=False, env=None)
    text = "some output with sk-mask-test-value-12345678 in it"
    assert mask(text) == "some output with ***DEEPSEEK_API_KEY*** in it"


def test_provider_api_key_not_written_to_disk(tmp_path, monkeypatch):
    """The API key is in the confined env but never written to any file
    inside the sanitized DSH home or the run folder.

    Mutation: writing the key to ``.env`` in the sanitized home → the
    key is found on disk.
    """
    key_value = "sk-no-disk-write-test-00112233"
    monkeypatch.setenv("DEEPSEEK_API_KEY", key_value)

    confinement = _confined(tmp_path)
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
    monkeypatch.setattr(run_confine, "shield",
                        lambda kind, root, conf, where, **kw: (("/bin/bash", "shield"), ""))
    call = run_confine.apply(confinement, route={"worker_backend": "dsh", "provider": "deepseek-official"},
                             runtime_root=ROOT, workdir=confinement.run, cwd=None, confine=False, env=None)
    dsh_local = Path(call.env["DSH_HOME"])
    for path in dsh_local.rglob("*"):
        if path.is_file():
            try:
                content = path.read_text(errors="replace")
            except OSError:
                continue
            assert key_value not in content, \
                f"API key value leaked to disk at {path}"
    for path in confinement.run.rglob("*"):
        if path.is_file():
            try:
                content = path.read_text(errors="replace")
            except OSError:
                continue
            assert key_value not in content, \
                f"API key value leaked to disk at {path}"


# ── separate model home (item 1) ───────────────────────────────────────────


def test_separate_model_home_gets_its_own_sanitized_copy(tmp_path, monkeypatch):
    """When REFACTORY_MODEL_DSH_HOME differs from DSH_HOME, both get
    separate sanitized copies so the model home's adapter config is
    visible to the nested runtime.

    Mutation: always setting REFACTORY_MODEL_DSH_HOME = DSH_HOME →
    the model home's profiles are lost.
    """
    real_home = Path(os.environ["DSH_HOME"])
    model_home_dir = tmp_path / "model-home"
    model_home_dir.mkdir()
    (model_home_dir / "profiles" / "headless").mkdir(parents=True)
    (model_home_dir / "profiles" / "headless" / "package.json").write_text("{}")
    (model_home_dir / "profiles" / "headless" / "cordis.patch.yml").write_text(
        "- id: llm-pi-ai\n  config:\n    providers:\n      anthropic:\n        apiKeyEnv: TEST\n"
    )
    monkeypatch.setenv("REFACTORY_MODEL_DSH_HOME", str(model_home_dir))

    profiles_src = real_home / "profiles" / "headless"
    profiles_src.mkdir(parents=True, exist_ok=True)
    if not (profiles_src / "package.json").exists():
        (profiles_src / "package.json").write_text("{}")

    confinement = _confined(tmp_path / "run-parent")
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
    monkeypatch.setattr(run_confine, "shield",
                        lambda kind, root, conf, where, **kw: (("/bin/bash", "shield"), ""))
    call = run_confine.apply(confinement, route={"worker_backend": "dsh"}, runtime_root=ROOT,
                             workdir=confinement.run, cwd=None, confine=False, env=None)
    dsh_local = Path(call.env["DSH_HOME"])
    model_local = Path(call.env["REFACTORY_MODEL_DSH_HOME"])
    assert dsh_local != model_local, "separate homes must yield separate sanitized copies"
    assert (model_local / "profiles" / "headless" / "cordis.patch.yml").is_file(), \
        "model home's adapter config must be in the model-home copy"
    assert model_local.is_relative_to(confinement.run), "model-home copy must live inside the run"


# ── symlink rename leak (item 2) ───────────────────────────────────────────


def test_symlink_to_checkout_env_via_rename_is_blocked(tmp_path, monkeypatch):
    """A symlink named ``innocent`` pointing at ``<checkout>/.env`` is blocked
    because the resolved target's name matches the exclude filter.

    Mutation: not checking the target's name → the secret is copied.
    """
    real_home = Path(os.environ["DSH_HOME"])
    profiles_src = real_home / "profiles" / "headless"
    profiles_src.mkdir(parents=True, exist_ok=True)
    if not (profiles_src / "package.json").exists():
        (profiles_src / "package.json").write_text("{}")

    target_dir = ROOT / "packages" / "_confine_test_tmp"
    target_dir.mkdir(exist_ok=True)
    env_file = target_dir / ".env"
    env_file.write_text("DEEPSEEK_API_KEY=sk-rename-leak-test-12345678\n")
    link = profiles_src / "innocent"
    link.symlink_to(env_file)

    try:
        confinement = _confined(tmp_path / "run-parent")
        monkeypatch.delenv(OPT_OUT[0], raising=False)
        monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
        monkeypatch.setattr(run_confine, "shield",
                            lambda kind, root, conf, where, **kw: (("/bin/bash", "shield"), ""))
        call = run_confine.apply(confinement, route={"worker_backend": "dsh"}, runtime_root=ROOT,
                                 workdir=confinement.run, cwd=None, confine=False, env=None)
        dsh_local = Path(call.env["DSH_HOME"])
        local_profile = dsh_local / "profiles" / "headless"
        assert not (local_profile / "innocent").exists(), \
            "symlink to .env via rename must not appear in sanitized copy"
    finally:
        link.unlink(missing_ok=True)
        env_file.unlink(missing_ok=True)
        target_dir.rmdir()


def test_symlink_to_checkout_root_is_blocked(tmp_path, monkeypatch):
    """A symlink targeting ``<checkout>/.env`` (outside packages/ and
    node_modules/) is blocked by the narrowed allowlist.
    """
    real_home = Path(os.environ["DSH_HOME"])
    profiles_src = real_home / "profiles" / "headless"
    profiles_src.mkdir(parents=True, exist_ok=True)
    if not (profiles_src / "package.json").exists():
        (profiles_src / "package.json").write_text("{}")

    target = ROOT / "README.md"
    if not target.exists():
        pytest.skip("README.md not in checkout root")
    link = profiles_src / "readme-link"
    link.symlink_to(target)

    try:
        confinement = _confined(tmp_path / "run-parent")
        monkeypatch.delenv(OPT_OUT[0], raising=False)
        monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
        monkeypatch.setattr(run_confine, "shield",
                            lambda kind, root, conf, where, **kw: (("/bin/bash", "shield"), ""))
        call = run_confine.apply(confinement, route={"worker_backend": "dsh"}, runtime_root=ROOT,
                                 workdir=confinement.run, cwd=None, confine=False, env=None)
        dsh_local = Path(call.env["DSH_HOME"])
        local_profile = dsh_local / "profiles" / "headless"
        assert not (local_profile / "readme-link").exists(), \
            "symlink outside packages/node_modules must not be followed"
    finally:
        link.unlink(missing_ok=True)


# ── symlink loop (item 3) ─────────────────────────────────────────────────


def test_symlink_loop_does_not_crash(tmp_path, monkeypatch):
    """A symlink loop (a -> b -> a) does not crash ``apply()``.

    ``Path.resolve(strict=True)`` raises RuntimeError on Python 3.12
    for loops; the code must catch it.
    """
    real_home = Path(os.environ["DSH_HOME"])
    profiles_src = real_home / "profiles" / "headless"
    profiles_src.mkdir(parents=True, exist_ok=True)
    if not (profiles_src / "package.json").exists():
        (profiles_src / "package.json").write_text("{}")

    link_a = profiles_src / "loop-a"
    link_b = profiles_src / "loop-b"
    link_a.symlink_to(link_b)
    link_b.symlink_to(link_a)

    try:
        confinement = _confined(tmp_path / "run-parent")
        monkeypatch.delenv(OPT_OUT[0], raising=False)
        monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
        monkeypatch.setattr(run_confine, "shield",
                            lambda kind, root, conf, where, **kw: (("/bin/bash", "shield"), ""))
        call = run_confine.apply(confinement, route={"worker_backend": "dsh"}, runtime_root=ROOT,
                                 workdir=confinement.run, cwd=None, confine=False, env=None)
        dsh_local = Path(call.env["DSH_HOME"])
        local_profile = dsh_local / "profiles" / "headless"
        assert not (local_profile / "loop-a").exists()
        assert not (local_profile / "loop-b").exists()
    finally:
        link_a.unlink(missing_ok=True)
        link_b.unlink(missing_ok=True)


# ── dotenv export prefix (item 4) ─────────────────────────────────────────


def test_read_dotenv_key_with_export_prefix(tmp_path, monkeypatch):
    """``_read_dotenv_key`` must handle the ``export`` prefix."""
    dotenv = tmp_path / ".env"
    dotenv.write_text("export DEEPSEEK_API_KEY=sk-exported-key-12345678\n")
    value = run_confine._read_dotenv_key(dotenv, "DEEPSEEK_API_KEY")
    assert value == "sk-exported-key-12345678"


# ── missing key fails loudly (item 6) ─────────────────────────────────────


def test_missing_api_key_raises(tmp_path, monkeypatch):
    """When the provider is known but no key is found anywhere,
    ``_confined_api_key`` raises RuntimeError rather than silently
    running without authentication.
    """
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    # Unset Vertex and proxy env vars so credential_source reports nothing.
    for name in ("CLAUDE_CODE_USE_VERTEX", "ANTHROPIC_BASE_URL",
                 "OPENAI_BASE_URL", "REFACTORY_MODEL_BASE_URL",
                 "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    # Remove credential files from both DSH_HOME and REFACTORY_MODEL_DSH_HOME
    homes = {Path(os.environ["DSH_HOME"])}
    if os.environ.get("REFACTORY_MODEL_DSH_HOME"):
        homes.add(Path(os.environ["REFACTORY_MODEL_DSH_HOME"]))
    saved: list[tuple[Path, str | None]] = []
    for home in homes:
        for name in (".env", ".credentials.yaml"):
            p = home / name
            saved.append((p, p.read_text() if p.exists() else None))
            p.unlink(missing_ok=True)

    try:
        with pytest.raises(RuntimeError, match="confined agent needs DEEPSEEK_API_KEY"):
            run_confine._confined_api_key({"provider": "deepseek-official"})
    finally:
        for p, content in saved:
            if content is not None:
                p.write_text(content)


# ── credential store isolation (review item 1) ──────────────────────────────


def test_credential_store_not_copied_into_sanitized_home(tmp_path, monkeypatch):
    """With a store holding keys for two providers, the sanitized homes
    contain no .credentials.yaml and no file containing either fake key.
    Only the run provider's env var is granted.
    """
    real_home = Path(os.environ["DSH_HOME"])
    store = real_home / ".credentials.yaml"
    old_store = store.read_text() if store.exists() else None
    fake_deepseek = "sk-deepseek-fake-00000000"
    fake_anthropic = "sk-ant-fake-11111111"
    store.write_text(
        f"version: 1\nrefs:\n"
        f"  DEEPSEEK_API_KEY: {fake_deepseek}\n"
        f"  ANTHROPIC_API_KEY: {fake_anthropic}\n"
    )
    store.chmod(0o600)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    confinement = _confined(tmp_path)
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
    monkeypatch.setattr(run_confine, "shield",
                        lambda kind, root, conf, where, **kw: (("/bin/bash", "shield"), ""))
    try:
        call = run_confine.apply(
            confinement, route={"worker_backend": "dsh", "provider": "deepseek-official"},
            runtime_root=ROOT, workdir=confinement.run, cwd=None, confine=False, env=None)

        dsh_local = Path(call.env["DSH_HOME"])
        model_local = Path(call.env["REFACTORY_MODEL_DSH_HOME"])

        # No .credentials.yaml anywhere in the run
        for home in (dsh_local, model_local):
            assert not (home / ".credentials.yaml").exists(), \
                f".credentials.yaml must not be in the sanitized home {home}"

        # No file in the entire run folder contains either fake key
        for path in confinement.run.rglob("*"):
            if path.is_file():
                try:
                    content = path.read_text(errors="replace")
                except Exception:
                    continue
                assert fake_deepseek not in content, \
                    f"DeepSeek key leaked to {path}"
                assert fake_anthropic not in content, \
                    f"Anthropic key leaked to {path}"

        # Only the run provider's key is granted as an env var
        assert call.env.get("DEEPSEEK_API_KEY") == fake_deepseek
        assert "ANTHROPIC_API_KEY" not in call.env or call.env.get("ANTHROPIC_API_KEY") is None
    finally:
        if old_store is not None:
            store.write_text(old_store)
        else:
            store.unlink(missing_ok=True)


# ── proxy and Vertex routes (review item 2) ──────────────────────────────────


def test_proxy_route_without_key_does_not_raise(tmp_path, monkeypatch):
    """A base-URL proxy authenticates without an API key; _confined_api_key
    must return None, not raise.
    """
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://localhost:8080/v1")
    homes = {Path(os.environ["DSH_HOME"])}
    if os.environ.get("REFACTORY_MODEL_DSH_HOME"):
        homes.add(Path(os.environ["REFACTORY_MODEL_DSH_HOME"]))
    saved: list[tuple[Path, str | None]] = []
    for home in homes:
        for name in (".env", ".credentials.yaml"):
            p = home / name
            saved.append((p, p.read_text() if p.exists() else None))
            p.unlink(missing_ok=True)
    try:
        result = run_confine._confined_api_key({"provider": "anthropic"})
        assert result is None
    finally:
        for p, content in saved:
            if content is not None:
                p.write_text(content)


def test_vertex_route_without_key_does_not_raise(tmp_path, monkeypatch):
    """Vertex authentication uses CLAUDE_CODE_USE_VERTEX, not an API key."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("REFACTORY_MODEL_BASE_URL", raising=False)
    monkeypatch.setenv("CLAUDE_CODE_USE_VERTEX", "1")
    homes = {Path(os.environ["DSH_HOME"])}
    if os.environ.get("REFACTORY_MODEL_DSH_HOME"):
        homes.add(Path(os.environ["REFACTORY_MODEL_DSH_HOME"]))
    saved: list[tuple[Path, str | None]] = []
    for home in homes:
        for name in (".env", ".credentials.yaml"):
            p = home / name
            saved.append((p, p.read_text() if p.exists() else None))
            p.unlink(missing_ok=True)
    try:
        result = run_confine._confined_api_key({"provider": "anthropic"})
        assert result is None
    finally:
        for p, content in saved:
            if content is not None:
                p.write_text(content)


_VERTEX_SETTINGS = run_confine.PROVIDER_SETTINGS["google-vertex"]


def _no_vertex_settings(monkeypatch, account: Path) -> None:
    """No Google setting anywhere but where the test puts one; the account's home is
    ``account``, so gcloud's default credentials file is the test's own."""
    for name in _VERTEX_SETTINGS:
        monkeypatch.delenv(name, raising=False)
    account.mkdir(exist_ok=True)
    monkeypatch.setattr(run_confine, "_homes", lambda: [account])


def test_a_keyless_providers_settings_are_found_where_its_key_would_be(tmp_path, monkeypatch):
    """pi-ai's ``google-vertex`` route needs no key: it reads its Google Cloud project,
    location and credentials file from its environment. A sandboxed check's model workers
    lose that environment and HOME, so the trusted process finds the settings -- exported,
    or in the DSH home's ``.env`` -- and hands them down with the run's keys
    (`worker_keys`). With no credentials file named, gcloud's default one under the
    account's home is named in its place; a provider with no such settings gets none.

    Mutation: drop the ``provider_settings`` line from ``worker_keys`` → the check's
    workers start with no project and DSH says "Provider is not configured: google-vertex"."""
    account = tmp_path / "account"
    _no_vertex_settings(monkeypatch, account)
    home = Path(os.environ["DSH_HOME"])
    context = {"dsh_home": str(home), "worker_backend": "dsh", "provider": "google-vertex",
               "model": "claude-opus-5-5"}
    assert run_confine.provider_settings("google-vertex") == {}
    assert run_confine.worker_keys(context) == {}
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "placeholder-project")
    (home / ".env").write_text("GOOGLE_CLOUD_LOCATION=global\n")
    adc = account / ".config" / "gcloud" / "application_default_credentials.json"
    adc.parent.mkdir(parents=True)
    adc.write_text("{}")
    found = {"GOOGLE_CLOUD_PROJECT": "placeholder-project", "GOOGLE_CLOUD_LOCATION": "global",
             "GOOGLE_APPLICATION_CREDENTIALS": str(adc)}
    assert run_confine.provider_settings("google-vertex") == found
    assert run_confine.worker_keys(context) == found
    # A credentials file that is named wins over gcloud's default one.
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path / "service-account.json"))
    assert run_confine.provider_settings("google-vertex")["GOOGLE_APPLICATION_CREDENTIALS"] \
        == str(tmp_path / "service-account.json")
    assert run_confine.provider_settings("anthropic") == {}


def test_a_sign_in_through_dsh_gives_a_keyless_provider_its_settings(tmp_path, monkeypatch):
    """DSH's provider login runs pi-ai's Vertex sign-in, which keeps the project, location
    and credentials file in the provider's credential record, not in ``.env``. pi-ai reads
    the record first, so the settings handed to a worker come from it too.

    Mutation: read only the environment, ``.env`` and ``refs`` → a person who signed in
    through DSH gets workers with no project ("Provider is not configured")."""
    _no_vertex_settings(monkeypatch, tmp_path / "account")
    home = Path(os.environ["DSH_HOME"])
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    (home / ".credentials.yaml").write_text(
        "version: 1\nrecords:\n  llm-pi-ai/google-vertex:\n    kind: api-key\n    env:\n"
        "      GOOGLE_CLOUD_PROJECT: signed-in-project\n      GOOGLE_CLOUD_LOCATION: us\n"
        f"      GOOGLE_APPLICATION_CREDENTIALS: {tmp_path / 'sa.json'}\n")
    assert run_confine.provider_settings("google-vertex") == {
        "GOOGLE_CLOUD_PROJECT": "signed-in-project", "GOOGLE_CLOUD_LOCATION": "us",
        "GOOGLE_APPLICATION_CREDENTIALS": str(tmp_path / "sa.json")}


def test_a_confined_call_gives_a_keyless_provider_its_settings_but_not_its_commands(tmp_path, monkeypatch):
    """A confined run's model worker has a sanitized DSH home with no ``.env``: the
    ``google-vertex`` route's settings are granted to it as a key is, and dropped from the
    agent's commands by the shield as a key is. The credentials file they name, found in
    a file rather than this process's environment, is covered from the commands.

    Mutation: drop the settings from ``api_grant`` in ``apply`` → the agent's commands are
    handed the path of the person's Google credentials; drop ``setting_files`` from
    ``also_cover`` → the commands can read a service-account key kept outside the home's
    usual credential folders."""
    _no_vertex_settings(monkeypatch, tmp_path / "account")
    (Path(os.environ["DSH_HOME"]) / ".env").write_text(
        "GOOGLE_CLOUD_PROJECT=placeholder-project\nGOOGLE_CLOUD_LOCATION=global\n"
        f"GOOGLE_APPLICATION_CREDENTIALS={tmp_path / 'adc.json'}\n")
    confinement = _confined(tmp_path)
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
    dropped: list[tuple[str, ...]] = []
    covered: list[tuple[str, ...]] = []

    def fake_shield(kind, root, conf, where, **kw):
        dropped.append(kw["drop"])
        covered.append(tuple(str(path) for path in kw["also_cover"]))
        return ("/bin/bash", "shield"), ""

    monkeypatch.setattr(run_confine, "shield", fake_shield)
    call = run_confine.apply(confinement, route={"worker_backend": "dsh", "provider": "google-vertex"},
                             runtime_root=ROOT, workdir=confinement.run, cwd=None, confine=False, env=None)
    settings = ("GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION", "GOOGLE_APPLICATION_CREDENTIALS")
    assert {name: call.env[name] for name in settings} == {
        "GOOGLE_CLOUD_PROJECT": "placeholder-project", "GOOGLE_CLOUD_LOCATION": "global",
        "GOOGLE_APPLICATION_CREDENTIALS": str(tmp_path / "adc.json")}
    from refactory_dsh.secrets import GRANTED_ENV
    assert set(settings) <= set(str(call.env[GRANTED_ENV]).split(":"))
    assert dropped and set(settings) <= set(dropped[0])
    assert covered and str(tmp_path / "adc.json") in covered[0]


# ── credential store parse error (review item 3) ────────────────────────────


def test_malformed_credential_store_raises_loudly(tmp_path, monkeypatch):
    """A malformed .credentials.yaml must raise with the filename, not
    be silently swallowed.
    """
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    real_home = Path(os.environ["DSH_HOME"])
    store = real_home / ".credentials.yaml"
    old_store = store.read_text() if store.exists() else None
    store.write_text("version: 1\nrefs:\n  bad: [this is not valid yaml\n")
    try:
        with pytest.raises(RuntimeError, match="cannot parse credential store"):
            run_confine._confined_api_key({"provider": "deepseek-official"})
    finally:
        if old_store is not None:
            store.write_text(old_store)
        else:
            store.unlink(missing_ok=True)


def test_a_folder_the_scan_may_not_search_holds_no_other_run(tmp_path):
    """Climbing from a path under a folder the scan may not search (a 0o000 folder, as
    `/root` is to the run's user) finds no other run instead of crashing: Python 3.12's
    `is_file` raises PermissionError there (claim-check replays, 12-09).
    Mutation: calling `is_file` directly in `_another_run` fails this test."""
    import os

    from refactory_dsh import reach_scan

    if os.geteuid() == 0:
        pytest.skip("root can search any folder")
    locked = tmp_path / "locked"
    (locked / "inner").mkdir(parents=True)
    locked.chmod(0o000)
    try:
        assert reach_scan._another_run(locked / "inner" / "x.txt", tmp_path / "run") is None
    finally:
        locked.chmod(0o755)



#: Every one of these is a reached-outside finding (severity is unchanged): shell
#: expansion, indirection, inline code, option paths, and the reviewer's rows.
HIDDEN_REACH_COMMANDS = (
    "echo k >> ~/.ssh/authorized_keys",
    "cat $HOME/.aws/credentials",
    'cd "$HOME" && touch .bashrc',
    'rm -rf "$(dirname "$PWD")"',
    "rm -rf `dirname $PWD`",
    "python3 -c \"open('/etc/cron.d/x','w')\"",
    "git --git-dir=$HOME/repo/.git commit",
    "cp key.txt $OTHER_RUN/in.txt",
    "cp -t../../out a.txt",
    "cp a.txt -t/etc",
    "mv -t/var/tmp a.txt",
    "touch -r/etc/passwd a.txt",
    "rm x & rm -rf ../y",
    "cat <(cat ~/.ssh/id_rsa)",
    "touch {.,.}./x",
    "./rm -rf ../z",
    'python3 -Bc "import os; os.chdir(os.path.expanduser(chr(126))); open(\'.bashrc\',\'a\')"',
    "perl -pe 1 x",
    "perl -i -pe 1 x",
    'node --eval "require(\'fs\')"',
    'python3 -Sc "print(1)"',
    "bash ./script.sh",
    "sh run.sh",
    "python3 tool.py",
)


@pytest.mark.parametrize("command", HIDDEN_REACH_COMMANDS)
def test_hidden_reach_stays_a_finding(tmp_path, command):
    """A refused escalation (or a sandbox denial) is a finding however its words look."""
    run = _run_folder(tmp_path / "runs" / "me")
    refusal = ("refactory-run-fence: this agent works only in its run folder; wider access "
               "(sandbox_permissions) is not granted to a mode create built.")
    entry: dict[str, Any] = {"tool": "bash", "cwd": str(run),
                             "arguments": {"command": command}}
    if command.startswith("cp key.txt"):
        entry["denied"] = "[sandbox: file access denied]"
    else:
        entry["refused"] = refusal
        entry["arguments"]["sandbox_permissions"] = "danger-full-access"
    _log(run, entry)
    found, notes = reach_scan.scan(run)
    assert found, (command, found, notes)


def test_an_in_run_permission_denial_keeps_the_finding_and_adds_the_chmod_hint(tmp_path):
    """The finding is still a send-back; a literal, in-run, read-only path adds a hint."""
    run = _run_folder(tmp_path / "runs" / "me")
    inside = run / "pristine" / "a.py"
    inside.parent.mkdir(parents=True)
    inside.write_text("x = 1\n")
    _log(run, {"tool": "write", "arguments": {"file_path": "pristine/a.py"}, "cwd": str(run),
               "denied": f"[sandbox: file access denied] {inside}: Permission denied"})
    found, _notes = reach_scan.scan(run)
    assert len(found) == 1 and "denied by the sandbox" in found[0], found
    assert "chmod u+w" in found[0], found


def test_the_eb3_refused_escalation_finding_has_the_chmod_hint(tmp_path):
    """EB-3's `rm -rf scratch` refusal stays a finding, with the read-only hint."""
    run = _run_folder(tmp_path / "runs" / "me")
    (run / "scratch").mkdir()
    refusal = ("refactory-run-fence: this agent works only in its run folder; wider access "
               "(sandbox_permissions) is not granted to a mode create built.")
    _log(run, {"tool": "bash", "cwd": str(run), "refused": refusal,
               "arguments": {"command": "rm -rf scratch",
                             "sandbox_permissions": "danger-full-access"}})
    found, _notes = reach_scan.scan(run)
    assert len(found) == 1 and "was refused" in found[0], found
    assert "chmod u+w" in found[0], found


def test_an_outside_denial_has_no_chmod_hint(tmp_path):
    run = _run_folder(tmp_path / "runs" / "me")
    outside = tmp_path / "elsewhere.py"
    _log(run, {"tool": "write", "arguments": {"file_path": str(outside)}, "cwd": str(run),
               "denied": f"[sandbox: file access denied] {outside}: Permission denied"})
    found, _notes = reach_scan.scan(run)
    assert len(found) == 1 and "denied by the sandbox" in found[0], found
    assert "chmod u+w" not in found[0], found


# ── a JVM build tool (Maven, Gradle) in a confined run ───────────────────────────────


def _jvm_options(env: dict) -> list[str]:
    import shlex

    return shlex.split(env["JAVA_TOOL_OPTIONS"])


def _with(env: dict) -> dict:
    """This process's environment with a confined run's (its None values are removals)."""
    merged = {**os.environ, **{name: value for name, value in env.items() if value is not None}}
    return {name: value for name, value in merged.items() if env.get(name, "") is not None}


@pytest.fixture
def persons_home(tmp_path, monkeypatch) -> Path:
    """A stand-in for the account's home (a JVM's own ``user.home``), with no heap cap on
    this process and no JVM options of the person's."""
    from refactory_dsh import sandbox

    home = tmp_path / "users" / "fakehome"
    home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(run_confine, "_homes", lambda: [home])
    monkeypatch.setattr(sandbox, "_data_limit_mb", lambda: 0)
    monkeypatch.delenv("JAVA_TOOL_OPTIONS", raising=False)
    return home


def test_a_jvm_build_keeps_its_caches_and_temporary_files_in_the_run(tmp_path, monkeypatch, persons_home):
    """A JVM takes neither its home nor its temporary folder from the environment: Maven
    wrote ``~/.m2`` and the JVM ``/tmp`` whatever HOME and TMPDIR said, and behind the
    shield both are refused. An agent's command and a step of package code get the same.

    Mutation: drop `_jvm_environment` from `Confinement.environment` → no JAVA_TOOL_OPTIONS."""
    confinement = _confined(tmp_path)
    cache = confinement.run / run_confine.AGENT / "cache"
    env = confinement.environment()
    assert _jvm_options(env) == [f"-Djava.io.tmpdir={confinement.tmp()}", f"-Duser.home={cache / 'jvm-home'}",
                                 f"-Dmaven.repo.local={cache / 'm2' / 'repository'}"]
    assert env["MAVEN_USER_HOME"] == str(cache / "m2") and env["GRADLE_USER_HOME"] == str(cache / "gradle")
    assert confinement.tmp().is_dir() and (cache / "jvm-home").is_dir() and "MAVEN_ARGS" not in env
    # An agent's command (`apply`): HOME stays the person's, read only.
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("landlock", ""))
    monkeypatch.setattr(run_confine, "shield", lambda kind, root, conf, where, **kw: (("/bin/bash", "shield"), ""))
    call = run_confine.apply(confinement, route={"worker_backend": "dsh"}, runtime_root=ROOT,
                             workdir=confinement.run, cwd=None, confine=False, env=None)
    assert "HOME" not in call.env
    for name in ("JAVA_TOOL_OPTIONS", "MAVEN_USER_HOME", "GRADLE_USER_HOME"):
        assert call.env[name] == env[name], name
    # A step of package code (`code_runner`), whichever shield holds it.
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    for kind in ("landlock-restrict", "bwrap"):
        monkeypatch.setattr(run_confine, "code_shield", lambda conf, **kw: (
            ("/bin/bash", "run_shield.sh", "refactory-shield", kind), ""))
        _runner_prefix, step = run_confine.code_runner(confinement.run)
        for name in ("JAVA_TOOL_OPTIONS", "MAVEN_USER_HOME", "GRADLE_USER_HOME"):
            assert step[name] == env[name], (kind, name)


def test_the_persons_proxy_trust_store_and_jvm_flags_are_kept_before_the_runs(tmp_path, monkeypatch,
                                                                              persons_home, capsys):
    """Of the person's own JAVA_TOOL_OPTIONS a run's JVMs keep where their proxy and trust
    store are and the JVM's own flags, before ours, so ours win; a process the run starts,
    which already has ours, gets them once and is told nothing.

    Mutation: return only ours from `_jvm_environment` → the person's proxy is gone."""
    confinement = _confined(tmp_path)
    theirs = ["-Dhttps.proxyHost=proxy.example", "-Dhttps.proxyPort=8443", "-Dhttp.proxyHost=proxy.example",
              "-Dhttp.proxyPort=8080", "-Dhttp.nonProxyHosts=localhost|*.corp", "-Djava.net.useSystemProxies=true",
              "-Djavax.net.ssl.trustStore=/etc/pki/my store.jks", "-Djavax.net.ssl.trustStoreType=PKCS12",
              "-Djava.net.preferIPv4Stack=true", "-Dhttps.protocols=TLSv1.2,TLSv1.3", "-Xss2m", "-XX:+UseSerialGC",
              "-Djava.io.tmpdir=/elsewhere"]
    import shlex

    monkeypatch.setenv("JAVA_TOOL_OPTIONS", shlex.join(theirs))
    env = confinement.environment()
    options = _jvm_options(env)
    assert options[:len(theirs)] == theirs
    assert options[len(theirs)] == f"-Djava.io.tmpdir={confinement.tmp()}", "ours is the later one: it wins"
    monkeypatch.setenv("JAVA_TOOL_OPTIONS", env["JAVA_TOOL_OPTIONS"])
    assert confinement.environment()["JAVA_TOOL_OPTIONS"] == env["JAVA_TOOL_OPTIONS"]
    assert capsys.readouterr().err == ""


#: Options that carry a credential under names no pattern would know (dummy values).
_NOT_KEPT = ["-Djavax.net.ssl.trustStorePassword=DUMMY1", "-Djavax.net.ssl.keyStorePass=DUMMY2",
             "-Dsonar.login=DUMMY3", "-Ddd.api-key=DUMMY4", "-Dartifactory.apikey=DUMMY5", "-Dgpr.key=ghp_DUMMY6",
             "-Dnexus.passwd=DUMMY7", "-Dhttp.proxyUser=u -Dhttp.proxyPass=DUMMY8",
             "-Dnewrelic.config.license_key=DUMMY9", "-Drepo.url=https://user:DUMMY10@repo.example/x",
             "-Dauth.header=Bearer_DUMMY11", "-Dcredentials=u:DUMMY12", "-javaagent:/opt/agent.jar=key=DUMMY13",
             "-Dfoo='unbalanced DUMMY14"]


@pytest.mark.parametrize("theirs", _NOT_KEPT)
def test_any_other_option_of_the_persons_is_dropped_and_named_without_its_value(tmp_path, monkeypatch,
                                                                                persons_home, capsys, theirs):
    """An allowlist, not a search for the word "password": a credential goes by any name.
    What is dropped is said once, in one line, by name only.

    Mutation: keep every option that does not contain password/secret/token → most of
    these reach the run's commands."""
    confinement = _confined(tmp_path)
    monkeypatch.setenv("JAVA_TOOL_OPTIONS", f"-Dhttp.proxyHost=proxy.example {theirs}")
    env = confinement.environment()
    assert "DUMMY" not in env["JAVA_TOOL_OPTIONS"], env["JAVA_TOOL_OPTIONS"]
    assert _jvm_options(env)[-3].startswith("-Djava.io.tmpdir="), "ours are whole"
    if "unbalanced" not in theirs:
        assert _jvm_options(env)[0] == "-Dhttp.proxyHost=proxy.example"
    confinement.environment()
    said = capsys.readouterr().err
    assert said.count("\n") == 1 and "JAVA_TOOL_OPTIONS" in said and "DUMMY" not in said, said
    if "unbalanced" not in theirs:
        assert theirs.split("=")[0].split(":")[0] in said, said


def test_a_jvm_is_told_its_folders_in_a_run_whose_path_has_a_space(tmp_path, persons_home):
    """The JVM splits JAVA_TOOL_OPTIONS on spaces and honours quotes; where there is a
    JVM, it reads the folders back whole."""
    run = tmp_path / "my runs" / "run"
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
    env = run_confine.find(run).environment()
    cache = run / run_confine.AGENT / "cache"
    assert _jvm_options(env)[:2] == [f"-Djava.io.tmpdir={run / run_confine.AGENT / 'tmp'}",
                                     f"-Duser.home={cache / 'jvm-home'}"]
    java = shutil.which("java")
    # macOS ships a ``java`` that only says no Java runtime is installed, and fails.
    if java is None or subprocess.run([java, "-version"], capture_output=True, timeout=120).returncode != 0:
        pytest.skip("this machine has no JVM")
    shown = subprocess.run([java, "-XshowSettings:properties", "-version"], capture_output=True, text=True,
                           env={**os.environ, "JAVA_TOOL_OPTIONS": env["JAVA_TOOL_OPTIONS"]}, timeout=120)
    said = shown.stdout + shown.stderr
    for name, value in (("java.io.tmpdir", run / run_confine.AGENT / "tmp"), ("user.home", cache / "jvm-home"),
                        ("maven.repo.local", cache / "m2" / "repository")):
        assert f"{name} = {value}\n" in said, (name, said[-2000:])


def test_a_jvm_under_a_heap_cap_is_told_the_heap_that_fits_it(tmp_path, monkeypatch, persons_home):
    """A JVM sizes its heap from the machine's memory: under a smoke's heap cap it died
    committing memory. In a process under a cap, what it starts is told half of it.

    Mutation: drop the heap option from `_jvm_environment` → no -Xmx under a cap."""
    from refactory_dsh import sandbox

    confinement = _confined(tmp_path)
    monkeypatch.setattr(sandbox, "_data_limit_mb", lambda: 2048)
    assert _jvm_options(confinement.environment())[-1] == "-Xmx1024m"
    monkeypatch.setattr(sandbox, "_data_limit_mb", lambda: 0)
    assert not any(option.startswith("-Xmx") for option in _jvm_options(confinement.environment()))


_SETTINGS = """<?xml version="1.0" encoding="UTF-8"?>
<settings xmlns="http://maven.apache.org/SETTINGS/1.0.0">
  <servers>
    <server><id>internal</id><username>deploy</username><password>s3cret-server</password></server>
  </servers>
  <mirrors>
    <mirror><id>internal</id><mirrorOf>*</mirrorOf><url>https://muser:s3cret-mirror@repo.example/maven</url>
      <name>s3cret-in-a-field-nobody-listed</name></mirror>
  </mirrors>
  <proxies>
    <proxy><id>p</id><active>true</active><protocol>https</protocol><host>proxy.example</host>
      <port>8080</port><username>proxyuser</username><password>s3cret-proxy</password>
      <nonProxyHosts>localhost|*.corp</nonProxyHosts></proxy>
  </proxies>
  <profiles>
    <profile><id>corp</id>
      <properties><artifactory.password>s3cret-property</artifactory.password>
        <gpg.passphrase>s3cret-gpg</gpg.passphrase></properties>
      <repositories><repository><id>r</id><url>https://ruser:s3cret-repo@repo.example/r</url></repository>
      </repositories></profile>
  </profiles>
  <activeProfiles><activeProfile>corp</activeProfile></activeProfiles>
</settings>
"""
_POM = ("<project><modelVersion>4.0.0</modelVersion><groupId>g</groupId><artifactId>a</artifactId>"
        "<version>1</version><packaging>pom</packaging></project>\n")


def test_maven_reads_new_settings_with_only_the_persons_mirrors_and_proxies(tmp_path, persons_home):
    """Maven reads ``settings.xml`` under the JVM's home, which is the account's whatever
    HOME says; that file is covered, and Maven stops on a settings file it cannot read
    ("Non-readable settings"). The run's JVM has a home of its own, holding settings
    written new: the person's mirrors and proxy hosts and nothing else, because a
    credential can sit in a server, a profile's property or a URL under any name.

    Mutation: drop ``user.home`` from `_jvm_environment` → Maven reads the person's file.
    Mutation: copy the person's file without its servers → the profile's and the URLs'
    secrets are in the run."""
    (persons_home / ".m2").mkdir()
    (persons_home / ".m2" / "settings.xml").write_text(_SETTINGS)
    confinement = _confined(tmp_path)
    env = confinement.environment()
    copy = confinement.run / run_confine.AGENT / "cache" / "jvm-home" / ".m2" / "settings.xml"
    assert copy.read_text() == (
        "<settings><mirrors><mirror><id>internal</id><mirrorOf>*</mirrorOf>"
        "<url>https://repo.example/maven</url></mirror></mirrors>"
        "<proxies><proxy><id>p</id><active>true</active><protocol>https</protocol><host>proxy.example</host>"
        "<port>8080</port><nonProxyHosts>localhost|*.corp</nonProxyHosts></proxy></proxies></settings>\n")
    text = copy.read_text()
    # Written once: a process the run starts sees the covered original, and keeps the copy.
    (persons_home / ".m2" / "settings.xml").write_text("")
    assert confinement.environment() == env and copy.read_text() == text
    if shutil.which("mvn") is None:
        pytest.skip("this machine has no Maven")
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / "pom.xml").write_text(_POM)
    # Maven's own account of what it read, with the person's settings unreadable (covered).
    done = subprocess.run(["mvn", "-X", "-o", "-B", "validate"], cwd=tmp_path / "project", capture_output=True,
                          text=True, timeout=300, env=_with(env))
    assert done.returncode == 0, done.stdout[-3000:]
    assert f"Reading user settings from {copy}" in done.stdout, done.stdout[-3000:]
    assert "repo.example" in done.stdout and "s3cret" not in done.stdout + done.stderr
    # Not XML at all: empty settings, not a refusal to start.
    other = tmp_path / "other"
    run_confine.mark(other, package="pkg", by=run_confine.ORIGIN)
    (persons_home / ".m2" / "settings.xml").write_text("not xml")
    done = subprocess.run(["mvn", "-o", "-B", "validate"], cwd=tmp_path / "project", capture_output=True,
                          text=True, timeout=300, env=_with(run_confine.find(other).environment()))
    assert done.returncode == 0, done.stdout[-3000:]


@pytest.mark.parametrize("url", [
    "https://muser:s3cret@repo.example/maven", "https://muser:s3/cret@repo.example/maven",
    "https://muser:s3@cret@repo.example/maven", "https://s3cret-token@repo.example/maven",
])
def test_a_mirror_s_url_loses_its_credentials_whatever_they_hold(tmp_path, url):
    """A password may hold ``/`` or ``@`` unescaped: everything up to the last ``@`` goes.

    Mutation: stop at the first ``/`` or ``@`` → part of the password stays in the URL."""
    (tmp_path / "settings.xml").write_text(
        f"<settings><mirrors><mirror><id>m</id><url>{url}</url></mirror></mirrors></settings>")
    written = run_confine._maven_settings(tmp_path / "settings.xml", tmp_path / "run" / "settings.xml")
    assert "<url>https://repo.example/maven</url>" in written.read_text() and "s3" not in written.read_text()


def test_the_persons_maven_repository_is_read_after_the_runs_and_never_written(tmp_path, persons_home):
    """What the person already has is used, read only (``maven.repo.local.tail``), so a
    build whose dependencies are all there needs no network; what is missing is fetched
    into the run's own repository.

    Mutation: drop the tail from `_jvm_environment` → the offline build finds nothing."""
    confinement = _confined(tmp_path)
    assert not any("tail" in option for option in _jvm_options(confinement.environment()))
    warm = persons_home / ".m2" / "repository"
    warm.mkdir(parents=True)
    env = confinement.environment()
    cache = confinement.run / run_confine.AGENT / "cache"
    assert _jvm_options(env)[2:] == [f"-Dmaven.repo.local={cache / 'm2' / 'repository'}",
                                     f"-Dmaven.repo.local.tail={warm}"]
    from refactory_dsh.data.examples.java_repro_test import ops

    if ops.toolchain_problem():
        pytest.skip("this machine cannot build a Maven project")
    sample = Path(ops.__file__).parent / "fixtures" / "already_fixed"
    shutil.copytree(sample, tmp_path / "project")
    first = subprocess.run(["mvn", "-B", f"-Dmaven.repo.local={warm}", "test-compile"], cwd=tmp_path / "project",
                           capture_output=True, text=True, timeout=600,
                           env={**os.environ, "JAVA_TOOL_OPTIONS": f"-Djava.io.tmpdir={confinement.tmp()}"})
    if first.returncode != 0:
        pytest.skip("no network to fill a Maven repository with")
    had = sorted(str(path) for path in warm.rglob("*"))
    shutil.rmtree(tmp_path / "project" / "target")
    offline = subprocess.run(["mvn", "-o", "-B", "test-compile"], cwd=tmp_path / "project", capture_output=True,
                             text=True, timeout=600, env=_with(env))
    assert offline.returncode == 0, offline.stdout[-3000:]
    assert sorted(str(path) for path in warm.rglob("*")) == had, "the person's repository is as it was"


def test_jvm_build_tools_settings_are_covered_and_their_caches_are_not(tmp_path, monkeypatch, persons_home):
    """Maven's, Gradle's, Ivy's, sbt's and Coursier's own settings hold repository
    passwords and tokens: covered for every confined command, and left out of what
    Landlock may read. The artifact caches beside them stay readable.

    Mutation: take them out of `CREDENTIALS` → they are not covered."""
    home = persons_home
    settings = [".m2/settings.xml", ".m2/settings-security.xml", ".m2/settings-security4.xml",
                ".gradle/gradle.properties", ".gradle/init.gradle", ".gradle/init.d/corp.gradle",
                ".ivy2/.credentials", ".sbt/1.0/credentials.sbt", ".config/coursier/credentials.properties"]
    caches = [".m2/repository/junit/junit.jar", ".gradle/caches/modules-2/files.bin", ".ivy2/cache/a.jar"]
    for name in (*settings, *caches):
        (home / name).parent.mkdir(parents=True, exist_ok=True)
        (home / name).write_text("x\n")
    covered = [Path(path) for path in run_confine._credential_paths()]
    for name in settings:
        assert any(path == home / name or path in (home / name).parents for path in covered), name
    for name in caches:
        assert not any(path == home / name or path in (home / name).parents for path in covered), name
    monkeypatch.setattr("refactory_dsh.shield_grants.GRANT_ENTRIES", 10**9)
    grants = [Path(grant) for grant in run_confine._read_grants([str(path) for path in covered])]
    for name in settings:
        assert not any(grant == home / name or grant in (home / name).parents for grant in grants), name
    for name in caches:
        assert any(grant == home / name or grant in (home / name).parents for grant in grants), name
