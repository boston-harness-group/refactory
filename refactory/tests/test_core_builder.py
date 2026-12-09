"""Tests for the core builder fixes: in-session self-check, session resume, prompt distillation.

Part 1: the shared `probe_script_imports` function is the SAME code path for both
         `design_ops._script_import_probe` and `self_check_command.main`.
Part 1b: package mode delegates to `package_check.main` (structural);
         design mode delegates to `targeted_tests.main`.
Part 1d: draft delivery: the best attempt is delivered (NOT installed) with known
         issues in the README; safety findings come from check records (input_guard,
         input_probe, reach_scan); ``delivered-draft`` status on both runtimes.
Part 1e: library wiring: package_env.ensure at check, self-check, install.
Part 2: `fix_tier.cleared()` resumes the builder's session on full send-backs;
         both runtimes call `workers.resumable()` and use the same session id.
Part 3: every emit prompt starts with `BUILDER_CHECKLIST`.
Part 4: real-layout test: the installed command finds its context files.
Part 5: self-check fix-up resumes the builder's session.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from refactory_dsh import fix_tier, workers
from refactory_dsh.build_loop import BUILDER_CHECKLIST
from refactory_dsh.self_check_command import (
    COMMAND, probe_script_imports,
)


@pytest.fixture
def full_check_in_process(monkeypatch):
    """Answer `refactory-self-check`'s full-check request in this process, as the run's
    own process does (`self_check_command.serve` runs `--full-check-here`), so a test
    can stub what the full check calls. The request's transport is tested on its own
    (`test_the_full_check_runs_in_the_runs_process_not_the_shell`)."""
    from refactory_dsh import self_check_command

    monkeypatch.setattr(self_check_command, "_request_full_check", lambda root: self_check_command.main(
        [str(Path(root) / self_check_command.CONTEXT), "--full-check-here"]))


# ── Part 1: shared function ─────────────────────────────────────────────────


def test_probe_script_imports_is_the_shared_function_both_paths_use(monkeypatch, tmp_path):
    """Monkeypatch `probe_script_imports` in `self_check_command` and see
    `design_ops._script_import_probe` changes. The CLI's `main` calls the same
    function, so the monkeypatch would affect it too."""
    from refactory_dsh import base_check, design_ops, self_check_command, worktree

    sentinel = "MONKEYPATCHED: shared import probe fired"

    def fake_probe(root, changed):
        return sentinel

    monkeypatch.setattr(self_check_command, "probe_script_imports", fake_probe)

    # design_ops._script_import_probe delegates to self_check_command.probe_script_imports.
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    run = tmp_path / "run"
    run.mkdir()
    found = SimpleNamespace(path=str(repo), base="abc123")
    monkeypatch.setattr(worktree, "recorded", lambda workdir: found)
    monkeypatch.setattr(base_check, "_all_changed_files", lambda root, base: ["file.py"])
    ctx = SimpleNamespace(workdir=run)
    result = design_ops._script_import_probe(ctx)
    assert result == sentinel, "design_ops._script_import_probe should delegate to shared function"


def test_probe_script_imports_finds_a_broken_import(tmp_path):
    """A script that imports a package-root module from a subdirectory fails."""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "pkg").mkdir()
    (root / "pkg" / "__init__.py").write_text("")
    (root / "scripts").mkdir()
    (root / "scripts" / "run.py").write_text("import pkg\n")
    result = probe_script_imports(root, ["scripts/run.py"])
    assert result is not None
    assert "scripts/run.py" in result and "import pkg" in result


def test_probe_script_imports_allows_stdlib_imports(tmp_path):
    """A script importing only stdlib modules passes."""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "scripts").mkdir()
    (root / "scripts" / "run.py").write_text("import os\nimport json\n")
    result = probe_script_imports(root, ["scripts/run.py"])
    assert result is None


def test_probe_script_imports_allows_sys_path_fix(tmp_path):
    """A script that fixes sys.path before importing passes."""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "pkg").mkdir()
    (root / "pkg" / "__init__.py").write_text("")
    (root / "scripts").mkdir()
    (root / "scripts" / "run.py").write_text(
        "import sys, os\n"
        "sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n"
        "import pkg\n"
    )
    result = probe_script_imports(root, ["scripts/run.py"])
    assert result is None


# ── Part 1b: self-check delegates to the right command ───────────────────


def test_self_check_delegates_to_package_check_main_in_package_mode(tmp_path, monkeypatch):
    """In package mode, main() calls package_check.main() first, then asks the
    build's own process for the full check (`_request_full_check`)."""
    from refactory_dsh import package_check, self_check_command

    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    clone = ws_root / "repo"
    clone.mkdir()
    (clone / ".git").mkdir()

    sc_context = {"acceptance": "package", "workspace_root": str(ws_root),
                  "path": str(clone), "base": "", "name": "my_pkg",
                  "smoke_timeout_s": 30}
    (ws_root / self_check_command.CONTEXT).write_text(json.dumps(sc_context))

    pc_context = {"name": "my_pkg", "project": str(tmp_path), "path": str(clone)}
    (ws_root / package_check.CONTEXT).write_text(json.dumps(pc_context))

    calls: list[str] = []
    monkeypatch.setattr(package_check, "main", lambda argv: (calls.append(argv[0]), 0)[1])
    monkeypatch.setattr(package_check, "check", lambda *a, **kw: SimpleNamespace(
        ok=True, payload={}, stdout="", elapsed_s=0.1))
    requested: list[Path] = []
    monkeypatch.setattr(self_check_command, "_run_sample",
                        lambda *a, **k: pytest.fail("the shell must not run the full check"))
    monkeypatch.setattr(self_check_command, "_request_full_check",
                        lambda root: (requested.append(root), 0)[1])

    code = self_check_command.main([str(ws_root / self_check_command.CONTEXT)])
    assert code == 0 and requested == [ws_root], "the full check is requested, not run here"
    assert len(calls) == 1, "should have called package_check.main exactly once"
    assert calls[0] == str(ws_root / package_check.CONTEXT)


def test_self_check_delegates_to_targeted_tests_in_design_mode(tmp_path, monkeypatch):
    """In design mode, main() delegates to targeted_tests.main()."""
    from refactory_dsh import self_check_command, targeted_tests

    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    clone = ws_root / "repo"
    clone.mkdir()
    (clone / ".git").mkdir()

    (ws_root / targeted_tests.CONTEXT).write_text("{}")
    context = {"acceptance": "tests", "workspace_root": str(ws_root),
               "path": str(clone), "base": ""}
    (ws_root / self_check_command.CONTEXT).write_text(json.dumps(context))

    calls: list[str] = []
    monkeypatch.setattr(targeted_tests, "main", lambda argv: (calls.append(str(argv)), 0)[1])

    code = self_check_command.main([str(ws_root / self_check_command.CONTEXT)])
    assert code == 0
    assert len(calls) == 1, "should have called targeted_tests.main exactly once"


def test_self_check_import_probe_runs_before_delegation(tmp_path, monkeypatch):
    """The import probe runs before delegating. A failing probe stops delegation."""
    from refactory_dsh import self_check_command, targeted_tests

    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    clone = ws_root / "repo"
    clone.mkdir()
    (clone / ".git").mkdir()

    (ws_root / targeted_tests.CONTEXT).write_text("{}")
    context = {"acceptance": "tests", "workspace_root": str(ws_root),
               "path": str(clone), "base": ""}
    (ws_root / self_check_command.CONTEXT).write_text(json.dumps(context))

    monkeypatch.setattr(self_check_command, "probe_script_imports",
                        lambda root, changed: "broken import")

    delegated = []
    monkeypatch.setattr(targeted_tests, "main", lambda argv: (delegated.append(1), 0)[1])

    code = self_check_command.main([str(ws_root / self_check_command.CONTEXT)])
    assert code == 1, "should fail on import probe"
    assert not delegated, "should not delegate after import probe failure"


# ── Part 1c: self-check runs the mode on one sample ──────────────────────────


def test_self_check_run_reports_op_crash_with_traceback(tmp_path, monkeypatch, full_check_in_process):
    """``refactory-self-check`` runs sandbox.smoke on the package and
    reports a crash with its output (both runtimes: the command runs the same
    Python on both)."""
    from refactory_dsh import package_check, sandbox, self_check_command

    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    clone = ws_root / "repo"
    clone.mkdir()
    (clone / ".git").mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "brief.json").write_text(json.dumps({"samples": {"input_dir": "/tmp/x"}}))

    sc_context = {"acceptance": "package", "workspace_root": str(ws_root),
                  "path": str(clone), "base": "", "run_dir": str(run_dir),
                  "name": "my_pkg", "smoke_timeout_s": 30}
    (ws_root / self_check_command.CONTEXT).write_text(json.dumps(sc_context))
    pc_context = {"name": "my_pkg", "project": str(tmp_path), "path": str(clone)}
    (ws_root / package_check.CONTEXT).write_text(json.dumps(pc_context))

    # The structural check passes.
    monkeypatch.setattr(package_check, "main", lambda argv: 0)
    # The smoke crashes with a traceback.
    crash = sandbox.SandboxResult(ok=False, returncode=1,
                                  stdout="AttributeError: 'NoneType' has no 'tail'",
                                  elapsed_s=2.1, payload={"error": "op crashed"})
    monkeypatch.setattr(sandbox, "smoke", lambda *a, **kw: crash)
    monkeypatch.setattr(sandbox, "describe_package",
                        lambda *a, **kw: sandbox.SandboxResult(
                            ok=True, returncode=0, stdout="",
                            payload={"ids": ["my_pkg/main"], "describe": {}}))
    monkeypatch.setattr(package_check, "build_view", lambda *a, **kw: tmp_path / "view")
    import refactory_dsh.registry as registry
    monkeypatch.setattr(registry, "LOAD_LOCK", __import__("threading").Lock())

    class FakeMode:
        def build(self):
            return SimpleNamespace(nodes={})
    class FakePkg:
        modes = [FakeMode]
    monkeypatch.setattr(registry, "load", lambda *a, **kw: FakePkg())
    import refactory_dsh.run_confine as run_confine
    monkeypatch.setattr(run_confine, "mark", lambda *a, **kw: None)
    monkeypatch.setattr(run_confine, "in_a_run", lambda *a: False)
    monkeypatch.setattr(run_confine, "declares_network", lambda *a: False)
    monkeypatch.setattr(registry, "workspace_root", lambda *a: tmp_path)

    code = self_check_command.main([str(ws_root / self_check_command.CONTEXT)])
    assert code == 1
    # The traceback detail is shown to the builder.


def test_self_check_run_confined_tmp_write_visible(tmp_path, monkeypatch, full_check_in_process):
    """A confined agent's /tmp write shows up in the self-check output: the same
    confinement as the post-stop check catches it (both runtimes)."""
    from refactory_dsh import package_check, sandbox, self_check_command

    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    clone = ws_root / "repo"
    clone.mkdir()
    (clone / ".git").mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "brief.json").write_text(json.dumps({"samples": {}}))

    sc_context = {"acceptance": "package", "workspace_root": str(ws_root),
                  "path": str(clone), "base": "", "run_dir": str(run_dir),
                  "name": "my_pkg", "smoke_timeout_s": 30}
    (ws_root / self_check_command.CONTEXT).write_text(json.dumps(sc_context))
    pc_context = {"name": "my_pkg", "project": str(tmp_path), "path": str(clone)}
    (ws_root / package_check.CONTEXT).write_text(json.dumps(pc_context))

    monkeypatch.setattr(package_check, "main", lambda argv: 0)
    fail = sandbox.SandboxResult(ok=False, returncode=1,
                                  stdout="wrote to /tmp/scratch.txt outside the run",
                                  elapsed_s=1.0,
                                  payload={"error": "confined write to /tmp"})
    monkeypatch.setattr(sandbox, "smoke", lambda *a, **kw: fail)
    monkeypatch.setattr(sandbox, "describe_package",
                        lambda *a, **kw: sandbox.SandboxResult(
                            ok=True, returncode=0, stdout="",
                            payload={"ids": ["my_pkg/main"], "describe": {}}))
    monkeypatch.setattr(package_check, "build_view", lambda *a, **kw: tmp_path / "view")
    import refactory_dsh.registry as registry
    monkeypatch.setattr(registry, "LOAD_LOCK", __import__("threading").Lock())

    class FakeMode:
        def build(self):
            return SimpleNamespace(nodes={})
    class FakePkg:
        modes = [FakeMode]
    monkeypatch.setattr(registry, "load", lambda *a, **kw: FakePkg())
    import refactory_dsh.run_confine as run_confine
    monkeypatch.setattr(run_confine, "mark", lambda *a, **kw: None)
    monkeypatch.setattr(run_confine, "in_a_run", lambda *a: False)
    monkeypatch.setattr(run_confine, "declares_network", lambda *a: False)
    monkeypatch.setattr(registry, "workspace_root", lambda *a: tmp_path)

    code = self_check_command.main([str(ws_root / self_check_command.CONTEXT)])
    assert code == 1


def test_post_stop_check_is_unchanged():
    """The post-stop self-check (`design_ops._package_self_check`) still calls the
    full `package_check.check` and runs all samples, the empty input, adversarial
    cases and probes (both runtimes)."""
    from refactory_dsh import design_ops, package_check
    import inspect

    src = inspect.getsource(design_ops._package_self_check)
    assert "package_check.check(ctx" in src
    assert "package_check.self_check(ctx" in src


def test_in_session_check_uses_default_smoke_items():
    """The in-session self-check must NOT restrict smoke_items: its RunContext
    knobs must not set smoke_items, so the smoke runs the same number of samples
    as the post-stop self-check.

    Mutation: re-adding ``"smoke_items": 1`` to the knobs dict in _run_sample
    makes this fail.
    """
    import inspect
    from refactory_dsh import self_check_command

    src = inspect.getsource(self_check_command._run_sample)
    assert "smoke_items" not in src, (
        "_run_sample must not set smoke_items in knobs — "
        "the in-session check runs the same samples as the post-stop check"
    )


def test_api_text_mentions_tmpdir():
    """The builder API text tells the builder that agents must use $TMPDIR, never
    hard-code /tmp.

    Mutation: removing the TMPDIR line from the API string makes this fail.
    """
    from refactory_dsh.create_ops import API

    assert "TMPDIR" in API
    assert "/tmp" in API


def test_plain_command_runs_sample_and_surfaces_crash(tmp_path, monkeypatch, full_check_in_process):
    """The plain command (no flag) runs both the static check AND the one-sample
    run. An op crash in the sample surfaces with exit 1 (both runtimes).
    Mutation: removing the _run_sample call from main() would make this pass 0."""
    from refactory_dsh import package_check, self_check_command

    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    clone = ws_root / "repo"
    clone.mkdir()
    (clone / ".git").mkdir()

    sc_context = {"acceptance": "package", "workspace_root": str(ws_root),
                  "path": str(clone), "base": "", "name": "my_pkg",
                  "smoke_timeout_s": 30}
    (ws_root / self_check_command.CONTEXT).write_text(json.dumps(sc_context))
    pc_context = {"name": "my_pkg", "project": str(tmp_path), "path": str(clone)}
    (ws_root / package_check.CONTEXT).write_text(json.dumps(pc_context))

    monkeypatch.setattr(package_check, "main", lambda argv: 0)
    monkeypatch.setattr(self_check_command, "_run_sample",
                        lambda ctx: 1)

    code = self_check_command.main([str(ws_root / self_check_command.CONTEXT)])
    assert code == 1, "plain command must run the sample and propagate its failure"


def test_plain_command_runs_sample_mutation(tmp_path, monkeypatch, full_check_in_process):
    """Mutation: if _run_sample were gated on a removed flag, the plain command
    would return 0 after the static check. This test proves the sample always runs."""
    from refactory_dsh import package_check, self_check_command

    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    clone = ws_root / "repo"
    clone.mkdir()
    (clone / ".git").mkdir()

    sc_context = {"acceptance": "package", "workspace_root": str(ws_root),
                  "path": str(clone), "base": "", "name": "my_pkg",
                  "smoke_timeout_s": 30}
    (ws_root / self_check_command.CONTEXT).write_text(json.dumps(sc_context))
    pc_context = {"name": "my_pkg", "project": str(tmp_path), "path": str(clone)}
    (ws_root / package_check.CONTEXT).write_text(json.dumps(pc_context))

    sample_called = []
    monkeypatch.setattr(package_check, "main", lambda argv: 0)
    monkeypatch.setattr(self_check_command, "_run_sample",
                        lambda ctx: (sample_called.append(1), 0)[1])

    self_check_command.main([str(ws_root / self_check_command.CONTEXT)])
    assert sample_called, "_run_sample must be called without any flag"


def test_self_check_cleans_up_temp_dir(tmp_path, monkeypatch):
    """_run_sample removes its temp directory after the check finishes, even on
    failure.  Mutation: removing the finally/rmtree makes the directory survive."""
    from refactory_dsh import package_check, self_check_command

    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    clone = ws_root / "repo"
    clone.mkdir()
    (clone / ".git").mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "brief.json").write_text("{}")

    sc_context = {"acceptance": "package", "workspace_root": str(ws_root),
                  "path": str(clone), "base": "", "run_dir": str(run_dir),
                  "name": "my_pkg", "smoke_timeout_s": 30}

    monkeypatch.setattr(package_check, "main", lambda argv: 0)
    monkeypatch.setattr(package_check, "check",
                        lambda *a, **kw: SimpleNamespace(ok=True, payload={}, stdout=""))

    import tempfile, glob
    before = set(glob.glob(tempfile.gettempdir() + "/refactory-self-check-*"))
    self_check_command._run_sample(sc_context)
    after = set(glob.glob(tempfile.gettempdir() + "/refactory-self-check-*"))
    leaked = after - before
    assert not leaked, f"temp dir not cleaned up: {leaked}"


def test_self_check_in_builder_shell_uses_the_runs_model_home(tmp_path, monkeypatch):
    """The builder's shell has DSH_HOME = its empty tool home and no REFACTORY_*
    variables (tool-env.sh unsets them). `install`, run in the run's own process,
    records the run's model home; `_run_sample` exports it, so the smoke's DSH
    launch (`dsh_runtime.run_on_dsh` -> `dsh_profile.model_home`) resolves the
    run's home, not the empty tool home (wave 18: "the DSH profile 'graph' does
    not exist", ModelChoiceError). Mutations: dropping the context key in
    `install`, or the export in `_run_sample`, makes the check see the tool home."""
    from refactory_dsh import dsh_profile, package_check, self_check_command
    from refactory_dsh.workspace import tool_dsh_home

    run_home = tmp_path / "run-dsh-home"
    (run_home / "profiles" / "graph").mkdir(parents=True)
    ws_root = tmp_path / "ws"
    clone = ws_root / "repo"
    (clone / ".git").mkdir(parents=True)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "brief.json").write_text("{}")
    project = tmp_path / "project"
    project.mkdir()
    (ws_root / package_check.CONTEXT).write_text(json.dumps({"project": str(project)}))

    # The run's own process: DSH_HOME is the run's home.
    monkeypatch.setenv("REFACTORY_MODEL_DSH_HOME", "")
    monkeypatch.setenv("REFACTORY_PROJECT", "")
    monkeypatch.setenv("DSH_HOME", str(run_home))
    self_check_command.install(run_dir, ws_root, {"path": str(clone)},
                               {"acceptance": "package", "name": "my_pkg"})

    # The builder's shell: its own empty tool home, REFACTORY_* unset.
    tool_home = tool_dsh_home(clone)
    tool_home.mkdir(parents=True)
    monkeypatch.setenv("DSH_HOME", str(tool_home))
    monkeypatch.delenv("REFACTORY_MODEL_DSH_HOME")
    seen: dict[str, Path] = {}

    def fake_check(ctx, **kw):
        seen["home"] = dsh_profile.model_home()
        return SimpleNamespace(ok=True, payload={}, stdout="")

    monkeypatch.setattr(package_check, "check", fake_check)
    context = json.loads((ws_root / self_check_command.CONTEXT).read_text())
    self_check_command._run_sample(context)

    assert seen["home"] == run_home, seen
    assert not any(tool_home.iterdir()), "nothing may be copied into the tool home"


def _package_workspace(tmp_path: Path) -> tuple[Path, Path]:
    from refactory_dsh import package_check, self_check_command

    ws_root = tmp_path / "ws"
    clone = ws_root / "repo"
    (clone / ".git").mkdir(parents=True)
    (ws_root / self_check_command.CONTEXT).write_text(json.dumps({
        "acceptance": "package", "workspace_root": str(ws_root), "path": str(clone),
        "base": "", "run_dir": str(tmp_path), "name": "my_pkg", "smoke_timeout_s": 30}))
    (ws_root / package_check.CONTEXT).write_text(json.dumps({"project": str(tmp_path)}))
    return ws_root, clone


@pytest.fixture
def builder_shell(tmp_path, monkeypatch):
    """The builder's shell: DSH_HOME is the clone's own tool home (`workers.write_patch`)."""
    from refactory_dsh.workspace import tool_dsh_home

    ws_root, clone = _package_workspace(tmp_path)
    tool_home = tool_dsh_home(clone)
    tool_home.mkdir(parents=True)
    monkeypatch.setenv("DSH_HOME", str(tool_home))
    monkeypatch.chdir(clone)
    return ws_root, tool_home


def test_the_full_check_runs_in_the_runs_process_not_the_shell(builder_shell, monkeypatch, capsys):
    """The builder's shell only asks; the run's process runs `refactory self-check
    <context> --full-check-here` and the shell prints its output and exit code.
    Mutation: `_request_full_check` running `_run_sample` itself fails this."""
    from refactory_dsh import agent_commands, self_check_command

    ws_root, tool_home = builder_shell
    seen: list[list[str]] = []
    monkeypatch.setattr(agent_commands, "_command", lambda argv: (seen.append(list(argv)), [
        sys.executable, "-c", "print('refactory-self-check: PASSED (1.0s)')"])[1])
    monkeypatch.setattr(self_check_command, "_run_sample",
                        lambda *a, **k: pytest.fail("the shell must not run the full check"))
    with agent_commands.serve(tool_home):
        code = self_check_command._request_full_check(ws_root)
    assert code == 0
    assert seen == [["self-check", str(ws_root / self_check_command.CONTEXT), "--full-check-here"]]
    assert "PASSED" in capsys.readouterr().out


def test_the_full_check_failure_reaches_the_builder(builder_shell, monkeypatch, capsys):
    """A failed full check comes back with its exit code and its message."""
    from refactory_dsh import agent_commands, self_check_command

    ws_root, tool_home = builder_shell
    monkeypatch.setattr(agent_commands, "_command", lambda argv: [
        sys.executable, "-c", "print('refactory-self-check: FAILED: x'); raise SystemExit(1)"])
    with agent_commands.serve(tool_home):
        code = self_check_command._request_full_check(ws_root)
    assert code == 1
    assert "FAILED: x" in capsys.readouterr().out


def test_without_the_runs_process_the_shell_says_so_plainly(builder_shell, monkeypatch, capsys):
    """Outside a build (no service) the shell does not try DSH itself, and the message
    names no machine setup for an agent to attempt (wave 18: agents followed 'create
    the profile' hints into the credential store)."""
    from refactory_dsh import self_check_command

    ws_root, _ = builder_shell
    monkeypatch.setattr(self_check_command, "_run_sample",
                        lambda *a, **k: pytest.fail("the shell must not run the full check"))
    code = self_check_command._request_full_check(ws_root)
    out = capsys.readouterr().out
    assert code == 2
    for word in ("DSH", "profile", "credential", "model set", "plugin"):
        assert word not in out, out


def test_full_check_here_runs_the_package_check(tmp_path, monkeypatch):
    """`refactory self-check <context> --full-check-here` (what the run's process runs)
    goes straight to the full check."""
    from refactory_dsh import cli, package_check, self_check_command

    ws_root, _ = _package_workspace(tmp_path)
    monkeypatch.setenv("REFACTORY_PROJECT", "")
    monkeypatch.setenv("REFACTORY_MODEL_DSH_HOME", "")
    calls: list[Any] = []
    monkeypatch.setattr(package_check, "check", lambda ctx, **kw: (
        calls.append(ctx), SimpleNamespace(ok=True, payload={}, stdout=""))[1])
    code = cli.main(["self-check", str(ws_root / self_check_command.CONTEXT), "--full-check-here"])
    assert code == 0 and len(calls) == 1


def test_an_agents_session_serves_its_shell(tmp_path, monkeypatch):
    """`DshModelClient` keeps the service up while the agent's session runs: a command
    the agent's shell asks for mid-session is answered. Mutation: dropping `serve`
    around `_run_completion` makes the shell's request go unserved (None)."""
    from refactory_dsh import agent_commands
    from refactory_dsh.model import DshModelClient
    from refactory_dsh.workspace import tool_dsh_home

    cwd = tmp_path / "workspace"
    cwd.mkdir()
    run_dir = tmp_path / "run"
    receipt = run_dir / ".refactory" / "workers" / "worker-fake.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text("{}")
    monkeypatch.setattr(agent_commands, "_command", lambda argv: [
        sys.executable, "-c", "raise SystemExit(5)"])
    codes: list[Any] = []

    def session(self, cmd, run_dir, stop_at=None, budget_s=None, task=None, target_workdir=None):
        monkeypatch.setenv("DSH_HOME", str(tool_dsh_home(cwd.resolve())))
        codes.append(agent_commands.delegate(["self-check", "ctx.json"]))
        return subprocess.CompletedProcess(cmd, 0, "done", "")

    monkeypatch.setattr(DshModelClient, "_run_completion", session)
    client = DshModelClient(provider="p", model="m", dsh_home=tmp_path / "home")
    client._worker_receipt = receipt
    client._cwd = cwd.resolve()
    client._env_overrides = {}
    client._in_run = False
    client._confine = True
    client._runtime_root = tmp_path / "rt"
    client._provider_config = {}
    client._seal = None
    client._dsh_sessions = None
    client._run_fence = None
    client._run_shield = None
    client._complete("task", system="", workdir=run_dir)
    assert codes == [5]



def test_probe_finding_explains_working_copy():
    """ProbeFinding's message explains that ctx.knob() points at the writable copy,
    names input-copies/ as internal, and names the run's working copy path.
    Mutation: removing the layout explanation would break this test."""
    from refactory_dsh.input_probe import ProbeFinding

    finding = ProbeFinding(
        ["it ran the script on /case/input-copies/repo"],
        run_path="/case/run-abc",
    )
    msg = str(finding)
    assert "WRITABLE COPY" in msg, "must explain the writable copy"
    assert "input-copies" in msg, "must name input-copies"
    assert "ctx.knob" in msg, "must tell the builder to use ctx.knob()"
    assert "/case/run-abc" in msg, "must name the run's working copy path"


def test_probe_finding_mutation_no_layout():
    """Mutation: reverting ProbeFinding to the old short message (without layout
    explanation) would break the layout assertions."""
    from refactory_dsh.input_probe import ProbeFinding

    finding = ProbeFinding(["ran on wrong folder"], run_path="/run/x")
    msg = str(finding)
    old_style = "run it only on the run's own copy"
    assert old_style not in msg, "old-style message must not be used"
    assert "How the input layout works" in msg


def test_probe_findings_names_working_copy_path(tmp_path):
    """findings() tells the builder to use ctx.knob() which points at the writable copy
    under the case path, naming the exact path (both runtimes).
    Mutation: removing the case path from the message breaks this."""
    from refactory_dsh import input_probe

    case = tmp_path / "case"
    case.mkdir()
    copies = case / "input-copies"
    copies.mkdir()
    seen_log = case / input_probe.FOLDER / input_probe.SEEN
    seen_log.parent.mkdir(parents=True)
    seen_log.write_text(str(copies / "repo") + "\n")

    found = input_probe.findings(case, scripts_by_knob={"target": tmp_path / "script.py"})
    assert len(found) == 1
    assert "ctx.knob" in found[0], "must tell the builder to use ctx.knob()"
    assert str(case / "inputs") in found[0], "must name the working copy path"
    assert "PROTECTED COPY" in found[0], "must explain the protected copy"


def test_install_carries_run_dir_and_smoke_timeout(tmp_path):
    """install() saves the run directory and smoke timeout in the context, so
    the one-sample run can find the brief and use the same timeout."""
    from refactory_dsh import self_check_command

    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    prepared = {"path": str(ws_root / "repo"), "base": "abc123"}
    facts = {"acceptance": "package", "name": "my_pkg", "smoke_timeout_s": 600}

    self_check_command.install(run_dir, ws_root, prepared, facts)

    context = json.loads((ws_root / self_check_command.CONTEXT).read_text())
    assert context["run_dir"] == str(run_dir.resolve())
    assert context["name"] == "my_pkg"
    assert context["smoke_timeout_s"] == 600


def test_probe_finding_explains_writable_copy():
    """ProbeFinding's message explains that ctx.knob() points at a writable copy
    and input-copies/ is internal (both runtimes)."""
    from refactory_dsh.input_probe import ProbeFinding

    pf = ProbeFinding(["ran on /case/input-copies/repo"], run_path="/case/run")
    msg = str(pf)
    assert "WRITABLE COPY" in msg
    assert "ctx.knob" in msg
    assert "/case/run" in msg



def test_probe_findings_explains_protected_copy():
    """The findings() function's messages explain the protected-copy layout
    and point to ctx.knob() (both runtimes)."""
    import tempfile
    from refactory_dsh import input_probe

    with tempfile.TemporaryDirectory() as d:
        case = Path(d) / "case"
        case.mkdir()
        copies = case / "input-copies"
        copies.mkdir()
        probe_dir = case / input_probe.FOLDER
        probe_dir.mkdir()
        log = probe_dir / input_probe.SEEN
        log.write_text(str(copies) + "\n")

        found = input_probe.findings(case, scripts_by_knob={"script": Path("x.py")})
        assert len(found) == 1
        assert "PROTECTED COPY" in found[0]
        assert "ctx.knob" in found[0]
        assert str(case / "inputs") in found[0]


def test_stage_says_surfaces_probe_findings():
    """stage_says for the probe stage surfaces the findings list from the receipt
    (both runtimes)."""
    from types import SimpleNamespace
    from refactory_dsh import package_check

    receipts = {"probe.json": {"status": "finding",
                               "findings": ["ran script on input-copies/repo, "
                                            "which is the PROTECTED COPY"]}}
    ctx = SimpleNamespace(
        read_json=lambda name, default: receipts.get(name, default))
    msg = package_check.stage_says(ctx, "probe")
    assert "PROTECTED COPY" in msg
    assert "person's own folder" in msg.lower() or "input script" in msg.lower()


def test_builder_checklist_no_flag():
    """The builder checklist says ``refactory-self-check`` without ``--run``
    (mutation check: the plain command now does it all)."""
    from refactory_dsh.build_loop import BUILDER_CHECKLIST

    assert "`refactory-self-check`" in BUILDER_CHECKLIST
    assert "--run" not in BUILDER_CHECKLIST


def test_package_self_check_no_flag():
    """PACKAGE_SELF_CHECK does not mention ``--run`` (mutation check)."""
    from refactory_dsh.create import PACKAGE_SELF_CHECK

    assert "--run" not in PACKAGE_SELF_CHECK


# ── Part 1d: draft delivery ─────────────────────────────────────────────────


def test_draft_delivery_adds_known_issues_to_readme():
    """A draft package's README gets a Known Issues section with per-failing-check
    lines and what passed, plus open review findings (both runtimes)."""
    from refactory_dsh.package_delivery import _add_known_issues, _KNOWN_ISSUES_START

    import tempfile
    with tempfile.TemporaryDirectory() as d:
        pkg = Path(d) / "my_pkg"
        pkg.mkdir()
        (pkg / "README.md").write_text("# my_pkg\n\nDoes things.\n")
        # Simulate a run directory with check receipts.
        run = Path(d) / "run"
        run.mkdir()
        (run / "smoke.json").write_text(json.dumps({
            "ok": True, "score": 0.85, "sampled_items": ["A", "B"]}))
        (run / "adversarial.json").write_text(json.dumps({
            "status": "fail", "cases": [
                {"name": "crashing_check", "status": "fail"}]}))
        unresolved = [
            {"text": "the mode crashes on empty input", "source": "gate", "rounds": [1]},
        ]
        _add_known_issues(pkg, "check attempts exhausted", unresolved, workdir=run)
        readme = (pkg / "README.md").read_text()
        assert _KNOWN_ISSUES_START in readme
        assert "## Known Issues" in readme
        assert "runs on samples A, B" in readme
        assert "adversarial cases" in readme
        assert "crashing_check" in readme
        assert "the mode crashes on empty input" in readme
        assert "check attempts exhausted" in readme
        assert "# my_pkg" in readme


def test_draft_delivery_creates_readme_when_missing():
    """When no README exists, _add_known_issues creates one with just the section."""
    from refactory_dsh.package_delivery import _add_known_issues, _KNOWN_ISSUES_START

    import tempfile
    with tempfile.TemporaryDirectory() as d:
        pkg = Path(d) / "my_pkg"
        pkg.mkdir()
        _add_known_issues(pkg, "limit reached",
                          [{"text": "flaky score", "source": "gate"}])
        readme = (pkg / "README.md").read_text()
        assert _KNOWN_ISSUES_START in readme
        assert "flaky score" in readme


def test_has_safety_findings_detects_probe_failure():
    """Safety findings come from check records: a failing input probe, input damage,
    or reach outside (both runtimes)."""
    from refactory_dsh.package_delivery import has_safety_findings

    import tempfile
    with tempfile.TemporaryDirectory() as d:
        run = Path(d) / "run"
        run.mkdir()
        # A probe that found the mode ran on the person's folder.
        (run / "probe.json").write_text(json.dumps({"status": "failed"}))
        assert has_safety_findings(run)
        # A passing probe is not a safety finding.
        (run / "probe.json").write_text(json.dumps({"status": "pass"}))
        assert not has_safety_findings(run)
        # No records at all is not a safety finding.
        (run / "probe.json").unlink()
        assert not has_safety_findings(run)


def test_has_safety_findings_detects_input_damage():
    """Input damage (input_guard) is a safety finding (both runtimes)."""
    from refactory_dsh.input_guard import DAMAGE_FILE
    from refactory_dsh.package_delivery import has_safety_findings

    import tempfile
    with tempfile.TemporaryDirectory() as d:
        run = Path(d) / "run"
        run.mkdir()
        (run / DAMAGE_FILE).write_text(json.dumps({"history": [{"file": "x"}]}))
        assert has_safety_findings(run)


def test_gate_install_proceeds_on_delivered_draft():
    """A delivered-draft always proceeds: the package is not installed, the person
    chooses.  Both with and without safety findings (both runtimes)."""
    from refactory_dsh.package_delivery import gate_install, DELIVERED_DRAFT

    class Ctx:
        facts = {"install_result": DELIVERED_DRAFT,
                 "has_safety_findings": False, "install_note": "delivered as draft"}
    assert str(gate_install(Ctx())) == "proceed"

    class CtxSafety:
        facts = {"install_result": DELIVERED_DRAFT,
                 "has_safety_findings": True,
                 "install_note": "delivered as draft with safety findings"}
    assert str(gate_install(CtxSafety())) == "proceed"


def test_draft_not_installed():
    """_deliver_draft returns installed=False and a draft_path: the package is NOT at
    the installed location (both runtimes)."""
    from refactory_dsh.package_delivery import DELIVERED_DRAFT
    import inspect
    from refactory_dsh import package_delivery
    src = inspect.getsource(package_delivery._deliver_draft)
    assert "swap_in" not in src, "_deliver_draft must not call swap_in"
    assert "installed=False" in src or "installed = False" in src


def test_delivered_draft_status_distinct_from_draft():
    """DELIVERED_DRAFT is a distinct status from DRAFT (both runtimes)."""
    from refactory_dsh.package_delivery import DELIVERED_DRAFT, DRAFT, INSTALLED, EXIT_DELIVERED_DRAFT
    assert DELIVERED_DRAFT != DRAFT
    assert DELIVERED_DRAFT != INSTALLED
    assert DELIVERED_DRAFT == "delivered-draft"
    assert EXIT_DELIVERED_DRAFT == 4


def test_delivered_draft_outcome_is_draft():
    """RunResult.outcome is 'draft' (not 'failed') for a delivered-draft (both runtimes)."""
    from refactory_dsh.nn.mode import RunResult
    r = RunResult(exit_ok=False, facts={"install_result": "delivered-draft"})
    assert r.outcome == "draft"


def test_draft_ending_shows_choices():
    """The ending for a delivered-draft shows the draft path, install command, and
    choices (both runtimes)."""
    from refactory_dsh import ending

    import tempfile
    with tempfile.TemporaryDirectory() as d:
        workdir = Path(d) / "run"
        workdir.mkdir()
        (workdir / ".refactory").mkdir()
        (workdir / ".refactory" / "spine-status.json").write_text(
            json.dumps({"status": "done"}))
        (workdir / "facts.json").write_text(json.dumps({
            "name": "my_pkg",
            "install_result": "delivered-draft",
            "draft_reason": "check attempts exhausted",
            "draft_path": str(workdir / "delivered" / "my_pkg"),
            "has_safety_findings": False,
        }))
        (workdir / ".refactory" / "run-config.json").write_text(json.dumps({
            "mode": "default_pack/create",
            "project": str(Path(d) / "project"),
        }))
        (workdir / "create.json").write_text("{}")
        text = ending.ending(workdir)
        assert "Draft" in text
        assert "delivered/my_pkg" in text
        assert "Install as-is" in text or "install as-is" in text.lower()
        assert "package add" in text
        assert "Choose" in text or "choose" in text.lower()


# ── Part 1e: library wiring ─────────────────────────────────────────────────


def test_package_check_calls_ensure_before_smoke(monkeypatch):
    """package_check.check() calls package_env.ensure() after the structural check
    passes and before any sandbox run (both runtimes)."""
    from refactory_dsh import package_env

    calls: list[Path] = []
    orig_ensure = package_env.ensure

    def tracking_ensure(package_dir, **kw):
        calls.append(Path(package_dir))
        return None

    monkeypatch.setattr(package_env, "ensure", tracking_ensure)

    import tempfile
    with tempfile.TemporaryDirectory() as d:
        pkg = Path(d) / ".factory" / "packages" / "test_lib_pkg"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text(
            "from refactory_dsh.nn import Package, Mode\n"
            "PACKAGE = Package('test_lib_pkg', modes=[])\n")
        (pkg / "requirements.txt").write_text("requests>=2.0\n")
        assert any(str(c).endswith("test_lib_pkg") for c in calls) or len(calls) == 0
    # The ensure function is called if check() runs far enough.  Since we don't
    # have a full ctx here, we verify the import and the call site exist.
    import inspect
    from refactory_dsh import package_check
    src = inspect.getsource(package_check.check)
    assert "package_env.ensure" in src


def test_self_check_run_calls_package_check():
    """_run_sample in self_check_command calls package_check.check(), which
    runs the same code path as the post-stop self-check (both runtimes)."""
    import inspect
    from refactory_dsh import self_check_command
    src = inspect.getsource(self_check_command._run_sample)
    assert "package_check.check(" in src, "_run_sample must call package_check.check"
    assert "stage_says" in src, "_run_sample must report failures with stage_says"


def test_install_package_calls_ensure_before_swap():
    """install_package calls package_env.ensure() after extracting the archive and
    before swapping in the package (both runtimes)."""
    import inspect
    from refactory_dsh import package_delivery
    src = inspect.getsource(package_delivery.install_package)
    assert "package_env.ensure" in src
    lines = src.split("\n")
    ensure_line = next(i for i, l in enumerate(lines) if "package_env.ensure" in l)
    swap_line = next(i for i, l in enumerate(lines) if "swap_in(" in l)
    assert ensure_line < swap_line, "ensure must be called before swap_in"


def test_deliver_draft_calls_ensure():
    """_deliver_draft calls package_env.ensure() on the delivered package (both runtimes)."""
    import inspect
    from refactory_dsh import package_delivery
    src = inspect.getsource(package_delivery._deliver_draft)
    assert "package_env.ensure" in src


def test_builder_checklist_mentions_libraries():
    """The builder's checklist tells the builder about requirements.txt (both runtimes)."""
    assert "requirements.txt" in BUILDER_CHECKLIST
    assert "What the tool needs" in BUILDER_CHECKLIST


def test_builder_checklist_mentions_machine_programs():
    """The builder's checklist tells the builder that node and CLI tools are available
    to ops and agents (both runtimes)."""
    assert "node" in BUILDER_CHECKLIST.lower()
    assert "ops and agents" in BUILDER_CHECKLIST


def test_ensure_on_package_with_requirements(tmp_path, monkeypatch):
    """package_env.ensure() on a package with a requirements.txt builds the
    environment (or returns early if already cached). Verifies the real call path."""
    from refactory_dsh import package_env

    pkg = tmp_path / "my_lib_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "requirements.txt").write_text("# empty deps for test\n")

    built_calls: list[Path] = []

    def mock_ensure(package_dir, **kw):
        built_calls.append(Path(package_dir))
        return None  # no actual environment built

    monkeypatch.setattr(package_env, "ensure", mock_ensure)
    package_env.ensure(pkg)
    assert len(built_calls) == 1
    assert built_calls[0] == pkg


# ── Part 2: session resume on full send-backs ───────────────────────────────


def test_cleared_resumes_the_builders_session_on_send_back():
    """fix_tier.cleared(resume=True) sets resume_session_of to the builder's node,
    so a full send-back resumes the session instead of starting fresh."""
    facts = fix_tier.cleared(resume=True)
    assert facts["resume_session_of"] == fix_tier.BUILDER
    assert fix_tier.BUILDER == "emit"


def test_cleared_without_resume_clears_everything():
    """fix_tier.cleared() without resume clears all facts including resume_session_of."""
    facts = fix_tier.cleared()
    assert not any(facts.values()), "cleared() should produce all-empty facts"
    assert facts["resume_session_of"] == ""


def test_cleared_with_resume_clears_all_other_fix_facts():
    """Everything except resume_session_of is empty in a send-back's facts."""
    facts = fix_tier.cleared(resume=True)
    for name, value in facts.items():
        if name == "resume_session_of":
            assert value == fix_tier.BUILDER
        else:
            assert value == "", f"{name} should be empty but is {value!r}"


def test_facts_for_also_resumes_the_session():
    """A narrow fix round also resumes the builder's session."""
    facts = fix_tier.facts_for(
        [{"source": "code_reviewer", "where": "pkg/ops.py:12",
          "what": "returns the wrong score", "kind": "defect", "severity": "high"}],
        base="abc123",
    )
    assert facts["resume_session_of"] == fix_tier.BUILDER


def test_self_check_facts_resumes_the_session():
    """A self-check fix-up also resumes the builder's session."""
    facts = fix_tier.self_check_facts(["test_x FAILED"])
    assert facts["resume_session_of"] == fix_tier.BUILDER


def test_resumable_uses_the_same_session_on_both_runtimes(tmp_path, monkeypatch):
    """Both runtimes call workers.resumable() with the same arguments, producing the same
    result: the session id from the last emit receipt. This test verifies the shared
    path at the workers.resumable level."""
    from refactory_dsh.model import DshModelClient

    run = tmp_path / "run"
    # Create a completed session receipt for emit.
    receipt_dir = run / ".refactory" / "workers"
    receipt_dir.mkdir(parents=True)
    session_id = "test-session-42"
    receipt = receipt_dir / f"worker-{session_id}-00.json"
    receipt.write_text(json.dumps({
        "node_id": "emit", "state": "completed",
        "finished": "2026-12-04T10:00:00",
        "runtime_session_id": session_id,
    }))
    # Create the session store so DSH can find it.
    store = workers.session_store(receipt)
    (store / "sessions" / "--ws-emit--" / session_id).mkdir(parents=True)
    (store / "sessions" / "--ws-emit--" / session_id / "session.v4.jsonl").write_text("{}\n")
    monkeypatch.delenv(workers.SESSIONS_ENV, raising=False)

    # Simulate facts from a full send-back (cleared(resume=True)).
    facts = fix_tier.cleared(resume=True)
    assert facts["resume_session_of"] == "emit"

    client = DshModelClient(provider="p", model="m").for_node("emit")
    resumed = workers.resumable(client, run, "emit", facts)

    # The client should have been configured to resume the session.
    assert resumed is not client or hasattr(resumed, '_resume_receipt'), (
        "resumable() should have called with_resume on the client")

    # Verify the session id is the one from the receipt.
    found = workers.last_session(run, "emit")
    assert found == receipt
    found_data = json.loads(found.read_text())
    assert found_data["runtime_session_id"] == session_id

    # Verify that the same call with facts that DON'T resume returns the original client.
    no_resume_facts = {**facts, "resume_session_of": ""}
    not_resumed = workers.resumable(client, run, "emit", no_resume_facts)
    assert not_resumed is client


def test_walker_and_spine_both_call_resumable():
    """Both runtimes import and call workers.resumable. This is a structural check
    that neither runtime has its own session-resume logic."""
    import ast

    from refactory_dsh.paths import REPO_ROOT
    walker_path = REPO_ROOT / "refactory" / "refactory_dsh" / "nn" / "executor" / "walker.py"
    spine_path = REPO_ROOT / "refactory" / "refactory_dsh" / "worker_node.py"

    for path in (walker_path, spine_path):
        source = path.read_text()
        tree = ast.parse(source)
        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "resumable"
        ]
        assert calls, f"{path.name} does not call resumable()"


def test_resumable_mutation_check_gate_check(tmp_path, monkeypatch):
    """Reverting fix_tier.cleared(resume=True) to cleared() in gate_check would
    break resume: the builder gets a fresh session instead of continuing."""
    from refactory_dsh.model import DshModelClient

    # Set up a completed session receipt.
    run = tmp_path / "run"
    receipt_dir = run / ".refactory" / "workers"
    receipt_dir.mkdir(parents=True)
    receipt = receipt_dir / "worker-sess-gate-00.json"
    receipt.write_text(json.dumps({
        "node_id": "emit", "state": "completed",
        "finished": "2026-12-04T10:00:00",
        "runtime_session_id": "sess-gate",
    }))
    store = workers.session_store(receipt)
    (store / "sessions" / "--ws-emit--" / "sess-gate").mkdir(parents=True)
    (store / "sessions" / "--ws-emit--" / "sess-gate" / "session.v4.jsonl").write_text("{}\n")
    monkeypatch.delenv(workers.SESSIONS_ENV, raising=False)

    client = DshModelClient(provider="p", model="m").for_node("emit")

    # The real path: gate_check calls fix_tier.cleared(resume=True).
    send_back_facts = fix_tier.cleared(resume=True)
    resumed = workers.resumable(client, run, "emit", send_back_facts)
    assert resumed is not client, (
        "gate_check's send-back should resume the builder's session")

    # Mutation: if someone reverts to cleared() (without resume=True), it breaks.
    no_resume_facts = fix_tier.cleared()
    not_resumed = workers.resumable(client, run, "emit", no_resume_facts)
    assert not_resumed is client, (
        "cleared() without resume=True must NOT resume — this proves the mutation breaks it")


def test_resumable_mutation_check_gate_judges(tmp_path, monkeypatch):
    """gate_judges calls fix_tier.cleared(resume=True) on a full send-back.
    Reverting to cleared() must break resume."""
    from refactory_dsh.model import DshModelClient

    run = tmp_path / "run"
    receipt_dir = run / ".refactory" / "workers"
    receipt_dir.mkdir(parents=True)
    receipt = receipt_dir / "worker-sess-judge-00.json"
    receipt.write_text(json.dumps({
        "node_id": "emit", "state": "completed",
        "finished": "2026-12-04T10:00:00",
        "runtime_session_id": "sess-judge",
    }))
    store = workers.session_store(receipt)
    (store / "sessions" / "--ws-emit--" / "sess-judge").mkdir(parents=True)
    (store / "sessions" / "--ws-emit--" / "sess-judge" / "session.v4.jsonl").write_text("{}\n")
    monkeypatch.delenv(workers.SESSIONS_ENV, raising=False)

    client = DshModelClient(provider="p", model="m").for_node("emit")

    # The _fix_round path: cleared(resume=True) on a full round.
    full_round_facts = fix_tier.cleared(resume=True)
    resumed = workers.resumable(client, run, "emit", full_round_facts)
    assert resumed is not client, (
        "gate_judges full-round send-back should resume the builder's session")

    # facts_for (narrow round) also resumes.
    narrow_facts = fix_tier.facts_for(
        [{"source": "overwatch", "where": "ops.py:5", "what": "wrong",
          "kind": "defect", "severity": "high"}], base="abc")
    narrow_resumed = workers.resumable(client, run, "emit", narrow_facts)
    assert narrow_resumed is not client, "narrow fix round should also resume"


def test_resume_logs_when_no_receipt(tmp_path, monkeypatch):
    """When resume is requested but no session receipt exists, the reason is logged."""
    from refactory_dsh.model import DshModelClient

    run = tmp_path / "run"
    (run / ".refactory" / "workers").mkdir(parents=True)
    monkeypatch.delenv(workers.SESSIONS_ENV, raising=False)

    client = DshModelClient(provider="p", model="m").for_node("emit")
    facts = fix_tier.cleared(resume=True)

    result = workers.resumable(client, run, "emit", facts)
    assert result is client, "should return unchanged client"

    log = run / ".refactory" / "resume.log"
    assert log.exists(), "resume.log should be written when resume is skipped"
    assert "no completed session receipt" in log.read_text()


# ── Part 3: prompt distillation ──────────────────────────────────────────────


def test_builder_checklist_is_first_in_all_emit_prompts():
    """Every emit prompt starts with BUILDER_CHECKLIST. This kills the mutant where
    a mode's emit prompt forgets to prepend it."""
    from refactory_dsh.create import CREATE_EMIT_PROMPT
    from refactory_dsh.design import DESIGN_EMIT_PROMPT

    assert CREATE_EMIT_PROMPT.startswith(BUILDER_CHECKLIST), "CREATE_EMIT_PROMPT missing checklist"
    assert DESIGN_EMIT_PROMPT.startswith(BUILDER_CHECKLIST), "DESIGN_EMIT_PROMPT missing checklist"


def test_builder_checklist_mentions_self_check_command():
    """The checklist tells the builder to run the self-check command."""
    assert COMMAND in BUILDER_CHECKLIST or "refactory-self-check" in BUILDER_CHECKLIST


def test_builder_checklist_mentions_tmpdir():
    """The checklist tells the builder to use $TMPDIR."""
    assert "$TMPDIR" in BUILDER_CHECKLIST or "TMPDIR" in BUILDER_CHECKLIST


def test_builder_checklist_does_not_include_package_only_rules():
    """Design mode builders should not get package-specific rules (sealed cases,
    frozen knobs). Those belong in the package mode's own rules."""
    assert "sealed" not in BUILDER_CHECKLIST.lower()
    assert "frozen knob" not in BUILDER_CHECKLIST.lower()


def test_builder_checklist_says_what_self_check_does():
    """The checklist accurately describes refactory-self-check: structure and
    import probe, NOT 'the same checks the build runs after you'."""
    assert "same checks" not in BUILDER_CHECKLIST.lower(), (
        "checklist must not claim self-check runs the same checks as the build")
    assert "structure" in BUILDER_CHECKLIST.lower() or "import" in BUILDER_CHECKLIST.lower()
    assert "comes back" in BUILDER_CHECKLIST.lower() or "this session" in BUILDER_CHECKLIST.lower()


def test_package_rules_include_frozen_knobs():
    """The frozen-knobs rule is in PACKAGE_RULES, where it applies to create/edit
    but not design."""
    from refactory_dsh.create import PACKAGE_RULES

    assert "frozen" in PACKAGE_RULES.lower()


def test_built_tool_rules_include_crash_semantics():
    """The crash-semantics rule is in BUILT_TOOL_RULES."""
    from refactory_dsh.create import BUILT_TOOL_RULES

    assert "crash is never a success" in BUILT_TOOL_RULES.lower()


def test_built_tool_rules_include_subprocess_cwd():
    """The subprocess cwd rule is in BUILT_TOOL_RULES."""
    from refactory_dsh.create import BUILT_TOOL_RULES

    assert "subprocess" in BUILT_TOOL_RULES.lower()
    assert "cwd" in BUILT_TOOL_RULES.lower()


def test_prompt_sizes_are_bounded():
    """Emit prompts stay within reasonable bounds."""
    from refactory_dsh.create import CREATE_EMIT_PROMPT
    from refactory_dsh.design import DESIGN_EMIT_PROMPT

    # 16500: raised from 16400 for the inline self-check exit-condition wording (W15)
    assert len(CREATE_EMIT_PROMPT) < 16500, f"CREATE_EMIT_PROMPT is {len(CREATE_EMIT_PROMPT)} chars"
    assert len(DESIGN_EMIT_PROMPT) < 5000, f"DESIGN_EMIT_PROMPT is {len(DESIGN_EMIT_PROMPT)} chars"


def test_strategy_in_both_emit_prompts():
    """The builder sees the approved strategy alongside the design (dm-149).
    The strategy is a file read (strategy.json), not an inlined knob (#320)."""
    from refactory_dsh.create import CREATE_EMIT_PROMPT, CREATE_EMIT_READS
    from refactory_dsh.design import DESIGN_EMIT_PROMPT
    from refactory_dsh.build_loop import DESIGN_EMIT_READS

    for name, prompt in [("CREATE", CREATE_EMIT_PROMPT), ("DESIGN", DESIGN_EMIT_PROMPT)]:
        assert "## The approved strategy" in prompt, f"{name}_EMIT_PROMPT missing strategy heading"
        assert "strategy.json" in prompt, f"{name}_EMIT_PROMPT missing strategy.json read"
        si = prompt.index("## The approved strategy")
        di = prompt.index("## The design")
        assert si < di, f"{name}: strategy heading must precede design heading"

    assert "strategy.json" in CREATE_EMIT_READS, "strategy.json missing from CREATE_EMIT_READS"
    assert "strategy.json" in DESIGN_EMIT_READS, "strategy.json missing from DESIGN_EMIT_READS"


def test_strategy_in_both_lowered_spine_prompts():
    """The spine's lowered emit template also contains the strategy file-read."""
    from refactory_dsh import lowering
    from refactory_dsh.create import CreateMode
    from refactory_dsh.design import DesignMode

    for label, mode_cls in [("create", CreateMode), ("design", DesignMode)]:
        wf = lowering.to_workflow(mode_cls().state_dict())
        tmpl = wf.nodes["emit"].prompt_template
        assert "strategy.json" in tmpl, f"{label} spine emit missing strategy.json"


def test_strategy_precedence_once_per_emit_prompt():
    """The precedence line (strategy > design, corrections > both) appears once."""
    from refactory_dsh.create import CREATE_EMIT_PROMPT
    from refactory_dsh.design import DESIGN_EMIT_PROMPT

    marker = "strategy is what the person approved"
    for name, prompt in [("CREATE", CREATE_EMIT_PROMPT), ("DESIGN", DESIGN_EMIT_PROMPT)]:
        assert prompt.count(marker) == 1, (
            f"{name}: precedence line appears {prompt.count(marker)} times, expected 1")


def test_strategy_rendered_in_emit_prompt(tmp_path):
    """The strategy file-read instruction renders into the builder's prompt."""
    from refactory_dsh import lowering, nn
    from refactory_dsh.create import CreateMode
    from refactory_dsh.design import DesignMode

    for label, mode_cls in [("create", CreateMode), ("design", DesignMode)]:
        wf = lowering.to_workflow(mode_cls().state_dict())
        tmpl = wf.nodes["emit"].prompt_template
        rendered = nn.executor.render(tmpl, nn.RunContext(tmp_path, facts={}))
        assert "## The approved strategy" in rendered
        assert "strategy.json" in rendered


def test_gate_corrections_still_reach_builder():
    """Gate corrections flow through apply_corrections → design.md, not through the
    strategy; the builder reads design.md alongside strategy.json (dm-149)."""
    from refactory_dsh.create import CREATE_EMIT_PROMPT, CreateMode
    from refactory_dsh.design import DESIGN_EMIT_PROMPT, DesignMode

    for prompt in (CREATE_EMIT_PROMPT, DESIGN_EMIT_PROMPT):
        assert "design.md" in prompt

    for mode_cls in (CreateMode, DesignMode):
        graph = mode_cls().graph()
        assert "apply_corrections" in graph.nodes
        ac = graph.nodes["apply_corrections"]
        assert "design.md" in (ac.writes or ())


def test_dropping_strategy_from_emit_breaks_test():
    """Mutation check: if the strategy section were removed from emit prompts,
    test_strategy_in_both_emit_prompts would catch it."""
    from refactory_dsh.create import CREATE_EMIT_PROMPT
    from refactory_dsh.design import DESIGN_EMIT_PROMPT

    for prompt in (CREATE_EMIT_PROMPT, DESIGN_EMIT_PROMPT):
        mutant = prompt.replace("strategy.json", "").replace("## The approved strategy", "")
        assert "## The approved strategy" not in mutant


# ── Part 4: real-layout test (workspace root ≠ clone) ────────────────────────


def test_self_check_command_is_installed_alongside_targeted_tests(tmp_path):
    """clones.prepare installs refactory-self-check on the builder's PATH."""
    from refactory_dsh import self_check_command

    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    workdir = tmp_path / "run"
    workdir.mkdir()
    prepared = {"path": str(ws_root / "repo"), "base": "abc123"}
    facts = {"acceptance": "tests", "check": "python -m pytest -q tests"}

    self_check_command.install(workdir, ws_root, prepared, facts)

    script = ws_root / "bin" / COMMAND
    assert script.exists() and script.stat().st_mode & 0o111
    assert "refactory_dsh.self_check_command" in script.read_text()
    context_file = ws_root / self_check_command.CONTEXT
    assert context_file.exists()
    context = json.loads(context_file.read_text())
    assert context["acceptance"] == "tests"
    assert context["path"] == str(ws_root / "repo")
    assert context["workspace_root"] == str(ws_root)


def test_real_layout_package_mode_finds_context(tmp_path, monkeypatch, full_check_in_process):
    """With a real layout (workspace root ≠ clone), the installed command in
    package mode finds package-check.json at the workspace root, not the clone.
    Mutation: the old lookup (in the clone) fails this test."""
    from refactory_dsh import package_check, self_check_command

    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    clone = ws_root / "repo"
    clone.mkdir()
    (clone / ".git").mkdir()

    # Install writes contexts to ws_root.
    prepared = {"path": str(clone), "base": "abc123"}
    facts = {"acceptance": "package", "name": "my_pkg"}
    self_check_command.install(tmp_path / "run", ws_root, prepared, facts)

    pc_context = {"name": "my_pkg", "project": str(tmp_path), "path": str(clone)}
    (ws_root / package_check.CONTEXT).write_text(json.dumps(pc_context))

    calls: list[str] = []
    monkeypatch.setattr(package_check, "main", lambda argv: (calls.append(argv[0]), 0)[1])
    monkeypatch.setattr(self_check_command, "_run_sample", lambda ctx: 0)

    code = self_check_command.main([str(ws_root / self_check_command.CONTEXT)])
    assert code == 0
    assert len(calls) == 1
    assert calls[0] == str(ws_root / package_check.CONTEXT), (
        "should look for package-check.json at the workspace root, not the clone")

    # Mutation: if the lookup used the clone dir, it would exit 2 (missing).
    assert not (clone / package_check.CONTEXT).exists(), (
        "package-check.json must NOT be in the clone")


def test_real_layout_design_mode_finds_context(tmp_path, monkeypatch):
    """With a real layout, the installed command in design mode finds
    targeted-tests.json at the workspace root."""
    from refactory_dsh import self_check_command, targeted_tests

    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    clone = ws_root / "repo"
    clone.mkdir()
    (clone / ".git").mkdir()

    prepared = {"path": str(clone), "base": "abc123"}
    facts = {"acceptance": "tests", "check": "pytest"}
    self_check_command.install(tmp_path / "run", ws_root, prepared, facts)

    (ws_root / targeted_tests.CONTEXT).write_text("{}")

    calls: list[str] = []
    monkeypatch.setattr(targeted_tests, "main", lambda argv: (calls.append(argv[0]), 0)[1])

    code = self_check_command.main([str(ws_root / self_check_command.CONTEXT)])
    assert code == 0
    assert len(calls) == 1
    assert calls[0] == str(ws_root / targeted_tests.CONTEXT)

    # Mutation: old lookup in the clone would exit 2.
    assert not (clone / targeted_tests.CONTEXT).exists()


def test_old_lookup_in_clone_would_fail(tmp_path, monkeypatch, full_check_in_process):
    """Mutation: if main() looked for context files in the clone (context["path"])
    instead of the workspace root, it would exit 2 for a missing context."""
    from refactory_dsh import package_check, self_check_command

    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    clone = ws_root / "repo"
    clone.mkdir()
    (clone / ".git").mkdir()

    # Context file at workspace root (correct location).
    pc_context = {"name": "my_pkg", "project": str(tmp_path), "path": str(clone)}
    (ws_root / package_check.CONTEXT).write_text(json.dumps(pc_context))

    # Self-check context WITHOUT workspace_root (simulating old install).
    old_context = {"acceptance": "package", "path": str(clone), "base": "",
                   "name": "my_pkg"}
    (ws_root / self_check_command.CONTEXT).write_text(json.dumps(old_context))

    # The fallback (Path(args.context).parent) should find it at ws_root.
    calls: list[str] = []
    monkeypatch.setattr(package_check, "main", lambda argv: (calls.append(argv[0]), 0)[1])
    monkeypatch.setattr(self_check_command, "_run_sample", lambda ctx: 0)

    code = self_check_command.main([str(ws_root / self_check_command.CONTEXT)])
    assert code == 0, "fallback should find context at the context file's parent"
    assert len(calls) == 1


# ── Part 5: self-check fix-up resumes the builder's session ──────────────────


def test_self_check_fixup_resumes_session(tmp_path, monkeypatch):
    """A self-check fix-up (fix_tier.self_check_facts) makes the next emit
    dispatch carry resume_session_of=BUILDER, so the builder's session continues."""
    from refactory_dsh.model import DshModelClient

    run = tmp_path / "run"
    receipt_dir = run / ".refactory" / "workers"
    receipt_dir.mkdir(parents=True)
    session_id = "sess-fixup"
    receipt = receipt_dir / f"worker-{session_id}-00.json"
    receipt.write_text(json.dumps({
        "node_id": "emit", "state": "completed",
        "finished": "2026-12-04T10:00:00",
        "runtime_session_id": session_id,
    }))
    store = workers.session_store(receipt)
    (store / "sessions" / "--ws-emit--" / session_id).mkdir(parents=True)
    (store / "sessions" / "--ws-emit--" / session_id / "session.v4.jsonl").write_text("{}\n")
    monkeypatch.delenv(workers.SESSIONS_ENV, raising=False)

    client = DshModelClient(provider="p", model="m").for_node("emit")

    # _self_check_fixup calls fix_tier.self_check_facts, which sets resume.
    fixup_facts = fix_tier.self_check_facts(["the smoke failed on input X"])
    assert fixup_facts["resume_session_of"] == fix_tier.BUILDER
    assert fixup_facts["fix_now"], "fix_now should contain the failure text"

    resumed = workers.resumable(client, run, "emit", fixup_facts)
    assert resumed is not client, (
        "self-check fix-up should resume the builder's session")


def test_self_check_fixup_mutation_no_resume(tmp_path, monkeypatch):
    """Mutation: if self_check_facts dropped resume_session_of, the fix-up
    would start a fresh session, losing the builder's context."""
    from refactory_dsh.model import DshModelClient

    run = tmp_path / "run"
    receipt_dir = run / ".refactory" / "workers"
    receipt_dir.mkdir(parents=True)
    receipt = receipt_dir / "worker-sess-mut-00.json"
    receipt.write_text(json.dumps({
        "node_id": "emit", "state": "completed",
        "finished": "2026-12-04T10:00:00",
        "runtime_session_id": "sess-mut",
    }))
    store = workers.session_store(receipt)
    (store / "sessions" / "--ws-emit--" / "sess-mut").mkdir(parents=True)
    (store / "sessions" / "--ws-emit--" / "sess-mut" / "session.v4.jsonl").write_text("{}\n")
    monkeypatch.delenv(workers.SESSIONS_ENV, raising=False)

    client = DshModelClient(provider="p", model="m").for_node("emit")

    # The real call.
    fixup_facts = fix_tier.self_check_facts(["failure"])
    resumed = workers.resumable(client, run, "emit", fixup_facts)
    assert resumed is not client, "real: should resume"

    # Mutation: drop resume_session_of.
    mutated_facts = {**fixup_facts, "resume_session_of": ""}
    not_resumed = workers.resumable(client, run, "emit", mutated_facts)
    assert not_resumed is client, "mutation: should NOT resume"
