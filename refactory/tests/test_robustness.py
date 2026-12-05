"""Tests for the robustness hardening: R1, R2, R3, R5, R6 and R9.

Each test uses scripted commands that kill themselves with a signal;
none depends on the lab's LXCFS.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import base_check, delivery, design_ops, nn, sandbox, worktree
from refactory_dsh import authoring_evidence as evidence
from refactory_dsh import design_contract
from refactory_dsh.create_ops import repair
from refactory_dsh.fast_ops import _repair as fast_repair
from refactory_dsh.nn import Verdict
from refactory_dsh.design import DesignMode
from tests_support import (DESIGN_DOC_ANSWER,
                           PITFALLS_ANSWER, RESEARCH_ANSWER,
                           REVIEW_ANSWERS,
                           FakeModel as _FakeModel,
                           git_repo as _git_repo, render as _render)

# ── helpers ────────────────────────────────────────────────────────────────


#: A design run plans its delivery by asking gh for its login, so it asks the fake (dm-271).
pytestmark = pytest.mark.usefixtures("fake_gh")


def _git_init(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", str(path)], capture_output=True, check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "t@t"],
                   capture_output=True, check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "T"],
                   capture_output=True, check=True)
    return path


def _commit_file(repo: Path, name: str, text: str) -> str:
    (repo / name).write_text(text)
    subprocess.run(["git", "-C", str(repo), "add", name],
                   capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", f"add {name}"],
                   capture_output=True, check=True)
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()


def _make_worktree(repo: Path, run_dir: Path, base: str) -> worktree.Worktree:
    """Create a real worktree and record it, returning the descriptor."""
    run_dir.mkdir(parents=True, exist_ok=True)
    found = worktree.create(repo, base, "test00000000", run_dir)
    return found


def _with_attempt(found: worktree.Worktree) -> worktree.Worktree:
    """``found`` with one attempt committed on its branch."""
    import dataclasses

    return dataclasses.replace(found, head=_commit_file(Path(found.path), "attempt.txt", "built\n"))


class _Ctx:
    """Minimal RunContext stand-in for unit-level tests."""

    def __init__(self, workdir: Path, *, facts: dict | None = None,
                 knobs: dict | None = None, files: dict | None = None):
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.facts: dict[str, Any] = dict(facts or {})
        self.knobs_dict: dict[str, Any] = dict(knobs or {})
        self._files: dict[str, str] = dict(files or {})
        self.budget = None
        self.enforce_writes = False
        self._produced: set[str] = set()
        self._declared_facts: tuple[str, ...] = ()

    def knob(self, name: str, default: Any = None) -> Any:
        return self.knobs_dict.get(name, default)

    def set_fact(self, name: str, value: Any) -> None:
        self.facts[name] = value
        self._produced.add(name)

    def exists(self, name: str) -> bool:
        if name in self._files:
            return True
        return (self.workdir / name).exists()

    def read_text(self, name: str) -> str:
        if name in self._files:
            return self._files[name]
        return (self.workdir / name).read_text()

    def write_text(self, name: str, text: str) -> Path:
        target = self.workdir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        return target

    def write_json(self, name: str, payload: Any) -> Path:
        return self.write_text(name, json.dumps(payload, indent=2, default=str))

    def read_json(self, name: str, default: Any = None) -> Any:
        p = self.workdir / name
        if not p.exists():
            return default
        try:
            return json.loads(p.read_text())
        except json.JSONDecodeError:
            return default


# ── R1: is_signal_crash helper ─────────────────────────────────────────────


def test_is_signal_crash_direct_signal():
    """A direct signal (rc < 0) is classified as a crash."""
    result = sandbox.SandboxResult(ok=False, returncode=-6)
    crashed, label = sandbox.is_signal_crash(result)
    assert crashed is True
    assert "SIGABRT" in label


def test_is_signal_crash_shell_wrapped():
    """A shell-wrapped SIGABRT (exit 134) is classified as a crash."""
    result = sandbox.SandboxResult(ok=False, returncode=134)
    crashed, label = sandbox.is_signal_crash(result)
    assert crashed is True
    assert "SIGABRT" in label


def test_is_signal_crash_normal_exit():
    """A normal non-zero exit is not a crash."""
    result = sandbox.SandboxResult(ok=False, returncode=1)
    crashed, label = sandbox.is_signal_crash(result)
    assert crashed is False
    assert label == ""


def test_is_signal_crash_none_returncode():
    """A None returncode is not a crash."""
    result = sandbox.SandboxResult(ok=False, returncode=None)
    crashed, label = sandbox.is_signal_crash(result)
    assert crashed is False


# ── R1: signal-killed install (via scripted design run) ────────────────────


def _design_answers(*emits: str) -> list[str]:
    """Every answer a design run needs, in the order its graph asks."""
    return [RESEARCH_ANSWER, "one plan",
            DESIGN_DOC_ANSWER, *emits,
            *REVIEW_ANSWERS[:2], REVIEW_ANSWERS[2]]


def _design_run(workdir, model, target):
    """Run a scripted design run, like the design-worktree tests do."""
    return DesignMode().run(
        workdir, model=model,
        verdicts={"gate_strategy": "proceed"},
        task={"name": "r1_test", "brief": "a tool", "check": "python tool.py",
              "target": str(target)},
    )


def test_signal_killed_install_once_then_passing_spends_no_attempt(tmp_path, monkeypatch):
    """An install killed by SIGABRT once, then passing, spends no attempt.

    Driven as a scripted design run.  The stub uv is a shell script whose child
    aborts — it exits 134, as ./install.sh did in the b27a incident.
    run_command retries once internally; the retry sees the flag file, creates
    .venv normally and exits 0.  The run completes with one attempt.
    """
    counter_dir = tempfile.mkdtemp(prefix="r1_")
    counter_file = os.path.join(counter_dir, "counter")

    repo = _git_repo(tmp_path / "repo")
    (repo / "pyproject.toml").write_text("[project]\nname = 'app'\n")
    subprocess.run(["git", "-C", str(repo), "add", "pyproject.toml"],
                   capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "manifest"],
                   capture_output=True, check=True)

    # Stub uv: shell-wrapped command whose child aborts (exits 134) once, then
    # creates .venv and passes.  The counter file tracks calls across retries.
    stub_bin = tmp_path / "stub_bin"
    stub_bin.mkdir()
    uv_script = stub_bin / "uv"
    uv_script.write_text(
        f"#!/bin/sh\n"
        f'f="{counter_file}"\n'
        f'n=0; [ -f "$f" ] && n=$(cat "$f")\n'
        f'n=$((n + 1)); echo $n > "$f"\n'
        f'if [ $n -le 1 ]; then\n'
        f'  exec sh -c "kill -ABRT \\$\\$"\n'
        f'fi\n'
        f'mkdir -p .venv/bin\n'
        f"printf '#!/bin/sh\\necho stub-python\\n' > .venv/bin/python\n"
        f'chmod +x .venv/bin/python\n'
    )
    uv_script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{stub_bin}{os.pathsep}{os.environ['PATH']}")

    emit = _render({"tool.py": "print('built')\n"})
    result = _design_run(tmp_path / "run", _FakeModel(_design_answers(emit)), repo)
    assert result.exit_ok, f"run failed unexpectedly: {result.error}"
    found = worktree.recorded(tmp_path / "run")
    count = subprocess.run(
        ["git", "-C", str(found.target), "rev-list", "--count",
         f"{found.base}..{found.branch}"],
        capture_output=True, text=True, check=True).stdout.strip()
    assert count == "1", f"expected 1 attempt (no extra from crash), got {count}"


def test_shell_wrapped_install_crash_once_then_passing(tmp_path, monkeypatch):
    """A shell-wrapped command (./install.sh) whose child aborts and that exits 134
    is retried once and the run goes on (R1, correction 7).

    This is the case this run exists for: b27a's ./install.sh (a setup command)
    called pnpm, which was killed by SIGABRT, and the shell exited 134.
    """
    counter_dir = tempfile.mkdtemp(prefix="r1sw_")
    counter_file = os.path.join(counter_dir, "counter")

    repo = _git_repo(tmp_path / "repo")
    (repo / "pyproject.toml").write_text("[project]\nname = 'app'\n")
    subprocess.run(["git", "-C", str(repo), "add", "pyproject.toml"],
                   capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "manifest"],
                   capture_output=True, check=True)

    stub_bin = tmp_path / "stub_bin"
    stub_bin.mkdir()
    uv_script = stub_bin / "uv"
    # Exits 134 (shell-wrapped SIGABRT) on first two calls, then passes.
    # run_command retries once, so 2 calls = one retry cycle that fails;
    # but we want it to pass, so crash only once.
    uv_script.write_text(
        f"#!/bin/sh\n"
        f'f="{counter_file}"\n'
        f'n=0; [ -f "$f" ] && n=$(cat "$f")\n'
        f'n=$((n + 1)); echo $n > "$f"\n'
        f'if [ $n -le 1 ]; then exit 134; fi\n'
        f'mkdir -p .venv/bin\n'
        f"printf '#!/bin/sh\\necho stub-python\\n' > .venv/bin/python\n"
        f'chmod +x .venv/bin/python\n'
    )
    uv_script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{stub_bin}{os.pathsep}{os.environ['PATH']}")

    emit = _render({"tool.py": "print('built')\n"})
    result = _design_run(tmp_path / "run", _FakeModel(_design_answers(emit)), repo)
    assert result.exit_ok, f"run failed unexpectedly: {result.error}"


def test_shell_wrapped_install_crash_twice_ends_in_a_draft_naming_the_signal(tmp_path,
                                                                            monkeypatch):
    """A shell-wrapped command that always exits 134 stops the build loop as
    infrastructure naming the signal (R1, correction 7), in a draft (D13).

    run_command retries once — exit 134 is in _AMBIGUOUS_SHELL_EXITS.
    After the retry the exit code is still 134, so is_signal_crash detects it,
    the return code is normalised to -6, and the build loop stops: no code
    repair, and a draft rather than a run with no pull request.
    """
    repo = _git_repo(tmp_path / "repo")
    (repo / "pyproject.toml").write_text("[project]\nname = 'app'\n")
    subprocess.run(["git", "-C", str(repo), "add", "pyproject.toml"],
                   capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "manifest"],
                   capture_output=True, check=True)

    stub_bin = tmp_path / "stub_bin"
    stub_bin.mkdir()
    uv_script = stub_bin / "uv"
    uv_script.write_text("#!/bin/sh\nexit 134\n")
    uv_script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{stub_bin}{os.pathsep}{os.environ['PATH']}")

    emit = _render({"tool.py": "print('built')\n"})
    model = _FakeModel(_design_answers(emit, emit))
    result = _design_run(tmp_path / "run", model, repo)
    assert result.exit_ok, result.error
    draft = result.facts["draft_delivery"]
    assert "was killed by signal 6" in draft["reason"], draft
    assert draft["check_failure"].startswith("code repair was not attempted"), draft
    assert sum("Write the artifact `" in prompt for prompt in model.prompts) == 1


def test_signal_killed_install_twice_ends_in_a_draft_naming_the_signal(tmp_path, monkeypatch):
    """An install killed twice stops the build loop as infrastructure naming the
    signal, in a draft (D13).

    Driven as a scripted design run.  The stub uv always crashes with SIGABRT
    (direct signal).  run_command retries once, gets another crash.
    is_signal_crash detects it and normalises the return code.
    """
    repo = _git_repo(tmp_path / "repo")
    (repo / "pyproject.toml").write_text("[project]\nname = 'app'\n")
    subprocess.run(["git", "-C", str(repo), "add", "pyproject.toml"],
                   capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "manifest"],
                   capture_output=True, check=True)

    # Stub uv: always crashes with SIGABRT.
    stub_bin = tmp_path / "stub_bin"
    stub_bin.mkdir()
    uv_script = stub_bin / "uv"
    uv_script.write_text("#!/bin/sh\nkill -ABRT $$\n")
    uv_script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{stub_bin}{os.pathsep}{os.environ['PATH']}")

    emit = _render({"tool.py": "print('built')\n"})
    model = _FakeModel(_design_answers(emit, emit))
    result = _design_run(tmp_path / "run", model, repo)
    assert result.exit_ok, result.error
    draft = result.facts["draft_delivery"]
    assert "was killed by signal 6" in draft["reason"], draft
    assert draft["check_failure"].startswith("code repair was not attempted"), draft
    assert sum("Write the artifact `" in prompt for prompt in model.prompts) == 1


# ── R2: base comparison crash → rebuild from scratch ───────────────────────


def test_base_crash_rebuilt_from_scratch(tmp_path, monkeypatch):
    """A base comparison whose setup crashes is rebuilt from scratch (R2).

    The scripted setup uses a counter file outside HOME.  run_command retries
    once internally, so the counter must reach 2 for the crash to survive the
    retry.  On the rebuild attempt the counter is already past 2, so setup passes.
    """
    counter_dir = tempfile.mkdtemp(prefix="r2_")
    counter_file = os.path.join(counter_dir, "counter")

    repo = _git_init(tmp_path / "repo")
    base = _commit_file(repo, "app.py", "print('app')\n")
    run_dir = tmp_path / "run"
    found = _make_worktree(repo, run_dir, base)

    # The setup script crashes on the first two calls (counter < 3), then passes.
    # run_command retries once: so first _try_base call sees crash+crash → signal crash.
    # After rebuild, counter is at 2, the third call passes.
    setup_cmd = (
        f'bash -c \''
        f'f="{counter_file}"; '
        f'n=0; [ -f "$f" ] && n=$(cat "$f"); '
        f'n=$((n + 1)); echo $n > "$f"; '
        f'if [ $n -le 2 ]; then kill -ABRT $$; fi'
        f'\''
    )

    ctx = _Ctx(run_dir, facts={"setup": setup_cmd, "generate": "", "check": "true"})
    # Write worktree.json so recorded() finds it.
    wt_record = run_dir / ".refactory" / "worktree.json"
    wt_record.parent.mkdir(parents=True, exist_ok=True)
    wt_record.write_text(json.dumps({
        "path": found.path, "branch": found.branch, "base": found.base,
        "head": found.head, "target": found.target, "run": str(run_dir),
    }))

    result = base_check.run_base_check(ctx, "true", timeout=60)
    # After rebuild, the base should prepare successfully.
    assert result.environment_failure is None, (
        f"expected no environment failure after rebuild, got: {result.environment_failure}"
    )


def test_base_cannot_be_prepared_continues(tmp_path, monkeypatch):
    """A base that cannot be prepared lets the run continue with a note (R2).

    After the double crash, HOME and the base worktree are discarded so the
    next check gets a fresh start (correction 5: b27a rerun scenario).
    """
    counter_dir = tempfile.mkdtemp(prefix="r2b_")
    counter_file = os.path.join(counter_dir, "counter")

    repo = _git_init(tmp_path / "repo")
    base = _commit_file(repo, "app.py", "print('app')\n")
    run_dir = tmp_path / "run"
    found = _make_worktree(repo, run_dir, base)

    # The setup script always crashes (exit 134, shell-wrapped SIGABRT).
    setup_cmd = "bash -c 'exit 134'"

    ctx = _Ctx(run_dir, facts={"setup": setup_cmd, "generate": "", "check": "true"})
    wt_record = run_dir / ".refactory" / "worktree.json"
    wt_record.parent.mkdir(parents=True, exist_ok=True)
    wt_record.write_text(json.dumps({
        "path": found.path, "branch": found.branch, "base": found.base,
        "head": found.head, "target": found.target, "run": str(run_dir),
    }))

    result = base_check.run_base_check(ctx, "true", timeout=60)
    # Double failure: environment_failure is set.
    assert result.environment_failure is not None

    # Verify it is NOT cached (later checks get a fresh attempt).
    cached = base_check._read_cache(
        run_dir,
        base_check.cache_key(found.base, setup_cmd, "", "true"),
    )
    assert cached is None, "a crashed base result must not be cached"

    # R2 correction 5: HOME and base worktree must be discarded after double
    # crash so the next check does not reuse a half-installed state.
    base_home = run_dir / ".refactory" / "base-check-home"
    assert not base_home.exists(), "base-check-home should be discarded after double crash"


def test_base_double_crash_then_clean_check(tmp_path, monkeypatch):
    """A setup that leaves a marker in HOME before crashing makes the next
    check's setup exit 1 if HOME is reused.  After R2's double-crash discard,
    the next check gets a fresh HOME and succeeds (correction 5).
    """
    counter_dir = tempfile.mkdtemp(prefix="r2c_")
    counter_file = os.path.join(counter_dir, "counter")

    repo = _git_init(tmp_path / "repo")
    base = _commit_file(repo, "app.py", "print('app')\n")
    run_dir = tmp_path / "run"
    found = _make_worktree(repo, run_dir, base)

    # Setup: leaves a marker in HOME, then crashes (exit 134).
    # On reuse, the marker would cause exit 1 (deterministic failure).
    setup_cmd = (
        f'bash -c \''
        f'f="{counter_file}"; '
        f'n=0; [ -f "$f" ] && n=$(cat "$f"); '
        f'n=$((n + 1)); echo $n > "$f"; '
        f'mkdir -p "$HOME/.marker_dir"; echo $n > "$HOME/.marker_dir/state"; '
        f'if [ $n -le 4 ]; then exit 134; fi'
        f'\''
    )

    wt_record = run_dir / ".refactory" / "worktree.json"
    wt_record.parent.mkdir(parents=True, exist_ok=True)
    wt_record.write_text(json.dumps({
        "path": found.path, "branch": found.branch, "base": found.base,
        "head": found.head, "target": found.target, "run": str(run_dir),
    }))

    # First check: double crash, continues without excusals.
    ctx1 = _Ctx(run_dir, facts={"setup": setup_cmd, "generate": "", "check": "true"})
    result1 = base_check.run_base_check(ctx1, "true", timeout=60)
    assert result1.environment_failure is not None

    # Second check: because HOME was discarded, setup runs in a clean HOME.
    # Counter is now at 4, so the 5th call passes.
    ctx2 = _Ctx(run_dir, facts={"setup": setup_cmd, "generate": "", "check": "true"})
    result2 = base_check.run_base_check(ctx2, "true", timeout=60)
    assert result2.environment_failure is None, (
        f"second check should pass after HOME was discarded: {result2.environment_failure}"
    )


# ── R3: generate failure reaches builder (regression test) ─────────────────


def test_generate_failure_attributed_to_change_reaches_builder(tmp_path):
    """A generate failure with exit 1 reaches the builder as code_failure (R3 regression).

    On current main, this already works: check_failure_kind returns 'code_failure'
    for a prep_failure with returncode=1 (not < 0, not 126/127).  This test
    verifies that the path is preserved.
    """
    # Build a SandboxResult as _check_in_worktree returns it when generate fails.
    result = sandbox.SandboxResult(
        ok=False, returncode=1, elapsed_s=0.0,
        prep_failure={"step": "pnpm run docs:generate", "returncode": 1, "timed_out": False},
        stderr="the worktree's environment could not be prepared:\nthe generate command failed",
    )
    kind = evidence.check_failure_kind(result)
    assert kind == "code_failure", f"expected 'code_failure', got {kind!r}"
    # stop_unrepairable does nothing for code_failure — the flow reaches repair().
    evidence.stop_unrepairable(kind, "detail")  # should not raise


def test_generate_failure_with_base_crash_reaches_builder(tmp_path, monkeypatch):
    """b27a regression: the base's setup crashes (SIGABRT) while the attempt's
    generate fails (exit 1).  The generate failure must reach the builder as
    code_failure, not stop the run as 'environment could not be prepared'.

    Driven through a scripted design run (correction 8: the test must drive the
    scenario it sets up).  The setup command crashes on the base (exit 134,
    shell-wrapped SIGABRT).  The generate command fails with exit 1 on the
    attempt.  After R2's rebuild, the base crash is discarded; the generate
    failure reaches the builder.
    """
    counter_dir = tempfile.mkdtemp(prefix="r3_")
    counter_file = os.path.join(counter_dir, "counter")

    repo = _git_repo(tmp_path / "repo")
    # The setup script crashes on its first two calls then passes.
    # On the base, run_command retries once (2 calls), then R2 rebuilds
    # and the third call passes.
    (repo / "setup.sh").write_text(
        f"#!/bin/sh\n"
        f'f="{counter_file}"\n'
        f'n=0; [ -f "$f" ] && n=$(cat "$f")\n'
        f'n=$((n + 1)); echo $n > "$f"\n'
        f'if [ $n -le 2 ]; then exit 134; fi\n'
        f'echo setup ok\n'
    )
    subprocess.run(["chmod", "+x", str(repo / "setup.sh")], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "setup.sh"],
                   capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "add setup"],
                   capture_output=True, check=True)

    # The emit adds a generate command that fails.
    emit = _render({"tool.py": "print('built')\n"})
    result = DesignMode().run(
        tmp_path / "run",
        model=_FakeModel(_design_answers(emit, emit)),
        verdicts={"gate_strategy": "proceed"},
        task={"name": "r3_test", "brief": "a tool", "check": "python tool.py",
              "target": str(repo), "setup": "sh setup.sh",
              "generate": "bash -c 'echo generate failed; exit 1'"},
    )
    # The run should reach the builder (attempt used) or fail with the generate
    # failure, not stop as "environment could not be prepared".
    error = result.error or ""
    assert "environment could not be prepared" not in error.lower() or result.facts.get("attempts_used"), (
        f"the generate failure should reach the builder, not stop as environment: {error}"
    )


# ── R5: repair feedback includes [left] sites and broken guarantees ────────


def test_repair_feedback_includes_left_sites_and_broken_guarantees(tmp_path):
    """A check failure's feedback names the design's [left] sites and broken guarantees."""
    design_md = (
        "# Test design\n\n"
        "## Summary\n\nA summary.\n\n"
        "## Rule and sites\n\n"
        "- `worktree.py:473-493` — `_require_current`. [left: the safety check is correct]\n"
        "- `sandbox.py:48-51` — `_AMBIGUOUS_SHELL_EXITS`. [changed: new helper]\n\n"
        "## Docs\n\n- docs/hardening.md\n\n"
        "## Changes\n\n- refactory/refactory_dsh/sandbox.py\n"
    )

    repo = _git_init(tmp_path / "repo")
    base = _commit_file(repo, "app.py", "print('app')\n")
    run_dir = tmp_path / "run"
    found = _make_worktree(repo, run_dir, base)
    # Write design.md so check_artifact can read it.
    (run_dir / "design.md").write_text(design_md)

    # Build a FilteredCheckResult with base_failures and base_complete set.
    filtered = base_check.FilteredCheckResult(
        all_excused=False,
        inherited=set(),
        new_failures={"tests/test_guard.py::test_guard"},
        new_failure_detail="FAILED tests/test_guard.py::test_guard",
        inherited_detail="",
        base_environment_failure=None,
        guardedness=None,
        base_failures=set(),  # test_guard is not in base failures
        base_complete=True,
    )

    # Build a result that has the test failure in its output.
    result = sandbox.SandboxResult(
        ok=False, returncode=1,
        stdout="FAILED tests/test_guard.py::test_guard\n= 1 failed in 0.5s =",
        stderr="",
    )

    # The guidance the whole check gives the builder, from the real code (`_full_check`'s).
    ctx = nn.RunContext(run_dir, facts={"name": "test_design", "brief": "make the guard strict",
                                        "gate_corrections": "- keep the safety check"})
    guidance = design_ops._check_failure_guidance(ctx, result, filtered, found)
    lines = guidance.splitlines()
    left_lines = [line for line in lines if line.startswith("Design constraint:")]
    guarantee_lines = [line for line in lines if line.startswith("Broken guarantee:")]

    assert left_lines, "should have at least one [left] site"
    assert any("the safety check is correct" in line for line in left_lines)
    assert guarantee_lines == ["Broken guarantee: tests/test_guard.py::test_guard passes on the "
                               "base but fails on this attempt."]
    assert "the attempt must not break it" not in guidance
    # dm-270: beside them, the brief and the corrections, and when to update a test instead.
    assert "## Brief\nmake the guard strict" in guidance
    assert "## Approved corrections\n- keep the safety check" in guidance
    assert "update the test, keeping what it guards" in guidance
    # A test the attempt's own diff touches is not a broken guarantee.
    (Path(found.path) / "tests").mkdir(exist_ok=True)
    (Path(found.path) / "tests" / "test_guard.py").write_text("def test_guard():\n    assert False\n")
    subprocess.run(["git", "-C", found.path, "add", "-A"], check=True, capture_output=True)
    subprocess.run(["git", "-C", found.path, "-c", "user.email=t@e", "-c", "user.name=t", "commit",
                    "-qm", "touch the test"], check=True, capture_output=True)
    touched = design_ops._check_failure_guidance(ctx, result, filtered, found)
    assert "Broken guarantee" not in touched and "Design constraint" in touched


def test_vitest_broken_guarantee_detected(tmp_path):
    """A vitest-style failure ID (with ' > ' separator) is correctly detected
    as a broken guarantee when the test file was not changed by the attempt."""
    vitest_id = "packages/foo/tests/bar.spec.ts > Suite > test name"
    # _test_file should extract the file path from the vitest ID.
    test_file = base_check._test_file(vitest_id)
    assert test_file == "packages/foo/tests/bar.spec.ts", f"expected vitest file, got {test_file!r}"

    # Verify the broken-guarantee detection works with vitest IDs.
    attempt_failures = {vitest_id}
    base_failures: set[str] = set()  # test not in base failures
    changed_files: set[str] = set()  # no changed files
    guarantee_lines: list[str] = []
    for failure in sorted(attempt_failures):
        if failure not in base_failures:
            tf = base_check._test_file(failure)
            if tf and tf not in changed_files:
                guarantee_lines.append(f"Broken guarantee: {failure}")
    assert guarantee_lines, "vitest broken guarantee should be detected"
    assert vitest_id in guarantee_lines[0]


# ── R6: converging run gets extra attempt ──────────────────────────────────


def test_converging_run_gets_extra_attempt(tmp_path):
    """A run whose last attempt went from five failures to one gets one more attempt (R6).

    drive repair() through the overall cap path: five failures, then one, then
    a granted fourth attempt.
    """
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    ctx = _Ctx(run_dir, facts={
        "check": "python -m pytest -q tests/",
        "check_failures_history": [
            ["tests/test_a.py::test_a", "tests/test_b.py::test_b",
             "tests/test_c.py::test_c", "tests/test_d.py::test_d",
             "tests/test_e.py::test_e"],
            ["tests/test_a.py::test_a"]],
        "check_blocker_history": [None, None],
        "check_attempts_used": 2,
        "attempts_used": 2,
    }, knobs={"check_attempts": 3, "attempts": 3, "check_attempt_cap": 8})

    feedback = "FAILED tests/test_a.py::test_a\n= 1 failed in 0.5s ="

    # Write files repair() needs.
    ctx.write_text("validation.txt", "")

    # repair() should NOT raise — it should grant the extra attempt.
    result = repair(ctx, [feedback])
    assert isinstance(result, Verdict)
    assert str(result) == "reloop"
    assert ctx.facts.get("convergence_granted") is True
    assert ctx.facts.get("convergence_extras_used") == 1


def test_non_converging_run_exhausts(tmp_path):
    """A run whose failures did not shrink exhausts its attempts."""
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    ctx = _Ctx(run_dir, facts={
        "check": "python -m pytest -q tests/",
        "check_failures_history": [
            ["tests/test_a.py::test_a", "tests/test_b.py::test_b",
             "tests/test_c.py::test_c"],
            ["tests/test_a.py::test_a", "tests/test_b.py::test_b",
             "tests/test_c.py::test_c"]],
        "check_attempts_used": 2,
        "attempts_used": 2,
    }, knobs={"check_attempts": 3, "attempts": 3, "check_attempt_cap": 8})

    feedback = "FAILED tests/test_a.py::test_a\nFAILED tests/test_b.py::test_b\nFAILED tests/test_c.py::test_c\n= 3 failed in 0.5s ="
    ctx.write_text("validation.txt", "")

    with pytest.raises(ValueError, match="check attempts exhausted"):
        repair(ctx, [feedback])


def test_empty_failure_set_is_not_convergence(tmp_path):
    """An empty failure set is not convergence (R6)."""
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    ctx = _Ctx(run_dir, facts={
        "check": "python -m pytest -q tests/",
        "check_failures_history": [
            ["tests/test_a.py::test_a", "tests/test_b.py::test_b",
             "tests/test_c.py::test_c"],
            [],  # empty — no test identifiers found
        ],
        "check_attempts_used": 2,
        "attempts_used": 2,
    }, knobs={"check_attempts": 3, "attempts": 3, "check_attempt_cap": 8})

    feedback = "everything crashed"
    ctx.write_text("validation.txt", "")

    with pytest.raises(ValueError, match="check attempts exhausted"):
        repair(ctx, [feedback])


def test_rolling_convergence_shrinks_across_many_attempts(tmp_path):
    """Failures shrink 5→4→3→2→1 across attempts past the regular 3: every one
    is granted, and the run passes on the next attempt (R6 rolling convergence).

    Driven through repair() with progressive history updates.
    """
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    all_tests = [f"tests/test_{c}.py::test_{c}" for c in "abcde"]
    # Start with 3 regular attempts: 5 failures each time until the 3rd, then
    # shrinking starts.  We simulate the history building up attempt by attempt.
    # Regular attempt 1: 5 failures.  Regular attempt 2: 5 failures.
    # Regular attempt 3 (kind_used=3, at limit): 4 failures → grant #1.
    # Extra attempt 4 (kind_used=4): 3 failures → grant #2.
    # Extra attempt 5 (kind_used=5): 2 failures → grant #3.
    # Extra attempt 6 (kind_used=6): 1 failure → grant #4.
    # Extra attempt 7 (kind_used=7): passes!  (no repair() call)
    failure_counts = [5, 5, 4, 3, 2, 1]
    history: list[list[str]] = []
    blocker_history: list = []

    for i, fc in enumerate(failure_counts):
        ctx = _Ctx(run_dir, facts={
            "check": "python -m pytest -q tests/",
            "check_failures_history": list(history),
            "check_blocker_history": list(blocker_history),
            "check_attempts_used": i,
            "attempts_used": i,
            "convergence_extras_used": max(0, i - 2),
            "convergence_granted": i > 2,
        }, knobs={"check_attempts": 3, "attempts": 3, "check_attempt_cap": 8})
        ctx.write_text("validation.txt", "")

        failures = all_tests[:fc]
        history.append(failures)
        blocker_history.append(None)  # runner completed fully
        ctx.facts["check_failures_history"] = list(history)
        ctx.facts["check_blocker_history"] = list(blocker_history)

        feedback_lines = [f"FAILED {t}" for t in failures]
        feedback_lines.append(f"= {fc} failed in 0.5s =")
        feedback = "\n".join(feedback_lines)

        result = repair(ctx, [feedback])
        assert isinstance(result, Verdict), f"attempt {i+1} should be granted, got raise"
        assert str(result) == "reloop"

    # After all 6 calls, extras_used should be 4 (attempts 3-6 were granted).
    assert ctx.facts.get("convergence_extras_used") == 4


def test_rolling_convergence_stalls(tmp_path):
    """Failures shrink and then stay the same: the run stops at the stall (R6).

    Regular attempts: [5, 5, 4].  Extra attempt: [4] — same as previous, not a
    strict subset.  repair() raises.
    """
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    all_tests = [f"tests/test_{c}.py::test_{c}" for c in "abcde"]

    ctx = _Ctx(run_dir, facts={
        "check": "python -m pytest -q tests/",
        "check_failures_history": [
            all_tests[:5],       # attempt 1: 5
            all_tests[:5],       # attempt 2: 5
            all_tests[:4],       # attempt 3: 4 → granted
            all_tests[:4],       # attempt 4: 4 — stalled
        ],
        "check_blocker_history": [None, None, None, None],
        "check_attempts_used": 3,
        "attempts_used": 3,
        "convergence_extras_used": 1,
    }, knobs={"check_attempts": 3, "attempts": 3, "check_attempt_cap": 8})

    feedback_lines = [f"FAILED {t}" for t in all_tests[:4]]
    feedback_lines.append("= 4 failed in 0.5s =")
    feedback = "\n".join(feedback_lines)
    ctx.write_text("validation.txt", "")

    with pytest.raises(ValueError, match="check attempts exhausted"):
        repair(ctx, [feedback])


def test_rolling_convergence_hits_cap(tmp_path):
    """Failures keep shrinking past 8 attempts: the run stops at the cap of 8,
    saying it reached the cap (R6).
    """
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Build a history where failures shrink every attempt for 8 attempts.
    # 10 test names so we can keep shrinking past 8.
    all_tests = [f"tests/test_{i}.py::test_{i}" for i in range(10)]
    history = [all_tests[:10-i] for i in range(8)]
    blocker_history = [None] * 8

    ctx = _Ctx(run_dir, facts={
        "check": "python -m pytest -q tests/",
        "check_failures_history": history,
        "check_blocker_history": blocker_history,
        "check_attempts_used": 7,
        "attempts_used": 7,
        "convergence_extras_used": 5,
    }, knobs={"check_attempts": 3, "attempts": 3, "check_attempt_cap": 8})

    feedback_lines = [f"FAILED {t}" for t in all_tests[:2]]
    feedback_lines.append("= 2 failed in 0.5s =")
    feedback = "\n".join(feedback_lines)
    ctx.write_text("validation.txt", "")

    with pytest.raises(ValueError, match="check attempt cap"):
        repair(ctx, [feedback])


def test_check_attempt_cap_knob_stops_at_4(tmp_path):
    """Setting check_attempt_cap to 4 stops a converging run at 4 (correction 1)."""
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    all_tests = [f"tests/test_{c}.py::test_{c}" for c in "abcde"]
    # 3 regular + 1 granted = 4.  At attempt 4 (kind_used=4), cap=4 → cap error.
    ctx = _Ctx(run_dir, facts={
        "check": "python -m pytest -q tests/",
        "check_failures_history": [
            all_tests[:5], all_tests[:5], all_tests[:4], all_tests[:3]],
        "check_blocker_history": [None, None, None, None],
        "check_attempts_used": 3,
        "attempts_used": 3,
        "convergence_extras_used": 1,
    }, knobs={"check_attempts": 3, "attempts": 3, "check_attempt_cap": 4})

    feedback_lines = [f"FAILED {t}" for t in all_tests[:3]]
    feedback_lines.append("= 3 failed in 0.5s =")
    feedback = "\n".join(feedback_lines)
    ctx.write_text("validation.txt", "")

    with pytest.raises(ValueError, match="check attempt cap"):
        repair(ctx, [feedback])


def test_new_failure_is_never_granted(tmp_path):
    """A new failure appearing is never granted, even if the set is smaller (R6)."""
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    ctx = _Ctx(run_dir, facts={
        "check": "python -m pytest -q tests/",
        "check_failures_history": [
            ["tests/test_a.py::test_a", "tests/test_b.py::test_b",
             "tests/test_c.py::test_c"],
            # Shrunk to 1, but it's a NEW test not in any prior set.
            ["tests/test_NEW.py::test_NEW"]],
        "check_blocker_history": [None, None],
        "check_attempts_used": 2,
        "attempts_used": 2,
    }, knobs={"check_attempts": 3, "attempts": 3, "check_attempt_cap": 8})

    feedback = "FAILED tests/test_NEW.py::test_NEW\n= 1 failed in 0.5s ="
    ctx.write_text("validation.txt", "")

    with pytest.raises(ValueError, match="check attempts exhausted"):
        repair(ctx, [feedback])


# ── R6: node declarations include convergence facts ───────────────────────


def test_node_declarations_include_convergence_facts():
    """The design, fast and create graph nodes declare the convergence and blocker facts.

    Structural check: verify the produces tuples contain the expected facts.
    """
    from refactory_dsh.design import DesignMode
    from refactory_dsh.fast import DesignFastMode, CreateFastMode
    from refactory_dsh.create import CreateMode

    # Design mode: check node.
    design_graph = DesignMode().build()
    check_node = design_graph.nodes["check"]
    for fact in ("check_failures_history", "check_blocker_history",
                 "convergence_extras_used", "convergence_granted", "base_unavailable"):
        assert fact in check_node.produces, f"design check node missing {fact}"
    assert "check_attempt_cap" in check_node.knobs, "design check node missing check_attempt_cap knob"

    # Design fast mode: focused_check, gate_check and gate_qa nodes.
    fast_graph = DesignFastMode().build()
    fc_node = fast_graph.nodes["focused_check"]
    for fact in ("check_failures_history", "check_blocker_history",
                 "convergence_extras_used", "convergence_granted", "base_unavailable"):
        assert fact in fc_node.produces, f"design_fast focused_check missing {fact}"
    gc_node = fast_graph.nodes["gate_check"]
    for fact in ("convergence_extras_used", "convergence_granted"):
        assert fact in gc_node.produces, f"design_fast gate_check missing {fact}"
    assert "check_attempt_cap" in gc_node.knobs, "design_fast gate_check missing check_attempt_cap knob"
    qa_node = fast_graph.nodes["gate_qa"]
    for fact in ("check_failures_history", "check_blocker_history",
                 "convergence_extras_used", "convergence_granted"):
        assert fact in qa_node.produces, f"design_fast gate_qa missing {fact}"
    assert "check_attempt_cap" in qa_node.knobs, "design_fast gate_qa missing check_attempt_cap knob"

    # Create fast mode: design_fast's pieces, its focused check being the package check.
    cf_graph = CreateFastMode().build()
    cf_check = cf_graph.nodes["focused_check"]
    for fact in ("check_failures_history", "check_blocker_history",
                 "convergence_extras_used", "convergence_granted"):
        assert fact in cf_check.produces, f"create_fast focused_check missing {fact}"
    for fact in ("convergence_extras_used", "convergence_granted"):
        assert fact in cf_graph.nodes["gate_check"].produces, f"create_fast gate_check missing {fact}"

    # Create full mode: design's build loop, so design's check node.
    create_graph = CreateMode().build()
    assert create_graph.nodes["check"].produces == check_node.produces
    assert "check_attempt_cap" in create_graph.nodes["check"].knobs

    # Knob declarations: check_attempt_cap must be declared on the modes.
    assert "check_attempt_cap" in DesignMode.declare(), "design mode missing check_attempt_cap knob"
    assert "check_attempt_cap" in CreateMode.declare(), "create mode missing check_attempt_cap knob"
    assert "check_attempt_cap" in CreateFastMode.declare(), "create_fast mode missing check_attempt_cap knob"
    assert "check_attempt_cap" in DesignFastMode.declare(), "design_fast mode missing check_attempt_cap knob"


def test_node_declarations_enforced_by_executor(tmp_path):
    """Node declarations are enforced by the real executor with write enforcement.

    An undeclared fact write raises ExecutionError.  We construct a RunContext
    with enforce_writes=True and the declared facts from a graph node, then
    call set_fact on an undeclared name and verify it raises.
    """
    from refactory_dsh.design import DesignMode
    from refactory_dsh.nn.executor import RunContext, ExecutionError

    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Get the check node's declared produces.
    design_graph = DesignMode().build()
    check_node = design_graph.nodes["check"]

    ctx = RunContext(run_dir, enforce_writes=True)
    ctx.node_id = "check"
    ctx._declared = check_node.writes
    ctx._declared_facts = check_node.produces

    # Writing a declared fact succeeds.
    ctx.set_fact("base_unavailable", "test")
    ctx.set_fact("check_failures_history", [])
    ctx.set_fact("check_blocker_history", [])
    ctx.set_fact("convergence_extras_used", 0)
    ctx.set_fact("convergence_granted", False)
    # _check_produces should pass with only declared facts.
    ctx._check_produces()

    # Writing an undeclared fact and checking raises ExecutionError.
    ctx.set_fact("totally_undeclared_fact_xyz", "bad")
    with pytest.raises(ExecutionError, match="does not declare"):
        ctx._check_produces()


# ── R1: delivery crash path stops as infrastructure ────────────────────────


def test_delivery_signal_crash_stops_as_infrastructure(tmp_path):
    """A signal crash in delivery's merged-tree check stops the run as
    infrastructure (raises ValueError), not _kept with a push of the reviewed
    commit.  Uses the structured infrastructure flag (correction 6).
    """
    from refactory_dsh.delivery import _deliver, MergeResult
    import refactory_dsh.delivery as _del

    repo = _git_init(tmp_path / "repo")
    reviewed = _commit_file(repo, "f.txt", "a\n")
    run_dir = tmp_path / "run"
    found = _make_worktree(repo, run_dir, reviewed)

    ctx = _Ctx(run_dir, facts={
        "check": "true",
        "generate": "",
        "delivery_plan": {"action": "none", "why": "test"},
    })

    merge_sha = _commit_file(repo, "g.txt", "b\n")
    planned = {
        "repo": "owner/repo", "branch": found.branch,
        "into": "main", "action": "create",
        "pull_request": "", "summary": "test",
        "inputs": {"rev": "", "enabled": True, "owner": "owner",
                   "visibility": "public", "refine": ""},
    }
    # The run's attempt: delivery refuses a branch that changes nothing.
    found_for_test = _with_attempt(worktree.recorded(run_dir))

    original_merge_target = _del._merge_target
    original_check_merged = _del._check_merged

    def fake_merge_target(*args, **kwargs):
        return MergeResult(merge_commit=merge_sha)

    def fake_check_merged(*args, **kwargs):
        return ("merged-tree install killed by SIGABRT", True)

    _del._merge_target = fake_merge_target
    _del._check_merged = fake_check_merged
    try:
        with pytest.raises(ValueError, match="infrastructure failure"):
            _deliver(ctx, found_for_test, planned, title="test")
    finally:
        _del._merge_target = original_merge_target
        _del._check_merged = original_check_merged


def test_delivery_abandoned_signal_crash_stops_as_infrastructure(tmp_path):
    """A signal crash in _merge_target's generate also stops the run as
    infrastructure (raises ValueError) using the structured flag (correction 6).
    """
    from refactory_dsh.delivery import _deliver, MergeResult
    import refactory_dsh.delivery as _del

    repo = _git_init(tmp_path / "repo")
    reviewed = _commit_file(repo, "f.txt", "a\n")
    run_dir = tmp_path / "run"
    found = _make_worktree(repo, run_dir, reviewed)

    ctx = _Ctx(run_dir, facts={
        "check": "true",
        "generate": "",
        "delivery_plan": {"action": "none", "why": "test"},
    })

    planned = {
        "repo": "owner/repo", "branch": found.branch,
        "into": "main", "action": "create",
        "pull_request": "", "summary": "test",
        "inputs": {"rev": "", "enabled": True, "owner": "owner",
                   "visibility": "public", "refine": ""},
    }
    # The run's attempt: delivery refuses a branch that changes nothing.
    found_for_test = _with_attempt(worktree.recorded(run_dir))

    original_merge_target = _del._merge_target

    def fake_merge_target(*args, **kwargs):
        return MergeResult(abandoned="generate (base side) killed by SIGABRT",
                           infrastructure=True)

    _del._merge_target = fake_merge_target
    try:
        with pytest.raises(ValueError, match="infrastructure failure"):
            _deliver(ctx, found_for_test, planned, title="test")
    finally:
        _del._merge_target = original_merge_target


# ── R9: deliver_design refuses repointed worktree ──────────────────────────


def test_deliver_design_refuses_repointed_worktree(tmp_path):
    """deliver_design refuses a worktree whose .git points at the repo's own
    git directory, and the repository's HEAD is unchanged (R9).

    With the verify_git_link call at delivery.py:808, the ValueError is raised
    immediately and the repo's HEAD stays at M (the merge commit).  Without
    the call, _recover_interrupted_merge would run git reset --hard in the
    repointed worktree, changing the repo's HEAD from M to the reviewed commit.
    """
    repo = _git_init(tmp_path / "repo")
    (repo / "f.txt").write_text("a\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "reviewed"],
                   capture_output=True, check=True)
    reviewed = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()

    # Create a branch simulating main moving forward.
    subprocess.run(["git", "-C", str(repo), "checkout", "-b", "main-moved"],
                   capture_output=True, check=True)
    (repo / "g.txt").write_text("b\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "main-moved"],
                   capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", reviewed],
                   capture_output=True, check=True)

    # Create a proper worktree at the reviewed commit.
    wt_path = tmp_path / "wt"
    subprocess.run(["git", "-C", str(repo), "worktree", "add", "-b", "run-branch",
                    str(wt_path), reviewed], capture_output=True, check=True)

    # Merge main-moved into the worktree (delivery's own merge).
    subprocess.run(["git", "-C", str(wt_path), "merge", "--no-ff", "--no-edit", "main-moved"],
                   capture_output=True, check=True)
    merge_sha = subprocess.run(["git", "-C", str(wt_path), "rev-parse", "HEAD"],
                               capture_output=True, text=True, check=True).stdout.strip()
    assert merge_sha != reviewed

    # Set the repo's HEAD to the merge M.
    subprocess.run(["git", "-C", str(repo), "checkout", "-b", "at-merge", merge_sha],
                   capture_output=True, check=True)

    # Repoint the worktree's .git to the repo's own git dir.
    repo_git_dir = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--absolute-git-dir"],
        capture_output=True, text=True, check=True).stdout.strip()
    (wt_path / ".git").write_text(f"gitdir: {repo_git_dir}\n")

    # Record the repo's HEAD before deliver_design.
    repo_head_before = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True).stdout.strip()

    # Write worktree.json.
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    wt_record = run_dir / ".refactory" / "worktree.json"
    wt_record.parent.mkdir(parents=True, exist_ok=True)
    wt_record.write_text(json.dumps({
        "path": str(wt_path), "branch": "run-branch", "base": reviewed,
        "head": reviewed, "target": str(repo), "run": str(run_dir),
    }))

    # Call deliver_design — should raise because verify_git_link detects the repoint.
    ctx = nn.RunContext(run_dir, facts={
        "delivery_plan": {"action": "none", "why": "test"},
    }, enforce_writes=False)

    with pytest.raises(ValueError, match="no longer points at its own git directory"):
        delivery.deliver_design(ctx)

    # The repo's HEAD must still be at M — no git reset --hard ran.
    repo_head_after = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True).stdout.strip()
    assert repo_head_after == repo_head_before, (
        f"repo HEAD changed from {repo_head_before[:12]} to {repo_head_after[:12]}; "
        "verify_git_link call at delivery.py:808 is missing"
    )


# ── R6 convergence in fast_ops._repair ─────────────────────────────────────


def test_fast_repair_convergence_grants_extra(tmp_path):
    """fast_ops._repair grants an extra attempt when the failure set converges."""
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    ctx = _Ctx(run_dir, facts={
        "check": "python -m pytest -q tests/",
        "check_failures_history": [
            ["tests/test_a.py::test_a", "tests/test_b.py::test_b"],
            ["tests/test_a.py::test_a"]],
        "check_blocker_history": [None, None],
        "repairs_used": 1,
        "check_repairs_used": 1,
    }, knobs={"repair_attempts": 1, "check_attempt_cap": 8})

    feedback_parts = ["FAILED tests/test_a.py::test_a\n= 1 failed in 0.5s ="]

    result = fast_repair(ctx, feedback_parts, kind="check")
    assert isinstance(result, Verdict)
    assert str(result) == "reloop"
    assert ctx.facts.get("convergence_granted") is True


def test_fast_repair_non_convergence_raises(tmp_path):
    """fast_ops._repair raises when the failure set does not converge."""
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    ctx = _Ctx(run_dir, facts={
        "check": "python -m pytest -q tests/",
        "check_failures_history": [
            ["tests/test_a.py::test_a", "tests/test_b.py::test_b"],
            ["tests/test_a.py::test_a", "tests/test_b.py::test_b"]],
        "check_blocker_history": [None, None],
        "repairs_used": 1,
        "check_repairs_used": 1,
    }, knobs={"repair_attempts": 1, "check_attempt_cap": 8})

    feedback_parts = ["FAILED tests/test_a.py::test_a\nFAILED tests/test_b.py::test_b\n= 2 failed in 0.5s ="]

    with pytest.raises(ValueError, match="unresolved"):
        fast_repair(ctx, feedback_parts, kind="check")


def test_fast_repair_rolling_convergence_hits_cap(tmp_path):
    """fast_ops._repair stops at the check_attempt_cap (R6 rolling convergence)."""
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    all_tests = [f"tests/test_{i}.py::test_{i}" for i in range(10)]
    history = [all_tests[:10-i] for i in range(8)]
    blocker_history = [None] * 8

    ctx = _Ctx(run_dir, facts={
        "check": "python -m pytest -q tests/",
        "check_failures_history": history,
        "check_blocker_history": blocker_history,
        "repairs_used": 7,
        "check_repairs_used": 8,
        "convergence_extras_used": 5,
    }, knobs={"repair_attempts": 3, "check_attempt_cap": 8})

    feedback_lines = [f"FAILED {t}" for t in all_tests[:2]]
    feedback_lines.append("= 2 failed in 0.5s =")
    feedback = "\n".join(feedback_lines)

    with pytest.raises(ValueError, match="check attempt cap"):
        fast_repair(ctx, [feedback], kind="check")


def test_fast_repair_blocks_when_fix_round_spent(tmp_path):
    """fast_ops._repair raises when the fix-round budget is spent, even if
    repair_attempts has room."""
    from refactory_dsh import finish

    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    ctx = _Ctx(run_dir, facts={"finish_rounds": 1},
               knobs={"repair_attempts": 3, "fix_rounds": 1})
    with pytest.raises(ValueError, match=finish.FIX_ROUND_SPENT):
        fast_repair(ctx, ["FAILED tests/test_a.py::test_a"], kind="check")


def test_fast_repair_counts_fix_round(tmp_path):
    """fast_ops._repair counts a reloop against the fix-round budget."""
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    ctx = _Ctx(run_dir, facts={},
               knobs={"repair_attempts": 3, "fix_rounds": 2})
    result = fast_repair(ctx, ["FAILED tests/test_a.py::test_a"], kind="check")
    assert str(result) == "reloop"
    assert ctx.facts["finish_rounds"] == 1
    result2 = fast_repair(ctx, ["FAILED tests/test_a.py::test_a"], kind="check")
    assert str(result2) == "reloop"
    assert ctx.facts["finish_rounds"] == 2
    with pytest.raises(ValueError, match="fix round budget spent"):
        fast_repair(ctx, ["FAILED tests/test_a.py::test_a"], kind="check")


def test_fast_repair_convergence_blocked_by_fix_round(tmp_path):
    """fast_ops._repair does not grant convergence when the fix-round budget is spent."""
    from refactory_dsh import finish

    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    ctx = _Ctx(run_dir, facts={
        "check": "python -m pytest -q tests/",
        "check_failures_history": [
            ["tests/test_a.py::test_a", "tests/test_b.py::test_b"],
            ["tests/test_a.py::test_a"]],
        "check_blocker_history": [None, None],
        "repairs_used": 1,
        "check_repairs_used": 1,
        "finish_rounds": 1,
    }, knobs={"repair_attempts": 1, "check_attempt_cap": 8, "fix_rounds": 1})
    with pytest.raises(ValueError):
        fast_repair(ctx, ["FAILED tests/test_a.py::test_a\n= 1 failed ="], kind="check")
    assert ctx.facts.get("convergence_granted") is not True


# ── Progress-based repair budget ──────────────────────────────────────────


def test_fast_repair_progress_continues_past_base_limit(tmp_path):
    """When each round fixes a finding, _repair continues past repair_attempts.

    repair_attempts=1, FAST_CAP_DEFAULT=4: rounds 2-4 are progress-granted
    extensions past the old cap. Round 5 hits the hard cap.
    """
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    ctx = _Ctx(run_dir, facts={
        "check": "python -m pytest -q tests/",
    }, knobs={"repair_attempts": 1})

    for i in range(4):
        result = fast_repair(ctx, [f"FAILED tests/test_{i}.py::test_{i}\n= 1 failed ="],
                              kind="check")
        assert str(result) == "reloop"
    assert int(ctx.facts["repairs_used"]) == 4

    with pytest.raises(ValueError, match="repair cap"):
        fast_repair(ctx, ["FAILED tests/test_x.py::test_x\n= 1 failed ="], kind="check")


def test_fast_repair_same_finding_twice_stops(tmp_path):
    """Same finding back-to-back past the base limit → no progress → stops."""
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    ctx = _Ctx(run_dir, facts={
        "check": "python -m pytest -q tests/",
    }, knobs={"repair_attempts": 1})

    # Round 1: within base limit.
    r1 = fast_repair(ctx, ["FAILED tests/test_a.py::test_a\n= 1 failed ="], kind="check")
    assert str(r1) == "reloop"

    # Round 2: past base limit, different finding = progress.
    r2 = fast_repair(ctx, ["FAILED tests/test_b.py::test_b\n= 1 failed ="], kind="check")
    assert str(r2) == "reloop"

    # Round 3: same finding as round 2 = no progress → stops.
    with pytest.raises(ValueError, match="no progress"):
        fast_repair(ctx, ["FAILED tests/test_b.py::test_b\n= 1 failed ="], kind="check")


def test_fast_repair_no_progress_round_stops(tmp_path):
    """A round with the exact same set of findings = no progress → stops."""
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    ctx = _Ctx(run_dir, facts={
        "check": "python -m pytest -q tests/",
    }, knobs={"repair_attempts": 1})

    r1 = fast_repair(ctx, ["FAILED tests/test_a.py::test_a\nFAILED tests/test_b.py::test_b\n= 2 failed ="],
                      kind="check")
    assert str(r1) == "reloop"

    # Same two findings = no progress.
    with pytest.raises(ValueError, match="no progress"):
        fast_repair(ctx, ["FAILED tests/test_a.py::test_a\nFAILED tests/test_b.py::test_b\n= 2 failed ="],
                      kind="check")


def test_fast_repair_hard_cap_honored(tmp_path):
    """The hard cap (FAST_CAP_DEFAULT=4) stops the run regardless of progress."""
    from refactory_dsh.repair_budget import FAST_CAP_DEFAULT

    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    ctx = _Ctx(run_dir, facts={
        "check": "python -m pytest -q tests/",
    }, knobs={"repair_attempts": 1})

    for i in range(FAST_CAP_DEFAULT):
        result = fast_repair(ctx, [f"FAILED tests/test_{i}.py::test_{i}\n= 1 failed ="],
                              kind="check")
        assert str(result) == "reloop"

    with pytest.raises(ValueError, match="repair cap"):
        fast_repair(ctx, [f"FAILED tests/test_{FAST_CAP_DEFAULT}.py::test\n= 1 failed ="],
                      kind="check")


def test_fast_repair_knob_overrides_base_limit(tmp_path):
    """repair_attempts knob sets the base limit; progress extends beyond it."""
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    ctx = _Ctx(run_dir, facts={
        "check": "python -m pytest -q tests/",
    }, knobs={"repair_attempts": 2})

    # Rounds 1-2: within base limit (repair_attempts=2).
    for i in range(2):
        r = fast_repair(ctx, [f"FAILED tests/test_{i}.py::t\n= 1 failed ="], kind="check")
        assert str(r) == "reloop"

    # Round 3: past base limit, different finding = progress → allowed.
    r3 = fast_repair(ctx, ["FAILED tests/test_new.py::t\n= 1 failed ="], kind="check")
    assert str(r3) == "reloop"


@pytest.mark.parametrize("mutation,expect_reloop", [
    ("always_progress", True),
    ("never_progress", False)])
def test_progress_check_is_load_bearing(tmp_path, monkeypatch, mutation, expect_reloop):
    """Mutation-check: patching has_progress changes _repair's decision past the base limit."""
    from refactory_dsh import repair_budget

    if mutation == "always_progress":
        monkeypatch.setattr(repair_budget, "has_progress", lambda prior, current: True)
    else:
        monkeypatch.setattr(repair_budget, "has_progress", lambda prior, current: False)

    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    ctx = _Ctx(run_dir, facts={"check": "python -m pytest -q tests/"},
               knobs={"repair_attempts": 1})

    fast_repair(ctx, ["FAILED tests/test_a.py::test_a\n= 1 failed ="], kind="check")

    if expect_reloop:
        # always_progress: same finding past limit → should still reloop (mutant alive).
        result = fast_repair(ctx, ["FAILED tests/test_a.py::test_a\n= 1 failed ="], kind="check")
        assert str(result) == "reloop"
    else:
        # never_progress: different finding past limit → should stop (mutant alive).
        with pytest.raises(ValueError, match="no progress"):
            fast_repair(ctx, ["FAILED tests/test_b.py::test_b\n= 1 failed ="], kind="check")


# ── Content-based finding ids ──


def test_content_ids_new_findings_are_progress(tmp_path):
    """Different findings → different content ids → has_progress returns True."""
    from refactory_dsh import repair_budget

    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    ctx = _Ctx(run_dir, facts={"check": "python -m pytest -q tests/"},
               knobs={"repair_attempts": 1})

    r1 = fast_repair(ctx, ["FAILED tests/test_a.py::test_a\n= 1 failed ="], kind="check")
    assert str(r1) == "reloop"
    r2 = fast_repair(ctx, ["FAILED tests/test_b.py::test_b\n= 1 failed ="], kind="check")
    assert str(r2) == "reloop"


def test_content_ids_same_findings_reordered_is_no_progress(tmp_path):
    """Same findings in different order → same content ids → no progress."""
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    ctx = _Ctx(run_dir, facts={"check": "python -m pytest -q tests/"},
               knobs={"repair_attempts": 1})

    fast_repair(ctx, ["FAILED tests/test_a.py::test_a\nFAILED tests/test_b.py::test_b\n= 2 failed ="],
                kind="check")
    with pytest.raises(ValueError, match="no progress"):
        fast_repair(ctx, ["FAILED tests/test_b.py::test_b\nFAILED tests/test_a.py::test_a\n= 2 failed ="],
                    kind="check")


def test_content_ids_fixed_test_plus_new_test_is_progress(tmp_path):
    """One test fixed and a new one failing → progress."""
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    ctx = _Ctx(run_dir, facts={"check": "python -m pytest -q tests/"},
               knobs={"repair_attempts": 1})

    fast_repair(ctx, ["FAILED tests/test_a.py::test_a\nFAILED tests/test_b.py::test_b\n= 2 failed ="],
                kind="check")
    r2 = fast_repair(ctx, ["FAILED tests/test_b.py::test_b\nFAILED tests/test_c.py::test_c\n= 2 failed ="],
                     kind="check")
    assert str(r2) == "reloop"


def test_content_ids_review_findings_are_content_based(tmp_path):
    """Review findings use content hashes, not position-based ids."""
    from refactory_dsh import repair_budget

    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    ctx = _Ctx(run_dir, facts={"check": "python -m pytest -q tests/"},
               knobs={"repair_attempts": 1})

    fast_repair(ctx, ["review finding A", "review finding B"], kind="review")
    # Same findings reordered → no progress, proving content-based ids
    with pytest.raises(ValueError, match="no progress"):
        fast_repair(ctx, ["review finding B", "review finding A"], kind="review")


# ── Correction 1: robustness_notes with "credentials" must not stop the run ──


def test_design_fast_broken_guarantee_with_credentials_is_repaired(tmp_path, monkeypatch):
    """A design_fast run whose broken test is named test_does_not_see_the_real_credentials_0
    is repaired and passes, not stopped as 'unavailable' (correction 1).

    Without the fix, gate_qa would word-scan the robustness_notes text — which
    contains the target test ID with "credentials" — and failure_kind would
    return 'unavailable', stopping the run.  With the fix, robustness_notes are
    excluded from the text that failure_kind classifies.
    """
    from refactory_dsh.fast import DesignFastMode

    repo = _git_repo(tmp_path / "repo")
    # check.py: produces pytest-like FAILED output when flag.txt says 'bad'.
    # On the base (no flag.txt), it passes.
    (repo / "check.py").write_text(
        "import sys, pathlib\n"
        "if pathlib.Path('flag.txt').exists() and pathlib.Path('flag.txt').read_text().strip() == 'bad':\n"
        "    print('FAILED test_creds.py::test_does_not_see_the_real_credentials_0')\n"
        "    print('= 1 failed in 0.1s =')\n"
        "    sys.exit(1)\n"
        "print('= 1 passed in 0.1s =')\n"
    )
    subprocess.run(["git", "-C", str(repo), "add", "."], capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "add check"],
                   capture_output=True, check=True)

    from tests_support import FAST_RESEARCH, FAST_DESIGN
    FAST_QA = json.dumps({"status": "pass",
                          "checks": [{"name": "runs", "command": "python check.py",
                                      "status": "pass", "evidence": "exit 0"}],
                          "findings": [], "not_run": []})

    # First emit: adds flag.txt='bad', causing check.py to fail with a FAILED
    # line whose test ID contains "credentials".
    bad_emit = _render({"flag.txt": "bad\n", "tool.py": "print('ok')\n"})
    # Second emit: fixes flag.txt so check passes.
    good_emit = _render({"flag.txt": "good\n", "tool.py": "print('ok')\n"})

    model = _FakeModel([FAST_RESEARCH, FAST_DESIGN, bad_emit, good_emit, FAST_QA])
    result = DesignFastMode().run(
        tmp_path / "run", model=model,
        verdicts={"gate_strategy": "proceed"},
        task={"name": "creds_test", "brief": "a tool",
              "check": "python check.py", "target": str(repo)},
    )
    assert result.exit_ok, (
        f"run should repair and pass (not stop as unavailable): {result.error}"
    )


# ── Correction 2: design_fast double base crash continues with note ──────────


def test_design_fast_base_double_crash_continues_with_note(tmp_path, monkeypatch):
    """A design_fast run whose base preparation crashes twice continues and
    its check record carries the note (correction 2).

    The stub uv crashes on calls 3-6 (the base install: two _try_base attempts,
    each with run_command's retry).  Call 1 (the builder's workspace, prepared once)
    and call 2 (attempt install) pass.  Calls 7+ (second attempt install) pass; the
    workspace, its manifests unchanged, installs nothing the second time.  focused_check sets base_unavailable and
    writes the note into check.txt, which the focused_check node now declares.
    """
    from refactory_dsh.fast import DesignFastMode

    counter_dir = tempfile.mkdtemp(prefix="r2fast_")
    counter_file = os.path.join(counter_dir, "counter")

    repo = _git_repo(tmp_path / "repo")
    (repo / "pyproject.toml").write_text("[project]\nname = 'app'\n")
    subprocess.run(["git", "-C", str(repo), "add", "pyproject.toml"],
                   capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "manifest"],
                   capture_output=True, check=True)

    # Stub uv: passes on call 1 (the builder's workspace) and call 2 (attempt install),
    # crashes on calls 3-6 (base install: 2 calls per _try_base x 2 _try_base attempts =
    # 4 calls), then passes on calls 7+ (second attempt install).
    stub_bin = tmp_path / "stub_bin"
    stub_bin.mkdir()
    uv_script = stub_bin / "uv"
    # The stub must symlink the real Python into .venv/bin so that the
    # check command ``python tool.py`` actually executes tool.py.  A
    # fake shell script that just echoes text would make every check
    # pass, and the base comparison would never be triggered.
    uv_script.write_text(
        f"#!/bin/sh\n"
        f'f="{counter_file}"\n'
        f'n=0; [ -f "$f" ] && n=$(cat "$f")\n'
        f'n=$((n + 1)); echo $n > "$f"\n'
        f'if [ $n -ge 3 ] && [ $n -le 6 ]; then exit 134; fi\n'
        f'mkdir -p .venv/bin\n'
        f'ln -sf "{sys.executable}" .venv/bin/python\n'
    )
    uv_script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{stub_bin}{os.pathsep}{os.environ['PATH']}")

    from tests_support import FAST_RESEARCH, FAST_DESIGN
    FAST_QA = json.dumps({"status": "pass",
                          "checks": [{"name": "runs", "command": "python tool.py",
                                      "status": "pass", "evidence": "exit 0"}],
                          "findings": [], "not_run": []})

    # First emit: tool.py that fails → triggers base comparison (which crashes).
    bad_emit = _render({"tool.py": "raise SystemExit(1)\n"})
    # Second emit: tool.py that passes.
    good_emit = _render({"tool.py": "print('ok')\n"})

    model = _FakeModel([FAST_RESEARCH, FAST_DESIGN, bad_emit, good_emit, FAST_QA])
    result = DesignFastMode().run(
        tmp_path / "run", model=model,
        verdicts={"gate_strategy": "proceed"},
        task={"name": "r2fast", "brief": "a tool",
              "check": "python tool.py", "target": str(repo)},
    )
    assert result.exit_ok, f"run should continue despite base crash: {result.error}"

    # check.txt should carry the base_unavailable note.
    check_txt_path = tmp_path / "run" / "check.txt"
    assert check_txt_path.exists(), "check.txt should exist"
    check_txt = check_txt_path.read_text()
    assert "base comparison unavailable" in check_txt or "without excusals" in check_txt, (
        f"check.txt should carry the base_unavailable note: {check_txt}"
    )


def test_fast_research_prompts_do_not_contradict_subagent_rule():
    """The short research prompts must not say both 'do not spawn subagents'
    and 'keep subagents to a few minutes'."""
    from refactory_dsh.fast import SHORT_RESEARCH_PACKAGE_PROMPT, SHORT_RESEARCH_ARTIFACT_PROMPT
    for name, prompt in [("package", SHORT_RESEARCH_PACKAGE_PROMPT),
                         ("artifact", SHORT_RESEARCH_ARTIFACT_PROMPT)]:
        assert "Do not spawn subagents" in prompt, f"{name} prompt should ban subagents"
        assert "Keep subagents" not in prompt, f"{name} prompt contradicts: bans subagents then keeps them"


def test_adversarial_import_error_in_setup_is_finding_not_inconclusive():
    """A package whose setup fails with an import error is a finding, not inconclusive."""
    from refactory_dsh.adversarial import _package_code_error

    assert _package_code_error("ModuleNotFoundError: No module named 'my_package.broken'")
    assert _package_code_error("ImportError: cannot import name 'foo'")
    assert _package_code_error("SyntaxError: invalid syntax")
    assert not _package_code_error("ValueError: bad input")
    assert not _package_code_error("RuntimeError: something went wrong")


def test_adversarial_runtime_stop_is_still_pass():
    """A mode that stops at runtime (not an import error) is still a pass."""
    from refactory_dsh.adversarial import verdict

    status, reason = verdict(
        {"name": "runtime_stop", "expect": "fail"},
        ok=False, timed_out=False,
        error="ValueError: bad input",
        score=None, smoke_score=1.0, returncode=1,
    )
    assert status == "pass", f"runtime stop should be pass, got {status}: {reason}"


def test_adversarial_killed_case_is_inconclusive():
    """A killed (-9) adversarial case is inconclusive, not a finding or a pass."""
    from refactory_dsh.adversarial import verdict

    status, reason = verdict(
        {"name": "killed_case", "expect": "fail"},
        ok=False, timed_out=False, error="killed by signal 9",
        score=None, smoke_score=1.0, returncode=-9,
    )
    assert status == "inconclusive", f"killed case should be inconclusive, got {status}: {reason}"
    assert "killed" in reason


def test_adversarial_backstop_is_finding():
    """A case still actively working when the backstop fires is a finding: the
    package kept running instead of stopping."""
    from refactory_dsh.adversarial import verdict

    status, reason = verdict(
        {"name": "already_fixed", "expect": "fail"},
        ok=False, timed_out=True, error="backstop", score=None, smoke_score=1.0,
        timeout_kind="backstop", elapsed_s=1181.0, model_calls=32,
    )
    assert status == "finding", f"backstop should be finding, got {status}: {reason}"
    assert "'already_fixed'" in reason
    assert "32 model calls" in reason
    assert "1181s" in reason
    assert "backstop" in reason


def test_adversarial_inactivity_is_inconclusive():
    """A case stopped for true inactivity is inconclusive."""
    from refactory_dsh.adversarial import verdict

    status, reason = verdict(
        {"name": "stuck_case", "expect": "fail"},
        ok=False, timed_out=True, error="inactivity", score=None, smoke_score=1.0,
        timeout_kind="inactivity",
    )
    assert status == "inconclusive", f"inactivity should be inconclusive, got {status}: {reason}"
    assert "stopped before it ended" in reason


def test_adversarial_stage_says_names_case(tmp_path):
    """The fix-up message for an adversarial finding names the case and includes
    its evidence (elapsed seconds, timed-out status)."""
    from types import SimpleNamespace

    from refactory_dsh import adversarial
    from refactory_dsh.package_check import adversarial_stage_says

    receipt = {"cases": [
        {"name": "already_fixed", "status": "finding",
         "reason": "the case 'already_fixed' ran until the backstop (32 model calls, 1181s)",
         "elapsed_s": 1181.0, "timed_out": True}]}
    receipt_path = tmp_path / adversarial.RECEIPT
    receipt_path.write_text(json.dumps(receipt))

    class FakeCtx:
        def read_json(self, name, default=None):
            path = tmp_path / name
            if path.exists():
                return json.loads(path.read_text())
            return default

    msg = adversarial_stage_says(FakeCtx())
    assert "'already_fixed'" in msg
    assert "1181s" in msg
    assert "backstop" in msg


class _ReceiptCtx:
    """Minimal context that reads receipt JSON from a tmp_path."""

    def __init__(self, tmp_path):
        self._root = tmp_path

    def read_json(self, name, default=None):
        path = self._root / name
        if path.exists():
            return json.loads(path.read_text())
        return default


def test_claim_stage_says_names_claim_and_reason(tmp_path):
    """The claim stage's fix-up extracts the reason from claim-check.json."""
    from refactory_dsh import package_check as pc

    receipt = {"status": "finding", "claim": "bug.txt",
               "reason": ("given a claim that already holds no longer, the mode must stop "
                           "with the honest result, but it did not report 'not_reproducible'"),
               "verdicts": ["pass"], "model_calls": 3}
    (tmp_path / "claim-check.json").write_text(json.dumps(receipt))
    msg = pc.stage_says(_ReceiptCtx(tmp_path), "claim")
    assert "not_reproducible" in msg
    assert msg != pc.STAGE_SAYS["claim"]


def test_smoke_stage_says_includes_reason(tmp_path):
    """The smoke stage's fix-up extracts the reason from smoke.json when present."""
    from refactory_dsh import package_check as pc

    receipt = {"status": "finding", "ok": False,
               "reason": "the mode crashed with ImportError: No module named 'utils'"}
    (tmp_path / "smoke.json").write_text(json.dumps(receipt))
    msg = pc.stage_says(_ReceiptCtx(tmp_path), "smoke")
    assert "ImportError" in msg


def test_platform_stage_says_names_family_and_reason(tmp_path):
    """The platform stage's fix-up names the case family from platform-cases.json."""
    from refactory_dsh import package_check as pc

    receipt = {"status": "finding", "advisory": True,
               "cases": [{"family": "crash", "status": "finding",
                          "reason": "the mode reported success when the input crashed"}],
               "reason": "crash: the mode reported success when the input crashed"}
    (tmp_path / "platform-cases.json").write_text(json.dumps(receipt))
    msg = pc.stage_says(_ReceiptCtx(tmp_path), "platform")
    assert "'crash'" in msg
    assert "reported success" in msg


def test_stage_says_falls_back_to_generic(tmp_path):
    """When the receipt has no specifics, stage_says returns STAGE_SAYS."""
    from refactory_dsh import package_check as pc

    (tmp_path / "smoke.json").write_text(json.dumps({"status": "pass"}))
    msg = pc.stage_says(_ReceiptCtx(tmp_path), "smoke")
    assert msg == pc.STAGE_SAYS["smoke"]


def test_stage_says_mutation_claim_reverts_to_generic(tmp_path):
    """Mutation check: without the receipt, claim falls back to the generic text."""
    from refactory_dsh import package_check as pc

    msg = pc.stage_says(_ReceiptCtx(tmp_path), "claim")
    assert msg == pc.STAGE_SAYS["claim"]


# ── repair progress ids ──


def test_same_where_different_text_is_progress():
    """Two defects at the same where with different text get different content ids,
    so the second round counts as progress."""
    from refactory_dsh.repair_budget import content_id, has_progress

    item_a = f"jdg:{content_id('tool.py:5:no test shows built is printed')}"
    item_b = f"jdg:{content_id('tool.py:5:the greeting is never displayed')}"
    assert item_a != item_b, "different text at the same where must give different ids"
    assert has_progress({item_a}, {item_b})


def test_same_failure_different_timings_is_stuck():
    """The same failure with different timings counts as stuck: the normalized
    first failure line strips durations, so repeated failures match."""
    from refactory_dsh.repair_budget import finding_ids_from_text, has_progress

    output_1 = "FAILED tests/test_a.py::test_a in 0.3s"
    output_2 = "FAILED tests/test_a.py::test_a in 1.7s"
    ids_1 = set(finding_ids_from_text(output_1, source="chk"))
    ids_2 = set(finding_ids_from_text(output_2, source="chk"))
    assert ids_1 == ids_2, "same test with different timing should produce identical ids"
    assert not has_progress(ids_1, ids_2), "same failure = stuck"


def test_one_fixed_plus_one_new_is_progress():
    """One prior finding closed plus one new finding counts as progress."""
    from refactory_dsh.repair_budget import has_progress

    prior = {"chk:tests/test_a.py::test_a", "chk:tests/test_b.py::test_b"}
    current = {"chk:tests/test_b.py::test_b", "chk:tests/test_c.py::test_c"}
    assert has_progress(prior, current), "test_a was fixed, so progress"


def test_only_new_findings_is_stuck():
    """When no prior finding was closed but new ones appeared, that is stuck (churn)."""
    from refactory_dsh.repair_budget import has_progress

    prior = {"chk:tests/test_a.py::test_a"}
    current = {"chk:tests/test_a.py::test_a", "chk:tests/test_b.py::test_b"}
    assert not has_progress(prior, current), "new findings without closing old = stuck"


def test_alternating_judge_and_check_same_ids_is_stuck(tmp_path):
    """A judge round in between two check rounds must not cross-close check ids:
    the same check findings coming back after a judge round is stuck."""
    from refactory_dsh import finish, repair_budget
    from refactory_dsh.nn.executor import RunContext

    ctx = RunContext(tmp_path, facts={}, knobs={"fix_rounds": 10})
    ctx._declared = (repair_budget.OPEN_FINDINGS_FACT, repair_budget.ROUNDS_USED_FACT,
                     finish.ROUNDS_FACT)

    chk_ids_1 = ["chk:tests/test_a.py::test_a", "chk:tests/test_b.py::test_b"]
    chk_ids_2 = ["chk:tests/test_a.py::test_a"]
    jdg_ids = ["jdg:abc123"]

    # Round 1: check fails with two tests
    finish.sent_back(ctx, "reloop", chk_ids_1)
    # Round 2: check fixes one test (progress)
    assert finish.allows_round(ctx, chk_ids_2), "one test fixed = progress"
    finish.sent_back(ctx, "reloop", chk_ids_2)

    # Round 3: judge fails with different source
    finish.sent_back(ctx, "reloop", jdg_ids)

    # Round 4: same check ids as round 2 — stuck against check's own history,
    # the intervening judge round must not cross-close the check ids
    assert not finish.allows_round(ctx, chk_ids_2), \
        "same check ids returning after a judge round = stuck"


def test_combined_sendback_uses_test_ids_not_output_hash(tmp_path):
    """_gate_check_combined_sendback drives finding_ids_from_text, which extracts
    pytest node ids.  Two runs with the same failing test but different durations
    must produce the same finding ids.  With no pytest ids, each distinct problem
    line produces its own id."""
    from refactory_dsh import finish, repair_budget
    from refactory_dsh.nn.executor import RunContext

    ctx = RunContext(tmp_path, facts={}, knobs={"fix_rounds": 10})
    ctx._declared = (repair_budget.OPEN_FINDINGS_FACT, repair_budget.ROUNDS_USED_FACT,
                     finish.ROUNDS_FACT)

    reason_1 = "FAILED tests/test_z.py::test_z in 0.5s\nassert x == 1\n= 1 failed in 0.5s ="
    reason_2 = "FAILED tests/test_z.py::test_z in 2.1s\nassert x == 1\n= 1 failed in 2.1s ="
    ids_1 = repair_budget.finding_ids_from_text(reason_1, source="chk")
    ids_2 = repair_budget.finding_ids_from_text(reason_2, source="chk")
    assert ids_1 == ids_2, "same test id regardless of timing"

    # Package-check style: header is boilerplate, each "- problem" is a distinct id
    pkg_round1 = ("the package check found these problems in the package, before running it:\n"
                  "- missing __init__.py\n"
                  "- no entry point defined")
    pkg_round2 = ("the package check found these problems in the package, before running it:\n"
                  "- syntax error in main.py\n"
                  "- invalid import path")
    pkg_ids_1 = repair_budget.finding_ids_from_text(pkg_round1, source="chk")
    pkg_ids_2 = repair_budget.finding_ids_from_text(pkg_round2, source="chk")
    assert len(pkg_ids_1) == 2, "one id per problem line"
    assert len(pkg_ids_2) == 2
    assert set(pkg_ids_1) != set(pkg_ids_2), "different problems → different ids"

    # Same problems in both rounds → stuck
    finish.sent_back(ctx, "reloop", pkg_ids_1)
    assert not finish.allows_round(ctx, pkg_ids_1), "same package problems = stuck"
    # Different problems in next round → progress
    assert finish.allows_round(ctx, pkg_ids_2), "different package problems = progress"


def test_package_check_different_problems_each_round_is_progress():
    """Package check with completely different problem lines each round = progress."""
    from refactory_dsh.repair_budget import finding_ids_from_text, has_progress

    round1 = ("the package check found these problems in the package, before running it:\n"
              "- missing __init__.py\n"
              "- no entry point defined")
    round2 = ("the package check found these problems in the package, before running it:\n"
              "- syntax error in main.py\n"
              "- invalid import path")
    ids1 = set(finding_ids_from_text(round1, source="chk"))
    ids2 = set(finding_ids_from_text(round2, source="chk"))
    assert has_progress(ids1, ids2), "all old problems gone = progress"


def test_package_check_same_problems_is_stuck():
    """Package check with the same problem lines = stuck."""
    from refactory_dsh.repair_budget import finding_ids_from_text, has_progress

    problems = ("the package check found these problems in the package, before running it:\n"
                "- missing __init__.py\n"
                "- no entry point defined")
    ids = set(finding_ids_from_text(problems, source="chk"))
    assert not has_progress(ids, ids), "same problems = stuck"


def test_two_different_script_asserts_is_progress():
    """Two different script assertion errors = progress (old one fixed)."""
    from refactory_dsh.repair_budget import finding_ids_from_text, has_progress

    round1 = "AssertionError: expected 5 got 3"
    round2 = "AssertionError: list index out of range"
    ids1 = set(finding_ids_from_text(round1, source="chk"))
    ids2 = set(finding_ids_from_text(round2, source="chk"))
    assert has_progress(ids1, ids2), "different assertion = progress"


def test_timing_only_change_is_stuck():
    """A failure that differs only in timing/duration is stuck."""
    from refactory_dsh.repair_budget import finding_ids_from_text, has_progress

    round1 = "AssertionError: expected 5 got 3\nran in 0.5s"
    round2 = "AssertionError: expected 5 got 3\nran in 2.1s"
    ids1 = set(finding_ids_from_text(round1, source="chk"))
    ids2 = set(finding_ids_from_text(round2, source="chk"))
    assert not has_progress(ids1, ids2), "timing-only change = stuck"


def test_judge_then_check_then_same_judge_is_stuck(tmp_path):
    """Judge round, then check round, then the same judge finding coming back = stuck."""
    from refactory_dsh import finish, repair_budget
    from refactory_dsh.nn.executor import RunContext

    ctx = RunContext(tmp_path, facts={}, knobs={"fix_rounds": 10})
    ctx._declared = (repair_budget.OPEN_FINDINGS_FACT, repair_budget.ROUNDS_USED_FACT,
                     finish.ROUNDS_FACT)

    jdg_ids = ["jdg:must_fix_123"]
    chk_ids = ["chk:tests/test_a.py::test_a"]

    # Round 1: judge sends back
    finish.sent_back(ctx, "reloop", jdg_ids)
    # Round 2: check fails (different source)
    finish.sent_back(ctx, "reloop", chk_ids)
    # Round 3: same judge finding returns — stuck against judge's own history
    assert not finish.allows_round(ctx, jdg_ids), \
        "same judge finding returning after a check round = stuck"


def test_repair_cap_knob_is_frozen():
    """repair_cap is a retry limit and must be frozen."""
    from refactory_dsh.fast import CreateFastMode, DesignFastMode

    for cls in (CreateFastMode, DesignFastMode):
        knobs = cls.declare()
        assert knobs["repair_cap"].frozen, f"{cls.__name__}.repair_cap must be frozen"


def test_inconclusive_adversarial_cases_appear_in_judge_prompt(tmp_path):
    """Inconclusive adversarial cases with individual names and reasons must
    appear in check.txt AND in the QA synthesis (the judge's prompt),
    so the judge can account for them.

    The validation fact carries the package check's full detail (including
    adversarial info), which synthesize_qa includes in the judge's prompt."""
    from refactory_dsh import design_ops
    from refactory_dsh.nn.executor import RunContext

    validation = (
        "the package check passed: the structure is sound; the smoke of "
        "test_mode finished (score 0.9); the empty-input check: pass; "
        "the adversarial cases: inconclusive (bad_input: no model available; "
        "edge_case: budget exhausted); the input probe: not run; "
        "the platform's cases: not run"
    )
    ctx = RunContext(tmp_path, facts={"check": "refactory-package-check",
                                       "validation": validation})
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "review: all good\n")
    ctx.write_text("check-record.json", '{"status": "pass"}')
    design_ops.synthesize_qa(ctx)
    synthesis = ctx.read_text(design_ops.QA_SYNTHESIS)
    assert "inconclusive" in synthesis, "inconclusive status must appear in judge prompt"
    assert "bad_input" in synthesis, "individual case name must appear in judge prompt"
    assert "edge_case" in synthesis, "individual case name must appear in judge prompt"
    assert "no model available" in synthesis, "case reason must appear in judge prompt"
    assert "check.txt" not in synthesis or "bad_input" in synthesis, \
        "adversarial detail must be inline, not only in a file reference"


# ── adversarial crash-vs-success: per-case IDs and actionable send-backs ────────────


def test_adversarial_exit0_on_crash_produces_sendback_naming_case():
    """A fixture mode that exits 0 on an import crash produces a send-back naming
    the case and the required behaviour (use outcomes.crashed)."""
    from refactory_dsh.adversarial import Finding, verdict

    case = {"name": "crashes_on_import", "expect": "fail",
            "why": "a check that errors must not be reported as success"}
    status, reason = verdict(case, ok=True, timed_out=False, error="", score=None,
                             smoke_score=1.0)
    assert status == "finding"
    assert "'crashes_on_import'" in reason
    assert "outcomes" in reason
    assert "crashed" in reason

    receipt = {"reason": reason, "cases": [{"status": "finding", "reason": reason,
                                             "name": "crashes_on_import"}]}
    finding = Finding(receipt)
    text = str(finding)
    assert "crashes_on_import" in text
    assert "outcomes" in text


def test_adversarial_success_score_on_crash_produces_actionable_sendback():
    """A mode that scores > 0 on a crash case gets a send-back mentioning outcomes."""
    from refactory_dsh.adversarial import verdict

    case = {"name": "crash_check", "expect": "no_success",
            "why": "a crashing check is not a detected defect"}
    status, reason = verdict(case, ok=True, timed_out=False, error="", score=1.0,
                             smoke_score=1.0)
    assert status == "finding"
    assert "'crash_check'" in reason
    assert "outcomes" in reason
    assert "crashed" in reason


def test_adversarial_finding_includes_all_failing_cases():
    """When both adversarial cases fail, the Finding's text includes both reasons."""
    from refactory_dsh.adversarial import Finding

    receipt = {"reason": "first reason", "cases": [
        {"status": "finding", "reason": "case A failed", "name": "case_a"},
        {"status": "finding", "reason": "case B failed", "name": "case_b"}]}
    finding = Finding(receipt)
    text = str(finding)
    assert "case A failed" in text
    assert "case B failed" in text


def test_adversarial_finding_ids_are_per_case():
    """Finding.finding_ids() returns one ID per failing case, keyed by name."""
    from refactory_dsh.adversarial import Finding

    receipt = {"reason": "first", "cases": [
        {"status": "finding", "reason": "r1", "name": "crashes_on_import"},
        {"status": "finding", "reason": "r2", "name": "crash_check"},
        {"status": "pass", "reason": "ok", "name": "good_case"}]}
    ids = Finding(receipt).finding_ids()
    assert ids == ["adv:crashes_on_import", "adv:crash_check"]


def test_finding_ids_from_text_extracts_adversarial_case_names():
    """finding_ids_from_text picks up adversarial case names from verdict text."""
    from refactory_dsh.repair_budget import finding_ids_from_text

    text = ("adversarial case check:\n"
            "the mode finished (exit 0) on the case 'crashes_on_import', declared to fail\n"
            "the mode reported success (score 1.0) on the case 'crash_check', declared not to succeed")
    ids = finding_ids_from_text(text, source="chk")
    assert ids == ["chk:adv:crash_check", "chk:adv:crashes_on_import"]


def test_adversarial_fixing_one_of_two_cases_is_progress():
    """When both cases fail, then one is fixed, finding_ids change → progress."""
    from refactory_dsh.repair_budget import finding_ids_from_text, has_progress

    round1 = ("adversarial case check:\n"
              "the mode finished (exit 0) on the case 'crashes_on_import', declared to fail\n"
              "the mode reported success (score 1.0) on the case 'crash_check', declared not to succeed")
    round2 = ("adversarial case check: "
              "the mode reported success (score 1.0) on the case 'crash_check', declared not to succeed")
    ids1 = set(finding_ids_from_text(round1, source="chk"))
    ids2 = set(finding_ids_from_text(round2, source="chk"))
    assert len(ids1) == 2
    assert len(ids2) == 1
    assert has_progress(ids1, ids2), "one case fixed = progress"


def test_adversarial_same_cases_failing_is_stuck():
    """When the same cases fail again after repair, no progress."""
    from refactory_dsh.repair_budget import finding_ids_from_text, has_progress

    text = ("adversarial case check:\n"
            "the mode finished (exit 0) on the case 'crashes_on_import', declared to fail\n"
            "the mode reported success (score 1.0) on the case 'crash_check', declared not to succeed")
    ids = set(finding_ids_from_text(text, source="chk"))
    assert not has_progress(ids, ids), "same cases = stuck"


def test_adversarial_fast_repair_one_case_fixed_gets_extra_round(tmp_path):
    """A create_fast run where round 1 has two adversarial failures and round 2 fixes
    one: round 2 is granted (progress), not stopped."""
    round1_text = ("adversarial case check:\n"
                   "the mode finished (exit 0) on the case 'crashes_on_import', declared to fail\n"
                   "the mode reported success (score 1.0) on the case 'crash_check', declared not to succeed")
    round2_text = ("adversarial case check: "
                   "the mode reported success (score 1.0) on the case 'crash_check', declared not to succeed")

    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    ctx = _Ctx(run_dir, facts={"check": "refactory-package-check"},
               knobs={"repair_attempts": 1, "repair_cap": 4})

    r1 = fast_repair(ctx, [round1_text], kind="check")
    assert str(r1) == "reloop"

    r2 = fast_repair(ctx, [round2_text], kind="check")
    assert str(r2) == "reloop", "fixing one case = progress, should get extra round"


def test_builder_guidance_mentions_crash_semantics():
    """BUILT_TOOL_RULES tells builders that a crash must never be reported as success."""
    from refactory_dsh.create import BUILT_TOOL_RULES

    assert "crashed" in BUILT_TOOL_RULES
    assert "MUST raise an error" in BUILT_TOOL_RULES or "MUST" in BUILT_TOOL_RULES
    assert "outcomes" in BUILT_TOOL_RULES
    assert "t.crashed" in BUILT_TOOL_RULES or "s.crashed" in BUILT_TOOL_RULES
