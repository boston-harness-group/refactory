"""filter_check runs only the failing tests on the base, not the entire suite.

Each test drives the real ops on a fixture repository with real git and pytest.
A conftest.py logger tracks which sessions ran on which side (base / copy / run)
and with which arguments, so the assertions prove what ran and what did not.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from refactory_dsh import base_check, nn, repo_change, worktree
from refactory_dsh.base_check import filter_check, parse_test_failures


@pytest.fixture(autouse=True)
def _own_pytest_temproot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tempfile.gettempdir()
    root = tmp_path / "check-tmp"
    root.mkdir()
    monkeypatch.setenv("TMPDIR", str(root))


PY = sys.executable
PYTEST = f"{PY} -m pytest -p no:cacheprovider"

LOGGER = """import os, sys
LOG = {log!r}

def pytest_sessionstart(session):
    with open(LOG, "a") as f:
        f.write("S " + os.getcwd() + " " + " ".join(sys.argv[1:]) + "\\n")

def pytest_runtest_logreport(report):
    if report.when == "call":
        with open(LOG, "a") as f:
            f.write("T " + os.getcwd() + " " + report.nodeid + " " + report.outcome + "\\n")
"""


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                          check=True).stdout.strip()


class Fixture:
    def __init__(self, tmp_path: Path, base_files: dict[str, str], attempt: dict[str, str], *,
                 check: str):
        self.log = tmp_path / "pytest.log"
        repo = tmp_path / "repo"
        repo.mkdir()
        _git(repo, "init", "-q", "-b", "main")
        _git(repo, "config", "user.email", "t@t")
        _git(repo, "config", "user.name", "T")
        files = {".gitignore": "__pycache__/\n", "conftest.py": LOGGER.format(log=str(self.log)),
                 "tests/__init__.py": "", **base_files}
        for name, text in files.items():
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_text(text)
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "base")
        run_dir = tmp_path / "run"
        worktree.create(repo, _git(repo, "rev-parse", "HEAD"), "tbf0", run_dir)
        self.found = worktree.commit_attempt(
            run_dir, {Path(k): v for k, v in attempt.items()}, "attempt")
        self.ctx = nn.RunContext(run_dir, facts={"commit": self.found.head, "check": check,
                                                 "brief": "", "name": "tbf"})
        self.check = check

    def _side(self, cwd: str) -> str:
        name = Path(cwd).name
        return ("base" if name.startswith("base-") else "copy" if name.startswith("check-")
                else "ref" if name.startswith("ref-") else "run")

    def sessions(self, side: str) -> list[str]:
        lines = self.log.read_text().splitlines() if self.log.exists() else []
        return [line.split(" ", 2)[2] if line.count(" ") >= 2 else ""
                for line in lines if line.startswith("S ") and self._side(line.split()[1]) == side]

    def suites(self, side: str) -> list[str]:
        return [args for args in self.sessions(side) if "::" not in args]


OLD = "tests/test_old.py::test_old"
TEST_OLD = "def test_old():\n    assert 1 == 2, 'OLD-DETAIL'\n"
TEST_PASS = "def test_pass():\n    pass\n"


def test_one_failing_id_skips_the_full_base_run(tmp_path):
    """When the attempt has one identifiable failing test, only that test runs
    on the base — the full suite never runs."""
    fx = Fixture(tmp_path, {"tests/test_old.py": TEST_OLD}, {"change.txt": "x\n"},
                 check=f"{PYTEST} tests")
    result = repo_change.run_check(fx.ctx, fx.check, 120)
    assert not result.ok
    assert OLD in parse_test_failures(result.stdout)
    full_calls = []
    real_run_base = base_check.run_base_check
    def tracking_run_base(*a, **kw):
        full_calls.append(1)
        return real_run_base(*a, **kw)
    with patch.object(base_check, "run_base_check", side_effect=tracking_run_base):
        filtered = filter_check(fx.ctx, result, fx.check, 120, named_text="")
    assert filtered.all_excused and OLD in filtered.inherited
    assert not full_calls, "run_base_check should not have been called"
    assert not fx.suites("base"), "no full suite should have run on the base"
    targeted_on_base = [s for s in fx.sessions("base") if "::" in s]
    assert targeted_on_base, "targeted tests should have run on the base"


def test_new_failure_still_charged_via_targeted(tmp_path):
    """A test that passes on the base but fails on the attempt is still
    charged as the attempt's failure.  When the test id exists on the base
    under the same name, targeted resolves it without the full run."""
    base_test = "def test_new():\n    pass\n"
    new_test = "def test_new():\n    assert False, 'NEW-DETAIL'\n"
    fx = Fixture(tmp_path, {"tests/test_new.py": base_test}, {"tests/test_new.py": new_test},
                 check=f"{PYTEST} tests")
    result = repo_change.run_check(fx.ctx, fx.check, 120)
    assert not result.ok
    full_calls = []
    real_run_base = base_check.run_base_check
    def tracking_run_base(*a, **kw):
        full_calls.append(1)
        return real_run_base(*a, **kw)
    with patch.object(base_check, "run_base_check", side_effect=tracking_run_base):
        filtered = filter_check(fx.ctx, result, fx.check, 120, named_text="")
    assert "tests/test_new.py::test_new" in filtered.new_failures
    assert not filtered.all_excused
    assert not full_calls, "run_base_check should not have been called"


def test_no_test_ids_falls_back_to_full_base_run(tmp_path):
    """When the attempt's output has no parseable test ids (a crash or
    non-pytest check), filter_check falls back to the full base run."""
    fx = Fixture(tmp_path, {"tests/test_old.py": TEST_OLD}, {"change.txt": "x\n"},
                 check=f"{PYTEST} tests")
    result = repo_change.run_check(fx.ctx, fx.check, 120)
    assert not result.ok
    class FakeResult:
        ok = False
        returncode = 1
        stdout = "compilation failed"
        stderr = ""
        timed_out = False
        step_results = None
    full_calls = []
    real_run_base = base_check.run_base_check
    def tracking_run_base(*a, **kw):
        full_calls.append(1)
        return real_run_base(*a, **kw)
    targeted_calls = []
    real_targeted = base_check.targeted_base_failures
    def tracking_targeted(*a, **kw):
        targeted_calls.append(1)
        return real_targeted(*a, **kw)
    with patch.object(base_check, "run_base_check", side_effect=tracking_run_base), \
         patch.object(base_check, "targeted_base_failures", side_effect=tracking_targeted):
        filtered = filter_check(fx.ctx, FakeResult(), fx.check, 120, named_text="")
    assert full_calls, "run_base_check should have been called for no-test-id failures"
    assert not targeted_calls, "targeted_base_failures should not have been called"


# ── chain-command per-step targeting ─────────────────────────────────────


CHAIN_OLD = "tests/test_old.py::test_old"
CHAIN_PASS = "def test_pass():\n    pass\n"
STEP1 = f"{PYTEST} -q tests/test_pass.py"
STEP2 = f"{PYTEST} -q tests/test_old.py"


def test_chain_step2_fails_targets_only_that_step(tmp_path):
    """2-step chain: step 1 passes, step 2 fails with one test.
    Per-step targeting probes only step 2's failing ID on the base through
    step 2's own command.  Step 1 never reruns on the base."""
    fx = Fixture(tmp_path, {"tests/test_old.py": TEST_OLD, "tests/test_pass.py": CHAIN_PASS},
                 {"change.txt": "x\n"}, check=f"{STEP1} && {STEP2}")
    result = repo_change.run_check(fx.ctx, fx.check, 120, per_step=True)
    assert not result.ok
    targeted_cmds: list[str] = []
    real_targeted = base_check.targeted_base_failures
    def tracking_targeted(ctx, cmd, ids, **kw):
        targeted_cmds.append(cmd)
        return real_targeted(ctx, cmd, ids, **kw)
    full_calls: list[int] = []
    real_run_base = base_check.run_base_check
    def tracking_run_base(*a, **kw):
        full_calls.append(1)
        return real_run_base(*a, **kw)
    with patch.object(base_check, "targeted_base_failures", side_effect=tracking_targeted), \
         patch.object(base_check, "run_base_check", side_effect=tracking_run_base):
        filtered = filter_check(fx.ctx, result, fx.check, 120, named_text="")
    assert filtered.all_excused and CHAIN_OLD in filtered.inherited
    assert not full_calls, "run_base_check should not have been called"
    chain_targeted = [c for c in targeted_cmds if STEP2 in c and "&&" not in c]
    assert chain_targeted, f"step 2's command should have been targeted, got {targeted_cmds}"
    step1_sessions = [s for s in fx.sessions("base") if "test_pass" in s]
    assert not step1_sessions, "step 1 should not have run on the base"


def test_chain_step1_fails_targets_step1(tmp_path):
    """2-step chain: step 1 fails with IDs.  Per-step targeting probes
    step 1's failing ID on the base, not the full chain."""
    fx = Fixture(tmp_path, {"tests/test_old.py": TEST_OLD, "tests/test_pass.py": CHAIN_PASS},
                 {"change.txt": "x\n"}, check=f"{STEP2} && {STEP1}")
    result = repo_change.run_check(fx.ctx, fx.check, 120, per_step=True)
    assert not result.ok
    targeted_cmds: list[str] = []
    real_targeted = base_check.targeted_base_failures
    def tracking_targeted(ctx, cmd, ids, **kw):
        targeted_cmds.append(cmd)
        return real_targeted(ctx, cmd, ids, **kw)
    full_calls: list[int] = []
    real_run_base = base_check.run_base_check
    def tracking_run_base(*a, **kw):
        full_calls.append(1)
        return real_run_base(*a, **kw)
    with patch.object(base_check, "targeted_base_failures", side_effect=tracking_targeted), \
         patch.object(base_check, "run_base_check", side_effect=tracking_run_base):
        filtered = filter_check(fx.ctx, result, fx.check, 120, named_text="")
    assert filtered.all_excused and CHAIN_OLD in filtered.inherited
    assert not full_calls, "run_base_check should not have been called"
    chain_targeted = [c for c in targeted_cmds if STEP2 in c and "&&" not in c]
    assert chain_targeted, f"step 1's command should have been targeted, got {targeted_cmds}"


def test_chain_untargetable_step_falls_back_to_full_run(tmp_path):
    """A chain step that fails without naming test IDs (a crash or non-test
    runner) cannot be targeted: the full run_base_check runs instead."""
    fx = Fixture(tmp_path, {"tests/test_old.py": TEST_OLD, "tests/test_pass.py": CHAIN_PASS},
                 {"change.txt": "x\n"}, check=f"{STEP1} && {STEP2}")
    result = repo_change.run_check(fx.ctx, fx.check, 120, per_step=True)
    assert not result.ok
    for sr in result.step_results:
        sr["failures"] = []
    full_calls: list[int] = []
    real_run_base = base_check.run_base_check
    def tracking_run_base(*a, **kw):
        full_calls.append(1)
        return real_run_base(*a, **kw)
    with patch.object(base_check, "run_base_check", side_effect=tracking_run_base):
        filtered = filter_check(fx.ctx, result, fx.check, 120, named_text="")
    assert full_calls, "run_base_check should have been called for untargetable step"
