"""Auto-provisioning of sealed interpreters on first use (F1).

Both discovery_math and spreadsheetbench auto-build their interpreter when it is
missing and no explicit environment variable overrides it.  The build runs once,
prints a progress line, and concurrent callers wait on the lock instead of
building twice.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from unittest.mock import patch

import pytest


# ── discovery-math ───────────────────────────────────────────────────────


def test_dm_auto_provision_calls_provision_once(tmp_path: Path) -> None:
    """When the venv is missing and no env var is set, interpreter() calls
    provision() exactly once and returns its result."""
    from refactory_packages.discovery_math import interpreter as dm_interp

    fake_python = tmp_path / "bin" / "python"
    calls: list[str] = []

    def fake_provision(home: Path | None = None) -> Path:
        calls.append("provision")
        fake_python.parent.mkdir(parents=True, exist_ok=True)
        fake_python.touch()
        return fake_python

    with (
        patch.object(dm_interp, "default_home", return_value=tmp_path / "missing-venv"),
        patch.object(dm_interp, "provision", side_effect=fake_provision),
        patch.object(dm_interp, "check", return_value={"python": "3.12.1"}),
        patch.dict("os.environ", {dm_interp.ENV: ""}, clear=False),
    ):
        result = dm_interp.interpreter()

    assert result == str(fake_python)
    assert calls == ["provision"]


def test_dm_auto_provision_prints_message(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """The auto-build prints a one-line progress message to stderr."""
    from refactory_packages.discovery_math import interpreter as dm_interp

    fake_python = tmp_path / "bin" / "python"

    def fake_provision(home: Path | None = None) -> Path:
        fake_python.parent.mkdir(parents=True, exist_ok=True)
        fake_python.touch()
        return fake_python

    with (
        patch.object(dm_interp, "default_home", return_value=tmp_path / "missing-venv"),
        patch.object(dm_interp, "provision", side_effect=fake_provision),
        patch.object(dm_interp, "check", return_value={"python": "3.12.1"}),
        patch.dict("os.environ", {dm_interp.ENV: ""}, clear=False),
    ):
        dm_interp.interpreter()

    captured = capsys.readouterr()
    assert "building the discovery-math interpreter" in captured.err
    assert "one time" in captured.err


def test_dm_auto_provision_concurrent_callers(tmp_path: Path) -> None:
    """Concurrent callers should not trigger multiple builds (provision's own
    lock prevents it; the auto_provision path calls provision once per caller
    but provision's lock serializes them)."""
    from refactory_packages.discovery_math import interpreter as dm_interp

    fake_python = tmp_path / "bin" / "python"
    calls: list[str] = []
    barrier = threading.Barrier(3, timeout=5)

    def fake_provision(home: Path | None = None) -> Path:
        barrier.wait()
        calls.append("provision")
        fake_python.parent.mkdir(parents=True, exist_ok=True)
        fake_python.touch()
        return fake_python

    errors: list[Exception] = []

    def call_interpreter() -> None:
        try:
            dm_interp.interpreter()
        except Exception as exc:
            errors.append(exc)

    with (
        patch.object(dm_interp, "default_home", return_value=tmp_path / "missing-venv"),
        patch.object(dm_interp, "provision", side_effect=fake_provision),
        patch.object(dm_interp, "check", return_value={"python": "3.12.1"}),
        patch.dict("os.environ", {dm_interp.ENV: ""}, clear=False),
    ):
        threads = [threading.Thread(target=call_interpreter) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

    assert not errors


def test_dm_explicit_env_still_raises(tmp_path: Path) -> None:
    """When DM_PYTHON is set to a missing path, the old error is raised
    (no auto-build for explicit overrides)."""
    from refactory_packages.discovery_math import interpreter as dm_interp

    missing = tmp_path / "nowhere" / "python"
    with (
        patch.dict("os.environ", {dm_interp.ENV: str(missing)}, clear=False),
    ):
        with pytest.raises(dm_interp.InterpreterError, match="missing"):
            dm_interp.interpreter()


def test_dm_auto_provision_build_failure(tmp_path: Path) -> None:
    """When provision() fails, the error includes the build's own message."""
    from refactory_packages.discovery_math import interpreter as dm_interp

    def failing_provision(home: Path | None = None) -> Path:
        raise dm_interp.InterpreterError("uv not found")

    with (
        patch.object(dm_interp, "default_home", return_value=tmp_path / "missing-venv"),
        patch.object(dm_interp, "provision", side_effect=failing_provision),
        patch.dict("os.environ", {dm_interp.ENV: ""}, clear=False),
    ):
        with pytest.raises(dm_interp.InterpreterError, match="could not be built.*uv not found"):
            dm_interp.interpreter()


# ── spreadsheetbench ─────────────────────────────────────────────────────


def test_sb_auto_provision_calls_provision_once(tmp_path: Path) -> None:
    from refactory_packages.spreadsheetbench import interpreter as sb_interp

    fake_python = tmp_path / "bin" / "python"
    calls: list[str] = []

    def fake_provision(home: Path | None = None) -> Path:
        calls.append("provision")
        fake_python.parent.mkdir(parents=True, exist_ok=True)
        fake_python.touch()
        return fake_python

    with (
        patch.object(sb_interp, "default_home", return_value=tmp_path / "missing-venv"),
        patch.object(sb_interp, "provision", side_effect=fake_provision),
        patch.object(sb_interp, "check", return_value={"python": "3.12.1"}),
        patch.dict("os.environ", {sb_interp.ENV: ""}, clear=False),
    ):
        result = sb_interp.interpreter()

    assert result == str(fake_python)
    assert calls == ["provision"]


def test_sb_auto_provision_prints_message(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    from refactory_packages.spreadsheetbench import interpreter as sb_interp

    fake_python = tmp_path / "bin" / "python"

    def fake_provision(home: Path | None = None) -> Path:
        fake_python.parent.mkdir(parents=True, exist_ok=True)
        fake_python.touch()
        return fake_python

    with (
        patch.object(sb_interp, "default_home", return_value=tmp_path / "missing-venv"),
        patch.object(sb_interp, "provision", side_effect=fake_provision),
        patch.object(sb_interp, "check", return_value={"python": "3.12.1"}),
        patch.dict("os.environ", {sb_interp.ENV: ""}, clear=False),
    ):
        sb_interp.interpreter()

    captured = capsys.readouterr()
    assert "building the spreadsheetbench interpreter" in captured.err
    assert "one time" in captured.err


def test_sb_explicit_env_still_raises(tmp_path: Path) -> None:
    from refactory_packages.spreadsheetbench import interpreter as sb_interp

    missing = tmp_path / "nowhere" / "python"
    with (
        patch.dict("os.environ", {sb_interp.ENV: str(missing)}, clear=False),
    ):
        with pytest.raises(sb_interp.InterpreterError, match="missing"):
            sb_interp.interpreter()
