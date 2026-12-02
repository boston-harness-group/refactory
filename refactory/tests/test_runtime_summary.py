"""Human-readable summary line for ``refactory runtime`` (F3).

The JSON output is unchanged (scripts depend on it); a one-line summary is
printed to stderr so a person sees what matters at a glance.
"""
from __future__ import annotations

from unittest.mock import patch

import pytest

from refactory_dsh.cli import _runtime_human, _runtime_summary


def test_summary_with_full_route() -> None:
    payload = {
        "nested": {
            "provider": "deepseek-official",
            "model": "deepseek-v4-pro",
            "ready": True,
        },
        "model_route": {
            "source": {"provider": "stored choice", "model": "stored choice"},
        },
    }
    line = _runtime_summary(payload)
    assert "deepseek-official/deepseek-v4-pro" in line
    assert "stored choice" in line
    assert "ready: yes" in line


def test_summary_with_unverified_ready() -> None:
    payload = {
        "nested": {
            "provider": "anthropic",
            "model": "claude-sonnet-4-20250514",
            "ready": None,
        },
        "model_route": {
            "source": {"provider": "flag", "model": "flag"},
        },
    }
    line = _runtime_summary(payload)
    assert "ready: unverified" in line
    assert "flag" in line


def test_summary_with_no_model_chosen() -> None:
    payload = {
        "nested": {
            "provider": "(none chosen)",
            "model": "(none chosen)",
            "ready": False,
        },
        "model_route": {"source": {}},
    }
    line = _runtime_summary(payload)
    assert "(none chosen)" in line
    assert "ready: no" in line


def test_summary_starts_with_model() -> None:
    payload = {
        "nested": {"provider": "p", "model": "m", "ready": True},
        "model_route": {"source": {"model": "s"}},
    }
    assert _runtime_summary(payload).startswith("model: ")


def _mock_forward(_module: str, argv: list[str]) -> int:
    """Simulate _forward for runtime: print help text for -h/--help, JSON otherwise."""
    if '-h' in argv or '--help' in argv:
        print("usage: refactory runtime [options]")
        return 0
    import json as _json
    print(_json.dumps({"nested": {"provider": "p", "model": "m", "ready": True},
                       "model_route": {"source": {"model": "s"}}}))
    return 0


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_runtime_help_prints_output(flag: str, capsys: pytest.CaptureFixture) -> None:
    """``runtime -h`` and ``runtime --help`` must produce output, not 0 bytes."""
    from refactory_dsh.cli import main

    with patch("refactory_dsh.cli._forward", _mock_forward):
        code = main(["runtime", flag])
    assert code == 0
    captured = capsys.readouterr()
    assert len(captured.out) > 0
    assert "usage" in captured.out


def test_runtime_human_always_prints_stdout(capsys: pytest.CaptureFixture) -> None:
    """_runtime_human prints captured stdout even on parse failure (finally block)."""
    def _mock_forward_bad(_module: str, _argv: list[str]) -> int:
        print("not-json-but-still-output")
        return 0

    with patch("refactory_dsh.cli._forward", _mock_forward_bad):
        code = _runtime_human(["runtime"])
    assert code == 0
    captured = capsys.readouterr()
    assert "not-json-but-still-output" in captured.out
