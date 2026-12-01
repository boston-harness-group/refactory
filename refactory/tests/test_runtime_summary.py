"""Human-readable summary line for ``refactory runtime`` (F3).

The JSON output is unchanged (scripts depend on it); a one-line summary is
printed to stderr so a person sees what matters at a glance.
"""
from __future__ import annotations

from refactory_dsh.cli import _runtime_summary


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
