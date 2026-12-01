"""Warn on unknown model name in ``refactory model set`` (F4).

When the provider has a known model catalogue, an unrecognized model name
prints a warning.  Known models are accepted silently.  Providers with no
catalogue never warn.
"""
from __future__ import annotations

import pytest

from refactory_dsh.cli import KNOWN_MODELS, _warn_unknown_model


def test_known_model_no_warning(capsys: pytest.CaptureFixture) -> None:
    _warn_unknown_model("deepseek-official", "deepseek-v4-pro")
    captured = capsys.readouterr()
    assert captured.err == ""


def test_unknown_model_warns(capsys: pytest.CaptureFixture) -> None:
    _warn_unknown_model("deepseek-official", "claude-bogus-1")
    captured = capsys.readouterr()
    assert "warning" in captured.err
    assert "claude-bogus-1" in captured.err
    assert "deepseek-official" in captured.err
    assert "not in" in captured.err


def test_unknown_provider_no_warning(capsys: pytest.CaptureFixture) -> None:
    _warn_unknown_model("some-new-provider", "whatever-model")
    captured = capsys.readouterr()
    assert captured.err == ""


def test_warning_lists_known_models(capsys: pytest.CaptureFixture) -> None:
    _warn_unknown_model("deepseek-official", "bogus")
    captured = capsys.readouterr()
    for model in KNOWN_MODELS["deepseek-official"]:
        assert model in captured.err


def test_warning_does_not_refuse(capsys: pytest.CaptureFixture) -> None:
    """The warning is printed but _warn_unknown_model does not raise or return
    a failure code — it warns, not refuses."""
    _warn_unknown_model("deepseek-official", "future-model-2027")
    # no exception raised
