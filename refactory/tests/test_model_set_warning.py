"""Warn on unknown model name in ``refactory model set`` (F4).

When the provider has a known model catalogue, an unrecognized model name
prints a warning.  Known models are accepted silently.  Providers with no
catalogue never warn.
"""
from __future__ import annotations

import re
from pathlib import Path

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


def _find_deepseek_index() -> Path | None:
    """Find the pinned dsh-llm-deepseek lib/index.js in any reachable node_modules."""
    import subprocess

    from refactory_dsh.paths import project_root

    roots = [project_root()]
    try:
        git_root = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        common = Path(git_root).parent
        if common not in roots:
            roots.append(common)
    except (OSError, subprocess.SubprocessError):
        pass
    for root in roots:
        for candidate in (root, root.parent):
            for js in candidate.glob("node_modules/.pnpm/*dsh-llm-deepseek@*/**/lib/index.js"):
                name = str(js)
                if "dsh-llm-deepseek-api-key" not in name and "dsh-llm-deepseek-account" not in name:
                    return js
    return None


def test_known_models_matches_pinned_package() -> None:
    """KNOWN_MODELS must match the DEFAULT_MODELS in the pinned npm package."""
    js_path = _find_deepseek_index()
    if js_path is None:
        pytest.skip("dsh-llm-deepseek not installed (no node_modules)")
    text = js_path.read_text()
    ids = set(re.findall(r'id:\s*"([^"]+)"', text))
    assert ids, f"no model ids found in {js_path}"
    known = set(KNOWN_MODELS.get("deepseek-official", ()))
    assert known == ids, f"KNOWN_MODELS {known} != pinned package {ids} in {js_path}"
