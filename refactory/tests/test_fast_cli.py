"""Public fast authoring flags must reach the actual mode's declared knobs."""

import pytest

from refactory_dsh import cli, interactive, registry
from refactory_dsh.paths import REPO_ROOT


@pytest.mark.parametrize("mode,extra", [
    ("create_fast", ["--single"]),
    ("edit_fast", ["--revise", "counting_pack/fixed_step"]),
    ("design_fast", []),
])
def test_fast_check_and_timeout_reach_the_declared_run(monkeypatch, mode, extra):
    seen = []

    def prepared(identifier, **kwargs):
        state = registry.resolve(REPO_ROOT, identifier)[1]().state_dict()
        state = interactive.with_knobs(state, kwargs["knobs"])
        assert state["knobs"]["check"]["value"] == "python -c 'assert 1 + 1 == 2'"
        assert kwargs["timeout_s"] == 60
        assert state["knobs"]["repair_attempts"]["value"] == 1
        seen.append(identifier)
        return 0

    monkeypatch.setattr(interactive, "run", prepared)
    assert cli.main([
        "ceo", "a small change", "--mode", mode, *extra,
        "--check", "python -c 'assert 1 + 1 == 2'", "--timeout", "60",
        "--repair-attempts", "1", "--headless",
    ]) == 0
    assert seen == [f"default_pack/{mode}"]


def test_create_fast_with_target_routes_to_full_create(monkeypatch, capsys, tmp_path):
    """create_fast with --target prints a warning and routes to full create."""
    target = tmp_path / "repo"
    target.mkdir()
    seen = []

    def prepared(identifier, **kwargs):
        seen.append(identifier)
        return 0

    monkeypatch.setattr(interactive, "run", prepared)
    assert cli.main([
        "ceo", "build a test harness for this repo", "--mode", "create_fast",
        "--target", str(target), "--single", "--headless",
    ]) == 0
    assert seen == ["default_pack/create"]
    assert "full create" in capsys.readouterr().err


def test_create_fast_with_target_and_force_fast_stays_fast(monkeypatch, capsys, tmp_path):
    """--force-fast overrides the routing: create_fast stays create_fast."""
    target = tmp_path / "repo"
    target.mkdir()
    seen = []

    def prepared(identifier, **kwargs):
        seen.append(identifier)
        return 0

    monkeypatch.setattr(interactive, "run", prepared)
    assert cli.main([
        "ceo", "build a test harness for this repo", "--mode", "create_fast",
        "--target", str(target), "--force-fast", "--single", "--headless",
    ]) == 0
    assert seen == ["default_pack/create_fast"]
    assert "full create" not in capsys.readouterr().err
