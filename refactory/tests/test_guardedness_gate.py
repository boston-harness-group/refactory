"""R3 tests: test-guardedness gate enforces that new tests fail without the change."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from refactory_dsh.design_ops import enforce_guardedness
from refactory_dsh.nn import Verdict


#: A design run plans its delivery by asking gh for its login, so it asks the fake (dm-271).
pytestmark = pytest.mark.usefixtures("fake_gh")


class FakeCtx:
    """Minimal context for enforce_guardedness tests."""
    def __init__(self, files=None, facts=None, workdir=None):
        self._files = dict(files or {})
        self.facts = dict(facts or {})
        self.workdir = workdir or Path(".")
        self._knobs = {}

    def exists(self, name):
        return name in self._files

    def read_text(self, name):
        return self._files.get(name, "")

    def read_json(self, name, default=None):
        text = self._files.get(name)
        if text is None:
            return default
        return json.loads(text)

    def write_text(self, name, text):
        self._files[name] = text

    def write_json(self, name, data):
        self._files[name] = json.dumps(data)

    def set_fact(self, name, value):
        self.facts[name] = value

    def knob(self, name, default=""):
        return self._knobs.get(name, default)


def test_non_guarding_test_without_exemption_causes_reloop():
    """A new test that passes on the base blocks the check."""
    guardedness = {
        "summary": {"total_new_tests": 1, "guarding": 0, "not_guarding": 1},
        "results": [{"file": "test_foo.py", "guarding": False, "file_level": "pass"}],
    }
    ctx = FakeCtx(
        files={
            "test-guardedness.json": json.dumps(guardedness),
            "design.md": "# Design\n\n## Summary\n\nFix it.\n",
        }
    )
    result = enforce_guardedness(ctx)
    assert result == ["test_foo.py"]


def test_non_guarding_test_with_exemption_proceeds():
    """A test listed in ## Test guardedness exemptions is not blocked."""
    guardedness = {
        "summary": {"total_new_tests": 1, "guarding": 0, "not_guarding": 1},
        "results": [{"file": "test_foo.py", "guarding": False, "file_level": "pass"}],
    }
    design = (
        "# Design\n\n## Summary\n\nFix it.\n\n"
        "## Test guardedness exemptions\n\n"
        "- `test_foo.py` — pins existing behaviour\n"
    )
    ctx = FakeCtx(
        files={
            "test-guardedness.json": json.dumps(guardedness),
            "design.md": design,
        }
    )
    result = enforce_guardedness(ctx)
    assert result == []


def test_all_guarding_proceeds():
    """When all tests guard the change, no blocking happens."""
    guardedness = {
        "summary": {"total_new_tests": 2, "guarding": 2, "not_guarding": 0},
        "results": [
            {"file": "test_a.py", "guarding": True},
            {"file": "test_b.py", "guarding": True}],
    }
    ctx = FakeCtx(
        files={"test-guardedness.json": json.dumps(guardedness)}
    )
    result = enforce_guardedness(ctx)
    assert result == []


def test_no_guardedness_record_proceeds():
    """When there is no guardedness record, do not block."""
    ctx = FakeCtx()
    result = enforce_guardedness(ctx)
    assert result == []


def test_unavailable_guardedness_proceeds():
    """When guardedness is unavailable, do not block."""
    guardedness = {"unavailable": "the new tests could not be run on the base"}
    ctx = FakeCtx(
        files={"test-guardedness.json": json.dumps(guardedness)}
    )
    result = enforce_guardedness(ctx)
    assert result == []


def test_cannot_run_on_base_not_blocked():
    """Tests that cannot even run on the base (collection error) are NOT
    'passing without the change' — they are excluded from guardedness blocking."""
    guardedness = {
        "summary": {"total_new_tests": 2, "guarding": 0, "not_guarding": 1,
                     "cannot_run_on_base": 1},
        "results": [
            {"file": "test_new.py", "guarding": False, "file_level": "cannot_run_on_base"},
            {"file": "test_trivial.py", "guarding": False, "file_level": "pass"}],
    }
    ctx = FakeCtx(
        files={
            "test-guardedness.json": json.dumps(guardedness),
            "design.md": "# D\n\n## Summary\n\nS\n",
        }
    )
    result = enforce_guardedness(ctx)
    # Only test_trivial.py should be flagged, not test_new.py
    assert result == ["test_trivial.py"]


def test_cannot_run_on_base_alone_proceeds():
    """When the only non-guarding test is cannot_run_on_base, proceed."""
    guardedness = {
        "summary": {"total_new_tests": 1, "guarding": 0, "not_guarding": 0,
                     "cannot_run_on_base": 1},
        "results": [
            {"file": "test_new.py", "guarding": False, "file_level": "cannot_run_on_base"}],
    }
    ctx = FakeCtx(
        files={
            "test-guardedness.json": json.dumps(guardedness),
            "design.md": "# D\n\n## Summary\n\nS\n",
        }
    )
    result = enforce_guardedness(ctx)
    assert result == []


def test_reloop_message_names_tests():
    """The returned list names the specific test files."""
    guardedness = {
        "summary": {"total_new_tests": 2, "guarding": 0, "not_guarding": 2},
        "results": [
            {"file": "test_a.py", "guarding": False, "file_level": "pass"},
            {"file": "test_b.py", "guarding": False, "file_level": "pass"}],
    }
    ctx = FakeCtx(
        files={
            "test-guardedness.json": json.dumps(guardedness),
            "design.md": "# D\n\n## Summary\n\nS\n",
        }
    )
    result = enforce_guardedness(ctx)
    assert "test_a.py" in result
    assert "test_b.py" in result


def test_reloop_message_does_not_mention_editing_design_md():
    """The guardedness refusal must NOT tell the builder to edit design.md.

    The builder cannot write design.md, so the message should say to make
    the test fail without the change, or explain in the PR.
    """
    guardedness = {
        "summary": {"total_new_tests": 1, "guarding": 0, "not_guarding": 1},
        "results": [{"file": "test_foo.py", "guarding": False, "file_level": "pass"}],
    }
    ctx = FakeCtx(
        files={
            "test-guardedness.json": json.dumps(guardedness),
            "design.md": "# D\n",
        }
    )
    # Simulate what check_artifact does when enforce_guardedness returns tests
    unexempted = enforce_guardedness(ctx)
    assert unexempted == ["test_foo.py"]
    detail = (
        "BLOCKING: these new tests pass without the change: "
        + ", ".join(unexempted)
        + ". Make them fail without the change, or explain in the "
        "PR why each test pins existing behaviour."
    )
    assert "design.md" not in detail.lower()
    assert "make them fail" in detail.lower()


def test_guardedness_reloops_in_full_mode_integration(tmp_path, monkeypatch):
    """Guardedness enforcement in full mode reloops through repair(kind='check').

    The real compute_test_guardedness detects that test_foo.py (assert True)
    passes on the base → not guarding → gate_check reloops. The second emit
    adds ``import tool`` which fails on the base → guarding → proceeds.
    Uses ``python -m pytest -q`` so compute_test_guardedness can run the tests.
    """
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    from tests_support import (DESIGN_DOC_ANSWER,
                               RESEARCH_ANSWER,
                               REVIEW_ANSWERS, FakeModel, git_repo, render)
    from refactory_dsh.design import DesignMode

    repo = git_repo(tmp_path / "repo")

    from tests_support import OVERWATCH_PASS
    answers = [
        RESEARCH_ANSWER, "one plan",
        DESIGN_DOC_ANSWER,
        render({"tool.py": "print('v1')\n",
                "test_foo.py": "def test_foo():\n    assert True\n"}),  # first emit: not guarding
        render({"tool.py": "print('v2')\n",
                "test_foo.py": "def test_foo():\n    import tool\n    assert hasattr(tool, '__file__')\n"}),  # second emit: guarding
        *REVIEW_ANSWERS[:2],

        OVERWATCH_PASS]
    result = DesignMode().run(
        tmp_path / "run", model=FakeModel(answers),
        verdicts={"gate_strategy": "proceed"},
        task={"name": "guard_full", "brief": "a tool", "check": "python -m pytest -q",
              "target": str(repo)},
    )
    assert result.exit_ok, result.error
    # Guardedness was computed and the pipeline relooped at least once.
    tg = json.loads((tmp_path / "run" / "test-guardedness.json").read_text())
    assert tg.get("summary", {}).get("guarding", 0) >= 1, "guardedness must have passed"
