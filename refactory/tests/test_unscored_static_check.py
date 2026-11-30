"""The static package check accepts a mode that says why it is unscored.

``nn.Mode.unscored_reason`` is the declared way to be unscored on purpose, and the
loaded-package check accepts it (sandbox ``validate`` script). The static check
demanded ``score()`` anyway, so a create run's builder was sent back for a correctly
declared unscored mode, then told to add ``score()``, then that its ``score()``
returning None crashed the smoke (c1_1129_2130: 4 build rounds, about 22 minutes).
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from refactory_dsh import sandbox


def _package(tmp_path: Path, class_body: str) -> Path:
    project = tmp_path / "proj"
    pkg = project / ".factory" / "packages" / "regtest"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(textwrap.dedent("""\
        from refactory_dsh.workflow.package import Package
        from .mode import RegTest
        PACKAGE = Package(name="regtest", modes=[RegTest])
    """))
    (pkg / "mode.py").write_text(
        "from refactory_dsh import nn\n\n"
        "class RegTest(nn.Mode):\n"
        "    name = 'reg_test'\n"
        + textwrap.indent(textwrap.dedent(class_body), "    ")
        + "    def build(self):\n"
        "        return nn.Graph()\n"
    )
    return project


def _score_problems(project: Path) -> list[str]:
    return [p for p in sandbox.ast_check("regtest", project=project) if "score()" in p]


@pytest.mark.parametrize("body", [
    "unscored_reason = 'judged by whether the written test fails now and passes once fixed'\n",
    "unscored_reason: str = 'judged by its test'\n",
    "unscored_reason = REASON\n",  # not a literal: the loaded-package check reads it
])
def test_a_mode_that_says_why_it_is_unscored_passes(tmp_path, body):
    assert _score_problems(_package(tmp_path, body)) == []


@pytest.mark.parametrize("body", [
    "",
    "unscored_reason = ''\n",
    "unscored_reason = '   '\n",
    "unscored_reason = None\n",
    "other_reason = 'judged by its test'\n",
])
def test_a_mode_with_no_score_and_no_reason_is_refused_and_told_both_ways(tmp_path, body):
    problems = _score_problems(_package(tmp_path, body))
    assert len(problems) == 1
    assert "unscored_reason" in problems[0]


def test_a_mode_with_score_passes(tmp_path):
    body = "def score(self, run):\n    return 1.0\n"
    assert _score_problems(_package(tmp_path, body)) == []
