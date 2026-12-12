"""How create's reviewers judge a built tool (`create.BUILT_TOOL_REVIEW`).

A package run's reviewers judge each ask in the brief as MET, NOT MET or NOT VERIFIED and
write the verdicts in a form `design_ops.design_findings` reads: a NOT MET is a blocking
line, a NOT VERIFIED is a failed probe, which is a finding with an id (the judge must
account for it) and never a blocking line. Design mode's reviewers never get the section.
"""
from __future__ import annotations

import re

import pytest

from refactory_dsh import build_loop, design_ops, nn
from refactory_dsh.create import BUILT_TOOL_REVIEW, REVIEW_FORMAT, CreateMode
from refactory_dsh.create_ops import blocking_findings
from refactory_dsh.design import DesignMode
from refactory_dsh.edit import EditMode

HEADING = "## Judging the built tool"


def _formats(prompt: str) -> tuple[str, str]:
    """The two line formats a reviewer's prompt states: a NOT MET's and a NOT VERIFIED's."""
    not_met = re.search(r"Write each NOT MET as `([^`]+)`", prompt)
    not_verified = re.search(r"A NOT VERIFIED is not BLOCKING: list it under `## Probes` as "
                             r"`([^`]+)`", prompt)
    assert not_met and not_verified, "the reviewer's prompt does not state the verdict format"
    return not_met[1], not_verified[1]


def _fill(line: str, **words: str) -> str:
    for name, value in words.items():
        line = line.replace(f"<{name}>", value)
    assert "<" not in line, line
    return line


def _review(prompt: str, *, not_met: list[tuple[str, str]], not_verified: list[tuple[str, str]],
            met: list[str]) -> str:
    """A review written as ``prompt`` asks: one verdict per ask."""
    blocking, probe = _formats(prompt)
    lines = ["# Review", ""]
    lines += [f"MET: {ask}" for ask in met]
    lines += [_fill(blocking, path=path, description=f"NOT MET: {ask}") for path, ask in not_met]
    lines += ["", "## Probes", "- PASS: the sample run finished (refactory run pkg/mode)"]
    lines += [_fill(probe, **{"the ask": ask, "what would verify it": how})
              for ask, how in not_verified]
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("mode_class", [CreateMode, EditMode], ids=["create", "edit"])
def test_a_review_in_the_stated_format_gives_one_finding_per_unmet_and_unverified_ask(
        mode_class, tmp_path):
    nodes = mode_class().build().nodes
    ctx = nn.RunContext(tmp_path)
    ctx.write_text("reviews/code-review.md", _review(
        nodes["code_reviewer"].prompt_template, met=["writes a report"],
        not_met=[("ops.py", "every row is counted"), ("mode.py", "stops on an empty input")],
        not_verified=[("works offline", "a run with the network off")]))
    ctx.write_text("reviews/qa.md", _review(
        nodes["qa_director"].prompt_template, met=[], not_met=[("ops.py", "keeps the header")],
        not_verified=[("handles a 1 GB file", "a run on a large input")]))

    found = {item["id"]: item["text"] for item in design_ops.design_findings(ctx)}

    assert list(found) == ["R1", "R2", "R3", "Q1", "Q2"]
    # A NOT MET is a blocking line of its review (the marker is read off it).
    assert found["R1"] == "ops.py: NOT MET: every row is counted"
    assert found["R2"] == "mode.py: NOT MET: stops on an empty input"
    assert found["Q1"] == "ops.py: NOT MET: keeps the header"
    assert blocking_findings(ctx.read_text("reviews/code-review.md")) == [found["R1"], found["R2"]]
    assert blocking_findings(ctx.read_text("reviews/qa.md")) == [found["Q1"]]
    # A NOT VERIFIED has an id, so the judge must account for it, and is no blocking line.
    assert found["R3"] == "NOT VERIFIED: works offline: a run with the network off"
    assert found["Q2"] == "NOT VERIFIED: handles a 1 GB file: a run on a large input"
    # A met ask and a passed probe are no finding.
    assert not any("writes a report" in text or "sample run" in text for text in found.values())


@pytest.mark.parametrize("mode_class", [CreateMode, EditMode], ids=["create", "edit"])
def test_a_package_runs_reviewers_are_told_the_verdicts_and_their_format(mode_class):
    nodes = mode_class().build().nodes
    for reviewer in build_loop.REVIEWERS:
        prompt = nodes[reviewer].prompt_template
        assert HEADING in prompt and REVIEW_FORMAT in prompt, reviewer
        assert "MET, NOT MET or NOT VERIFIED" in prompt
        assert "`## Tests` and `## Success check`" in prompt
        assert "Run what it produces from a fresh copy" in prompt
    assert "Write each NOT MET as `BLOCKING: <path>: <description>`." in REVIEW_FORMAT
    assert "A NOT VERIFIED is not BLOCKING" in REVIEW_FORMAT


def test_the_review_names_no_language_or_test_runner():
    for word in ("pytest", "tmp_path", "conftest", "Python", "import"):
        assert word not in BUILT_TOOL_REVIEW, word


def test_design_modes_reviewers_and_the_judge_never_get_the_package_section():
    """The section rides create's ``review_notes``: design's prompts stay as they were."""
    nodes = DesignMode().build().nodes
    for name in (*build_loop.REVIEWERS, "overwatch"):
        prompt = nodes[name].prompt_template
        assert HEADING not in prompt and "NOT VERIFIED:" not in prompt, name
    # The judge's accounting is not the review's to change: create's judge has the rules.
    judge = CreateMode().build().nodes["overwatch"].prompt_template
    assert build_loop.ACCOUNT_RULE in judge and build_loop.DISMISS_RULE in judge
    assert HEADING not in judge
