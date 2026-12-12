"""How create's reviewers judge a built tool (`create.BUILT_TOOL_REVIEW`).

A package run's QA director, which runs the tool, judges each ask in the brief as MET,
NOT MET or NOT VERIFIED and writes the verdicts in a form `design_ops.design_findings`
reads: a NOT MET is a blocking line, a NOT VERIFIED is a failed probe, which is a finding with an id (the judge must
account for it) and never a blocking line. Both reviewers ask four questions of the tool.
Design mode's reviewers get neither section.
"""
from __future__ import annotations

import re

import pytest

from refactory_dsh import build_loop, design_ops, nn
from refactory_dsh.create import ASK_VERDICTS, BUILT_TOOL_REVIEW, REVIEW_FORMAT, CreateMode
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
def test_a_qa_report_in_the_stated_format_gives_one_finding_per_unmet_and_unverified_ask(
        mode_class, tmp_path):
    nodes = mode_class().build().nodes
    ctx = nn.RunContext(tmp_path)
    ctx.write_text("reviews/code-review.md", "# Code review\n\nThe code matches the design.\n")
    ctx.write_text("reviews/qa.md", _review(
        nodes["qa_director"].prompt_template, met=["writes a report"],
        not_met=[("ops.py", "every row is counted"), ("mode.py", "stops on an empty input")],
        not_verified=[("works offline", "a run with the network off"),
                      ("handles a 1 GB file", "a run on a large input")]))

    found = {item["id"]: item["text"] for item in design_ops.design_findings(ctx)}

    assert list(found) == ["Q1", "Q2", "Q3", "Q4"]
    # A NOT MET is a blocking line of the report (the marker is read off it).
    assert found["Q1"] == "ops.py: NOT MET: every row is counted"
    assert found["Q2"] == "mode.py: NOT MET: stops on an empty input"
    assert blocking_findings(ctx.read_text("reviews/qa.md")) == [found["Q1"], found["Q2"]]
    # A NOT VERIFIED has an id, so the judge must account for it, and is no blocking line.
    assert found["Q3"] == "NOT VERIFIED: works offline: a run with the network off"
    assert found["Q4"] == "NOT VERIFIED: handles a 1 GB file: a run on a large input"
    # A met ask and a passed probe are no finding.
    assert not any("writes a report" in text or "sample run" in text for text in found.values())


@pytest.mark.parametrize("mode_class", [CreateMode, EditMode], ids=["create", "edit"])
def test_only_the_qa_director_gives_the_verdicts_and_both_reviewers_ask_the_questions(mode_class):
    nodes = mode_class().build().nodes
    qa, code = (nodes[name].prompt_template for name in ("qa_director", "code_reviewer"))
    assert ASK_VERDICTS in qa and REVIEW_FORMAT in ASK_VERDICTS
    assert "MET, NOT MET or NOT VERIFIED" in qa
    assert "`## Tests` and `## Success check`" in qa
    # The code reviewer reads the code: it gives no per-ask verdicts.
    assert "NOT VERIFIED" not in code and "## A verdict on each ask" not in code
    for prompt in (qa, code):
        assert BUILT_TOOL_REVIEW in prompt
    assert "Write each NOT MET as `BLOCKING: <path>: <description>`." in REVIEW_FORMAT
    assert "A NOT VERIFIED is not BLOCKING" in REVIEW_FORMAT


def test_the_questions_are_numbered_as_many_as_there_are_and_name_no_language():
    numbered = re.findall(r"^(\d)\. ", BUILT_TOOL_REVIEW, re.MULTILINE)
    assert numbered == ["1", "2", "3", "4"] and "Answer four questions" in BUILT_TOOL_REVIEW
    assert BUILT_TOOL_REVIEW.strip().splitlines()[-1].startswith("4. ")
    assert "Run what it produces from a fresh copy" in BUILT_TOOL_REVIEW.split("\n4. ")[0].split("\n3. ")[1]
    assert "one of them the tool's own check not running (a crash, a build error)" in BUILT_TOOL_REVIEW
    assert "is a finding" not in BUILT_TOOL_REVIEW and "(d)" not in BUILT_TOOL_REVIEW
    for word in ("pytest", "tmp_path", "conftest", "Python", "import"):
        assert word not in BUILT_TOOL_REVIEW + ASK_VERDICTS, word


def test_design_modes_reviewers_and_the_judge_never_get_the_package_sections():
    """The sections ride create's ``review_notes``: design's prompts stay as they were."""
    nodes = DesignMode().build().nodes
    for name in (*build_loop.REVIEWERS, "overwatch"):
        prompt = nodes[name].prompt_template
        assert HEADING not in prompt and "NOT VERIFIED:" not in prompt, name
    # The judge's accounting is not the review's to change: create's judge has the rules.
    judge = CreateMode().build().nodes["overwatch"].prompt_template
    assert build_loop.ACCOUNT_RULE in judge and build_loop.DISMISS_RULE in judge
    assert HEADING not in judge and "## A verdict on each ask" not in judge
