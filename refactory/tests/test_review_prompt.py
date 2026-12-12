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
    not_met = re.search(r"Write each NOT MET as (BLOCKING: <path>: <description>)\. ", prompt)
    not_verified = re.search(r"A NOT VERIFIED is not a blocking finding: list it under "
                             r"`## Probes` as `([^`]+)`", prompt)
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
    ctx = nn.RunContext(tmp_path, facts={"acceptance": "package"})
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
    # The marker is shown plain, never in a code span a reviewer would copy (dm-225).
    assert "Write each NOT MET as BLOCKING: <path>: <description>." in REVIEW_FORMAT
    assert "A NOT VERIFIED is not a blocking finding" in REVIEW_FORMAT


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


# ── a verdict written any other way is still a finding (package runs) ───────────────────

#: Ways reviewers wrote a NOT MET without the stated blocking line. Written here as a
#: reviewer would, not from the prompt's format.
NOT_MET_VARIANTS = {
    "no marker": "NOT MET: ops.py: rows counted\n\n## Probes\n- PASS: x\n",
    "bullet": "- NOT MET: rows counted (ops.py)\n",
    "marker after the verdict": "- rows counted: NOT MET (BLOCKING): ops.py drops the last row\n",
    "bold, a dash": "- **NOT MET** — BLOCKING: ops.py: rows\n",
    "table row": "| ask | verdict |\n|---|---|\n| rows counted | NOT MET (BLOCKING) |\n",
    "a lower-case marker": "blocking: ops.py: not met: rows counted\n",
    "a title-case marker": "Blocking: ops.py: NOT MET: rows counted\n",
    "a heading with the ask": "### NOT MET: rows counted (ops.py)\n",
}
#: Ways reviewers wrote a NOT VERIFIED that the probe list did not read.
NOT_VERIFIED_VARIANTS = {
    "outside the probes": "## Asks\n- NOT VERIFIED: offline: run w/o net\n\n## Probes\n- PASS: x\n",
    "in the probes, no FAIL": "## Probes\n- NOT VERIFIED: offline: run w/o net\n",
    "a dash after FAIL": "## Probes\n- FAIL - NOT VERIFIED: offline\n",
    "star bullet": "## Probes\n* FAIL: NOT VERIFIED: offline\n",
    "bold FAIL": "## Probes\n- **FAIL**: NOT VERIFIED: offline\n",
    "numbered": "## Probes\n1. FAIL: NOT VERIFIED: offline\n",
    "another heading": "## Probes run\n- FAIL: NOT VERIFIED: offline\n",
    "a second probes section": "## Probes\n- PASS: a\n\n## Verdicts\nMET: a\n\n## Probes\n- FAIL: NOT VERIFIED: offline\n",
    "under a sub-heading": "## Probes\n### Asks\n- FAIL: NOT VERIFIED: offline\n",
    "called blocking by mistake": "## Probes\n- FAIL: NOT VERIFIED: offline — BLOCKING until run\n",
    "says it is not blocking": "## Probes\n- FAIL: NOT VERIFIED (not BLOCKING): offline: a run\n",
    "table row": "| ask | verdict |\n|---|---|\n| works offline | NOT VERIFIED |\n",
}
#: Lines that name a verdict and give none.
NO_VERDICT = {
    "a fenced example": "The format:\n```\n- FAIL: NOT VERIFIED: <the ask>\nNOT MET: x\n```\n",
    "a block quote": "> NOT MET: rows counted\n",
    "a code span": "I looked for `NOT MET` lines and `NOT VERIFIED` ones.\n",
    "a legend": "Each ask is MET, NOT MET or NOT VERIFIED.\n| ask | MET | NOT MET | NOT VERIFIED |\n",
    "none": "NOT MET: none\nNOT VERIFIED: 0\n## NOT MET\n**NOT VERIFIED**\n",
    "met": "MET: rows counted\nmethod not metered\n",
    # What a clean review says in passing: prose, counts, denials, a passed probe.
    "lower-case prose": "The second ask was not met in my first run but passes after rerun.\n"
                        "The ask that rows are counted is not met: ops.py drops the last row.\n",
    "nothing was": "Nothing was NOT MET.\n",
    "none": "All asks MET; none NOT MET.\nNo ask is NOT VERIFIED\nNo NOT VERIFIED asks\n",
    "a count of asks": "NOT MET: 0 asks\n",
    "a summary line": "MET 4, NOT MET 0, NOT VERIFIED 0\n",
    "a summary list": "- MET: 4\n- NOT MET: 0\n- NOT VERIFIED: 0\n",
    "not verified, in prose": "I have not verified the Windows path since the brief does not ask.\n",
    "a passed probe": "## Probes\n- PASS: the tool exits 2 when preconditions are not met (run.sh)\n"
                      "- PASS: an input that is NOT MET by the schema is refused (run.sh)\n",
    "a table header": "| ask | MET / NOT MET / NOT VERIFIED |\n",
    "an earlier report": "## Previous review\n- NOT MET: rows counted\n\n## Current review\nMET: rows counted\n",
}


def _found(tmp_path, text: str, *, acceptance: str = "package", report: str = "reviews/qa.md"):
    ctx = nn.RunContext(tmp_path, facts={"acceptance": acceptance})
    ctx.write_text(report, "# Review\n\n" + text)
    return design_ops.design_findings(ctx)


@pytest.mark.parametrize("text", NOT_MET_VARIANTS.values(), ids=NOT_MET_VARIANTS.keys())
@pytest.mark.parametrize("report", ["reviews/qa.md", "reviews/code-review.md"])
def test_a_not_met_however_written_is_a_finding_of_a_package_run(text, report, tmp_path):
    [finding] = _found(tmp_path, text, report=report)
    assert finding["id"] in ("Q1", "R1") and "not met" in finding["text"].lower()
    assert "rows" in finding["text"] and "*" not in finding["text"]


@pytest.mark.parametrize("text", NOT_VERIFIED_VARIANTS.values(), ids=NOT_VERIFIED_VARIANTS.keys())
def test_a_not_verified_however_written_has_an_id_and_is_no_blocking_line(text, tmp_path):
    [finding] = _found(tmp_path, text)
    assert finding["id"] == "Q1" and "NOT VERIFIED" in finding["text"]
    assert "offline" in finding["text"]
    # The judge must account for it (it has an id); the review did not block on it.
    assert blocking_findings("# Review\n\n" + text) == []


#: Other spellings of the two verdicts, in a verdict's place; each is read in any case.
VERDICT_SPELLINGS = {
    "not met, lower case": ("- not met: rows counted (ops.py)\n", "not met"),
    "unmet": ("- unmet: rows counted (ops.py)\n", "unmet"),
    "partially met": ("- partially met: rows counted (ops.py)\n", "partially met"),
    "not verified, lower case": ("- not verified: offline: run w/o net\n", "not verified"),
    "unverified": ("- unverified: offline: run w/o net\n", "unverified"),
}


@pytest.mark.parametrize("text, word", VERDICT_SPELLINGS.values(), ids=VERDICT_SPELLINGS.keys())
def test_another_spelling_of_a_verdict_is_one_finding(text, word, tmp_path):
    """Mutation: read only the upper-case spelling → each line gives no finding."""
    [finding] = _found(tmp_path, text)
    assert finding["id"] == "Q1" and word in finding["text"]
    assert blocking_findings("# Review\n\n" + text) == []


#: Verdicts whose own words begin like a denial ("nothing", "0"): each is an ask's verdict.
VERDICTS_THAT_START_LIKE_A_DENIAL = {
    "nothing ran it": "- NOT VERIFIED: nothing ran the --dry-run ask\n",
    "0 rows": "- NOT MET: 0 rows are written when the input has three\n",
    "an ask that begins with no": "- no output on empty input: NOT MET\n",
    "an ask that begins with no, a table row": "| ask | verdict |\n|---|---|\n| no output on empty input | NOT MET |\n",
    "an ask that begins with no, no separator": "- no output on empty input NOT MET\n",
    "table row": "| ask | verdict | why |\n|---|---|---|\n| --dry-run changes nothing on disk | NOT VERIFIED | nothing ran it |\n",
}


@pytest.mark.parametrize("text", VERDICTS_THAT_START_LIKE_A_DENIAL.values(),
                         ids=VERDICTS_THAT_START_LIKE_A_DENIAL.keys())
def test_a_verdict_whose_words_begin_like_a_denial_is_still_a_finding(text, tmp_path):
    """Mutation: let "nothing"/"none"/"0" right after the verdict deny it wherever the line
    goes on → the first three are dropped. Mutation: let "no"/"nothing" before the verdict
    deny it in a line of any length → "no output on empty input NOT MET" is dropped."""
    [line] = design_ops.verdict_findings(text)
    [finding] = _found(tmp_path, text)
    assert finding["id"] == "Q1" and ("NOT VERIFIED" in line or "NOT MET" in line)


@pytest.mark.parametrize("text", NO_VERDICT.values(), ids=NO_VERDICT.keys())
def test_a_quotation_a_legend_or_an_empty_verdict_is_no_finding(text, tmp_path):
    assert _found(tmp_path, text) == []
    assert design_ops.verdict_findings(text) == []
    assert _found(tmp_path, text, report="reviews/code-review.md") == []


def test_a_verdict_already_a_finding_is_listed_once(tmp_path):
    text = ("BLOCKING: ops.py: NOT MET: rows counted\n  the last row is NOT MET by the loop\n\n"
            "## Probes\n- FAIL: NOT VERIFIED: offline: a run with the network off\n")
    assert [item["id"] for item in _found(tmp_path, text)] == ["Q1", "Q2"]


@pytest.mark.parametrize("text", [
    "BLOCKING: ops.py: NOT MET: rows counted\n\n| rows counted | NOT MET |\n",
    "| Rows counted | NOT MET (BLOCKING) |\n\n- NOT MET: rows counted.\n",
    "- NOT VERIFIED: works offline\n\n## Probes\n- FAIL: NOT VERIFIED: works offline\n",
], ids=["a blocking line and a table row", "a table row and a bullet", "an ask list and a probe"])
def test_an_ask_named_by_two_verdict_lines_is_one_finding(text, tmp_path):
    assert [item["id"] for item in _found(tmp_path, text)] == ["Q1"]
    # Two asks stay two findings.
    two = text + "\n- NOT MET: the header is kept\n"
    assert [item["id"] for item in _found(tmp_path, two)] == ["Q1", "Q2"]


@pytest.mark.parametrize("text", [*NOT_MET_VARIANTS.values(), *NOT_VERIFIED_VARIANTS.values()])
def test_design_modes_findings_are_read_as_before(text, tmp_path):
    """Verdict lines are a package run's: a design run's reviews are read by their
    blocking lines and failed probes only."""
    from refactory_dsh.create_ops import split_core

    review = "# Review\n\n" + text
    expected = split_core(blocking_findings(review))[0]
    expected += [probe for probe in design_ops._probe_findings(review) if probe not in expected]
    for facts in ({"acceptance": "tests"}, {}):
        ctx = nn.RunContext(tmp_path, facts=facts)
        ctx.write_text("reviews/qa.md", review)
        assert [item["text"] for item in design_ops.design_findings(ctx)] == expected
