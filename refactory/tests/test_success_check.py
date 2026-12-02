"""The success condition's one reader (`success_check`, C55 with C57).

The approved design's ``## Success check`` is the source of truth; the strategy's ``output``
is the draft `read` falls back to; `adopt` keeps ``brief.json``'s fields in line, so a
correction to the section at the gate reaches every reader.
"""
from __future__ import annotations

import json

import pytest

from refactory_dsh import success_check

DESIGN = """# looped_pkg

## Summary
It migrates calls.

## Success check
Condition: "every call of the old API is migrated, however it is imported"
- changes_code: the migrated modules
- writes_report: the list of what was left
- `diagram`: a picture of the call graph

## Changes
- ops.py: the migration
"""


def test_the_section_is_read_with_each_outputs_contract():
    check = success_check.parse(DESIGN)
    assert check is not None and check.source == "design" and not check.problems
    assert check.condition == "every call of the old API is migrated, however it is imported"
    assert [(o.kind, o.what) for o in check.outputs] == [
        ("changes_code", "the migrated modules"), ("writes_report", "the list of what was left"),
        ("diagram", "a picture of the call graph")]
    assert check.kind == "changes_code"
    assert [o.kind for o in check.contracted] == ["changes_code", "writes_report"]
    # The next section is not read into this one.
    assert all("ops.py" not in o.what for o in check.outputs)


def test_the_card_says_plainly_what_has_no_contract():
    text = success_check.card(success_check.parse(DESIGN))
    assert text.splitlines()[0] == ("Success check: every call of the old API is migrated, "
                                    "however it is imported")
    assert "- changes_code (the migrated modules): checked by a hidden test" in text
    assert ("- diagram (a picture of the call graph): checked by nothing of its own (no "
            "contract for 'diagram'), so only the platform's generic cases") in text
    assert success_check.card(success_check.SuccessCheck()).startswith(
        "Success check: none is named, so the tool is checked by only the platform's generic")


@pytest.mark.parametrize("section, problem", [
    ("## Success check\n- changes_code: x\n", "no `Condition:` line"),
    ("## Success check\nCondition: it works\n", "lists no output"),
])
def test_an_incomplete_section_says_what_it_lacks(section, problem):
    check = success_check.parse(section)
    assert check is not None and any(problem in p for p in check.problems)


def test_read_takes_the_design_over_the_strategys_draft(tmp_path):
    (tmp_path / "strategy.json").write_text(json.dumps(
        {"output": {"kind": "writes_test", "success": "the test fails on the bug"}}))
    drafted = success_check.read(tmp_path)
    assert (drafted.source, drafted.kind, drafted.condition) == (
        "strategy", "writes_test", "the test fails on the bug")
    assert "the plan's draft" in success_check.card(drafted)
    (tmp_path / "design.md").write_text(DESIGN)
    approved = success_check.read(tmp_path)
    assert (approved.source, approved.kind) == ("design", "changes_code")
    # A strategy with no condition takes its kind's meaning; one with no output is none.
    (tmp_path / "design.md").unlink()
    (tmp_path / "strategy.json").write_text('text {"output": {"kind": "writes_report"}} more')
    assert success_check.read(tmp_path).condition == success_check.OUTPUT_KINDS["writes_report"]
    (tmp_path / "strategy.json").write_text("{}")
    assert success_check.read(tmp_path).problems


def test_adopt_carries_a_gate_correction_into_the_brief(tmp_path):
    (tmp_path / "brief.json").write_text(json.dumps({"brief": "migrate", "name": "x"}))
    (tmp_path / "design.md").write_text(DESIGN)
    success_check.adopt(tmp_path)
    brief = json.loads((tmp_path / "brief.json").read_text())
    assert brief["output_kind"] == "changes_code" and brief["brief"] == "migrate"
    assert brief["success_condition"].startswith("every call of the old API")
    # The person corrects the condition at the gate; apply_corrections rewrites the section.
    (tmp_path / "design.md").write_text(DESIGN.replace("however it is imported",
                                                       "including dynamic imports"))
    success_check.adopt(tmp_path)
    brief = json.loads((tmp_path / "brief.json").read_text())
    assert brief["success_condition"].endswith("including dynamic imports")
    assert brief["success_check"]["outputs"][1]["kind"] == "writes_report"
    # Neither names one: the fields go.
    (tmp_path / "design.md").write_text("# x\n")
    success_check.adopt(tmp_path)
    assert "output_kind" not in json.loads((tmp_path / "brief.json").read_text())
