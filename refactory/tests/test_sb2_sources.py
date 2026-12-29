"""SpreadsheetBench 2's train feedback lists the mismatches by where they start
(`spreadsheetbench_v2.sources`): from the output's own formulas, nothing of the answer
added, and exactly today's text wherever that cannot be read or the part is not train."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import openpyxl
import pytest

from refactory_packages.spreadsheetbench_v2 import evaluation_port, sources, tasks

from sb2_support import make_workbook
from test_spreadsheetbench_v2 import VAL, fake_lo, sb2_data, sb_python  # noqa: F401

SHEET = "My Data"
POSITION = f"'{SHEET}'!A1:H9,'Sums'!A1:A2"


def _book(path: Path, data: dict[str, Any], sums: dict[str, Any] | None = None) -> str:
    return str(make_workbook(path, [{"title": SHEET, "cells": data},
                                    {"title": "Sums", "cells": sums or {"A1": 0}}]))


def _f(formula: str, value: Any) -> dict[str, Any]:
    return {"f": formula, "v": value}


def _graded(tmp_path: Path, out: dict[str, Any], gold: dict[str, Any],
            out_sums: dict[str, Any] | None = None, gold_sums: dict[str, Any] | None = None):
    inp = _book(tmp_path / "in.xlsx", {"A1": 1})
    pred = _book(tmp_path / "out.xlsx", out, out_sums)
    g = evaluation_port.grade(inp, _book(tmp_path / "gold.xlsx", gold, gold_sums), pred, POSITION)
    return g, pred


#: Row 6 holds one wrong formula across C:F; the totals, a whole-column sum, a range and
#: another sheet's cell (quoted name) follow from it. B2 is a second, typed, source, that
#: only a text names.
OUT = {"B2": 5, "C2": 10, "D2": 20, "E2": 30, "F2": 40,
       **{f"{c}6": _f(f"={c}2*2", v) for c, v in zip("CDEF", (20, 40, 60, 80))},
       **{f"{c}8": _f(f"=SUM({c}6:{c}7)", v) for c, v in zip("CDEF", (20, 40, 60, 80))},
       "G8": _f("=SUM($C$8:F8)", 200), "H1": _f("=SUM(C:C)-C2", 40), "H9": _f('=IF(C6>0,"B2",0)', "B2")}
GOLD = {"B2": 6, "C2": 10, "D2": 20, "E2": 30, "F2": 40,
        **{f"{c}6": v for c, v in zip("CDEF", (30, 60, 90, 120))},
        **{f"{c}8": v for c, v in zip("CDEF", (30, 60, 90, 120))},
        "G8": 300, "H1": 60, "H9": "yes"}


def test_the_sources_come_first_with_what_depends_on_them(tmp_path):
    g, pred = _graded(tmp_path, OUT, GOLD, {"A1": _f(f"='{SHEET}'!G8+1", 201)}, {"A1": 301})
    assert len(g.errors) == 13
    assert sources.by_source(g.errors, pred, 20) == [
        f"Modification error at {SHEET}!C6:F6 (`=C2*2`): answer=30, output=20; "
        "8 further wrong cells depend on it",
        f"Modification error at {SHEET}!B2 (no formula): answer=6, output=5",
        "8 further wrong cells follow from these"]
    # The limit on sources is the limit on mismatches shown today.
    assert sources.by_source(g.errors, pred, 1)[1:] == [
        "... 1 more sources", "8 further wrong cells follow from these"]


@pytest.mark.parametrize("formula", ["=a1*2", "=$a$1*2", "='my data'!A1*2", "=SUM(a:a)*2",
                                     '=IF(TRUE,A1*2,"x")', "=_xlfn.STDEV.S(A1:A2)*2+1E0"])
def test_a_reference_in_any_case_is_followed(tmp_path, formula):
    """Excel reads cell and sheet names without case; a function or TRUE is no name."""
    g, pred = _graded(tmp_path, {"A1": 5, "B1": _f(formula, 10), "C1": _f("=B1", 10)},
                      {"A1": 6, "B1": 12, "C1": 12})
    assert sources.by_source(g.errors, pred, 20) == [
        f"Modification error at {SHEET}!A1 (no formula): answer=6, output=5; "
        "2 further wrong cells depend on it", "2 further wrong cells follow from these"]


def test_typed_cells_keep_a_line_each_and_the_two_kinds_are_never_merged(tmp_path):
    """Three typed cells of one row with three answers; and one formula across a row where
    the first cell must stay as it was (Regression) and the next must change."""
    g, pred = _graded(tmp_path, {"A5": 1, "B5": 2, "C5": 3, "D5": _f("=SUM(A5:C5)", 6),
                                 "A1": _f("=F1+1", 2), "B1": _f("=G1+1", 2), "C1": _f("=A1+B1", 4)},
                      {"A5": 10, "B5": 20, "C5": 30, "D5": 60, "A1": 1, "B1": 9, "C1": 10})
    lines = sources.by_source(g.errors, pred, 20)
    assert sorted(line.split(";")[0] for line in lines[:-1]) == sorted([
        f"Modification error at {SHEET}!A5 (no formula): answer=10, output=1",
        f"Modification error at {SHEET}!B5 (no formula): answer=20, output=2",
        f"Modification error at {SHEET}!C5 (no formula): answer=30, output=3",
        f"Regression error at {SHEET}!A1 (`=F1+1`): answer=1, output=2",
        f"Modification error at {SHEET}!B1 (`=G1+1`): answer=9, output=2"])


@pytest.mark.parametrize("formula", [
    "=SUM(S:T!A1)", "=SUM(S!A1:S!B2)", "=[1]S!A1*2", "=\u00dcbersicht!A1*2",   # the audit's
    "=@A1*2", "=A1.A2*2", "=A1:A2:A3", "=A1 A2", "=(A1,A2)", "=Rate*2", "=SUM(Table1[Rent])",
    "=INDIRECT(\"A1\")", "=OFFSET(A1,0,0)", "=A1#",
    "=SUM(A5:INDEX(A:A,1))",                                                  # no plain function name
    "=ROW(A1)", "=ROWS(A1:A2)", "=COLUMN(A1)", "=COLUMNS(A1:B1)", "=_xlfn.ISFORMULA(A1)",
    "=_xlfn.FORMULATEXT(A1)", "=CELL(\"address\",A1)", "=_xlfn.SHEET(A1)", "=_xlfn.SHEETS(A1)",
    "=AREAS(A1)", "=ISREF(A1)"])                                              # name it, do not read it
def test_a_formula_with_a_part_that_is_not_understood_is_shown_as_before(tmp_path, formula):
    """Not a list of exceptions: only cells, ranges, numbers, texts, known operators and
    functions are read; anything else, also what no rule names, is not guessed at."""
    out = {"A1": 5, "B1": _f("=A1*2", 10), "C1": _f("=A1", 5)}
    gold = {"A1": 6, "B1": 12, "C1": 6}
    g, pred = _graded(tmp_path, out, gold)
    assert sources.by_source(g.errors, pred, 20)
    g, pred = _graded(tmp_path, {**out, "B1": _f(formula, 10)}, gold)
    assert len(g.errors) == 3 and sources.by_source(g.errors, pred, 20) is None


def _roll(tmp_path: Path, cells: dict[str, Any]) -> tuple[list[str], Path]:
    book = openpyxl.Workbook()
    book.active.title = "Roll"
    for name, value in cells.items():
        book.active[name] = value
    book.save(tmp_path / "roll.xlsx")
    return [f"Modification error at Roll!{name}: answer=1, output=2" for name in cells], tmp_path / "roll.xlsx"


def test_an_array_formula_over_a_wrong_cell_is_shown_as_before(tmp_path):
    """B2 holds no formula of its own: the array formula in B1 fills it."""
    from openpyxl.worksheet.formula import ArrayFormula

    plain = {"A1": 5, "A2": 5, "B1": "=A1*2", "B2": 7, "C1": "=A1"}
    assert sources.by_source(*_roll(tmp_path, plain), 20)
    array = {**plain, "B1": ArrayFormula("B1:B2", "=A1:A2*2")}
    assert sources.by_source(*_roll(tmp_path, array), 20) is None


def test_a_text_that_looks_like_a_formula_is_a_typed_cell(tmp_path):
    """B1 holds the text "=A1": it reads nothing, so it is a source of its own."""
    errors, path = _roll(tmp_path, {"A1": 5, "B1": "=A1", "C1": "=A1+B1"})
    assert len(sources.by_source(errors, path, 20)) == 2
    book = openpyxl.load_workbook(path)
    book.active["B1"].data_type = "s"
    book.save(path)
    assert openpyxl.load_workbook(path).active["B1"].data_type == "s"
    assert sources.by_source(errors, path, 20) == [
        "Modification error at Roll!A1 (no formula): answer=1, output=2; 1 further wrong cells depend on it",
        "Modification error at Roll!B1 (no formula): answer=1, output=2; 1 further wrong cells depend on it",
        "1 further wrong cells follow from these"]


def test_long_formulas_count_against_the_steps(tmp_path):
    """200 formulas of 32,000 characters: more to read than the limit, so not read."""
    long = "=A1" + "+0" * 16000
    errors, path = _roll(tmp_path, {"A1": 5, **{f"B{row}": long for row in range(1, 201)}})
    started = time.monotonic()
    assert sources.by_source(errors, path, 20) is None
    assert time.monotonic() - started < 30
    errors, path = _roll(tmp_path, {"A1": 5, **{f"B{row}": long for row in range(1, 21)}})
    assert sources.by_source(errors, path, 20)[-1] == "20 further wrong cells follow from these"


def test_work_that_would_take_long_is_not_started(tmp_path):
    """1,500 cells that each read all the others: millions of links, shown as before."""
    book = openpyxl.Workbook()
    book.active.title = "Roll"
    book.active["A1"] = 5
    errors = ["Modification error at Roll!A1: answer=6, output=5"]
    for row in range(1, 1501):
        book.active[f"B{row}"] = "=SUM(A:B)"
        errors.append(f"Modification error at Roll!B{row}: answer=1, output=2")
    book.save(tmp_path / "dense.xlsx")
    started = time.monotonic()
    assert sources.by_source(errors, tmp_path / "dense.xlsx", 20) is None
    assert time.monotonic() - started < 10


def test_nothing_of_the_answer_is_added(tmp_path):
    """Every value in the new text is in the mismatch messages (all of them: a source may
    be one today's first 20 lines left out); the rest is the output's formula."""
    g, pred = _graded(tmp_path, OUT, GOLD)
    today = "\n".join(g.errors)
    for line in sources.by_source(g.errors, pred, 20)[:-1]:
        values = line.split("): ", 1)[1].split(";")[0]
        assert values in today and "answer=" in values


@pytest.mark.parametrize("out, gold", [
    ({"A1": 1, "B1": 5, "C1": 6}, {"A1": 1, "B1": 7, "C1": 8}),                 # no formulas
    ({"A1": _f("=B1", 2), "B1": _f("=A1", 2)}, {"A1": 3, "B1": 3}),             # a circle
    ({"A1": 5, "B1": _f("=A1", 5), "C1": _f("=D1", 2), "D1": _f("=C1", 2)},     # a circle apart
     {"A1": 6, "B1": 6, "C1": 3, "D1": 3}),
    ({"A1": 5, "C1": 5, "B1": _f('=INDIRECT("A1")+C1', 10)},                    # computed
     {"A1": 6, "C1": 6, "B1": 12}),
    ({"A1": 5}, {"A1": 6}),                                                     # one mismatch
    ({"A1": 5, "C1": 5, "B1": _f("=Rate*2+C1", 10)}, {"A1": 6, "C1": 6, "B1": 12}),   # a name
    ({"A1": 5, "C1": 5, "B1": _f("=SUM(Table1[Rent])+C1", 10)},                       # a table
     {"A1": 6, "C1": 6, "B1": 12}),
])
def test_what_cannot_be_ordered_is_shown_as_before(tmp_path, out, gold):
    g, pred = _graded(tmp_path, out, gold)
    assert g.errors and sources.by_source(g.errors, pred, 20) is None


def test_an_unreadable_workbook_or_message_or_too_much_work_is_shown_as_before(tmp_path, monkeypatch):
    g, pred = _graded(tmp_path, OUT, GOLD)
    assert sources.by_source(g.errors, pred, 20)
    broken = tmp_path / "broken.xlsx"
    broken.write_text("not a workbook")
    assert sources.by_source(g.errors, broken, 20) is None
    assert sources.by_source(g.errors, tmp_path / "absent.xlsx", 20) is None
    assert sources.by_source([*g.errors, "Sums worksheet not found"], pred, 20) is None
    monkeypatch.setattr(sources, "MOST", 5)
    assert sources.by_source(g.errors, pred, 20) is None
    monkeypatch.setattr(sources, "MOST", 5000)
    monkeypatch.setattr(sources, "STEPS", 10)
    assert sources.by_source(g.errors, pred, 20) is None


def test_the_steps_running_out_part_way_is_shown_as_before(tmp_path, monkeypatch):
    """Two sources of one cell: the steps run out after the first was followed."""
    g, pred = _graded(tmp_path, {"A1": 5, "A2": 5, "C1": _f("=A1+A2", 10)},
                      {"A1": 6, "A2": 6, "C1": 12})
    monkeypatch.setattr(sources, "STEPS", 18)  # 6 characters, two references, two sources
    assert len(sources.by_source(g.errors, pred, 20)) == 3
    monkeypatch.setattr(sources, "STEPS", 16)
    assert sources.by_source(g.errors, pred, 20) is None


def test_a_slow_machine_reads_the_same_output_the_same(tmp_path, monkeypatch):
    """The workbook takes a minute to load and every look at the clock is later: the
    feedback is what a fast machine gives (no clock decides it)."""
    import time

    g, pred = _graded(tmp_path, OUT, GOLD)
    fast = sources.by_source(g.errors, pred, 20)
    clock = iter(range(0, 10 ** 9, 60))
    monkeypatch.setattr(time, "monotonic", lambda: float(next(clock)))
    assert fast and sources.by_source(g.errors, pred, 20) == fast


def test_a_large_workbook_is_ordered_in_bounded_time(tmp_path, monkeypatch):
    """One wrong input, 1,800 cells that follow from it through cells, ranges and columns."""
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Roll"
    sheet["A1"] = 5
    errors = ["Modification error at Roll!A1: answer=6, output=5"]
    for row in range(2, 602):
        for col, formula in zip("ABC", (f"=A{row - 1}+1", f"=SUM(A$1:A{row})", "=SUM(A:A)")):
            sheet[f"{col}{row}"] = formula
            errors.append(f"Modification error at Roll!{col}{row}: answer=1, output=2")
    book.save(tmp_path / "large.xlsx")
    started = time.monotonic()
    lines = sources.by_source(errors, tmp_path / "large.xlsx", 20)
    assert time.monotonic() - started < 20
    assert lines == ["Modification error at Roll!A1 (no formula): answer=6, output=5; "
                     "1800 further wrong cells depend on it",
                     "1800 further wrong cells follow from these"]
    # The work is counted: with a twentieth of the steps it stops, and is shown as before.
    monkeypatch.setattr(sources, "STEPS", sources.STEPS // 20)
    assert sources.by_source(errors, tmp_path / "large.xlsx", 20) is None


def _verify(tmp_path: Path, part: str | None):
    task = tasks.SpreadsheetBenchV2Task()
    item = next(i for i in task.instances() if i.id == VAL)
    work = tmp_path / f"pass-{part}"
    (work / "item").mkdir(parents=True)
    make_workbook(work / "pred.xlsx", [{"title": "Sheet1", "cells": {
        "A1": 5, "B1": _f("=A1*3", 15), "A2": _f("=B1", 15)}}])
    (work / "final.json").write_text(json.dumps({"fail_reason": "", "n_turns": 1}))
    return task.verify(item, work, part=part), task.grade(item, work / "pred.xlsx")[0]


def test_only_train_feedback_is_ordered_and_the_grade_is_untouched(tmp_path, sb2_data):
    shown = {}
    for part in ("train", "val", "test", None):
        verdict, g = _verify(tmp_path, part)
        shown[part] = verdict.prediction
        assert (verdict.passed, verdict.score, verdict.details) == (
            False, tasks.cell_score(g), f"eval-mismatch: {tasks.failed_on(g)[:200]}")
        if part != "train":
            assert verdict.prediction == evaluation_port.feedback(g), part
    head = evaluation_port.feedback(g).split("\n")[:3]
    assert shown["train"].split("\n") == [
        *head, "Regression error at Sheet1!A1 (no formula): answer=1, output=5; "
        "2 further wrong cells depend on it", "2 further wrong cells follow from these"]
    assert shown["val"] == shown["test"] == shown[None] != shown["train"]
