"""SpreadsheetBench 2: a workbook with iterative calculation (circular references).

What a recalculation gives it depends on the saved values it starts from. An output is
saved by openpyxl, formulas without values, so `prepare` starts such an input and golden
there too, and its grades check holds every golden to it. The stand-in recalculation
here models that dependence; the last test runs the real LibreOffice where there is one.
"""
from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path
from xml.etree.ElementTree import ParseError

import openpyxl
import pytest

from refactory_packages.spreadsheetbench import recalc
from refactory_packages.spreadsheetbench_v2 import evaluation_port as ev
from refactory_packages.spreadsheetbench_v2 import open_spreadsheet, prepare, tasks
from refactory_dsh.task import TaskError
from sb2_support import _cache
from test_spreadsheetbench_v2 import IDS, RELEASE, VAL, _rel, fake_lo, make_release  # noqa: F401

STEP = 100  # what the stand-in's iteration adds to the value a circular cell starts from


def _workbook(path: Path, saved: int | None, *, iterate: bool) -> Path:
    """Sheet1 with the answer (B1) and a formula cell A2, saved with the value ``saved``."""
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Sheet1"
    sheet["A1"], sheet["B1"], sheet["A2"] = 1, 7, "=A2+1"
    book.calculation.iterate = iterate
    book.save(path)
    if saved is not None:
        _cache(path, [(0, "A2", saved)])
    return path


def _recalculate(src: str, dst: str) -> tuple[bool, str]:
    """LibreOffice's stand-in: a formula cell of an iterative workbook becomes the value
    it starts from plus `STEP`; any other formula cell becomes `STEP`, whatever was saved."""
    formulas, values = openpyxl.load_workbook(src), openpyxl.load_workbook(src, data_only=True)
    start = values["Sheet1"]["A2"].value or 0
    formula = str(formulas["Sheet1"]["A2"].value or "").startswith("=")
    formulas.save(dst)
    if formula:
        _cache(Path(dst), [(0, "A2", start + STEP if formulas.calculation.iterate else STEP)])
    return True, ""


def _a2(path: Path) -> object:
    return openpyxl.load_workbook(path, data_only=True)["Sheet1"]["A2"].value


def _release(root: Path, monkeypatch, *, iterate: bool = True) -> tuple[Path, Path]:
    """The release of `make_release`, the val task's golden a workbook saved at 500;
    returns the release and that golden's source."""
    source, manifest = make_release(root)
    gold = _workbook(source / "Template" / RELEASE[2][4], 500, iterate=iterate)
    record = json.loads(manifest.read_text())
    record["tasks"][2]["golden"]["sha256"] = prepare.sha256(gold)
    manifest.write_text(json.dumps(record))
    monkeypatch.setenv(prepare.MANIFEST_ENV, str(manifest))
    return source, gold


def test_the_setting_is_read_from_the_workbook(tmp_path):
    assert prepare.iterates(_workbook(tmp_path / "on.xlsx", 5, iterate=True))
    assert not prepare.iterates(_workbook(tmp_path / "off.xlsx", 5, iterate=False))


def test_an_iterative_golden_starts_where_an_output_starts(tmp_path, monkeypatch, fake_lo):
    """The correct answer, saved as an output is and recalculated, passes its own golden;
    every other workbook is recalculated from the release's own file, as before."""
    source, gold = _release(tmp_path / "release", monkeypatch)
    out = tmp_path / "out"
    seen: list[str] = []

    def recording(src: str, dst: str) -> tuple[bool, str]:
        seen.append(src)
        return _recalculate(src, dst)

    record = prepare.prepare(source, out, recalculate=recording)
    assert record["iterative_from"] == prepare.METHOD
    started = [src for src in seen if Path(src).name.startswith(".start-")]
    inp, prepared = (out / rel for rel in _rel(2))
    # The golden, and the same task's input with it (its own file does not say so).
    assert sorted(started) == sorted(str(p.with_name(f".start-{p.name}")) for p in (inp, prepared))
    assert not any(Path(src).exists() for src in started)
    # Every file of the release goes to LibreOffice as it ships, those two first of all.
    assert sorted(set(seen) - set(started)) == sorted(
        {str(source / row[0] / name) for row in RELEASE for name in row[3:5]})
    assert seen.index(str(gold)) + 1 == seen.index(str(prepared.with_name(f".start-{prepared.name}")))
    assert _a2(prepared) == STEP  # not 500 + STEP: it started from nothing
    answer = tmp_path / "answer.xlsx"
    prepare.as_an_output(gold, tmp_path / "saved.xlsx")
    _recalculate(str(tmp_path / "saved.xlsx"), str(answer))
    assert ev.grade(str(inp), str(prepared), str(answer), "'Sheet1'!A1:B2").passed
    sanity = prepare.check_grades(out, recalculate=_recalculate)["sanity"]
    assert sanity["gold_fails"] == [] and sanity["as_outputs"] is True
    monkeypatch.setenv(tasks.DATA_ENV, str(out))
    assert VAL in [i.id for i in tasks.SpreadsheetBenchV2Task().instances()]


def test_a_release_file_openpyxl_cannot_open_is_saved_from_libreoffices_copy(tmp_path, monkeypatch):
    """A release file's properties may be XML openpyxl refuses (an unbound prefix), while
    LibreOffice opens it and writes a copy openpyxl reads: that copy is the one saved as
    an output, as it is the one a step opens."""
    source, gold = _release(tmp_path / "release", monkeypatch)
    with zipfile.ZipFile(gold) as book:
        members = {name: book.read(name) for name in book.namelist()}
    core = members["docProps/core.xml"].decode()
    members["docProps/core.xml"] = core.replace("</cp:coreProperties>",
                                                "<odd:x>1</odd:x></cp:coreProperties>").encode()
    with zipfile.ZipFile(gold, "w") as book:
        for name, data in members.items():
            book.writestr(name, data)
    with pytest.raises(ParseError, match="unbound prefix"):
        openpyxl.load_workbook(gold)
    record = json.loads(
        Path(os.environ[prepare.MANIFEST_ENV]).read_text())
    record["tasks"][2]["golden"]["sha256"] = prepare.sha256(gold)
    Path(os.environ[prepare.MANIFEST_ENV]).write_text(json.dumps(record))

    def libreoffice(src: str, dst: str) -> tuple[bool, str]:
        """The stand-in, reading past the properties as LibreOffice does."""
        if src != str(gold):
            return _recalculate(src, dst)
        with zipfile.ZipFile(tmp_path / "opened.xlsx", "w") as book:
            for name, data in members.items():
                book.writestr(name, core.encode() if name == "docProps/core.xml" else data)
        return _recalculate(str(tmp_path / "opened.xlsx"), dst)

    prepare.prepare(source, tmp_path / "out", recalculate=libreoffice)
    assert _a2(tmp_path / "out" / _rel(2)[1]) == STEP


@pytest.mark.parametrize("left", ["an interrupted prepare's progress", "the last method's record",
                                  "this method's record"])
def test_what_another_method_prepared_is_not_kept(tmp_path, monkeypatch, left):
    """An iterative task's workbooks made another way are prepared again, whether the
    earlier prepare finished (its record names its method) or was interrupted (an earlier
    version's progress is the files alone); the other files, and this method's, are kept."""
    source, gold = _release(tmp_path / "release", monkeypatch)
    out = tmp_path / "out"
    prepare.prepare(source, out, recalculate=_recalculate)
    prepared = out / _rel(2)[1]
    _recalculate(str(gold), str(prepared))  # as an earlier version left it
    record = json.loads((out / prepare.PREPARED_FILE).read_text())
    record["files"][_rel(2)[1]] = prepare.sha256(prepared)
    if left == "an interrupted prepare's progress":
        (out / prepare.PREPARED_FILE).unlink()
        (out / prepare.PROGRESS_FILE).write_text(json.dumps(record["files"]))
    else:
        if left == "the last method's record":
            record["iterative_from"] = "formulas, by task"
        (out / prepare.PREPARED_FILE).write_text(json.dumps(record))
    seen: list[str] = []
    after = prepare.prepare(source, out,
                            recalculate=lambda src, dst: seen.append(src) or _recalculate(src, dst))
    kept = left == "this method's record"
    assert len(seen) == (0 if kept else 4)  # the task's two workbooks, twice each
    assert _a2(prepared) == (500 + STEP if kept else STEP)
    assert after["iterative_from"] == prepare.METHOD


def test_an_input_that_iterates_takes_its_shared_golden_and_the_other_inputs_along(
        tmp_path, monkeypatch):
    """Two tasks share a golden; the second one's input iterates. The golden starts from
    formulas with it, and so the first task's input does: each task's pair starts alike."""
    source, manifest = make_release(tmp_path / "release")
    inp = _workbook(source / "Debugging" / RELEASE[1][3], 500, iterate=True)
    record = json.loads(manifest.read_text())
    record["tasks"][1]["input"]["sha256"] = prepare.sha256(inp)
    manifest.write_text(json.dumps(record))
    monkeypatch.setenv(prepare.MANIFEST_ENV, str(manifest))
    seen: list[str] = []
    prepare.prepare(source, tmp_path / "out",
                    recalculate=lambda src, dst: seen.append(src) or _recalculate(src, dst))
    group = {_rel(0)[0], _rel(1)[0], _rel(1)[1]}
    assert _rel(0)[1] == _rel(1)[1]
    assert sorted(src for src in seen if ".start-" in src) == sorted(
        str((tmp_path / "out" / rel).with_name(f".start-{Path(rel).name}")) for rel in group)
    assert _a2(tmp_path / "out" / _rel(1)[0]) == STEP


def test_a_workbook_without_iteration_is_prepared_from_its_own_file(tmp_path, monkeypatch):
    """Nothing changes for it: LibreOffice is handed the release's file itself."""
    source, gold = _release(tmp_path / "release", monkeypatch, iterate=False)
    seen: list[str] = []
    prepare.prepare(source, tmp_path / "out",
                    recalculate=lambda src, dst: seen.append(src) or _recalculate(src, dst))
    assert str(gold) in seen and not [s for s in seen if ".start-" in s]
    assert _a2(tmp_path / "out" / _rel(2)[1]) == STEP


def test_the_grades_check_stops_at_a_golden_no_correct_answer_can_match(tmp_path, monkeypatch,
                                                                        fake_lo):
    """A golden prepared from saved values (an earlier version's) passes against itself
    and fails once saved as an output is: the check names the task and asks to prepare
    again, the Task refuses the earlier check, and preparing again redoes that file alone."""
    source, gold = _release(tmp_path / "release", monkeypatch)
    out = tmp_path / "out"
    prepare.prepare(source, out, recalculate=_recalculate)
    # As an earlier version left it: recalculated from the release's saved values.
    prepared = out / _rel(2)[1]
    _recalculate(str(gold), str(prepared))
    assert _a2(prepared) == 500 + STEP
    record = json.loads((out / prepare.PREPARED_FILE).read_text())
    del record["iterative_from"]
    record["files"][_rel(2)[1]] = prepare.sha256(prepared)
    record["sanity"] = {"tasks_sha256": record["tasks_sha256"], "graded": 4, "gold_fails": [],
                        "input_passes": []}
    (out / prepare.PREPARED_FILE).write_text(json.dumps(record))
    monkeypatch.setenv(tasks.DATA_ENV, str(out))
    with pytest.raises(TaskError, match="check --grades"):
        tasks.SpreadsheetBenchV2Task().instances()
    with pytest.raises(prepare.PrepareError, match=f"{VAL}: its golden.*prepare .* again"):
        prepare.check_grades(out, recalculate=_recalculate)
    seen: list[str] = []
    prepare.prepare(source, out,
                    recalculate=lambda src, dst: seen.append(src) or _recalculate(src, dst))
    assert sorted(seen) == sorted([
        str(gold), str(source / "Template" / RELEASE[2][3]),
        *(str((out / rel).with_name(f".start-{Path(rel).name}")) for rel in _rel(2))])
    assert _a2(prepared) == STEP
    prepare.check_grades(out, recalculate=_recalculate)
    assert VAL in [i.id for i in tasks.SpreadsheetBenchV2Task().instances()]


@pytest.mark.skipif(not os.environ.get("SB2_REAL_SOFFICE") and recalc.soffice() is None,
                    reason="needs LibreOffice (or SB2_REAL_SOFFICE naming one)")
@pytest.mark.parametrize("iterate", [True, False])
def test_with_libreoffice_only_an_iterative_workbook_depends_on_its_saved_values(
        tmp_path, monkeypatch, iterate):
    if os.environ.get("SB2_REAL_SOFFICE"):
        monkeypatch.setenv(recalc.SOFFICE_ENV, os.environ["SB2_REAL_SOFFICE"])
    # The release's file, with values saved in it (never one LibreOffice wrote: it turns
    # iteration on in all it saves). The circle settles wherever it starts: at A1 from
    # nothing, at the saved 500 from the saved values.
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Sheet1"
    sheet["A1"], sheet["B1"] = 3, 7
    sheet["A2"], sheet["A3"] = ("=IF(A3>50,A3,A1)", "=A2") if iterate else ("=A1*2", "=A1")
    book.calculation.iterate = iterate
    release = tmp_path / "release.xlsx"
    book.save(release)
    _cache(release, [(0, "A2", 500), (0, "A3", 500)])
    assert prepare.iterates(release) is iterate

    def recalculated(src: Path, name: str) -> object:
        ok, why = open_spreadsheet.recalculate(str(src), str(tmp_path / name))
        assert ok, why
        return _a2(tmp_path / name)

    from_saved = recalculated(release, "from_saved.xlsx")
    prepare.as_an_output(release, tmp_path / "saved.xlsx")
    from_formulas = recalculated(tmp_path / "saved.xlsx", "from_formulas.xlsx")
    assert from_formulas == (3 if iterate else 6)
    prepare.as_an_output(tmp_path / "from_formulas.xlsx", tmp_path / "saved2.xlsx")
    assert recalculated(tmp_path / "saved2.xlsx", "again.xlsx") == from_formulas
    assert from_saved == (500 if iterate else 6)
