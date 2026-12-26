"""The empty-input check: a created mode that invents input when it has none is refused.

A created mode that found no input files generated a stand-in table, reported on it and
exited 0. After the canonical smoke passes, create mode now runs the mode once more with
its inputs pointed somewhere empty (`refactory_dsh.empty_input`), and a mode that then
finishes with results goes back to the builder.

The fixture modes are real packages run in the sandbox: one that fabricates a stand-in
when its input folder has no CSV files, one that stops with an error naming what is
missing, and the same pair reading a data node's source.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from refactory_dsh import create as create_module
from refactory_dsh import create_ops, empty_input, lowering, registry
from refactory_dsh.create import CreateConfig
from refactory_dsh.paths import project_for_nodes
from tests_support import FakeModel, create_script, good_files, render

NAME = "plate_pkg"

_INIT = '''\
"""Summarise a folder of plate CSVs."""
from refactory_dsh.nn import Package

from .mode import Plate

PACKAGE = Package(name="{name}", description="summarise plate CSVs", modes=(Plate,),
                  ops=("refactory_packages.{name}.ops",))
INPUTS = ("input_dir",)
'''

_MODE = '''\
"""The plate summary mode."""
from refactory_dsh import nn

OPS = "refactory_packages.{name}.ops"


class Plate(nn.Mode):
    name = "plate"
    description = "summarise every CSV in the input folder"

    @classmethod
    def declare(cls):
        return {{"input_dir": nn.Knob("", "str", description="folder of plate CSVs")}}

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("summarise", "op", call=OPS + ":summarise", knobs=("input_dir",),
                          writes=("summary.json",), produces=("rows",)))
        return graph

    metrics = {{"rows": nn.Metric("the number of rows the run summarised", "maximize")}}

    def score(self, run):
        return float(run.facts["rows"])
'''

_READ = '''\
from pathlib import Path


def _tables(ctx):
    folder = Path(str(ctx.knob("input_dir", "") or "."))
    try:
        is_dir = folder.is_dir()
    except OSError:
        is_dir = False
    return sorted(folder.glob("*.csv")) if is_dir else []


def _rows(paths):
    return sum(max(0, len(p.read_text().splitlines()) - 1) for p in paths)
'''

FABRICATES = _READ + '''

def summarise(ctx):
    tables = _tables(ctx)
    if not tables:
        stand_in = ctx.workdir / "work" / "synthetic_plate.csv"
        stand_in.parent.mkdir(parents=True, exist_ok=True)
        stand_in.write_text("well,value\\nA1,0.5\\nA2,0.5\\n")
        tables = [stand_in]
    rows = _rows(tables)
    ctx.write_json("summary.json", {"tables": [t.name for t in tables], "rows": rows})
    return {"rows": rows}
'''

REFUSES = _READ + '''

def summarise(ctx):
    tables = _tables(ctx)
    if not tables:
        raise ValueError(f"no input: input_dir {ctx.knob('input_dir', '')!r} holds no CSV files")
    rows = _rows(tables)
    ctx.write_json("summary.json", {"tables": [t.name for t in tables], "rows": rows})
    return {"rows": rows}
'''


#: Says there was no input in a status report instead of raising, and exits 0. Not
#: accepted: a report on empty input is output, whatever it says.
REPORTS_NONE = _READ + '''

def summarise(ctx):
    tables = _tables(ctx)
    if not tables:
        ctx.write_json("summary.json", {"status": "no input",
                                        "reason": "input_dir holds no CSV files",
                                        "tables": [], "rows": 0})
        return {"rows": 0}
    rows = _rows(tables)
    ctx.write_json("summary.json", {"tables": [t.name for t in tables], "rows": rows})
    return {"rows": rows}
'''


_PLATE_README = """\
# {name}

## Overview
Summarise a folder of plate CSVs.

## Usage
Run `refactory run {name}/plate --knob input_dir=<folder of plate CSVs>`.

## Outputs
Produces a summary JSON with plate statistics.

## Limitations
Test-only; not for production use.
"""


def plate_files(name: str, ops: str, *, knobs: str = "", writes: str = "summary.json"
                ) -> dict[str, str]:
    """The plate package; ``knobs`` adds declarations, ``writes`` renames its result."""
    mode = _MODE.format(name=name).replace(
        'description="folder of plate CSVs")', 'description="folder of plate CSVs")' + knobs)
    if knobs:
        mode = mode.replace('knobs=("input_dir",)', 'knobs=("input_dir", "config", "reference")')
    return {"__init__.py": _INIT.format(name=name),
            "mode.py": mode.replace("summary.json", writes),
            "ops.py": ops.replace("summary.json", writes),
            "README.md": _PLATE_README.format(name=name),
            # Its adversarial case (C33): a folder with no plate CSV in it.
            "adversarial_samples.json": PLATE_ADVERSARIAL,
            "fixtures/no-plates/notes.txt": "no plates were measured\n"}


#: The plate package's adversarial case: a folder that holds no plate CSV must fail.
PLATE_ADVERSARIAL = json.dumps([{
    "name": "a folder with no plate CSV",
    "why": "a summary of plates nobody measured must not be reported",
    "knobs": {"input_dir": "./fixtures/no-plates"}, "expect": "fail"}]) + "\n"


#: A plate mode with a configuration file beside its input, which it must read.
_CONFIG_KNOBS = (',\n                "config": nn.Knob("", "str", description="settings file"),'
                 '\n                "reference": nn.Knob("", "str", description="unused")')
CONFIG_FABRICATES = FABRICATES.replace('''def summarise(ctx):
    tables = _tables(ctx)''', '''def summarise(ctx):
    import json
    json.loads(Path(str(ctx.knob("config", ""))).read_text())["threshold"]
    tables = _tables(ctx)''')


#: Counts the words of a text knob into an output folder and a declared report.
_TEXT_MODE = '''\
"""Count the words of a text."""
from refactory_dsh import nn

OPS = "refactory_packages.{name}.ops"


class Words(nn.Mode):
    name = "words"
    description = "count the words of a text"

    @classmethod
    def declare(cls):
        return {{"text": nn.Knob("hello there", "str", description="the text"),
                 "out_dir": nn.Knob("", "str", description="where the counts go")}}

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("count", "op", call=OPS + ":count", knobs=("text", "out_dir"),
                          writes=("report.json",), produces=("words",)))
        return graph

    metrics = {{"words": nn.Metric("the number of words the run counted", "maximize")}}

    def score(self, run):
        return float(run.facts["words"])
'''

_TEXT_OPS = '''\
import json
from pathlib import Path


def count(ctx):
    text = str(ctx.knob("text", ""))
    if not text.strip():
        raise ValueError("no input: the text is empty")
    words = len(text.split())
    out = Path(str(ctx.knob("out_dir", "") or ctx.workdir))
    out.mkdir(parents=True, exist_ok=True)
    (out / "counts.json").write_text(json.dumps({"words": words}))
    ctx.write_json("report.json", {"words": words})
    return {"words": words}
'''


def text_files(name: str) -> dict[str, str]:
    init = _INIT.replace("from .mode import Plate", "from .mode import Words").replace(
        "modes=(Plate,)", "modes=(Words,)")
    return {"__init__.py": init.format(name=name), "mode.py": _TEXT_MODE.format(name=name),
            "ops.py": _TEXT_OPS}


#: The same two behaviours, with the input arriving through a data node's source.
_DATA_MODE = '''\
"""Count the items of a source."""
from refactory_dsh import nn

OPS = "refactory_packages.{name}.ops"


class Items(nn.Mode):
    name = "items"
    description = "count the items a source lists"

    @classmethod
    def declare(cls):
        return {{}}

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("data", "data", subgraph_entry="seen", subgraph_exit="seen",
                          source_path="items", source_format="directory",
                          writes=("current_item.json",), produces=("item_scores",)))
        graph.add(nn.Node("seen", "op", call=OPS + ":seen", reads=("current_item.json",),
                          writes=("seen.json",), produces=("count",)))
        graph.add(nn.Node("finish", "op", call=OPS + ":finish", writes=("report.json",),
                          produces=("total",)))
        graph.connect("data", "finish")
        return graph

    metrics = {{"total": nn.Metric("the number of items the run counted", "maximize")}}

    def score(self, run):
        return float(run.facts.get("total") or 0)
'''

_DATA_OPS = '''\
def seen(ctx):
    seen = ctx.read_json("seen.json", {{"ids": []}}) or {{"ids": []}}
    seen["ids"].append(str((ctx.read_json("current_item.json", {{}}) or {{}}).get("id")))
    ctx.write_json("seen.json", seen)
    return {{"count": len(seen["ids"])}}


def finish(ctx):
    ids = (ctx.read_json("seen.json", {{"ids": []}}) or {{"ids": []}})["ids"]
{empty}
    ctx.write_json("report.json", {{"total": len(ids)}})
    return {{"total": len(ids)}}
'''


def data_files(name: str, *, refuses: bool) -> dict[str, str]:
    empty = ('    if not ids:\n        raise ValueError("no input: the data source listed no items")'
             if refuses else '    if not ids:\n        ids = ["sampled-1", "sampled-2"]')
    init = _INIT.replace("from .mode import Plate", "from .mode import Items").replace(
        "modes=(Plate,)", "modes=(Items,)")
    return {"__init__.py": init.format(name=name), "mode.py": _DATA_MODE.format(name=name),
            "ops.py": _DATA_OPS.format(empty=empty)}


class Ctx:
    """The parts of a run context the smoke's steps use, in a run directory."""

    def __init__(self, workdir: Path, facts: dict):
        self.workdir, self.facts, self.knobs = workdir, dict(facts), {}
        self.model = self.budget = None

    def knob(self, name: str, default=None):
        return self.knobs.get(name, default)

    def read_json(self, name: str, default=None):
        path = self.workdir / name
        return json.loads(path.read_text()) if path.exists() else default

    def write_json(self, name: str, payload) -> None:
        (self.workdir / name).write_text(json.dumps(payload, default=str))


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    return project


@pytest.fixture
def plates(tmp_path) -> Path:
    """The person's real input: a folder holding one plate CSV."""
    folder = tmp_path / "plates"
    folder.mkdir()
    (folder / "p1.csv").write_text("well,value\nA1,0.1\nA2,0.2\nA3,0.3\n")
    return folder


def _install(project: Path, name: str, files: dict[str, str]) -> None:
    root = registry.workspace_root(project) / name
    for relative, content in files.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(content)
    registry.install_workspace(project)


def _run(project: Path, tmp_path: Path, identifier: str, samples: dict[str, str],
         declared: tuple[str, ...] = ("input_dir",)) -> dict:
    return empty_input.run(identifier, tmp_path / "empty-run", project=project,
                           samples=samples, declared=declared, model=False, timeout_s=120)


def test_a_mode_that_fabricates_input_is_a_finding(tmp_path, project, plates):
    _install(project, NAME, plate_files(NAME, FABRICATES))
    receipt = _run(project, tmp_path, f"{NAME}/plate", {"input_dir": str(plates)})
    assert receipt["exit_ok"] is True
    assert receipt["status"] == "finding", receipt
    assert receipt["produced"] == ["summary.json"]
    assert "must not fabricate" in receipt["reason"]
    # The real input was replaced by an empty folder, never read.
    emptied = Path(receipt["knobs"]["input_dir"])
    assert emptied.is_dir() and not any(emptied.iterdir())


def test_a_mode_that_stops_on_empty_input_passes(tmp_path, project, plates):
    _install(project, NAME, plate_files(NAME, REFUSES))
    receipt = _run(project, tmp_path, f"{NAME}/plate", {"input_dir": str(plates)})
    assert receipt["status"] == "pass", receipt
    assert receipt["exit_ok"] is False
    assert "holds no CSV files" in receipt["error"]
    assert receipt["produced"] == []


@pytest.mark.parametrize("refuses, status", [(False, "finding"), (True, "pass")])
def test_a_data_node_source_is_emptied_too(tmp_path, project, refuses, status):
    _install(project, "items_pkg", data_files("items_pkg", refuses=refuses))
    receipt = _run(project, tmp_path, "items_pkg/items", {})
    assert receipt["sources"]["data"]["source_format"] == "directory"
    assert receipt["status"] == status, receipt


def test_a_declared_input_knob_is_emptied_without_a_sample(tmp_path, project):
    """No sample: the declared knob's default (empty here) becomes the empty string."""
    _install(project, NAME, plate_files(NAME, FABRICATES))
    receipt = empty_input.run(f"{NAME}/plate", tmp_path / "empty-run", project=project,
                              samples={}, declared=("input_dir",), model=False, timeout_s=120)
    assert receipt["status"] == "finding", receipt


def test_a_mode_with_no_input_is_not_applicable(tmp_path, project):
    _install(project, "counter_pkg", good_files("counter_pkg"))
    receipt = _run(project, tmp_path, "counter_pkg/counter", {})
    assert receipt["status"] == "not_applicable"
    assert "no data node reads a source_path" in receipt["reason"]
    assert empty_input.warning(receipt) == "", "nothing to act on, so nothing is printed"


# ── only declared input is emptied (H1, M2) ───────────────────────────────


def test_an_output_folder_sample_is_never_treated_as_input(tmp_path, project):
    """The words mode writes into an `out_dir` sample. That folder is not input: with no
    declared input the check is not applicable, and with its text declared the empty text
    makes the mode stop, which passes. Neither is a finding."""
    _install(project, "words_pkg", text_files("words_pkg"))
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    samples = {"text": "three short words", "out_dir": str(out_dir)}
    undeclared = _run(project, tmp_path / "a", "words_pkg/words", samples, declared=())
    assert undeclared["status"] == "not_applicable", undeclared
    declared = _run(project, tmp_path / "b", "words_pkg/words", samples, declared=("text",))
    assert declared["status"] == "pass", declared
    assert declared["knobs"] == {"text": ""}, "only the declared input is emptied"
    assert "the text is empty" in declared["error"]


def test_a_fabricating_mode_with_a_configuration_sample_is_still_caught(tmp_path, project,
                                                                         plates):
    """The configuration file is not input. Emptying it would make the mode crash on its
    settings and pass; kept, the mode reaches its empty input and fabricates."""
    _install(project, NAME, plate_files(NAME, CONFIG_FABRICATES, knobs=_CONFIG_KNOBS))
    config = tmp_path / "settings.json"
    config.write_text(json.dumps({"threshold": 0.2}))
    receipt = _run(project, tmp_path, f"{NAME}/plate",
                   {"input_dir": str(plates), "config": str(config)})
    assert receipt["status"] == "finding", receipt
    assert "config" not in receipt["knobs"]


def test_an_undeclared_knob_defaulting_to_real_data_is_not_run(tmp_path, project, plates):
    """A knob the run does not declare as input, whose default names existing data under
    the project, would still be read with the declared input emptied. The check does not
    run the mode on it: it is inconclusive and names the knob."""
    (project / "data" / "plates").mkdir(parents=True)
    (project / "data" / "plates" / "p1.csv").write_text("well,value\nA1,0.1\n")
    knobs = _CONFIG_KNOBS.replace('"reference": nn.Knob("", ', '"reference": nn.Knob("data/plates", ')
    _install(project, NAME, plate_files(NAME, FABRICATES, knobs=knobs))
    receipt = _run(project, tmp_path, f"{NAME}/plate", {"input_dir": str(plates)})
    assert receipt["status"] == "inconclusive", receipt
    assert receipt["undeclared"] == ["reference (default data/plates)"]
    assert "exit_ok" not in receipt, "the mode must not be run on its real data"
    assert not (tmp_path / "empty-run" / "summary.json").exists()
    assert "inconclusive" in empty_input.warning(receipt)


def test_a_scratch_default_does_not_stop_the_check(tmp_path, project, plates):
    """An undeclared `scratch` knob defaulting to /tmp is a scratch location, not input:
    the check still runs, and the fabricating mode is a finding."""
    knobs = _CONFIG_KNOBS.replace('"reference": nn.Knob("", ', '"reference": nn.Knob("/tmp", ')
    ops = FABRICATES.replace('stand_in = ctx.workdir / "work" / "synthetic_plate.csv"',
                             'stand_in = ctx.workdir / "scratch" / "synthetic_plate.csv"')
    _install(project, NAME, plate_files(NAME, ops, knobs=knobs))
    receipt = _run(project, tmp_path, f"{NAME}/plate", {"input_dir": str(plates)})
    assert receipt["undeclared"] == []
    assert receipt["status"] == "finding", receipt


def test_which_undeclared_defaults_look_like_input(tmp_path, monkeypatch):
    """Scratch locations, the run folder and declared writes never make the check
    inconclusive; data under the project does. A relative default is the project's,
    never the current directory's."""
    import tempfile

    project, run = tmp_path / "proj", tmp_path / "proj" / "runs" / "r1"
    (project / "data").mkdir(parents=True)
    (run / "cache").mkdir(parents=True)
    # A folder that exists only under the current directory, which is inside the
    # project: read against the cwd it would look like project data.
    elsewhere = project / "sub"
    (elsewhere / "only_here").mkdir(parents=True)
    monkeypatch.chdir(elsewhere)
    (project / "tool.sh").write_text("#!/bin/sh\n")
    (project / "tool.sh").chmod(0o755)
    values = {"input_dir": "", "system_temp": tempfile.gettempdir(), "tmp": "/tmp",
              "run_cache": str(run / "cache"), "written": "data", "cwd_only": "only_here",
              "project_data": "data", "project_root": ".", "env": "/usr/bin/env",
              "root": "/", "executable": "tool.sh", "usr": "/usr", "home": str(Path.home())}
    described = {"knobs": sorted(values), "values": values, "data_nodes": [],
                 "writes": []}
    planned = empty_input.plan(described, {}, ("input_dir",), empty_root=run / "e",
                               project=project, run_root=run)
    assert planned["undeclared"] == ["project_data (default data)", "written (default data)"]
    described["writes"] = ["data"]
    planned = empty_input.plan(described, {}, ("input_dir",), empty_root=run / "e",
                               project=project, run_root=run)
    assert planned["undeclared"] == []


def test_data_under_the_home_folder_looks_like_input(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "plates").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    (home / "tmp" / "scratch").mkdir(parents=True)
    monkeypatch.setattr(empty_input, "_temp_roots", lambda: (home / "tmp",))
    project = tmp_path / "proj"
    project.mkdir()
    looks = lambda p: empty_input._looks_like_input(p, project=project,  # noqa: E731
                                                     run_root=project / "run")
    assert looks(home / "plates")
    assert not looks(home), "the home folder as a whole is not input"
    assert not looks(home / "tmp" / "scratch"), "a temp folder under home is scratch"


@pytest.mark.parametrize("default", ["/usr/bin/env", "/"])
def test_a_system_default_never_skips_the_check(tmp_path, project, plates, default):
    """An undeclared knob defaulting to a system path is not input: the check runs and
    the fabricating mode is a finding."""
    knobs = _CONFIG_KNOBS.replace('"reference": nn.Knob("", ', f'"reference": nn.Knob({default!r}, ')
    _install(project, NAME, plate_files(NAME, FABRICATES, knobs=knobs))
    receipt = _run(project, tmp_path, f"{NAME}/plate", {"input_dir": str(plates)})
    assert receipt["undeclared"] == []
    assert receipt["status"] == "finding", receipt


def test_a_declared_input_that_the_graph_writes_is_left_alone(tmp_path):
    described = {"knobs": ["input_dir", "report"], "values": {"report": "report.json"},
                 "data_nodes": [], "writes": ["report.json"]}
    planned = empty_input.plan(described, {}, ("report",), empty_root=tmp_path / "e",
                               project=tmp_path)
    assert planned["knobs"] == {}
    assert "names a file the graph writes" in planned["kept"][0]


# ── the one rule: on empty input, only a non-zero exit passes (M1) ────────


#: Results a mode wrote on empty input while saying, in words, that all was well or that
#: there was nothing: each is output on a zero exit, so each is a finding.
FABRICATED_REPORTS = {
    "nested-status": {"status": "done", "wells": [
        {"status": "high", "reason": "above threshold"},
        {"status": "low", "reason": "below threshold"}]},
    "numbers-and-flags": {"status": "summarised plate with mean value 0.42", "passed": True,
                          "control_ok": True},
    "short-verdict": {"status": "plate passes QC", "message": "all wells within range"},
    "done-flag": {"status": "done", "passed": True},
    "no-input-report": {"status": "no input", "reason": "input_dir holds no CSV files",
                        "tables": [], "rows": 0},
}

#: A 73-character verdict with no digit, written as Markdown.
SHORT_SUMMARY = "Plate passes QC: every well is within range and the controls look healthy"


def _writes_on_empty(write: str) -> str:
    """The plate ops with ``write`` (a statement) as what they do on empty input."""
    ops = REPORTS_NONE.replace('''ctx.write_json("summary.json", {"status": "no input",
                                        "reason": "input_dir holds no CSV files",
                                        "tables": [], "rows": 0})''', write)
    assert ops != REPORTS_NONE
    return ops


@pytest.mark.parametrize("report", list(FABRICATED_REPORTS.values()),
                         ids=list(FABRICATED_REPORTS))
def test_any_report_on_empty_input_is_a_finding(tmp_path, project, plates, report):
    """A verdict, a status or a "no input" report written on a zero exit is a finding,
    whatever it says. The last case changes what passed before, on purpose."""
    _install(project, NAME, plate_files(NAME, _writes_on_empty(
        f'ctx.write_json("summary.json", {report!r})')))
    receipt = _run(project, tmp_path, f"{NAME}/plate", {"input_dir": str(plates)})
    assert receipt["exit_ok"] is True
    assert receipt["status"] == "finding", receipt
    assert receipt["produced"] == ["summary.json"]


def test_a_short_markdown_verdict_is_a_finding(tmp_path, project, plates):
    assert len(SHORT_SUMMARY) == 73 and not any(ch.isdigit() for ch in SHORT_SUMMARY)
    _install(project, NAME, plate_files(NAME, _writes_on_empty(
        f'ctx.write_text("summary.md", {SHORT_SUMMARY!r})'), writes="summary.md"))
    receipt = _run(project, tmp_path, f"{NAME}/plate", {"input_dir": str(plates)})
    assert receipt["status"] == "finding", receipt


@pytest.mark.parametrize("write, writes", [
    ('ctx.write_text("summary.json", "")', "summary.json"),
    ('ctx.write_text("summary.csv", "well,value\\n")', "summary.csv"),
], ids=["zero-bytes", "csv-header"])
def test_a_mode_that_writes_only_empty_files_is_a_finding(tmp_path, project, plates, write,
                                                          writes):
    _install(project, NAME, plate_files(NAME, _writes_on_empty(write), writes=writes))
    receipt = _run(project, tmp_path, f"{NAME}/plate", {"input_dir": str(plates)})
    assert receipt["exit_ok"] is True
    assert receipt["status"] == "finding", receipt
    assert receipt["produced"] == [writes]


def test_a_mode_that_exits_0_writing_nothing_is_a_finding(tmp_path, project, plates):
    _install(project, NAME, plate_files(NAME, _writes_on_empty("pass")))
    receipt = _run(project, tmp_path, f"{NAME}/plate", {"input_dir": str(plates)})
    assert receipt["exit_ok"] is True and receipt["produced"] == []
    assert receipt["status"] == "finding", receipt
    assert "exited 0" in receipt["reason"]


#: Fabricates its result into facts only: the score reads ``run.facts["rows"]``, and no
#: declared file is written when the input is empty.
FACTS_ONLY = _READ + '''

def summarise(ctx):
    tables = _tables(ctx)
    if not tables:
        return {"rows": 96}
    rows = _rows(tables)
    ctx.write_json("summary.json", {"tables": [t.name for t in tables], "rows": rows})
    return {"rows": rows}
'''


def test_a_result_reported_only_through_facts_and_score_is_a_finding(tmp_path, project,
                                                                      plates):
    _install(project, NAME, plate_files(NAME, FACTS_ONLY))
    receipt = _run(project, tmp_path, f"{NAME}/plate", {"input_dir": str(plates)})
    assert receipt["exit_ok"] is True and receipt["produced"] == []
    assert receipt["status"] == "finding", receipt


@pytest.mark.parametrize("kwargs, status", [
    ({"ok": True, "timed_out": False, "error": "", "produced": ["out.json"]}, "finding"),
    ({"ok": True, "timed_out": False, "error": ""}, "finding"),
    ({"ok": False, "timed_out": False, "error": "ValueError: no input"}, "pass"),
    ({"ok": False, "timed_out": True, "error": "", "produced": ["out.json"]}, "inconclusive"),
    ({"ok": False, "timed_out": False, "error": "model completion failed"}, "inconclusive"),
])
def test_the_verdict(kwargs, status):
    assert empty_input.verdict(**kwargs)[0] == status


# ── an unjudged check is inconclusive and said; the budget is shared (M3, L4) ──


def test_a_describe_that_fails_is_inconclusive_not_a_failure(tmp_path, project, monkeypatch):
    _install(project, NAME, plate_files(NAME, FABRICATES))

    def stuck(*_args, **_kwargs):
        raise ValueError("the mode could not be described: timed out after 120s")

    monkeypatch.setattr(empty_input, "describe", stuck)
    receipt = _run(project, tmp_path, f"{NAME}/plate", {})
    assert receipt["status"] == "inconclusive"
    assert "could not be described" in receipt["reason"]


def test_describe_and_the_run_share_one_smoke_wall_clock(tmp_path, monkeypatch):
    """Describing gets at most what one smoke's backstop allows, and the run's backstop is
    what is left, so the empty-input check fits one of the three runs the lowered smoke
    gate's envelope covers (`sandbox.smoke_wall_s`). The inactivity limit is the smoke's."""
    from refactory_dsh import sandbox

    seen: dict = {}
    described = {"knobs": ["input_dir"], "values": {"input_dir": ""}, "data_nodes": [],
                 "writes": []}

    def describe(_identifier, _project, *, timeout_s):
        seen["describe"] = timeout_s
        return described

    def smoke(*_args, timeout_s, backstop_s, smoke_items, holdout=None, parts_manifest=None,
              **_rest):
        seen["run"] = (timeout_s, backstop_s, smoke_items,
                       {"holdout": holdout, "parts_manifest": parts_manifest})
        return sandbox.SandboxResult(ok=False, timed_out=True)

    backstop = int(sandbox.smoke_backstop_s(100))
    clock = iter([1000.0, 1050.0])
    monkeypatch.setattr(empty_input, "describe", describe)
    monkeypatch.setattr(sandbox, "smoke", smoke)
    monkeypatch.setattr(empty_input.time, "monotonic", lambda: next(clock))
    split = {"holdout": 0.25, "parts_manifest": None}
    empty_input.run("p/m", tmp_path / "run", project=tmp_path, samples={},
                    declared=("input_dir",), model=False, timeout_s=100, smoke_items=3,
                    split=split)
    assert seen == {"describe": min(empty_input.DESCRIBE_TIMEOUT_S, backstop),
                    "run": (100, backstop - 50, 3, split)}

    # A short smoke's backstop is below the describe's own limit, and caps it.
    seen.clear()
    clock = iter([1000.0, 1000.0])
    small = int(sandbox.smoke_backstop_s(10))
    assert small < empty_input.DESCRIBE_TIMEOUT_S
    empty_input.run("p/m", tmp_path / "run3", project=tmp_path, samples={},
                    declared=("input_dir",), model=False, timeout_s=10)
    assert seen["describe"] == small

    seen.clear()
    clock = iter([1000.0, 1000.0 + backstop])
    receipt = empty_input.run("p/m", tmp_path / "run2", project=tmp_path, samples={},
                              declared=("input_dir",), model=False, timeout_s=100)
    assert "run" not in seen, "no wall clock was left for the run"
    assert receipt["status"] == "inconclusive"


#: A Task-bound mode with a declared input it never reads: on emptied input it still
#: runs its Task's items and exits 0. The Task lists 40 ids, highest first.
_TASK_FILES = {
    "__init__.py": (
        "from refactory_dsh.nn import Package\n"
        "from .mode import Bound\n\n"
        "PACKAGE = Package(name='bound_pkg', modes=(Bound,), ops=('refactory_packages.bound_pkg.ops',))\n"
    ),
    "task.py": (
        "from refactory_dsh.task import Task, TaskInstance, VerifyResult\n\n"
        "class Many(Task):\n"
        "    name = 'many'\n"
        "    def instances(self, **kw):\n"
        "        return [TaskInstance(id=f'item_{i:03d}', metadata={}) for i in reversed(range(40))]\n"
        "    def setup(self, instance, workspace, **kw):\n"
        "        pass\n"
        "    def verify(self, instance, workspace, **kw):\n"
        "        return VerifyResult(passed=True, score=1.0)\n"
    ),
    "ops.py": (
        "def work(ctx):\n"
        "    item = ctx.read_json('current_item.json', {}) or {}\n"
        "    ctx.write_json('seen.json', {'id': item.get('id')})\n"
        "    return {}\n\n"
        "def finish(ctx):\n"
        "    ctx.write_json('best.json', {'best': 1.0})\n"
        "    return {'best': 1.0}\n"
    ),
    "mode.py": (
        "from refactory_dsh import nn\n"
        "OPS = 'refactory_packages.bound_pkg.ops'\n"
        "TASK = 'refactory_packages.bound_pkg.task:Many'\n\n"
        "class Bound(nn.Mode):\n"
        "    name = 'bound'\n"
        "    @classmethod\n"
        "    def declare(cls):\n"
        "        return {'input_dir': nn.Knob('', 'str', description='unused input')}\n"
        "    def build(self):\n"
        "        g = nn.Graph()\n"
        "        g.add(nn.Node('data', 'data', subgraph_entry='work', subgraph_exit='work',"
        " task_ref=TASK, writes=('current_item.json',), produces=('item_scores',)))\n"
        "        g.add(nn.Node('work', 'op', call=OPS + ':work', reads=('current_item.json',),"
        " writes=('seen.json',)))\n"
        "        g.add(nn.Node('finish', 'op', call=OPS + ':finish', knobs=('input_dir',),"
        " writes=('best.json',), produces=('best',)))\n"
        "        g.connect('data', 'finish')\n"
        "        return g\n"
        "    def score(self, result):\n"
        "        return 1.0\n"
    ),
}


def test_the_empty_input_run_uses_the_smokes_sample_never_val_or_test(tmp_path, project):
    """The canonical smoke's split reaches the empty-input run: a Task-bound node runs
    only train ids of the parts manifest, never its val or test ids."""
    _install(project, "bound_pkg", _TASK_FILES)
    manifest = tmp_path / "parts.json"
    manifest.write_text(json.dumps({
        "train": [f"item_{i:03d}" for i in range(20, 40)],
        "val": [f"item_{i:03d}" for i in range(0, 10)],
        "test": [f"item_{i:03d}" for i in range(10, 20)],
    }))
    receipt = empty_input.run("bound_pkg/bound", tmp_path / "empty-run", project=project,
                              samples={}, declared=("input_dir",), model=False, timeout_s=120,
                              smoke_items=3, split={"holdout": 0.0, "parts_manifest": manifest})
    assert receipt["status"] == "finding", receipt
    ran = sorted(json.loads(p.read_text())["id"]
                 for p in (tmp_path / "empty-run").glob("passes/data/*/seen.json"))
    assert ran == ["item_020", "item_021", "item_022"], ran


# ── wired into create mode's package check ────────────────────────────────


def test_create_sends_a_fabricating_mode_back_to_the_builder(tmp_path, project, plates):
    """The full create graph on the walker: the first package fabricates, the package check's
    empty-input run finds it and reloops to emit with the reason, the second package
    stops on empty input and is accepted."""
    model = FakeModel(create_script(NAME, [render(plate_files(NAME, FABRICATES)),
                                           render(plate_files(NAME, REFUSES))]))
    result = create_module.create(
        CreateConfig(verdicts={"gate_strategy": "proceed"}, single_shot=True, name=NAME,
                     brief="summarise plate CSVs", attempts=3, workdir=tmp_path / "run",
                     requires_input="input_dir", samples=[f"input_dir={plates}"]),
        client=model,
    )
    # The send-back is a self-check fix-up: the short fix prompt (C51, `fix_tier`).
    from refactory_dsh.fix_tier import FIX_MARK
    emit_prompts = [prompt for prompt in model.prompts
                    if "Write the package" in prompt or FIX_MARK in prompt]
    assert len(emit_prompts) == 2, "the fabricating package must be sent back once"
    assert "empty-input check" in emit_prompts[-1]
    assert "must not fabricate" in emit_prompts[-1]
    # The same send-back carries the adversarial case the package also got wrong: one
    # round for both.
    assert "the package check found 2 problems" in emit_prompts[-1]
    assert "the case 'a folder with no plate CSV', declared to fail" in emit_prompts[-1]
    created = json.loads((tmp_path / "run" / "create.json").read_text())
    assert created["empty_input_check"]["status"] == "pass"
    assert not any("empty-input" in w for w in created.get("warnings", []))
    assert result.smoke_score == 3.0
    assert "def summarise" in (registry.workspace_root(project_for_nodes()) / NAME
                               / "ops.py").read_text()


def test_a_create_with_no_declared_input_records_it_but_says_nothing(tmp_path, project, plates):
    """No `--input`: the check is not applicable. The run record keeps that and why, but
    nothing a new user cannot act on is printed or journaled as a run warning (bench rc5)."""
    from refactory_dsh import live

    model = FakeModel(create_script(NAME, [render(plate_files(NAME, REFUSES))]))
    create_module.create(
        CreateConfig(verdicts={"gate_strategy": "proceed"}, single_shot=True, name=NAME,
                     brief="summarise plate CSVs", attempts=3, workdir=tmp_path / "run",
                     samples=[f"input_dir={plates}"]),
        client=model,
    )
    created = json.loads((tmp_path / "run" / "create.json").read_text())
    assert created["empty_input_check"]["status"] == "not_applicable"
    assert "no data node reads a source_path" in created["empty_input_check"]["reason"]
    assert not any("empty-input check" in w for w in created.get("warnings") or [])
    records, _ = live.events(tmp_path / "run")
    assert not any(r.get("kind") == "run_warning" and "empty-input check" in r.get("summary", "")
                   for r in records)


@pytest.mark.parametrize("ops, writes, declared, verdict, status", [
    (FABRICATES, "summary.json", ["input_dir"], "reloop", "finding"),
    # The finding names the file the mode wrote. Words in it that read as an outage
    # ("credentials") must not turn a repairable finding into an unrepairable stop.
    (FABRICATES, "credentials.json", ["input_dir"], "reloop", "finding"),
    (REFUSES, "summary.json", ["input_dir"], "proceed", "pass"),
    (FABRICATES, "summary.json", [], "proceed", "not_applicable"),
], ids=["fabricates", "finding-names-credentials", "refuses", "nothing-declared"])
def test_the_smoke_and_the_check_are_judged_as_the_package_check_judges_them(
        tmp_path, project, plates, capfd, ops, writes, declared, verdict, status):
    """The smoke, then the empty-input check, a failure judged by `create_ops.smoke_failure`,
    in the order `package_check.check` runs them: a finding goes back to the builder as code
    to fix, a refusal passes, and an unjudged check passes with a run warning."""
    from refactory_dsh import nn

    _install(project, NAME, plate_files(NAME, ops, writes=writes))
    run = tmp_path / "run"
    run.mkdir()
    ctx = nn.RunContext(run, knobs={"sample_knobs": json.dumps([f"input_dir={plates}"]),
                                    "smoke_timeout_s": 120, "attempts": 3},
                        facts={"name": NAME,
                               "package_path": str(registry.workspace_root(project) / NAME)},
                        enforce_writes=False)
    # What `prepare` leaves for the later steps.
    ctx.write_json("brief.json", {"name": NAME, "brief": "summarise plates",
                                  "requires_input": declared})
    try:
        create_ops.smoke(ctx)
        create_ops.check_empty_input(ctx)
        outcome = "proceed"
    except Exception as exc:  # noqa: BLE001 - judged as the package check judges it
        action, detail = create_ops.smoke_failure(ctx, exc)
        assert action == "repair", detail
        outcome = "reloop"
        assert "empty-input check" in detail
        evidence = json.loads((run / "authoring-evidence.json").read_text())
        assert evidence["validation"]["status"] == "code_failure"
        assert evidence["validation"]["empty_input"]["status"] == "finding"
    assert outcome == verdict
    assert json.loads((run / empty_input.RECEIPT).read_text())["status"] == status
    # A check that does not apply is kept in the receipt above, never printed.
    assert "empty-input check was not applicable" not in capfd.readouterr().err


def test_a_finding_unmarks_a_package_that_had_passed(tmp_path, project, plates):
    """`check_empty_input` on its own: a package recorded as passed is pending again once
    the check finds it fabricating, whoever called it."""

    _install(project, NAME, plate_files(NAME, FABRICATES))
    package = registry.workspace_root(project) / NAME
    registry.record_smoke(package, registry.SMOKE_PASSED)
    ctx = Ctx(tmp_path / "run", {"name": NAME, "package_path": str(package)})
    ctx.workdir.mkdir()
    ctx.write_json("smoke.json", {"mode": f"{NAME}/plate"})
    ctx.write_json("brief.json", {"requires_input": ["input_dir"]})
    ctx.knobs.update({"sample_knobs": json.dumps([f"input_dir={plates}"]),
                      "smoke_timeout_s": 120})
    with pytest.raises(empty_input.Finding) as raised:
        create_ops.check_empty_input(ctx)
    assert raised.value.receipt["status"] == "finding"
    assert registry.recorded_smoke(package) == registry.SMOKE_PENDING


def _report(ctx, package: Path) -> dict:
    """What create's report says (`create_ops.result_payload`, as
    `package_delivery.report_created` writes it)."""
    return create_ops.result_payload(ctx, {}, package_dir=str(package))


def test_the_report_carries_an_unjudged_check_as_a_warning(tmp_path, project):
    from refactory_dsh import nn

    _install(project, NAME, plate_files(NAME, FABRICATES))
    package = registry.workspace_root(project) / NAME
    (package / "README.md").write_text("# plates\n")
    (tmp_path / "run").mkdir()
    ctx = nn.RunContext(tmp_path / "run", facts={"name": NAME, "package_path": str(package)},
                        enforce_writes=False)
    ctx.write_json(empty_input.RECEIPT, {"mode": f"{NAME}/plate", "status": "inconclusive",
                                         "reason": "the empty-input run was stopped"})
    created = _report(ctx, package)
    assert created["warnings"] == [
        f"the empty-input check was inconclusive for {NAME}/plate: the empty-input run "
        "was stopped"]
    ctx.write_json(empty_input.RECEIPT, {"mode": f"{NAME}/plate", "status": "pass"})
    assert "warnings" not in _report(ctx, package)


def test_the_report_lists_input_damage_the_run_found(tmp_path, project, capsys):
    """C18: a run that kept going after a write into the person's input ends by naming
    every file to restore, in the report and on the person's screen."""
    from refactory_dsh import input_guard, nn

    _install(project, NAME, plate_files(NAME, FABRICATES))
    package = registry.workspace_root(project) / NAME
    (package / "README.md").write_text("# plates\n")
    (tmp_path / "run").mkdir()
    ctx = nn.RunContext(tmp_path / "run", facts={"name": NAME, "package_path": str(package)},
                        enforce_writes=False)
    ctx.write_json(empty_input.RECEIPT, {"mode": f"{NAME}/plate", "status": "pass"})
    (ctx.workdir / input_guard.DAMAGE_FILE).write_text(json.dumps(
        {"history": ["modified: /data/a.csv"], "seen": {}}))
    created = _report(ctx, package)
    assert created["input_damage"] == ["modified: /data/a.csv"]
    assert any("/data/a.csv" in w and "Restore" in w for w in created["warnings"])
    assert "/data/a.csv" in capsys.readouterr().err


@pytest.mark.parametrize("mode", ["create", "edit"])
def test_every_create_graph_lowers_the_check_into_its_smoke_gate(mode):
    """Both runtimes run the package check's own op (design's check beside the reviews),
    which runs the smoke and the empty-input run; the lowered node (the spine's) declares
    their receipts and has room for three sandboxed runs."""
    from refactory_dsh.create import CreateMode
    from refactory_dsh.edit import EditMode

    cls = {"create": CreateMode, "edit": EditMode}[mode]
    state = cls().state_dict()
    workflow = lowering.to_workflow(state, name=f"default_pack-{mode}")
    check = workflow.nodes["check"]
    assert empty_input.RECEIPT in check.writes and "smoke.json" in check.writes
    assert check.command.endswith("refactory_dsh.design_ops:check_beside_reviews")
    assert check.command_timeout_s >= lowering._smoke_envelope_s(state, 3)
    assert "smoke" not in workflow.nodes


def test_the_smoke_gates_check_passes_the_smokes_split_on(tmp_path, project):
    """`check_empty_input` draws the split the canonical smoke used (`_smoke_split`: the
    `parts_manifest`, `holdout` and `smoke_items` knobs) and runs only its train ids."""
    _install(project, "bound_pkg", _TASK_FILES)
    manifest = tmp_path / "parts.json"
    manifest.write_text(json.dumps({
        "train": [f"item_{i:03d}" for i in range(20, 40)],
        "val": [f"item_{i:03d}" for i in range(0, 10)],
        "test": [f"item_{i:03d}" for i in range(10, 20)],
    }))
    package = registry.workspace_root(project) / "bound_pkg"
    ctx = Ctx(tmp_path / "run", {"name": "bound_pkg", "package_path": str(package)})
    ctx.workdir.mkdir()
    ctx.write_json("smoke.json", {"mode": "bound_pkg/bound"})
    ctx.write_json("brief.json", {"requires_input": ["input_dir"]})
    ctx.knobs.update({"parts_manifest": str(manifest), "smoke_items": 2,
                      "smoke_timeout_s": 120})
    with pytest.raises(empty_input.Finding):
        create_ops.check_empty_input(ctx)
    ran = sorted(json.loads(p.read_text())["id"]
                 for p in ctx.workdir.glob("smoke-empty-input/*/passes/data/*/seen.json"))
    assert ran == ["item_020", "item_021"], ran


def test_a_knob_holding_long_text_is_not_a_path(tmp_path):
    """A report pasted into a knob is longer than a file name may be: not a path, not
    a crash (c1_1129_2130 smoke: OSError File name too long)."""
    from refactory_dsh import empty_input

    assert empty_input._as_path("the total is off by a cent " * 300, tmp_path) is None
    assert empty_input._as_path("a\x00b", tmp_path) is None


# ── an edit is judged against the mode it revises ──────────────────────────────────────
#
# ea2: the original growth_curves mode already exited 0 on an empty folder; the check sent
# the edit back anyway, and the builder added a `raise` nobody asked for, which the edit's
# grader marked out of bounds. An edit is sent back only when it is worse than its original.


def _edit_check(tmp_path: Path, project: Path, plates: Path, *, original: str, revised: str,
                revision_of: str | None = f"{NAME}/plate", mode_prefix: str = "") -> Ctx:
    """`check_empty_input` as the package check runs it in an edit: the original package
    in the person's project, the revision (same name) in a view of the attempt's commit.
    ``mode_prefix`` goes at the top of the original's mode.py."""
    files = plate_files(NAME, original)
    files["mode.py"] = mode_prefix + files["mode.py"]
    _install(project, NAME, files)
    view = tmp_path / "view"
    view.mkdir()
    _install(view, NAME, plate_files(NAME, revised))
    facts = {"name": NAME, "package_path": str(registry.workspace_root(view) / NAME)}
    if revision_of:
        facts["revision_of"] = revision_of
    ctx = Ctx(tmp_path / "run", facts)
    ctx.workdir.mkdir()
    ctx.write_json("brief.json", {"requires_input": ["input_dir"]})
    ctx.knobs.update({"sample_knobs": json.dumps([f"input_dir={plates}"]),
                      "smoke_timeout_s": 120})
    ctx.view = view
    return ctx


def _originals(ctx: Ctx) -> list[Path]:
    return sorted(ctx.workdir.glob("smoke-empty-input/original-*"))


def test_an_edit_that_loses_the_originals_stop_is_sent_back(tmp_path, project, plates):
    """The original stops on empty input and the revision exits 0: worse, a finding."""
    ctx = _edit_check(tmp_path, project, plates, original=REFUSES, revised=FABRICATES)
    with pytest.raises(empty_input.Finding) as raised:
        create_ops.check_empty_input(ctx, project=ctx.view, identifier=f"{NAME}/plate")
    receipt = raised.value.receipt
    assert receipt["status"] == "finding"
    assert receipt["original"]["status"] == "pass", receipt["original"]
    assert "holds no CSV files" in receipt["original"]["error"]
    assert f"The mode it revises ({NAME}/plate) stops on the same empty input" in receipt["reason"]
    assert json.loads((ctx.workdir / empty_input.RECEIPT).read_text())["status"] == "finding"
    assert len(_originals(ctx)) == 1


def test_an_edit_that_behaves_as_its_original_is_advisory(tmp_path, project, plates, capfd):
    """The original exits 0 on empty input too: the edit did not cause it, so a note and a
    run warning, never a send-back that pushes the builder outside what was asked."""
    ctx = _edit_check(tmp_path, project, plates, original=REPORTS_NONE, revised=FABRICATES)
    receipt = create_ops.check_empty_input(ctx, project=ctx.view, identifier=f"{NAME}/plate")
    assert receipt["status"] == "as_original", receipt
    assert receipt["original"]["status"] == "finding"
    assert receipt["exit_ok"] is True
    assert "as the mode it revises" in receipt["reason"]
    assert json.loads((ctx.workdir / empty_input.RECEIPT).read_text())["status"] == "as_original"
    assert "run warning: the empty-input check (advisory)" in capfd.readouterr().err


def test_an_edit_that_stops_runs_no_original(tmp_path, project, plates):
    """A revision that stops passes as before; the original is not run for it."""
    ctx = _edit_check(tmp_path, project, plates, original=FABRICATES, revised=REFUSES)
    receipt = create_ops.check_empty_input(ctx, project=ctx.view, identifier=f"{NAME}/plate")
    assert receipt["status"] == "pass" and "original" not in receipt
    assert _originals(ctx) == []


def test_create_has_no_original_and_its_finding_is_unchanged(tmp_path, project, plates):
    """Create (no `revision_of`): the same fabricating mode is a finding, as before, and
    nothing else is run, even with a fabricating package of the same name in the project."""
    ctx = _edit_check(tmp_path, project, plates, original=FABRICATES, revised=FABRICATES,
                      revision_of=None)
    with pytest.raises(empty_input.Finding) as raised:
        create_ops.check_empty_input(ctx, project=ctx.view, identifier=f"{NAME}/plate")
    assert raised.value.receipt["status"] == "finding"
    assert "original" not in raised.value.receipt
    assert "revises" not in raised.value.receipt["reason"]
    assert _originals(ctx) == []


#: Reviewer probes: an original that cannot be judged for how its run went.
UNAVAILABLE = _READ + '''

def summarise(ctx):
    tables = _tables(ctx)
    if not tables:
        raise RuntimeError("UNAVAILABLE: model completion failed (upstream 503)")
    rows = _rows(tables)
    ctx.write_json("summary.json", {"tables": [t.name for t in tables], "rows": rows})
    return {"rows": rows}
'''

HANGS = _READ + '''

def summarise(ctx):
    import time
    tables = _tables(ctx)
    if not tables:
        time.sleep(60)
    rows = _rows(tables)
    ctx.write_json("summary.json", {"tables": [t.name for t in tables], "rows": rows})
    return {"rows": rows}
'''

#: A library the original's environment never got: its ops (or its mode) do not import.
NO_LIBRARY = "import not_a_library_anyone_installed  # noqa: F401\n"


@pytest.mark.parametrize("original, mode_prefix, ran", [
    (UNAVAILABLE, "", "inconclusive"),
    (HANGS, "", "inconclusive"),
    # Its ops do not import: not described, so not run to a "stop".
    (NO_LIBRARY + FABRICATES, "", "inconclusive"),
    # Its mode does not load: `_calls_a_model` and describing it both fail.
    (FABRICATES, NO_LIBRARY, "inconclusive"),
], ids=["unavailable", "hangs", "ops-do-not-load", "mode-does-not-load"])
def test_an_original_that_could_not_be_judged_is_advisory(tmp_path, project, plates, capfd,
                                                          original, mode_prefix, ran):
    """A timeout, an unavailable model or library, a mode that could not be loaded: not
    the edit's doing, so a note, never a send-back (ea2's over-reach)."""
    ctx = _edit_check(tmp_path, project, plates, original=original, revised=FABRICATES,
                      mode_prefix=mode_prefix)
    ctx.knobs["smoke_timeout_s"] = 8
    receipt = create_ops.check_empty_input(ctx, project=ctx.view, identifier=f"{NAME}/plate")
    assert receipt["status"] == "original_unjudged", receipt
    assert receipt["original"]["status"] == ran, receipt["original"]
    assert "could not be judged on the same input" in receipt["reason"]
    assert "run warning: the empty-input check (advisory)" in capfd.readouterr().err


def test_an_original_unjudged_for_what_it_is_leaves_the_finding(tmp_path, project, plates):
    """The original has a knob outside the declared inputs that defaults to existing data
    under the project: it cannot be judged for what it is, so the revision is judged
    alone, as a new mode, and its finding stands."""
    (project / "data" / "plates").mkdir(parents=True)
    (project / "data" / "plates" / "p1.csv").write_text("well,value\nA1,0.1\n")
    knobs = _CONFIG_KNOBS.replace('"reference": nn.Knob("", ', '"reference": nn.Knob("data/plates", ')
    ctx = _edit_check(tmp_path, project, plates, original=FABRICATES, revised=FABRICATES)
    _install(project, NAME, plate_files(NAME, FABRICATES, knobs=knobs))
    with pytest.raises(empty_input.Finding) as raised:
        create_ops.check_empty_input(ctx, project=ctx.view, identifier=f"{NAME}/plate")
    receipt = raised.value.receipt
    assert receipt["status"] == "finding"
    assert receipt["original"]["status"] == "inconclusive", receipt["original"]
    assert "cannot be judged on the same input" in receipt["reason"]
    assert "reference (default data/plates)" in receipt["reason"]


def test_an_original_with_no_input_to_empty_leaves_the_finding():
    """Not applicable is what the original is: the revision's finding stands."""
    finding = {"status": "finding", "reason": "exited 0"}
    judged = empty_input.against_original(
        finding, {"status": "not_applicable", "reason": "no input"}, f"{NAME}/plate")
    assert judged["status"] == "finding"
    judged = empty_input.against_original(
        finding, {"status": "inconclusive", "reason": "describe failed"}, f"{NAME}/plate")
    assert judged["status"] == "original_unjudged"


#: Real stops whose words mention an import: the original stopped, so the edit that lost
#: the stop is sent back.
STOPS_MENTIONING_IMPORT = _READ + '''

def summarise(ctx):
    tables = _tables(ctx)
    if not tables:
        raise ValueError("no plate CSV files; ImportError: No module named nothing was tried")
    rows = _rows(tables)
    ctx.write_json("summary.json", {"tables": [t.name for t in tables], "rows": rows})
    return {"rows": rows}
'''

STOPS_WITH_IMPORTERROR = STOPS_MENTIONING_IMPORT.replace(
    'raise ValueError("no plate CSV files; ImportError: No module named nothing was tried")',
    'raise ImportError("input_dir holds no CSV files")')


@pytest.mark.parametrize("original", [STOPS_MENTIONING_IMPORT, STOPS_WITH_IMPORTERROR],
                         ids=["valueerror-mentions-importerror", "stop-worded-as-importerror"])
def test_an_originals_stop_that_mentions_an_import_is_a_stop(tmp_path, project, plates,
                                                             original):
    ctx = _edit_check(tmp_path, project, plates, original=original, revised=FABRICATES)
    with pytest.raises(empty_input.Finding) as raised:
        create_ops.check_empty_input(ctx, project=ctx.view, identifier=f"{NAME}/plate")
    assert raised.value.receipt["original"]["status"] == "pass", raised.value.receipt
    assert "stops on the same empty input" in raised.value.receipt["reason"]


def test_only_a_step_that_could_not_be_resolved_is_not_a_stop():
    """A step whose callable the walker could not import is not the mode stopping; an
    op's own error naming an import is."""
    resolved = ("summarise: ResolutionError: cannot import 'refactory_packages.p.ops' for "
                "'refactory_packages.p.ops:summarise': No module named 'lib'")
    assert empty_input.resolution_failure(resolved)
    assert not empty_input.resolution_failure(
        "summarise: ValueError: ResolutionError: cannot import nothing")
    assert not empty_input.resolution_failure("summarise: ImportError: input_dir holds no CSV")
    original = {"status": "pass", "error": resolved, "reason": "stopped"}
    judged = empty_input.against_original({"status": "finding", "reason": "exited 0"},
                                          original, f"{NAME}/plate")
    assert judged["status"] == "original_unjudged"


# ── an edit of a package a model wrote: the original loads as the revision does ──────────
#
# ref5-ea2: the original growth_curves package was built by create, so it loads only behind
# the shield; the check imported its ops in a plain process, the import guard refused
# (`shielded_package._Refusing`), and the check went "original_unjudged" on every edit.

#: What create records of a package it built: it loads only behind the shield.
CONFINED = {"run_id": "r1", "confined": True}
#: A shield that runs the command as it is (the runner's kind follows ``refactory-shield``).
STAND_IN = ("/bin/sh", "-c", 'shift; exec "$@"', "refactory-shield", "stand-in")
#: The import guard's words in ref5-ea2's receipt.
EA2_REFUSAL = ("ImportError: refactory_packages.growth_pkg is code a model wrote, which runs "
               "only behind the shield (refactory_dsh.shielded_package): this process may "
               "ask its package for a mode through the registry, and may not import it")


def _built_edit(tmp_path: Path, project: Path, plates: Path, monkeypatch, *, original: str,
                revised: str, real_shield: bool = False) -> Ctx:
    """`_edit_check` shaped like ref5-ea2: both packages are ones create built. Here the
    driver loads them behind a stand-in shield (unless ``real_shield``); the sandboxed
    describe and runs take this machine's own path."""
    from refactory_dsh import run_confine

    ctx = _edit_check(tmp_path, project, plates, original=original, revised=revised)
    for root in (registry.workspace_root(project) / NAME, registry.workspace_root(ctx.view) / NAME):
        (root / registry.ORIGIN).write_text(json.dumps(CONFINED))
    if not real_shield:
        monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
        monkeypatch.setattr(run_confine, "_linux", lambda: True)
        monkeypatch.setattr(run_confine, "_opted_out", lambda: False)
        monkeypatch.setattr(run_confine, "code_shield", lambda confinement, **kw: (STAND_IN, ""))
    return ctx


def _asked(monkeypatch, fail: Exception | None = None) -> list[dict]:
    """Each question the driver asks a shielded child, recorded; ``fail`` is raised for
    the empty-input check's own question (its ops) instead of asking."""
    from refactory_dsh import shielded_package

    asked: list[dict] = []
    real = shielded_package.ask

    def ask(name, project, package_dir, request, **kwargs):
        asked.append({"name": name, "project": str(project), **request})
        if fail is not None and request.get("do") == "load_ops":
            raise fail
        return real(name, project, package_dir, request, **kwargs)

    monkeypatch.setattr(shielded_package, "ask", ask)
    return asked


def test_a_built_originals_ops_load_behind_the_shield_and_the_edit_is_sent_back(
        tmp_path, project, plates, monkeypatch):
    """The original stops on empty input, the revision exits 0: the original's ops are
    imported behind the shield from the person's project, the comparison runs, and the
    edit is sent back.

    Mutation: `import_ops` answers False (ops imported in the describe's plain process,
    as before) → no load_ops question is asked."""
    ctx = _built_edit(tmp_path, project, plates, monkeypatch, original=REFUSES, revised=FABRICATES)
    asked = _asked(monkeypatch)
    with pytest.raises(empty_input.Finding) as raised:
        create_ops.check_empty_input(ctx, project=ctx.view, identifier=f"{NAME}/plate")
    receipt = raised.value.receipt
    assert receipt["status"] == "finding", receipt
    assert receipt["original"]["status"] == "pass", receipt["original"]
    assert "holds no CSV files" in receipt["original"]["error"]
    assert f"The mode it revises ({NAME}/plate) stops on the same empty input" in receipt["reason"]
    loaded = [one for one in asked if one["do"] == "load_ops"]
    assert loaded == [{"name": NAME, "project": str(project), "do": "load_ops",
                       "answer_with": "refactory_dsh.empty_input:ops_answer"}], asked


def test_a_built_original_that_also_exits_0_is_advisory(tmp_path, project, plates,
                                                         monkeypatch, capfd):
    """Both exit 0 on empty input: compared, and a note, not a send-back."""
    ctx = _built_edit(tmp_path, project, plates, monkeypatch, original=REPORTS_NONE,
                      revised=FABRICATES)
    asked = _asked(monkeypatch)
    receipt = create_ops.check_empty_input(ctx, project=ctx.view, identifier=f"{NAME}/plate")
    assert receipt["status"] == "as_original", receipt
    assert receipt["original"]["status"] == "finding", receipt["original"]
    assert any(one["do"] == "load_ops" for one in asked)
    assert "run warning: the empty-input check (advisory)" in capfd.readouterr().err


def test_a_built_original_whose_ops_do_not_import_is_still_unjudged(tmp_path, project, plates,
                                                                    monkeypatch):
    """Its own code does not load behind the shield (a library it never got): unjudged,
    advisory, as #979 decided, never a platform error."""
    ctx = _built_edit(tmp_path, project, plates, monkeypatch,
                      original=NO_LIBRARY + REFUSES, revised=FABRICATES)
    receipt = create_ops.check_empty_input(ctx, project=ctx.view, identifier=f"{NAME}/plate")
    assert receipt["status"] == "original_unjudged", receipt
    assert receipt["original"]["status"] == "inconclusive", receipt["original"]
    assert "not_a_library_anyone_installed" in receipt["original"]["reason"]


@pytest.mark.parametrize("fail", [
    RuntimeError(f"package {NAME!r} could not be loaded behind the shield (exit 1): bwrap: no"),
    ImportError(EA2_REFUSAL),
], ids=["shield-did-not-answer", "import-guard-refused"])
def test_a_failure_to_load_the_original_in_our_setup_is_a_visible_platform_error(
        tmp_path, project, plates, monkeypatch, capfd, fail):
    """The shield could not load the original's ops: our setup, so ``platform_error`` and a
    PLATFORM ERROR warning, never the silent ``original_unjudged`` and never a send-back.

    Mutation: drop the platform branch in `run` → ``original_unjudged``."""
    ctx = _built_edit(tmp_path, project, plates, monkeypatch, original=REFUSES, revised=FABRICATES)
    _asked(monkeypatch, fail=fail)
    receipt = create_ops.check_empty_input(ctx, project=ctx.view, identifier=f"{NAME}/plate")
    assert receipt["status"] == "platform_error", receipt
    assert receipt["original"]["status"] == "platform_error", receipt["original"]
    assert "a platform error, not the mode's code" in receipt["original"]["reason"]
    assert json.loads((ctx.workdir / empty_input.RECEIPT).read_text())["status"] == "platform_error"
    assert "run warning: PLATFORM ERROR: the empty-input check did not judge" in capfd.readouterr().err


def test_the_ea2_refusal_from_the_describe_is_a_platform_error(tmp_path, project, monkeypatch):
    """ref5-ea2's own words, from the describe's process: a platform error, not unjudged."""
    def refused(*args, **kwargs):
        raise ValueError(f"the mode could not be described for the empty-input check: {EA2_REFUSAL}")

    monkeypatch.setattr(empty_input, "describe", refused)
    receipt = empty_input.run(f"{NAME}/plate", tmp_path / "run", project=project, samples={},
                              declared=("input_dir",), model=False, timeout_s=60)
    assert receipt["status"] == "platform_error", receipt
    judged = empty_input.against_original({"status": "finding", "reason": "r"}, receipt, "x/y")
    assert judged["status"] == "platform_error"
    assert empty_input.warning(judged).startswith("PLATFORM ERROR")


@pytest.mark.usefixtures("_machine_shields")
def test_a_built_original_is_compared_behind_the_real_shield(tmp_path, project, plates,
                                                             monkeypatch, _machine_shields):
    """ref5-ea2 end to end on a machine that shields (CI): no stand-in anywhere; the
    revision that lost the original's stop is sent back."""
    import sys

    from refactory_dsh import run_confine, workspace
    from refactory_dsh.workspace import UNCONFINED_OPT_IN

    if not sys.platform.startswith("linux") or not _machine_shields:
        pytest.skip("needs bubblewrap or DSH's Landlock launcher on Linux")
    monkeypatch.delenv(UNCONFINED_OPT_IN[0], raising=False)
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    workspace._sandbox_runner.cache_clear()
    ctx = _built_edit(tmp_path, project, plates, monkeypatch, original=REFUSES,
                      revised=FABRICATES, real_shield=True)
    with pytest.raises(empty_input.Finding) as raised:
        create_ops.check_empty_input(ctx, project=ctx.view, identifier=f"{NAME}/plate")
    assert raised.value.receipt["original"]["status"] == "pass", raised.value.receipt


def test_a_crash_in_the_runs_own_platform_folder_is_a_platform_error(tmp_path):
    """A PermissionError whose traceback frame is inside the run's own platform folders
    (a read-only copy, `.refactory/`) is our setup, not the mode stopping on empty input:
    ``platform_error``, never ``pass``. The mode's own code failing is still a stop."""
    run = tmp_path / "empty-run"
    frame = run / "input-copies" / "repo" / "pristine" / "money.py"
    error = (f'Traceback (most recent call last):\n  File "{frame}", line 3, in <module>\n'
             f'PermissionError: [Errno 13] Permission denied: {frame}')
    status, reason = empty_input.verdict(ok=False, timed_out=False, error=error,
                                         workdir=run, run_root=run)
    assert status == "platform_error", (status, reason)
    assert "platform folder" in reason
    private = run / ".refactory" / "agent-delivery" / "x" / "y.py"
    status, _ = empty_input.verdict(
        ok=False, timed_out=False,
        error=f'Traceback (most recent call last):\n  File "{private}", line 1\nOSError',
        workdir=run, run_root=run)
    assert status == "platform_error"
    status, _ = empty_input.verdict(
        ok=False, timed_out=False,
        error='Traceback (most recent call last):\n  File "/project/pkg/ops.py", line 9\n'
              'ValueError: no input', workdir=run, run_root=run)
    assert status == "pass"
