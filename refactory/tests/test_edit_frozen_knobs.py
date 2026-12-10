"""An edit's frozen-knob check compares what the code declares, never what a run held
(`create_ops._frozen_knob_changes`).

ea2 and eb1: every build of an edit was sent back with "the revision changed frozen
knob(s) plates_dir (<the person's folder> → <the run's copy of it>)": the smoke points
each input knob at a copy of the input and reported the values it ran with, and the check
compared those with the original's defaults. The builder then overrode `state_dict()` to
report frozen knobs at their defaults, which also hid any real change. These run the real
smoke (`create_ops.smoke`, sandboxed) on both sides, as the package check does.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from refactory_dsh import create_ops, nn, registry

NAME = "plate_frozen"

_INIT = '''\
from refactory_dsh.nn import Package

from .mode import Plate

PACKAGE = Package(name="{name}", description="count plate rows", modes=(Plate,),
                  ops=("refactory_packages.{name}.ops",))
'''

_MODE = '''\
from refactory_dsh import nn

OPS = "refactory_packages.{name}.ops"


class Plate(nn.Mode):
    name = "plate"
    description = "count the rows of every CSV in the input folder"

    @classmethod
    def declare(cls):
        return {{
            "input_dir": nn.Knob({input_default!r}, "str", frozen=True,
                                 description="folder of plate CSVs"),
            "seed": nn.Knob({seed}, "int", frozen=True, description="fixed seed"),
            "scale": nn.Knob(1.0, "float", lo=0.1, hi=10.0, description="row weight"),
        }}

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("count", "op", call=OPS + ":count",
                          knobs=("input_dir", "seed", "scale"),
                          writes=("summary.json",), produces=("rows",)))
        return graph

    def score(self, run):
        return float(run.facts["rows"])
{extra}'''

#: What the ea2 builder shipped (changes.diff:298): frozen knobs reported at defaults.
STATE_DICT_OVERRIDE = '''
    def state_dict(self):
        state = super().state_dict()
        knobs = state.get("knobs") or dict()
        for name, knob in self.declare().items():
            if knob.frozen and name in knobs:
                knobs[name]["value"] = {reported!r} if name == "seed" else knob.default
        return state
'''

_OPS = '''\
from pathlib import Path


def count(ctx):
    folder = Path(str(ctx.knob("input_dir", "")))
    tables = sorted(folder.glob("*.csv")) if folder.is_dir() else []
    if not tables:
        raise ValueError(f"no plate CSV files in {{folder}}")
    rows = sum(len(p.read_text().splitlines()) - 1 for p in tables)
    ctx.write_json("summary.json", {{"rows": rows}})
    return {{"rows": rows}}
'''


def _files(input_default: str, *, seed: int = 7, extra: str = "") -> dict[str, str]:
    return {"__init__.py": _INIT.format(name=NAME),
            "mode.py": _MODE.format(name=NAME, input_default=input_default, seed=seed,
                                    extra=extra),
            "ops.py": _OPS.format(),
            "README.md": f"# {NAME}\n\nCounts plate rows.\n"}


def _install(project: Path, files: dict[str, str]) -> Path:
    root = registry.workspace_root(project) / NAME
    for relative, content in files.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(content)
    registry.install_workspace(project)
    return root


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    return project


@pytest.fixture
def plates(tmp_path) -> Path:
    folder = tmp_path / "plates"
    folder.mkdir()
    (folder / "p1.csv").write_text("well,value\nA1,0.1\nA2,0.2\n")
    return folder


def _smoke_edit(tmp_path: Path, project: Path, plates: Path, **revised) -> dict:
    """The edit's smoke, as the package check runs it: the original in the person's
    project, the revision (same name) in a view of the attempt's commit, the person's
    folder given as the sample, so the run reads a copy of it."""
    _install(project, _files(str(plates)))
    view = tmp_path / "view"
    view.mkdir()
    package = _install(view, _files(str(plates), **revised))
    run = tmp_path / "run"
    run.mkdir()
    ctx = nn.RunContext(run, knobs={"sample_knobs": json.dumps([f"input_dir={plates}"]),
                                    "smoke_timeout_s": 120},
                        facts={"name": NAME, "revision_of": f"{NAME}/plate",
                               "package_path": str(package)},
                        enforce_writes=False)
    ctx.write_json("brief.json", {"requires_input": ["input_dir"]})
    return create_ops.smoke(ctx, project=view)


def test_an_edit_whose_run_reads_copied_inputs_has_no_frozen_knob_finding(
        tmp_path, project, plates):
    """The revision changes nothing frozen; its run read a copy of `input_dir`."""
    produced = _smoke_edit(tmp_path, project, plates)
    smoke = json.loads((tmp_path / "run" / "smoke.json").read_text())
    # The run did read a copy, not the person's folder: the case the check got wrong.
    assert Path(json.loads(smoke["stdout"].splitlines()[-1])["knobs"]["input_dir"]) != plates
    assert produced["smoke_ok"] is True
    assert produced["regressed"] is False


def test_an_edit_that_changes_a_frozen_knobs_declared_default_is_refused(
        tmp_path, project, plates):
    with pytest.raises(ValueError, match=r"frozen knob\(s\) seed \(7 → 42\)"):
        _smoke_edit(tmp_path, project, plates, seed=42)


def test_a_state_dict_override_does_not_hide_a_real_change(tmp_path, project, plates):
    """ea2's override, with a real change behind it: `state_dict()` reports seed 7, the
    code declares 42."""
    with pytest.raises(ValueError, match=r"frozen knob\(s\) seed \(7 → 42\)"):
        _smoke_edit(tmp_path, project, plates, seed=42,
                    extra=STATE_DICT_OVERRIDE.format(reported=7))


def test_an_unfrozen_knob_and_a_newly_frozen_one_are_not_frozen_changes():
    """Frozen is the original's word: a knob the original does not freeze may move, even
    when the revision freezes it."""
    from refactory_dsh.create_ops import _frozen_knob_changes

    source = {"seed": {"default": 7, "frozen": True},
              "budget": {"default": 3, "frozen": False},
              "cap": {"default": 1000, "frozen": False}}
    revised = {"seed": {"default": 7, "frozen": True},
               "budget": {"default": 8, "frozen": False},
               "cap": {"default": 4000, "frozen": True}}
    assert _frozen_knob_changes(source, revised) == []
    revised["seed"] = {"default": 9, "frozen": False}
    assert _frozen_knob_changes(source, revised) == ["seed (7 → 9)"]
