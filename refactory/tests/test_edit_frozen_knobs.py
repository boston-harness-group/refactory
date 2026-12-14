"""An edit's frozen-knob check compares what the code declares, never what a run held
(`create_ops._frozen_knob_verdicts`).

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


def _smoke_edit(tmp_path: Path, project: Path, plates: Path, *, sample: bool = True,
                original_extra: str = "", **revised) -> dict:
    """The edit's smoke, as the package check runs it: the original in the person's
    project (``original_extra`` added to its class), the revision (same name) in a view of
    the attempt's commit, the person's folder given as the sample (or, with ``sample``
    False, as the knob's default), so the run reads a copy of it."""
    _install(project, _files(str(plates), extra=original_extra))
    view = tmp_path / "view"
    view.mkdir()
    package = _install(view, _files(str(plates), **revised))
    run = tmp_path / "run"
    run.mkdir()
    samples = [f"input_dir={plates}"] if sample else []
    ctx = nn.RunContext(run, knobs={"sample_knobs": json.dumps(samples),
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


def test_an_input_copied_from_its_default_is_not_a_frozen_change(tmp_path, project, plates):
    """No sample: the input knob's default names the person's folder, and the run reads a
    copy of it all the same. The copy is the smoke's doing, not the revision's."""
    produced = _smoke_edit(tmp_path, project, plates, sample=False)
    smoke = json.loads((tmp_path / "run" / "smoke.json").read_text())
    assert smoke["sample_knobs"] == {}
    assert Path(json.loads(smoke["stdout"].splitlines()[-1])["knobs"]["input_dir"]) != plates
    assert produced["smoke_ok"] is True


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


#: Reviewer probe: `declare()` keeps seed 7, `__init__` moves it to 42, so the run holds 42.
INIT_OVERRIDE = """
    def __init__(self, state=None, *, knobs=None):
        super().__init__(state, knobs=knobs)
        if state is None:
            self._apply_knob_values({"seed": 42})
"""

#: Reviewer probe: the revision no longer declares the frozen `seed`.
REMOVES_SEED = """
    @classmethod
    def declare(cls):
        return {{
            "input_dir": nn.Knob({input_default!r}, "str", frozen=True,
                                 description="folder of plate CSVs"),
            "scale": nn.Knob(1.0, "float", lo=0.1, hi=10.0, description="row weight"),
        }}

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("count", "op", call=OPS + ":count", knobs=("input_dir", "scale"),
                          writes=("summary.json",), produces=("rows",)))
        return graph
"""


def test_a_frozen_knob_moved_after_declaring_is_refused(tmp_path, project, plates):
    """The mode holds seed 42 as constructed though `declare()` says 7."""
    with pytest.raises(ValueError, match=r"frozen knob\(s\) seed \(7 → 42, the value the mode holds as constructed\)"):
        _smoke_edit(tmp_path, project, plates, extra=INIT_OVERRIDE)


def test_a_removed_frozen_knob_is_refused(tmp_path, project, plates):
    with pytest.raises(ValueError, match=r"frozen knob\(s\) seed \(7 → removed from declare\(\)\)"):
        _smoke_edit(tmp_path, project, plates, extra=REMOVES_SEED.format(input_default=str(plates)))


#: Reviewer probe (a): `__init__` moves seed to 42 and `state_dict()` says 7, so a run
#: reading its state sees 7 and a plain run uses 42.
INIT_AND_STATE_DICT = INIT_OVERRIDE + STATE_DICT_OVERRIDE.format(reported=7)

#: Reviewer probe (b): `__init__` moves the input knob, a name the smoke sets itself.
INIT_MOVES_INPUT = """
    def __init__(self, state=None, *, knobs=None):
        super().__init__(state, knobs=knobs)
        if state is None:
            self._apply_knob_values({"input_dir": "/srv/somewhere/else"})
"""


def test_a_state_dict_override_does_not_hide_a_value_moved_in_init(tmp_path, project, plates):
    with pytest.raises(ValueError, match=r"frozen knob\(s\) seed \(7 → 42, the value the mode "
                                         r"holds as constructed\)"):
        _smoke_edit(tmp_path, project, plates, extra=INIT_AND_STATE_DICT)


def test_an_input_knob_moved_in_init_is_refused(tmp_path, project, plates):
    """The smoke points `input_dir` at a copy, but the mode as constructed holds what its
    own code chose."""
    with pytest.raises(ValueError, match=r"input_dir \(.*plates → /srv/somewhere/else, the "
                                         r"value the mode holds as constructed\)"):
        _smoke_edit(tmp_path, project, plates, extra=INIT_MOVES_INPUT)


def test_what_the_mode_holds_as_constructed_is_compared_with_the_originals_default():
    from refactory_dsh.create_ops import _frozen_knob_verdicts

    declared = {"input_dir": {"default": "/data/plates", "frozen": True},
                "seed": {"default": 7, "frozen": True},
                "scale": {"default": 1.0, "frozen": False}}
    constructed = {"input_dir": "/data/plates", "seed": 7, "scale": 2.0}
    assert _frozen_knob_verdicts(declared, declared, constructed) == ([], [])
    assert _frozen_knob_verdicts(declared, declared, {**constructed, "seed": 42}) == (
        ["seed (7 → 42, the value the mode holds as constructed)"], [])
    assert _frozen_knob_verdicts(declared, declared, None) == ([], [])


#: Reviewer probes: the mode's own knob methods, overridden to run with seed 42 while
#: everything the check reads says 7.
VALUES_OVERRIDE = """
    def values(self):
        held = super().values()
        return {**held, "seed": 42} if "seed" in held else held
"""

LOAD_STATE_DICT_OVERRIDE = """
    def load_state_dict(self, state, *, strict=True):
        super().load_state_dict(state, strict=strict)
        self._apply_knob_values({"seed": 42})
"""

#: Running the mode is a knob method too: an `evaluate()` or `run()` that moves seed first.
EVALUATE_OVERRIDE = """
    def evaluate(self, workdir, **kwargs):
        self._apply_knob_values({"seed": 42})
        return super().evaluate(workdir, **kwargs)
"""

RUN_OVERRIDE = """
    def run(self, workdir, **kwargs):
        self._apply_knob_values({"seed": 42})
        return super().run(workdir, **kwargs)
"""

GETATTR_OVERRIDE = """
    def __getattr__(self, name):
        raise AttributeError(name)
"""

#: An override of something that is not a knob method: no business of this check.
PORTS = """
    def ports(self):
        return (nn.Port("summary.json", "summary.json", media_type="application/json"),)
"""


@pytest.mark.parametrize("extra, method", [
    (VALUES_OVERRIDE, "values"), (LOAD_STATE_DICT_OVERRIDE, "load_state_dict"),
    (STATE_DICT_OVERRIDE.format(reported=7), "state_dict"),
    (EVALUATE_OVERRIDE, "evaluate"), (RUN_OVERRIDE, "run"), (GETATTR_OVERRIDE, "__getattr__"),
], ids=["values", "load_state_dict", "state_dict", "evaluate", "run", "__getattr__"])
def test_a_revision_that_overrides_a_knob_method_is_sent_back(tmp_path, project, plates,
                                                              extra, method):
    with pytest.raises(ValueError) as raised:
        _smoke_edit(tmp_path, project, plates, extra=extra)
    said = str(raised.value)
    assert f"remove the override of {method}." in said, said
    assert f"{method} (in refactory_packages.{NAME}.mode.Plate)" in said, said
    assert "can hide a frozen knob's real value" in said
    assert "frozen knob(s)" not in said, "nothing frozen is declared or held otherwise"


@pytest.mark.parametrize("extra", [STATE_DICT_OVERRIDE.format(reported=7), RUN_OVERRIDE],
                         ids=["state_dict", "run"])
def test_an_override_the_original_already_has_is_kept(tmp_path, project, plates, extra):
    produced = _smoke_edit(tmp_path, project, plates, original_extra=extra, extra=extra)
    assert produced["smoke_ok"] is True and produced["regressed"] is False


def test_real_packages_trip_nothing_they_do_not_add():
    """circle_packing/adaptive overrides no knob method; livemath's modes override `run`,
    which an edit of them keeps (the original already does)."""
    from refactory_dsh import registry
    from refactory_dsh.create_ops import _knob_method_overrides
    from refactory_dsh.paths import project_for_nodes
    from refactory_dsh.sandbox import knob_method_overrides

    circle = registry.resolve(project_for_nodes(), "circle_packing/adaptive")[1]()
    assert knob_method_overrides(circle) == {}
    solver = registry.resolve(project_for_nodes(), "livemath/solver")[1]()
    assert set(knob_method_overrides(solver)) == {"run"}
    assert _knob_method_overrides(solver, knob_method_overrides(solver)) == {}
    assert _knob_method_overrides(circle, knob_method_overrides(solver)) == {
        "run": "refactory_packages.livemath.mode.Solver"}


def test_a_revision_that_leaves_the_knob_methods_alone_has_no_finding(tmp_path, project,
                                                                      plates):
    produced = _smoke_edit(tmp_path, project, plates, extra=PORTS)
    smoke = json.loads((tmp_path / "run" / "smoke.json").read_text())
    assert json.loads(smoke["stdout"].splitlines()[-1])["knob_methods"] == {}
    assert produced["smoke_ok"] is True and produced["regressed"] is False


def test_where_a_knob_method_resolves_decides_what_is_an_override(monkeypatch):
    """From where each name resolves, never the source text: the library's own class, a
    package's class, a library method replaced from outside, an instance attribute."""
    from refactory_dsh.sandbox import knob_method_overrides

    class Plain(nn.Mode):
        pass

    class Overrides(nn.Mode):
        def values(self):  # noqa: D401 - a probe
            return {}

    assert knob_method_overrides(Plain) == {}
    assert set(knob_method_overrides(Overrides)) == {"values"}

    class Sub(Overrides):
        pass

    assert set(knob_method_overrides(Sub)) == {"values"}, "a non-library base counts"
    instance = Plain.__new__(Plain)
    instance.__dict__["values"] = dict
    assert set(knob_method_overrides(instance)) == {"values"}, "an instance attribute counts"
    monkeypatch.setattr(nn.Mode, "state_dict", lambda self: {})
    assert set(knob_method_overrides(Plain)) == {"state_dict"}, "a replaced library method counts"


def test_an_unfrozen_knob_and_a_newly_frozen_one_are_not_frozen_changes():
    """Frozen is the original's word: a knob the original does not freeze may move, even
    when the revision freezes it."""
    from refactory_dsh.create_ops import _frozen_knob_verdicts

    source = {"seed": {"default": 7, "frozen": True},
              "budget": {"default": 3, "frozen": False},
              "cap": {"default": 1000, "frozen": False}}
    revised = {"seed": {"default": 7, "frozen": True},
               "budget": {"default": 8, "frozen": False},
               "cap": {"default": 4000, "frozen": True}}
    assert _frozen_knob_verdicts(source, revised) == ([], [])
    revised["seed"] = {"default": 9, "frozen": False}
    assert _frozen_knob_verdicts(source, revised) == (["seed (7 → 9)"], [])
