"""An edit may empty the default of a frozen knob that names a person's input, and
nothing else about a frozen knob (`create_ops._frozen_knob_verdicts`).

A frozen input knob often holds a path on its author's machine as its default. Edits
emptied it, which changes nothing a run is given (every run names its own input), and
each was sent back with "the revision changed frozen knob(s) <input knob> (<a path> → )"
and put the path back in the next build. That one change is now advice for the reviewers.
It is narrow on purpose, and every side of it is held here:

- the knob is an input by the SOURCE package's ``INPUTS``, never the revision's; a source
  from before ``INPUTS`` falls back to the brief's list only when the person gave it;
- the new default is ``""`` or ``None``, nothing else;
- the mode as constructed holds that same empty value, and a missing report of what it
  holds proves nothing.

The smoke tests run the real smoke (`create_ops.smoke`, sandboxed) on both sides, as the
package check does.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import create_ops, hygiene, nn
from test_edit_frozen_knobs import (NAME, REMOVES_SEED, _files, _install, plates,  # noqa: F401
                                    project)

SOURCE = {"input_dir": {"default": "/samples/input", "frozen": True},
          "seed": {"default": 7, "frozen": True},
          "scale": {"default": 1.0, "frozen": False}}


def _revised(**defaults: Any) -> dict[str, dict[str, Any]]:
    return {name: {**entry, **({"default": defaults[name]} if name in defaults else {})}
            for name, entry in SOURCE.items()}


def _held(**values: Any) -> dict[str, Any]:
    """What the revision's mode holds as constructed: its defaults, and ``values``."""
    return {"input_dir": "/samples/input", "seed": 7, "scale": 1.0, **values}


def _verdicts(revised: Any, constructed: Any, inputs: tuple[str, ...] = ("input_dir",)):
    return create_ops._frozen_knob_verdicts(SOURCE, revised, constructed, inputs=inputs)


# ── the rule itself ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("empty", ["", None])
def test_an_emptied_frozen_input_default_is_advice(empty):
    shown = "" if empty == "" else "null"
    assert _verdicts(_revised(input_dir=empty), _held(input_dir=empty)) == (
        [], [f"input_dir (/samples/input → {shown})"])


@pytest.mark.parametrize("value", ["/another/folder", " ", 0, False, [], {}, "None"])
def test_any_other_new_default_is_binding(value):
    """Emptied is ``""`` or ``None`` exactly: a blank, a zero, an empty list and every
    other path are a new value.

    Mutation: drop the "emptied" condition → each of these becomes advice."""
    changed, advised = _verdicts(_revised(input_dir=value), _held(input_dir=value))
    assert len(changed) == 1 and changed[0].startswith("input_dir (/samples/input → ")
    assert advised == []


@pytest.mark.parametrize("constructed", [
    None,                                  # the smoke could not say what the mode holds
    "not a dict", [],                      # … or said it in no form the check reads
    {"seed": 7, "scale": 1.0},             # … or left this knob out
], ids=["missing", "a string", "a list", "without the knob"])
def test_no_report_of_what_the_mode_holds_is_binding(constructed):
    """The third condition fails closed: without the constructed value there is no proof
    the mode really holds the empty default.

    Mutation: take a missing ``constructed`` (or one without the knob) as agreeing →
    these become advice."""
    assert _verdicts(_revised(input_dir=""), constructed) == (
        ["input_dir (/samples/input → )"], [])


@pytest.mark.parametrize("held", ["/srv/somewhere/else", "/samples/input", None, 0],
                         ids=["another path", "the old default", "the other empty", "zero"])
def test_a_mode_constructed_with_another_value_than_its_empty_default_is_binding(held):
    """``declare()`` says empty, the mode holds something else (an ``__init__`` that sets
    it): the declared default is not what a run gets. The constructed value must be that
    same empty value, so ``None`` does not stand in for ``""``."""
    assert _verdicts(_revised(input_dir=""), _held(input_dir=held)) == (
        ["input_dir (/samples/input → )"], [])


def test_a_removed_frozen_input_knob_is_binding():
    revised = {name: entry for name, entry in SOURCE.items() if name != "input_dir"}
    assert _verdicts(revised, _held()) == (
        ["input_dir (/samples/input → removed from declare())"], [])


def test_a_frozen_knob_that_is_not_an_input_is_binding_however_it_is_emptied():
    source = {**SOURCE, "cache_dir": {"default": "/var/cache/x", "frozen": True}}
    revised = {**_revised(), "cache_dir": {"default": "", "frozen": True}}
    held = _held(cache_dir="")
    assert create_ops._frozen_knob_verdicts(source, revised, held, inputs=("input_dir",)) == (
        ["cache_dir (/var/cache/x → )"], [])
    # No inputs known (the default, and `_frozen_knob_changes`): nothing is advice.
    assert _verdicts(_revised(input_dir=""), _held(input_dir=""), inputs=()) == (
        ["input_dir (/samples/input → )"], [])
    assert create_ops._frozen_knob_changes(SOURCE, _revised(input_dir=""),
                                           _held(input_dir="")) == ["input_dir (/samples/input → )"]


def test_an_emptied_input_beside_a_real_change_sends_back_only_the_real_change():
    assert _verdicts(_revised(input_dir="", seed=42), _held(input_dir="", seed=42)) == (
        ["seed (7 → 42)"], ["input_dir (/samples/input → )"])
    # A frozen input knob left alone, held at another value, is the constructed
    # difference it always was.
    assert _verdicts(_revised(), _held(input_dir="")) == (
        ["input_dir (/samples/input → , the value the mode holds as constructed)"], [])


# ── which knobs are a person's inputs ────────────────────────────────────────────────

def _with_inputs(files: dict[str, str], inputs: str | None) -> dict[str, str]:
    """``files`` with ``inputs`` (source text) as the package's ``INPUTS``; None: none."""
    return files if inputs is None else {
        **files, "__init__.py": files["__init__.py"] + f"INPUTS = {inputs}\n"}


def _edit(tmp_path: Path, project: Path, plates: Path, *, source_inputs: str | None,  # noqa: F811
          revised_inputs: str | None, brief: dict[str, Any],
          **revised: Any) -> tuple[nn.RunContext, dict[str, Any]]:
    """An edit's smoke, as the package check runs it: the original (``source_inputs`` as
    its ``INPUTS``) in the person's project, the revision (``revised_inputs``) in a view
    of the attempt's commit, the person's folder given as the sample."""
    _install(project, _with_inputs(_files(str(plates)), source_inputs))
    view = tmp_path / "view"
    view.mkdir()
    revised.setdefault("input_default", "")
    package = _install(view, _with_inputs(_files(**revised), revised_inputs))
    run = tmp_path / "run"
    run.mkdir()
    ctx = nn.RunContext(run, knobs={"sample_knobs": json.dumps([f"input_dir={plates}"]),
                                    "smoke_timeout_s": 120},
                        facts={"name": NAME, "revision_of": f"{NAME}/plate",
                               "package_path": str(package)},
                        enforce_writes=False)
    ctx.write_json("brief.json", brief)
    return ctx, create_ops.smoke(ctx, project=view)


GIVEN = {"requires_input": ["input_dir"], "requires_input_source": "--input"}
PLANNED = {"requires_input": ["input_dir"], "requires_input_source": "plan"}
SENT_BACK = r"frozen knob\(s\) input_dir \(.*plates → \)"


def test_an_edit_that_empties_a_frozen_input_default_passes_with_one_advice_line(
        tmp_path, project, plates):  # noqa: F811
    ctx, produced = _edit(tmp_path, project, plates, source_inputs='("input_dir",)',
                          revised_inputs='("input_dir",)', brief={})
    assert produced["smoke_ok"] is True and produced["regressed"] is False
    advice = [line for line in ctx.read_text(hygiene.ADVICE).splitlines()
              if line.startswith("- ")]
    assert len(advice) == 1, advice
    assert "emptied the default of frozen input knob(s) input_dir (" in advice[0]
    assert f"{plates} → )" in advice[0]


def test_the_same_knob_set_to_another_value_is_sent_back(tmp_path, project, plates):  # noqa: F811
    """Mutation: drop the "emptied" condition → this passes with advice."""
    with pytest.raises(ValueError, match=r"frozen knob\(s\) input_dir \(.*plates → /srv/other\)"):
        _edit(tmp_path, project, plates, source_inputs='("input_dir",)',
              revised_inputs='("input_dir",)', brief={}, input_default="/srv/other")


def test_an_empty_default_the_mode_does_not_hold_is_sent_back(tmp_path, project, plates):  # noqa: F811
    """``declare()`` says empty and ``__init__`` sets a folder: constructed differently."""
    moves = """
    def __init__(self, state=None, *, knobs=None):
        super().__init__(state, knobs=knobs)
        if state is None:
            self._apply_knob_values({"input_dir": "/srv/somewhere/else"})
"""
    with pytest.raises(ValueError, match=SENT_BACK):
        _edit(tmp_path, project, plates, source_inputs='("input_dir",)',
              revised_inputs='("input_dir",)', brief={}, extra=moves)


def test_a_revision_that_adds_the_knob_to_its_own_inputs_is_sent_back(
        tmp_path, project, plates):  # noqa: F811
    """The source says the knob is no input. The revision cannot make it one to release it.

    Mutation: read the revision's ``INPUTS`` in `_person_input_knobs` → this passes."""
    with pytest.raises(ValueError, match=SENT_BACK):
        _edit(tmp_path, project, plates, source_inputs="()",
              revised_inputs='("input_dir",)', brief=GIVEN)


def test_a_source_without_inputs_takes_the_list_the_person_gave(tmp_path, project, plates):  # noqa: F811
    ctx, produced = _edit(tmp_path, project, plates, source_inputs=None,
                          revised_inputs='("input_dir",)', brief=GIVEN)
    assert produced["smoke_ok"] is True
    assert "frozen input knob(s) input_dir (" in ctx.read_text(hygiene.ADVICE)


@pytest.mark.parametrize("brief", [PLANNED, {"requires_input": ["input_dir"]}],
                         ids=["the plan's list", "a list from nowhere"])
def test_a_source_without_inputs_and_a_list_the_person_did_not_give_is_sent_back(
        tmp_path, project, plates, brief):  # noqa: F811
    """The planner can write ``requires_input``; a model's list releases no frozen knob.

    Mutation: accept ``requires_input_source == "plan"`` → the first of these passes."""
    with pytest.raises(ValueError, match=SENT_BACK):
        _edit(tmp_path, project, plates, source_inputs=None,
              revised_inputs='("input_dir",)', brief=brief)


def test_a_removed_frozen_input_knob_is_sent_back(tmp_path, project, plates):  # noqa: F811
    """`seed` is no input and is removed: sent back, beside an emptied input that is not."""
    with pytest.raises(ValueError, match=r"frozen knob\(s\) seed \(7 → removed from declare\(\)\)\. "):
        _edit(tmp_path, project, plates, source_inputs='("input_dir",)',
              revised_inputs='("input_dir",)', brief={},
              extra=REMOVES_SEED.format(input_default=""))
