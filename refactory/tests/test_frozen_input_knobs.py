"""An edit may empty the default of a frozen knob that names an input of the brief, and
nothing else about a frozen knob (`create_ops._frozen_knob_verdicts`).

A frozen input knob often holds a path on its author's machine as its default. Edits
emptied it, which changes nothing a run is given (every run names its own input), and
each was sent back with "the revision changed frozen knob(s) <input knob> (<a path> → )"
and put the path back in the next build. That one change is now advice for the reviewers.
It is narrow on purpose, and every side of it is held here:

- the knob is an input by the run's ``requires_input`` fact (the person's list or the
  plan's), never by ``brief.json`` or by the revision's own ``INPUTS``;
- the source package's own ``INPUTS``, when it declares them, names the knob too;
- the old default looks like a path: a frozen command or model name is never released;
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
    shown = "empty" if empty == "" else "null"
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
        ["input_dir (/samples/input → empty)"], [])


@pytest.mark.parametrize("held", ["/srv/somewhere/else", "/samples/input", None, 0],
                         ids=["another path", "the old default", "the other empty", "zero"])
def test_a_mode_constructed_with_another_value_than_its_empty_default_is_binding(held):
    """``declare()`` says empty, the mode holds something else (an ``__init__`` that sets
    it): the declared default is not what a run gets. The constructed value must be that
    same empty value, so ``None`` does not stand in for ``""``."""
    assert _verdicts(_revised(input_dir=""), _held(input_dir=held)) == (
        ["input_dir (/samples/input → empty)"], [])


def test_a_removed_frozen_input_knob_is_binding():
    revised = {name: entry for name, entry in SOURCE.items() if name != "input_dir"}
    assert _verdicts(revised, _held()) == (
        ["input_dir (/samples/input → removed from declare())"], [])


def test_a_frozen_knob_that_is_not_an_input_is_binding_however_it_is_emptied():
    source = {**SOURCE, "cache_dir": {"default": "/var/cache/x", "frozen": True}}
    revised = {**_revised(), "cache_dir": {"default": "", "frozen": True}}
    held = _held(cache_dir="")
    assert create_ops._frozen_knob_verdicts(source, revised, held, inputs=("input_dir",)) == (
        ["cache_dir (/var/cache/x → empty)"], [])
    # No inputs known (the default): nothing is advice.
    assert create_ops._frozen_knob_verdicts(SOURCE, _revised(input_dir=""),
                                            _held(input_dir="")) == (
        ["input_dir (/samples/input → empty)"], [])


@pytest.mark.parametrize("was", ["/samples/input", "/work/checkout", "~/data", "~", "./in",
                                 "../shared/in"])
def test_an_emptied_default_that_looked_like_a_path_is_advice(was):
    source = {"input_dir": {"default": was, "frozen": True}}
    revised = {"input_dir": {"default": "", "frozen": True}}
    assert create_ops._frozen_knob_verdicts(
        source, revised, {"input_dir": ""}, inputs=("input_dir",)) == (
        [], [f"input_dir ({was} → empty)"])


@pytest.mark.parametrize("knob, was", [
    ("check_cmd", "pytest -q"), ("model", "small-model-v2"), ("language", "python"),
    ("attempts", 3), ("strict", True), ("report_name", "report"), ("pattern", "*"),
    # A slash does not make a path …
    ("check_cmd", "pytest -q tests/"), ("model", "some-org/Some-Model-V4"),
    ("check_cmd", "./check.sh --strict"), ("endpoint", "https://api.example.org/v1"),
    ("check_cmd", "/usr/bin/env pytest"), ("endpoint", "/v1 https://api.example.org"),
    # … and a bare relative path reads like a name, so it goes back too.
    ("input_dir", "data/plates"), ("input_dir", ".."), ("cache", ".cache")])
def test_an_emptied_setting_is_binding_whatever_list_names_it(knob, was):
    """A list of inputs (the plan can write one) releases a path default and nothing
    else: a mode whose frozen check command, model or count is emptied has changed.

    Mutations: drop `_looks_like_a_path` from the rule → each of these becomes advice;
    take any default with a separator in it for a path → the four with a slash do."""
    source = {knob: {"default": was, "frozen": True}}
    revised = {knob: {"default": "", "frozen": True}}
    changed, advised = create_ops._frozen_knob_verdicts(
        source, revised, {knob: ""}, inputs=(knob,))
    assert len(changed) == 1 and changed[0].startswith(f"{knob} (") and advised == []


def test_an_emptied_input_beside_a_real_change_sends_back_only_the_real_change():
    assert _verdicts(_revised(input_dir="", seed=42), _held(input_dir="", seed=42)) == (
        ["seed (7 → 42)"], ["input_dir (/samples/input → empty)"])
    # A frozen input knob left alone, held at another value, is the constructed
    # difference it always was.
    assert _verdicts(_revised(), _held(input_dir="")) == (
        ["input_dir (/samples/input → empty, the value the mode holds as constructed)"], [])


# ── which knobs are inputs: the run's requires_input fact ────────────────────────────

@pytest.mark.parametrize("source", ["--input", "plan", ""])
def test_the_inputs_are_the_names_the_requires_input_fact_lists(source):
    """Read back from the fact `prepare` and the plan write, with or without samples (a
    sample's value is not a name)."""
    names = ("input_dir", "report_path")
    assert create_ops._requires_input_names(
        create_ops._requires_input_fact(names, source=source)) == names
    assert create_ops._requires_input_names(create_ops._requires_input_fact(
        names, source=source, samples={"input_dir": "/samples/`odd`/input"})) == names
    assert create_ops._requires_input_names(create_ops._requires_input_fact(())) == ()
    for other in (None, "", "`input_dir`", "The brief says this mode takes `input_dir`"):
        assert create_ops._requires_input_names(other) == ()


@pytest.mark.parametrize("name", ["a`, `check_cmd", "a', 'check_cmd", 'a", "check_cmd',
                                  "check cmd", "report.md", "a`b", "`", "naïve_dir"])
def test_a_fact_with_a_name_no_knob_could_have_names_no_input(name):
    """A name with a backtick or a quote in it must not read as two names, one of them a
    knob the list never held: a list with any name that is not an identifier gives none."""
    for source in ("--input", "plan"):
        fact = create_ops._requires_input_fact(("input_dir", name), source=source)
        assert create_ops._requires_input_names(fact) == ()


def _fact(source: str, *names: str) -> str:
    return create_ops._requires_input_fact(names, source=source)


def _edit(tmp_path: Path, project: Path, plates: Path, *, fact: str | None,  # noqa: F811
          brief: dict[str, Any] | None = None, revised_inputs: str | None = None,
          source_inputs: str | None = None,
          **revised: Any) -> tuple[nn.RunContext, dict[str, Any]]:
    """An edit's smoke, as the package check runs it: the original, which declares no
    ``INPUTS`` (as the edited packages did) unless ``source_inputs`` gives them, in the
    person's project; the revision (``revised_inputs`` as its ``INPUTS``) in a view of
    the attempt's commit; the person's folder given as the sample; ``fact`` as the run's
    ``requires_input`` fact."""
    original = _files(str(plates))
    if source_inputs is not None:
        original["__init__.py"] += f"INPUTS = {source_inputs}\n"
    _install(project, original)
    view = tmp_path / "view"
    view.mkdir()
    revised.setdefault("input_default", "")
    files = _files(**revised)
    if revised_inputs is not None:
        files["__init__.py"] += f"INPUTS = {revised_inputs}\n"
    package = _install(view, files)
    run = tmp_path / "run"
    run.mkdir()
    ctx = nn.RunContext(run, knobs={"sample_knobs": json.dumps([f"input_dir={plates}"]),
                                    "smoke_timeout_s": 120},
                        facts={"name": NAME, "revision_of": f"{NAME}/plate",
                               "package_path": str(package),
                               **({} if fact is None else {"requires_input": fact})},
                        enforce_writes=False)
    ctx.write_json("brief.json", brief or {})
    return ctx, create_ops.smoke(ctx, project=view)


def _advice(ctx: nn.RunContext) -> list[str]:
    return [line for line in ctx.read_text(hygiene.ADVICE).splitlines() if line.startswith("- ")]


SENT_BACK = r"frozen knob\(s\) input_dir \(.*plates → empty\)"


@pytest.mark.parametrize("source", ["plan", "--input"])
def test_an_edit_that_empties_a_frozen_input_default_passes_with_one_advice_line(
        tmp_path, project, plates, source):  # noqa: F811
    """The past send-backs' shape: a source with no ``INPUTS``, the input named by the
    plan (or by the person), its machine path emptied by the edit."""
    ctx, produced = _edit(tmp_path, project, plates, fact=_fact(source, "input_dir"))
    assert produced["smoke_ok"] is True and produced["regressed"] is False
    assert _advice(ctx) == [
        f"- the revision emptied the default path of input knob(s) input_dir ({plates} → "
        "empty). Runs must now name this input, and no code may fall back to a fixed path. "
        "Restore it only if the brief relies on the default."]


def test_an_input_of_the_plans_list_set_to_another_value_is_sent_back(
        tmp_path, project, plates):  # noqa: F811
    """The plan's list releases nothing but an emptied default.

    Mutation: drop the "emptied" condition → this passes with advice."""
    with pytest.raises(ValueError, match=r"frozen knob\(s\) input_dir \(.*plates → /srv/other\)"):
        _edit(tmp_path, project, plates, fact=_fact("plan", "input_dir"),
              input_default="/srv/other")


def test_an_empty_default_the_mode_does_not_hold_is_sent_back(tmp_path, project, plates):  # noqa: F811
    """``declare()`` says empty and ``__init__`` sets a folder: constructed differently."""
    moves = """
    def __init__(self, state=None, *, knobs=None):
        super().__init__(state, knobs=knobs)
        if state is None:
            self._apply_knob_values({"input_dir": "/srv/somewhere/else"})
"""
    with pytest.raises(ValueError, match=SENT_BACK):
        _edit(tmp_path, project, plates, fact=_fact("plan", "input_dir"), extra=moves)


@pytest.mark.parametrize("fact", [None, _fact("plan"), _fact("--input", "report_path")],
                         ids=["no fact", "a fact that names none", "a fact that names another"])
def test_a_knob_the_fact_does_not_name_is_sent_back_whatever_else_names_it(
        tmp_path, project, plates, fact):  # noqa: F811
    """Only the run's fact says what an input is: not ``brief.json`` (a file in the run a
    builder could write) and not the revision's own ``INPUTS``.

    Mutation: read ``brief.json``'s list, or the revision's ``INPUTS`` → these pass."""
    with pytest.raises(ValueError, match=SENT_BACK):
        _edit(tmp_path, project, plates, fact=fact, revised_inputs='("input_dir",)',
              brief={"requires_input": ["input_dir"], "requires_input_source": "--input"})


def test_a_source_that_declares_its_inputs_has_the_last_word(tmp_path, project, plates):  # noqa: F811
    """The source package says the knob is no input of its own: the fact's list does not
    make it one. (The same source naming the knob: advice, below.)

    Mutation: do not ask the source's ``INPUTS`` in `_input_knobs` → this passes."""
    with pytest.raises(ValueError, match=SENT_BACK):
        _edit(tmp_path, project, plates, fact=_fact("plan", "input_dir"), source_inputs="()",
              revised_inputs='("input_dir",)')


def test_a_source_whose_inputs_name_the_knob_agrees_with_the_fact(tmp_path, project, plates):  # noqa: F811
    ctx, produced = _edit(tmp_path, project, plates, fact=_fact("plan", "input_dir"),
                          source_inputs='("input_dir",)')
    assert produced["smoke_ok"] is True and len(_advice(ctx)) == 1


def test_a_removed_frozen_knob_is_sent_back_beside_an_emptied_input(tmp_path, project, plates):  # noqa: F811
    with pytest.raises(ValueError, match=r"frozen knob\(s\) seed \(7 → removed from declare\(\)\)\. "):
        _edit(tmp_path, project, plates, fact=_fact("plan", "input_dir"),
              extra=REMOVES_SEED.format(input_default=""))


def test_a_model_calling_edit_of_the_same_shape_is_advice_at_the_rule():
    """The other past shape (an edit of a mode that calls a model, so no smoke here): two
    frozen input knobs with machine paths, one emptied to ``""`` and held so, the plan's
    list naming both; the frozen settings beside them untouched."""
    source = {"repo_path": {"default": "/work/checkout", "frozen": True},
              "report_path": {"default": "/work/report.md", "frozen": True},
              "attempts": {"default": 3, "frozen": True},
              "style": {"default": "short", "frozen": False}}
    revised = {**source, "repo_path": {"default": "", "frozen": True},
               "report_path": {"default": "", "frozen": True}}
    held = {"repo_path": "", "report_path": "", "attempts": 3, "style": "short"}
    inputs = create_ops._requires_input_names(_fact("plan", "repo_path", "report_path"))
    assert create_ops._frozen_knob_verdicts(source, revised, held, inputs=inputs) == (
        [], ["repo_path (/work/checkout → empty)", "report_path (/work/report.md → empty)"])
