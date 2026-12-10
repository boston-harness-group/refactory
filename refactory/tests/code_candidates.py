"""Candidates for tests that start from a state, normalised as a mode's code would build it.

A test that wants a particular state (a knob moved, a step added by hand) gets it here:
the state's ``build()`` and ``declare()`` rendered on a subclass of the mode's class (as
``adopt --flatten`` renders a winner), and the candidate's state is what that code builds.
"""
from __future__ import annotations

import copy
from typing import Any, Iterable

from refactory_dsh.code_edits import load_mode_from_source
from refactory_dsh.optim.types import Candidate, candidate_id
from refactory_dsh.render_mode import render_build, render_declare


def source_for(state: dict[str, Any], mode_class: type) -> str:
    """Code whose class ``Rendered`` builds ``state``: a subclass of ``mode_class`` (its
    ops and ``score()``) with the state's ``build()`` and ``declare()`` rendered."""
    return (
        "from __future__ import annotations\n\n"
        "from refactory_dsh.nn.graph import Graph, Node\n"
        "from refactory_dsh.nn.knob import Knob\n\n"
        f"from {mode_class.__module__} import {mode_class.__qualname__} as _Searched\n\n\n"
        "class Rendered(_Searched):\n"
        f"    name = {getattr(mode_class, 'name', 'rendered')!r}\n\n"
        f"{render_declare(state)}\n\n"
        f"{render_build(state)}\n"
    )


def code_candidate(state: dict[str, Any], mode_class: type, *, parent: str | None = None,
                   edits: Iterable[dict[str, Any]] = (), step_edits: int = 1,
                   exact: bool = True) -> Candidate:
    """A candidate for ``state``: what the code rendered from it builds. With ``exact`` that is checked to be ``state`` itself, so a test
    fails at its own setup rather than at the run if a state cannot be written as code;
    without it, a hand-sketched state (a bare step) becomes what code would build from
    it (the step's own prompt knob added, as for any agent step)."""
    source = source_for(state, mode_class)
    _mode, built = load_mode_from_source(source, "Rendered")
    assert not exact or candidate_id(built) == candidate_id(state), (
        "the rendered code does not build the test's state")
    return Candidate.from_state(built, parent=parent, edits=edits, step_edits=step_edits)


def knob_child(parent: Candidate, name: str, value: Any) -> Candidate:
    """``parent`` with knob ``name`` set to ``value``, made as a run makes it."""
    return edited_child(parent, {"op": "set_knob", "name": name, "value": value})


def edited_child(parent: Candidate, edit: dict[str, Any]) -> Candidate:
    """``parent`` with ``edit`` applied as a run applies it (`nn.edits.apply`)."""
    from refactory_dsh.nn import edits as nn_edits

    state = nn_edits.apply(edit, parent.state)
    return Candidate.from_state(state, parent=parent.id, edits=[edit])


def copy_of(candidate: Candidate, *, parent: str | None = None) -> Candidate:
    """Another candidate object for the same state."""
    return Candidate.from_state(copy.deepcopy(candidate.state), parent=parent, edits=())
