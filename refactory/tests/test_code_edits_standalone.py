"""Patched code is checked as its own file would run: a name the patch writes must be
imported by that file, never resolved through refactory's own ``from __future__`` flags
(an annotation such as ``-> nn.Graph`` in a file that never imports ``nn``)."""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

from refactory_dsh.code_edits import Refusal, apply_code_op, load_mode_from_source

BASE = textwrap.dedent('''\
    from refactory_dsh import nn


    class Base(nn.Mode):
        name = "base"

        @classmethod
        def declare(cls):
            return {"draft_task": nn.Knob("Draft it.", "str")}

        def build(self):
            graph = nn.Graph()
            graph.add(nn.Node("draft", "agent", prompt_template="{{draft_task}}",
                              knobs=("draft_task",), writes=("draft.txt",),
                              tool_policy="none"))
            return graph
''')

# The child inherits build() and declare() and imports nothing from refactory_dsh.
CHILD = textwrap.dedent('''\
    from .base import Base


    class Child(Base):
        name = "child"
''')


def _package(tmp_path: Path) -> Path:
    pkg = tmp_path / "standalone_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "base.py").write_text(BASE)
    (pkg / "child.py").write_text(CHILD)
    return pkg


def _imports_on_its_own(tmp_path: Path, source: str) -> subprocess.CompletedProcess:
    (tmp_path / "standalone_pkg" / "child.py").write_text(source)
    code = "import standalone_pkg.child as m; m.Child().state_dict()"
    return subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True,
                          text=True, timeout=120)


def test_a_patch_of_an_inherited_build_writes_code_that_imports_on_its_own(tmp_path,
                                                                            monkeypatch):
    _package(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    out = apply_code_op(CHILD, "Child", {"op": "loop", "step": "draft", "judge": "agent",
                                         "text": "Is the draft complete?"},
                        package="standalone_pkg")
    assert not isinstance(out, Refusal), out
    ran = _imports_on_its_own(tmp_path, out.source)
    assert ran.returncode == 0, ran.stderr[-2000:]


def test_the_load_check_refuses_a_name_the_file_never_imports(tmp_path, monkeypatch):
    """The check itself: an annotation naming ``nn`` in a file that never imports it
    fails to load, as it fails when the file is imported."""
    _package(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    broken = CHILD + "\n    def build(self) -> nn.Graph:\n        return super().build()\n"
    try:
        load_mode_from_source(broken, "Child", package="standalone_pkg")
    except NameError:
        pass
    else:
        raise AssertionError("a file that never imports `nn` loaded")
    assert _imports_on_its_own(tmp_path, broken).returncode != 0


def test_a_changed_file_is_never_served_from_the_cache(tmp_path, monkeypatch):
    """Parses and compiled code are kept per source TEXT: the same file path with new
    text loads the new text (an edit between two primitives is seen by the second)."""
    _package(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    path = str(tmp_path / "standalone_pkg" / "base.py")
    first = BASE
    second = BASE.replace('"Draft it."', '"Draft it again."')
    _, a = load_mode_from_source(first, "Base", package="standalone_pkg", source_file=path)
    _, b = load_mode_from_source(second, "Base", package="standalone_pkg", source_file=path)
    assert a["knobs"]["draft_task"]["value"] == "Draft it."
    assert b["knobs"]["draft_task"]["value"] == "Draft it again."
    out = apply_code_op(second, "Base", {"op": "set_knob", "name": "draft_task",
                                         "value": "Third."}, package="standalone_pkg")
    assert not isinstance(out, Refusal), out
    assert out.state["knobs"]["draft_task"]["value"] == "Third."


def test_edits_leave_every_kept_parse_as_a_fresh_parse_would_be(tmp_path, monkeypatch):
    """Parses are shared (`render_mode.parse_source`), so no edit may change a tree it
    reads: after structural and knob edits, the kept tree of every text the edits went
    through dumps the same as a fresh parse of that text."""
    import ast

    from refactory_dsh.render_mode import parse_source

    _package(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    parse_source.cache_clear()
    texts = [BASE]
    for op in ({"op": "loop", "step": "draft", "judge": "agent", "text": "Complete?"},
               {"op": "set_knob", "name": "draft_task", "value": "Draft it well."},
               {"op": "insert", "after": "draft", "kind": "agent", "text": "Polish it.",
                "takes_over": "draft"}):
        out = apply_code_op(texts[-1], "Base", op, package="standalone_pkg")
        assert not isinstance(out, Refusal), (op, out)
        texts.append(out.source)
    hits_before = parse_source.cache_info().hits
    for text in texts:
        assert ast.dump(parse_source(text)) == ast.dump(ast.parse(text))
    # The trees compared were the kept ones (the edits had parsed these texts).
    assert parse_source.cache_info().hits > hits_before


def test_an_edit_wins_over_the_launch_value_of_a_prompt_it_changes():
    """A step's prompt knob given a value at launch (``Mode(knobs=...)``) and an edit
    that writes a new step's slot into that knob's default in the code: the edit
    reaches the run (the slot is in the built prompt) and that knob's launch value no
    longer overrides it, as on the graph route."""
    import inspect

    from refactory_packages.spreadsheetbench_v2 import steps_mode

    source = open(inspect.getfile(steps_mode.Steps)).read()
    package = "refactory_packages.spreadsheetbench_v2"
    _mode, state = load_mode_from_source(source, "Steps", package=package)
    launch = {"verify__task": state["knobs"]["verify__task"]["value"] + "\nLaunch tweak."}
    out = apply_code_op(source, "Steps",
                        {"op": "insert", "after": "implement", "kind": "agent",
                         "text": "Check the plan once more.", "to": "verify__task"},
                        package=package, knob_values=launch)
    assert not isinstance(out, Refusal), out
    new = [n for n in out.state["graph"]["nodes"] if n not in state["graph"]["nodes"]]
    assert any("{{" + n + "}}" in out.state["knobs"]["verify__task"]["value"] for n in new)
    assert "verify__task" not in (out.run_inputs or {})


def test_a_kept_built_state_follows_the_files_the_mode_reads(tmp_path, monkeypatch):
    """A mode that reads a file of its package as it builds builds something else once
    that file changes; the same source text is not served from the kept state."""
    import os
    import time

    from refactory_dsh.code_edits import _built_state

    pkg = tmp_path / "reads_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "prompt.txt").write_text("First.")
    source = (
        "from pathlib import Path\n"
        "from refactory_dsh import nn\n\n\n"
        "class Reads(nn.Mode):\n"
        "    name = 'reads'\n\n"
        "    @classmethod\n"
        "    def declare(cls):\n"
        "        text = (Path(__file__).parent / 'prompt.txt').read_text()\n"
        "        return {'task': nn.Knob(text, 'str')}\n\n"
        "    def build(self):\n"
        "        graph = nn.Graph()\n"
        "        graph.add(nn.Node('a', 'agent', prompt_template='{{task}}', knobs=('task',),\n"
        "                          writes=('a.txt',), tool_policy='none'))\n"
        "        return graph\n")
    (pkg / "mode.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    file = str(pkg / "mode.py")
    first = _built_state(source, "Reads", package="reads_pkg", source_file=file)
    assert first["knobs"]["task"]["value"] == "First."
    (pkg / "prompt.txt").write_text("Second, longer.")
    os.utime(pkg / "prompt.txt", ns=(time.time_ns() + 10**9, time.time_ns() + 10**9))
    second = _built_state(source, "Reads", package="reads_pkg", source_file=file)
    assert second["knobs"]["task"]["value"] == "Second, longer."


# ── launch values (``--knob`` / ``Mode(knobs=...)``) on the code route ─────────────


def _steps_parent(launch):
    """SpreadsheetBench v2's Steps mode as a candidate built from its code with launch
    values, as a run started with ``--knob`` holds it."""
    import inspect

    from refactory_dsh.optim import Candidate
    from refactory_packages.spreadsheetbench_v2 import steps_mode

    file = inspect.getfile(steps_mode.Steps)
    source = open(file).read()
    package = "refactory_packages.spreadsheetbench_v2"
    _mode, state = load_mode_from_source(source, "Steps", package=package,
                                         knob_values=launch or None, source_file=file)
    parent = Candidate.from_state(state)
    parent.source, parent.source_file, parent.class_name = source, file, "Steps"
    parent.package, parent.run_inputs = package, dict(launch)
    return parent, steps_mode.Steps()


def _attempt(parent, mode, edit):
    from refactory_dsh.optim.base import Optimizer
    from refactory_dsh.optim.types import Proposal

    return Optimizer().attempt(Proposal(edit=edit), parent, (), True, (), [],
                               seed_state=parent.state,
                               protected=tuple(mode.protected_nodes()),
                               graders=tuple(mode.grader_nodes()), record=False)


def test_an_operator_plans_under_the_runs_launch_values():
    """A launch value on any knob: a structural op planned by simulation is taken, as it
    is without one (the plan is built on the state the candidate holds)."""
    from refactory_dsh.optim import Candidate

    base, mode = _steps_parent({})
    launch = {"max_turns": base.state["knobs"]["max_turns"]["value"] + 1}
    parent, _ = _steps_parent(launch)
    out = _attempt(parent, mode, {"op": "loop", "step": "verify", "back_to": "implement",
                                  "judge": "agent", "text": "ok?"})
    assert isinstance(out, Candidate), out
    assert out.run_inputs == launch and out.state["knobs"]["max_turns"]["value"] == launch["max_turns"]


def test_removing_a_knob_with_a_launch_value_gives_the_real_verdict():
    """A launch value on a knob the edit removes: the refusal is the edit's own (as
    without the value), never a patched file that cannot load."""
    base, mode = _steps_parent({})
    launch = {"implement__task": base.state["knobs"]["implement__task"]["value"] + "\nX."}
    for edit in ({"op": "remove", "step": "implement"},
                 {"op": "remove_knob", "name": "implement__task"}):
        plain = _attempt(base, mode, edit)
        launched = _attempt(_steps_parent(launch)[0], mode, edit)
        assert isinstance(launched, list) and not launched[0].startswith("E-load"), launched
        assert launched[0].split(":")[0] == plain[0].split(":")[0], (plain, launched)


def test_an_edit_builds_on_a_launch_value_it_rewrites():
    """An insert that puts a new step's slot into a prompt set at launch keeps the launch
    text (the plan reads the value the run holds), writes the result into the code, and
    that launch value no longer applies."""
    from refactory_dsh.optim import Candidate

    base, mode = _steps_parent({})
    launch = {"verify__task": base.state["knobs"]["verify__task"]["value"] + "\nLaunch tweak."}
    parent, _ = _steps_parent(launch)
    out = _attempt(parent, mode, {"op": "insert", "after": "implement", "kind": "agent",
                                  "text": "Check the plan once more."})
    assert isinstance(out, Candidate), out
    value = out.state["knobs"]["verify__task"]["value"]
    assert "Launch tweak." in value and "{{implement_next}}" in value
    assert "verify__task" not in (out.run_inputs or {})
    _m, rebuilt = load_mode_from_source(out.source, "Steps", package=parent.package,
                                        source_file=parent.source_file,
                                        knob_values=out.run_inputs or None)
    assert rebuilt["knobs"]["verify__task"]["value"] == value


def test_a_child_rebuilds_its_state_from_its_code_and_launch_values():
    """A knob whose default comes from a helper: setting it patches the helper, and the
    child's code with the launch values that still apply builds the child's state."""
    import textwrap

    source = textwrap.dedent('''\
        from refactory_dsh import nn

        def _turns():
            return nn.Knob(5, "int", lo=1, hi=50)

        class H(nn.Mode):
            name = "h"
            @classmethod
            def declare(cls):
                return {"task": nn.Knob("Do it.", "str"), "turns": _turns()}
            def build(self):
                graph = nn.Graph()
                graph.add(nn.Node("draft", "agent", prompt_template="{{task}}",
                                  knobs=("task", "turns"), writes=("d.txt",),
                                  tool_policy="none"))
                return graph
    ''')
    out = apply_code_op(source, "H", {"op": "set_knob", "name": "turns", "value": 20},
                        knob_values={"turns": 9})
    assert not isinstance(out, Refusal), out
    assert out.state["knobs"]["turns"]["value"] == 20 and "turns" not in (out.run_inputs or {})
    _m, rebuilt = load_mode_from_source(out.source, "H", knob_values=out.run_inputs or None)
    assert rebuilt["knobs"]["turns"]["value"] == 20


def test_planning_on_a_state_the_code_does_not_build_is_refused(tmp_path, monkeypatch):
    """While an operator plans on code (`simulate_with_code`), a planning step from a
    state that code never built is refused (``E-code-source``), never planned by
    patching the starting code as if it had built that state."""
    import copy

    import pytest as _pytest

    from refactory_dsh.code_edits import AnchorError, simulate_with_code
    from refactory_dsh.nn.core_ops.build import _simulate

    _package(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    _m, state = load_mode_from_source(BASE, "Base", package="standalone_pkg")
    other = copy.deepcopy(state)
    other["knobs"]["draft_task"]["value"] = "A text no code here holds."
    with simulate_with_code(BASE, "Base", package="standalone_pkg"):
        built = _simulate(state, [{"op": "set_knob", "name": "draft_task", "value": "New."}])
        assert built["knobs"]["draft_task"]["value"] == "New."
        with _pytest.raises(AnchorError) as refused:
            _simulate(other, [{"op": "set_knob", "name": "draft_task", "value": "New."}])
    assert refused.value.code == "E-code-source"


def test_a_knob_from_a_shared_helper_is_set_in_its_own_class_only():
    """discovery_math's three modes take their knobs from one module-level helper. Setting
    one mode's ``program`` changes that mode's code (its own ``declare()``), never the
    helper the other two modes share."""
    import inspect

    from refactory_packages.discovery_math import mode as dm

    source = open(inspect.getfile(dm)).read()
    package = "refactory_packages.discovery_math"
    before = {cls: load_mode_from_source(source, cls, package=package)[1]
              for cls in ("CirclePackingProgram", "HeilbronnProgram", "C2Program")}
    new_program = before["CirclePackingProgram"]["knobs"]["program"]["value"] + "\n# tuned\n"
    out = apply_code_op(source, "CirclePackingProgram",
                        {"op": "set_knob", "name": "program", "value": new_program},
                        package=package)
    assert not isinstance(out, Refusal), out
    assert out.state["knobs"]["program"]["value"] == new_program
    for cls in ("HeilbronnProgram", "C2Program"):
        _m, after = load_mode_from_source(out.source, cls, package=package)
        assert after["knobs"]["program"] == before[cls]["knobs"]["program"], cls


def test_a_structural_plan_from_a_state_no_code_built_is_refused(tmp_path, monkeypatch):
    """An operator whose plan simulates from a state the candidate's code does not build
    is refused (``E-code-source``), never planned by patching the starting code as if it
    had built that state."""
    import copy

    from refactory_dsh.nn import edits as nn_edits
    from refactory_dsh.nn.core_ops.build import _simulate

    _package(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    spec = nn_edits._specs()["loop"]

    def expand(op, state):
        other = copy.deepcopy(dict(state))
        other["knobs"]["draft_task"]["value"] = "A text no code here holds."
        _simulate(other, [{"op": "set_knob", "name": "draft_task", "value": "New."}])
        return []

    import dataclasses

    specs = {**nn_edits._specs(), "loop": dataclasses.replace(spec, expand=expand)}
    monkeypatch.setattr(nn_edits, "_specs", lambda: specs)
    monkeypatch.setattr(nn_edits, "precheck", lambda edit, state: None)
    out = apply_code_op(BASE, "Base", {"op": "loop", "step": "draft", "judge": "agent",
                                       "text": "ok?"}, package="standalone_pkg")
    assert isinstance(out, Refusal) and out.code == "E-code-source", out


def test_a_kept_built_state_follows_a_folder_the_mode_lists(tmp_path, monkeypatch):
    """A mode that lists a folder as it builds builds something else once an entry is
    added; the same source text is not served from the kept state."""
    import os
    import time

    from refactory_dsh.code_edits import _built_state

    pkg = tmp_path / "lists_pkg"
    (pkg / "steps").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "steps" / "s_a").write_text("")
    source = (
        "from pathlib import Path\n"
        "from refactory_dsh import nn\n\n\n"
        "class Lists(nn.Mode):\n"
        "    name = 'lists'\n\n"
        "    @classmethod\n"
        "    def declare(cls):\n"
        "        names = sorted(p.name for p in (Path(__file__).parent / 'steps').iterdir())\n"
        "        return {'task': nn.Knob(' '.join(names), 'str')}\n\n"
        "    def build(self):\n"
        "        graph = nn.Graph()\n"
        "        graph.add(nn.Node('a', 'agent', prompt_template='{{task}}', knobs=('task',),\n"
        "                          writes=('a.txt',), tool_policy='none'))\n"
        "        return graph\n")
    (pkg / "mode.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    file = str(pkg / "mode.py")
    assert _built_state(source, "Lists", package="lists_pkg",
                        source_file=file)["knobs"]["task"]["value"] == "s_a"
    (pkg / "steps" / "s_b").write_text("")
    later = time.time_ns() + 10**9
    os.utime(pkg / "steps", ns=(later, later))
    assert _built_state(source, "Lists", package="lists_pkg",
                        source_file=file)["knobs"]["task"]["value"] == "s_a s_b"


def test_an_operator_never_plans_on_graph_data_outside_the_reference():
    """With no code to plan on, an operator raises rather than editing graph data: every
    run plans on code (`code_edits.simulate_with_code`); only the reference the tests
    check the code route against plans on graph data (`core_ops.on_graph_data`)."""
    import sys as _sys

    import pytest as _pytest

    _sys.path.insert(0, str(Path(__file__).parent))
    import structure_fuzz as sf

    from refactory_dsh.nn import edits as nn_edits
    from refactory_dsh.nn.core_ops import NoCodeToPlanOn, on_graph_data

    parent = sf.Applier(sf.seeds()["fuzz_draft_review"]).seed_candidate()
    loop = {"op": "loop", "step": "draft", "judge": "agent", "text": "Is it done?"}
    with _pytest.raises(NoCodeToPlanOn):
        nn_edits.apply(loop, parent.state)
    with on_graph_data():
        on_graph = nn_edits.apply(loop, parent.state)
    by_code = apply_code_op(parent.source, parent.class_name, loop, package=parent.package)
    assert not isinstance(by_code, Refusal), by_code
    assert set(by_code.state["graph"]["nodes"]) == set(on_graph["graph"]["nodes"])


def test_a_run_runs_only_a_state_its_own_code_builds(tmp_path):
    """Before a candidate runs, its state is checked against what its code builds
    (`code_edits.require_state_from_code`): a child made by a code edit runs; the same
    child with a knob then moved as data, or a state with no code at all, is never run."""
    import copy as _copy
    import sys as _sys

    import pytest as _pytest

    _sys.path.insert(0, str(Path(__file__).parent))
    from code_candidates import knob_child

    from refactory_dsh.code_edits import StateNotFromCode
    from refactory_dsh.loop import Loop, LoopConfig
    from refactory_dsh.optim import Candidate
    from refactory_dsh.outerloop import Run

    loop = Loop("circle_packing/adaptive", LoopConfig(
        epochs=1, batch_size=1, optimizer="random", seed=3, runs_root=tmp_path / "run",
        max_evaluations=8), project=Path("."))
    loop.init()
    seed = loop.population[0]
    run = Run(_loop=loop)

    child = knob_child(seed, "budget", 2)
    run.evaluate(child)
    assert child.evaluated

    moved = knob_child(seed, "budget", 3)
    moved.state = _copy.deepcopy(moved.state)
    moved.state["knobs"]["budget"]["value"] = 4  # edited as data, not as code
    with _pytest.raises(StateNotFromCode, match="not what its code builds"):
        run.evaluate(moved)

    codeless = Candidate.from_state(_copy.deepcopy(seed.state), parent=seed.id)
    with _pytest.raises(StateNotFromCode, match="carries no source code"):
        run.evaluate(codeless)
