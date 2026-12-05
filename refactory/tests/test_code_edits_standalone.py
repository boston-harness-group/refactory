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
