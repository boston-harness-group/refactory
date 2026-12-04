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
