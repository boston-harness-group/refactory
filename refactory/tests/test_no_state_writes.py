"""The code-route outer loop edits a harness's code, never its graph data.

No module of the loop (``loop/``, ``optim/``, ``code_edits.py``, and the SkillOpt
proposer, ``refactory_packages/skillopt/proposer.py``) may edit a state
(``nn.edits.apply`` / ``apply_many`` / ``configure``) or turn graph data back into
code to edit it (``source_for_state``, ``render_build``, ``render_declare``).

Exceptions: ``loop/edit_route.py`` (the ONE place that decides which route a run
uses) and graph-route branches in ``optim/`` and ``skillopt/`` are allowed to call
``nn_edits.apply`` — that is the graph route's apply path.
"""
from __future__ import annotations

import ast
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent / "refactory_dsh"
_PACKAGES = _ROOT.parent / "refactory_packages"
#: The SkillOpt proposer plans its routing, no-op and duplicate checks on the code too.
_SCAN = [_ROOT / "loop", _ROOT / "optim", _ROOT / "code_edits.py",
         _PACKAGES / "skillopt" / "proposer.py"]
#: Files allowed to call nn_edits.apply/apply_many/configure for the graph route.
_GRAPH_ROUTE_ALLOWED = {
    _ROOT / "loop" / "edit_route.py",
    _ROOT / "loop" / "resume.py",
    _ROOT / "optim" / "refusals.py",
    _ROOT / "optim" / "repair.py",
    _ROOT / "optim" / "edit_count.py",
    _ROOT / "optim" / "integrity.py",
    _ROOT / "optim" / "request" / "composition.py",
    _ROOT / "optim" / "request" / "items.py",
    _PACKAGES / "skillopt" / "proposer.py",
}

#: (module alias or None for a bare name, attribute/function name)
_FORBIDDEN_ATTRS = {("nn_edits", "apply"), ("nn_edits", "apply_many"),
                    ("nn_edits", "configure"), ("edits", "apply"),
                    ("edits", "apply_many"), ("edits", "configure")}
_FORBIDDEN_NAMES = {"source_for_state", "render_build", "render_declare"}


def _files() -> list[Path]:
    out: list[Path] = []
    for entry in _SCAN:
        out.extend([entry] if entry.is_file() else entry.rglob("*.py"))
    return sorted(out)


def _violations(path: Path) -> list[str]:
    tree = ast.parse(path.read_text())
    is_graph_allowed = path.resolve() in {p.resolve() for p in _GRAPH_ROUTE_ALLOWED}
    hits = []
    for node in ast.walk(tree):
        bad = None
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if (node.value.id, node.attr) in _FORBIDDEN_ATTRS or node.attr in _FORBIDDEN_NAMES:
                if is_graph_allowed and node.attr in ("apply", "apply_many", "configure"):
                    continue
                bad = f"{node.value.id}.{node.attr}"
        elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            bad = node.id
        elif isinstance(node, ast.ImportFrom):
            names = {a.name for a in node.names}
            if names & _FORBIDDEN_NAMES or (
                    (node.module or "").endswith("edits") and names & {"apply", "apply_many",
                                                                       "configure"}):
                if is_graph_allowed and not (names & _FORBIDDEN_NAMES):
                    continue
                bad = f"import {sorted(names)} from {node.module}"
        elif isinstance(node, ast.FunctionDef) and node.name in _FORBIDDEN_NAMES:
            bad = f"def {node.name}"
        if bad:
            hits.append(f"{path.relative_to(_ROOT.parent)}:{node.lineno}: {bad}")
    return hits


def test_the_loop_never_edits_graph_data():
    found = [hit for path in _files() for hit in _violations(path)]
    assert not found, "graph-data editing in the outer loop:\n" + "\n".join(found)
