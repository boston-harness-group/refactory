"""No state-path code in the loop, optim or code_edits modules.

The code path produces candidates from source; nothing in those modules
(outside base.py's dual-path attempt, the old-path module) may call
``nn_edits.apply`` or ``apply_many``.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent / "refactory_dsh"
_SCAN = [_ROOT / "loop", _ROOT / "optim", _ROOT / "code_edits.py"]
_OLD_PATH_MODULE = _ROOT / "optim" / "base.py"

_FORBIDDEN_CALLS = re.compile(r"\bnn_edits\.apply\b|\bnn_edits\.apply_many\b")


def _python_files() -> list[Path]:
    out: list[Path] = []
    for entry in _SCAN:
        if entry.is_file():
            out.append(entry)
        elif entry.is_dir():
            out.extend(entry.rglob("*.py"))
    return sorted(p for p in out if p != _OLD_PATH_MODULE)


def _string_line_ranges(source: str) -> set[int]:
    """Line numbers that are inside a string literal (docstrings, comments)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.end_lineno is not None:
                lines.update(range(node.lineno, node.end_lineno + 1))
    return lines


def _violations(path: Path) -> list[str]:
    text = path.read_text()
    string_lines = _string_line_ranges(text)
    hits: list[str] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if lineno in string_lines:
            continue
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue
        if _FORBIDDEN_CALLS.search(line):
            hits.append(f"{path.relative_to(_ROOT.parent)}:{lineno}: {stripped.rstrip()[:120]}")
    return hits


def test_no_state_path_outside_old_path_module():
    """No call to nn_edits.apply/apply_many in loop/, optim/ (except base.py)
    or code_edits.py."""
    all_violations: list[str] = []
    for path in _python_files():
        all_violations.extend(_violations(path))
    if all_violations:
        pytest.fail("State-path code found outside old-path module (optim/base.py):\n" +
                    "\n".join(all_violations))
