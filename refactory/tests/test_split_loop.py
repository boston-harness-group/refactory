"""The split_module script reproduces the loop package byte-for-byte from the
original monolithic loop.py, and rejects unmapped names."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

MAPPING = Path(__file__).resolve().parent.parent / "refactory_dsh" / "tools" / "splits" / "loop.json"
BASE_REV = "15914e84a709ec796e8844614cb57aa8af5512e3"  # the commit loop.py was split from (pinned: main no longer has loop.py)
#: The commit whose loop/ package the mapping describes (#800). The generated modules are
#: compared with the package as that commit has it, so later edits to these modules do not
#: break this record of the split.
SPLIT_REV = "0b60b82a397b912ddc8424c87244a381edea91de"
HAND_WRITTEN = {
    "__init__.py", "__main__.py",
    "analysis.py", "gating.py", "propose.py", "selection.py",
}


def _original_source() -> str:
    return subprocess.check_output(
        ["git", "show", f"{BASE_REV}:refactory/refactory_dsh/loop.py"],
        text=True,
    )


def _committed(name: str) -> str:
    return subprocess.check_output(
        ["git", "show", f"{SPLIT_REV}:refactory/refactory_dsh/loop/{name}"], text=True)


def _committed_names() -> set[str]:
    listing = subprocess.check_output(
        ["git", "ls-tree", "--name-only", SPLIT_REV, "refactory/refactory_dsh/loop/"], text=True)
    return {Path(line).name for line in listing.split() if line.endswith(".py")}


def test_split_reproduces_committed_modules(tmp_path):
    source_file = tmp_path / "loop.py"
    source_file.write_text(_original_source())
    out = tmp_path / "loop_pkg"
    out.mkdir()

    from refactory_dsh.tools.split_module import split_module

    split_module(source_file, MAPPING, out)

    generated = {f.name for f in out.glob("*.py")} - HAND_WRITTEN
    committed = _committed_names() - HAND_WRITTEN
    assert generated == committed, f"file set mismatch: {generated ^ committed}"

    for name in sorted(generated):
        expected = _committed(name)
        actual = (out / name).read_text()
        assert actual == expected, f"{name} differs"


def test_unmapped_method_fails(tmp_path):
    import ast

    source = _original_source()
    tree = ast.parse(source)
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.ClassDef) and node.name == "Loop":
            insert_line = node.end_lineno
            break
    lines = source.splitlines()
    lines.insert(insert_line, "    def _brand_new_method(self): ...")
    source_file = tmp_path / "loop.py"
    source_file.write_text("\n".join(lines))
    out = tmp_path / "loop_pkg"
    out.mkdir()

    from refactory_dsh.tools.split_module import split_module

    with pytest.raises(SystemExit, match="unmapped"):
        split_module(source_file, MAPPING, out)
