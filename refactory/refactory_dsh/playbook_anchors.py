"""Resolve a playbook anchor (``path::symbol`` or a bare path) from the source itself.

Never from the code graph: ``graph.json`` exists only after a design run builds it
(`code_graph`), and CI has none. Python symbols are found with the span finders
`changed_functions` already uses for review (exact qualname, ``Class.method``, a
top-level assignment; no inheritance followed, so an inherited method does not resolve
on the subclass). TypeScript and JavaScript names are top-level declarations. A
Markdown symbol is a heading id, made as the documentation tools make it
(`tools.gen_discovery.sections`).
"""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from refactory_dsh.changed_functions import git_show, python_spans, python_top_level_names
from refactory_dsh.playbook_items import ANCHOR_PATTERN
from refactory_dsh.tools.gen_discovery import sections

TS_SUFFIXES = (".ts", ".tsx", ".js", ".mjs", ".cjs")
_TS_DECLARATION = re.compile(
    r"^(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:abstract\s+)?(?:async\s+)?"
    r"(?:function\s*\*?|class|const|let|var|interface|type|enum)\s+([A-Za-z_$][\w$]*)",
    re.MULTILINE,
)
_EXPLICIT_ID = re.compile(r"<a\s+id=[\"']([^\"']+)")


@dataclass(frozen=True)
class Span:
    """Where an anchor resolved: 1-based inclusive lines; ``symbol`` None for a bare path."""

    path: str
    start: int
    end: int
    symbol: str | None


def parse_anchor(text: str) -> tuple[str, str | None]:
    """``(path, symbol)``; symbol None for a bare path. Raises ``ValueError`` on a bad form."""
    match = ANCHOR_PATTERN.match(text or "")
    if not match:
        raise ValueError(f"anchor {text!r} must be 'path::symbol' or 'path'")
    return match.group("path"), match.group("symbol")


def read_source(root: Path, path: str, *, rev: str | None = None) -> str | None:
    """The text of *path* in the working tree of *root*, or at commit *rev*; None if absent."""
    if rev is not None:
        return git_show(Path(root), rev, path)
    file = Path(root) / path
    if not file.is_file():
        return None
    try:
        return file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _exists_at(root: Path, path: str, rev: str) -> bool:
    try:
        probe = subprocess.run(["git", "-C", str(root), "cat-file", "-e", f"{rev}:{path}"],
                               capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return probe.returncode == 0


def python_symbols(path: str, text: str) -> list[Span]:
    found = [Span(path, start, end, name) for start, end, name in python_spans(text)]
    found += [Span(path, start, end, name) for start, end, name in python_top_level_names(text)]
    return found


def ts_symbols(path: str, text: str) -> list[Span]:
    """Top-level declarations, each spanning up to the line before the next one."""
    lines = text.count("\n") + (0 if text.endswith("\n") else 1)
    starts = [(text.count("\n", 0, match.start()) + 1, match.group(1))
              for match in _TS_DECLARATION.finditer(text)]
    spans = []
    for index, (start, name) in enumerate(starts):
        end = starts[index + 1][0] - 1 if index + 1 < len(starts) else lines
        spans.append(Span(path, start, max(start, end), name))
    return spans


def md_symbols(path: str, text: str) -> list[Span]:
    """Every heading id, spanning the section up to the next heading."""
    lines = text.count("\n") + (0 if text.endswith("\n") else 1)
    spans = []
    for item in sections(text):
        start = text.count("\n", 0, item["start"]) + 1
        end = text.count("\n", 0, item["end"]) if item["end"] < len(text) else lines
        spans.append(Span(path, start, max(start, end), item["id"]))
    return spans


def symbols(path: str, text: str) -> list[Span]:
    """The named spans of one file, by its kind; empty for a kind without symbols."""
    if path.endswith(".py"):
        return python_symbols(path, text)
    if path.endswith(TS_SUFFIXES):
        return ts_symbols(path, text)
    if path.endswith(".md"):
        return md_symbols(path, text)
    return []


def slugs(text: str) -> set[str]:
    """The heading ids (and explicit ``<a id>`` targets) a link into this Markdown can use."""
    return {item["id"] for item in sections(text)} | set(_EXPLICIT_ID.findall(text))


def resolve(root: Path, anchor: str, *, rev: str | None = None) -> Span | None:
    """Where *anchor* is in the working tree of *root* (or at commit *rev*), or None.

    A bad anchor form resolves to None, as a missing file or symbol does.
    """
    try:
        path, symbol = parse_anchor(anchor)
    except ValueError:
        return None
    if symbol is None:
        if rev is not None:
            if not _exists_at(root, path, rev):
                return None
            text = git_show(Path(root), rev, path) or ""
        else:
            target = Path(root) / path
            if target.is_dir():
                return Span(path, 1, 1, None)
            text = read_source(root, path)
            if text is None:
                return None
        return Span(path, 1, max(1, text.count("\n") + (0 if text.endswith("\n") else 1)), None)
    text = read_source(root, path, rev=rev)
    if text is None:
        return None
    for span in symbols(path, text):
        if span.symbol == symbol:
            return span
    return None
