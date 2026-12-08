"""Detect agent-node outputs that nothing reads.

An agent node's model call is wasted when no later node, ``score()`` or
declared port consumes what it produced.  This module records, per node,
which facts and files each node reads during a run, and after the run
checks whether every agent node's outputs were consumed.

Both runtimes (walker and spine) build the same ``RunContext``, so the
same tracking applies to both.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    from ..graph import Graph, Node

_TEMPLATE_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


def template_refs(template: str) -> set[str]:
    """The ``{{name}}`` references in a prompt template."""
    return set(_TEMPLATE_RE.findall(template))


def agent_reads(node: Node, knobs: Mapping[str, Any]) -> tuple[set[str], set[str]]:
    """The facts and files an agent node reads, determined statically.

    Facts: ``{{name}}`` references in its prompt and system-prompt templates.
    Files: its declared ``reads``.
    """
    pt = node.bound("prompt_template", knobs) if callable(getattr(node, "bound", None)) else node.prompt_template
    spt = node.bound("system_prompt_template", knobs) if callable(getattr(node, "bound", None)) else node.system_prompt_template
    fact_reads = template_refs(pt) | template_refs(spt)
    file_reads = set(node.reads)
    return fact_reads, file_reads


class ReadTracker:
    """Collects reads per node across a run."""

    def __init__(self) -> None:
        self._fact_reads: dict[str, set[str]] = {}
        self._file_reads: dict[str, set[str]] = {}

    def record_node(self, node_id: str, fact_reads: set[str],
                    file_reads: set[str]) -> None:
        self._fact_reads.setdefault(node_id, set()).update(fact_reads)
        self._file_reads.setdefault(node_id, set()).update(file_reads)

    def all_fact_reads(self) -> set[str]:
        result: set[str] = set()
        for reads in self._fact_reads.values():
            result.update(reads)
        return result

    def all_file_reads(self) -> set[str]:
        result: set[str] = set()
        for reads in self._file_reads.values():
            result.update(reads)
        return result


READS_DIR = ".refactory/reads"


def persist_reads(workdir: Path, node_id: str,
                  fact_reads: set[str], file_reads: set[str]) -> None:
    """Write a node's reads to disk so the spine can collect them post-run."""
    target = Path(workdir) / READS_DIR
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{node_id}.json").write_text(json.dumps({
        "facts": sorted(fact_reads), "files": sorted(file_reads),
    }))


def load_tracker(workdir: Path) -> ReadTracker:
    """Load all persisted reads from a run directory."""
    tracker = ReadTracker()
    reads_dir = Path(workdir) / READS_DIR
    if not reads_dir.is_dir():
        return tracker
    for entry in reads_dir.iterdir():
        if entry.suffix != ".json":
            continue
        node_id = entry.stem
        try:
            data = json.loads(entry.read_text())
        except (OSError, ValueError):
            continue
        tracker.record_node(node_id, set(data.get("facts", [])),
                            set(data.get("files", [])))
    return tracker


def find_unread_agent_outputs(
    graph: Graph,
    tracker: ReadTracker,
    *,
    knobs: Mapping[str, Any] | None = None,
    ports: Sequence[Any] = (),
    score_fact_reads: frozenset[str] = frozenset(),
) -> list[dict[str, str]]:
    """Findings for agent outputs nothing consumed.

    Returns a list of ``{"node": ..., "output": ..., "kind": "fact"|"file"}``
    dicts, one per unread output.
    """
    knobs = knobs or {}
    all_fact_reads = tracker.all_fact_reads() | score_fact_reads
    all_file_reads = tracker.all_file_reads()
    port_paths = {getattr(p, "path", None) or (p.get("path") if isinstance(p, dict) else None)
                  for p in ports}
    port_paths.discard(None)

    findings: list[dict[str, str]] = []
    for node in graph.nodes.values():
        if node.kind != "agent":
            continue
        # A model call is wasted only when nothing it produced is consumed.
        any_consumed = (
            any(f in all_fact_reads for f in node.produces)
            or any(p in all_file_reads or p in port_paths for p in node.writes)
        )
        if any_consumed:
            continue
        for fact in node.produces:
            findings.append({"node": node.id, "output": fact, "kind": "fact"})
        for path in node.writes:
            findings.append({"node": node.id, "output": path, "kind": "file"})
    return findings


def find_unproduced_fact_reads(
    graph: Graph,
    tracker: ReadTracker,
    *,
    knobs: Mapping[str, Any] | None = None,
    initial_facts: Mapping[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Findings for facts a node reads that no node produces.

    Returns a list of ``{"node": ..., "output": ..., "kind": "unproduced-read"}``
    dicts, one per unproduced fact read.
    """
    knobs = knobs or {}
    initial_facts = initial_facts or {}
    all_produced: set[str] = set()
    for node in graph.nodes.values():
        all_produced.update(node.produces)
    known = all_produced | set(knobs) | set(initial_facts)
    findings: list[dict[str, str]] = []
    for node_id, fact_reads in tracker._fact_reads.items():
        node = graph.nodes.get(node_id)
        if node is None:
            continue
        for fact in sorted(fact_reads - known):
            findings.append({"node": node_id, "output": fact, "kind": "unproduced-read"})
    return findings
