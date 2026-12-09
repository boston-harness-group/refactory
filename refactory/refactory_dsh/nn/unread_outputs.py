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
        self._fact_misses: dict[str, set[str]] = {}

    def record_node(self, node_id: str, fact_reads: set[str],
                    file_reads: set[str], *,
                    fact_misses: set[str] | None = None) -> None:
        self._fact_reads.setdefault(node_id, set()).update(fact_reads)
        self._file_reads.setdefault(node_id, set()).update(file_reads)
        if fact_misses:
            self._fact_misses.setdefault(node_id, set()).update(fact_misses)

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
                  fact_reads: set[str], file_reads: set[str], *,
                  fact_misses: set[str] | None = None) -> None:
    """Write a node's reads to disk so the spine can collect them post-run."""
    target = Path(workdir) / READS_DIR
    target.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {"facts": sorted(fact_reads), "files": sorted(file_reads)}
    if fact_misses:
        data["misses"] = sorted(fact_misses)
    (target / f"{node_id}.json").write_text(json.dumps(data))


def load_tracker(workdir: Path, graph: "Graph | None" = None,
                 knobs: Mapping[str, Any] | None = None) -> ReadTracker:
    """Load all persisted reads from a run directory.

    When *graph* is given, agent-node reads are derived statically (from
    template refs and declared reads) rather than from disk, since the
    walker does not persist them (the spine doesn't either).  This keeps
    both runtimes' analysis in agreement.
    """
    tracker = ReadTracker()
    reads_dir = Path(workdir) / READS_DIR
    if reads_dir.is_dir():
        for entry in reads_dir.iterdir():
            if entry.suffix != ".json":
                continue
            node_id = entry.stem
            try:
                data = json.loads(entry.read_text())
            except (OSError, ValueError):
                continue
            tracker.record_node(node_id, set(data.get("facts", [])),
                                set(data.get("files", [])),
                                fact_misses=set(data.get("misses", [])))
    if graph is not None:
        _knobs = knobs or {}
        for node in graph.nodes.values():
            if node.kind == "agent" and node.id not in tracker._fact_reads:
                fr, fi = agent_reads(node, _knobs)
                tracker.record_node(node.id, fr, fi)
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

    Returns a list of dicts, one per unread output.  When ALL of a node's
    outputs are unread the finding's ``kind`` is ``"fact"`` or ``"file"``
    (a send-back).  When only SOME are unread the ``kind`` is
    ``"unread-model-output-partial"`` (a warning, never a send-back).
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
        any_consumed = (
            any(f in all_fact_reads for f in node.produces)
            or any(p in all_file_reads or p in port_paths for p in node.writes)
        )
        if any_consumed:
            for fact in node.produces:
                if fact not in all_fact_reads:
                    findings.append({"node": node.id, "output": fact,
                                     "kind": "unread-model-output-partial"})
            for path in node.writes:
                if path not in all_file_reads and path not in port_paths:
                    findings.append({"node": node.id, "output": path,
                                     "kind": "unread-model-output-partial"})
            continue
        for fact in node.produces:
            findings.append({"node": node.id, "output": fact, "kind": "fact"})
        for path in node.writes:
            findings.append({"node": node.id, "output": path, "kind": "file"})
    return findings


def collect_unread_findings(
    graph: "Graph",
    workdir: Path,
    *,
    knobs: Mapping[str, Any] | None = None,
    ports: Sequence[Any] = (),
    initial_facts: Mapping[str, Any] | None = None,
    tracker: "ReadTracker | None" = None,
) -> list[dict[str, str]]:
    """Unread-output and unproduced-read findings for one run.

    Both runtimes call this: the walker passes its in-memory *tracker*;
    the spine omits it, so one is built from persisted reads, static
    agent-template analysis, and Task graded-file declarations.
    """
    if tracker is None:
        tracker = load_tracker(workdir, graph, knobs)
        _record_task_graded_files(tracker, graph, workdir)
    return (
        find_unread_agent_outputs(graph, tracker, knobs=knobs, ports=ports)
        + find_unproduced_fact_reads(
            graph, tracker, knobs=knobs, initial_facts=initial_facts)
    )


def _record_task_graded_files(
    tracker: ReadTracker, graph: "Graph", workdir: Path,
) -> None:
    """Record Task graded files as file reads by their data node."""
    for node in graph.nodes.values():
        if node.kind != "data" or not node.task_ref:
            continue
        try:
            from refactory_dsh.task import load_task
            task = load_task(node.task_ref, workdir)
        except Exception:
            continue
        graded: set[str] = set(getattr(task, "graded_files", ()) or ())
        if hasattr(task, "_ds_graded_files"):
            graded |= set(task._ds_graded_files or ())
        if graded:
            tracker.record_node(node.id, set(), graded)


_SENDBACK_KINDS = frozenset({"fact", "file"})


def is_sendback(finding: dict[str, str]) -> bool:
    """Whether a finding should cause a send-back (vs. warning only)."""
    return finding.get("kind", "") in _SENDBACK_KINDS


def find_unproduced_fact_reads(
    graph: Graph,
    tracker: ReadTracker,
    *,
    knobs: Mapping[str, Any] | None = None,
    initial_facts: Mapping[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Findings for facts a node reads that are absent or not yet produced.

    Two cases, both warning-only:

    - ``"unproduced-read"``: nothing in the graph declares producing this
      fact — it will never appear.
    - ``"deferred-read"``: some node produces this fact, but the read
      happened before it was produced on this attempt (the ``.get()``
      returned the default).
    """
    knobs = knobs or {}
    initial_facts = initial_facts or {}
    all_produced: set[str] = set()
    for node in graph.nodes.values():
        all_produced.update(node.produces)
    exempt = set(knobs) | set(initial_facts)

    findings: list[dict[str, str]] = []
    # Case 1: nothing declares producing this fact anywhere in the graph.
    for node_id, fact_reads in tracker._fact_reads.items():
        node = graph.nodes.get(node_id)
        if node is None:
            continue
        for fact in sorted(fact_reads - all_produced - exempt):
            findings.append({
                "node": node_id, "output": fact, "kind": "unproduced-read",
                "message": f"nothing produces {fact!r} anywhere in the graph",
            })
    # Case 2: produced somewhere but missed at read time (deferred).
    for node_id, misses in tracker._fact_misses.items():
        node = graph.nodes.get(node_id)
        if node is None:
            continue
        for fact in sorted(misses - exempt):
            if fact not in all_produced:
                continue
            producers = sorted(n.id for n in graph.nodes.values() if fact in n.produces)
            findings.append({
                "node": node_id, "output": fact, "kind": "deferred-read",
                "message": f"not produced yet on this attempt (produced by {', '.join(producers)})",
            })
    return findings
