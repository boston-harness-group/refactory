"""Run one code step a change adds, alone, on what reached its place in the parent's run.

The agentic proposer's workspace has a command for it (`agentic_workspace.RUN_STEP`): a
step the session added is run on each named training item's files and facts as they
were at the step's place in the parent's own train run, in the sandbox a real run uses
(`snippet.execute`), with a real run's result rules (`snippet.checked_result`,
`snippet.checked_verdict`). The rest of the pipeline does not run, and nothing is scored.

A sealed step runs as a run runs it (`snippet.sealed_execute`: the Task's interpreter
and commands, or the package's own libraries, the run's limits), in a pass folder made
for that one run (`_fresh_pass`), never in the parent's: each file it declares to read
is laid there as it was at the step's place, text or not, and each file it declares to
write is collected there. The seal finds the Task from the pass's marker and the
package's environment from the run's record of it, so both are copied from the
parent's run.

**Where the inputs come from.** A train run under a proposer that works in a workspace
keeps what every step read and wrote on each item as it ran (`items.STEP_SNAPSHOTS`,
kept by the walker; `Loop._evaluate` asks for them): ``before/`` the step's declared
reads and the facts it reads, ``after/`` its declared writes and the facts it produced.
The item's folder itself holds each file only as the run left it, which a later step
may have rewritten, and keeps no facts of the item. So each file or fact the added step
reads is taken, in this order (`state_at`):

1. from the nearest step before it, along the one way into its place: what that step
   left (it writes the name) or what it found (it reads the name and does not write it);
2. from the item's folder as the run left it, when no later step of the pass writes the
   file; for a fact, from the one earlier step that produces it;
3. from what the one step right after its place found, when that step reads the name
   and everything it gets comes through this place.

Anything else is **unknown** for that item, and said so with the reason: a name made by
another step the session added (the parent's run has none), a file a later step
rewrites with no copy kept from this place, a fact no snapshot holds, an item whose run
never reached the place or kept no snapshots (a run on the spine, a run made before
they were kept). A later file is never used in its place.

**What the session changed.** The parent's run says nothing of a step the session
changed (its node, a knob it reads, or what runs before it), nor of a step that reads
what such a step makes (`changed`): what those make is unknown at any place after
them, and so is a name a removed step made. A place on a gate's way is run for an item
only when the parent's run of the item went that way: when it went another, the item
is not run and the reply says so; when a gate before the place is itself such a step,
or the run does not say which way the item went, the item is unknown (`way`). Where a
step was visited more than once (a loop), the visit shown is the last and is named.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

#: The most items one call runs the step on.
MAX_ITEMS = 8


class StepRunRefused(ValueError):
    """The step cannot be run here at all; the message says why."""


class Unknown(Exception):
    """What reached the step's place cannot be known for an item; the message says why."""


def _sources(graph: Any, node_id: str, body: set[str]) -> list[str]:
    """The steps of the pass that hand on to ``node_id``: its in-edges, and a fork that
    names it."""
    found = {edge.source for edge in graph.in_edges(node_id)}
    found |= {other.id for other in graph.nodes.values()
              if other.kind == "fork" and node_id in other.targets}
    return sorted(found & body)


def _targets(graph: Any, node_id: str, body: set[str]) -> list[str]:
    node = graph.nodes[node_id]
    found = {edge.target for edge in graph.out_edges(node_id)}
    found |= set(node.targets if node.kind == "fork" else ())
    return sorted(found & body)


def _all(graph: Any, node_id: str, body: set[str], step: Any) -> set[str]:
    """Every step reached from ``node_id`` by ``step`` (`_sources` or `_targets`)."""
    seen: set[str] = set()
    stack = list(step(graph, node_id, body))
    while stack:
        current = stack.pop()
        if current not in seen:
            seen.add(current)
            stack.extend(step(graph, current, body))
    return seen


def _from(graph: Any, start: str, body: set[str], *, without: str) -> set[str]:
    """Every step reached from ``start`` (itself included) on ways that avoid ``without``."""
    if not start or start == without:
        return set()
    seen, stack = {start}, [start]
    while stack:
        for target in _targets(graph, stack.pop(), body):
            if target != without and target not in seen:
                seen.add(target)
                stack.append(target)
    return seen


def _snapshot(folder: Path, node_id: str) -> Path | None:
    from .trial_audit import _snapshot as whole

    return whole(node_id, folder)


def _held(snapshot: Path, side: str, name: str, fact: bool) -> tuple[bool, Any]:
    """Whether a snapshot's ``side`` holds ``name``, and the fact's value or the file's path."""
    if not fact:
        return (snapshot / side / name).exists(), snapshot / side / name
    try:
        facts = json.loads((snapshot / f"{side}_facts.json").read_text())
    except (OSError, ValueError):
        facts = {}
    facts = facts if isinstance(facts, dict) else {}
    return name in facts, facts.get(name)


def _visits(snapshot: Path) -> str:
    """Which visit of its step a snapshot holds, said when there was more than one."""
    from refactory_dsh.items import STEP_VISITS

    try:
        count = int((snapshot / STEP_VISITS).read_text())
    except (OSError, ValueError):
        return ""
    return f" (visit {count} of {count})" if count > 1 else ""


def _needs(node: Any, knobs: Mapping[str, Any]) -> set[str] | None:
    """The files and facts a step is given: what it declares to read and what its
    templates name. None for a step that may open any file of the item's folder
    whatever it declares: an agent with tools, and an op or a gate that calls code of
    the package. A code step gets what it declares and no more (unsealed: ``inp``
    alone; sealed: its declared reads laid in a folder of its own)."""
    from refactory_dsh import snippet
    from refactory_dsh.nn.validate import template_names

    if node.kind == "agent" and node.tool_policy not in ("none", "refused"):
        return None
    if ((node.kind == "op" or (node.kind == "gate" and getattr(node, "evaluator", "")))
            and not snippet.is_code_node(node)):
        return None
    names = {*node.reads, *node.inputs}
    for field in ("prompt_template", "system_prompt_template"):
        try:
            text = node.bound(field, knobs) if node.bound_knob(field) else getattr(node, field, "")
        except Exception:  # noqa: BLE001 - a binding that cannot be read: any name
            return None
        names |= template_names(str(text or ""))
    return names


def changed(parent_state: Mapping[str, Any], state: Mapping[str, Any], graph: Any,
            body: set[str]) -> tuple[set[str], set[str]]:
    """``(steps, names)`` the parent's run says nothing of. Steps: each one the session
    added or changed (its node, the value of a knob it reads, or the parent steps that
    run before it), and each one given a file or fact such a step before it makes.
    Names: what a step the session removed made."""
    from refactory_dsh.nn.graph import Graph

    old_nodes = dict((parent_state.get("graph") or {}).get("nodes") or {})
    new_nodes = dict((state.get("graph") or {}).get("nodes") or {})
    old_graph = Graph.from_state(dict(parent_state.get("graph") or {}))
    old_body = next((old_graph.data_body(data.id) for data in old_graph.nodes.values()
                     if data.kind == "data" and old_graph.data_body(data.id) & body), set())

    def value(of: Mapping[str, Any], name: str) -> Any:
        return ((of.get("knobs") or {}).get(name) or {}).get("value")

    before = {n: _all(graph, n, body, _sources) for n in body}
    # A way back that a new step opens (a new gate's reloop) changes no first visit.
    entry = next((d.subgraph_entry for d in graph.nodes.values()
                  if d.kind == "data" and graph.data_body(d.id) == body), "")
    back = {(x, t) for x in body - set(old_nodes) for t in _targets(graph, x, body)
            if t == x or x not in _from(graph, entry, body, without=t)}

    def handed_by(n: str) -> set[str]:
        """The parent steps that hand on to ``n``, new steps between them looked through."""
        found, seen, stack = set(), {n}, [n]
        while stack:
            at = stack.pop()
            for source in _sources(graph, at, body):
                if (source, at) in back:
                    continue
                if source in old_nodes:
                    found.add(source)
                elif source not in seen:
                    seen.add(source)
                    stack.append(source)
        return found

    knobs = {name: value(state, name) for name in (state.get("knobs") or {})}
    bad = set()
    for n in body:
        node = graph.nodes[n]
        # A step whose prompt quotes a knob's text reads that knob too.
        if (n not in old_nodes or old_nodes[n] != new_nodes.get(n)
                or any(value(parent_state, k) != value(state, k)
                       for k in (*node.knobs, *node.quoted_knobs(knobs)))
                or handed_by(n) != set(_sources(old_graph, n, old_body))):
            bad.add(n)
    needs = {n: _needs(graph.nodes[n], knobs) for n in body}
    # What a removed step made is not what the steps that came after it get now.
    for removed in set(old_nodes) - set(new_nodes):
        made = {*(old_nodes[removed].get("writes") or ()),
                *(old_nodes[removed].get("produces") or ())}
        for n in (_all(old_graph, removed, old_body, _targets) & body) - bad:
            if made and (needs[n] is None or needs[n] & made):
                bad.add(n)
    grown = True
    while grown:
        grown = False
        for n in body - bad:
            made = {name for m in before[n] & bad - {n}
                    for name in (*graph.nodes[m].writes, *graph.nodes[m].produces)}
            if made and (needs[n] is None or needs[n] & made):
                bad.add(n)
                grown = True
    gone = {name for n, node in old_nodes.items() if n not in new_nodes
            for name in (*(node.get("writes") or ()), *(node.get("produces") or ()))}
    return bad, gone


def way(parent_state: Mapping[str, Any], graph: Any, parent_ids: set[str], body: set[str],
        step: str, folder: Path, bad: set[str]) -> tuple[str, str]:
    """Whether the parent's run of the item in ``folder`` went the way ``step`` is on:
    ``("", "")`` when it did or no gate decides it, ``("no", why)`` when it went another
    way, ``("unknown", why)`` when the run does not say or a gate before the place is
    one the parent's run says nothing of (``bad``)."""
    from refactory_dsh.nn.graph import Graph

    gates = sorted(n for n in _all(graph, step, body, _sources) - {step}
                   if graph.nodes[n].kind == "gate" and n in bad)
    if gates:
        return "unknown", (f"which way the item goes is not known: the gate {gates[0]!r} "
                           "before this place is new or changed, or is given what a new or "
                           "changed step makes")
    at, seen = step, {step}
    while True:  # back through the session's own steps to the parent step that hands on
        edges = [e for e in graph.in_edges(at) if e.source in body]
        if len(edges) != 1 or len(_sources(graph, at, body)) != 1 or edges[0].source in seen:
            return "", ""
        edge = edges[0]
        if edge.source in parent_ids:
            break
        at = edge.source
        seen.add(at)
    gate = graph.nodes[edge.source]
    if gate.kind != "gate" or not edge.condition:
        return "", ""
    old = Graph.from_state(dict(parent_state.get("graph") or {}))
    old_body = next((old.data_body(d.id) for d in old.nodes.values()
                     if d.kind == "data" and gate.id in old.data_body(d.id)), set())
    took = [e.target for e in old.out_edges(gate.id) if e.condition == edge.condition]
    if (len(took) == 1 and took[0] in old_body and _sources(old, took[0], old_body) == [gate.id]
            and _snapshot(folder, gate.id) is not None):
        if _snapshot(folder, took[0]) is not None:
            return "", ""
        return "no", (f"the item did not go this way: {gate.id!r} did not answer "
                      f"{edge.condition!r} for it in the parent's run")
    return "unknown", (f"the parent's run does not say whether {gate.id!r} answered "
                       f"{edge.condition!r} for this item")


def kept_records(folder: Path) -> bool:
    """Whether the parent's run kept what its steps read and wrote on the item in
    ``folder`` (`items.STEP_SNAPSHOTS`): it does under a proposer that works in a
    workspace, on the walker. A run on the spine, one made before they were kept, and
    a train part reused from another run's results keep none."""
    from refactory_dsh.items import STEP_SNAPSHOTS

    return (Path(folder) / STEP_SNAPSHOTS).is_dir()


def reached(graph: Any, parent_ids: set[str], body: set[str], step: str, folder: Path) -> bool:
    """Whether the parent's run of the item in ``folder`` got to ``step``'s place and
    kept what its steps did: the pass starts there, or a parent step right before it
    (other added steps looked through) left a snapshot."""
    seen, stack = {step}, [step]
    while stack:
        sources = _sources(graph, stack.pop(), body)
        if not sources:
            return True
        for source in sources:
            if source in seen:
                continue
            seen.add(source)
            if source not in parent_ids or graph.nodes[source].kind in ("fork", "join"):
                stack.append(source)  # a new step, or a barrier: neither keeps a snapshot
            elif _snapshot(folder, source) is not None:
                return True
    return False


def state_at(graph: Any, parent_ids: set[str], body: set[str], step: str, folder: Path,
             name: str, *, fact: bool = False, bad: set[str] = frozenset(),
             gone: set[str] = frozenset()) -> tuple[bool, Any, str]:
    """The file or fact ``name`` as it was at ``step``'s place in the parent's run of
    the item in ``folder``: ``(present, the fact's value or the file's path, where it
    was taken from)``. Raises `Unknown` when the run does not say (module docstring)."""
    nodes = graph.nodes
    what = "fact" if fact else "file"

    def makes(node_id: str) -> bool:
        return name in (nodes[node_id].produces if fact else nodes[node_id].writes)

    def takes(node_id: str) -> bool:
        return name in (nodes[node_id].inputs if fact else nodes[node_id].reads)

    before = _all(graph, step, body, _sources) - {step}
    new = sorted(n for n in before if n not in parent_ids and makes(n))
    if new:
        raise Unknown(f"the {what} {name!r} is made by {new[0]!r}, a step this session "
                      "added, and the parent's run has no such step")
    other = sorted(n for n in before if n in bad and makes(n))
    if other:
        raise Unknown(f"the {what} {name!r} is made by {other[0]!r}, which this session "
                      "changed, or which runs after or is given what a new or changed step "
                      "makes: the parent's run does not say what it makes now")
    # Back along the one way in: each step there ran right before this place.
    at, seen = step, {step}
    while True:
        sources = _sources(graph, at, body)
        if len(sources) != 1 or sources[0] in seen:
            break
        at = sources[0]
        seen.add(at)
        if at not in parent_ids:
            continue  # an added step that does not make it: what reached it reaches here
        snapshot = _snapshot(folder, at)
        if snapshot is None:
            break
        if makes(at):
            return (*_held(snapshot, "after", name, fact),
                    f"as {at!r} left it{_visits(snapshot)}")
        if name in gone:
            continue  # what a later step found may be the removed step's
        if takes(at):
            return (*_held(snapshot, "before", name, fact),
                    f"as {at!r} found it{_visits(snapshot)}")
    if name in gone:
        raise Unknown(f"the {what} {name!r} was made by a step this session removed, and "
                      "no step right before this place makes it")
    later = sorted(n for n in _all(graph, step, body, _targets) - {step}
                   if n in parent_ids and makes(n))
    if not later and not fact:
        return (folder / name).exists(), folder / name, "as the parent's run left it"
    if not later:
        makers = sorted(n for n in before if n in parent_ids and makes(n))
        snapshot = _snapshot(folder, makers[0]) if len(makers) == 1 else None
        if snapshot is not None:
            return (*_held(snapshot, "after", name, fact),
                    f"as {makers[0]!r} left it{_visits(snapshot)}")
        raise Unknown(f"the fact {name!r}: the parent's run kept no record of it for this "
                      "item at this place")
    after = _targets(graph, step, body)
    if (len(after) == 1 and after[0] in parent_ids and takes(after[0])
            and _sources(graph, after[0], body) == [step]):
        snapshot = _snapshot(folder, after[0])
        if snapshot is not None:
            return (*_held(snapshot, "before", name, fact),
                    f"as {after[0]!r}, the step after this place, found it"
                    f"{_visits(snapshot)}")
    raise Unknown(f"the {what} {name!r} is written later in the pass by "
                  f"{', '.join(repr(n) for n in later)}, and the parent's run kept no copy "
                  "of it from this place")


def inputs_at(graph: Any, parent_ids: set[str], body: set[str], step: str, folder: Path,
              *, bad: set[str] = frozenset(), gone: set[str] = frozenset(),
              parent_state: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """What ``step``'s code would get on the item in ``folder`` (``inp``: ``files`` and
    ``facts``, as `snippet._input` builds them), with where each was taken from
    (``sources``) and the names that were not there (``absent``); or ``unknown``, the
    reasons its place's state cannot be known for the item."""
    node = graph.nodes[step]
    if parent_state is not None:
        went, why = way(parent_state, graph, parent_ids, body, step, folder, set(bad))
        if went:
            return {"not_this_way" if went == "no" else "unknown": [why]}
    if not kept_records(folder):
        return {"unknown": ["the parent's run kept no record of what its steps read and "
                            "wrote on this item"]}
    if not reached(graph, parent_ids, body, step, folder):
        return {"unknown": ["the parent's run of this item did not get to this place"]}
    inp: dict[str, dict[str, Any]] = {"files": {}, "facts": {}}
    paths: dict[str, Path] = {}
    sources: dict[str, str] = {}
    absent: list[str] = []
    unknown: list[str] = []
    for name, fact in [*((n, False) for n in node.reads), *((n, True) for n in node.inputs)]:
        try:
            present, value, where = state_at(graph, parent_ids, body, step, folder, name,
                                             fact=fact, bad=bad, gone=gone)
        except Unknown as exc:
            unknown.append(str(exc))
            continue
        sources[name] = where
        if not present:
            absent.append(name)
        elif fact:
            inp["facts"][name] = value
        else:
            paths[name] = Path(value)
            try:  # a file that is not text is not in ``inp``, as in a run
                inp["files"][name] = Path(value).read_text()
            except (UnicodeDecodeError, IsADirectoryError):
                sources[name] = (f"{where} (not text: not in inp, as in a run; a sealed "
                                 "step opens it by name)")
            except OSError:
                del paths[name]
                absent.append(name)
    if unknown:
        return {"unknown": unknown}
    return {"inp": inp, "sources": sources, "absent": absent, "paths": paths}


def _fresh_pass(work: Path, folder: Path, paths: Mapping[str, Path]) -> Path:
    """A new pass folder under ``work`` for one sealed run of a step on the item whose
    parent pass is ``folder``: marked as that pass is (its Task, so the seal finds the
    Task's tool environment as in a run), beside a copy of the run's record of its
    package's environment, and holding each file in ``paths`` (name to where its bytes
    at the step's place are kept), text or not. Nothing of ``folder`` is written."""
    from refactory_dsh.items import PASS_MARKER
    from refactory_dsh.package_env import RUN_RECORD

    fresh = work / "passes" / folder.parent.name / folder.name
    fresh.mkdir(parents=True)
    marker = folder / PASS_MARKER
    if marker.is_file():
        (fresh / PASS_MARKER).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(marker, fresh / PASS_MARKER)
    record = next((above / RUN_RECORD for above in folder.resolve().parents
                   if (above / RUN_RECORD).is_file()), None)
    if record is not None and not (work / RUN_RECORD).exists():
        (work / RUN_RECORD).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(record, work / RUN_RECORD)
    for name, source in paths.items():
        target = fresh / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if Path(source).is_dir():
            shutil.copytree(source, target)
        else:
            shutil.copyfile(source, target)
    return fresh


def _sealed(node: Any, spec: Mapping[str, Any], inp: Any, fresh: Path,
            until: float | None = None) -> Any:
    """``main(inp)`` of a sealed step, run as a run runs it (`snippet._execute_code`):
    `snippet.sealed_execute` in the pass ``fresh``, its declared reads staged from
    there, its declared writes collected there."""
    from refactory_dsh import snippet

    reads = dict((node.renames or {}).get("reads") or {})
    files = dict((spec.get("renames") or {}).get("files") or {})
    wall = float(snippet.SEALED_WALL_S)
    if until is not None:  # a run's own limit, and no longer than the session lasts
        wall = max(1.0, min(wall, until - time.monotonic()))
    return snippet.sealed_execute(spec["code"], inp, workdir=fresh, node_id=node.id,
                                  reads=list(node.reads), writes=list(node.writes),
                                  read_renames=reads or None, write_renames=files or None,
                                  timeout_s=wall)


def run_step(parent_state: Mapping[str, Any], state: Mapping[str, Any], step: str,
             folders: Mapping[str, Path], items: Sequence[str],
             sandbox: tuple[bool, str] | None = None,
             work: Path | None = None, until: float | None = None) -> list[dict[str, Any]]:
    """Run the added code step ``step`` of ``state`` on each of ``items`` (``folders``:
    item id to its folder in the parent's train run): per item ``{"item", "inputs",
    "sources", "absent"}`` and ``returned`` (an op's ``facts`` and ``files``, a gate's
    ``verdict`` and ``reason``) or ``error``; or ``{"item", "unknown": [reasons]}``.
    A sealed step runs in a new pass folder under ``work`` per item; ``written`` names
    each file it left on disk there and its path (the caller removes ``work``).
    ``until`` (``time.monotonic()``) is when the session ends: an item whose turn comes
    after it is not run (``stopped``), and a sealed step is stopped at it.
    Raises `StepRunRefused` when the step is not one this runs (module docstring)."""
    from refactory_dsh import snippet
    from refactory_dsh.nn.graph import Graph

    graph = Graph.from_state(dict(state.get("graph") or {}))
    parent_ids = set(((parent_state.get("graph") or {}).get("nodes") or {}))
    added = sorted(n for n in graph.nodes if n not in parent_ids)
    node = graph.nodes.get(step)
    if node is None or step in parent_ids:
        raise StepRunRefused(
            f"{step!r} is not a step your edits added"
            + (f"; they added: {', '.join(added)}" if added else "; they added none"))
    if not snippet.is_code_node(node):
        raise StepRunRefused(f"{step!r} is {'an agent step' if node.kind == 'agent' else f'a {node.kind} step'}, "
                             "and this command runs code steps and code gates only; a try "
                             "runs the others")
    body = next((graph.data_body(data.id) for data in graph.nodes.values()
                 if data.kind == "data" and step in graph.data_body(data.id)), None)
    if body is None:
        raise StepRunRefused(f"{step!r} does not run once per item (it is outside the "
                             "pipeline's per-item pass), and this command runs a step on "
                             "items")
    sealed = bool(node.sealed_script)
    if sealed:
        from refactory_dsh import seal

        ok, why = seal.available()
        if not ok or work is None:
            raise StepRunRefused(f"{step!r} is a sealed step, and this machine cannot seal "
                                 f"one ({why or 'no folder to run it in'})")
    else:
        ok, why = sandbox if sandbox is not None else snippet.available()
        if not ok:
            raise StepRunRefused(f"this machine has no sandbox for code steps ({why})")
    bad, gone = changed(parent_state, state, graph, body)
    values = {name: (entry or {}).get("value") for name, entry in (state.get("knobs") or {}).items()}
    spec = snippet.spec(node, [e.condition for e in graph.out_edges(step)], values)
    results = []
    for item in items:
        if until is not None and time.monotonic() >= until:
            results.append({"item": item, "stopped": "the session's time ended before this "
                                                     "item's turn"})
            continue
        folder = folders.get(item)
        if folder is None or not Path(folder).is_dir():
            results.append({"item": item, "unknown": ["the parent's run kept no folder of "
                                                      "this item"]})
            continue
        found = inputs_at(graph, parent_ids, body, step, Path(folder), bad=bad, gone=gone,
                          parent_state=parent_state)
        if "unknown" in found or "not_this_way" in found:
            results.append({"item": item, **found})
            continue
        row = {"item": item, "inputs": found["inp"], "sources": found["sources"],
               "absent": found["absent"]}
        try:
            if sealed:
                fresh = _fresh_pass(Path(work), Path(folder), found["paths"])
                result = _sealed(node, spec, found["inp"], fresh, until)
                if isinstance(result, dict):
                    row["written"] = {name: fresh / name
                                      for name in result.pop("_sealed_files", ())}
            else:
                result = snippet.execute(spec["code"], found["inp"],
                                         hide=(str(folder), os.getcwd()))
            if node.kind == "gate":
                verdict, reason = snippet.checked_verdict(step, result, spec)
                row["returned"] = {"verdict": verdict, "reason": reason}
            else:
                result = snippet._renamed_result(result, spec.get("renames") or {})  # noqa: SLF001
                facts, files = snippet.checked_result(step, result, node.writes, node.produces)
                missing = [name for name in node.writes
                           if name not in files and name not in row.get("written", {})]
                if sealed and missing:  # as `snippet.run` refuses it
                    raise snippet.SnippetError(
                        f"sealed script {step!r}: declared write {missing[0]!r} was not "
                        "produced (not on disk and not in the return value)")
                row["returned"] = {"facts": facts, "files": files}
        except Exception as exc:  # noqa: BLE001 - what the step did on this item, as it is
            row["error"] = f"{type(exc).__name__}: {exc}"[:3000]
        results.append(row)
    return results
