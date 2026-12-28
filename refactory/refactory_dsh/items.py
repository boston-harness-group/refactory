"""The per-item half of a data node, from the command line.

    python -m refactory_dsh.items list  --node <id>
    python -m refactory_dsh.items begin --node <id> --index <n>
    python -m refactory_dsh.items end   --node <id> --index <n>
    python -m refactory_dsh.items prepare --node <id> --requested <n> [--fallback <reason>]
    python -m refactory_dsh.items finish  --node <id> [--partial]

``prepare`` and ``finish`` bracket a pass whose items run concurrently (a data node's
``parallelism`` > 1): ``prepare`` resets the node once, before any item begins, or
records why the items run one at a time; ``begin --concurrent`` and ``end
--concurrent`` then leave the reset and the all-failed rule to them, and ``finish``
puts ``item_scores`` in item order and applies the all-failed rule once.

The walking executor runs a data node's whole loop in one process, because it owns
the graph. DSH does not: the subgraph a data node iterates can contain agent nodes,
so the pass has to be driven from outside the graph by the runtime that owns the
model. That splits the loop into three commands, one per fact the runtime cannot
know on its own:

- ``list`` — how many items the selection holds, so the runtime knows how often to
  walk the subgraph. An empty selection is a fact, reported as zero, not an error.
- ``begin`` — materialise one item as ``current_item.json`` and give the Task its
  ``setup`` hook, before the pass reads anything.
- ``end`` — ask the Task's ``verify`` hook what the pass was worth, and fold the
  score into the run's facts.

Both runtimes load items through :func:`refactory_dsh.nn.executor.load_items`, so a
mode means the same thing on either one, including which part of the items the run
directory names. The declarations the IR cannot carry (the node's ``task_ref``,
``source_path``, ``source_format``, ``inline_items`` and ``limit``) travel in the run
directory's declarations file, written by the lowering.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import sys
import time
import warnings
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from datetime import datetime
from typing import Any, Mapping, Sequence

from refactory_dsh import objective
from refactory_dsh.feedback import FIRST_ATTEMPT_WRONG, clear_told_wrong, told_wrong
from refactory_dsh.paths import project_root, project_for_nodes
from refactory_dsh.nn import Node
from refactory_dsh.nn.executor import CURRENT_ITEM, ITEMS_OVERRIDE, load_items
from refactory_dsh.task import Task, TaskError, VerifyResult, instance_of, load_task, record_metadata

#: The working directory a node command runs in, when the runtime says so.
WORKDIR_ENV = "REFACTORY_WORKDIR"

#: Where the facts a run produced are collected. The runner writes this per node;
#: the item loop appends to it, so a dataset mode's `item_scores` reaches the same
#: file on either runtime.
FACTS = "facts.json"

#: The fact a data node's per-item verdicts are collected under.
SCORES_FACT = "item_scores"


def _scores_key(node: "Node", workdir: "Path") -> str | None:
    """The actual fact key for item_scores, respecting renames.

    Returns the renamed key when the data node's declarations carry a
    fact_rename for ``item_scores``, the bare key when ``item_scores``
    is in produces directly, or ``None`` when neither applies.
    """
    if SCORES_FACT in node.produces:
        return SCORES_FACT
    try:
        decl = _declarations(workdir).get(node.id)
        renames = decl.get("fact_renames") if isinstance(decl, dict) else None
        if isinstance(renames, dict):
            renamed = renames.get(SCORES_FACT)
            if renamed and renamed in node.produces:
                return renamed
    except Exception:
        pass
    return None


def score_component_tasks(
    node: "Node",
    pass_dir: "Path",
    item: dict[str, Any],
) -> dict[str, Any]:
    """Score one item with each component task from the fused node's provenance.

    Returns ``{component_name: verdict_dict}`` for components whose task
    produced a verdict, where verdict_dict is ``{"id", "passed", "score"}``.
    """
    comp_refs = (node.provenance or {}).get("component_task_refs")
    if not comp_refs:
        return {}
    from refactory_dsh.task import load_task

    item_id = str(item.get("id", ""))
    instance = instance_of(item)
    results: dict[str, Any] = {}
    for comp_name, comp_ref in comp_refs.items():
        comp_ws = pass_dir / comp_name
        if not comp_ws.is_dir():
            continue
        try:
            comp_task = load_task(comp_ref)
            verdict = comp_task.verify(instance, comp_ws)
        except Exception:
            continue
        if verdict is not None:
            results[comp_name] = {"id": item_id, **objective.graded(comp_task, verdict)}
    return results

#: The declaration key the data node's own fields travel under.
DATA_KEY = "data"

#: The key an override uses to mean "every data node of this run".
ANY_NODE = "*"

#: Sidecar file for per-item exchanges within a data-node pass.
#: Written by agent execution (walker or spine commands), read by ``command_end``.
EXCHANGES_SIDECAR = ".refactory/item_exchanges.json"


# ── pass isolation utilities ─────────────────────────────────────────────

#: The longest item-id stem a pass directory name keeps, in UTF-8 bytes. A file
#: name may hold 255 bytes; the stem leaves room for the hash and the index.
_MAX_ID_BYTES = 200

#: Written into every pass directory by :func:`prepare_pass_dir`: it marks the
#: directory as a pass, so a write through one of its read-through links is
#: detached first (:func:`detach_read_through`), on either runtime.
PASS_MARKER = ".refactory/pass.json"


def run_roots(workdir: Path) -> list[str]:
    """The run an item's pass belongs to and, above it, the outer loop's root (every
    candidate's records): what neither model code nor a sealed step may see. A concurrent
    pass works through an alias (``.refactory/live/<node>/<item>``), so the pass is
    resolved first; outside a pass, the directory itself."""
    from refactory_dsh.history import JOURNAL, RUN_FILE

    real = Path(workdir).resolve()
    # ``<run>/passes/<node>/<item>``, else the directory itself; a pass nested in an outer
    # pass climbs on to the run the outermost pass belongs to.
    run = real
    while (run / PASS_MARKER).exists() and len(run.parents) > 2:
        run = run.parents[2]
    roots = [str(run)]
    for parent in run.parents:
        if (parent / RUN_FILE).exists() or (parent / JOURNAL).exists():
            roots.append(str(parent))
    return roots
#: When an item's pass started (seconds since the epoch), stamped once as the pass is
#: prepared, on both runtimes (`prepare_pass_dir`): its record's ``duration_s`` is
#: measured from it (`make_item_record`).
ITEM_STARTED = ".refactory/item_started"

#: The record of a finished item, beside its ``.done`` marker. A resumed walker
#: reads the scores of the items it skips from here.
PASS_RECORD = ".item_record.json"

#: The run's per-item records, as an evaluator collects them.
RECORDS_FILE = "item_records.json"

#: The files the runtime's grading writes: the run's facts (the graded records among
#: them), each finished item's record and its marker, and the collected records. They
#: are grader-derived wherever they are (`nn.validate.grader_derived`).
GRADER_FILES = (FACTS, PASS_RECORD, RECORDS_FILE, ".done")

#: Run-level files every pass reads through, whatever the subgraph declares:
#: the node declarations, the part/seed and item overrides, the person's
#: steering, the run configuration (steering opt-out, pins, driver profile) and
#: the run's worktree record. Links, so a note steered mid-pass is seen live;
#: read-only from a pass, as every read-through is.
PASS_INFRA = (
    ".refactory/declarations.json", "subset.json", "items.json",
    "intent-ledger.md", ".refactory/run-config.json", ".refactory/worktree.json",
)


def sanitize_item_id(item_id: str) -> str:
    """Make an item id safe for use as a directory name.

    Replaces ``/``, ``:``, ``\\``, and ``\\0`` with ``_`` and bounds the stem to
    ``_MAX_ID_BYTES`` bytes.  When either changed the id, a 6-character hex
    digest of the original id is appended for uniqueness.
    """
    sanitized = item_id.replace("/", "_").replace(":", "_").replace("\\", "_").replace("\0", "_")
    encoded = sanitized.encode()
    if len(encoded) > _MAX_ID_BYTES:
        sanitized = encoded[:_MAX_ID_BYTES].decode("utf-8", "ignore")
    if sanitized != item_id:
        suffix = hashlib.sha256(item_id.encode()).hexdigest()[:6]
        sanitized = f"{sanitized}_{suffix}"
    return sanitized


def pass_dir_of(run_dir: Path, node_id: str, item_id: str, index: int) -> Path:
    """Where item *index* of data node *node_id* runs: ``passes/<node>/<id>_<index>``."""
    return Path(run_dir) / "passes" / node_id / f"{sanitize_item_id(item_id)}_{index}"


def pass_read_through(
    declared: dict[str, tuple[tuple[str, ...] | list[str], tuple[str, ...] | list[str]]],
    body: set[str] | list[str] | tuple[str, ...],
    data_writes: tuple[str, ...] | list[str] = (),
) -> tuple[str, ...]:
    """The run-level files a pass reads through: everything its own nodes read.

    *declared* maps node ids to ``(reads, writes)``; *body* names the pass's nodes
    (``Graph.data_body``); *data_writes* are the data node's own writes (the
    current item), which each pass gets fresh and must not link.

    A file the body both reads and writes is still read through when it exists at
    run level: its nodes expect the run's content, as before pass isolation, and a
    write detaches the link into a private copy (`detach_read_through`), so the run's
    file is not changed. A read the run does not have is simply not linked
    (`prepare_pass_dir` links only what exists). One function for both runtimes, so
    their pass directories cannot drift.
    """
    reads: set[str] = set()
    for node_id in body:
        entry = declared.get(node_id)
        if entry is None:
            continue
        reads.update(entry[0])
    return tuple(sorted(r for r in reads if r not in set(data_writes)))


def prepare_pass_dir(
    run_dir: Path,
    node_id: str,
    item_id: str,
    index: int,
    declared_reads: tuple[str, ...] | list[str] = (),
    *,
    starting: bool = True,
    task_ref: str = "",
) -> Path:
    """Create and return the pass directory for one item.

    ``<run_dir>/passes/<node_id>/<sanitized_item_id>_<index>/``

    * Copies ``facts.json`` from *run_dir* into the pass directory (seeding the
      fact scope for the spine path).
    * Links :data:`PASS_INFRA` and each path in *declared_reads* that exists at
      *run_dir* and not yet in the pass, so subgraph nodes read them in place.
      A write to one of them is detached from the run first
      (:func:`detach_read_through`), so a pass cannot change a run-level input.
    * With ``starting`` (the item's pass begins, a resumed or retried one included),
      stamps the time (:data:`ITEM_STARTED`), so its record's ``duration_s`` is this
      attempt's and never counts the time a run spent stopped, and clears an earlier
      attempt's gold-feedback count (`feedback.TOLD_WRONG`); the spine's ``end``
      reuses the directory with ``starting`` False.
    * Marks it as a pass (:data:`PASS_MARKER`): the data node, the item and its index,
      and the node's Task (*task_ref*), so a grader-side op inside the pass can find
      the item's Task on either runtime (`refactory_dsh.feedback`).
    """
    run_dir = Path(run_dir)
    pass_dir = pass_dir_of(run_dir, node_id, item_id, index)
    pass_dir.mkdir(parents=True, exist_ok=True)

    # Seed the pass's fact scope from the run-level facts.
    facts_src = run_dir / FACTS
    facts_dst = pass_dir / FACTS
    if facts_src.exists() and not facts_dst.exists():
        shutil.copy2(str(facts_src), str(facts_dst))

    for name in (*PASS_INFRA, *declared_reads):
        src = run_dir / name
        dst = pass_dir / name
        if src.exists() and not dst.exists() and not dst.is_symlink():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(src.resolve())

    started = pass_dir / ITEM_STARTED
    if starting or not started.exists():
        started.parent.mkdir(parents=True, exist_ok=True)
        started.write_text(f"{time.time():.3f}\n")
    if starting:
        # A fresh attempt at the item: an earlier attempt's gold feedback is not its,
        # nor are the files an added step of that attempt left for the next step.
        clear_told_wrong(pass_dir)
        from refactory_dsh.workspace import clear_handed

        clear_handed(pass_dir)
    marker = pass_dir / PASS_MARKER
    if not marker.exists():
        marker.parent.mkdir(parents=True, exist_ok=True)
        record: dict[str, Any] = {"node": node_id, "item": item_id, "index": index}
        if task_ref:
            record["task"] = task_ref
        marker.write_text(json.dumps(record) + "\n")
    return pass_dir


def detach_read_through(workdir: Path, name: str) -> None:
    """Before a write to *name* in a pass directory, cut it loose from the run.

    A pass reads run-level inputs through links (:func:`prepare_pass_dir`).
    Writing through one would change the run's file for every later item and the
    rest of the run, so each linked component of *name* is replaced first: a
    linked file by a copy of itself (an append keeps the content), a linked
    directory by a real directory linking its entries. Outside a pass directory
    (no :data:`PASS_MARKER`) this does nothing: a run's own links are the run's
    business.
    """
    workdir = Path(workdir)
    if not (workdir / PASS_MARKER).exists():
        return
    current = workdir
    for part in Path(name).parts:
        current = current / part
        if current.is_symlink():
            source = current.resolve()
            current.unlink()
            if source.is_dir():
                current.mkdir()
                for child in source.iterdir():
                    (current / child.name).symlink_to(child)
            elif source.exists():
                shutil.copy2(str(source), str(current))
        if not current.exists():
            return


#: Every agent visit of an item's pass, in run order, beside the item's files
#: (`agent_visits`), less their replies, which the item's record holds (``exchanges``):
#: what a reader of the pass folder is given of each step's visits and tool calls,
#: whichever steps the pipeline has and however often each ran.
AGENT_VISITS = "step_visits.json"


def agent_visits(pass_dir: Path) -> list[dict[str, Any]]:
    """Every finished agent visit of an item's pass, oldest first, from the platform's
    own record of each (its delivery receipt, `agent_delivery`): the ``step``, which
    ``visit`` of that step it was (from 1), how it ended (``status``), its ``reply``,
    and, where the step's backend keeps a session log (`workspace.is_session_log`,
    `workspace.own_session_log`), its ``tool_calls`` with ``num_turns`` and
    ``turn_limit_reached``. A visit that left a file of its previous visit as it was
    says so (``unchanged_since``: the file, and the visit it has not changed since), and
    so does one whose answer named no verdict and was asked again for it
    (``verdict_asked_again``: ``reasked``, ``unreadable`` or ``failed``).
    Steps an edit added and visits a later one replaced are there like any other."""
    from refactory_dsh.agent_delivery import finished_receipts
    from refactory_dsh.workspace import SEALED_SESSION, is_session_log, own_session_log

    pass_dir = Path(pass_dir)
    receipts = finished_receipts(pass_dir)

    def text(path: Path) -> str | None:
        try:
            return path.read_text() if path.is_file() and not path.is_symlink() else None
        except (OSError, UnicodeDecodeError):
            return None

    # The log in the run directory is of each step's last dispatch; an earlier one's is
    # where its visit's files were kept (``kept_at``), or gone.
    last = {str(receipt["node"]): folder for receipt, folder in receipts}
    seen: dict[str, int] = {}
    visits: list[dict[str, Any]] = []
    for receipt, folder in receipts:
        node = str(receipt["node"])
        # Attempts of one visit share its number: it goes up once the step delivered.
        number = seen.get(node, 0) + 1
        if receipt["status"] == "delivered":
            seen[node] = number
        writes = [str(name) for name in receipt.get("writes") or ()]
        kept = pass_dir / str(receipt["kept_at"]) if receipt.get("kept_at") else None
        reply = text(folder / "final-response.txt")
        if reply is None and writes:
            reply = text(kept / Path(writes[0]).name if kept else pass_dir / writes[0])
        declared = next((name for name in writes if is_session_log(name)), None)
        log = text(kept / SEALED_SESSION) if kept else text(
            pass_dir / (declared or own_session_log(node, writes) or SEALED_SESSION)
        ) if last[node] == folder else None
        try:
            session = json.loads(log) if log else None
        except ValueError:
            session = None
        visit: dict[str, Any] = {"step": node, "visit": number,
                                 "status": receipt["status"], "reply": reply or ""}
        if isinstance(session, dict):
            visit["tool_calls"] = [call for call in session.get("tool_calls") or ()
                                   if isinstance(call, dict)]
            for key in ("num_turns", "turn_limit_reached"):
                if key in session:
                    visit[key] = session[key]
        if receipt.get("unchanged_since"):
            visit["unchanged_since"] = dict(receipt["unchanged_since"])
        if receipt.get("verdict_settled"):
            # Its answer named no verdict and it was asked again for the word
            # (`node_retry.settle_verdict`): how that ended.
            visit["verdict_asked_again"] = str(receipt["verdict_settled"])
        if receipt.get("handed"):
            # What a step an operator added left without declaring it on this visit
            # (`workspace.deliver_handed`); of its last such visit, which step was handed
            # each file and where too (`workspace.handed_report`): what was laid.
            visit["handed"] = dict(receipt["handed"])
            if folder == last.get(node):
                from refactory_dsh.workspace import handed_report

                try:
                    visit["handed"] = handed_report(pass_dir, node) or visit["handed"]
                except Exception:  # noqa: BLE001 - a record that cannot be read says less
                    pass
        visits.append(visit)
    return visits


def step_visits(pass_dir: Path) -> list[dict[str, Any]]:
    """What a reader of an item is given of its model steps' work: the visits its pass
    kept (`AGENT_VISITS`), and after them each session that did not finish (a worker
    record whose ``state`` is not ``completed``: a step that ran out of time), with the
    tool calls its transcript holds until then (`transcript_tool_calls`)."""
    pass_dir = Path(pass_dir)
    try:
        visits = [v for v in json.loads((pass_dir / AGENT_VISITS).read_text()) if isinstance(v, dict)]
    except (OSError, ValueError):
        visits = []
    workers = pass_dir / ".refactory" / "workers"
    for path in sorted(workers.glob("worker-*.json")) if workers.is_dir() else ():
        try:
            record = json.loads(path.read_text())
            if not isinstance(record, dict) or record.get("state") == "completed":
                continue
            calls, torn = transcript_tool_calls(path.with_name(path.stem + ".transcript.jsonl"))
        except (OSError, ValueError):
            continue
        visits.append({"step": str(record.get("node_id")), "status": str(record.get("state")),
                       "tool_calls": [{k: v for k, v in call.items() if k != "args"}
                                      for call in calls],
                       **({"unreadable_lines": torn} if torn else {})})
    return visits


def unchanged_outputs(pass_dir: Path | None) -> list[dict[str, Any]]:
    """The visits of an item's pass that left a file of the step's previous visit as it
    was (`agent_visits`), for the item's record: the step, the visit, and each such file
    with the visit it is unchanged since."""
    if pass_dir is None:
        return []
    try:
        return [{"step": visit["step"], "visit": visit["visit"], "files": visit["unchanged_since"]}
                for visit in agent_visits(pass_dir) if visit.get("unchanged_since")]
    except OSError:
        return []


def mark_pass_complete(pass_dir: Path, record: dict[str, Any] | None = None) -> None:
    """Finish a pass: keep every agent visit beside the item's files (`AGENT_VISITS`), its
    item record (when there is one), then the ``.done`` marker.

    The record is written first, so a ``.done`` pass always has the score a
    resume needs (an interrupted write leaves an unfinished pass, rerun).
    """
    try:
        visits = agent_visits(pass_dir)
        if visits:
            # Without the replies: the item's record holds each one (``exchanges``).
            (pass_dir / AGENT_VISITS).write_text(json.dumps(
                [{key: value for key, value in visit.items() if key != "reply"}
                 for visit in visits], indent=2, default=str))
    except OSError as exc:  # the item's evidence, never its outcome
        warnings.warn(f"could not write {AGENT_VISITS}: {exc}", RuntimeWarning, stacklevel=2)
    if record is not None:
        pending = pass_dir / f"{PASS_RECORD}.tmp"
        pending.write_text(json.dumps(record, indent=2, default=str))
        os.replace(pending, pass_dir / PASS_RECORD)
    (pass_dir / ".done").write_text("")
    _release_workspaces(pass_dir, record)


def _release_workspaces(pass_dir: Path, record: dict[str, Any] | None) -> None:
    """A finished pass of an outer-loop evaluation gives up its steps' workspaces
    (`workspace.release_pass`): hundreds of megabytes a search, read by nothing once the
    item's record is written. Only where the outer loop named the part the run evaluates
    (`task.write_subset`; a pass reads it through, `PASS_INFRA`), so every other run keeps
    them until its own end (`workspace.sweep`). A pass without a record, or one the
    platform kept from an outcome (`interrupted_item`, `harness_incident`), keeps them:
    they are what there is to look at."""
    from refactory_dsh.task import SUBSET

    try:
        if (record is None or not (Path(pass_dir) / SUBSET).exists()
                or interrupted_item(record) or harness_incident(record)):
            return
        from refactory_dsh.workspace import release_pass

        release_pass(pass_dir)
    except Exception as exc:  # noqa: BLE001 - disk space, never the item's outcome
        warnings.warn(f"could not remove the workspaces of {pass_dir}: {exc}",
                      RuntimeWarning, stacklevel=2)


def finished_pass_record(pass_dir: Path) -> dict[str, Any] | None:
    """The record a finished pass kept, or None when it is unfinished or kept none."""
    if not (pass_dir / ".done").exists():
        return None
    try:
        record = json.loads((pass_dir / PASS_RECORD).read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return record if isinstance(record, dict) else None


def merge_pass_results(
    run_dir: Path,
    pass_dir: Path,
    produces: tuple[str, ...],
) -> None:
    """Merge declared produces from a pass directory back to the run.

    Only keys listed in *produces* plus ``item_scores`` are merged from the
    pass's ``facts.json`` into the run's ``facts.json``.  Everything else stays
    in the pass directory.
    """
    facts_path = pass_dir / FACTS
    if not facts_path.exists():
        return
    try:
        pass_facts = json.loads(facts_path.read_text())
    except (json.JSONDecodeError, OSError):
        return
    if not isinstance(pass_facts, dict):
        return
    allowed = set(produces) | {SCORES_FACT}
    for key in allowed:
        if key not in pass_facts:
            continue
        value = pass_facts[key]
        if isinstance(value, list) and (key == SCORES_FACT or key.endswith("__" + SCORES_FACT)):
            _write_facts(run_dir, key, value)
        else:
            from refactory_dsh.run import edit_facts

            def _set(facts: dict[str, Any], k: str = key, v: Any = value) -> None:
                facts[k] = v

            edit_facts(run_dir, _set)


def _subgraph_declared_reads(workdir: Path, node: Node) -> tuple[str, ...]:
    """The run-level files *node*'s passes read through, from the run's declarations.

    The lowering writes the pass's own nodes beside the data node
    (``subgraph_nodes``, from ``Graph.data_body``); :func:`pass_read_through` keeps
    what they read and do not write. Declarations lowered before that key existed
    name no body: every other node's reads are taken then, with only the data
    node's own writes left out (an upstream file is still read through; nothing
    is wrongly withheld).
    """
    try:
        declarations = _declarations(workdir)
    except Exception:
        return ()
    entry = declarations.get(node.id)
    body = entry.get("subgraph_nodes") if isinstance(entry, dict) else None
    declared: dict[str, tuple[list[str], list[str]]] = {}
    for nid, decl in declarations.items():
        if nid == node.id or not isinstance(decl, dict):
            continue
        writes = list(decl.get("writes") or []) if isinstance(body, list) else []
        declared[nid] = (list(decl.get("reads") or []), writes)
    return pass_read_through(declared, body if isinstance(body, list) else set(declared), node.writes)


def write_whole(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` whole: write a temporary file in the same folder,
    flush it to disk, then rename it over ``path``, so a reader sees the old file or the
    new one, never half of either."""
    import tempfile

    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


@contextlib.contextmanager
def record_lock(path: Path) -> Iterator[None]:
    """Hold the exclusive lock of the record file ``path`` (``<name>.lock`` beside it):
    every process and thread that opens it waits for the holder."""
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(f"{path.name}.lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _set_aside(path: Path, why: str) -> None:
    """Keep a record file that cannot be read as ``<name>.unreadable.<ns>`` (a name no
    earlier one has) and say so on stderr: evidence is kept, never taken for empty, and
    never fails the item it describes. Call it holding the file's `record_lock`."""
    aside = path.with_name(f"{path.name}.unreadable.{time.time_ns()}")
    os.replace(path, aside)
    print(f"refactory: items warning: {path} cannot be read ({why}); kept as {aside}",
          file=sys.stderr)


def update_record_file(path: Path, change: Callable[[Any], Any], empty: Callable[[], Any]) -> Any:
    """Read, change and rewrite the JSON record file ``path`` under an exclusive lock
    (``<name>.lock`` beside it), replacing it whole (`write_whole`). Concurrent writers
    of one pass (a fork's parallel branches, each its own process on the spine; threads
    hold their own lock handle) each see the others' entries. A missing file starts
    from ``empty()``; one that cannot be read, or holds another kind of value, is kept
    aside (`_set_aside`) and the record starts again from ``empty()``. ``change`` edits
    the value in place or returns a new one; the value written back is returned."""
    with record_lock(path):
        value = empty()
        if path.exists():
            try:
                loaded = json.loads(path.read_text())
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                _set_aside(path, str(exc))
            else:
                if isinstance(loaded, type(value)):
                    value = loaded
                else:
                    _set_aside(path, f"a {type(loaded).__name__}, not a {type(value).__name__}")
        changed = change(value)
        value = value if changed is None else changed
        write_whole(path, json.dumps(value, default=str))
        return value


def _append_to_sidecar(workdir: Path, entry: dict[str, Any]) -> None:
    update_record_file(workdir / EXCHANGES_SIDECAR, lambda existing: existing.append(entry), list)


def record_exchange(workdir: Path, node: str, prompt: str, response: str) -> None:
    """Append one ``{node, prompt, response}`` exchange to the per-item sidecar, under
    its lock (`update_record_file`): a fork's branches run in one pass folder.

    Called from agent execution in both runtimes so that ``command_end`` can
    include per-node exchanges in the item record.
    """
    _append_to_sidecar(workdir, {"node": node, "prompt": prompt, "response": response})


def note_system(workdir: Path, node: str, system: str) -> None:
    """Say the system prompt ``node``'s model calls of this visit were sent with, on each
    of its exchanges in the per-item sidecar that does not say one yet (the spine's
    delivery records an exchange without it; the walker keeps it with the exchange). A
    step sent no system prompt, and a run outside a data pass, record nothing."""
    path = Path(workdir) / EXCHANGES_SIDECAR
    if not system or not path.exists():
        return

    def stamp(existing: list[Any]) -> None:
        for entry in existing:
            if (isinstance(entry, dict) and entry.get("node") == node and "prompt" in entry
                    and "system" not in entry):
                entry["system"] = system

    update_record_file(path, stamp, list)


#: The kinds of step visit an item's record keeps beside its model calls (``steps``):
#: an op's output and a code gate's verdict, which no exchange records.
STEP_KINDS = ("op", "gate")
#: How much of an op's output or a gate's reason a step visit keeps to show.
STEP_PREVIEW_CHARS = 600


def _blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple, dict, set)):
        return all(_blank(v) for v in (value.values() if isinstance(value, dict) else value))
    return False


#: What an op visit says of each declared file (``files``), against the bytes it held
#: before the visit: written for the first time, written with other bytes, left with
#: the same bytes, or not there after the visit.
FILE_STATES = ("new", "changed", "unchanged", "missing")


def files_before(workdir: Path, writes: Iterable[str] = ()) -> dict[str, str | None]:
    """A digest of each declared file as it is now (None: not there, or no regular
    file), taken before an op runs so its visit can say what it changed (`op_visit`)."""
    import hashlib

    state: dict[str, str | None] = {}
    for name in writes:
        path = Path(workdir) / str(name)
        try:
            state[str(name)] = (hashlib.sha256(path.read_bytes()).hexdigest()
                                if path.is_file() and not path.is_symlink() else None)
        except OSError:
            state[str(name)] = None
    return state


def op_visit(workdir: Path, node: str, produced: Any, writes: Iterable[str] = (),
             before: Mapping[str, str | None] | None = None) -> dict[str, Any]:
    """One op visit of an item's pass, as its record's ``steps`` keep it: the facts it
    returned and the declared files it wrote, as a short preview, a digest of the whole
    (two visits gave the same output when their digests match) and whether all of it was
    empty (``empty``: the op said nothing on this item; never for a visit that wrote or
    changed a declared file, whatever the file holds). With ``before`` (`files_before`,
    taken ahead of the visit) it also says, for each declared file, whether the visit
    left other bytes than it found (``files``, `FILE_STATES`): a file that is no text
    shows in no preview, and a step that rewrites a file it was given may leave it as
    it was."""
    import hashlib

    writes = [str(name) for name in writes]

    facts = dict(produced) if isinstance(produced, dict) else {}
    files: dict[str, str] = {}
    for name in writes:
        try:
            files[str(name)] = (Path(workdir) / str(name)).read_text()
        except (OSError, UnicodeDecodeError):
            continue
    whole = json.dumps({"facts": facts, "files": files}, sort_keys=True, default=str)
    shown = "; ".join([*(f"{k}={json.dumps(v, default=str)}" for k, v in sorted(facts.items())),
                       *(f"{k}: {v}" for k, v in sorted(files.items()))])
    shown = " ".join(shown.split())
    if len(shown) > STEP_PREVIEW_CHARS:
        shown = shown[:STEP_PREVIEW_CHARS] + f"… [cut: {len(shown) - STEP_PREVIEW_CHARS} chars]"
    visit = {"node": node, "kind": "op", "output": shown,
             "digest": hashlib.sha256(whole.encode()).hexdigest()[:16],
             "empty": _blank(facts) and _blank(files)}
    if before is not None and writes:
        after = files_before(workdir, writes)
        visit["files"] = {
            name: ("missing" if after[name] is None else "new" if before.get(name) is None
                   else "unchanged" if after[name] == before[name] else "changed")
            for name in writes}
        if any(state in ("new", "changed") for state in visit["files"].values()):
            # It wrote a declared file, text or not: it did not say nothing.
            visit["empty"] = False
    return visit


def gate_visit(node: str, verdict: Any) -> dict[str, Any]:
    """One code-gate visit of an item's pass: the verdict it answered and its reason,
    whole, on one line (what the gate handed the step it sent back is never shorter in
    the item's record than in that step's prompt)."""
    reason = " ".join(str(getattr(verdict, "reason", "") or "").split())
    return {"node": node, "kind": "gate", "verdict": str(verdict).strip(), "reason": reason}


def refused_at_cap(earlier: Sequence[Mapping[str, Any]], visit: Mapping[str, Any],
                   reloop: Mapping[str, Any] | None) -> bool:
    """Whether a gate visit's verdict is a reloop its cap refuses: one of the gate's
    reloop verdicts (``reloop["verdicts"]``) when the item's ``earlier`` visits of the
    gate already took ``reloop["max_iterations"]`` reloops -- the count each runtime
    routes on (the walker's `Executor._visit_gate`, the spine's `Spine.verdict`), so the
    item's record says which verdict was refused, not one more reloop than ran."""
    if not reloop or visit.get("kind") != "gate":
        return False
    # Both runtimes route a verdict whatever its case (`nn.executor.route_verdict`, the
    # spine's own), so it is read the same here.
    verdicts = {str(v).strip().lower() for v in reloop.get("verdicts") or ()}
    if str(visit.get("verdict")).strip().lower() not in verdicts:
        return False
    taken = sum(1 for v in earlier if isinstance(v, Mapping) and v.get("kind") == "gate"
                and v.get("node") == visit.get("node")
                and str(v.get("verdict")).strip().lower() in verdicts
                and not v.get("exhausted"))
    return taken + 1 > int(reloop.get("max_iterations") or 0)


#: What a gate out of reloops does, as a step visit and the event log name it (``took``),
#: by the graph's `Graph.on_exhausted`.
TOOK = {"continue": "proceed", "fail_item": "fail_item", "halt": "halt"}


def mark_refused(visit: dict[str, Any], cap: Any, on_exhausted: Any = None) -> dict[str, Any]:
    """``visit`` marked as a reloop its cap of ``cap`` refused (`refused_at_cap`): its
    ``verdict`` stays what the gate answered, and ``took`` says what the run did instead
    (``on_exhausted``, `TOOK`), the same four fields the walker's event log gives the
    visit. No ``took`` when ``on_exhausted`` is not known."""
    visit["exhausted"] = True
    visit["cap"] = int(cap)
    if on_exhausted in TOOK:
        visit["took"] = TOOK[on_exhausted]
    return visit


def record_visit(workdir: Path, visit: dict[str, Any],
                 reloop: Mapping[str, Any] | None = None) -> None:
    """Append one op or gate visit (`op_visit`, `gate_visit`) to the per-item sidecar,
    beside the model calls, under its lock (`update_record_file`); `make_item_record`
    files it under ``steps``. The spine's runner calls it inside a data-node pass (the
    walker keeps visits in memory). With ``reloop`` (a gate's reloop verdicts and cap,
    from its declarations), a reloop the cap refuses is marked so (`refused_at_cap`),
    counted under the same lock as the append."""

    def append(existing: list[Any]) -> None:
        if refused_at_cap(existing, visit, reloop):
            mark_refused(visit, (reloop or {}).get("max_iterations"),
                         (reloop or {}).get("on_exhausted"))
        existing.append(visit)

    update_record_file(workdir / EXCHANGES_SIDECAR, append, list)


def _read_and_clear_exchanges(workdir: Path) -> list[dict[str, Any]]:
    """Read per-item exchanges from the sidecar, then remove the file, under its lock.
    One that cannot be read is kept aside (`_set_aside`), never taken for an item with
    no exchanges."""
    path = workdir / EXCHANGES_SIDECAR
    if not path.exists():
        return []
    with record_lock(path):
        try:
            data = json.loads(path.read_text())
        except FileNotFoundError:
            return []
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            _set_aside(path, str(exc))
            return []
        path.unlink(missing_ok=True)
        return data if isinstance(data, list) else []


#: What every model-completion timeout's message starts with
#: (``model.CompletionTimeout``); a failed pass carries it in its text on both runtimes.
COMPLETION_TIMEOUT_TEXT = "model completion timed out"

from refactory_dsh.model import (  # noqa: E402
    DECLARED_TIMEOUT_TEXT, HARNESS_BACKSTOP_TEXT, HARNESS_INCIDENT_TEXT,
)


#: How much of a failed item's error its record keeps: the spine's 4096-character stderr
#: tail, after the one line (at most 512 characters) that names the failed node and its
#: error (`workflow-spine` ``nodeErrorText``).
ERROR_TEXT_CHARS = 4096 + 512 + 1


#: An item's error crosses a process as text, and only its FIRST line is the harness's
#: own: the walker's ``"<node>: <Kind>: <message>"`` (`nn.executor` ``_walk_branch``),
#: the spine's ``"<node>: <the worker's last 'worker:' line>"`` (`workflow-spine`
#: ``nodeErrorText``/``nodeErrorLine``, which also prefixes ``CompletionTimeout: `` to a
#: completion timeout), or the worker's own ``"worker: <message>"``. Every later line is a
#: stderr tail or a message that may quote a model's reply, so none of them classifies an
#: item (`first_line`). The classifiers below each match that first line's start:
#:
#: - `_HARNESS_TIMEOUT_LINE`: a model call the harness ended for time (``timeout``);
#: - `HARNESS_BACKSTOP_LINE`: the backstop, the model still writing (``backstop``);
#: - `_HARNESS_INCIDENT_LINE`: a harness fault (`model.HarnessIncident`, whose message
#:   starts with `model.HARNESS_INCIDENT_TEXT`; ``harness_incident``);
#: - `DECLARED_TIMEOUT_LINE`: the node's declared wall (``declared_timeout``);
#: - `DECLARED_TIMEOUT_RETRIED_LINE`, `_HARNESS_TIMEOUT_RETRIED_LINE`: the same two, once
#:   the node's declared retry is spent (`node_retry.RetriesExhausted`).
_NODE = r"[A-Za-z0-9_.-]+: "
# A line naming its type (``"<node>: <Kind>: "``) is the harness's whatever the message
# says: the type is written by the runtime. One without (the spine's untyped forms, the
# worker's ``"worker: "``) must also carry the harness's own message text.

_HARNESS_TIMEOUT_LINE = re.compile(
    rf"{_NODE}CompletionTimeout: |(?:{_NODE}|worker: ){re.escape(COMPLETION_TIMEOUT_TEXT)}")

HARNESS_BACKSTOP_LINE = re.compile(
    rf"{_NODE}HarnessBackstop: |(?:{_NODE}|worker: )model session {re.escape(HARNESS_BACKSTOP_TEXT)}")

DECLARED_TIMEOUT_LINE = re.compile(
    rf"{_NODE}DeclaredTimeout: |(?:{_NODE}|worker: ){re.escape(DECLARED_TIMEOUT_TEXT)}")

DECLARED_TIMEOUT_RETRIED_LINE = re.compile(
    rf"(?:{_NODE}(?:RetriesExhausted: )?|worker: )[A-Za-z0-9_.-]+ timed out [^\n]*?"
    rf"\. Last error: (?:{_NODE}DeclaredTimeout: )?{re.escape(DECLARED_TIMEOUT_TEXT)}")

_HARNESS_TIMEOUT_RETRIED_LINE = re.compile(
    rf"(?:{_NODE}(?:RetriesExhausted: )?|worker: )[A-Za-z0-9_.-]+ timed out [^\n]*?"
    rf"\. Last error: (?:{_NODE}CompletionTimeout: )?{re.escape(COMPLETION_TIMEOUT_TEXT)}")


#: What a dispatched worker prints, last in its stderr, before the one line that names its
#: failure (`worker_node.main`): the spine takes that line as the error's first
#: (`workflow-spine` ``nodeErrorLine``), never a ``worker:`` line of a message that quotes
#: a reply.
WORKER_ERROR_MARKER = "--- refactory worker error ---"


#: What the spine starts a failed node's error line with when no harness marker gave it
#: (`workflow-spine` ``nodeErrorLine``): a command's own stderr, which a model may control.
UNMARKED = "unmarked: "

_UNMARKED_LINE = re.compile(rf"(?:[A-Za-z0-9_.-]+: )?{re.escape(UNMARKED)}")


def first_line(text: Any) -> str:
    """The first line of an error's text: the only one the harness writes itself. Empty
    when the spine marked it unmarked (`UNMARKED`): it then classifies nothing."""
    head = str(text or "").split("\n", 1)[0]
    return "" if _UNMARKED_LINE.match(head) else head


#: How a code step that ran over its fixed wall (`snippet.SnippetTimeout`,
#: `snippet.WALL_S`) reaches a record as text, anchored at a line's start: the walker's
#: ``"<node>: SnippetTimeout: "`` and the spine runner's stderr ``"SnippetTimeout: "``
#: (`run.main`). Its code's fault, so never a harness timeout; only no fallback answers it
#: (`node_retry.falls_back_on`).
SNIPPET_TIMEOUT_LINE = re.compile(r"^(?:[A-Za-z0-9_.-]+: )?SnippetTimeout: the code ran over its ",
                                  re.MULTILINE)


#: A `model.HarnessIncident` that crossed a process as text: the walker's
#: ``"<node>: <Class>: "`` or the spine's (its worker's marker line, its runner's
#: account), on the error's first line only (`first_line`): a later line may quote a
#: model's reply. Its class must be a harness incident's (`_incident_line`); its message
#: (`model.HARNESS_INCIDENT_TEXT` for one raised by a Task or an op) decides nothing.
_HARNESS_INCIDENT_LINE = re.compile(rf"{_NODE}(?P<kind>[A-Za-z_][A-Za-z0-9_]*): ")


def _incident_line(head: str) -> bool:
    """Whether an error's first line is a `model.HarnessIncident` that crossed a process:
    ``"<node>: <Class>: ..."`` (the walker's form, and the spine's), its class one of
    `model.HARNESS_INCIDENT_CLASSES` (`snippet.SandboxUnavailable` among them). Any other
    type -- a ValueError quoting a reply, a code node's own `SnippetError` -- is not one,
    whatever its message says."""
    from refactory_dsh.model import HARNESS_INCIDENT_CLASSES

    found = _HARNESS_INCIDENT_LINE.match(head)
    return found is not None and found.group("kind") in HARNESS_INCIDENT_CLASSES


def error_kind(error: BaseException) -> str:
    """A failed item's ``error_kind``: ``"harness_incident"`` for a harness fault
    (`model.HarnessIncident`: a grader or sandbox whose own machinery failed, or a code
    step whose sandbox did not start, `snippet.SandboxUnavailable`: the machine, not the
    candidate), ``"backstop"`` for a session still writing at the harness backstop
    (`model.HarnessBackstop`: the model's own failure, scored like a wrong answer),
    ``"declared_timeout"`` for one stopped at its node's declared wall
    (`model.DeclaredTimeout`: the pipeline's own limit), ``"timeout"`` for a timeout,
    else the class name.

    A ``model.CompletionTimeout`` is one by its type. A node that timed out reaches the
    record as text -- the walker's ``"<node>: CompletionTimeout: model completion timed
    out ..."``, the spine's worker stderr ``"worker: model completion timed out ..."`` --
    wrapped in a RuntimeError on both, so only that anchored prefix decides
    (`_HARNESS_TIMEOUT_LINE`). A code step's own ``subprocess.TimeoutExpired`` or
    ``SnippetTimeout`` (its code's fault, a target), or a text that merely says "timed
    out", is the pipeline's.
    """
    from refactory_dsh.model import (
        CompletionTimeout, DeclaredTimeout, HarnessBackstop, HarnessIncident,
    )
    from refactory_dsh.node_retry import RetriesExhausted
    from refactory_dsh.snippet import SandboxUnavailable

    head = first_line(error)
    if isinstance(error, HarnessIncident) or _incident_line(head):
        return "harness_incident"
    if isinstance(error, HarnessBackstop) or HARNESS_BACKSTOP_LINE.match(head):
        return "backstop"
    if (isinstance(error, DeclaredTimeout) or DECLARED_TIMEOUT_LINE.match(head)
            or (isinstance(error, RetriesExhausted) and error.cause == "declared_timeout")
            or DECLARED_TIMEOUT_RETRIED_LINE.match(head)):
        return "declared_timeout"
    if (isinstance(error, CompletionTimeout) or _HARNESS_TIMEOUT_LINE.match(head)
            or (isinstance(error, RetriesExhausted) and error.cause == "timeout")
            or _HARNESS_TIMEOUT_RETRIED_LINE.match(head)):
        return "timeout"
    return type(error).__name__


#: How a record with no verdict because a step's answer was missing begins its
#: ``fail_reason`` (`make_item_record`, `no_answer`).
NO_ANSWER = "no answer: "


def item_duration(pass_dir: Path | None) -> float | None:
    """Seconds from the item's pass starting (`ITEM_STARTED`) to now, its record being
    made; ``None`` without a stamp."""
    if pass_dir is None:
        return None
    try:
        started = float((Path(pass_dir) / ITEM_STARTED).read_text().strip())
    except (OSError, ValueError):
        return None
    return round(max(0.0, time.time() - started), 1)


def make_item_record(
    item_id: str,
    verdict: VerifyResult | None,
    error: Exception | None = None,
    *,
    exchanges: list[dict[str, Any]] | None = None,
    prediction: str | None = None,
    label: str | None = None,
    label_text: str | None = None,
    fail_reason: str | None = None,
    metadata: dict[str, Any] | None = None,
    pass_dir: Path | None = None,
    outputs_of: Callable[[str], Iterable[str]] | None = None,
    task: Any = None,
) -> dict[str, Any] | None:
    """Build a per-item record for one evaluated item.

    One record per item, same shape on both runtimes.  Extends F4's existing
    error_kind convention (exception class name or ``"timeout"``).  The
    ``exchanges`` list carries one ``{node, prompt, response}`` dict (with ``system``, the
    system prompt sent, when there was one) per agent
    call in the item's pass, so a multi-node pass records every model call. Op and
    code-gate visits handed in the same list (``kind`` ``op``/``gate``: `op_visit`,
    `gate_visit`) go under ``steps`` instead, in run order; no visits, no ``steps``.

    With ``pass_dir``, the record says how long the item took, ``duration_s``, from its
    pass starting (`item_duration`), so an item's time is its own on both runtimes.

    **Success path** (error is None, verdict is not None): ``{"id", "passed", "score"}``;
    an item its gold feedback told was wrong (`feedback.told_wrong`) fails with score 0,
    its grade after that feedback under ``gold_feedback``. When ``task`` (the Task that
    gave the verdict) declares metrics, the record also carries the item's ``metrics``,
    ``components`` and ``constraints_broken``, its ``score`` is its primary metric's value
    and a broken constraint fails it (`objective.graded`). A grader that reported other
    names than its Task declares raises `objective.ObjectiveMismatch`: the run's error,
    which no record path may turn into a failed item.
    **Failure path** (error is not None): ``{"id", "passed": False, "score": 0.0,
    "error_text", "error_kind"}``.
    **No-verdict path** (error is None, verdict is None): ``None`` — the Task chose
    not to grade this item.
    """
    # Op and gate visits travel with the model calls (one sidecar, one in-memory list,
    # in run order) and are kept apart here: ``exchanges`` stays one entry per model call.
    calls = [e for e in exchanges or () if not (isinstance(e, dict) and e.get("kind") in STEP_KINDS)]
    visits = [e for e in exchanges or () if isinstance(e, dict) and e.get("kind") in STEP_KINDS]
    base: dict[str, Any] = {
        "exchanges": calls,
        **({"steps": visits} if visits else {}),
        "prediction": prediction,
        "label": label,
        "label_text": label_text,
        "fail_reason": fail_reason,
        "metadata": dict(metadata or {}),
        **({"duration_s": duration} if (duration := item_duration(pass_dir)) is not None
           else {}),
        # A visit that left a file of its previous visit as it was (`unchanged_outputs`).
        **({"unchanged": same} if (same := unchanged_outputs(pass_dir)) else {}),
    }
    if error is not None and pass_dir is not None and outputs_of is not None:
        unanswered = no_answer(pass_dir, str(error), outputs_of)
        if unanswered:
            # A later step could not run because a step that crashed through its
            # retries left no output: the item has no answer, scored 0 and not an error.
            return {
                "id": item_id,
                "passed": False,
                "score": 0.0,
                "error_text": None,
                "error_kind": None,
                **{**base, "fail_reason": NO_ANSWER + "; ".join(
                    f"{step} {_spent_phrase(info)}" for step, info in unanswered.items())},
                "missing_steps": unanswered,
            }
    if error is not None:
        return {
            "id": item_id,
            "passed": False,
            "score": 0.0,
            "error_text": str(error)[:ERROR_TEXT_CHARS],
            "error_kind": error_kind(error),
            **base,
        }
    if verdict is None:
        return None
    missing = missing_steps(pass_dir) if pass_dir is not None else {}
    grade = objective.graded(task, verdict)
    if grade.get("constraints_broken") and not base.get("fail_reason"):
        base["fail_reason"] = "broke constraint: " + ", ".join(grade["constraints_broken"])
    told = told_wrong(pass_dir) if pass_dir is not None else 0
    if told:
        # A train item is scored on its first attempt (`feedback.SCORING`): told it was
        # wrong, it fails, however the turns that feedback bought end.
        after = "right" if grade["passed"] else "still wrong"
        base["fail_reason"] = "; ".join(part for part in (
            f"{FIRST_ATTEMPT_WRONG} ({after} after gold feedback)", base.get("fail_reason"))
            if part)
        base["gold_feedback"] = {"told_wrong": told, "passed_after": grade["passed"],
                                 "score_after": grade["score"]}
        grade = {**grade, "passed": False, "score": 0.0}
        if "metrics" in grade:
            # The score is the primary metric's value, so that is zeroed with it.
            primary = objective.declaration(task).primary
            grade["metrics"] = {**grade["metrics"], primary: 0.0}
    return {
        "id": item_id,
        **grade,
        "error_text": None,
        "error_kind": None,
        **base,
        # A step the item went on without (a crashed step whose retries were spent, an
        # optional branch that failed), so a reader sees why its answer is missing.
        **({"missing_steps": missing} if missing else {}),
    }


#: What a failed item's text says when the process running it, not its answer, failed:
#: the item's outcome is unknown, so it is no evidence about the candidate. Each is the
#: cause and how the text says it, on both runtimes (the walker's
#: ``<node>: <Kind>: <message>``, the spine worker's stderr):
#:
#: - ``transport``: the wire kept failing through every attempt of the model client (a
#:   proxy or provider outage, `model.CompletionFailed` of kind ``transport``);
#: - ``killed``: the completion's own process was killed by SIGKILL or SIGTERM (exit -9
#:   or -15: the host's out-of-memory killer, a stop from outside), or the product worker
#:   under it was killed (``signal: SIGKILL`` in the product failure's facts). Any other
#:   signal -- SIGABRT from a runtime that ran out of heap, SIGSEGV -- is the candidate's
#:   failure: what it asked for may be why;
#: - ``outcome unknown``: an op's child exited before it reported (`OpOutcomeUnknown`);
#: - ``stopped``: the completion was cancelled because the run was stopping.
#:
#: A model timeout, a wrong or empty answer, an output limit and a product's own failure
#: are none of these: they are the candidate's failed answers. Nor is a session the
#: harness backstop stopped (`model.HarnessBackstop`): its process did not die, its model
#: kept writing for hours, the candidate's own failure (``backstop``). A harness fault
#: (`model.HarnessIncident`) is no interruption either: the loop runs that item alone
#: again (`harness_incident`). Known gap: the spine's own
#: worker or op process killed with no stderr reads ``exited with code null``, which
#: names no signal, so it is not recognised there (docs/outer-loop.md).
INTERRUPTED_MARKERS: tuple[tuple[str, str], ...] = (
    ("transport", r"model completion failed on the wire"),
    ("killed", r"model completion failed \(exit -(?:9|15)\)"),
    ("killed", r"Product subagent failure \([^)]*\bsignal: SIGKILL\b"),
    ("outcome unknown", r"child exited before reporting its outcome"),
    ("stopped", r"model completion cancelled"),
)


def interrupted_cause(text: str | None) -> str | None:
    """Why ``text`` (a failed item's or run's error) is an interruption, or None
    (`INTERRUPTED_MARKERS`)."""
    import re

    if not text:
        return None
    return next((cause for cause, pattern in INTERRUPTED_MARKERS if re.search(pattern, str(text))),
                None)


def interrupted_item(record: dict[str, Any]) -> str | None:
    """Why an item record's outcome is unknown, or None when it is the item's own result.

    Only a record without a verdict can be: an error (read from its ``error_text``), or
    "no answer" because a step's answer was missing (a killed session is retried as a
    crash, then left missing, so the kill is in that step's ``missing_steps`` error). An
    item the Task graded is its result, whatever its ``missing_steps`` say (a fork's
    other branch may have answered)."""
    if record.get("error_text"):
        return interrupted_cause(record["error_text"])
    if not str(record.get("fail_reason") or "").startswith(NO_ANSWER):
        return None
    texts = [info.get("error") for info in (record.get("missing_steps") or {}).values()
             if isinstance(info, dict)]
    return next((cause for cause in map(interrupted_cause, texts) if cause), None)


#: What an item record says when the harness, not the candidate, kept it from an
#: outcome and it is left out of the score (`harness_incident`): its ``not_scored``.
NOT_SCORED_INCIDENT = "harness_incident"


def harness_incident(record: dict[str, Any]) -> bool:
    """Whether an item record is a harness incident: a harness fault
    (`model.HarnessIncident`: its grader or sandbox failed) kept the item from an outcome
    of the candidate's. Its ``error_kind`` says so, or it has no answer because a step it
    went without was stopped by one (``missing_steps`` cause ``harness_incident``). An
    item the Task graded is its result, whatever a fork's other branch did. A model's own
    failure -- the backstop included (``backstop``) -- is never one. The loop runs such an
    item again and, still an incident, leaves it out of the score
    (`loop.INCIDENT_RERUNS`)."""
    if record.get("error_kind") == "harness_incident":
        return True
    if not str(record.get("fail_reason") or "").startswith(NO_ANSWER):
        return False
    return any(isinstance(info, dict) and info.get("cause") == "harness_incident"
               for info in (record.get("missing_steps") or {}).values())


def missing_steps(pass_dir: Path) -> dict[str, dict[str, Any]]:
    """The steps a pass went on without, each with why: ``cause`` (``output_limit``,
    ``turn_cap``, ``crash``, ``timeout``, ``invented_tool_calls``; for an optional branch,
    ``backstop``, ``declared_timeout`` or ``timeout`` when it timed out so, else ``failed``:
    `node_retry.missing_cause`), ``sessions`` (how many ran, when known) and ``error``. From ``reviews/<step>-missing.txt``, which both runtimes
    write (`nn.fork._record_missing`, `worker_node.main`), and the step's
    `node_retry.record_spent` record. A map's run the list had no element for is left
    out (`nn.operators.NOT_NEEDED_DIR`): it had nothing to do.

    A step that ran out of time (any of `node_retry.MISSING_CAUSES`) also carries
    ``timeout_s``, ``elapsed_s`` and ``last_tool_calls`` (`_timeout_detail`)."""
    from refactory_dsh.nn.operators import NOT_NEEDED_DIR
    from refactory_dsh.node_retry import MISSING_CAUSES, MISSING_DIR

    reviews = Path(pass_dir) / "reviews"
    found: dict[str, dict[str, Any]] = {}
    for path in sorted(reviews.glob("*-missing.txt")) if reviews.is_dir() else ():
        step = path.name[: -len("-missing.txt")]
        try:
            text = path.read_text().strip()
        except OSError:
            continue
        info: dict[str, Any] = {"cause": "failed", "sessions": None, "error": text[:2000]}
        spent = Path(pass_dir) / MISSING_DIR / f"{step}.json"
        try:
            info.update({key: value for key, value in json.loads(spent.read_text()).items()
                         if key in ("cause", "sessions", "error")})
        except (OSError, ValueError):
            pass
        if (Path(pass_dir) / NOT_NEEDED_DIR / f"{step}.txt").exists():
            # A map's run with no element this time: nothing to do, never a missing answer.
            continue
        if info.get("cause") in MISSING_CAUSES:
            info.update(_timeout_detail(info, step, Path(pass_dir)))
        found[step] = info
    return found


#: Where a watched step's files are kept as one visit found and left them, in the
#: directory it ran in: ``<step>/before/`` its declared reads, taken before the step ran,
#: ``<step>/after/`` its declared writes, taken as it finished (`snapshot_step`). A later
#: step may rewrite the same file, so the directory itself does not say what the step
#: saw or made. The walker keeps them; the spine does not.
STEP_SNAPSHOTS = ".refactory/step_snapshots"
#: In a step's snapshot folder: how many times the pass visited the step (the snapshot
#: holds the last visit).
STEP_VISITS = "visits"

#: The steps watched in each run directory being walked in this process (`watching_steps`).
_WATCHED: dict[str, frozenset[str]] = {}


@contextlib.contextmanager
def watching_steps(run_dir: Path, steps: Iterable[str]) -> Iterator[None]:
    """While the run in ``run_dir`` is walked, keep `STEP_SNAPSHOTS` of ``steps``."""
    key, watched = str(Path(run_dir).resolve()), frozenset(steps)
    if watched:
        _WATCHED[key] = watched
    try:
        yield
    finally:
        _WATCHED.pop(key, None)


#: A structure step's trial run names here, in its run directory, what its proposal
#: introduced, which the run holds it to (`hold_trial`, written from
#: `optim.feedback.trial_holds`), on both runtimes: ``slots`` (by agent step, the prompt
#: slots the proposal put there: one left unfilled fails the item at that step,
#: `unfilled_slots_refusal`), ``fillers`` (the step that declares each fact), ``code``
#: (the code steps it added or changed: a declared fact or file one does not return fails it,
#: `strict_code`), ``needs`` (what each of those code steps reads, followed back through
#: the steps that make it: one that fails with
#: its inputs there is the trial's failure, `no_answer`) and ``gates`` (the gates it added: a judge that names no verdict fails
#: one, `strict_gate`). A file, since the spine's steps run in processes of their own.
#: Any other run has none: an unfilled slot stays a warning, a fact not returned is left
#: unset, and a gate takes its declared way on.
STRICT_SLOTS = ".refactory/strict_slots.json"


def unfilled_slots(template: str, values: Mapping[str, Any],
                   refilled: Iterable[str] = ()) -> list[str]:
    """The slots of ``template`` that ``values`` (the knobs and facts a step is filled
    with) and ``refilled`` (its feedback keys) leave unfilled, as the renderer itself
    fills it (`executor.context.unfilled`: a slot inside a condition that is not met is
    none), outside the steering block (the brief is folded in verbatim, so a ``{{word}}``
    there is no slot). The one scan of both runtimes."""
    from refactory_dsh.nn.executor.context import unfilled
    from refactory_dsh.steering import STEERING_END, STEERING_START

    start = template.find(STEERING_START)
    end = template.find(STEERING_END, start) if start >= 0 else -1
    if start >= 0 and end >= start:
        template = template[:start] + template[end + len(STEERING_END):]
    done = set(refilled or ())
    return [key for key in unfilled(template, values) if key not in done]


def hold_trial(run_dir: Path, holds: Mapping[str, Any]) -> None:
    """Hold the run in ``run_dir`` to what its proposal introduced (`STRICT_SLOTS`);
    nothing is written when that is nothing."""
    if not any(holds.get(name) for name in ("slots", "code", "gates")):
        return
    path = Path(run_dir) / STRICT_SLOTS
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(holds)))


def _held(workdir: Path | None) -> dict[str, Any]:
    """What the run ``workdir`` belongs to is held to (`hold_trial`); nothing for a run
    that is no structure step's trial."""
    if workdir is None:
        return {}
    try:
        found = json.loads((Path(run_roots(workdir)[0]) / STRICT_SLOTS).read_text())
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def strict_gate(workdir: Path, gate: str) -> bool:
    """Whether the run holds ``gate`` to a verdict its judge names: a structure step's
    trial, for a gate the proposal added (`hold_trial`). There a judge's answer that
    names none, also when asked again, fails the gate; any other run, and any other
    gate, takes the gate's declared way on (`node_retry.settle_verdict`)."""
    return gate in (_held(workdir).get("gates") or ())


def strict_code(workdir: Path, step: str) -> bool:
    """Whether the run holds code step ``step`` to returning every fact it declares: a
    structure step's trial, for a code step the proposal added or changed (`hold_trial`,
    `snippet.checked_result`). Any other run, and any other step, leaves a declared fact
    that is not returned unset, as it always did."""
    return step in (_held(workdir).get("code") or ())


def unfilled_slots_refusal(workdir: Path, step: str, slots: Iterable[str]) -> str | None:
    """Why ``step`` cannot run with ``slots`` of its prompt unfilled, when the run
    ``workdir`` belongs to refuses that (`hold_trial`): each unfilled slot the proposal
    put into that step's prompt, by name, and the step that declares the fact when one
    does. None for any other run or step, and when every unfilled slot was in the
    prompt before the proposal (those stay a run warning)."""
    held = _held(workdir)
    new = set((held.get("slots") or {}).get(step) or ())
    slots = [slot for slot in dict.fromkeys(slots) if slot in new]
    if not slots:
        return None
    fillers = held.get("fillers") or {}
    said = "; ".join(
        f"{{{{{slot}}}}}" + (f" (the step {fillers[slot]!r} declares the fact {slot!r} and "
                             "had not set it)" if fillers.get(slot) else
                             " (no step declares a fact of that name)")
        for slot in slots)
    return f"unfilled slot the proposal put into the prompt of the step {step!r}: {said}"


def snapshot_step(workdir: Path, step: str, names: Iterable[str], side: str,
                  facts: Mapping[str, Any] | None = None) -> None:
    """Copy the files and directories ``names`` of ``workdir`` into ``step``'s
    ``before`` or ``after`` snapshot (``side``), and ``facts`` (the facts it reads, or
    the ones it produced) beside it as ``<side>_facts.json``, when the run ``workdir``
    belongs to watches the step (`watching_steps`). ``before`` starts the visit's
    snapshot afresh. A copy that fails leaves no ``side`` at all: a reader finds no
    snapshot, never half of one. A file whose bytes another snapshot of the pass
    already holds is stored once: the new entry is a hard link to that copy."""
    if not _WATCHED or step not in _WATCHED.get(run_roots(workdir)[0], ()):
        return
    home = Path(workdir) / STEP_SNAPSHOTS / step
    visits = 0
    if side == "before":
        with contextlib.suppress(OSError, ValueError):
            visits = int((home / STEP_VISITS).read_text())

    def keep(source: str, to: str) -> str:
        """Put ``source`` at ``to``: a link to a snapshot's copy of the same bytes under
        the same name, else a copy (the pass's own file is never linked)."""
        def same(one: Path) -> bool:  # byte for byte, read afresh each time
            if one.stat().st_size != os.stat(source).st_size:
                return False
            with open(one, "rb") as a, open(source, "rb") as b:
                while True:
                    left, right = a.read(1 << 20), b.read(1 << 20)
                    if left != right:
                        return False
                    if not left:
                        return True

        inner = Path(to).relative_to(target)
        for held in home.parent.glob("*/*"):
            other = held / inner
            if (held.name in ("before", "after") and other != Path(to) and other.is_file()
                    and not other.is_symlink() and same(other)):
                try:
                    os.link(other, to)
                    return to
                except OSError:
                    break
        return shutil.copyfile(source, to)

    if side == "before":
        shutil.rmtree(home, ignore_errors=True)
    elif not (home / "before").is_dir():
        return
    target = home / side
    try:
        target.mkdir(parents=True, exist_ok=True)
        for name in names:
            source = Path(workdir) / str(name)
            if source.is_dir():
                shutil.copytree(source, target / str(name), dirs_exist_ok=True,
                                copy_function=keep)
            elif source.is_file():
                (target / str(name)).parent.mkdir(parents=True, exist_ok=True)
                keep(str(source), str(target / str(name)))
        (home / f"{side}_facts.json").write_text(json.dumps(dict(facts or {}), default=str))
        if side == "before":
            (home / STEP_VISITS).write_text(str(visits + 1))
    except OSError:
        shutil.rmtree(target, ignore_errors=True)


#: The declared wall in a `model.declared_timeout` message.
_DECLARED_WALL = re.compile(re.escape(DECLARED_TIMEOUT_TEXT) + r" \((\d+(?:\.\d+)?)s\)")

#: How many of a timed-out step's last tool calls its detail keeps, and of each one's input.
TIMEOUT_TOOL_CALLS = 5
TIMEOUT_TOOL_CALL_CHARS = 120


def _step_worker(step: str, workers: Path) -> tuple[Path | None, dict[str, Any], str]:
    """The worker record of ``step``'s latest session (``.refactory/workers/
    worker-*.json`` whose ``node_id`` is the step, the latest ``started`` of a retried
    step): ``(path, record, "")``, or ``(None, {}, why)`` when none can be named."""
    matches: list[tuple[datetime, Path, dict[str, Any]]] = []
    unread: list[str] = []
    for path in sorted(workers.glob("worker-*.json")) if workers.is_dir() else ():
        try:
            record = json.loads(path.read_text())
            if not isinstance(record, dict):
                raise ValueError("not a JSON object")
            if record.get("node_id") != step:
                continue
            matches.append((datetime.fromisoformat(str(record.get("started"))), path, record))
        except (OSError, ValueError) as exc:
            unread.append(f"{path.name}: {exc}")
    if unread:
        # One of them may be this step's, or its latest session's: none is picked.
        return None, {}, f"worker record unreadable ({'; '.join(unread)})"
    if not matches:
        return None, {}, f"no worker record names step {step} in {workers}"
    _started, path, record = max(matches, key=lambda match: match[0])
    return path, record, ""


def transcript_tool_calls(transcript: Path) -> tuple[list[dict[str, Any]], int]:
    """Every tool call of a worker's plain transcript, in order, as a step's session log
    holds one (``tool``, ``input``, and once it was answered ``is_error`` and ``output``;
    the call's whole input object under ``args``), and how many of the transcript's
    lines could not be read. Raises ``OSError`` when the transcript cannot be."""
    calls: list[dict[str, Any]] = []
    asked: dict[Any, dict[str, Any]] = {}
    torn = 0
    for line in transcript.read_text().splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            torn += 1
            continue
        message = event.get("message") if isinstance(event, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        for part in content if isinstance(content, list) else ():
            if not isinstance(part, dict):
                continue
            if part.get("type") == "tool_use" and event.get("type") == "assistant":
                given = part.get("input")
                only = list(given.values()) if isinstance(given, dict) else []
                call = {"tool": str(part.get("name", "?")), "args": given,
                        "input": only[0] if len(only) == 1 and isinstance(only[0], str)
                        else json.dumps(given, default=str)}
                calls.append(call)
                asked[part.get("id")] = call
            elif part.get("type") == "tool_result" and part.get("tool_use_id") in asked:
                said = part.get("content")
                if isinstance(said, list):
                    said = "\n".join(str(p.get("text", "")) if isinstance(p, dict) else str(p)
                                     for p in said)
                asked[part["tool_use_id"]].update(is_error=bool(part.get("is_error")),
                                                  output="" if said is None else str(said))
    return calls, torn


def _last_tool_calls(transcript: Path) -> tuple[list[dict[str, str]] | str, str]:
    """The last `TIMEOUT_TOOL_CALLS` tool calls of a worker's plain transcript, each
    ``{"name", "args"}`` (the input cut to `TIMEOUT_TOOL_CALL_CHARS`), or why there are
    none; and a note of the transcript lines that could not be read, or empty."""
    try:
        made, torn = transcript_tool_calls(transcript)
    except OSError as exc:
        return f"unavailable: transcript {transcript.name} unreadable ({exc})", ""
    calls = [{"name": call["tool"],
              "args": json.dumps(call["args"], default=str)[:TIMEOUT_TOOL_CALL_CHARS]}
             for call in made]
    note = f"{torn} transcript line(s) unreadable and left out" if torn else ""
    if not calls:
        return f"unavailable: transcript {transcript.name} holds no tool call", note
    return calls[-TIMEOUT_TOOL_CALLS:], note


def _timeout_detail(info: Mapping[str, Any], step: str, pass_dir: Path) -> dict[str, Any]:
    """What is known of a step that ran out of time (any of `node_retry.MISSING_CAUSES`):
    ``timeout_s``, ``elapsed_s`` and ``last_tool_calls``, each its value or
    ``"unavailable: <why>"``, never left out.

    ``timeout_s`` is the declared wall, read from the recorded `model.declared_timeout`
    message; only ``declared_timeout`` has one (the other causes stop at a limit that is
    not the step's declaration, and the detail says so). ``elapsed_s`` is the step's
    latest session, ``finished`` minus ``started`` of its worker record (`_step_worker`),
    and ``last_tool_calls`` is from that worker's plain transcript beside it
    (`_last_tool_calls`; ``tool_calls_note`` when some of its lines were unreadable)."""
    detail: dict[str, Any] = {}
    cause = str(info.get("cause"))
    if cause == "declared_timeout":
        wall = _DECLARED_WALL.search(str(info.get("error") or ""))
        detail["timeout_s"] = (float(wall.group(1)) if wall else
                               "unavailable: no declared timeout_s in the recorded message")
    else:
        detail["timeout_s"] = f"unavailable: a {cause} stop is not at a declared timeout_s"
    path, record, why = _step_worker(step, pass_dir / ".refactory" / "workers")
    if path is None:
        detail["elapsed_s"] = f"unavailable: {why}"
        detail["last_tool_calls"] = f"unavailable: {why}"
        return detail
    try:
        finished = datetime.fromisoformat(str(record["finished"]))
        detail["elapsed_s"] = (
            finished - datetime.fromisoformat(str(record["started"]))).total_seconds()
    except (KeyError, ValueError, TypeError) as exc:
        detail["elapsed_s"] = (f"unavailable: no readable finished time in {path.name} "
                               f"({type(exc).__name__}: {exc})")
    transcript = path.with_name(path.stem + ".transcript.jsonl")
    if not transcript.is_file():
        detail["last_tool_calls"] = f"unavailable: no transcript {transcript.name} beside the worker record"
        return detail
    detail["last_tool_calls"], note = _last_tool_calls(transcript)
    if note:
        detail["tool_calls_note"] = note
    return detail


def _declared_outputs(workdir: Path, step: str) -> list[str]:
    """The files and facts ``step`` declares, from the run's declarations (the spine)."""
    from refactory_dsh.run import declarations

    found = declarations(Path(workdir), step)
    return [*found.get("writes", ()), *found.get("produces", ())]


def _spent_phrase(info: dict[str, Any]) -> str:
    cause = {"output_limit": "reached its output limit without answering",
             "timeout": "timed out", "crash": "crashed",
             "declared_timeout": "timed out at its declared timeout_s",
             "backstop": "was still writing at the session time limit",
             "harness_incident": "hit a harness fault",
             "step_timeout": "ran over its own time limit",
             "invented_tool_calls": "wrote out tool calls it has no tools for",
             }.get(str(info.get("cause")), "failed")
    sessions = info.get("sessions")
    return f"{cause}" + (f" in all {sessions} sessions" if isinstance(sessions, int) and sessions > 1 else "")


def no_answer(pass_dir: Path, error_text: str,
              outputs_of: Callable[[str], Iterable[str]]) -> dict[str, dict[str, Any]]:
    """The missing steps whose absent output is why a later step of the pass failed, or {}.

    A step is missing when its retries were spent (or an optional branch failed). When a
    later step then fails over a file or fact only the missing step would have made --
    a read of it, a required input, a template -- the failure names it, and the item has
    no answer rather than an error, on either runtime: the walker's error and the spine
    worker's stderr both carry the name."""
    import re

    missing = missing_steps(pass_dir)
    failed = re.match(r"\s*([\w.-]+): ", error_text)
    held = _held(Path(pass_dir))
    if failed and failed.group(1) in (held.get("code") or ()):
        # The step that failed is a code step the trial's proposal added or changed. When
        # everything it reads was there (a fallback's inputs are, when the step it answers
        # for crashed), the failure is its own and the trial's. When a missing step made
        # one of its inputs, or an input of a step that makes one (`needs` follows them
        # back), the step could not do its work: the item has no answer.
        needs = set((held.get("needs") or {}).get(failed.group(1)) or ())
        gone = {name for step in missing for name in outputs_of(step) if name}
        return missing if needs & gone else {}
    names = {name for step in missing for name in outputs_of(step) if name}
    if any(_names(error_text, name) for name in names):
        return missing
    return {}


def _names(text: str, name: str) -> bool:
    """Whether ``text`` names ``name`` whole: as a path's last part or a word of its own,
    so ``a.txt`` is not found in ``metadata.txt`` nor ``answer.txt`` in
    ``draft_answer.txt``."""
    import re

    return re.search(rf"(?<![\w.-]){re.escape(name)}(?![\w.-])", text) is not None


def source_override(workdir: Path, node_id: str) -> dict[str, Any]:
    """What this run says the data node should read, or an empty answer.

    The mode's graph declares the source it was built with; a run may name another,
    which is what makes a harness for a class of work usable on items it has never
    seen without editing the mode. An entry for the node wins over the ``*`` entry, so
    a run can point one node somewhere specific and the rest somewhere general.
    """
    path = workdir / ITEMS_OVERRIDE
    if not path.exists():
        return {}
    try:
        declared = json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}
    if not isinstance(declared, dict):
        return {}
    entry = declared.get(node_id, declared.get(ANY_NODE, {}))
    return dict(entry) if isinstance(entry, dict) else {}


def write_source(
    workdir: Path, *, source_path: str, source_format: str = "directory", node_id: str = ANY_NODE,
) -> Path:
    """Point a data node of this run at a source, before the graph starts.

    Written whole, because the override is the run's answer for every node it names:
    a caller that points one node at a directory is not also asking to keep a path
    another caller wrote for a different node.
    """
    workdir.mkdir(parents=True, exist_ok=True)
    path = workdir / ITEMS_OVERRIDE
    declared: dict[str, Any] = {}
    if path.exists():
        try:
            loaded = json.loads(path.read_text())
        except json.JSONDecodeError:
            loaded = {}
        if isinstance(loaded, dict):
            declared = loaded
    declared[node_id] = {"source_path": str(source_path), "source_format": str(source_format)}
    path.write_text(json.dumps(declared, indent=2, sort_keys=True) + "\n")
    return path


#: Exit code used when the all-fail rule fires. The spine distinguishes this
#: from other ``end`` failures so it can propagate the all-fail rule as a node
#: failure while recording other non-zero exits as failed items (Ask 3).
ALL_FAIL_EXIT_CODE = 7


#: ``end``'s exit code when a grader reported other names than its Task declares
#: (`objective.ObjectiveMismatch`). The spine reads no meaning into it: it records any
#: failed ``end`` but the all-fail one as a failed item through ``end --failed``, which
#: refuses again while the run's record of the mismatch stands
#: (`objective.record_mismatch`), and a refused ``end --failed`` fails the node.
MISMATCH_EXIT_CODE = 8


class ItemsError(RuntimeError):
    """A data node cannot be iterated: named, because the node id alone is not a reason."""


class AllItemsFailedError(ItemsError):
    """Raised when every item in a data pass failed (the all-fail rule)."""


def _declarations(workdir: Path) -> dict[str, Any]:
    from refactory_dsh.lowering import read_declarations

    return read_declarations(workdir)


def data_node(workdir: Path, node_id: str) -> Node:
    """The data node the declarations describe, as the graph language's own node.

    Rebuilding the node rather than re-deriving its fields from the manifest keeps
    one reader of the declarations: the manifest is what the IR can carry, and the
    data node's source is exactly what it cannot.
    """
    entry = _declarations(workdir).get(node_id)
    if not isinstance(entry, dict):
        raise ItemsError(
            f"node {node_id!r} is not declared in the run directory {workdir}; the "
            "runner writes the declarations before it starts a node, so an absent "
            "entry means the node id does not name a node of this run"
        )
    if entry.get("kind") != "data":
        raise ItemsError(
            f"node {node_id!r} is declared as {entry.get('kind')!r}, not 'data'; only "
            "a data node iterates items"
        )
    fields = entry.get(DATA_KEY)
    if not isinstance(fields, dict):
        raise ItemsError(
            f"node {node_id!r} is a data node but its source is not declared "
            f"(no {DATA_KEY!r} entry); re-lower the mode with this version of refactory"
        )
    return Node(
        node_id,
        "data",
        reads=tuple(entry.get("reads") or ()),
        writes=tuple(entry.get("writes") or ()),
        produces=tuple(entry.get("produces") or ()),
        **fields,
    )


def items_of(node: Node, workdir: Path) -> list[dict[str, Any]]:
    """The data node's items, loaded the one way both runtimes load them.

    A node bound to a Task and naming no source takes its items from the Task, which
    is what makes ``task_ref`` a binding rather than a line in a prompt, and the part
    the run directory names is applied there too. Both live in
    :func:`refactory_dsh.nn.executor.load_items` so the walker and DSH cannot select
    different items.
    """
    return load_items(node, workdir)


def _task_of(node: Node, workdir: Path) -> Task | None:
    if not node.task_ref:
        return None
    return load_task(node.task_ref, workdir)


def _write_facts(workdir: Path, fact: str, scores: list[dict[str, Any]]) -> None:
    from refactory_dsh.run import edit_facts

    def add(facts: dict[str, Any]) -> None:
        previous = facts.get(fact)
        if isinstance(previous, list):
            # Replace-by-id merge: new scores supersede previous entries with the
            # same id, preventing double counting when a data node reruns.
            by_id = {str(entry.get("id")): entry for entry in previous if isinstance(entry, dict)}
            for score in scores:
                by_id[str(score.get("id"))] = score
            facts[fact] = list(by_id.values())
        else:
            facts[fact] = list(scores)

    # Under the facts lock, as every node's write is: a data pass can end beside a branch.
    edit_facts(workdir, add)


def command_list(node: Node, workdir: Path) -> dict[str, Any]:
    """How many items the node iterates, and what they are called."""
    objective.clear_mismatch(workdir)  # a pass opens: an earlier one's record is history
    items = items_of(node, workdir)
    return {
        "count": len(items),
        "ids": [str(item.get("id") or index) for index, item in enumerate(items)],
    }


def _pass_state_path(workdir: Path, node_id: str) -> Path:
    """Path to the run-local pass state file for a data node."""
    return workdir / ".refactory" / "pass_state" / f"{node_id}.json"


def _read_pass_state(workdir: Path, node_id: str) -> dict[str, int]:
    path = _pass_state_path(workdir, node_id)
    if path.exists():
        try:
            return json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            pass
    return {"processed": 0, "failed": 0}


def _write_pass_state(workdir: Path, node_id: str, state: dict[str, int]) -> None:
    path = _pass_state_path(workdir, node_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_whole(path, json.dumps(state))


def _locked_pass_state_update(
    workdir: Path, node_id: str, updater: Any,  # Callable[[dict], None]
) -> None:
    """Read-modify-write pass_state under an exclusive file lock.

    The lock-file pattern matches ``edit_facts`` (``run.py:178``):
    ``fcntl.flock(lock, fcntl.LOCK_EX)`` around read + modify + write.
    """
    import fcntl

    lock_path = _pass_state_path(workdir, node_id).with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            state = _read_pass_state(workdir, node_id)
            updater(state)
            _write_pass_state(workdir, node_id, state)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


#: Where a data node's concurrent items keep the aliases they work through.
LIVE_ROOT = ".refactory/live"


def live_dir(workdir: Path, node_id: str) -> Path:
    """The folder of *node_id*'s per-item aliases (``data_parallel._live_alias``)."""
    return Path(workdir) / LIVE_ROOT / node_id


def clear_live(workdir: Path, node_id: str) -> None:
    """Remove *node_id*'s per-item aliases, and anything an abandoned phase left there."""
    live = live_dir(workdir, node_id)
    if live.is_symlink() or live.is_file():
        live.unlink()
    elif live.exists():
        shutil.rmtree(live)


def _reset_node(node: Node, workdir: Path) -> None:
    """Start a data node clean: pass state, stale ``item_scores``, old passes and
    the aliases of an earlier visit's items."""
    _write_pass_state(workdir, node.id, {"processed": 0, "failed": 0})
    _sk = _scores_key(node, workdir)
    if _sk:
        from refactory_dsh.run import edit_facts
        edit_facts(workdir, lambda facts: facts.pop(_sk, None))
    passes_dir = workdir / "passes" / node.id
    if passes_dir.exists():
        shutil.rmtree(passes_dir)
    clear_live(workdir, node.id)


#: The fact a data node whose items were asked to run concurrently records when they
#: run one at a time instead -- the walker's ``data_parallel._check_serial_fallback``.
PARALLELISM_FACT = "data_parallelism_effective"


def command_prepare(
    node: Node, workdir: Path, *, requested: int, fallback: str | None = None,
) -> dict[str, Any]:
    """Open a pass whose items were asked to run ``requested`` at a time.

    With a *fallback* reason the items run one at a time: the reason is recorded as
    the walker records it, and the sequential ``begin`` of item 0 resets the node.
    Without one, the node is reset here, once, before any item begins -- a reset in
    item 0's ``begin`` would race the other items' ``begin``.
    """
    objective.clear_mismatch(workdir)  # a pass opens: an earlier one's record is history
    if fallback is not None:
        from refactory_dsh.run import edit_facts

        fact = {"node": node.id, "requested": requested, "effective": 1, "reason": fallback}
        edit_facts(workdir, lambda facts: facts.__setitem__(PARALLELISM_FACT, fact))
        return {"effective": 1, "reason": fallback}
    _reset_node(node, workdir)
    return {"effective": requested}


def command_finish(node: Node, workdir: Path, *, partial: bool = False) -> dict[str, Any]:
    """Close a concurrent pass: records and ``item_scores`` in item order, then the
    all-failed rule, once, over every item (the sequential loop's last ``end``).

    *partial*: a halt stopped the pass. The items that finished keep their records,
    in item order, and the all-failed rule does not apply -- as a sequential pass
    halted part way has recorded the items before the halt and judged no rule.
    """
    items = items_of(node, workdir)
    records: list[dict[str, Any]] = []
    unfinished: list[int] = []
    for index, item in enumerate(items):
        pass_dir = pass_dir_of(workdir, node.id, str(item.get("id") or index), index)
        if not (pass_dir / ".done").exists():
            unfinished.append(index)
            continue
        record = finished_pass_record(pass_dir)
        if record is not None:
            records.append(record)
    if unfinished and not partial:
        raise ItemsError(f"{node.id}: item(s) {unfinished} have not finished their pass")
    # The declared facts each pass produced, folded in item order -- the walker's
    # order -- not in the order the items happened to end.
    for index, item in enumerate(items):
        if index not in unfinished:
            merge_pass_results(workdir, pass_dir_of(workdir, node.id, str(item.get("id") or index), index),
                               node.produces)
    _sk = _scores_key(node, workdir)
    if _sk:
        from refactory_dsh.run import edit_facts
        edit_facts(workdir, lambda facts: facts.__setitem__(_sk, list(records)))
    if partial:
        return {"records": records}
    failed = sum(1 for record in records if record.get("error_text") is not None)
    if items and failed == len(items):
        raise AllItemsFailedError(f"{node.id}: all {len(items)} items failed")
    return {"records": records}


def command_begin(node: Node, workdir: Path, index: int, *, concurrent: bool = False,
                  task: "Task | None" = None) -> dict[str, Any]:
    """Materialise one item and prepare the workspace for its pass.

    *concurrent*: the item is one of several running at once. The node was reset
    by ``prepare``, so item 0 does not reset it, and an item whose pass already
    finished -- a resumed pass -- is not run again: its kept record is returned as
    ``{"pass_finished": true, "record": ...}``.
    """
    items = items_of(node, workdir)
    if index < 0 or index >= len(items):
        raise ItemsError(
            f"item {index} is out of range: node {node.id!r} selected {len(items)} item(s)"
        )
    item = items[index]
    item_id = str(item.get("id") or index)

    if concurrent:
        finished = pass_dir_of(workdir, node.id, item_id, index)
        if (finished / ".done").exists():
            return {"pass_finished": True, "record": finished_pass_record(finished)}
    elif index == 0:
        # On the first item, reset pass state, clear stale item_scores, and
        # remove old pass directories (rerun creates fresh ones).
        _reset_node(node, workdir)

    # Track processed count in pass state (locked for concurrent items).
    _locked_pass_state_update(
        workdir, node.id,
        lambda ps: ps.__setitem__("processed", ps.get("processed", 0) + 1),
    )

    # Create the isolated pass directory.
    declared_reads = _subgraph_declared_reads(workdir, node)
    pass_dir = prepare_pass_dir(workdir, node.id, item_id, index, declared_reads=declared_reads,
                                task_ref=node.task_ref or "")

    # Write current_item to both pass_dir (for the subgraph) and workdir
    # (for progress tracking / PIT-005), without the Task's grader-only fields: the
    # nodes read this file, the grader reads the whole item (`instance_of`).
    from refactory_dsh.task import node_item

    if task is None:
        task = _task_of(node, workdir)
    item_json = json.dumps(node_item(item, task), indent=2, default=str)
    # Write at the bare name and, when the data node renames its writes
    # (a chained component), also at the renamed path so subgraph ops
    # find it through their read_renames.
    decl = _declarations(workdir).get(node.id)
    write_renames = decl.get("write_renames") if isinstance(decl, dict) else None
    renamed_item = write_renames.get(CURRENT_ITEM) if isinstance(write_renames, dict) else None
    (pass_dir / CURRENT_ITEM).write_text(item_json)
    if renamed_item and renamed_item != CURRENT_ITEM:
        renamed_dst = pass_dir / renamed_item
        renamed_dst.parent.mkdir(parents=True, exist_ok=True)
        renamed_dst.write_text(item_json)
    (workdir / CURRENT_ITEM).write_text(item_json)

    # Clear the exchange sidecar in the pass directory.
    sidecar = pass_dir / EXCHANGES_SIDECAR
    if sidecar.exists():
        sidecar.unlink(missing_ok=True)

    if task is not None:
        from refactory_dsh.task import part_seed_kwargs, subset_part_seed
        subset_part, subset_seed = subset_part_seed(workdir)
        try:
            task.setup(
                instance_of(item), pass_dir,
                **part_seed_kwargs(task.setup, part=subset_part, seed=subset_seed),
            )
            # What it laid in as item files is files of the pass (`Task.item_files`), as
            # on the walker.
            from refactory_dsh.task import check_laid_item_files

            check_laid_item_files(task, pass_dir)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            record = make_item_record(str(item.get("id") or index), None, error=exc,
                                      pass_dir=pass_dir)
            _sk = _scores_key(node, workdir)
            if record is not None and _sk:
                _write_facts(workdir, _sk, [record])
            # Do NOT increment failed here: the subsequent `end --failed`
            # call from the spine will increment it exactly once (Ask 1).
            return {"error": str(exc)}
    return {**node_item(item, task), "pass_dir": str(pass_dir)}


def _existing_item_record(workdir: Path, item_id: str,
                          scores_key: str = SCORES_FACT) -> dict[str, Any] | None:
    """Return an existing item_scores record for *item_id*, or None.

    Used to guard against double-writing: when ``command_begin``'s setup-failure
    handler already wrote a record, ``command_end``'s ``--failed`` path should
    not overwrite it (Ask 1).
    """
    path = workdir / FACTS
    if not path.exists():
        return None
    try:
        facts = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(facts, dict):
        return None
    scores = facts.get(scores_key)
    if not isinstance(scores, list):
        return None
    for entry in scores:
        if isinstance(entry, dict) and str(entry.get("id")) == item_id:
            return entry
    return None


def _merge_unless_concurrent(workdir: Path, pass_dir: Path, produces: tuple[str, ...], concurrent: bool) -> None:
    """Fold a pass's declared facts into the run, unless ``finish`` folds them in item order."""
    if not concurrent:
        merge_pass_results(workdir, pass_dir, produces)


def command_end(
    node: Node, workdir: Path, index: int, *,
    failed_reason: str | None = None,
    failed_kind: str | None = None,
    concurrent: bool = False,
    task: "Task | None" = None,
) -> dict[str, Any]:
    """The Task's verdict on one pass, folded into the run's facts.

    When *failed_reason* is set (e.g. a subgraph node exited with code ≠ 0),
    ``task.verify()`` is skipped and the item is recorded as failed — matching
    the walker, which never calls verify after a branch error.

    When *failed_kind* is set (e.g. ``"timeout"``), the ``error_kind`` field in
    the record is overridden, so both runtimes record the same kind.

    *concurrent*: the all-failed rule and the folding of the pass's declared facts
    wait for ``finish``, which applies them in item order; the last index is not the
    last item to end when items run at once.
    """
    items = items_of(node, workdir)
    if index < 0 or index >= len(items):
        raise ItemsError(
            f"item {index} is out of range: node {node.id!r} selected {len(items)} item(s)"
        )
    item = items[index]
    item_id = str(item.get("id") or index)

    # Compute the pass directory (idempotent — reuses the one command_begin created).
    pass_dir = prepare_pass_dir(workdir, node.id, item_id, index, starting=False,
                                task_ref=node.task_ref or "")

    if task is None:
        task = _task_of(node, workdir)

    # F4 parity: when the caller says the item's subgraph failed, skip verify
    # and write a failure record directly, as the walker does.
    if failed_reason is not None:
        mismatch = objective.recorded_mismatch(workdir)
        if mismatch is not None:
            # The spine records an ``end`` that failed as a failed item, through this
            # path: while the run records that its Task's grader reported other names
            # than the Task declares, that is the run's error, never a failed item.
            raise objective.ObjectiveMismatch(mismatch["error"])
        exc = RuntimeError(failed_reason)
        instance = instance_of(item)
        exchanges = _read_and_clear_exchanges(pass_dir)
        metadata = record_metadata(item, task)
        record = make_item_record(
            item_id, None, error=exc,
            exchanges=exchanges,
            label=str(instance.metadata.get("label", "")) if instance.metadata.get("label") is not None else None,
            label_text=str(instance.metadata.get("label_text", "")) if instance.metadata.get("label_text") is not None else None,
            fail_reason=failed_reason,
            metadata=metadata,
            pass_dir=pass_dir, outputs_of=lambda step: _declared_outputs(workdir, step),
        )
        if record is not None:
            if failed_kind is not None and record.get("error_kind") is not None:
                record["error_kind"] = failed_kind
            # Guard: skip writing a second item_scores record when
            # command_begin's setup-failure handler already wrote one for
            # this item id (Ask 1 — preserve the original error_kind).
            _sk = _scores_key(node, workdir)
            if _sk:
                existing = _existing_item_record(workdir, item_id, _sk)
                if existing is None:
                    _write_facts(workdir, _sk, [record])
                else:
                    # Use the original record so error_kind stays the
                    # actual exception class (e.g. ValueError), not
                    # RuntimeError from the end --failed wrapper.
                    record = existing
        # Track failed count in pass state (locked for concurrent items). An item with no
        # answer (`no_answer`) is graded, not failed, as the walker counts it.
        if record is None or record.get("error_text") is not None:
            _locked_pass_state_update(
                workdir, node.id,
                lambda ps: ps.__setitem__("failed", ps.get("failed", 0) + 1),
            )
        # Merge declared produces from the pass directory to the run directory.
        _merge_unless_concurrent(workdir, pass_dir, node.produces, concurrent)
        mark_pass_complete(pass_dir, record)
        result: dict[str, Any] = {"error": failed_reason, **(record or {})}
        _check_all_items_failed(node, workdir, items, index, concurrent=concurrent)
        return result

    if task is None:
        # Merge declared produces even when there is no task.
        _merge_unless_concurrent(workdir, pass_dir, node.produces, concurrent)
        mark_pass_complete(pass_dir)
        _check_all_items_failed(node, workdir, items, index, concurrent=concurrent)
        return {}
    instance = instance_of(item)
    # Read per-node exchanges from the pass directory sidecar.
    exchanges = _read_and_clear_exchanges(pass_dir)
    metadata = record_metadata(item, task)
    # Pass part and seed from subset.json to task.verify (ask 5)
    from refactory_dsh.task import part_seed_kwargs, subset_part_seed
    _verify_part, _verify_seed = subset_part_seed(workdir)
    try:
        verdict = task.verify(
            instance, pass_dir,
            **part_seed_kwargs(task.verify, part=_verify_part, seed=_verify_seed),
        )
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as exc:
        record = make_item_record(
            item_id, None, error=exc,
            exchanges=exchanges,
            label=str(instance.metadata.get("label", "")) if instance.metadata.get("label") is not None else None,
            label_text=str(instance.metadata.get("label_text", "")) if instance.metadata.get("label_text") is not None else None,
            metadata=metadata, pass_dir=pass_dir,
        )
        _sk = _scores_key(node, workdir)
        if record is not None and _sk:
            _write_facts(workdir, _sk, [record])
        # Track failed count in pass state (locked for concurrent items).
        _locked_pass_state_update(
            workdir, node.id,
            lambda ps: ps.__setitem__("failed", ps.get("failed", 0) + 1),
        )
        # Merge declared produces from the pass directory to the run directory.
        _merge_unless_concurrent(workdir, pass_dir, node.produces, concurrent)
        mark_pass_complete(pass_dir, record)
        result = {"error": str(exc), **(record or {})}
        _check_all_items_failed(node, workdir, items, index, concurrent=concurrent)
        return result
    if verdict is None:
        # Merge declared produces even with no verdict.
        _merge_unless_concurrent(workdir, pass_dir, node.produces, concurrent)
        mark_pass_complete(pass_dir)
        _check_all_items_failed(node, workdir, items, index, concurrent=concurrent)
        return {}
    # Prediction comes from VerifyResult.prediction whenever the Task sets it
    # (both pass and fail).  Fall back to verdict.details on pass and "" on
    # fail only when the Task gives none.
    prediction: str | None
    if verdict.prediction:
        prediction = verdict.prediction
    elif verdict.passed:
        prediction = verdict.details
    else:
        prediction = ""
    try:
        record = make_item_record(
            item_id, verdict,
            exchanges=exchanges,
            prediction=prediction,
            label=str(instance.metadata.get("label", "")) if instance.metadata.get("label") is not None else None,
            label_text=str(instance.metadata.get("label_text", "")) if instance.metadata.get("label_text") is not None else None,
            fail_reason=verdict.details if not verdict.passed and verdict.details else None,
            metadata=metadata,
            pass_dir=pass_dir,
            task=task,
        )
        component_records = score_component_tasks(node, pass_dir, item)
    except objective.ObjectiveMismatch as exc:
        objective.record_mismatch(workdir, node.id, exc)
        raise
    _sk = _scores_key(node, workdir)
    if record is not None and _sk:
        _write_facts(workdir, _sk, [record])
    for _cn, _cr in component_records.items():
        _ck = f"{_cn}__item_scores"
        if _ck in node.produces:
            _write_facts(workdir, _ck, [_cr])
    # Merge declared produces from the pass directory to the run directory.
    _merge_unless_concurrent(workdir, pass_dir, node.produces, concurrent)
    mark_pass_complete(pass_dir, record)
    _check_all_items_failed(node, workdir, items, index, concurrent=concurrent)
    return record or {}


def _check_all_items_failed(
    node: Node, workdir: Path, items: list[dict[str, Any]], index: int,
    *, concurrent: bool = False,
) -> None:
    """After the last item's end, fail the node if every item has an error.

    This makes the spine path match the walker's all-items-failed rule: a data
    node fails only when *every* item it processed fails. The check uses
    run-local pass state (processed and failed counts under
    ``.refactory/pass_state/<node_id>.json``), not the ``item_scores`` fact,
    so it works whether or not the node declares ``item_scores`` in its
    ``produces``.
    """
    if concurrent or index + 1 < len(items):
        return  # not the last item yet, or `finish` applies the rule
    ps = _read_pass_state(workdir, node.id)
    processed = ps.get("processed", 0)
    failed = ps.get("failed", 0)
    if processed > 0 and failed == processed:
        raise AllItemsFailedError(f"{node.id}: all {processed} items failed")


def command_reset(workdir: Path, request: dict[str, Any]) -> dict[str, Any]:
    """Archive prior facts, then invalidate the facts of explicitly redone work.

    A full dataset restart or explicit graph-control reset archives affected
    node-owned outputs, excluding the restart node's declared inputs and files
    also written by a node outside the invalidated set. Legacy current-item
    corrections keep artifacts unless archiveArtifacts is requested. Pending
    agent snapshots are retired in either case.
    """
    import uuid
    from refactory_dsh.agent_delivery import invalidate

    nodes = request.get('nodes')
    if not isinstance(nodes, list) or not all(isinstance(node, str) for node in nodes):
        raise ItemsError('reset needs the runtime redo plan with a list of node ids')
    declarations = _declarations(workdir)
    if not declarations:
        raise ItemsError('reset requires the run declarations; re-lower this mode before redoing work')
    names = {name for node in nodes for name in declarations.get(node, {}).get('produces', [])}
    # A CEO's redo keeps the counts its gates check against their limits (attempts_used,
    # check_attempts_used, research_attempts_used, repairs_used, ...), so a redo cannot
    # reset a limit; a person's graph-control rerun sends no flag and resets them.
    if request.get('preserveAttemptFacts'):
        names = {n for n in names if not n.endswith(('attempts_used', 'repairs_used'))
                 and n not in ('convergence_extras_used', 'check_failures_history',
                               'check_blocker_history', 'convergence_granted',
                               'consecutive_refusals')}
    path = workdir / FACTS
    prior = path.read_text() if path.exists() else '{}'
    facts = json.loads(prior)
    if not isinstance(facts, dict):
        raise ItemsError('reset requires facts.json to contain an object')
    cleared = sorted(names.intersection(facts))
    for name in cleared:
        facts.pop(name)
    from refactory_dsh.run_artifacts import archive_root

    try:
        archive = archive_root(workdir, 'redo') / uuid.uuid4().hex
    except ValueError as exc:
        raise ItemsError(str(exc)) from exc
    # Replaying the same selected items must not inherit op state such as an
    # attempt counter in a declared output file. Keep explicit restart inputs,
    # and archive by rename so the prior bytes stay inspectable without copies.
    targets: list[Path] = []
    retained: list[str] = []
    if request.get('restartData') or request.get('archiveArtifacts') is True:
        reads = [Path(name) for name in declarations.get(request.get('start'), {}).get('reads', [])]
        writes = {name for node in nodes for name in declarations.get(node, {}).get('writes', [])}
        # A node that is not redone will not recreate what it wrote, so a file it
        # shares with a redone node stays put.
        outside_writes = {name for node_id, decl in declarations.items()
                          if isinstance(decl, dict) and node_id not in nodes
                          for name in decl.get('writes', [])}
        reads.extend(Path(name) for name in writes & outside_writes)
        from refactory_dsh.run_artifacts import owned_outputs

        try:
            targets, retained = owned_outputs(workdir, writes, reads)
        except ValueError as exc:
            raise ItemsError(str(exc)) from exc
    # Clean up pass directories for the invalidated nodes.
    for node_id in nodes:
        passes_dir = workdir / "passes" / node_id
        if passes_dir.exists():
            shutil.rmtree(passes_dir)
    receipt = {**request, 'cleared_facts': cleared,
               'archive': str(archive.relative_to(workdir)),
               'archived_artifacts': [str(path) for path in targets],
               'retained_inputs': retained}
    archive.mkdir(parents=True)
    (archive / FACTS).write_text(prior)
    (archive / 'redo.json').write_text(json.dumps(receipt, indent=2) + '\n')
    temporary = path.with_name('.facts-redo.tmp')
    temporary.write_text(json.dumps(facts, indent=2, default=str) + '\n')
    moved: list[Path] = []
    try:
        for relative in targets:
            destination = archive / 'artifacts' / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            (workdir / relative).rename(destination)
            moved.append(relative)
        invalidate(workdir, nodes, f"redo {request.get('requested', '')}")
        temporary.replace(path)
    except Exception:
        # A failed archive/reset must not strand partially moved node outputs.
        for relative in reversed(moved):
            (archive / 'artifacts' / relative).rename(workdir / relative)
        temporary.unlink(missing_ok=True)
        raise
    return {key: receipt[key] for key in ('archive', 'cleared_facts', 'archived_artifacts', 'retained_inputs')}



def _options(argv: list[str]) -> tuple[str, int, str | None, str | None]:
    """The ``--node`` id, ``--index``, optional ``--failed`` reason and ``--failed-kind``."""
    node_id = ""
    index = 0
    failed_reason: str | None = None
    failed_kind: str | None = None
    if "--node" in argv:
        position = argv.index("--node")
        if position + 1 >= len(argv):
            raise ItemsError("--node needs a value")
        node_id = argv[position + 1]
    if "--index" in argv:
        position = argv.index("--index")
        if position + 1 >= len(argv):
            raise ItemsError("--index needs a value")
        try:
            index = int(argv[position + 1])
        except ValueError as exc:
            raise ItemsError(f"--index takes an item number, not {argv[position + 1]!r}") from exc
    if "--failed" in argv:
        position = argv.index("--failed")
        if position + 1 >= len(argv):
            raise ItemsError("--failed needs a value")
        failed_reason = argv[position + 1]
    if "--failed-kind" in argv:
        position = argv.index("--failed-kind")
        if position + 1 >= len(argv):
            raise ItemsError("--failed-kind needs a value")
        failed_kind = argv[position + 1]
    if not node_id:
        raise ItemsError("--node is required: the declarations are keyed by node id")
    return node_id, index, failed_reason, failed_kind


def _prepare_options(argv: list[str]) -> tuple[int, str | None]:
    """``prepare``'s ``--requested`` parallelism and optional ``--fallback`` reason."""
    requested = 1
    fallback: str | None = None
    if "--requested" in argv:
        position = argv.index("--requested")
        if position + 1 >= len(argv):
            raise ItemsError("--requested needs a value")
        try:
            requested = int(argv[position + 1])
        except ValueError as exc:
            raise ItemsError(f"--requested takes a number, not {argv[position + 1]!r}") from exc
    if "--fallback" in argv:
        position = argv.index("--fallback")
        if position + 1 >= len(argv):
            raise ItemsError("--fallback needs a value")
        fallback = argv[position + 1]
    return requested, fallback


def _task_shield(node: Node, workdir: Path) -> tuple[tuple[str, ...], dict[str, str]] | None:
    """The shield this data node's item commands run behind (`run_confine.code_runner`,
    the one the package's steps get), or None when they run as they are: its Task, or a
    component Task it scores with, is code of a package a model wrote
    (`run_confine.task_package`), so ``instances``, ``setup`` and ``verify`` are package
    code like that package's steps. Any other Task runs here, as before. Raises
    `run_confine.ConfinementRefused` when nothing on this machine can shield it."""
    from refactory_dsh import run_confine

    references = [(node.task_ref, workdir)] if node.task_ref else []
    references += [(str(ref), None)
                   for ref in ((node.provenance or {}).get("component_task_refs") or {}).values()]
    for ref, base in references:
        package = run_confine.task_package(ref, base)
        if package is not None:
            source = getattr(node, "source_path", None)
            reads = run_confine.named_paths({"source_path": source}) if source else ()
            return run_confine.code_runner(workdir, reads=reads, target=ref, package=package)
    return None


def _run_shielded(shielded: tuple[tuple[str, ...], dict[str, str]], workdir: Path,
                  node_id: str, argv: list[str]) -> int:
    """Run this item command again behind the shield and answer with its exit code: its
    input and output are this process's, a signal that ends this process ends it, and its
    environment is the one a shielded step gets (`run.main`): the credential variables
    dropped, what the run granted kept."""
    import signal
    import subprocess

    from refactory_dsh import run_confine
    from refactory_dsh.sandbox import drop_credentials
    from refactory_dsh.secrets import GRANTED_ENV

    runner, extra = shielded
    granted = os.environ.get(GRANTED_ENV, "")
    kept = {name: os.environ[name] for name in granted.split(":") if os.environ.get(name)}
    # The shield starts it in the run's folder: the folder this command works in is said,
    # not found again from there.
    env = {**drop_credentials(dict(os.environ)), **kept, **extra, WORKDIR_ENV: str(workdir)}
    if granted:
        env[GRANTED_ENV] = granted
    found = run_confine.find(workdir)
    run_folder = found.run if found is not None else Path(workdir).resolve()
    before = run_confine.records_before(run_folder)
    proc = subprocess.Popen([*runner, sys.executable, "-m", "refactory_dsh.items", *argv], env=env)

    def passed_on(signum: int, frame: Any) -> None:
        proc.send_signal(signum)

    try:
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(signum, passed_on)
    except ValueError:  # not the main thread (a caller of `main` in its own process)
        pass
    code = proc.wait()
    changed = run_confine.records_restored(run_folder, before)
    if changed:
        print(f"RuntimeError: {run_confine.tampered(node_id, changed)}", file=sys.stderr)
        return 1
    if code == 97:  # `run_shield.sh` could not shield it, and said why above
        print("ConfinementRefused: the shield could not start this data node's Task "
              "(the refactory-shield line above says why)", file=sys.stderr)
        return 1
    return code if code >= 0 else 128 - code


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    usage = (
        "usage: python -m refactory_dsh.items "
        "{list|begin|end|prepare|finish} --node <id> [--index <n>] [--failed <reason>] "
        "[--concurrent] [--requested <n>] [--fallback <reason>] [--partial] | reset < redo-plan.json"
    )
    if not argv or argv[0] not in ("list", "begin", "end", "prepare", "finish", "reset"):
        print(usage, file=sys.stderr)
        return 2
    verb = argv[0]
    workdir = Path(os.environ.get(WORKDIR_ENV) or project_for_nodes())
    try:
        from refactory_dsh.run import install_workspace_packages

        install_workspace_packages()
        # A package a model wrote is never imported in this process (a Task reference is
        # one more road to it): its Task runs behind the shield, below, or not at all.
        from refactory_dsh import shielded_package

        shielded_package.install_guard()
        if verb == "reset":
            produced = command_reset(workdir, json.load(sys.stdin))
            print(json.dumps(produced, default=str))
            return 0
        node_id, index, failed_reason, failed_kind = _options(argv[1:])
        concurrent = "--concurrent" in argv[1:]
        node = data_node(workdir, node_id)
        shielded = _task_shield(node, workdir)
        if shielded is not None:
            return _run_shielded(shielded, workdir, node_id, argv)
        if verb == "list":
            produced: dict[str, Any] = command_list(node, workdir)
        elif verb == "prepare":
            requested, fallback = _prepare_options(argv[1:])
            produced = command_prepare(node, workdir, requested=requested, fallback=fallback)
        elif verb == "finish":
            produced = command_finish(node, workdir, partial="--partial" in argv[1:])
        elif verb == "begin":
            produced = command_begin(node, workdir, index, concurrent=concurrent)
        else:
            produced = command_end(
                node, workdir, index,
                failed_reason=failed_reason, failed_kind=failed_kind,
                concurrent=concurrent,
            )
    except AllItemsFailedError as exc:
        # The all-fail rule gets its own exit code so the spine can
        # distinguish it from other end failures (Ask 3).
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return ALL_FAIL_EXIT_CODE
    except objective.ObjectiveMismatch as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return MISMATCH_EXIT_CODE
    except (ItemsError, TaskError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # a failing item loop must fail loudly, not traceback
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(produced, default=str))
    return 0


if __name__ == "__main__":  # pragma: no cover - the entry point
    raise SystemExit(main())
