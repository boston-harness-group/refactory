"""Run one refactory node, from the command line.

    python -m refactory_dsh.run <module>:<function>

The runtime hands a node its own declaration under ``DSH_WORKFLOW_NODE`` and knows
nothing about the graph that invoked it, so this runner builds the same context the
walking executor builds and invokes the same callable. A deterministic node's whole
contract is: read the files you declared, write the files you declared, return the
facts you declared, and (for a gate) print your verdict.

The verdict is the **last non-empty stdout line**, which is how the spine routes a
gate. A gate that says why (a :class:`~refactory_dsh.nn.Verdict` with a reason) has
the reason printed on the lines before it, and the spine hands that to the node a
reloop goes back to and to the CEO. So a gate logs to stderr: anything else it
printed to stdout would be read as part of its reason.

Exit codes
----------
- 0: success.
- 1: general node failure (any exception except ``BuildLoopStop``).
- 2: usage error.
- 3: build-loop limit stop (``BuildLoopStop``).  The spine maps this to
  status ``failed`` when the ``--- refactory failure ---`` marker is present
  in stderr.  ``format_failure_detail`` prints reason-first text after the
  marker so the spine keeps the reason, not the tail.
"""

from __future__ import annotations

import copy
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from refactory_dsh.lowering import DECLARATIONS, KNOBS_ENV
from refactory_dsh.nn import RunContext
from refactory_dsh.nn.resolve import resolve

#: Where the facts a run produced are collected, so the Python side can score a run
#: that DSH executed. This file is the runtime boundary.
FACTS = "facts.json"

#: Taken while a node writes the facts it produced. A fork's branches run at once on
#: the spine -- the check beside its reviews, for one -- and each reads the facts when
#: it starts and writes them when it finishes, so each writes back only what it changed.
FACTS_LOCK = ".refactory/facts.lock"

#: The spine passes each node its own declaration under this name.
NODE_ENV = "DSH_WORKFLOW_NODE"

#: The working directory the command runs in, if the runtime says so explicitly.
WORKDIR_ENV = "REFACTORY_WORKDIR"

#: The most of a gate's reason the runner prints, marker included. It is the spine's
#: own limit (``REASON_LIMIT`` in workflow-spine's ``execute.ts``): a whole check log
#: printed ahead of the verdict could crowd the verdict out of the stdout the shell
#: captures, and the spine would route on a line of the log.
REASON_LIMIT = 4_000


#: How much of each file a gate read is said to a step its reason goes to, when that
#: step cannot see the file (:func:`with_unseen_reads`). The files are added where the
#: step's prompt is made, after the gate's reason: the reason is never cut for them.
UNSEEN_FILE_CHARS = 1_500
#: The heading a gate's send-back goes under, at the end of its reason.
REDO_HEADING = "## Why this step is being redone"
#: What a gate says there (:func:`sent_back`), and how a step's delivery finds which gate
#: sent it back, and on which verdict (:func:`with_unseen_reads`).
_SENT_BACK = re.compile(r"(?:\A|\n\n)" + re.escape(REDO_HEADING)
                        + r"\nGate `([^`\n]+)` sent this step back \(`([^`\n]+)`\)"
                          r"( without giving a reason)?\.\s*\Z")


def _adds_nothing(text: str, reason: str, label: str) -> bool:
    """Whether a file says nothing beyond a gate's reason: it is the reason, or the
    reason with the verdict around it (a verdict gate's file, whose reason is the file
    less its verdict word, `snippet.parse_verdict`). Compared whitespace-blind; a reason
    that is merely contained in a longer file does not make the file redundant."""
    from refactory_dsh.snippet import SnippetError, parse_verdict

    def same(a: str, b: str) -> bool:
        return " ".join(a.split()) == " ".join(b.split())

    if same(text, reason):
        return True
    try:
        parsed = parse_verdict(text, [label])
    except SnippetError:
        return False
    return parsed is not None and same(parsed[1], reason)


def _unseen_files(files: Any, reason: str, label: str, workdir: Path) -> list[str]:
    """What a step is told of each of ``files`` a gate read: up to
    :data:`UNSEEN_FILE_CHARS` of its text under its name; a file that is not text by
    name only; nothing of one that is not in the run directory, or that adds nothing
    beyond the gate's ``reason`` (`_adds_nothing`)."""
    root = Path(workdir).resolve()
    shown: list[str] = []
    for name in dict.fromkeys(str(n) for n in files or () if n):
        path = (root / name).resolve()
        if root not in path.parents or not path.is_file():
            continue
        try:
            data = path.read_bytes()
        except OSError:
            continue
        try:
            text = data.decode("utf-8").strip()
        except UnicodeDecodeError:
            text = None
        if text is None or "\x00" in text:
            shown.append(f"`{name}`: not text ({len(data)} bytes), so it is not shown here.")
            continue
        if reason and _adds_nothing(text, reason, label):
            continue
        if len(text) > UNSEEN_FILE_CHARS:
            text = (text[:UNSEEN_FILE_CHARS]
                    + f"\n… ({len(text) - UNSEEN_FILE_CHARS} more characters) …")
        shown.append(f"`{name}`:\n{text or '(empty)'}")
    return shown


def sent_back(verdict: Any, gate: str, blind: Any, workdir: Path) -> Any:
    """``verdict``, its reason ending with the line that says which gate sent the step
    back, when its label is a reloop whose reason goes to a step that cannot see what
    the gate read (``blind``: the gate's own entry of `nn.loops.blind_reloops`).

    A gate's reason is all a reloop hands the steps it goes to. When such a step is not
    handed the gate's inputs either, a bare ``reloop`` re-ran it with exactly the input
    it had (B-s44): so the gate names itself under :data:`REDO_HEADING`, and each step's
    delivery adds the files that step cannot see (:func:`with_unseen_reads`). Any other
    label, a reloop every step of which sees the gate's files, and a reason that leaves
    no step a file to be shown (`_unseen_files`) change nothing. Both runtimes apply it
    the same way: the spine's runner below, the walker in ``_visit_gate``."""
    from refactory_dsh.nn import Verdict

    if not isinstance(verdict, str) or not verdict.strip() or not isinstance(blind, dict):
        return verdict
    label = verdict.strip()
    steps = blind.get(label.lower())
    if not isinstance(steps, dict) or not steps:
        return verdict
    reason = str(getattr(verdict, "reason", "") or "").strip()
    if reason and not any(_unseen_files(files, reason, label, workdir) for files in steps.values()):
        return verdict
    line = (f"{REDO_HEADING}\nGate `{gate}` sent this step back (`{label}`)"
            + ("." if reason else " without giving a reason."))
    out = Verdict(str(verdict), reason="\n\n".join(part for part in (reason, line) if part))
    if hasattr(verdict, "_fn_stdout"):
        out._fn_stdout = verdict._fn_stdout  # type: ignore[attr-defined]
    return out


def with_unseen_reads(feedback: str, unseen: Any, workdir: Path) -> str:
    """``feedback`` (what a gate's verdict handed a step) as that step is told it:
    followed by the files the gate read that this step cannot see (``unseen``:
    ``{gate: {condition: [files]}}``, the step's own side of `nn.loops.blind_reloops`).

    Decided for the step that receives it, since one reason goes to several: a file
    this step reads or wrote is not among ``unseen``, so it is not repeated. Each file
    is added once, up to :data:`UNSEEN_FILE_CHARS` of it, unless it adds nothing beyond
    the reason (`_adds_nothing`: a verdict gate's reason is its file less the verdict
    word); a file that is not text is named, never shown. A step with nothing to be
    shown is told the reason alone, as a step of a wired loop is. Feedback no gate
    signed (:func:`sent_back`) is returned as it is. Both runtimes deliver through here
    (`worker_node.execute`, the walker's ``_visit_agent``)."""
    found = _SENT_BACK.search(feedback or "")
    if found is None:
        return feedback
    gate, label = found.group(1), found.group(2)
    reason = feedback[:found.start()].strip()
    shown = _unseen_files(((unseen or {}).get(gate) or {}).get(label.lower()), reason, label, workdir)
    if not shown:
        return reason or feedback
    return "\n".join([feedback.rstrip(), "It read these files, which this step is not given:",
                      "", "\n\n".join(shown)])


def _clipped(reason: str) -> str:
    """``reason``, keeping its head and its tail once it is over :data:`REASON_LIMIT`."""
    if len(reason) <= REASON_LIMIT:
        return reason
    marker = f"\n… (clipped from {len(reason)} characters) …\n"
    half = (REASON_LIMIT - len(marker)) // 2
    return reason[:half] + marker + reason[-half:]


#: The marker ``refactory_dsh.run`` prints before the failure detail so the spine
#: can locate the structured block even when earlier stderr lines push it down.
FAILURE_MARKER = "--- refactory failure ---"
#: The stderr line an optional node that failed prints as it exits 0: the spine records
#: the node failed (not completed) and goes on with its branch, as the walker does.
#: `worker_node` prints the same line for an optional agent.
OPTIONAL_MISSING_MARKER = "--- refactory optional node missing ---"


def format_failure_detail(exc: Exception, limit: int = 2000) -> str:
    """Build the failure text the spine keeps, reason first.

    Layout within *limit* characters total:

    - ``<Type>: <first line of message>``, clipped to 500 chars (the reason);
    - failing test ids from the message, each prefixed ``FAILED ``;
    - a clipped tail of the rest of the message after its first line.

    When ``<Type>: <message>`` fits within the limit, return it whole.
    """
    msg = str(exc)
    type_name = type(exc).__name__
    full = f"{type_name}: {msg}"
    if len(full) <= limit:
        return full
    first_line = msg.split("\n", 1)[0]
    reason = f"{type_name}: {first_line}"
    if len(reason) > 500:
        reason = reason[:497] + "..."

    from refactory_dsh.base_check import parse_test_failures

    test_ids = parse_test_failures(msg)
    test_block = "\n".join(f"FAILED {tid}" for tid in sorted(test_ids)) if test_ids else ""

    # Build rest: message after the first line
    rest = msg.split("\n", 1)[1] if "\n" in msg else ""

    used = len(reason)
    if test_block:
        used += 1 + len(test_block)  # newline + block
    remaining = limit - used - 1  # 1 for joining newline
    if remaining > 3 and rest:
        tail = "..." + rest[-(remaining - 3):] if len(rest) > remaining else rest
    else:
        tail = ""

    parts = [reason]
    if test_block:
        parts.append(test_block)
    if tail:
        parts.append(tail)
    result = "\n".join(parts)
    return result[:limit]


class BuildLoopStop(ValueError):
    """A build-loop limit reached; no more attempts.

    Raised by the build loop's limits (check exhausted, review reloop,
    authoring unresolved, consecutive refusals) and caught by ``main()``
    which exits with code 3.  The spine maps exit code 3 (with the
    ``--- refactory failure ---`` marker) to status ``failed``.
    """


class RunnerError(RuntimeError):
    """The node could not be run."""


def _manifest() -> dict[str, Any]:
    raw = os.environ.get(NODE_ENV, "").strip()
    if not raw:
        return {}
    try:
        loaded = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _knobs() -> dict[str, Any]:
    for name in (KNOBS_ENV, "SRF_KNOBS"):
        raw = os.environ.get(name, "").strip()
        if not raw:
            continue
        try:
            loaded = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(loaded, dict):
            return loaded
    return {}


def _read_facts(workdir: Path) -> dict[str, Any]:
    path = workdir / FACTS
    if not path.exists():
        return {}
    try:
        loaded = json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def edit_facts(workdir: Path, edit: Any) -> None:
    """Apply ``edit`` (a function of the facts dict, which it changes in place) to the
    run's facts as they are on disk now, under :data:`FACTS_LOCK`, and replace the file
    whole, so no reader sees half of it. A facts file that cannot be read is refused
    rather than overwritten: writing back only this node's facts would drop the rest."""
    import fcntl

    lock_path = workdir / FACTS_LOCK
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    path = workdir / FACTS
    with open(lock_path, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            facts: dict[str, Any] = {}
            if path.exists():
                try:
                    loaded = json.loads(path.read_text())
                except json.JSONDecodeError as exc:
                    raise RunnerError(f"{path} cannot be read ({exc}); refusing to overwrite it") from exc
                if not isinstance(loaded, dict):
                    raise RunnerError(f"{path} is not a JSON object; refusing to overwrite it")
                facts = loaded
            edit(facts)
            temporary = path.with_name(f".{FACTS}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps(facts, indent=2, default=str))
            temporary.replace(path)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def update_facts(workdir: Path, changed: dict[str, Any], removed: tuple[str, ...] = ()) -> None:
    """Set ``changed`` and drop ``removed`` in the run's facts, leaving every other fact as
    it is on disk now: a node that ran beside others must not put back what they wrote
    while it ran (`edit_facts`)."""
    def edit(facts: dict[str, Any]) -> None:
        facts.update(changed)
        for key in removed:
            facts.pop(key, None)

    edit_facts(workdir, edit)


def write_facts(workdir: Path, facts: dict[str, Any]) -> None:
    """Make the run's facts exactly ``facts``, under :data:`FACTS_LOCK`: what the walker
    does, whose facts live in its own memory and reach `facts.json` whole after each node,
    where every reader of a run directory reads them. A facts file that cannot be read is
    replaced, not refused: the walker's facts are the run's, not a merge with it."""
    import fcntl

    lock_path = workdir / FACTS_LOCK
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    path = workdir / FACTS
    with open(lock_path, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            temporary = path.with_name(f".{FACTS}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps(facts, indent=2, default=str))
            temporary.replace(path)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _write_changes(workdir: Path, before: dict[str, Any], after: dict[str, Any]) -> None:
    """Write back the facts a node changed: those it set or altered, and those it dropped."""
    changed = {key: value for key, value in after.items()
               if key not in before or before[key] != value}
    update_facts(workdir, changed, tuple(key for key in before if key not in after))


def _memory_store(directory: Path) -> Any:
    """The memory store for one node's run, or ``None`` when nothing is declared.

    Roots follow the walker: this run's own directory for ``run`` retention, the
    project's ``.factory`` for ``project``, and the configured global root — so a
    mode that declares a prior gets it on both runtimes rather than on one.
    """
    from refactory_dsh.lowering import read_memory_declarations
    from refactory_dsh.memory import MemoryStore

    declared = read_memory_declarations(directory)
    if not declared:
        return None
    from refactory_dsh.paths import project_for_nodes

    project = Path(os.environ.get("REFACTORY_PROJECT") or project_for_nodes())
    global_root = os.environ.get("REFACTORY_MEMORY_HOME")
    return MemoryStore(
        declared,
        run_root=directory,
        project_root=project / ".factory",
        global_root=Path(global_root) if global_root else None,
    )


def declarations(workdir: Path, node_id: str) -> dict[str, Any]:
    """What the node declared: from the run directory, falling back to the manifest.

    The run directory is authoritative because it carries the facts a node produces,
    which `DSH_WORKFLOW_NODE` has no field for.
    """
    path = Path(workdir) / DECLARATIONS
    if path.exists():
        try:
            loaded = json.loads(path.read_text())
        except json.JSONDecodeError:
            loaded = {}
        if isinstance(loaded, dict) and isinstance(loaded.get(node_id), dict):
            entry = loaded[node_id]
            result: dict[str, Any] = {
                "reads": list(entry.get("reads") or ()),
                "writes": list(entry.get("writes") or ()),
                "produces": list(entry.get("produces") or ()),
            }
            if entry.get("optional"):
                result["optional"] = True
            if entry.get("falls_back"):
                result["falls_back"] = True
            if entry.get("required_reads"):
                result["required_reads"] = list(entry["required_reads"])
            if isinstance(entry.get("snippet"), dict):
                result["snippet"] = dict(entry["snippet"])
            for name in ("blind_reloops", "unseen_reads"):
                if isinstance(entry.get(name), dict):
                    result[name] = dict(entry[name])
            if isinstance(entry.get("reloop"), dict):
                result["reloop"] = dict(entry["reloop"])
            if isinstance(entry.get("read_renames"), dict):
                result["read_renames"] = dict(entry["read_renames"])
            if isinstance(entry.get("write_renames"), dict):
                result["write_renames"] = dict(entry["write_renames"])
            if isinstance(entry.get("fact_renames"), dict):
                result["fact_renames"] = dict(entry["fact_renames"])
            if isinstance(entry.get("knob_renames"), dict):
                result["knob_renames"] = dict(entry["knob_renames"])
            if isinstance(entry.get("verdict"), dict):
                result["verdict"] = dict(entry["verdict"])
            return result
    manifest = _manifest()
    if str(manifest.get("id")) == node_id:
        return {
            "reads": list(manifest.get("reads") or ()),
            "writes": list(manifest.get("writes") or ()),
            "produces": [],
        }
    return {"reads": [], "writes": [], "produces": []}


def install_workspace_packages() -> None:
    """Make this project's workspace packages importable in this process.

    A package created into ``.factory/packages`` is importable only where
    ``registry.install_workspace`` has run, and that is the driver's process. This
    runner is the *node's* process — DSH runs every node as its own command — so
    without the same root here an op in a created package cannot be imported, and
    the mode scores nothing on the runtime that ships while working on the walker.
    Idempotent, so an in-process caller that already installed the root pays nothing.
    """
    from refactory_dsh import registry
    from refactory_dsh.paths import project_root, project_for_nodes

    registry.install_workspace(project_for_nodes())


def missing_inputs(directory: Path, required: Any) -> None:
    """Refuse to run a node while one of its ``required_reads`` is missing.

    Both runtimes call this before an op or a gate runs (the walker in
    ``Executor._run_op_timed``), with the message the agent runtimes use for a missing
    read, so a node declared as needing an input never runs without it.
    """
    for name in required:
        if not (Path(directory) / name).exists():
            raise ValueError(f"required input is missing: {name}")


def build_op_context(
    directory: Path,
    node_id: str,
    *,
    knobs: dict[str, Any] | None = None,
    facts: dict[str, Any] | None = None,
    task: dict[str, Any] | None = None,
    model: Any = None,
) -> RunContext:
    """Build the context an op or fn-gate callable receives.

    Both ``run_node()`` (DSH spine) and the walker's child process call this,
    ensuring they build the same context.
    """
    declared = declarations(directory, node_id)
    ctx = RunContext(
        directory,
        knobs=knobs or _knobs(),
        facts=facts or _read_facts(directory),
        task=task or {"node": node_id},
        memory=_memory_store(directory),
        model=model,
    )
    ctx.node_id = node_id
    ctx._declared = tuple(declared["writes"])  # noqa: SLF001
    ctx._declared_reads = tuple(declared["reads"])  # noqa: SLF001
    ctx._declared_facts = tuple(declared["produces"])  # noqa: SLF001
    ctx.read_renames = dict(declared.get("read_renames") or {})
    ctx.write_renames = dict(declared.get("write_renames") or {})
    ctx.fact_renames = dict(declared.get("fact_renames") or {})
    ctx.knob_renames = dict(declared.get("knob_renames") or {})
    # A code or verdict node's declaration (`refactory_dsh.snippet`), as the walker hands it.
    ctx.snippet = declared.get("snippet")
    return ctx


def _package_root_for(target: str) -> Path | None:
    """The package root for a callable target like ``refactory_packages.pkg.ops:fn``."""
    module = target.partition(":")[0] if ":" in target else target.rpartition(".")[0]
    parts = module.split(".")
    if len(parts) >= 2 and parts[0] == "refactory_packages":
        try:
            import importlib
            pkg = importlib.import_module(f"{parts[0]}.{parts[1]}")
            init = getattr(pkg, "__file__", None)
            if init:
                return Path(init).resolve().parent
        except Exception:
            pass
    return None


def run_node(
    target: str, *, workdir: Path | None = None, node_id: str | None = None
) -> Any:
    """Invoke one node's callable with the context the runtime provides.

    The node's identity comes from the runtime's manifest, or from an explicit id.
    It must not fall back to the target: the declarations are keyed by node id, so
    guessing the target would silently look up nothing and stop enforcing the
    declarations the node declares.
    """
    install_workspace_packages()
    manifest = _manifest()
    from refactory_dsh.paths import project_for_nodes

    directory = Path(workdir or os.environ.get(WORKDIR_ENV) or project_for_nodes())
    node_id = str(node_id or manifest.get("id") or "")
    if not node_id:
        raise RunnerError(
            f"no node id: set {NODE_ENV} or pass one, because the declarations this "
            "runner enforces are keyed by node id"
        )
    ctx = build_op_context(
        directory, node_id,
        task={"node": node_id, "type": manifest.get("type", "")},
    )
    from refactory_dsh.nn.executor.context import count_attempt

    ctx.attempt = count_attempt(directory, node_id)
    missing_inputs(directory, declarations(directory, node_id).get("required_reads") or ())
    node_type = manifest.get("type", "")
    is_retryable = node_type not in ("gate", "GateNode")
    started = copy.deepcopy(ctx.facts)
    facts_snapshot = copy.deepcopy(ctx.facts) if is_retryable else None
    from refactory_dsh.node_retry import snapshot_outputs

    # A step with a fallback's declared files before its visit, put back if it falls back.
    before_visit = (snapshot_outputs(directory, declarations(directory, node_id).get("writes"))
                    if is_retryable and declarations(directory, node_id).get("falls_back")
                    else {})

    # Its declared files before the visit, so its record says what it changed.
    from refactory_dsh.items import files_before
    files_then = (files_before(directory, declarations(directory, node_id).get("writes") or ())
                  if is_retryable else None)

    def _write_facts() -> None:
        _write_changes(directory, started, ctx.facts)

    from refactory_dsh import package_env

    package_env.activate_for(target)  # the package's own libraries, if it declares any
    pkg_root = _package_root_for(target)

    def _call_op() -> Any:
        try:
            return resolve(target)(ctx)
        except BaseException as exc:
            from refactory_dsh.secrets import expected_unreachable
            if expected_unreachable(exc, pkg_root):
                return None
            raise

    try:
        produced = _call_op()
    except Exception:
        if facts_snapshot is None:
            _write_facts()
            raise
        from refactory_dsh.budgets import BudgetExhausted

        # BudgetExhausted / BuildLoopStop: write facts and re-raise without retry.
        # (re-check the exception type since we're in a broad except)
        import sys as _sys
        exc_info = _sys.exc_info()
        if isinstance(exc_info[1], (BudgetExhausted, BuildLoopStop)):
            _write_facts()
            raise
        # Restore facts and retry once.
        ctx.facts = facts_snapshot
        try:
            produced = _call_op()
        except Exception as retry_exc:
            # Optional nodes (named in a fork's optional_targets), and a step with a
            # fallback that genuinely failed (`falls_back`), are recorded as missing
            # instead of failing the run.
            from refactory_dsh.node_retry import falls_back_on, record_spent, restore_outputs

            decl = declarations(directory, node_id)
            fell = bool(decl.get("falls_back")) and falls_back_on(retry_exc)
            if fell:
                # Its outputs as its visit found them: its fallback sees what it saw, and
                # nothing it left half-made is graded (`Executor._missing_optional`).
                restore_outputs(directory, before_visit)
                for fact in decl.get("produces") or ():
                    if fact in started:
                        ctx.facts[fact] = started[fact]
                    else:
                        ctx.facts.pop(fact, None)
            _write_facts()
            if decl.get("optional") or fell:
                try:
                    from refactory_dsh.step_errors import keep as _keep_step_error
                    _keep_step_error(directory, node_id, retry_exc)
                except Exception:
                    pass
                reviews_dir = directory / "reviews"
                reviews_dir.mkdir(parents=True, exist_ok=True)
                (reviews_dir / f"{node_id}-missing.txt").write_text(
                    f"{type(retry_exc).__name__}: {retry_exc}\n")
                # Why it has no answer, when its type says, as the walker records it.
                record_spent(directory, node_id, retry_exc)
                # dm-232: settle the pending delivery marker at the point
                # the branch is recorded missing, so it never goes stale.
                try:
                    from refactory_dsh.agent_delivery import invalidate as _ad_invalidate
                    _ad_invalidate(directory, [node_id], f"optional branch missing: {retry_exc}")
                except Exception as settle_error:
                    # The branch stays missing either way; a marker left pending only
                    # makes the next resume ask for `graph-control acknowledge`.
                    print(f"refactory: run warning: could not settle the delivery marker of "
                          f"optional {node_id}: {type(settle_error).__name__}: {settle_error}; "
                          f"a later resume asks for graph-control acknowledge", file=sys.stderr)
                print(OPTIONAL_MISSING_MARKER, file=sys.stderr)
                return {}
            raise
    if isinstance(produced, dict):
        for key, value in produced.items():
            ctx.set_fact(key, value)
    ctx._check_produces()  # noqa: SLF001
    _write_facts()
    if is_retryable:
        from refactory_dsh.node_retry import clear_spent

        # A step that answered is not missing, whatever an earlier visit left: a fallback
        # gate reads only this visit (the walker clears it in `Executor._visit`).
        clear_spent(directory, node_id)
    record_visit(directory, node_id, produced, gate=not is_retryable, before=files_then)
    if not is_retryable:
        # A reloop whose reason goes to a step that cannot see what the gate read says
        # which gate sent it back; the step's delivery adds its files.
        produced = sent_back(produced, node_id, declarations(directory, node_id).get("blind_reloops"),
                             ctx.workdir)
    return produced


def record_visit(directory: Path, node_id: str, produced: Any, *, gate: bool,
                 before: Any = None) -> None:
    """Inside a data-node pass (its ``items.PASS_MARKER`` is there), keep what this op
    produced, or the verdict this code gate answered, for the item's record (`items.
    op_visit`, `items.gate_visit`); the walker keeps the same in memory. A visit that
    cannot be kept never fails the node."""
    from refactory_dsh import items

    if not (directory / items.PASS_MARKER).exists():
        return
    try:
        declared = declarations(directory, node_id)
        visit = (items.gate_visit(node_id, produced) if gate else
                 items.op_visit(directory, node_id, produced, declared.get("writes") or (),
                                before))
        # A gate's reloop verdicts and cap (`lowering.write_declarations`): a reloop the
        # cap refuses is recorded so, as the walker records it.
        items.record_visit(directory, visit, declared.get("reloop") if gate else None)
    except Exception as exc:  # noqa: BLE001 - the item's evidence, never its outcome
        print(f"refactory: run warning: could not record the visit of {node_id}: "
              f"{type(exc).__name__}: {exc}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    node_id = ""
    if "--node" in argv:
        index = argv.index("--node")
        if index + 1 >= len(argv):
            print("--node needs a value", file=sys.stderr)
            return 2
        node_id = argv[index + 1]
        del argv[index : index + 2]
    if len(argv) != 1 or ":" not in argv[0]:
        print(
            "usage: python -m refactory_dsh.run <module.path>:<function> [--node <id>]",
            file=sys.stderr,
        )
        return 2
    target = argv[0]
    module = target.partition(":")[0]
    from refactory_dsh import run_confine
    from refactory_dsh.package_env import ROOT_PACKAGE

    # A confined run's package code runs behind the shield its agents' commands get, or
    # not at all (`run_confine.code_runner`). Found before the credential variables are
    # dropped below: the files they name are covered too.
    shielded = None
    # The names the run granted this step, as its environment has them now: the drop
    # below takes the list itself away, and the step run again behind the shield needs it.
    from refactory_dsh.secrets import GRANTED_ENV as _GRANTED_ENV

    granted_names = os.environ.get(_GRANTED_ENV, "")
    if run_confine.is_package_code(target):
        try:
            shielded = _shield_for_this_node(target)
        except run_confine.ConfinementRefused as exc:
            print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
            print(FAILURE_MARKER, file=sys.stderr)
            print(format_failure_detail(exc), file=sys.stderr)
            return 1
    if module.split(".")[0] == ROOT_PACKAGE:
        from refactory_dsh.sandbox import drop_credentials
        from refactory_dsh.secrets import GRANTED_ENV

        granted_raw = os.environ.get(GRANTED_ENV, "")
        saved_granted = {}
        if granted_raw:
            for name in granted_raw.split(":"):
                value = os.environ.get(name, "")
                if value:
                    saved_granted[name] = value
        clean = drop_credentials(dict(os.environ))
        clean.update(saved_granted)
        os.environ.clear()
        os.environ.update(clean)
    # A watched run (`activity.WATCH_ENV`) sees this node's output as it is written and
    # can end its process group if it is stopped; any other run takes no part in this.
    from refactory_dsh import activity

    if os.environ.get(run_confine.SHIELDED_ENV) == "1":
        # Behind the shield already: the process in front of it is the one a watched run
        # records and reads (this one's pid is its own namespace's).
        return _run_and_report(argv[0], node_id)
    record = activity.record_process()
    activity.tee_output()
    try:
        if shielded is not None:
            runner, extra = shielded
            if granted_names:
                extra = {**extra, _GRANTED_ENV: granted_names}
            return _run_shielded((runner, extra), [target, *(["--node", node_id] if node_id else [])])
        return _run_and_report(argv[0], node_id)
    finally:
        activity.forget_process(record)


def _shield_for_this_node(target: str) -> tuple[tuple[str, ...], dict[str, str]] | None:
    """`run_confine.code_runner` for the run this node command runs in: the shield's
    command and environment, or None when it runs as it is."""
    from refactory_dsh import run_confine
    from refactory_dsh.paths import project_for_nodes

    directory = Path(os.environ.get(WORKDIR_ENV) or project_for_nodes())
    install_workspace_packages()  # so the package the step belongs to can be found
    try:
        store = _memory_store(directory)
    except Exception:  # noqa: BLE001 - the node itself reports what is wrong with them
        store = None
    return run_confine.code_runner(directory, writes=tuple(store.outside_run()) if store else (),
                                   reads=run_confine.named_paths(_knobs()), target=target)


def _run_shielded(shielded: tuple[tuple[str, ...], dict[str, str]], arguments: list[str]) -> int:
    """Run this node again behind the shield and answer with its exit code: its output is
    this process's, and a signal that ends this process ends it."""
    import signal
    import subprocess

    from refactory_dsh import run_confine
    from refactory_dsh.paths import project_for_nodes

    runner, env = shielded
    directory = Path(os.environ.get(WORKDIR_ENV) or project_for_nodes())
    found = run_confine.find(directory)
    run_folder = found.run if found is not None else directory.resolve()
    before = run_confine.records_before(run_folder)
    proc = subprocess.Popen([*runner, sys.executable, "-m", "refactory_dsh.run", *arguments],
                            env={**os.environ, **env})

    def passed_on(signum: int, frame: Any) -> None:
        proc.send_signal(signum)

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, passed_on)
    code = proc.wait()
    changed = run_confine.records_restored(run_folder, before)
    if changed:
        message = run_confine.tampered(arguments[-1] if "--node" in arguments else arguments[0], changed)
        print(f"RuntimeError: {message}", file=sys.stderr)
        print(FAILURE_MARKER, file=sys.stderr)
        print(f"RuntimeError: {message}", file=sys.stderr)
        return 1
    if code == 97:  # `run_shield.sh` could not shield it, and said why above
        print(FAILURE_MARKER, file=sys.stderr)
        print("ConfinementRefused: the shield could not start this step "
              "(the refactory-shield line above says why)", file=sys.stderr)
        return 1
    return code if code >= 0 else 128 - code


def _run_and_report(target: str, node_id: str) -> int:
    try:
        produced = run_node(target, node_id=node_id or None)
    except BuildLoopStop as exc:
        print(FAILURE_MARKER, file=sys.stderr)
        print(format_failure_detail(exc), file=sys.stderr)
        return 3
    except Exception as exc:  # a failing node must fail loudly, and not be a traceback
        try:
            from refactory_dsh.step_errors import keep as _keep_step_error
            _workdir = os.environ.get(WORKDIR_ENV) or ""
            _nid = node_id or _manifest().get("id") or ""
            if _workdir and _nid:
                _keep_step_error(_workdir, _nid, exc)
        except Exception:
            pass
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        print(FAILURE_MARKER, file=sys.stderr)
        print(format_failure_detail(exc), file=sys.stderr)
        return 1
    # A gate's output is its reason, then its verdict: the spine routes on the
    # last non-empty line and reports the lines before it as why.
    if isinstance(produced, str) and produced.strip():
        reason = str(getattr(produced, "reason", "")).strip()
        if reason:
            print(_clipped(reason))
        print(produced.strip())
    return 0

if __name__ == "__main__":  # pragma: no cover - the entry point
    raise SystemExit(main())
