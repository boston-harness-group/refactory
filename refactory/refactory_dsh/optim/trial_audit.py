"""The audit of what each step a structural proposal adds did on its trial run.

The edit-time checks refuse a mis-wired step before it runs (`nn.validate`,
`nn.core_ops`); the trial run (`Loop._smoke_check`) refuses a graph that fails with an
error. This reads what an added step did on the trial's items, after a trial that
passed (`Loop._trial_audit`), from what the runtime itself recorded:

- the step went missing (``E-trial-audit``): its retries were spent, or its optional
  branch failed, and the item went on without it, so the trial still passed
  (`items.missing_steps`, written by both runtimes);
- a declared output it left is absent or empty (``E-trial-audit``), read from the
  snapshot of the step's own visit (`items.STEP_SNAPSHOTS`), never from the item's
  directory afterwards, where a later step may have rewritten the file; a map's elements
  step is held to one file per element the item's list had (`operators.elements_written`);
- an added code step is run again on the inputs its visit found (`checks.code_dry_run`):
  a failure refuses (``E-trial-audit``), a different result is a note.

No model judges whether the step's output is right: the proposer checks its own step
while it writes it, and the scoring decides whether the change is kept.

A step no trial item reached is noted "not exercised". A step whose visit left no
snapshot (a run on the spine keeps none) is recorded inconclusive: the audit never
reads the item's current files in their place.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

TRIAL_AUDIT_CODE = "E-trial-audit"
#: The verdicts of a candidate that went on with its added steps not audited: the audit
#: could not run, or there was no passed trial to read. Never reused: asked again.
UNAUDITED = ("error", "not audited")


# ── what the runtime recorded of a step on one item ──────────────────────


def _item(folder: Path) -> str:
    from refactory_dsh.items import finished_pass_record

    return str((finished_pass_record(folder) or {}).get("id") or folder.name)


def _visits(step: str, folder: Path) -> list[dict[str, Any]]:
    """The step's model calls and op or gate visits in the item's record
    (`items.make_item_record`: ``exchanges`` and ``steps``, each naming its ``node``)."""
    from refactory_dsh.items import finished_pass_record

    record = finished_pass_record(folder) or {}
    return [entry for key in ("exchanges", "steps") for entry in record.get(key) or ()
            if isinstance(entry, dict) and entry.get("node") == step]


def _snapshot(step: str, folder: Path) -> Path | None:
    """The snapshot of the step's visit in ``folder``, when it is whole."""
    from refactory_dsh.items import STEP_SNAPSHOTS

    home = Path(folder) / STEP_SNAPSHOTS / step
    return home if (home / "before").is_dir() and (home / "after").is_dir() else None


def _text(path: Path) -> str:
    try:
        return path.read_text()
    except (UnicodeDecodeError, OSError) as exc:
        return f"<not text: {type(exc).__name__}>"


def _facts(snapshot: Path, side: str) -> dict[str, str]:
    """The facts the step's visit read (``before``) or produced (``after``), as text."""
    try:
        held = json.loads((snapshot / f"{side}_facts.json").read_text())
    except (OSError, ValueError):
        return {}
    return {str(name): value if isinstance(value, str) else json.dumps(value)
            for name, value in held.items()} if isinstance(held, dict) else {}


def _files(folder: Path, names: Sequence[str]) -> dict[str, str]:
    return {name: _text(folder / name) for name in names if (folder / name).is_file()}


def _blank(path: Path) -> bool:
    if path.is_dir():
        return not any(p.is_file() for p in path.rglob("*"))
    return not path.read_bytes().strip()


def output_refusals(step: str, writes: Sequence[str], after: Path, item: str) -> list[str]:
    """``E-trial-audit`` for each declared output the step's visit left absent or
    empty on ``item`` (``after``: what its visit left, `items.STEP_SNAPSHOTS`). Never
    its session log (`workspace.is_session_log`): the platform's record, not its work."""
    from refactory_dsh.workspace import is_session_log

    return [f"{TRIAL_AUDIT_CODE}: the added step {step!r} left its declared output {name!r} "
            f"{'absent' if not (after / name).exists() else 'empty'} on trial item {item!r}"
            for name in writes if not is_session_log(name)
            and (not (after / name).exists() or _blank(after / name))]


def plumbing(node: Any) -> bool:
    """Whether a step only hands on or routes what other steps made, so there is
    nothing of its own to exercise: an op with no effect on the score
    (a macro's ``_inputs`` collector), and a gate that routes on another step's word or
    failure (`snippet.VERDICT`, `graph.FALLBACK_GATE_CALL`)."""
    from refactory_dsh.nn.graph import FALLBACK_GATE_CALL
    from refactory_dsh.snippet import VERDICT

    return ((node.kind == "op" and node.score_effect == "none")
            or (node.kind == "gate" and node.evaluator in (VERDICT, FALLBACK_GATE_CALL)))


# ── the audit ────────────────────────────────────────────────────────────


def audit(state: Mapping[str, Any], steps: Sequence[str], run_dir: Path, *,
          parent_id: str = "") -> dict[str, Any]:
    """Audit the added ``steps`` of ``state`` on its trial run in ``run_dir``:
    ``{"verdict", "reasons", "notes"}``. ``verdict`` is ``refused`` (with ``reasons``),
    else ``inconclusive`` (a step that is not `plumbing` was not audited: no trial item
    reached it, or it had no snapshot), else ``passed``."""
    from refactory_dsh import snippet
    from refactory_dsh.items import missing_steps
    from refactory_dsh.nn.graph import Graph
    from refactory_dsh.nn.operators import MAP_CALL, elements_written
    from refactory_dsh.optim.checks import _recorded_dirs, code_dry_run, recorded_inputs

    graph = Graph.from_state(dict(state.get("graph") or {}))
    recorded = recorded_inputs(run_dir)
    reasons: list[str] = []
    notes: list[str] = []
    unsure: list[str] = []

    for step in steps:
        if step not in graph.nodes:
            unsure.append(f"the added step {step!r} was not audited: the candidate's graph "
                          "has no step of that id")
            continue
        node = graph.nodes[step]
        folders, _in_pass = _recorded_dirs(recorded, graph, step)
        ran: list[Path] = []
        failed = False
        for folder in folders:
            gone = missing_steps(folder).get(step)
            if gone:
                failed = True
                reasons.append(
                    f"{TRIAL_AUDIT_CODE}: the added step {step!r} failed on trial item "
                    f"{_item(folder)!r} and the item went on without it ({gone.get('cause')}"
                    + (f", {gone['sessions']} session(s)" if gone.get("sessions") else "")
                    + f"): {str(gone.get('error'))[:500]}")
            elif _visits(step, folder) or _snapshot(step, folder):
                ran.append(folder)
        if not ran:
            if not failed:
                (notes if plumbing(node) else unsure).append(
                    f"not exercised: no trial item reached the added step {step!r} "
                    f"({len(folders)} item(s) run)")
            continue
        kept = [(folder, found) for folder in ran if (found := _snapshot(step, folder))]
        if not kept:
            unsure.append(f"the added step {step!r} was not audited: its visits left no "
                          "snapshot of what it read and wrote (this runtime keeps none), "
                          "and the item's files afterwards may be a later step's")
            continue
        for folder, found in kept:
            # A map's elements step leaves one file per element the item's list had.
            expected = (elements_written(node, _facts(found, "after"))
                        if node.kind == "op" and node.call == MAP_CALL else node.writes)
            reasons += output_refusals(step, expected, found / "after", _item(folder))
        if snippet.is_code_node(node):
            before = {found / "before": (folder, found) for folder, found in kept}
            again: dict[Path, Any] = {}
            refused, skipped = code_dry_run(
                parent_id, {}, state, [step],
                lambda _id: {"run": str(next(iter(before))),
                             "passes": {data: [str(path) for path in before]
                                        for data, n in graph.nodes.items() if n.kind == "data"}},
                inputs_of=lambda path: ("the inputs its visit found on trial item "
                                        f"{_item(before[path][0])!r} (run again after the trial)"),
                seen=lambda _node, path, result: again.__setitem__(path, result))
            reasons += [f"{TRIAL_AUDIT_CODE}: {reason.removeprefix('E-code-run: ')}"
                        for reason in refused]
            notes += [f"re-run: {note}" for note in skipped]
            for path, result in again.items():
                folder, found = before[path]
                if node.kind == "gate":
                    said = {str(v.get("verdict")).lower() for v in _visits(step, folder)}
                    differs = [f"verdict {result[0]!r}"] if str(result[0]).lower() not in said else []
                else:
                    left = _files(found / "after", node.writes)
                    differs = [f"file {name!r}" for name, text in sorted(result[1].items())
                               if name in left and left[name] != text]
                if differs:
                    notes.append(f"re-run differs: the added code step {step!r}, run again on "
                                 f"the inputs it had on trial item {_item(folder)!r}, gave a "
                                 f"different {', '.join(differs)}")

    verdict = "refused" if reasons else "inconclusive" if unsure else "passed"
    return {"verdict": verdict, "reasons": reasons, "notes": [*unsure, *notes]}
