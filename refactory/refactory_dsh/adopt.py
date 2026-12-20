"""Adopt a run's winner as a mode of its own.

D15 in the decision record:

    **The loop's output is a new artifact, never a mutation of its input.**
    `create`, `edit`, `design` and **an adopting loop** all produce something new,
    so the baseline stays measurable.

`create`, `edit` and `design` exist. The adopting loop did not, and the consequence
was that a run's winner was unreachable: `state.json`'s population records what the
best candidate *scored*, `console candidate` returns a **diff** rather than a state,
and there is no command that turns either into something runnable. The full state is
in `journal.jsonl` — re-running it reproduces the score exactly — but reading a
journal by hand is not an interface.

**What adopting produces.** A package whose mode is the searched mode's own code with
the winner written into it as the smallest change (`refactory_dsh.writeback`). The
search ran on graph data; the code is its output. The searched mode's ``mode.py`` is
copied, its relative imports made absolute, the difference between the state it builds
and the winner's state is patched in -- a line edited in place where the author's code
can say it (tier 1), a statement after the author's construction where it cannot
(tier 2) -- and ``class Adopted(<that class>)`` follows. The author's loops, helpers
and comments stay, and the adoption reads as a diff against the mode it came from.
``.adopted.json`` records each change and its tier (``writeback``).

When the change cannot be written so that the copy builds the winner's state exactly,
or ``flatten`` asks for it, ``build()`` and ``declare()`` are rendered whole from the
winner's state instead, subclassing the searched mode, and the result and the record
say why (``note``, ``writeback.reason``). Either way the adoption is the searched mode
at another point in the search, which is exactly what D15's "so the baseline stays
measurable" asks for. A run journaled while edits were code patches carries ``state``
beside its ``source``; it is adopted from its state the same way.

**What it never does.** It does not touch the source package. Ordinary adoption
reads the run; a legacy pending finished-run selection is first recovered into
its journal so adoption cannot silently ignore that choice. `tests/test_adoption.py` asserts the source is
byte-identical afterwards, because "produces something new" is the whole decision and
a test that only checks a file appeared would not notice it being violated.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from refactory_dsh import registry
from refactory_dsh.loop.config import NO_FEASIBLE, _tiebreak_key
from refactory_dsh.optim import Candidate
from refactory_dsh.paths import project_for_nodes

#: Where the provenance of an adoption lives, beside the mode.
ADOPTED = ".adopted.json"

#: A package's source file. Small on purpose: everything else is inherited.
MODE_FILE = "mode.py"


class AdoptionError(RuntimeError):
    """A winner cannot be adopted. Always names what is wrong."""


def _check_name(as_name: str) -> None:
    """Refuse a destination name that is not the name of a package.

    `adopt` writes one directory under the workspace root, so the name is one path
    component and nothing else -- and it is a *package* name, which is the thing the
    written `__init__.py` will declare. Both rules are the package's own, so a name
    this accepts cannot produce a package the registry refuses to import.
    """
    from refactory_dsh.nn import Package, PackageError

    try:
        Package(name=as_name)
    except PackageError as error:
        raise AdoptionError(f"{as_name!r} is not a package name: {error}") from error


def _journal_entries(run_root: Path) -> list[dict[str, Any]]:
    from refactory_dsh.history import JOURNAL

    path = Path(run_root) / JOURNAL
    if not path.exists():
        raise AdoptionError(f"no {JOURNAL} in {run_root}; nothing recorded a state")
    entries: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        try:
            loaded = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(loaded, dict):
            entries.append(loaded)
    return entries


def _candidate_meta(entries: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per-candidate metadata from journal events: duration_s, model_calls, measurements,
    and train item records (for the speed/cost tie-break)."""
    meta: dict[str, dict[str, Any]] = {}
    for entry in entries:
        cid = str(entry.get("id") or "")
        if entry.get("event") == "evaluation" and cid:
            meta.setdefault(cid, {})
            meta[cid]["duration_s"] = float(entry.get("duration_s") or 0.0)
            meta[cid]["model_calls"] = int(entry.get("model_calls") or 0)
            meta[cid]["measurements"] = dict(entry.get("measurements") or {})
        elif entry.get("event") == "train_records" and cid:
            meta.setdefault(cid, {})
            meta[cid]["records"] = list(entry.get("records") or [])
    return meta


def _adopt_tiebreak(cid: str, order: int, meta: dict[str, dict[str, Any]],
                    trains: dict[str, float]) -> tuple:
    """Tie-break key for adopt, matching _candidate_rank_key's order."""
    m = meta.get(cid, {})
    c = Candidate.from_state({})
    c.score = trains.get(cid)
    c.duration_s = float(m.get("duration_s") or 0.0)
    c.model_calls = int(m.get("model_calls") or 0)
    c.measurements = dict(m.get("measurements") or {})
    records = m.get("records")
    return _tiebreak_key(c, order, records)


def _score_by_id(entries: list[dict[str, Any]]) -> dict[str, float]:
    scored: dict[str, float] = {}
    for entry in entries:
        if entry.get("event") == "score" and entry.get("id") is not None:
            candidate_id = str(entry["id"])
            if entry.get("exit_ok") is not True:
                scored.pop(candidate_id, None)
                continue
            try:
                value = entry.get("score")
                if value is None or isinstance(value, bool) or not math.isfinite(float(value)):
                    scored.pop(candidate_id, None)
                    continue
                scored[candidate_id] = float(value)
            except (TypeError, ValueError):
                continue
    return scored


def _rejected_ids(entries: list[dict[str, Any]]) -> set[str]:
    """The candidates a person dismissed while the run was live.

    Read from the same journal as the scores, because this function and
    ``Loop.report`` have to name the *same* winner: a run whose best candidate was
    rejected from the panel still records its score, and adopting it would write the
    one answer the person had already read and refused. The last recorded list wins,
    since the run writes its whole keep/reject state with every control act.
    """
    rejected: set[str] = set()
    for entry in entries:
        if entry.get("event") != "control":
            continue
        if "rejected" in entry:
            rejected = {str(value) for value in entry.get("rejected") or ()}
            continue
        if entry.get("action") != "reject":
            continue
        for candidate_id in entry.get("targets") or ():
            rejected.add(str(candidate_id))
        if entry.get("target"):
            rejected.add(str(entry["target"]))
    return rejected


def _infeasible_ids(entries: list[dict[str, Any]]) -> dict[str, list[Any]]:
    """The candidates that broke a limit of the run's objective, with the limits, as the
    loop last settled each (its ``feasibility`` journal events,
    ``Loop._settle_feasibility``). Never adopted."""
    settled: dict[str, list[Any]] = {}
    for entry in entries:
        if entry.get("event") == "feasibility":
            settled[str(entry.get("id") or "")] = list(entry.get("infeasible") or ())
    return {cid: broken for cid, broken in settled.items() if broken}


def _refuse_infeasible(run_root: Path, broke: dict[str, list[Any]], cids: Any) -> None:
    """Refuse (``AdoptionError``) when every candidate in ``cids`` broke a limit."""
    cids = [str(cid) for cid in cids]
    if cids and all(cid in broke for cid in cids):
        said = "; ".join(
            f"{cid}: " + ", ".join(f"{b['limit']} {b['value']:g} against {b['bound']:g}"
                                   for b in broke[cid]) for cid in cids[:5])
        raise AdoptionError(
            f"{NO_FEASIBLE}: every candidate of {run_root} that could win broke a limit of "
            f"the run's objective ({said}); there is nothing to adopt (docs/objectives.md)")


def best(run_root: Path) -> dict[str, Any]:
    """The winner: the highest-scoring candidate whose state the run recorded.

    Read from the journal, because that is the only artifact that carries a
    candidate's *state*. `report.json` carries the score, and `state.json`'s
    population carries the edits, and neither can be run.

    The order is the run report's own -- score descending, then id ascending
    (`Loop.leaderboard`) -- so this and `report.json` name the same candidate.
    Insertion order would pick the seed on a tie and adopt the baseline as the
    result while the report named a structural winner. Candidates the run recorded
    as rejected are skipped, for the same reason: the report skips them too.
    """
    run_root = Path(run_root)
    entries = _journal_entries(run_root)
    gated = _gate_winner(run_root, entries)
    if gated is not None:
        return gated
    chosen = _strategy_winner(run_root, entries)
    if chosen is not None:
        return chosen
    scores = _score_by_id(entries)
    rejected = _rejected_ids(entries)
    broke = _infeasible_ids(entries)

    meta = _candidate_meta(entries)
    scored: list[tuple[float, str, dict[str, Any], list[Any], int]] = []
    order_index = 0
    for entry in entries:
        if entry.get("event") != "candidate":
            continue
        state = entry.get("state")
        if not isinstance(state, dict):
            continue
        candidate_id = str(entry.get("id") or "")
        if candidate_id in rejected:
            order_index += 1
            continue
        score = scores.get(candidate_id)
        if score is None:
            order_index += 1
            continue
        scored.append((score, candidate_id, state, list(entry.get("edits") or ()), order_index))
        order_index += 1

    if not scored:
        raise AdoptionError(
            f"{run_root} recorded no candidate that ran successfully, scored and kept its state; "
            "there is nothing to adopt"
        )
    _refuse_infeasible(run_root, broke, [c[1] for c in scored])
    scored = [c for c in scored if c[1] not in broke]
    try:
        strategy = json.loads((run_root / "config.json").read_text()).get("strategy", "default")
    except (OSError, json.JSONDecodeError, AttributeError):
        strategy = "default"
    if strategy == "default":
        winner_score, winner_id, winner_state, winner_edits, _ = min(
            scored, key=lambda c: (-c[0], *_adopt_tiebreak(c[1], c[4], meta, scores)))
    else:
        winner_score, winner_id, winner_state, winner_edits, _ = min(
            scored, key=lambda c: (-c[0], c[1]))
    winner_entry = next(
        (e for e in entries if e.get("event") == "candidate"
         and str(e.get("id") or "") == winner_id), {})
    return {
        "run": str(run_root),
        "candidate": winner_id,
        "score": winner_score,
        **_score_basis(entries, winner_id, winner_score),
        "edits": winner_edits,
        "state": winner_state,
        **({"source": winner_entry["source"]} if winner_entry.get("source") else {}),
        **({"class_name": winner_entry["class_name"]} if winner_entry.get("class_name") else {}),
        **({"package": winner_entry["package"]} if winner_entry.get("package") else {}),
        **({"run_inputs": winner_entry["run_inputs"]} if winner_entry.get("run_inputs") else {}),
    }


def _gate_winner(run_root: Path, entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The winner of a default-loop run with ``val_gate``: the best on val among the
    candidates the gate accepted (under ``checkpoint``, the applied ones: the gate's best
    checkpoint) and no person rejected.

    The report names that candidate (``Loop.leaderboard``'s first), so adopting takes
    the same one, whatever its train score (it has none when its train run failed).
    ``None`` for a run without the gate.
    """
    try:
        config = json.loads((run_root / "config.json").read_text())
    except (OSError, json.JSONDecodeError):
        config = next((entry.get("config") or {} for entry in entries
                       if entry.get("event") == "start"), {})
    if not config.get("val_gate"):  # refused with a custom strategy, which keeps its own gate
        return None
    gate: dict[str, Any] = {}
    for entry in entries:
        if entry.get("event") == "strategy_state":
            gate = (entry.get("state") or {}).get("val_gate") or {}
    rejected = _rejected_ids(entries)
    states = {str(entry.get("id")): entry for entry in entries
              if entry.get("event") == "candidate" and isinstance(entry.get("state"), dict)}
    cache = {str(k): float(v) for k, v in (gate.get("val_cache") or {}).items()}
    pool = gate.get("selection") == "pool"
    # Under ``pool`` every judged candidate may be in the pool; else only the accepted.
    judged = list(gate.get("accepted") or ()) + (list(gate.get("rejected") or ()) if pool else [])
    eligible = [str(cid) for cid in judged if str(cid) not in rejected and str(cid) in states]
    if not eligible:
        raise AdoptionError(
            f"{run_root} ran with the validation gate, which accepted no candidate that a "
            "person has not rejected and whose state was recorded; there is nothing to adopt"
        )
    broke = _infeasible_ids(entries)
    _refuse_infeasible(run_root, broke, eligible)
    eligible = [cid for cid in eligible if cid not in broke]
    trains = _score_by_id(entries)
    strategy = config.get("strategy", "default")
    if strategy == "default":
        meta = _candidate_meta(entries)
        order = {cid: index for index, cid in enumerate(states)}
        if gate.get("selection") == "checkpoint":
            best_id = str(gate.get("best_candidate_id") or "")
            winner_id = min(eligible, key=lambda cid: (
                cid != best_id, -cache.get(cid, 0.0),
                -(trains[cid] if trains.get(cid) is not None else float("-inf")),
                *_adopt_tiebreak(cid, order.get(cid, len(order)), meta, trains)))
        elif pool:
            current = str(gate.get("current_candidate_id") or "")
            winner_id = min(eligible, key=lambda cid: (
                cid != current, -cache.get(cid, 0.0),
                -(trains[cid] if trains.get(cid) is not None else float("-inf")),
                *_adopt_tiebreak(cid, order.get(cid, len(order)), meta, trains)))
        else:
            winner_id = min(eligible, key=lambda cid: (
                -cache.get(cid, 0.0),
                -(trains[cid] if trains.get(cid) is not None else float("-inf")),
                *_adopt_tiebreak(cid, order.get(cid, len(order)), meta, trains)))
    else:
        order = {cid: index for index, cid in enumerate(states)}
        if gate.get("selection") == "checkpoint":
            best_id = str(gate.get("best_candidate_id") or "")
            winner_id = min(eligible, key=lambda cid: (
                cid != best_id, -cache.get(cid, 0.0), order.get(cid, len(order))))
        elif pool:
            current = str(gate.get("current_candidate_id") or "")
            winner_id = min(eligible, key=lambda cid: (
                cid != current, -cache.get(cid, 0.0),
                -(trains[cid] if trains.get(cid) is not None else float("-inf")),
                order.get(cid, len(order))))
        else:
            winner_id = min(eligible, key=lambda cid: (-cache.get(cid, 0.0), cid))
    found = states[winner_id]
    score = cache.get(winner_id, 0.0)
    train = _score_by_id(entries).get(str(winner_id))
    return {
        "run": str(run_root),
        "candidate": str(winner_id),
        "score": score,
        "score_basis": "val",
        "score_note": (f"{_number(score)} on val, the best the gate accepted; train "
                       + (_number(train) if train is not None else "none (its train run failed)")),
        "edits": list(found.get("edits") or ()),
        "state": found["state"],
        **({"source": found["source"]} if found.get("source") else {}),
        **({"class_name": found["class_name"]} if found.get("class_name") else {}),
        **({"package": found["package"]} if found.get("package") else {}),
        **({"run_inputs": found["run_inputs"]} if found.get("run_inputs") else {}),
    }


def _strategy_winner(run_root: Path, entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The winner of a run under a custom strategy, as the run itself named it.

    A strategy may pick its winner by a criterion the train scores do not show
    (``OuterLoop.best_candidate``: SkillOpt's val-gated best), and the report, the
    held-out audit and adoption's audit check all name that candidate. Taking the
    highest train score instead named another one, which adopting then refused
    because the audit described a different winner. The run's audit (``holdout.json``)
    names the winner of a finished run; a live one's is the strategy's recorded
    ``best_candidate_id``. ``None`` when the run used no custom strategy or named no
    winner whose state it recorded, and the train ranking applies.
    """
    try:
        config = json.loads((run_root / "config.json").read_text())
    except (OSError, json.JSONDecodeError):
        config = next((entry.get("config") or {} for entry in entries
                       if entry.get("event") == "start"), {})
    if str(config.get("strategy") or "default") == "default":
        return None
    state: dict[str, Any] = {}
    for entry in entries:
        if entry.get("event") == "strategy_state" and isinstance(entry.get("state"), dict):
            state = entry["state"]
    try:
        audit = json.loads((run_root / "holdout.json").read_text())
    except (OSError, json.JSONDecodeError):
        audit = {}
    winner_id = str((audit.get("winner") if isinstance(audit, dict) else None)
                    or state.get("best_candidate_id") or "")
    states = {str(entry.get("id")): entry for entry in entries
              if entry.get("event") == "candidate" and isinstance(entry.get("state"), dict)}
    if winner_id not in states or winner_id in _rejected_ids(entries):
        return None
    _refuse_infeasible(run_root, _infeasible_ids(entries), [winner_id])
    found = states[winner_id]
    train = _score_by_id(entries).get(winner_id)
    val = (state.get("val_cache") or {}).get(winner_id)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        scored: dict[str, Any] = {
            "score": float(val), "score_basis": "val",
            "score_note": (f"{_number(val)} on val, the {config.get('strategy')} strategy's "
                           "own winner; train " + (_number(train) if train is not None else "none")),
        }
    elif train is not None:
        scored = {"score": train, **_score_basis(entries, winner_id, train)}
    else:
        scored = {"score": None, "score_note": f"the {config.get('strategy')} strategy's own "
                                               "winner; the run recorded no score for it"}
    return {
        "run": str(run_root),
        "candidate": winner_id,
        **scored,
        "edits": list(found.get("edits") or ()),
        "state": found["state"],
        **({"source": found["source"]} if found.get("source") else {}),
        **({"class_name": found["class_name"]} if found.get("class_name") else {}),
        **({"package": found["package"]} if found.get("package") else {}),
        **({"run_inputs": found["run_inputs"]} if found.get("run_inputs") else {}),
    }


def _number(value: float) -> str:
    return format(round(float(value), 6), "g")


def _score_basis(entries: list[dict[str, Any]], candidate_id: str, score: float) -> dict[str, Any]:
    """What a winner's score is: the task's raw score.

    `package smoke` reports the mode's own score, so without this the adopted
    package's two numbers disagree with no reason given.
    """
    detail = next((entry for entry in reversed(entries) if entry.get("event") == "score"
                   and str(entry.get("id")) == candidate_id), {})
    raw = detail.get("raw_score")
    if not isinstance(raw, (int, float)) or isinstance(raw, bool):
        return {"score_note": f"{_number(score)} as the run recorded it; no raw score to compare"}
    return {"raw_score": raw, "score_note": f"{_number(score)} raw"}


#: What the adopt result says when ``--flatten`` asked for a full render.
FLATTENED_NOTE = ("--flatten: build() and declare() were rendered whole from the "
                  "winner's recorded state")

#: The ``writeback`` record's reason when ``--flatten`` asked for the full render.
FLATTENED_REASON = "--flatten"

#: What it says when the smallest change could not be written (the reason follows).
FALLBACK_NOTE = ("the winner could not be written as a change to the searched mode's "
                 "code, so build() and declare() were rendered whole from its recorded "
                 "state")


def _winner_mode_source(winner: dict[str, Any], package: str, mode_name: str,
                        run_root: Path) -> str:
    """The adopted ``mode.py`` from code that builds the winner (module docstring).

    ``winner["source"]`` -- the searched mode's code with the winner written into it --
    with each relative import resolved against the package it was loaded from (the
    adopted module lives in another package), then ``Adopted``, a subclass of
    ``winner["class_name"]``: ``build()`` and ``declare()`` are inherited unchanged,
    and a launch value in ``run_inputs`` becomes that knob's default.
    """
    import ast

    source = _absolute_imports(str(winner["source"]), str(winner.get("package") or ""))
    class_name = str(winner.get("class_name") or "")
    tree = ast.parse(source)
    if not any(isinstance(node, ast.ClassDef) and node.name == class_name
               for node in tree.body):
        raise AdoptionError(
            f"the winner's code defines no class {class_name!r} at its top level, so "
            "there is nothing to adopt from it")
    inputs = dict(winner.get("run_inputs") or {})
    lines = [
        "",
        "",
        f"class Adopted({class_name}):",
        f'    """The winner of a run of `{package}/{mode_name}`, as a mode of its own.',
        "",
        f"    Candidate {winner['candidate']} of the run at {run_root}. Its build() and",
        f"    declare() are {class_name}'s above, with the winner written in. Written by",
        "    `refactory_dsh.adopt`; edit it like any other mode.",
        '    """',
        "",
        f"    name = {mode_name!r}",
        "    adopted = True",
    ]
    if inputs:
        lines += [
            "",
            "    #: The values the run was launched with (``--knob``): the adopted defaults.",
            f"    LAUNCH_VALUES = {inputs!r}",
            "",
            "    @classmethod",
            "    def declare(cls):",
            "        import dataclasses",
            "",
            "        knobs = super().declare()",
            "        for name, value in cls.LAUNCH_VALUES.items():",
            "            knobs[name] = dataclasses.replace(knobs[name],",
            "                                              default=knobs[name].coerce(value))",
            "        return knobs",
        ]
    return source.rstrip("\n") + "\n" + "\n".join(lines) + "\n"


def _absolute_imports(source: str, package: str) -> str:
    """``source`` with every relative import resolved against ``package``."""
    import ast
    import importlib.util

    tree = ast.parse(source)
    found = [node for node in ast.walk(tree)
             if isinstance(node, ast.ImportFrom) and node.level]
    if not found:
        return source
    if not package:
        raise AdoptionError(
            "the winner's code has relative imports but its journal names no package "
            "to resolve them against")
    lines = source.splitlines(keepends=True)
    for node in sorted(found, key=lambda n: (n.lineno, n.col_offset), reverse=True):
        module = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
        text = ast.unparse(ast.ImportFrom(module=module, names=node.names, level=0))
        start, end = node.lineno - 1, node.end_lineno - 1  # type: ignore[operator]
        # ast's columns count UTF-8 bytes.
        head = lines[start].encode()[:node.col_offset].decode()
        tail = lines[end].encode()[node.end_col_offset:].decode()
        lines[start:end + 1] = [head + text + tail]
    return "".join(lines)


def _mode_source(
    package: str, mode_name: str, state: dict[str, Any], project: Path
) -> str:
    """The adopted package's mode rendered from a recorded state: ``declare()`` and
    ``build()``. Only for ``--flatten``, or a winner that could not be written as a
    change to the searched mode's code (`_try_writeback`).

    The class subclasses the searched one (keeping its ops and ``score()``), with a
    rendered ``declare()`` whose defaults are the winner's knob values and a rendered
    ``build()`` that reconstructs the winner's graph.  No state literal, no sidecar
    file: the code IS the source of truth, readable and editable like any other mode.
    """
    from refactory_dsh.render_mode import render_build, render_declare

    module, cls_name = _resolve_mode_class(package, mode_name, project)
    build_src = render_build(state)
    declare_src = render_declare(state)

    return (
        '"""An adopted mode: the winner of a run, as code.\n\n'
        f"Adopted from `{package}/{mode_name}`. The class is the one that was\n"
        "searched, so its ops and its `score()` are the same code; the graph and\n"
        "the knob defaults are what the search found, rendered as `build()` and\n"
        "`declare()`. Written by `refactory_dsh.adopt`; edit it like any other mode.\n"
        '"""\n\n'
        "from __future__ import annotations\n\n"
        "from refactory_dsh.nn.graph import Graph, Node\n"
        "from refactory_dsh.nn.knob import Knob\n\n"
        f"from {module} import {cls_name}\n\n\n"
        f"class Adopted({cls_name}):\n"
        '    """The winner of a run, as a mode of its own."""\n\n'
        f"    name = {mode_name!r}\n"
        "    adopted = True\n\n"
        f"{declare_src}\n\n"
        f"{build_src}\n"
    )


def _resolve_mode_class(package: str, mode_name: str, project: Path
                        ) -> tuple[str, str]:
    """The module path and class name for a mode, read from the package.

    Returns ``(module, class_name)`` so the import in the generated source
    points to the class's own module, not a guessed ``<package>.mode``.
    """
    loaded = registry.load(package, project)
    for mode_class in loaded.modes:
        if mode_class.name == mode_name:
            return mode_class.__module__, mode_class.__qualname__
    raise AdoptionError(
        f"{package} has no mode {mode_name!r}; known: "
        f"{[m.name for m in loaded.modes]}"
    )


def _verify_round_trip(
    mode_class: type, winner_state: dict[str, Any], destination: Path
) -> None:
    """Construct the written mode and compare its state with the winner's.

    Refuses (cleans up *destination*) on any mismatch so a silently-wrong
    adoption is never committed.  ``render_declare`` bakes the value as the
    new default, so ``spec.default`` is expected to change; every other field
    — values, graph, ports, memory, spec kind/lo/hi/enum/frozen — must match.
    """
    import shutil

    adopted = mode_class()
    got = adopted.state_dict()
    def _trunc(value: Any, limit: int = 80) -> str:
        s = repr(value)
        return s if len(s) <= limit else s[:limit] + "..."

    winner_knobs = winner_state.get("knobs") or {}
    got_knobs = got.get("knobs") or {}

    if set(got_knobs) != set(winner_knobs):
        extra = sorted(set(got_knobs) - set(winner_knobs))
        missing = sorted(set(winner_knobs) - set(got_knobs))
        shutil.rmtree(destination, ignore_errors=True)
        raise AdoptionError(
            f"knob set mismatch: extra={extra}, missing={missing}"
        )
    for kname in winner_knobs:
        orig = winner_knobs[kname]
        actual = got_knobs[kname]
        if actual["value"] != orig["value"]:
            shutil.rmtree(destination, ignore_errors=True)
            raise AdoptionError(
                f"knob {kname!r}: got {_trunc(actual['value'])}, winner {_trunc(orig['value'])}"
            )
        orig_spec = {k: v for k, v in orig["spec"].items() if k != "default"}
        got_spec = {k: v for k, v in actual["spec"].items() if k != "default"}
        if got_spec != orig_spec:
            shutil.rmtree(destination, ignore_errors=True)
            raise AdoptionError(
                f"knob {kname!r}: spec (excluding default) differs"
            )

    if got["graph"] != winner_state["graph"]:
        shutil.rmtree(destination, ignore_errors=True)
        raise AdoptionError("graph differs from winner")
    if got.get("ports") != winner_state.get("ports"):
        shutil.rmtree(destination, ignore_errors=True)
        raise AdoptionError("ports differ from winner")
    if got.get("memory") != winner_state.get("memory"):
        shutil.rmtree(destination, ignore_errors=True)
        raise AdoptionError("memory differs from winner")


def _try_writeback(package: str, mode_name: str, winner: dict[str, Any], project: Path,
                   run_root: Path) -> tuple[str, dict[str, Any]] | str:
    """The adopted ``mode.py`` as the searched mode's code with the winner written in
    (`refactory_dsh.writeback`), and the ``writeback`` record of the changes; or, when
    that cannot be done so the copy builds the winner exactly, the reason.

    The seed is the searched mode as its code stands: its source file and the state
    that code builds. The search ran on graph data, so the winner is a state, and the
    difference between the two is what is written.
    """
    import sys

    from refactory_dsh.writeback import verify_round_trip, write_back

    module_name, class_name = _resolve_mode_class(package, mode_name, project)
    if "." in class_name:
        return f"the mode's class {class_name!r} is not defined at the top level of its module"
    from refactory_dsh import shielded_package

    if shielded_package.wanted(registry.where(package, project)):
        # Writing the change in means loading the written code here to check it builds
        # the winner; a package a model wrote is loaded only behind the shield.
        return (f"{package} is code a model wrote, which is loaded only behind the shield, "
                "not here where the change would be checked")
    module = sys.modules.get(module_name)
    mode_class = getattr(module, class_name, None)
    try:
        source = Path(getattr(module, "__file__", None) or "").read_text()
    except OSError as error:
        return f"the mode's code cannot be read: {error}"
    module_package = str(getattr(module, "__package__", "") or "")
    try:
        seed_state = mode_class().state_dict()  # type: ignore[misc]
        written = write_back(source, class_name, seed_state, winner["state"],
                             package=module_package)
    except Exception as error:  # noqa: BLE001 -- any failure falls back to the render
        return f"the change could not be written: {error}"
    mode_source = _winner_mode_source(
        {"source": written.source, "class_name": class_name, "package": module_package,
         "candidate": winner["candidate"]},
        package, mode_name, run_root)
    mismatch = verify_round_trip(mode_source, "Adopted", winner["state"])
    if mismatch is not None:
        return f"the written code does not build the winner ({mismatch})"
    return mode_source, {
        "minimal": True,
        "changes": [{"description": c.description, "tier": c.tier} for c in written.changes],
        "in_place": sum(1 for c in written.changes if c.tier == 1),
        "fallback": sum(1 for c in written.changes if c.tier == 2),
    }


def _check_holdout(run_root: Path, candidate_id: str, *, allow_overfit: bool) -> None:
    """Require a completed audit for this winner, including an explicit no-holdout result."""
    path = run_root / "holdout.json"
    try:
        audit = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise AdoptionError(
            "no readable held-out audit is recorded; finish the search before adopting"
        ) from error
    if not isinstance(audit, dict) or audit.get("winner") != candidate_id:
        raise AdoptionError("the held-out audit does not describe the current winner; re-audit it before adopting")
    status = audit.get("status")
    if status is None:
        # Older journals did not name audit status. Accept their actual measured
        # score or explicit lack of a split, never a failed/unavailable measurement.
        instances = audit.get("instances") or {}
        if audit.get("holdout") is not None:
            status = "measured"
        elif instances.get("holdout") == 0 or str(audit.get("note", "")).startswith("the mode has no data node"):
            status = "not_applicable"
    if status not in ("measured", "not_applicable"):
        raise AdoptionError(f"cannot adopt: {audit.get('note') or 'the required held-out audit is unavailable'}")
    if audit.get("overfit") and not allow_overfit:
        raise AdoptionError(
            f"the gap the search added between val and test, {audit.get('added_gap')}, "
            f"exceeds {audit.get('threshold')}; "
            "pass --allow-overfit to adopt it anyway"
        )


def adopt(
    run_root: Path,
    *,
    as_name: str,
    project: Path | None = None,
    mode: str = "",
    allow_overfit: bool = False,
    flatten: bool = False,
) -> dict[str, Any]:
    """Write the winner as a new package, honoring a legacy pending selection.

    ``mode`` is the identifier the run searched, as ``<package>/<name>``. It is
    read from the run's own journal when not given, so a caller does not have to
    remember what a run was about. A completed held-out audit must describe the
    winner. ``allow_overfit`` acknowledges a measured gap; it does not override
    an execution failure or a missing audit. ``flatten`` renders ``build()`` and
    ``declare()`` whole instead of writing the winner into the searched mode's code.
    A legacy finished-run Keep/Reject is recovered before selecting the winner;
    it changes selection records, without evaluating or proposing candidates.
    """
    run_root = Path(run_root)
    project = Path(project) if project is not None else project_for_nodes()
    # The name is checked by the same rule the package it writes is held to, and it
    # is checked here rather than after the directory exists: a name that is not a
    # package name used to fail as a half-written package, or as whatever the
    # filesystem said about a path that is not one component.
    _check_name(as_name)
    if (registry.packages_root() / as_name).is_dir():
        raise AdoptionError(f"{as_name} is a built-in package name; choose another "
                            f"(for example `--as {as_name}_tuned`)")
    from refactory_dsh.control import ControlError
    from refactory_dsh.finished_control import recover_selection
    from refactory_dsh.loop import LoopError

    try:
        recovered = recover_selection(run_root, project=project)
    except (ControlError, LoopError, ValueError, OSError) as error:
        raise AdoptionError(f"could not recover the pending selection: {error}") from error
    winner = best(run_root)
    _check_holdout(run_root, winner["candidate"], allow_overfit=allow_overfit)
    if not mode:
        for entry in _journal_entries(run_root):
            if entry.get("event") == "start" and entry.get("mode"):
                mode = str(entry["mode"])
                break
    if "/" not in mode:
        raise AdoptionError(
            f"cannot tell which mode {run_root} searched; pass it as <package>/<name>"
        )
    package, mode_name = mode.split("/", 1)

    from refactory_dsh.nn.chain import chain_stages, refuse_chain
    from refactory_dsh.nn.package import PackageError
    try:
        _, _revise_cls = registry.resolve(project, mode)
    except PackageError:
        pass
    else:
        _stages = chain_stages(_revise_cls().graph())
        if _stages:
            raise AdoptionError(refuse_chain(mode, _stages))

    destination = registry.workspace_root(project) / as_name
    if destination.exists():
        raise AdoptionError(
            f"{destination} already exists; adopting never overwrites, so choose "
            "another name or remove it first"
        )

    destination.mkdir(parents=True)
    # A half-written package is worse than none: adopting never overwrites, so a
    # residue makes the name unusable, and the catalogue warns about a package whose
    # mode module was never written. Written first, moved into place only when every
    # file is there.
    try:
        (destination / "__init__.py").write_text(
            '"""A package holding one adopted mode.\n\n'
            f"Produced by `refactory_dsh.adopt` from the run at {run_root}.\n"
            '"""\n\n'
            "from __future__ import annotations\n\n"
            "from refactory_dsh.nn import Package\n\n"
            "from .mode import Adopted\n\n"
            f"PACKAGE = Package(\n"
            f"    name={as_name!r},\n"
            f"    description='The winner of a run of {mode}, as a mode of its own.',\n"
            "    modes=(Adopted,),\n"
            f"    ops={('refactory_packages.' + package + '.ops',)!r},\n"
            ")\n"
        )
        # The searched mode must exist either way: it names the adopted mode.
        _resolve_mode_class(package, mode_name, project)
        if flatten:
            written = FLATTENED_REASON
        else:
            written = _try_writeback(package, mode_name, winner, project, run_root) \
                or "write-back unavailable"
        if isinstance(written, tuple):
            mode_source, writeback_report = written
        else:
            mode_source = _mode_source(package, mode_name, winner["state"], project)
            writeback_report = {"minimal": False, "reason": written}
        (destination / MODE_FILE).write_text(mode_source)
        (destination / ADOPTED).write_text(
            json.dumps(
                {
                    "adopted_from": mode,
                    "run": str(run_root),
                    "candidate": winner["candidate"],
                    "score": winner["score"],
                    "edits": winner["edits"],
                    "writeback": writeback_report,
                    "resolved_profile": json.loads((run_root / "resolved-profile.json").read_text()) if (run_root / "resolved-profile.json").is_file() else None,
                    "holdout": json.loads((run_root / "holdout.json").read_text()),
                },
                indent=2,
            )
        )
    except Exception:
        import shutil

        shutil.rmtree(destination, ignore_errors=True)
        raise

    try:
        from refactory_dsh import shielded_package

        if shielded_package.model_wrote(registry.where(package, project)):
            # The adopted mode subclasses the searched one and runs its ops: a copy of code
            # a model wrote (built, or still being built) stays behind the shield that code
            # runs behind (as `registry.add` keeps it for a copy).
            registry._write_origin(destination, origin=f"adopted from {mode}", trust="generated",
                                   source_name=package, confined=True)
        registry.install_workspace(project)
        loaded = registry.load(as_name, project)
    except Exception:
        import shutil

        # As above: a package that cannot be loaded is not left to take the name.
        shutil.rmtree(destination, ignore_errors=True)
        raise
    _verify_round_trip(loaded.modes[0], winner["state"], destination)
    result = {
        "package": as_name,
        "mode": f"{as_name}/{loaded.modes[0].name}",
        "adopted_from": mode,
        "candidate": winner["candidate"],
        "score": winner["score"],
        **{key: winner[key] for key in ("raw_score", "score_basis", "score_note") if key in winner},
        "edits": winner["edits"],
        "package_root": str(destination),
        "route": "minimal" if writeback_report["minimal"] else "flattened",
        "changes": len(writeback_report.get("changes") or ()),
        "writeback": writeback_report,
    }
    if not writeback_report["minimal"]:
        result["note"] = (FLATTENED_NOTE if flatten
                          else f"{FALLBACK_NOTE}: {writeback_report['reason']}")
    if recovered is not None:
        result["recovered_control"] = recovered
    return result


def _candidate_by_id(
    run_root: Path, candidate_id: str
) -> dict[str, Any]:
    """A specific candidate by its id, with the state the run recorded for it."""
    entries = _journal_entries(run_root)
    for entry in entries:
        if (entry.get("event") == "candidate"
                and str(entry.get("id") or "") == candidate_id
                and isinstance(entry.get("state"), dict)):
            scores = _score_by_id(entries)
            score = scores.get(candidate_id)
            return {
                "run": str(run_root),
                "candidate": candidate_id,
                "score": score,
                "edits": list(entry.get("edits") or ()),
                "state": entry["state"],
                **({"source": entry["source"]} if entry.get("source") else {}),
                **({"class_name": entry["class_name"]} if entry.get("class_name") else {}),
                **({"package": entry["package"]} if entry.get("package") else {}),
                **({"run_inputs": entry["run_inputs"]} if entry.get("run_inputs") else {}),
            }
    raise AdoptionError(
        f"no candidate {candidate_id!r} with a recorded state in {run_root}"
    )


def _read_strategy(run_root: Path) -> str:
    """The strategy name from the run's config.json or journal."""
    try:
        return str(json.loads((run_root / "config.json").read_text()).get("strategy", "default"))
    except (OSError, json.JSONDecodeError):
        for entry in _journal_entries(run_root):
            if entry.get("event") == "start":
                return str((entry.get("config") or {}).get("strategy", "default"))
    return "default"


def adopt_candidate(
    run_root: Path,
    *,
    candidate_id: str,
    as_name: str,
    project: Path | None = None,
    mode: str = "",
    flatten: bool = False,
) -> dict[str, Any]:
    """Write a named candidate as a new package.

    Allowed only for runs whose strategy is ``structure_step``.  Records
    the adoption as "unaudited" and needs no ``holdout.json``.  Refuses
    chain modes exactly as ``adopt`` does.
    """
    run_root = Path(run_root)
    project = Path(project) if project is not None else project_for_nodes()
    _check_name(as_name)
    if (registry.packages_root() / as_name).is_dir():
        raise AdoptionError(f"{as_name} is a built-in package name; choose another "
                            f"(for example `--as {as_name}_tuned`)")

    strategy = _read_strategy(run_root)
    if strategy != "structure_step":
        raise AdoptionError(
            f"--candidate is allowed only for structure_step runs, "
            f"not {strategy!r}"
        )

    winner = _candidate_by_id(run_root, candidate_id)

    if not mode:
        for entry in _journal_entries(run_root):
            if entry.get("event") == "start" and entry.get("mode"):
                mode = str(entry["mode"])
                break
    if "/" not in mode:
        raise AdoptionError(
            f"cannot tell which mode {run_root} searched; pass it as <package>/<name>"
        )
    package, mode_name = mode.split("/", 1)

    from refactory_dsh.nn.chain import chain_stages, refuse_chain
    from refactory_dsh.nn.package import PackageError
    try:
        _, _revise_cls = registry.resolve(project, mode)
    except PackageError:
        pass
    else:
        _stages = chain_stages(_revise_cls().graph())
        if _stages:
            raise AdoptionError(refuse_chain(mode, _stages))

    destination = registry.workspace_root(project) / as_name
    if destination.exists():
        raise AdoptionError(
            f"{destination} already exists; adopting never overwrites, so choose "
            "another name or remove it first"
        )

    destination.mkdir(parents=True)
    try:
        (destination / "__init__.py").write_text(
            '"""A package holding one adopted mode.\n\n'
            f"Produced by `refactory_dsh.adopt` from the run at {run_root}.\n"
            '"""\n\n'
            "from __future__ import annotations\n\n"
            "from refactory_dsh.nn import Package\n\n"
            "from .mode import Adopted\n\n"
            f"PACKAGE = Package(\n"
            f"    name={as_name!r},\n"
            f"    description='The winner of a run of {mode}, as a mode of its own.',\n"
            "    modes=(Adopted,),\n"
            f"    ops={('refactory_packages.' + package + '.ops',)!r},\n"
            ")\n"
        )
        _resolve_mode_class(package, mode_name, project)
        if flatten:
            written = FLATTENED_REASON
        else:
            written = _try_writeback(package, mode_name, winner, project, run_root) \
                or "write-back unavailable"
        if isinstance(written, tuple):
            mode_source, writeback_report = written
        else:
            mode_source = _mode_source(package, mode_name, winner["state"], project)
            writeback_report = {"minimal": False, "reason": written}
        (destination / MODE_FILE).write_text(mode_source)
        (destination / ADOPTED).write_text(
            json.dumps(
                {
                    "adopted_from": mode,
                    "run": str(run_root),
                    "candidate": winner["candidate"],
                    "score": winner["score"],
                    "edits": winner["edits"],
                    "writeback": writeback_report,
                    "audit": "unaudited",
                },
                indent=2,
            )
        )
    except Exception:
        import shutil

        shutil.rmtree(destination, ignore_errors=True)
        raise

    try:
        from refactory_dsh import shielded_package

        if shielded_package.model_wrote(registry.where(package, project)):
            registry._write_origin(destination, origin=f"adopted from {mode}", trust="generated",
                                   source_name=package, confined=True)
        registry.install_workspace(project)
        loaded = registry.load(as_name, project)
    except Exception:
        import shutil

        shutil.rmtree(destination, ignore_errors=True)
        raise
    _verify_round_trip(loaded.modes[0], winner["state"], destination)
    return {
        "package": as_name,
        "mode": f"{as_name}/{loaded.modes[0].name}",
        "adopted_from": mode,
        "candidate": winner["candidate"],
        "score": winner["score"],
        "edits": winner["edits"],
        "package_root": str(destination),
        "route": "minimal" if writeback_report["minimal"] else "flattened",
        "changes": len(writeback_report.get("changes") or ()),
        "writeback": writeback_report,
        "audit": "unaudited",
    }
