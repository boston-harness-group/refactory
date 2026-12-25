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
  a failure refuses (``E-trial-audit``), a different result is a note;
- one model call per step judges whether the step did what its definition says
  (``E-trial-verdict``). A refusal counts only when it quotes the evidence it was given.
  A step a macro adds only to hand files on or to route (`plumbing`) gets no call.

A step no trial item reached is noted "not exercised". A step whose visit left no
snapshot (a run on the spine keeps none) is recorded inconclusive: the audit never
reads the item's current files in their place.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

TRIAL_AUDIT_CODE = "E-trial-audit"
TRIAL_VERDICT_CODE = "E-trial-verdict"
#: The verdicts of a candidate that went on with its added steps not audited: the audit
#: could not run, or there was no passed trial to read. Never reused: asked again.
UNAUDITED = ("error", "not audited")

#: The most characters of one file, prompt or reply the model audit is shown.
EVIDENCE_CHARS = 4000
#: The most characters of the receiving step's worker session it is shown: the whole
#: session up to this, else its start and its end with the cut marked between them.
SESSION_CHARS = 20000
#: A quote this long counts when the evidence holds it anywhere; a shorter one only
#: when it is the whole of one piece of evidence (a file that holds ``NO``).
QUOTE_CHARS = 10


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
    empty on ``item`` (``after``: what its visit left, `items.STEP_SNAPSHOTS`)."""
    return [f"{TRIAL_AUDIT_CODE}: the added step {step!r} left its declared output {name!r} "
            f"{'absent' if not (after / name).exists() else 'empty'} on trial item {item!r}"
            for name in writes if not (after / name).exists() or _blank(after / name)]


def session(step: str, folder: Path) -> str:
    """The plain transcript of ``step``'s latest worker session in ``folder``
    (`items._step_worker`: its tool calls and errors), whole up to `SESSION_CHARS`;
    a longer one as its first and last halves of that, with a line between them saying
    how much was left out and where. Empty when the step has no worker record or no
    transcript beside it."""
    from refactory_dsh.items import _step_worker

    path, _record, _why = _step_worker(step, Path(folder) / ".refactory" / "workers")
    transcript = path.with_name(path.stem + ".transcript.jsonl") if path is not None else None
    if transcript is None or not transcript.is_file():
        return ""
    text = _text(transcript)
    if len(text) <= SESSION_CHARS:
        return text
    half = SESSION_CHARS // 2
    return (f"{text[:half]}\n[session cut here: characters {half} to {len(text) - half} of "
            f"{len(text)} are left out; the first and last {half} are shown]\n{text[-half:]}")


def plumbing(node: Any) -> bool:
    """Whether a step only hands on or routes what other steps made, so there is
    nothing of its own for the model audit to judge: an op with no effect on the score
    (a macro's ``_inputs`` collector), and a gate that routes on another step's word or
    failure (`snippet.VERDICT`, `graph.FALLBACK_GATE_CALL`)."""
    from refactory_dsh.nn.graph import FALLBACK_GATE_CALL
    from refactory_dsh.snippet import VERDICT

    return ((node.kind == "op" and node.score_effect == "none")
            or (node.kind == "gate" and node.evaluator in (VERDICT, FALLBACK_GATE_CALL)))


# ── the model audit ──────────────────────────────────────────────────────

SYSTEM = ("You audit one step that was added to a pipeline, from the record of a trial "
          "run. You answer in the format asked for, and quote the record exactly.")

#: The same for every pipeline and task: only the definition and the evidence differ.
AUDIT_PROMPT = """\
# Audit of an added step

A step was added to a pipeline, and the pipeline was then run on a few trial items. \
Judge whether the added step did, on these items, what its definition says it does.

## The added step

{definition}

## What the trial run recorded

{evidence}

## What to answer

Going only by the definition and the record above:
1. Given what the step read, is what it wrote what its definition says it makes?
2. Did the step after it receive that output in a form it could use?

Answer `passed` unless the record shows the step did not do its job. Refuse only for \
what the record shows, never for what it leaves out.

First line, exactly one of:

VERDICT: passed
VERDICT: refused

Then say why in one to three sentences. A refusal must quote, between backticks and \
character for character, the part of the record above that shows the problem; a \
refusal that quotes nothing from the record is not counted.
"""


def _cut(text: Any) -> str:
    text = str(text)
    return text if len(text) <= EVIDENCE_CHARS else (
        text[:EVIDENCE_CHARS] + f"\n[cut: {len(text) - EVIDENCE_CHARS} more characters]")


def definition(step: str, graph: Any, values: Mapping[str, Any]) -> list[tuple[str, str]]:
    """The added step as the run had it, as labelled pieces: its kind, what it reads
    and writes, and its prompts or code with the run's knob values (`Node.bound`)."""
    node = graph.nodes[step]
    pieces = [("Step", f"`{step}` ({node.kind}); reads {list(node.reads)}; writes "
                       f"{list(node.writes)}; facts {list(node.produces)}")]
    for field, label in (("system_prompt_template", "System prompt"),
                         ("prompt_template", "Prompt"), ("code", "Code")):
        value = node.bound(field, values) if hasattr(node, field) else None
        if value:
            pieces.append((label, _cut(value)))
    return pieces


def item_evidence(step: str, receiver: str | None, folder: Path, snapshot: Path,
                  reads: Sequence[str], writes: Sequence[str]) -> list[tuple[str, str]]:
    """What one trial item recorded of the step, as labelled pieces: the files and the
    facts it read and made (its visit's snapshot), its model calls and visits, and the step after
    it: its model calls and its worker's session (`session`)."""
    item = _item(folder)
    pieces = [(f"Item {item}: `{name}` as the step read it", _cut(text))
              for name, text in _files(snapshot / "before", reads).items()]
    pieces += [(f"Item {item}: fact `{name}` as the step read it", _cut(text))
               for name, text in _facts(snapshot, "before").items()]
    pieces += [(f"Item {item}: `{name}` as the step left it", _cut(text))
               for name, text in _files(snapshot / "after", writes).items()]
    pieces += [(f"Item {item}: fact `{name}` as the step left it", _cut(text))
               for name, text in _facts(snapshot, "after").items()]
    for who, label in ((step, "the step"), (receiver, f"the step after it, `{receiver}`")):
        for visit in _visits(who, folder) if who else ():
            for key in ("prompt", "response", "output", "verdict", "reason"):
                if visit.get(key) not in (None, ""):
                    pieces.append((f"Item {item}: {key} of {label}", _cut(visit[key])))
    if receiver and (said := session(receiver, folder)):
        pieces.append((f"Item {item}: worker session of the step after it, `{receiver}`", said))
    return pieces


def _shown(pieces: Sequence[tuple[str, str]]) -> str:
    return "\n\n".join(f"### {label}\n\n````\n{text}\n````" for label, text in pieces) or "(nothing)"


def audit_prompt(defined: Sequence[tuple[str, str]], evidence: Sequence[tuple[str, str]]) -> str:
    """The model audit's request: `AUDIT_PROMPT` with the definition and the evidence."""
    return AUDIT_PROMPT.format(definition=_shown(defined), evidence=_shown(evidence))


_VERDICT = re.compile(r"^\s*VERDICT:\s*(passed|refused)\b", re.MULTILINE | re.IGNORECASE)
_QUOTES = (re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL), re.compile(r"`([^`\n]+)`"),
           re.compile(r'"([^"\n]+)"'))


def cited(reasoning: str, pieces: Sequence[tuple[str, str]]) -> bool:
    """Whether ``reasoning`` quotes the evidence: a quote of `QUOTE_CHARS` or more that
    one piece holds, or a shorter one that is the whole of a piece."""
    texts = [text for _label, text in pieces]
    for pattern in _QUOTES:
        for match in pattern.finditer(reasoning):
            quote = match.group(1).strip()
            if quote and (any(quote == text.strip() for text in texts)
                          or len(quote) >= QUOTE_CHARS and any(quote in text for text in texts)):
                return True
    return False


def audit_verdict(reply: str, pieces: Sequence[tuple[str, str]]) -> tuple[str, str]:
    """The reply as ``(verdict, why)``: ``passed``; ``refused`` with the reply's reason,
    when it quotes ``pieces`` (`cited`); else ``inconclusive`` with what was wrong with
    the reply (no verdict line, or a refusal that quotes nothing it was given)."""
    match = _VERDICT.search(str(reply))
    if not match:
        return "inconclusive", "its reply has no VERDICT line"
    if match.group(1).lower() == "passed":
        return "passed", ""
    reasoning = str(reply)[match.end():].strip()
    if not cited(reasoning, pieces):
        return "inconclusive", "its refusal quotes nothing from the record it was given"
    return "refused", " ".join(reasoning.split())[:1000]


# ── the audit ────────────────────────────────────────────────────────────


def audit(state: Mapping[str, Any], steps: Sequence[str], run_dir: Path,
          ask: Callable[[str, str], str], *, parent_id: str = "") -> dict[str, Any]:
    """Audit the added ``steps`` of ``state`` on its trial run in ``run_dir``:
    ``{"verdict", "reasons", "notes", "errors"}``. ``verdict`` is ``refused`` (with
    ``reasons``), else ``error`` (a model call failed: ``errors``), else ``inconclusive``
    (a step that is not `plumbing` was not judged: no trial item reached it, it had no
    snapshot, or the reply did not count), else ``passed``.
    ``ask(prompt, step)`` is the model call; what it raises is recorded, not raised,
    but a spent budget."""
    from refactory_dsh import snippet
    from refactory_dsh.budgets import BudgetExhausted
    from refactory_dsh.items import missing_steps
    from refactory_dsh.nn.graph import Graph
    from refactory_dsh.nn.operators import MAP_CALL, elements_written
    from refactory_dsh.optim.checks import _recorded_dirs, code_dry_run, recorded_inputs

    graph = Graph.from_state(dict(state.get("graph") or {}))
    values = {name: (entry or {}).get("value") for name, entry in (state.get("knobs") or {}).items()}
    recorded = recorded_inputs(run_dir)
    reasons: list[str] = []
    notes: list[str] = []
    errors: list[str] = []
    unsure: list[str] = []
    #: Each step to judge, with the items it ran on and each one's snapshot.
    exercised: dict[str, list[tuple[Path, Path]]] = {}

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
        exercised[step] = kept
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

    if not reasons:
        for step, kept in exercised.items():
            node = graph.nodes[step]
            if plumbing(node):
                continue
            out = graph.out_edges(step)
            receiver = out[0].target if out else None
            defined = definition(step, graph, values)
            evidence = [piece for folder, found in kept
                        for piece in item_evidence(step, receiver, folder, found,
                                                   node.reads, node.writes)]
            try:
                reply = ask(audit_prompt(defined, evidence), step)
            except BudgetExhausted:
                raise
            except Exception as exc:  # noqa: BLE001 - recorded as the audit's error
                errors.append(f"the model audit of the added step {step!r} could not run: "
                              f"{type(exc).__name__}: {exc}")
                continue
            verdict, why = audit_verdict(reply, [*defined, *evidence])
            if verdict == "refused":
                reasons.append(f"{TRIAL_VERDICT_CODE}: the added step {step!r} did not do on "
                               f"its trial run what its definition says: {why}")
            elif verdict == "inconclusive":
                unsure.append(f"the model audit of the added step {step!r} is not counted: {why}")
    verdict = ("refused" if reasons else "error" if errors else "inconclusive" if unsure
               else "passed")
    return {"verdict": verdict, "reasons": reasons, "notes": [*unsure, *notes],
            **({"errors": errors} if errors else {})}
