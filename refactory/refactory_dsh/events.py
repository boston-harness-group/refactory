"""What a run says while it runs, in one vocabulary.

A run writes a durable record (``progress.jsonl``) and a person watching needs a
line now and then, not that file at the end. Both come from the same record: this
module owns the event names, which of them a person wants by default, and how one
is rendered. Nothing else invents a progress format, so the terminal, the web
panel and the file cannot disagree about what happened.

Two levels, and the difference is deliberate:

- **meaningful** — the events a person watching a search wants: the run's shape,
  each candidate's score, what the optimizer kept and refused, each epoch's best,
  the final report, the held-out audit, and what the run did with each control act
  a person asked for. Printed by default.
- **verbose** — everything else a run records, rendered as the raw event. Printed
  only when a caller asks, because a stream nobody can read is not streaming.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Callable, TextIO

#: The events a watcher gets by default. Everything else is verbose-only.
MEANINGFUL = frozenset({
    "init",
    "forward",
    "rescore",
    "checkpoint",
    "optimizer",
    "proposing",
    "proposing_heartbeat",
    "scheduler",
    "report",
    "holdout",
    "control",
})

#: Record keys the printer owns; a verbose line shows the event's own fields only.
_ENVELOPE = ("step", "epoch", "generation", "evaluations", "time")


def _score(value: Any) -> str:
    """A score as a person reads it, or `-` when the candidate was not scored."""
    if isinstance(value, bool) or value is None:
        return "-"
    if isinstance(value, (int, float)):
        return f"{float(value):.3f}"
    return str(value)


def render(record: dict[str, Any], *, verbose: bool = False) -> str | None:
    """One line for one event, or ``None`` when the default level hides it.

    ``verbose`` renders every event: the meaningful ones as they always read, the
    rest as the event's own fields, so a caller debugging a run sees what was
    recorded rather than a second, lossier format.
    """
    step = str(record.get("step", ""))
    epoch = record.get("epoch", 0)
    if step == "init":
        # A strategy that runs its own loop ignores the epochs and the batch size, so
        # its header says what shapes its search instead (``OuterLoop.run_shape``).
        head = (
            f"run · strategy {record.get('optimizer', '?')} · {record['shape']} · "
            if record.get("shape") else
            f"run · optimizer {record.get('optimizer', '?')} · "
            f"{record.get('epochs', '?')} epoch(s) x {record.get('batch_size', '?')} · "
        )
        return (
            head
            + f"population {record.get('population', '?')}"
            + (" · resumed" if record.get("resumed") else "")
            + (f" · warning: {record['warning']}" if record.get("warning") else "")
            + (f" · {record['note']}" if record.get("note") else "")
            + (f" · no tool steps: {record['tools_not_offered']}"
               if record.get("tools_not_offered") else "")
        )
    if step == "proposing":
        model = record.get("model") or "the model"
        batch = record.get("batch_size", "?")
        runs_root = record.get("runs_root") or "<runs-root>"
        return (
            f"epoch {epoch} · asking {model} for {batch} proposal(s) "
            f"(this can take several minutes; refactory status --run {runs_root} shows detail)"
        )
    if step == "proposing_heartbeat":
        minutes = int(record.get("elapsed_s", 0)) // 60
        return f"epoch {epoch} · still proposing · {minutes} min"
    if step == "forward":
        where = f"{record.get('index', '?')}/{record.get('of', '?')}"
        line = (
            f"epoch {epoch} · candidate {where} {record.get('candidate', '?')} · "
            f"score {_score(record.get('score'))}"
        )
        if record.get("exit_ok") is False:
            detail = str(record.get("error") or "").strip()
            return line + " · failed" + (f": {detail[:160]}" if detail else "")
        if record.get("duration_s") is not None:
            line += f" · {float(record['duration_s']):.1f}s"
        return line
    if step == "rescore":
        # Fresh evidence: the candidate the optimizer edits, rolled out again on this
        # epoch's train sample. Shown because it costs a whole train evaluation.
        if record.get("failed"):
            return (f"epoch {epoch} · fresh evidence: re-scoring {record.get('candidate', '?')} "
                    f"failed ({record.get('records')}/{record.get('expected')} items"
                    + (f": {str(record.get('error'))[:120]}" if record.get("error") else "")
                    + "); its previous records stay")
        line = (f"epoch {epoch} · fresh evidence: re-scored {record.get('candidate', '?')} on "
                f"this epoch's train sample · score {_score(record.get('score'))}")
        if record.get("duration_s") is not None:
            line += f" · {float(record['duration_s']):.1f}s"
        return line
    if step == "checkpoint":
        # ``selection`` ``checkpoint``: the change applied this round, with its one val run.
        if not record.get("applied"):
            return (f"epoch {epoch} · checkpoint: nothing applied "
                    f"({record.get('not_applied', 0)} not applied) · val best "
                    f"{_score(record.get('best_val'))}")
        return (f"epoch {epoch} · checkpoint: applied {record['applied']} · val "
                f"{_score(record.get('val'))} · "
                + ("new best" if record.get("new_best")
                   else f"best {_score(record.get('best_val'))}")
                + (f" · {record['not_applied']} not applied" if record.get("not_applied") else ""))
    if step == "smoke":
        # A failed smoke check is shown: the change is refused (E-smoke) and goes to repair.
        if record.get("outcome") == "failed" or verbose:
            errors = record.get("errors") or []
            first = errors[0] if errors else {}
            why = (f"{first.get('kind')}" + (f" at {first['node']}" if first.get("node") else "")
                   if first else str(record.get("error") or "")[:160])
            return (f"epoch {epoch} · smoke check of {record.get('candidate', '?')} on "
                    f"{record.get('items', '?')} train item(s): {record.get('outcome', '?')}"
                    + (f" ({why})" if why else ""))
        return None
    if step == "optimizer":
        # Each count says what it counts: this epoch's proposals, each either accepted
        # for evaluation or refused, so the first is the sum of the other two (dm-265).
        line = (
            f"epoch {epoch} · proposals {record.get('proposed', 0)} this epoch: "
            f"accepted {record.get('accepted', 0)} for evaluation, "
            f"refused {record.get('refused', 0)}"
        )
        epoch_codes = record.get("epoch_refusal_codes")
        codes = record.get("refusal_codes")
        if isinstance(epoch_codes, dict):
            if epoch_codes:
                line += " (" + ", ".join(f"{code} {count}" for code, count
                                         in sorted(epoch_codes.items())) + ")"
        elif isinstance(codes, dict) and codes:
            # A record from before the epoch's own codes were kept: the run's tally.
            shown = ", ".join(f"{code} {count}" for code, count in sorted(codes.items()))
            line += f" (run so far: {shown})"
        # Proposals refused, then fixed by a slim repair call and accepted (counted among
        # the accepted), and accepted ones whose mechanics the attempt path fixed itself.
        if record.get("repaired") or record.get("repair_calls"):
            repaired_codes = record.get("repaired_codes")
            line += (f", repaired {record.get('repaired', 0)}"
                     + (" (" + ", ".join(f"{code} {count}" for code, count
                                         in sorted(repaired_codes.items())) + ")"
                        if isinstance(repaired_codes, dict) and repaired_codes else "")
                     + f" in {record.get('repair_calls', 0)} repair call(s)")
        if record.get("fixed"):
            line += f", {record['fixed']} with mechanical fixes"
        return line
    if step == "scheduler":
        gate = record.get("gate")
        proposed = record.get("proposed")
        accepted = record.get("accepted")
        proposals = (f"proposed {proposed}, accepted {accepted}"
                     if proposed is not None else "")
        if isinstance(gate, dict) and gate.get("selection") == "checkpoint":
            gate_part = (f"applied {gate.get('kept', 0)}, "
                         f"not applied {gate.get('rejected', 0)}")
            parts = [p for p in (proposals, gate_part) if p]
            return (
                f"epoch {record.get('epoch', epoch)} done · "
                + " · ".join(parts)
                + f" · val best "
                f"{_score(record.get('val_best'))} (current {_score(record.get('val_current'))}) · "
                f"train best {_score(record.get('best'))} · bound {record.get('bound') or 'no'}"
            )
        if isinstance(gate, dict):
            gate_part = (f"validation gate kept "
                         f"{gate.get('kept', 0)}, rejected {gate.get('rejected', 0)}")
            parts = [p for p in (proposals, gate_part) if p]
            return (
                f"epoch {record.get('epoch', epoch)} done · "
                + " · ".join(parts)
                + f" · val best "
                f"{_score(record.get('val_best'))} (current {_score(record.get('val_current'))}) · "
                f"train best {_score(record.get('best'))} · bound {record.get('bound') or 'no'}"
            )
        return (
            f"epoch {record.get('epoch', epoch)} done · "
            + (f"{proposals} · " if proposals else "")
            + f"best {_score(record.get('best'))} · "
            f"mean {_score(record.get('mean'))} · improved {record.get('improved', '?')} · "
            f"bound {record.get('bound') or 'no'}"
        )
    if step == "report" and "seed_val" in record:
        # ``checkpoint``: the val checkpoints compared, then the train scores.
        return (
            f"done · best val {_score(record.get('best_score'))} "
            f"(seed val {_score(record.get('seed_val'))}) · train "
            + ("(different samples) " if record.get("train_samples_differ") else "") +
            f"{_score(record.get('best_train_score'))} (seed {_score(record.get('seed_score'))}) · "
            f"{record.get('evaluations', '?')} evaluations · bound {record.get('bound') or 'no'}"
        )
    if step == "report":
        return (
            f"done · best {_score(record.get('best_score'))} · "
            f"{record.get('evaluations', '?')} evaluations · bound {record.get('bound') or 'no'}"
        )
    if step == "holdout":
        if "val" in record and "test" in record:
            return (
                f"overfit check · val {_score(record.get('val'))} · "
                f"test {_score(record.get('test'))} · gap {_score(record.get('gap'))} · "
                f"overfit {record.get('overfit', '?')}"
            )
        return (
            f"holdout · train {_score(record.get('train'))} · "
            f"holdout {_score(record.get('holdout'))} · gap {_score(record.get('gap'))} · "
            f"overfit {record.get('overfit', '?')}"
        )
    if step == "paused":
        return "paused · waiting for a resume or a stop"
    if step == "control":
        return _control_line(record)
    if step == "evaluation_interrupted":
        # Shown without --verbose: the reader must not take the candidate for a failed
        # one, and must know whether the run waits, stops or records it failed.
        causes = ", ".join(f"{cause} {count}" for cause, count
                           in sorted((record.get("causes") or {}).items()))
        line = (
            f"epoch {epoch} · candidate {record.get('candidate', '?')} · {record.get('part', '?')} "
            f"evaluation interrupted, attempt {record.get('attempt', '?')} "
            f"({record.get('interrupted', '?')}/{record.get('items', '?')} items died with the "
            "run's processes" + (f": {causes}" if causes else "") + ")"
        )
        outcome = record.get("outcome")
        if outcome == "retrying":
            return line + f" · not scored; trying again in {float(record.get('retry_in_s') or 0):.0f}s"
        if outcome == "recorded_failed":
            return line + f" · interrupted {record.get('stops', '?')} times; recorded as failed"
        return line + " · not scored; the run stops: resume it to evaluate it again"
    if step == "harness_incident":
        # Shown without --verbose: an item the harness kept from an outcome is never
        # the candidate's wrong answer, and the reader must see it left the score.
        items = ", ".join(map(str, record.get("items") or ()))
        line = (f"epoch {epoch} · candidate {record.get('candidate', '?')} · "
                f"{record.get('part', '?')} · harness incident on {items}")
        outcome = record.get("outcome")
        if outcome == "rerun":
            return line + f" · running it again ({record.get('attempt', '?')}/{record.get('of', '?')})"
        if outcome == "recovered":
            return line + " · the rerun scored it"
        not_scored = ", ".join(map(str, record.get("not_scored") or ()))
        return line + f" · NOT SCORED: {not_scored} left out of the score"
    if step == "proposal_failed":
        # Shown without --verbose: a round that never reached the model must not
        # read as one that proposed nothing.
        # The message, not the exception class it was raised as, when there is one.
        detail = " ".join(str(record.get("detail") or "").split())[:200]
        return (
            f"epoch {epoch} · proposal failed · {record.get('optimizer', '?')} · "
            f"{detail or record.get('error', '?')}"
        )
    if not verbose:
        return None
    fields = {key: value for key, value in record.items() if key not in _ENVELOPE}
    detail = json.dumps(fields, default=str) if fields else ""
    return f"epoch {epoch} · {step}" + (f" · {detail}" if detail else "")


def _control_line(record: dict[str, Any]) -> str:
    """One act a person asked for, and what it did.

    A control event is the run saying back what it did with the request, which is the
    only confirmation the person gets: the act is honored in another process and this
    stream is where they read that it landed and what it changed.
    """
    action = str(record.get("action") or "?")
    if action == "stop":
        return "control · stop asked; the run ends at this boundary"
    if action == "adopt":
        line = f"control · adopt {record.get('as', '?')}"
        if record.get("error"):
            return line + f" · refused: {record['error']}"
        return (
            line + f" · candidate {record.get('candidate', '?')} "
            f"scored {_score(record.get('score'))} · wrote {record.get('package_root', '?')}"
        )
    if action in ("keep", "reject"):
        line = f"control · {action} {record.get('target', '?')}"
        if record.get("lineage"):
            line += " and its descendants"
        applied = record.get("applied")
        if isinstance(applied, list):
            line += f" · {len(applied)} candidate(s) changed"
        unknown = record.get("unknown")
        if isinstance(unknown, list) and unknown:
            line += f" · not in the population: {', '.join(str(i) for i in unknown)}"
        return line
    return f"control · {action}"


class Printer:
    """Render a run's events to a stream, at one of the two levels."""

    def __init__(self, stream: TextIO | None = None, *, verbose: bool = False) -> None:
        self.stream = stream if stream is not None else sys.stderr
        self.verbose = verbose
        self._last_failure = ""

    def __call__(self, record: dict[str, Any]) -> None:
        """Print one event, unless the selected level hides it. A proposal that failed with
        the error the one before it printed says so in a word: each error is read once."""
        line = render(record, verbose=self.verbose)
        if line is not None and record.get("step") == "proposal_failed":
            if line == self._last_failure:
                line = f"epoch {record.get('epoch', '?')} · proposal failed · the same error as above"
            else:
                self._last_failure = line
        if line is not None:
            print(line, file=self.stream, flush=True)

    def output_line(self, line: str) -> None:
        """Print one line of a child's own output; only the verbose level shows it."""
        if self.verbose and line.strip():
            print(line.rstrip("\n"), file=self.stream, flush=True)


#: The shape a caller supplies when it wants events somewhere other than a stream.
Sink = Callable[[dict[str, Any]], None]
