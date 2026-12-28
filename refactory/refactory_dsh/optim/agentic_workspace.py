"""The workspace of one agentic proposal, and the commands it holds.

The agentic proposer (`optim.agentic`) runs one agent session per proposal in a fresh,
sealed scratch workspace (`refactory_dsh.workspace`, `refactory_dsh.seal`). This module fills that folder, answers the
commands the agent runs in it, and reads the change it submits:

    README.md            the commands and the operators this run permits
    reference.md         the edit language as the run tells every proposer: what the
                         score measures, what the mode's author says, the operations,
                         how steps compose (the format of a code step and a code gate),
                         every step in full, the validator's rules: the one-call
                         request's own lines (`ProposalContext.workspace_reference`)
    pipeline/            the pipeline as it is now: view.txt, mode.py (its build() and
                         declare(), rendered as adopt renders a winner), state.json
    edits.json           the edits applied to the parent so far
    items.json           the training items, with the parent's score on each
    parent/<item>/       the parent's result on each training item: record.json (the
                         loop's own train record: score, the task's feedback, every
                         step's exchange) and files/ (what the item's steps read and
                         wrote, the item's input among them)
    facts.json           what this run already tried (`loop.workbench.Workbench.facts`)
    earlier.md, earlier/ what earlier sessions tried, what the run made of it, and their
                         own notes (`optim.session_memory`); only with ``memory`` on and
                         a session before this one
    tries/<n>/           each try: summary.json, and per item record.json and files/
    step_runs/<n>/       each run of one added step alone: summary.json, and per item
                         what went in, what the step returned and wrote, or its error
    submission.json      written by the agent: the change it proposes
    refused.json         in a reopened session only: the refused change it starts from
                         (its edits, what its proposer said) and the run's reasons
    bin/                 refactory-graph-op, refactory-try, refactory-run-step,
                         refactory-reset, refactory-submit

**The commands run nothing in the workspace.** A sealed command reaches no model, no
network and no file of the run, so each command is a few lines of shell that leave a
request in ``.commands/`` and wait for the answer; the proposer, in the run's own process,
answers it (`Session.serve`). So a structural or knob edit is checked by the loop's own
checks (`Workbench.check`: the refusals every proposal of this run gets), a try is the
loop's own train evaluation on the loop's evaluator (`Workbench.try_items`), and no code
or file of the workspace is ever loaded by the run: the pipeline the commands change is
the parent's state plus the edits applied, held here, never the files under
``pipeline/`` (which are written for reading).

**A try or a step run does not hold the other commands up.** It runs beside the
session's serving (`Session._start`), on the pipeline as it was when it started, and
its own command gets its answer when it is done. Meanwhile (the agent's shell may have
stopped waiting for it): another try or step run is not started and says at once that
one is running, since when and where its result will be (`BUSY`); `refactory-submit`
checks the submission as ever; `refactory-graph-op` and `refactory-reset` change the
pipeline for what comes next, never the run in progress; each says that one is running.
A turn does not end while one runs (`Session.settle`).

**The agent owns the folder while the session runs, and the run is not sealed.** So the
run reaches every file of the workspace one name at a time from its root, never
following a link (`_Beneath`): a link the agent left where the run writes is replaced by
the real folder or file, and one where the run reads (a request, the submission) is
refused. What the run keeps of a session comes from its own memory, except the submission.

**What the workspace never holds**: an item of another part than train, a result or
record of one, the task, the grader, or anything of the run directory but the copies
above; but for what the run made of an earlier session's change (`earlier.md`: its val
score, val items under opaque keys). A try names train items only; any other id is refused without saying what it is.
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import hashlib
import io
import json
import os
import re
import shutil
import stat
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from refactory_dsh.nn import pipeline_view
from refactory_dsh.items import sanitize_item_id
from refactory_dsh.workspace import handed_lines, handed_report

from . import session_memory, step_run
from .types import Candidate, Proposal

#: The commands, in the workspace's ``bin/`` (a sealed command's PATH is the system's).
#: The first has the name and the call of the command a package builder's workspace has
#: (``refactory graph-op``, a product module the outer loop does not import): one
#: operator applied to a mode, with the checks of where it runs.
GRAPH_OP = "refactory-graph-op"
TRY = "refactory-try"
#: Runs one code step the session added, alone, on what reached its place in the
#: parent's run (`optim.step_run`): information only, never a try and never a refusal.
RUN_STEP = "refactory-run-step"
RESET = "refactory-reset"
SUBMIT = "refactory-submit"

#: The file the agent writes its change to, and the edits applied so far.
SUBMISSION = "submission.json"
EDITS = "edits.json"
#: The submission field that says no change the session tried is worth judging, and the
#: most characters kept of the reason it gives.
NO_CHANGE = "no_change"
NO_CHANGE_CHARS = 400
#: In a reopened session: the refused change it starts from, and why it was refused.
REFUSED_CHANGE = "refused.json"
#: The file that holds the edit language, in the one-call request's own lines.
REFERENCE = "reference.md"
#: What the round's analysts found (`optim.analysts`), when the run has them on.
ANALYSTS = "analysts.md"

#: Where a command leaves its request and finds its answer.
BOX = ".commands"

#: Exit codes of a command: applied or ran; refused (the reasons are printed, nothing
#: changed); nothing to apply it to or a wrong call; a budget of the session is spent;
#: the run failed to answer. `BUSY`: a try or a step run of this session is still running,
#: so this one was not started.
OK, REFUSED, USAGE, BUDGET, FAILED = 0, 1, 2, 3, 70
BUSY = 4

#: Files of an item's pass folder that are the harness's, not a step's: never copied.
_HARNESS_FILES = (".refactory", ".done", ".item_record.json", "subset.json", "manifest.json")
#: The most one copied file, and one item's files together, may hold; a larger one is
#: named in the item's ``omitted.json`` with its size, never cut.
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_ITEM_BYTES = 20 * 1024 * 1024
#: The most a request or a submission may hold: both are written by the agent.
MAX_REQUEST_BYTES = 1024 * 1024
MAX_ARGUMENTS = 64
#: The share of a session's working time at which it is told, once, how much is left.
NEARLY_OVER = 0.2
#: The most the wall over a whole session is, in working times (`Session.overall_s`).
MOST_WALL = 3

_STUB = """#!/bin/sh
# Written by refactory (optim/agentic_workspace.py). It runs nothing here: it asks the
# run that started this session to do `{name}` and prints its answer.
box="$(cd "$(dirname "$0")/.." && pwd)/{box}"
# A name of its own for this call: a sealed shell's process ids repeat.
tmp="$(mktemp -d "$box/new-XXXXXXXXXX")" || exit {failed}
id="${{tmp##*/new-}}"
printf '%s' '{name}' > "$tmp/command"
n=0
for argument in "$@"; do
  printf '%s' "$argument" > "$tmp/arg-$n"
  n=$((n + 1))
done
mv "$tmp" "$box/request-$id" || exit {failed}
# It waits for the answer {wait} seconds at most: the session is over by then.
ticks=0
while [ ! -e "$box/answer-$id/code" ]; do
  if [ "$ticks" -ge {ticks} ]; then
    echo "{name}: the run did not answer within {wait} seconds" >&2
    exit {failed}
  fi
  sleep 0.2
  ticks=$((ticks + 1))
done
cat "$box/answer-$id/stdout"
cat "$box/answer-$id/stderr" >&2
code="$(cat "$box/answer-$id/code")"
rm -rf "$box/answer-$id"
exit "$code"
"""


class SubmissionError(ValueError):
    """The session's submission is missing or cannot be read; the message says which."""


@dataclass
class Session:
    """One proposal's workspace at ``path``: its files, its commands and its submission."""

    path: Path
    #: The loop's checks, train evaluation and records (`loop.workbench.Workbench`).
    bench: Any
    parent: Candidate
    mode_id: str
    #: The operators this run permits (`ProposalContext.catalogue`), for the README.
    catalogue: Sequence[dict[str, Any]] = ()
    #: The edit language as the run tells every proposer
    #: (`ProposalContext.workspace_reference`), written to `REFERENCE`.
    reference: str = ""
    protected: Sequence[str] = ()
    graders: Sequence[str] = ()
    frozen: Sequence[str] = ()
    #: Whether the session is told of the sessions before it and may leave its own notes
    #: (`optim.session_memory`), and how many earlier sessions it was told of (with the
    #: earlier runs it was told are not carried).
    memory: bool = False
    earlier: int = 0
    #: Whether "no change is worth judging" is an answer the run takes (`NO_CHANGE` in the
    #: submission; `Workbench.accepts_no_change`), not a round that failed.
    no_change: bool = False
    #: Every train item the workspace names, with the parent's score on it where it has
    #: one (`session_memory.PARENT_ITEMS`): what this session could see.
    parent_items: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: The parent's result on each train item it has a record of, as a try's rows show an
    #: item's result (`_result`): shown beside the change's on the same item (`_try`).
    parent_results: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: The session's budgets: how many tries, and how many items one may name.
    max_tries: int = 8
    try_items: int = 4
    #: How many items a run of the parent works on at once (`Workbench.items_at_once`);
    #: 0 when not known: a try's items are then taken to run together.
    at_once: int = 0
    #: The edits applied to the parent so far, and the candidate they make.
    edits: list[dict[str, Any]] = field(default_factory=list)
    candidate: Candidate | None = None
    #: Each try that ran, in order (its ``summary.json``), and its item records by try.
    tries: list[dict[str, Any]] = field(default_factory=list)
    records: dict[int, dict[str, dict[str, Any]]] = field(default_factory=dict)
    #: Each train item's folder in the parent's own train run, and each run of one added
    #: step alone (`_run_step`), in order (its ``summary.json``).
    folders: dict[str, Path] = field(default_factory=dict)
    step_runs: list[dict[str, Any]] = field(default_factory=list)
    #: The budgets a command was refused for (``max_tries``, ``session_s``), and what the
    #: run could not answer or handle, each with its reason.
    budget_hits: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    #: When the wall over the whole session ends (``time.monotonic()``): a try that would
    #: run past it does not start. ``None`` sets no end.
    ends_at: float | None = None
    #: How long a command waits for its answer before it gives up, in seconds.
    wait_s: int = 3600
    #: The session's working time in seconds (``None``: no clock), when its clock started
    #: (`begin`), and the seconds since then it waited for a try or a step run: the
    #: run's time, not counted against its working time (`left`).
    think_s: float | None = None
    started: float | None = None
    waited: float = 0.0
    #: How long a session whose time is over is given to stop: a command may wait that
    #: much longer than the wall for its answer.
    grace_s: float = 0.0
    #: Whether the agent was told how much working time is left (`_handle`: once).
    told_left: bool = False
    #: Whether this is the session's last turn (`optim.agentic.LAST_TURN`): no try starts.
    last_turn: bool = False
    #: The parent's recorded seconds on each train item, for what a try needs at least.
    durations: dict[str, float] = field(default_factory=dict)
    #: How many times the agent had its submission checked, and the last check's refusal.
    checks: int = 0
    #: Requests that could not be handled, by name: said once, then left alone.
    unhandled: set[str] = field(default_factory=set)
    #: Why the session takes no more commands, once it does not: each command that still
    #: arrives is answered with it.
    closed: str = ""
    #: The try or step run in progress, if any (`_start`): its ``command``, ``request``,
    #: ``thread``, when it started (``since``), and its ``answer`` or what it ``raised``.
    running: dict[str, Any] | None = None
    #: The last try that ran, as its command was answered (`_collect`): its number, the
    #: ``request`` it answered, what its command printed (``output``), and whether it was
    #: answered only after the turn had ended (``settled``, `settle`). `unread_try` says
    #: whether that answer ever reached the agent.
    answered: dict[str, Any] | None = None
    #: The round's analysis (`AgenticOptimizer._analysed`), written to `ANALYSTS`.
    analysis: dict[str, Any] | None = None

    # ── filling the folder ─────────────────────────────────────────────────
    def build(self) -> None:
        """Write the workspace: the commands, the parent pipeline, the train items' results
        under the parent, this run's facts and the README."""
        for name in ("bin", BOX, "parent", "tries", "step_runs", "pipeline"):
            (self.path / name).mkdir(parents=True, exist_ok=True)
        self._write_pipeline()
        records, folders = self.bench.results(self.parent)
        self.folders = {str(item): Path(folder) for item, folder in folders.items()}
        index = []
        for record in sorted(records, key=lambda r: (str(r.get("id")), int(r.get("repeat") or 1))):
            item = str(record.get("id"))
            if any(entry["id"] == item for entry in index):
                continue  # a repeat of the item: its first record stands for it here
            folder = f"parent/{_folder_name(item)}"
            _write_item(self.files, folder, record, folders.get(item))
            if isinstance(record.get("duration_s"), (int, float)):
                self.durations[item] = float(record["duration_s"])
            index.append({"id": item, "folder": folder,
                          "parent_score": record.get("score"),
                          "parent_passed": record.get("passed")})
            self.parent_items[item] = {"score": record.get("score"),
                                       "passed": record.get("passed")}
            self.parent_results[item] = _result(record)
        if self.think_s is not None:
            # A command waits as long as the whole session may last, and its end's grace.
            self.wait_s = int(self.overall_s() + self.grace_s) + 1
        for name in (GRAPH_OP, TRY, RUN_STEP, RESET, SUBMIT):
            self.files.write(f"bin/{name}", _STUB.format(
                name=name, box=BOX, failed=FAILED, wait=int(self.wait_s),
                ticks=int(self.wait_s) * 5), mode=0o755)
        known = {entry["id"] for entry in index}
        index += [{"id": item, "folder": None, "parent_score": None, "parent_passed": None}
                  for item in self.bench.train_ids() if item not in known]
        # Every item this workspace names, with or without a result of the parent's.
        for entry in index:
            self.parent_items.setdefault(entry["id"], {"score": None, "passed": None})
        self.files.write("items.json", _json(index))
        self.files.write("facts.json", _json(self.bench.facts()))
        if self.memory:
            entries, left_out = self.bench.session_memory()
            session_memory.write(entries, self.files.write, set(self.bench.train_ids()),
                                 left_out)
            self.earlier = len(entries) + len(left_out)
        if self.reference:
            self.files.write(REFERENCE, self.reference)
        if self.analysis is not None:
            from .analysts import section_lines
            lines = section_lines(self.analysis, before="this session",
                                  items_at="under `parent/`")
            # Where the files behind a finding's items are, said once.
            lines.insert(2, "An item's files are `parent/<item>/record.json` and "
                            "`parent/<item>/files/` (`items.json` names each item's folder).")
            self.files.write(ANALYSTS, "\n".join(lines) + "\n")
        self.files.write("README.md", self._readme())

    @property
    def files(self) -> "_Beneath":
        return _Beneath(self.path)

    def reopen(self, refused: Proposal, reasons: Sequence[str]) -> bool:
        """Start from a change the run refused: write it and its reasons to `REFUSED_CHANGE`,
        and apply its edits when the run's own checks let them be applied (else the
        pipeline stays the parent's). Whether they were applied."""
        edits = [dict(edit) for edit in refused.steps]
        self.files.write(REFUSED_CHANGE, _json({
            "edits": edits, "reasons": [str(reason) for reason in reasons],
            "rationale": refused.rationale, "prediction": refused.prediction,
            "addresses": refused.addresses, "flow_change": refused.flow_change}))
        outcome = self.bench.check(edits, self.parent)
        if isinstance(outcome, list):
            return False
        self.edits, self.candidate = edits, outcome
        self._write_pipeline()
        return True

    # ── the session's clocks ───────────────────────────────────────────────
    def overall_s(self) -> float:
        """The wall over the whole session, in seconds: its working time and the most
        its tries may take, each of its `max_tries` tries at twice the parent's slowest
        item (a changed pipeline may be slower than its parent). A try's items run at
        the same time, so a try takes as long as its slowest item; where the pipeline
        works on fewer items at once than a try may name (`at_once`), a try takes that
        many rounds of them. With no item time of the parent's, the tries get the
        working time once more. Never more than `MOST_WALL` times the working time,
        whatever the item times are; in the last turn, where no try runs, the working
        time alone."""
        think = float(self.think_s or 0.0)
        if self.last_turn:
            return think
        slowest = max(self.durations.values(), default=0.0)
        rounds = -(-self.try_items // self.at_once) if self.at_once > 0 else 1
        tries = self.max_tries * rounds * 2 * slowest if slowest > 0 else think
        return min(think + tries, MOST_WALL * think)

    def begin(self, think_s: float) -> None:
        """Start the clocks of one turn of ``think_s`` seconds of working time."""
        self.think_s, self.started, self.waited = float(think_s), time.monotonic(), 0.0
        self.told_left, self.closed = False, ""
        self.ends_at = self.started + self.overall_s()

    def left(self) -> float:
        """The working time left, in seconds: the waits for a try or a step run are
        not counted. Infinite when no clock runs."""
        if self.think_s is None or self.started is None:
            return float("inf")
        now = time.monotonic()
        waiting = now - self.running["since"] if self.running is not None else 0.0
        return self.think_s - (now - self.started - self.waited - waiting)

    def step_records(self) -> bool:
        """Whether the parent's train run kept what its steps read and wrote on any item
        (`step_run.kept_records`): without it no added step can be run alone."""
        return any(step_run.kept_records(folder) for folder in self.folders.values())

    def _state(self) -> dict[str, Any]:
        return (self.candidate or self.parent).state

    def _write_pipeline(self) -> None:
        """``pipeline/`` and ``edits.json`` as the pipeline is now. The code is a rendering
        for reading (as adopt renders a winner's ``build()`` and ``declare()``); when the
        state cannot be rendered the file says so, and the view and the data still hold."""
        from refactory_dsh.render_mode import render_build, render_declare

        state = self._state()
        self.files.write("pipeline/state.json",
                         _json({"graph": state.get("graph"), "knobs": state.get("knobs")}))
        self.files.write("pipeline/view.txt", self._view() + "\n")
        try:
            code = f"{render_declare(state)}\n\n{render_build(state)}\n"
        except Exception as exc:  # noqa: BLE001 - said in the file, never left out silently
            code = (f"# This pipeline's code could not be rendered ({type(exc).__name__}: "
                    f"{exc}); view.txt and state.json hold it.\n")
        self.files.write("pipeline/mode.py", code)
        self.files.write(EDITS, _json(self.edits))

    def _view(self) -> str:
        return pipeline_view.render(self._state(), self.protected, self.graders)

    def _readme(self) -> str:
        operators = self._operators()
        held = "; ".join(part for part in (
            f"steps no edit may remove, rewire or replace: {', '.join(self.protected)}"
            if self.protected else "",
            f"knobs held fixed: {', '.join(self.frozen)}" if self.frozen else "") if part)
        held = f"\n{held[0].upper()}{held[1:]}.\n" if held else ""
        reference = f"""- `{REFERENCE}`: the edit language of this run, written for the parent pipeline: what the
  score measures, what the pipeline's author says, every operation, how steps compose
  (the format of a code step and of a code gate: what its code is called with and what
  it returns, and its limits), every step in full with the step schema, and the rules
  every edit is checked against. An edit there is the JSON object `bin/{GRAPH_OP}` takes
  as its operator and `--args`; where it says "above", see `pipeline/view.txt`.
""" if self.reference else ""
        # Offered only where the parent's run kept what its steps read and wrote.
        step_runs = f"""- `step_runs/<n>/`: each run of one step alone (`bin/{RUN_STEP}`): `summary.json`, and
  per item `<item>.json`: what went in and where it was taken from, and what the step
  returned and wrote, or its error; and `<item>/`, the files a sealed step wrote.
""" if self.step_records() else ""
        run_step = f"""- `bin/{RUN_STEP} <step> [<item> ...]` runs one code step or code gate your edits added,
  alone, on training items (at most {step_run.MAX_ITEMS}; with none named, the first
  {step_run.MAX_ITEMS}): on the files and facts that reached the step's place in the
  parent's run of each item, in the sandbox and under the rules of a real run. It
  takes seconds, runs nothing else of the pipeline, scores nothing, and is not a try.
  For each item it shows what went in, and what the step returned and wrote or the
  error it raised, and writes `step_runs/<n>/`. A sealed step runs sealed, with the
  files it reads laid beside it; a file it wrote is kept in `step_runs/<n>/<item>/`. Where what reached the step's place is
  not known for an item, it says so and why, and does not run the step on it.
""" if self.step_records() else ""
        earlier = f"""- `{session_memory.SUMMARY}`: what the sessions before this one tried, the change each
  submitted and what the run made of it, and each session's own notes, kept apart
  from the records: notes are an opinion and can be wrong. At most
  {session_memory.SUMMARY_CHARS} characters; `{session_memory.FOLDER}/` holds every session in full.
""" if self.earlier else ""
        if self.analysis is not None:
            read = {kind: sum(len(b["items"]) for b in self.analysis.get("batches") or ()
                              if b.get("kind") == kind) for kind in ("failure", "success")}
            earlier += f"""- `{ANALYSTS}`: what analysts found in the parent's results on the training items.
  Before this session, {len(self.analysis.get("batches") or ())} analyst(s) each read a batch of those items
  ({read["failure"]} failed and {read["success"]} passed items in all): each step's prompt and reply and,
  for a step with tools, its tool calls and their results as `files/step_visits.json`
  holds them. What did not fit a call is said in the file, with its size. Their
  findings were merged into one ranked list; each says what happens, where in the
  pipeline and on which items.
"""
        field, learned = "", ""
        if self.memory:
            field = f',\n     "{session_memory.LEARNED}": "..."'
            learned = f"""

`{session_memory.LEARNED}` is optional, for the sessions after this one: what you found out here and
what you would look at next, in at most {session_memory.LEARNED_CHARS} characters. They read it as
your opinion. It is kept whatever becomes of the change, and also when you propose
none: a `{SUBMISSION}` holding `{session_memory.LEARNED}` and no `edits` proposes nothing and keeps
it."""
        if self.no_change:
            learned += f"""

If no change you tried is worth judging, that is an answer too: write `{SUBMISSION}` with
no `edits` and `"{NO_CHANGE}": "<why, in a line>"`. It is recorded as your answer, and
no change is judged. Notes alone do not say it."""
        return f"""# This workspace

It holds one pipeline (`{self.mode_id}`, "the parent"), the parent's results on the
training items, and its commands in `bin/`. Run them from this folder. Your shell
reads and writes this folder only, and has no network.

## Files

- `pipeline/view.txt`, `pipeline/mode.py`, `pipeline/state.json`: the pipeline as it is
  now, as an outline, as code and as data. They are written for reading: editing them
  changes nothing. Only the commands below change the pipeline.
- `edits.json`: the edits applied to the parent so far, in order.
{reference}- `items.json`: the training items, with the parent's score on each.
- `parent/<item>/record.json`: the parent's result on that item (score, the task's
  feedback, each step's exchange); `parent/<item>/files/`: what the item's steps read and
  wrote, the item's input among them.
- `files/step_visits.json`, in each item's `files/`: every model step's visits in run
  order, with the step, the visit's number, how it ended, and its tool calls where the
  step keeps a log. Replies are in `record.json`.
- `unchanged` in `record.json` and `unchanged_since` in `step_visits.json`: a visit
  that left a file of the step's previous visit as it was, with the visit the file has
  not changed since.
- `facts.json`: what this run already tried: its candidates with their edits and train
  scores, and the proposals it refused, with why. Empty lists when nothing was tried yet.
{earlier}- `tries/<n>/`: each try you ran: `summary.json`, and per item `record.json` and `files/`.
  Each item's row in `summary.json` holds its score, whether it passed and the task's own
  metrics and components, and under `parent` the same for the parent's result on that
  item (`"recorded": false` where the parent has none).
{step_runs}
## Commands

- `bin/{GRAPH_OP} {self.mode_id} <operator> --args '<json>'` applies one edit to the pipeline:
  a structural operator, or `set_knob` for a knob. It is checked as the run checks every
  proposal; when refused, the reasons are printed, and nothing changes. Setting a knob
  you already set in this session replaces your earlier edit of it. `--dry-run` checks
  without applying. `-h` lists every operator.
- `bin/{TRY} <item> [<item> ...]` runs the pipeline as it is now on the training items
  you name, at most {self.try_items} per call and {self.max_tries} calls in this session, and
  writes `tries/<n>/`. With no edit applied it runs the parent: every try of this
  session runs under the same conditions (one seed), so a try of the parent is the baseline to
  compare a change with (`parent/` holds an earlier run of it). It takes as long as the
  pipeline takes on those items; that time is not counted as your working time. It
  does not start when the session would end before it could finish. If your shell stops waiting first, the try still runs to its end:
  `tries/<n>/summary.json` appears when it is done.
- While a try or a step run is still running, every other command answers at once
  and says that one is running and since when. Another try or step run is not started
  (exit code {BUSY}): wait for the running one's `summary.json`, then run it again.
  `bin/{SUBMIT}` checks `{SUBMISSION}` as ever. `bin/{GRAPH_OP}` and `bin/{RESET}`
  change the pipeline for what you run next; the run in progress keeps the pipeline
  it started with.
{run_step}- `bin/{RESET}` returns the pipeline to the parent (no edits applied).
- `bin/{SUBMIT}` checks `{SUBMISSION}` as the run will check it when the session ends.
  A refused submission says why: fix it and run the command again.

## Operators this run permits

{operators or "(none)"}
{held}
## Submitting

Write `{SUBMISSION}`, one JSON object:

    {{"edits": [...], "rationale": "...", "prediction": "...",
     "addresses": "...", "flow_change": "..."{field}}}

`edits` is the change you propose, as `edits.json` lists it (each edit an object naming
its `op`). `rationale`: why it should help. `prediction`: what it will change, in a way
that can be checked. For a structural change also `addresses` (the failure it targets,
naming the steps and items that show it) and `flow_change` (how it changes what flows
between steps or how the work is done). Then run `bin/{SUBMIT}`. The file as it stands
when the session ends is your answer; without it, or with one the check refuses, you
propose nothing.{learned}
"""

    # ── answering the commands ─────────────────────────────────────────────
    def serve(self) -> int:
        """Answer every request waiting in ``.commands/``; how many were answered. A
        request the agent's shell did not make as a command does (a link, a name of its
        own) is removed unanswered."""
        files = self.files
        answered = self._collect()
        waiting = sorted((name for name in files.names(BOX) if name.startswith("request-")),
                         key=lambda name: files.mtime(f"{BOX}/{name}"))
        for request in waiting:
            if request in self.unhandled or (
                    self.running is not None and self.running["request"] == request):
                continue
            try:
                answered += self._handle(request)
            except OSError as exc:
                # Something the agent left where a request or its answer goes (a folder
                # the run cannot remove, say): said once, and the other requests are served.
                self.unhandled.add(request)
                self.failures.append(f"the request {request} could not be handled: "
                                     f"{type(exc).__name__}: {exc}")
        return answered

    def _handle(self, request: str) -> int:
        """Answer one request and remove it; 1 when answered, 0 for a name no command made."""
        files = self.files
        name = request.removeprefix("request-")
        if not re.fullmatch(r"[A-Za-z0-9]{1,40}", name):
            files.remove(f"{BOX}/{request}")
            return 0
        answer = self._answer(f"{BOX}/{request}")
        if answer is None:
            return 0  # a try or a step run: started, answered when it is done (`_collect`)
        self._reply(request, *answer)
        return 1

    def _reply(self, request: str, code: int, out: str, err: str) -> None:
        """Write a request's answer where its command waits for it, and remove the request."""
        files = self.files
        name = request.removeprefix("request-")
        left = self.left()
        if (not self.told_left and not self.closed and self.think_s
                and 0 < left <= NEARLY_OVER * self.think_s):
            # Said once, with whatever command it runs next, while it can still submit.
            self.told_left = True
            much = f"{left / 60:.0f} minute(s)" if left >= 90 else f"{left:.0f} seconds"
            out += (f"note: about {much} of this session's working time are left (waiting for "
                    f"a try is not counted); write {SUBMISSION} and run bin/{SUBMIT} before "
                    "they end\n")
        files.remove(f"{BOX}/{request}")
        files.remove(f"{BOX}/answering-{name}")
        for part, text in (("stdout", out), ("stderr", err), ("code", str(code))):
            files.write(f"{BOX}/answering-{name}/{part}", text)
        files.rename(f"{BOX}/answering-{name}", f"{BOX}/answer-{name}")

    def _start(self, request: str, command: str, argv: list[str]) -> None:
        """Run a try or a step run beside the serving, on the pipeline as it is now: a
        view of this session with the edits and the candidate of this moment, so an edit
        applied or a reset while it runs changes what comes next, never this run."""
        import copy
        import threading

        view = copy.copy(self)
        view.edits, view.running = list(self.edits), None
        handler = view._try if command == TRY else view._run_step  # noqa: SLF001
        job: dict[str, Any] = {"command": command, "request": request.rsplit("/", 1)[-1],
                               "since": time.monotonic(), "tries": len(self.tries)}

        def work() -> None:
            try:
                job["answer"] = self._call(command, handler, argv)
            except BaseException as exc:  # noqa: BLE001 - raised where it is collected
                job["raised"] = exc

        job["thread"] = threading.Thread(target=work, name="agentic-" + command, daemon=True)
        self.running = job
        job["thread"].start()

    def _collect(self) -> int:
        """Answer the try or step run that has finished, if one has; 1 when it did. The
        run's own budget ending in it is raised here, where the loop handles it."""
        job = self.running
        if job is None or job["thread"].is_alive():
            return 0
        self.running = None
        # The run's time, not the agent's: not counted as its working time.
        self.waited += time.monotonic() - job["since"]
        if "raised" in job:
            raise job["raised"]
        self._reply(job["request"], *job["answer"])
        if job["command"] == TRY and len(self.tries) > job["tries"]:
            _code, out, err = job["answer"]
            self.answered = {"try": self.tries[-1]["try"], "request": job["request"],
                             "output": out + err, "settled": False}
        return 1

    def settle(self) -> None:
        """Wait for the try or step run in progress to end, and answer it: a turn does
        not end, and nothing is read or kept of the session, while one runs."""
        job = self.running
        if job is not None:
            job["thread"].join()
            self._collect()
            if self.answered is not None and self.answered["request"] == job["request"]:
                self.answered["settled"] = True

    def unread_try(self) -> dict[str, Any] | None:
        """The last try that ran, when its answer never reached the agent: it was
        answered only after the turn had ended (`settle`), or its answer still lies where
        its command would have taken it (the agent's shell had stopped waiting). Its
        number and what its command printed; ``None`` when the agent got the answer, or
        no try ran."""
        last = self.answered
        if last is None:
            return None
        waiting = "answer-" + last["request"].removeprefix("request-")
        if last["settled"] or waiting in self.files.names(BOX):
            return {"try": last["try"], "output": last["output"]}
        return None

    def _busy(self) -> str:
        """What is running, since when, and where its result will be."""
        job = self.running
        ago = time.monotonic() - job["since"]
        if job["command"] == TRY:
            return (f"a try started {ago:.0f} seconds ago is still running (try "
                    f"{len(self.tries) + 1}); its result is in tries/{len(self.tries) + 1}/"
                    "summary.json when it is done")
        return (f"a step run started {ago:.0f} seconds ago is still running; its result is in "
                f"step_runs/{len(self.step_runs) + 1}/summary.json when it is done")

    def _answer(self, request: str) -> tuple[int, str, str] | None:
        try:
            command = self.files.read(f"{request}/command")
            names = sorted((name for name in self.files.names(request)
                            if re.fullmatch(r"arg-\d+", name)),
                           key=lambda name: int(name.removeprefix("arg-")))
            if len(names) > MAX_ARGUMENTS:
                raise ValueError(f"more than {MAX_ARGUMENTS} arguments")
            argv = [self.files.read(f"{request}/{name}") for name in names]
        except (OSError, ValueError) as exc:
            return USAGE, "", f"refactory: the request cannot be read: {exc}\n"
        handler = {GRAPH_OP: self._graph_op, TRY: self._try, RUN_STEP: self._run_step,
                   RESET: self._reset, SUBMIT: self._submit}.get(command)
        if handler is None:
            return USAGE, "", f"refactory: no command {command!r} here\n"
        if self.closed:
            return BUDGET, "", f"{command}: {self.closed}\n"
        if command in (TRY, RUN_STEP):
            if self.running is not None:
                # Said at once: it waits behind nothing, and nothing is spent.
                return BUSY, "", (f"{command}: not started: {self._busy()}. Wait for that "
                                  "file, then run this again; nothing else is held up\n")
            self._start(request, command, argv)
            return None
        code, out, err = self._call(command, handler, argv)
        if self.running is not None:
            what = ("checked as it stands" if command == SUBMIT else
                    "changed for what comes next, not for that run")
            out += (f"note: {self._busy()}; it runs on the pipeline as it was when it "
                    f"started. {'The submission was' if command == SUBMIT else 'The pipeline was'} "
                    f"{what}.\n")
        return code, out, err

    def _call(self, command: str, handler: Any, argv: list[str]) -> tuple[int, str, str]:
        """One command's answer; what it could not answer is said and kept."""
        from refactory_dsh.budgets import BudgetExhausted

        try:
            return handler(argv)
        except BudgetExhausted:
            raise  # the run's own budget: the loop's to handle, not a command's failure
        except Exception as exc:  # noqa: BLE001 - said to the agent and kept for the record
            detail = f"{command} could not be answered: {type(exc).__name__}: {exc}"
            self.failures.append(detail)
            return FAILED, "", f"refactory: {detail}\n"

    def _operators(self) -> str:
        """The operators this run permits, each with its fields, as the catalogue has them."""
        return "\n".join(
            f"- `{entry['op']}` ({', '.join(entry.get('fields') or ())}): "
            f"{entry.get('description', '')}" for entry in self.catalogue)

    def _parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            prog=f"bin/{GRAPH_OP}", formatter_class=argparse.RawDescriptionHelpFormatter,
            description=("Apply one edit to the pipeline of this workspace: a structural "
                         "operator, or set_knob.\nIt is checked as the run checks every "
                         "proposal; when it is refused, the reasons are\nprinted and "
                         "nothing changes."),
            epilog="operators this run permits (fields for --args):\n" + self._operators())
        parser.add_argument("mode", help=f"the mode of this workspace: {self.mode_id}")
        parser.add_argument("operator", help="the operator to apply (listed below)")
        parser.add_argument("--args", default="{}", dest="op_args", metavar="JSON",
                            help="the operator's fields, as one JSON object")
        parser.add_argument("--dry-run", action="store_true",
                            help="check the edit and show the change, and apply nothing")
        return parser

    def _graph_op(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                args = self._parser().parse_args(argv)
        except SystemExit as exc:  # --help, or a call the parser refuses: its own words
            return (OK if exc.code in (0, None) else USAGE), out.getvalue(), err.getvalue()
        if args.mode != self.mode_id:
            return USAGE, "", (f"{GRAPH_OP}: this workspace holds {self.mode_id}, "
                               f"not {args.mode}\n")
        try:
            fields = json.loads(args.op_args)
        except json.JSONDecodeError as exc:
            return USAGE, "", f"{GRAPH_OP}: --args is not JSON: {exc}\n"
        if not isinstance(fields, dict):
            return USAGE, "", (f"{GRAPH_OP}: --args must be one JSON object, got "
                               f"{type(fields).__name__}\n")
        if "op" in fields and fields["op"] != args.operator:
            return USAGE, "", (f"{GRAPH_OP}: --args names op {fields['op']!r}, but the "
                               f"operator is {args.operator!r}\n")
        edit = {"op": args.operator, **{k: v for k, v in fields.items() if k != "op"}}
        # A knob this session already set: the new edit takes the earlier one's place (two
        # edits of one knob would be refused as one undoing the other).
        earlier = next((index for index, held in enumerate(self.edits)
                        if edit["op"] == "set_knob" and held.get("op") == "set_knob"
                        and held.get("name") == edit.get("name")), None)
        proposed = ([*self.edits, edit] if earlier is None else
                    [*self.edits[:earlier], edit, *self.edits[earlier + 1:]])
        outcome = self.bench.check(proposed, self.parent)
        if isinstance(outcome, list):
            return REFUSED, "", (
                f"{GRAPH_OP}: {args.operator} on {args.mode} was refused; nothing was "
                "changed:\n" + "".join(f"- {reason}\n" for reason in outcome))
        before = self._view().splitlines(keepends=True)
        kept = (self.edits, self.candidate)
        self.edits, self.candidate = proposed, outcome
        after = self._view().splitlines(keepends=True)
        change = "".join(difflib.unified_diff(before, after, "a/pipeline/view.txt",
                                              "b/pipeline/view.txt"))
        notes = "".join(f"note: {note}\n" for note in (*outcome.repairs, *outcome.notes))
        if earlier is not None:
            notes = (f"note: this replaces edit {earlier + 1}, your earlier set_knob of "
                     f"{edit.get('name')}\n") + notes
        if args.dry_run:
            self.edits, self.candidate = kept
            return OK, (f"{GRAPH_OP}: {args.operator} on {args.mode} passes every check; "
                        f"dry run, so the pipeline is unchanged. The change:\n{notes}{change}"), ""
        self._write_pipeline()
        return OK, (f"{GRAPH_OP}: applied {args.operator} to {args.mode} (edit "
                    f"{len(self.edits) if earlier is None else earlier + 1} of {EDITS}); pipeline/ shows it.\n{notes}{change}"), ""

    def _reset(self, argv: list[str]) -> tuple[int, str, str]:
        if argv:
            return USAGE, "", f"{RESET} takes no arguments\n"
        self.edits, self.candidate = [], None
        self._write_pipeline()
        return OK, f"{RESET}: the pipeline is the parent's again; {EDITS} is empty.\n", ""

    def _try(self, argv: list[str]) -> tuple[int, str, str]:
        items = list(dict.fromkeys(argv))
        if not items or any(item.startswith("-") for item in items):
            return USAGE, "", f"usage: {TRY} <item> [<item> ...] (ids from items.json)\n"
        if self.last_turn:
            return BUDGET, "", (f"{TRY}: no try runs in the session's last turn; write "
                                f"{SUBMISSION} and run bin/{SUBMIT}, or withdraw\n")
        if len(self.tries) >= self.max_tries:
            self.budget_hits.append("max_tries")
            return BUDGET, "", (f"{TRY}: this session's {self.max_tries} tries are spent; "
                                f"write {SUBMISSION} with the change you propose\n")
        if len(items) > self.try_items:
            return USAGE, "", (f"{TRY}: at most {self.try_items} items per try, got "
                               f"{len(items)}; nothing ran\n")
        if self.ends_at is not None:
            # At least as long as the parent took on the slowest item named.
            needs = max((self.durations.get(item, 0.0) for item in items), default=0.0)
            left = self.ends_at - time.monotonic()
            if left <= needs:
                self.budget_hits.append("wall")
                return BUDGET, "", (
                    f"{TRY}: not started: the session ends in {max(0.0, left):.0f} seconds, and "
                    f"this try needs at least {needs:.0f} (the parent's time on its slowest "
                    f"item named); write {SUBMISSION} with the change you propose\n")
        from refactory_dsh.loop.workbench import TryRefused

        # With no edit applied the parent itself runs: the baseline of this session.
        candidate = self.candidate or self.parent
        try:
            ran = self.bench.try_items(candidate, self.parent, items, until=self.ends_at)
        except TryRefused as exc:
            return USAGE, "", f"{TRY}: {exc}; nothing ran\n"
        number = len(self.tries) + 1
        by_id = {str(record.get("id")): record for record in ran["records"]}
        rows = []
        for item in items:
            record = by_id.get(item)
            folder = f"tries/{number}/{_folder_name(item)}"
            if record is not None:
                _write_item(self.files, folder, record, ran["folders"].get(item))
            # Beside it, the parent's result on the same item, or that it has none.
            rows.append({"id": item, "folder": folder, **_outcome(record),
                         "parent": self.parent_results.get(item) or dict(NO_PARENT_RECORD),
                         **_handed(ran["folders"].get(item))})
        scores = [row["score"] for row in rows if isinstance(row.get("score"), (int, float))]
        summary = {"try": number, "edits": list(self.edits), "candidate": candidate.id,
                   "seed": ran.get("seed"),
                   "items": rows, "score": sum(scores) / len(scores) if scores else None,
                   "exit_ok": ran["exit_ok"], "error": ran["error"],
                   **({"budget_stopped": True} if ran.get("budget_stopped") else {}),
                   **({"timed_out": True} if ran.get("timed_out") else {}),
                   "run_folder": self.bench.relative(ran["workdir"])}
        self.files.write(f"tries/{number}/summary.json", _json(summary))
        self.tries.append(summary)
        self.records[number] = by_id
        what = (f"the pipeline ({len(self.edits)} edit(s) applied)" if self.edits
                else "the parent (no edit applied)")
        lines = [f"{TRY}: try {number} ran {what} "
                 f"on {len(items)} training item(s); results in tries/{number}/"]
        for row in rows:
            lines.append(f"  {row['id']}: {_said(row)}"
                         + (f" ({row['feedback']})" if row.get("feedback") else ""))
            lines.append("    the parent on this item: " + (
                _said(row["parent"]) if row["parent"].get("recorded") else "no record"))
            # What each added step left without declaring it, and which step got it.
            lines += [f"    {line}" for report in row.get("handed") or ()
                      for line in handed_lines(report)]
        if ran["error"]:
            lines.append(f"  the run ended with an error: {ran['error']}")
        lines.append(f"tries left: {self.max_tries - len(self.tries)}")
        if ran.get("timed_out"):
            self.budget_hits.append("wall")
            return BUDGET, "\n".join(lines) + "\n", (
                f"{TRY}: this session's time ran out during the try: {len(by_id)} of "
                f"{len(items)} item(s) finished; write {SUBMISSION} with the change you "
                "propose\n")
        return OK, "\n".join(lines) + "\n", ""

    def _run_step(self, argv: list[str]) -> tuple[int, str, str]:
        """Run one added code step alone on training items (`optim.step_run`): what went
        in, what it returned and wrote, or its error, per item. Information only: no
        try is spent, nothing is scored, and no proposal is refused for it."""
        if not argv or any(argument.startswith("-") for argument in argv):
            return USAGE, "", (f"usage: {RUN_STEP} <step> [<item> ...] (a step your edits "
                               "added; ids from items.json)\n")
        if self.ends_at is not None and time.monotonic() >= self.ends_at:
            self.budget_hits.append("wall")
            return BUDGET, "", (f"{RUN_STEP}: not started: this session's time is over; write "
                                f"{SUBMISSION} with the change you propose\n")
        if not self.step_records():
            return USAGE, "", (
                f"{RUN_STEP}: the parent's run kept no record of what its steps read and "
                "wrote, on any item (it ran on the spine, or before this run kept them, or "
                "its results came from another run), so no step can be run alone in this "
                "session; a try runs the changed pipeline; nothing ran\n")
        step, items = argv[0], list(dict.fromkeys(argv[1:]))
        train = [str(item) for item in self.bench.train_ids()]
        outside = [item for item in items if item not in train]
        if outside:
            return USAGE, "", (f"{RUN_STEP}: not a training item of this run: "
                               f"{', '.join(outside)}; nothing ran\n")
        if len(items) > step_run.MAX_ITEMS:
            return USAGE, "", (f"{RUN_STEP}: at most {step_run.MAX_ITEMS} items per call, got "
                               f"{len(items)}; nothing ran\n")
        items = items or [item for item in train if item in self.folders][:step_run.MAX_ITEMS]
        work = self.bench.step_run_dir()
        try:
            return self._step_ran(step, step_run.run_step(
                self.parent.state, self._state(), step, self.folders, items, work=work,
                until=self.ends_at))
        except step_run.StepRunRefused as exc:
            return USAGE, "", f"{RUN_STEP}: {exc}; nothing ran\n"
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def _step_ran(self, step: str, rows: list[dict[str, Any]]) -> tuple[int, str, str]:
        """Store and show what one step run did (`_run_step`). A file a sealed step
        left on disk is copied to ``step_runs/<n>/<item>/``: text is shown, a file that
        is not text by its size and that path."""
        number = len(self.step_runs) + 1
        lines = [f"{RUN_STEP}: run {number} of {step!r} alone on {len(rows)} training item(s) "
                 f"(nothing else ran, nothing was scored); details in step_runs/{number}/"]
        outcomes = []
        for row in rows:
            kept = f"step_runs/{number}/{_folder_name(row['item'])}"
            written = [self._keep_written(kept, name, path)
                       for name, path in sorted((row.get("written") or {}).items())]
            if "written" in row:
                row["written"] = {entry["name"]: {k: v for k, v in entry.items() if k != "name"}
                                  for entry in written}
            self.files.write(f"{kept}.json", _json(row))
            outcome = ("unknown" if "unknown" in row else
                       "not this way" if "not_this_way" in row else
                       "not run" if "stopped" in row else
                       "error" if "error" in row else "ran")
            outcomes.append({"id": row["item"], "outcome": outcome})
            if outcome in ("not this way", "not run"):
                lines.append(f"  {row['item']}: not run: "
                             + "; ".join(row.get("not_this_way") or [row["stopped"]]))
                continue
            if outcome == "unknown":
                lines.append(f"  {row['item']}: not run: what reached this place is not known: "
                             + "; ".join(row["unknown"]))
                continue
            went = [f"{name} {where}" for name, where in sorted(row["sources"].items())
                    if name not in row["absent"]]
            lines.append(f"  {row['item']}: went in: {'; '.join(went) or 'nothing'}"
                         + (f"; not there: {', '.join(row['absent'])}" if row["absent"] else ""))
            if outcome == "error":
                lines.append(f"    error: {_short(row['error'])}")
                continue
            for key, value in row["returned"].items():
                for name, text in (value.items() if isinstance(value, dict) else [("", value)]):
                    shown = text if isinstance(text, str) else json.dumps(text, default=str)
                    lines.append(f"    {key}{' ' + name if name else ''}: {_short(shown)}")
            for entry in written:
                lines.append(f"    wrote {entry['name']}: " + (
                    _short(entry["text"]) if "text" in entry else
                    f"not text, {entry['size']} bytes in {entry['files']} file(s); open it at "
                    f"{entry['path']}"))
        summary = {"run": number, "step": step, "edits": list(self.edits), "items": outcomes}
        self.files.write(f"step_runs/{number}/summary.json", _json(summary))
        self.step_runs.append(summary)
        return OK, "\n".join(lines) + "\n", ""

    def _keep_written(self, kept: str, name: str, path: Path) -> dict[str, Any]:
        """Copy what a sealed step wrote under ``name`` (a file, or a folder of files) into
        the workspace folder ``kept``: its name, size, path there, and its text if it is
        one text file."""
        found = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
        size = 0
        for source in found:
            data = source.read_bytes()
            size += len(data)
            inner = f"/{source.relative_to(path).as_posix()}" if path.is_dir() else ""
            self.files.write(f"{kept}/{name}{inner}", data)
        entry = {"name": name, "size": size, "files": len(found), "path": f"{kept}/{name}"}
        if not path.is_dir():
            with contextlib.suppress(UnicodeDecodeError):
                entry["text"] = data.decode()
        return entry

    def _submit(self, argv: list[str]) -> tuple[int, str, str]:
        if argv:
            return USAGE, "", f"{SUBMIT} takes no arguments\n"
        self.checks += 1
        try:
            proposal = self.submission()
        except SubmissionError as exc:
            if self.no_change_answer() is not None:
                return OK, (f"{SUBMIT}: {SUBMISSION} says that no change you tried is worth "
                            "judging, and proposes none; it is your answer as it stands "
                            "when the session ends.\n"), ""
            return REFUSED, "", (f"{SUBMIT}: nothing to submit: {exc}\n" + (
                f"note: its `{session_memory.LEARNED}` is kept for later sessions\n"
                if self.learned() else ""))
        refused = self.refusal(proposal)
        if refused:
            return REFUSED, "", (f"{SUBMIT}: {SUBMISSION} was refused; fix it and run this "
                                 "again:\n" + "".join(f"- {reason}\n" for reason in refused))
        tried = self.tried(proposal.steps)
        return OK, (f"{SUBMIT}: {SUBMISSION} passes the run's checks ({len(proposal.steps)} "
                    "edit(s)); it is your answer as it stands when the session ends.\n"
                    + ("" if tried else "note: no try of this session ran exactly these edits\n")
                    + ("" if self.is_applied(proposal.steps) else
                       f"note: these are not the edits applied now ({EDITS})\n")), ""

    # ── what the session ends in ───────────────────────────────────────────
    def refusal(self, proposal: Proposal) -> list[str]:
        """Why the run's checks refuse ``proposal`` (`Workbench.check`); empty when they do not."""
        outcome = self.bench.check(proposal.steps, self.parent)
        return [str(reason) for reason in outcome] if isinstance(outcome, list) else []

    def is_applied(self, edits: Sequence[Any]) -> bool:
        """Whether ``edits`` are exactly the edits applied now (``edits.json``)."""
        return (json.dumps(list(edits), sort_keys=True, default=str)
                == json.dumps(self.edits, sort_keys=True, default=str))

    def submission(self) -> Proposal:
        """The change the agent wrote to `SUBMISSION`, as a proposal for the parent; raises
        `SubmissionError` when the file is missing or does not hold one."""
        try:
            text = self.files.read(SUBMISSION)
        except FileNotFoundError:
            raise SubmissionError(f"it wrote no {SUBMISSION}") from None
        except (OSError, ValueError) as exc:
            raise SubmissionError(f"its {SUBMISSION} cannot be read: {exc}") from None
        return submitted(text, self.parent.id)

    def learned(self) -> str:
        """The session's own notes for later sessions: the ``learned`` field of
        `SUBMISSION` as it stands (`session_memory.learned_text`), whether or not the
        file holds a change; empty with ``memory`` off, or when there is none."""
        if not self.memory:
            return ""
        try:
            return session_memory.learned_text(json.loads(self.files.read(SUBMISSION)))
        except (OSError, ValueError):
            return ""

    def withdrew(self) -> bool:
        """Whether `SUBMISSION` says the session proposes nothing: it holds no edit at
        all, and notes (`learned`) or, where the run takes that answer, `NO_CHANGE`."""
        from .random_optimizer import EDIT_KEYS

        try:
            raw = json.loads(self.files.read(SUBMISSION))
        except (OSError, ValueError):
            return False
        # No edit at all: none of the keys, or each of them empty (``"edits": []``).
        if not isinstance(raw, dict) or any(raw.get(key) for key in ("op", *EDIT_KEYS)):
            return False
        return bool(self.learned() or (self.no_change and raw.get(NO_CHANGE)))

    def no_change_answer(self) -> str | None:
        """The session's answer that no change it tried is worth judging, where the run
        takes that answer: the reason it gave (one line, at most `NO_CHANGE_CHARS`
        characters; empty when `NO_CHANGE` is set without one), or ``None`` when that is
        not its answer. Only `NO_CHANGE` in a submission with no edit says it: notes
        alone (`learned`) are notes, not this answer."""
        if not self.no_change or not self.withdrew():
            return None
        said = json.loads(self.files.read(SUBMISSION)).get(NO_CHANGE)
        if not said:
            return None
        return session_memory.one_line(said)[:NO_CHANGE_CHARS] if isinstance(said, str) else ""

    def tried(self, edits: Sequence[Any]) -> dict[str, Any] | None:
        """The last try that ran exactly ``edits``, or ``None`` when none did."""
        wanted = json.dumps(list(edits), sort_keys=True, default=str)
        for summary in reversed(self.tries):
            if json.dumps(summary["edits"], sort_keys=True, default=str) == wanted:
                return {"try": summary["try"], "score": summary["score"],
                        "items": [row["id"] for row in summary["items"]]}
        return None

    def keep(self, folder: Path) -> list[str]:
        """Write what the run keeps of the session into ``folder`` (under the run): the
        submission as the agent left it, the edits applied, and each try's summary and
        item records as the run made them (the files its steps wrote stay in the try's own
        run folder, which the summary names). Returns the names kept."""
        kept = []
        try:
            (folder / SUBMISSION).write_text(self.files.read(SUBMISSION))
            kept.append(SUBMISSION)
        except (OSError, ValueError):
            pass  # none, or not a file: `submission` says which
        (folder / EDITS).write_text(_json(self.edits))
        kept.append(EDITS)
        if self.memory:
            (folder / session_memory.PARENT_ITEMS).write_text(_json(self.parent_items))
            kept.append(session_memory.PARENT_ITEMS)
        for summary in self.tries:
            target = folder / "tries" / str(summary["try"])
            target.mkdir(parents=True, exist_ok=True)
            (target / "summary.json").write_text(_json(summary))
            for item, record in self.records.get(summary["try"], {}).items():
                (target / f"{_folder_name(item)}.json").write_text(_json(record))
            kept.append(f"tries/{summary['try']}")
        if self.step_runs:
            (folder / "step_runs.json").write_text(_json(self.step_runs))
            kept.append("step_runs.json")
        return kept


# ── helpers ────────────────────────────────────────────────────────────────


def _folder_name(item: Any) -> str:
    """One folder name for an item id: as its pass folder is named
    (`items.sanitize_item_id`), with the names a file system reserves made safe."""
    safe = sanitize_item_id(str(item))
    if safe in ("", ".", ".."):
        safe = f"_{hashlib.sha256(str(item).encode()).hexdigest()[:6]}"
    return safe


def _short(text: str, limit: int = 400) -> str:
    """One line of ``text`` for a command's reply, cut at ``limit`` with the cut said."""
    text = " ".join(str(text).split())
    return text if len(text) <= limit else f"{text[:limit]}… [cut: {len(text) - limit} more characters]"


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, default=str) + "\n"


#: Opens a folder, or a file to read, without following a link (nor blocking on a FIFO).
_FOLDER = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_FILE = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK


class _Beneath:
    """The files of a workspace, each reached one name at a time from its root and never
    through a link (module docstring). Paths are relative to the root, ``/``-separated."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _folder(self, parts: Sequence[str], *, make: bool = False) -> int:
        """A descriptor for the folder ``parts`` under the root. With ``make``, a missing
        folder is made, and a link or a file in its place is replaced by a folder."""
        fd = os.open(self.root, _FOLDER)
        try:
            for part in parts:
                try:
                    inner = os.open(part, _FOLDER, dir_fd=fd)
                except OSError:
                    if not make:
                        raise
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(part, dir_fd=fd)
                    os.mkdir(part, dir_fd=fd)
                    inner = os.open(part, _FOLDER, dir_fd=fd)
                os.close(fd)
                fd = inner
            return fd
        except BaseException:
            os.close(fd)
            raise

    def write(self, relative: str, data: str | bytes, *, mode: int = 0o644) -> None:
        """Write a file as a new one: what was at its name (a link included) is removed
        first, so nothing is ever written through it."""
        *folders, name = Path(relative).parts
        fd = self._folder(folders, make=True)
        try:
            self._drop(name, fd)
            out = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode,
                          dir_fd=fd)
            with os.fdopen(out, "wb") as handle:
                handle.write(data.encode() if isinstance(data, str) else data)
        finally:
            os.close(fd)

    def read(self, relative: str) -> str:
        """A file the agent wrote, as text, up to `MAX_REQUEST_BYTES`; raises ``OSError``
        for a link in its path and ``ValueError`` for anything but a file of that size."""
        *folders, name = Path(relative).parts
        fd = self._folder(folders)
        try:
            handle = os.open(name, _FILE, dir_fd=fd)
        finally:
            os.close(fd)
        try:
            if not stat.S_ISREG(os.fstat(handle).st_mode):
                raise ValueError("it is not a file")
            data = os.read(handle, MAX_REQUEST_BYTES + 1)
        finally:
            os.close(handle)
        if len(data) > MAX_REQUEST_BYTES:
            raise ValueError(f"it is larger than {MAX_REQUEST_BYTES} bytes")
        try:
            return data.decode()
        except UnicodeDecodeError as exc:
            raise ValueError(f"it is not text: {exc}") from None

    def names(self, relative: str) -> list[str]:
        """The names in a folder; none when it is missing or a link."""
        try:
            fd = self._folder(Path(relative).parts)
        except OSError:
            return []
        try:
            return sorted(os.listdir(fd))
        finally:
            os.close(fd)

    def mtime(self, relative: str) -> float:
        *folders, name = Path(relative).parts
        try:
            fd = self._folder(folders)
        except OSError:
            return 0.0
        try:
            return os.stat(name, dir_fd=fd, follow_symlinks=False).st_mtime
        except OSError:
            return 0.0
        finally:
            os.close(fd)

    def remove(self, relative: str) -> None:
        """Remove a file, a link or a whole folder at ``relative``, if it is there."""
        *folders, name = Path(relative).parts
        try:
            fd = self._folder(folders)
        except OSError:
            return
        try:
            self._drop(name, fd)
        finally:
            os.close(fd)

    def rename(self, old: str, new: str) -> None:
        """Rename within one folder."""
        *folders, name = Path(old).parts
        fd = self._folder(folders)
        try:
            os.rename(name, Path(new).name, src_dir_fd=fd, dst_dir_fd=fd)
        finally:
            os.close(fd)

    @staticmethod
    def _drop(name: str, fd: int) -> None:
        try:
            os.unlink(name, dir_fd=fd)
        except FileNotFoundError:
            return
        except OSError:  # a folder: removed whole, its links unlinked, never followed
            shutil.rmtree(name, dir_fd=fd)


#: What a try's row says of the parent on an item the parent has no record of.
NO_PARENT_RECORD = {"recorded": False}


def _graded(record: dict[str, Any]) -> dict[str, Any]:
    """An item's score, whether it passed, and the Task's own parts of the grade where
    its record has them: its ``metrics`` and their ``components``, as the Task named them."""
    return {"score": record.get("score"), "passed": record.get("passed"),
            **{key: dict(record[key]) for key in ("metrics", "components")
               if isinstance(record.get(key), dict) and record[key]}}


def _result(record: dict[str, Any]) -> dict[str, Any]:
    """The parent's result on an item, as a try's row holds it beside the change's."""
    return {"recorded": True, **_graded(record)}


def _outcome(record: dict[str, Any] | None) -> dict[str, Any]:
    """An item's score, whether it passed, the Task's own parts of the grade, and the
    task's feedback or the error."""
    if record is None:
        return {"score": None, "passed": None, "feedback": "the run recorded no result"}
    feedback = record.get("fail_reason") or record.get("error_text")
    return {**_graded(record),
            **({"feedback": str(feedback).splitlines()[0][:300]} if feedback else {})}


def _handed(source: Path | None) -> dict[str, Any]:
    """What the steps an operator added left without declaring it on an item
    (`workspace.handed_report`), as a try's row holds it; nothing when none did."""
    reports = handed_report(Path(source)) if source is not None else []
    return {"handed": reports} if reports else {}


def _said(row: dict[str, Any]) -> str:
    """One result in a command's output: score, passed or failed, then each metric and
    component by name."""
    if row.get("score") is None:
        return "no result"
    parts = [f"{name} {value}" for key in ("metrics", "components")
             for name, value in sorted((row.get(key) or {}).items())]
    return (f"score {row['score']}, {'passed' if row.get('passed') else 'failed'}"
            + (f" [{', '.join(parts)}]" if parts else ""))


def _write_item(files: _Beneath, folder: str, record: dict[str, Any],
                source: Path | None) -> None:
    """One item's result under ``folder`` of the workspace: ``record.json`` (the loop's
    record of it) and ``files/`` (what its steps read and wrote in ``source``, its pass
    folder in the run): regular files only, never a link, never the harness's own; one
    over the size limits is named in ``omitted.json``, never cut."""
    files.remove(folder)
    files.write(f"{folder}/record.json", _json(record))
    if source is None or not Path(source).is_dir():
        return
    omitted: list[dict[str, Any]] = []
    total = 0
    for root, dirs, names in os.walk(source, followlinks=False):
        relative = Path(root).relative_to(source)
        if relative == Path("."):
            dirs[:] = [name for name in dirs if name not in _HARNESS_FILES]
            names = [name for name in names if name not in _HARNESS_FILES]
        dirs[:] = sorted(name for name in dirs if not (Path(root) / name).is_symlink())
        for name in sorted(names):
            path = Path(root) / name
            try:
                info = path.lstat()
            except OSError:
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            if info.st_size > MAX_FILE_BYTES or total + info.st_size > MAX_ITEM_BYTES:
                omitted.append({"file": str(relative / name), "bytes": info.st_size})
                continue
            files.write(str(Path(folder) / "files" / relative / name), path.read_bytes())
            total += info.st_size
    if omitted:
        files.write(f"{folder}/omitted.json", _json(omitted))


def submitted(text: str, parent: str) -> Proposal:
    """The change a `SUBMISSION` file's ``text`` holds, as a proposal for ``parent``;
    raises `SubmissionError` when it holds none."""
    from .random_optimizer import _confidence, _proposal_edits

    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SubmissionError(f"its {SUBMISSION} is not JSON: {exc}") from None
    steps, why = _proposal_edits(raw)
    if not steps:
        raise SubmissionError(f"its {SUBMISSION} holds no change: {why}")
    return Proposal(
        edits=tuple(steps), parent=parent,
        rationale=str(raw.get("rationale", "") or ""),
        prediction=str(raw.get("prediction", "") or ""),
        confidence=_confidence(raw.get("confidence")),
        addresses=str(raw.get("addresses", "") or ""),
        flow_change=str(raw.get("flow_change", "") or ""))
