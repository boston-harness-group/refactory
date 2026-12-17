"""What a headless run says while it runs: one short line each time its phase changes,
and a heartbeat line about every 60 s while a step keeps working.

A create or design run takes forty minutes to two hours, and a headless one used to print
nothing until it ended. Both runtimes already record where the run stands: each status
write is a ``graph_state`` record in the run's journal (`live.EVENTS`; the spine's
`recordStatus`, the walker's `_write_status`), with the nodes running or due and the
run's status. This module reads those records, never anything the run would not keep
anyway, and turns them into lines a person can follow:

    refactory: started: research
    refactory: research done (4 min) · now: design
    refactory: design done (9 min) · waiting for you at the gate gate_strategy: approve with `refactory steer ...`
    refactory: approval done (2 min) · now: building, attempt 1
    refactory: how your note at the approval was taken (design.md, ## Corrections at approval):
      - "count in steps of two" — ## Changes, ## Tests
    refactory: building, attempt 2: the self-check found 2 failing tests, fixing
    refactory: building done (8 min) · now: reviews, 3 running
      focused_qa: working — 9 model calls, 4m 10s

A *phase* is a group of nodes (`PHASES`; a node of a graph the table does not name is a
phase of its own, so a built mode's steps narrate as themselves). A line is printed only
when the phase changes, when the builder starts another attempt, or when the run starts
waiting for a person: never more than one per change, and never while a phase goes on.
After an approval with a note, the design's ``## Corrections at approval`` is printed
once, as the run recorded it (`CORRECTIONS_SHOWN`, `corrections_lines`). Between those
changes, a heartbeat prints every ``HEARTBEAT_S`` seconds for each step
still running, with its model calls and elapsed time, so long silent stretches say
something (`heartbeat`).

`follow` runs a `Narrator` beside a run in the process that waits for it (the headless
owner of a spine run, `interactive.run`; the walker's mains), so both runtimes narrate
from the same records with the same words.
"""

from __future__ import annotations

import contextlib
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, TextIO

#: The prefix every narrated line carries, as every other line refactory prints.
PREFIX = "refactory: "

#: How often `follow` reads the journal, in seconds.
INTERVAL_S = 2.0

#: How often a heartbeat line prints for a step that keeps running, in seconds.
HEARTBEAT_S = 60.0

#: The authoring graphs' nodes, by the phase a person knows them as (create, edit, design).
#: A node not named here is a phase of its own.
PHASES: dict[str, str] = {
    # The opening router decides whether research runs at all: setup, not the design.
    **dict.fromkeys(("prepare", "route_refine_design"), "setup"),
    **dict.fromkeys((
        "survey", "research_director", "record_findings", "gate_research", "widen_research",
        "fork_explore", "explore_code", "join_explore", "build_code_graph", "await_code_graph",
        "record_graph_context", "fork_size", "size_change", "join_size", "classify_scale",
        "presize_scale", "clear_sizing", "record_pitfalls",
    ), "research"),
    **dict.fromkeys((
        "synthesize_strategy", "review", "route_strategy",
        "design", "check_design_claims",
        "gate_design_review", "classify_reloop", "scope_reloop", "strategy",
        # Router and repair nodes fold into the phase they route for.
        "route_perspectives", "route_plan", "route_design", "repair_strategy",
    ), "design"),
    "gate_strategy": "approval",
    **dict.fromkeys((
        "pick_corrections", "apply_corrections", "show_corrections", "start_success_author",
        "emit", "materialise", "prepare_check",
        "gate_emit",
    ), BUILDING := "building"),
    **dict.fromkeys((
        "fork_qa", "check", "code_reviewer", "qa_director",
        "join_qa", "synthesize_qa", "overwatch",
        "read_overwatch", "gate_judges", "gate_check", "audit_corrections",
        "focused_check", "focused_qa",
    ), REVIEWS := "reviews"),
    **dict.fromkeys((
        "report", "install", "install_gate", "deliver", "delivery_gate", "done",
    ), "delivery"),
}

#: The journal record kind that carries how the person's note at the approval was taken:
#: the design's ``## Corrections at approval`` (``text``) once ``apply_corrections`` wrote
#: it, recorded by `design_ops.show_corrections`. The GUI's activity lists it as well.
CORRECTIONS_SHOWN = "corrections_at_approval"

#: At most this many of the section's lines are printed; the rest stay in design.md.
CORRECTIONS_LINES = 12

#: The node whose every new start is another building attempt.
BUILDER = "emit"

#: The node that runs the self-check and sends a failing attempt back to the builder.
SELF_CHECK = "prepare_check"

#: Nodes that only open or close a fork: they are not reviews running.
_STRUCTURAL = frozenset({"fork_qa", "join_qa"})

#: The phase a run waiting for a person is in.
APPROVAL = "approval"

#: Statuses after which nothing more happens in this owner; the run's ending speaks then.
_ENDED = frozenset({"done", "failed", "cancelled", "halted", "refused"})


def phase_of(node: str) -> str:
    """The phase a node belongs to: `PHASES`', or the node's own id."""
    return PHASES.get(node, node)


def elapsed(seconds: float) -> str:
    """A duration as a person reads it in a progress line: ``under a minute``,
    ``4 min``, ``1 h 5 min``."""
    minutes = int(round(max(seconds, 0.0) / 60))
    if minutes < 1:
        return "under a minute"
    if minutes < 60:
        return f"{minutes} min"
    hours, rest = divmod(minutes, 60)
    return f"{hours} h" + (f" {rest} min" if rest else "")


def _at(record: dict[str, Any]) -> datetime | None:
    value = record.get("at")
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _ids(entries: Any) -> list[str]:
    """Node ids from a status record's list: the walker's ids or the spine's ``{id, kind}``."""
    found: list[str] = []
    for entry in entries or []:
        node = entry.get("id") if isinstance(entry, dict) else entry
        if isinstance(node, str) and node and node not in found:
            found.append(node)
    return found


def _waiting_gate(record: dict[str, Any]) -> str | None:
    """The user gate a status record says the run waits at, or None: the spine's
    ``waiting_user``, or the walker's refusal at a gate with no answer."""
    status = str(record.get("status") or "")
    error = str(record.get("error") or "")
    if status == "waiting_user" or (status == "refused" and (
            "waiting for a person" in error or "is answered by a person" in error)):
        nodes = _ids(record.get("running_nodes")) or _ids(record.get("nodes"))
        return nodes[0] if nodes else "the gate"
    return None


def _main_phase(nodes: list[str]) -> str:
    """The phase most of the active nodes are in; the first one's on a tie."""
    phases = [phase_of(node) for node in nodes]
    return max(dict.fromkeys(phases), key=phases.count)


def corrections_lines(record: dict[str, Any]) -> list[str]:
    """What a `CORRECTIONS_SHOWN` record prints: a heading and the section's lines,
    indented and at most `CORRECTIONS_LINES` of them; one line when there is no section."""
    lines = [line for line in str(record.get("text") or "").splitlines() if line.strip()]
    if not lines:
        return [f"{PREFIX}{record.get('summary') or ''}"]
    shown = lines[:CORRECTIONS_LINES]
    more = len(lines) - len(shown)
    tail = [f"  … {more} more line{'s' if more != 1 else ''} in design.md"] if more else []
    return [f"{PREFIX}how your note at the approval was taken "
            "(design.md, ## Corrections at approval):",
            *(f"  {line}" for line in shown), *tail]


class _WorkdirReceipts:
    """The receipt reader `package_check.stage_says` expects, over a run's folder."""

    def __init__(self, workdir: Path):
        self._workdir = Path(workdir)

    def read_json(self, name: str, default: Any = None) -> Any:
        try:
            return json.loads((self._workdir / name).read_text())
        except (OSError, ValueError):
            return default


def self_check_finding(workdir: Path) -> str:
    """What the latest self-check that sent the attempt back found, as a clause, from its
    record (`invocations.SELF_CHECK_RECORD`); '' when there is none."""
    from refactory_dsh.invocations import SELF_CHECK_RECORD

    try:
        lines = (Path(workdir) / SELF_CHECK_RECORD).read_text().splitlines()
    except OSError:
        return ""
    for line in reversed(lines):
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        failing = entry.get("failing_ids") or []
        if failing:
            return f"the self-check found {len(failing)} failing test{'s' if len(failing) != 1 else ''}"
        if entry.get("not_built"):
            asks = len(entry["not_built"])
            return f"the self-check found {asks} ask{'s' if asks != 1 else ''} not built"
        stage = str(entry.get("stage") or "")
        if stage and stage != "pass":
            from refactory_dsh.package_check import stage_says

            # What the receipt says (reached outside, a false success, a time-out), not a
            # static sentence that can disagree with it.
            return stage_says(_WorkdirReceipts(workdir), stage)
        if entry.get("outcome") == "empty_diff_fixup":
            return "the self-check found no change"
        return "the self-check found problems"
    return ""


def _sendback_source(workdir: Path) -> str:
    """Whether gate_check or gate_judges sent the builder back, from the check's verdict.

    ``check-verdict.json`` records "proceed" when the check passed and "sendback" when
    gate_check sent the builder back despite the check passing (input damage during the
    review round).
    """
    from refactory_dsh.invocations import CHECK_VERDICT

    verdict_path = workdir / CHECK_VERDICT
    try:
        import json
        data = json.loads(verdict_path.read_text())
        verdict = data.get("verdict", "")
        sendback = data.get("sendback", False)
    except (OSError, ValueError):
        verdict, sendback = "", False
    if sendback or (verdict and verdict != "proceed"):
        return "the check sent it back"
    return "the reviews sent it back"


#: The authoring modes, whose nodes `PHASES` groups; any other mode's steps are its own.
AUTHORING = frozenset(f"default_pack/{name}" for name in (
    "create", "design", "edit"))

#: The graph control's resume, which `steer --resume` is; a run another command continues
#: (the walker's mains) is answered first and then continued with its own command.
GRAPH_RESUME = "refactory graph-control resume"


def steer_command(workdir: Path, gate: str, resume_command: str = "") -> str:
    """The command that approves a gate and continues the run, as the run's own gate
    message spells it (`interactive.run`): one ``steer ... --resume`` for a run the graph
    control resumes, else the answer and then the run's own resume command."""
    steer = f"refactory steer --run {workdir} --verdict {gate}=proceed"
    if not resume_command or resume_command.startswith(GRAPH_RESUME):
        return f"{steer} --resume"
    return f"{steer}`, then `{resume_command}"


class Narrator:
    """Reads a run's ``graph_state`` records as they come and says what changed.

    ``after`` is the journal record to start from: `follow` starts at the end of what is
    already there, so a resumed run narrates from where it is now, not its history.
    """

    def __init__(self, workdir: Path, *, after: int = 0,
                 clock: Any = time.monotonic) -> None:
        self.workdir = Path(workdir)
        self.cursor = after
        self._clock = clock
        self.phase: str | None = None
        self.since: datetime | None = None
        self.attempt = 0
        self.active: list[str] = []
        self.waiting: str | None = None
        #: A reviews line that waits for the reviews to be running, to say how many.
        self._pending: str | None = None
        #: Whether the self-check ran since the builder last started.
        self._checked = False
        #: The run's ``run-config.json``, read once it exists: a walker main starts the
        #: narration before its run is prepared (`config`).
        self._config: dict[str, Any] = {}
        #: A built mode's steps seen, and the round its loop is on (`_built`).
        self._seen: dict[str, int] = {}
        self._round = 1
        #: Per-node monotonic time of when it entered ``active``.
        self._node_since: dict[str, float] = {}
        #: Per-node monotonic time of the last heartbeat printed for it.
        self._last_heartbeat: dict[str, float] = {}
        #: Router node ids, loaded once from the checkpoint (`_load_routers`).
        self._routers_cache: frozenset[str] | None = None

    @property
    def config(self) -> dict[str, Any]:
        if not self._config:
            self._config = _config(self.workdir)
        return self._config

    @property
    def authoring(self) -> bool:
        """Whether the run is an authoring mode's, whose nodes group into `PHASES`."""
        return str(self.config.get("mode") or "") in AUTHORING

    @property
    def resume_command(self) -> str:
        return str(self.config.get("resume_command") or "")

    def poll(self) -> list[str]:
        """The lines the records written since the last poll call for."""
        from refactory_dsh import live

        records, self.cursor = live.events(self.workdir, after=self.cursor)
        lines: list[str] = []
        for record in records:
            if record.get("kind") == "graph_state":
                lines.extend(self.feed(record))
            elif record.get("kind") == CORRECTIONS_SHOWN:
                lines.extend(corrections_lines(record))
        return lines

    def feed(self, record: dict[str, Any]) -> list[str]:
        """The line one status record calls for, if any (a list of at most one)."""
        at = _at(record)
        status = str(record.get("status") or "")
        gate = _waiting_gate(record)
        if gate is not None:
            if gate == self.waiting:
                return []
            self.waiting = gate
            self.active = []
            self._node_since.clear()
            self._last_heartbeat.clear()
            approve_cmd = steer_command(self.workdir, gate, self.resume_command)
            waiting = (f"Waiting for your approval. "
                       f"Read: {self.workdir}/design.md · "
                       f"Approve: {approve_cmd}")
            if self.phase == APPROVAL:
                # The gate was due already: this is the same change, said now that it waits.
                return [f"{PREFIX}{waiting}"]
            return [self._change(APPROVAL, at, waiting)]
        if status in _ENDED:
            self._node_since.clear()
            self._last_heartbeat.clear()
            return self._flush()
        nodes = _ids(record.get("running_nodes")) or _ids(record.get("nodes"))
        if not nodes:
            return []
        self.waiting = None
        started = [node for node in nodes if node not in self.active]
        now = self._clock()
        for node in started:
            self._node_since[node] = now
        for node in list(self._node_since):
            if node not in nodes:
                self._node_since.pop(node, None)
                self._last_heartbeat.pop(node, None)
        self.active = nodes
        if not self.authoring:
            return self._built(started, at)
        phase = _main_phase(nodes)
        if phase == BUILDING and phase == self.phase:
            if SELF_CHECK in nodes:
                self._checked = True
            elif BUILDER in started and self._checked:
                # The self-check sent the attempt back: the builder starts again.
                self._checked = False
                self.attempt += 1
                found = self_check_finding(self.workdir)
                said = f"{found}, fixing" if found else "fixing what the self-check found"
                return [f"{PREFIX}building, attempt {self.attempt}: {said}"]
            return []
        if phase == BUILDING:
            self.attempt += 1
            self._checked = SELF_CHECK in nodes
            why = f" ({_sendback_source(self.workdir)})" if self.phase == REVIEWS else ""
            return self._flush() + [self._change(phase, at, f"now: building, attempt {self.attempt}{why}")]
        if phase == self.phase:
            if phase == REVIEWS and self._pending is not None:
                running = self._running_reviews(nodes)
                return self._flush(running=running) if running else []
            return []
        if phase == REVIEWS:
            flushed = self._flush()
            line = self._change(phase, at, "now: reviews")
            running = self._running_reviews(nodes)
            if running:
                return [*flushed, f"{line}, {running} running"]
            self._pending = line
            return flushed
        return self._flush() + [self._change(phase, at, f"now: {phase}")]

    def _built(self, started: list[str], at: datetime | None) -> list[str]:
        """A built mode's steps: a line the first time steps start, and in a loop one line
        when it goes round again (`_round`), never a line per step of each round."""
        new: list[str] = []
        again = ""
        for node in started:
            visits = self._seen.get(node, 0) + 1
            self._seen[node] = visits
            if visits == 1:
                new.append(node)
            elif visits > self._round:
                self._round, again = visits, node
        if new:
            return [self._change(", ".join(new), at, f"now: {', '.join(new)}")]
        if again:
            return [f"{PREFIX}round {self._round}: back at {again}"]
        return []

    @property
    def routers(self) -> frozenset[str]:
        """Node ids that are routing-only gates (`steering.ROUTER_MARK`), read once from
        the spine checkpoint. Returns the empty set when no checkpoint exists (walker)."""
        if self._routers_cache is None:
            found = _load_routers(self.workdir)
            if found:
                self._routers_cache = found
            return found
        return self._routers_cache

    def heartbeat(self, now: float) -> list[str]:
        """Heartbeat lines for active nodes running longer than ``HEARTBEAT_S``."""
        if not self.active or self.waiting:
            return []
        lines: list[str] = []
        seen_phases: set[str] = set()
        routers = self.routers
        for node in self.active:
            if node in routers or node in _STRUCTURAL:
                continue
            started = self._node_since.get(node)
            if started is None:
                continue
            running_s = now - started
            if running_s < HEARTBEAT_S:
                continue
            last = self._last_heartbeat.get(node, started)
            if now - last < HEARTBEAT_S:
                continue
            label = phase_of(node) if self.authoring else node
            if label in seen_phases:
                continue
            seen_phases.add(label)
            self._last_heartbeat[node] = now
            lines.append(f"  {label}: working — {elapsed(running_s)}")
        return lines

    def _running_reviews(self, nodes: list[str]) -> int:
        return len([node for node in nodes if phase_of(node) == REVIEWS and node not in _STRUCTURAL])

    def _flush(self, *, running: int = 0) -> list[str]:
        """The reviews line held back for its count, once there is one or the phase moves on."""
        pending, self._pending = self._pending, None
        if pending is None:
            return []
        return [f"{pending}, {running} running" if running else pending]

    def _change(self, phase: str, at: datetime | None, now: str) -> str:
        """The line for a move into ``phase``: how long the last one took, and what now."""
        previous, since = self.phase, self.since
        self.phase, self.since = phase, at
        if previous is None:
            return f"{PREFIX}started · {now}" if not now.startswith("now: ") else f"{PREFIX}started: {now[5:]}"
        took = f" ({elapsed((at - since).total_seconds())})" if at is not None and since is not None else ""
        return f"{PREFIX}{previous} done{took} · {now}"


def _load_routers(workdir: Path) -> frozenset[str]:
    """Gate nodes whose ``gate_prompt`` starts with ``steering.ROUTER_MARK``, read from
    the spine checkpoint. Returns the empty set when no checkpoint is available."""
    from refactory_dsh.steering import ROUTER_MARK

    try:
        checkpoint = json.loads((workdir / ".refactory" / "spine-checkpoint.json").read_text())
    except (OSError, ValueError):
        return frozenset()
    graph = checkpoint.get("graph")
    if not isinstance(graph, dict):
        return frozenset()
    nodes = graph.get("nodes")
    if not isinstance(nodes, dict):
        return frozenset()
    found: set[str] = set()
    for node_id, node in nodes.items():
        if not isinstance(node, dict):
            continue
        if node.get("_type") != "GateNode":
            continue
        prompt = str(node.get("gate_prompt") or "")
        if prompt.startswith(ROUTER_MARK):
            found.add(node_id)
    return frozenset(found)


def _config(workdir: Path) -> dict[str, Any]:
    """The run's ``run-config.json``: its mode and resume command; {} when unreadable."""
    try:
        found = json.loads((Path(workdir) / ".refactory" / "run-config.json").read_text())
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _journal_end(workdir: Path) -> int:
    from refactory_dsh import live

    try:
        return live.events(Path(workdir))[1]
    except Exception:  # noqa: BLE001 -- narration never stops a run
        return 0


@contextlib.contextmanager
def follow(workdir: Path, *, stream: TextIO | None = None,
           interval: float = INTERVAL_S) -> Iterator[Narrator]:
    """Narrate the run in ``workdir`` on ``stream`` (stderr) while the block runs.

    A daemon thread polls the journal every ``interval`` seconds; on leaving, it reads it
    once more, so the last change is said before the run's ending. A failure to read is
    never the run's failure: narration is skipped, the run goes on.
    """
    out = stream if stream is not None else sys.stderr
    narrator = Narrator(workdir, after=_journal_end(workdir))
    stop = threading.Event()

    def say() -> None:
        try:
            for line in narrator.poll():
                print(line, file=out, flush=True)
            for line in narrator.heartbeat(time.monotonic()):
                print(line, file=out, flush=True)
        except Exception:  # noqa: BLE001 -- narration never stops a run
            pass

    def loop() -> None:
        while not stop.wait(interval):
            say()

    thread = threading.Thread(target=loop, name="refactory-narration", daemon=True)
    thread.start()
    try:
        yield narrator
    finally:
        stop.set()
        thread.join(timeout=interval + 5)
        say()
