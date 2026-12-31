"""The team's board: its shared state -- notes, strategies, candidates and reviews.

Ported from refactory-swarm ``src/swarm/board.py`` (akashgit/refactory#4). The board is
what the team's agents share: an agent is a bounded session that reads a slice of it (a
rendering below) and adds one kind of entry. It is **add-only**: no entry is changed or
removed. A review, or a strategy that supersedes another, is a new entry, and adding a
candidate the board already holds is refused (``ValueError``), never merged.

This module has one job: the board's data, its add-only operations, its
(de)serialisation (``Board.state_dict`` / ``Board.from_state_dict``, journaled inside the
team's strategy state) and its renderings. Plain frozen dataclasses: no I/O, no clock, no
randomness.

**No second copy of the population.** A candidate entry is the run's candidate id
(``Candidate.id``) and only what the board alone knows of it: who built it (``author``),
how (``mode``), the strategy it followed, its parents as the board saw them (several for
a crossover) and the build's ``rationale``. Its scores and its grader feedback are the
run's -- the journal is the only durable state -- so the board never stores them and the
caller passes them in: ``best`` and ``elites`` select on whatever scores they are given
(val means, on the selection side: ``ValidationGate.cache``), and the renderings take
each candidate's train score (``Candidate.score``) and, where they show it, its train
feedback (a text the caller makes from ``Run.item_records``).

**What a stage sees.** A rendering is what a model is shown, so it is given train scores
and train feedback only: never a val or test score, nor anything per item from val or
test (V17: what the grader derives stays on the grader side). Each is bounded in
characters (the ``*_CHARS`` constants), its texts cut with the core helpers
(``evidence.clip``, ``evidence.quoted``, ``fmt_score``); a list that would pass its bound
shows as many whole lines as fit and says how many it left out. ``research_view``,
``strategize_view``, ``build_view`` and ``review_view`` put together what each stage reads.

**A strategy's builds** are the policy's, not the board's: the fresh builds taken
following it (``Island.strategy_builds``; one that failed, was refused or made no
candidate landed nothing here) and whether the policy closed it (``policy.tried``). The
strategize view shows both, as the swarm's does, so the caller passes them in, as it does
the scores; the board holds only the candidates the builds landed (``builds_of``) and
never imports the policy.

**Refused builds.** A build the validator refused made no candidate, so it is a note of
its own kind, ``refusal``: what the build changed and the reasons it was refused, which
the build view shows apart from the other notes (the latest ``REFUSAL_ROWS``, under
``REFUSALS_CHARS``), so the next builds learn what the validator refuses. The research
and strategize views show the findings (``FINDINGS``) only.

**Ids.** A run replays and resumes, so ids are deterministic: notes are ``n1``, ``n2``,
..., strategies ``s1``, ..., reviews ``r1``, ..., in the order added; a candidate entry
has its run candidate's id.

Who writes what, today (``engine.py``): the engine adds the seed and every judged child,
with the strategy it followed and its parents (two for a crossover), and a refusal note
for every refused build (akashgit/refactory#6); the research stage adds research notes,
the strategize stage strategies and the review stage reviews (akashgit/refactory#5); the
design-run op adds a steering note for each entry a person or the CEO adds to the run's
intent ledger while the team works (akashgit/refactory#14). Lessons, migrations and
superseding strategies have no producer yet.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Collection, Mapping, Sequence

from refactory_dsh.optim.base import fmt_score
from refactory_dsh.optim.evidence import clip, quoted

#: The version of ``Board.state_dict`` this code writes and reads.
BOARD_VERSION = 1
#: What a note is: what a person said to the run while it worked (their steering, which
#: the design-run op posts from the intent ledger, akashgit/refactory#14), research a stage
#: looked up, a lesson the search taught, what another board passed on, or the state of
#: the search (the findings); or a build the validator refused, and why.
FINDINGS = ("steering", "research", "lesson", "migration", "state")
NOTE_KINDS = (*FINDINGS, "refusal")
#: How a candidate was built, with the parents each mode has (fewest, most; ``None``: no
#: most): the run's seed; a fresh line of attack (from nothing or one starting point); a
#: refinement of one parent; a crossover of two or more.
BUILD_MODES: dict[str, tuple[int, int | None]] = {
    "seed": (0, 0), "fresh": (0, 1), "refine": (1, 1), "crossover": (2, None)}

#: The characters each rendering may take.
NOTES_CHARS = 3000
STRATEGIES_CHARS = 3000
STRATEGY_CHARS = 1500
LEADERBOARD_CHARS = 1500
RECENT_CHARS = 1500
REVIEW_CHARS = 1500
CANDIDATE_CHARS = 2500
REFUSALS_CHARS = 1500
#: The characters of one text in a list's line: a title, a body or approach, a
#: candidate's rationale or train feedback.
TITLE_CHARS = 120
TEXT_CHARS = 600
LINE_TEXT_CHARS = 240
#: The rows the leaderboard, the latest builds and the latest refused builds show.
LEADERBOARD_ROWS = 5
RECENT_ROWS = 5
REFUSAL_ROWS = 3
#: The characters a stage's view adds to its parts (its headings), at most; each view's
#: bound is its parts' bounds and these.
HEADINGS_CHARS = 400
RESEARCH_VIEW_CHARS = NOTES_CHARS + HEADINGS_CHARS
STRATEGIZE_VIEW_CHARS = NOTES_CHARS + STRATEGIES_CHARS + LEADERBOARD_CHARS + HEADINGS_CHARS
BUILD_VIEW_CHARS = (NOTES_CHARS + STRATEGY_CHARS + REVIEW_CHARS + REFUSALS_CHARS
                    + LEADERBOARD_CHARS + RECENT_CHARS + HEADINGS_CHARS)
REVIEW_VIEW_CHARS = CANDIDATE_CHARS + REVIEW_CHARS + HEADINGS_CHARS

#: What a list with nothing in it shows.
NONE_YET = "(none yet)"

Scores = Mapping[str, Any]
Feedback = Mapping[str, str]
Counts = Mapping[str, int]


@dataclass(frozen=True)
class Note:
    """Something a stage found out, for the builders (``kind`` in ``NOTE_KINDS``)."""

    id: str
    kind: str
    title: str
    body: str
    author: str


@dataclass(frozen=True)
class Strategy:
    """An approach for a builder to follow; ``supersedes`` names the strategy it replaces."""

    id: str
    title: str
    approach: str
    rationale: str
    author: str
    supersedes: str | None = None


@dataclass(frozen=True)
class CandidateEntry:
    """What the board knows of one run candidate (``id`` is its ``Candidate.id``): who
    built it, how (``mode`` in ``BUILD_MODES``), from which parents, on which strategy, and
    why. Never its scores or feedback: those are the run's."""

    id: str
    author: str
    mode: str
    parents: tuple[str, ...] = ()
    strategy: str | None = None
    rationale: str = ""


@dataclass(frozen=True)
class Review:
    """A diagnosis of one candidate: what limits it, what to keep, what to try next."""

    id: str
    candidate: str
    author: str
    diagnosis: str
    keep: str = ""
    next_steps: tuple[str, ...] = ()


class Board:
    """The team's add-only board (see the module docstring)."""

    def __init__(self) -> None:
        self._notes: list[Note] = []
        self._strategies: list[Strategy] = []
        self._candidates: list[CandidateEntry] = []
        self._reviews: list[Review] = []
        self._by_id: dict[str, CandidateEntry] = {}

    @property
    def notes(self) -> tuple[Note, ...]:
        return tuple(self._notes)

    @property
    def strategies(self) -> tuple[Strategy, ...]:
        return tuple(self._strategies)

    @property
    def candidates(self) -> tuple[CandidateEntry, ...]:
        return tuple(self._candidates)

    @property
    def reviews(self) -> tuple[Review, ...]:
        return tuple(self._reviews)

    # ── adding (the only way the board changes) ──────────────────────────

    def add_note(self, *, kind: str, title: str, body: str, author: str) -> Note:
        if kind not in NOTE_KINDS:
            raise ValueError(f"board: a note's kind is one of {', '.join(NOTE_KINDS)}, "
                             f"not {kind!r}")
        note = Note(id=f"n{len(self._notes) + 1}", kind=kind,
                    title=_text(title, "a note's title"), body=_text(body, "a note's body"),
                    author=_text(author, "a note's author"))
        self._notes.append(note)
        return note

    def add_strategy(self, *, title: str, approach: str, author: str, rationale: str = "",
                     supersedes: str | None = None) -> Strategy:
        if supersedes is not None and self.strategy(supersedes) is None:
            raise ValueError(f"board: the strategy it supersedes, {supersedes!r}, is not on "
                             "the board")
        strategy = Strategy(id=f"s{len(self._strategies) + 1}",
                            title=_text(title, "a strategy's title"),
                            approach=_text(approach, "a strategy's approach"),
                            rationale=_text(rationale, "a strategy's rationale", empty=True),
                            author=_text(author, "a strategy's author"), supersedes=supersedes)
        self._strategies.append(strategy)
        return strategy

    def add_candidate(self, candidate_id: str, *, author: str, mode: str,
                      parents: Sequence[str] = (), strategy: str | None = None,
                      rationale: str = "") -> CandidateEntry:
        """Add the run candidate ``candidate_id``; refused when the board holds it already,
        its parents are not on the board or are not as many as its ``mode`` has, its
        strategy is not on the board, or it is a second seed."""
        cid = _text(candidate_id, "a candidate's id")
        if cid in self._by_id:
            raise ValueError(f"board: candidate {cid} is already on the board, which is "
                             "add-only")
        if mode not in BUILD_MODES:
            raise ValueError(f"board: a build mode is one of {', '.join(BUILD_MODES)}, "
                             f"not {mode!r}")
        if isinstance(parents, str) or not all(isinstance(p, str) for p in parents):
            raise ValueError(f"board: candidate {cid}'s parents are a list of candidate ids, "
                             f"not {parents!r}")
        held = tuple(parents)
        fewest, most = BUILD_MODES[mode]
        if len(held) < fewest or (most is not None and len(held) > most):
            want = f"{fewest}" if fewest == most else (
                f"{fewest} or more" if most is None else f"{fewest} to {most}")
            raise ValueError(f"board: a {mode} build has {want} parents; candidate {cid} "
                             f"names {len(held)}")
        if len(set(held)) != len(held):
            raise ValueError(f"board: candidate {cid} names a parent twice: {list(held)}")
        missing = [p for p in held if p not in self._by_id]
        if missing:
            raise ValueError(f"board: candidate {cid}'s parents {missing} are not on the board")
        if mode == "seed" and (seed := self.seed()) is not None:
            raise ValueError(f"board: it holds the seed {seed.id} already; {cid} cannot be "
                             "another")
        if strategy is not None and self.strategy(strategy) is None:
            raise ValueError(f"board: candidate {cid}'s strategy {strategy!r} is not on the "
                             "board")
        entry = CandidateEntry(id=cid, author=_text(author, "a candidate's author"), mode=mode,
                               parents=held, strategy=strategy,
                               rationale=_text(rationale, "a candidate's rationale", empty=True))
        self._candidates.append(entry)
        self._by_id[cid] = entry
        return entry

    def add_review(self, *, candidate: str, author: str, diagnosis: str, keep: str = "",
                   next_steps: Sequence[str] = ()) -> Review:
        if candidate not in self._by_id:
            raise ValueError(f"board: the reviewed candidate {candidate!r} is not on the board")
        if isinstance(next_steps, str):
            raise ValueError("board: a review's next steps are a list of texts, not one text")
        review = Review(id=f"r{len(self._reviews) + 1}", candidate=candidate,
                        author=_text(author, "a review's author"),
                        diagnosis=_text(diagnosis, "a review's diagnosis"),
                        keep=_text(keep, "what a review keeps", empty=True),
                        next_steps=tuple(_text(step, "a review's next step")
                                         for step in next_steps))
        self._reviews.append(review)
        return review

    # ── queries ──────────────────────────────────────────────────────────

    def get(self, candidate_id: str) -> CandidateEntry | None:
        return self._by_id.get(candidate_id)

    def seed(self) -> CandidateEntry | None:
        return next((c for c in self._candidates if c.mode == "seed"), None)

    def strategy(self, strategy_id: str) -> Strategy | None:
        return next((s for s in self._strategies if s.id == strategy_id), None)

    def lineage(self, candidate_id: str) -> str:
        """The id of the candidate that started ``candidate_id``'s line: the seed and a
        fresh build start one; a refinement or a crossover continues its first parent's."""
        entry = self._entry(candidate_id)
        while entry.mode in ("refine", "crossover"):
            entry = self._by_id[entry.parents[0]]
        return entry.id

    def best(self, scores: Scores) -> CandidateEntry | None:
        """The candidate with the highest of ``scores`` (the earliest added on a tie);
        ``None`` when none has one."""
        ranked = self._ranked(scores)
        return ranked[0] if ranked else None

    def elites(self, scores: Scores, n: int) -> list[CandidateEntry]:
        """The best ``n`` candidates by ``scores``, at most one per lineage (diversity over
        rank)."""
        seen: set[str] = set()
        out: list[CandidateEntry] = []
        for entry in self._ranked(scores):
            if len(out) >= n:
                break
            line = self.lineage(entry.id)
            if line not in seen:
                seen.add(line)
                out.append(entry)
        return out

    def review_of(self, candidate_id: str) -> Review | None:
        """The latest review of ``candidate_id``, or ``None``."""
        return next((r for r in reversed(self._reviews) if r.candidate == candidate_id), None)

    def builds_of(self, strategy_id: str) -> list[CandidateEntry]:
        return [c for c in self._candidates if c.strategy == strategy_id]

    def superseded_by(self, strategy_id: str) -> Strategy | None:
        """The first strategy that supersedes ``strategy_id``, or ``None``."""
        return next((s for s in self._strategies if s.supersedes == strategy_id), None)

    def open_strategies(self) -> list[Strategy]:
        """The strategies no later one supersedes. How many builds a strategy takes before
        it closes is the policy's to count, by the builds taken (``policy.tried``), not by
        the candidates here (``builds_of``), which a failed build never lands."""
        return [s for s in self._strategies if self.superseded_by(s.id) is None]

    def snapshot(self) -> dict[str, int]:
        """How many entries of each kind the board holds (for a report, and the mark
        ``until`` takes)."""
        return {"notes": len(self._notes), "strategies": len(self._strategies),
                "candidates": len(self._candidates), "reviews": len(self._reviews)}

    def until(self, mark: Mapping[str, int]) -> "Board":
        """The board as it was when it held ``mark``'s entries of each kind (a
        ``snapshot``): add-only, so the first that many of each, the same entries (a
        scheduler rebuilds a task's request from the board it was chosen on). Refused
        (``ValueError``) for a mark that is not a count of each kind it holds."""
        kinds = {"notes": self._notes, "strategies": self._strategies,
                 "candidates": self._candidates, "reviews": self._reviews}
        if not isinstance(mark, Mapping) or set(mark) != set(kinds) or any(
                isinstance(mark[k], bool) or not isinstance(mark[k], int)
                or not 0 <= mark[k] <= len(entries) for k, entries in kinds.items()):
            raise ValueError(f"board: a mark is a count of each of {', '.join(kinds)} up to "
                             f"what the board holds ({self.snapshot()}), not {mark!r}")
        board = Board()
        board._notes = self._notes[:mark["notes"]]
        board._strategies = self._strategies[:mark["strategies"]]
        board._candidates = self._candidates[:mark["candidates"]]
        board._reviews = self._reviews[:mark["reviews"]]
        board._by_id = {entry.id: entry for entry in board._candidates}
        return board

    def _entry(self, candidate_id: str) -> CandidateEntry:
        entry = self._by_id.get(candidate_id)
        if entry is None:
            raise ValueError(f"board: candidate {candidate_id!r} is not on the board")
        return entry

    def _ranked(self, scores: Scores) -> list[CandidateEntry]:
        """The candidates with a score in ``scores``, highest first, ties in the order
        added."""
        scored = [(index, entry) for index, entry in enumerate(self._candidates)
                  if _number(scores.get(entry.id))]
        scored.sort(key=lambda pair: (-float(scores[pair[1].id]), pair[0]))
        return [entry for _index, entry in scored]

    # ── the state, journaled with the strategy's ─────────────────────────

    def state_dict(self) -> dict[str, Any]:
        """The board as plain JSON, versioned (``BOARD_VERSION``)."""
        return {"version": BOARD_VERSION,
                "notes": [_plain(note) for note in self._notes],
                "strategies": [_plain(strategy) for strategy in self._strategies],
                "candidates": [_plain(entry) for entry in self._candidates],
                "reviews": [_plain(review) for review in self._reviews]}

    @classmethod
    def from_state_dict(cls, data: Any) -> "Board":
        """The board ``state_dict`` wrote. Every entry is added again through the add-only
        operations, so it is checked as a new one is; anything else -- another version,
        a missing or unknown field, a wrong type, an id out of sequence, a reference to an
        entry not on the board -- is refused (``ValueError`` saying what), never repaired."""
        if not isinstance(data, dict):
            raise ValueError(f"board: its state is an object, not {type(data).__name__}")
        if data.get("version") != BOARD_VERSION:
            raise ValueError(f"board: cannot read board state version {data.get('version')!r}; "
                             f"this code reads {BOARD_VERSION}")
        _same_fields(data, ("version", "notes", "strategies", "candidates", "reviews"),
                     "the board state")
        board = cls()
        # Strategies first and reviews last: a candidate may name a strategy and a review
        # a candidate, and each list is in the order its entries were added.
        for row in _rows(data, "strategies", Strategy):
            made = board.add_strategy(title=row["title"], approach=row["approach"],
                                      author=row["author"], rationale=row["rationale"],
                                      supersedes=_optional(row["supersedes"], "supersedes"))
            _same_id(made.id, row["id"], "strategies", "s")
        for row in _rows(data, "candidates", CandidateEntry):
            board.add_candidate(row["id"], author=row["author"], mode=row["mode"],
                                parents=_strings(row["parents"], "a candidate's parents"),
                                strategy=_optional(row["strategy"], "strategy"),
                                rationale=row["rationale"])
        for row in _rows(data, "notes", Note):
            made = board.add_note(kind=row["kind"], title=row["title"], body=row["body"],
                                  author=row["author"])
            _same_id(made.id, row["id"], "notes", "n")
        for row in _rows(data, "reviews", Review):
            made = board.add_review(candidate=row["candidate"], author=row["author"],
                                    diagnosis=row["diagnosis"], keep=row["keep"],
                                    next_steps=_strings(row["next_steps"],
                                                        "a review's next steps"))
            _same_id(made.id, row["id"], "reviews", "r")
        return board

    # ── renderings: what a stage is shown (train scores and feedback only) ──

    def render_notes(self, kinds: Sequence[str] | None = None, *,
                     limit: int = NOTES_CHARS) -> str:
        """The notes (of ``kinds``, or all): a person's steering first -- what they said
        stands above what the team found -- then lessons and migrations -- what the search
        and other boards distilled -- then the rest, each in the order added."""
        notes = sorted((n for n in self._notes if kinds is None or n.kind in kinds),
                       key=lambda n: (n.kind != "steering", n.kind != "lesson",
                                      n.kind != "migration"))
        return _fit([f"- {n.id} [{n.kind}] {_inline(n.title, TITLE_CHARS)}: "
                     f"{_inline(n.body, TEXT_CHARS)}" for n in notes], limit)

    def render_strategies(self, train_scores: Scores, *, taken: Counts,
                          tried: Collection[str], limit: int = STRATEGIES_CHARS) -> str:
        """Each strategy, in the order added, with its status and its builds, as the
        swarm's (``render_strategies``): superseded by a later one, else ``tried`` when
        it is in ``tried`` (the strategies the policy closed, ``policy.tried``), else
        ``open``; and the fresh builds ``taken`` following it (the policy's counts, failed
        and refused ones too) with the best train score of the candidates they landed
        here, or ``no valid candidate`` when none has one."""
        lines = []
        for strategy in self._strategies:
            later = self.superseded_by(strategy.id)
            builds = taken.get(strategy.id, 0)
            scored = [float(train_scores[c.id]) for c in self.builds_of(strategy.id)
                      if _number(train_scores.get(c.id))]
            outcome = ("not built yet" if not builds
                       else f"{builds} build(s), best train score {fmt_score(max(scored))}"
                       if scored else f"{builds} build(s), no valid candidate")
            status = (f"superseded by {later.id}" if later
                      else "tried" if strategy.id in tried else "open")
            lines.append(f"- {strategy.id} [{status}; {outcome}] "
                         f"{_inline(strategy.title, TITLE_CHARS)}: "
                         f"{_inline(strategy.approach, TEXT_CHARS)}")
        return _fit(lines, limit)

    def render_strategy(self, strategy_id: str, *, limit: int = STRATEGY_CHARS) -> str:
        """One strategy whole enough to follow: its title, approach and rationale."""
        strategy = self.strategy(strategy_id)
        if strategy is None:
            raise ValueError(f"board: strategy {strategy_id!r} is not on the board")
        lines = [f"{strategy.id} (by {strategy.author}): {_inline(strategy.title, TITLE_CHARS)}",
                 f"Approach: {_inline(strategy.approach, limit // 2)}"]
        if strategy.rationale:
            lines.append(f"Rationale: {_inline(strategy.rationale, limit // 4)}")
        return _fit(lines, limit)

    def render_leaderboard(self, train_scores: Scores, *, feedback: Feedback | None = None,
                           parent: str | None = None, rows: int = LEADERBOARD_ROWS,
                           limit: int = LEADERBOARD_CHARS) -> str:
        """The ``rows`` best candidates by train score (any lineage), each with how it was
        built and why, and its train feedback when ``feedback`` has it."""
        return _fit([self._line(entry, train_scores, feedback, parent)
                     for entry in self._ranked(train_scores)[:rows]], limit)

    def render_recent(self, train_scores: Scores, *, feedback: Feedback | None = None,
                      parent: str | None = None, rows: int = RECENT_ROWS,
                      limit: int = RECENT_CHARS) -> str:
        """The ``rows`` candidates added last, oldest first, scored or not."""
        recent = self._candidates[-rows:] if rows > 0 else []
        return _fit([self._line(entry, train_scores, feedback, parent) for entry in recent],
                    limit)

    def render_refusals(self, *, rows: int = REFUSAL_ROWS, limit: int = REFUSALS_CHARS) -> str:
        """The ``rows`` refused builds noted last, oldest first: what each changed and why
        the validator refused it."""
        refused = [n for n in self._notes if n.kind == "refusal"]
        latest = refused[-rows:] if rows > 0 else []
        return _fit([f"- {n.id} {_inline(n.title, TITLE_CHARS)}: {_inline(n.body, TEXT_CHARS)}"
                     for n in latest], limit)

    def render_review(self, candidate_id: str, *, limit: int = REVIEW_CHARS) -> str:
        """The latest review of ``candidate_id``: its diagnosis, what to keep and its next
        steps, most promising first."""
        review = self.review_of(candidate_id)
        if review is None:
            return "(no review yet)"
        lines = [f"{review.id} of {review.candidate}, by {review.author}",
                 f"Diagnosis: {_inline(review.diagnosis, TEXT_CHARS)}"]
        if review.keep:
            lines.append(f"Keep: {_inline(review.keep, TEXT_CHARS)}")
        lines += [f"Next step {index}: {_inline(step, LINE_TEXT_CHARS)}"
                  for index, step in enumerate(review.next_steps, 1)]
        return _fit(lines, limit)

    def render_candidate(self, candidate_id: str, train_scores: Scores, *,
                         feedback: Feedback | None = None, limit: int = CANDIDATE_CHARS) -> str:
        """One candidate as a reviewer reads it: its train score beside the board's best,
        how it was built and why, and its train feedback."""
        entry = self._entry(candidate_id)
        best = self.best(train_scores)
        top = fmt_score(train_scores.get(best.id)) if best is not None else "n/a"
        lines = [f"{entry.id}: train score {fmt_score(train_scores.get(entry.id))} (the "
                 f"board's best: {top}); {_built(entry)}"]
        if entry.rationale:
            lines.append(f"Why it was built: {_inline(entry.rationale, TEXT_CHARS)}")
        text = (feedback or {}).get(entry.id) or ""
        lines.append(f"Its train feedback: {_inline(text, limit // 2) if text.strip() else '(none)'}")
        return _fit(lines, limit)

    def research_view(self) -> str:
        """What the research stage reads: the notes already on the board (the findings)."""
        return _view(("Notes already on the board:", self.render_notes(FINDINGS)))

    def strategize_view(self, train_scores: Scores, *, taken: Counts,
                        tried: Collection[str]) -> str:
        """What the strategize stage reads: the notes, the strategies with their status
        and builds (``render_strategies``: ``taken`` and ``tried`` are the policy's), and
        the best candidates by train score."""
        return _view(("Notes:", self.render_notes(FINDINGS)),
                     ("Strategies so far, with how their builds scored on train:",
                      self.render_strategies(train_scores, taken=taken, tried=tried)),
                     ("The best candidates so far, by train score:",
                      self.render_leaderboard(train_scores)))

    def build_view(self, train_scores: Scores, *, parent: str | None = None,
                   strategy: str | None = None, feedback: Feedback | None = None) -> str:
        """What the build stage reads: the notes (the findings), the strategy it follows,
        the parent's latest review and the latest refused builds (each when there is one),
        the best candidates by train score and the latest builds; ``parent`` is marked
        where it is listed."""
        sections: list[tuple[str, str]] = []
        if any(n.kind in FINDINGS for n in self._notes):
            sections.append(("Notes:", self.render_notes(FINDINGS)))
        if strategy is not None:
            sections.append(("The strategy to follow:", self.render_strategy(strategy)))
        if parent is not None and self.review_of(parent) is not None:
            sections.append(("The latest review of the parent:", self.render_review(parent)))
        if any(n.kind == "refusal" for n in self._notes):
            sections.append(("Builds the validator refused, the latest last (each made no "
                             "candidate):", self.render_refusals()))
        sections += [("The best candidates so far, by train score:",
                      self.render_leaderboard(train_scores, feedback=feedback, parent=parent)),
                     ("The latest builds, oldest first:",
                      self.render_recent(train_scores, feedback=feedback, parent=parent))]
        return _view(*sections)

    def review_view(self, candidate_id: str, train_scores: Scores, *,
                    feedback: Feedback | None = None) -> str:
        """What the review stage reads: the candidate and its latest review, if any."""
        sections = [("The candidate to review:",
                     self.render_candidate(candidate_id, train_scores, feedback=feedback))]
        if self.review_of(candidate_id) is not None:
            sections.append(("Its latest review:", self.render_review(candidate_id)))
        return _view(*sections)

    def _line(self, entry: CandidateEntry, train_scores: Scores, feedback: Feedback | None,
              parent: str | None) -> str:
        mark = " (this build's parent)" if entry.id == parent else ""
        line = f"- {entry.id}{mark}: train {fmt_score(train_scores.get(entry.id))}, {_built(entry)}"
        if entry.rationale:
            line += f"; why: {_inline(entry.rationale, LINE_TEXT_CHARS)}"
        text = (feedback or {}).get(entry.id) or ""
        if text.strip():
            line += f"; train feedback: {_inline(text, LINE_TEXT_CHARS)}"
        return line


# ── helpers ───────────────────────────────────────────────────────────────


def _built(entry: CandidateEntry) -> str:
    """How a candidate was built, said in a phrase."""
    how = "the seed" if entry.mode == "seed" else f"{entry.mode} by {entry.author}"
    if entry.parents:
        how += " from " + ", ".join(entry.parents)
    if entry.strategy:
        how += f" on strategy {entry.strategy}"
    return how


def _inline(text: str, limit: int) -> str:
    """A text in one of a rendering's lines, cut to ``limit`` (``clip``) and quoted
    (``quoted``: on lines of its own, fenced, when it has several)."""
    return quoted(clip(text, limit))


def _fit(lines: Sequence[str], limit: int) -> str:
    """``lines`` joined, as many whole ones as fit ``limit`` with a last line saying how
    many more were left out; ``NONE_YET`` when there are none."""
    if not lines:
        return NONE_YET
    shown: list[str] = []
    used = 0
    for index, line in enumerate(lines):
        left = len(lines) - index - 1
        cost = len(line) + (1 if shown else 0)
        # Room is kept for the line saying what is left out, should the next not fit.
        reserve = len(_more(left, limit)) + 1 if left else 0
        if used + cost + reserve > limit:
            break
        shown.append(line)
        used += cost
    if len(shown) < len(lines):
        shown.append(_more(len(lines) - len(shown), limit))
    return "\n".join(shown)


def _more(count: int, limit: int) -> str:
    return f"- ... and {count} more, left out to keep this list under {limit:,} characters"


def _view(*sections: tuple[str, str]) -> str:
    return "\n\n".join(f"{heading}\n{body}" for heading, body in sections)


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _text(value: Any, what: str, *, empty: bool = False) -> str:
    """``value`` when it is a text (a non-blank one unless ``empty``); else ``ValueError``."""
    if not isinstance(value, str):
        raise ValueError(f"board: {what} is a text, not {type(value).__name__}")
    if not empty and not value.strip():
        raise ValueError(f"board: {what} is blank")
    return value


def _plain(entry: Any) -> dict[str, Any]:
    """An entry as JSON: its fields, a tuple as a list."""
    return {f.name: list(value) if isinstance(value := getattr(entry, f.name), tuple) else value
            for f in fields(entry)}


def _same_fields(row: Mapping[str, Any], expected: Sequence[str], what: str) -> None:
    missing = [key for key in expected if key not in row]
    unknown = sorted(str(key) for key in row if key not in expected)
    if missing or unknown:
        raise ValueError(f"board: {what} has fields {sorted(map(str, row))}; it has exactly "
                         f"{list(expected)}" + (f" (missing {missing})" if missing else "")
                         + (f" (unknown {unknown})" if unknown else ""))


def _rows(data: Mapping[str, Any], key: str, kind: type) -> list[dict[str, Any]]:
    """The entries under ``key``: a list of objects, each with exactly ``kind``'s fields."""
    rows = data[key]
    if not isinstance(rows, list):
        raise ValueError(f"board: its {key} are a list, not {type(rows).__name__}")
    names = [f.name for f in fields(kind)]
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"board: {key}[{index}] is an object, not {type(row).__name__}")
        _same_fields(row, names, f"{key}[{index}]")
    return rows


def _same_id(made: str, stored: Any, key: str, prefix: str) -> None:
    if stored != made:
        raise ValueError(f"board: {key} entry {made} is stored as {stored!r}; the board "
                         f"numbers its {key} {prefix}1, {prefix}2, ... in the order added")


def _strings(value: Any, what: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"board: {what} are a list of texts, not {value!r}")
    return value


def _optional(value: Any, what: str) -> str | None:
    if value is not None and not isinstance(value, str):
        raise ValueError(f"board: {what} is an id or null, not {value!r}")
    return value
