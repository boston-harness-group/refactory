"""The team's board (``refactory_packages/team/board.py``).

Add-only, with deterministic ids; a save/load round trip through its versioned state, and
a load that refuses malformed data rather than repairing it; no score or feedback stored
(the run holds those); renderings that show only the train scores and feedback they are
given, each within its character bound, and each strategy's builds taken and status as
the policy counts them; and the board as it was at a mark, which renders as it did then.
Each test fails when the behaviour it names is reverted.
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
import json
from typing import Any

import pytest

from refactory_packages.team.board import (
    BUILD_VIEW_CHARS, CANDIDATE_CHARS, FINDINGS, LEADERBOARD_CHARS, NONE_YET, NOTES_CHARS,
    RECENT_CHARS, REFUSAL_ROWS, REFUSALS_CHARS, RESEARCH_VIEW_CHARS, REVIEW_CHARS,
    REVIEW_VIEW_CHARS, STRATEGIES_CHARS, STRATEGIZE_VIEW_CHARS, STRATEGY_CHARS, Board,
    CandidateEntry,
)
from refactory_packages.team.policy import tried

SEED, A, B, C, D = "seed00000000", "aaaa00000001", "bbbb00000002", "cccc00000003", "dddd00000004"


def _board() -> Board:
    """A board with every kind of entry: the seed, two lineages, a crossover, a superseded
    strategy, notes and two reviews of one candidate."""
    board = Board()
    board.add_note(kind="research", title="Known bound", body="The best known is 0.9.",
                   author="researcher-1")
    board.add_note(kind="lesson", title="Say the label", body="Items fail without it.",
                   author="consolidator")
    first = board.add_strategy(title="Spell it out", approach="List each category.",
                               rationale="Graders read labels.", author="strategist-1")
    board.add_strategy(title="Spell it out, briefly", approach="One line per category.",
                       author="strategist-1", supersedes=first.id)
    board.add_candidate(SEED, author="seed", mode="seed")
    board.add_candidate(A, author="builder-1", mode="refine", parents=[SEED], rationale="add A")
    board.add_candidate(B, author="builder-2", mode="fresh", parents=[SEED], strategy="s2",
                        rationale="a new line")
    board.add_candidate(C, author="builder-1", mode="crossover", parents=[A, B],
                        rationale="both halves")
    board.add_review(candidate=A, author="reviewer-1", diagnosis="Misses B items.",
                     keep="The A rule.", next_steps=["Add a B rule."])
    board.add_review(candidate=A, author="reviewer-2", diagnosis="Still misses B items.",
                     next_steps=["Say BETA for B.", "Keep ALPHA for A."])
    return board


TRAIN = {SEED: 0.0, A: 0.5, B: 0.25, C: 0.75}
#: The fresh builds taken per strategy, as the policy counts them: B's on s2.
TAKEN = {"s2": 1}


def _views(board: Board, train: dict[str, Any], feedback: dict[str, str] | None = None
           ) -> dict[str, str]:
    return {"research": board.research_view(),
            "strategize": board.strategize_view(train, taken=TAKEN, tried=()),
            "build": board.build_view(train, parent=A, strategy="s2", feedback=feedback),
            "review": board.review_view(A, train, feedback=feedback)}


# ── the state: a round trip, and a load that refuses ───────────────────────


def test_the_board_at_a_mark_is_the_board_as_it_was_then_and_renders_the_same():
    """A scheduler rebuilds a task's request from the board it was chosen on: the board
    ``until`` a mark taken then renders exactly as the board did, whatever was added
    since; the board itself is unchanged."""
    board = Board()
    board.add_note(kind="research", title="Known bound", body="0.9.", author="researcher-1")
    board.add_strategy(title="Spell it out", approach="List each.", author="strategist-1")
    board.add_strategy(title="Briefly", approach="One line each.", author="strategist-1")
    board.add_candidate(SEED, author="seed", mode="seed")
    board.add_candidate(A, author="builder-1", mode="refine", parents=[SEED])
    mark = board.snapshot()
    then = _views(board, TRAIN)
    whole = _board()
    for kind in ("notes", "strategies", "candidates", "reviews"):
        assert getattr(whole.until(whole.snapshot()), kind) == getattr(whole, kind)
    board.add_review(candidate=A, author="reviewer-1", diagnosis="Misses B.")
    board.add_candidate(B, author="builder-2", mode="fresh", strategy="s1")
    board.add_note(kind="refusal", title="Refused", body="Too long.", author="builder-1")
    at = board.until(mark)
    assert _views(at, TRAIN) == then
    assert at.snapshot() == mark and at.get(B) is None and at.lineage(A) == SEED
    assert board.snapshot() == {"notes": 2, "strategies": 2, "candidates": 3, "reviews": 1}
    for bad in [{**mark, "notes": 3}, {**mark, "reviews": -1}, {"notes": 1}, None,
                {**mark, "candidates": True}]:
        with pytest.raises(ValueError, match="board: a mark is a count of each"):
            board.until(bad)


def test_a_board_saved_and_loaded_is_the_same_board():
    board = _board()
    state = json.loads(json.dumps(board.state_dict()))  # as the journal holds it
    loaded = Board.from_state_dict(state)
    assert loaded.state_dict() == board.state_dict() == state
    assert (loaded.notes, loaded.strategies, loaded.candidates, loaded.reviews) == (
        board.notes, board.strategies, board.candidates, board.reviews)
    feedback = {A: "a category B item: say BETA"}
    assert _views(loaded, TRAIN, feedback) == _views(board, TRAIN, feedback)
    # The loaded board goes on numbering where the saved one stopped.
    assert loaded.add_note(kind="state", title="t", body="b", author="x").id == "n3"
    assert loaded.add_review(candidate=C, author="x", diagnosis="d").id == "r3"


def _mutated(path: tuple[Any, ...], value: Any = None, *, delete: bool = False) -> dict[str, Any]:
    state = copy.deepcopy(_board().state_dict())
    target = state
    for key in path[:-1]:
        target = target[key]
    if delete:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return state


@pytest.mark.parametrize(("state", "says"), [
    ("not a dict", "its state is an object"),
    (_mutated(("version",), 2), "cannot read board state version 2"),
    (_mutated(("version",), delete=True), "cannot read board state version None"),
    (_mutated(("reviews",), delete=True), "missing ['reviews']"),
    (_mutated(("scores",), {A: 0.5}), "unknown ['scores']"),
    (_mutated(("notes",), {}), "its notes are a list"),
    (_mutated(("candidates", 1, "score"), 0.5), "unknown ['score']"),
    (_mutated(("candidates", 1, "rationale"), delete=True), "missing ['rationale']"),
    (_mutated(("candidates", 1, "parents"), SEED), "a candidate's parents are a list"),
    (_mutated(("candidates", 1, "parents"), ["ffff00000000"]), "are not on the board"),
    (_mutated(("candidates", 1, "id"), SEED), f"candidate {SEED} is already on the board"),
    (_mutated(("candidates", 1, "mode"), "mutate"), "a build mode is one of"),
    (_mutated(("candidates", 2, "strategy"), "s9"), "strategy 's9' is not on the board"),
    (_mutated(("candidates", 2, "strategy"), 2), "strategy is an id or null"),
    (_mutated(("candidates", 0, "author"), ""), "a candidate's author is blank"),
    (_mutated(("notes", 1, "id"), "n7"), "numbers its notes n1, n2"),
    (_mutated(("notes", 0, "kind"), "rumour"), "a note's kind is one of"),
    (_mutated(("strategies", 1, "supersedes"), "s5"), "'s5', is not on the board"),
    (_mutated(("reviews", 0, "candidate"), "ffff00000000"), "is not on the board"),
    (_mutated(("reviews", 1, "next_steps"), "Say BETA."), "next steps are a list of texts"),
    (_mutated(("reviews", 1, "id"), "r1"), "numbers its reviews r1, r2"),
])
def test_a_load_refuses_a_malformed_state_and_says_what_is_wrong(state, says):
    with pytest.raises(ValueError, match="board: ") as caught:
        Board.from_state_dict(state)
    assert says in str(caught.value)


def test_the_board_stores_no_score_and_no_feedback():
    """A candidate entry is the run's id and what only the board knows; scores and
    feedback stay the run's (the journal is the only durable state)."""
    assert [f.name for f in dataclasses.fields(CandidateEntry)] == [
        "id", "author", "mode", "parents", "strategy", "rationale"]
    text = json.dumps(_board().state_dict())
    for word in ("score", "feedback", "val", "test"):
        assert f'"{word}' not in text, word


# ── add-only, with deterministic ids ───────────────────────────────────────


def test_ids_are_counters_in_the_order_added_and_two_boards_built_alike_agree():
    board = _board()
    assert [n.id for n in board.notes] == ["n1", "n2"]
    assert [s.id for s in board.strategies] == ["s1", "s2"]
    assert [r.id for r in board.reviews] == ["r1", "r2"]
    assert [c.id for c in board.candidates] == [SEED, A, B, C], "the run's candidate ids"
    assert _board().state_dict() == board.state_dict()


def test_the_board_is_add_only():
    board = _board()
    for name in ("notes", "strategies", "candidates", "reviews"):
        with pytest.raises(AttributeError):
            getattr(board, name).append(None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        board.candidates[1].rationale = "rewritten"  # type: ignore[misc]
    public = {name for name, _ in inspect.getmembers(Board, inspect.isfunction)
              if not name.startswith("_")}
    assert not {name for name in public if name.startswith(("remove", "delete", "update", "set",
                                                            "replace", "pop", "clear"))}
    with pytest.raises(ValueError, match=f"candidate {A} is already on the board, which is "
                                         "add-only"):
        board.add_candidate(A, author="builder-9", mode="refine", parents=[SEED])
    assert board.get(A).author == "builder-1", "a duplicate is refused, never merged"
    with pytest.raises(ValueError, match=f"it holds the seed {SEED} already"):
        board.add_candidate(D, author="seed", mode="seed")


@pytest.mark.parametrize(("kwargs", "says"), [
    ({"mode": "refine", "parents": []}, "a refine build has 1 parents; candidate"),
    ({"mode": "refine", "parents": [SEED, A]}, "a refine build has 1 parents"),
    ({"mode": "crossover", "parents": [A]}, "a crossover build has 2 or more parents"),
    ({"mode": "fresh", "parents": [SEED, A]}, "a fresh build has 0 to 1 parents"),
    ({"mode": "seed", "parents": [SEED]}, "a seed build has 0 parents"),
    ({"mode": "crossover", "parents": [A, A]}, "names a parent twice"),
    ({"mode": "refine", "parents": ["ffff00000000"]}, "are not on the board"),
    ({"mode": "refine", "parents": [A], "strategy": "s9"}, "strategy 's9' is not on the board"),
    ({"mode": "refine", "parents": [A], "author": " "}, "a candidate's author is blank"),
    ({"mode": "refine", "parents": [A], "rationale": None}, "a candidate's rationale is a text"),
])
def test_a_candidate_whose_references_do_not_hold_is_refused(kwargs, says):
    board = _board()
    with pytest.raises(ValueError, match="board: ") as caught:
        board.add_candidate(D, **{"author": "builder-1", **kwargs})
    assert says in str(caught.value)
    assert board.get(D) is None


def test_notes_strategies_and_reviews_are_checked_as_they_are_added():
    board = _board()
    with pytest.raises(ValueError, match="a note's kind is one of steering, research, lesson"):
        board.add_note(kind="rumour", title="t", body="b", author="x")
    with pytest.raises(ValueError, match="a note's body is blank"):
        board.add_note(kind="research", title="t", body="", author="x")
    with pytest.raises(ValueError, match="the strategy it supersedes, 's7', is not on the board"):
        board.add_strategy(title="t", approach="a", author="x", supersedes="s7")
    with pytest.raises(ValueError, match="the reviewed candidate 'ffff' is not on the board"):
        board.add_review(candidate="ffff", author="x", diagnosis="d")
    with pytest.raises(ValueError, match="next steps are a list of texts, not one text"):
        board.add_review(candidate=A, author="x", diagnosis="d", next_steps="do it")
    assert board.snapshot() == {"notes": 2, "strategies": 2, "candidates": 4, "reviews": 2}


# ── queries ────────────────────────────────────────────────────────────────


def test_selection_ranks_on_the_scores_it_is_given_one_elite_per_lineage():
    board = _board()
    assert [board.lineage(c) for c in (SEED, A, B, C)] == [SEED, SEED, B, SEED]
    val = {SEED: 0.1, A: 0.6, B: 0.6, C: 0.4}
    assert board.best(val).id == A, "a tie goes to the earliest added"
    assert board.best(TRAIN).id == C
    assert [e.id for e in board.elites(val, 3)] == [A, B], "C is A's lineage, the seed too"
    assert [e.id for e in board.elites(TRAIN, 1)] == [C]
    assert board.best({A: None, B: "high", C: True}) is None, "only numbers rank"
    assert board.elites({}, 2) == []


def test_reviews_and_strategies_are_read_from_the_entries_added():
    board = _board()
    assert board.review_of(A).id == "r2", "the latest review"
    assert board.review_of(B) is None
    assert board.superseded_by("s1").id == "s2"
    assert [s.id for s in board.open_strategies()] == ["s2"], (
        "not superseded: the policy closes one on its fresh builds taken, not those landed here")
    assert [c.id for c in board.builds_of("s2")] == [B]
    assert board.seed().id == SEED


# ── renderings: train only, bounded ────────────────────────────────────────


def test_the_renderings_show_the_board_and_the_train_scores_they_are_given():
    board = _board()
    feedback = {A: "a category B item: say BETA", C: "all items pass"}
    views = _views(board, TRAIN, feedback)
    build = views["build"]
    # The leaderboard by train score, the parent marked; the latest builds oldest first.
    leaders = build.split("by train score:\n", 1)[1].split("\n\n", 1)[0].splitlines()
    assert [line.split(":")[0] for line in leaders] == [
        f"- {C}", f"- {A} (this build's parent)", f"- {B}", f"- {SEED}"]
    assert f"- {C}: train 0.75, crossover by builder-1 from {A}, {B}; why: both halves; " \
           "train feedback: all items pass" in build
    assert f"- {SEED}: train 0, the seed" in build
    recent = build.split("oldest first:\n", 1)[1].splitlines()
    assert [line.split(":")[0].split(" ")[1] for line in recent] == [SEED, A, B, C]
    assert "s2 (by strategist-1): Spell it out, briefly" in build
    assert "r2 of " + A in build and "Next step 2: Keep ALPHA for A." in build
    assert "[lesson] Say the label" in build.split("[research]")[0], "lessons come first"
    assert "- s1 [superseded by s2; not built yet] Spell it out" in views["strategize"]
    assert "- s2 [open; 1 build(s), best train score 0.25]" in views["strategize"]
    assert f"{A}: train score 0.5 (the board's best: 0.75)" in views["review"]
    assert "Its train feedback: a category B item: say BETA" in views["review"]
    assert "n1 [research] Known bound: The best known is 0.9." in views["research"]
    # Scores change with what the caller passes, and nothing else.
    other = _views(board, {**TRAIN, A: 0.125})
    assert "train 0.125" in other["build"] and "train 0.5," not in other["build"]


def test_a_strategy_shows_its_builds_taken_and_is_tried_once_the_policy_closed_it():
    """As the swarm's: a strategy is superseded, else ``tried`` when the policy closed it,
    else open; its outcome is the fresh builds taken following it (the policy's counts),
    with the best train score of the candidates they landed, or no valid candidate. s1's
    two fresh builds failed, landing nothing: it is tried, not open and not built yet."""
    board = Board()
    board.add_candidate(SEED, author="seed", mode="seed")
    for title in ("Spell it out", "Briefly", "Rules"):
        board.add_strategy(title=title, approach="A.", author="strategist-1")
    board.add_strategy(title="Rules, again", approach="A.", author="strategist-1",
                       supersedes="s3")
    board.add_candidate(A, author="builder-1", mode="fresh", parents=[SEED], strategy="s2")
    board.add_candidate(B, author="builder-2", mode="fresh", parents=[SEED], strategy="s3")
    taken = {"s1": 2, "s2": 1, "s3": 2}
    train = {SEED: 0.0, A: 0.25, B: None}
    lines = board.render_strategies(train, taken=taken, tried=tried(taken)).splitlines()
    assert [line.split(": ")[0] for line in lines] == [
        "- s1 [tried; 2 build(s), no valid candidate] Spell it out",
        "- s2 [open; 1 build(s), best train score 0.25] Briefly",
        "- s3 [superseded by s4; 2 build(s), no valid candidate] Rules",
        "- s4 [open; not built yet] Rules, again"]
    view = board.strategize_view(train, taken=taken, tried=tried(taken))
    assert "\n".join(lines) in view and "[open; not built yet] Spell it out" not in view
    assert "- s1 [open; 2 build(s)" in board.render_strategies(train, taken=taken, tried=()), (
        "tried is the policy's to say, not the board's")


def test_no_rendering_takes_anything_but_train_scores_and_train_feedback():
    """What a stage is shown can carry only the scores and feedback its caller passes as
    train ones (V17): no rendering takes another score, and the board holds none."""
    allowed = {"self", "train_scores", "feedback", "parent", "strategy", "candidate_id",
               "strategy_id", "kinds", "rows", "limit",
               # The policy's counts of the builds taken and the strategies it closed: no
               # score.
               "taken", "tried"}
    renderings = [name for name in dir(Board) if name.startswith("render_")
                  or name.endswith("_view")]
    assert len(renderings) == 12
    for name in renderings:
        params = set(inspect.signature(getattr(Board, name)).parameters)
        assert params <= allowed, (name, params - allowed)


def test_a_refused_build_is_a_note_only_the_build_view_shows_the_latest_last():
    """A refusal note is shown to the builds, apart from the findings and the latest
    ``REFUSAL_ROWS`` last; research and strategize see the findings only."""
    board = _board()
    for index in range(1, REFUSAL_ROWS + 2):
        board.add_note(kind="refusal", title=f"fresh build from {SEED} (task {index})",
                       body=f"Changed instruction. Refused: E-reason {index}", author="builder-1")
    views = _views(board, TRAIN)
    refused = views["build"].split("Builds the validator refused, the latest last (each made "
                                   "no candidate):\n", 1)[1].split("\n\n", 1)[0].splitlines()
    assert [line.split(" ")[1] for line in refused] == ["n4", "n5", "n6"]
    assert refused[-1] == (f"- n6 fresh build from {SEED} (task 4): Changed instruction. "
                           "Refused: E-reason 4")
    notes = views["build"].split("Notes:\n", 1)[1].split("\n\n", 1)[0]
    assert "refusal" not in notes and "E-reason" not in notes
    assert "E-reason" not in views["research"] + views["strategize"] + views["review"]
    assert "[refusal]" in board.render_notes(), "all kinds, when asked for all"
    assert "validator refused" not in _views(_board(), TRAIN)["build"], "none: no section"


def test_a_person_s_steering_note_is_a_finding_every_stage_sees_first():
    """A steering note (what a person said to the run while the team worked) is one of the
    findings research, strategize and the builds see, listed above every other note."""
    board = _board()
    board.add_note(kind="steering", title="A person's correction",
                   body="Keep the command line as it is.", author="person")
    notes = board.render_notes(FINDINGS).splitlines()
    assert notes[0].startswith("- n3 [steering] A person's correction: Keep the command"), notes
    views = _views(board, TRAIN)
    for stage in ("research", "strategize", "build"):
        assert "Keep the command line as it is." in views[stage], stage


def test_an_empty_board_renders_as_empty():
    board = Board()
    assert board.render_notes() == board.render_strategies({}, taken={}, tried=()) == NONE_YET
    assert board.render_leaderboard({}) == board.render_recent({}) == NONE_YET
    assert board.build_view({}) == ("The best candidates so far, by train score:\n"
                                    f"{NONE_YET}\n\nThe latest builds, oldest first:\n{NONE_YET}")


def test_every_rendering_stays_within_its_bound_and_says_what_it_left_out():
    board = Board()
    long = "word " * 2000
    board.add_candidate(SEED, author="seed", mode="seed")
    for index in range(60):
        board.add_note(kind=("research", "lesson")[index % 2], title=long, body=long, author="x")
        board.add_strategy(title=long, approach=long, rationale=long, author="x")
    ids = [f"{index:012x}" for index in range(1, 200)]
    for index, cid in enumerate(ids):
        board.add_candidate(cid, author="builder-1", mode="refine", parents=[SEED],
                            strategy="s1", rationale=long)
        board.add_review(candidate=cid, author="x", diagnosis=long, keep=long,
                         next_steps=[long] * 8)
        board.add_note(kind="refusal", title=long, body=long, author="builder-1")
    train = {cid: index / 200 for index, cid in enumerate(ids)}
    feedback = {cid: long for cid in ids}
    bounded = {
        "notes": (board.render_notes(), NOTES_CHARS),
        "strategies": (board.render_strategies(train, taken={"s1": 199}, tried={"s1"}),
                       STRATEGIES_CHARS),
        "strategy": (board.render_strategy("s1"), STRATEGY_CHARS),
        "leaderboard": (board.render_leaderboard(train, feedback=feedback, rows=200),
                        LEADERBOARD_CHARS),
        "recent": (board.render_recent(train, feedback=feedback, rows=200), RECENT_CHARS),
        "review": (board.render_review(ids[0]), REVIEW_CHARS),
        "refusals": (board.render_refusals(rows=200), REFUSALS_CHARS),
        "candidate": (board.render_candidate(ids[0], train, feedback=feedback), CANDIDATE_CHARS),
        "research view": (board.research_view(), RESEARCH_VIEW_CHARS),
        "strategize view": (board.strategize_view(train, taken={"s1": 199}, tried={"s1"}),
                            STRATEGIZE_VIEW_CHARS),
        "build view": (board.build_view(train, parent=ids[0], strategy="s1", feedback=feedback),
                       BUILD_VIEW_CHARS),
        "review view": (board.review_view(ids[0], train, feedback=feedback), REVIEW_VIEW_CHARS),
    }
    for name, (text, bound) in bounded.items():
        assert 0 < len(text) <= bound, (name, len(text), bound)
    for name in ("notes", "strategies", "leaderboard", "recent", "review", "refusals"):
        assert "more, left out to keep this list under" in bounded[name][0], name
    assert "chars omitted" in bounded["candidate"][0], "a long text is clipped"
    # A small board shows whole: nothing is said to be left out.
    assert "left out" not in "".join(_views(_board(), TRAIN).values())
