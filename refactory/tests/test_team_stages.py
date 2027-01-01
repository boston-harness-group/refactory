"""The team's research, strategize and review calls, and its frame and assess calls
(``refactory_packages/team/stages.py``).

Each request shows the open knobs (description, kind, value byte-exact), the train
evidence it is given and the board's view for its stage, and ends with the JSON object it
wants; on the islands layout it also shows the island's angle of attack, and a flat
team's shows none. Each reader takes the reply's last object with its keys, keeps what the
board (or the island, or the policy) accepts, and refuses anything else with a
``ValueError`` saying what is wrong. Each test fails when the behaviour it names is
reverted.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from refactory_packages.team import build, stages
from refactory_packages.team.board import Board
from refactory_packages.team.problem import ITEMS_SHOWN

SEED, CHILD = "seed00000000", "aaaa00000001"
PROMPT = "Solve the item.\n```\nThink first.\n```"
CODE = "def solve(item):\n    return 'ALPHA'\n"
STATE = {"knobs": {
    "instruction": {"value": PROMPT, "spec": {"kind": "str", "description": "what to do"}},
    "solver": {"value": CODE, "spec": {"kind": "code"}},
    "temperature": {"value": 0.2, "spec": {"kind": "float"}},
}}
KNOBS = ["instruction", "solver"]
RECORDS = [{"id": "t1", "score": 1.0},
           {"id": "t2", "score": 0.0, "fail_reason": "the instruction must say BETA"},
           {"id": "t3", "score": 0.0, "error_text": "solver raised KeyError"}]


def _board() -> Board:
    board = Board()
    board.add_note(kind="research", title="Labels", body="Graders read the label.",
                   author="researcher-1")
    board.add_strategy(title="Spell it out", approach="List each category.",
                       rationale="Graders read labels.", author="strategist-1")
    board.add_candidate(SEED, author="seed", mode="seed")
    board.add_candidate(CHILD, author="builder-1", mode="refine", parents=[SEED],
                        strategy="s1", rationale="say ALPHA")
    board.add_review(candidate=CHILD, author="reviewer-1", diagnosis="Misses B items.",
                     keep="The A rule.", next_steps=["Add a B rule."])
    return board


TRAIN = {SEED: 0.0, CHILD: 1 / 3}


def _shows_the_settings(request: str) -> None:
    """Every open knob with its description and kind, its value byte-exact; never a knob
    the team does not write."""
    assert "The pipeline's setting `instruction` (what to do) is text. Its value now:" in request
    assert f"````\n{PROMPT}\n````" in request, "a value with a fence in it stays byte-exact"
    assert "The pipeline's setting `solver` is Python code. Its value now:" in request
    assert f"```\n{CODE}\n```" in request
    assert "temperature" not in request


# ── the requests ───────────────────────────────────────────────────────────


def test_the_research_request_shows_the_settings_the_train_results_and_the_notes():
    request = stages.research_request(STATE, KNOBS, RECORDS, _board().research_view())
    assert request.startswith("TASK: RESEARCH\n")
    _shows_the_settings(request)
    assert ("The pipeline's results on the training items it last ran (3 items, mean score "
            "0.3333):") in request
    assert "- t1: score 1\n- t2: score 0: the instruction must say BETA\n" in request
    assert "- t3: score 0: solver raised KeyError" in request
    assert "Notes already on the board:\n- n1 [research] Labels: Graders read the label." in request
    assert "Write 3-6 new notes" in request and "Do not repeat the notes" in request
    assert request.endswith('{"notes": [{"title": "<a short title>", "body": "<the note>"}, ...]}')
    empty = stages.research_request(STATE, KNOBS, [], Board().research_view())
    assert "The pipeline has no training results yet." in empty
    assert "Notes already on the board:\n(none yet)" in empty


def test_the_research_request_shows_a_bounded_number_of_train_items():
    records = [{"id": f"t{i}", "score": 1.0} for i in range(ITEMS_SHOWN + 3)]
    request = stages.research_request(STATE, KNOBS, records, Board().research_view())
    assert f"- t{ITEMS_SHOWN - 1}: score 1" in request and f"- t{ITEMS_SHOWN}:" not in request
    assert "- and 3 more items" in request


def test_the_strategize_request_shows_the_settings_and_the_strategies_with_their_outcomes():
    request = stages.strategize_request(STATE, KNOBS, _board().strategize_view(
        TRAIN, taken={"s1": 1}, tried=()))
    assert request.startswith("TASK: STRATEGIZE\n")
    _shows_the_settings(request)
    assert "Notes:\n- n1 [research] Labels" in request
    assert ("- s1 [open; 1 build(s), best train score 0.3333] Spell it out: List each "
            "category.") in request
    assert f"- {CHILD}: train 0.3333, refine by builder-1 from {SEED} on strategy s1" in request
    assert "Propose ONE new strategy" in request and "meaningfully different" in request
    assert request.endswith('"differs_from": "<how it is new>"}')


def test_the_review_request_shows_the_candidate_its_train_feedback_and_its_latest_review():
    board = _board()
    view = board.review_view(CHILD, TRAIN, feedback={CHILD: stages.feedback(RECORDS)})
    request = stages.review_request(STATE, KNOBS, view)
    assert request.startswith("TASK: REVIEW\n")
    _shows_the_settings(request)
    assert (f"{CHILD}: train score 0.3333 (the board's best: 0.3333); refine by builder-1 "
            f"from {SEED} on strategy s1") in request
    assert "Why it was built: say ALPHA" in request
    assert "- t2: score 0: the instruction must say BETA" in request, "its train feedback"
    assert "Its latest review:\nr1 of " + CHILD in request and "Next step 1: Add a B rule." in request
    assert "Review it as a demanding expert." in request
    assert request.endswith('"next_steps": ["<a change>", ...]}')


def test_every_stage_call_has_the_team_system_prompt():
    assert "one agent in a team" in stages.SYSTEM and "one JSON object" in stages.SYSTEM
    assert "island" not in stages.SYSTEM, "no islands yet"


# ── the readers ────────────────────────────────────────────────────────────


def test_a_research_reply_gives_its_notes_and_keeps_the_first_six():
    notes = [{"title": f"Note {i}", "body": f"Body {i}."} for i in range(1, 9)]
    reply = ('A draft: {"notes": [{"title": "draft", "body": "draft"}]}\nThe answer:\n```json\n'
             + json.dumps({"notes": notes}) + "\n```")
    assert stages.read_research(reply) == notes[:stages.NOTES_KEPT]
    # Past the kept ones, a note is not read at all.
    tail = json.dumps({"notes": notes[:stages.NOTES_KEPT] + ["not a note"]})
    assert len(stages.read_research(tail)) == stages.NOTES_KEPT


def test_a_strategize_reply_gives_its_strategy_with_empty_optional_fields():
    full = {"title": "Spell it out", "approach": "List each category.",
            "rationale": "Graders read labels.", "differs_from": "No strategy names labels."}
    assert stages.read_strategy(json.dumps(full)) == full
    bare = stages.read_strategy(json.dumps({"title": "T", "approach": "A."}))
    assert bare == {"title": "T", "approach": "A.", "rationale": "", "differs_from": ""}


def test_a_review_reply_gives_its_review_and_keeps_the_first_five_steps():
    steps = [f"Step {i}." for i in range(1, 8)]
    review = stages.read_review(json.dumps({"diagnosis": "Misses B.", "keep": "The A rule.",
                                            "next_steps": steps}))
    assert review == {"diagnosis": "Misses B.", "keep": "The A rule.",
                      "next_steps": steps[:stages.STEPS_KEPT]}
    assert stages.read_review(json.dumps({"diagnosis": "D.", "next_steps": []})) == {
        "diagnosis": "D.", "keep": "", "next_steps": []}


def test_what_a_reader_gives_the_board_accepts_as_it_is():
    board = Board()
    board.add_candidate(SEED, author="seed", mode="seed")
    for note in stages.read_research(json.dumps({"notes": [{"title": "T", "body": "B."}]})):
        board.add_note(kind="research", author="researcher-1", **note)
    strategy = stages.read_strategy(json.dumps({"title": "T", "approach": "A."}))
    board.add_strategy(title=strategy["title"], approach=strategy["approach"],
                       rationale=strategy["rationale"], author="strategist-1")
    board.add_review(candidate=SEED, author="reviewer-1", **stages.read_review(
        json.dumps({"diagnosis": "D.", "next_steps": ["S."]})))
    assert board.snapshot() == {"notes": 1, "strategies": 1, "candidates": 1, "reviews": 1}


def test_each_request_shows_the_islands_angle_and_a_flat_teams_none():
    angle = "Rules first: one rule per label."
    board = _board()
    requests = {
        "research": lambda f: stages.research_request(STATE, KNOBS, RECORDS,
                                                      board.research_view(), framing=f),
        "strategize": lambda f: stages.strategize_request(
            STATE, KNOBS, board.strategize_view(TRAIN, taken={"s1": 1}, tried=()), framing=f),
        "review": lambda f: stages.review_request(STATE, KNOBS, board.review_view(CHILD, TRAIN),
                                                  framing=f),
        "build": lambda f: build.request("refine", STATE, {"instruction": "instruction.txt"},
                                         [build.Parent(CHILD, 1 / 3, RECORDS)], "", framing=f),
    }
    line = (f"Your island's angle of attack (the team works in islands, each on its own angle; "
            f"stay within yours): {angle}")
    for stage, make in requests.items():
        flat, framed = make(""), make(angle)
        assert "angle of attack" not in flat, stage
        head, _blank, body = flat.partition("\n\n")
        assert head.startswith("TASK: ") and framed == f"{head}\n\n{line}\n\n{body}", stage


def test_a_build_request_names_the_tasks_files_in_its_folder_and_a_plain_one_none():
    parents = [build.Parent(CHILD, 1 / 3, RECORDS)]
    plain = build.request("refine", STATE, {"instruction": "instruction.txt"}, parents, "")
    named = build.request("refine", STATE, {"instruction": "instruction.txt"}, parents, "",
                          task_files=["j1.txt", "vm.py"])
    line = ("`task_files/` holds the task's own files, read only (material to read, not "
            "settings): `j1.txt`, `vm.py`.")
    assert "task_files" not in plain and line in named
    assert named.replace(line + "\n", "", 1) == plain


def test_the_frame_and_assess_requests_show_the_settings_and_the_seeds_results():
    frame = stages.frame_request(STATE, KNOBS, RECORDS, 3)
    assess = stages.assess_request(STATE, KNOBS, [])
    for request in (frame, assess):
        _shows_the_settings(request)
    assert frame.startswith("TASK: FRAME\n") and "Propose 3 genuinely different angles" in frame
    assert "the instruction must say BETA" in frame
    assert assess.startswith("TASK: ASSESS\n") and "The pipeline has no training results yet." in assess
    assert '"framings": [{"title"' in frame and '"research": <0-3>' in assess


def test_a_frame_reply_gives_one_angle_per_island_and_an_assess_reply_its_ratings():
    reply = json.dumps({"framings": [{"title": f"T{i}", "description": f"D{i}."}
                                     for i in range(1, 5)]})
    assert stages.read_frame(reply, 3) == ["T1: D1.", "T2: D2.", "T3: D3."]
    ratings = {"research": 3, "strategize": 0, "build": 2, "review": 1}
    assert stages.read_assess(json.dumps({**ratings, "rationale": "Why."})) == {
        "ratings": ratings, "rationale": "Why."}
    assert stages.read_assess(json.dumps(ratings))["rationale"] == ""


@pytest.mark.parametrize("read, reply, says", [
    (lambda r: stages.read_frame(r, 3), '{"framings": [{"title": "T", "description": "D."}]}',
     "the reply has 1 framings, not one for each of the 3 islands"),
    (lambda r: stages.read_frame(r, 1), '{"framings": [{"title": "T"}]}',
     "the reply's framing 1's description is missing"),
    (lambda r: stages.read_frame(r, 1), '{"framings": "angles"}',
     "the reply's framings are a text, not a list"),
    (stages.read_assess, '{"research": 3, "strategize": 0, "build": 2}',
     r"has the keys \['research', 'strategize', 'build', 'review'\]"),
    (stages.read_assess, '{"research": 4, "strategize": 0, "build": 2, "review": 1}',
     "the reply's research rating is 4, not a whole number from 0 to 3"),
    (stages.read_assess, '{"research": true, "strategize": 0, "build": 2, "review": 1}',
     "the reply's research rating is True"),
    (stages.read_assess, '{"research": 1, "strategize": 0, "build": 2.5, "review": 1}',
     "the reply's build rating is 2.5"),
])
def test_a_malformed_frame_or_assess_reply_is_refused_saying_what_is_wrong(read: Any, reply: str,
                                                                          says: str):
    with pytest.raises(ValueError, match=says):
        read(reply)


@pytest.mark.parametrize("read, reply, says", [
    (stages.read_research, "", "the agent's reply is empty"),
    (stages.read_research, "I would research labels.", "no JSON object in the agent's reply"),
    (stages.read_research, '{"title": "T", "body": "B."}',
     r"no JSON object in the agent's reply has the keys \['notes'\]"),
    (stages.read_research, '{"notes": "labels"}', "the reply's notes are a text, not a list"),
    (stages.read_research, '{"notes": []}', "the reply has no notes"),
    (stages.read_research, '{"notes": ["labels"]}', "the reply's note 1 is a text, not an object"),
    (stages.read_research, '{"notes": [{"title": "T"}]}', "the reply's note 1's body is missing"),
    (stages.read_research, '{"notes": [{"title": "T", "body": "B."}, {"title": " ", "body": "B."}]}',
     "the reply's note 2's title is blank"),
    (stages.read_strategy, '{"title": "T"}',
     r"no JSON object in the agent's reply has the keys \['title', 'approach'\]"),
    (stages.read_strategy, '{"title": "T", "approach": ["a", "b"]}',
     "the reply's approach is a list, not a text"),
    (stages.read_strategy, '{"title": "T", "approach": "A.", "rationale": 3}',
     "the reply's rationale is a number, not a text"),
    (stages.read_review, '{"diagnosis": "D."}',
     r"no JSON object in the agent's reply has the keys \['diagnosis', 'next_steps'\]"),
    (stages.read_review, '{"diagnosis": "D.", "next_steps": "S."}',
     "the reply's next_steps are a text, not a list of texts"),
    (stages.read_review, '{"diagnosis": "D.", "next_steps": ["S.", null]}',
     "the reply's next step 2 is null, not a text"),
    (stages.read_review, '{"diagnosis": "", "next_steps": []}', "the reply's diagnosis is blank"),
    (stages.read_review, '{"diagnosis": "D.", "keep": false, "next_steps": []}',
     "the reply's keep is a boolean, not a text"),
])
def test_a_malformed_reply_is_refused_saying_what_is_wrong(read: Any, reply: str, says: str):
    with pytest.raises(ValueError, match=says):
        read(reply)
