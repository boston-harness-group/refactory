"""The team's research, strategize and review calls: a request and a reply reader each.

Ported from refactory-swarm ``src/swarm/tasks.py`` (``SYSTEM``, ``research_prompt``,
``strategize_prompt``, ``review_prompt`` and their ``RESEARCH_SCHEMA``, ``STRATEGY_SCHEMA``
and ``REVIEW_SCHEMA``), faithful in intent and adapted to refactory's problem shape
(akashgit/refactory#5):

- **The problem** is the mode's open text and code knobs, each with its description and
  its value (``problem.settings``), where the swarm shows its problem's brief and an
  artifact. On the islands layout a task is also shown its island's angle of attack
  (``problem.framing_lines``, the swarm's island framing).
- **The evidence** is train only: a candidate's train score from the run and, per train
  item, its score and its grader's text (``problem.result_lines``, from
  ``Run.item_records``). Never a val or test score or item (V17).
- **The board** is what the swarm shows each task: ``Board.research_view``,
  ``strategize_view`` and ``review_view``, which the caller gives train scores only.
- **No JSON-schema output.** DSH gives none, so each request ends with the JSON object it
  wants, and each reader takes the reply's last object with the keys it needs
  (``agent_json.parse_agent_json``) and checks every field, raising ``ValueError`` saying
  what is wrong rather than repairing a reply. What a reader returns is what the board
  accepts as it is: no blank title, body, approach, diagnosis or step.

What each stage writes, and what the reader keeps:

- research: 3-6 notes, ``{"notes": [{"title", "body"}, ...]}``; the first
  ``NOTES_KEPT`` are kept, as the swarm keeps them.
- strategize: one strategy, ``{"title", "approach", "rationale", "differs_from"}``;
  ``differs_from`` makes the model say how it is new, and goes to the trace, not the
  board (the swarm asks for it and does not store it either).
- review: ``{"diagnosis", "keep", "next_steps": [...]}``; the first ``STEPS_KEPT`` steps
  are kept.

And the two calls the team makes once, before its first task (akashgit/refactory#7; the
swarm's ``frame_prompt`` and ``assess_prompt``), shown the open settings and the seed's
train results:

- frame (the islands layout): ``{"framings": [{"title", "description"}, ...]}``, one
  angle of attack per island, each kept as ``"<title>: <description>"``; a reply with
  fewer than the islands is unreadable.
- assess (the adaptive policy): ``{"research", "strategize", "build", "review",
  "rationale"}``, each stage's need rated 0-3 (``RATINGS``).

This module has one job: those requests and readers. The engine (``engine.py``) chooses
the stage, makes the call (``strategy_trace.ask``) and adds what a reader returns to the
board (or, for frame and assess, keeps it with the island and the policy). The requests
are a mode state's -- its open knobs -- and ``mode_state.KnobWorkspace`` makes them; a
workspace whose candidates live elsewhere (a git clone, akashgit/refactory#14) writes its
own, asking for the replies these readers read.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from refactory_dsh.agent_json import parse_agent_json

from refactory_packages.team.problem import framing_lines, result_lines, results_summary, settings

#: Every stage call's system prompt: the swarm's, without its islands and brief.
SYSTEM = ("You are one agent in a team of agents improving a pipeline. The team shares a "
          "board of notes, strategies, candidates and reviews. You get one task at a time "
          "together with a slice of the board. Do that task well and stop; other agents "
          "handle the other tasks. Write for the builders who will act on your output: be "
          "concrete, specific and terse. Answer with one JSON object.")
#: The notes a research reply adds, and the next steps a review adds, at most.
NOTES_KEPT = 6
STEPS_KEPT = 5
#: The ratings an assess reply gives a stage's need: 0 barely, 1 a little, 2 normal, 3
#: critical.
RATINGS = (0, 1, 2, 3)
#: The stages an assess reply rates, in the swarm's order.
RATED = ("research", "strategize", "build", "review")

_SETTINGS = "The pipeline's open settings, which the team's builders rewrite:"

#: The JSON object each call's reply is, as its request ends asking for it: what the call's
#: reader (``read_research`` ...) reads. A workspace whose requests are its own (a git
#: clone's, akashgit/refactory#14) ends them with these too, so every reply reads alike.
RESEARCH_REPLY = ('Reply with one JSON object: {"notes": [{"title": "<a short title>", '
                  '"body": "<the note>"}, ...]}')
STRATEGY_REPLY = ('Reply with one JSON object: {"title": "<a short title>", "approach": "<the '
                  'steps>", "rationale": "<why>", "differs_from": "<how it is new>"}')
REVIEW_REPLY = ('Reply with one JSON object: {"diagnosis": "<what limits it>", "keep": "<what '
                'to preserve>", "next_steps": ["<a change>", ...]}')
FRAME_REPLY = ('Reply with one JSON object: {"framings": [{"title": "<a short title>", '
               '"description": "<the angle>"}, ...]}')
ASSESS_REPLY = ('Reply with one JSON object: {"research": <0-3>, "strategize": <0-3>, '
                '"build": <0-3>, "review": <0-3>, "rationale": "<why>"}')


def research_request(state: Mapping[str, Any], knobs: Sequence[str],
                     records: Sequence[Mapping[str, Any]], board: str, *,
                     framing: str = "") -> str:
    """The research request: the ``knobs`` of the candidate whose state and train records
    these are, ``board`` (``Board.research_view``: the notes already on the board) and the
    island's ``framing``, if any."""
    lines = ["TASK: RESEARCH", "", *framing_lines(framing), _SETTINGS, "",
             *settings(state, knobs), "", *_results(records)]
    lines += ["", board, "",
              "Write 3-6 new notes that will help the builders. Useful kinds of notes: known "
              "results and best practices for tasks like this one (with numbers where you "
              "know them), the structure of the problem, techniques that work for settings "
              "like these, how the grader behaves and what trips it (the results above show "
              "it), pitfalls. Do not repeat the notes already on the board. Mark anything "
              "you are unsure of as uncertain. Each body at most ~120 words.",
              "",
              RESEARCH_REPLY]
    return "\n".join(lines)


def strategize_request(state: Mapping[str, Any], knobs: Sequence[str], board: str, *,
                       framing: str = "") -> str:
    """The strategize request: the ``knobs`` of the candidate whose state this is,
    ``board`` (``Board.strategize_view``: the notes, the strategies with their status and
    their builds taken, the best candidates by train score) and the island's ``framing``,
    if any."""
    lines = ["TASK: STRATEGIZE", "", *framing_lines(framing), _SETTINGS, "",
             *settings(state, knobs), "", board, "",
             "Propose ONE new strategy that a builder can carry out in a single build, which "
             "writes a new value for one of the settings above. It must be meaningfully "
             "different from the strategies above (a different idea, not a change of "
             "wording) and have a real chance of beating the best candidate. `approach`: "
             "concrete steps (what to write, and how to tell it worked), at most ~200 words. "
             "`rationale`: why it should score higher. `differs_from`: how it differs from "
             "the strategies above.",
             "",
             STRATEGY_REPLY]
    return "\n".join(lines)


def review_request(state: Mapping[str, Any], knobs: Sequence[str], board: str, *,
                   framing: str = "") -> str:
    """The review request: the ``knobs`` of the candidate to review, whose state this is,
    ``board`` (``Board.review_view``: the candidate's train score beside the board's best,
    how it was built and why, its train feedback, and its latest review) and the island's
    ``framing``, if any."""
    lines = ["TASK: REVIEW", "", *framing_lines(framing), "The candidate's open settings, "
             "which the team's builders rewrite:", "", *settings(state, knobs), "", board, "",
             "Review it as a demanding expert. `diagnosis`: what limits its score (be "
             "specific: which part of which setting, which failure on which items). `keep`: "
             "what is good and must be preserved. `next_steps`: 2-5 concrete changes, most "
             "promising first, each one a builder can try in one build.",
             "",
             REVIEW_REPLY]
    return "\n".join(lines)


def frame_request(state: Mapping[str, Any], knobs: Sequence[str],
                  records: Sequence[Mapping[str, Any]], islands: int) -> str:
    """The frame request: ``islands`` angles of attack, from the ``knobs`` of the seed,
    whose state and train records these are."""
    lines = ["TASK: FRAME", "", _SETTINGS, "", *settings(state, knobs), "", *_results(records),
             "",
             f"Propose {islands} genuinely different angles of attack on this problem, one per "
             "island of the team. Each island's agents will research, strategize and build "
             "within their angle, so the angles should lead to different families of "
             "solutions (different ideas, techniques or designs), not variations in effort "
             "or parameters. Each description: 2-4 sentences.",
             "",
             FRAME_REPLY]
    return "\n".join(lines)


def assess_request(state: Mapping[str, Any], knobs: Sequence[str],
                   records: Sequence[Mapping[str, Any]]) -> str:
    """The assess request: each stage's need rated, from the ``knobs`` of the seed, whose
    state and train records these are."""
    lines = ["TASK: ASSESS", "", _SETTINGS, "", *settings(state, knobs), "", *_results(records),
             "",
             "A team of identical agents will work on this problem. Each free agent takes one "
             "of four stages:",
             "- research: gather known results, best practices, techniques and pitfalls into "
             "notes;",
             "- strategize: propose a genuinely different approach for builders to try;",
             "- build: rewrite the settings into a new candidate, which the team grades (this "
             "is where results come from);",
             "- review: diagnose a strong candidate and say what to fix or try next.",
             "",
             "Rate how much THIS problem needs each stage, 0-3 (0 = barely, 1 = a little, "
             "2 = normal, 3 = critical). Consider: are there known results or best practices "
             "for tasks like this worth looking up? How many truly different approaches are "
             "plausible? How hard is it to write settings that work? How subtle are the "
             "failures, and how much would a diagnosis help the next attempt? Give a "
             "one-paragraph rationale.",
             "",
             ASSESS_REPLY]
    return "\n".join(lines)


def feedback(records: Sequence[Mapping[str, Any]]) -> str:
    """A candidate's train feedback as ``Board.review_view`` shows it: one line per train
    item (``problem.result_lines``)."""
    return "\n".join(result_lines(records))


def read_research(reply: str) -> list[dict[str, str]]:
    """The notes of a research reply, each ``{"title", "body"}``: the first
    ``NOTES_KEPT``."""
    answer = parse_agent_json(reply, expect=("notes",))
    notes = answer["notes"]
    if not isinstance(notes, list):
        raise ValueError(f"the reply's notes are {_what(notes)}, not a list of notes")
    if not notes:
        raise ValueError("the reply has no notes")
    kept = []
    for index, note in enumerate(notes[:NOTES_KEPT], 1):
        if not isinstance(note, dict):
            raise ValueError(f"the reply's note {index} is {_what(note)}, not an object")
        kept.append({"title": _field(note, "title", f"the reply's note {index}'s"),
                     "body": _field(note, "body", f"the reply's note {index}'s")})
    return kept


def read_strategy(reply: str) -> dict[str, str]:
    """The strategy of a strategize reply: ``title``, ``approach``, ``rationale`` and
    ``differs_from`` (the last two may be empty)."""
    answer = parse_agent_json(reply, expect=("title", "approach"))
    return {"title": _field(answer, "title", "the reply's"),
            "approach": _field(answer, "approach", "the reply's"),
            "rationale": _field(answer, "rationale", "the reply's", empty=True),
            "differs_from": _field(answer, "differs_from", "the reply's", empty=True)}


def read_review(reply: str) -> dict[str, Any]:
    """The review of a review reply: ``diagnosis``, ``keep`` (may be empty) and
    ``next_steps``, the first ``STEPS_KEPT``."""
    answer = parse_agent_json(reply, expect=("diagnosis", "next_steps"))
    steps = answer["next_steps"]
    if not isinstance(steps, list):
        raise ValueError(f"the reply's next_steps are {_what(steps)}, not a list of texts")
    return {"diagnosis": _field(answer, "diagnosis", "the reply's"),
            "keep": _field(answer, "keep", "the reply's", empty=True),
            "next_steps": [_text(step, f"the reply's next step {index}")
                           for index, step in enumerate(steps[:STEPS_KEPT], 1)]}


def read_frame(reply: str, islands: int) -> list[str]:
    """The angles of a frame reply, the first ``islands``, each ``"<title>:
    <description>"``; fewer than ``islands`` is unreadable."""
    answer = parse_agent_json(reply, expect=("framings",))
    framings = answer["framings"]
    if not isinstance(framings, list):
        raise ValueError(f"the reply's framings are {_what(framings)}, not a list of angles")
    if len(framings) < islands:
        raise ValueError(f"the reply has {len(framings)} framings, not one for each of the "
                         f"{islands} islands")
    kept = []
    for index, framing in enumerate(framings[:islands], 1):
        if not isinstance(framing, dict):
            raise ValueError(f"the reply's framing {index} is {_what(framing)}, not an object")
        whose = f"the reply's framing {index}'s"
        kept.append(f"{_field(framing, 'title', whose)}: {_field(framing, 'description', whose)}")
    return kept


def read_assess(reply: str) -> dict[str, Any]:
    """The ratings of an assess reply: ``ratings`` (each stage of ``RATED`` to one of
    ``RATINGS``) and ``rationale`` (may be empty)."""
    answer = parse_agent_json(reply, expect=RATED)
    ratings = {}
    for stage in RATED:
        value = answer[stage]
        if isinstance(value, bool) or not isinstance(value, int) or value not in RATINGS:
            raise ValueError(f"the reply's {stage} rating is {value!r}, not a whole number "
                             "from 0 to 3")
        ratings[stage] = value
    return {"ratings": ratings, "rationale": _field(answer, "rationale", "the reply's",
                                                    empty=True)}


def _results(records: Sequence[Mapping[str, Any]]) -> list[str]:
    """A candidate's train results as a request shows them: a summary line and one line
    per item, or that it has none yet."""
    if not records:
        return ["The pipeline has no training results yet."]
    return [f"The pipeline's results on the training items it last ran "
            f"({results_summary(records)}):", *result_lines(records)]


def _field(answer: Mapping[str, Any], key: str, whose: str, *, empty: bool = False) -> str:
    """``answer[key]`` as ``_text`` takes it; a missing one is empty when ``empty`` allows
    it, else ``ValueError``."""
    if key not in answer:
        if empty:
            return ""
        raise ValueError(f"{whose} {key} is missing")
    return _text(answer[key], f"{whose} {key}", empty=empty)


def _text(value: Any, what: str, *, empty: bool = False) -> str:
    """``value`` when it is a text (a non-blank one unless ``empty``); else ``ValueError``
    saying what it is."""
    if not isinstance(value, str):
        raise ValueError(f"{what} is {_what(value)}, not a text")
    if not empty and not value.strip():
        raise ValueError(f"{what} is blank")
    return value


def _what(value: Any) -> str:
    """A reply's value's JSON type, in a phrase."""
    return {str: "a text", dict: "an object", list: "a list", bool: "a boolean",
            int: "a number", float: "a number", type(None): "null"}.get(
                type(value), type(value).__name__)
