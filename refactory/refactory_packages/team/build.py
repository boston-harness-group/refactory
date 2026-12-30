"""The build stage's call: the request and the reading of its reply.

One model call writes a new value for one text or code knob. It is the build stage of the
team's stages until the build sessions replace it (akashgit/refactory#6), kept in its own
module so they replace it without touching the loop; the other stages' calls are in
``stages.py``.

The request shows the knob's current value byte-exact (``problem.setting``), the current
candidate's results on train -- each item's score and its grader's text, never a val or
test item (``problem.result_lines``; ``Run.item_records`` gives train only) -- and what the
team's board shows the build stage (``Board.build_view``: the notes, the strategy the
build follows, the parent's latest review, and the candidates so far with their train
scores and the rationales they were built on), so the board feeds the next build. It is
domain-free: it reads a score and a text per item. The reply is one JSON object with
``value`` (the whole new value) and ``rationale``, read with
``agent_json.parse_agent_json``.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from refactory_dsh.agent_json import parse_agent_json

from refactory_packages.team.problem import result_lines, results_summary, setting

SYSTEM = ("You are one member of a team improving a pipeline. You write a new value for one "
          "of its settings. Answer with one JSON object.")


def request(state: Mapping[str, Any], knob: str, records: Sequence[Mapping[str, Any]],
            board: str = "", *, strategy: str | None = None) -> str:
    """The build request for ``knob`` of the candidate whose state and train records
    these are, with ``board`` (the board's build view, train scores only) when given, and
    asked to carry out ``strategy`` (a strategy the board view shows) when given."""
    lines = [*setting(state, knob), ""]
    if records:
        lines.append(f"Its results on the training items it last ran "
                     f"({results_summary(records)}):")
        lines += result_lines(records)
    else:
        lines.append("It has no training results yet.")
    if board:
        lines += ["", "What the team's shared board shows this build (each score is a "
                      "candidate's mean score on the training items):", "", board]
    follow = f"carries out strategy {strategy} and " if strategy else ""
    lines += ["", f"Write a new value for `{knob}` that {follow}should score higher on items "
                  "like these. Reply with one JSON object: "
                  '{"value": "<the whole new value>", "rationale": "<why, in one sentence>"}']
    return "\n".join(lines)


def read(reply: str) -> tuple[str, str]:
    """``(value, rationale)`` from a build reply; ``ValueError`` saying what is wrong when
    it has no JSON object with a text ``value``."""
    answer = parse_agent_json(reply, expect=("value",))
    value = answer["value"]
    if not isinstance(value, str):
        raise ValueError(f"the reply's value is {type(value).__name__}, not text")
    return value, str(answer.get("rationale") or "")
