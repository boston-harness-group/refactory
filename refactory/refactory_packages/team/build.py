"""The skeleton's build call: the request and the reading of its reply.

One model call writes a new value for one text or code knob. It is a placeholder for the
team's stages (research, strategize, build and review, akashgit/refactory#5 and #6), kept
in its own module so they replace it without touching the loop.

The request shows the knob's current value byte-exact (``evidence.exact_block``), the
current candidate's results on train -- each item's score and its grader's text, never a
val or test item (``Run.item_records`` gives train only) -- and what the team's board shows
the build stage (``Board.build_view``: the candidates so far with their train scores and
the rationales they were built on), so the board feeds the next build. It is domain-free:
it reads a score and a text per item. The reply is one JSON object with ``value`` (the
whole new value) and ``rationale``, read with ``agent_json.parse_agent_json``.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from refactory_dsh.agent_json import parse_agent_json
from refactory_dsh.optim.base import fmt_score
from refactory_dsh.optim.evidence import clip, exact_block, quoted

SYSTEM = ("You are one member of a team improving a pipeline. You write a new value for one "
          "of its settings. Answer with one JSON object.")
#: Train items one request shows, and the characters of one item's grader text.
ITEMS_SHOWN = 20
FEEDBACK_CHARS = 400


def text_knobs(state: Mapping[str, Any]) -> list[str]:
    """The knobs a build may write: every open ``str`` or ``code`` knob (one the mode does
    not declare frozen), in declared order."""
    knobs = state.get("knobs") or {}
    return [str(name) for name, entry in knobs.items()
            if (spec := (entry or {}).get("spec") or {}).get("kind") in ("str", "code")
            and not spec.get("frozen")]


def request(state: Mapping[str, Any], knob: str, records: Sequence[Mapping[str, Any]],
            board: str = "") -> str:
    """The build request for ``knob`` of the candidate whose state and train records
    these are, with ``board`` (the board's build view, train scores only) when given."""
    entry = (state.get("knobs") or {})[knob]
    spec = entry.get("spec") or {}
    kind = "Python code" if spec.get("kind") == "code" else "text"
    about = f" ({spec['description']})" if spec.get("description") else ""
    lines = [f"The pipeline's setting `{knob}`{about} is {kind}. Its value now:", "",
             *exact_block(entry.get("value")), ""]
    scores = [r["score"] for r in records
              if isinstance(r.get("score"), (int, float)) and not isinstance(r.get("score"), bool)]
    if records:
        mean = fmt_score(sum(scores) / len(scores)) if scores else "n/a"
        lines.append(f"Its results on the training items it last ran ({len(records)} items, "
                     f"mean score {mean}):")
        for record in records[:ITEMS_SHOWN]:
            feedback = clip(record.get("fail_reason") or record.get("error_text") or "",
                            FEEDBACK_CHARS)
            lines.append(f"- {record.get('id', '?')}: score {fmt_score(record.get('score'))}"
                         + (f": {quoted(feedback)}" if feedback else ""))
        if len(records) > ITEMS_SHOWN:
            lines.append(f"- and {len(records) - ITEMS_SHOWN} more items")
    else:
        lines.append("It has no training results yet.")
    if board:
        lines += ["", "What the team has built so far, from its shared board (each score is "
                      "a candidate's mean score on the training items):", "", board]
    lines += ["", f"Write a new value for `{knob}` that should score higher on items like "
                  "these. Reply with one JSON object: "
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
