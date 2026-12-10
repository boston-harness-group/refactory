"""The approval card's walkthrough of the planned graph (create's "How it works").

The person approving a create design reads what the tool will do step by step, not the
file list: one plain line per planned step (what it does, who does it, what it writes,
and where it goes next, loops and honest exits included), then a small text diagram of
the flow. Both come from the plan's own ``nodes`` and ``edges`` in ``strategy.json``, the
graph the builder wires, so the text cannot drift from what is built. No model is asked:
the same plan always gives the same text.

What a step does is said in plain words, from the first source that has them
(`step_what`): the planner's own one-line ``does`` for the step when it passes
`plain_problem` (no code, file or field names), else words built from what the plan already
has (`fallback_what`): the outputs it writes as the contract draft names them, what a check
checks (the success condition, the claim), or its notes' first clause with the code names
dropped (`readable`).
"""

from __future__ import annotations

import json
import re
from typing import Any

#: The card's label for the walkthrough.
HEADING = "How it works (the planned steps, in order):"

#: The labels of the diagram's lines under the steps: the main line, then the others.
FLOW_HEADING = "flow:"
OTHER_EDGES = "also:"

#: How many of the other edges one diagram line holds.
BRANCHES_PER_LINE = 3

#: Who does each kind of step, in the person's words (`nn.graph.NODE_KINDS`).
WHO = {
    "agent": "AI agent",
    "op": "code",
    "gate": "check",
    "fork": "code, splits the work",
    "join": "code, gathers the split work",
    "data": "code, once per item",
}

#: The most steps the walkthrough lists; past it, one line says how many more.
MAX_STEPS = 12

#: The most steps the diagram's main path shows, and the most branch lines under it.
MAX_PATH = 10
MAX_BRANCHES = 8

#: The gate exit that ends a run honestly: it says the job could not be done, claims nothing.
HONEST = "honest"


def _payload(raw: str) -> dict[str, Any] | None:
    """The plan's JSON object (a fenced block is fine), or None."""
    try:
        payload = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except (ValueError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


def _plan(raw: str) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]], str] | None:
    """The plan's nodes (in plan order), its edges as (source, target, condition), and its
    start; None when it has no nodes to walk through."""
    payload = _payload(raw or "")
    if payload is None:
        return None
    nodes = [node for node in payload.get("nodes") or () if isinstance(node, dict)
             and str(node.get("id") or "")]
    if not nodes:
        return None
    edges = [(str(edge.get("source") or ""), str(edge.get("target") or ""),
              str(edge.get("condition") or "")) for edge in payload.get("edges") or ()
             if isinstance(edge, dict)]
    start = str(payload.get("start") or nodes[0]["id"])
    return nodes, edges, start


def _clauses(text: str) -> list[str]:
    """*text*'s clauses: split at ``; `` and at sentence ends, never inside brackets."""
    parts, depth, start = [], 0, 0
    for i, char in enumerate(text):
        depth += char in "([{"
        depth -= char in ")]}" and depth > 0
        if depth == 0 and char in ";." and text[i + 1:i + 2] in (" ", ""):
            parts.append(text[start:i].strip())
            start = i + 1
    parts.append(text[start:].strip())
    return [part for part in parts if part]


def clause_cut(text: str, limit: int) -> str:
    """*text* on one line, as many of its whole clauses as fit in *limit* characters; the
    first clause whole however long, so a step never stops mid-clause."""
    clauses = _clauses(" ".join(str(text).split()))
    if not clauses:
        return ""
    kept = clauses[0]
    for clause in clauses[1:]:
        if len(kept) + 2 + len(clause) > limit:
            break
        kept += "; " + clause
    return kept


#: The longest plain ``does`` line the card takes from the plan.
MAX_DOES = 140

#: What makes a ``does`` line code rather than words: backticks, a call (``x.y(``), a file
#: name with its extension, a snake_case or dotted identifier.
_CODE = (
    (re.compile(r"`"), "a backtick"),
    (re.compile(r"\w\.\w+\("), "a call"),
    (re.compile(r"\b[\w/-]+\.(?:py|json|txt|md|patch|diff|csv|ya?ml|toml|js|ts|sh|cfg|ini)\b"),
     "a file name"),
    (re.compile(r"\b[A-Za-z0-9]+_[A-Za-z0-9_]+\b"), "a snake_case name"),
    (re.compile(r"\b[a-z]\w*\.[a-z]\w*\b"), "a dotted name"),
)


def code_problem(text: str) -> str:
    """What code *text* carries, as `plain_problem` names it ('' when none)."""
    for pattern, what in _CODE:
        if pattern.search(str(text or "")):
            return f"it has {what}"
    return ""


def plain_problem(text: str) -> str:
    """Why *text* is not a plain ``does`` line for a person ('' when it is)."""
    text = " ".join(str(text or "").split())
    if not text:
        return "it is empty"
    if len(text) > MAX_DOES:
        return f"it is longer than {MAX_DOES} characters"
    return code_problem(text)


def _contract_words(contract: Any) -> tuple[dict[str, str], set[str]]:
    """Each take's and give's name, mapped to what the contract draft says it is, and the
    names of the gives."""
    from refactory_dsh import package_contract

    words: dict[str, str] = {}
    gives: set[str] = set()
    modes, _problems = package_contract.parse(contract) if contract else ([], [])
    for mode in modes:
        for entry in [*mode["takes"], *mode["gives"]]:
            if entry.get("what"):
                words.setdefault(str(entry["name"]), str(entry["what"]))
        gives.update(str(entry["name"]) for entry in mode["gives"])
    return words, gives


def _context(payload: dict[str, Any], nodes: list[dict[str, Any]],
             edges: list[tuple[str, str, str]], contract: Any) -> dict[str, Any]:
    """What the fallback words a step from: the contract's words, the plan's knobs, which
    step writes each file, its success condition and its claim, and the edges."""
    words, gives = _contract_words(contract)
    knobs = {str(knob.get("name")) for knob in payload.get("knobs") or ()
             if isinstance(knob, dict) and knob.get("name")}
    writers: dict[str, str] = {}
    for node in nodes:
        for name in node.get("writes") or ():
            writers.setdefault(str(name), str(node["id"]))
    output = payload.get("output") if isinstance(payload.get("output"), dict) else {}
    return {"words": words, "gives": gives, "knobs": knobs | set(words) - gives,
            "writers": writers, "success": str(output.get("success") or ""),
            "claim": str(payload.get("claim") or ""), "edges": edges}


def _listed(items: list[str]) -> str:
    items = list(dict.fromkeys(items))
    shown = items[:2]
    more = len(items) - len(shown)
    return ", and the ".join(shown) + (f" and {more} more" if more > 0 else "")


#: Words a phrase may not end on: what is left when the code after them is removed.
_DANGLING = {"a", "an", "the", "in", "into", "to", "from", "of", "by", "with", "as", "and",
             "or", "on", "at", "for", "via", "its", "their", "constrained", "using", "calls",
             "block"}


def _first_clause(text: str) -> str:
    """*text*'s first clause, its bracketed asides dropped."""
    depth, out = 0, []
    for char in " ".join(str(text).split()):
        depth += char in "([{"
        if depth == 0:
            out.append(char)
        depth -= char in ")]}" and depth > 0
    clause = re.split(r"[;:]\s|\.\s|,\s", "".join(out) + " ", maxsplit=1)[0]
    return " ".join(clause.split())


#: Where `readable` dropped a code token, so a gap left inside a phrase can be seen.
_GAP = "\x00"


def readable(text: str, context: dict[str, Any], node_id: str = "") -> str:
    """*text*'s first clause as a phrase a person reads: an input's name spelled as words
    (``bug_report`` is "bug report"), a file another step writes said as that step's
    output, every other code token dropped; '' when what is left is not a readable phrase
    (a token dropped inside it, under three words, or code still in it). A token that opens
    or closes the clause is dropped with the words left dangling after it."""

    def token(found: re.Match) -> str:
        word = found.group(0).strip("`")
        writer = context["writers"].get(word)
        if writer and writer != node_id:
            return f"{writer}'s output"
        if word in context["knobs"]:
            return word.replace("_", " ")
        return _GAP

    text = re.sub(r"`[^`]*`|\b[\w.]+\([^)]*\)|\b[\w/.-]+\.[a-z]{1,5}\b|\b\w+_\w+\b"
                  r"|\b[a-z]\w*\.[a-z]\w*\b", token, " ".join(str(text).split()))
    words = [word for word in _first_clause(text).replace(" ,", ",").split() if word]
    while words and words[0] == _GAP:  # a call that opens the clause: its verb follows
        words = words[1:]
    if words[:2] == ["the", "agent"]:
        words = words[2:]
    while words and (words[-1] == _GAP or words[-1].lower().strip(",") in _DANGLING):
        words.pop()
    phrase = " ".join(words).strip(" ,")
    if _GAP in phrase or len(words) < 3 or plain_problem(phrase) or not phrase[:1].isalpha():
        return ""
    return phrase


def _gate_what(node: dict[str, Any], context: dict[str, Any]) -> str:
    """What a check checks: the success condition for the check that loops back on the
    work, the claim for one that ends honestly before any loop, else its own words."""
    node_id = str(node["id"])
    out = [(target, condition) for source, target, condition in context["edges"]
           if source == node_id]
    loops = any(_loops_back(node_id, target, context["edges"]) for target, _c in out)
    honest = any(condition == HONEST for _t, condition in out)
    if loops and context["success"]:
        said = readable(context["success"], context, node_id)
        if said:
            return f"checks {said}"
    if honest and not loops and context["claim"]:
        claim = context["claim"].split(": ", 1)[-1]
        claim = claim.split(" claim that ", 1)[-1]
        said = readable(claim, context, node_id)
        if said:
            return f"checks the claim holds: {said}"
    said = readable(node.get("notes") or "", context, node_id)
    return f"checks: {said}" if said else "checks the work and decides"


def fallback_what(node: dict[str, Any], context: dict[str, Any]) -> str:
    """A step in words from what the plan already has: what it writes, named as the
    contract draft names the outputs; for a check, what it checks; else the first clause
    of its notes with code names dropped; else its role. Never a code name."""
    kind = str(node.get("kind") or "")
    words, gives = context["words"], context["gives"]
    written = [words[str(name)] for name in [*(node.get("writes") or ()), *(node.get("produces") or ())]
               if str(name) in gives and str(name) in words]
    if kind == "gate":
        return _gate_what(node, context)
    if kind == "fork":
        return "starts the parallel branches"
    if kind == "join":
        return "gathers the parallel branches"
    if kind == "data":
        return "runs the steps below once per item"
    if written:
        return "writes the " + _listed(written)
    said = readable(node.get("notes") or "", context, str(node["id"]))
    if said:
        return said
    if kind == "agent":
        return "does the step's model work"
    return "runs the step's code"


def step_what(node: dict[str, Any], context: dict[str, Any]) -> tuple[str, str]:
    """What a step does in plain words, and where the words came from: ``plan`` (the
    planner's ``does``) or ``fallback`` (`fallback_what`)."""
    does = " ".join(str(node.get("does") or "").split()).rstrip(".")
    if does and not plain_problem(does):
        return does, "plan"
    return fallback_what(node, context), "fallback"


def _loops_back(source: str, target: str, edges: list[tuple[str, str, str]]) -> bool:
    """Whether the edge source → target closes a loop: *source* is reachable again from
    *target* (an exit to a step that only ends the run is not a loop)."""
    seen, todo = set(), [target]
    while todo:
        here = todo.pop()
        if here == source:
            return True
        if here in seen:
            continue
        seen.add(here)
        todo.extend(t for s, t, _c in edges if s == here)
    return False


def _exits(node_id: str, edges: list[tuple[str, str, str]], visits: Any) -> str:
    """Where a step goes next, in words, with one arrow: the next step, the parallel ones,
    or a check's exits split by `` / `` (a loop back with its visit cap, the honest exit,
    the step an exit leads to); the run's end when nothing follows."""
    out = [(target, condition) for source, target, condition in edges if source == node_id]
    if not out:
        return "\u2192 the run ends here"
    plain = [target for target, condition in out if not condition]
    said: list[str] = []
    if len(plain) == 1:
        said.append(f"next: {plain[0]}")
    elif plain:
        said.append("next, side by side: " + ", ".join(plain))
    for target, condition in out:
        if not condition:
            continue
        if condition == HONEST:
            said.append("honest exit" + (f" ({target})" if target != HONEST else ""))
        elif _loops_back(node_id, target, edges):
            said.append(f"loop back to {target}" + (f" (at most {visits})" if visits else ""))
        else:
            said.append(f"{condition}: {target}" if condition != "proceed" else f"next: {target}")
    return "\u2192 " + " / ".join(said)


def step_lines(raw: str, contract: Any = None) -> list[str]:
    """One ``- `` line per planned step, in plan order (at most `MAX_STEPS`, then one line
    saying how many more), or [] when the plan has no nodes. *contract* is the contract
    draft (`package_contract.DRAFT`), whose words name what a step reads and writes."""
    plan = _plan(raw)
    if plan is None:
        return []
    nodes, edges, _start = plan
    context = _context(_payload(raw) or {}, nodes, edges, contract)
    lines: list[str] = []
    for index, node in enumerate(nodes[:MAX_STEPS]):
        node_id = str(node["id"])
        kind = str(node.get("kind") or "")
        who = WHO.get(kind, kind or "step")
        what, _source = step_what(node, context)
        exits = _exits(node_id, edges, node.get("max_iterations"))
        lines.append(f"- {index + 1}. {node_id} ({who}): {what} {exits}")
    more = len(nodes) - MAX_STEPS
    if more > 0:
        lines.append(f"- \u2026 ({more} more steps; design.md has them all)")
    return lines


def sources(raw: str, contract: Any = None) -> dict[str, str]:
    """Where each planned step's words came from (`step_what`), by step id."""
    plan = _plan(raw)
    if plan is None:
        return {}
    context = _context(_payload(raw) or {}, plan[0], plan[1], contract)
    return {str(node["id"]): step_what(node, context)[1] for node in plan[0]}


def names(raw: str, contract: Any = None) -> dict[str, dict[str, str]]:
    """The plan's names in a person's words, for the card's plain asks and choices
    (`design_ops.design_card`): ``steps`` (a step as a sentence: "the agent writes the
    test file", "a check confirms ..."), ``takes`` (an input as the contract names it) and
    ``gives`` (an output file as the contract names it). Empty without a plan."""
    plan = _plan(raw)
    words, gives = _contract_words(contract)
    found: dict[str, dict[str, str]] = {
        "steps": {}, "gives": {name: words[name] for name in gives if name in words},
        "takes": {name: what.split(", ", 1)[0] for name, what in words.items()
                  if name not in gives}}
    if plan is None:
        return found
    context = _context(_payload(raw) or {}, plan[0], plan[1], contract)
    for node in plan[0]:
        what = step_what(node, context)[0]
        kind = str(node.get("kind") or "")
        if kind == "agent":
            said = f"the agent {what}"
        elif kind == "gate":
            said = "a check confirms " + what.removeprefix("checks: ").removeprefix("checks ")
        else:
            said = f"a step {what}"
        found["steps"][str(node["id"])] = said
    return found


def _main_path(start: str, edges: list[tuple[str, str, str]]) -> list[str]:
    """The run's main line from *start*: at each step the plain edge, else the ``proceed``
    exit, else the first exit forward; it stops at a step already on it or at the end."""
    path = [start]
    while True:
        out = [(target, condition) for source, target, condition in edges
               if source == path[-1] and target not in path]
        if not out:
            return path
        pick = next((t for t, c in out if not c), None) \
            or next((t for t, c in out if c == "proceed"), None) or out[0][0]
        path.append(pick)


def diagram_lines(raw: str) -> list[str]:
    """The flow as a small text diagram, indented so the card keeps it under the steps:
    the main line, then the other edges (loops back, honest exits, side branches), a few
    to a line; [] when the plan has no nodes."""
    plan = _plan(raw)
    if plan is None:
        return []
    nodes, edges, start = plan
    order = {str(node["id"]): index for index, node in enumerate(nodes)}
    ends = {node_id for node_id in order if not any(s == node_id for s, _t, _c in edges)}
    path = _main_path(start, edges)
    shown = path[:MAX_PATH]
    main = " \u2192 ".join(shown) + (" \u2192 \u2026" if len(path) > MAX_PATH else "")
    on_path = set(zip(path, path[1:]))
    branches: list[str] = []
    for source, target, condition in edges:
        if (source, target) in on_path:
            continue
        back = _loops_back(source, target, edges)
        mark = " \u21ba" if back else ""
        if condition == HONEST:
            mark += " (honest exit)"
        elif target in ends and not back:
            mark += " (ends)"
        arrow = f"\u2500{condition}\u2192" if condition else "\u2500\u2192"
        branches.append(f"{source} {arrow} {target}{mark}")
    more = len(branches) - MAX_BRANCHES
    branches = branches[:MAX_BRANCHES] + ([f"\u2026 {more} more"] if more > 0 else [])
    rows = [branches[i:i + BRANCHES_PER_LINE] for i in range(0, len(branches), BRANCHES_PER_LINE)]
    return [f"  {FLOW_HEADING} {main}", *(f"  {OTHER_EDGES} " + "; ".join(row) for row in rows)]


def card_lines(raw: str, contract: Any = None) -> list[str]:
    """The card's walkthrough: `HEADING`, the step lines, then the diagram; [] when the
    plan has no nodes to walk through."""
    steps = step_lines(raw, contract)
    if not steps:
        return []
    return [HEADING, *steps, *diagram_lines(raw)]
