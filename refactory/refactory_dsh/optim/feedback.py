"""What the optimizer learns across a run, beyond its recent candidates.

Two request sections, each behind a ``LoopConfig`` switch (the loop's memory note,
``lessons``, is `optim.memory`'s):

- **Every change so far** (``run_ledger``): every judged candidate of the run with
  what its own edits did (``change_label``: the op, the steps and settings it names, the
  head of the text it set; its kind, ``change_kind``, only as a label), its train
  fixed/broken counts against its parent and the gate's outcome word, after a tally of
  each change tried more than once or only in older rows. Grouped by the change itself,
  never by kind: two loops whose judges check different things are two changes, and one
  failing is no verdict on the other. Without it the optimizer sees only its last few
  candidates and cannot tell that a change has failed every time it was tried.
- **Did the added steps contribute?** (``step_review``): for each step a candidate of
  the last round added, the train items it fixed and broke, how often the final answer
  (what the grader read) changed, and a reviewer's verdict on whether the step's output holds anything
  its inputs lacked.

Domain-free by construction: they read the graph, a score per item and each step's
output as plain text. No answer or option is parsed, and only train records and the
gate's outcome words are used -- never a validation item or score.
"""

from __future__ import annotations

import json
import re
import statistics
from typing import Any, Mapping, Sequence

from .base import _by_item, _clip, _clip_middle, _table, edit_change
from .evidence import quoted

#: The kinds a change is filed under, in the order the tally lists them.
CHANGE_KINDS = ("prompt/setting", "added agent step", "added code step", "split",
                "loop/gate", "parallel", "removal/rewire", "other")
#: When one proposal makes several kinds of change, the kind it is filed under: the
#: first of these it makes (the most specific structure first).
_KIND_PRIORITY = ("split", "parallel", "loop/gate", "added code step", "added agent step",
                  "removal/rewire", "other", "prompt/setting")
_KNOB_OPS = {"set_knob", "add_knob", "remove_knob"}
_REWIRE_OPS = {"bypass", "remove_node", "remove_edge", "add_edge", "reorder"}
_NODE_OPS = {"insert_after", "insert_before", "add_node", "wrap", "duplicate"}
#: The gate's outcome words that mean a candidate was kept (judged and kept, the
#: current one, or -- under a pool -- in it or once in it).
KEPT_WORDS = ("kept", "current", "in pool", "left pool")

#: Rows "Every change so far" lists in full, newest kept; older ones are only
#: counted in the tally. And the most characters its table may take.
LEDGER_ROWS = 40
LEDGER_CHARS = 9000
LEDGER_RATIONALE_CHARS = 140
#: How much of a change's label a ledger row or tally line shows (`change_cell`), and
#: the most characters the per-change tally before the table takes.
LEDGER_CHANGE_CHARS = 160  # a label's bound where the ledger shows it (`change_label`)
LEDGER_TALLY_CHARS = 3000

#: Steps reviewed per request and train items each review reads. A review reads each
#: item's texts (the step's input as sent, its output, the next reader's output) whole;
#: only when together they pass ``STEP_REVIEW_ROOM`` characters (the analysts' room,
#: ``analysts.ANALYST_ROOM``) are the longest cut, head and tail, to one length and never
#: below ``STEP_REVIEW_FLOOR``, each cut said (`review_prompt`).
STEP_REVIEW_STEPS = 8
STEP_REVIEW_ITEMS = 4
STEP_REVIEW_ROOM = 400000
STEP_REVIEW_FLOOR = 2000
STEP_REVIEW_QUOTE_CHARS = 240
STEP_REVIEW_NOTE_CHARS = 300
#: The most characters "Did the added steps contribute?" gives full entries; the steps
#: past it get one short line each.
STEP_REVIEW_CHARS = 9000
#: The verdicts a review may give.
STEP_VERDICTS = ("adds_new_work", "restates_inputs", "contradicts_inputs", "no_effect")
#: The verdicts of a decision step's review (`decision_step`), from how often it
#: decided as its inputs recommended (`parse_decision_review`).
DECISION_VERDICTS = ("follows_inputs", "overrides_inputs", "no_recommendation")


# ── change kinds ────────────────────────────────────────────────────────────


def _node_kind(node: Any, state: Mapping[str, Any] | None = None) -> str:
    """``agent``, ``code`` (an op that runs code the edit wrote), ``gate`` or another
    node kind, from a node object or, by id, from ``state``'s graph."""
    from refactory_dsh import snippet

    if isinstance(node, str) and state is not None:
        node = ((state.get("graph") or {}).get("nodes") or {}).get(node)
    if not isinstance(node, Mapping):
        return ""
    kind = str(node.get("kind") or "")
    if kind == "op" and (node.get("code") or node.get("call") in (snippet.RUN, snippet.GATE)):
        return "code"
    return kind


def _op_kind(edit: Mapping[str, Any], state: Mapping[str, Any] | None) -> str:
    op = edit.get("op")
    if op in _KNOB_OPS:
        return "prompt/setting"
    if op == "split":
        return "split"
    if op == "parallel":
        return "parallel"
    if op == "loop":
        return "loop/gate"
    if op in _REWIRE_OPS:
        return "removal/rewire"
    if op in _NODE_OPS:
        # A duplicate copies its target: the copy's kind, or the target's.
        kind = _node_kind(edit.get("node") if op != "duplicate" else edit.get("new_id"), state)
        if not kind and op == "duplicate":
            kind = _node_kind(edit.get("target"), state)
        if kind == "gate":
            return "loop/gate"
        if kind == "code":
            return "added code step"
        if kind == "agent":
            return "added agent step"
    return "other"


def change_kind(edits: Any, state: Mapping[str, Any] | None = None) -> str:
    """The kind of change a candidate's own edits make (``CHANGE_KINDS``), from the edit
    ops and the kinds of the nodes they add (looked up in ``state``, the candidate's
    own, when an edit names a node by id): one kind per candidate, the most specific
    structure it makes (``_KIND_PRIORITY``)."""
    steps = [e for e in (edits if isinstance(edits, (list, tuple)) else [edits])
             if isinstance(e, Mapping)]
    if not steps:
        return "other"
    kinds = {_op_kind(edit, state) for edit in steps}
    return next(kind for kind in _KIND_PRIORITY if kind in kinds)


def touched(edits: Any) -> list[str]:
    """What a candidate's own edits touch, in order, each once: the knobs it sets and
    the steps it adds, removes, rewires or targets."""
    out: list[str] = []

    def add(name: Any) -> None:
        if isinstance(name, str) and name and name not in out:
            out.append(name)

    for edit in edits if isinstance(edits, (list, tuple)) else [edits]:
        if not isinstance(edit, Mapping):
            continue
        if edit.get("op") in _KNOB_OPS:
            add(edit.get("name"))
            continue
        for field in ("node", "gate"):
            if isinstance(edit.get(field), Mapping):
                add(edit[field].get("id"))
        for field in ("into", "branches"):
            for node in edit.get(field) or ():
                if isinstance(node, Mapping):
                    add(node.get("id"))
        for field in ("new_id", "id", "target", "first", "second"):
            add(edit.get(field))
        if edit.get("op") in ("add_edge", "remove_edge") and edit.get("source"):
            add(f"{edit.get('source')}->{edit.get('target')}")
    return out


# ── what a change was ───────────────────────────────────────────────────────


#: The most characters a change's label (`change_label`) takes, and how much of the
#: text it changed (a new step's instructions, a judge's criteria, a knob's new lines)
#: it quotes: enough to tell two changes of one kind apart.
CHANGE_LABEL_CHARS = LEDGER_CHANGE_CHARS
CHANGE_TEXT_HEAD = 60
#: The fields of an edit, or of a new step it carries, that hold free text: a step's
#: instructions or a judge's criteria (``text``, ``prompt_template``), its system
#: prompt, code, a knob's value or a patch's text.
_TEXT_FIELDS = ("text", "value", "patch", "prompt", "prompt_template", "system",
                "system_prompt_template", "code", "replace", "find")
#: The fields of an edit holding new steps: one, a list, or a label -> step map.
_STEP_FIELDS = ("node", "gate", "into", "branches", "new", "combine", "to")
#: Fields a label leaves out: the op (said first), descriptions and positions.
_UNLABELLED = ("op", "rationale", "notes", "description", "position", "spec")
#: A field value a label shows whole as a name or a setting, not as text.
_NAME_CHARS = 40


def _fold(text: Any) -> str:
    return " ".join(str(text).split())


def knob_values(state: Mapping[str, Any] | None) -> dict[str, Any]:
    """A state's knob values by name (what a ``set_knob`` replaced)."""
    return {str(name): entry.get("value") if isinstance(entry, Mapping) else entry
            for name, entry in ((state or {}).get("knobs") or {}).items()}


def _first_text(value: Any) -> str:
    """The first free text in an edit or a step it carries, at any depth: its own text
    fields (``_TEXT_FIELDS``) first, then its new steps' (``_STEP_FIELDS``)."""
    if isinstance(value, str):
        return value if value.strip() else ""
    if isinstance(value, (list, tuple)):
        return next((found for found in map(_first_text, value) if found), "")
    if not isinstance(value, Mapping):
        return ""
    for key in (*_TEXT_FIELDS, *_STEP_FIELDS):
        found = _first_text(value.get(key))
        if found:
            return found
    return ""


def _changed_line(old: str, new: str) -> str:
    """The first line a knob edit added (else the first it removed, said so)."""
    import difflib

    added, removed = [], []
    for line in list(difflib.unified_diff(old.splitlines(), new.splitlines(),
                                          lineterm="", n=0))[2:]:
        if line.startswith("+") and line[1:].strip():
            added.append(line[1:])
        elif line.startswith("-") and line[1:].strip():
            removed.append(line[1:])
    return added[0] if added else (f"removed: {removed[0]}" if removed else "")


def _setting(key: str, value: Any) -> str | None:
    """``key=value`` for a name or a setting (a short scalar or a list of them)."""
    if isinstance(value, (bool, int, float)):
        return f"{key}={value}"
    if isinstance(value, str) and value and len(value) <= _NAME_CHARS:
        return f"{key}={value}"
    if isinstance(value, (list, tuple)) and value and all(
            isinstance(v, str) and len(v) <= _NAME_CHARS for v in value):
        return f"{key}={','.join(value)}"
    return None


def _new_steps(edit: Mapping[str, Any]) -> list[str]:
    """The new steps an edit carries, each as ``<field>: <kind> <id>``."""
    out = []
    for key in _STEP_FIELDS:
        value = edit.get(key)
        nodes = (list(value.values()) if isinstance(value, Mapping) and key == "to"
                 else [value] if isinstance(value, Mapping)
                 else list(value) if isinstance(value, (list, tuple)) else [])
        for node in nodes:
            if isinstance(node, Mapping):
                said = " ".join(str(node[f]) for f in ("kind", "id") if node.get(f))
                out.append(f"{key}: {said or 'step'}")
    return out


#: The fields that name what an edit touches: a label keeps them whatever else it cuts.
_NAME_FIELDS = ("name", "step", "steps", "target", "after", "before", "fork", "first",
                "second", "id", "new_id", "over", "source")


def change_label(edits: Any, before: Mapping[str, Any] | None = None,
                 chars: int = CHANGE_LABEL_CHARS) -> str:
    """A change in one line, by what it did rather than its kind: each edit's op, the
    steps, knobs and settings it names (``step=solve``, ``back_to=…``,
    ``max_iterations=1``), the new steps it carries, and the head of the text it set (a
    new step's instructions or a judge's criteria, ``CHANGE_TEXT_HEAD`` characters; for
    a knob whose old value ``before`` holds, its first changed line). Whitespace folded,
    so it is one line wherever it is shown and nothing in it can read as a heading.

    Within ``chars``, every edit's op and the names it touches are kept first, then its
    other settings and new steps, then the text heads, in edit order, as far as they fit:
    no edit of a multi-edit change goes unnamed, even past ``chars``. Two changes of one
    kind -- two loops whose judges check different things -- get different labels."""
    before = before or {}
    levels: list[list[str]] = []  # per edit: names only, + settings, + text head
    for edit in edits if isinstance(edits, (list, tuple)) else [edits]:
        if not isinstance(edit, Mapping) or not edit.get("op"):
            levels.append(["(no readable edit)"] * 3)
            continue
        names = [str(edit["op"]), *(s for key in _NAME_FIELDS
                                    for s in [_setting(key, edit.get(key))] if s)]
        rest = [s for key, value in edit.items()
                if key not in (*_UNLABELLED, *_TEXT_FIELDS, *_STEP_FIELDS, *_NAME_FIELDS)
                for s in [_setting(key, value)] if s]
        rest += _new_steps(edit)
        if "value" in edit and not isinstance(edit["value"], (str, list, dict)):
            rest.append(f"value={edit['value']}")
        old, new = before.get(str(edit.get("name"))), edit.get("value")
        text = _fold(_changed_line(old, new) if edit.get("op") == "set_knob"
                     and isinstance(old, str) and isinstance(new, str) else _first_text(edit))
        head = ([json.dumps(text[:CHANGE_TEXT_HEAD] + ("…" if len(text) > CHANGE_TEXT_HEAD
                                                       else ""), ensure_ascii=False)]
                if text else [])
        levels.append([_fold(" ".join(names)), _fold(" ".join([*names, *rest])),
                       _fold(" ".join([*names, *rest, *head]))])
    if not levels:
        return "(none)"
    chosen = [0] * len(levels)

    def joined() -> str:
        return "; ".join(level[c] for level, c in zip(levels, chosen))

    # Raise each edit one level at a time, in order, while the label fits.
    for step in (1, 2):
        for index, level in enumerate(levels):
            was = chosen[index]
            chosen[index] = step
            if len(joined()) > chars:
                chosen[index] = was
    return joined()


#: How much of a change's folded text `change_identity` keeps, to tell two changes whose
#: labels collide apart where they differ.
CHANGE_TEXT_KEPT = 4000


def change_identity(edits: Any, before: Mapping[str, Any] | None = None) -> dict[str, str]:
    """What tells one change from another: ``key``, a hash of its full edits (what the
    tallies group by; the label is display only), and ``text``, all the text it set,
    folded (a knob's changed lines against ``before``), within ``CHANGE_TEXT_KEPT``, so
    two changes whose labels collide can be shown where they differ (`distinguish`)."""
    import hashlib

    before = before or {}
    listed = list(edits) if isinstance(edits, (list, tuple)) else [edits]
    key = hashlib.sha256(json.dumps(listed, sort_keys=True, default=str).encode()).hexdigest()
    texts = []
    for edit in listed:
        if not isinstance(edit, Mapping):
            continue
        old, new = before.get(str(edit.get("name"))), edit.get("value")
        if edit.get("op") == "set_knob" and isinstance(old, str) and isinstance(new, str):
            texts.append(" ".join(_changed_lines(old, new)))
        else:
            texts.append(_all_text(edit))
    shape = json.dumps([_without_text(edit) for edit in listed], sort_keys=True, default=str)
    return {"key": key[:16], "text": _fold(" | ".join(t for t in texts if t))[:CHANGE_TEXT_KEPT],
            "shape": shape[:CHANGE_TEXT_KEPT]}


def _without_text(value: Any) -> Any:
    """An edit with its free text left out (``_TEXT_FIELDS``, at any depth): its op,
    names, wiring and settings, to say where two changes differ outside their text."""
    if isinstance(value, Mapping):
        return {str(k): _without_text(v) for k, v in value.items() if k not in _TEXT_FIELDS}
    if isinstance(value, (list, tuple)):
        return [_without_text(v) for v in value]
    return value


def _shape_difference(shape: str, other: str) -> str:
    """The first field (by edit, then name) whose value differs between two changes'
    shapes, as ``reads: [...]``; empty when none is found."""
    try:
        mine, theirs = json.loads(shape), json.loads(other)
    except (TypeError, ValueError):
        return ""
    if not isinstance(mine, list) or not isinstance(theirs, list):
        return ""
    if len(mine) != len(theirs):
        return f"edit count: {len(mine)}"
    for edit, them in zip(mine, theirs):
        if not isinstance(edit, dict) or not isinstance(them, dict):
            continue
        for field in sorted(set(edit) | set(them)):
            if edit.get(field) != them.get(field):
                shown = json.dumps(edit.get(field), default=str, ensure_ascii=False)
                other = json.dumps(them.get(field), default=str, ensure_ascii=False)
                # From where the two values first differ, as "differs at" does for texts.
                at = next((n for n, (a, b) in enumerate(zip(shown, other)) if a != b),
                          min(len(shown), len(other)))
                start = max(0, at - 10)
                piece = shown[start:start + CHANGE_TEXT_HEAD]
                return (f"{field}: " + ("…" if start else "") + piece
                        + ("…" if start + CHANGE_TEXT_HEAD < len(shown) else ""))
    return ""


def _all_text(value: Any) -> str:
    """Every free text in an edit or the steps it carries, in order."""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return " ".join(filter(None, map(_all_text, value)))
    if not isinstance(value, Mapping):
        return ""
    return " ".join(filter(None, (_all_text(value.get(key))
                                  for key in (*_TEXT_FIELDS, *_STEP_FIELDS))))


def _changed_lines(old: str, new: str) -> list[str]:
    import difflib

    return [line[1:] for line in list(difflib.unified_diff(
        old.splitlines(), new.splitlines(), lineterm="", n=0))[2:]
        if line[:1] in "+-" and line[1:].strip()]


def distinguish(groups: Sequence[tuple[str, str, str]]) -> list[str]:
    """For each ``(label, text, shape)`` group, a suffix telling it from every other
    group with the same label: ``""`` when its label is unique; else where its text first
    differs from theirs (``differs at: "…"``, ``CHANGE_TEXT_HEAD`` characters), or, when
    the texts do not tell them apart, the first field outside the text that does
    (``differs in reads: [...]``)."""
    out = []
    for index, (label, text, shape) in enumerate(groups):
        others = [(t, h) for i, (l, t, h) in enumerate(groups) if i != index and l == label]
        if not others:
            out.append("")
            continue
        texts_differ = [t for t, _h in others if t != text]
        if texts_differ:
            at = min(next((n for n, (a, b) in enumerate(zip(text, other)) if a != b),
                          min(len(text), len(other))) for other in texts_differ)
            piece = text[at:at + CHANGE_TEXT_HEAD]
            if piece:
                out.append(f' -- differs at: "…{piece}…"')
                continue
        fields = [d for d in (_shape_difference(shape, h) for _t, h in others) if d]
        out.append(f" -- differs in {fields[0]}" if fields
                   else " -- (its text ends where the other's goes on)")
    return out


#: The most new steps `placement_lines` says, per change.
PLACEMENT_STEPS = 6


def placement_lines(parent_state: Mapping[str, Any] | None,
                    child_state: Mapping[str, Any] | None) -> list[str]:
    """Where each step a change added sits in the child's graph and what it can send
    back: the steps that feed it, and each labelled way out (``reloop -> `solve```),
    with its limit (``max_iterations``). Read from the graph, so it holds for any op
    that adds a step, a judge or a gate. Ops that only route (no score effect) are left
    out; at most ``PLACEMENT_STEPS``, the rest counted."""
    graph = (child_state or {}).get("graph") or {}
    nodes = graph.get("nodes") or {}
    edges = [e for e in graph.get("edges") or () if isinstance(e, Mapping)]
    added = added_steps(parent_state, child_state)
    plumbing = {step for step, kind in added
                if kind == "op" and (nodes.get(step) or {}).get("score_effect") == "none"}

    def feeding(step: str, seen: frozenset[str] = frozenset()) -> list[str]:
        # Through the plumbing it added (a step that only hands files on), to a real step.
        out: list[str] = []
        for source in (str(e.get("source")) for e in edges if e.get("target") == step):
            found = (feeding(source, seen | {source}) if source in plumbing
                     and source not in seen else [source])
            out += [s for s in found if s not in out]
        return out

    out = []
    for step, kind in added:
        node = nodes.get(step) or {}
        if step in plumbing:
            continue
        feeds = feeding(step)
        ways = [f"{e.get('condition')} -> `{e.get('target')}`" for e in edges
                if e.get("source") == step and e.get("condition")]
        cap = node.get("max_iterations") if kind == "gate" else None
        out.append(f"new {kind or 'step'} `{step}`"
                   + (f" after {', '.join(f'`{s}`' for s in feeds)}" if feeds else "")
                   + (f": {', '.join(ways)}" if ways else "")
                   + (f"; sends back at most {cap} time{'' if cap == 1 else 's'}"
                      if isinstance(cap, int) and ways else ""))
    if len(out) > PLACEMENT_STEPS:
        out = [*out[:PLACEMENT_STEPS], f"(+{len(out) - PLACEMENT_STEPS} more new steps)"]
    return out


# ── the run ledger ──────────────────────────────────────────────────────────


def ledger_entry(candidate: Any, parent: Any, *, record: Mapping[str, Any] | None,
                 parent_records: Sequence[Mapping[str, Any]] | None,
                 child_records: Sequence[Mapping[str, Any]] | None,
                 gate: str | None, same_seed: bool = True,
                 integrity: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """One row of "Every change so far": what the change was (``change``, its label
    against the parent's knob values), train records and the gate's word
    only. A child whose parent was not scored with its round's seed (``same_seed``
    false) gets no fixed/broken counts: the difference would be partly the seed's.
    ``integrity`` is the integrity judge's verdict on it (`optim.integrity`), when the
    judge is on; the row then carries it in a few words."""
    edits = candidate.own_edits()
    change = (edit_change(parent_records, child_records)
              if parent is not None and child_records and same_seed else None)
    shared = bool(change and change["shared"])
    return {
        "id": candidate.id, "round": (record or {}).get("epoch"),
        "parent": candidate.parent, "kind": change_kind(edits, candidate.state),
        "change": change_label(edits, knob_values(getattr(parent, "state", None))),
        **{f"change_{k}": v for k, v in change_identity(
            edits, knob_values(getattr(parent, "state", None))).items()},
        "touched": touched(edits),
        "fixed": len(change["fixed"]) if shared else None,
        "broken": len(change["broken"]) if shared else None,
        "shared": change["shared"] if change else 0,
        "gate": gate, "same_seed": bool(same_seed),
        "rationale": str((record or {}).get("rationale") or ""),
        **({"integrity": _integrity_cell(integrity)} if integrity else {}),
    }


def _integrity_cell(record: Mapping[str, Any]) -> str:
    from .integrity import cell

    return cell(record)


def _net(entry: Mapping[str, Any]) -> int | None:
    fixed, broken = entry.get("fixed"), entry.get("broken")
    return fixed - broken if isinstance(fixed, int) and isinstance(broken, int) else None


def _signed(value: int | None) -> str:
    return "n/a" if value is None else f"{value:+d}"


def change_cell(entry: Mapping[str, Any], chars: int = CHANGE_LABEL_CHARS) -> str:
    """A ledger entry's change as one cell or line: its label (`change_label`), the kind
    after it as a label only; the kind alone for an entry made before labels."""
    label, kind = str(entry.get("change") or ""), str(entry.get("kind") or "other")
    # The label is bounded already, every edit named (`change_label`); never cut here.
    return f"{label} ({kind})" if label else kind


def ledger_lines(entries: Sequence[Mapping[str, Any]], *, rows: int = LEDGER_ROWS,
                 chars: int = LEDGER_CHARS, in_full: Sequence[str] = (),
                 selection: str = "") -> list[str]:
    """"Every change so far": the newest candidates, one row per change (`change_cell`:
    what its edits did, the kind only as a label), oldest first, within ``rows`` and
    ``chars``; before them, a tally line per change tried more than once or only in
    rows older than the table -- grouped by the change itself, never by its kind --
    within ``LEDGER_TALLY_CHARS``. A candidate whose reasoning the request shows in full
    (``in_full``, under "Your earlier reasoning") points there instead of repeating its
    rationale. Under ``selection`` ``checkpoint`` the ``gate`` column says whether the
    change was applied. Nothing for no entries."""
    if not entries:
        return []
    gated = any(entry.get("gate") for entry in entries)
    # The integrity judge's column, only when it judged something (`optim.integrity`).
    judged = any("integrity" in entry for entry in entries)
    headers = ["id", "round", "parent", "change", "train fixed/broken",
               *(["gate"] if gated else []), *(["integrity"] if judged else []), "rationale"]

    # Each row's change as the tally names it: two different changes whose labels collide
    # say where they differ, in the table too (`group_changes`).
    cells = {id(entry): cell for cell, group in group_changes(entries, LEDGER_CHANGE_CHARS)
             for entry in group}

    def row(entry: Mapping[str, Any]) -> list[Any]:
        counts = (f"{entry['fixed']}/{entry['broken']} of {entry.get('shared')}"
                  if _net(entry) is not None else
                  "n/a (different seed)" if entry.get("same_seed") is False else "n/a")
        return [entry.get("id"), entry.get("round", ""), entry.get("parent"),
                cells.get(id(entry)) or change_cell(entry, LEDGER_CHANGE_CHARS), counts,
                *([entry.get("gate") or ""] if gated else []),
                *([entry.get("integrity") or "not judged"] if judged else []),
                ("(in full under \"Your earlier reasoning\")" if str(entry.get("id")) in in_full
                 else _clip(entry.get("rationale"), LEDGER_RATIONALE_CHARS) or "(none)")]

    shown = list(entries)[-max(1, rows):]
    table = _table(headers, [row(entry) for entry in shown])
    while len(shown) > 1 and len(table) > chars:
        shown = shown[1:]
        table = _table(headers, [row(entry) for entry in shown])
    older = len(entries) - len(shown)
    lines = ["## Every change so far",
             "Every candidate this run has evaluated, one row per change: `change` is what "
             "its own edits did -- the op, the steps and settings it names, and the head of "
             "the text it set (a new step's instructions, a judge's criteria, a prompt's "
             "changed line) -- with its kind in brackets. `fixed/broken` compares it with "
             "its parent on the train items both were scored with the same seed, in the "
             "round the candidate was evaluated (parent wrong and child right / the reverse; "
             "`n/a (different seed)` when the parent was not scored in that round)"
             + ("; `gate` is whether it was applied, by its train run (current, kept or "
                "not applied)" if gated and selection == "checkpoint" else
                "; `gate` is what the validation gate decided" if gated else "")
             + ("; `integrity` is the integrity review's verdict on the change (does its "
                "benefit depend on how the data, grader or environment happen to be built?)"
                if judged else "")
             + ". Read it for which changes have paid off in this pipeline and how, before "
             "choosing yours. A row's result is that change's: two changes of one kind (two "
             "loops whose judges check different things, two new steps told different "
             "things) are different changes, and one that failed says little about another.",
             *_change_tally(entries, shown, gated)]
    if older:
        lines.append(f"The {older} oldest are only in the tally above; the newest "
                     f"{len(shown)} follow, oldest first.")
    return [*lines, table]


def group_changes(entries: Sequence[Mapping[str, Any]], chars: int = CHANGE_LABEL_CHARS
                  ) -> list[tuple[str, list[Mapping[str, Any]]]]:
    """Entries grouped by the change itself (``change_key``: a hash of its full edits;
    an entry without one by its label), in first-seen order, each with its display cell
    (`change_cell`) -- and, where two different changes share a cell, where their texts
    differ (`distinguish`), so they never read as one."""
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for entry in entries:
        groups.setdefault(str(entry.get("change_key") or change_cell(entry, chars)),
                          []).append(entry)
    cells = [(change_cell(group[0], chars), str(group[0].get("change_text") or ""),
              str(group[0].get("change_shape") or "")) for group in groups.values()]
    return [(cell + suffix, group) for (cell, _t, _h), suffix, group
            in zip(cells, distinguish(cells), groups.values())]


def _change_tally(entries: Sequence[Mapping[str, Any]], shown: Sequence[Mapping[str, Any]],
                  gated: bool) -> list[str]:
    """A line per change (by its label) tried more than once, or with a try only in the
    rows older than the table: tries, kept, best train fixed-broken. A change tried once
    and in the table is said there only. Within ``LEDGER_TALLY_CHARS``, the rest
    counted."""
    in_table = {id(entry) for entry in shown}
    groups = group_changes(entries, LEDGER_CHANGE_CHARS)
    listed = [(cell, group) for cell, group in groups
              if len(group) > 1 or any(id(e) not in in_table for e in group)]
    if not listed:
        return []
    out = ["Each change tried more than once, or only in rows older than the table, by "
           "the change itself:"]
    used, left = 0, 0
    for cell, group in listed:
        nets = [net for net in map(_net, group) if net is not None]
        parts = [f"tried {len(group)}"]
        if gated:
            parts.append(f"kept {sum(1 for e in group if e.get('gate') in KEPT_WORDS)}")
        parts.append(f"best train fixed-broken {_signed(max(nets) if nets else None)}")
        line = f"- {cell}: " + ", ".join(parts)
        if used + len(line) > LEDGER_TALLY_CHARS:
            left += 1
            continue
        out.append(line)
        used += len(line) + 1
    if left:
        out.append(f"[{left} more change(s) not listed, to keep this tally within "
                   f"{LEDGER_TALLY_CHARS} characters]")
    return out


# ── added steps ─────────────────────────────────────────────────────────────


#: Node kinds that only route (a fork and its join): not listed as added steps.
PLUMBING_KINDS = ("fork", "join")


def added_steps(parent_state: Mapping[str, Any] | None,
                child_state: Mapping[str, Any] | None) -> list[tuple[str, str]]:
    """The steps the child has that its parent does not, as ``(id, kind)`` in the
    child's graph order: whatever edit made them (an insert, a split's halves, a
    fork's branches, a loop's gate). A fork and its join only route, so they are left
    out (``PLUMBING_KINDS``)."""
    def nodes(state: Mapping[str, Any] | None) -> Mapping[str, Any]:
        return ((state or {}).get("graph") or {}).get("nodes") or {}

    before = nodes(parent_state)
    return [(str(node_id), _node_kind(node)) for node_id, node in nodes(child_state).items()
            if node_id not in before and _node_kind(node) not in PLUMBING_KINDS]


def _named_inputs(edits: Any, graph: Any, state: Mapping[str, Any]) -> set[str]:
    """The inputs a proposal's edits name themselves: every slot of a text they wrote, and
    everything a 'sees' they gave names, in any form the edit layer takes
    (`core_ops.visibility.sees_names`, on the graph the edits made)."""
    from refactory_dsh.nn.core_ops._common import _written_slots
    from refactory_dsh.nn.core_ops.visibility import sees_names

    def sees(value: Any) -> set[str]:
        if isinstance(value, Mapping):
            own = sees_names(graph, state, value["sees"]) if value.get("sees") is not None \
                else set()
            return own.union(*(sees(item) for item in value.values()))
        if isinstance(value, (list, tuple)):
            return set().union(*(sees(item) for item in value))
        return set()

    return _written_slots(list(edits or ())) | sees(list(edits or ()))


def trial_holds(parent_state: Mapping[str, Any] | None,
                child_state: Mapping[str, Any] | None,
                edits: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """What a structure step's trial holds its proposal to (`items.hold_trial`): only what
    the proposal introduced. ``slots``: by agent step, the slots of the prompt it sends
    that the parent's prompt for that step had not; of an added step, those the proposal
    named itself (``edits``: in a text it wrote, or a 'sees') or whose fact a step it added
    makes -- not an input the platform copied to the new step from a step of the parent;
    ``fillers``: the step that declares each fact of the child; ``code``: the code steps
    it added or changed (their declaration or their code), and ``needs``: what each reads, and what
    the steps that make that read, back to the start; ``gates``: the gates it added.
    Nothing for a state whose graph does not parse."""
    from refactory_dsh import snippet
    from refactory_dsh.nn.graph import Graph
    from refactory_dsh.nn.validate import template_names

    def knobs(state: Mapping[str, Any] | None) -> dict[str, Any]:
        return {name: entry.get("value") for name, entry in ((state or {}).get("knobs") or {}).items()
                if isinstance(entry, Mapping)}

    try:
        before = Graph.from_state((parent_state or {}).get("graph") or {})
        after = Graph.from_state((child_state or {}).get("graph") or {})
    except Exception:  # noqa: BLE001 - a graph that does not parse is refused elsewhere
        return {}
    old, new = knobs(parent_state), knobs(child_state)

    def slots(node: Any, values: Mapping[str, Any]) -> set[str]:
        return set(template_names(str(node.bound("prompt_template", values) or "")))

    def code(node: Any, values: Mapping[str, Any]) -> tuple[Any, Any]:
        return node.to_state(), node.bound("code", values)

    put: dict[str, list[str]] = {}
    changed: list[str] = []
    fillers: dict[str, str] = {}
    own = _named_inputs(edits, after, child_state or {}) | {fact for node in after.nodes.values()
                                  if node.id not in before.nodes for fact in node.produces}
    for node in after.nodes.values():
        was = before.nodes.get(node.id)
        if node.kind == "agent":
            added = slots(node, new) - (slots(was, old) if was is not None else set())
            if was is None:
                added &= own
            if added:
                put[node.id] = sorted(added)
        elif node.kind == "op" and snippet.is_code_node(node) \
                and (was is None or code(was, old) != code(node, new)):
            changed.append(node.id)
        for fact in node.produces:
            fillers.setdefault(fact, node.id)
    from refactory_dsh.nn.validate import consumed

    def reads(node: Any) -> set[str]:
        try:
            return {name for _kind, name in consumed(node, new)}
        except Exception:  # noqa: BLE001 - a node that cannot be read is the validator's to say
            return set()

    makers: dict[str, list[Any]] = {}
    for node in after.nodes.values():
        for name in (*node.writes, *node.produces):
            makers.setdefault(name, []).append(node)
    needs: dict[str, list[str]] = {}
    for step in changed:
        # What it reads, and what the steps that make that read, and so on back: a step
        # that crashed anywhere before its inputs leaves it without them.
        found, queue, asked = set(), list(reads(after.nodes[step])), {step}
        while queue:
            name = queue.pop()
            if name in found:
                continue
            found.add(name)
            for maker in makers.get(name, ()):
                if maker.id not in asked:
                    asked.add(maker.id)
                    queue.extend(reads(maker))
        needs[step] = sorted(found)
    return {"slots": put, "fillers": fillers, "code": sorted(changed), "needs": needs,
            "gates": added_gates(parent_state, child_state)}


def added_gates(parent_state: Mapping[str, Any] | None,
                child_state: Mapping[str, Any] | None) -> list[str]:
    """The gates a proposal added: those of the child's graph the parent's has not."""
    before = ((parent_state or {}).get("graph") or {}).get("nodes") or {}
    after = ((child_state or {}).get("graph") or {}).get("nodes") or {}
    return sorted(name for name, node in after.items() if name not in before
                  and isinstance(node, Mapping) and node.get("kind") == "gate")


def _final_output(record: Mapping[str, Any]) -> str | None:
    """The last recorded step output of an item, whitespace-normalised; ``None`` when
    the item recorded none."""
    exchanges = [e for e in record.get("exchanges") or () if isinstance(e, Mapping)]
    if not exchanges:
        return None
    return " ".join(str(exchanges[-1].get("response") or "").split())


def _answer(record: Mapping[str, Any]) -> str | None:
    """The answer the grader read for an item (its record's ``prediction``), whitespace-
    and case-normalised and not parsed any further; ``None`` when none is recorded."""
    value = record.get("prediction")
    if value is None:
        return None
    return " ".join(str(value).split()).lower()


def _numbers(exchanges: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> list[float]:
    out = []
    for exchange in exchanges:
        for key in keys:
            value = exchange.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                out.append(float(value))
                break
    return out


_FACT = re.compile(r"\{\{\s*([A-Za-z_][\w.-]*)\s*\}\}")


def downstream(graph: Mapping[str, Any] | None, step: str) -> set[str] | None:
    """The steps that read what ``step`` writes or produces, directly or through other
    steps (a file in ``reads``/``required_reads``, a fact in ``inputs`` or as a
    ``{{name}}`` in a prompt), from a state's graph; ``None`` without one."""
    nodes = ((graph or {}).get("graph") or {}).get("nodes") if graph else None
    if not isinstance(nodes, Mapping) or step not in nodes:
        return None

    def outputs(node: Mapping[str, Any]) -> set[str]:
        return {str(v) for key in ("writes", "produces") for v in node.get(key) or ()}

    def inputs(node: Mapping[str, Any]) -> set[str]:
        names = {str(v) for key in ("reads", "required_reads", "inputs")
                 for v in node.get(key) or ()}
        for key in ("prompt_template", "system_prompt_template"):
            names |= set(_FACT.findall(str(node.get(key) or "")))
        return names

    found: set[str] = set()
    frontier = outputs(nodes[step])
    while frontier:
        nxt: set[str] = set()
        for node_id, node in nodes.items():
            if node_id == step or node_id in found or not isinstance(node, Mapping):
                continue
            if inputs(node) & frontier:
                found.add(str(node_id))
                nxt |= outputs(node)
        frontier = nxt
    return found


def step_evidence(step: str, *, parent_records: Sequence[Mapping[str, Any]] | None,
                  child_records: Sequence[Mapping[str, Any]] | None,
                  items: int = STEP_REVIEW_ITEMS,
                  graph: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """What the child's train records show of one added step, against its parent on the
    train items both were scored on: the candidate's fixed and broken items, how many
    shared items' final answer changed (the ``prediction`` the grader read, whitespace-
    and case-normalised; where either item recorded none, the final step's output text,
    whitespace-normalised, counted apart), the
    step's median duration and tokens when its records carry them, and up to ``items``
    samples of what the step was given, what it wrote and what the next recorded step that
    reads its output wrote (by ``graph``'s data flow, so a sibling fork branch is not
    taken for it; without a graph, the next recorded step), changed outcomes first, then
    by id."""
    readers = downstream(graph, step)
    change = edit_change(parent_records, child_records)
    parent, child = _by_item(parent_records), _by_item(child_records)
    shared = sorted(set(parent) & set(child))
    # Reasoning text differs between runs on nearly every item, so the answer the grader
    # read is compared; the output text only for items that recorded no answer.
    compared = changed = text_compared = text_changed = 0
    flipped: set[str] = set()
    for item in shared:
        before, after = _answer(parent[item]), _answer(child[item])
        if before is not None and after is not None:
            compared += 1
            changed += before != after
            if before != after:
                flipped.add(item)
            continue
        before, after = _final_output(parent[item]), _final_output(child[item])
        if before is None or after is None:
            continue
        text_compared += 1
        text_changed += before != after
        if before != after:
            flipped.add(item)
    ran = []
    for item in sorted(child):
        exchanges = [e for e in child[item].get("exchanges") or () if isinstance(e, Mapping)]
        at = next((i for i, e in enumerate(exchanges) if e.get("node") == step), None)
        if at is not None:
            ran.append((item, exchanges, at))
    own = [exchanges[at] for _item, exchanges, at in ran]
    durations = _numbers(own, ("duration_s", "elapsed_s", "wall_s"))
    tokens = _numbers(own, ("output_tokens", "tokens"))
    order = {item: rank for rank, item in enumerate([*change["fixed"], *change["broken"]])}
    samples = []
    for item, exchanges, at in sorted(ran, key=lambda r: (order.get(r[0], len(order)), r[0]))[:items]:
        later = exchanges[at + 1:]
        after = next((e for e in later if readers is None or e.get("node") in readers), None)
        samples.append({
            "item": item,
            "input": str(exchanges[at].get("prompt") or ""),
            "output": str(exchanges[at].get("response") or ""),
            "next_step": str(after.get("node") or "") if after else "",
            "next_output": str(after.get("response") or "") if after else "",
        })
    visits = {item: [v for v in child[item].get("steps") or ()
                     if isinstance(v, Mapping) and v.get("node") == step]
              for item in sorted(child)}
    visits = {item: found for item, found in visits.items() if found}
    return {
        "step": step, "shared": change["shared"], "fixed": len(change["fixed"]),
        "broken": len(change["broken"]), "compared": compared, "final_changed": changed,
        "text_compared": text_compared, "text_changed": text_changed,
        "ran": len(ran),
        "median_s": round(statistics.median(durations), 1) if durations else None,
        "median_tokens": round(statistics.median(tokens)) if tokens else None,
        "samples": samples,
        **({"instructions": instructions} if samples and (instructions := step_instructions(
            graph, step)) else {}),
        **({"own_text": written[0], "appended": written[1]}
           if samples and (written := step_appended(graph, step))[1] else {}),
        **({"visits": _visit_facts(visits, set(parent), flipped, change)} if visits else {}),
        **({"decision": True} if samples and decision_step(graph, step, samples) else {}),
    }


def step_instructions(state: Mapping[str, Any] | None, step: str) -> str:
    """A step's own system prompt as the candidate runs it: the value of the knob its
    ``system_prompt_template`` is bound to, else the template; empty without one."""
    nodes = ((state or {}).get("graph") or {}).get("nodes") or {}
    node = nodes.get(step) if isinstance(nodes, Mapping) else None
    if not isinstance(node, Mapping):
        return ""
    knobs = (state or {}).get("knobs") or {}
    for bound, knob in node.get("field_bindings") or ():
        value = (knobs.get(knob) or {}).get("value") if isinstance(knobs, Mapping) else None
        if bound == "system_prompt_template" and isinstance(value, str):
            return value.strip()
    return str(node.get("system_prompt_template") or "").strip()


def fit_samples(samples: Sequence[Mapping[str, Any]], room: int = STEP_REVIEW_ROOM
                ) -> list[dict[str, Any]]:
    """A review's samples with their texts whole when together they fit ``room``; else
    the longest cut head and tail to one length (water-filling, `analysts.item_cap`,
    never below ``STEP_REVIEW_FLOOR``), each cut saying how much it left out."""
    from .analysts import item_cap

    keys = ("input", "output", "next_output")
    lengths = [len(str(s.get(key) or "")) for s in samples for key in keys]
    # Each cut says how much it left out: room for that line too.
    marks = sum(1 for n in lengths if n) * len("\n[... 0000000 characters omitted ...]\n")
    cap = None if sum(lengths) <= room else item_cap(lengths, room - marks,
                                                      floor=STEP_REVIEW_FLOOR)
    if cap is None:
        return [dict(s) for s in samples]
    return [{**s, **{key: _clip_middle(s.get(key), cap) for key in keys if s.get(key)}}
            for s in samples]


def decision_step(graph: Mapping[str, Any] | None, step: str,
                  samples: Sequence[Mapping[str, Any]] = ()) -> bool:
    """Whether ``step`` makes the pipeline's decision: something reads what it wrote (or
    it ends the data pass, for the grader to read) but no model step does, directly,
    through other steps (by ``graph``'s data flow) or handed it by a code gate's reloop
    (`handed_to`), and on the sampled items no other step's model call followed it. Its
    job is to settle on an answer, so whether it repeats its inputs' wording says little;
    whether it decides as they recommended says what it adds."""
    readers = downstream(graph, step)
    if readers is None:
        return False
    nodes = ((graph or {}).get("graph") or {}).get("nodes") or {}
    if not readers and not ends_pass(graph, step):
        return False  # what it writes reaches no step and is not the pass's end
    if any(_node_kind(nodes.get(reader)) == "agent" for reader in {*readers, *handed_to(graph, step)}):
        return False
    return all(not sample.get("next_step") for sample in samples)


def ends_pass(state: Mapping[str, Any] | None, step: str) -> bool:
    """Whether ``step`` ends the pass the grader reads: a data node's ``subgraph_exit``;
    in a graph with no data node declaring one, a step no edge leaves (the graph's own
    end, whose output the scorer reads)."""
    graph = (state or {}).get("graph") or {}
    nodes = graph.get("nodes") or {}
    exits = {node.get("subgraph_exit") for node in nodes.values()
             if isinstance(node, Mapping) and node.get("kind") == "data"
             and node.get("subgraph_exit")}
    if exits:
        return step in exits
    return step in nodes and not any(isinstance(edge, Mapping) and edge.get("source") == step
                                     for edge in graph.get("edges") or ())


def handed_to(state: Mapping[str, Any] | None, step: str) -> set[str]:
    """The other agents a code gate's reloop hands a file ``step`` (or a step after it)
    wrote, though they do not read it (`nn.loops.blind_reloops`, `run.with_unseen_reads`):
    at run time they are given what it wrote."""
    from refactory_dsh.nn import Graph
    from refactory_dsh.nn.loops import blind_reloops, loop_edges

    try:
        graph = Graph.from_state(dict((state or {}).get("graph") or {}))
        knobs = {name: (spec or {}).get("value")
                 for name, spec in ((state or {}).get("knobs") or {}).items()
                 if isinstance(spec, Mapping)}
        unseen = blind_reloops(graph, knobs)
        reloops = loop_edges(graph)
    except Exception:  # noqa: BLE001 - a graph that cannot be built hands nothing over
        return set()
    after = {step, *(downstream(state, step) or ())}
    written = {name for node_id in after if node_id in graph.nodes
               for name in graph.nodes[node_id].writes}
    return {target for gate, target, condition in reloops
            if target != step and written & set(
                (unseen.get(gate) or {}).get(condition.strip().lower()) or ())}


#: The most item ids a code step's or gate's line names per group.
VISIT_IDS = 8


def _visit_facts(visits: Mapping[str, Sequence[Mapping[str, Any]]], in_parent: set[str],
                 flipped: set[str], change: Mapping[str, Any]) -> dict[str, Any]:
    """What an added op or code gate did on each item it ran on, from the records'
    ``steps``: an op's items with output (``fired``) and without; a gate's items by its
    first verdict, and the items it was visited on more than once (``relooped``). Each
    group with its items' final-answer changes and fixed/broken against the parent (on
    items the parent was scored on too)."""
    fixed, broken = set(change.get("fixed") or ()), set(change.get("broken") or ())

    def group(items: Sequence[str]) -> dict[str, Any]:
        shared = [item for item in items if item in in_parent]
        return {"items": list(items), "shared": len(shared),
                "changed": sum(item in flipped for item in shared),
                "fixed": sum(item in fixed for item in shared),
                "broken": sum(item in broken for item in shared)}

    kind = "gate" if any(v.get("kind") == "gate" for vs in visits.values() for v in vs) else "op"
    out: dict[str, Any] = {"kind": kind, "ran": len(visits)}
    if kind == "op":
        fired = [item for item, vs in visits.items() if any(not v.get("empty") for v in vs)]
        out["fired"] = group(fired)
        out["silent"] = group([item for item in visits if item not in fired])
        outputs = {v.get("digest") for vs in visits.values() for v in vs if not v.get("empty")}
        out["distinct_outputs"] = len(outputs)
        example = next((v.get("output") for item in fired for v in visits[item]
                        if not v.get("empty") and v.get("output")), "")
        if example:
            out["example"] = _clip(example, STEP_REVIEW_QUOTE_CHARS)
        return out
    routes: dict[str, list[str]] = {}
    for item, vs in visits.items():
        routes.setdefault(str(vs[0].get("verdict") or "?"), []).append(item)
    out["routes"] = {label: group(items) for label, items in
                     sorted(routes.items(), key=lambda kv: (-len(kv[1]), kv[0]))}
    out["relooped"] = group([item for item, vs in visits.items() if len(vs) > 1])
    return out


STEP_REVIEW_SYSTEM = ("You review one step of an AI pipeline against what it was given. "
                      "You reply with JSON only.")


def review_prompt(entry: Mapping[str, Any], mode_name: str = "",
                  room: int = STEP_REVIEW_ROOM, policy: str = "") -> str:
    """The review call for one added step, within ``room`` characters with the system
    prompt (``STEP_REVIEW_SYSTEM``) counted: its input as sent, its output and the next
    step's output on up to ``STEP_REVIEW_ITEMS`` train items, and domain-free
    questions. The frame and the step's own instructions are counted first; the items'
    texts share the rest (`fit_samples`). When the instructions leave the items less
    than ``STEP_REVIEW_FLOOR`` characters each, the instructions are cut too (head and
    tail, the cut said), so a smaller ``room`` makes a shorter prompt. A decision step
    (``entry["decision"]``) is asked about instead (`decision_prompt`). ``policy`` is what
    the run's score measures (`base.objective_text`), said after the step's instructions."""
    if policy:
        entry = {**entry, "policy": policy}
    build = decision_prompt if entry.get("decision") else _review_text
    samples = list(entry.get("samples") or ())
    blank = [{**sample, "input": "", "output": "", "next_output": ""} for sample in samples]
    room = max(0, room - len(STEP_REVIEW_SYSTEM))
    frame = len(build(entry, mode_name, blank))
    texts = sum(1 for s in samples for key in ("input", "output", "next_output") if s.get(key))
    least = texts * (STEP_REVIEW_FLOOR + len("\n[... 0000000 characters omitted ...]\n"))
    instructions = str(entry.get("instructions") or "")
    if instructions and frame + least > room:
        # The instructions crowd the items out: cut them to what the room leaves.
        mark = len("\n[... 0000000 characters omitted ...]\n")
        keep = max(STEP_REVIEW_FLOOR, len(instructions) - (frame + least - room) - mark)
        entry = {**entry, "instructions": _clip_middle(instructions, keep)}
        frame = len(build(entry, mode_name, blank))
    return build(entry, mode_name, fit_samples(samples, max(0, room - frame)))


def _review_text(entry: Mapping[str, Any], mode_name: str,
                 samples: Sequence[Mapping[str, Any]]) -> str:
    from .evidence import dedup_texts, fenced

    step = entry.get("step")
    blocks = []
    # What a later item's prompt shares with an earlier one's is said as where it was.
    given = dedup_texts([str(s.get("input") or "") for s in samples],
                        [f"item {s.get('item')}'s prompt" for s in samples])
    for sample, sent in zip(samples, given):
        # Each text fenced, its heading lines escaped: nothing in it reads as a section here.
        block = [f"## Item {sample.get('item')}",
                 f"### What `{step}` was given (its prompt as sent)", *fenced(sent or "(empty)"),
                 f"### What `{step}` wrote", *fenced(sample.get("output") or "(empty)")]
        if sample.get("next_step"):
            block += [f"### What the next step that reads it, `{sample['next_step']}`, wrote",
                      *fenced(sample.get("next_output") or "(empty)")]
        else:
            block.append("(No recorded step after it reads what it wrote.)")
        blocks.append("\n".join(block))
    return "\n\n".join([
        f"# Reviewing an added step: `{step}`",
        (f"Mode: `{mode_name}`. " if mode_name else "")
        + f"Candidate `{entry.get('candidate')}` added the {entry.get('node_kind') or ''} step "
        f"`{step}` to the pipeline ({entry.get('kind')}). Below, on {len(blocks)} train "
        "item(s), is what the step was given, what it wrote, and what the next step that "
        "reads its output wrote.",
        *_instructions_block(entry),
        *([str(entry["policy"])] if entry.get("policy") else []),
        "Compare the step's output with what it was given: does it contain facts, checks, "
        "computations or alternatives its inputs lacked? Then look at the next step's "
        "output: does it use what this step wrote? Judge the step's own contribution, not "
        "whether the final answer is right, and do not solve the items yourself. A step "
        "whose job is to check, verify or vote (a judge, a verifier, a selector among "
        "attempts) and that confirms a right answer, or parallel attempts that agree, adds "
        "that confirmation: that is adds_new_work when it checked something, not "
        "restates_inputs.",
        *blocks,
        "## Answer\nWrite one JSON object and nothing else:\n\n"
        '{"verdict": "adds_new_work" | "restates_inputs" | "contradicts_inputs" | "no_effect",\n'
        ' "example": "<a short verbatim quote from the step\'s output that shows it>",\n'
        ' "note": "<one sentence>"}\n\n'
        "- adds_new_work: its output holds facts, checks, computations or alternatives its "
        "inputs lacked.\n"
        "- restates_inputs: its job was to produce something new (an analysis, an attempt, "
        "a revision) and its output mostly repeats or rephrases what it was given.\n"
        "- contradicts_inputs: its output disagrees with what it was given (say what about "
        "in the note).\n"
        "- no_effect: the next step does not use what it wrote, or there is nothing to "
        "judge.",
    ])


def step_appended(state: Mapping[str, Any] | None, step: str) -> tuple[str, str]:
    """A step's prompt text as written for it and what the system appended to it (the
    verdict rule it appends to a judge's prompt, `core_ops.system_appended`); ``("", "")``
    when the system appended nothing -- for any step that is not a judge (the agent right
    before a verdict gate only that gate reads, `pipeline_view`), whatever its text."""
    from refactory_dsh.nn import pipeline_view
    from refactory_dsh.nn.core_ops import system_appended

    nodes = ((state or {}).get("graph") or {}).get("nodes") or {}
    node = nodes.get(step) if isinstance(nodes, Mapping) else None
    if not isinstance(node, Mapping) or step not in pipeline_view.judges(state or {}):
        return "", ""
    knobs = (state or {}).get("knobs") or {}
    text = str(node.get("prompt_template") or "")
    for bound, knob in node.get("field_bindings") or ():
        value = (knobs.get(knob) or {}).get("value") if isinstance(knobs, Mapping) else None
        if bound == "prompt_template" and isinstance(value, str):
            text = value
    own, appended = system_appended(text)
    return (own, appended) if appended else ("", "")


def _instructions_block(entry: Mapping[str, Any]) -> list[str]:
    """The reviewed step's own instructions (its system prompt), when it has any; and,
    when the system appended a rule to its prompt, its own text and the rule side by side,
    so the review can see whether they conflict."""
    out = []
    if entry.get("instructions"):
        out.append(f"## `{entry.get('step')}`'s own instructions (its system prompt)\n"
                   f"{entry['instructions']}")
    if entry.get("appended"):
        out.append(f"## `{entry.get('step')}`'s prompt as written, and what the system appended\n"
                   f"Its own text:\n{entry.get('own_text') or '(empty)'}\n\n"
                   f"Appended by the system after it:\n{entry['appended']}\n\n"
                   "If the two ask for different things (where the verdict goes, say), say so "
                   "in the note.")
    return out


def decision_prompt(entry: Mapping[str, Any], mode_name: str,
                    samples: Sequence[Mapping[str, Any]]) -> str:
    """The review call for an added decision step (`decision_step`): on each sampled
    item, what its inputs recommended and what it decided. Repeating the chosen answer
    is such a step's job, so the question is whether it ever decides otherwise."""
    step = entry.get("step")
    blocks = [f"## Item {sample.get('item')}\n"
              f"### What `{step}` was given (its prompt as sent)\n{sample.get('input') or '(empty)'}\n"
              f"### What `{step}` wrote\n{sample.get('output') or '(empty)'}"
              for sample in samples]
    return "\n\n".join([
        f"# Reviewing an added decision step: `{step}`",
        (f"Mode: `{mode_name}`. " if mode_name else "")
        + f"Candidate `{entry.get('candidate')}` added the {entry.get('node_kind') or ''} step "
        f"`{step}` to the pipeline ({entry.get('kind')}). No later model step reads what it "
        "writes: it makes the pipeline's decision, so repeating the chosen answer is its "
        f"job. Below, on {len(blocks)} train item(s), is what it was given and what it wrote.",
        *_instructions_block(entry),
        *([str(entry["policy"])] if entry.get("policy") else []),
        "For each item, say what its inputs recommended (the answer or decision the earlier "
        "steps' notes in its prompt point to; \"none\" when they disagree or recommend "
        "nothing) and what the step decided, and whether the two are the same. Judge the "
        "step's decision against its inputs, not whether it is right, and do not solve "
        "the items yourself.",
        *blocks,
        "## Answer\nWrite one JSON object and nothing else:\n\n"
        '{"items": [{"item": "<id>", "inputs_recommend": "<answer, or none>", '
        '"decided": "<answer>", "same": true | false}],\n'
        ' "example": "<a short verbatim quote from the step\'s output where it departs from '
        'its inputs, or empty>",\n'
        ' "note": "<one sentence>"}',
    ])


def parse_decision_review(payload: Any) -> dict[str, Any]:
    """A decision step's review: of the items whose inputs recommended something, on
    how many (``agree`` of ``of``) it decided the same; its verdict from
    ``DECISION_VERDICTS``. Raises ``ValueError`` on an answer without an items list."""
    if not isinstance(payload, Mapping) or not isinstance(payload.get("items"), list):
        raise ValueError('the decision review has no "items" list')
    rows = [row for row in payload["items"] if isinstance(row, Mapping)]
    if not rows:
        raise ValueError('the decision review\'s "items" list is empty')
    clear = [row for row in rows
             if str(row.get("inputs_recommend") or "").strip().lower() not in ("", "none")]
    agree = sum(row.get("same") is True for row in clear)
    verdict = ("no_recommendation" if not clear else
               "follows_inputs" if agree == len(clear) else "overrides_inputs")
    return {"verdict": verdict, "agree": agree, "of": len(clear), "items": len(rows),
            "example": _clip(payload.get("example"), STEP_REVIEW_QUOTE_CHARS),
            "note": _clip(payload.get("note"), STEP_REVIEW_NOTE_CHARS)}


def parse_review(payload: Any) -> dict[str, Any]:
    """A review answer, checked: a verdict from ``STEP_VERDICTS`` and a bounded example
    and note, or a kept decision review (`parse_decision_review`) as it was stored.
    Raises ``ValueError`` on an answer without a known verdict."""
    if not isinstance(payload, Mapping):
        raise ValueError("the review is not a JSON object")
    if payload.get("verdict") in DECISION_VERDICTS and all(
            isinstance(payload.get(key), int) for key in ("agree", "of", "items")):
        return {key: payload[key] for key in ("verdict", "agree", "of", "items")} | {
            "example": _clip(payload.get("example"), STEP_REVIEW_QUOTE_CHARS),
            "note": _clip(payload.get("note"), STEP_REVIEW_NOTE_CHARS)}
    verdict = re.sub(r"[\s-]+", "_", str(payload.get("verdict") or "").strip().lower())
    if verdict not in STEP_VERDICTS:
        raise ValueError(f"unknown verdict {payload.get('verdict')!r}; expected one of "
                         + ", ".join(STEP_VERDICTS))
    return {"verdict": verdict,
            "example": _clip(payload.get("example"), STEP_REVIEW_QUOTE_CHARS),
            "note": _clip(payload.get("note"), STEP_REVIEW_NOTE_CHARS)}


def step_review_lines(entries: Sequence[Mapping[str, Any]], *,
                      chars: int = STEP_REVIEW_CHARS) -> list[str]:
    """"Did the added steps contribute?": one entry per step the last round's candidates
    added, with its train counts and its review; nothing for none."""
    if not entries:
        return []
    lines = ["## Did the added steps contribute?",
             "Each step a candidate of the last round added, on the train items it shares "
             "with its parent: the candidate's fixed/broken items, how often the final answer "
             "(what the grader read) changed, and a reviewer's verdict (one call per step, on up to "
             f"{STEP_REVIEW_ITEMS} train items) on whether the step's output holds facts, "
             "checks, computations or alternatives its inputs lacked. A step whose job was to "
             "produce something new and that only restates its inputs adds little; a check, "
             "verify or vote step that confirms an answer, or parallel attempts that agree, "
             "is not restating. A step that makes the "
             "decision (no later model step reads it) is judged instead by how often it "
             "decides as its inputs recommended. A code step or gate gets no reviewer: its "
             "measured behaviour is shown (on which items a code step gave output or a gate "
             "routed each way or relooped, and how the final answer moved on them)."]
    used, compact = sum(len(line) + 1 for line in lines), 0
    for entry in entries:
        head = (f"- `{entry.get('step')}` ({entry.get('node_kind') or 'step'}, added by "
                f"{entry.get('candidate')}, {entry.get('kind')}"
                + (f"; gate {entry['gate']}" if entry.get("gate") else "") + "): ")
        if entry.get("same_seed") is False:
            facts = ["fixed/broken and answer changes n/a (different seed: the parent was not "
                     "scored in the round this candidate was evaluated)"]
        elif entry.get("shared"):
            facts = [f"{entry.get('fixed')} fixed / {entry.get('broken')} broken on "
                     f"{entry.get('shared')} shared train item(s)"]
        else:
            facts = ["no train item shared with its parent"]
        if entry.get("compared"):
            share = entry["final_changed"] / entry["compared"]
            facts.append(f"final answer changed on {entry['final_changed']}/{entry['compared']} "
                         f"({share:.0%}; the answer the grader read)")
        if entry.get("text_compared"):
            share = entry["text_changed"] / entry["text_compared"]
            facts.append(f"final output text changed on {entry['text_changed']}/"
                         f"{entry['text_compared']} ({share:.0%}; "
                         + ("items that recorded no answer, so " if entry.get("compared") else
                            "no answer recorded, so ")
                         + "the last step's output text was compared)")
        if entry.get("median_s") is not None:
            facts.append(f"median {entry['median_s']} s")
        if entry.get("median_tokens") is not None:
            facts.append(f"median {entry['median_tokens']} tokens")
        if isinstance(entry.get("visits"), Mapping):
            facts.append(visit_text(entry["visits"], entry.get("same_seed") is not False))
        review = entry.get("review")
        if isinstance(review, Mapping):
            said = f"review: {_verdict_text(review)}"
            if review.get("example"):
                said += f' -- "{quoted(review["example"])}"'
            if review.get("note"):
                said += f" -- {quoted(review['note'])}"
        elif entry.get("review_error"):
            said = f"review: not available ({_clip(entry['review_error'], 160)})"
        elif entry.get("visits"):
            said = "no reviewer (a code step or gate: the measured behaviour above)"
        elif not entry.get("ran"):
            said = ("review: none (the step recorded no model call and its records hold no "
                    "visit of it: a fork or join step, a step that never ran, or records "
                    "made before visits were kept)")
        else:
            said = "review: none (more added steps than are reviewed per round)"
        line = head + "; ".join(facts) + "; " + said
        if used + len(line) + 1 > chars:
            # Past the section's room: what each remaining step did, in one short line.
            line = (f"- `{entry.get('step')}` (added by {entry.get('candidate')}): "
                    + ("n/a (different seed)" if entry.get("same_seed") is False else
                       f"{entry.get('fixed')} fixed / {entry.get('broken')} broken")
                    + (f"; final answer changed {entry['final_changed']}/{entry['compared']}"
                       if entry.get("compared") and entry.get("same_seed") is not False else "")
                    + (f"; review: {_verdict_text(review)}" if isinstance(review, Mapping)
                       else ""))
            if not compact:
                lines.append(f"(The section is kept within {chars} characters: the remaining "
                             "steps in one line each.)")
            compact += 1
        lines.append(line)
        used += len(line) + 1
    return lines


def _verdict_text(review: Mapping[str, Any]) -> str:
    """A review's verdict as shown: a decision step's says how often it decided as its
    inputs recommended."""
    if review.get("verdict") in DECISION_VERDICTS:
        if not review.get("of"):
            return (f"no_recommendation (its inputs recommended no one answer on any of the "
                    f"{review.get('items')} item(s) read)")
        return (f"{review['verdict']} (decides as its inputs recommended on {review['agree']} "
                f"of {review['of']} item(s) where they recommended one)")
    return str(review.get("verdict"))


def _ids(items: Sequence[str]) -> str:
    shown = ", ".join(items[:VISIT_IDS])
    return shown + (f" and {len(items) - VISIT_IDS} more" if len(items) > VISIT_IDS else "")


def _moved(group: Mapping[str, Any], counts: bool) -> str:
    """How the final answer moved on a group's items shared with the parent."""
    if not counts:
        return ""
    if not group.get("shared"):
        return " (none shared with the parent)"
    return (f" (final answer changed on {group['changed']}/{group['shared']}; "
            f"{group['fixed']} fixed / {group['broken']} broken)")


def visit_text(visits: Mapping[str, Any], counts: bool = True) -> str:
    """An added code step's or gate's measured behaviour (`_visit_facts`), in one clause:
    on which items it gave output or routed each way, and how the final answer moved
    there; ``counts`` off (a parent scored on another seed) leaves the movement out."""
    ran = visits.get("ran", 0)
    if visits.get("kind") == "gate":
        routes = [f"`{label}` on {len(group['items'])}: {_ids(group['items'])}"
                  + _moved(group, counts)
                  for label, group in (visits.get("routes") or {}).items()]
        relooped = visits.get("relooped") or {}
        text = (f"ran on {ran} item(s); first verdict " + "; ".join(routes)
                + f"; relooped (visited more than once) on {len(relooped.get('items') or ())}")
        if relooped.get("items"):
            text += f": {_ids(relooped['items'])}" + _moved(relooped, counts)
        return text
    fired, silent = visits.get("fired") or {}, visits.get("silent") or {}
    text = f"gave output on {len(fired.get('items') or ())} of {ran} item(s) it ran on"
    if fired.get("items"):
        text += (f": {_ids(fired['items'])}" + _moved(fired, counts)
                 + f", {visits.get('distinct_outputs', 0)} distinct output(s)")
        if visits.get("example"):
            text += f', e.g. "{quoted(visits["example"])}"'
    if silent.get("items"):
        text += f"; empty output on {len(silent['items'])}" + _moved(silent, counts)
    return text


def review_key(prompt: str) -> str:
    import hashlib

    return hashlib.sha256(prompt.encode()).hexdigest()


def stored_review(text: str) -> dict[str, Any] | None:
    try:
        saved = json.loads(text)
    except json.JSONDecodeError:
        return None
    try:
        return parse_review(saved)
    except ValueError:
        return None


#: The paragraph ``structure_guidance`` adds under "How nodes compose".
STRUCTURE_GUIDANCE = (
    "What makes a new step pay off depends on the failure it addresses. For example, a "
    "step can add an independent attempt that does not see earlier steps' conclusions, "
    "several attempts combined by a vote or a check, a deterministic computation or check "
    "in code, a retry sent back with a specific reason, a critic of an earlier step's "
    "work, or a step that reformats or summarises for the next one. Design a structural "
    "change from the evidence as you would a prompt edit: which failure it addresses, how "
    "it changes what each step sees or how the work is done, and what it should change in "
    "the results. Choose between a prompt edit and a structural change by which one "
    "addresses the cause you diagnosed; neither is the safer default.")
