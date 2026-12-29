from __future__ import annotations

import re
from typing import Any, Collection, Mapping, Sequence

from refactory_dsh.nn.graph import Graph

from ._common import FILES_HEADING, NOT_GIVEN, TASK, _Refused
from .state import _available, _grader_side, _outputs, _task_inputs


def _readable(graph: Graph, state: Mapping[str, Any], names: set[tuple[str, str]]
              ) -> set[tuple[str, str]]:
    """``names`` less what grading made (rule V17) and less knobs."""
    knobs = set(state.get("knobs") or {})
    return {(kind, name) for kind, name in names - _grader_side(graph, state)
            if not (kind == "fact" and name in knobs)}


def _no_task(graph: Graph, state: Mapping[str, Any], there: set[tuple[str, str]]) -> str:
    """Why ``"task"`` gives nothing before a step, naming each op that does not declare
    which outputs carry its knobs and whose declaring none of them would give the step
    something (so all its outputs count as carrying its knobs only for want of it)."""
    from dataclasses import replace

    undeclared = []
    for node in graph.nodes.values():
        if node.kind != "op" or node.knob_outputs is not None or not node.knobs:
            continue
        trial = graph.copy()
        trial.nodes[node.id] = replace(node, knob_outputs={
            out: () for out in [*node.writes, *node.produces]})
        if _task_inputs(trial, state) & there:
            undeclared.append(node.id)
    why = ("\"task\" gives nothing before this step: no fact or file there is free of a "
           "step's output and of a knob's text, so the step would see nothing")
    if undeclared:
        ops = ", ".join(sorted(undeclared))
        return (f"{why}. Op {ops} reads a knob and does not declare which of its outputs "
                "carry it, so every output counts as carrying it; the mode can declare "
                f"knob_outputs ({{output: [knobs]}}) on {ops}. Until then, name the facts or "
                "steps the new step sees")
    return f"{why}; name the facts or steps it sees"


#: How many of the names a new step could see a refusal lists.
SEES_NAMES_SHOWN = 24


#: How many valid "after" anchors a placement hint lists.
_PLACEMENT_SHOWN = 6


def _producers_of(graph: Graph, name: str) -> list[str]:
    """Step ids that write or produce ``name`` (file or fact)."""
    return sorted(node_id for node_id, node in graph.nodes.items()
                  if name in node.writes or name in node.produces)


def _placement_anchors(graph: Graph, name: str, kind: str | None = None, *,
                       keys: set[tuple[str, str]] | None = None) -> list[str]:
    """Step ids where ``"after": id`` would put the new step where ``name`` is there on
    every path: ``name`` is in ``avail[id] | _outputs(id)`` and ``id`` is on a
    start-to-terminal path.  When ``kind`` is given, only ``("file", name)`` or
    ``("fact", name)`` is checked; otherwise both.  ``keys`` overrides both."""
    avail = _available(graph)
    if keys is None:
        keys = {(kind, name)} if kind else {("file", name), ("fact", name)}
    reachable = graph.reachable()
    return sorted(node_id for node_id in graph.nodes
                  if node_id in reachable
                  and keys & (avail.get(node_id, set()) | _outputs(graph.nodes[node_id])))


def _missing_edge_hint(graph: Graph, name: str,
                       kind: str | None = None, *,
                       keys: set[tuple[str, str]] | None = None) -> str:
    """Name one in-edge whose predecessor does not carry ``name``, to show which path
    is missing.  Returns a human-readable fragment like ``"has_case --skip--> finalize"``
    or an empty string when no such edge is found (should not happen when ``name`` is
    genuinely missing from ``there``)."""
    if keys is None:
        keys = {(kind, name)} if kind else {("file", name), ("fact", name)}
    avail = _available(graph)
    for node_id in graph.nodes:
        node_avail = avail.get(node_id, set())
        if keys & node_avail:
            continue
        for edge in graph.in_edges(node_id):
            source_left = avail.get(edge.source, set()) | _outputs(graph.nodes[edge.source])
            if not (keys & source_left):
                label = edge.condition or ""
                arrow = f" --{label}-->" if label else " -->"
                return f"{edge.source}{arrow} {node_id}"
    for node in graph.nodes.values():
        if node.kind == "fork":
            for target in node.targets:
                target_avail = avail.get(target, set())
                if not (keys & target_avail):
                    return f"{node.id} --> {target} (branch)"
    return ""


def _not_on_every_path_hint(graph: Graph, name: str,
                            kind: str | None = None, *,
                            keys: set[tuple[str, str]] | None = None) -> str:
    """A compact hint for a ``sees`` name that exists in the graph but is not in ``there``
    on every path: who produces it, one missing edge, and valid placements.

    ``keys`` overrides the ``(kind, name)`` pairs used for the availability check (for a
    step id whose outputs are a known set, not necessarily named after the step).
    """
    producers = _producers_of(graph, name)
    parts: list[str] = []
    if producers:
        shown = producers[:_PLACEMENT_SHOWN]
        more = f" (+{len(producers) - _PLACEMENT_SHOWN} more)" \
            if len(producers) > _PLACEMENT_SHOWN else ""
        parts.append(f"produced by {', '.join(shown)}{more}")
    edge = _missing_edge_hint(graph, name, kind, keys=keys)
    if edge:
        parts.append(f"missing on the {edge} path")
    anchors = _placement_anchors(graph, name, kind, keys=keys)
    if anchors:
        shown = anchors[:_PLACEMENT_SHOWN]
        more = f" (+{len(anchors) - _PLACEMENT_SHOWN} more)" \
            if len(anchors) > _PLACEMENT_SHOWN else ""
        parts.append(f"\"after\" one of [{', '.join(shown)}{more}] would reach it")
    elif producers:
        parts.append("no placement puts it on every path")
    return "; ".join(parts)


def _sees_list(sees: Any) -> list[str]:
    """A 'sees' as the list it is: one name alone is a list of it. Refused for any other
    form."""
    if isinstance(sees, str):
        sees = [sees]
    if not isinstance(sees, list) or not all(isinstance(s, str) for s in sees):
        raise _Refused("'sees' is a list of \"task\", step ids, and fact or file names "
                       "there before the new step")
    return sees


def sees_names(graph: Graph, state: Mapping[str, Any], sees: Any) -> set[str]:
    """Every fact and file name a 'sees' names, in each form `_seen` takes: "task" (the
    task's inputs), a step id (its outputs), a fact or file name; nothing for a form it
    refuses."""
    try:
        names = _sees_list(sees)
    except _Refused:
        return set()
    out: set[str] = set()
    for name in names:
        if name == TASK:
            out |= {key[1] for key in _task_inputs(graph, state)}
        elif name in graph.nodes:
            out |= {key[1] for key in _outputs(graph.nodes[name])}
        else:
            out.add(name)
    return out


def _seen(graph: Graph, state: Mapping[str, Any], there: set[tuple[str, str]],
          default: set[tuple[str, str]], sees: Any) -> list[tuple[str, str]]:
    """What a new (or rewired) step will see: ``default``, or what ``sees`` names, kept
    to what is there before it on every path, facts before files, each sorted."""
    from refactory_dsh.workspace import is_session_log

    def platform(key: tuple[str, str]) -> bool:
        # A sealed step's session log (`workspace.is_session_log`) is the platform's
        # record of that step's own session: it goes with its dispatch and is handed to
        # no other step, by a default or by 'sees' (`build._handed`, for what is written).
        return key[0] == "file" and is_session_log(key[1])

    if sees is None:
        chosen = {key for key in set(default) & there if not platform(key)}
    else:
        sees = _sees_list(sees)
        chosen = set()
        for name in sees:
            if name == TASK:
                task = _task_inputs(graph, state) & there
                if not task:
                    raise _Refused(_no_task(graph, state, there))
                chosen |= task
            elif name in graph.nodes:
                made = {key for key in _outputs(graph.nodes[name]) & there
                        if not platform(key)}
                if not made:
                    all_outputs = _outputs(graph.nodes[name])
                    hint = _not_on_every_path_hint(graph, name,
                                                   keys=all_outputs)
                    raise _Refused(
                        f"step {name!r}'s outputs are not there on every path to "
                        f"the new step, so it cannot see them ({hint}); 'sees' "
                        "requires every path to carry the name, even when the "
                        "step tolerates its absence")
                chosen |= made
            elif platform(("file", str(name))):
                raise _Refused(f"'sees' names {name!r}, the platform's record of one step's "
                               "own session, which is handed to no other step; name the "
                               "step, or a file or fact it makes")
            elif ("fact", name) in there or ("file", name) in there:
                chosen |= {key for key in (("fact", name), ("file", name)) if key in there}
            else:
                producers = _producers_of(graph, name)
                if producers:
                    hint = _not_on_every_path_hint(graph, name)
                    raise _Refused(
                        f"'sees' names {name!r}, which exists in the graph "
                        f"({hint}) but is not there before the new step on "
                        "every path; 'sees' requires every path to carry the "
                        "name, even when the step tolerates its absence")
                names = sorted({n for _k, n in _readable(graph, state, there)})
                shown = ", ".join(names[:SEES_NAMES_SHOWN]) + (
                    f" (+{len(names) - SEES_NAMES_SHOWN} more)"
                    if len(names) > SEES_NAMES_SHOWN else "")
                raise _Refused(f"'sees' names {name!r}, which is not \"task\", a step, "
                               "or a fact or file in the graph; no step produces it; "
                               f"there: {shown or 'nothing'}")
    chosen = _readable(graph, state, chosen)
    # An agent's reply is its first file and, when it declares one, its fact: the same
    # text twice. The fact is enough.
    for node in graph.nodes.values():
        if node.kind == "agent" and node.writes and node.produces \
                and any(("fact", f) in chosen for f in node.produces):
            chosen.discard(("file", node.writes[0]))
    return sorted(chosen, key=lambda key: (key[0] != "fact", key[1]))


#: What a refused unfilled slot says to do, for a new step's own text.
UNFILLED_FIX = "add the source to 'sees', or remove the slot from the prompt"


def _strip_unseen(text: str, keep: set[str], *, proposal: bool = False,
                  step_id: str = "", inherited: bool = False,
                  fix: str = UNFILLED_FIX, own: Collection[str] = (),
                  system: str = "") -> str:
    """``text`` with each ``{{name}}`` slot not in ``keep`` taken out: a line that is only
    the slot goes (with a heading line right above it), an inline one is said to be not
    given.

    When ``proposal`` is True (a proposal's structural edit, not an original-mode build),
    nothing is taken out that could be an instruction, and no slot is left for the step to
    read as "(not given to this step)": the edit is refused instead. For the proposer's
    own text that is any slot the step will not receive. For a prompt the step already
    has (``inherited``: a copy, a rewire that takes an input away, a removal that takes
    its maker away) the input's own section still goes (`_without_sections`), which is
    the edit asked for; any other slot is refused, and so is a prompt left with no
    instruction. ``own`` are slots of an inherited prompt that the proposal wrote itself
    (an earlier edit of it set that prompt): refused like its own text's. ``system`` is the step's system prompt: a
    prompt of sections alone is whole when the instruction is there. ``fix`` is what the
    refusal says to do."""
    from refactory_dsh.nn.validate import template_names

    unseen = {name for name in template_names(text) if name not in keep}
    if not unseen:
        return text
    if proposal:
        result = _without_sections(text, unseen - set(own)) if inherited else text
        left = {name for name in template_names(result) if name not in keep}
        if left:
            raise _Refused(_unfilled(left, step_id, fix))
        if not _instructs(result) and not _instructs(system):
            step_desc = f" of step {step_id!r}" if step_id else ""
            slots = ", ".join(f"{{{{{n}}}}}" for n in sorted(unseen))
            raise _Refused(
                f"the prompt{step_desc} would be left with no instruction once {slots}, "
                f"which the step will not receive, is taken out (only headings and slots "
                f"stay, and its system prompt gives none); {fix}")
        return result
    for name in sorted(unseen):
        text = re.sub(r"\{%-?\s*if\s+" + re.escape(name) + r"\s*-?%\}.*?\{%-?\s*endif\s*-?%\}",
                      "", text, flags=re.DOTALL)
    unseen = {name for name in template_names(text) if name not in keep}
    lines = text.split("\n")
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        match = re.fullmatch(r"\{\{\s*([A-Za-z_]\w*)\s*\}\}", stripped)
        if match and match.group(1) in unseen:
            if out and re.match(r"^\s*(#{1,6}\s|\S.*:\s*$)", out[-1]):
                out.pop()
            continue
        out.append(line)
    result = "\n".join(out)
    for name in sorted(unseen):
        result = re.sub(r"\{\{\s*" + re.escape(name) + r"\s*\}\}", NOT_GIVEN, result)
    return result


def _without_sections(text: str, names: set[str]) -> str:
    """``text`` without the section of each of ``names``: a ``#`` heading line with the
    slot alone on the line right under it (inside its own ``{% if name %}`` guard or
    not), which is how an operator puts an input into a prompt (`_with_sections`). Only
    that shape goes. A slot under any other line -- one ending in a colon, a sentence --
    stays, because that line may be an instruction about the slot."""
    for name in sorted(names):
        slot = r"\{\{\s*" + re.escape(name) + r"\s*\}\}"
        section = r"[ \t]*#{1,6}[ \t][^\n]*\n[ \t]*" + slot + r"[ \t]*"
        text = re.sub(r"(?m)^[ \t]*\{%-?\s*if\s+" + re.escape(name) + r"\s*-?%\}" + section
                      + r"\{%-?\s*endif\s*-?%\}[ \t]*$\n?", "", text)
        text = re.sub(r"(?m)^" + section + r"$\n?", "", text)
    return text


def _instructs(text: str) -> bool:
    """Whether ``text`` has a line that says something: not blank, not a ``#`` heading,
    not a slot alone, not a template tag alone."""
    return any(line.strip() and not re.fullmatch(
        r"#{1,6}\s.*|\{\{\s*\w+\s*\}\}|(\{%.*?%\}\s*)+", line.strip())
        for line in text.split("\n"))


def _unfilled(names: set[str], step_id: str, fix: str = UNFILLED_FIX) -> str:
    """The refusal for a proposal whose edit would leave ``names`` unfilled in a prompt."""
    step_desc = f" of step {step_id!r}" if step_id else ""
    slots = ", ".join(f"{{{{{n}}}}}" for n in sorted(names))
    return (f"the prompt{step_desc} names {slots}, which the step will not receive "
            f"(not in its reads or available facts); {fix}")


def _heading(name: str) -> str:
    if name.endswith("_inputs"):
        return f"{FILES_HEADING} ({name})"
    return name.replace("_", " ").strip().capitalize() or name


def _output_paths(state: Mapping[str, Any]) -> dict[str, str]:
    """`task.output_paths`; a declaration that fails its check refuses the edit with the
    check's own message."""
    from refactory_dsh.task import TaskError, output_paths

    try:
        return output_paths(state)
    except TaskError as exc:
        raise _Refused(str(exc)) from exc


def _without_others_paths(facts: Sequence[str], state: Mapping[str, Any],
                          files: Collection[str]) -> list[str]:
    """``facts`` less each that holds the path of an output file (`task.output_paths`) not
    among ``files``, those the step writes: a section with it would tell the step to write
    a file that is another step's. A slot the step's own text names is filled all the same."""
    paths = _output_paths(state)
    return [fact for fact in facts if fact not in paths or paths[fact] in files]


def _with_read_outputs(text: str, state: Mapping[str, Any], reads: Collection[str],
                       writes: Collection[str]) -> str:
    """``text`` with the platform's line for a file a step is to read (`validate.FILE_LINE`)
    for each output file (`task.output_paths`) among ``reads`` that the step does not
    write and ``text`` does not name, itself or by its slot: with no section for its path
    (`_without_others_paths`) the step would not know the file is there. The line goes
    again from a kept prompt when the step no longer reads the file."""
    from refactory_dsh.nn.validate import FILE_LINE, template_names

    paths = _output_paths(state)
    said = {name: FILE_LINE.format(name=name, who="an earlier step")
            for name in paths.values()}
    for name, line in said.items():
        if name not in reads:
            text = text.replace(f"\n\n{line}", "")
    slots = template_names(text)
    lines = [said[name] for fact, name in paths.items()
             if name in reads and name not in writes and fact not in slots
             and not re.search(rf"(?<![\w.-]){re.escape(name)}(?!\w)", text)]
    return "\n\n".join([text.rstrip(), *lines]) if lines else text


def _with_sections(text: str, facts: Sequence[str], *,
                   avail_at: set[tuple[str, str]] | None = None,
                   shown: Collection[str] = (), knobs: Collection[str] = ()) -> str:
    """``text`` with a ``## heading`` and ``{{fact}}`` for each fact it does not fill
    itself (outside any quote of another step's prompt, `validate.QUOTED`).
    When ``avail_at`` is given, facts not guaranteed there are wrapped in ``{% if %}``.
    A name in ``shown`` (what a quote appended after ``text`` already fills) gets no
    section, and one in ``knobs`` (a setting, which may be tuned to nothing) gets its
    section only while it holds something."""
    from refactory_dsh.nn.validate import QUOTED, template_names

    # What a quote inside ``text`` fills is the quoted step's, not a slot of this text.
    have = template_names(QUOTED.sub("", text)) | set(shown)
    sections: list[str] = []
    for fact in facts:
        if fact in have:
            continue
        section = f"## {_heading(fact)}\n{{{{{fact}}}}}"
        if fact in knobs or (avail_at is not None and ("fact", fact) not in avail_at):
            section = f"{{% if {fact} %}}{section}{{% endif %}}"
        sections.append(section)
    return "\n\n".join([text.rstrip(), *sections]).strip() if sections else text
