from __future__ import annotations

import contextlib
import contextvars
import re
from typing import Any, Collection, Iterator, Mapping, Sequence

from refactory_dsh.nn.executor.context import WRITES_MARK
from refactory_dsh.nn.graph import TEXT_FIELDS, Graph, Node

from ._common import NEUTRAL_STEP, STEP_KINDS, _IN_PROPOSAL, _PROPOSAL_PARENT, _PROPOSAL_SLOTS, _Refused, _default_wired, _edits, verdict_rule
from .state import _forks_naming, _fresh, _kind_of, _knob_values, _sealed, _text_of, _uses_tools
from .visibility import UNFILLED_FIX, _strip_unseen, _with_read_outputs, _with_sections, _without_others_paths


#: What to do about a slot inside a sentence of a prompt a new step copies.
COPY_FIX = "add the source to 'sees', or give the new step its own 'text'"


def _own_slots(parts: Sequence[str], graph: Graph, state: Mapping[str, Any]) -> set[str]:
    """The slots of the kept prompts ``parts`` that the proposal being applied wrote
    itself (`_common.proposal_scope`): named in one of its edits, on a line that was not
    in that step's prompt as it stood before the proposal. A line the proposal left as it
    was is still the kept prompt's, whatever an earlier edit changed around it."""
    from refactory_dsh.nn.validate import template_names

    written, parent = _PROPOSAL_SLOTS.get(), _PROPOSAL_PARENT.get()
    if not written or not isinstance(parent, Mapping):
        return set()
    before = _edits()._graph(parent)
    own: set[str] = set()
    for part in parts:
        stood = {line.strip() for node in graph.nodes.values()
                 if node.kind == "agent" and node.id in before.nodes
                 and _text_of(node, state) == part
                 for line in _text_of(before.nodes[node.id], parent).split("\n")}
        for line in part.split("\n"):
            if line.strip() not in stood:
                own |= template_names(line) & written
    return own


def _spec(raw: Any, *, default_kind: str = "agent", default_text: str = NEUTRAL_STEP) -> dict:
    """A step spec ``{"kind", "text", ...}`` with its defaults; refused when malformed."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise _Refused("a new step is an object such as {\"kind\": \"agent\", \"text\": \"...\"}")
    kind = raw.get("kind") or default_kind
    if kind not in STEP_KINDS:
        raise _Refused(f"a new step's kind is one of {list(STEP_KINDS)}, not {kind!r}")
    if kind == "op" and not isinstance(raw.get("call"), str):
        raise _Refused("an op step names its callable: {\"kind\": \"op\", \"call\": \"module:function\"}")
    text = raw.get("text")
    if text is not None and not isinstance(text, str):
        raise _Refused("a new step's 'text' is a string (its prompt, or its code)")
    for key in ("id", "to", "system"):
        if raw.get(key) is not None and not isinstance(raw.get(key), str):
            raise _Refused(f"'{key}' is a string" + (
                f" naming one step or prompt knob, not {raw[key]!r}" if key == "to" else ""))
    if raw.get("system") is not None and kind != "agent":
        # Only an agent has a system prompt: on a code or op step it would be ignored.
        raise _Refused("only an agent step takes a 'system'")
    route = None
    if raw.get("route") is not None:
        if kind != "agent":
            raise _Refused("only an agent step takes a 'route'")
        from refactory_dsh.nn.graph import route_declaration

        try:
            route = route_declaration(raw["route"])
        except ValueError as exc:
            raise _Refused(str(exc)) from exc
    # ``_default_text``: the text is the default (a neutral line, or the prompt of the step
    # it copies), not text the edit wrote.
    return {**raw, "kind": kind, "route": route, "_default_text": text is None,
            "text": text if text is not None else (default_text if kind == "agent" else "")}


def _default_code(facts: Sequence[str], files: Sequence[str] = ()) -> str:
    """Code that joins what the step was given into each fact and file it declares."""
    return ("def main(inp):\n"
            "    parts = [str(v) for v in inp['facts'].values()]\n"
            "    parts += [str(v) for v in inp['files'].values()]\n"
            "    text = '\\n\\n'.join(parts)\n"
            f"    return {{'facts': {{name: text for name in {list(facts)!r}}},\n"
            f"            'files': {{name: text for name in {list(files)!r}}}}}\n")


def _copy_spec(node: Node, state: Mapping[str, Any]) -> dict:
    """A step spec copying ``node``'s kind and text (an agent's tools come along)."""
    kind = _kind_of(node)
    if kind not in ("agent", "code"):
        return {"kind": "agent", "text": NEUTRAL_STEP}
    spec = {"kind": kind, "text": _text_of(node, state), "_like": node.id}
    if kind == "code":
        spec["_copied"] = spec["text"]
    if kind == "agent" and _sealed(node):
        # Its sealed tools, in the spec itself, so every check that reads a spec's tools
        # (a take-over of several files, a fallback's) sees the copy as the tool step it is.
        spec["tools"] = list(node.tools)
    return spec


def _output_renames(source: Node, facts: Sequence[str], files: Sequence[str]
                    ) -> dict[str, dict[str, str | None]] | None:
    """The ``renames`` (`graph.Node.renames`) of a code step that runs ``source``'s code
    but declares ``facts`` and ``files`` in place of ``source``'s outputs, in declaration
    order (an output past the new lists is dropped): what the code returns -- under
    ``source``'s names, or the names ``source``'s own renames map -- recorded under the new
    ones. The code is never changed, so it stays right however it is rewritten later."""
    out: dict[str, dict[str, str | None]] = {}
    for key, declared, new in (("facts", source.produces, facts),
                               ("files", source.writes, files)):
        before = dict((source.renames or {}).get(key) or {})
        returned_as = {name: returned for returned, name in before.items() if name is not None}
        table: dict[str, str | None] = {r: None for r, name in before.items() if name is None}
        for index, name in enumerate(declared):
            table[returned_as.get(name, name)] = new[index] if index < len(new) else None
        table = {returned: name for returned, name in table.items() if returned != name}
        if table:
            out[key] = table
    return out or None


#: What a new step is told of the files it is expected to leave beside its reply: the
#: ones its edit names, and the ones of a step it takes over (a route's way). Its own task
#: may name only some, and a quote of the step it stands in for is addressed to that step.
#: Its prompt holds the mark; the sentence is made from the step's writes when the prompt
#: is delivered (`executor.context.with_writes`), so it names a copy's files as the copy's.
#: The heading of a quote of what a step is told, in the prompt of a step added beside it.
QUOTE_HEADING = "## What `{step}` was asked to do"
#: The sentence under the heading of a quote: whose text it is, and whom it addressed.
QUOTE_INTRO = ("Between the two lines of dashes is what the step `{step}` received, quoted "
               "whole. It was addressed to `{step}`.")


#: The same sentence once the quoted step is gone (split, merged or removed): the quote
#: stays as the text that step received, and says so (`_keep_quoted`).
QUOTE_INTRO_GONE = ("Between the two lines of dashes is what a step `{step}` received, quoted "
                    "whole. It was addressed to `{step}`, which is no longer a step of this "
                    "pipeline.")
#: What follows it when another step writes the gone step's output now: that step is
#: the one whose send-back the quote opens with from then on (`quote_opening`).
QUOTE_NOW = " `{now}` writes its output now."


def _says_gone(text: str, before: Graph, after: Graph) -> str:
    """``text`` with each quote's sentence said of the steps as they are in ``after``
    (``before``: the pipeline the edit started from): a quoted step that is gone is said
    to be (`QUOTE_INTRO_GONE`), with the step that writes its output now when one does
    (`QUOTE_NOW`: the one the edit made that writes the file its reply was kept as); and a step named
    as writing a gone step's output that is itself gone gives way to the one that
    writes it now, the same way."""
    def now(step: str) -> str:
        was = before.nodes.get(step)
        reply = was.writes[0] if was is not None and was.writes else None
        # Among the steps the edit made: another step may have written that file all
        # along (the step a route's way stands in for).
        return next((QUOTE_NOW.format(now=node.id) for node in after.nodes.values()
                     if reply and node.kind == "agent" and reply in node.writes
                     and node.id not in before.nodes), "")

    def named(sentence: str, group: str) -> re.Pattern[str]:
        first, *rest = sentence.split("{" + group + "}")
        return re.compile(re.escape(first) + rf"(?P<{group}>[^`\n]+)"
                          + rf"(?P={group})".join(re.escape(part) for part in rest))

    text = named(QUOTE_INTRO, "step").sub(
        lambda m: m.group(0) if m.group("step") in after.nodes
        else QUOTE_INTRO_GONE.format(step=m.group("step")) + now(m.group("step")), text)
    return named(QUOTE_NOW, "now").sub(
        lambda m: m.group(0) if m.group("now") in after.nodes else now(m.group("now")), text)


def quote_opening() -> re.Pattern[str]:
    """How a quote opens in a rendered prompt (heading, sentence, the first line of
    dashes): where a delivery puts what the quoted step was handed on its latest visit
    (`agent_delivery.with_received`). The quoted step's id is ``step``; once that step
    is gone, ``now`` is the step that writes its output (`QUOTE_NOW`), if one does."""
    from refactory_dsh.nn.validate import QUOTE_LINE

    def named(sentence: str) -> str:
        parts = sentence.split("{step}")
        return r"(?P=step)".join(re.escape(part) for part in parts)

    heading = QUOTE_HEADING.split("{step}")
    gone = named(QUOTE_INTRO_GONE) + "(?:" + re.escape(QUOTE_NOW.split("{now}")[0]) \
        + r"(?P<now>[^`\n]+)" + re.escape(QUOTE_NOW.split("{now}")[1]) + ")?"
    return re.compile(re.escape(heading[0]) + r"(?P<step>[^`\n]+)" + re.escape(heading[1])
                      + r"\n(?:" + named(QUOTE_INTRO) + "|" + gone + r")\n"
                      + re.escape(QUOTE_LINE) + r"\n")


def _anchor_instructions(anchor: Node, state: Mapping[str, Any]) -> tuple[str, list[str]]:
    """What ``anchor`` is told, for a new step attached to it: ``(section, knob_names)``.

    *section* quotes the anchor's two prompts (system, then task) as the anchor gets
    them, under a heading that says whose they are. A prompt bound to a knob is
    referenced as ``{{knob | filled}}``, never copied: the renderer fills its slots as the
    anchor gets them, then pastes it (`executor.render`), so the quote follows the knob
    as it is tuned and the knob stays its owner's alone (`Graph.knob_consumers`). A
    prompt with no knob to follow is the anchor's text itself, which the renderer fills
    the same way in the new step's prompt. *knob_names* are the knobs that text names,
    which the new node reads. A new step beside the anchor has what the slots need; the
    anchor's own feedback (``feedback_keys``) it has not, so those slots are filled only
    when there is something to fill them. What a gate handed the anchor on its latest
    visit is added where the new step's prompt is delivered (`quote_opening`), so the
    quote is what the anchor received on that visit.
    """
    from refactory_dsh.nn.validate import QUOTE_LINE, template_names

    knob_values = state.get("knobs") or {}
    quoted: list[str] = []
    names: list[str] = []
    for field in ("system_prompt_template", "prompt_template"):
        knob = anchor.bound_knob(field)
        text = getattr(anchor, field)
        if knob:
            entry = knob_values.get(knob)
            text = (entry or {}).get("value") if isinstance(entry, Mapping) else entry
        text = str(text or "")
        if not text.strip():
            continue
        if knob:
            quoted.append(f"{{{{{knob} | filled}}}}")
            continue
        slots = template_names(text)
        for key in sorted(set(anchor.feedback_keys) & slots):
            text = re.sub(r"\{\{\s*" + re.escape(key) + r"\s*\}\}",
                          f"{{% if {key} %}}{{{{{key}}}}}{{% endif %}}", text)
        quoted.append(text)
        names += sorted(name for name in slots if name in knob_values)
    if not quoted:
        return "", []
    body = "\n\n".join(quoted)
    return (f"{QUOTE_HEADING.format(step=anchor.id)}\n{QUOTE_INTRO.format(step=anchor.id)}\n"
            f"{QUOTE_LINE}\n{body}\n{QUOTE_LINE}"), list(dict.fromkeys(names))


def _quoted_names(section: str, state: Mapping[str, Any]) -> set[str]:
    """Every name a quote (`_anchor_instructions`) fills where it is rendered: its own
    slots and those of the knob texts it quotes filled."""
    from refactory_dsh.nn.validate import filled_texts, template_names

    values = {name: (entry or {}).get("value") if isinstance(entry, Mapping) else entry
              for name, entry in (state.get("knobs") or {}).items()}
    names = set(template_names(section))
    for text in filled_texts(section, values).values():
        names |= template_names(text)
    return names


def kept_tools(given: Any, sources: Sequence[Node]) -> list[str]:
    """The tools of a step made from ``sources``: those the edit names, else those of the
    sealed steps it replaces (a sealed step's tools come along, so the step made from it
    stays sealed)."""
    if given:
        return list(given)
    return list(dict.fromkeys(t for n in sources if _sealed(n) for t in n.tools))


def _inherited(sources: Sequence[Node], state: Mapping[str, Any]) -> dict[str, Any]:
    """What an agent made from the agents ``sources`` (a split's step, a merge's two) runs
    with because they did, as node state: a step made from another is that step's work,
    so it keeps how that one ran, and an edit says only what it changes.

    One source gives all it has: its role, route and resource role (the backend), its
    timeout and retry, and every setting a knob holds for it (a
    field binding that is not its text, `TEXT_FIELDS`), bound to the same knob. Two give
    what they share; where they differ the looser limit is kept (the longer timeout, the
    retry with more tries, the binding whose knob holds the larger number), and steps
    on different backends (role, route, sealed tools of two backends, a setting that
    differs and is no number) are refused:
    one step runs on one. ``system`` is the system prompt they have (two different ones
    joined), which the new step's own knob starts from."""
    agents = [n for n in sources if n.kind == "agent"]
    if not agents:
        return {}
    first = agents[0]
    values = {name: (entry or {}).get("value") if isinstance(entry, Mapping) else entry
              for name, entry in (state.get("knobs") or {}).items()}

    def differ(what: str, other: Node) -> _Refused:
        return _Refused(f"{first.id!r} and {other.id!r} run on different backends ({what}), "
                        "and one step runs on one; merge steps that run alike")

    from refactory_dsh.workspace import sealed_backend

    bound: dict[str, str] = {}
    sealed = next((n for n in agents if _sealed(n)), first)
    for node in agents:
        if (node.role, node.route) != (first.role, first.route):
            raise differ("role" if node.role != first.role else "route", node)
        if _sealed(node) and sealed_backend(node.tools) != sealed_backend(sealed.tools):
            # One session runs one backend's tools (Claude Code's `Bash`, DSH's `bash`).
            raise _Refused(f"{sealed.id!r} and {node.id!r} run on different backends "
                           f"(their tools: {list(sealed.tools)} and {list(node.tools)}), and "
                           "one step runs on one; merge steps that run alike")
        for field_name, knob in node.field_bindings:
            if field_name in TEXT_FIELDS:
                continue
            if bound.setdefault(field_name, knob) == knob:
                continue
            mine, other = values.get(bound[field_name]), values.get(knob)
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                       for v in (mine, other)):
                raise differ(field_name, node)
            if other > mine:
                bound[field_name] = knob
    out: dict[str, Any] = {}
    if first.role:
        out["role"] = first.role
    if first.route:
        out["route"] = dict(first.route)
    timeouts = [n.timeout_s for n in agents if n.timeout_s]
    if timeouts:
        out["timeout_s"] = max(timeouts)
    retries = [n.retry for n in agents if n.retry]
    if retries:
        out["retry"] = dict(max(retries, key=lambda r: int(r.get("times") or 0)))
    loose = next((n for n in agents if _uses_tools(n) and not _sealed(n)), None)
    if loose is not None:
        # Tools it used in a workspace of its own stay with the step made from it, there
        # (a step that uses them in the run directory is not split, `_pre_split_line`).
        out["tool_policy"] = loose.tool_policy
        if loose.tools:
            out["tools"] = list(loose.tools)
        out["workspace"] = loose.workspace
    if first.resource_role and all(n.resource_role == first.resource_role for n in agents):
        out["resource_role"] = first.resource_role
    if bound:
        out["field_bindings"] = [[field_name, knob] for field_name, knob in bound.items()]
    systems = list(dict.fromkeys(
        text for text in (str(n.bound("system_prompt_template", values) or "") for n in agents)
        if text.strip()))
    if systems:
        out["system"] = "\n\n".join(systems)
    return out


def setting_knobs(sources: Sequence[Node], state: Mapping[str, Any]) -> list[str]:
    """The knobs holding the settings a step made from ``sources`` keeps (`_inherited`)."""
    return [knob for _f, knob in _inherited(sources, state).get("field_bindings") or ()]


def _beside(source: Node | None, state: Mapping[str, Any]) -> dict[str, Any]:
    """How an agent added beside the agent ``source`` runs, of how ``source`` does
    (`_inherited`): on its backend (role, route), with its timeout and retry, and with
    each route limit it binds to a knob (``route.<field>``: a turn cap, a command
    timeout, an output cap) on the same knob, so the two are tuned as one. Its system
    prompt, its tools' workspace and its other settings stay its own. Nothing for a
    ``source`` that is no agent."""
    if source is None or source.kind != "agent":
        return {}
    had = _inherited([source], state)
    out = {key: had[key] for key in ("role", "route", "timeout_s", "retry") if key in had}
    limits = [pair for pair in had.get("field_bindings") or () if pair[0].startswith("route.")]
    if limits:
        out["field_bindings"] = limits
    return out


def _nearest_agent(graph: Graph, node: Node | None) -> Node | None:
    """The agent a step added beside ``node`` runs as: ``node`` when it is one, else the
    nearest agent before it (through the forks, joins, gates and plain steps between),
    else the nearest after it. None where the pipeline has none on either side."""
    if node is None or node.kind == "agent":
        return node
    for edges, end in ((graph.in_edges, "source"), (graph.out_edges, "target")):
        seen, level = {node.id}, [node.id]
        while level:
            near = sorted({getattr(edge, end) for name in level for edge in edges(name)} - seen)
            found = next((graph.nodes[n] for n in near if graph.nodes[n].kind == "agent"), None)
            if found is not None:
                return found
            seen.update(near)
            level = near
    return None


def _run_as(node: dict[str, Any], had: Mapping[str, Any],
            spec: Mapping[str, Any] | None = None) -> None:
    """Give the new agent ``node`` (a node state) how other steps ran (``had``:
    `_inherited`, `_beside`), its bound settings on the same knobs, which it reads. A
    route or tools the edit names (``spec``) are its own; ``system`` is no setting."""
    spec = spec or {}
    for key, value in had.items():
        if key == "system" or (key == "route" and spec.get("route")) or (
                key in ("tool_policy", "tools", "workspace") and "tools" in spec):
            continue
        node[key] = [*node.get(key, ()), *value] if key == "field_bindings" else value
    knobs = [knob for _f, knob in had.get("field_bindings") or ()]
    if knobs:
        node["knobs"] = list(dict.fromkeys([*node.get("knobs", ()), *knobs]))


def _handed(writes: Sequence[str]) -> list[str]:
    """The files of a step that another step may be given to write in its place: all but
    its session log (`workspace.is_session_log`). That is the platform's record of one
    step's own session, which only the Claude Code adapter writes: the step keeps it, and
    no step that takes over, replaces or stands in for it is asked for one."""
    from refactory_dsh.workspace import is_session_log

    return [name for name in writes if not is_session_log(name)]


def _neighbour_tools(tools: Sequence[str], sources: Sequence[Node | None],
                     node_id: str) -> list[str]:
    """``tools`` as the steps ``sources`` name them, when they run their own sealed: a
    new step runs the way the step it is beside, or the steps it is made from, do, so a
    tool the change names (DSH's ``bash``, Claude Code's ``Bash``) becomes that backend's
    tool of the same name, whatever its case (`workspace.sealed_backend`), and the step
    gets every tool they have. Refused, saying what is allowed, for one that backend
    does not have. As given when none of ``sources`` runs sealed tools."""
    sealed = [n for n in sources if n is not None and _sealed(n)]
    if not sealed:
        return list(tools)
    theirs = {name.lower(): name for name in _backend_tools(sealed[0])}
    missing = [name for name in tools if str(name).lower() not in theirs]
    if missing:
        raise _Refused(
            f"'tools' {list(tools)!r} of the new step {node_id!r}: it runs the way the step "
            f"{sealed[0].id!r} does, whose tools are {sorted(theirs.values())}, and "
            f"{missing!r} is not one of them; allowed: {sorted(theirs.values())}")
    # Their whole tool lists (a step beside one that reads and runs commands does both),
    # then any other tool of that backend the change names.
    return list(dict.fromkeys([*kept_tools(None, sealed),
                               *(theirs[str(name).lower()] for name in tools)]))


def _backend_tools(source: Node) -> tuple[str, ...]:
    """Every tool of the backend a sealed step runs on (`workspace.sealed_backend`)."""
    from refactory_dsh.seal import CLAUDE_CODE_TOOLS, SEALED_TOOLS
    from refactory_dsh.workspace import sealed_backend

    return CLAUDE_CODE_TOOLS if sealed_backend(source.tools) == "claude_code" else SEALED_TOOLS


def _default_facts(spec: Mapping[str, Any], node_id: str, writes: Sequence[str] | None,
                   produces: Sequence[str] | None, *, code: bool = False) -> list[str]:
    """The facts a new step makes: those given (``produces``, a step it takes over) or
    declared (``spec``); else none when it declares a file to write (its work reaches the
    next step as that file, `placement._wire_files`), and one named after the step when
    it declares none. An agent's reply file ``<id>.txt`` alone is no such file (its reply
    is its fact); a code step's is (``code``): it returns what it declares, and a fact it
    never declared is one it does not return."""
    if produces is not None:
        return list(produces)
    if spec.get("produces"):
        return list(spec["produces"])
    own = [name for name in (writes or spec.get("writes") or ())
           if code or name != f"{node_id}.txt"]
    return [] if own else [node_id]


def _step_nodes(graph: Graph, state: Mapping[str, Any], spec: dict, node_id: str,
                seen: Sequence[tuple[str, str]], *, writes: Sequence[str] | None = None,
                produces: Sequence[str] | None = None, settings_from: Node | None = None,
                verdict: Sequence[str] = (), knobs: Sequence[str] = (),
                anchor: Node | None = None, made_from: Sequence[Node] = (),
                taken: Sequence[str] = ()) -> list[dict[str, Any]]:
    """The node states a new step takes, in run order: a ``collect`` step for the files it
    sees (agents only) and the step itself.

    ``writes``/``produces`` are its outputs when it takes over another step's; by default
    one file ``<id>.txt`` and one fact ``<id>``, and no fact when it declares the files it
    writes and no fact (`_default_facts`). An agent's writes are made here, for every
    operator, by one rule: its reply's file first (the first of ``writes``, the step's
    whose outputs it takes over; else its own ``<id>.txt``), then the files its spec
    names, then ``taken`` (single outputs of another step it takes over, its reply's
    file not among them). A step without tools has only its reply, so the one file its
    spec names is its reply, and more than that is refused (V15). ``settings_from`` is the step a new agent is added beside: it
    runs as that agent, or the agent nearest it, does (`_nearest_agent`, `_beside`), unless the spec names a route of its own, and whose backend its
    tools are named for (`_neighbour_tools`); a copy (``spec["_like"]``) of an agent that uses tools
    keeps them, in a fresh workspace of its own. ``verdict`` makes it a judge: its answer
    starts with one of the labels, and it writes its reply only, for the gate to read.
    ``anchor`` is the step the new one is added beside: what it is told is quoted in the
    new agent's prompt, its slots filled (`_anchor_instructions`).
    ``made_from`` are the steps the new one replaces (a split's step, a merge's two): it
    is their work, so it runs as they did (`_inherited`) and its system prompt starts as
    theirs, each step with a task of its own (the edit's text, or the prompts it keeps):
    no knob of a step that is gone is read on, and nothing of them is quoted."""
    from refactory_dsh import snippet

    from refactory_dsh.nn.operators import COLLECT_CALL, collect_node

    if writes is not None:
        writes = _handed(writes)
    facts = [name for kind, name in seen if kind == "fact"]
    files = [name for kind, name in seen if kind == "file"]
    kind = spec["kind"]
    like = graph.nodes.get(spec.get("_like") or "") if spec.get("_like") else None
    source = like or _nearest_agent(graph, settings_from)
    out: list[dict[str, Any]] = []
    if kind == "agent":
        # A step with no text of its own keeps the prompt it copies (or, a merge, the
        # prompts it joins): the sections of inputs it is not given go, as a rewire's do.
        # Text the proposal wrote is refused for any slot the step will not receive.
        parts = spec.get("_kept_parts")
        if parts is None and (spec.get("_default_text") or (
                like is not None and spec["text"] == _text_of(like, state))):
            parts = [spec["text"]]
        kept = parts is not None
        # A line an earlier edit of the same proposal wrote into a kept prompt is the
        # proposal's own text: its slots are refused like any it writes.
        own = _own_slots(parts, graph, state) if kept else set()
        text = _strip_unseen(spec["text"] or NEUTRAL_STEP,
                             set(facts) | set(state.get("knobs") or {}),
                             proposal=_IN_PROPOSAL.get(), step_id=node_id, inherited=kept,
                             own=own, system=str(spec.get("system") or ""),
                             fix=COPY_FIX if kept else UNFILLED_FIX)
        # How it runs: as the steps it is made from, else as the step it is beside.
        had = _inherited(made_from, state) if made_from else _beside(source, state)
        tools = spec.get("tools")
        if tools:
            # Named for the backend of the step it is beside, or of those it is made from
            # (whose tools its spec holds already, `kept_tools`).
            tools = _neighbour_tools(tools, [*made_from] if made_from else [source], node_id)
        elif like is not None and _sealed(like):
            # A copy of a sealed tool step is sealed as it is: its files in its own
            # workspace (as it reads them), never pasted in as text by a collect step.
            tools = list(like.tools)
        if files and not tools:
            gather = _fresh(graph, f"{node_id}_inputs", (node_id,))
            out.append(collect_node(gather, files, gather,
                                    notes=f"Hands {node_id} the files it sees."))
            facts = [*facts, gather]
        context, anchor_knobs = "", []
        if anchor is not None and spec.get("sees") is None:
            context, anchor_knobs = _anchor_instructions(anchor, state)
        reply, named = f"{node_id}.txt", list(spec.get("writes") or ())
        if verdict:
            written = [reply]
        elif writes:
            # Another step's outputs, its reply's place first; then the files the edit
            # names (its own ``<id>.txt`` is its reply, which is kept in that place).
            written = [*writes, *(name for name in named if name not in writes and name != reply)]
        elif named and (tools or (like is not None and _uses_tools(like))):
            # The files the edit names are files the step writes; its reply has a place
            # of its own, first, as when it names none (the first write is the reply's).
            written = [reply, *(name for name in named if name != reply)]
        else:
            written = named or [reply]  # without tools it has only its reply
        written += [name for name in _handed(taken) if name not in written]
        # A fact the quote already shows gets no section of its own.
        text = _with_sections(text, _without_others_paths(facts, state, written),
                              shown=_quoted_names(context, state),
                              knobs=state.get("knobs") or {})
        if tools:  # its files are in its workspace; without tools it is shown them
            text = _with_read_outputs(text, state, files, written)
        if len(written) > 1:  # only a step with tools has more than its reply (V15)
            text = f"{text}\n\n{WRITES_MARK}"
        if context:
            text = f"{text}\n\n{context}"
        if verdict:
            text = f"{text}\n\n{verdict_rule(verdict)}"
        node: dict[str, Any] = {
            "id": node_id, "kind": "agent", "prompt_template": text,
            "system_prompt_template": (spec.get("system") or had.get("system")
                                       or "You are one step of a pipeline."),
            "writes": written,
            "tool_policy": "none",
        }
        if not verdict:
            node["produces"] = _default_facts(spec, node_id, writes, produces)
        if spec.get("route"):
            node["route"] = dict(spec["route"])
        if like is not None and like.kind == "agent" and like.keeps_tool_markup:
            # A copy takes a reply that writes out tool calls as the step it copies does
            # (`graph.Node.keeps_tool_markup`); a new step takes the platform's refusal.
            node["keeps_tool_markup"] = True
        if like is not None and _uses_tools(like):
            # A copy of a step that uses tools keeps them only in a fresh workspace of its
            # own, so it never works where the step it copies works (`coverage.DECISIONS`).
            node["tool_policy"] = like.tool_policy
            if like.tools:
                node["tools"] = list(like.tools)
            node["workspace"] = {"kind": "scratch"}
        # A step with tools and a prompt of its own is one the edit added
        # (`graph.Node.added`); a copy that keeps a step's prompt is as that step is.
        copies = like is not None and kept and not made_from
        if (tools and not copies) or (copies and like.added):
            node["added"] = True
        if tools:
            # Its tools run sealed, in a fresh workspace holding only the files it reads
            # (`workspace.SEALED_TOOLS`): no other item, grader file or network.
            node["tool_policy"] = None
            node["tools"] = list(tools)
            node["workspace"] = {"kind": "scratch"}
            if files:
                node["reads"] = files
        if (tools or (like is not None and _uses_tools(like))) and spec.get("sees") is None \
                and not spec.get("reads"):
            # Wired by default, so given the item's input files by default too.
            _default_wired(node_id)
        carried = _carried_knobs("agent", text, node["system_prompt_template"], knobs)
        all_knobs = list(dict.fromkeys(carried + anchor_knobs))
        if all_knobs:
            node["knobs"] = all_knobs
        _run_as(node, had, spec)
        out.append(node)
        return out
    if kind == "code":
        made = _default_facts(spec, node_id, writes, produces, code=True)
        if writes is None:
            writes = spec.get("writes")
        code = spec["text"] or _default_code(made, list(writes or ()))
        renames = None
        if like is not None and spec.get("_copied") is not None and code == spec["_copied"]:
            renames = _output_renames(like, made, list(writes or ()))
        node = {"id": node_id, "kind": "op", "call": snippet.RUN, "code": code,
                "reads": files, "inputs": facts, "produces": made}
        if renames:
            node["renames"] = renames
        if writes:
            node["writes"] = list(writes)
        if spec.get("sealed"):
            node["sealed_script"] = True
        out.append(node)
        return out
    call = spec["call"]
    if call == COLLECT_CALL:
        out.append(collect_node(node_id, list(spec.get("reads") or files),
                                list(produces)[0] if produces else node_id))
        return out
    node = {"id": node_id, "kind": "op", "call": call,
            "reads": list(spec.get("reads") or files),
            "inputs": list(spec.get("inputs") or facts)}
    for key, given in (("writes", writes or spec.get("writes") or [f"{node_id}.txt"]),
                       ("produces", _default_facts(spec, node_id, writes, produces)),
                       ("required_reads", spec.get("required_reads"))):
        if given:
            node[key] = list(given)
    out.append(node)
    return out


def _shared_knobs(*nodes: Node) -> list[str]:
    """The knobs these steps read that are not their own (``<id>__...``): a mode's knobs,
    which the step taking their place reads on, so none is left read by nothing (V7)."""
    out: list[str] = []
    for node in nodes:
        bound = {knob for _f, knob in node.field_bindings}
        out += [k for k in node.knobs if not k.startswith(f"{node.id}__") and k not in bound
                and k not in out]
    return out


def _carried_knobs(kind: str, text: str | None, system: str | None,
                   shared: Sequence[str]) -> list[str]:
    """The shared knobs (:func:`_shared_knobs`) a step taking others' place reads on: an
    agent those its prompts name. A code step's code never sees the knobs (`snippet`), and
    a new op step is given none. The rest go with the steps they belonged to, and the
    candidate's notes say so (:func:`wiring_notes`)."""
    if kind != "agent":
        return []
    from refactory_dsh.nn.validate import template_names

    named = template_names(text or NEUTRAL_STEP) | template_names(system or "")
    return [k for k in shared if k in named]


def _orphaned_knobs(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[str]:
    """Knobs a step of ``before`` read that no step of ``after`` reads: the settings of the
    steps an operator removed or replaced, which go with them."""
    old, new = _edits()._graph(before), _edits()._graph(after)
    read_before = old.knob_consumers(_knob_values(before))
    # A step that only quotes a knob's text does not keep it (`_keep_quoted`).
    read_after = new.knob_consumers(quotes=False)
    declared = set(after.get("knobs") or {})
    return sorted(k for k in read_before if k not in read_after and k in declared)


def _drop_orphans(build: "_Steps") -> None:
    gone = _orphaned_knobs(build.start, build.state)
    _keep_quoted(build, gone)
    build.add([{"op": "remove_knob", "name": k} for k in gone])


def _keep_quoted(build: "_Steps", gone: Sequence[str]) -> None:
    """Before the knobs ``gone`` go with the steps that owned them: every prompt that
    quotes one (``{{knob | filled}}``) gets its text as it stood in the quote's place,
    so what the quote says the step received stays what it received, and says of a step
    that is gone that it is, and which step writes its output now (`_says_gone`). The prompt's field, the knob it is
    bound to and that knob's default all get it: none is left quoting a knob that is no
    more. The text's own slots are filled where the prompt is rendered, as they were,
    each only when there is something to fill it (what the step that is gone was given
    may be gone too); a knob the text names that is still declared is read by the
    quoting step from now on."""
    from refactory_dsh.nn.executor.context import slot_sections, with_writes
    from refactory_dsh.nn.validate import ANY_SLOT, template_names

    gone = set(gone)
    before = _edits()._graph(build.start)
    if not gone and set(before.nodes) <= set(build.graph.nodes):
        return
    for node_id in sorted(build.graph.nodes):
        if build.graph.nodes[node_id].kind != "agent":
            continue
        values = _knob_values(build.state)
        entries = build.state.get("knobs") or {}
        node = build.graph.nodes[node_id]
        new_state, texts, defaults, named = node.to_state(), {}, {}, set()

        def stood(match: "re.Match[str]", depth: int = 0) -> str:
            name = match.group(1)
            if not match.group(2) or name not in gone or depth > len(gone):
                return match.group(0)
            # The line for its owner's files went with its owner (`with_writes`).
            text = with_writes(str(values.get(name) or ""), ())
            # A section that holds only slots goes whole when none has a value, as it
            # does where a quote is filled (`executor.render`).
            for start, end, names in reversed(slot_sections(text)):
                if not set(names) & set(values):
                    section = text[start:end]
                    text = (text[:start] + "".join(
                        f"{{% {'if' if n == names[0] else 'elif'} {n} %}}{section}"
                        for n in names) + "{% endif %}" + text[end:])
            for key in sorted(template_names(text) - set(values)):
                text = re.sub(r"\{\{\s*" + re.escape(key) + r"\s*\}\}",
                              f"{{% if {key} %}}{{{{{key}}}}}{{% endif %}}", text)
            named.update(template_names(text) & (set(values) - gone))
            return ANY_SLOT.sub(lambda inner: stood(inner, depth + 1), text)

        def kept(old: Any) -> Any:
            if not isinstance(old, str):
                return old
            return _says_gone(ANY_SLOT.sub(stood, old), before, build.graph)

        for field_name in ("system_prompt_template", "prompt_template"):
            knob = node.bound_knob(field_name)
            old = str(node.bound(field_name, values) or "")
            new = kept(old)
            if isinstance(new_state.get(field_name), str):
                # The field itself, also under a knob that is read in its place.
                new_state[field_name] = new if not knob else kept(new_state[field_name])
            if not knob:
                continue
            if new != old:
                texts[knob] = new
            spec = (entries.get(knob) or {}).get("spec") or {}
            if kept(spec.get("default")) != spec.get("default"):
                defaults[knob] = kept(spec.get("default"))
        if not (texts or defaults or new_state != node.to_state()):
            continue
        if set(named) - set(node.knobs) or new_state != node.to_state():
            new_state["knobs"] = list(dict.fromkeys([*node.knobs, *sorted(named)]))
            build.add(_respec(build.state, node_id, new_state, exact=True))
        build.add([{"op": "set_knob", "name": knob, "value": text}
                   for knob, text in texts.items()])
        for knob, default in defaults.items():
            # A default is part of the knob's declaration: declared again with it, at
            # the value it has.
            entry = (build.state.get("knobs") or {})[knob]
            build.add([{"op": "remove_knob", "name": knob},
                       {"op": "add_knob", "name": knob,
                        "spec": {**dict(entry.get("spec") or {}), "default": default}},
                       *([{"op": "set_knob", "name": knob, "value": entry.get("value")}]
                         if entry.get("value") != default else [])])


def _frozen_settings(graph: Graph, state: Mapping[str, Any], gone: set[str]) -> list[str]:
    """Frozen knobs that only steps in ``gone`` read, which removing them would drop."""
    readers = graph.knob_consumers(quotes=False)
    knobs = state.get("knobs") or {}
    return sorted(k for k, ids in readers.items() if set(ids) <= gone
                  and ((knobs.get(k) or {}).get("spec") or {}).get("frozen"))


def _chain(nodes: Sequence[dict[str, Any]]) -> tuple[str, str]:
    """The first and last id of a new step's nodes (its collect step, then itself)."""
    return str(nodes[0]["id"]), str(nodes[-1]["id"])


def _add_chain(nodes: Sequence[dict[str, Any]], position: dict[str, Any]) -> list[dict]:
    """Primitive steps adding a step's nodes at ``position`` in run order: the step at the
    position, then its collect step in front of it."""
    *before, step = nodes
    steps = [{"op": "add_node", "node": step, "position": position}]
    for node in reversed(before):
        steps.append({"op": "add_node", "node": node, "position": {"before": step["id"]}})
    return steps


def _add_detached(nodes: Sequence[dict[str, Any]], exact: Collection[str] = ()) -> list[dict]:
    steps = [{"op": "add_node", "node": node, "position": {"detached": True},
              **({"_exact": True} if node["id"] in exact else {})} for node in nodes]
    for first, second in zip(nodes, nodes[1:]):
        steps.append({"op": "add_edge", "source": first["id"], "target": second["id"],
                      "condition": None})
    return steps


def _respec(state: Mapping[str, Any], node_id: str, new_state: dict[str, Any],
            values: Mapping[str, Any] | None = None, *, exact: bool = False) -> list[dict]:
    """Primitive steps that give an existing node ``new_state`` under the same id, judged
    on ``state`` (the state they apply to): removed and added again, with its own knobs
    (those ``remove_node`` takes with it) declared again at their values, and every edge it
    has in ``state``. Used for a fork's targets, a join's sources and what a rewired step
    reads: topology, never a setting -- unless ``values`` gives one of those knobs a new
    value, which it is declared again at (a rewire's new prompt, holding its new slots).
    A knob ``new_state`` no longer binds is not declared again; with ``exact`` the node
    comes back with the bindings ``new_state`` names and no others."""
    graph = _edits()._graph(state)
    node = graph.nodes[node_id]
    kept = {str(pair[1]) for pair in new_state.get("field_bindings") or ()}
    if new_state.get("kind") == "agent" and "tool_policy" not in new_state \
            and node.tool_policy is None:
        # An agent that runs with tools keeps them: a state leaves out a policy of None,
        # which `add_node` would read as a new agent's default, no tools.
        new_state = {**new_state, "tool_policy": None}
    knobs = state.get("knobs") or {}
    owners = graph.knob_consumers(quotes=False)
    readers = graph.knob_consumers(_knob_values(state))
    steps: list[dict] = [{"op": "remove_node", "id": node_id}]
    restore: list[dict] = []
    for _field, knob in node.field_bindings:
        if knob.startswith(f"{node_id}__") and set(owners.get(knob, ())) <= {node_id} \
                and knob in knobs and knob in kept:
            entry = knobs[knob]
            value = (values or {}).get(knob, entry.get("value"))
            if set(readers.get(knob, ())) <= {node_id}:
                steps.append({"op": "add_knob", "name": knob,
                              "spec": dict(entry.get("spec") or {})})
                if value != (entry.get("spec") or {}).get("default"):
                    restore.append({"op": "set_knob", "name": knob, "value": value})
            elif value != entry.get("value"):
                # Another step quotes it, so `remove_node` leaves it declared.
                restore.append({"op": "set_knob", "name": knob, "value": value})
    position = {"start": True} if graph.start == node_id else {"detached": True}
    steps.append({"op": "add_node", "node": new_state, "position": position, "_respec": True,
                  **({"_exact": True} if exact else {})})
    for edge in graph.edges:
        if node_id in (edge.source, edge.target):
            steps.append({"op": "add_edge", "source": edge.source, "target": edge.target,
                          "condition": edge.condition})
    return steps + restore


def _renamed(state: Mapping[str, Any], old: str, new: Sequence[str], *, joins: bool = True,
             forks: bool = True) -> list[dict]:
    """Respec steps, judged on ``state``, for every fork naming ``old`` as a branch and every
    join naming it as a source, so they name ``new`` instead (none: the name is dropped).
    A branch keeps its optional mark under its new name."""
    graph = _edits()._graph(state)
    steps: list[dict] = []
    current = dict(state)
    for node_id in sorted(n.id for n in _forks_naming(graph, old)):
        node = _edits()._graph(current).nodes[node_id]
        changed = node.to_state()
        if node.kind == "fork" and forks and old in node.targets:
            changed["targets"] = [t for name in node.targets
                                  for t in ([*new] if name == old else [name])]
            optional = [t for name in node.optional_targets
                        for t in ([*new] if name == old else [name])]
            if optional:
                changed["optional_targets"] = optional
            else:
                changed.pop("optional_targets", None)
        elif node.kind == "join" and joins and old in node.sources:
            changed["sources"] = [s for name in node.sources
                                  for s in ([*new] if name == old else [name])]
        else:
            continue
        more = _respec(current, node_id, changed)
        steps += more
        current = _simulate(current, more)
    return steps


_simulate_override: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "_simulate_override", default=None)


def _simulate(state: Mapping[str, Any], steps: Sequence[dict]) -> dict[str, Any]:
    """The state ``steps`` leave, as the graph primitives apply them -- unless a planner
    is set (`code_edits.simulate_with_code` plans on a mode's code instead)."""
    override = _simulate_override.get()
    if override is not None:
        return override(state, steps)
    return _edits().apply_many(steps, state)


@contextlib.contextmanager
def on_graph_data() -> Iterator[None]:
    """Plan operators on graph data, as the graph primitives apply them, even inside a
    code planner (`code_edits.simulate_with_code`). Planning on graph data is the
    default: the outer loop searches on graph data and writes code only at adopt."""
    token = _simulate_override.set(lambda state, steps: _edits().apply_many(steps, state))
    try:
        yield
    finally:
        _simulate_override.reset(token)


class _Steps:
    """Primitive steps built in order, each judged on the state the ones before it leave."""

    def __init__(self, state: Mapping[str, Any]) -> None:
        self.start = dict(state)
        self.state = dict(state)
        self.steps: list[dict] = []

    def add(self, steps: Sequence[dict]) -> None:
        if steps:
            self.state = _simulate(self.state, steps)
            self.steps += list(steps)

    @property
    def graph(self) -> Graph:
        return _edits()._graph(self.state)
