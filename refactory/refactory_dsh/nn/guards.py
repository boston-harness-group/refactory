"""Agent guardrails: binding rules an agent's output is checked against after it runs,
one checker agent per rule, and the gate that sends the work back.

A mode attaches guards to one agent step from ``build()``, with one call::

    from refactory_dsh import nn
    from refactory_dsh.nn.guards import Guard, wire_guards

    def build(self) -> nn.Graph:
        graph = nn.Graph()
        graph.add(nn.Node("draft", "agent", prompt_template=DRAFT, writes=("draft.md",)))
        graph.add(nn.Node("publish", "agent", prompt_template=PUBLISH, reads=("draft.md",),
                          writes=("published.md",)))
        wire_guards(graph, agent="draft", then="publish", max_iterations=2, guards=[
            Guard("draft.md must state Status: ready"), Guard("draft.md must not contain TBD")])
        return graph

`wire_guards` composes a guard stage from node kinds both runtimes already run, so the
walker and the spine enforce it alike (the ids are made from the agent's id and each
rule's slug)::

    draft -> guard_draft_fork -> one checker agent per guard -> guard_draft_join
          -> guard_draft_gate (an fn gate running `check`)
               proceed -> publish        reloop -> draft

- The rules are appended to the agent's own prompt under ``## Guardrails (binding)``,
  one ``- [<slug>] <rule>`` line each, so every run of the agent, the first included,
  is shown them.
- After every run of the agent the fork runs one checker per guard (up to six at once).
  A checker judges only its own rule, against the agent's declared inputs and outputs,
  using the guard's ``audit_hint`` (or `DEFAULT_AUDIT_HINT`); a rule it cannot verify
  counts as violated. It writes its verdict to ``guards/<segment>/<slug>.json`` in the run
  directory, where ``<segment>`` is `segment` of the agent's id (``draft`` above).
- The gate reads this round's verdicts. All clean, it proceeds to ``then``; any
  violated, it sends the work back to the agent with each violated guard's fix, at most
  ``max_iterations`` times in a run (default 3); one more requested reloop halts the run.

Add the agent and its successor and leave them unconnected: the stage owns the agent's
out-edge. A guarded agent with no successor of its own gets a terminal step to proceed
to, such as ``nn.Node("done", "op", call=LOOP_END_CALL, score_effect="none")`` (from
``nn.loops``), since a gate needs two out-edges. An invalid declaration is refused when
``build()`` runs, naming the problem, and leaves the graph as it was (`wire_guards`).

**Template text.** Both prompts are rendered as templates, and a tag can form across rules,
between a rule and its hint, or out of the agent's own text. So a rule or hint must not hold
``{% if``, ``{% elif``, ``{% else`` or ``{% endif`` at all: any such opener is refused (a lone
``%}`` is fine). The agent's prompt must leave no unclosed opener and close every
``{% if %}`` it opens, since text the runtime appends to every prompt before rendering (the
run's steering block, written by a person) could close an opener and hide guard text. And
no rule, hint or agent prompt may hold the steering markers
``<!-- refactory steering context -->`` or ``<!-- end refactory steering context -->``, or
the execution-contract markers ``<!-- refactory worker execution -->`` or
``<!-- end refactory worker execution -->``: the runtime cuts a prompt at them when it sends
it.

**The verdict file** is exactly one JSON object and nothing else, such as
``{"violated": true, "evidence": "draft.md:3 reads 'TBD'", "fix": "replace TBD with the
date"}``. It is read strictly, as v1 read it: the whole file must parse with
``json.loads`` as one object whose ``violated`` is a JSON boolean. Prose around the
object, a Markdown fence, a second object, an array, an empty file, ``"violated":
"yes"`` or ``1`` is malformed. ``evidence`` and ``fix`` are strings (anything else reads
as none given); other keys are ignored.

**Checkers write their own verdict files**, so a checker's backend must be able to write
files. Only on the ``dsh`` backend is a checker that left its file unwritten given its
final reply instead, which must then be that one bare object; on ``claude_code``,
``codex`` and ``openshell`` an unwritten verdict fails the checker.

**Failures stop the work.** A checker that crashes, times out or delivers no fresh verdict
fails the fork before the gate runs. The gate's required reads also block it if a verdict
file is absent. If `check` encounters a missing or malformed verdict, it raises
`GuardVerdictError` naming it, even when other guards report violations. Running out of
reloops halts the run. Inside a data pass each of these ends only that item, never its
siblings or the run.

**Feedback.** A reloop hands the agent the gate's reason: every violated guard with its
fix, their evidence while space allows, and that each checker's full verdict is its file
under ``guards/``. Only the latest round's reason is shown; each round judges every rule
again. The runtimes limit a reason to 4000 characters, so the reason stays within
`REASON_BUDGET`: when many guards fail at once the fixes share the space fairly (each cut
marked ``…``, at least `FIX_FLOOR` characters each while at most 19 guards are violated),
every violated guard is named while at most 34 are (beyond that, those that fit and the
count of the rest), and the evidence is left out first. The verdict files are the full
record. The agent does not read them, so the runtime appends them after the reason (up to
1500 characters each) and clips the whole text head and tail to 4000 characters: a
guarded agent without tools, which cannot open the files, gets the reason plus only what
of them survives that clip.

**What a checker sees** is the agent's declared inputs and outputs, nothing else. A rule
that depends on anything more -- a fact the agent's prompt filled in, a file the agent
does not declare -- must say in its ``audit_hint`` where to look. An agent whose effect
is a change to a repository should deliver that change as a declared output, such as a
diff (a ``clone`` workspace that collects its diff), so its checkers can judge it.

**Placement.** Inside a data pass the stage must sit before the pass's
``subgraph_exit``: guarding the exit step itself fails V12, since nothing may follow a
pass's exit. A stage inside a fork branch is neither refused nor tested.

**Protection** is opt-in, as in v1: every agent, checkers included, has a tunable
``<id>__system_prompt`` knob, so an outer-loop edit could tune a checker to always pass,
or remove the stage and connect the agent to its successor again. A mode protects the
stage with `Mode.protected_nodes`, the agent included to keep its rules::

    def build(self) -> nn.Graph:
        ...
        self.guard_stage = wire_guards(graph, agent="draft", then="publish", guards=[...])
        return graph

    def protected_nodes(self) -> tuple[str, ...]:
        self.build()  # pure: the same stage again, also for a mode loaded from a state
        return ("draft", *self.guard_stage.node_ids)

Two caveats. Protection freezes the knobs those nodes read, so the checkers' system
prompts (and the agent's, when it is protected) can no longer be tuned. And protected
nodes join V17's grader side, where grader-derived reads are no longer refused: give a
protected checker no grader-derived input, since its verdict reaches the guarded agent as
feedback, which V17 does not trace.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .executor.context import RunContext, Verdict
from .graph import Graph, GraphError, Node

#: The guard gate's evaluator (`check`).
GUARD_CHECK = "refactory_dsh.nn.guards:check"
#: The heading the rules go under in the guarded agent's prompt.
GUARDRAILS_HEADER = "## Guardrails (binding)"
#: How many times a gate sends the work back by default (v1's ``guard_max_iterations``).
DEFAULT_MAX_ITERATIONS = 3
#: The most characters a rule, or an audit hint, may have (v1's limit).
MAX_GUARD_TEXT = 4096
#: v1's cap on the canonical ``{slug: rule}`` payload of one agent's guards, in bytes.
MAX_RULES_BYTES = 65_536
#: The most characters of a reloop's reason: within the head the runtimes' clip of a
#: reason to 4000 characters keeps, so the verdict files appended after it can be clipped
#: but the reason cannot.
REASON_BUDGET = 1900
#: The fewest characters a cut fix keeps, and the least an evidence share must be for the
#: evidence to be shown at all.
FIX_FLOOR = 40
#: The audit hint of a guard that gives none: v1's, pointed at what a checker is handed.
DEFAULT_AUDIT_HINT = (
    "Judge the artifacts themselves: the files listed as your inputs (the agent's own inputs and "
    "the outputs it declared; for a change to a repository, the diff it delivered) and any project "
    "state they point to. Do not rely on any agent's self-report. Cite the exact command output or "
    "file:line that proves or disproves the rule. If you cannot verify, treat it as violated.")

#: Template syntax the prompt renderer interprets (`render`): a ``{{name}}`` slot and an
#: ``{% if %}``/``{% elif %}``/``{% else %}``/``{% endif %}`` tag, matched as it matches them.
_SLOT = re.compile(r"\{\{\s*[A-Za-z_][A-Za-z0-9_]*\s*\}\}")
_TAG = re.compile(r"\{%[-\s]*(if|elif|else|endif)\b\s*(.*?)[-\s]*%\}", re.DOTALL)
#: How such a tag starts: one that no ``%}`` closes yet, text appended later could close.
_OPENER = re.compile(r"\{%[-\s]*(if|elif|else|endif)\b")
#: The runtime's block markers, at which a prompt is cut when it is sent: the steering
#: layer's start and end, then the execution contract's (pinned copies of the steering
#: module's STEERING_START/STEERING_END and agent delivery's CONTRACT_START/CONTRACT_END).
_MARKERS = ("<!-- refactory steering context -->", "<!-- end refactory steering context -->",
            "<!-- refactory worker execution -->", "<!-- end refactory worker execution -->")
#: The stage's own id suffixes, which no rule's slug may take.
_RESERVED = ("fork", "join", "gate")
_SLUG_CHARS = 40
#: The most characters of each reason an unreadable verdict is listed with.
_WHY_CHARS = 60
_NONE_GIVEN = "(none given)"
_HEADER = ('Guardrails violated ({k} of {n}). Fix each one; the rules are listed under '
           '"## Guardrails (binding)" in your prompt.')
_FOOTER = "Each checker's full verdict, evidence included, is in its file under guards/."
_SCHEMA = ('Each verdict file must be exactly one JSON object and nothing else: '
           '{"violated": true|false, "evidence": "...", "fix": "..."}')


class GuardVerdictError(ValueError):
    """A guard verdict file is missing or not v1's one JSON object; the gate fails (R-5)."""


@dataclass(frozen=True)
class Guard:
    """A binding rule for an agent step, and how its checker establishes it.

    ``rule`` is a non-blank string; ``audit_hint`` is optional (empty: the checker gets
    `DEFAULT_AUDIT_HINT`). Each is at most `MAX_GUARD_TEXT` characters and holds no
    ``{{name}}`` slot or ``{% if %}`` tag, which the prompt renderer would fill in or
    evaluate; other braces are fine here, and `wire_guards` judges the prompts they are
    composed into, since a tag can form across fields. Raises ``TypeError`` or ``ValueError``.
    """

    rule: str
    audit_hint: str = ""

    def __post_init__(self) -> None:
        for name in ("rule", "audit_hint"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(f"Guard.{name} is a str, not {type(value).__name__}")
            if len(value) > MAX_GUARD_TEXT:
                raise ValueError(f"Guard.{name} is {len(value)} characters; the limit is "
                                 f"{MAX_GUARD_TEXT}")
            found = _SLOT.search(value) or _TAG.search(value)
            if found:
                raise ValueError(f"Guard.{name} holds {found.group(0)!r}, template syntax the "
                                 "prompt renderer would fill in or evaluate; write it another way")
        if not self.rule.strip():
            raise ValueError("Guard.rule is blank: a guard needs a rule")


@dataclass(frozen=True)
class GuardStage:
    """The ids of the stage `wire_guards` built: the guarded agent, the fork, the join,
    the gate, and each guard's checker and verdict file, in guard order."""

    agent: str
    fork: str
    join: str
    gate: str
    checkers: tuple[str, ...]
    verdicts: tuple[str, ...]

    @property
    def node_ids(self) -> tuple[str, ...]:
        """The nodes the stage added (fork, checkers, join, gate), for `Mode.protected_nodes`."""
        return (self.fork, *self.checkers, self.join, self.gate)


def segment(agent_id: str) -> str:
    """The stage-id segment for ``agent_id``: lower-case, each run of characters other than
    ``a-z0-9`` one ``_``, none at either end; empty when nothing usable is left."""
    return re.sub(r"[^a-z0-9]+", "_", agent_id.lower()).strip("_")


def slug(rule: str) -> str:
    """A rule's name, as v1 made it: its lower-case ``[a-z0-9]`` words joined with ``_``
    while the result stays within 40 characters (a longer first word is cut to 40), or
    ``guard`` when it has none."""
    words = re.findall(r"[a-z0-9]+", rule.lower())
    if words and len(words[0]) > _SLUG_CHARS:
        return words[0][:_SLUG_CHARS]
    kept: list[str] = []
    for word in words:
        if len("_".join([*kept, word])) > _SLUG_CHARS:
            break
        kept.append(word)
    return "_".join(kept) or "guard"


def _slugs(guards: Sequence[Guard]) -> list[str]:
    """Each guard's slug in order; a reserved or repeated one gets ``_2``, ``_3``, ..."""
    used = set(_RESERVED)
    out: list[str] = []
    for guard in guards:
        base = name = slug(guard.rule)
        suffix = 2
        while name in used:
            name, suffix = f"{base}_{suffix}", suffix + 1
        used.add(name)
        out.append(name)
    return out


def _binding_block(slugs: Sequence[str], guards: Sequence[Guard]) -> str:
    """What the guarded agent's prompt gets appended: the heading, then each rule."""
    rules = "".join(f"- [{name}] {guard.rule.strip()}\n" for name, guard in zip(slugs, guards))
    return (f"\n\n{GUARDRAILS_HEADER}\n"
            "An independent checker judges your work against each rule below after you finish; "
            "a violated rule sends the work back to you with the checker's evidence and fix.\n"
            + rules)


def _checker_prompt(agent: str, guard: Guard, inputs: Sequence[str], verdict: str) -> str:
    """The prompt of the checker that judges ``guard`` and writes ``verdict``."""
    listed = "\n".join(f"- {name}" for name in inputs) or "- (the agent declares none)"
    return "\n".join([
        f"You are the guard checker for agent '{agent}'. Judge only the one rule below, nothing "
        "else: do not review, summarise or change anything else.",
        "",
        f"Rule: {guard.rule.strip()}",
        "",
        f"How to establish it: {guard.audit_hint.strip() or DEFAULT_AUDIT_HINT}",
        "",
        f"The primary artifacts are the inputs and outputs agent '{agent}' declared, which are "
        "your inputs:",
        listed,
        "Inspect them with your tools rather than trusting any agent's report, and cite the "
        "command output or file:line that proves or disproves the rule. If the rule cannot be "
        "verified, it counts as violated.",
        "",
        f"Write exactly one JSON object, and nothing else (no prose, no Markdown fence), to "
        f"{verdict}, your declared output:",
        '{"violated": true|false, "evidence": "...", "fix": "..."}',
        '"violated" is a JSON boolean; "evidence" cites what proves or disproves the rule; '
        '"fix" says what to change, and is empty when the rule is not violated.',
        "If you cannot write files, make your final reply exactly that one JSON object and "
        "nothing else.",
        "",
        "Change no other file. Never push, add remotes or open pull requests.",
    ])


def _render_refusal(agent: str, template: str, block: str, checkers: Sequence[str],
                    slugs: Sequence[str]) -> str | None:
    """Why rendering would hide or rewrite guard text, or None (refusal 12). Judged on the
    prompts exactly as composed -- the agent's ``template`` followed by the binding
    ``block``, and each checker prompt -- with the renderer's own patterns, clause by clause,
    the agent's prompt before the checkers' (in guard order); the first that fires answers:

    (a) a tag or slot anywhere in a checker prompt (one formed between a rule and its hint);
    (b) a tag or slot in the agent's prompt that ends inside the block (formed across rules,
        or between the agent's own text and a rule);
    (c) an ``{% if %}`` the template's own tags leave open, as the renderer counts them, so
        the block would render on some branches only;
    (d) a tag opener inside no tag, which the steering text the runtime appends before
        rendering could close;
    (e) one of the runtime's block markers, at which a prompt is cut when it is sent.
    """
    composed = template + block

    def refused(why: str, span: str, name: str = "") -> str:
        who = f"agent {agent!r}" + (f", guard {name!r}" if name else "")
        return (f"wire_guards: {who}: rendering would hide or rewrite guard text ({why}): "
                f"{_cut(span, 80)!r}")

    for name, prompt in zip(slugs, checkers):
        found = _TAG.search(prompt) or _SLOT.search(prompt)
        if found:
            return refused("a template tag or slot in the checker prompt", found.group(0), name)
    reaching = [found for pattern in (_TAG, _SLOT) for found in pattern.finditer(composed)
                if found.end() > len(template)]
    if reaching:
        first = min(reaching, key=lambda found: found.start())
        return refused("a template tag or slot that reaches into the binding block",
                       first.group(0))
    open_ifs: list[re.Match[str]] = []
    for found in _TAG.finditer(template):
        if found.group(1) == "if":
            open_ifs.append(found)
        elif found.group(1) == "endif" and open_ifs:
            open_ifs.pop()
    if open_ifs:
        return refused("an {% if %} the prompt_template leaves open, so the rules would render "
                       "on some branches only", open_ifs[0].group(0))
    prompts = [("", composed), *zip(slugs, checkers)]
    for name, prompt in prompts:
        tags = [found.span() for found in _TAG.finditer(prompt)]
        loose = next((found for found in _OPENER.finditer(prompt)
                      if not any(start <= found.start() < end for start, end in tags)), None)
        if loose:
            return refused("an unclosed template tag opener, which the run's steering text "
                           "appended before rendering could close", prompt[loose.start():], name)
    for name, prompt in prompts:
        held = sorted((prompt.find(marker), marker) for marker in _MARKERS if marker in prompt)
        if held:
            return refused("a runtime block marker, at which the prompt is cut when it is sent",
                           held[0][1], name)
    return None


def wire_guards(graph: Graph, *, agent: str, then: str, guards: Sequence[Guard],
                max_iterations: int = DEFAULT_MAX_ITERATIONS) -> GuardStage:
    """Guard agent step ``agent`` of ``graph`` (a graph ``build()`` is constructing) with
    ``guards``, proceeding to ``then`` once every guard passes.

    Appends the rules to the agent's prompt and adds, from existing node kinds, a fork
    of one checker agent per guard, its join and one fn gate (`check`); connects
    ``agent -> fork -> join -> gate``, the gate's ``proceed`` to ``then`` and its
    ``reloop`` back to ``agent``, at most ``max_iterations`` times. Returns the ids.

    Refuses, before touching the graph (``GraphError``, ``ValueError``, or ``TypeError``
    for a wrong type): an ``agent`` that is not an agent node of the graph; a ``then``
    that is not in it or is the agent; an agent that already has an out-edge (the stage
    owns it) or is not blocking; no guards, or something that is not a `Guard`; rules
    whose canonical ``{slug: rule}`` payload is over `MAX_RULES_BYTES` (v1's measure); a
    ``max_iterations`` that is not an int of at least 1; an agent whose prompt_template
    is bound to a knob (the bound value would replace the rules) or already holds
    `GUARDRAILS_HEADER`; an agent id with no usable characters for the stage's ids; a
    stage id the graph already has; and, judged on the composed prompts, rendering that
    would hide or rewrite guard text (`_render_refusal`): a template tag or slot formed
    across fields, an ``{% if %}`` the agent's prompt leaves open, a tag opener nothing
    closes yet, or one of the runtime's block markers.
    """
    node = graph.nodes.get(agent)
    if node is None or node.kind != "agent":
        raise GraphError(f"wire_guards: {agent!r} is not an agent node of the graph"
                         + (f" (its kind is {node.kind!r})" if node is not None else ""))
    if then not in graph.nodes:
        raise GraphError(f"wire_guards: then {then!r} is not a node of the graph")
    if then == agent:
        raise GraphError(f"wire_guards: then {then!r} is the guarded agent itself; it names the "
                         "step the gate proceeds to once every guard passes")
    taken_edges = graph.out_edges(agent)
    if taken_edges:
        raise GraphError(f"wire_guards: agent {agent!r} already has an out-edge (to "
                         f"{', '.join(repr(e.target) for e in taken_edges)}); the guard stage "
                         "owns it, so add the agent and its successor unconnected")
    if not node.blocking:
        raise ValueError(f"wire_guards: agent {agent!r} is blocking=False; a guarded agent is "
                         "blocking, as v1 required")
    if not isinstance(guards, Sequence):
        raise TypeError(f"wire_guards: guards is a sequence of Guard, not "
                        f"{type(guards).__name__}")
    if not guards:
        raise ValueError(f"wire_guards: agent {agent!r} is given no guards; give at least one")
    strange = sorted({type(guard).__name__ for guard in guards if not isinstance(guard, Guard)})
    if strange:
        raise TypeError(f"wire_guards: every guard is a Guard; got {', '.join(strange)}")
    slugs = _slugs(guards)
    payload = json.dumps(dict(zip(slugs, (guard.rule for guard in guards))),
                         ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    size = len(payload.encode("ascii"))
    if size > MAX_RULES_BYTES:
        raise ValueError(f"wire_guards: the rules payload for agent {agent!r} is {size} bytes; "
                         f"the limit is {MAX_RULES_BYTES}")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise TypeError(f"wire_guards: max_iterations is an int, not "
                        f"{type(max_iterations).__name__}")
    if max_iterations < 1:
        raise ValueError(f"wire_guards: max_iterations must be at least 1, not {max_iterations}")
    if any(field == "prompt_template" for field, _knob in node.field_bindings):
        raise ValueError(f"wire_guards: agent {agent!r} has its prompt_template bound to the knob "
                         f"{node.bound_knob('prompt_template')!r}, whose value would replace the "
                         "rules; guard an agent whose prompt the code fixes")
    if GUARDRAILS_HEADER in node.prompt_template:
        raise ValueError(f"wire_guards: agent {agent!r}'s prompt_template already holds "
                         f"{GUARDRAILS_HEADER!r}; guard an agent once, with all its guards")
    seg = segment(agent)
    if not seg:
        raise ValueError(f"wire_guards: agent id {agent!r} gives an empty stage-id segment "
                         "(it has no a-z or 0-9 character)")
    fork, join, gate = f"guard_{seg}_fork", f"guard_{seg}_join", f"guard_{seg}_gate"
    checkers = tuple(f"guard_{seg}_{name}" for name in slugs)
    verdicts = tuple(f"guards/{seg}/{name}.json" for name in slugs)
    clashes = sorted({fork, join, gate, *checkers} & set(graph.nodes))
    if clashes:
        raise GraphError(f"wire_guards: the stage for agent {agent!r} would add {clashes}, which "
                         "the graph already has")

    # The prompts are composed, and judged as composed, before anything is built.
    inputs = tuple(dict.fromkeys((*node.reads, *node.writes)))
    block = _binding_block(slugs, guards)
    prompts = [_checker_prompt(agent, guard, inputs, verdict)
               for guard, verdict in zip(guards, verdicts)]
    hidden = _render_refusal(agent, node.prompt_template, block, prompts, slugs)
    if hidden:
        raise ValueError(hidden)

    # Every node is made before the graph changes: one that cannot be made raises here.
    guarded = node.with_fields(prompt_template=node.prompt_template + block)
    added = [Node(checker, "agent", prompt_template=prompt, reads=inputs, writes=(verdict,),
                  role=node.role, route=node.route, timeout_s=node.timeout_s, outputs_only=True,
                  notes=f"guard checker for agent {agent!r}: judges rule {name!r} after each of "
                        "its runs")
             for checker, verdict, name, prompt in zip(checkers, verdicts, slugs, prompts)]
    added += [Node(fork, "fork", targets=checkers), Node(join, "join", sources=checkers),
              Node(gate, "gate", evaluator=GUARD_CHECK, reads=verdicts, required_reads=verdicts,
                   max_iterations=max_iterations, on_exhausted="fail_item")]
    graph.nodes[agent] = guarded
    for new in added:
        graph.add(new)
    graph.connect(agent, fork)
    graph.connect(fork, join)
    graph.connect(join, gate)
    graph.connect(gate, then, "proceed")
    graph.connect(gate, agent, "reloop")
    return GuardStage(agent=agent, fork=fork, join=join, gate=gate, checkers=checkers,
                      verdicts=verdicts)


def _read_verdict(path: Path) -> tuple[str, str, str, str]:
    """One verdict file, read by v1's rule: its classification (``missing``, ``malformed``,
    ``violation`` or ``pass``), why it is unreadable, its evidence and its fix."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return ("missing", "missing" if isinstance(exc, FileNotFoundError)
                else f"unreadable ({type(exc).__name__})", "", "")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:  # not UTF-8 or JSON, or past the parser's limits
        if isinstance(exc, json.JSONDecodeError):
            why = f"malformed: not one JSON object ({exc.msg})"
        elif isinstance(exc, UnicodeDecodeError):
            why = "malformed: not one JSON object (not UTF-8 text)"
        elif isinstance(exc, RecursionError):
            why = "malformed: nested too deeply to read"
        else:  # a number past the interpreter's digit limit
            why = f"malformed: unreadable JSON ({exc})"
        return "malformed", why, "", ""
    if not isinstance(data, dict):
        kind = {list: "array", str: "string", bool: "boolean", int: "number", float: "number",
                type(None): "null"}.get(type(data), type(data).__name__)
        return "malformed", f"malformed: a JSON {kind}, not an object", "", ""
    if not isinstance(data.get("violated"), bool):
        return "malformed", 'malformed: "violated" is not a JSON boolean', "", ""
    evidence, fix = data.get("evidence"), data.get("fix")
    return ("violation" if data["violated"] else "pass", "",
            evidence if isinstance(evidence, str) else "", fix if isinstance(fix, str) else "")


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _cut(text: str, size: int) -> str:
    """``text`` in at most ``size`` characters, a cut marked by a last ``…``; cut to 0
    characters it is empty, since even the mark would not fit."""
    return text if len(text) <= size else (text[:size - 1] + "…" if size > 0 else "")


def _fair(texts: list[str], space: int) -> list[str]:
    """``texts`` within ``space`` characters together: all whole when they fit, else a
    max-min fair share each -- shortest first, each at most an even share of what is left,
    so a short text's unused share goes to the longer ones -- every cut marked ``…`` (a
    share of 0 leaves the text empty)."""
    if sum(map(len, texts)) <= space:
        return list(texts)
    shares = [0] * len(texts)
    left = space
    for done, index in enumerate(sorted(range(len(texts)), key=lambda i: len(texts[i]))):
        shares[index] = min(len(texts[index]), left // (len(texts) - done))
        left -= shares[index]
    return [_cut(text, share) for text, share in zip(texts, shares)]


def _unreadable_message(unreadable: list[tuple[str, str]], total: int) -> str:
    """The `GuardVerdictError` message: each unreadable verdict with why, while they fit in
    `REASON_BUDGET` with the count of the rest, then the schema."""
    head = f"Guardrail verdicts unreadable ({len(unreadable)} of {total}): "
    tail = "\n" + _SCHEMA
    entries = [f"{name}: {_cut(why, _WHY_CHARS)}" for name, why in unreadable]

    def body(listed: int) -> str:
        rest = len(entries) - listed
        return "; ".join([*entries[:listed], *([f"… and {rest} more: see guards/"] if rest else [])])

    listed = len(entries)
    while listed and len(head) + len(body(listed)) + len(tail) > REASON_BUDGET:
        listed -= 1
    return head + body(listed) + tail


def _reloop_reason(violated: list[tuple[str, str, str]], total: int) -> str:
    """The reason a reloop hands the agent, within `REASON_BUDGET`: the header, one
    ``- <slug>: <fix>`` line per violated guard while each fits with at least its ``…``
    (then the count of the rest), the fixes fair-shared, their evidence when every share
    of it keeps `FIX_FLOOR` characters, and the footer naming the verdict files."""
    header = _HEADER.format(k=len(violated), n=total)
    prefixes = [f"- {name}: " for name, _evidence, _fix in violated]

    def rest(listed: int) -> list[str]:
        unlisted = len(violated) - listed
        return [f"… and {unlisted} more violated guards: see guards/"] if unlisted else []

    fixed = len(header) + 1 + len(_FOOTER)
    listed = len(violated)
    while listed and (fixed + sum(len(p) + 2 for p in prefixes[:listed])
                      + sum(len(line) + 1 for line in rest(listed))) > REASON_BUDGET:
        listed -= 1
    prefixes = prefixes[:listed]
    used = fixed + sum(len(p) + 1 for p in prefixes) + sum(len(line) + 1 for line in rest(listed))
    fixes = _fair([_one_line(fix) or _NONE_GIVEN for _n, _e, fix in violated[:listed]],
                  REASON_BUDGET - used)
    lines = [header, *(p + fix for p, fix in zip(prefixes, fixes)), *rest(listed)]
    used += sum(map(len, fixes))
    evidence = [_one_line(text) or _NONE_GIVEN for _n, text, _f in violated[:listed]]
    room = REASON_BUDGET - used - len("\nEvidence:") - sum(len(p) + 1 for p in prefixes)
    if evidence and room > 0:
        shown = _fair(evidence, room)
        if all(cut == whole or len(cut) - 1 >= FIX_FLOOR for cut, whole in zip(shown, evidence)):
            lines += ["Evidence:", *(p + text for p, text in zip(prefixes, shown))]
    return "\n".join([*lines, _FOOTER])


def check(ctx: RunContext) -> Verdict:
    """The guard gate (`GUARD_CHECK`): judge this round's verdict files, the gate's declared
    reads in guard order (each file's stem is its guard's slug).

    Raises `GuardVerdictError` naming every verdict that is missing or malformed (it wins
    over violations), so the gate fails. Else answers ``reloop`` with `_reloop_reason` when
    a guard is violated, and ``proceed`` when none is. Writes nothing and sets no fact.
    """
    reads = tuple(ctx.declared_reads)
    if not reads:
        raise ValueError(f"gate {ctx.node_id!r} declares no reads, so it is not a guard gate: "
                         "wire_guards declares each checker's verdict file among its gate's reads")
    unreadable: list[tuple[str, str]] = []
    violated: list[tuple[str, str, str]] = []
    for name in reads:
        kind, why, evidence, fix = _read_verdict(ctx.path(name))
        label = PurePosixPath(name).stem
        if kind in ("missing", "malformed"):
            unreadable.append((label, why))
        elif kind == "violation":
            violated.append((label, evidence, fix))
    if unreadable:
        raise GuardVerdictError(_unreadable_message(unreadable, len(reads)))
    if violated:
        return Verdict("reloop", _reloop_reason(violated, len(reads)))
    return Verdict("proceed", f"{len(reads)} guardrail(s) clean")
