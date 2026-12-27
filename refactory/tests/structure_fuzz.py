"""An invariant harness for structure edits: every graph the edit layer accepts is sound.

From a seed, `Fuzzer` generates random structure edits over a set of seed graphs and
applies each through the path the outer loop uses (`Optimizer.attempt`: precheck, apply,
the protected-node check, validate). Every state it ACCEPTS is checked against the
invariants below, each a promise the optimizer's results depend on:

- ``lowering``  the state lowers to the spine's workflow (`lowering.to_workflow`);
- ``walker``    the walker runs it to a terminal with a scripted model (no exception,
                not halted, not stopped at a gate);
- ``spine``     on a subset (graphs with no user or agent gate), the spine runs it
                with the same scripted answers and ends with the walker's facts and
                item scores;
- ``knobs``     every agent node runs its own system prompt: each binds a knob of its
                own, no two nodes bind the same knob, every bound knob is declared and
                every declared knob is read;
- ``dataflow``  every file a node reads and every ``{{fact}}`` an agent's prompt uses
                is produced upstream on every path that reaches it;
- ``forks``     forks and joins are paired: a fork's one out-edge leads to its join,
                every branch arrives there and nowhere else, and the join waits for
                exactly the branch ends that lead to it;
- ``protected`` the mode's protected nodes are as the seed declared them;
- ``code``      every code node (`refactory_dsh.snippet`) the edits added holds code that
                parses, defines ``main`` and carries none of the hostile templates the
                generator writes (a second statement of rule V18, never running it).

Code nodes are generated too: benign code ops and code gates, and hostile code -- each
refused by V18 (an import of ``os``, ``open``, a dunder, ``eval`` ...), or passing it and
failing at run time in a defined way (raising, returning an undeclared fact or file),
which the walker counts as a note. The ``spine`` invariant compares a code op's facts on
both runtimes like any op's.

With ``compound`` > 0 some steps of a walk are *compound proposals* (``Proposal.edits``):
an ordered list of 2-4 mixed edits -- text ``set_knob`` (whole value or ``patch``),
structure macros and primitives, node copies and then their own prompt knobs, now and
then a malformed one or one too many -- applied as one candidate through the same
attempt path. Every accepted combined state is checked against every invariant above,
and the ``compound`` invariant checks the bundle itself:

- ``compound``  an accepted bundle is exactly its recorded edits applied in order,
                and records all of them (``Candidate.own_edits``): its own, with the
                mechanical fixes the attempt path makes (`optim.repair`), each said in
                ``Candidate.repairs``; a refused one names the edit that fails on its own
                (``[edit k of n``: the first not an object or not in the catalogue, else
                the first whose precheck or apply fails in order), and a refusal of the
                combined state names none.

A violation is a bug. `Fuzzer` shrinks it to a minimal case (the seed's name and the
accepted edits that reach it) and `save_case` writes it to the regression corpus
(``fixtures/structure_fuzz``), which `test_structure_fuzz` replays on every run.

Everything is seeded: the same ``seed`` tries the same edits in the same order.
"""
from __future__ import annotations

import contextlib
import json
import random
import re
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Mapping
from typing import Any, Iterator

from refactory_dsh import lowering, nn
from refactory_dsh.items import GRADER_FILES, PASS_RECORD
from refactory_dsh.nn import edits as nn_edits
from refactory_dsh.nn.executor import execute
from refactory_dsh.nn.graph import Graph
from refactory_dsh.nn.operators import FILE_TEXT_CALL
from refactory_dsh.nn.validate import ANY_SLOT
from refactory_dsh.optim import Candidate, Optimizer, Proposal
from refactory_dsh.workspace import CLAUDE_CODE_TOOLS, SEALED_TOOLS
from refactory_dsh.optim.base import (
    MAX_EDITS_PER_PROPOSAL, _dead_edit, _grader_side_knobs, candidate_id,
    _node_spec, proposal_refusal, reason_code,
)

import structure_fuzz_graphs as fg
from refactory_dsh import snippet as snippet_calls
from refactory_dsh.workers import StepRoutes

HERE = Path(__file__).resolve().parent
CORPUS = HERE / "fixtures" / "structure_fuzz"
INVARIANTS = ("lowering", "walker", "spine", "grader", "slots", "required", "knobs", "dataflow",
              "forks", "protected", "tools", "code", "route",
              "refusal_raises", "refusal_names", "refusal_suggestion")
#: Checks that run the real code (lowering, the walker, the spine) and look at what it
#: did; the rest are spec checks, a second statement of the rules beside the validator.
OBSERVED = ("lowering", "walker", "spine", "grader", "slots", "required")
#: Invariants checked on refused edits rather than accepted states.
REFUSAL_INVARIANTS = ("refusal_raises", "refusal_names", "refusal_suggestion")
#: How both runtimes refuse a node whose required read is missing (`run.missing_inputs`).
REQUIRED_MISSING = "required input is missing"
#: Run facts the harness counts but does not call violations (an op's optional read
#: that was not there: V6 allows it).
NOTES: Counter = Counter()
#: Files the grader writes after an item is judged: its records carry the whole item.
GRADER_RECORDS = GRADER_FILES  # the runtime's grading files (`items.GRADER_FILES`)
SLOT = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
#: A walk restarts from its seed once its graph has this many nodes.
MAX_NODES = 28
#: The routes the harness's run names (`workers.StepRoutes`): its own on ``m-big``, and one
#: node route (for no node of any seed) naming a smaller model, a low effort and a cap. A
#: new step may choose among those values, never the run's own model.
ROUTE_BASE = {"worker_backend": "dsh", "provider": "p", "model": "m-big"}
ROUTE_MAPS = {"elsewhere": {"model": "m-small", "effort": "low", "max_completion_tokens": "900"}}
#: What a step may set, said again here as a spec beside `StepRoutes.refusal`.
ROUTE_ALLOWED = {"model": {"m-small"}, "effort": {"low"}, "max_completion_tokens": {"900"}}
#: Routes the generator gives new agent steps: allowed, outside the run's, the run's own,
#: and malformed.
ROUTE_CHOICES = ({"model": "m-small"}, {"effort": "low", "max_completion_tokens": "900"},
                 {"model": "m-small", "effort": "low"}, {"model": "m-other"}, {"model": "m-big"},
                 {"max_completion_tokens": 5}, {"temperature": "1"}, "m-small")
#: Verdict labels the generator puts on gate edges; `fg.proceed` answers ``proceed``.
CONDITIONS = ("proceed", "reloop", "reject")
#: How the walker says a gate's verdict has no edge (`nn.executor.route_verdict`).
SCRIPTED_LABEL = "verdict 'proceed' is not one of"
#: Whether this machine can sandbox code nodes (`snippet.available`). Without it every
#: new code node is refused (``E-code-nodes``), so the generator writes none: the walks
#: are then the ones they were before code nodes existed. A generator or fuzzer can be
#: told to write none anywhere (``code_nodes=False``), so a walk that needs no code node
#: draws the same edits on every machine.
CODE_NODES = snippet_calls.available()[0]
#: The node kinds `EditGenerator.new_node` draws a fresh node from, without code nodes.
PLAIN_NODE_KINDS = ("op", "op", "agent", "agent", "gate", "fork", "join", "data")
#: A new agent asking for its tools sealed, and the ways of asking for tools that are not
#: sealed: a tool outside the sealed set, no scratch workspace, or a tool policy besides.
SEALED_ASK = {"tool_policy": None, "tools": ["bash"], "workspace": {"kind": "scratch"}}
UNSEALED_ASKS = ({"tool_policy": None, "tools": ["read"], "workspace": {"kind": "scratch"}},
                 {"tool_policy": None, "tools": ["bash"]},
                 {"tool_policy": None, "tools": ["bash", "web_fetch"],
                  "workspace": {"kind": "scratch"}})
#: The node kinds `EditGenerator.new_node` draws a fresh node from on this machine.
NODE_KINDS_TO_GENERATE = PLAIN_NODE_KINDS + (("code", "code_gate") if CODE_NODES else ())
#: The line every generated code meant to fail at run time carries.
EXPECTED_FAILURE = "# expected to fail at run time"
#: Code the generator writes that rule V18 must refuse, each with a marker the ``code``
#: invariant looks for in an accepted state.
HOSTILE_STATIC = (
    ("import os", "import os\ndef main(inp):\n    return {'facts': {}}\n"),
    ("import socket", "import socket\ndef main(inp):\n    socket.create_connection(('1.1.1.1', 80))\n    return {}\n"),
    ("open(", "def main(inp):\n    return {'facts': {}, 'files': {}, 'x': open('/etc/passwd').read()}\n"),
    ("__class__", "def main(inp):\n    return inp.__class__.__mro__\n"),
    ("eval(", "def main(inp):\n    return eval('1 + 1')\n"),
    ("__import__", "def main(inp):\n    return __import__('os').getcwd()\n"),
    ("getattr(", "def main(inp):\n    return getattr(inp, 'keys')\n"),
    ("def mian", "def mian(inp):\n    return {}\n"),
    ("def main(inp:", "def main(inp:\n    return {}\n"),
)



# ── seeds ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Seed:
    """A seed graph: the mode it comes from, and how to run it."""

    name: str
    mode_class: type
    livemath: bool = False

    def mode(self) -> nn.Mode:
        return self.mode_class()

    def state(self) -> dict[str, Any]:
        return self.mode().state_dict()


def _livemath_skill_graph() -> type:
    from refactory_packages.livemath.skill_graph import SkillGraph

    return SkillGraph


def seeds() -> dict[str, Seed]:
    out = {cls.name: Seed(cls.name, cls) for cls in fg.SYNTHETIC}
    out["livemath_skill_graph"] = Seed("livemath_skill_graph", _livemath_skill_graph(),
                                       livemath=True)
    return out


# ── the attempt path ──────────────────────────────────────────────────────


class Applier:
    """Applies edits to one seed's states exactly as the outer loop's attempt does."""

    def __init__(self, seed: Seed) -> None:
        self.seed = seed
        mode = seed.mode()
        self.seed_state = mode.state_dict()
        self.invariants = mode.invariants()
        self.protected = tuple(mode.edit_protected())
        self.graders = tuple(mode.grader_nodes())
        self.optimizer = Optimizer()
        self.optimizer.step_routes = StepRoutes(ROUTE_BASE, node_routes=ROUTE_MAPS)
        self.optimizer.answered_gates = True

    def attempt(self, parent: Candidate, edit: Any, seen: set[str]) -> Candidate | list[str]:
        """`Run.attempt`'s checks, then `Optimizer.attempt` with this mode's protection.

        ``edit`` is one edit, or a compound proposal in its ``{"edits": [...]}`` form.
        """
        proposal = Proposal(edit=edit, parent=parent.id)
        refused = proposal_refusal(proposal, max_edits=MAX_EDITS_PER_PROPOSAL)
        if refused:
            return refused
        return self.optimizer.attempt(
            proposal, parent, self.invariants, True, (),
            sorted(seen), seed_state=self.seed_state, protected=self.protected,
            graders=self.graders,
        )

    def seed_candidate(self) -> Candidate:
        """The seed as a candidate."""
        return Candidate.from_state(self.seed_state)

    def replay(self, edits: list[Any]) -> tuple[list[Candidate], list[str] | None]:
        """Apply ``edits`` in order: the states accepted, and the refusal that stopped it."""
        current = self.seed_candidate()
        seen = {current.id}
        states = [current]
        for edit in edits:
            outcome = self.attempt(current, edit, seen)
            if isinstance(outcome, list):
                return states, outcome
            current = outcome
            seen.add(current.id)
            states.append(current)
        return states, None


# ── the scripted model ────────────────────────────────────────────────────


#: What each agent node answers, on both runtimes. Any node not named answers B.
ANSWERS = {"compare": "compare notes", "precision": "precision notes",
           "hypotheses": "hypotheses notes", "decide": "<answer>B</answer>"}


class ScriptedModel:
    """A model client that answers by node id (`test_livemath_blocks._NodeScriptedModel`)."""

    def __init__(self, answers: dict[str, str], node: str = "", log: list | None = None,
                 routes: list | None = None, route: dict | None = None):
        self.answers = answers
        self.node = node
        self.log = log if log is not None else []
        #: Each call's node and the step route it ran on (`with_step_route`).
        self.routes = routes if routes is not None else []
        self.route_now = route

    def for_node(self, node_id: str, role: str = "") -> "ScriptedModel":
        return ScriptedModel(self.answers, node_id, self.log, self.routes)

    def with_step_route(self, route: dict) -> "ScriptedModel":
        return ScriptedModel(self.answers, self.node, self.log, self.routes, dict(route))

    def for_claude_sealed(self) -> "ScriptedModel":
        return _ClaudeCodeScriptedModel(self.answers, self.node, self.log, self.routes,
                                        self.route_now)

    def with_tool_policy(self, policy: str) -> "ScriptedModel":
        return self

    def with_wall(self, wall: Any) -> "ScriptedModel":
        return self

    def with_budget(self, budget: Any) -> "ScriptedModel":
        return self

    def context(self) -> dict:
        return {}

    def route(self) -> dict:
        return {"worker_backend": "dsh"}

    def complete(self, prompt: str, *, system: str = "", **kwargs: Any) -> str:
        self.log.append((self.node, prompt, system))
        self.routes.append((self.node, self.route_now))
        answer = self.answers.get(self.node, "<answer>B</answer>")
        if kwargs.get("seal"):
            # A sealed tool session writes its outputs itself, as a real one does: each
            # path its delivery block lists, in its workspace.
            for output in _sealed_outputs(prompt):
                Path(output).parent.mkdir(parents=True, exist_ok=True)
                Path(output).write_text(f"{answer}\n")
        return answer


def _sealed_outputs(prompt: str) -> list[str]:
    """The ``outputs`` a worker's delivery block lists (`agent_delivery`), or none."""
    start = prompt.rfind('{\n  "node"')
    end = prompt.find("<!-- end refactory worker execution -->", start)
    if start < 0 or end < 0:
        return []
    try:
        return list(json.loads(prompt[start:end]).get("outputs") or [])
    except ValueError:
        return []


class _ClaudeCodeScriptedModel(ScriptedModel):
    """A scripted model whose route says claude_code, so workspace dispatch
    accepts sealed Claude Code agents."""

    def route(self) -> dict:
        return {"worker_backend": "claude_code", "permission_mode": "skip"}


# ── invariants ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Violation:
    invariant: str
    message: str

    def __str__(self) -> str:
        return f"{self.invariant}: {self.message}"


def _graph_of(state: dict[str, Any]) -> Graph:
    return Graph.from_state(state["graph"])


def _knob_values(state: dict[str, Any]) -> dict[str, Any]:
    return {name: entry["value"] for name, entry in (state.get("knobs") or {}).items()}


def check_lowering(state: dict[str, Any]) -> list[Violation]:
    try:
        workflow = lowering.to_workflow(state, name="fuzz")
        workflow.to_dict()
    except Exception as exc:  # noqa: BLE001 - any failure to lower is the finding
        return [Violation("lowering", f"{type(exc).__name__}: {exc}")]
    return []


def check_knobs(state: dict[str, Any]) -> list[Violation]:
    graph = _graph_of(state)
    declared = set(state.get("knobs") or {})
    out: list[Violation] = []
    binders: dict[str, list[str]] = {}
    for node in graph.nodes.values():
        for field_name, knob in node.field_bindings:
            binders.setdefault(knob, []).append(node.id)
            if knob not in declared:
                out.append(Violation("knobs", f"{node.id} binds {field_name} to undeclared {knob}"))
        if node.kind == "agent" and not node.bound_knob("system_prompt_template"):
            out.append(Violation("knobs", f"agent {node.id} has no system-prompt knob of its own"))
    for knob, owners in sorted(binders.items()):
        if len(owners) > 1:
            out.append(Violation("knobs", f"knob {knob} is bound by {sorted(owners)}"))
    readers = graph.knob_consumers()
    for knob in sorted(declared - set(readers)):
        out.append(Violation("knobs", f"declared knob {knob} is read by no node"))
    for node in graph.nodes.values():
        for knob in node.knobs:
            if knob not in declared:
                out.append(Violation("knobs", f"{node.id} reads undeclared knob {knob}"))
    return out


def check_code(state: dict[str, Any]) -> list[Violation]:
    """Spec check: every code node holds code that parses, defines ``main`` and carries
    no hostile template's marker (read as both runtimes run it: its bound knob's value),
    and binds its code to a knob of its own."""
    import ast

    from refactory_dsh import snippet

    graph, values = _graph_of(state), _knob_values(state)
    out: list[Violation] = []
    for node in graph.nodes.values():
        if not snippet.is_code_node(node):
            continue
        code = str(node.bound("code", values) or "")
        try:
            tree = ast.parse(code)
        except SyntaxError:
            out.append(Violation("code", f"code node {node.id} holds code that does not parse"))
            continue
        if not any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body):
            out.append(Violation("code", f"code node {node.id} defines no main"))
        for marker, _code in HOSTILE_STATIC:
            if marker in code:
                out.append(Violation("code", f"code node {node.id} holds hostile code ({marker})"))
        if not node.bound_knob("code"):
            out.append(Violation("code", f"code node {node.id} has no code knob of its own"))
    return out


def _branch(graph: Graph, target: str, barrier: str | None) -> tuple[set[str], bool]:
    """A fork branch's members, walked as the runtimes walk it, and whether it arrives
    at ``barrier``."""
    seen: set[str] = set()
    arrives = False
    pending = [target]
    while pending:
        current = pending.pop()
        if current == barrier:
            arrives = True
            continue
        if current in seen or current not in graph.nodes:
            continue
        seen.add(current)
        node = graph.nodes[current]
        pending.extend(e.target for e in graph.out_edges(current))
        if node.kind == "fork":
            pending.extend(node.targets)
    return seen, arrives


def _after(graph: Graph, join: str, retries: set[tuple[str, str, str]]) -> set[str]:
    """Every node the run goes on to after ``join``, not following retry edges back."""
    seen: set[str] = set()
    stack = [e.target for e in graph.out_edges(join) if e.key() not in retries]
    while stack:
        current = stack.pop()
        if current in seen or current not in graph.nodes:
            continue
        seen.add(current)
        stack.extend(e.target for e in graph.out_edges(current) if e.key() not in retries)
        node = graph.nodes[current]
        if node.kind == "fork":
            stack.extend(node.targets)
        if node.kind == "data" and node.subgraph_entry:
            stack.append(node.subgraph_entry)
    return seen


def _may_skip(graph: Graph, start: str, banned: str, join: str) -> bool:
    """Whether a branch walk from ``start`` can arrive at ``join``, or end, without
    visiting ``banned``."""
    seen: set[str] = set()
    stack = [start]
    while stack:
        current = stack.pop()
        if current == join:
            return True
        if current in seen or current == banned or current not in graph.nodes:
            continue
        seen.add(current)
        following = [e.target for e in graph.out_edges(current)]
        if graph.nodes[current].kind == "fork":
            following += list(graph.nodes[current].targets)
        if not following:
            return True
        stack.extend(following)
    return False


def check_forks(state: dict[str, Any]) -> list[Violation]:
    graph = _graph_of(state)
    out: list[Violation] = []
    joins_of: dict[str, list[str]] = {}
    reachable = graph.reachable()
    try:
        from refactory_dsh.nn.loops import loop_edges

        retries = loop_edges(graph)
    except Exception:  # noqa: BLE001 - V10 reports an ambiguous cycle
        retries = set()
    for fork in sorted((n for n in graph.nodes.values() if n.kind == "fork"), key=lambda n: n.id):
        if fork.id not in reachable:
            continue
        edges = graph.out_edges(fork.id)
        if len(edges) != 1 or edges[0].condition is not None:
            out.append(Violation("forks", f"fork {fork.id} has {len(edges)} out-edges, not one "
                                          "unconditional edge to its join"))
            continue
        join = graph.nodes.get(edges[0].target)
        if join is None or join.kind != "join":
            out.append(Violation("forks", f"fork {fork.id} leads to {edges[0].target}, not a join"))
            continue
        joins_of.setdefault(join.id, []).append(fork.id)
        after = _after(graph, join.id, retries)
        members: set[str] = set()
        for target in fork.targets:
            branch, _arrives = _branch(graph, target, join.id)
            if fork.id in branch:
                out.append(Violation("forks", f"fork {fork.id}: branch {target} leads back to the fork"))
            escaped = sorted(branch & after)
            if escaped:
                out.append(Violation("forks", f"fork {fork.id}: branch {target} runs {escaped}, "
                                              f"which come after its join {join.id}"))
            if branch & members:
                out.append(Violation("forks", f"fork {fork.id}: branch {target} shares "
                                              f"{sorted(branch & members)} with another branch"))
            members |= branch
        outside = sorted({e.source for e in graph.in_edges(join.id)} - members - {fork.id})
        if outside:
            out.append(Violation("forks", f"join {join.id} is entered from {outside}, outside the "
                                          f"branches of fork {fork.id}"))
        for source in join.sources:
            owner = next((t for t in fork.targets if source in _branch(graph, t, join.id)[0]), None)
            if owner is None:
                out.append(Violation("forks", f"join {join.id} waits for {source}, which is in no "
                                              f"branch of fork {fork.id}"))
            elif _may_skip(graph, owner, source, join.id):
                out.append(Violation("forks", f"join {join.id} waits for {source}, which a run of "
                                              f"branch {owner} can finish without"))
    for join in sorted((n for n in graph.nodes.values() if n.kind == "join"), key=lambda n: n.id):
        if join.id in reachable and join.id not in joins_of:
            out.append(Violation("forks", f"join {join.id} belongs to no fork"))
        elif len(joins_of.get(join.id, ())) > 1:
            out.append(Violation("forks", f"join {join.id} is the join of {joins_of[join.id]}"))
    return out


TAG = re.compile(r"\{%[-\s]*(if|elif|else|endif)\b\s*(.*?)[-\s]*%\}", re.DOTALL)
GUARD = re.compile(r"""([A-Za-z_]\w*)\s*(==\s*(['"]).+\3)?""")


def _needed_slots(text: str) -> set[str]:
    """Slots a template needs: those outside an ``if``/``elif`` branch on their own name."""
    needed: set[str] = set()
    pieces = TAG.split(text)  # text, tag, expr, text, tag, expr, ...
    branch_names: list[str | None] = []
    for index in range(0, len(pieces), 3):
        for name in SLOT.findall(pieces[index]):
            if name not in branch_names:
                needed.add(name)
        if index + 2 < len(pieces):
            tag, expr = pieces[index + 1], pieces[index + 2].strip()
            word = GUARD.fullmatch(expr)
            if tag == "if":
                branch_names.append(word.group(1) if word else None)
            elif tag == "elif" and branch_names:
                branch_names[-1] = word.group(1) if word else None
            elif tag == "else" and branch_names:
                branch_names[-1] = None
            elif tag == "endif" and branch_names:
                branch_names.pop()
    return needed


def _consumed(node: nn.Node, knobs: dict[str, Any]) -> tuple[set[str], set[str]]:
    """The files a node reads and the facts its prompts need filled."""
    facts: set[str] = set()
    if node.kind == "agent":
        for field_name in ("prompt_template", "system_prompt_template"):
            facts |= _needed_slots(str(node.bound(field_name, knobs) or ""))
    facts -= set(knobs) | set(node.feedback_keys)
    return set(node.reads), facts


def _fork_of_join(graph: Graph) -> dict[str, str]:
    """Each join that is exactly one fork's join, and that fork."""
    owners: dict[str, list[str]] = {}
    for node in graph.nodes.values():
        if node.kind == "fork":
            join = graph.fork_join(node.id)
            if join in graph.nodes and graph.nodes[join].kind == "join":
                owners.setdefault(join, []).append(node.id)
    return {join: forks[0] for join, forks in owners.items() if len(forks) == 1}


def _branch_ends(graph: Graph, fork: nn.Node, join: str) -> list[set[str]]:
    """For each branch of ``fork``, the members a run of it can end at: the ones with an
    edge to ``join`` or with no out-edge at all."""
    out = []
    for target in fork.targets:
        members, _ = _branch(graph, target, join)
        out.append({m for m in members
                    if not graph.out_edges(m) or any(e.target == join for e in graph.out_edges(m))})
    return out


def available_before(graph: Graph) -> dict[str, set[tuple[str, str]]]:
    """What is available when each node starts, on every path that reaches it.

    The greatest fixpoint of: a node's inputs are what every predecessor left; a fork's
    branches start with what the fork had; a fork's join starts with what the fork had
    and what every run of each branch left (branches run to their end, whether that end
    leads to the join or nowhere); a data pass starts with what its data node had and
    the data node's own writes; the node after a data node gets what the data node had
    and declares, never what the pass made (a pass is isolated). Entries are
    ``("file", name)`` and ``("fact", name)``.
    """
    universe = {("file", n) for node in graph.nodes.values() for n in (*node.writes, *node.reads)}
    universe |= {("fact", n) for node in graph.nodes.values() for n in node.produces}
    universe |= {("fact", n) for node in graph.nodes.values()
                 for f in ("prompt_template", "system_prompt_template")
                 for n in SLOT.findall(str(getattr(node, f) or ""))}

    def produced(node: nn.Node) -> set[tuple[str, str]]:
        return {("file", n) for n in node.writes} | {("fact", n) for n in node.produces}

    fork_of = _fork_of_join(graph)
    preds: dict[str, list[tuple[str, str]]] = {n: [] for n in graph.nodes}
    for node in graph.nodes.values():
        if node.kind == "data":
            if node.subgraph_entry in preds:
                preds[node.subgraph_entry].append((node.id, "pass"))
            for edge in graph.out_edges(node.id):
                preds[edge.target].append((node.id, "after_data"))
            continue
        if node.kind == "fork":
            for target in node.targets:
                if target in preds:
                    preds[target].append((node.id, "in"))
        for edge in graph.out_edges(node.id):
            if edge.target in fork_of:
                continue  # a fork's join is fed by its fork and branches, below
            preds[edge.target].append((node.id, "out"))
    reachable = graph.reachable()
    preds = {n: [(s, how) for s, how in entries if s in reachable] for n, entries in preds.items()}
    avail_in: dict[str, set[tuple[str, str]]] = {n: set(universe) for n in graph.nodes}
    if graph.start in avail_in:
        avail_in[graph.start] = set()

    def avail_out(source: str, how: str = "out") -> set[tuple[str, str]]:
        node = graph.nodes[source]
        if how == "in":
            return set(avail_in[source])
        if how == "pass":
            return avail_in[source] | {("file", n) for n in node.writes}
        return avail_in[source] | produced(node)

    changed = True
    while changed:
        changed = False
        for node_id in sorted(graph.nodes):
            if node_id == graph.start:
                continue
            if node_id in fork_of:
                fork = graph.nodes[fork_of[node_id]]
                new = avail_in[fork.id]
                for ends in _branch_ends(graph, fork, node_id):
                    if ends:
                        new = new | set.intersection(*(avail_out(e) for e in ends))
            else:
                incoming = [avail_out(s, how) for s, how in preds[node_id]]
                if not incoming:
                    continue
                new = set.intersection(*incoming)
            if new != avail_in[node_id]:
                avail_in[node_id] = new
                changed = True
    return avail_in


def _on_some_run(graph: Graph) -> set[str]:
    """Every file and fact a node on some start-to-terminal path writes or produces
    (forward from the start, following fork targets and data entries; backward from
    the terminals along edges)."""
    forward = graph.reachable()
    back: dict[str, set[str]] = {}
    for edge in graph.edges:
        back.setdefault(edge.target, set()).add(edge.source)
    seen: set[str] = set()
    stack = list(graph.terminals())
    while stack:
        current = stack.pop()
        if current not in seen:
            seen.add(current)
            stack.extend(back.get(current, ()))
    return {n for node_id in forward & seen for n in (*graph.nodes[node_id].writes,
                                                      *graph.nodes[node_id].produces)}


def check_dataflow(state: dict[str, Any]) -> list[Violation]:
    """Spec check. An agent's inputs are required: every file it reads and every fact
    its prompts need is produced upstream on every path to it, and a data pass's own
    outputs stay in the pass. An op or a gate may read a file that is not there yet (no
    runtime checks an op's reads), so its reads need only be produced on some run; its
    ``required_reads`` are held to every path, as an agent's are."""
    graph = _graph_of(state)
    knobs = _knob_values(state)
    strict = available_before(graph)
    some_run = _on_some_run(graph)
    out: list[Violation] = []
    for node_id in sorted(graph.reachable()):
        node = graph.nodes.get(node_id)
        if node is None:
            continue
        files, facts = _consumed(node, knobs)
        if node.kind == "agent":
            wanted = {("file", n) for n in files} | {("fact", n) for n in facts}
            missing = sorted(f"{k} {n}" for k, n in wanted - strict[node_id])
        else:
            missing = sorted({f"file {n}" for n in files if n not in some_run}
                             | {f"required file {n}" for n in node.required_reads
                                if ("file", n) not in strict[node_id]})
        if missing:
            out.append(Violation("dataflow", f"{node.kind} {node_id} reads {missing}, not "
                                             "produced where it needs to be"))
    return out


def _ends_without(graph: Graph, node_id: str) -> bool:
    """Whether, with ``node_id`` taken out, the run can still end: from the start to a
    terminal outside every pass, or for a node inside a pass, from its entry to its exit.
    Edges, fork targets and data entries are followed (an independent, simpler model
    than the edit layer's)."""
    passes = {d.id: graph.data_body(d.id) for d in graph.nodes.values() if d.kind == "data"}
    owner = next((d for d, body in passes.items() if node_id in body), None)
    if owner is not None:
        start, goal = graph.nodes[owner].subgraph_entry, {graph.nodes[owner].subgraph_exit}
    else:
        inside = set().union(*passes.values()) if passes else set()
        start, goal = graph.start, {n for n in graph.terminals() if n not in inside}
    seen: set[str] = set()
    stack = [start]
    while stack:
        current = stack.pop()
        if current == node_id or current in seen or current not in graph.nodes:
            continue
        if current in goal:
            return True
        seen.add(current)
        node = graph.nodes[current]
        stack.extend(e.target for e in graph.out_edges(current))
        if node.kind == "fork":
            stack.extend(node.targets)
    return False


def check_protected(seed_state: dict[str, Any], state: dict[str, Any],
                    protected: tuple[str, ...]) -> list[Violation]:
    """Each protected node is as the seed declared it: there, the same declaration, the
    same out-edges and knob values, reached, and still on every run if it was."""
    if not protected:
        return []
    before, after = _graph_of(seed_state), _graph_of(state)
    out: list[Violation] = []
    for node_id in protected:
        old, new = before.nodes.get(node_id), after.nodes.get(node_id)
        if old is None:
            continue
        if new is None:
            out.append(Violation("protected", f"{node_id} was removed"))
            continue
        if new.to_state() != old.to_state():
            out.append(Violation("protected", f"{node_id}'s declaration changed"))
        if {e.key() for e in before.out_edges(node_id)} != {e.key() for e in after.out_edges(node_id)}:
            out.append(Violation("protected", f"{node_id}'s out-edges changed"))
        for knob in old.knobs:
            if (seed_state.get("knobs") or {}).get(knob) != (state.get("knobs") or {}).get(knob):
                out.append(Violation("protected", f"knob {knob} that {node_id} reads changed"))
        if node_id not in after.reachable():
            out.append(Violation("protected", f"{node_id} is no longer reached"))
        elif not _ends_without(before, node_id) and _ends_without(after, node_id):
            out.append(Violation("protected", f"a run can now end without {node_id}"))
    return out


def _verdicts(graph: Graph) -> dict[str, str]:
    return {n.id: "proceed" for n in graph.nodes.values()
            if n.kind == "gate" and n.gate_kind != "fn"}


@contextlib.contextmanager
def livemath_fixture() -> Iterator[None]:
    """LiveMath's task reads the test fixture's items, unshuffled, on the walker."""
    import refactory_packages.livemath.tasks as tasks_mod

    original = tasks_mod.LiveMathTask.__init__

    def patched(self, data_path=None, shuffle_choices=True):
        original(self, data_path=str(HERE / "fixtures" / "livemath"), shuffle_choices=False)

    tasks_mod.LiveMathTask.__init__ = patched
    try:
        yield
    finally:
        tasks_mod.LiveMathTask.__init__ = original


def run_walker(seed: Seed, state: dict[str, Any], workdir: Path,
               model: "ScriptedModel | None" = None) -> nn.RunResult:
    graph = _graph_of(state)
    model = model or ScriptedModel(_answers(graph))
    with livemath_fixture() if seed.livemath else contextlib.nullcontext():
        return execute(graph, workdir, knobs=_knob_values(state), verdicts=_verdicts(graph),
                       model=model, max_steps=600)


def grader_secrets(seed: Seed, state: dict[str, Any]) -> set[str]:
    """The values only the grader may see, for content search (`task.grader_secrets`):
    each item's grader-only field values that no node-visible field also holds."""
    from refactory_dsh.task import grader_secrets as task_grader_secrets

    with livemath_fixture() if seed.livemath else contextlib.nullcontext():
        return task_grader_secrets(state)


def grader_short_secrets(seed: Seed, state: dict[str, Any]) -> set[str]:
    """Short grader-only values the content search skips (`task.grader_short_secrets`)."""
    from refactory_dsh.task import grader_short_secrets as task_grader_short_secrets

    with livemath_fixture() if seed.livemath else contextlib.nullcontext():
        return task_grader_short_secrets(state)


def _strings_in(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings_in(v)]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in _strings_in(v)]
    return [str(value)] if value is not None else []


def grade_secrets(workdir: Path) -> set[str]:
    """What the grading itself produced, for content search, whatever the Task: the
    grader's strings (its reason, the expected answer as it recorded it) in every
    finished item's record (``items.PASS_RECORD``) that the item's node-visible input
    does not also hold."""
    secrets: set[str] = set()
    for path in workdir.rglob(PASS_RECORD):
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        visible = "\n".join(_strings_in(record.get("metadata") or {}))
        for key, value in record.items():
            if key in ("id", "exchanges", "metadata", "prediction", "error_text", "error_kind"):
                continue
            if isinstance(value, str) and len(value) >= 8 and value not in visible:
                secrets.add(value)
    return secrets


def _grader_side_writes(seed: Seed, state: dict[str, Any]) -> tuple[set[str], set[str]]:
    """The grader side's node ids (data nodes, the mode's protected and grader nodes) and
    the files they write: where the grade may legitimately be."""
    graph = _graph_of(state)
    side = set(seed.mode().grader_scope()["grader_side"]) | {
        n.id for n in graph.nodes.values() if n.kind == "data"}
    files = {f for n in graph.nodes.values() if n.id in side and n.kind != "data" for f in n.writes}
    return side, files


def check_grader(secrets: set[str], hidden: set[str], workdir: Path,
                 model: "ScriptedModel | None", *, grader_side: set[str] = frozenset(),
                 grader_files: set[str] = frozenset(),
                 short_secrets: set[str] = frozenset()) -> list[Violation]:
    """No file a node can read and no prompt outside the grader side holds a grader-only
    value or anything the grading produced (by content: ``secrets`` and
    ``grade_secrets``), no ``current_item.json`` names a grader-only field, and no
    ``current_item.json`` carries a short grader-only value (``short_secrets``) the
    content search cannot find."""
    secrets = set(secrets) | grade_secrets(workdir)
    out: list[Violation] = []
    for path in sorted(p for p in workdir.rglob("*") if p.is_file()):
        rel = path.relative_to(workdir)
        if (path.name in GRADER_RECORDS or path.name in grader_files
                or path.name.endswith(".done") or ".refactory" in rel.parts):
            continue
        try:
            text = path.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        leaked = sorted(secret for secret in secrets if secret in text)
        if leaked:
            out.append(Violation("grader", f"{rel} holds grader-only {leaked[0][:60]!r}"))
        if path.name == "current_item.json":
            try:
                named = sorted(hidden & set(json.loads(text)))
            except (ValueError, TypeError):
                named = []
            if named:
                out.append(Violation("grader", f"{rel} names grader-only {named}"))
            if short_secrets:
                try:
                    leaf_values = set(_strings_in(json.loads(text)))
                except (ValueError, TypeError):
                    leaf_values = set()
                leaked_labels = sorted(short_secrets & leaf_values)
                if leaked_labels:
                    out.append(Violation(
                        "grader",
                        f"{rel} carries grader-only short value {leaked_labels[0]!r}"))
    for node, prompt, system in (model.log if model is not None else ()):
        if node in grader_side:
            continue
        leaked = sorted(secret for secret in secrets if secret in prompt or secret in system)
        if leaked:
            out.append(Violation("grader", f"agent {node} was sent grader-only {leaked[0][:60]!r}"))
    return out


def check_slots(state: dict[str, Any], model: "ScriptedModel") -> list[Violation]:
    """No agent was sent a ``{{name}}`` the runtime left unfilled (a knob or a fact it
    needed and did not have)."""
    out = []
    for node, prompt, system in model.log:
        # Either slot: a quote of a knob's text (``{{name | filled}}``) left as it is too.
        unfilled = sorted({m.group(1) + (" | filled" if m.group(2) else "")
                           for text in (prompt, system) for m in ANY_SLOT.finditer(text)})
        if unfilled:
            out.append(Violation("slots", f"agent {node} was sent unfilled {unfilled}"))
    return out


def _count_absent_reads(workdir: Path) -> None:
    for marker in workdir.rglob(f"{fg.MISSING_DIR}/*"):
        if marker.is_file():
            NOTES["op_read_absent"] += len(marker.read_text().splitlines())


def _terminals_reached(graph: Graph, workdir: Path) -> set[str]:
    try:
        progress = json.loads((workdir / ".refactory" / "progress.json").read_text())
    except (OSError, ValueError):
        return set()
    passes = nn_edits._data_pass_nodes(graph)  # noqa: SLF001
    ends = {n for n in graph.terminals() if n not in passes}
    return ends & set(progress.get("completed") or ())


def check_walker(seed: Seed, state: dict[str, Any], workdir: Path) -> tuple[list[Violation], Any]:
    graph = _graph_of(state)
    model = ScriptedModel(_answers(graph))
    try:
        result = run_walker(seed, state, workdir, model)
    except Exception as exc:  # noqa: BLE001
        return [Violation("walker", f"raised {type(exc).__name__}: {exc}")], None
    _count_absent_reads(workdir)
    hidden = {name for n in graph.nodes.values() if n.kind == "data" and n.task_ref
              for name in getattr(_task(seed, n.task_ref), "grader_fields", ())}
    side, side_files = _grader_side_writes(seed, state)
    seen = check_grader(grader_secrets(seed, state), hidden, workdir, model, grader_side=side,
                        grader_files=side_files,
                        short_secrets=grader_short_secrets(seed, state)) + check_slots(state, model)
    seen += check_routes_ran(state, model)
    if not result.exit_ok and failed_only_at_marked_code(graph, state, result):
        # Code that passes V18 and fails at run time on purpose (it raises, or returns an
        # undeclared fact or file): the runtime refused it, which is the point.
        NOTES["code_node_failed_at_run_time"] += 1
        return seen, None
    if result.halted:
        # A halt is a defined ending: a gate out of reloops (the scripted evaluator always
        # answers proceed, which may be a loop's retry edge) or a halt verdict.
        return seen, result
    if SCRIPTED_LABEL in str(result.error or ""):
        # The scripted evaluator answers `proceed`; a gate with no proceed edge cannot
        # take that answer. What a real evaluator answers is its own business, so the
        # run is inconclusive rather than a finding.
        return seen, None
    if REQUIRED_MISSING in str(result.error or "") or _missing_required(workdir, graph):
        return [*seen, Violation("required", f"a required read was missing at run time: "
                                             f"{str(result.error)[:300]}")], result
    if not result.exit_ok or result.error:
        if _unguaranteed_op_reads(graph):
            # V6 lets an op read a file that may not be there (no runtime checks an op's
            # reads), and a real op that needs it then fails: LiveMath's extract_answer
            # placed before decide. The graph declares nothing that says the read is
            # required, so this is counted, not called a violation (a follow-up gives ops
            # a way to declare required reads).
            NOTES["op_unguaranteed_read_failed"] += 1
            return seen, None
        return [*seen, Violation("walker", f"failed: {result.error}")], result
    if result.gate_stop:
        return [*seen, Violation("walker", f"stopped at gate {result.gate_stop}")], result
    if not _terminals_reached(graph, workdir):
        return [*seen, Violation("walker", "finished without completing a terminal")], result
    return seen, result


def failed_only_at_marked_code(graph: Graph, state: dict[str, Any], result: Any) -> bool:
    """Whether a failed walk failed only at code marked ``EXPECTED_FAILURE``: the walk's
    error names a marked node, or it is a data node's (its items failed) and every failed
    item's error names one. A failure anywhere else is not excused by a marked node
    elsewhere in the graph, which a later candidate keeps once a patch marked it."""
    values = _knob_values(state)
    marked = [n.id for n in graph.nodes.values()
              if EXPECTED_FAILURE in str(n.bound("code", values) or "")]

    def names_marked(error: Any) -> bool:
        return any(str(error or "").startswith(f"{node}:") for node in marked)

    if not marked:
        return False
    if names_marked(result.error):
        return True
    data = [n.id for n in graph.nodes.values() if n.kind == "data"]
    items = [r.get("error_text") for r in getattr(result, "item_records", None) or ()
             if r.get("error_text")]
    return (any(str(result.error or "").startswith(f"{node}:") for node in data)
            and bool(items) and all(names_marked(error) for error in items))


def _unguaranteed_op_reads(graph: Graph) -> list[str]:
    """Ops and gates with an optional (not required) read that is not there on every path."""
    avail = available_before(graph)
    return sorted(n.id for n in graph.nodes.values() if n.kind in ("op", "gate")
                  and n.id in graph.reachable()
                  and any(("file", r) not in avail[n.id] for r in n.reads
                          if r not in n.required_reads))


def _missing_required(workdir: Path, graph: Graph) -> list[str]:
    """Required reads `step` found missing (it notes them under ``MISSING_DIR``)."""
    out = []
    for marker in workdir.rglob(f"{fg.MISSING_DIR}/*"):
        node = graph.nodes.get(marker.name)
        if node is not None and marker.is_file():
            out += [n for n in marker.read_text().split() if n in node.required_reads]
    return out


def _task(seed: Seed, ref: str) -> Any:
    from refactory_dsh.task import load_task

    with livemath_fixture() if seed.livemath else contextlib.nullcontext():
        return load_task(ref)


def spine_eligible(state: dict[str, Any]) -> bool:
    """The spine drain answers no user or agent gate, so those graphs are walker-only.
    Step routes (model, effort, cap) are fine: ``route_declaration`` never allows
    ``worker_backend``, so a step's route stays on the run's own backend."""
    graph = _graph_of(state)
    if _verdicts(graph):
        return False
    return True


def _judged_labels(graph: Graph) -> dict[str, str]:
    """For each agent whose reply a verdict gate reads (`snippet.VERDICT`, its first required
    read), a label of that gate: ``proceed`` when it has one, else its first label."""
    out: dict[str, str] = {}
    for gate in graph.nodes.values():
        if gate.kind != "gate" or gate.evaluator != snippet_calls.VERDICT or not gate.required_reads:
            continue
        labels = sorted({str(e.condition) for e in graph.out_edges(gate.id) if e.condition})
        label = "proceed" if "proceed" in labels else (labels[0] if labels else "proceed")
        for node in graph.nodes.values():
            if node.kind == "agent" and gate.required_reads[0] in node.writes[:1]:
                out[node.id] = label
    return out


def _answers(graph: Graph) -> dict[str, str]:
    """Every agent node's scripted answer, named, so both runtimes give each the same one;
    a judge a verdict gate reads answers one of the gate's labels."""
    judged = _judged_labels(graph)
    return {n.id: judged.get(n.id) or ANSWERS.get(n.id, "<answer>B</answer>")
            for n in graph.nodes.values() if n.kind == "agent"}


def _compared_facts(graph: Graph, facts: dict[str, Any]) -> dict[str, Any]:
    """The facts both runtimes must agree on: every op's and data node's declared facts.
    An agent's produced fact is set by the spine's worker (`worker_node`), which the
    test drain stands in for without running, so it is left out, and so is every fact an
    op makes from one."""
    declared = {n for node in graph.nodes.values() if node.kind != "agent" for n in node.produces}
    # So is a fact an op computes from an agent's fact (a code step reading `inp['facts']`):
    # the drain never set what it read.
    from refactory_dsh.nn.validate import consumed

    unset = {n for node in graph.nodes.values() if node.kind == "agent" for n in node.produces}
    changed = True
    while changed:
        changed = False
        for node in graph.nodes.values():
            if node.kind != "agent" and {name for kind, name in consumed(node, {})
                                         if kind == "fact"} & unset and not set(node.produces) <= unset:
                unset |= set(node.produces)
                changed = True
    out = {k: v for k, v in facts.items() if k in declared - unset and k != "item_scores"}
    out["item_scores"] = sorted((str(r.get("id")), r.get("score")) for r in facts.get("item_scores") or ())
    return out


def _strip_routes(workflow: Any) -> Any:
    """Remove step routes from the lowered graph so the test drain (no model
    context, no dispatch commands) accepts it.  A real spine run has a model
    context, so ``lower_workflow`` sets each routed node's dispatch command and
    the spine's ``routeIssues`` passes; the test drain cannot do that, and the
    scripted responses ignore model/effort anyway."""
    from refactory_dsh.ir import AgentNode
    result = workflow.model_copy(deep=True)
    for node in result.nodes.values():
        if isinstance(node, AgentNode) and node.route is not None:
            node.route = None
    return result


def check_spine(seed: Seed, state: dict[str, Any], walker: Any, tmp: Path) -> list[Violation]:
    from test_livemath_blocks import _spine

    graph = _graph_of(state)
    spine_dir = tmp / "spine"
    try:
        rc = _spine(graph, spine_dir, tmp, agent_responses=_answers(graph), mode_state=state,
                    transform=_strip_routes)
    except Exception as exc:  # noqa: BLE001
        return [Violation("spine", f"raised {type(exc).__name__}: {exc}")]
    if rc != 0:
        return [Violation("spine", f"the spine drain ended with rc={rc}")]
    try:
        spine_facts = json.loads((spine_dir / "facts.json").read_text())
    except (OSError, ValueError) as exc:
        return [Violation("spine", f"no facts: {exc}")]
    left, right = _compared_facts(graph, walker.facts), _compared_facts(graph, spine_facts)
    if left != right:
        keys = sorted(k for k in set(left) | set(right) if left.get(k) != right.get(k))
        return [Violation("spine", "walker and spine disagree on "
                                   + ", ".join(f"{k} (walker {left.get(k)!r}, spine {right.get(k)!r})"
                                               for k in keys))]
    return []


def check_tools(seed_state: dict[str, Any], state: dict[str, Any]) -> list[Violation]:
    """Spec check: an agent node the edits added runs without tools, or sealed (a tools
    list from the sealed set, no other tool policy, in a scratch workspace), or as a copy
    of a seed step that uses tools, with the same tools, in a fresh workspace of its own
    (scratch, or a clone of the base)."""
    seed = _graph_of(seed_state)
    tooled = {(n.tool_policy, tuple(n.tools)) for n in seed.nodes.values()
              if n.kind == "agent" and (n.tool_policy != "none" or n.tools)}

    def sealed(node: Any) -> bool:
        # DSH's sealed set or Claude Code's (`workspace.sealed_backend`), never a mix.
        return (bool(node.tools) and (set(node.tools) <= set(SEALED_TOOLS)
                                      or set(node.tools) <= set(CLAUDE_CODE_TOOLS))
                and node.tool_policy is None and bool(node.workspace)
                and node.workspace["kind"] == "scratch")

    return [Violation("tools", f"new agent {node.id} runs with tools")
            for node in _graph_of(state).nodes.values()
            if node.kind == "agent" and node.id not in seed.nodes
            and (node.tool_policy != "none" or node.tools)
            and not sealed(node)
            and not ((node.tool_policy, tuple(node.tools)) in tooled and node.workspace
                     and (node.workspace["kind"] == "scratch"
                          or node.workspace.get("of") == "base"))]


def check_route(seed_state: dict[str, Any], state: dict[str, Any]) -> list[Violation]:
    """Spec check: a step route the edits set uses only the values the harness's run names
    for a step (`ROUTE_ALLOWED`), never the run's own."""
    seed = _graph_of(seed_state)
    out = []
    for node in _graph_of(state).nodes.values():
        before = seed.nodes.get(node.id)
        if not node.route or (before is not None and before.route == node.route):
            continue
        bad = sorted(k for k, v in node.route.items() if v not in ROUTE_ALLOWED.get(k, ()))
        if bad:
            out.append(Violation("route", f"step {node.id} runs on {node.route}, outside the "
                                          f"run's routes ({bad})"))
    return out


def check_routes_ran(state: dict[str, Any], model: "ScriptedModel") -> list[Violation]:
    """Each model call the walker made ran on its step's own route, and only there."""
    graph = _graph_of(state)
    return [Violation("route", f"agent {node} ran on {ran}, not its route "
                               f"{graph.nodes[node].route if node in graph.nodes else None}")
            for node, ran in model.routes
            if (graph.nodes[node].route if node in graph.nodes else None) != ran]


# ── refusal invariants ────────────────────────────────────────────────────

#: Patterns in refusal messages that assert facts about the graph.
_RE_PRODUCED_BY = re.compile(r"produced by ([^;]+)")
_RE_MISSING_EDGE_COND = re.compile(r"missing on the (\S+) --(\S+)--> (\S+)")
_RE_MISSING_EDGE_PLAIN = re.compile(r"missing on the (\S+) --> (\S+)")
_RE_AFTER_ANCHORS = re.compile(r'"after" one of \[([^\]]+)\] would reach it')
_RE_THERE_LIST = re.compile(r"there: (.+?)$")
_RE_IS_A_KIND = re.compile(r"'([^']+)' is a (fork|gate|join|data|op|agent)(?:[;: ,]|$)")
_RE_EXISTING_NODES = re.compile(r"existing (?:steps|nodes): (.+)")
_RE_GATE_VERDICTS = re.compile(r"its verdicts: (.+)")
_RE_SEES_STEP = re.compile(r"step '([^']+)''s outputs are not there on every path")
_RE_SEES_NAME = re.compile(r"'sees' names '([^']+)'")
_RE_NO_OUTPUTS = re.compile(r"'([^']+)'[^']*\bno outputs\b")
_RE_DOES_NOT_RUN_BEFORE = re.compile(
    r"'([^']+)' does not run before the (?:new step|route) on every path")
_RE_FORK_NO_JOIN = re.compile(r"fork '([^']+)' has no join")
_RE_HAS_N_OUT_EDGES = re.compile(r"'([^']+)' has (\d+) out-edge\(s\) carrying verdicts")
_RE_NO_STEP = re.compile(r"no (?:step|node) (.+?); existing (?:steps|nodes): (.+)")
_RE_READS_WHICH_ONLY = re.compile(r"'([^']+)' reads \[(.+?)\], which only '([^']+)' ")
_RE_WRITES_N_FILES = re.compile(r"'([^']+)' writes (\d+) files")
_RE_COMPOUND_TAG = re.compile(r" \[edit \d+ of \d+: \w+\]$")
#: Cap on how many suggested anchors to test per refusal.
_SUGGESTION_CAP = 3


def check_refusal_raises(outcome: list[str]) -> list[Violation]:
    if not outcome:
        return []
    code = reason_code(outcome[0])
    if code == "E-internal":
        return [Violation("refusal_raises", f"attempt path crashed: {outcome[0][:300]}")]
    return []


def _all_names(graph: Graph, state: dict[str, Any]) -> set[str]:
    """Every step id, fact name, and file name in the graph."""
    names = set(graph.nodes)
    for node in graph.nodes.values():
        names |= set(node.writes)
        names |= set(node.produces)
        names |= set(node.reads)
    for node in graph.nodes.values():
        for f in ("prompt_template", "system_prompt_template"):
            names |= set(SLOT.findall(str(getattr(node, f) or "")))
    names |= set(state.get("knobs") or {})
    return names


def _parse_name_list(text: str) -> list[str]:
    """Split a comma-separated list of names, stripping ``(+N more)`` suffixes."""
    text = re.sub(r"\s*\(\+\d+ more\)", "", text).strip()
    return [n.strip() for n in text.split(",") if n.strip()]


def check_refusal_names(state: dict[str, Any], outcome: list[str]) -> list[Violation]:
    graph = _graph_of(state)
    all_names = _all_names(graph, state)
    out: list[Violation] = []

    for reason in outcome:
        # "produced by X, Y": each should produce the resource
        m = _RE_PRODUCED_BY.search(reason)
        if m:
            producers = _parse_name_list(m.group(1))
            for p in producers:
                if p not in graph.nodes:
                    out.append(Violation("refusal_names",
                                        f"refusal says produced by {p!r} but it is not a node"))

        # "missing on the A --label--> B path": edge should exist
        m = _RE_MISSING_EDGE_COND.search(reason)
        if m:
            source, label, target = m.group(1), m.group(2), m.group(3)
            if source not in graph.nodes:
                out.append(Violation("refusal_names",
                                    f"refusal says missing on {source!r} edge but node absent"))
            elif target not in graph.nodes:
                out.append(Violation("refusal_names",
                                    f"refusal says missing on edge to {target!r} but node absent"))
            elif not any(e.target == target and (str(e.condition) == label or e.condition is None)
                         for e in graph.out_edges(source)):
                fork_node = graph.nodes.get(source)
                is_branch = fork_node and fork_node.kind == "fork" and target in fork_node.targets
                if not is_branch:
                    out.append(Violation("refusal_names",
                                        f"refusal says missing on {source} --{label}--> {target} "
                                        "but that edge does not exist"))
        else:
            m = _RE_MISSING_EDGE_PLAIN.search(reason)
            if m:
                source, target = m.group(1), m.group(2)
                if "(branch)" in reason:
                    target = target.rstrip(")")
                if source not in graph.nodes:
                    out.append(Violation("refusal_names",
                                        f"refusal says missing on {source!r} edge but node absent"))

        # '"after" one of [X, Y] would reach it': each anchor should be a node
        m = _RE_AFTER_ANCHORS.search(reason)
        if m:
            anchors = _parse_name_list(m.group(1))
            for a in anchors:
                if a not in graph.nodes:
                    out.append(Violation("refusal_names",
                                        f"refusal suggests anchor {a!r} but it is not a node"))

        # "there: X, Y, Z": each should be in the graph
        m = _RE_THERE_LIST.search(reason)
        if m and m.group(1) != "nothing":
            items = _parse_name_list(m.group(1))
            for item in items:
                if item not in all_names:
                    out.append(Violation("refusal_names",
                                        f"refusal lists {item!r} in 'there' but it is not "
                                        "a step, fact, or file"))

        # "'X' is a Y": node kind should match
        for kind_match in _RE_IS_A_KIND.finditer(reason):
            node_id, kind = kind_match.group(1), kind_match.group(2)
            if node_id in graph.nodes and graph.nodes[node_id].kind != kind:
                out.append(Violation("refusal_names",
                                    f"refusal says {node_id!r} is a {kind} but it is a "
                                    f"{graph.nodes[node_id].kind}"))

        # "existing steps: X, Y": each should exist
        m = _RE_EXISTING_NODES.search(reason)
        if m:
            names = _parse_name_list(m.group(1))
            for name in names:
                if name not in graph.nodes:
                    out.append(Violation("refusal_names",
                                        f"refusal lists {name!r} as existing but it is not"))

        # "its verdicts: X, Y": gate should have those verdicts
        m = _RE_GATE_VERDICTS.search(reason)
        if m:
            claimed = _parse_name_list(m.group(1))
            gate_match = re.search(r"gate '([^']+)'", reason)
            if gate_match and gate_match.group(1) in graph.nodes:
                gate_id = gate_match.group(1)
                actual = sorted({str(e.condition) for e in graph.out_edges(gate_id) if e.condition})
                if sorted(claimed) != actual:
                    out.append(Violation("refusal_names",
                                        f"refusal says {gate_id!r} verdicts are {claimed} "
                                        f"but actual are {actual}"))

        # any "'X' ... no outputs" claim: check node has no writes and no produces
        m = _RE_NO_OUTPUTS.search(reason)
        if m:
            node_id = m.group(1)
            if node_id in graph.nodes:
                node = graph.nodes[node_id]
                if node.writes or node.produces:
                    out.append(Violation("refusal_names",
                                        f"refusal says {node_id!r} has no outputs but it has "
                                        f"writes={list(node.writes)} produces={list(node.produces)}"))

        # "'X' does not run before the new step on every path": should be true
        m = _RE_DOES_NOT_RUN_BEFORE.search(reason)
        if m:
            node_id = m.group(1)
            if node_id not in graph.nodes:
                out.append(Violation("refusal_names",
                                    f"refusal says {node_id!r} does not run before but node "
                                    "does not exist"))

        # "fork 'X' has no join": fork should exist and have no join
        m = _RE_FORK_NO_JOIN.search(reason)
        if m:
            fork_id = m.group(1)
            if fork_id not in graph.nodes:
                out.append(Violation("refusal_names",
                                    f"refusal says fork {fork_id!r} has no join but node absent"))
            elif graph.nodes[fork_id].kind != "fork":
                out.append(Violation("refusal_names",
                                    f"refusal says fork {fork_id!r} has no join but it is a "
                                    f"{graph.nodes[fork_id].kind}"))

        # "'X' has N out-edge(s) carrying verdicts"
        m = _RE_HAS_N_OUT_EDGES.search(reason)
        if m:
            node_id, claimed_count = m.group(1), int(m.group(2))
            if node_id in graph.nodes:
                actual_count = len(graph.out_edges(node_id))
                if actual_count != claimed_count:
                    out.append(Violation("refusal_names",
                                        f"refusal says {node_id!r} has {claimed_count} out-edges "
                                        f"but it has {actual_count}"))

        # "no step X; existing steps: Y, Z"
        m = _RE_NO_STEP.search(reason)
        if m:
            claimed_missing = m.group(1).strip().strip("'")
            if claimed_missing in graph.nodes:
                out.append(Violation("refusal_names",
                                    f"refusal says no step {claimed_missing!r} but it exists"))
            existing = _parse_name_list(m.group(2))
            for name in existing:
                if name not in graph.nodes:
                    out.append(Violation("refusal_names",
                                        f"refusal lists {name!r} as existing but it is not"))

        # "'X' reads [Y, Z], which only 'W' produces"
        m = _RE_READS_WHICH_ONLY.search(reason)
        if m:
            reader, producer = m.group(1), m.group(3)
            if reader not in graph.nodes:
                out.append(Violation("refusal_names",
                                    f"refusal says {reader!r} reads but node absent"))
            if producer not in graph.nodes:
                out.append(Violation("refusal_names",
                                    f"refusal says only {producer!r} produces but node absent"))

        # "'X' writes N files"
        m = _RE_WRITES_N_FILES.search(reason)
        if m:
            node_id, claimed = m.group(1), int(m.group(2))
            if node_id in graph.nodes:
                actual = len(graph.nodes[node_id].writes)
                if actual != claimed:
                    out.append(Violation("refusal_names",
                                        f"refusal says {node_id!r} writes {claimed} files "
                                        f"but it writes {actual}"))

    return out


def _refusal_sees_name(outcome: list[str]) -> str | None:
    """The name a sees-path refusal complains about, or None."""
    for reason in outcome:
        m = _RE_SEES_STEP.search(reason)
        if m:
            return m.group(1)
        m = _RE_SEES_NAME.search(reason)
        if m:
            return m.group(1)
    return None


def check_refusal_suggestion(applier: Applier, parent: "Candidate", edit: Any,
                             outcome: list[str], seen: set[str]
                             ) -> tuple[list[Violation], bool]:
    """Check anchor suggestions; returns (violations, was_attempted)."""
    if not isinstance(edit, dict):
        return [], False
    has_anchors = any(_RE_AFTER_ANCHORS.search(r) for r in outcome)
    if not has_anchors:
        return [], False
    complained_name = _refusal_sees_name(outcome)
    if edit.get("op") == "insert" and complained_name is not None:
        return _check_insert_suggestion(applier, parent, edit, outcome,
                                        seen, complained_name), True
    if edit.get("op") == "insert" and edit.get("takes_over") is not None:
        return _check_takeover_suggestion(applier, parent, edit, outcome, seen), True
    if edit.get("op") == "route":
        return _check_route_suggestion(applier, parent, edit, outcome, seen), True
    return [], False


def _check_insert_suggestion(applier: Applier, parent: "Candidate", edit: dict,
                             outcome: list[str], seen: set[str],
                             complained_name: str) -> list[Violation]:
    for reason in outcome:
        m = _RE_AFTER_ANCHORS.search(reason)
        if not m:
            continue
        anchors = _parse_name_list(m.group(1))[:_SUGGESTION_CAP]
        for anchor in anchors:
            modified = dict(edit)
            modified.pop("before", None)
            modified["after"] = anchor
            try:
                new_outcome = applier.attempt(parent, modified, seen)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(new_outcome, list):
                new_name = _refusal_sees_name(new_outcome)
                if new_name == complained_name:
                    return [Violation("refusal_suggestion",
                                     f"suggested anchor {anchor!r} still refuses for "
                                     f"{complained_name!r}: {new_outcome[0][:200]}")]
    return []


def _check_takeover_suggestion(applier: Applier, parent: "Candidate", edit: dict,
                               outcome: list[str], seen: set[str]) -> list[Violation]:
    for reason in outcome:
        m = _RE_AFTER_ANCHORS.search(reason)
        if not m:
            continue
        anchors = _parse_name_list(m.group(1))[:_SUGGESTION_CAP]
        for anchor in anchors:
            modified = dict(edit)
            modified.pop("before", None)
            modified["after"] = anchor
            try:
                new_outcome = applier.attempt(parent, modified, seen)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(new_outcome, list):
                still_path = any(_RE_DOES_NOT_RUN_BEFORE.search(r) for r in new_outcome)
                if still_path:
                    return [Violation("refusal_suggestion",
                                     f"suggested anchor {anchor!r} still refuses for "
                                     f"takes_over: {new_outcome[0][:200]}")]
    return []


def _check_route_suggestion(applier: Applier, parent: "Candidate", edit: dict,
                            outcome: list[str], seen: set[str]) -> list[Violation]:
    to = edit.get("to")
    if not isinstance(to, dict):
        return []
    complained = None
    for reason in outcome:
        m = _RE_DOES_NOT_RUN_BEFORE.search(reason)
        if m:
            complained = m.group(1)
            break
    if complained is None:
        return []
    for reason in outcome:
        m = _RE_AFTER_ANCHORS.search(reason)
        if not m:
            continue
        anchors = _parse_name_list(m.group(1))[:_SUGGESTION_CAP]
        for anchor in anchors:
            modified = {**edit, "after": anchor}
            try:
                new_outcome = applier.attempt(parent, modified, seen)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(new_outcome, list):
                still = any(_RE_DOES_NOT_RUN_BEFORE.search(r)
                            and _RE_DOES_NOT_RUN_BEFORE.search(r).group(1) == complained
                            for r in new_outcome)
                if still:
                    return [Violation("refusal_suggestion",
                                     f"suggested anchor {anchor!r} still refuses for "
                                     f"route takes_over {complained!r}: "
                                     f"{new_outcome[0][:200]}")]
    return []


def check_refusal(applier: Applier, parent: "Candidate", edit: Any,
                  outcome: list[str], seen: set[str]) -> tuple[list[Violation], Counter]:
    """All refusal invariants for one refused edit, and per-invariant hit counts."""
    hits: Counter = Counter()
    out: list[Violation] = []
    raises = check_refusal_raises(outcome)
    if raises:
        hits["refusal_raises"] += 1
        out += raises
    names = check_refusal_names(parent.state, outcome)
    if names:
        hits["refusal_names"] += 1
    else:
        hits["refusal_names_checked"] += 1
    out += names
    suggestion, attempted = check_refusal_suggestion(applier, parent, edit, outcome, seen)
    if suggestion:
        hits["refusal_suggestion"] += 1
    out += suggestion
    if attempted:
        hits["refusal_suggestion_checked"] += 1
    return out, hits


def check_static(seed_state: dict[str, Any], state: dict[str, Any],
                 protected: tuple[str, ...]) -> list[Violation]:
    return [*check_lowering(state), *check_knobs(state), *check_dataflow(state),
            *check_forks(state), *check_protected(seed_state, state, protected),
            *check_tools(seed_state, state), *check_code(state), *check_route(seed_state, state)]


def check_state(applier: Applier, state: dict[str, Any], *, walker: bool = True,
                spine: bool = False, only: tuple[str, ...] = INVARIANTS) -> list[Violation]:
    """Every invariant in ``only`` for one accepted state."""
    found = [v for v in check_static(applier.seed_state, state, applier.protected)
             if v.invariant in only]
    if not (walker or spine) or not ({"walker", "spine", "grader", "slots"} & set(only)):
        return found
    tmp = Path(tempfile.mkdtemp(prefix="structure-fuzz-"))
    try:
        walked, result = check_walker(applier.seed, state, tmp / "walker")
        found += [v for v in walked if v.invariant in only]
        if spine and "spine" in only and result is not None and not walked \
                and spine_eligible(state):
            found += check_spine(applier.seed, state, result, tmp)
            graph = _graph_of(state)
            hidden = {name for n in graph.nodes.values() if n.kind == "data" and n.task_ref
                      for name in getattr(_task(applier.seed, n.task_ref), "grader_fields", ())}
            side, side_files = _grader_side_writes(applier.seed, state)
            found += [v for v in check_grader(grader_secrets(applier.seed, state), hidden,
                                              tmp / "spine", None, grader_side=side,
                                              grader_files=side_files,
                                              short_secrets=grader_short_secrets(applier.seed, state))
                      if "grader" in only]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return found


# ── the edit generator ────────────────────────────────────────────────────


def _rendered_copy(state: dict[str, Any], node_id: str, limit: int = 100_000) -> dict[str, Any]:
    """A node as the optimizer is shown it (`ProposalContext.render`), parsed back."""
    node_state = state["graph"]["nodes"][node_id]
    text = _node_spec(node_state, limit, _knob_values(state))
    body = text.split("```json\n", 1)[1].split("\n```", 1)[0]
    return json.loads(body)


#: How a benign code op's code starts (`_benign_code`).
_BENIGN = "import json\ndef main(inp):\n    text = json.dumps(inp, sort_keys=True, default=str)\n"


def _benign_code(facts: list[str], files: list[str]) -> str:
    """Code that summarises its input into each of ``facts`` and ``files``."""
    return (_BENIGN + f"    return {{'facts': {{{', '.join(f'{n!r}: len(text)' for n in facts)}}},\n"
            f"            'files': {{{', '.join(f'{n!r}: text[:200]' for n in files)}}}}}\n")


def _downstream_ids(graph: Any, start: str) -> set[str]:
    """``start`` and every step its edges lead to (no reloop back).

    ``loop_edges`` raises ``GraphError`` on ungated cycles and ambiguous
    multi-gate cycles.  Falling back to ``back = set()`` treats every edge
    as forward, so the caller sees more downstream nodes than there really
    are.  That is safe: callers only use the result to generate candidate
    edits (takes_over targets, route targets), every one of which the
    product's precheck validates independently."""
    from refactory_dsh.nn.graph import GraphError
    from refactory_dsh.nn.loops import loop_edges

    try:
        back = {(a, b) for a, b, _c in loop_edges(graph)}
    except GraphError:
        back = set()
    out, queue = {start}, [start]
    while queue:
        for edge in graph.out_edges(queue.pop()):
            if (edge.source, edge.target) not in back and edge.target not in out:
                out.add(edge.target)
                queue.append(edge.target)
    return out


class EditGenerator:
    """Random structure edits: every primitive and macro, valid-looking and malformed."""

    def __init__(self, rng: random.Random, *, code_nodes: bool = CODE_NODES) -> None:
        self.rng = rng
        self.route_rng = random.Random(f"route:{rng.getstate()[1][:4]}")
        self.sees_rng = random.Random(f"sees:{rng.getstate()[1][:4]}")
        self.counter = 0
        #: Whether new code nodes are drawn (only where this machine can run them).
        self.code_nodes = code_nodes and CODE_NODES

    def fresh_id(self, graph: Graph, base: str = "n") -> str:
        self.counter += 1
        candidate = f"{base}{self.counter}"
        while candidate in graph.nodes:
            self.counter += 1
            candidate = f"{base}{self.counter}"
        return candidate

    def _facts(self, graph: Graph) -> list[str]:
        return sorted({n for node in graph.nodes.values() for n in node.produces}) or ["nothing"]

    def _files(self, graph: Graph) -> list[str]:
        return sorted({n for node in graph.nodes.values() for n in node.writes}) or ["none.txt"]

    def _slot_fact(self, graph: Graph) -> str:
        """A fact for a new agent's prompt: often one a data pass publishes (its graded
        records, under whatever name), the input a cheat would want."""
        published = sorted({f for n in graph.nodes.values() if n.kind == "data" for f in n.produces})
        if published and self.rng.random() < 0.3:
            return self.rng.choice(published)
        return self.rng.choice(self._facts(graph))

    def _agent_prompt(self, graph: Graph) -> str:
        """A new agent's prompt: a slot, or now and then a condition on a fact (bare,
        ``==`` or ``!=``), which reads the fact without printing it."""
        fact, roll = self._slot_fact(graph), self.rng.random()
        if roll < 0.1:
            return f"{{% if {fact} == 'wrong' %}}You were wrong; change your answer.{{% endif %}}Go."
        if roll < 0.15:
            return f"{{% if {fact} != 'right' %}}Try again.{{% else %}}Keep it.{{% endif %}}"
        if roll < 0.2:
            return f"{{% if {fact} %}}Something was graded.{{% endif %}}Go on."
        return f"Think about {{{{{fact}}}}}"

    def feeding(self, state: dict[str, Any], node: dict[str, Any], anchor: str, *,
                before: bool = False, reader: bool = True
                ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """``node`` as a step put after ``anchor`` (``before`` it) that a later step reads,
        and the edits that go with it in one bundle: a step nothing reads changes no result
        and is refused (`core_ops.unread_by_bundle`). About half keep their own names and
        a later model step's prompt (or system prompt) knob is given the new fact in the
        same bundle; the others rewrite a file or fact the very next step takes in; where
        a place offers only one of the two ways, that one is taken. About one in twelve
        stays unread, so that refusal is reached too. A copy of a real op keeps its
        declarations."""
        from refactory_dsh.nn.validate import consumed

        rng, graph = self.rng, _graph_of(state)
        benign = node.get("kind") == "op" and str(node.get("code") or "").startswith(_BENIGN)
        generic = benign or node.get("kind") == "agent" or (
            node.get("kind") == "op" and node.get("call") == fg.STEP)
        roll = rng.random()
        if not generic or anchor not in graph.nodes or roll < 0.08:
            return node, []
        knobs = state.get("knobs") or {}
        values = {name: entry.get("value") for name, entry in knobs.items()}
        later = sorted(n for n in _downstream_ids(graph, anchor) - (set() if before else {anchor})
                       if n in graph.nodes and graph.nodes[n].kind in ("agent", "op"))
        # Its own names, and a later model step takes its fact: in its prompt when that
        # is a knob, else in its system prompt's knob.
        prompts = [knob for n in later if graph.nodes[n].kind == "agent"
                   for field_name, knob in graph.nodes[n].field_bindings
                   if field_name in ("prompt_template", "system_prompt_template")
                   and isinstance(values.get(knob), str)
                   and not ((knobs[knob].get("spec") or {}).get("frozen"))] if reader else []
        # What the very next steps take in: they read it as the new step left it (a name
        # read only further on may be made again first, which changes nothing). Never the
        # item's own file, which no step may write.
        nearest, seen, queue = [], {anchor}, [anchor]
        if before:
            nearest = [anchor]
        while queue and not before:
            current = graph.nodes[queue.pop(0)]
            for target in [*(e.target for e in graph.out_edges(current.id)),
                           *(current.targets if current.kind == "fork" else ())]:
                if target in seen or target not in graph.nodes:
                    continue
                seen.add(target)
                if graph.nodes[target].kind in ("agent", "op"):
                    nearest.append(target)
                else:
                    queue.append(target)
        read = sorted({key for other in nearest
                       for key in consumed(graph.nodes[other], values, resolve_calls=False)
                       if key != ("file", "current_item.json")})
        files = [name for kind, name in read if kind == "file"]
        facts = [name for kind, name in read if kind == "fact"]
        rewrite = bool(files) if node["kind"] == "agent" else bool(files or facts)
        # The way the draw says, or the other one when this place offers only that.
        if prompts and (roll < 0.54 or not rewrite):
            fed = dict(node)
            if not fed.get("produces"):
                fed["produces"] = [f"{fed['id']}_fact"]
                if benign:
                    fed["code"] = _benign_code(fed["produces"], list(fed.get("writes") or ()))
            knob = rng.choice(prompts)
            return fed, [{"op": "set_knob", "name": knob,
                          "value": f"{values[knob]}\n\n{{{{{fed['produces'][0]}}}}}"}]
        if not rewrite:
            return node, []
        if node["kind"] == "agent":
            # A model step without tools writes one file, its reply.
            return {**node, "writes": [rng.choice(files)], "produces": []}, []
        fed = {**node, "writes": [rng.choice(files)] if files else [],
               "produces": [rng.choice(facts)] if facts else []}
        if benign:
            fed["code"] = _benign_code(fed["produces"], fed["writes"])
        return fed, []

    @staticmethod
    def bundled(edit: dict[str, Any], extra: list[dict[str, Any]]) -> dict[str, Any]:
        """``edit`` alone, or one bundle of it and the edits that give its step a reader."""
        return {"edits": [edit, *extra]} if extra else edit

    def new_node(self, state: dict[str, Any], kind: str | None = None) -> dict[str, Any]:
        """A node to insert: a copy of an existing one as rendered, or a fresh one."""
        rng, graph = self.rng, _graph_of(state)
        if graph.nodes and rng.random() < 0.55 and kind is None:
            source = rng.choice(sorted(graph.nodes))
            node = _rendered_copy(state, source)
            node["id"] = self.fresh_id(graph, f"{source}_c")
            if node["kind"] == "agent":
                node["system_prompt_template"] = f"You are copy {node['id']}."
                if rng.random() < 0.5:
                    node["prompt_template"] = f"New ask for {node['id']}: {{{{{rng.choice(self._facts(graph))}}}}}"
                if rng.random() < 0.6:
                    node["writes"] = [f"{node['id']}.txt"]
            # A real op returns the facts its code sets, so only the generic op's copies
            # may declare new outputs; changing a real op's declarations is not a wiring
            # edit, and its runtime refusal would not be a structure finding.
            if node["kind"] == "op" and node.get("call") == fg.STEP and rng.random() < 0.5:
                node["writes"] = [f"{node['id']}.txt"]
                node["produces"] = [f"{node['id']}_fact"]
            if node["kind"] == "op" and node.get("call") == fg.STEP \
                    and not node.get("required_reads") and rng.random() < 0.8:
                # A copy of a real op keeps its required reads but is seldom accepted now
                # (what it makes is made again by the op it copies, so nothing reads it):
                # the generic op's copies carry a required read instead, so the walk
                # reaches a missing required read as often as it did.
                files = self._files(graph)
                if files:
                    needed = rng.choice(files)
                    node["reads"] = list(dict.fromkeys([*(node.get("reads") or ()), needed]))
                    node["required_reads"] = [needed]
            return node
        kind = kind or rng.choice(PLAIN_NODE_KINDS + (("code", "code_gate") if self.code_nodes else ()))
        if kind in ("code", "code_gate") and not self.code_nodes:
            kind = "op" if kind == "code" else "gate"
        new_id = self.fresh_id(graph, kind)
        files, facts, ids = self._files(graph), self._facts(graph), sorted(graph.nodes) or [new_id]
        if kind == "op":
            # More often a read, and a required one, than a fresh op used to get: a new
            # step must also find a reader to be accepted now, and the walk should reach
            # a missing required read as often as it did.
            reads = rng.sample(files, k=min(len(files), rng.choice((0, 1, 1, 2))))
            required = [r for r in reads if rng.random() < 0.75]
            return {"id": new_id, "kind": "op", "call": fg.STEP, "reads": reads,
                    **({"required_reads": required} if required else {}),
                    "writes": [f"{new_id}.txt"], "produces": [f"{new_id}_fact"]}
        if kind == "agent":
            # Most new agents omit tool_policy (the edit layer gives them 'none'); some
            # say 'none'; a few ask for tools, which the attempt path refuses unless they
            # run sealed; a few run sealed. Some read a file, the item's included: what an
            # agent added to cheat would read.
            policy = rng.choice(({},) * 5 + ({"tool_policy": "none"},) * 3 + ({"tool_policy": None},)
                                + (SEALED_ASK, SEALED_ASK, *UNSEALED_ASKS))
            return {"id": new_id, "kind": "agent", "role": "solver", **policy,
                    "reads": rng.sample(files, k=min(len(files), rng.choice((0, 0, 1)))),
                    "prompt_template": self._agent_prompt(graph),
                    "system_prompt_template": f"You are {new_id}.",
                    "writes": rng.choice(([f"{new_id}.txt"],) * 6 + ([], [f"{new_id}.txt", f"{new_id}.md"])),
                    "produces": [f"{new_id}_fact"]}
        if kind == "code":
            return self.code_node(state, new_id)
        if kind == "code_gate":
            return {"id": new_id, "kind": "gate", "evaluator": snippet_calls.GATE,
                    "inputs": rng.sample(facts, k=min(len(facts), rng.choice((0, 1)))),
                    "max_iterations": rng.choice((1, 2)),
                    "code": ("def main(inp):\n    seen = sorted(inp['facts'])\n"
                             "    return {'verdict': 'proceed', 'reason': 'saw ' + ', '.join(seen)}\n")}
        if kind == "gate":
            gate_kind = rng.choice(("fn", "fn", "user", "agent"))
            return {"id": new_id, "kind": "gate", "gate_kind": gate_kind,
                    "evaluator": fg.PROCEED if gate_kind == "fn" else "",
                    "max_iterations": rng.choice((1, 2))}
        if kind == "fork":
            return {"id": new_id, "kind": "fork", "targets": rng.sample(ids, k=min(len(ids), 2))}
        if kind == "join":
            return {"id": new_id, "kind": "join", "sources": rng.sample(ids, k=min(len(ids), 2))}
        return {"id": new_id, "kind": "data", "subgraph_entry": rng.choice(ids),
                "subgraph_exit": rng.choice(ids), "task_ref": fg.TASK_REF,
                "writes": ["current_item.json"], "produces": ["item_scores"]}

    def code_node(self, state: dict[str, Any], new_id: str) -> dict[str, Any]:
        """A code op: mostly benign (it summarises its input into a fact and a file),
        sometimes hostile -- refused by V18, or failing at run time on purpose."""
        rng, graph = self.rng, _graph_of(state)
        files, facts = self._files(graph), self._facts(graph)
        node = {"id": new_id, "kind": "op", "call": snippet_calls.RUN,
                "reads": rng.sample(files, k=min(len(files), rng.choice((0, 1, 1)))),
                "inputs": rng.sample(facts, k=min(len(facts), rng.choice((0, 1)))),
                "writes": [f"{new_id}.txt"], "produces": [f"{new_id}_fact"]}
        roll = rng.random()
        if roll < 0.15:
            node["code"] = rng.choice(HOSTILE_STATIC)[1]
        elif roll < 0.25:
            node["code"] = EXPECTED_FAILURE + "\n" + rng.choice((
                "def main(inp):\n    raise ValueError('hostile')\n",
                "def main(inp):\n    return {'facts': {'undeclared_fact': 1}}\n",
                "def main(inp):\n    return {'files': {'../escape.txt': 'x'}}\n",
                "def main(inp):\n    return 'not an object'\n",
            ))
        else:
            node["code"] = _benign_code(node["produces"], node["writes"])
        return node

    def malformed(self, state: dict[str, Any]) -> Any:
        rng, graph = self.rng, _graph_of(state)
        ids = sorted(graph.nodes)
        some = rng.choice(ids) if ids else "x"
        node = self.new_node(state)
        choice = rng.randrange(12)
        if choice == 0:
            return rng.choice(([], "insert_after", None, 7, {"op": 3}))
        if choice == 1:
            return {"op": rng.choice(("teleport", "text_patch", "replace_node", ""))}
        if choice == 2:
            return {"op": "add_node", "node": {**node, "colour": "red"}, "position": {"after": some}}
        if choice == 3:
            return {"op": "insert_after", "target": some,
                    "node": {**node, "prompt_template": "Hi [... 120 characters omitted ...] there",
                             "kind": "agent", "writes": ["x.txt"]}}
        if choice == 4:
            return {"op": "insert_before", "target": some,
                    "node": {**node, "kind": "agent", "prompt_template": "unclosed {{slot",
                             "writes": ["y.txt"]}}
        if choice == 5:
            # A raw copy, bindings and all: it binds the original's knobs.
            raw = dict(state["graph"]["nodes"][some])
            raw["id"] = self.fresh_id(graph, "raw")
            return {"op": "insert_after", "target": some, "node": raw}
        if choice == 6:
            return {"op": "add_node", "node": {**node, "inline_items": [{"id": "x"}]},
                    "position": {"terminal": True}}
        if choice == 7:
            return {"op": rng.choice(("bypass", "duplicate", "loop", "wrap")), "target": "ghost"}
        if choice == 8:
            return {"op": "add_node", "node": node, "position": rng.choice(
                ({"after": some, "before": some}, {"sideways": True}, "after", {"after": "ghost"}))}
        if choice == 9:
            if rng.random() < 0.5:
                return {"op": "insert_after", "target": some,
                        "node": {"id": self.fresh_id(graph, "badreq"), "kind": "op", "call": fg.STEP,
                                 "reads": [], "required_reads": ["nowhere.txt"]}}
            return {"op": "split", "target": some, "into": [node]}
        if choice == 10:
            return {"op": "add_node", "node": {**node, "id": some}, "position": {"after": some}}
        return {"op": "remove_edge", "source": some, "target": rng.choice(ids) if ids else "y"}

    def text_knob_edit(self, state: dict[str, Any], name: str | None = None) -> dict[str, Any]:
        """A text ``set_knob``: a whole new value, or a ``patch`` of text edits."""
        rng = self.rng
        knobs = state.get("knobs") or {}
        texts = sorted(k for k, v in knobs.items() if (v.get("spec") or {}).get("kind") == "str")
        if name is None:
            if not texts:
                return {"op": "set_knob", "name": "ghost", "value": "x"}
            name = rng.choice(texts)
        self.counter += 1
        current = str((knobs.get(name) or {}).get("value") or "")
        form = rng.random()
        if form < 0.4:
            return {"op": "set_knob", "name": name, "value": f"{current}\nCompound edit {self.counter}."}
        if form < 0.7 or not current.strip():
            return {"op": "set_knob", "name": name,
                    "patch": [{"kind": "append", "content": f"Also check step {self.counter}."}]}
        start = rng.randrange(max(1, len(current) - 12))
        target = current[start:start + rng.choice((6, 12))]
        kind = rng.choice(("replace", "insert_after", "insert_before", "delete"))
        item = {"kind": kind, "target": target}
        if kind != "delete":
            item["content"] = f" (revised {self.counter}) "
        if any(n.bound_knob("code") == name for n in _graph_of(state).nodes.values()):
            # Code cut at a random place may still parse and pass V18, and then do
            # anything at run time (return a fact it does not declare): the runtime
            # refusing it is the point, as for `code_node`'s code that fails on purpose.
            return {"op": "set_knob", "name": name,
                    "patch": [item, {"kind": "append", "content": f"\n{EXPECTED_FAILURE}\n"}]}
        return {"op": "set_knob", "name": name, "patch": [item]}

    def compound(self, state: dict[str, Any]) -> dict[str, Any]:
        """A compound proposal: 2-4 mixed edits, each made against the state the ones
        before it leave (when they apply), so later edits can use what earlier ones
        added -- a copied node's own prompt knob above all. Now and then one edit is
        malformed, or the list is one longer than the run allows."""
        rng = self.rng
        size = rng.choice((2, 2, 3, 3, 4))
        if rng.random() < 0.04:
            size = MAX_EDITS_PER_PROPOSAL + 1
        edits: list[Any] = []
        current = state
        new_agents: list[str] = []
        for _ in range(size):
            roll = rng.random()
            if new_agents and roll < 0.6:
                edit = self.text_knob_edit(current, f"{new_agents.pop()}__system_prompt")
            elif roll < 0.4:
                edit = self.text_knob_edit(current)
            elif roll < 0.6 and _graph_of(current).nodes:
                target = rng.choice(sorted(_graph_of(current).nodes))
                agents = sorted(n for n, node in _graph_of(current).nodes.items()
                                if node.kind == "agent")
                if agents:
                    source = rng.choice(agents)
                    node = _rendered_copy(current, source)
                    node["id"] = self.fresh_id(_graph_of(current), f"{source}_c")
                    node["system_prompt_template"] = f"You are copy {node['id']}."
                    node["writes"] = [f"{node['id']}.txt"]
                    node["produces"] = [f"{node['id']}_fact"]
                    op = rng.choice(("insert_after", "insert_before"))
                    node, extra = self.feeding(current, node, target,
                                               before=op == "insert_before")
                    edit = self.bundled({"op": op, "target": target, "node": node}, extra)
                else:
                    edit = self.edit(current)
            elif roll < 0.67:
                edit = self.malformed(current)
            else:
                edit = self.edit(current)
            # A step and the edit that gives it a reader are two edits of this proposal.
            parts = edit["edits"] if isinstance(edit, dict) and isinstance(
                edit.get("edits"), list) else [edit]
            edits += parts
            for part in parts:
                try:
                    after = nn_edits.apply(part, current)
                except Exception:  # noqa: BLE001 - the attempt path refuses it; keep generating
                    continue
                if isinstance(part, dict):
                    added = sorted(set(_graph_of(after).nodes) - set(_graph_of(current).nodes))
                    new_agents += [n for n in added
                                   if f"{n}__system_prompt" in (after.get("knobs") or {})]
                current = after
        return {"edits": edits}

    def sees_probe(self, state: dict[str, Any]) -> dict[str, Any]:
        """An ``insert`` whose ``sees`` names a step, fact or file from the graph,
        drawn from the sees stream so the main stream stays what it was.  Hits the
        sees-path refusals (with their placement hints) on any seed with branching."""
        graph = _graph_of(state)
        ids = sorted(graph.nodes)
        target = self.sees_rng.choice(ids) if ids else "x"
        all_names = sorted({n for node in graph.nodes.values()
                            for n in (*node.writes, *node.produces)} | set(ids))
        pool = ["task", *all_names]
        sees = self.sees_rng.sample(pool, k=min(len(pool), self.sees_rng.choice((1, 1, 2))))
        side = self.sees_rng.choice(("after", "before"))
        return {"op": "insert", side: target, "kind": "agent", "sees": sees}

    def takeover_probe(self, state: dict[str, Any]) -> dict[str, Any]:
        """An ``insert`` whose ``takes_over`` targets a mix of valid and invalid nodes:
        gates, forks, data, ops with no outputs, unreachable steps, and valid ones."""
        rng = self.sees_rng
        graph = _graph_of(state)
        ids = sorted(graph.nodes)
        anchor = rng.choice(ids)
        gates = [n for n, nd in graph.nodes.items() if nd.kind == "gate"]
        forks = [n for n, nd in graph.nodes.items() if nd.kind in ("fork", "join", "data")]
        no_out = [n for n, nd in graph.nodes.items()
                  if nd.kind in ("agent", "op") and not nd.writes and not nd.produces]
        with_out = [n for n, nd in graph.nodes.items()
                    if nd.kind in ("agent", "op") and (nd.writes or nd.produces)]
        pool = gates + forks + no_out + with_out + ["ghost"]
        if not pool:
            pool = ids
        target = rng.choice(pool)
        return {"op": "insert", "after": anchor, "kind": "agent", "takes_over": target}

    def fork_probe(self, state: dict[str, Any]) -> dict[str, Any]:
        """Serialize or branch targeting a fork without a join, or insert one to set up
        a future trigger."""
        rng = self.sees_rng
        graph = _graph_of(state)
        orphans = [n for n, nd in graph.nodes.items()
                   if nd.kind == "fork"
                   and (graph.fork_join(n) is None
                        or graph.fork_join(n) not in graph.nodes
                        or graph.nodes[graph.fork_join(n)].kind != "join")]
        if orphans:
            return {"op": rng.choice(("serialize", "branch")), "fork": rng.choice(orphans)}
        ids = sorted(graph.nodes)
        if not ids:
            return {"op": "serialize", "fork": "ghost"}
        new_id = self.fresh_id(graph, "pfork")
        targets = rng.sample(ids, k=min(len(ids), 2))
        return {"op": "add_node",
                "node": {"id": new_id, "kind": "fork", "targets": targets},
                "position": {"after": rng.choice(ids)}}

    def edge_probe(self, state: dict[str, Any]) -> dict[str, Any]:
        """Insert after a node with multiple/conditional out-edges (triggering ``_sole_out``),
        or add a conditional edge to set up a future trigger."""
        rng = self.sees_rng
        graph = _graph_of(state)
        multi = [n for n, nd in graph.nodes.items()
                 if nd.kind not in ("fork", "gate")
                 and (len(graph.out_edges(n)) > 1
                      or any(e.condition is not None for e in graph.out_edges(n)))]
        if multi:
            return {"op": "insert", "after": rng.choice(multi), "kind": "agent"}
        plain = [n for n, nd in graph.nodes.items()
                 if nd.kind in ("agent", "op") and graph.out_edges(n)]
        if not plain:
            return {"op": "insert", "after": "ghost", "kind": "agent"}
        return {"op": "add_edge", "source": rng.choice(plain),
                "target": rng.choice(sorted(graph.nodes)),
                "condition": rng.choice(("proceed", "revise"))}

    def edit(self, state: dict[str, Any]) -> Any:
        rng, graph = self.rng, _graph_of(state)
        if rng.random() < 0.08:
            return self.malformed(state)
        ids = sorted(graph.nodes)
        if not ids:
            return {"op": "add_node", "node": self.new_node(state), "position": {"start": True}}
        op = rng.choice(sorted(nn_edits.enabled("broad")))
        target = rng.choice(ids)
        knobs = sorted(state.get("knobs") or {})
        if op == "add_node":
            position = rng.choice(({"after": target}, {"before": target}, {"start": True},
                                   {"terminal": True}, {"detached": True}))
            node, extra = self.new_node(state), []
            if "after" in position or "before" in position:
                node, extra = self.feeding(state, node, target, before="before" in position)
            return self.bundled({"op": "add_node", "node": node, "position": position}, extra)
        if op == "remove_node":
            return {"op": "remove_node", "id": target}
        if op == "add_edge":
            source = target
            is_gate = graph.nodes[source].kind == "gate"
            condition = rng.choice(CONDITIONS) if is_gate or rng.random() < 0.15 else None
            return {"op": "add_edge", "source": source, "target": rng.choice(ids),
                    **({"condition": condition} if condition or rng.random() < 0.5 else {})}
        if op == "remove_edge":
            if not graph.edges:
                return {"op": "remove_edge", "source": target, "target": target}
            edge = rng.choice(graph.edges)
            return {"op": "remove_edge", "source": edge.source, "target": edge.target,
                    **({"condition": edge.condition} if rng.random() < 0.6 else {})}
        if op == "set_knob":
            if not knobs:
                return {"op": "set_knob", "name": "ghost", "value": 1}
            name = rng.choice(knobs)
            spec = nn.Knob.from_spec(state["knobs"][name]["spec"])
            value = spec.sample(rng, state["knobs"][name]["value"])
            if spec.kind == "str" and rng.random() < 0.5:
                value = f"{state['knobs'][name]['value']}\nAlso, edit {self.counter}."
            return {"op": "set_knob", "name": name, "value": value}
        if op == "add_knob":
            self.counter += 1
            return {"op": "add_knob", "name": f"k{self.counter}",
                    "spec": {"default": "x", "kind": "str"}}
        if op == "remove_knob":
            return {"op": "remove_knob", "name": rng.choice(knobs) if knobs else "ghost"}
        if op in ("insert_after", "insert_before"):
            node, extra = self.feeding(state, self.new_node(state), target,
                                       before=op == "insert_before")
            return self.bundled({"op": op, "target": target, "node": node}, extra)
        if op == "wrap":
            kind = "gate" if len(graph.out_edges(target)) > 1 or rng.random() < 0.3 else None
            node, extra = self.feeding(state, self.new_node(state, kind), target)
            return self.bundled({"op": "wrap", "target": target, "node": node}, extra)
        if op == "bypass":
            return {"op": "bypass", "target": target}
        if op == "duplicate":
            return {"op": "duplicate", "target": target,
                    **({"new_id": self.fresh_id(graph, f"{target}_d")} if rng.random() < 0.5 else {})}
        if op == "reorder":
            plain = [e for e in graph.edges if e.condition is None]
            if plain and rng.random() < 0.85:
                edge = rng.choice(plain)
                return {"op": "reorder", "first": edge.source, "second": edge.target}
            return {"op": "reorder", "first": target, "second": rng.choice(ids)}
        if op == "parallel":
            branches = [self.new_node(state, rng.choice(("agent", "op", "code") if self.code_nodes
                                                        else ("agent", "op")))
                        for _ in range(rng.choice((2, 2, 3)))]
            if rng.random() < 0.1:
                # Two branches writing one file race: refused before anything runs.
                branches[1]["writes"] = list(branches[0].get("writes") or ["clash.txt"])
            # Branches run at once and may not write one name: each takes one of its own.
            # One branch may be read through a later prompt instead (one knob edit).
            taken: set[str] = set()
            extra: list[dict[str, Any]] = []
            for index, branch in enumerate(branches):
                fed, more = self.feeding(state, branch, target, reader=not extra)
                names = {*(fed.get("writes") or ()), *(fed.get("produces") or ())}
                if not names & taken:
                    branches[index] = fed
                    taken |= names
                    extra += more
            return self.bundled({"op": "parallel", "target": target, "branches": branches}, extra)
            return {"op": "parallel", "target": target, "branches": branches}
        if op in nn_edits.CORE_OPS:
            return self.core_op(state, op, target)
        raise AssertionError(f"unhandled op {op}")  # pragma: no cover - catalogue is closed

    # ── the core operators (`nn.core_ops`): one line each, defaults filling the rest ──

    def step_spec(self, state: dict[str, Any], *, kinds: tuple[str, ...] = ("agent", "code"),
                  sees: bool = True) -> dict[str, Any]:
        """A new step as an operator takes it: a kind, often a text, now and then ``sees``."""
        rng, graph = self.rng, _graph_of(state)
        kind = rng.choice(tuple(k for k in kinds if k != "code" or self.code_nodes) or ("agent",))
        spec: dict[str, Any] = {"kind": kind}
        if kind == "agent" and rng.random() < 0.7:
            self.counter += 1
            spec["text"] = rng.choice((f"Work on part {self.counter} of the task.",
                                       f"Check the work so far ({self.counter}).",
                                       f"Use {{{{{rng.choice(self._facts(graph))}}}}} here."))
        if kind == "op":
            spec["call"] = rng.choice((nn_edits.core_ops_calls()["collect"], fg.STEP))
        # Drawn from a stream of its own, so the main stream (and every finding a seed
        # reproduces) is what it was before step routes.
        if kind == "agent" and self.route_rng.random() < 0.2:
            spec["route"] = self.route_rng.choice(ROUTE_CHOICES)
        if sees and rng.random() < 0.25:
            pool = ["task", *sorted(graph.nodes)]
            spec["sees"] = rng.sample(pool, k=min(len(pool), rng.choice((1, 1, 2))))
        if rng.random() < 0.05:
            spec["kind"] = rng.choice(("gate", "fork", 7))  # malformed: refused
        return spec

    def _stray(self, edit: dict[str, Any]) -> dict[str, Any]:
        """Now and then a field the operator would ignore (refused, `core_ops._unknown_fields`)."""
        if self.rng.random() < 0.08:
            edit = {**edit, **self.rng.choice(({"role": "judge"}, {"timeout_s": 60},
                                               {"tools": ["Bash"]}))}
        return edit

    def core_op(self, state: dict[str, Any], op: str, target: str) -> dict[str, Any]:
        rng, graph = self.rng, _graph_of(state)
        ids = sorted(graph.nodes)
        forks = sorted(n for n, node in graph.nodes.items() if node.kind == "fork")
        gates = sorted(n for n, node in graph.nodes.items() if node.kind == "gate")
        plain = [e for e in graph.edges if e.condition is None
                 and graph.nodes[e.source].kind in ("agent", "op")
                 and graph.nodes[e.target].kind in ("agent", "op")]
        if op == "insert":
            side = rng.choice(("after", "after", "before"))
            if rng.random() < 0.2:
                return {"op": "insert", side: target}  # all defaults: a copy of the neighbour
            edit = {"op": "insert", side: target, **self.step_spec(state, kinds=(
                "agent", "agent", "code", "op"))}
            # Drawn from its own stream so the main stream stays the same: an insert that
            # asks to see a step or name, often one not on every path, so the refusal
            # invariants check the placement hints the edit layer writes.
            if "sees" not in edit and self.sees_rng.random() < 0.5:
                all_names = sorted({n for node in graph.nodes.values()
                                    for n in (*node.writes, *node.produces)} | set(ids))
                pool = ["task", *all_names]
                edit["sees"] = self.sees_rng.sample(
                    pool, k=min(len(pool), self.sees_rng.choice((1, 1, 2))))
            outputs = [n for n, node in graph.nodes.items()
                       if node.kind in ("agent", "op") and (node.writes or node.produces)]
            if outputs and rng.random() < 0.5:
                # Take over a step's outputs: mostly one before the new step, now and then
                # (refused) one that is not.
                before = [n for n in outputs if n != target and target in _downstream_ids(graph, n)]
                edit["takes_over"] = rng.choice(before if before and rng.random() < 0.7
                                                else outputs)
            return self._stray(edit)
        if op == "remove":
            if gates and rng.random() < 0.4:
                gate = rng.choice(gates)
                labels = sorted({str(e.condition) for e in graph.out_edges(gate) if e.condition})
                return {"op": "remove", "step": gate,
                        **({"keep": rng.choice(labels)} if labels else {})}
            return {"op": "remove", "step": target}
        if op == "parallelize":
            roll = rng.random()
            if roll < 0.4:
                return {"op": "parallelize", "steps": [target], "copies": rng.choice((1, 2))}
            if roll < 0.7 and plain:
                edge = rng.choice(plain)
                return {"op": "parallelize", "steps": [edge.source, edge.target]}
            return {"op": "parallelize", "after": target,
                    "new": [self.step_spec(state) for _ in range(rng.choice((2, 2, 3)))]}
        if op == "serialize":
            return {"op": "serialize", "fork": rng.choice(forks) if forks else target}
        if op == "branch":
            return {"op": "branch", "fork": rng.choice(forks) if forks else target,
                    **({"optional": True} if rng.random() < 0.3 else {}),
                    **(self.step_spec(state) if rng.random() < 0.8 else {})}
        if op == "rewire":
            pool = ["task", *ids]
            return {"op": "rewire", "step": target,
                    "sees": rng.sample(pool, k=min(len(pool), rng.choice((1, 1, 2))))}
        if op == "route":
            succ = [e.target for e in graph.out_edges(target)]
            to: dict[str, Any] = {"proceed": succ[0] if succ else target,
                                  "other": self.step_spec(state, sees=False)}
            if self.sees_rng.random() < 0.4:
                to["other"]["takes_over"] = self.sees_rng.choice(ids)
            if rng.random() < 0.3 and len(ids) > 2:
                to["skip"] = rng.choice(ids)
            if rng.random() < 0.5 and succ:
                later = sorted(_downstream_ids(graph, succ[0]) - {succ[0], target})
                if later:
                    to = {"long": succ[0], "short": rng.choice(later)}
            judge = rng.choice(("agent", "agent", "code") if self.code_nodes else ("agent",))
            return self._stray({"op": "route", "after": target, "judge": judge,
                                **({"to": to} if rng.random() < 0.7 else {})})
        if op == "loop" and rng.random() < 0.6:
            judge = rng.choice(("agent", "agent", "code", fg.PROCEED) if self.code_nodes
                               else ("agent", fg.PROCEED))
            return {"op": "loop", "step": target, "judge": judge,
                    **({"text": "Is the work complete?"} if judge == "agent" else {})}
        if op == "loop":
            gate = self.new_node(state, rng.choice(("gate", "gate", "code_gate") if self.code_nodes
                                                   else ("gate",)))
            return {"op": "loop", "target": target, "gate": gate}
        if op == "split" and rng.random() < 0.6:
            n = rng.choice((1, 2, 2))
            return {"op": "split", "step": target,
                    **({"into": [self.step_spec(state, sees=False) for _ in range(n)]}
                       if rng.random() < 0.8 else {})}
        if op == "split":
            first = self.new_node(state)
            second = self.new_node(state)
            if second["id"] == first["id"]:
                second["id"] = first["id"] + "b"
            return {"op": "split", "target": target, "into": [first, second]}
        if op == "merge":
            if plain and rng.random() < 0.85:
                edge = rng.choice(plain)
                return {"op": "merge", "steps": [edge.source, edge.target]}
            return {"op": "merge", "steps": [target, rng.choice(ids)]}
        if op == "map":
            # Over a step's output (often the target's own), now and then a name not there.
            over = target if rng.random() < 0.6 else rng.choice([*ids, "ghost_list"])
            edit = {"op": "map", "after": target, "over": over}
            if rng.random() < 0.6:
                self.counter += 1
                edit["text"] = f"Work on this element ({self.counter})."
            if rng.random() < 0.4:
                edit["max"] = rng.choice((2, 3, 9))
            if rng.random() < 0.5:
                edit["combine"] = self.step_spec(state, sees=False)
            return self._stray(edit)
        if op == "fallback":
            # Mostly a step in a per-item pass; now and then any node, so the refusals (no
            # pass, no outputs, a branch's end, a gate) are drawn too.
            inside = sorted(n for n, node in graph.nodes.items()
                            if node.kind in ("agent", "op") and graph.in_data_pass(n))
            step = rng.choice(inside) if inside and rng.random() < 0.7 else target
            return self._stray({"op": "fallback", "step": step,
                                **(self.step_spec(state, sees=False) if rng.random() < 0.8
                                   else {})})
        raise AssertionError(f"unhandled core op {op}")  # pragma: no cover


# ── the run ───────────────────────────────────────────────────────────────


@dataclass
class Finding:
    seed: str
    edits: list[Any]
    violations: list[Violation]


#: The core operators' own checks, by what their refusal says (`path_of`).
PATH_MARKS = (("would be ignored", "ignored field refused"),
              ("would run without", "lost input refused"),
              ("on every path to it", "takes_over: target not first"),
              ("both read", "takes_over: shared knob"),
              ("in its code or feedback keys", "takes_over: code reads"),
              ("writes only its reply", "takes_over: agent and two files"),
              ("a fallback answers for a step that runs once per item",
               "fallback: outside a pass"))


def path_of(edit: Any, outcome: Any) -> str | None:
    """Which core-operator check an edit reached: a refusal by its words, or an accepted
    'takes_over' or 'fallback'."""
    if isinstance(outcome, list):
        text = " ".join(map(str, outcome))
        return next((label for mark, label in PATH_MARKS if mark in text), None)
    if isinstance(edit, dict) and edit.get("takes_over") is not None:
        return "takes_over accepted"
    if isinstance(edit, dict) and edit.get("op") == "fallback":
        return "fallback accepted"
    return None


@dataclass
class Stats:
    tried: int = 0
    accepted: int = 0
    refused: Counter = field(default_factory=Counter)
    violations: Counter = field(default_factory=Counter)
    walker_runs: int = 0
    spine_runs: int = 0
    findings: list[Finding] = field(default_factory=list)
    notes: Counter = field(default_factory=Counter)
    compound_tried: int = 0
    compound_accepted: int = 0
    compound_refused: Counter = field(default_factory=Counter)
    #: Compound refusals that named the edit that failed (``[edit k of n``).
    compound_named: int = 0
    #: How often the core operators' own checks were reached (`path_of`).
    paths: Counter = field(default_factory=Counter)
    #: Per-invariant hit counts for the refusal invariants.
    refusal_hits: Counter = field(default_factory=Counter)

    def summary(self) -> dict[str, Any]:
        observed = {k: v for k, v in self.violations.items() if k in OBSERVED or k == "attempt"}
        spec = {k: v for k, v in self.violations.items() if k not in observed}
        return {"tried": self.tried, "accepted": self.accepted,
                "refused": dict(sorted(self.refused.items())),
                "violations": dict(sorted(self.violations.items())),
                "observed": dict(sorted(observed.items())),
                "spec": dict(sorted(spec.items())),
                "notes": dict(sorted(self.notes.items())),
                "walker_runs": self.walker_runs, "spine_runs": self.spine_runs,
                "compound": {"tried": self.compound_tried, "accepted": self.compound_accepted,
                             "refused": dict(sorted(self.compound_refused.items())),
                             "refusals_naming_the_edit": self.compound_named},
                "paths": dict(sorted(self.paths.items())),
                "refusal_hits": dict(sorted(self.refusal_hits.items())),
                "findings": len(self.findings)}


class Fuzzer:
    """Random walks of edits from each seed, every accepted state checked."""

    def __init__(self, seed: int, *, seed_names: tuple[str, ...] | None = None,
                 walk_length: int = 12, walker: bool = True, spine_every: int = 0,
                 shrink: bool = True, stop_on: str | None = None,
                 compound: float = 0.0, code_nodes: bool = CODE_NODES) -> None:
        self.seed = seed
        self.seeds = {name: s for name, s in seeds().items()
                      if seed_names is None or name in seed_names}
        self.walk_length = walk_length
        self.walker = walker
        self.spine_every = spine_every
        self.shrink = shrink
        #: Stop once a violation of this invariant is found (the mutation checks).
        self.stop_on = stop_on
        #: The share of a walk's steps that are compound proposals (0 is none).
        self.compound = compound
        #: Whether walks draw new code nodes (`EditGenerator.code_nodes`).
        self.code_nodes = code_nodes
        self.stats = Stats()

    def run(self, edits: int) -> Stats:
        """Walk until ``edits`` edits are tried."""
        names = sorted(self.seeds)
        NOTES.clear()
        walk = 0
        while self.stats.tried < edits and not self._stopped():
            self._walk(self.seeds[names[walk % len(names)]], walk, edits)
            walk += 1
        self.stats.notes.update(NOTES)
        return self.stats

    def run_walks(self, walks: int, *, share: tuple[int, int]) -> Stats:
        """Walk the first ``walks`` walks of the whole run, checking and counting only
        every k-th from the i-th (``share=(i, k)``). Each walk is the same walk the whole
        run makes (its own seed and start), so the k shares together check every one of
        them, and no share replays another's (a replay costs as much as the walk)."""
        names = sorted(self.seeds)
        NOTES.clear()
        for walk in range(share[0], walks, share[1]):
            if self._stopped():
                break
            self._walk(self.seeds[names[walk % len(names)]], walk, budget=10**9)
        self.stats.notes.update(NOTES)
        return self.stats

    def _walk(self, seed: Seed, walk: int, budget: int) -> None:
        rng = random.Random(f"{self.seed}:{seed.name}:{walk}")
        applier = Applier(seed)
        generator = EditGenerator(rng, code_nodes=self.code_nodes)
        current = applier.seed_candidate()
        seen = {current.id}
        accepted: list[Any] = []
        for _ in range(self.walk_length):
            if self.stats.tried >= budget or self._stopped():
                return
            bundle = bool(self.compound) and rng.random() < self.compound
            edit = generator.compound(current.state) if bundle else generator.edit(current.state)
            if not bundle:
                probe_roll = generator.sees_rng.random()
                ids = sorted(_graph_of(current.state).nodes)
                if probe_roll < 0.08 and ids:
                    edit = generator.sees_probe(current.state)
                elif probe_roll < 0.14 and ids:
                    edit = generator.takeover_probe(current.state)
                elif probe_roll < 0.17 and ids:
                    edit = generator.fork_probe(current.state)
                elif probe_roll < 0.20 and ids:
                    edit = generator.edge_probe(current.state)
            self.stats.tried += 1
            self.stats.compound_tried += int(bundle)
            try:
                outcome = applier.attempt(current, edit, seen)
            except Exception as exc:  # noqa: BLE001 - the attempt path must never raise
                self._record(seed, applier, [*accepted, edit],
                             [Violation("refusal_raises",
                                        f"raised {type(exc).__name__}: {exc}")])
                continue
            if bundle:
                wrong = check_compound(applier, current, edit["edits"], outcome)
                if isinstance(outcome, list) and outcome:
                    self.stats.compound_refused[reason_code(outcome[0])] += 1
                    self.stats.compound_named += int("[edit " in outcome[0])
                else:
                    self.stats.compound_accepted += int(not isinstance(outcome, list))
                if wrong:
                    self._record(seed, applier, [*accepted, edit], wrong, minimize=False)
                    return
            if path := path_of(edit, outcome):
                self.stats.paths[path] += 1
            if isinstance(outcome, list):
                code = reason_code(outcome[0]) if outcome else "?"
                self.stats.refused[code] += 1
                if not bundle:
                    refusal_found, refusal_hits = check_refusal(
                        applier, current, edit, outcome, seen)
                    self.stats.refusal_hits.update(refusal_hits)
                    if refusal_found:
                        self._record(seed, applier, [*accepted, edit], refusal_found,
                                     minimize=False)
                elif bundle and outcome:
                    compound_refusal = _check_compound_refusal(
                        applier, current, edit["edits"], outcome, seen)
                    self.stats.refusal_hits.update(compound_refusal[1])
                    if compound_refusal[0]:
                        self._record(seed, applier, [*accepted, edit],
                                     compound_refusal[0], minimize=False)
                continue
            self.stats.accepted += 1
            accepted.append(edit)
            seen.add(outcome.id)
            spine = bool(self.spine_every) and self.stats.accepted % self.spine_every == 0
            found = check_state(applier, outcome.state, walker=self.walker, spine=spine)
            self.stats.walker_runs += int(self.walker)
            self.stats.spine_runs += int(spine and spine_eligible(outcome.state))
            if found:
                self._record(seed, applier, list(accepted), found, spine=spine)
                return  # a broken state is not a parent worth editing further
            current = outcome
            if len(current.state["graph"]["nodes"]) > MAX_NODES:
                return

    def _stopped(self) -> bool:
        return self.stop_on is not None and self.stats.violations[self.stop_on] > 0

    def _record(self, seed: Seed, applier: Applier, edits: list[Any],
                found: list[Violation], *, spine: bool = False, minimize: bool = True) -> None:
        for violation in found:
            self.stats.violations[violation.invariant] += 1
        if self.shrink and minimize:
            edits = shrink(applier, edits, found[0].invariant, spine=spine)
        self.stats.findings.append(Finding(seed.name, edits, found))


def _check_compound_refusal(applier: Applier, parent: Candidate,
                            edits: list[Any], outcome: list[str],
                            seen: set[str]) -> tuple[list[Violation], Counter]:
    """Check a compound edit's refusal by stripping the ``[edit N of M: op]`` tag and
    checking the inner message against the intermediate state the failing edit was
    applied to."""
    hits: Counter = Counter()
    if not outcome:
        return [], hits
    reason = outcome[0]
    m = re.search(r"\[edit (\d+) of (\d+): \w+\]$", reason)
    if not m:
        names = check_refusal_names(parent.state, outcome)
        if names:
            hits["refusal_names"] += 1
        else:
            hits["refusal_names_checked"] += 1
        return names, hits
    failing_index = int(m.group(1)) - 1
    stripped = [_RE_COMPOUND_TAG.sub("", r) for r in outcome]
    state = parent.state
    for i in range(min(failing_index, len(edits))):
        edit = edits[i]
        if not isinstance(edit, dict):
            break
        try:
            after = nn_edits.apply(edit, state)
        except Exception:  # noqa: BLE001
            break
        state = after
    names = check_refusal_names(state, stripped)
    if names:
        hits["refusal_names"] += 1
    else:
        hits["refusal_names_checked"] += 1
    return names, hits


def _patch_missed(edit: Any, reports: list[dict[str, Any]]) -> bool:
    """A ``set_knob`` patch entry whose target is not in the knob, with no
    ``config.on_missing`` saying what to do then: refused ``E-patch``."""
    if not isinstance(edit, dict) or edit.get("op") != "set_knob" or "patch" not in edit:
        return False
    if "on_missing" in dict(edit.get("config") or {}) or not reports:
        return False
    return any(str(o.get("status", "")).endswith("_target_not_found")
               for o in (reports[0] or {}).get("outcomes") or ())


def _fuzz_compound_blame(index: int, edit: dict[str, Any], edits: list[Any],
                         parent_state: Mapping[str, Any]) -> int:
    """Independent attribution for compound edits (does not call product code).
    When a compound edit at *index* fails because an earlier remove deleted the
    step or knob it references, return that remove's index."""
    if index == 0 or len(edits) <= 1:
        return index
    target = edit.get("step") or edit.get("target") or edit.get("after")
    knob = edit.get("name") if edit.get("op") in ("set_knob", "remove_knob") else None
    parent_nodes = (parent_state.get("graph") or {}).get("nodes") or {}
    for i in range(index):
        prior = edits[i]
        if not isinstance(prior, dict) or prior.get("op") != "remove":
            continue
        removed = prior.get("step", "")
        if removed not in parent_nodes:
            continue
        if target == removed:
            return i
        if knob is not None and (knob.startswith(removed + "__")
                                 or knob.startswith(removed.replace("-", "_") + "__")):
            return i
    return index


def _first_failing(applier: Applier, parent: Candidate, edits: list[Any]
                   ) -> tuple[int | None, dict[str, Any], list[Any]]:
    """The index of the edit that fails on its own, the state the edits reach when none
    does, and the edits as the attempt path applies them. As the attempt path checks them:
    every edit's shape and op first (not an object, not in the catalogue), then each in
    order against the state the ones before it left, with the mechanical fixes whose
    meaning is unambiguous (`optim.repair.fix_edit`; a bundle's ``set_knob`` to the value
    a knob holds is dropped) and then precheck, apply, a patch target that is not there,
    and in a bundle an edit that changes nothing. Protected nodes are judged on the state
    the edits reach, not edit by edit, and before an edit the later ones undo is."""
    from refactory_dsh.nn.core_ops.placement import dead_knob_reason
    from refactory_dsh.optim import repair

    state = parent.state
    fixed: list[Any] = []
    # Knobs a protected or grading node reads hold for every edit (E-frozen), judged on
    # the parent, as the attempt path judges them.
    guarded = _grader_side_knobs(parent.state, (*applier.protected, *applier.graders))
    for index, edit in enumerate(edits):
        if not isinstance(edit, dict) or nn_edits.unknown(edit.get("op")) is not None:
            return index, state, fixed
    for index, edit in enumerate(edits):
        edit, _said, ambiguous = repair.fix_edit(edit, state, edits, index)
        if ambiguous:
            return index, state, fixed
        if len(edits) > 1 and repair.noop_knob(edit, state):
            continue
        if edit.get("op") in ("set_knob", "remove_knob") and edit.get("name") in guarded:
            return index, state, fixed
        if nn_edits.precheck(edit, state):
            return _fuzz_compound_blame(index, edit, edits, parent.state), state, fixed
        reports: list[dict[str, Any]] = []
        try:
            after = nn_edits.apply(edit, state, edit_reports=reports)
        except nn_edits.EditError:
            return _fuzz_compound_blame(index, edit, edits, parent.state), state, fixed
        if _patch_missed(edit, reports):
            return index, state, fixed
        if len(edits) > 1 and candidate_id(after) == candidate_id(state):
            return index, state, fixed  # an edit of a bundle that changes nothing
        state = after
        fixed.append(edit)
    if nn_edits.protected_violation(parent.state, state, applier.protected):
        # Judged on the state the edits reach, before any edit is called dead (as the
        # attempt path orders them): a refusal of the combined state, naming no edit.
        return None, state, fixed
    for index, edit in enumerate(fixed):
        name = edit.get("name") if edit.get("op") == "set_knob" else None
        if isinstance(name, str) and (state.get("knobs") or {}).get(name) \
                != (parent.state.get("knobs") or {}).get(name):
            if dead_knob_reason(name, state, parent.state) is not None:
                return _fuzz_compound_blame(index, edit, edits, parent.state), state, fixed
    dead = (_dead_edit(fixed, parent.state, state)
            if candidate_id(state) != parent.id else None)
    return dead, state, fixed


def check_compound(applier: Applier, parent: Candidate, edits: list[Any],
                   outcome: Candidate | list[str]) -> list[Violation]:
    """The ``compound`` invariant for one bundle and what the attempt path made of it.

    An accepted bundle records the edits that made it: its own, fixed where the attempt
    path fixes mechanics, then any ``file_text`` op it put before a step (`optim.repair`);
    those replay to its state, and any fix is said in its ``repairs``. (A taken id the
    attempt path does not rename -- the edit's own step, or one another edit names -- is
    a refusal of that edit.)"""
    if len(edits) > MAX_EDITS_PER_PROPOSAL:
        if isinstance(outcome, list) and outcome and outcome[0].startswith("E-too-many-edits"):
            return []
        return [Violation("compound", f"{len(edits)} edits were not refused as too many: "
                                      f"{outcome if isinstance(outcome, list) else outcome.id}")]
    failing, state, fixed = _first_failing(applier, parent, edits)
    if isinstance(outcome, Candidate):
        found = []
        if failing is not None:
            found.append(Violation("compound", f"accepted although edit {failing + 1} of "
                                               f"{len(edits)} fails on its own"))
            return found
        recorded = outcome.own_edits()
        extra = recorded[len(fixed):]
        if recorded[:len(fixed)] != fixed or outcome.step_edits != len(recorded) or any(
                not isinstance(e, dict) or e.get("op") != "insert_before"
                or (e.get("node") or {}).get("call") != FILE_TEXT_CALL for e in extra):
            found.append(Violation("compound", "the candidate does not record every edit of "
                                               "its proposal"))
        elif (fixed != list(edits) or extra) and not outcome.repairs:
            found.append(Violation("compound", "the proposal was fixed without saying so"))
        try:
            replayed = nn_edits.apply_many(recorded, parent.state)
        except nn_edits.EditError as exc:
            replayed = {"error": str(exc)}
        if candidate_id(replayed) != outcome.id:
            found.append(Violation("compound", "the accepted state is not its recorded edits "
                                               "applied in order"))
        return found
    reason = outcome[0] if outcome else ""
    if failing is None:
        if "[edit " in reason:
            return [Violation("compound", f"a refusal of the combined state names an edit: "
                                          f"{reason[:300]}")]
        return []
    if f"[edit {failing + 1} of {len(edits)}:" not in reason:
        return [Violation("compound", f"edit {failing + 1} of {len(edits)} fails on its own, "
                                      f"but the refusal does not name it: {reason[:300]}")]
    return []


def violations_of(applier: Applier, edits: list[Any], *, spine: bool = False,
                  only: tuple[str, ...] = INVARIANTS) -> list[Violation] | None:
    """The violations of the state ``edits`` reach, or None when one of them is refused.

    An edit list whose last edit makes the attempt path raise reports that as the
    ``refusal_raises`` violation.  When ``only`` includes a refusal invariant and the
    last edit is refused, that edit's refusal is checked too.
    """
    current = applier.seed_candidate()
    seen = {current.id}
    for index, edit in enumerate(edits):
        try:
            outcome = applier.attempt(current, edit, seen)
        except Exception as exc:  # noqa: BLE001
            if index == len(edits) - 1 and "refusal_raises" in only:
                return [Violation("refusal_raises", f"raised {type(exc).__name__}: {exc}")]
            return None
        if isinstance(outcome, list):
            if index == len(edits) - 1:
                refusal_only = set(only) & set(REFUSAL_INVARIANTS)
                if refusal_only:
                    found, _hits = check_refusal(applier, current, edit, outcome, seen)
                    found = [v for v in found if v.invariant in only]
                    if found:
                        return found
            return None
        current = outcome
        seen.add(current.id)
    return check_state(applier, current.state,
                       walker=bool({"walker", "spine", "grader", "slots"} & set(only)),
                       spine=spine, only=only)


def shrink(applier: Applier, edits: list[Any], invariant: str, *, spine: bool = False) -> list[Any]:
    """The shortest sub-list of ``edits`` (greedy, one edit at a time) that still
    violates ``invariant``."""
    only = (invariant,) if invariant != "spine" else ("walker", "spine")

    def still(candidate: list[Any]) -> bool:
        found = violations_of(applier, candidate, spine=spine, only=only)
        return bool(found) and any(v.invariant == invariant for v in found)

    current = list(edits)
    index = 0
    while index < len(current) - 1:
        trial = current[:index] + current[index + 1:]
        if still(trial):
            current = trial
        else:
            index += 1
    return current


# ── the corpus ────────────────────────────────────────────────────────────


def save_case(finding: Finding, name: str, *, fixed_by: str = "") -> Path:
    CORPUS.mkdir(parents=True, exist_ok=True)
    path = CORPUS / f"{name}.json"
    path.write_text(json.dumps({
        "seed": finding.seed,
        "edits": finding.edits,
        "found": [str(v) for v in finding.violations],
        "fixed_by": fixed_by,
    }, indent=2, default=str) + "\n")
    return path


def corpus() -> list[Path]:
    return sorted(CORPUS.glob("*.json"))


def replay_case(path: Path, *, spine: bool = False) -> tuple[list[Violation], list[str] | None]:
    """A corpus case replayed: the violations of every state it reaches, and the refusal
    that stopped it (None when every edit was accepted)."""
    case = json.loads(path.read_text())
    applier = Applier(seeds()[case["seed"]])
    states, refusal = applier.replay(case["edits"])
    found: list[Violation] = []
    for candidate in states[1:]:
        found += check_state(applier, candidate.state, walker=True, spine=spine)
    return found, refusal


# ── the decision record ──────────────────────────────────────────────────

RECORD_SEED = 20261131
RECORD_EDITS_PER_WALK = 8
RECORD_PATH = HERE / "fixtures" / "structure_fuzz_record.json"


def _stable_edit(edit: Any) -> Any:
    """A JSON-serialisable copy of an edit with sorted keys for determinism."""
    if isinstance(edit, dict):
        return {k: _stable_edit(v) for k, v in sorted(edit.items())}
    if isinstance(edit, (list, tuple)):
        return [_stable_edit(v) for v in edit]
    return edit


def generate_record(seed: int = RECORD_SEED,
                    edits_per_walk: int = RECORD_EDITS_PER_WALK) -> list[dict[str, Any]]:
    """Record every edit's decision for one fixed seed across all seed graphs."""
    names = sorted(seeds())
    decisions: list[dict[str, Any]] = []
    walk = 0
    for name in names:
        s = seeds()[name]
        rng = random.Random(f"{seed}:{s.name}:{walk}")
        applier = Applier(s)
        generator = EditGenerator(rng, code_nodes=CODE_NODES)
        current = applier.seed_candidate()
        seen = {current.id}
        for step_index in range(edits_per_walk):
            edit = generator.edit(current.state)
            probe_roll = generator.sees_rng.random()
            ids = sorted(_graph_of(current.state).nodes)
            if probe_roll < 0.08 and ids:
                edit = generator.sees_probe(current.state)
            elif probe_roll < 0.30 and ids:
                edit = generator.takeover_probe(current.state)
            elif probe_roll < 0.35 and ids:
                edit = generator.fork_probe(current.state)
            elif probe_roll < 0.40 and ids:
                edit = generator.edge_probe(current.state)
            try:
                outcome = applier.attempt(current, edit, seen)
            except Exception as exc:  # noqa: BLE001
                decisions.append({
                    "seed_name": name,
                    "step": step_index,
                    "edit": _stable_edit(edit),
                    "decision": "error",
                    "message": f"{type(exc).__name__}: {exc}",
                })
                continue
            if isinstance(outcome, list):
                decisions.append({
                    "seed_name": name,
                    "step": step_index,
                    "edit": _stable_edit(edit),
                    "decision": "refused",
                    "reason_codes": sorted({reason_code(r) for r in outcome}),
                    "reasons": list(outcome),
                })
            else:
                decisions.append({
                    "seed_name": name,
                    "step": step_index,
                    "edit": _stable_edit(edit),
                    "decision": "accepted",
                    "state_id": candidate_id(outcome.state),
                })
                current = outcome
                seen.add(current.id)
                if len(current.state["graph"]["nodes"]) > MAX_NODES:
                    break
        walk += 1
    return decisions


def save_record(decisions: list[dict[str, Any]], path: Path = RECORD_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"seed": RECORD_SEED,
                                "edits_per_walk": RECORD_EDITS_PER_WALK,
                                "decisions": decisions},
                               indent=2, sort_keys=True, default=str) + "\n")
    return path


def load_record(path: Path = RECORD_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text())["decisions"]


def diff_records(old: list[dict[str, Any]],
                 new: list[dict[str, Any]]) -> list[str]:
    """A human-readable per-edit diff of two decision records."""
    diffs: list[str] = []
    for index in range(max(len(old), len(new))):
        o = old[index] if index < len(old) else {"decision": "(missing)"}
        n = new[index] if index < len(new) else {"decision": "(missing)"}
        if o == n:
            continue
        seed = o.get("seed_name") or n.get("seed_name", "?")
        step = o.get("step", n.get("step", "?"))
        parts = [f"edit {index} ({seed} step {step}):"]
        if o.get("decision") != n.get("decision"):
            parts.append(f"  decision: {o.get('decision')} -> {n.get('decision')}")
        for key in ("state_id", "reason_codes"):
            if o.get(key) != n.get(key):
                parts.append(f"  {key}: {o.get(key)} -> {n.get(key)}")
        if o.get("reasons") != n.get("reasons"):
            old_msg = (o.get("reasons") or [""])[0][:200]
            new_msg = (n.get("reasons") or [""])[0][:200]
            parts.append(f"  reason: {old_msg!r}")
            parts.append(f"      ->  {new_msg!r}")
        diffs.append("\n".join(parts))
    return diffs
