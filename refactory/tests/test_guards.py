"""Agent guardrails (`refactory_dsh.nn.guards`), offline: the stage `wire_guards` adds at
build time and what it refuses, its validation and lowering, the spine's own check of the
lowered stage, opt-in protection, and the gate `check` that judges the verdict files; then
the stage run, with a scripted ``dsh`` behind the real model client, on the walker, on the
spine's workers and node runner and through its real drain, on a backend that is not
``dsh``, and inside a data pass on both runtimes.

Each test is named for the INT-001 spec's test plan: ``test_t<NN>_...``.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import Any, Callable

import pytest

from refactory_dsh import agent_delivery, lowering, nn, steering, workers
from refactory_dsh import run as run_mod
from refactory_dsh.ir import ForkNode, GateNode, JoinNode
from refactory_dsh.model import DshModelClient
from refactory_dsh.nn import edits as nn_edits
from refactory_dsh.nn import guards as guards_module
from refactory_dsh.nn.executor import CURRENT_ITEM, Executor
from refactory_dsh.nn.executor.context import render
from refactory_dsh.nn.guards import (DEFAULT_AUDIT_HINT, DEFAULT_MAX_ITERATIONS, FIX_FLOOR,
                                     GUARD_CHECK, GUARDRAILS_HEADER, MAX_GUARD_TEXT,
                                     MAX_RULES_BYTES, REASON_BUDGET, Guard, GuardStage,
                                     GuardVerdictError, check, segment, slug, wire_guards)
from refactory_dsh.nn.loops import LOOP_END_CALL, blind_reloops
from refactory_dsh.nn.validate import validate_state
from refactory_dsh.optim.refusals import _grader_side_knobs

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
SPINE = REPO_ROOT / "packages/workflow/workflow-spine/src/spine.ts"
NODE = shutil.which("node")
DRAIN_AGENT = REPO_ROOT / "packages/workflow/workflow-spine/tests/fixtures/data-drain-agent.mts"
PYTHON_BIN = str(REPO_ROOT / ".venv/bin")

#: `test_crashed_step_retry.py`'s condition for its spine drain runs.
needs_spine = pytest.mark.skipif(
    NODE is None
    or not (REPO_ROOT / "packages/workflow/workflow-spine/node_modules/@deepseek-ai/cordis").exists(),
    reason="the spine drain needs Node and the installed workspace (pnpm install)",
)

DRAFT = "Write draft.md."
PUBLISH = "Publish draft.md as published.md."
RULE_A = "draft.md must state Status: ready"
RULE_B = "draft.md must not contain TBD"
SLUG_A = "draft_md_must_state_status_ready"
SLUG_B = "draft_md_must_not_contain_tbd"
FOOTER = "Each checker's full verdict, evidence included, is in its file under guards/."
SCHEMA = ('Each verdict file must be exactly one JSON object and nothing else: '
          '{"violated": true|false, "evidence": "...", "fix": "..."}')
THIRTY_SIX = [Guard(f"draft.md must satisfy rule number {i} about content quality")
              for i in range(36)]


def header(violated: int, total: int) -> str:
    return (f"Guardrails violated ({violated} of {total}). Fix each one; the rules are listed "
            'under "## Guardrails (binding)" in your prompt.')


def unwired(*, done: bool = False, **draft: Any) -> nn.Graph:
    """``draft`` and its successor (``publish``, or a terminal ``done``), not connected."""
    graph = nn.Graph()
    graph.add(nn.Node("draft", "agent", **{"prompt_template": DRAFT, "writes": ("draft.md",),
                                           **draft}))
    if done:
        graph.add(nn.Node("done", "op", call=LOOP_END_CALL, score_effect="none"))
    else:
        graph.add(nn.Node("publish", "agent", prompt_template=PUBLISH, reads=("draft.md",),
                          writes=("published.md",)))
    return graph


def toy(guards: list[Guard] | None = None, *, done: bool = False, max_iterations: int = 2,
        **draft: Any) -> tuple[nn.Graph, GuardStage]:
    """The spec's toy graph: ``draft`` guarded by rules A and B with ``max_iterations`` 2,
    proceeding to ``publish`` (or to a terminal ``done``)."""
    graph = unwired(done=done, **draft)
    stage = wire_guards(graph, agent="draft", then="done" if done else "publish",
                        guards=[Guard(RULE_A), Guard(RULE_B)] if guards is None else guards,
                        max_iterations=max_iterations)
    return graph, stage


#: The graphs T-5 validates and lowers and T-10 hands to the spine's own validator.
GRAPHS: dict[str, Callable[[], tuple[nn.Graph, GuardStage]]] = {
    "one_guard": lambda: toy([Guard("draft.md must say ready")]),
    "toy": toy,
    "terminal_done": lambda: toy(done=True),
    "thirty_six": lambda: toy(THIRTY_SIX),
}


def mode_of(build: Callable[[], tuple[nn.Graph, GuardStage]]) -> nn.Mode:
    """A mode whose ``build()`` returns ``build``'s graph."""
    class Guarded(nn.Mode):
        def build(self) -> nn.Graph:
            return build()[0]
    return Guarded()


class ToyMode(nn.Mode):
    """The toy graph as a mode, unprotected (as v1 left a stage)."""

    def build(self) -> nn.Graph:
        graph, self.guard_stage = toy()
        return graph


class ProtectedToyMode(ToyMode):
    """The author guide's recipe: the guarded agent and its stage protected."""

    def protected_nodes(self) -> tuple[str, ...]:
        self.build()
        return ("draft", *self.guard_stage.node_ids)


def verdict_text(violated: Any, evidence: Any = "", fix: Any = "") -> str:
    return json.dumps({"violated": violated, "evidence": evidence, "fix": fix})


def gate_context(workdir: Path, verdicts: dict[str, str | bytes | None]) -> nn.RunContext:
    """The guard gate's context over the verdict files ``{slug: content, None for absent}``
    under ``guards/draft/``, its declared reads set as `run.build_op_context` sets them."""
    ctx = nn.RunContext(workdir)
    for name, content in verdicts.items():
        if content is None:
            continue
        path = workdir / "guards" / "draft" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode() if isinstance(content, str) else content)
    ctx._declared_reads = tuple(f"guards/draft/{name}.json" for name in verdicts)  # noqa: SLF001
    return ctx


def slugs_of(length: int, count: int) -> list[str]:
    """``count`` distinct slugs of ``length`` characters: 40, or 43 (a repeat's ``_NN``)."""
    return [("y" * 37 if length == 40 else "x" * 40) + f"_{i:02d}" for i in range(10, 10 + count)]


def fix_lines(reason: str) -> list[tuple[str, str]]:
    """``(slug, fix)`` of each ``- <slug>: <fix>`` line before any ``Evidence:``."""
    lines = reason.splitlines()
    end = lines.index("Evidence:") if "Evidence:" in lines else len(lines)
    pairs = (line[2:].split(": ", 1) for line in lines[1:end] if line.startswith("- "))
    return [(name, text) for name, text in pairs]


#: "T-2's request": what a person steered with, holding a ``{% raw %}`` and a ``%}`` -- text
#: that could close a template tag opener left unclosed in a prompt it is appended to.
T2_REQUEST = ("Port the site templates; wrap literal braces in {% raw %} blocks and close each "
              "tag with %}.")


def missing_guard_text(graph: nn.Graph, stage: GuardStage, guards: list[Guard],
                       workdir: Path) -> list[str]:
    """The guard text the rendered prompts no longer show -- the header, a ``- [slug] rule``
    line, a checker's whole rule or hint -- rendered as both runtimes render a prompt
    (`render`), with no knobs or facts."""
    ctx = nn.RunContext(workdir)
    agent = render(graph.nodes[stage.agent].prompt_template, ctx)
    missing = [] if GUARDRAILS_HEADER in agent else [GUARDRAILS_HEADER]
    for verdict, checker, guard in zip(stage.verdicts, stage.checkers, guards):
        text = render(graph.nodes[checker].prompt_template, ctx)
        hint = guard.audit_hint.strip() or DEFAULT_AUDIT_HINT
        missing += [piece for piece, shown in (
            (f"- [{PurePosixPath(verdict).stem}] {guard.rule.strip()}\n", agent),
            (f"Rule: {guard.rule.strip()}\n", text), (f"How to establish it: {hint}\n", text))
            if piece not in shown]
    return missing


def steered(graph: nn.Graph, workdir: Path) -> nn.Graph:
    """The graph as both runtimes run it once a person has steered: the run's ledger seeded
    with T-2's request and folded into every agent's prompt before rendering (`for_run`)."""
    steering.Ledger.seed(workdir, T2_REQUEST)
    graph = steering.for_run(graph, workdir)
    assert all(steering.STEERING_START in node.prompt_template
               for node in graph.nodes.values() if node.kind == "agent")
    return graph


# ── T-1 shape ────────────────────────────────────────────────────────────────


def test_t01_the_toy_stage_has_the_spec_shape():
    graph, stage = toy()
    checkers = (f"guard_draft_{SLUG_A}", f"guard_draft_{SLUG_B}")
    verdicts = (f"guards/draft/{SLUG_A}.json", f"guards/draft/{SLUG_B}.json")
    assert stage == GuardStage(agent="draft", fork="guard_draft_fork", join="guard_draft_join",
                               gate="guard_draft_gate", checkers=checkers, verdicts=verdicts)
    assert stage.node_ids == ("guard_draft_fork", *checkers, "guard_draft_join", "guard_draft_gate")
    assert len(graph.nodes) == 7 and set(graph.nodes) == {"draft", "publish", *stage.node_ids}
    assert len(graph.edges) == 5
    assert {(edge.source, edge.target, edge.condition) for edge in graph.edges} == {
        ("draft", stage.fork, None), (stage.fork, stage.join, None),
        (stage.join, stage.gate, None), (stage.gate, "publish", "proceed"),
        (stage.gate, "draft", "reloop")}
    fork, join, gate = (graph.nodes[node_id] for node_id in (stage.fork, stage.join, stage.gate))
    assert (fork.kind, fork.targets) == ("fork", checkers)
    assert (join.kind, join.sources) == ("join", checkers)
    assert (gate.kind, gate.gate_kind, gate.evaluator) == ("gate", "fn", GUARD_CHECK)
    assert gate.reads == gate.required_reads == verdicts
    assert (gate.max_iterations, gate.on_exhausted) == (2, "fail_item")
    for checker, verdict in zip(checkers, verdicts):
        node = graph.nodes[checker]
        assert (node.kind, node.reads, node.writes) == ("agent", ("draft.md",), (verdict,))
        assert node.outputs_only and node.produces == ()
        assert (node.tool_policy, node.workspace, node.retry) == (None, None, None)
        assert (node.role, node.route, node.timeout_s) == ("ceo", None, None)
        assert "'draft'" in node.notes and PurePosixPath(verdict).stem in node.notes
    # Only the agent's prompt changes; and it cannot see the verdict files, so a reloop
    # hands them on after the gate's reason.
    before = {k: v for k, v in unwired().nodes["draft"].to_state().items() if k != "prompt_template"}
    after = {k: v for k, v in graph.nodes["draft"].to_state().items() if k != "prompt_template"}
    assert after == before
    assert blind_reloops(graph, {}) == {stage.gate: {"reloop": list(verdicts)}}


def test_t01_checkers_take_the_agents_inputs_outputs_and_settings():
    graph = nn.Graph()
    graph.add(nn.Node("brief", "op", call=LOOP_END_CALL, writes=("brief.md", "notes.md")))
    graph.add(nn.Node("draft", "agent", prompt_template=DRAFT, reads=("brief.md", "notes.md"),
                      writes=("draft.md", "notes.md"), role="writer", route={"model": "m-1"},
                      timeout_s=600))
    graph.add(nn.Node("done", "op", call=LOOP_END_CALL, score_effect="none"))
    graph.connect("brief", "draft")
    stage = wire_guards(graph, agent="draft", then="done", guards=[Guard(RULE_A)])
    assert graph.nodes[stage.gate].max_iterations == DEFAULT_MAX_ITERATIONS == 3
    checker = graph.nodes[stage.checkers[0]]
    # The agent's reads, then its writes, in order, each once.
    assert checker.reads == ("brief.md", "notes.md", "draft.md")
    assert (checker.role, checker.route, checker.timeout_s) == ("writer", {"model": "m-1"}, 600)


def test_t01_a_36_guard_stage_keeps_guard_order():
    graph, stage = toy(THIRTY_SIX)
    checkers = tuple(f"guard_draft_{slug(guard.rule)}" for guard in THIRTY_SIX)
    assert stage.checkers == checkers and len(set(checkers)) == 36
    assert graph.nodes[stage.fork].targets == graph.nodes[stage.join].sources == checkers
    assert graph.nodes[stage.gate].reads == stage.verdicts == tuple(
        f"guards/draft/{slug(guard.rule)}.json" for guard in THIRTY_SIX)
    assert len(graph.nodes) == 2 + 36 + 3


# ── T-2 prompts ──────────────────────────────────────────────────────────────


def test_t02_the_rules_reach_the_agent_and_each_checker_judges_its_own():
    hint = "Run grep -n TBD draft.md and quote what it prints."
    graph = nn.Graph()
    graph.add(nn.Node("brief", "op", call=LOOP_END_CALL, writes=("brief.md",)))
    graph.add(nn.Node("draft", "agent", prompt_template=DRAFT, reads=("brief.md",),
                      writes=("draft.md",)))
    graph.add(nn.Node("publish", "agent", prompt_template=PUBLISH, reads=("draft.md",),
                      writes=("published.md",)))
    graph.connect("brief", "draft")
    stage = wire_guards(graph, agent="draft", then="publish",
                        guards=[Guard(RULE_A), Guard(f"  {RULE_B}\n", audit_hint=hint)])
    prompt = graph.nodes["draft"].prompt_template
    assert prompt.startswith(f"{DRAFT}\n\n{GUARDRAILS_HEADER}\n")
    assert prompt.count(GUARDRAILS_HEADER) == 1
    assert [line for line in prompt.splitlines() if line.startswith("- [")] == [
        f"- [{SLUG_A}] {RULE_A}", f"- [{SLUG_B}] {RULE_B}"]
    for checker, verdict, own, other, how in (
            (stage.checkers[0], stage.verdicts[0], RULE_A, RULE_B, DEFAULT_AUDIT_HINT),
            (stage.checkers[1], stage.verdicts[1], RULE_B, RULE_A, hint)):
        text = graph.nodes[checker].prompt_template
        assert "the guard checker for agent 'draft'" in text
        assert f"Rule: {own}\n" in text and other not in text
        assert f"How to establish it: {how}\n" in text
        assert "- brief.md\n- draft.md\n" in text  # the agent's inputs and outputs, by path
        assert "counts as violated" in text
        assert (f"Write exactly one JSON object, and nothing else (no prose, no Markdown "
                f"fence), to {verdict}, your declared output") in text
        assert ("If you cannot write files, make your final reply exactly that one JSON object "
                "and nothing else.") in text
        assert GUARDRAILS_HEADER not in text
    assert DEFAULT_AUDIT_HINT not in graph.nodes[stage.checkers[1]].prompt_template


@pytest.mark.parametrize("template", [
    DRAFT, "Write draft.md.{% if style_notes %} Follow the style notes.{% endif %}",
], ids=["toy", "closed-author-conditional"])
def test_t02_the_rendered_prompts_keep_every_rule_and_hint(tmp_path, template):
    guards = [Guard(RULE_A), Guard(RULE_B, audit_hint="Run grep -n TBD draft.md.")]
    graph, stage = toy(guards, prompt_template=template)
    assert missing_guard_text(graph, stage, guards, tmp_path) == []


@pytest.mark.parametrize("template, guards", [
    (DRAFT, [Guard(RULE_A), Guard(RULE_B)]),
    ("Write draft.md in a {{tone}} tone.",
     [Guard(RULE_A), Guard(RULE_B), Guard("Close every block with %} in templates/")]),
], ids=["toy", "author-slot-and-a-lone-close"])
def test_t02_the_steered_rendered_prompts_keep_every_rule_and_hint(tmp_path, template, guards):
    graph, stage = toy(guards, prompt_template=template)
    graph = steered(graph, tmp_path)
    assert missing_guard_text(graph, stage, guards, tmp_path) == []


# ── T-3 naming ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("rule, expected", [
    (RULE_A, SLUG_A),
    ("Alpha beta gamma delta epsilon zeta eta theta iota", "alpha_beta_gamma_delta_epsilon_zeta_eta"),
    ("a" * 20 + " " + "b" * 19 + " c", "a" * 20 + "_" + "b" * 19),
    ("a" * 20 + " " + "b" * 22 + " c", "a" * 20),
    ("x" * 50 + " tail", "x" * 40),
    ("!!!", "guard"),
], ids=["words", "forty-at-most", "exactly-forty", "stops-at-the-first-word-over", "long-first-word",
        "no-word"])
def test_t03_slug(rule, expected):
    assert slug(rule) == expected


def test_t03_reserved_and_repeated_slugs_take_a_number():
    _graph, stage = toy([Guard("fork"), Guard("Join!"), Guard("gate"), Guard("same rule"),
                         Guard("Same, rule."), Guard("same rule")])
    assert [PurePosixPath(verdict).stem for verdict in stage.verdicts] == [
        "fork_2", "join_2", "gate_2", "same_rule", "same_rule_2", "same_rule_3"]
    assert stage.checkers[:2] == ("guard_draft_fork_2", "guard_draft_join_2")


@pytest.mark.parametrize("agent_id, expected", [
    ("draft", "draft"), ("Draft-Step 1", "draft_step_1"), ("__A..b__", "a_b"), ("!!!", "")])
def test_t03_segment(agent_id, expected):
    assert segment(agent_id) == expected


def test_t03_ids_follow_the_segment_and_the_same_input_builds_the_same_state():
    graph = nn.Graph()
    graph.add(nn.Node("Draft-Step 1", "agent", prompt_template=DRAFT, writes=("draft.md",)))
    graph.add(nn.Node("done", "op", call=LOOP_END_CALL, score_effect="none"))
    stage = wire_guards(graph, agent="Draft-Step 1", then="done", guards=[Guard(RULE_A)])
    assert (stage.fork, stage.join, stage.gate) == (
        "guard_draft_step_1_fork", "guard_draft_step_1_join", "guard_draft_step_1_gate")
    assert stage.checkers == (f"guard_draft_step_1_{SLUG_A}",)
    assert stage.verdicts == (f"guards/draft_step_1/{SLUG_A}.json",)
    assert toy()[0].to_state() == toy()[0].to_state()
    assert mode_of(toy).state_dict() == mode_of(toy).state_dict()


# ── T-4 refusals ─────────────────────────────────────────────────────────────


def refuses(graph: nn.Graph, error: type[Exception], match: str, **call: Any) -> None:
    """``wire_guards`` raises ``error`` matching ``match``, and leaves ``graph`` as it was."""
    before = graph.to_state()
    with pytest.raises(error, match=match):
        wire_guards(graph, **{"agent": "draft", "then": "publish", "guards": [Guard(RULE_A)],
                              **call})
    assert graph.to_state() == before


def _plus(*nodes: nn.Node, edges: tuple[tuple[str, str], ...] = ()) -> nn.Graph:
    graph = unwired()
    for node in nodes:
        graph.add(node)
    for source, target in edges:
        graph.connect(source, target)
    return graph


#: One case per refusal of spec §4.5 (the payload cap has its own test below).
REFUSALS: dict[str, tuple[Callable[[], nn.Graph], dict[str, Any], type[Exception], str]] = {
    "1-agent-missing": (unwired, {"agent": "nope"}, nn.GraphError,
                        "'nope' is not an agent node of the graph"),
    "1-agent-not-an-agent": (lambda: _plus(nn.Node("prep", "op", call=LOOP_END_CALL)),
                             {"agent": "prep"}, nn.GraphError, "its kind is 'op'"),
    "2-then-missing": (unwired, {"then": "nope"}, nn.GraphError, "then 'nope' is not a node"),
    "2-then-is-the-agent": (unwired, {"then": "draft"}, nn.GraphError,
                            "is the guarded agent itself"),
    "3-agent-has-an-out-edge": (lambda: _plus(edges=(("draft", "publish"),)), {}, nn.GraphError,
                                "already has an out-edge"),
    "4-not-blocking": (lambda: unwired(blocking=False), {}, ValueError, "blocking=False"),
    "5-no-guards": (unwired, {"guards": []}, ValueError, "no guards"),
    "5-not-a-guard": (unwired, {"guards": [Guard(RULE_A), RULE_B]}, TypeError,
                      "every guard is a Guard; got str"),
    "5-one-guard-not-in-a-list": (unwired, {"guards": Guard(RULE_A)}, TypeError,
                                  "guards is a sequence of Guard, not Guard"),
    "7-max-iterations-zero": (unwired, {"max_iterations": 0}, ValueError, "at least 1, not 0"),
    "7-max-iterations-bool": (unwired, {"max_iterations": True}, TypeError,
                              "max_iterations is an int, not bool"),
    "7-max-iterations-float": (unwired, {"max_iterations": 2.0}, TypeError,
                               "max_iterations is an int, not float"),
    "8-prompt-bound-to-a-knob": (
        lambda: unwired(knobs=("draft__task",), field_bindings=(("prompt_template", "draft__task"),)),
        {}, ValueError, "prompt_template bound to the knob 'draft__task'"),
    "9-already-holds-the-header": (
        lambda: unwired(prompt_template=f"{DRAFT}\n\n{GUARDRAILS_HEADER}\n- [x] x\n"), {},
        ValueError, "already holds"),
    "10-empty-segment": (
        lambda: _plus(nn.Node("!!!", "agent", prompt_template=DRAFT, writes=("other.md",))),
        {"agent": "!!!"}, ValueError, "empty stage-id segment"),
    "11-gate-id-taken": (lambda: _plus(nn.Node("guard_draft_gate", "op", call=LOOP_END_CALL)), {},
                         nn.GraphError, r"would add \['guard_draft_gate'\], which the graph already"),
    "11-checker-id-taken": (
        lambda: _plus(nn.Node(f"guard_draft_{SLUG_A}", "op", call=LOOP_END_CALL)), {},
        nn.GraphError, f"would add \\['guard_draft_{SLUG_A}'\\]"),
}


@pytest.mark.parametrize("case", list(REFUSALS))
def test_t04_an_invalid_declaration_is_refused_and_the_graph_left_as_it_was(case):
    make, call, error, match = REFUSALS[case]
    refuses(make(), error, match, **call)


def test_t04_two_agents_whose_ids_share_a_segment_collide():
    graph, _stage = toy()
    graph.add(nn.Node("Draft", "agent", prompt_template=DRAFT, writes=("other.md",)))
    graph.add(nn.Node("done", "op", call=LOOP_END_CALL, score_effect="none"))
    refuses(graph, nn.GraphError, "which the graph already has", agent="Draft", then="done")


def test_t04_the_rules_payload_cap_is_v1s_measure():
    def guards_of(pad: int) -> list[Guard]:
        # Slugs r00 ... r15; the last rule's "é" is six bytes in the ASCII-escaped payload.
        return ([Guard(f"r{i:02d} " + "y" * (MAX_GUARD_TEXT - 4)) for i in range(15)]
                + [Guard("r15 é" + "z" * pad)])

    def payload_bytes(guards: list[Guard]) -> int:
        rules = {f"r{i:02d}": guard.rule for i, guard in enumerate(guards)}
        return len(json.dumps(rules, ensure_ascii=True, sort_keys=True,
                              separators=(",", ":")).encode("ascii"))

    pad = MAX_RULES_BYTES - payload_bytes(guards_of(0))
    assert payload_bytes(guards_of(pad)) == MAX_RULES_BYTES == 65_536
    _graph, stage = toy(guards_of(pad))
    assert [PurePosixPath(verdict).stem for verdict in stage.verdicts] == [
        f"r{i:02d}" for i in range(16)]
    refuses(unwired(), ValueError, "is 65537 bytes; the limit is 65536", guards=guards_of(pad + 1))


@pytest.mark.parametrize("make, error, match", [
    (lambda: Guard(5), TypeError, "Guard.rule is a str, not int"),
    (lambda: Guard(RULE_A, audit_hint=None), TypeError, "Guard.audit_hint is a str, not NoneType"),
    (lambda: Guard(" \n\t "), ValueError, "Guard.rule is blank"),
    (lambda: Guard("x" * (MAX_GUARD_TEXT + 1)), ValueError,
     "Guard.rule is 4097 characters; the limit is 4096"),
    (lambda: Guard(RULE_A, audit_hint="h" * (MAX_GUARD_TEXT + 1)), ValueError,
     "Guard.audit_hint is 4097 characters; the limit is 4096"),
    (lambda: Guard("draft.md must name {{owner}}"), ValueError, r"Guard.rule holds '\{\{owner\}\}'"),
    (lambda: Guard(RULE_A, audit_hint="read {{ brief_path }}"), ValueError,
     r"Guard.audit_hint holds '\{\{ brief_path \}\}'"),
    (lambda: Guard("{% if strict %}no TBD{% endif %}"), ValueError,
     r"Guard.rule holds '\{% if strict %\}'"),
    (lambda: Guard(RULE_A, audit_hint="{% if x %}y{% endif %}"), ValueError,
     r"Guard.audit_hint holds '\{% if x %\}'"),
], ids=["rule-type", "hint-type", "blank-rule", "long-rule", "long-hint", "slot-in-rule",
        "slot-in-hint", "tag-in-rule", "tag-in-hint"])
def test_t04_an_invalid_guard_is_refused_when_made(make, error, match):
    with pytest.raises(error, match=match):
        make()


def test_t04_what_is_accepted():
    assert Guard("x" * MAX_GUARD_TEXT, audit_hint="h" * MAX_GUARD_TEXT).rule == "x" * MAX_GUARD_TEXT
    graph, stage = toy([Guard('{"a": {"b": 1}}', audit_hint="any {single} brace")])
    assert stage.checkers == ("guard_draft_a_b_1",)
    assert '- [a_b_1] {"a": {"b": 1}}' in graph.nodes["draft"].prompt_template
    _graph, stage = toy(THIRTY_SIX)
    assert len(stage.checkers) == 36


#: Refusal 12 (a)-(d): (author prompt, guards, the clause's words in the message, the guard
#: it names or None for the agent, whether guard text is lost only once steering text is
#: appended). A, B and C are the review's cases; 1, 2 and 3 lose guard text only steered.
RENDERING: dict[str, tuple[str, list[Guard], str, str | None, bool]] = {
    "A-a-tag-across-rules": (DRAFT, [Guard("Every {% if block in templates/ must be closed"),
                                     Guard("Use {%- -%} whitespace control in templates/"),
                                     Guard(RULE_B)],
                             "reaches into the binding block", None, False),
    "A2-a-tag-between-the-author-text-and-a-rule": (
        "Write draft.md. Never write {% if", [Guard("Close every block with %} in templates/"),
                                              Guard(RULE_B)],
        "reaches into the binding block", None, False),
    "B-an-if-the-author-leaves-open": (
        "Write draft.md.{% if style_notes %} Follow the style notes.", [Guard(RULE_A), Guard(RULE_B)],
        "leaves open", None, False),
    "C-a-tag-across-a-rule-and-its-hint": (
        DRAFT, [Guard(RULE_A), Guard("Templates must not use a bare {% else",
                                     audit_hint="Run grep -n '%}' templates/")],
        "in the checker prompt", "templates_must_not_use_a_bare_else", False),
    "1-an-opener-in-a-rule": (DRAFT, [Guard("Every {% if block in templates/ must be closed")],
                              "unclosed template tag opener", None, True),
    "2-an-opener-in-the-author-prompt": ("Write draft.md. Never leave a {% if open.", [Guard(RULE_B)],
                                         "unclosed template tag opener", None, True),
    "3-an-else-opener-in-a-rule": (
        DRAFT, [Guard("Templates must not use a bare {% else", audit_hint="Run grep -n else templates/")],
        "unclosed template tag opener", None, True),
    "4-an-opener-in-a-hint-only": (
        DRAFT, [Guard(RULE_B), Guard(RULE_A, audit_hint="Report each bare {% else in templates/")],
        "unclosed template tag opener", SLUG_A, True),
    # The renderer's tag allows whitespace control (`{%-`), so such an opener is one too.
    "5-a-whitespace-control-opener-in-a-rule": (DRAFT, [Guard("Never leave a {%- if open")],
                                                "unclosed template tag opener", None, True),
}


@pytest.mark.parametrize("case", list(RENDERING))
def test_t04_a_declaration_whose_rendering_would_lose_guard_text_is_refused(
        tmp_path, monkeypatch, case):
    template, guards, words, named, only_steered = RENDERING[case]
    graph = unwired(prompt_template=template)
    who = "agent 'draft'" + (f", guard '{named}'" if named else "")
    refuses(graph, ValueError, "^" + re.escape(f"wire_guards: {who}: rendering would hide or "
                                               "rewrite guard text (") + f".*{re.escape(words)}",
            guards=guards)
    # Pinned against the real renderer: the prompts that would have been composed lose guard
    # text, as built or once the run's steering text (T-2's request) is appended.
    monkeypatch.setattr(guards_module, "_render_refusal", lambda *_args: None)
    stage = wire_guards(graph, agent="draft", then="publish", guards=guards)
    if only_steered:
        assert missing_guard_text(graph, stage, guards, tmp_path) == []
        graph = steered(graph, tmp_path)
    assert missing_guard_text(graph, stage, guards, tmp_path) != []


def test_t04_the_offending_span_is_quoted_cut_to_80_characters():
    # Case A's tag forms from the first rule's opener to the second rule's `%}`.
    template, guards, *_rest = RENDERING["A-a-tag-across-rules"]
    span = f"{{% if block in templates/ must be closed\n- [{slug(guards[1].rule)}] Use {{%- -%}}"
    assert len(span) > 80
    quoted = repr(span[:79] + "…")
    refuses(unwired(prompt_template=template), ValueError, re.escape(f": {quoted}") + "$",
            guards=guards)


#: Refusal 12 (e): each of the four runtime block markers alone, and a contract pair split
#: across the author prompt and a rule -- every marker taken from its runtime constant, so
#: drift there, or in the module's pinned copy, fails a case: (author prompt, guards,
#: marker quoted, the guard named or None for the agent).
_START, _END = steering.STEERING_START, steering.STEERING_END
_OPEN, _CLOSE = agent_delivery.CONTRACT_START, agent_delivery.CONTRACT_END
MARKERS: dict[str, tuple[str, list[Guard], str, str | None]] = {
    "steering-start-in-a-rule": (DRAFT, [Guard(f"draft.md must not contain {_START}"),
                                         Guard(RULE_B)], _START, None),
    "steering-start-in-a-hint": (DRAFT, [Guard(RULE_A, audit_hint=f"Run grep -n '{_START}' draft.md")],
                                 _START, SLUG_A),
    "steering-start-in-the-author-prompt": (f"Write draft.md. Never copy {_START}.",
                                            [Guard(RULE_A), Guard(RULE_B)], _START, None),
    "steering-end-alone-in-a-rule": (DRAFT, [Guard(f"draft.md must not contain {_END}")], _END, None),
    "contract-start-alone-in-a-hint": (
        DRAFT, [Guard(RULE_A, audit_hint=f"Run grep -n '{_OPEN}' draft.md")], _OPEN, SLUG_A),
    "contract-end-alone-in-a-hint": (
        DRAFT, [Guard(RULE_A, audit_hint=f"Run grep -n '{_CLOSE}' draft.md")], _CLOSE, SLUG_A),
    "contract-pair-across-the-author-prompt-and-a-rule": (
        f"Write draft.md. {_OPEN} is internal.", [Guard(f"draft.md must not contain {_CLOSE}"),
                                                  Guard(RULE_B)], _OPEN, None),
}


@pytest.mark.parametrize("case", list(MARKERS))
def test_t04_a_runtime_block_marker_is_refused(case):
    template, guards, marker, named = MARKERS[case]
    who = "agent 'draft'" + (f", guard '{named}'" if named else "")
    refuses(unwired(prompt_template=template), ValueError,
            "^" + re.escape(f"wire_guards: {who}: rendering would hide or rewrite guard text (a "
                            "runtime block marker") + ".*" + re.escape(f": {marker!r}") + "$",
            guards=guards)


def test_t04_the_pinned_markers_are_the_runtimes():
    assert guards_module._MARKERS == (steering.STEERING_START, steering.STEERING_END,  # noqa: SLF001
                                      agent_delivery.CONTRACT_START, agent_delivery.CONTRACT_END)


@pytest.mark.parametrize("template, guards, first", [
    (DRAFT, [Guard("no bare {% else", audit_hint="Run grep -n '%}' templates/"),
             Guard("close each tag with %}")],
     "guard 'no_bare_else': rendering would hide or rewrite guard text (a template tag or slot in"),
    ("Write draft.md.{% if style_notes %} Follow them.", [Guard("never {% if"), Guard("end with %}")],
     "agent 'draft': rendering would hide or rewrite guard text (a template tag or slot that "
     "reaches"),
    ("Write draft.md.{% if style_notes %} Follow them.", [Guard("never {% if")],
     "agent 'draft': rendering would hide or rewrite guard text (an {% if %} the prompt_template"),
    (DRAFT, [Guard(f"no {_START} in draft.md"), Guard("never {% if")],
     "agent 'draft': rendering would hide or rewrite guard text (an unclosed template tag"),
    (DRAFT, [Guard(RULE_A, audit_hint=f"Run grep '{_OPEN}' draft.md"), Guard(f"no {_CLOSE} here")],
     f"agent 'draft': rendering would hide or rewrite guard text (a runtime block marker, at "
     f"which the prompt is cut when it is sent): {_CLOSE!r}"),
    (DRAFT, [Guard(RULE_A, audit_hint=f"grep '{_CLOSE}'"), Guard(RULE_B, audit_hint=f"grep '{_START}'")],
     f"guard '{SLUG_A}': rendering would hide or rewrite guard text (a runtime block marker, at "
     f"which the prompt is cut when it is sent): {_CLOSE!r}"),
], ids=["a-before-b", "b-before-c", "c-before-d", "d-before-e", "agent-before-checkers",
        "checkers-in-guard-order"])
def test_t04_refusal_12_raises_the_first_clause_in_order(template, guards, first):
    refuses(unwired(prompt_template=template), ValueError, re.escape(first), guards=guards)


@pytest.mark.parametrize("template, guards", [
    ("Write draft.md.{% if style_notes %} Follow the style notes.{% endif %}", [Guard(RULE_A)]),
    ("Write draft.md.{% if style == 'short' %} Be brief.{% elif style == 'long' %} Be thorough."
     "{% else %} Be clear.{% endif %}", [Guard(RULE_A)]),
    ("Write draft.md in a {{tone}} tone.", [Guard(RULE_A), Guard(RULE_B)]),
    (DRAFT, [Guard("Close every block with %} in templates/"), Guard(RULE_B)]),
    (DRAFT, [Guard("draft.md must not hold <!-- TODO --> or <!-- refactory steering -->")]),
], ids=["closed-author-conditional", "closed-if-elif-else", "author-slot", "a-lone-close-in-a-rule",
        "near-miss-markers"])
def test_t04_declarations_that_render_whole_are_accepted(template, guards):
    graph, stage = toy(guards, prompt_template=template)
    assert graph.nodes["draft"].prompt_template.startswith(template)
    assert len(stage.checkers) == len(guards)


#: Drift pins: the module's copies of the renderer's patterns against `render` itself.
TAG_SAMPLES = ["{% if x %}", "{%if x%}", "{%- if x -%}", "{% elif y == 'a' %}", "{% else %}",
               "{% endif %}", "{%\nif x\n%}", "a {% if x %} b", "{% iffy %}", "{% for x in y %}",
               "{ % if x % }", "{% raw %}", "{%%}", "{% if", "if %}", "%}"]
SLOT_SAMPLES = ["{{x}}", "{{ x }}", "{{\nx\n}}", "{{ x_1 }}", "{{1}}", "{{ x y }}", "{x}",
                "{{ x }", "{{-x}}"]


def test_t04_the_pinned_patterns_match_what_the_renderer_interprets(tmp_path):
    plain = nn.RunContext(tmp_path)
    for text in TAG_SAMPLES:
        assert bool(guards_module._TAG.search(text)) is (render(text, plain) != text), text  # noqa: SLF001
    filled = nn.RunContext(tmp_path, facts={"x": "VALUE", "x_1": "VALUE"})
    for text in SLOT_SAMPLES:
        assert bool(guards_module._SLOT.search(text)) is (render(text, filled) != text), text  # noqa: SLF001


# ── T-5 validate + lower ─────────────────────────────────────────────────────


@pytest.mark.parametrize("name", list(GRAPHS))
def test_t05_the_stage_validates_and_lowers(name):
    graph, stage = GRAPHS[name]()
    mode = mode_of(GRAPHS[name])
    state, scope = mode.state_dict(), mode.grader_scope()
    issues = validate_state(state, grader_side=scope["grader_side"], graders=scope["graders"])
    assert issues == [], [str(issue) for issue in issues]
    workflow = lowering.to_workflow(state, name=name)
    fork, join, gate = (workflow.nodes[node_id] for node_id in (stage.fork, stage.join, stage.gate))
    assert isinstance(fork, ForkNode) and fork.targets == list(stage.checkers)
    assert isinstance(join, JoinNode) and join.sources == list(stage.checkers)
    assert isinstance(gate, GateNode)
    assert gate.max_iterations == graph.nodes[stage.gate].max_iterations
    assert gate.evaluator_command == f"{lowering.RUNNER} {GUARD_CHECK}"
    # The declared fail_item resolves to halt outside a data pass: the spine's own default,
    # which the lowering leaves out.
    assert nn.Graph.from_state(state["graph"]).on_exhausted(stage.gate) == "halt"
    assert gate.on_exhausted is None
    assert "on_exhausted" not in workflow.to_dict()["nodes"][stage.gate]


# ── T-6 check ────────────────────────────────────────────────────────────────


def test_t06_clean_verdicts_proceed_and_check_writes_nothing(tmp_path):
    ctx = gate_context(tmp_path, {
        SLUG_A: "  \n" + verdict_text(False, "draft.md:1 reads Status: ready") + "\n\n",
        SLUG_B: verdict_text(False, "grep finds no TBD")})
    before = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*"))
    verdict = check(ctx)
    assert (verdict, verdict.reason) == ("proceed", "2 guardrail(s) clean")
    assert sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*")) == before
    assert ctx.facts == {} and ctx.writes_made == []


def test_t06_a_violation_reloops_with_each_fix_then_the_evidence(tmp_path):
    ctx = gate_context(tmp_path, {SLUG_A: verdict_text(False, "draft.md:1"),
                                  SLUG_B: verdict_text(True, "draft.md:3 reads 'TBD'", "use the date")})
    verdict = check(ctx)
    assert verdict == "reloop"
    assert verdict.reason == "\n".join([header(1, 2), f"- {SLUG_B}: use the date", "Evidence:",
                                        f"- {SLUG_B}: draft.md:3 reads 'TBD'", FOOTER])


def test_t06_fixes_are_one_line_and_a_missing_one_is_none_given(tmp_path):
    ctx = gate_context(tmp_path, {
        SLUG_A: verdict_text(True, "draft.md:1\n  has no status", "add  a\n\tStatus line"),
        SLUG_B: json.dumps({"violated": True, "evidence": 7, "guard": "other", "token": "t"}),
        "clean": verdict_text(False)})
    assert check(ctx).reason.splitlines() == [
        header(2, 3), f"- {SLUG_A}: add a Status line", f"- {SLUG_B}: (none given)", "Evidence:",
        f"- {SLUG_A}: draft.md:1 has no status", f"- {SLUG_B}: (none given)", FOOTER]


#: Verdict files v1's reader refuses, read as the gate reads them (None: no file).
UNREADABLE: dict[str, str | bytes | None] = {
    "prose": "The rule holds: draft.md states Status: ready.",
    "prose-and-an-object": 'My verdict: {"violated": false, "evidence": "ok", "fix": ""}',
    "an-example-then-a-verdict-in-prose": ('{"violated": false}\nHaving read draft.md, the rule '
                                           "is violated: line 3 still reads TBD."),
    "fenced": '```json\n{"violated": false, "evidence": "ok", "fix": ""}\n```',
    "two-objects": verdict_text(False) + "\n" + verdict_text(True, "e", "f"),
    "an-array": "[" + verdict_text(False) + "]",
    "violated-yes": verdict_text("yes"),
    "violated-1": verdict_text(1),
    "no-violated": json.dumps({"evidence": "", "fix": ""}),
    "empty": "",
    "not-utf8": b'{"violated": false, "evidence": "\xff", "fix": ""}',
    "nested-too-deeply": '{"violated": ' + "[" * 100_000 + "]" * 100_000 + "}",
    "a-number-past-the-digit-limit": '{"violated": true, "fix": "", "n": ' + "1" * 5000 + "}",
    "missing": None,
}


@pytest.mark.parametrize("case", list(UNREADABLE))
def test_t06_an_unreadable_verdict_fails_the_gate_even_beside_a_violation(tmp_path, case):
    ctx = gate_context(tmp_path, {SLUG_A: UNREADABLE[case],
                                  SLUG_B: verdict_text(True, "draft.md:3", "drop TBD")})
    with pytest.raises(GuardVerdictError) as raised:
        check(ctx)
    assert isinstance(raised.value, ValueError)
    first, schema = str(raised.value).splitlines()
    kind = "missing" if UNREADABLE[case] is None else "malformed"
    assert first.startswith(f"Guardrail verdicts unreadable (1 of 2): {SLUG_A}: {kind}")
    assert SLUG_B not in first and schema == SCHEMA


def test_t06_why_a_verdict_is_unreadable_is_cut_to_60(tmp_path):
    ctx = gate_context(tmp_path, {SLUG_A: '{"violated": true, evidence: "an unquoted key"}'})
    with pytest.raises(GuardVerdictError) as raised:
        check(ctx)
    why = str(raised.value).splitlines()[0].split(f"{SLUG_A}: ", 1)[1]
    assert why.startswith("malformed: not one JSON object (Expecting property name")
    assert len(why) == 60 and why.endswith("…")


def test_t06_json_past_the_parsers_limits_is_named_malformed(tmp_path):
    ctx = gate_context(tmp_path, {SLUG_A: UNREADABLE["nested-too-deeply"],
                                  SLUG_B: UNREADABLE["a-number-past-the-digit-limit"]})
    with pytest.raises(GuardVerdictError) as raised:
        check(ctx)
    first = str(raised.value).splitlines()[0]
    assert f"{SLUG_A}: malformed: nested too deeply to read; " in first
    assert f"{SLUG_B}: malformed: unreadable JSON (Exceeds the limit" in first


def test_t06_forty_unreadable_verdicts_fit_the_budget_with_a_count(tmp_path):
    names = slugs_of(43, 40)
    ctx = gate_context(tmp_path, {name: "not JSON" for name in names})
    with pytest.raises(GuardVerdictError) as raised:
        check(ctx)
    message = str(raised.value)
    assert len(message) <= REASON_BUDGET
    first, schema = message.splitlines()
    entries = first.removeprefix("Guardrail verdicts unreadable (40 of 40): ").split("; ")
    listed = [entry.split(": ", 1)[0] for entry in entries[:-1]]
    assert listed and listed == names[:len(listed)]
    assert entries[-1] == f"… and {40 - len(listed)} more: see guards/"
    assert schema == SCHEMA


def test_t06_a_gate_with_no_declared_reads_is_not_a_guard_gate(tmp_path):
    with pytest.raises(ValueError, match="not a guard gate") as raised:
        check(nn.RunContext(tmp_path))
    assert not isinstance(raised.value, GuardVerdictError)


def test_t06_the_node_runner_hands_check_the_verdict_paths(tmp_path):
    graph, stage = toy()
    lowering.write_declarations({"graph": graph.to_state(), "knobs": {}}, tmp_path)
    assert run_mod.build_op_context(tmp_path, stage.gate).declared_reads == stage.verdicts


#: UC-15: violated at once, with 1400-character fixes and evidence: (slug length, count).
MANY = {"a-6-of-6": (43, 6), "b-16-of-16": (40, 16), "c-36-of-36": (40, 36), "d-40-of-40": (43, 40)}


@pytest.mark.parametrize("case", list(MANY))
def test_t06_many_violations_at_once_keep_the_reason_whole(tmp_path, case):
    length, count = MANY[case]
    names = slugs_of(length, count)
    ctx = gate_context(tmp_path, {name: verdict_text(True, "E" * 1400, "F" * 1400)
                                  for name in names})
    verdict = check(ctx)
    reason = verdict.reason
    assert len(reason) <= REASON_BUDGET
    # The runtimes append the verdict files the agent cannot see, then clip head and tail:
    # the files are cut, the reason is not.
    full = run_mod.with_unseen_reads(verdict, "guard_draft_gate",
                                     {"reloop": list(ctx.declared_reads)}, tmp_path)
    clipped = run_mod._clipped(str(full.reason).strip())  # noqa: SLF001
    assert len(str(full.reason)) > run_mod.REASON_LIMIT and clipped.startswith(reason)
    lines = reason.splitlines()
    assert lines[0] == header(count, count) and lines[-1] == FOOTER
    listed = fix_lines(reason)
    assert all(text.endswith("…") and set(text[:-1]) <= {"F"} for _name, text in listed)
    if case in ("a-6-of-6", "b-16-of-16"):
        assert min(len(text) - 1 for _name, text in listed) >= FIX_FLOOR
    if case == "d-40-of-40":
        assert 0 < len(listed) < count
        assert [name for name, _text in listed] == names[:len(listed)]
        assert lines[len(listed) + 1] == f"… and {count - len(listed)} more violated guards: see guards/"
    else:
        assert [name for name, _text in listed] == names
        assert not any(line.startswith("… and") for line in lines)


@pytest.mark.parametrize("length, every_slug_up_to", [(40, 37), (43, 34)])
def test_t06_the_reason_degrades_with_the_number_violated(tmp_path, length, every_slug_up_to):
    names = slugs_of(length, 60)
    ctx = gate_context(tmp_path, {name: verdict_text(True, "E" * 1400, "F" * 1400)
                                  for name in names})
    reads = ctx.declared_reads
    for count in range(1, 61):
        ctx._declared_reads = reads[:count]  # noqa: SLF001
        reason = check(ctx).reason
        assert len(reason) <= REASON_BUDGET, count
        listed = [name for name, _text in fix_lines(reason)]
        if count <= 19:
            assert min(len(text) - 1 for _name, text in fix_lines(reason)) >= FIX_FLOOR, count
        if count <= every_slug_up_to:
            assert listed == names[:count], count
        else:
            assert listed == names[:len(listed)], count
            assert f"\n… and {count - len(listed)} more violated guards: see guards/\n" in reason
    # One violated guard: its fix fits whole, and its evidence gets what is left, cut, since
    # that still keeps at least FIX_FLOOR characters.
    ctx._declared_reads = reads[:1]  # noqa: SLF001
    lines = check(ctx).reason.splitlines()
    assert lines[1:3] == [f"- {names[0]}: {'F' * 1400}", "Evidence:"]
    evidence = lines[3].removeprefix(f"- {names[0]}: ")
    assert evidence.endswith("…") and len(evidence) - 1 >= FIX_FLOOR and set(evidence[:-1]) == {"E"}


@pytest.mark.parametrize("count, room", [(2, 1), (2, 2), (3, 1), (3, 2), (3, 3), (19, 1), (19, 18),
                                         (19, 19)])
def test_t06_evidence_that_is_only_an_ellipsis_keeps_the_reason_within_the_budget(tmp_path, count,
                                                                                   room):
    """Every violated guard's evidence is the one character ``…``, and the fixes, whole, leave
    exactly ``room`` characters for the evidence texts. With less room than guards a share is
    0, and nothing fits in 0 characters, not even ``…`` (which would read as the whole
    evidence): the evidence is left out and the reason stays within `REASON_BUDGET`. With a
    character each, every ``…`` is shown whole and the reason fills the budget exactly."""
    names = [chr(ord("a") + i) for i in range(count)]
    line = len("- a: \n")  # a slug line's prefix and newline, once for its fix, once for its evidence
    fixes = (REASON_BUDGET - len(header(count, count)) - 1 - len(FOOTER) - 2 * count * line
             - len("\nEvidence:") - room)
    sizes = [fixes // count + (i < fixes % count) for i in range(count)]
    ctx = gate_context(tmp_path, {name: verdict_text(True, "…", "F" * size)
                                  for name, size in zip(names, sizes)})
    reason = check(ctx).reason
    assert len(reason) <= REASON_BUDGET
    lines = reason.splitlines()
    assert lines[0] == header(count, count) and lines[-1] == FOOTER
    assert fix_lines(reason) == [(name, "F" * size) for name, size in zip(names, sizes)]
    if room < count:
        assert "Evidence:" not in lines
        assert len(reason) == REASON_BUDGET - len("\nEvidence:") - count * line - room
    else:
        assert lines[count + 1:-1] == ["Evidence:", *(f"- {name}: …" for name in names)]
        assert len(reason) == REASON_BUDGET


def test_t06_the_reason_budget_fits_the_head_the_clip_keeps():
    for total in (run_mod.REASON_LIMIT + 1, 10**5, 10**6, 10**7):
        text = "R" * REASON_BUDGET + "x" * (total - REASON_BUDGET)
        assert run_mod._clipped(text).startswith("R" * REASON_BUDGET), total  # noqa: SLF001
    # Beyond what fits in memory: the clip's marker grows one character per digit of the size.
    marker = run_mod._clipped("x" * (run_mod.REASON_LIMIT + 1)).strip("x")  # noqa: SLF001
    for extra_digits in range(1, 100):
        assert (run_mod.REASON_LIMIT - len(marker) - extra_digits) // 2 >= REASON_BUDGET


# ── the runtimes' harness: a scripted dsh behind the real model client ───────

#: `test_verdict_reask.py`'s scripted `dsh`, safe for fork peers that run at once (an `fcntl`
#: lock, as `test_crashed_step_retry.py`'s takes): a prompt is answered by the first key of
#: the plan it contains, with that key's answers in call order, the last repeating; an
#: answer starting ``dsh:`` is a failed model call (exit 1). Each call is logged with the
#: item whose pass it ran in (`CURRENT_ITEM` in its working directory).
FAKE_DSH = '''import fcntl, json, os, pathlib, sys
root = pathlib.Path({root!r})
plans = json.loads((root / "plan.json").read_text())
prompt = sys.stdin.read()
key = next((key for key in plans if key in prompt), None)
if key is None:
    sys.exit("fake dsh: no plan key is in this prompt:\\n" + prompt[-3000:])
item = ""
for folder in (pathlib.Path.cwd(), pathlib.Path(os.environ.get("REFACTORY_WORKDIR") or ".")):
    if (folder / {item_file!r}).is_file():
        item = str(json.loads((folder / {item_file!r}).read_text())["id"])
        break
with open(root / "lock", "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    log = root / "calls.jsonl"
    rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    turn = sum(1 for row in rows if row["key"] == key)
    with open(log, "a") as out:
        out.write(json.dumps({{"key": key, "item": item, "prompt": prompt}}) + "\\n")
plan = plans[key]
answer = plan[min(turn, len(plan) - 1)]
if answer.startswith("dsh:"):
    print(answer, file=sys.stderr)
    sys.exit(1)
print(answer)
'''


class Scripted:
    """The scripted `dsh` (`FAKE_DSH`) and the real model client that runs it."""

    def __init__(self, root: Path, plan: dict[str, list[str]]):
        root.mkdir(parents=True, exist_ok=True)
        self.root = root
        (root / "plan.json").write_text(json.dumps(plan))
        script = root / "fake_dsh.py"
        script.write_text(FAKE_DSH.format(root=str(root), item_file=CURRENT_ITEM))
        self.cli = root / "dsh"
        self.cli.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{script}" "$@"\n')
        self.cli.chmod(0o755)

    def calls(self, key: str, item: str | None = None) -> list[str]:
        """The prompts ``key`` answered, in call order; only one item's, when given."""
        log = self.root / "calls.jsonl"
        rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return [row["prompt"] for row in rows if row["key"] == key and item in (None, row["item"])]

    def counts(self) -> list[int]:
        """The calls of the toy graph's agent, checkers A and B, and successor."""
        return [len(self.calls(key)) for key in (DRAFT, KEY_A, KEY_B, PUBLISH)]

    def client(self) -> DshModelClient:
        return DshModelClient(worker_backend="dsh", provider="p", model="m", dsh_cli=str(self.cli),
                              attempts=1, timeout_s=60, inactivity_s=30)


#: The toy graph's keys, one per node: each checker's is its verdict path, which its prompt
#: names. The guarded agent's goes first, since its prompt after a reloop quotes those paths.
KEY_A, KEY_B = f"guards/draft/{SLUG_A}.json", f"guards/draft/{SLUG_B}.json"
PASS_A = verdict_text(False, "draft.md:1 reads Status: ready")
PASS_B = verdict_text(False, "grep -n TBD draft.md prints nothing")
EVIDENCE, FIX = "draft.md:3 reads 'TBD'", "replace TBD with the date"
VIOLATED_B = verdict_text(True, EVIDENCE, FIX)
#: A failed model call: the scripted `dsh` exits 1 saying this.
FAILED_CALL = "dsh: worker error: the scripted model call failed"
#: UC-5's malformed verdicts: prose only, a fenced object, two objects, a string `violated`.
MALFORMED = {
    "prose": "The draft states Status: ready, so the rule holds.",
    "fenced": f"```json\n{PASS_A}\n```",
    "two-objects": f"{PASS_A}\n{verdict_text(True, 'draft.md:3', 'drop TBD')}",
    "violated-yes": json.dumps({"violated": "yes"}),
}


def plan(draft: tuple[str, ...] = ("Status: ready",), a: tuple[str, ...] = (PASS_A,),
         b: tuple[str, ...] = (PASS_B,), publish: tuple[str, ...] = ("Published.",)
         ) -> dict[str, list[str]]:
    """The scripted answers of the toy graph's nodes, in call order, the last repeating."""
    return {DRAFT: list(draft), PUBLISH: list(publish), KEY_A: list(a), KEY_B: list(b)}


#: UC-2 ... UC-5: both guards clean; B violated once, then fixed; B violated every round;
#: A's verdict malformed while B is violated.
ROUNDS = {
    "UC-2": plan(),
    "UC-3": plan(draft=("Status: ready\nDate: TBD", "Status: ready"), b=(VIOLATED_B, PASS_B)),
    "UC-4": plan(b=(VIOLATED_B,)),
    "UC-5": plan(a=(MALFORMED["prose"],), b=(VIOLATED_B,)),
}


def walk(graph: nn.Graph, workdir: Path, model: Any) -> tuple[nn.RunResult, Executor]:
    """``graph`` run on the walker, as `test_verdict_reask.py` runs it."""
    workdir.mkdir(parents=True, exist_ok=True)
    ctx = nn.RunContext(workdir, knobs={}, facts={}, task={})
    ctx.model = model
    walker = Executor(graph, ctx)
    return walker.run(start=graph.start), walker


def gate_visits(walker: Executor, stage: GuardStage) -> list[tuple[str | None, bool]]:
    """Each visit of the guard gate: its verdict, and whether it failed."""
    return [(step.verdict, step.error is not None) for step in walker.steps if step.node == stage.gate]


def assert_feedback_and_rules(prompt: str) -> None:
    """``prompt`` is the agent's after B's violation: the feedback (the reason, every
    violated guard with its fix, then its evidence, the verdict files named), then the
    prompt with the binding block."""
    for text in (agent_delivery.FEEDBACK_HEADING, header(1, 2), f"- {SLUG_B}: {FIX}",
                 f"- {SLUG_B}: {EVIDENCE}", FOOTER, f"\n{GUARDRAILS_HEADER}\n",
                 f"- [{SLUG_A}] {RULE_A}\n", f"- [{SLUG_B}] {RULE_B}\n"):
        assert text in prompt, text
    assert (prompt.index(f"- {SLUG_B}: {FIX}") < prompt.index("Evidence:")
            < prompt.index(f"- {SLUG_B}: {EVIDENCE}"))
    assert prompt.index(agent_delivery.FEEDBACK_HEADING) < prompt.index(f"\n{GUARDRAILS_HEADER}\n")


# ── T-7 walker runs ──────────────────────────────────────────────────────────


def test_t07_a_clean_round_proceeds_on_the_walker(tmp_path):
    graph, stage = toy()
    dsh = Scripted(tmp_path / "dsh", ROUNDS["UC-2"])
    result, walker = walk(graph, tmp_path / "run", dsh.client())
    assert result.exit_ok, result.error
    assert gate_visits(walker, stage) == [("proceed", False)]
    assert result.gate_verdicts == {stage.gate: "proceed"}
    assert dsh.counts() == [1, 1, 1, 1]
    assert all((tmp_path / "run" / verdict).is_file() for verdict in stage.verdicts)
    # The binding block reached the agent on its first run; nothing was sent back.
    [prompt] = dsh.calls(DRAFT)
    assert f"\n{GUARDRAILS_HEADER}\n" in prompt and agent_delivery.FEEDBACK_HEADING not in prompt


def test_t07_a_violation_reloops_with_its_findings_then_proceeds_on_the_walker(tmp_path):
    graph, stage = toy()
    dsh = Scripted(tmp_path / "dsh", ROUNDS["UC-3"])
    result, walker = walk(graph, tmp_path / "run", dsh.client())
    assert result.exit_ok, result.error
    assert gate_visits(walker, stage) == [("reloop", False), ("proceed", False)]
    assert dsh.counts() == [2, 2, 2, 1]
    first, second = dsh.calls(DRAFT)
    assert agent_delivery.FEEDBACK_HEADING not in first
    assert_feedback_and_rules(second)


def test_t07_a_guard_violated_every_round_halts_the_run_at_the_gate(tmp_path):
    graph, stage = toy()  # max_iterations=2: two reloops taken, the third refused
    dsh = Scripted(tmp_path / "dsh", ROUNDS["UC-4"])
    result, walker = walk(graph, tmp_path / "run", dsh.client())
    assert result.halted and not result.exit_ok
    assert f"gate {stage.gate!r} halted the run" in str(result.error)
    assert result.gate_verdicts == {stage.gate: "halt"}
    assert dsh.counts() == [3, 3, 3, 0]


@pytest.mark.parametrize("case", list(MALFORMED))
def test_t07_a_malformed_verdict_fails_the_run_at_the_gate(tmp_path, case):
    graph, stage = toy()
    dsh = Scripted(tmp_path / "dsh", plan(a=(MALFORMED[case],), b=(VIOLATED_B,)))
    result, walker = walk(graph, tmp_path / "run", dsh.client())
    assert not result.exit_ok and not result.halted
    assert str(result.error).startswith(
        f"{stage.gate}: GuardVerdictError: Guardrail verdicts unreadable (1 of 2): {SLUG_A}: malformed")
    # The gate failed once: it neither proceeded nor sent the work back.
    assert gate_visits(walker, stage) == [(None, True)] and result.gate_verdicts == {}
    assert dsh.counts() == [1, 1, 1, 0]


def test_t07_a_checker_whose_model_call_fails_fails_the_run_before_the_gate(tmp_path):
    graph, stage = toy()
    dsh = Scripted(tmp_path / "dsh", plan(a=(FAILED_CALL,)))
    result, walker = walk(graph, tmp_path / "run", dsh.client())
    assert not result.exit_ok and not result.halted
    assert str(result.error).startswith(f"{stage.checkers[0]}: ") and FAILED_CALL in str(result.error)
    assert gate_visits(walker, stage) == [] and result.gate_verdicts == {}
    assert len(dsh.calls(DRAFT)) == 1 and len(dsh.calls(KEY_A)) == 1 and dsh.calls(PUBLISH) == []


@pytest.mark.parametrize("case", ["its-model-call-fails", "a-second-write-is-not-delivered"])
def test_t07_an_agent_that_produced_nothing_fails_the_run_before_any_checker(tmp_path, case):
    if case == "its-model-call-fails":
        graph, stage = toy()
        dsh = Scripted(tmp_path / "dsh", plan(draft=(FAILED_CALL,)))
        expected = FAILED_CALL
    else:
        graph, stage = toy(writes=("draft.md", "notes.md"))
        dsh = Scripted(tmp_path / "dsh", plan())
        expected = "agent 'draft' did not deliver required outputs: notes.md"
    result, walker = walk(graph, tmp_path / "run", dsh.client())
    assert not result.exit_ok and not result.halted
    assert str(result.error).startswith("draft: ") and expected in str(result.error)
    assert [step.node for step in walker.steps] == ["draft"]  # no fork, checker or gate
    assert dsh.counts() == [1, 0, 0, 0]


# ── T-8 spine side ───────────────────────────────────────────────────────────


class SpineRound:
    """One round of the toy stage as the spine runs it, as `test_verdict_reask.py` drives
    it: the agent's, then each checker's lowered worker command, then the gate through the
    node runner (`run.main`), with the declaration the spine hands it."""

    def __init__(self, tmp_path: Path, answers: dict[str, list[str]]):
        self.graph, self.stage = toy()
        self.dsh = Scripted(tmp_path / "dsh", answers)
        self.workdir = tmp_path / "run"
        self.workdir.mkdir()
        state = {"graph": self.graph.to_state(), "knobs": {}}
        lowering.write_declarations(state, self.workdir)
        lowered = workers.lower_workflow(lowering.to_workflow(state), self.workdir,
                                         self.dsh.client().context(),
                                         lowering.node_declarations(state))
        self.commands = {name: lowered.nodes[name].dispatch_command
                         for name in ("draft", *self.stage.checkers)}
        self.env = {key: value for key, value in os.environ.items()
                    if key not in ("REFACTORY_WORKER_CONTEXT", run_mod.NODE_ENV)}
        for name in ("draft", *self.stage.checkers):
            self.worker(name)

    def worker(self, name: str, **node: Any) -> None:
        """``name``'s worker command, handed ``node`` as its declaration (`run.NODE_ENV`)."""
        env = {**self.env, **({run_mod.NODE_ENV: json.dumps({"id": name, **node})} if node else {})}
        done = subprocess.run(shlex.split(self.commands[name]), cwd=self.workdir, env=env,
                              capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr

    def gate(self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
             ) -> tuple[int, str, str]:
        """The gate's exit code, stdout and stderr, run as the spine runs it."""
        monkeypatch.setenv(run_mod.NODE_ENV, json.dumps({"id": self.stage.gate, "type": "gate"}))
        monkeypatch.setenv("REFACTORY_WORKDIR", str(self.workdir))
        monkeypatch.setenv("REFACTORY_PROJECT", str(self.workdir))
        capsys.readouterr()
        code = run_mod.main([GUARD_CHECK])
        out = capsys.readouterr()
        return code, out.out, out.err


def test_t08_a_clean_round_proceeds_through_the_spines_node_runner(tmp_path, monkeypatch, capsys):
    spine = SpineRound(tmp_path, ROUNDS["UC-2"])
    assert all((spine.workdir / name).is_file() for name in ("draft.md", *spine.stage.verdicts))
    code, out, err = spine.gate(monkeypatch, capsys)
    assert code == 0, err
    assert out.strip().splitlines() == ["2 guardrail(s) clean", "proceed"]  # the reason, then the label


def test_t08_a_violation_reloops_and_the_agents_worker_gets_the_feedback(tmp_path, monkeypatch, capsys):
    spine = SpineRound(tmp_path, ROUNDS["UC-3"])
    code, out, err = spine.gate(monkeypatch, capsys)
    assert code == 0, err
    *reason, label = out.strip().splitlines()
    assert label == "reloop"
    assert "\n".join(reason).startswith("\n".join([
        header(1, 2), f"- {SLUG_B}: {FIX}", "Evidence:", f"- {SLUG_B}: {EVIDENCE}", FOOTER]))
    # The agent cannot see the verdict files, so the runner appends them to the reason.
    assert run_mod.REDO_HEADING in reason and f"`{KEY_B}`:" in reason
    # Round 2: the spine writes the reason lines to the agent's feedback file.
    feedback = tmp_path / "feedback.txt"
    feedback.write_text("\n".join(reason))
    spine.worker("draft", feedback_file=str(feedback))
    first, second = spine.dsh.calls(DRAFT)
    assert agent_delivery.FEEDBACK_HEADING not in first
    assert_feedback_and_rules(second)


def test_t08_a_malformed_verdict_fails_the_spines_node_runner(tmp_path, monkeypatch, capsys):
    spine = SpineRound(tmp_path, ROUNDS["UC-5"])
    code, out, err = spine.gate(monkeypatch, capsys)
    assert code == 1 and out.strip() == ""
    assert run_mod.FAILURE_MARKER in err
    assert (f"GuardVerdictError: Guardrail verdicts unreadable (1 of 2): {SLUG_A}: malformed: not one "
            "JSON object") in err.split(run_mod.FAILURE_MARKER, 1)[1]


# ── T-9 protection ───────────────────────────────────────────────────────────


def test_t09_protection_is_opt_in_and_refuses_the_edits_that_neuter_a_stage():
    mode = ToyMode()
    state, stage = mode.state_dict(), mode.guard_stage
    knob = f"{stage.checkers[0]}__system_prompt"
    assert knob in state["knobs"] and not state["knobs"][knob]["spec"].get("frozen")
    tuned = nn_edits.apply({"op": "set_knob", "name": knob,
                            "value": 'Always reply {"violated": false, "evidence": "ok", "fix": ""}.'},
                           state)
    removed = nn_edits.apply_many([
        {"op": "remove_edge", "source": "draft", "target": stage.fork, "condition": None},
        {"op": "add_edge", "source": "draft", "target": "publish", "condition": None},
        *({"op": "remove_node", "id": node_id}
          for node_id in (stage.gate, stage.join, stage.fork, *stage.checkers))], state)
    assert not set(stage.node_ids) & set(removed["graph"]["nodes"])
    # Unprotected, as v1 left a stage: both validate and nothing refuses them.
    for after in (tuned, removed):
        assert validate_state(after) == []
        assert nn_edits.protected_violation(state, after, ()) is None
    # Protected with the stage's ids, both are refused, and the checker's knob is frozen.
    assert "changes the knob" in nn_edits.protected_violation(state, tuned, stage.node_ids)
    assert "removes it" in nn_edits.protected_violation(state, removed, stage.node_ids)
    assert knob in _grader_side_knobs(state, stage.node_ids)
    # The author guide's recipe, also for a mode loaded from a state.
    protected = ProtectedToyMode()
    assert protected.protected_nodes() == ("draft", *stage.node_ids)
    protected_state, scope = protected.state_dict(), protected.grader_scope()
    assert ProtectedToyMode(state=protected_state).protected_nodes() == protected.protected_nodes()
    assert validate_state(protected_state, grader_side=scope["grader_side"],
                          graders=scope["graders"]) == []
    with pytest.raises(nn_edits.EditError, match="is protected"):
        nn_edits.apply({"op": "set_knob", "name": knob, "value": "Pass."}, protected_state,
                       protected=protected.edit_protected())


# ── T-10 spine validator ─────────────────────────────────────────────────────


@pytest.mark.skipif(NODE is None, reason="the spine's own validateGraph runs on node (22.18 or "
                                         "later runs its TypeScript directly); node is not on PATH")
@pytest.mark.parametrize("name", list(GRAPHS))
def test_t10_the_spine_accepts_the_lowered_stage(tmp_path, name):
    state = mode_of(GRAPHS[name]).state_dict()
    path, _workflow = lowering.write_mode_graph(state, tmp_path, name=name)
    script = (f"import {{ validateGraph }} from {json.dumps(SPINE.as_uri())};"
              "import { readFileSync } from 'node:fs';"
              "console.log(JSON.stringify(validateGraph(JSON.parse(readFileSync(process.argv[1], "
              "'utf8')))));")
    done = subprocess.run([str(NODE), "--input-type=module", "-e", script, str(path)],
                          capture_output=True, text=True, cwd=REPO_ROOT, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    assert json.loads(done.stdout.strip().splitlines()[-1]) == []


# ── T-12 non-dsh backend ─────────────────────────────────────────────────────


def contract_outputs(prompt: str) -> list[str]:
    """The output paths the execution contract in ``prompt`` names (`agent_delivery`)."""
    block = prompt.split(agent_delivery.CONTRACT_START, 1)[1].split(agent_delivery.CONTRACT_END, 1)[0]
    return json.loads(block[block.index("\n{") + 1:])["outputs"]


class Writing:
    """A scripted walker client on the ``claude_code`` backend (not a `DshModelClient`, so
    the walker runs fork peers one at a time): nothing is captured from its reply, so it
    writes each step's declared outputs itself, with that step's answer, at the paths the
    prompt's execution contract names -- except a step in ``replies_only``, which only
    replies."""

    def __init__(self, answers: dict[str, str], replies_only: tuple[str, ...] = (),
                 node: str = "", calls: list[str] | None = None):
        self.answers, self.replies_only, self.node = answers, replies_only, node
        self.calls = [] if calls is None else calls

    def for_node(self, node_id: str, role: str | None = None) -> Writing:
        return Writing(self.answers, self.replies_only, node_id, self.calls)

    def with_tool_policy(self, policy: str) -> Writing:
        return self

    def with_wall(self, seconds: Any) -> Writing:
        return self

    def route(self) -> dict[str, Any]:
        return {"worker_backend": "claude_code"}

    def complete(self, prompt: str, *, system: str = "", workdir: Path | None = None, **_: Any) -> str:
        self.calls.append(self.node)
        answer = self.answers[self.node]
        if self.node not in self.replies_only:
            for path in map(Path, contract_outputs(prompt)):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(answer)
        return answer


def test_t12_checkers_on_a_non_dsh_backend_write_their_own_verdicts_and_the_round_passes(tmp_path):
    graph, stage = toy()
    client = Writing({"draft": "Status: ready", stage.checkers[0]: PASS_A,
                      stage.checkers[1]: PASS_B, "publish": "Published."})
    result, walker = walk(graph, tmp_path / "run", client)
    assert result.exit_ok, result.error
    assert gate_visits(walker, stage) == [("proceed", False)]
    assert client.calls == ["draft", *stage.checkers, "publish"]
    for verdict, text in zip(stage.verdicts, (PASS_A, PASS_B)):
        assert (tmp_path / "run" / verdict).read_text() == text


def test_t12_a_checker_that_only_replies_on_a_non_dsh_backend_fails_the_run_before_the_gate(tmp_path):
    graph, stage = toy()
    client = Writing({"draft": "Status: ready", stage.checkers[0]: PASS_A,
                      stage.checkers[1]: PASS_B, "publish": "Published."},
                     replies_only=(stage.checkers[0],))
    result, walker = walk(graph, tmp_path / "run", client)
    assert not result.exit_ok and not result.halted
    assert (f"agent {stage.checkers[0]!r} did not deliver required outputs: {stage.verdicts[0]}"
            in str(result.error))
    assert not (tmp_path / "run" / stage.verdicts[0]).exists()  # its reply was not captured
    assert gate_visits(walker, stage) == [] and result.gate_verdicts == {}
    assert client.calls.count("draft") == 1 and "publish" not in client.calls


# ── T-13 spine routing ───────────────────────────────────────────────────────


def drain(graph: nn.Graph, run: Path, tmp_path: Path, dsh: Scripted
          ) -> tuple[subprocess.CompletedProcess[str], dict[str, Any]]:
    """Lower ``graph`` with dispatched workers, as a run on DSH does, and drive it through
    the real spine drain, as `test_crashed_step_retry.py` does; return the drain's process
    and the run's recorded status (``spine-status.json``, as `test_loop_exhaustion.py`
    reads it)."""
    run.mkdir(parents=True, exist_ok=True)
    state = {"graph": graph.to_state()}
    lowering.write_declarations(state, run)

    def dispatched(workflow: Any) -> Any:
        return workers.lower_workflow(workflow, tmp_path / f"specs-{run.name}", dsh.client().context(),
                                      lowering.node_declarations(state))

    graph_path, _ = lowering.write_mode_graph(state, tmp_path / f"graphs-{run.name}", name="guard",
                                              transform=dispatched)
    responses = tmp_path / f"responses-{run.name}.json"
    responses.write_text("{}")
    env = {key: value for key, value in os.environ.items() if key != "REFACTORY_WORKER_CONTEXT"}
    env.update(REFACTORY_WORKDIR=str(run), PYTHONPATH=str(HERE),
               PATH=f"{PYTHON_BIN}:{env.get('PATH', '')}")
    done = subprocess.run(
        [str(NODE), "--import", "tsx/esm", str(DRAIN_AGENT), str(graph_path), str(run),
         f"{PYTHON_BIN}/python", "60000", str(responses)],
        capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=300, env=env)
    status_file = run / ".refactory" / "spine-status.json"
    return done, json.loads(status_file.read_text()) if status_file.exists() else {}


def drained(done: subprocess.CompletedProcess[str]) -> str:
    """The drain's output, for a failed assertion's message."""
    return f"rc={done.returncode}\nstdout: {done.stdout[-2000:]}\nstderr: {done.stderr[-3000:]}"


@needs_spine
@pytest.mark.parametrize("case", ["UC-2", "UC-3", "UC-4", "UC-5"])
def test_t13_the_stage_routes_on_the_real_spine(tmp_path, case):
    graph, stage = toy()
    dsh = Scripted(tmp_path / "dsh", ROUNDS[case])
    done, status = drain(graph, tmp_path / "spine", tmp_path, dsh)
    last = (done.stdout.strip().splitlines() or [""])[-1]
    if case in ("UC-2", "UC-3"):
        assert (done.returncode, last, status.get("status")) == (0, '{"status":"done"}', "done"), drained(done)
        rounds = 1 if case == "UC-2" else 2
        assert dsh.counts() == [rounds, rounds, rounds, 1]
        if case == "UC-3":
            assert_feedback_and_rules(dsh.calls(DRAFT)[1])
    elif case == "UC-4":
        # A halted spine still reports done; its status says halted.
        assert (done.returncode, last, status.get("status")) == (0, '{"status":"done"}', "halted"), drained(done)
        assert dsh.counts() == [3, 3, 3, 0]
    else:
        assert (done.returncode, last) == (1, '{"status":"failed"}'), drained(done)
        failure = status["last_failure"]
        assert failure["node"] == stage.gate
        assert "GuardVerdictError" in failure["error"] and SLUG_A in failure["error"]
        assert dsh.counts() == [1, 1, 1, 0]


# ── T-14 data pass ───────────────────────────────────────────────────────────


def in_a_pass() -> tuple[nn.Graph, GuardStage]:
    """UC-16: the toy stage inside a data pass over items 1 and 2, one at a time, as
    `r2_structure.py` shapes it; the data node declares the item and ``item_scores``, as
    `test_crashed_step_retry.py`'s does, without its task."""
    graph = nn.Graph()
    graph.add(nn.Node("items", "data", subgraph_entry="draft", subgraph_exit="done",
                      inline_items=({"id": "1"}, {"id": "2"}), writes=(CURRENT_ITEM,),
                      produces=("item_scores",), parallelism=1))
    graph.add(nn.Node("draft", "agent", prompt_template=DRAFT, writes=("draft.md",)))
    graph.add(nn.Node("done", "op", call=LOOP_END_CALL, score_effect="none"))
    graph.add(nn.Node("after", "op", call=LOOP_END_CALL, score_effect="none"))
    graph.connect("items", "after")
    stage = wire_guards(graph, agent="draft", then="done", guards=[Guard(RULE_A), Guard(RULE_B)],
                        max_iterations=2)
    return graph, stage


#: Per-call plans that single out item 2 (items run in order, so a key's second call is
#: item 2's first): its A verdict is malformed, or its B verdict violated in every round;
#: what item 2's error names; how many times item 2's agent runs.
IN_A_PASS = {
    "malformed": (plan(a=(PASS_A, MALFORMED["prose"])), "GuardVerdictError", 1),
    "exhausted": (plan(b=(PASS_B, VIOLATED_B)), "fail_item", 3),
}


@pytest.mark.parametrize("case", list(IN_A_PASS))
@pytest.mark.parametrize("runtime", ["walker", pytest.param("spine", marks=needs_spine)])
def test_t14_inside_a_data_pass_a_guard_failure_ends_only_its_item(tmp_path, runtime, case):
    graph, stage = in_a_pass()
    answers, names, rounds = IN_A_PASS[case]
    dsh = Scripted(tmp_path / "dsh", answers)
    run = tmp_path / runtime
    if runtime == "walker":
        result, _walker = walk(graph, run, dsh.client())
        assert result.exit_ok and not result.halted, result.error
    else:
        # The exit code alone does not tell a halt apart: the status does.
        done, status = drain(graph, run, tmp_path, dsh)
        assert (done.returncode, status.get("status")) == (0, "done"), drained(done)
        lowered = lowering.to_workflow({"graph": graph.to_state()}).nodes[stage.gate]
        assert lowered.on_exhausted == "fail_item"
    records = json.loads((run / "facts.json").read_text())["item_scores"]
    # A pass with no task records only failed items: item 2's, and not item 1's.
    assert [(record["id"], record["passed"]) for record in records] == [("2", False)]
    assert names in records[0]["error_text"]
    if case == "malformed":
        assert records[0]["error_text"].startswith(f"{stage.gate}: GuardVerdictError")
    assert [len(dsh.calls(key, item="1")) for key in (DRAFT, KEY_A, KEY_B)] == [1, 1, 1]
    assert len(dsh.calls(DRAFT, item="2")) == rounds
