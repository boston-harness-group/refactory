"""design-v2: a brief in, a checked software artifact out.

The third of the three meta-modes. create emits a package of modes; optimize searches
one; design emits software. The shape is the same as create's -- design, emit, check,
regenerate with the reasons -- and only the artifact and its gate differ, which is
what makes it a mode rather than a second program.

This module holds design mode's front: research, sizing, pitfalls, strategy, the design
document and its approval gate. The build loop after the approval, emit through done,
is `build_loop.wire_build_loop`, which `DesignMode.build` calls; the loop's prompts,
limits and ``wire_judged_qa`` live there and are re-exported here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from refactory_dsh import build_loop, delivery, design_contract, pitfalls, repo_change
from refactory_dsh.code_graph import EXPLORER_MARK, EXPLORER_MISSING, GRAPH_CONTEXT
from refactory_dsh.create_ops import API, RESEARCH_SCHEMA
from refactory_dsh.model import DEFAULT_TIMEOUT_S
from refactory_dsh.nn import Graph, Knob, Mode, Node, RunResult
from refactory_dsh.design_ops import SIZER_MARK, SIZER_MISSING, SIZING
# The build loop's names, re-exported: tests and other modules import them from here.
from refactory_dsh.build_loop import (  # noqa: F401
    ACCEPTANCE_BASELINE, BESIDE_CHECK_VERIFIER_NOTE, BUILDER_RETRY, BUILDER_TIMEOUT_S,
    BUILDER_WORKSPACE, CI_TIME_BUDGET_S, EARLY_ASKS_PROMPT, OVERWATCH_PROMPT,
    QA_JUDGE_PROMPT, TEST_REVIEW_RULES, TEST_RULES, TIMEOUT_RETRY, UPDATED_TESTS_NOTE,
    WORKSPACE_BRIEFING, build_loop_knobs, builder_timeout, prepare_check_iterations,
    wire_build_loop, wire_judged_qa,
)

OPS = "refactory_dsh.design_ops"

_ACCEPTANCE_BASELINE = ACCEPTANCE_BASELINE
_JUDGE_BASELINE = build_loop.JUDGE_BASELINE

#: The change sizer's wall (`size_change`): it reads the code the change touches, before
#: research, and must finish in a few minutes. A sizer that does not is missing, and the
#: change is sized full (`design_ops.presize_scale`).
SIZER_TIMEOUT_S = 600
#: The code explorer's wall (`explore_code`), as the sizer's: one that does not finish is
#: missing, and the later steps go on without its context.
EXPLORER_TIMEOUT_S = 600
#: The most `code_graph_wait_s` may be: under the spine's default op command limit
#: (600 s), with room for the op's own start and the status reads around the wait.
CODE_GRAPH_WAIT_MAX_S = 540

#: What design mode's builder checks before it answers (approved 2026-10-26): every extra
#: build round the QA judge caused was a gate correction with no test that exercises it,
#: or a fix whose test still passes with the fix reverted. Design mode only. The builder
#: works in a clone of the attempt (`BUILDER_WORKSPACE`), so it reverts and reruns there.
EMIT_CHECKLIST = (
    "\n## Before you stop\n"
    "- For each correction made at the design gate and each ask in the brief, find the test "
    "that proves it and run it in your workspace.\n"
    "- Then revert that change in the workspace and run the same test again: it must fail. "
    "If it still passes, the test does not prove the change: fix the test, then restore "
    "the change and run the test once more.\n"
    "- A correction counts as met only if a test fails without it. The reviewers check this.\n"
    "- Avoid a test that calls the helper under test instead of driving the real path the "
    "brief names, test inputs nothing uses (such as a verdict list nothing consumes), and "
    "assertions on results the test built by hand.\n"
) + TEST_RULES

#: How design's builder names the tests it updated (dm-270): the last line of its completion
#: message, which `design_ops.note_updated_tests` reads from the emit receipt's final
#: response. Design only: nothing reads it in design_fast, whose final message is its
#: verifier response.
UPDATED_TESTS_COMPLETION = (
    "When you updated an existing test because the brief or a correction changes what it "
    "pins, end the message with one line: `Updated tests: <test id> (follows "
    "<the ask or correction>), ...`.\n"
)

#: Design mode's builder prompt (`build_loop.wire_build_loop`'s ``emit_prompt``).
DESIGN_EMIT_PROMPT = (
    "Write the artifact `{{name}}` so that it is complete and runnable.\n\n"
    "Brief: {{brief}}\n"
    "It will be checked by running: {{check}}\n\n"
    "## The design\nRead the approved design from `design.md` in the run directory"
    "{% if graph_context %}, and the map of the code it touches from `"
    + GRAPH_CONTEXT + "`{% endif %}.\n\n"
    "## What went wrong last time\n{{validation}}\n\n"
    "## What the reviews refused\n{{qa_gate}}\n{{overwatch_review}}\n\n"
    + ACCEPTANCE_BASELINE
    + WORKSPACE_BRIEFING
    + UPDATED_TESTS_COMPLETION
    + EMIT_CHECKLIST
)


def design_delivery_nodes() -> tuple[Node, Node]:
    """Design mode's delivery (`build_loop.wire_build_loop`'s ``deliver`` and
    ``delivery_gate``): open the run's pull request, then send an authored-file conflict
    back to the builder. Fresh nodes each call, as a graph's nodes are its own."""
    return (
        Node(
            "deliver", "op", call="refactory_dsh.delivery:deliver_design",
            resource_role="final_validation",
            knobs=("check_timeout_s",),
            reads=("design.json", "delivery.md", "reviews/follow-ups.json"),
            writes=("delivery.json", "pull-request.md", "design.json"),
            produces=("delivery_result", "pull_request", "delivery_conflict_files",
                      "delivery_target_tip", "delivered_commit"),
            notes="push the run's branch and open its pull request, as the approval gate said",
        ),
        Node(
            "delivery_gate", "gate",
            evaluator="refactory_dsh.delivery:evaluate_delivery_conflicts",
            max_iterations=8,
            knobs=("check_attempts", "fix_rounds"),
            produces=("validation", "delivery_conflict_reloops", "finish_rounds"),
            notes="on authored-file conflict reloop to the builder; otherwise proceed to done",
        ),
    )



#: What a footprint records: the research director's, and the change sizer's, definitions.
FOOTPRINT_DEFINITIONS = (
    "Record a `footprint` object on every direction, with exactly these "
    "three keys, each a list. A direction that "
    "touches no code records an empty footprint: "
    '`{"existing_functions": [], "new_items": [], "shared_engine": []}`.\n\n'
    "- `existing_functions`: each entry is a string `\"path:line name\"` "
    "for an existing function the direction's change modifies: one function "
    "per entry, the line its definition starts on, and its path as the "
    "target's checkout shows it. Test "
    "files, test functions and docs are neither touched functions nor "
    "added items.\n"
    "- `new_items`: each entry is a string naming what is added and the "
    "path it goes in — a module, class, graph node, edge, node field, "
    "record or data shape, knob, entry point, wiring helper, or any new "
    "non-test source file. Give the file:line where it would be added "
    "or wired.\n"
    "- `shared_engine`: a list of `\"path:line\"` citations of the engine "
    "code the change modifies — code that every run of the target passes "
    "through, such as its executor, scheduler, worker dispatch, or "
    "compilation or lowering step. A function is not an engine because "
    "several gates or modes call it. Empty when the change does not touch "
    "one.\n"
    "- Wording in the brief about the change's size (\"small\", "
    "\"a one-line fix\", \"a scoped change\", \"a full change\") is a "
    "claim to check against the code, never a footprint.\n\n"
)

_SCOPE_FROM_PREPARE = "The research scope is a fact set by the prepare step."
assert _SCOPE_FROM_PREPARE in RESEARCH_SCHEMA
#: Create's research plan shape, with the scope's origin as design mode sets it.
_COUNT_RULE = "Between three and five directions for a full design, or one to three for a scoped change."
assert _COUNT_RULE in RESEARCH_SCHEMA
DESIGN_RESEARCH_SCHEMA = RESEARCH_SCHEMA.replace(
    _SCOPE_FROM_PREPARE,
    "The research scope is the one given above; a sizing step may set it before research.",
).replace(
    # Create refuses a plan outside these counts; in design mode they are context.
    _COUNT_RULE,
    "Usually three to five directions for a full design; a scoped change often needs "
    "only one. You decide how many.")

#: The code context, as the sizer, research, strategy and design are given it (once per
#: prompt; `code_graph.record_graph_context` nests its headings under this one).
CODE_CONTEXT = "{% if graph_context %}## Code context\n{{graph_context}}\n{% endif %}"

#: The change sizer's prompt (`size_change`): it sizes the change by reading the code,
#: before research, so a small change gets a lean research plan.
SIZER_PROMPT = (
    SIZER_MARK + "\n\n"
    "Artifact name: {{name}}\nBrief: {{brief}}\n"
    "The target's checkout: {{source}}\n\n"
    + CODE_CONTEXT +
    "Size this change before it is researched, by investigating {{source}} yourself"
    "{% if graph_context %}, starting from the code context above: confirm what it "
    "cites in the code, never take it or the brief on trust{% endif %}. "
    "For a bug, locate where the behaviour lives; for a feature, find where the change "
    "plugs in. Read that code, trace its callers with grep, and look at the tests that "
    "pin its current behaviour. Go only as far as sizing needs: do not survey the "
    "repository.\n\n"
    "## Rules\n"
    "- Read only: change nothing in {{source}}.\n"
    "- Spawn no subagents.\n"
    "- No web: no search, no fetch.\n"
    "- Cite every claim as path:line from code you read.\n\n"
    "## Footprint\n"
    + FOOTPRINT_DEFINITIONS
    + "A caller in another module is a cross-cutting sign only when this change forces a "
    "change in that caller's code or its tests (its signature, the return shape it reads, "
    "or a result it asserts on), and its entry says which; a caller that keeps working as "
    "written is not one, and a caller search too broad to finish is: list each sign in "
    "`cross_cutting`.\n\n"
    "## Your answer\n"
    "Write `" + SIZING + "` in the run directory as exactly one JSON array holding one "
    "object, and nothing else:\n"
    '`[{"size": "scoped", "why": "<one line>", "footprint": {"existing_functions": '
    '["path:line name"], "new_items": [], "shared_engine": []}, "cross_cutting": []}]`\n'
    "- `size` is `scoped`, `full` or `unknown`. When the cause of a bug is not located, "
    "or a feature's reach is not clear from the code read within the time, answer "
    "`unknown`.\n"
    "- `why` is one line saying why, citing path:line.\n"
    "- `footprint` is the change's footprint, as defined above.\n"
    "- `cross_cutting` lists every cross-cutting sign you saw, each with its path:line; "
    "empty when you saw none.\n"
    "{% if code_graph_paragraph %}{{code_graph_paragraph}}\n\n{% endif %}"
)


#: The code explorer's prompt (`explore_code`): before sizing, it maps the code the brief
#: names into `graph-context.md`, from the code graph when there is one and from the files
#: when there is not, and the sizer and the later steps start from that file.
EXPLORER_PROMPT = (
    EXPLORER_MARK + "\n\n"
    "Artifact name: {{name}}\nBrief: {{brief}}\n"
    "The target's checkout: {{source}}\n\n"
    "Map the code this change touches, starting from the names, files and behaviour the "
    "brief gives, for the sizing, research, strategy, design and build steps after you. "
    "Go only as far as the brief reaches: do not survey the repository.\n\n"
    "## Rules\n"
    "- Read only: change nothing in {{source}}.\n"
    "- Spawn no subagents.\n"
    "- No web: no search, no fetch.\n\n"
    "{% if code_graph_usage %}## The code graph ({{code_graph_state}})\n"
    "{{code_graph_usage}}\n"
    "1. `query` the brief's key words with `--depth 2`.\n"
    "2. `explain` the few nodes that matter most.\n"
    "3. `path` between the key components the change connects.\n"
    "Then read the cited lines that matter to confirm them.\n\n"
    "{% else %}## No code graph ({{code_graph_state}})\n"
    "Explore the files instead: find the source files near the footprint, grep for the "
    "brief's key names, their definitions, callers and imports, and read what matters.\n\n"
    "{% endif %}"
    "## Your answer\n"
    "Write `" + GRAPH_CONTEXT + "` in the run directory, at most 60 lines, with these "
    "sections: `## Relevant modules`; `## Key functions` (each as `path:line name`, with "
    "its callers and callees); `## Dependency paths`; `## Risks` (callers, tests and "
    "modules a change here could break). Cite path:line for every entry, and nothing you "
    "did not see in the graph or the code.\n"
)


class DesignMode(Mode):
    """Design, emit and check a software artifact.

    Unscored on purpose, like create-mode: its run is judged by whether the artifact
    passes the check the brief declared.
    """

    name = "design"
    description = "design, emit and check a software artifact from a brief"
    unscored_reason = "it is judged by whether the artifact passes the check its brief declared"

    @classmethod
    def declare(cls) -> dict[str, Knob]:
        # The build loop's knobs (`build_loop.build_loop_knobs`) among design's own, in the
        # order design has always declared them: the lowered graph lists knobs in order.
        loop = build_loop_knobs()
        return {
            **{name: loop.pop(name) for name in ("check_attempts", "review_attempts",
                                                 "check_timeout_s", "check_attempt_cap",
                                                 "fix_rounds")},
            "design_review_attempts": Knob(
                1, "int", lo=0, hi=3,
                description="how many times a design whose ## Changes section is missing "
                            "or empty is sent back for a rewrite before it goes to the "
                            "approval gate as it is; every other finding is advisory and "
                            "never sends it back",
            ),
            # Both mains pass these as knobs (`run_flags`, dm-134); a caller of the
            # walker's API may still give them in the run's task.
            "name": Knob("", "str", description="the artifact to design (empty takes the name from the brief)"),
            "brief": Knob("", "str", required=True, description="what to build, in the asker's words"),
            "check": Knob("", "str", description="the command that decides whether the artifact works"),
            **{name: loop.pop(name) for name in ("refusal_attempts", "judge_rereads",
                                                 "self_check_fixups")},
            "code_graph": Knob(True, "bool", frozen=True,
                               description="build a code knowledge graph for the research agents"),
            "code_graph_timeout_s": Knob(
                300, "int", lo=10, hi=3600, frozen=True,
                description="how long the background code graph build may run before it is "
                            "stopped; the run never waits for it",
            ),
            "code_graph_wait_s": Knob(
                # At most CODE_GRAPH_WAIT_MAX_S: await_code_graph is an op, and the spine
                # stops an op's command at its default limit (600 s, `commandTimeoutMs`).
                120, "int", lo=0, hi=CODE_GRAPH_WAIT_MAX_S, frozen=True,
                description="how long the explorer step waits for a code graph still "
                            "being built before it explores the files instead",
            ),
            "code_graph_max_files": Knob(
                20000, "int", lo=1, hi=10_000_000, frozen=True,
                description="the most code files a worktree may have for its code graph to be "
                            "built; a larger one is skipped",
            ),
            # self_check_timeout_s and builder_timeout_s.
            **loop,
            # Where the run works (#351), as any mode that changes a repository declares it
            # (`repo_change`), and how its work is delivered once its reviews pass (#350).
            **repo_change.knobs(),
            **delivery.knobs(),
        }


    #: The gates whose iteration limits follow the knobs' values.
    _LIMITS = {"prepare_check": prepare_check_iterations}

    def graph(self) -> Graph:
        """The graph, with prepare_check's limit following the knobs."""
        graph = super().graph()
        for name, limit in self._LIMITS.items():
            if name in graph.nodes:
                graph.nodes[name].max_iterations = limit(self.values())
        builder = graph.nodes.get("emit")
        if builder is not None and builder.retry is not None:
            builder.timeout_s = builder_timeout(self.values())
        return graph

    def state_dict(self) -> dict[str, Any]:
        """The state, with those limits following the knobs' values, so a lowered run (the
        spine) gets the limits the walker does."""
        state = super().state_dict()
        for name, limit in self._LIMITS.items():
            node = state["graph"].get("nodes", {}).get(name)
            if node is not None:
                node["max_iterations"] = limit(self.values())
        node = state["graph"].get("nodes", {}).get("emit")
        if node is not None and node.get("retry") is not None:
            node["timeout_s"] = builder_timeout(self.values())
        return state

    def build(self) -> Graph:
        graph = Graph()
        graph.add(Node(
            "prepare", "op", call=f"{OPS}:prepare_design",
            knobs=("name", "brief", "check", *repo_change.knob_names(), *delivery.knobs()),
            writes=("brief.json", "research-review.txt", "check.txt", "delivery.md",
                    "reviews/design-review-feedback.txt", "pitfalls-review.txt",
                    "check-record.json", "feedback-initial.json"),
            produces=("name", "brief", "check", "check_probe_warning", "validation",
                      "research_review", "research_scope",
                      "research_scope_reason", "qa_gate",
                      "overwatch_review", "design_review_feedback", "design_review_findings",
                      "deliverable_kind", "review_instructions", "verification_methods",
                      "requirements_and_corrections",
                      *repo_change.produces(), "delivery", "delivery_plan",
                      "has_pitfalls_step", "pitfalls", "pitfalls_review", "builder_tests",
                      "claims_check_feedback", "design_review_status", "refine_context",
                      "gate_strategy_feedback", "gate_revision_instruction", "finish",
                      "finish_items_check"),
            notes="read the brief and the command that decides whether it is done",
        ))

        # ── design-v2: route_refine_design gate ──
        graph.add(Node(
            "route_refine_design", "gate",
            evaluator=f"{OPS}:route_refine_design",
            writes=("research-plan.json", "pitfalls.json", "pitfalls.md",
                    "strategy-plan.json", "strategy.json",
                    "research-review.txt", "pitfalls-review.txt",
                    "research/", "strategy/", GRAPH_CONTEXT),
            produces=("research", "findings_recorded", "research_review",
                      "research_attempts_used", "research_advisory",
                      "pitfalls", "pitfalls_review", "pitfalls_attempts_used",
                      "pitfalls_advisory", "strategy_plan", "strategy", "refine_context",
                      "graph_context", "finish_gate"),
            max_iterations=2,
            notes="on a refine, skip research and strategy and go straight to design_doc; on a "
                  "finish whose items are all concrete, answer gate_strategy proceed up front",
        ))

        graph.add(Node(
            "build_code_graph", "op",
            call="refactory_dsh.code_graph:build_code_graph",
            knobs=("code_graph", "code_graph_timeout_s", "code_graph_max_files"),
            produces=("code_graph_paragraph",),
            # No `writes`: the graph is run state in .refactory/code-graph (`GRAPH_SUBDIR`),
            # which the runtime owns and never resets as a node's output.
            notes="start the code knowledge graph build as a detached process; returns the prompt paragraph",
        ))

        # ── sizing before research: a bounded agent reads the code the change touches,
        # and the shared rule turns its verdict into the research scope ──
        graph.add(Node(
            "clear_sizing", "op", call=f"{OPS}:clear_sizing",
            writes=(SIZING, SIZER_MISSING),
            notes="remove an earlier visit's sizing verdict, so only this visit's is read",
        ))
        graph.add(Node("fork_size", "fork", targets=("size_change",),
                       optional_targets=("size_change",),
                       notes="start the change sizer; a sizer that fails or times out is "
                             "missing, and the change is sized full"))
        graph.add(Node(
            "size_change", "agent",
            prompt_template=SIZER_PROMPT,
            timeout_s=SIZER_TIMEOUT_S,
            reads=("brief.json", GRAPH_CONTEXT),
            writes=(SIZING,),
            notes="size the change by reading the code it touches, before research; read "
                  "only, no subagents, no web. The spine's CEO-subagent route does not "
                  "enforce timeout_s: there the bound is the prompt's",
        ))
        graph.add(Node("join_size", "join", sources=("size_change",),
                       notes="wait for the change sizer"))
        graph.add(Node(
            "presize_scale", "op", call=f"{OPS}:presize_scale",
            reads=(SIZING, SIZER_MISSING),
            produces=("research_scope", "research_scope_reason", "presize_scope",
                      "presize_scope_reason"),
            notes="the research scope before research, from the sizer's verdict and the "
                  "same rule as classify_scale; full unless the verdict proves it scoped",
        ))

        # ── the explorer, before sizing: it maps the code the brief names into
        # graph-context.md, from the code graph or, without one, from the files ──
        graph.add(Node(
            "await_code_graph", "op", call="refactory_dsh.code_graph:await_code_graph",
            knobs=("code_graph", "code_graph_wait_s"),
            writes=(GRAPH_CONTEXT, EXPLORER_MISSING),
            produces=("code_graph_state", "code_graph_usage"),
            notes="wait a bounded time for the background graph build; say whether the "
                  "explorer has a graph",
        ))
        graph.add(Node("fork_explore", "fork", targets=("explore_code",),
                       optional_targets=("explore_code",),
                       notes="start the code explorer; one that fails or times out is "
                             "missing, and the later steps go on without its context"))
        graph.add(Node(
            "explore_code", "agent",
            prompt_template=EXPLORER_PROMPT,
            timeout_s=EXPLORER_TIMEOUT_S,
            reads=("brief.json",),
            writes=(GRAPH_CONTEXT,),
            notes="map the code the brief names with the code graph's query, explain and "
                  "path, or the files without a graph; read only, no subagents, no web. The "
                  "spine's CEO-subagent route does not enforce timeout_s: there the bound is "
                  "the prompt's",
        ))
        graph.add(Node("join_explore", "join", sources=("explore_code",),
                       notes="wait for the code explorer"))
        graph.add(Node(
            "record_graph_context", "op", call="refactory_dsh.code_graph:record_graph_context",
            reads=(GRAPH_CONTEXT, EXPLORER_MISSING),
            writes=(GRAPH_CONTEXT,),
            produces=("graph_context", "graph_context_source", "code_graph_paragraph"),
            notes="head the code context with what it was made from (the graph, or the "
                  "files and why) for the later prompts",
        ))

        # ── design-v2's head: research, perspectives, then the design itself ──
        graph.add(Node(
            "research_director", "agent",
            prompt_template=(
                "Artifact name: {{name}}\nBrief: {{brief}}\n"
                "It will be checked by running, from {{check_root}}:\n"
                "    {{check}}\n\n"
                "## Research scope\n{{research_scope}}\n\n"
                "{% if presize_scope %}{% if presize_scope_reason %}Sized before research "
                "by reading the code: {{presize_scope}} — {{presize_scope_reason}}. This is "
                "context; you decide how many questions you need.\n\n{% endif %}{% endif %}"
                + CODE_CONTEXT +
                "You are the research director. Decide what has to be learned before "
                "this artifact can be designed: usually three to five questions for a "
                "full design, while a scoped change often needs only one focused question "
                "(more when it spans unrelated parts of the code); you decide. Each must be "
                "answerable by reading {{source}} — including the source code of tools "
                "and libraries the change depends on, not only the files it changes — "
                "or by running something there. For a scoped change, the question covers "
                "the changed function, every caller of it and the tests that pin its "
                "current behaviour, all read in {{source}}. In its subagent's task, say to "
                "answer by reading that code (running it if useful), not to survey the "
                "repository or search the web, to write a short note citing file:line, and "
                "to report any further reach in the footprint: the run widens the research "
                "when it finds some. Spawn "
                "one subagent per question{% if graph_context %}, telling each the code "
                "context lines its question needs,{% endif %} and have each write its findings to "
                "`research/<slug>.md` under the run directory, then write "
                "`research-plan.json` yourself.\n\n"
                "## Footprint\n"
                + FOOTPRINT_DEFINITIONS
                + "{% if code_graph_paragraph %}{{code_graph_paragraph}}\n\n{% endif %}"
                "## What was wrong with the last plan\n{{research_review}}\n\n"
                "## The plan's shape\n" + DESIGN_RESEARCH_SCHEMA
            ),
            reads=("brief.json", "research-review.txt", GRAPH_CONTEXT),
            writes=("research-plan.json",),
            produces=("research",),
            notes="choose the research directions and have a subagent answer each one",
        ))
        # The same pair the create graph carries, for the same reason: the plan's
        # `writes` contract is satisfied by any bytes, so the stage that grounds the
        # design could narrate its intent and pass.
        graph.add(Node(
            "record_findings", "op", call="refactory_dsh.create_ops:record_findings",
            reads=("research-plan.json",),
            writes=("research/",),
            produces=("findings_recorded",),
            notes="write each direction's finding where the reviews will look for it",
        ))
        # Design mode's own research gate: it never fails the run (create's still does).
        graph.add(Node(
            "gate_research", "gate", evaluator=f"{OPS}:gate_design_research",
            reads=("research-plan.json",),
            writes=("research-review.txt",),
            produces=("research_review", "research_attempts_used", "research_advisory"),
            max_iterations=8,
            notes="reloop once only when there is no parseable plan; otherwise proceed, "
                  "with what is off listed on the approval card",
        ))
        graph.add(Node(
            "pitfalls_researcher", "agent",
            prompt_template=(
                "Artifact name: {{name}}\nBrief: {{brief}}\n"
                "Repository: {{source}}\n\n"
                "## Research scope\n{{research_scope}}\n\n"
                "## What the research found\n{{research}}\n\n"
                + CODE_CONTEXT +
                "{% if code_graph_paragraph %}{{code_graph_paragraph}}\n\n{% endif %}"
                "## What was wrong with the last attempt\n{{pitfalls_review}}\n\n"
                "You are the pitfalls researcher. Before any strategy or design exists, "
                "identify the risks a correct design must account for. Read the repository "
                "and the brief, and produce a risk-ranked list of pitfalls. For a scoped "
                "change, list at most five: only the risks a correct design of this "
                "change must account for.\n\n"
                "For each pitfall, provide:\n"
                "- **id**: a short identifier in the format PIT-001, PIT-002, etc.\n"
                "- **risk**: high, medium, or low.\n"
                "- **category**: exactly one of:\n"
                "  - `pinning_tests` — tests that pin current behaviour. Name the file, "
                "the line, and the exact assertion text. Say whether the change must keep "
                "it or deliberately change it.\n"
                "  - `repo_conventions` — the repository's own rules and conventions, "
                "taken from its code, docs and agent instructions (CLAUDE.md, AGENTS.md, "
                "CONTRIBUTING, or similar) with citations. Never use a built-in list.\n"
                "  - `shared_state` — other writers and readers of the files, environment "
                "variables, HOME, locks, and processes the change touches.\n"
                "  - `callers` — callers of the code being changed, and the user paths "
                "each serves.\n"
                "  - `imitated_steps` — the existing step the change imitates, and the "
                "settings it reads.\n"
                "  - `scope_boundaries` — modes and paths that must not change.\n"
                "- **evidence**: one of these forms:\n"
                "  - `file:line` \u2014 cite a file and line number from the repository (for code that exists).\n"
                "  - `absent: <path or glob>` \u2014 when the pitfall is about something missing (no tests, no config file). A glob like `tests/test_*.py` is accepted. The gate verifies the path or glob does NOT match anything in the worktree.\n"
                "  - `brief.json` or `research/<slug>.md` \u2014 cite a run artifact when evidence comes from the brief or research, not from repository code.\n"
                "- **prescription**: what a correct design must do about it.\n\n"
                "Sort by risk (high first). Write `pitfalls.json` as a JSON array of "
                "these objects. Then write `pitfalls.md` as a human-readable rendering "
                "of the same list. Do not read strategy.json or design.md — this step "
                "is independent of them."
            ),
            reads=("brief.json", "research-plan.json", GRAPH_CONTEXT),
            writes=("pitfalls.json", "pitfalls.md"),
            produces=("pitfalls",),
            notes="identify risk-ranked pitfalls before strategy, independent of any design",
        ))
        graph.add(Node(
            "gate_pitfalls", "gate", evaluator=f"{OPS}:gate_pitfalls",
            reads=("pitfalls.json",),
            writes=("pitfalls-review.txt",),
            produces=("pitfalls_review", "pitfalls_attempts_used", "pitfalls_advisory"),
            max_iterations=8,
            notes="reloop once only when there are no parseable pitfalls; otherwise proceed, "
                  "with what is off listed on the approval card",
        ))
        # A scoped change skips the perspectives step: both runtimes route on this gate's
        # labels (`scoped`, or `proceed`).
        graph.add(Node(
            "route_strategy", "gate", evaluator=f"{OPS}:route_strategy",
            writes=("strategy-plan.json", "strategy/"),
            produces=("strategy_plan",),
            max_iterations=8,
            notes="a scoped change is planned straight from the research; a full design weighs perspectives",
        ))
        graph.add(Node(
            "strategy_director", "agent",
            prompt_template=(
                "Artifact name: {{name}}\nBrief: {{brief}}\n"
                "It is built in {{source}}; read what is there before choosing.\n\n"
                "## Pitfalls\n{{pitfalls}}\n\n"
                + CODE_CONTEXT +
                "## What the research found\n{{research}}\n\n"
                "## Research scope\n{{research_scope}}\n\n"
                "{% if presize_scope %}{% if presize_scope_reason %}Before research: "
                "{{presize_scope}} — {{presize_scope_reason}}\n{% endif %}{% endif %}"
                "{% if research_widened %}Research was widened after a lean pass: "
                "{{research_widened}}\n{% endif %}"
                "After research: {{research_scope}} — {{research_scope_reason}}\n\n"
                # Only when the sizer found it small and research did not reach further: a
                # full sizing, and a research that was widened, keep today's depth.
                "{% if presize_scope == 'scoped' %}{% if research_widened == '' %}"
                "A small, contained change usually needs "
                "few perspectives, and short ones; the simplest-thing and "
                "what-the-check-misses angles may be one perspective. Tell each subagent the "
                "scale and its reason, and ask for a short file that states only findings "
                "that change what gets built. You decide how many perspectives and how "
                "long.\n\n{% endif %}{% endif %}"
                "You are the strategy director. From the research, choose between two "
                "and five perspectives on how this artifact could be built — including "
                "the simplest thing that could pass the check, and one that says what "
                "the check will not catch. Spawn one subagent per perspective and have "
                "it write `strategy/<slug>.md` under the run directory, with each "
                "finding as a heading `### FND-<slug>-<n> \u2014 <the finding>`, numbered "
                "from 1 within the file. Then write "
                "`strategy-plan.json` as an array of `{\"perspective\", \"slug\", "
                "\"intent_items\", \"ids\"}` objects, where `intent_items` lists the "
                "asks from the brief that perspective covers and `ids` lists the "
                "`FND-<slug>-<n>` ids from that perspective's file. Every ask must "
                "be covered."
            ),
            reads=("brief.json", "research-plan.json", "pitfalls.json", GRAPH_CONTEXT),
            writes=("strategy-plan.json", "strategy/"),
            produces=("strategy_plan",),
            notes="choose the perspectives and record what each one covers",
        ))
        graph.add(Node(
            "synthesize_strategy", "agent",
            prompt_template=(
                "Artifact name: {{name}}\nBrief: {{brief}}\nIt is built in {{source}}.\n"
                "The check, run from {{check_root}}:\n    {{check}}\n\n"
                "## Pitfalls\n{{pitfalls}}\n\n"
                + CODE_CONTEXT +
                "## What the research found\n{{research}}\n\n"
                "## The perspectives\n{{strategy_plan}}\n\n"
                + _ACCEPTANCE_BASELINE
                + "Compile the perspectives into one plan: what will be built, which files "
                "it needs, how the check will pass, and what is deliberately out of "
                "scope with the user's agreement. Every remaining ask in the brief must "
                "appear in the plan; an unmet ask remains unresolved. "
                "For each ask distinguish what the supplied check establishes from "
                "what still needs independent evidence. Plan executable semantic checks "
                "for the gaps; a successful command or an existing output file does not "
                "establish that the output means what the user requested. For exchange "
                "formats, plan acceptance by an established consuming application or "
                "independent format reader, not just a parser the artifact author writes."
                "\n\nThe research detail files (`research/*.md`) and strategy detail "
                "files (`strategy/*.md`) are available as reads. Each carries finding "
                "ids (`FND-<slug>-<n>`). Use the findings that change what will be built, "
                "citing their ids; the rest stay in those files for the design to read."
            ),
            reads=("brief.json", "research-plan.json", "strategy-plan.json", "pitfalls.json",
                   "research/", "strategy/", GRAPH_CONTEXT),
            writes=("strategy.json",),
            produces=("strategy",),
            notes="compile the perspectives into one plan",
        ))
        # design-v2's `design_doc`: the design is a document of its own, written
        # before the code and approved before anything is built.
        graph.add(Node(
            "design_doc", "agent",
            prompt_template=(
                "Artifact name: {{name}}\nBrief: {{brief}}\nIt is built in {{source}}.\n"
                "The check, run from {{check_root}}:\n    {{check}}\n\n"
                "## The plan\n{{strategy}}\n\n"
                # Empty except on a light refine: the pull request it follows up.
                "{{refine_context}}"
                "## Pitfalls\n{{pitfalls}}\n\n"
                + CODE_CONTEXT +
                "## What the design checks found\n{{design_review_feedback}}\n\n"
                "\n## Strategy gate feedback\n{{gate_strategy_feedback}}\n\n"
                "{{gate_revision_instruction}}\n\n"
                + _ACCEPTANCE_BASELINE
                + "Write the design document for this artifact: every file it will "
                "add or change, what each one does, the interfaces between them, and how the "
                "check exercises them. Be concrete — the next step writes the code from "
                "this document and the brief. Specify accepted input syntax and unambiguous "
                "rejection behavior: unsupported counts, signs, units, or other values "
                "must not silently become different valid requests. For visual output, "
                "plan a rendered inspection as well as format/geometry checks, including "
                "labels, margins, clipping, and agreement with the requested dimensions.\n\n"
                "Make exactly one decision for each design choice — do not present "
                "alternatives, do not end a choice with 'a simpler alternative…' or leave "
                "it open. A choice left open here becomes an unreviewed decision in the "
                "code. Cite every claim about existing code with its file path and line "
                "number or range (e.g. `path/to/file.py:42` or `path/to/file.py:42-58`). "
                "When claiming what the brief says, quote the brief's words verbatim. "
                "The document holds only the final result — no 'Wait—', 'Actually', "
                "'Let me reconsider' or other working-out.\n\n"
                "For claims about existing code, use the subject-at-citation-quote form: "
                "`name()` at `path/to/file.py:42`: `def name(self):`. The subject "
                "(the backtick span before `at`) names the function, attribute or class "
                "the claim is about; the quote (the backtick span after `:`) is the line "
                "content at that position. This form is mechanically checked, and a claim "
                "the check cannot confirm is shown to the person who approves the design. "
                "Bare citations without a quoted line (for files "
                "being added, or site markers) are fine as-is.\n\n"
                + design_contract.prompt_contract()
                + "\n"
                "Research and perspective findings \u2014 read research/*.md and "
                "strategy/*.md directly, and cite a finding id (FND-<slug>-<n>) where it "
                "changes a decision. Do not list findings that change nothing; the "
                "document is for building the change, not for accounting for the "
                "research. The person who approves the design reads it: keep it short.\n"
                "\n\n## Claims check feedback\n{{claims_check_feedback}}"
            ),
            reads=("brief.json", "strategy.json", "reviews/design-review-feedback.txt",
                   "pitfalls.json", "research/", "strategy/", GRAPH_CONTEXT),
            writes=("design.md",),
            produces=("design",),
            notes="write the design document the code is written from",
        ))
        # An op, not a gate: it never sends the design back (one design pass). What it
        # cannot confirm is listed first on the approval gate's card.
        graph.add(Node(
            "check_design_claims", "op",
            call="refactory_dsh.design_claims:check_design_claims",
            reads=("design.md",),
            produces=("claims_check", "claims_check_feedback"),
            notes="deterministic check: cited paths exist, quoted lines match within a "
                  "window, named identifiers are present; resolves drift, lists the rest",
        ))
        graph.add(Node(
            "gate_design_review", "gate",
            evaluator=f"{OPS}:gate_design_review",
            reads=("design.md", "brief.json", "pitfalls.json", "research/", "strategy/"),
            writes=("reviews/design-review-feedback.txt",),
            produces=("design_review_feedback", "design_review_attempts_used",
                      "design_review_rewrites", "design_review_findings", "pitfall_coverage",
                      "finding_coverage", "design_review_status", "design_card",
                      "design_review_advisory", "design_review_blocking",
                      "gate_strategy_feedback", "reloop_scope", "reloop_scope_reason",
                      "gate_revision_instruction", "finish_gate"),
            knobs=("design_review_attempts",),
            max_iterations=6,
            notes="reloop to design_doc only for a missing or empty ## Changes; list "
                  "everything else on the approval card; never fail the run",
        ))
        # ── classify + route the person's reloop at gate_strategy ──────────
        # classify_reloop: an LLM judge that reads the person's feedback and
        # classifies it as `document` (wording/site/test fix) or `approach`
        # (the strategy itself needs changing).
        graph.add(Node(
            "classify_reloop", "agent",
            tool_policy="none",
            prompt_template=(
                "The person reviewed the design and sent it back with feedback.\n"
                "Read their feedback above.\n\n"
                "Classify whether they want:\n"
                "- **document**: the feedback is about wording, formatting, structure, "
                "missing details, a site, or a test in design.md — the technical "
                "approach itself is fine.\n"
                "- **approach**: the feedback rejects or changes the strategy, "
                "architecture, algorithm choice, or component boundaries.\n\n"
                "When in doubt, choose approach.\n\n"
                "Write exactly one JSON object with two fields:\n"
                "```json\n"
                '{"scope": "document" | "approach", '
                '"reason": "one-line reason"}\n'
                "```"
            ),
            writes=("reloop-scope.json",),
            notes="classify the person's strategy-gate feedback as document or approach",
        ))
        # scope_reloop: a fn-gate that reads the classifier's JSON and routes
        # to synthesize_strategy (approach) or design_doc (document).
        graph.add(Node(
            "scope_reloop", "gate",
            evaluator=f"{OPS}:scope_reloop",
            reads=("reloop-scope.json",),
            produces=("reloop_scope", "reloop_scope_reason", "gate_strategy_feedback",
                      "gate_revision_instruction"),
            max_iterations=4,
            notes="route to synthesize_strategy (approach) or design_doc (document)",
        ))
        # design-v2 puts the person's approval on the design document, after the plan
        # exists and before any code does.
        # The approval covers delivery too, which is the only step that reaches outside
        # the run: delivery.md says which pull request it opens, or which repository it
        # creates, and the approval is scoped to that file as it is to design.md.
        graph.add(Node(
            "gate_strategy", "gate", gate_kind="user",
            reads=("design.md", "delivery.md"),
            max_iterations=4,
            # `{{delivery}}` is filled from the run's facts wherever the question is put
            # (the spine's question card, the panel, the CEO's view), so the card itself
            # names the repository a run would create, and who can see it. The card is
            # plain text, as the question card shows it (`design_ops.design_card`, dm-163).
            notes=(
                "{{design_card}}\n\n"
                "Approve the design before the artifact is written? It is in design.md "
                "in the run directory. Then, {{delivery}}; delivery.md there says more. "
                "Answer proceed to build and deliver it that way, or reloop to have the "
                "plan redone."
            ),
        ))
        # ── the build loop, emit through done: the shared one (`build_loop`), with design's
        # builder prompt, report and delivery; the approval below joins it at its entry ──
        deliver, delivery_gate = design_delivery_nodes()
        wire_build_loop(
            graph,
            emit_prompt=DESIGN_EMIT_PROMPT,
            report=f"{OPS}:report_judged",
            deliver=deliver,
            delivery_gate=delivery_gate,
            acceptance="tests",
            defaults={name: knob.default for name, knob in self.declare().items()},
            values=self.values(),
        )

        graph.connect("prepare", "route_refine_design")
        graph.connect("route_refine_design", "build_code_graph", condition="proceed")
        # The explorer maps the code first, so the sizer starts from it.
        graph.connect("build_code_graph", "await_code_graph")
        graph.connect("await_code_graph", "fork_explore")
        # No edge from explore_code to join_explore, as fork_qa's branches have none.
        graph.connect("fork_explore", "join_explore")
        graph.connect("join_explore", "record_graph_context")
        graph.connect("record_graph_context", "clear_sizing")
        graph.connect("clear_sizing", "fork_size")
        # No edge from size_change to join_size, for the same reason.
        graph.connect("fork_size", "join_size")
        graph.connect("join_size", "presize_scale")
        graph.connect("presize_scale", "research_director")
        graph.connect("route_refine_design", "design_doc", condition="light")
        graph.connect("research_director", "record_findings")
        graph.connect("record_findings", "gate_research")
        graph.connect("gate_research", "research_director", condition="reloop")
        graph.add(Node(
            "classify_scale", "op", call=f"{OPS}:classify_scale",
            reads=("research-plan.json",),
            produces=("research_scope", "research_scope_reason"),
            notes="classify the change's scale from the research footprint",
        ))
        graph.connect("gate_research", "classify_scale", condition="proceed")
        # A lean research whose footprint reaches further goes once more at full scope.
        graph.add(Node(
            "widen_research", "gate", evaluator=f"{OPS}:widen_research",
            reads=("research-plan.json", "research/"),
            # The lean round's plan and notes move to research-lean/, so the full round
            # writes them afresh.
            writes=("research-review.txt", "research-lean/", "research-plan.json", "research/"),
            produces=("research_scope", "research_scope_reason", "research_review",
                      "research_widenings_used", "research_widened"),
            max_iterations=1, on_exhausted="continue",
            notes="send a lean research back once at full scope when its footprint shows "
                  "cross-cutting impact; otherwise proceed",
        ))
        graph.connect("classify_scale", "widen_research")
        graph.connect("widen_research", "research_director", condition="reloop")
        graph.connect("widen_research", "pitfalls_researcher", condition="proceed")
        graph.connect("pitfalls_researcher", "gate_pitfalls")
        graph.connect("gate_pitfalls", "pitfalls_researcher", condition="reloop")
        graph.connect("gate_pitfalls", "route_strategy", condition="proceed")
        graph.connect("route_strategy", "strategy_director", condition="proceed")
        graph.connect("route_strategy", "synthesize_strategy", condition="scoped")
        graph.connect("strategy_director", "synthesize_strategy")
        graph.connect("synthesize_strategy", "design_doc")
        graph.connect("design_doc", "check_design_claims")
        graph.connect("check_design_claims", "gate_design_review")
        graph.connect("gate_design_review", "design_doc", condition="reloop")
        graph.connect("gate_design_review", "gate_strategy", condition="proceed")
        graph.connect("gate_strategy", "classify_reloop", condition="reloop")
        graph.connect("classify_reloop", "scope_reloop")
        graph.connect("scope_reloop", "synthesize_strategy", condition="approach")
        graph.connect("scope_reloop", "design_doc", condition="document")
        # The approval joins the build loop where every send-back to the builder does
        # (`build_loop.ENTRY`, pick_corrections).
        graph.connect("gate_strategy", build_loop.ENTRY, condition="proceed")
        return graph

    def invariants(self) -> tuple[Any, ...]:
        return ()


def main(argv: list[str] | None = None) -> int:
    """``python -m refactory_dsh.design --name <n> --brief <text> --check <cmd>``.

    The walker's main. Its run flags are `refactory ceo`'s (`run_flags`, dm-134): the same
    spelling and the same knobs, so a run started either way is configured the same.
    """
    import argparse
    import json
    import sys

    from refactory_dsh import run_flags
    from refactory_dsh.run_preparation import ACKNOWLEDGE_HELP, RESUME_HELP

    parser = argparse.ArgumentParser(
        prog="python -m refactory_dsh.design",
        description="Design, emit and check a software artifact from a brief.",
    )
    parser.add_argument("--brief", required=False, default="", help="what to build")
    parser.add_argument("--fast", action="store_true", help="use the inspectable design_fast graph with focused QA")
    run_flags.add_arguments(parser)
    parser.add_argument("--resume", default="", metavar="RUN_DIR", help=RESUME_HELP)
    parser.add_argument("--acknowledge-failure", action="store_true", help=ACKNOWLEDGE_HELP)
    args = parser.parse_args(argv)
    if args.acknowledge_failure and not args.resume:
        parser.error("--acknowledge-failure goes with --resume: it acknowledges the boundary a run stopped at")

    from refactory_dsh.model import DshModelClient, ModelChoiceError, require_model_choice
    from refactory_dsh.paths import project_root
    from refactory_dsh.workers import agent_roles, claude_code_preflight

    if args.resume:
        problem = run_flags.resume_refusal(parser, args)
        if problem:
            parser.error(problem)
        workdir = Path(args.resume)
        try:
            client = require_model_choice(DshModelClient(project=None), interactive=sys.stdin.isatty())
        except ModelChoiceError as exc:  # dm-258
            print(f"refactory: {exc}", file=sys.stderr)
            return 1
        from refactory_dsh.fast import DesignFastMode
        from refactory_dsh.run_preparation import resume_walked

        try:
            mode_class, run = resume_walked(workdir, "design", (DesignMode, DesignFastMode), model=client,
                                            acknowledge_failure=args.acknowledge_failure,
                                            resource_limits=run_flags.resource_limits(args))
        except Exception as exc:
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
            return 2
        if run.gate_stop:
            from refactory_dsh.run_preparation import print_gate_stop
            print_gate_stop(run.gate_stop, workdir, graph=mode_class().build())
            return 2
        print(json.dumps({
            "resumed": str(workdir), "exit_ok": run.exit_ok, "error": run.error,
            "facts": {key: value for key, value in run.facts.items() if key in
                      ("name", "files", "artifact", "check", "validation")},
        }, indent=2, default=str))
        if not run.exit_ok:
            try:
                node = mode_class().graph().nodes.get(str(run.error or "").split(":", 1)[0])
                if node is not None and node.kind == "gate" and node.gate_kind == "user":
                    from refactory_dsh.design_ops import design_review_status
                    drs = design_review_status(run.facts or {})
                    if drs:
                        print(drs, file=sys.stderr)
            except Exception:
                pass
        return 0 if run.exit_ok else 2

    if not args.name:
        parser.error("--name is required when not resuming")
    if not args.brief:
        parser.error("--brief is required when not resuming")
    mode_id = "default_pack/design_fast" if args.fast else "default_pack/design"
    problem = run_flags.refusal(args, mode_id, runtime=run_flags.WALKER, label="--fast" if args.fast else "design")
    if problem:
        parser.error(problem)

    from refactory_dsh.create import parse_verdicts
    from refactory_dsh.fast import DesignFastMode
    from refactory_dsh.interactive import with_knobs

    mode = DesignFastMode() if args.fast else DesignMode()
    # The run's settings travel as the knobs `refactory ceo` gives the spine, not as a task.
    knobs = run_flags.knobs(args, mode_id, brief=args.brief, name=args.name)
    try:
        mode.load_state_dict(with_knobs(mode.state_dict(), knobs))
        verdicts = parse_verdicts(args.verdict)
        resource_limits = run_flags.resource_limits(args)
    except ValueError as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 2
    workdir = Path(args.workdir or f".factory/design/{args.name}")
    mode_name = mode_id.split("/", 1)[1]

    try:
        client = require_model_choice(DshModelClient(project=project_root(), **run_flags.model_options(args)),
                                      interactive=sys.stdin.isatty())
    except ModelChoiceError as exc:  # dm-258
        print(f"refactory: {exc}", file=sys.stderr)
        return 1
    try:
        # A Claude Code too old for a node's model would fail at its first call.
        claude_code_preflight(client, roles=agent_roles(mode.state_dict()),
                              pins=mode.claude_code_versions())
    except ValueError as exc:
        print(f"refactory: {exc}", file=sys.stderr)
        return 1
    from refactory_dsh.run_ownership import ownership

    try:
        with ownership(workdir):
            # Run preparation.
            from refactory_dsh.run_preparation import prepare_run, walker_context
            from refactory_dsh import steering

            prepare_run(
                mode.state_dict(), workdir,
                invocation_name=f"default_pack-{mode_name}",
                mode_id=mode_id,
                intent=args.brief,
                transform=lambda workflow, stage_dir=None: steering.for_run(
                    workflow, stage_dir or workdir, omit_steering=getattr(args, "omit_steering", False)),
                runtime="walker",
                command="python -m refactory_dsh.design",
                resume_command=f"python -m refactory_dsh.design --resume {workdir}",
                fast=args.fast,
                worker_backend=client.route().get("worker_backend", "") if callable(getattr(client, "route", None)) else "",
                project=project_root(),
                knobs=knobs,
                model_context=walker_context(client),
                omit_steering=getattr(args, 'omit_steering', False),
            )

            # Persist up-front verdicts as run-scoped ledger entries.
            ledger = steering.Ledger(workdir)
            for gate, value in verdicts.items():
                ledger.verdict(gate, value, approval=True)

            if not args.fast:
                # A gate answered up front shows nobody delivery.md, so the plan is said here (#350).
                from refactory_dsh import delivery

                values = mode.values()
                knob_values = {name: values[name] for name in ("name", "brief", "target", "base", "refine", "worktree",
                                                               "pr", "repo_owner", "repo_visibility")}
                (delivery.announce if "gate_strategy" in verdicts else delivery.forget)(knob_values, workdir)

            result = mode.run(workdir, model=client, task={}, resource_limits=resource_limits, enable_recovery=True)
    except Exception as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 2
    if result.gate_stop:
        from refactory_dsh.run_preparation import print_gate_stop
        print_gate_stop(result.gate_stop, workdir, graph=mode.build())
        return 2
    if result.halted:
        print(json.dumps({"halted": True, "error": result.error}), file=sys.stderr)
        return 2
    if not result.exit_ok:
        print(json.dumps({"error": result.error}), file=sys.stderr)
        # dm-127: show design review status when stopped at a user gate.
        try:
            node = mode.graph().nodes.get(str(result.error or "").split(":", 1)[0])
            if node is not None and node.kind == "gate" and node.gate_kind == "user":
                from refactory_dsh.design_ops import design_review_status
                drs = design_review_status(result.facts or {})
                if drs:
                    print(drs, file=sys.stderr)
        except Exception:
            pass
        return 2
    print(json.dumps({
        "artifact": str(result.facts.get("artifact")),
        "branch": result.facts.get("branch"),
        "pull_request": result.facts.get("pull_request"),
        "delivery": result.facts.get("delivery_result"),
        "files": result.facts.get("files", []),
        "check": result.facts.get("check"),
        "iterations": result.iterations,
    }, indent=2, default=str))
    return 0


if __name__ == "__main__":  # pragma: no cover - the entry point
    raise SystemExit(main())
