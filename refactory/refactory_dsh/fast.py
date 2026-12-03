"""Small authoring graphs with sequential coding and focused review.

These are ordinary modes. Copy a state to customize research, QA or repair;
the runtime does not silently inject the full authoring graph.

Fast modes use the shared short front end (``front_end.wire_front_end_short``):
one focused research step, one merged strategy-and-design step, then the
approval gate, before the existing fast build and review.
"""

from __future__ import annotations

from dataclasses import replace

from refactory_dsh import delivery, plan_step, repo_change
from refactory_dsh.create_ops import MARKER_RULE, SEVERITY_RULE
from refactory_dsh.create import (BUILT_TOOL_REVIEW, BUILT_TOOL_RULES, HARNESS_RULES, REFERENCE_LINE,
                                  PACKAGE_RULES, PACKAGE_SELF_CHECK_FAST, PACKAGE_VIEW_NOTE,
                                  STRUCTURAL_OPS_GUIDANCE,
                                  CreateMode, DESIGN_LAYOUT, DESIGN_TASK, STRATEGY_TASK,
                                  create_delivery_nodes)
from refactory_dsh.create_ops import STRATEGY_SCHEMA
from refactory_dsh.skeleton import SKELETON_BUILDER_ADDENDUM, SKELETON_PROMPT
from refactory_dsh.design import TEST_REVIEW_RULES, TEST_RULES, DesignMode
from refactory_dsh.design_contract import prompt_contract
from refactory_dsh.edit import EditMode
from refactory_dsh.front_end import wire_front_end_short, APPROVAL, SHORT_RESEARCH, SHORT_DESIGN
from refactory_dsh.nn import Graph, Knob, Node

OPS = "refactory_dsh.fast_ops"

# ── short research prompt: focused on what the build needs ──

SHORT_RESEARCH_PACKAGE_PROMPT = (
    "Research what the builder needs to design this package. Be brief; ~1 page.\n\n"
    "Package name: {{name}}\nBrief: {{brief}}\n\n"
    "## What already exists\n{{survey}}\n\n"
    "## API\n{{api}}\n\n"
    "## Reference package\n{{reference}}\n\n"
    "## What this mode must take as input\n{{requires_input}}\n\n"
    "Focus on:\n"
    "1. The closest existing modes and the reference's structure.\n"
    "2. The brief's inputs and outputs.\n"
    "3. The success check.\n"
    "4. 3–5 pitfalls a correct design must account for, each with an id "
    "(PIT-001, PIT-002, …), a risk (high/medium/low) and a one-line prescription.\n\n"
    "Do not spawn subagents or research alternatives. Keep research under "
    "120 seconds. Read only the relevant project files, the API and the "
    "reference source.\n\n"
    "Write `research-plan.json` as one JSON array:\n"
    '[{"focus": "<what was investigated>", "slug": "<file-safe-name>", '
    '"finding": "<the answer>", "ids": ["FND-<slug>-1"]}]\n\n'
    "Each finding in `research/<slug>.md` is a heading `### FND-<slug>-<n> — <the finding>`.\n\n"
    "One to three directions. Then write `pitfalls.md` listing the pitfalls.\n"
)

SHORT_RESEARCH_ARTIFACT_PROMPT = (
    "Research what the builder needs to make this change. Be brief; ~1 page.\n\n"
    "Artifact name: {{name}}\nBrief: {{brief}}\n"
    "It is built in {{source}}; read only what the change needs there.\n"
    "Required runtime check, run from {{check_root}}: {{check}}\n\n"
    "Focus on:\n"
    "1. The target's structure: the files the change touches, their entry "
    "points, how the tests run.\n"
    "2. The brief's inputs and outputs.\n"
    "3. The success check.\n"
    "4. 3–5 pitfalls a correct design must account for, each with an id "
    "(PIT-001, PIT-002, …), a risk (high/medium/low) and a one-line prescription.\n\n"
    "Do not spawn subagents or research alternatives. Keep research under "
    "120 seconds. Read only the relevant source files.\n\n"
    "Write `research-plan.json` as one JSON array:\n"
    '[{"focus": "<what was investigated>", "slug": "<file-safe-name>", '
    '"finding": "<the answer>", "ids": ["FND-<slug>-1"]}]\n\n'
    "Each finding in `research/<slug>.md` is a heading `### FND-<slug>-<n> — <the finding>`.\n\n"
    "One to three directions. Then write `pitfalls.md` listing the pitfalls.\n"
)

# ── short design prompt: strategy + design.md in one step ──

SHORT_DESIGN_PACKAGE_PROMPT = (
    "Write the strategy and design for this package in one step.\n\n"
    "{{intent}}\n\n"
    "Package name: {{name}}\nBrief: {{brief}}\n\n"
    "## What already exists\n{{survey}}\n\n"
    "## What the research found\n{{research}}\n\n"
    "## Pitfalls\nRead `pitfalls.md` in the run directory and address each "
    "high-risk pitfall in the design.\n\n"
    "## What this mode must take as input\n{{requires_input}}\n\n"
    "## API\n{{api}}\n\n"
    "## Reference package\n{{reference}}\n\n"
    "## What the design checks found\n{{design_review_feedback}}\n\n"
    "## Approval gate feedback\n{{gate_strategy_feedback}}\n\n"
    "{{gate_revision_instruction}}\n\n"
    "## 1. The strategy: `strategy.json`\n"
    "Decide the approach: consider at least two, say why the one you chose wins, "
    "say what it will not do, name the existing mode it is closest to, and "
    "describe the graph you intend to write.\n\n"
    + STRATEGY_SCHEMA.replace("Write one JSON object and nothing else:",
                              "Write `strategy.json` as this JSON object, then `design.md`:", 1)
    + "\n## 2. The design: `design.md`\n"
    + DESIGN_TASK
    + DESIGN_LAYOUT
    + "\n## Claims check feedback\n{{claims_check_feedback}}\n\n"
    "Be brief. Return a short message naming the files you wrote."
)

SHORT_DESIGN_ARTIFACT_PROMPT = (
    "Write the strategy and design for this artifact in one step.\n\n"
    "Artifact name: {{name}}\nBrief: {{brief}}\n"
    "It is built in {{source}}.\n"
    "The check, run from {{check_root}}:\n    {{check}}\n\n"
    "## What the research found\n{{research}}\n\n"
    "## Pitfalls\nRead `pitfalls.md` in the run directory and address each "
    "high-risk pitfall in the design.\n\n"
    "## What the design checks found\n{{design_review_feedback}}\n\n"
    "## Strategy gate feedback\n{{gate_strategy_feedback}}\n\n"
    "{{gate_revision_instruction}}\n\n"
    "## 1. The strategy: `strategy.json`\n"
    "Decide the approach: consider at least two, say why the one you chose wins, "
    "say what it will not do. Write `strategy.json` as one JSON object with "
    "`chosen`, `why`, `will_not`, `nodes` (the files and changes), `edges` "
    "and `score`.\n\n"
    "## 2. The design: `design.md`\n"
    "Write the design document: every file the change adds or modifies, what "
    "each one does, the interfaces between them, and how the check exercises "
    "them. Be concrete — the next step writes the code from this document and "
    "the brief. For claims about existing code, use the subject-at-citation-quote "
    "form: `name()` at `path:42`: `def name(self):` — this form is mechanically "
    "checked.\n\n"
    + prompt_contract()
    + "\n## Claims check feedback\n{{claims_check_feedback}}\n\n"
    "Be brief. Return a short message naming the files you wrote."
)

#: Advice on the gate card for fast modes: a one-liner suggesting full create
#: for large repository changes.
FAST_GATE_ADVICE = (
    "For big repository changes, full create/design researches more deeply."
)

QA_PROMPT = (
    "Perform one focused QA review of the requested change. Brief: {{brief}}\n"
    "Artifact/package path: {{output_path}}\n"
    "Emitted or changed files to review: {{review_files}}\n"
    "Required check command and a summary of its runtime result (focused-check.json in "
    "the run directory holds all of it): {{focused_check}}\n"
    "Read those files and relevant existing checks; inspect other project source only "
    "when needed to understand a dependency or finding. Use the supplied runtime result "
    "as evidence for the check already executed. Run any additional checks the brief "
    "requires that this result does not cover. Check the requested behavior "
    "and obvious regressions; do not delegate or launch research, other reviewers, an optimizer or "
    "a full model evaluation. Honor checks explicitly requested in the brief, and state "
    "any that could not run. Do not modify the implementation during QA. Do not inspect "
    "framework internals, delivery receipts or prior acceptance histories to discover "
    "this stage's output contract; it is specified below.\n"
    "Write focused-qa.json with exactly this shape: "
    '{"status":"pass" or "fail", "checks":[{"name":"...", "command":"... or source inspection", '
    '"status":"pass" or "fail" or "not_run", "evidence":"actual output or specific source finding"}], '
    '"findings":["unresolved defects"], "not_run":["checks outside this focused scope"]}. '
    "`status` is `fail` only when a core finding or a required check fails. "
    "At least one substantive check is required. A required check not run is a failure. "
    "Structural admission, runtime validation and this review are different evidence. "
    "After writing focused-qa.json, return a short completion message. The runtime "
    "reads that file, applies the repair bound and advances the graph; do not run "
    "the gate, generate extra reports or repeat completed checks for handoff."
)

#: What design_fast's QA is told about the change it reviews: in a worktree, the branch's
#: diff, and the command that runs a check in the worktree's own environment.
ARTIFACT_QA = ("\nThe change: {{change}}\n"
               "test-guardedness.json in the run directory, when there is one, says which new "
               "tests fail without the change.\n")


def _qa_nodes(graph: Graph, *, artifact: bool, design: bool = False, package: bool = False) -> None:
    """The focused check, one focused QA and its gate. ``package``: the check is the
    package check (`fast_ops._package_focused_check`), so the node reads the smoke's knobs,
    writes its receipts and names the QA's project view; QA is told how to run the
    package from it."""
    from refactory_dsh.build_loop import PACKAGE_CHECK_KNOBS, PACKAGE_CHECK_WRITES

    graph.add(Node(
        "focused_check", "op", call=f"{OPS}:focused_check", role="validation" if artifact else "ceo",
        resource_role="final_validation",
        knobs=("check", "check_timeout_s", "check_attempt_cap")
              + (PACKAGE_CHECK_KNOBS if package else ()),
        reads=("emit.txt",) + (() if artifact else ("authoring-evidence.json", "smoke.json")),
        writes=("focused-check.json", "focused-source.json", "authoring-evidence.json", "check-record.json",
                "test-guardedness.json", "timeout-output.txt")
               + (("check.txt", *repo_change.CHECK_WRITES) if artifact else ())
               + (PACKAGE_CHECK_WRITES if package else ()),
        produces=("focused_check", "output_path", "review_files", "validation",
                  "runtime_evidence",
                  "base_unavailable",
                  "check_failures_history",
                  "check_blocker_history",
                  "convergence_extras_used",
                  "convergence_granted")
                 + (repo_change.CHECK_PRODUCES if artifact else ())
                 + (("package_view",) if package else ()),
        notes=("run the package check on the attempt: its structure, its smoke and its "
               "empty-input run" if package else
               "run the explicitly requested bounded check; no implicit full evaluation"),
    ))
    from refactory_dsh.authoring_evidence import REVIEW_CONTEXT, QA_DIRECTOR_FAST_REVIEW_CONTEXT, AUDIT_INSTRUCTIONS

    # Build focused_qa prompt: add {{review_instructions}} and repo_questions schema
    # only for design modes (design=True). create_fast/edit_fast never produce the fact.
    qa_prompt = QA_PROMPT
    if design:
        # Insert repo_questions into JSON schema description
        qa_prompt = qa_prompt.replace(
            '"not_run":["checks outside this focused scope"]}',
            '"not_run":["checks outside this focused scope"], '
            '"repo_questions":[{"function":"<exactly as listed under Changed functions, '
            'e.g. pkg/mod.py::Class.method>", "duplicates":"...", '
            '"callers":"...", "shared_state":"..."}]}',
        )
    from refactory_dsh.delta_review import delta_reviewer_prompt
    full_qa_prompt = (
        qa_prompt + "\nEach entry in `findings` is a BLOCKING finding. " + SEVERITY_RULE + " " + MARKER_RULE
        + " A check of something non-core that fails ends its name with `[non-core]`.\n"
        + (TEST_REVIEW_RULES if design else "")
        + (ARTIFACT_QA if artifact else "")
        + (PACKAGE_VIEW_NOTE + BUILT_TOOL_REVIEW if package else "")
        + ("{{review_instructions}}\nChanged functions:\n{{changed_functions}}\n\n"
           if design else "")
        + (REVIEW_CONTEXT if design else QA_DIRECTOR_FAST_REVIEW_CONTEXT)
    )
    focused_qa_prompt = delta_reviewer_prompt(full_qa_prompt, "focused-qa.json") + AUDIT_INSTRUCTIONS

    # Not test-guardedness.json: only a worktree run writes it, and a declared input must
    # exist before the worker is dispatched, so a worktree-off run would stop here (dm-152).
    # ARTIFACT_QA points to it when it is there.
    focused_qa_reads = (
        ("brief.json", "focused-check.json", "authoring-evidence.json")
        + (("changed-functions.json",) if design else ())
    )

    graph.add(Node(
        "focused_qa", "agent", role="code_reviewer",
        prompt_template=focused_qa_prompt,
        resource_role="final_validation",
        reads=focused_qa_reads,
        writes=("focused-qa.json", "intent-audit.json"),
        produces=("focused_qa",), notes="one light focused QA stage; no reviewer fan-out",
    ))

    gate_qa_reads = (
        ("focused-qa.json", "focused-check.json", "focused-source.json",
         "authoring-evidence.json", "intent-audit.json")
        + (("changed-functions.json", "reviews/verification.md", "emit.txt", "verifier-response.md")
           if design else ())
    )
    from refactory_dsh.delta_review import FACTS as _DELTA_FACTS
    from refactory_dsh.repair_budget import OPEN_FINDINGS_FACT, ROUNDS_USED_FACT
    gate_qa_produces = ("repair_feedback", "repairs_used", "check_repairs_used",
                        "review_repairs_used", "qa_passed", "finish_rounds",
                        OPEN_FINDINGS_FACT, ROUNDS_USED_FACT,
                        *_DELTA_FACTS)
    gate_qa_writes = (
        ("fast-report.json", "repair.txt",
         "site-revert-results.json", "correction-audit.json",
         "reviews/finding-sources.json", "reviews/follow-ups.json", "reviews/follow-ups.md")
        + (("reviews/verification-unresolved.md",) if design else ())
    )

    graph.add(Node(
        "gate_qa", "gate", evaluator=f"{OPS}:gate_qa",
        resource_role="final_validation",
        knobs=("repair_attempts", "check_attempt_cap") + (("fix_rounds",) if design else ()),
        reads=gate_qa_reads,
        writes=gate_qa_writes,
        produces=gate_qa_produces + ("check_failures_history", "check_blocker_history",
                                     "convergence_extras_used", "convergence_granted"),
        max_iterations=13 if design else 12,
        notes="repair only within the shared bound; unresolved findings are failure",
    ))

    if design or package:
        # The check is decided before the review: a failing check goes back to the builder
        # without spending a QA session on it.
        graph.add(Node(
            "gate_check", "gate",
            evaluator=f"{OPS}:gate_check",
            resource_role="final_validation",
            reads=("focused-check.json", "check.txt", "check-record.json"),
            writes=("fast-report.json", "repair.txt"),
            produces=("repair_feedback", "repairs_used", "check_repairs_used",
                      "convergence_extras_used", "convergence_granted", "finish_rounds",
                      OPEN_FINDINGS_FACT, ROUNDS_USED_FACT),
            knobs=("repair_attempts", "check_attempt_cap") + (("fix_rounds",) if design else ()),
            max_iterations=12,
            notes="route check failures and guardedness blocks; verifier handled in gate_qa",
        ))
        graph.connect("focused_check", "gate_check")
        graph.connect("gate_check", "emit", condition="reloop")
    if design:
        from refactory_dsh.verification import VERIFIER_PROMPT, VERIFIER_TIMEOUT_S
        from refactory_dsh.build_loop import VERIFIER_ADVISORY_NOTE
        graph.add(Node(
            "verifier", "agent",
            prompt_template=VERIFIER_PROMPT + VERIFIER_ADVISORY_NOTE,
            timeout_s=VERIFIER_TIMEOUT_S,
            reads=("brief.json", "changes.diff"),
            writes=("reviews/verification.md",),
            produces=("verification",),
            role="code_reviewer",
            resource_role="final_validation",
            notes="design-blind verification: apply the evidence log's methods "
                  "to the brief, diff and repo",
        ))
        graph.add(Node("fork_qa", "fork",
                       targets=("focused_qa", "verifier"),
                       optional_targets=("verifier",),
                       notes="focused QA and verifier in parallel"))
        graph.add(Node("join_qa", "join",
                       sources=("focused_qa",),
                       notes="wait for focused QA (verifier is optional)"))
        graph.connect("gate_check", "fork_qa", condition="proceed")
        graph.connect("fork_qa", "join_qa")
        graph.connect("verifier", "join_qa")
        graph.connect("join_qa", "gate_qa")
        graph.connect("gate_qa", "emit", condition="reloop")
    elif package:
        graph.connect("gate_check", "focused_qa", condition="proceed")
        graph.connect("focused_qa", "gate_qa")
        graph.connect("gate_qa", "emit", condition="reloop")
    else:
        graph.connect("focused_check", "focused_qa")
        graph.connect("focused_qa", "gate_qa")
        graph.connect("gate_qa", "emit", condition="reloop")


class CreateFastMode(CreateMode):
    """Short research → short design → approval gate, then the fast build: a workspace
    builder, the package check as its focused check, one focused QA, and create's install.
    The short front end (``wire_front_end_short``) replaces the old standalone strategist."""

    name = "create_fast"
    description = "create a small package with short research and design, then one coder and QA agent"

    @classmethod
    def declare(cls) -> dict[str, Knob]:
        knobs = super().declare()
        # create's research and review knobs, and the full build loop's, which design_fast
        # does not declare either.  design_review_attempts stays: the short front
        # end's gate_design_review uses it (advisory only at 0).
        for name in ("design_attempts", "check_attempts", "review_attempts",
                     "fix_rounds", "judge_rereads", "self_check_fixups", "self_check_timeout_s",
                     "builder_timeout_s", *plan_step.KNOBS):
            knobs.pop(name, None)
        knobs.update({
            "repair_attempts": Knob(2, "int", lo=0, hi=10, description="base repair limit; extra rounds up to 4 are granted while making progress"),
            "check": Knob("", "str", description="explicit focused check command in the emitted package; empty means not requested"),
            "check_timeout_s": Knob(60, "int", lo=1, hi=600, description="inactivity limit for the explicit focused check (seconds of no output); the shared backstop is the absolute wall cap"),
            "check_attempt_cap": Knob(8, "int", lo=0, description="hard cap on total check attempts including convergence grants; 0 or a value at or below repair_attempts disables the extension"),
            "refusal_attempts": Knob(3, "int", lo=1, hi=10, frozen=True, description="consecutive refused emissions before the run stops"),
        })
        return knobs

    def build(self) -> Graph:
        full = super().build()
        graph = Graph()
        graph.add(replace(full.nodes["prepare"], call=f"{OPS}:prepare_package",
                          resource_role="work",
                          writes=(*full.nodes["prepare"].writes, "repair.txt"),
                          produces=(*full.nodes["prepare"].produces, "repair_feedback", "repairs_used")))
        graph.add(replace(full.nodes["survey"], call=f"{OPS}:survey_package", resource_role="work",
                          writes=("survey.json",),
                          notes="record only the explicitly requested reference; fast mode does not research other packages"))

        from refactory_dsh.build_loop import ACCEPTANCE_BASELINE
        from refactory_dsh.create_ops import API_FILE, REFERENCE_FILE

        wire_front_end_short(
            graph,
            research_prompt=SHORT_RESEARCH_PACKAGE_PROMPT,
            research_reads=("brief.json", "survey.json", API_FILE, REFERENCE_FILE),
            research_writes=("research-plan.json", "pitfalls.md"),
            design_prompt=SHORT_DESIGN_PACKAGE_PROMPT,
            design_reads=("brief.json", "survey.json", "research-plan.json", "pitfalls.md",
                          "reviews/design-review-feedback.txt", API_FILE, REFERENCE_FILE),
            check_claims_call=f"refactory_dsh.create_ops:check_package_claims",
            design_review_evaluator=f"refactory_dsh.create_ops:gate_package_design_review",
            design_review_reads=("design.md", "brief.json", "research/"),
            design_review_produces=(
                "design_review_feedback", "design_review_attempts_used",
                "design_review_rewrites", "design_review_findings",
                "pitfall_coverage", "finding_coverage",
                "design_review_status", "design_card",
                "design_review_advisory", "design_review_blocking",
                "gate_strategy_feedback", "reloop_scope",
                "reloop_scope_reason", "gate_revision_instruction",
                "finish_gate"),
            gate_notes=(
                "{{design_card}}\n\n"
                "Approve the design before the package is built? The coder writes "
                "it from design.md. Answer proceed to build; reloop to revise. "
                + FAST_GATE_ADVICE
            ),
            gate_reads=("design.md", "brief.json"),
        )

        from refactory_dsh.build_loop import (BUILDER_TIMEOUT_S, BUILDER_WORKSPACE, WORKSPACE_INTRO_FAST,
                                              WORKSPACE_STOP)
        graph.add(Node(
            "emit", "agent", role="builder", resource_role="work",
            prompt_template=(
                "Current stage: write the package in your workspace.\n"
                + self.intent + "\nPackage name: {{name}}\nBrief: {{brief}}\n"
                "## The design\nRead the approved design from `design.md` in the run directory.\n\n"
                "Class of work: {{class_of_work}}\nInputs: {{requires_input}}\n"
                "API: {{api}}\nSelected reference: {{survey}}\nReference source: {{reference}}\n"
                "Inspect `reference.md` only to resolve a concrete missing dependency; "
                "don't search other checkouts.\n\n"
                "Last check: {{validation}}\nRepair findings: {{repair_feedback}}\n"
                "Implement the smallest complete reusable package that satisfies the brief. "
                "Use the supplied API and reference source directly. Do not search for "
                "other packages, read framework internals, delivery receipts or prior "
                "acceptance histories. Preserve Task bindings, feedable inputs and required "
                "artifact invariants. "
                "The package check and one focused QA stage follow.\n\n"
                + HARNESS_RULES
                + PACKAGE_RULES
                + BUILT_TOOL_RULES
                + STRUCTURAL_OPS_GUIDANCE
                + SKELETON_BUILDER_ADDENDUM
                + WORKSPACE_INTRO_FAST
                + PACKAGE_SELF_CHECK_FAST
                + WORKSPACE_STOP
            ), reads=("brief.json", "design.md", "survey.json", "repair.txt", "check-record.json",
                      "api.md", "reference.md"),
            writes=(repo_change.EMIT_FILE,), produces=("emit",),
            knobs=("structure_via_operators",),
            feedback_keys=("repair_feedback",),
            workspace=dict(BUILDER_WORKSPACE),
            timeout_s=BUILDER_TIMEOUT_S,
            notes="write the package in a clone of the last attempt; its diff is the emission",
        ))
        graph.add(repo_change.materialise_node(
            call=f"{OPS}:materialise_artifact", resource_role="work",
            knobs=("refusal_attempts",),
        ))
        graph.add(Node(
            "gate_emit", "gate", evaluator=f"{OPS}:gate_emit", resource_role="work",
            knobs=("repair_attempts",), writes=("fast-report.json", "repair.txt"),
            produces=("repair_feedback", "repairs_used", "empty_emission_fingerprint"), max_iterations=4,
            notes="send an emission materialise could not apply back to emit, within the repair bound",
        ))
        _qa_nodes(graph, artifact=True, package=True)
        graph.add(Node(
            "report", "op", call=f"{OPS}:report_package", resource_role="final_validation",
            reads=("focused-qa.json", "focused-check.json"), writes=("create.json", "fast-report.json"),
            produces=("created",), notes="report only observed checks and the actual repair limit",
        ))
        install, install_gate = create_delivery_nodes()
        graph.add(install)
        graph.add(install_gate)
        graph.add(Node("done", "op", call="refactory_dsh.design_ops:noop",
                       notes="terminal node after the package is installed"))
        # ── skeleton step (behind structure_via_operators knob) ──
        if self.values().get("structure_via_operators"):
            from refactory_dsh.skeleton import OPERATOR_PLAN_FILE, SKELETON_STATE_FILE
            from refactory_dsh import steering
            SKELETON = "refactory_dsh.skeleton"
            graph.add(Node(
                "route_skeleton", "gate",
                evaluator=f"{SKELETON}:route_skeleton",
                knobs=("structure_via_operators",),
                max_iterations=2,
                notes=(steering.ROUTER_MARK + " route to skeleton builder or straight "
                       "to emit based on structure_via_operators"),
            ))
            graph.add(Node(
                "plan_skeleton", "agent",
                prompt_template=SKELETON_PROMPT,
                reads=("brief.json", "design.md"),
                writes=(OPERATOR_PLAN_FILE,),
                produces=("operator_plan",),
                tool_policy="none",
                notes="translate the brief into a sequence of structural operators",
            ))
            graph.add(Node(
                "apply_skeleton", "op",
                call=f"{SKELETON}:build_skeleton",
                reads=(OPERATOR_PLAN_FILE,),
                writes=(SKELETON_STATE_FILE,),
                produces=("skeleton_built", "skeleton_status", "skeleton_applied",
                          "skeleton_refused", "skeleton_refused_detail",
                          "skeleton_ops_summary"),
                notes="apply the operator plan to a minimal seed and produce the skeleton state",
            ))
            emit = graph.nodes["emit"]
            graph.nodes["emit"] = replace(emit,
                                          knobs=emit.knobs + ("structure_via_operators",),
                                          reads=emit.reads + (SKELETON_STATE_FILE,))

        # ── edges ──
        graph.connect("survey", SHORT_RESEARCH)
        if self.values().get("structure_via_operators"):
            graph.connect(APPROVAL, "route_skeleton", condition="proceed")
            graph.connect("route_skeleton", "emit", condition="proceed")
            graph.connect("route_skeleton", "plan_skeleton", condition="skeleton")
            graph.connect("plan_skeleton", "apply_skeleton")
            graph.connect("apply_skeleton", "emit")
        else:
            graph.connect(APPROVAL, "emit", condition="proceed")
            emit = graph.nodes["emit"]
            graph.nodes["emit"] = replace(emit, knobs=emit.knobs + ("structure_via_operators",))
        for source, target in (("prepare", "survey"), ("emit", "materialise"),
                               ("materialise", "gate_emit"), ("report", "install"),
                               ("install", "install_gate")):
            graph.connect(source, target)
        graph.connect("gate_emit", "focused_check", condition="proceed")
        graph.connect("gate_emit", "emit", condition="reloop")
        graph.connect("gate_qa", "report", condition="proceed")
        graph.connect("install_gate", "done", condition="proceed")
        graph.connect("install_gate", "emit", condition="reloop")
        return graph


class EditFastMode(CreateFastMode):
    """edit_fast: a small package revision directly — no research, no design, just the
    coder, the package check, one focused QA, and create's install."""
    name = "edit_fast"
    description = "make a small package revision directly with one coder, focused QA and regression validation"
    intent = EditMode.intent

    @classmethod
    def declare(cls) -> dict[str, Knob]:
        knobs = super().declare()
        knobs.pop("design_review_attempts", None)
        knobs.pop("structure_via_operators", None)
        return knobs

    def build(self) -> Graph:
        full = CreateMode().build()
        graph = Graph()
        graph.add(replace(full.nodes["prepare"], call=f"{OPS}:prepare_package",
                          resource_role="work",
                          writes=(*full.nodes["prepare"].writes, "repair.txt"),
                          produces=(*full.nodes["prepare"].produces, "repair_feedback", "repairs_used")))
        graph.add(replace(full.nodes["survey"], call=f"{OPS}:survey_package", resource_role="work",
                          writes=("survey.json",),
                          notes="record only the explicitly requested reference; fast mode does not research other packages"))
        from refactory_dsh.build_loop import (BUILDER_TIMEOUT_S, BUILDER_WORKSPACE, WORKSPACE_INTRO_FAST,
                                              WORKSPACE_STOP)
        graph.add(Node(
            "emit", "agent", role="builder", resource_role="work",
            prompt_template=(
                "Current stage: write the package in your workspace.\n"
                + self.intent + "\nPackage name: {{name}}\nBrief: {{brief}}\n"
                "Class of work: {{class_of_work}}\nInputs: {{requires_input}}\n"
                "API: {{api}}\nSelected reference: {{survey}}\nReference source: {{reference}}\n"
                "Inspect `reference.md` only to resolve a concrete missing dependency; "
                "don't search other checkouts.\n\n"
                "Last check: {{validation}}\nRepair findings: {{repair_feedback}}\n"
                "Implement the smallest complete reusable package that satisfies the brief. "
                "Use the supplied API and reference source directly. Do not search for "
                "other packages, read framework internals, delivery receipts or prior "
                "acceptance histories. Preserve Task bindings, feedable inputs and required "
                "artifact invariants. "
                "The package check and one focused QA stage follow.\n\n"
                + HARNESS_RULES
                + PACKAGE_RULES
                + BUILT_TOOL_RULES
                + SKELETON_BUILDER_ADDENDUM
                + WORKSPACE_INTRO_FAST
                + PACKAGE_SELF_CHECK_FAST
                + WORKSPACE_STOP
            ), reads=("brief.json", "survey.json", "repair.txt", "check-record.json", "api.md",
                      "reference.md"),
            writes=(repo_change.EMIT_FILE,), produces=("emit",),
            feedback_keys=("repair_feedback",),
            workspace=dict(BUILDER_WORKSPACE),
            timeout_s=BUILDER_TIMEOUT_S,
            notes="write the package in a clone of the last attempt; its diff is the emission",
        ))
        graph.add(repo_change.materialise_node(
            call=f"{OPS}:materialise_artifact", resource_role="work",
            knobs=("refusal_attempts",),
        ))
        graph.add(Node(
            "gate_emit", "gate", evaluator=f"{OPS}:gate_emit", resource_role="work",
            knobs=("repair_attempts",), writes=("fast-report.json", "repair.txt"),
            produces=("repair_feedback", "repairs_used", "empty_emission_fingerprint"), max_iterations=4,
            notes="send an emission materialise could not apply back to emit, within the repair bound",
        ))
        _qa_nodes(graph, artifact=True, package=True)
        graph.add(Node(
            "report", "op", call=f"{OPS}:report_package", resource_role="final_validation",
            reads=("focused-qa.json", "focused-check.json"), writes=("create.json", "fast-report.json"),
            produces=("created",), notes="report only observed checks and the actual repair limit",
        ))
        install, install_gate = create_delivery_nodes()
        graph.add(install)
        graph.add(install_gate)
        graph.add(Node("done", "op", call="refactory_dsh.design_ops:noop",
                       notes="terminal node after the package is installed"))
        emit = graph.nodes["emit"]
        graph.connect("survey", "emit")
        for source, target in (("prepare", "survey"), ("emit", "materialise"),
                               ("materialise", "gate_emit"), ("report", "install"),
                               ("install", "install_gate")):
            graph.connect(source, target)
        graph.connect("gate_emit", "focused_check", condition="proceed")
        graph.connect("gate_emit", "emit", condition="reloop")
        graph.connect("gate_qa", "report", condition="proceed")
        graph.connect("install_gate", "done", condition="proceed")
        graph.connect("install_gate", "emit", condition="reloop")
        return graph


class DesignFastMode(DesignMode):
    name = "design_fast"
    description = "build a small artifact with one sequential strategist, coder and QA agent"

    @classmethod
    def declare(cls) -> dict[str, Knob]:
        knobs = super().declare()
        knobs.pop("check_attempts")
        knobs.pop("review_attempts")
        # design_review_attempts stays: the short front end's gate uses it.
        knobs.pop("judge_rereads")  # design's judges; design_fast has a focused QA instead
        knobs.pop("self_check_fixups")

        knobs.pop("self_check_timeout_s")
        # design_fast builds no code graph.
        knobs.pop("code_graph")
        knobs.pop("code_graph_timeout_s")
        knobs.pop("code_graph_max_files")
        knobs.pop("code_graph_wait_s")
        # design_fast's builder has no timeout retry: its verifier also has none,
        # its runs are shorter and cheaper than design's, and leaving it alone keeps
        # the candidate id stable.
        knobs.pop("builder_timeout_s")
        # It works where design works (`repo_change`), but delivers nothing: a pull request
        # is opened only behind an approval gate that names it (#350), and fast mode has
        # none. Its work stays on the run's branch.
        for name in delivery.knobs():
            knobs.pop(name)
        knobs["repair_attempts"] = Knob(2, "int", lo=0, hi=10, description=(
            "base repair limit; extra rounds up to 4 are granted while making progress"))
        knobs["check_attempt_cap"] = Knob(8, "int", lo=0, description=(
            "hard cap on total check attempts including convergence grants; "
            "0 or a value at or below repair_attempts disables the extension"))
        knobs["refusal_attempts"] = Knob(3, "int", lo=1, hi=10, frozen=True, description=(
            "consecutive refused emissions before the run stops"))
        knobs["source_project"] = Knob("", "str", description=(
            "an existing directory copied into the artifact directory before the change is applied, "
            "instead of a worktree; it takes no target, base or setup"))
        return knobs

    def build(self) -> Graph:
        graph = Graph()
        graph.add(Node(
            "prepare", "op", call=f"{OPS}:prepare_artifact", resource_role="work",
            knobs=("name", "brief", "check", "source_project", *repo_change.knob_names(clone_option=False)),
            writes=("brief.json", "source-manifest.json", "repair.txt", "research-review.txt", "check.txt",
                    "reviews/design-review-feedback.txt",
                    "check-record.json", "feedback-initial.json"),
            produces=("name", "brief", "check", "check_probe_warning", "validation",
                      "research_review", "research_scope",
                      "research_scope_reason", "qa_gate",
                      "overwatch_review", "design_review_feedback", "design_review_findings",
                      "design_review_status", "claims_check_feedback",
                      "gate_strategy_feedback", "gate_revision_instruction",
                      "deliverable_kind", "review_instructions", "verification_methods",
                      "stub_warning", "requirements_and_corrections",
                      "target_is_refactory", "probe_import_extra",
                      "source_project", "source_files", "repair_feedback", "repairs_used",
                      *repo_change.produces()),
            notes="read the artifact brief, and say where the run works",
        ))

        wire_front_end_short(
            graph,
            research_prompt=SHORT_RESEARCH_ARTIFACT_PROMPT,
            research_reads=("brief.json", "source-manifest.json"),
            research_writes=("research-plan.json", "pitfalls.md"),
            design_prompt=SHORT_DESIGN_ARTIFACT_PROMPT,
            design_reads=("brief.json", "source-manifest.json", "research-plan.json", "pitfalls.md",
                          "reviews/design-review-feedback.txt"),
            check_claims_call="refactory_dsh.design_claims:check_design_claims",
            design_review_evaluator=f"refactory_dsh.design_ops:gate_design_review",
            design_review_reads=("design.md", "brief.json", "research/"),
            design_review_produces=(
                "design_review_feedback", "design_review_attempts_used",
                "design_review_rewrites", "design_review_findings",
                "pitfall_coverage", "finding_coverage",
                "design_review_status", "design_card",
                "design_review_advisory", "design_review_blocking",
                "gate_strategy_feedback", "reloop_scope",
                "reloop_scope_reason", "gate_revision_instruction",
                "finish_gate"),
            gate_notes=(
                "{{design_card}}\n\n"
                "Approve the design before the artifact is written? "
                "Answer proceed to build; reloop to revise. "
                + FAST_GATE_ADVICE
            ),
            gate_reads=("design.md",),
        )

        from refactory_dsh.build_loop import BUILDER_TIMEOUT_S, BUILDER_WORKSPACE, WORKSPACE_BRIEFING_FAST
        from refactory_dsh.create_ops import VERIFIER_RESPONSE_FILE
        graph.add(Node(
            "emit", "agent", role="builder", resource_role="work",
            prompt_template=(
                "Current stage: make the change in your workspace.\n"
                "Build artifact {{name}}. Brief: {{brief}}\n"
                "## The design\nRead the approved design from `design.md` in the run directory.\n\n"
                "Required check: {{check}}\n"
                "Repair feedback: {{repair_feedback}}\n"
                "Implement the smallest complete change. Read the relevant project files to make "
                "the change. Do not read framework internals, worker receipts, graph configuration "
                "or prior acceptance histories. Do not launch an optimizer.\n"
                + WORKSPACE_BRIEFING_FAST
                + "\n## Writing tests\n" + TEST_RULES
                + "The runtime runs the requested check and one focused QA review next. Preserve all "
                "requested behavior. Do not invoke downstream graph operations yourself. When the "
                "repair feedback names verifier findings, answer each in your final message: the "
                "finding, then fixed, or rebutted: <reason> <file:line>. The final message is saved "
                f"as {VERIFIER_RESPONSE_FILE}.\n"
            ), reads=("brief.json", "design.md", "source-manifest.json", "repair.txt", "check-record.json"),
            writes=(repo_change.EMIT_FILE, VERIFIER_RESPONSE_FILE), produces=("emit",),
            feedback_keys=("repair_feedback",),
            workspace=dict(BUILDER_WORKSPACE),
            timeout_s=BUILDER_TIMEOUT_S,
            notes="make the change in a clone of the last attempt; its diff is the emission",
        ))
        graph.add(repo_change.materialise_node(
            call=f"{OPS}:materialise_artifact", resource_role="work",
            reads=("emit.txt", "source-manifest.json"),
            writes=("changes.diff", "changed-functions.json"),
            produces=("artifact", "files", "commit", "change", "emission_refused",
                      "changed_functions", "consecutive_refusals",
                      "empty_emission_fingerprint"),
            knobs=("refusal_attempts",),
            notes="commit the emitted files on the run's branch, or write the artifact directory: "
                  "a copy of source_project, when there is one",
        ))
        graph.add(Node(
            "gate_emit", "gate", evaluator=f"{OPS}:gate_emit", resource_role="work",
            knobs=("repair_attempts",), writes=("fast-report.json", "repair.txt"),
            produces=("repair_feedback", "repairs_used", "empty_emission_fingerprint"), max_iterations=4,
            notes="send an emission materialise could not apply back to emit, within the repair bound",
        ))
        _qa_nodes(graph, artifact=True, design=True)
        graph.add(Node(
            "report", "op", call=f"{OPS}:report_artifact", resource_role="final_validation",
            reads=("focused-qa.json", "focused-check.json"), writes=("design.json", "fast-report.json"),
            produces=("designed",), notes="report only observed checks and the actual repair limit",
        ))
        graph.connect("prepare", SHORT_RESEARCH)
        # wire_front_end_short wired: short_research → short_design →
        # check_design_claims → gate_design_review → gate_strategy,
        # gate_strategy → short_design (reloop).
        graph.connect(APPROVAL, "emit", condition="proceed")
        graph.connect("emit", "materialise")
        graph.connect("materialise", "gate_emit")
        graph.connect("gate_emit", "focused_check", condition="proceed")
        graph.connect("gate_emit", "emit", condition="reloop")
        graph.connect("gate_qa", "report", condition="proceed")
        return graph
