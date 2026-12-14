"""Shared front-end wiring for create and design modes.

Both modes share the same research → strategy → design → approval shape,
differing only in the prompts and the routing between the shared steps.
``wire_front_end`` adds the shared nodes and their internal edges;
the mode adds its own routing nodes and wires them to the hooks this
function leaves.

Modelled after ``build_loop.wire_build_loop``: one function, parameterised
at the seams, called by each mode's ``build()``.
"""

from __future__ import annotations

from refactory_dsh.nn import Graph, Node

# ── entry and hook points ──────────────────────────────────────────────────
#: The first node of the shared front end. The mode connects its prepare
#: chain here.  ``prepare_research`` pre-reads source files into the prompt;
#: then ``research_director`` answers from that content.
RESEARCH = "prepare_research"

#: The agent node that answers the research questions.
RESEARCH_AGENT = "research_director"

#: The perspectives step. When perspectives are on, the mode wires its
#: routing here; when off, it goes directly to STRATEGY.
PERSPECTIVES = "write_perspectives"

#: The strategy compilation. Always single-shot: strategy_plan is set by
#: either record_perspectives (perspectives on) or skip_perspectives (off).
STRATEGY = "synthesize_strategy"

#: The design step (create's short design node). The mode wires STRATEGY →
#: (its routing) → DESIGN_STEP.
DESIGN_STEP = "design"

#: The approval gate. The mode wires APPROVAL "proceed" → build_loop.ENTRY.
APPROVAL = "gate_strategy"

def wire_front_end(
    graph: Graph,
    *,
    # ── research ──
    research_prompt: str,
    research_reads: tuple[str, ...],
    research_writes: tuple[str, ...] = ("research-plan.json",),
    research_source_reads: tuple[str, ...] = (),
    # ── perspectives (fan-out before strategy) ──
    perspectives_prompt: str = "",
    perspectives_reads: tuple[str, ...] = (),
    perspectives_writes: tuple[str, ...] = ("strategy/", "strategy-plan.json"),
    # ── strategy ──
    strategy_prompt: str,
    strategy_reads: tuple[str, ...],
    strategy_writes: tuple[str, ...] = ("strategy.json",),
    # ── design ──
    design_prompt: str,
    design_reads: tuple[str, ...],
    design_writes: tuple[str, ...] = ("design.md",),
    design_produces: tuple[str, ...] = ("design",),
    # ── design review ──
    check_claims_call: str,
    check_claims_reads: tuple[str, ...] = ("design.md",),
    check_claims_produces: tuple[str, ...] = ("claims_check", "claims_check_feedback"),
    design_review_evaluator: str,
    design_review_reads: tuple[str, ...],
    design_review_writes: tuple[str, ...] = ("reviews/design-review-feedback.txt",),
    design_review_produces: tuple[str, ...],
    design_review_knobs: tuple[str, ...] = ("design_review_attempts",),
    # ── reloop routing ──
    reloop_scopes: tuple,
    scope_evaluator: str,
    scope_writes: tuple[str, ...] = (),
    scope_produces: tuple[str, ...] = (),
    # ── approval gate ──
    gate_notes: str,
    gate_reads: tuple[str, ...],
    gate_ask: str = "",
) -> None:
    """Add the shared front-end nodes and their internal edges to *graph*.

    The seams, where a mode that researches and designs differs:

    - *perspectives_prompt*: ``write_perspectives``'s prompt template (empty
      skips the node entirely).
    - *research_prompt*: the ``research_director``'s prompt template.
    - *strategy_prompt*: ``synthesize_strategy``'s prompt template (always
      single-shot: strategy_plan is set before it runs).
    - *design_prompt*: the ``design`` step's prompt template.
    - *check_claims_call*: the ``check_design_claims`` op's call.
    - *design_review_evaluator*: ``gate_design_review``'s evaluator.
    - *reloop_scopes*: the scopes ``classify_reloop`` classifies into.
    - *scope_evaluator*: ``scope_reloop``'s evaluator.
    - *gate_notes*: ``gate_strategy``'s notes (the approval card text).

    The caller wires:

    - its prepare chain to `RESEARCH`;
    - ``gate_research`` "proceed" to its routing → `PERSPECTIVES` or
      `STRATEGY` (perspectives on or off);
    - ``record_perspectives`` to its next target (the mode's plan router
      or directly to `STRATEGY`);
    - `STRATEGY` to `DESIGN_STEP` (possibly through a strategy review);
    - ``gate_design_review`` "reloop" to its target;
    - ``scope_reloop`` "document" and "approach" to their targets;
    - `APPROVAL` "proceed" to ``build_loop.ENTRY``.
    """
    from refactory_dsh.design_ops import reloop_classifier_prompt

    # ── research chain ──
    graph.add(Node(
        RESEARCH, "op",
        call="refactory_dsh.create_ops:prepare_research",
        reads=research_source_reads,
        produces=("source_context",),
        notes="pre-read source files into the prompt to prevent tool-call file reads",
    ))
    graph.add(Node(
        RESEARCH_AGENT, "agent",
        prompt_template=research_prompt,
        reads=research_reads,
        writes=research_writes,
        produces=("research",),
        notes="answer each research question directly, writing compact findings to files",
    ))
    graph.add(Node(
        "record_findings", "op", call="refactory_dsh.create_ops:record_findings",
        reads=("research-plan.json", "research/"),
        writes=("research/",),
        produces=("findings_recorded", "research_content"),
        notes="write each direction's finding and set research_content fact",
    ))
    graph.add(Node(
        "gate_research", "gate",
        evaluator="refactory_dsh.design_ops:gate_design_research",
        reads=("research-plan.json",),
        writes=("research-review.txt",),
        produces=("research_review", "research_attempts_used", "research_advisory"),
        max_iterations=8,
        notes="reloop once only when there is no parseable plan; otherwise proceed, "
              "with what is off listed on the approval card",
    ))

    # ── perspectives (fan-out: each file written directly, no subagents) ──
    if perspectives_prompt:
        graph.add(Node(
            PERSPECTIVES, "agent",
            prompt_template=perspectives_prompt,
            reads=perspectives_reads,
            writes=perspectives_writes,
            notes="write each perspective file directly, then the perspective plan",
        ))
        graph.add(Node(
            "record_perspectives", "op",
            call="refactory_dsh.create_ops:record_perspectives",
            reads=("strategy-plan.json", "strategy/"),
            produces=("strategy_plan", "perspectives_content"),
            notes="set strategy_plan and perspectives_content facts from the written perspectives",
        ))

    # ── strategy (always single-shot: strategy_plan is set before entry) ──
    graph.add(Node(
        STRATEGY, "agent",
        prompt_template=strategy_prompt,
        reads=strategy_reads,
        writes=strategy_writes,
        produces=("strategy",),
        notes="compile the perspectives into one strategy (single-shot)",
    ))

    # ── design ──
    graph.add(Node(
        DESIGN_STEP, "agent",
        prompt_template=design_prompt,
        reads=design_reads,
        writes=design_writes,
        produces=design_produces,
        notes="plan the artifact before any code is written",
    ))

    # ── design review ──
    graph.add(Node(
        "check_design_claims", "op",
        call=check_claims_call,
        reads=check_claims_reads,
        produces=check_claims_produces,
        notes="check cited paths, quoted lines and identifiers",
    ))
    graph.add(Node(
        "gate_design_review", "gate",
        evaluator=design_review_evaluator,
        reads=design_review_reads,
        writes=design_review_writes,
        produces=design_review_produces,
        knobs=design_review_knobs,
        max_iterations=6,
        notes="reloop to design only for a missing or empty ## Changes; list "
              "everything else on the approval card; never fail the run",
    ))

    # ── reloop routing ──
    graph.add(Node(
        "classify_reloop", "agent",
        tool_policy="none",
        prompt_template=reloop_classifier_prompt("design", reloop_scopes),
        writes=("reloop-scope.json",),
        notes="classify the person's gate feedback",
    ))
    graph.add(Node(
        "scope_reloop", "gate",
        evaluator=scope_evaluator,
        reads=("reloop-scope.json",),
        writes=scope_writes,
        produces=scope_produces,
        max_iterations=4,
        notes="route the reloop to the right target",
    ))

    # ── approval gate ──
    graph.add(Node(
        APPROVAL, "gate", gate_kind="user",
        reads=gate_reads,
        max_iterations=4,
        notes=gate_notes,
        gate_ask=gate_ask,
    ))

    # ── shared edges ──
    graph.connect(RESEARCH, RESEARCH_AGENT)
    graph.connect(RESEARCH_AGENT, "record_findings")
    graph.connect("record_findings", "gate_research")
    graph.connect("gate_research", RESEARCH, condition="reloop")
    # gate_research "proceed": wired by the mode.

    # perspectives → record_perspectives (the mode wires record_perspectives
    # to its own target: route_plan in create, STRATEGY in design).
    if perspectives_prompt:
        graph.connect(PERSPECTIVES, "record_perspectives")

    graph.connect(DESIGN_STEP, "check_design_claims")
    graph.connect("check_design_claims", "gate_design_review")
    # gate_design_review "reloop": wired by the mode.
    graph.connect("gate_design_review", APPROVAL, condition="proceed")

    graph.connect(APPROVAL, "classify_reloop", condition="reloop")
    graph.connect("classify_reloop", "scope_reloop")
    graph.connect("scope_reloop", RESEARCH, condition="research")
    # scope_reloop "document" and "approach": wired by the mode.
    # APPROVAL "proceed": wired by the mode (→ build_loop.ENTRY).
