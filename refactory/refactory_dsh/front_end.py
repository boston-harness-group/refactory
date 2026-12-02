"""Shared front-end wiring for create and design modes.

Both modes share the same research → strategy → design → approval shape,
differing only in the prompts and the routing between the shared steps.
``wire_front_end`` adds the shared nodes and their internal edges;
the mode adds its own routing nodes and wires them to the hooks this
function leaves.

``wire_front_end_short`` is the lean variant for fast modes: one research
step (no subagents, no perspectives, no research gate), one merged
strategy-and-design step, then the same approval gate.

Modelled after ``build_loop.wire_build_loop``: one function, parameterised
at the seams, called by each mode's ``build()``.
"""

from __future__ import annotations

from refactory_dsh.nn import Graph, Node

# ── entry and hook points ──────────────────────────────────────────────────
#: The first node of the shared front end. The mode connects its prepare
#: chain here.
RESEARCH = "research_director"

#: The strategy step. The mode wires gate_research "proceed" → (its
#: routing) → STRATEGY.
STRATEGY = "synthesize_strategy"

#: The design step (create's short design node). The mode wires STRATEGY →
#: (its routing) → DESIGN_STEP.
DESIGN_STEP = "design"

#: The approval gate. The mode wires APPROVAL "proceed" → build_loop.ENTRY.
APPROVAL = "gate_strategy"

# ── short front end's node ids ──
#: The short research step, used by fast modes.
SHORT_RESEARCH = "short_research"

#: The short design step (strategy + design.md in one), used by fast modes.
SHORT_DESIGN = "short_design"

#: The op that adopts the short design's strategy inputs into brief.json.
ADOPT_INPUTS = "adopt_design_inputs"


def wire_front_end(
    graph: Graph,
    *,
    # ── research ──
    research_prompt: str,
    research_reads: tuple[str, ...],
    research_writes: tuple[str, ...] = ("research-plan.json",),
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
) -> None:
    """Add the shared front-end nodes and their internal edges to *graph*.

    The seams, where a mode that researches and designs differs:

    - *research_prompt*: the ``research_director``'s prompt template.
    - *strategy_prompt*: ``synthesize_strategy``'s prompt template.
    - *design_prompt*: the ``design`` step's prompt template.
    - *check_claims_call*: the ``check_design_claims`` op's call.
    - *design_review_evaluator*: ``gate_design_review``'s evaluator.
    - *reloop_scopes*: the scopes ``classify_reloop`` classifies into.
    - *scope_evaluator*: ``scope_reloop``'s evaluator.
    - *gate_notes*: ``gate_strategy``'s notes (the approval card text).

    The caller wires:

    - its prepare chain to `RESEARCH`;
    - ``gate_research`` "proceed" to its routing → `STRATEGY`;
    - `STRATEGY` to `DESIGN_STEP` (possibly through a strategy review);
    - ``gate_design_review`` "reloop" to its target;
    - ``scope_reloop`` "document" and "approach" to their targets;
    - `APPROVAL` "proceed" to ``build_loop.ENTRY``.
    """
    from refactory_dsh.design_ops import reloop_classifier_prompt

    # ── research chain ──
    graph.add(Node(
        RESEARCH, "agent",
        prompt_template=research_prompt,
        reads=research_reads,
        writes=research_writes,
        produces=("research",),
        notes="choose the research directions and have a subagent answer each one",
    ))
    graph.add(Node(
        "record_findings", "op", call="refactory_dsh.create_ops:record_findings",
        reads=("research-plan.json",),
        writes=("research/",),
        produces=("findings_recorded",),
        notes="write each direction's finding where the reviews will look for it",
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

    # ── strategy ──
    graph.add(Node(
        STRATEGY, "agent",
        prompt_template=strategy_prompt,
        reads=strategy_reads,
        writes=strategy_writes,
        produces=("strategy",),
        notes="spawn perspectives if needed, then compile them into one strategy",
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
    ))

    # ── shared edges ──
    graph.connect(RESEARCH, "record_findings")
    graph.connect("record_findings", "gate_research")
    graph.connect("gate_research", RESEARCH, condition="reloop")
    # gate_research "proceed": wired by the mode.

    graph.connect(DESIGN_STEP, "check_design_claims")
    graph.connect("check_design_claims", "gate_design_review")
    # gate_design_review "reloop": wired by the mode.
    graph.connect("gate_design_review", APPROVAL, condition="proceed")

    graph.connect(APPROVAL, "classify_reloop", condition="reloop")
    graph.connect("classify_reloop", "scope_reloop")
    graph.connect("scope_reloop", RESEARCH, condition="research")
    # scope_reloop "document" and "approach": wired by the mode.
    # APPROVAL "proceed": wired by the mode (→ build_loop.ENTRY).


def wire_front_end_short(
    graph: Graph,
    *,
    # ── short research ──
    research_prompt: str,
    research_reads: tuple[str, ...],
    research_writes: tuple[str, ...] = ("research-plan.json",),
    # ── short design (strategy + design.md in one) ──
    design_prompt: str,
    design_reads: tuple[str, ...],
    design_writes: tuple[str, ...] = ("strategy.json", "design.md"),
    # ── design review ──
    check_claims_call: str,
    check_claims_reads: tuple[str, ...] = ("design.md",),
    check_claims_produces: tuple[str, ...] = ("claims_check", "claims_check_feedback"),
    design_review_evaluator: str,
    design_review_reads: tuple[str, ...],
    design_review_writes: tuple[str, ...] = ("reviews/design-review-feedback.txt",),
    design_review_produces: tuple[str, ...],
    # ── approval gate ──
    gate_notes: str,
    gate_reads: tuple[str, ...],
) -> None:
    """Add the short front-end nodes for fast modes: short research, a merged
    strategy-and-design step, the design review, and the approval gate.

    No subagents, no perspectives step, no research gate, no reloop routing.
    The approval gate's reloop goes straight back to ``SHORT_DESIGN``.

    The caller wires:

    - its prepare chain to `SHORT_RESEARCH`;
    - `APPROVAL` "proceed" to the fast build (emit).
    """

    # ── short research ──
    graph.add(Node(
        SHORT_RESEARCH, "agent",
        prompt_template=research_prompt,
        reads=research_reads,
        writes=(*research_writes, "research/"),
        produces=("research",),
        notes="one focused research step: target structure, pitfalls and success "
              "check; no subagents, no perspectives",
    ))

    # ── short design (strategy + design.md) ──
    graph.add(Node(
        SHORT_DESIGN, "agent",
        prompt_template=design_prompt,
        reads=design_reads,
        writes=design_writes,
        produces=("strategy", "design"),
        notes="write the strategy and design.md from the research, in one step",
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
        knobs=("design_review_attempts",),
        max_iterations=6,
        notes="reloop to design only for a missing or empty ## Changes; list "
              "everything else on the approval card; never fail the run",
    ))

    # ── adopt inputs from the short design's strategy.json ──
    graph.add(Node(
        ADOPT_INPUTS, "op",
        call="refactory_dsh.fast_ops:adopt_design_inputs",
        reads=("strategy.json", "brief.json"),
        writes=("brief.json",),
        produces=("requires_input",),
        notes="adopt the strategy's declared inputs and samples into brief.json",
    ))

    # ── approval gate ──
    graph.add(Node(
        APPROVAL, "gate", gate_kind="user",
        reads=gate_reads,
        max_iterations=4,
        notes=gate_notes,
    ))

    # ── edges ──
    graph.connect(SHORT_RESEARCH, SHORT_DESIGN)
    graph.connect(SHORT_DESIGN, "check_design_claims")
    graph.connect("check_design_claims", "gate_design_review")
    graph.connect("gate_design_review", SHORT_DESIGN, condition="reloop")
    graph.connect("gate_design_review", ADOPT_INPUTS, condition="proceed")
    graph.connect(ADOPT_INPUTS, APPROVAL)
    graph.connect(APPROVAL, SHORT_DESIGN, condition="reloop")
    # APPROVAL "proceed": wired by the mode (→ emit).
