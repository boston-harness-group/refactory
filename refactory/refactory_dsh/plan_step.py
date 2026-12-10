"""The front end's A/B switches (C49): one planning step or two, perspectives or none, and
a code spec behind the design. TEMPORARY.

Both front ends live in one graph, so every arm of the A/B runs at the same commit:

- ``plan_step``: ``split`` (today: ``synthesize_strategy`` writes strategy.json, then
  ``design`` writes design.md) or ``merged`` (one ``plan`` step writes both, in one
  session, from the same inputs);
- ``perspectives``: whether the strategy director's perspectives run before the plan;
- ``codespec``: whether the merged ``plan`` also writes a code-level spec behind the
  design (``codespec/``), the builder's head start. Only a merged plan writes one.

The code spec is the builder's head start, never a requirement: `check_codespec`
compares its files with the design's for the approval card and the builder, without a
model call or a send-back; ``apply_corrections`` corrects it with the design until the
builder starts; every check still runs on what the builder builds.

The defaults are today's front end, and its runs read, write and are told what they were
before: every prompt addition renders only with a spec (``{% if codespec == 'yes' %}``),
and the routers write nothing on today's path. What the control arm cannot avoid: the
routers' visits in its trace, the plan and router nodes in its lowered graph, and the
unrendered conditional text in its prompt templates.

Removal: once the A/B decides, keep the winning path, delete the losing nodes and these
routers and knobs, and connect the edges directly. `ROUTERS` names the router nodes to
delete; `plan_step_knobs` the knobs. With the spec gone too: `check_codespec`, the prompts'
``{% if codespec == 'yes' %}`` parts (create's `CODESPEC_TASK`, `CODESPEC_START`,
`CODESPEC_REVIEW` and `CODESPEC_BLIND`, the build loop's `CODESPEC_CORRECTIONS` and its
``codespec`` parameter) and the card's ``codespec_card`` line. The probe-instruction
finder (`steering.design_probe_steps`) looks through gates marked
`steering.ROUTER_MARK`: drop the mark with them.
"""

from __future__ import annotations

from typing import Any

from refactory_dsh.nn import Knob, Verdict

#: The run-directory folder a merged plan writes its code spec into, with the package
#: root's layout. Only the plan writes it, and only a merged run has it; the builder and
#: the corrections read it by path when the run has a spec, so today's front declares
#: and makes nothing new.
CODESPEC = "codespec/"

#: The spec's note of what the plan left open: not a package file, never copied in. With
#: the spec off it is the plan's only file there (`NO_CODESPEC`), as an agent writes every
#: output it declares.
CODESPEC_NOTES = "NOTES.md"
NO_CODESPEC = "No code spec in this run."

#: The router gates these switches add to create's front (and design's), to delete with
#: the knobs once the A/B decides: each routes ``proceed`` on today's path, so a person's
#: skip of the gate (which sends ``proceed`` on the spine) keeps today's front.
ROUTERS = ("route_perspectives", "route_plan", "route_design", "route_redesign")

#: What the plan step is told when the perspectives did not run (create's wording of
#: design's `design_ops.SCOPED_STRATEGY_PLAN`): their two useful parts become its job.
NO_PERSPECTIVES_PLAN = (
    "(no perspectives were written: plan directly from the research. Weigh at least two "
    "approaches yourself, including the simplest thing that could pass the check, and say "
    "what the check will not catch: close that gap in the plan, or set it aside with a "
    "reason)"
)


def plan_step_knobs() -> dict[str, Knob]:
    """The three switches, frozen (a search must not move them: they choose the front end,
    not a setting of it), each defaulting to today's front end. TEMPORARY (C49)."""
    return {
        "plan_step": Knob(
            "split", "enum", enum=("split", "merged"), frozen=True,
            description="TEMPORARY A/B switch (C49): `split` plans in two steps "
                        "(synthesize_strategy, then design); `merged` plans in one `plan` "
                        "step that writes strategy.json and design.md together",
        ),
        "perspectives": Knob(
            True, "bool", frozen=True,
            description="TEMPORARY A/B switch (C49): run the strategy director's perspectives "
                        "before the plan; off, the plan weighs the approaches itself",
        ),
        "codespec": Knob(
            False, "bool", frozen=True,
            description="TEMPORARY A/B switch (C49): a merged plan also writes a code-level "
                        "spec (codespec/) behind the design, the builder's starting point; "
                        "no effect with plan_step=split",
        ),
    }


#: The knob names, for a mode that inherits a front without these routers.
KNOBS = tuple(plan_step_knobs())


def merged(ctx: Any) -> bool:
    """Whether this run plans in one step (``plan_step=merged``)."""
    return str(ctx.knob("plan_step", "split") or "split") == "merged"


def route_perspectives(ctx: Any) -> Any:
    """Run the perspectives (``proceed``, today's path), or skip them (``skip``) as
    design's scoped change does (`design_ops.skip_perspectives`)."""
    from refactory_dsh.design_ops import skip_perspectives

    if bool(ctx.knob("perspectives", True)):
        return Verdict("proceed", "the perspectives run before the plan")
    skip_perspectives(ctx, NO_PERSPECTIVES_PLAN)
    return Verdict("skip", "perspectives off: the plan weighs the approaches itself")


def route_plan(ctx: Any) -> Any:
    """Plan in two steps (``proceed``: synthesize_strategy, today's path) or in one
    (``merged``: plan). A merged plan publishes ``codespec`` ("yes" with the switch on),
    which the plan's, the builder's, the corrections', the reviewers' and the verifier's
    prompts branch on.

    A send-back reaches the planning step through this router, which returns a verdict of
    its own: the reason travels in the facts the sending gate set before it sent back,
    which the plan's prompt shows (``design_review`` from the review,
    ``design_review_feedback`` from the design review, ``gate_strategy_feedback`` and
    ``gate_revision_instruction`` from the person's gate), as it reached the two steps."""
    if merged(ctx):
        ctx.set_fact("codespec", "yes" if bool(ctx.knob("codespec", False)) else "no")
        return Verdict("merged", "one plan step writes the strategy and the design")
    # Today's front sets nothing and writes nothing: its prompts render as before.
    return Verdict("proceed", "the strategy, then the design")


#: Where the merged plan writes its design, which `route_design` makes design.md once the
#: review has passed the strategy. design.md has one writer on each path the graph
#: declares (the static check cannot tell which path a knob takes), and the plan
#: revising its design never overwrites the copy the person last saw before review.
PLAN_DESIGN = "plan-design.md"


def route_plan_step(ctx: Any) -> Any:
    """Where a design sent back goes (``route_redesign``): today's ``design``
    (``proceed``), or the merged ``plan`` (``merged``), as the run's ``plan_step`` says."""
    if merged(ctx):
        return Verdict("merged", "the plan step writes the design")
    return Verdict("proceed", "the design step writes the design")


def route_design(ctx: Any) -> Any:
    """After the review: today's ``design`` writes design.md (``proceed``), or the merged
    plan's design (`PLAN_DESIGN`) becomes design.md (``merged``), for the design's checks
    and the person's gate; the plan's contract draft stays the draft."""
    if not merged(ctx):
        return Verdict("proceed", "the design step writes the design")
    text = ctx.read_text(PLAN_DESIGN)
    ctx.write_text("design.md", text)
    # The plan's contract draft, written beside its design, is the draft (on this path
    # as the design step's is on the other: each path has a writer).
    from refactory_dsh.package_contract import DRAFT
    if ctx.exists(DRAFT):
        ctx.write_text(DRAFT, ctx.read_text(DRAFT))
    return Verdict("merged", "the plan's design is the design")


def spec_files(ctx: Any) -> list[str]:
    """The package files the code spec drafts, relative to `CODESPEC`, sorted: every file
    under it but its notes, caches and hidden files."""
    root = ctx.path(CODESPEC.rstrip("/"))
    if not root.is_dir():
        return []
    found = []
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if (not path.is_file() or relative.as_posix() == CODESPEC_NOTES
                or any(part.startswith(".") or part == "__pycache__" for part in relative.parts)):
            continue
        found.append(relative.as_posix())
    return sorted(found)


def check_codespec(ctx: Any) -> dict[str, str]:
    """Compare the merged plan's code spec with its design, by the files each names.

    No model call, and never a send-back: the spec is the builder's head start, not a
    requirement. What differs, a file the design's ``## Changes`` names that the spec does
    not draft or the other way round, is one line on the approval card
    (``codespec_card``, under the spec's own line) and a note in the builder's prompt
    (``codespec_check``). Without a spec this run, both are empty.
    """
    from refactory_dsh import design_contract

    if str(ctx.facts.get("codespec") or "") != "yes":
        return {"codespec_card": "", "codespec_check": ""}
    drafted = spec_files(ctx)
    if not drafted:
        return {"codespec_card": "Code spec: none written; the builder starts from the design",
                "codespec_check": "the plan wrote no code spec: start from the design"}
    design = ctx.read_text(PLAN_DESIGN) if ctx.exists(PLAN_DESIGN) else ""
    named = [path.removeprefix("./") for path in design_contract.changed_paths(design)]
    differences = (
        [f"the design names `{path}`, which the spec does not draft"
         for path in dict.fromkeys(named) if path not in drafted]
        + [f"the spec drafts `{path}`, which the design's ## Changes does not name"
           for path in drafted if path not in named])
    head = (f"Code spec: {len(drafted)} file{'s' if len(drafted) != 1 else ''}, the "
            "builder's starting point; not reviewed (codespec/)")
    return {
        "codespec_card": "\n".join([head, *(f"- {line}" for line in differences)]),
        "codespec_check": ("\n".join(f"- {line}" for line in differences) if differences
                           else "the spec drafts every file the design names, and no other"),
    }
