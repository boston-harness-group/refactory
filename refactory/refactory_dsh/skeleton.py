"""Build a package skeleton from structural operators.

The skeleton step sits between the design approval gate and the build loop.
When ``structure_via_operators`` is ON it reads the approved design, builds a
minimal seed graph (data node + one agent step, or just one step for
single_shot), then applies a sequence of validated operator calls to produce
the full graph structure.  The builder then fills only the step contents
(prompts, op functions, scorer, README) without touching the wiring.

The operator plan is a JSON list of edits, each passed through
``graph_op.attempt_op`` which calls ``Optimizer.attempt`` with full validation.
"""

from __future__ import annotations

import copy
import json
import logging
import re
from typing import Any

from refactory_dsh.graph_op import attempt_op
from refactory_dsh.nn import Graph, Node
from refactory_dsh.nn.mode import STATE_VERSION

log = logging.getLogger(__name__)

OPERATOR_PLAN_FILE = "operator-plan.json"
SKELETON_STATE_FILE = "skeleton-state.json"

SKELETON_AGENT_SCHEMA = {
    "type": "object",
    "properties": {
        "ops": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "op": {"type": "string"},
                },
                "required": ["op"],
            },
            "description": (
                "A sequence of structural operators to apply to the seed graph. "
                "Each entry is an edit dict with an 'op' key naming the operator "
                "(insert, loop, route, parallelize, fallback, map, etc.) and the "
                "operator's own fields."
            ),
        },
    },
    "required": ["ops"],
}

SKELETON_PROMPT = (
    "Read the approved design from `design.md` in the run directory.\n\n"
    "Your job: translate the design's graph structure into a sequence of "
    "validated structural operators. The runtime starts from a minimal seed "
    "(one agent step, or a data node + one agent step for task-bound modes) "
    "and applies your operators one at a time.\n\n"
    "Available operators and their fields:\n"
    "- `insert`: add a step. Fields: `after`, `kind` (agent/op), `text`, "
    "optionally `takes_over` (the step whose output the new step replaces).\n"
    "- `loop`: wrap a step with a judge gate. Fields: `step`, `judge` (agent), "
    "`text`.\n"
    "- `route`: add a routing judge. Fields: `after`, `judge` (agent), `text`, "
    "`to` (dict mapping branch names to targets or inline step specs).\n"
    "- `fallback`: add a fallback step. Fields: `step`, `kind` (agent/op), "
    "`text`.\n"
    "- `parallelize`: run steps in parallel. Fields: `steps` (list of step "
    "ids), `copies`.\n"
    "- `map`: apply a step to each item in a list. Fields: `after` (the step "
    "whose output contains the list), `over` (the fact or file naming the list), "
    "optionally `text` (what to do with one element) and `combine`.\n\n"
    "Rules:\n"
    "1. Each operator is validated by the outer loop. If one is refused, the "
    "builder hand-writes that part.\n"
    "2. Use `takes_over` on inserted steps so their output is read by the "
    "next step (avoids E-unread refusals).\n"
    "3. The seed's agent step is called `work`. Refer to it and to steps you "
    "insert by their ids.\n"
    "4. Order matters: later operators see the graph as modified by earlier "
    "ones.\n\n"
    "Output the `ops` array as JSON. Only structural operators — the builder "
    "fills in prompts, op functions, and scoring.\n\n"
    "{% if data_node_active %}The seed has a data node bound to task "
    "`{{task_ref}}` and one agent step `work`.{% else %}The seed has one "
    "agent step `work` (single-shot mode, no data node).{% endif %}\n"
)


def build_seed_state(
    *,
    task_ref: str = "",
    data_node: bool = False,
) -> dict[str, Any]:
    """Build the minimal seed state dict for the skeleton step.

    With a task_ref or data_node: ``data`` → ``work`` (agent).
    Without: just ``work`` (agent).
    """
    graph = Graph()

    if data_node or task_ref:
        graph.add(Node(
            "data", "data",
            subgraph_entry="work", subgraph_exit="work",
            task_ref=task_ref,
            writes=("current_item.json",),
            produces=("item_scores",),
        ))
        graph.add(Node(
            "work", "agent",
            prompt_template="Do the work on the current item.",
            reads=("current_item.json",),
            writes=("output.json",),
            produces=("result",),
        ))
        graph.add(Node("done", "op", call="loop_ops:write_best",
                        writes=("done.json",), produces=("done",)))
        graph.connect("data", "done")
    else:
        graph.add(Node(
            "work", "agent",
            prompt_template="Do the work.",
            writes=("output.json",),
            produces=("result",),
        ))

    knobs: dict[str, dict[str, Any]] = {}
    return {
        "version": STATE_VERSION,
        "graph": graph.to_state(),
        "knobs": knobs,
        "ports": [],
        "memory": [],
    }


def apply_operator_plan(
    seed_state: dict[str, Any],
    ops: list[dict[str, Any]],
    *,
    invariants: tuple = (),
    protected: tuple[str, ...] = (),
    graders: tuple[str, ...] = (),
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply a sequence of operators to a seed state.

    Returns ``(final_state, applied, refused)`` where *applied* is the list of
    edits that succeeded and *refused* is a list of ``{"edit": ..., "reasons": ...}``
    dicts for each operator that was refused.
    """
    state = copy.deepcopy(seed_state)
    applied: list[dict[str, Any]] = []
    refused: list[dict[str, Any]] = []

    for edit in ops:
        outcome = attempt_op(state, edit, invariants=invariants,
                             protected=protected, graders=graders)
        if isinstance(outcome, list):
            refused.append({"edit": edit, "reasons": outcome})
            log.info("skeleton: operator refused: %s — %s", edit.get("op"), outcome)
        else:
            state = outcome.state
            applied.append(edit)

    return state, applied, refused


def build_skeleton(ctx: Any) -> dict[str, Any]:
    """Op node: build the package skeleton from an operator plan.

    Reads ``operator-plan.json`` (written by the skeleton agent or by the plan
    step).  Creates a seed, applies each operator, writes the resulting state
    to ``skeleton-state.json`` and reports success/partial/failure.
    """
    workdir = ctx.workdir
    task_ref = str(ctx.facts.get("task_ref") or "")
    data_node_active = bool(ctx.knob("data_node", False) or task_ref)

    plan_path = workdir / OPERATOR_PLAN_FILE
    if not plan_path.exists():
        return {
            "skeleton_built": False,
            "skeleton_status": "no operator plan found",
        }

    raw = plan_path.read_text()
    raw = re.sub(r"^```(?:json)?\s*\n", "", raw.strip(), flags=re.MULTILINE)
    raw = re.sub(r"\n```\s*$", "", raw.strip(), flags=re.MULTILINE)
    try:
        plan = json.loads(raw)
    except (json.JSONDecodeError, OSError) as exc:
        return {
            "skeleton_built": False,
            "skeleton_status": f"operator plan is not valid JSON: {exc}",
        }

    if isinstance(plan, dict):
        ops = plan.get("ops", [])
    elif isinstance(plan, list):
        ops = plan
    else:
        return {
            "skeleton_built": False,
            "skeleton_status": f"operator plan must be a JSON object or array, got {type(plan).__name__}",
        }

    if not isinstance(ops, list) or not all(isinstance(e, dict) for e in ops):
        return {
            "skeleton_built": False,
            "skeleton_status": "operator plan 'ops' must be an array of objects",
        }

    if not ops:
        return {
            "skeleton_built": False,
            "skeleton_status": "operator plan is empty",
        }

    seed = build_seed_state(task_ref=task_ref, data_node=data_node_active)
    state, applied, refused = apply_operator_plan(seed, ops)

    result_path = workdir / SKELETON_STATE_FILE
    result_path.write_text(json.dumps(state, indent=2, default=str))

    n_applied = len(applied)
    n_refused = len(refused)
    if n_applied == 0:
        status = "all operators refused"
        built = False
    elif n_refused == 0:
        status = f"all {n_applied} operators applied"
        built = True
    else:
        status = f"{n_applied} applied, {n_refused} refused"
        built = True

    refused_summary = ""
    if refused:
        parts = []
        for r in refused:
            op = r["edit"].get("op", "?")
            reasons = "; ".join(r["reasons"][:2])
            parts.append(f"  {op}: {reasons}")
        refused_summary = "\n".join(parts)

    return {
        "skeleton_built": built,
        "skeleton_status": status,
        "skeleton_applied": n_applied,
        "skeleton_refused": n_refused,
        "skeleton_refused_detail": refused_summary,
    }


def route_skeleton(ctx: Any) -> str:
    """Gate evaluator: route to skeleton step or straight to the build loop."""
    if ctx.knob("structure_via_operators", False):
        return "skeleton"
    return "proceed"


SKELETON_BUILDER_ADDENDUM = (
    "{% if skeleton_built %}"
    "## Skeleton\n"
    "The package's graph structure was built from validated operators and is "
    "in `skeleton-state.json`. The wiring, node connections, and knob "
    "declarations are set. Fill ONLY the step contents:\n"
    "- Agent prompts (prompt_template for each agent step)\n"
    "- Op call functions (the Python functions each op step calls)\n"
    "- The scorer (Mode.score)\n"
    "- The README\n"
    "Do NOT change the graph wiring, edge placement, or structural layout.\n"
    "{% if skeleton_refused_detail %}"
    "Some operators were refused and need hand-writing:\n"
    "{{skeleton_refused_detail}}\n"
    "{% endif %}"
    "\n{% endif %}"
)
