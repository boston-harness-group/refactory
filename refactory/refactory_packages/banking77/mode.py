"""Banking77 route mode: classify a support message into one of 12 intents.

One agent step, no tools.  The baseline instruction is deliberately naive
(label names only, no definitions or examples), so the outer loop has room
to improve it.
"""
from __future__ import annotations

from refactory_dsh import nn

from .tasks import INTENTS

TASK = "refactory_packages.banking77.tasks:Banking77Task"
OPS = "refactory_packages.banking77.ops"

_BASELINE_INSTRUCTION = (
    "Classify this bank customer message into one of these intents: "
    + ", ".join(INTENTS)
    + ". Reply with only the intent label."
)


class Route(nn.Mode):
    """Route bank-customer messages to the right intent."""

    name = "route"
    description = "classify bank customer messages into one of 12 confusable intents"

    @classmethod
    def declare(cls) -> dict[str, nn.Knob]:
        return {
            "instruction": nn.Knob(
                _BASELINE_INSTRUCTION,
                "str",
                description="the instruction given to the classifier agent",
            ),
            "data_parallelism": nn.Knob(
                8, "int", lo=1, hi=64, frozen=True,
                description="concurrent items",
            ),
        }

    def build(self) -> nn.Graph:
        graph = nn.Graph()
        graph.add(nn.Node(
            "data", "data", subgraph_entry="prepare", subgraph_exit="solve",
            task_ref=TASK, writes=("current_item.json",),
            produces=("item_scores",),
            parallelism_knob="data_parallelism", knobs=("data_parallelism",),
        ))
        graph.add(nn.Node(
            "prepare", "op", call=f"{OPS}:prepare",
            reads=("current_item.json",),
            produces=("customer_message",),
        ))
        graph.add(nn.Node(
            "solve", "agent",
            prompt_template=(
                "{{instruction}}\n\n"
                "Customer message: {{customer_message}}"
            ),
            knobs=("instruction",),
            writes=("answer.txt",),
            produces=("answer",),
            tool_policy="none",
            role="solver",
        ))
        graph.add(nn.Node(
            "finish", "op", call=f"{OPS}:done",
            writes=("done.json",), produces=("done",),
        ))
        graph.connect("prepare", "solve")
        graph.connect("data", "finish")
        return graph

    def score(self, run: nn.RunResult) -> float:
        scores = [entry["score"] for entry in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0
