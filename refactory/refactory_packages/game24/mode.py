"""Game of 24 solve mode: one agent step, no tools.

The agent reads the puzzle and writes its expression to ``answer.txt``.
No tools are given, so the outer loop must add structure (e.g. a code
verifier step) to improve accuracy.
"""
from __future__ import annotations

from refactory_dsh import nn

TASK = "refactory_packages.game24.tasks:Game24Task"
OPS = "refactory_packages.game24.ops"


class Solve(nn.Mode):
    """Solve Game of 24 puzzles with a single agent step."""

    name = "solve"
    description = "solve Game of 24 puzzles: combine four numbers to make 24"

    @classmethod
    def declare(cls) -> dict[str, nn.Knob]:
        return {
            "instruction": nn.Knob(
                "Make 24 from these four numbers using + - * / and parentheses, "
                "each number exactly once. Write only the expression on the last "
                "line of answer.txt.",
                "str",
                description="the instruction given to the solver agent",
            ),
            "data_parallelism": nn.Knob(8, "int", lo=1, hi=64, frozen=True,
                                        description="concurrent items"),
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
            produces=("numbers_str",),
        ))
        graph.add(nn.Node(
            "solve", "agent",
            prompt_template=(
                "{{instruction}}\n\n"
                "The four numbers are: {{numbers_str}}"
            ),
            knobs=("instruction",),
            writes=("answer.txt",),
            produces=("answer",),
            role="solver",
            tool_policy="none",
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
