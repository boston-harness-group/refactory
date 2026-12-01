"""Discovery-math modes: one per task, each a data node over a sealed-script step.

The graph is ``data -> construct -> finish``: the data node iterates the
single-item dataset, the construct step runs the candidate program (a knob),
and finish publishes the score.
"""
from __future__ import annotations

from refactory_dsh import nn
from refactory_dsh.snippet import RUN

OPS = "refactory_packages.discovery_math.ops"
_TASKS = "refactory_packages.discovery_math.tasks"


def _build_graph(task_ref: str, starting_program: str) -> tuple[dict[str, nn.Knob], nn.Graph]:
    knobs = {
        "program": nn.Knob(
            starting_program, "str", required=True,
            description="the candidate Python program (defines main(inp) "
                        "and writes construction.json)",
        ),
    }
    graph = nn.Graph()
    graph.add(nn.Node(
        "data", "data", subgraph_entry="construct", subgraph_exit="construct",
        task_ref=task_ref, writes=("current_item.json",), produces=("item_scores",),
    ))
    graph.add(nn.Node(
        "construct", "op", call=RUN, sealed_script=True,
        code=starting_program,
        knobs=("program",),
        field_bindings=(("code", "program"),),
        reads=("current_item.json",),
        writes=("construction.json",),
        produces=("summary",),
    ))
    graph.add(nn.Node(
        "finish", "op", call=f"{OPS}:finish",
        writes=("result.json",), produces=("score",),
    ))
    graph.connect("data", "finish")
    return knobs, graph


class CirclePackingProgram(nn.Mode):
    """Run a candidate program that constructs a circle packing."""

    name = "circle_packing"
    description = "sealed-script candidate for circle packing (26 circles in [0,1]^2)"

    @classmethod
    def declare(cls) -> dict[str, nn.Knob]:
        from .tasks import CIRCLE_PACKING_PROGRAM
        knobs, _ = _build_graph(f"{_TASKS}:CirclePackingTask",
                                CIRCLE_PACKING_PROGRAM)
        return knobs

    def build(self) -> nn.Graph:
        from .tasks import CIRCLE_PACKING_PROGRAM
        _, graph = _build_graph(f"{_TASKS}:CirclePackingTask",
                                CIRCLE_PACKING_PROGRAM)
        return graph

    def score(self, run: nn.RunResult) -> float:
        scores = [entry["score"] for entry in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0


class HeilbronnProgram(nn.Mode):
    """Run a candidate program that constructs a Heilbronn point set."""

    name = "heilbronn"
    description = "sealed-script candidate for Heilbronn (13 points, convex)"

    @classmethod
    def declare(cls) -> dict[str, nn.Knob]:
        from .tasks import HEILBRONN_PROGRAM
        knobs, _ = _build_graph(f"{_TASKS}:HeilbronnTask",
                                HEILBRONN_PROGRAM)
        return knobs

    def build(self) -> nn.Graph:
        from .tasks import HEILBRONN_PROGRAM
        _, graph = _build_graph(f"{_TASKS}:HeilbronnTask",
                                HEILBRONN_PROGRAM)
        return graph

    def score(self, run: nn.RunResult) -> float:
        scores = [entry["score"] for entry in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0


class C2Program(nn.Mode):
    """Run a candidate program that constructs a C2 function sample."""

    name = "c2"
    description = "sealed-script candidate for C2 (second autocorrelation inequality)"

    @classmethod
    def declare(cls) -> dict[str, nn.Knob]:
        from .tasks import C2_PROGRAM
        knobs, _ = _build_graph(f"{_TASKS}:C2Task", C2_PROGRAM)
        return knobs

    def build(self) -> nn.Graph:
        from .tasks import C2_PROGRAM
        _, graph = _build_graph(f"{_TASKS}:C2Task", C2_PROGRAM)
        return graph

    def score(self, run: nn.RunResult) -> float:
        scores = [entry["score"] for entry in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0
