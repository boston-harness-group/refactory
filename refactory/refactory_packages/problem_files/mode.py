"""The mode of a pack generated from a problem file: a ``program`` code knob and its graph.

The graph is discovery-math's shape (``data -> ... -> finish``): the data node iterates
the problem's items, one per part (`task.ProblemTask`), and on each:

- ``place`` writes the ``program`` knob as program.py, next to the problem's FILES;
- for a ``score`` problem, ``run`` runs its ``main()`` sealed and writes what it returned
  (`ops.run`); an ``evaluate`` problem's grader runs the program itself, so its graph
  has no ``run`` step;

and the Task grades what the pass left. The knob's default is the problem file's SEED
(or the stub, `problem_file.STUB`), and its description is the brief every Swarm agent
reads (the problem's BRIEF and its artifact contract). The run's score is the mean of its
items' scores: on one part, that part's one score.

A generated mode subclasses ``ProblemMode`` with the problem's values as class
attributes (`generate`); ``build`` reads only those, so it is pure.
"""

from __future__ import annotations

from typing import ClassVar

from refactory_dsh import nn

OPS = "refactory_packages.problem_files.ops"


def program_graph(task_ref: str, *, runs_main: bool, files: tuple[str, ...] = ()) -> nn.Graph:
    """The graph (see the module docstring) over the Task ``task_ref``: ``run`` when
    ``runs_main``; ``files``, the problem's FILES, laid in by the data node and read by
    ``run``."""
    graph = nn.Graph()
    last = "run" if runs_main else "place"
    graph.add(nn.Node(
        "data", "data", subgraph_entry="place", subgraph_exit=last, task_ref=task_ref,
        writes=("current_item.json", *files), produces=("item_scores",),
    ))
    graph.add(nn.Node(
        "place", "op", call=f"{OPS}:place", knobs=("program",), writes=("program.py",),
        notes="write the candidate program as program.py",
    ))
    if runs_main:
        graph.add(nn.Node(
            "run", "op", call=f"{OPS}:run",
            reads=("current_item.json", "program.py", *files), writes=("run_result.json",),
            notes="run the program's main() sealed and keep what it returned",
        ))
        graph.connect("place", "run")
    graph.add(nn.Node(
        "finish", "op", call=f"{OPS}:finish", writes=("result.json",), produces=("score",),
    ))
    graph.connect("data", "finish")
    return graph


class ProblemMode(nn.Mode):
    """A problem file's candidate program (see the module docstring); a generated pack's
    mode sets the class attributes."""

    #: The Task (``module:Class``), the problem's grader (``score`` or ``evaluate``), its
    #: FILES' names, the brief and the starting program.
    task_ref: ClassVar[str] = ""
    grader: ClassVar[str] = "evaluate"
    files: ClassVar[tuple[str, ...]] = ()
    brief: ClassVar[str] = ""
    starting_program: ClassVar[str] = ""

    @classmethod
    def declare(cls) -> dict[str, nn.Knob]:
        return {"program": nn.Knob(cls.starting_program, "code", required=True,
                                   description=cls.brief)}

    def build(self) -> nn.Graph:
        return program_graph(self.task_ref, runs_main=self.grader == "score", files=self.files)

    def score(self, run: nn.RunResult) -> float:
        scores = [entry["score"] for entry in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0
