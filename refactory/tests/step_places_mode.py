"""A toy mode with the places a step can be added at: a loop the pass starts in, a
fork and its join, a gate with two ways whose steps both write the same file, and a
last step that rewrites it. ``test_search_combo``'s task, with an interpreter for sealed
steps; the Task is named by its module, so every process of a run can load it."""
from __future__ import annotations

import item_files_ops
from combo_mode import ComboTask

from refactory_dsh import nn
from refactory_dsh.task import ToolEnvironment

TASK_REF = "step_places_mode:PlacesTask"


class PlacesTask(ComboTask):
    """``ComboTask`` with an interpreter for sealed steps, declared on the class so
    every process of a run finds it."""

    name = TASK_REF
    tool_environment = ToolEnvironment(summary=item_files_ops.TOOL_SUMMARY,
                                       python=item_files_ops.test_interpreter)


class Places(nn.Mode):
    """``work → late → check`` (twice), ``prep``, a fork (``left`` ∥ ``right``), ``draft``,
    ``route`` (``a`` for odd items, ``b`` for even), ``mid``, ``polish``."""

    name = "places"

    def build(self) -> nn.Graph:
        g = nn.Graph()

        def agent(name: str, head: str, **more: object) -> nn.Node:
            return nn.Node(name, "agent", prompt_template=f"{head} {{{{question}}}}",
                           system_prompt_template=f"You {name}.", writes=("answer.txt",),
                           tool_policy="none", **more)

        g.add(nn.Node("data", "data", subgraph_entry="work", subgraph_exit="polish",
                      task_ref=TASK_REF, writes=("current_item.json",),
                      produces=("item_scores",)))
        g.add(nn.Node("work", "op", call="step_places_ops:work", writes=("loop.txt",),
                      produces=("n",)))
        g.add(nn.Node("late", "op", call="step_places_ops:late", inputs=("n",),
                      writes=("g.txt",)))
        g.add(nn.Node("check", "gate", evaluator="step_places_ops:twice", max_iterations=3,
                      inputs=("n",)))
        g.add(nn.Node("prep", "op", call="combo_ops:prep", reads=("current_item.json",),
                      produces=("question",)))
        g.add(nn.Node("split", "fork", targets=("left", "right")))
        g.add(nn.Node("left", "op", call="step_places_ops:left", inputs=("question",),
                      writes=("left.txt", "odd.txt")))
        g.add(nn.Node("right", "op", call="step_places_ops:right", inputs=("question",),
                      produces=("r",)))
        g.add(nn.Node("merge", "join", sources=("left", "right")))
        g.add(agent("draft", "Item"))
        g.add(nn.Node("route", "gate", evaluator="step_places_ops:route",
                      inputs=("question",)))
        g.add(agent("a", "A", reads=("answer.txt",)))
        g.add(agent("b", "B"))
        g.add(nn.Node("mid", "op", call="step_places_ops:mid", reads=("answer.txt",),
                      writes=("mid.txt",)))
        g.add(agent("polish", "Polish", reads=("answer.txt",)))
        g.add(nn.Node("finish", "op", call="combo_ops:finish", produces=("done",)))
        for source, target, condition in (
                ("work", "late", None), ("late", "check", None), ("check", "work", "reloop"),
                ("check", "prep", "proceed"), ("prep", "split", None), ("split", "merge", None),
                ("left", "merge", None), ("right", "merge", None), ("merge", "draft", None),
                ("draft", "route", None), ("route", "a", "odd"), ("route", "b", "even"),
                ("a", "mid", None), ("b", "mid", None), ("mid", "polish", None),
                ("data", "finish", None)):
            g.connect(source, target, condition=condition)
        return g

    def score(self, run: nn.RunResult) -> float:
        scores = [entry["score"] for entry in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0
