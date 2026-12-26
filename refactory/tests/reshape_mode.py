"""A toy mode with steps a change can replace or rewire: ``prep`` (op), then three agents
in a row, ``note``, ``draft`` and ``solve``, each handing its reply on as a fact.
``test_search_combo``'s task; in a module of its own, as the outer loop edits a mode's
own source file."""
from __future__ import annotations

from combo_mode import TASK_REF

from refactory_dsh import nn


class Chain(nn.Mode):
    """A data pass: ``prep → note → draft → solve`` (``solve`` writes answer.txt)."""

    name = "chain"

    def build(self) -> nn.Graph:
        graph = nn.Graph()

        def agent(name: str, prompt: str, **more: object) -> nn.Node:
            return nn.Node(name, "agent", prompt_template=prompt,
                           system_prompt_template=f"You {name}.", tool_policy="none", **more)

        graph.add(nn.Node("data", "data", subgraph_entry="prep", subgraph_exit="solve",
                          task_ref=TASK_REF, writes=("current_item.json",),
                          produces=("item_scores",)))
        graph.add(nn.Node("prep", "op", call="combo_ops:prep", reads=("current_item.json",),
                          produces=("question",)))
        graph.add(agent("note", "Note {{question}}", writes=("note.txt",), produces=("note",)))
        graph.add(agent("draft", "Draft {{question}} {{note}}", writes=("draft.txt",),
                        produces=("draft",)))
        graph.add(agent("solve", "Item {{question}} {{draft}}", writes=("answer.txt",)))
        graph.add(nn.Node("finish", "op", call="combo_ops:finish", produces=("done",)))
        for source, target in (("prep", "note"), ("note", "draft"), ("draft", "solve"),
                               ("data", "finish")):
            graph.connect(source, target)
        return graph

    def score(self, run: nn.RunResult) -> float:
        scores = [entry["score"] for entry in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0
