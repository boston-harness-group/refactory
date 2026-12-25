"""The toy mode of ``test_trial_audit``, in a module of its own (the outer loop reads a
mode's own source file): ``test_search_combo``'s task and ops, with one more step, so a
step added after ``solve`` has a step after it that rewrites the same file. The Task is
named by its module, so the spine's own processes can load it."""
from __future__ import annotations

from combo_mode import SEED_PROMPT

from refactory_dsh import nn


class Polished(nn.Mode):
    """A data pass: ``prep`` (op), ``solve`` (agent, writes answer.txt), ``polish``
    (agent, reads answer.txt and writes it again)."""

    name = "polished"

    def build(self) -> nn.Graph:
        graph = nn.Graph()
        graph.add(nn.Node("data", "data", subgraph_entry="prep", subgraph_exit="polish",
                          task_ref="combo_mode:ComboTask", writes=("current_item.json",),
                          produces=("item_scores",)))
        graph.add(nn.Node("prep", "op", call="combo_ops:prep", reads=("current_item.json",),
                          produces=("question",)))
        graph.add(nn.Node("solve", "agent", prompt_template="Item {{question}}",
                          system_prompt_template=SEED_PROMPT, writes=("answer.txt",),
                          tool_policy="none"))
        graph.add(nn.Node("polish", "agent", prompt_template="Polish {{question}}",
                          system_prompt_template="You polish answers.",
                          reads=("answer.txt",), writes=("answer.txt",), tool_policy="none"))
        graph.add(nn.Node("finish", "op", call="combo_ops:finish", produces=("done",)))
        graph.connect("prep", "solve")
        graph.connect("solve", "polish")
        graph.connect("data", "finish")
        return graph

    def score(self, run: nn.RunResult) -> float:
        scores = [entry["score"] for entry in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0
