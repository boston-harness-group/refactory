"""The toy task and mode of ``test_search_combo``, in a module of their own: the outer
loop edits a mode's own source file, so a small file keeps each code edit cheap."""
from __future__ import annotations

from refactory_dsh import nn
from refactory_dsh import task as task_module

# ── the toy task and mode ──────────────────────────────────────────────────

TASK_REF = "search_combo_task"
TRAIN = [f"t{i}" for i in range(1, 7)]
VAL = [f"v{i}" for i in range(1, 5)]
TEST = [f"x{i}" for i in range(1, 4)]
SEED_PROMPT = "You answer items."


class ComboTask(task_module.Task):
    """An item passes when the solve step's answer says ``OK:<item id>``. The solve step
    answers so when its system prompt holds the item's class, ``fix:c<number>``: ``t2``,
    ``v2`` and ``x2`` share ``c2``, so a fix learned on train items moves val too."""

    name = TASK_REF

    def instances(self, *, part: str | None = None, seed: int | None = None):  # type: ignore[no-untyped-def]
        return [task_module.TaskInstance(id=item) for item in TRAIN + VAL + TEST]

    def verify(self, instance, workspace, *, part=None, seed=None):  # type: ignore[no-untyped-def]
        answer = workspace / "answer.txt"
        text = answer.read_text() if answer.exists() else ""
        passed = f"OK:{instance.id}" in text
        return task_module.VerifyResult(passed=passed, score=1.0 if passed else 0.0)


task_module.register_task(TASK_REF, ComboTask)


class Combo(nn.Mode):
    """A data pass: ``prep`` (op) then ``solve`` (agent, writes answer.txt)."""

    name = "combo"

    def build(self) -> nn.Graph:
        graph = nn.Graph()
        graph.add(nn.Node("data", "data", subgraph_entry="prep", subgraph_exit="solve",
                          task_ref=TASK_REF, writes=("current_item.json",),
                          produces=("item_scores",)))
        graph.add(nn.Node("prep", "op", call="combo_ops:prep", reads=("current_item.json",),
                          produces=("question",)))
        graph.add(nn.Node("solve", "agent", prompt_template="Item {{question}}",
                          system_prompt_template=SEED_PROMPT, writes=("answer.txt",),
                          tool_policy="none"))
        graph.add(nn.Node("finish", "op", call="combo_ops:finish", produces=("done",)))
        graph.connect("prep", "solve")
        graph.connect("data", "finish")
        return graph

    def score(self, run: nn.RunResult) -> float:
        scores = [entry["score"] for entry in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0
