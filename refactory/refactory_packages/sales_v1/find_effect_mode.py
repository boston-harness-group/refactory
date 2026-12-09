"""FindEffect mode: test candidate effects with bootstrap CI."""
from __future__ import annotations

from refactory_dsh import nn
from refactory_dsh.nn.declarations import Port

TASK = "refactory_packages.sales_v1.tasks:FindEffectTask"
OPS = "refactory_packages.sales_v1.ops"


class FindEffect(nn.Mode):
    name = "find_effect"
    description = "identify the genuine promotional effect and reject decoys"

    @classmethod
    def declare(cls) -> dict[str, nn.Knob]:
        return {
            "propose_instruction": nn.Knob(
                "You are given a summary of sales by region, month, and promotion. "
                "Propose which region/month combinations might have a genuine "
                "promotional effect on revenue.\n\n"
                "Reply with ONLY a JSON array of objects, each with "
                '"region" (string) and "month" (integer) keys. '
                "Focus on combinations where revenue deviates notably from "
                "that region's baseline.\n\n"
                'Example: [{"region": "Mid West", "month": 3}]',
                "str",
                description="instruction for the model to propose candidate effects",
            ),
            "select_instruction": nn.Knob(
                "You are given statistical test results for candidate effects. "
                "Select the one genuine effect (significant positive CI, "
                "not caused by a data error).\n\n"
                "Reply with ONLY a JSON object:\n"
                '{"region": "...", "month": N, "effect_pct": 0.XX, '
                '"decoy_reported": true/false}\n\n'
                "Set decoy_reported to whether any candidate is a "
                "data-error artefact rather than a real effect.",
                "str",
                description="instruction for the model to select the true effect",
            ),
            "data_parallelism": nn.Knob(
                4, "int", lo=1, hi=32, frozen=True,
                description="concurrent items",
            ),
        }

    def ports(self) -> tuple[Port, ...]:
        return (Port("effect_json", "effect.json", media_type="application/json",
                     description="identified effect with region, month, and size"),)

    def build(self) -> nn.Graph:
        graph = nn.Graph()
        graph.add(nn.Node(
            "data", "data", subgraph_entry="prepare", subgraph_exit="write",
            task_ref=TASK, writes=("current_item.json",),
            produces=("item_scores",),
            parallelism_knob="data_parallelism", knobs=("data_parallelism",),
        ))
        graph.add(nn.Node(
            "prepare", "op", call=f"{OPS}:find_effect_prepare",
            reads=("current_item.json", "summary.json"),
            writes=("summary.json",),
            produces=("summary_json", "question"),
        ))
        graph.add(nn.Node(
            "propose", "agent",
            prompt_template=(
                "{{propose_instruction}}\n\n"
                "Summary data:\n{{summary_json}}"
            ),
            knobs=("propose_instruction",),
            writes=("candidate_effects.txt",),
            produces=("candidate_effects",),
            tool_policy="none",
            role="solver",
        ))
        graph.add(nn.Node(
            "test", "op", call=f"{OPS}:find_effect_test",
            writes=("candidates.json",),
            produces=("candidates_json", "n_candidates"),
        ))
        graph.add(nn.Node(
            "select", "agent",
            prompt_template=(
                "{{select_instruction}}\n\n"
                "Test results:\n{{candidates_json}}"
            ),
            knobs=("select_instruction",),
            writes=("effect_selection.txt",),
            produces=("effect_selection",),
            tool_policy="none",
            role="solver",
        ))
        graph.add(nn.Node(
            "write", "op", call=f"{OPS}:find_effect_write",
            writes=("effect.json",),
            produces=("effect_written", "effect_json"),
        ))
        graph.add(nn.Node(
            "finish", "op", call=f"{OPS}:done",
            writes=("done.json",), produces=("done",),
        ))
        graph.connect("prepare", "propose")
        graph.connect("propose", "test")
        graph.connect("test", "select")
        graph.connect("select", "write")
        graph.connect("data", "finish")
        return graph

    def score(self, run: nn.RunResult) -> float:
        scores = [entry["score"] for entry in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0
