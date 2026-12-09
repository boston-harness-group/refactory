"""Report mode: produce a findings report from the effect analysis."""
from __future__ import annotations

from refactory_dsh import nn
from refactory_dsh.nn.declarations import Port

TASK = "refactory_packages.sales_v1.tasks:ReportTask"
OPS = "refactory_packages.sales_v1.ops"


class Report(nn.Mode):
    name = "report"
    description = "write a findings report from the identified effect"

    @classmethod
    def declare(cls) -> dict[str, nn.Knob]:
        return {
            "report_instruction": nn.Knob(
                "You are given the results of a sales analysis identifying a "
                "promotional effect. Write a brief report in markdown with:\n"
                "1. A summary of the finding (region, month, effect size)\n"
                "2. A table of key numbers\n"
                "3. A conclusion\n"
                "Every number must match the effect.json data exactly.",
                "str",
                description="instruction for the model to write the report",
            ),
            "data_parallelism": nn.Knob(
                4, "int", lo=1, hi=32, frozen=True,
                description="concurrent items",
            ),
        }

    def ports(self) -> tuple[Port, ...]:
        return (Port("report_md", "report.md", media_type="text/markdown",
                     description="findings report"),)

    def build(self) -> nn.Graph:
        graph = nn.Graph()
        graph.add(nn.Node(
            "data", "data", subgraph_entry="prepare", subgraph_exit="write",
            task_ref=TASK, writes=("current_item.json",),
            produces=("item_scores",),
            parallelism_knob="data_parallelism", knobs=("data_parallelism",),
        ))
        graph.add(nn.Node(
            "prepare", "op", call=f"{OPS}:report_prepare",
            reads=("current_item.json", "effect.json"),
            writes=("effect.json",),
            produces=("effect_json", "question"),
        ))
        graph.add(nn.Node(
            "write_report", "agent",
            prompt_template=(
                "{{report_instruction}}\n\n"
                "Effect analysis results:\n{{effect_json}}"
            ),
            knobs=("report_instruction",),
            writes=("report_text.txt",),
            produces=("report_text",),
            tool_policy="none",
            role="solver",
        ))
        graph.add(nn.Node(
            "write", "op", call=f"{OPS}:report_write",
            writes=("report.md",),
            produces=("report_written",),
        ))
        graph.add(nn.Node(
            "finish", "op", call=f"{OPS}:done",
            writes=("done.json",), produces=("done",),
        ))
        graph.connect("prepare", "write_report")
        graph.connect("write_report", "write")
        graph.connect("data", "finish")
        return graph

    def score(self, run: nn.RunResult) -> float:
        scores = [entry["score"] for entry in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0
