"""Summarize mode: aggregate clean data by region × month × promo."""
from __future__ import annotations

from refactory_dsh import nn
from refactory_dsh.nn.declarations import Port

TASK = "refactory_packages.sales_v1.tasks:SummarizeTask"
OPS = "refactory_packages.sales_v1.ops"


class Summarize(nn.Mode):
    name = "summarize"
    description = "aggregate clean sales data by region, month, and promotion"

    @classmethod
    def declare(cls) -> dict[str, nn.Knob]:
        return {
            "breakdown_instruction": nn.Knob(
                "You are given clean sales data with orders, stores, and promotions. "
                "Choose which breakdowns best answer the analysis question.\n\n"
                'Reply with ONLY a JSON object: {"breakdowns": [...]}.\n'
                "Available dimensions: region, month, promo.",
                "str",
                description="instruction for the model to choose breakdowns",
            ),
            "data_parallelism": nn.Knob(
                4, "int", lo=1, hi=32, frozen=True,
                description="concurrent items",
            ),
        }

    def ports(self) -> tuple[Port, ...]:
        return (Port("summary_csv", "summary.csv", media_type="text/csv",
                     description="summary table aggregated by region/month/promo"),)

    def build(self) -> nn.Graph:
        graph = nn.Graph()
        graph.add(nn.Node(
            "data", "data", subgraph_entry="prepare", subgraph_exit="write",
            task_ref=TASK, writes=("current_item.json",),
            produces=("item_scores",),
            parallelism_knob="data_parallelism", knobs=("data_parallelism",),
        ))
        graph.add(nn.Node(
            "prepare", "op", call=f"{OPS}:summarize_prepare",
            reads=("current_item.json",),
            writes=("clean_orders.json", "clean_stores.json", "promotions.json"),
            produces=("question",),
        ))
        graph.add(nn.Node(
            "choose", "agent",
            prompt_template=(
                "{{breakdown_instruction}}\n\n"
                "Question: {{question}}\n\n"
                "Available columns: region, month, promo, revenue, order_count"
            ),
            knobs=("breakdown_instruction",),
            writes=("breakdown_choice.txt",),
            produces=("breakdown_choice",),
            tool_policy="none",
            role="solver",
        ))
        graph.add(nn.Node(
            "aggregate", "op", call=f"{OPS}:summarize_aggregate",
            reads=("clean_orders.json", "clean_stores.json", "promotions.json"),
            writes=("summary.json",),
            produces=("summary_json", "n_groups"),
        ))
        graph.add(nn.Node(
            "write", "op", call=f"{OPS}:summarize_write",
            writes=("summary.csv",),
            produces=("summary_rows",),
        ))
        graph.add(nn.Node(
            "finish", "op", call=f"{OPS}:done",
            writes=("done.json",), produces=("done",),
        ))
        graph.connect("prepare", "choose")
        graph.connect("choose", "aggregate")
        graph.connect("aggregate", "write")
        graph.connect("data", "finish")
        return graph

    def score(self, run: nn.RunResult) -> float:
        scores = [entry["score"] for entry in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0
