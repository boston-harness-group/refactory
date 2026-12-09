"""Clean mode: detect and fix data errors in the raw orders/stores tables."""
from __future__ import annotations

from refactory_dsh import nn
from refactory_dsh.nn.declarations import Port

TASK = "refactory_packages.sales_v1.tasks:CleanTask"
OPS = "refactory_packages.sales_v1.ops"


class Clean(nn.Mode):
    name = "clean"
    description = "detect and fix data errors in raw sales data to produce clean.csv"

    @classmethod
    def declare(cls) -> dict[str, nn.Knob]:
        return {
            "fix_instruction": nn.Knob(
                "You are given detected data-quality issues in a sales dataset.\n\n"
                "Reply with ONLY a JSON array. Each element must be one of:\n"
                '- {"order_ids": [<int>, ...], "action": "remove"}  '
                "to remove duplicate rows\n"
                '- {"order_ids": [<int>, ...], "action": "divide_by_100"}  '
                "to fix cents-for-dollars prices\n"
                '- {"order_ids": [<int>, ...], "action": "keep"}  '
                "to keep orders unchanged\n"
                '- {"store_id": <int>, "correct_region": "<name>"}  '
                "to fix a store region\n\n"
                "Standard regions: North East, South East, Mid West, West, South.\n"
                "Include every exact-duplicate order_id with action \"remove\".\n"
                "For high prices, decide if the price is a cents-for-dollars error "
                "(e.g. $5790 for Home goods → $57.90) or legitimate.\n"
                "For region issues, pick the standard region matching the city.",
                "str",
                description="instruction for the model to decide ambiguous fixes",
            ),
            "data_parallelism": nn.Knob(
                4, "int", lo=1, hi=32, frozen=True,
                description="concurrent items",
            ),
        }

    def ports(self) -> tuple[Port, ...]:
        return (Port("clean_csv", "clean.csv", media_type="text/csv",
                     description="cleaned orders table"),)

    def build(self) -> nn.Graph:
        graph = nn.Graph()
        graph.add(nn.Node(
            "data", "data", subgraph_entry="prepare", subgraph_exit="apply",
            task_ref=TASK, writes=("current_item.json",),
            produces=("item_scores",),
            parallelism_knob="data_parallelism", knobs=("data_parallelism",),
        ))
        graph.add(nn.Node(
            "prepare", "op", call=f"{OPS}:clean_prepare",
            reads=("current_item.json",),
            writes=("dirty_orders.json", "dirty_stores.json"),
            produces=("n_orders", "n_stores", "question"),
        ))
        graph.add(nn.Node(
            "detect", "op", call=f"{OPS}:clean_detect",
            reads=("dirty_orders.json", "dirty_stores.json"),
            writes=("issues.json",),
            produces=("issues_json", "n_issues"),
        ))
        graph.add(nn.Node(
            "decide", "agent",
            prompt_template=(
                "{{fix_instruction}}\n\n"
                "Issues found:\n{{issues_json}}"
            ),
            knobs=("fix_instruction",),
            writes=("fix_decisions.txt",),
            produces=("fix_decisions",),
            tool_policy="none",
            role="solver",
        ))
        graph.add(nn.Node(
            "apply", "op", call=f"{OPS}:clean_apply",
            reads=("dirty_orders.json", "dirty_stores.json", "issues.json"),
            writes=("clean.csv", "clean_orders.json", "clean_stores.json"),
            produces=("clean_rows",),
        ))
        graph.add(nn.Node(
            "finish", "op", call=f"{OPS}:done",
            writes=("done.json",), produces=("done",),
        ))
        graph.connect("prepare", "detect")
        graph.connect("detect", "decide")
        graph.connect("decide", "apply")
        graph.connect("data", "finish")
        return graph

    def score(self, run: nn.RunResult) -> float:
        scores = [entry["score"] for entry in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0
