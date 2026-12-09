"""PipelineFlat mode: all four stages (clean, summarize, find_effect, report) in one mode.

This is the bar-V3 baseline: same steps as the chain, but written as a single
flat mode so we can verify that chaining adds no cost.
"""
from __future__ import annotations

from refactory_dsh import nn
from refactory_dsh.nn.declarations import Port

TASK = "refactory_packages.sales_v1.tasks:PipelineFlatTask"
OPS = "refactory_packages.sales_v1.ops"


class PipelineFlat(nn.Mode):
    name = "pipeline_flat"
    description = "full sales analysis pipeline in a single flat mode (clean→summarize→find_effect→report)"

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
            "breakdown_instruction": nn.Knob(
                "You are given clean sales data with orders, stores, and promotions. "
                "Choose which breakdowns best answer the analysis question.\n\n"
                'Reply with ONLY a JSON object: {"breakdowns": [...]}.\n'
                "Available dimensions: region, month, promo.",
                "str",
                description="instruction for the model to choose breakdowns",
            ),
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
        return (
            Port("clean_csv", "clean.csv", media_type="text/csv"),
            Port("summary_csv", "summary.csv", media_type="text/csv"),
            Port("effect_json", "effect.json", media_type="application/json"),
            Port("report_md", "report.md", media_type="text/markdown"),
        )

    def build(self) -> nn.Graph:
        graph = nn.Graph()
        # Data node
        graph.add(nn.Node(
            "data", "data", subgraph_entry="prepare", subgraph_exit="report_write",
            task_ref=TASK, writes=("current_item.json",),
            produces=("item_scores",),
            parallelism_knob="data_parallelism", knobs=("data_parallelism",),
        ))

        # Stage 1: Clean
        graph.add(nn.Node(
            "prepare", "op", call=f"{OPS}:pipeline_prepare",
            reads=("current_item.json",),
            writes=("dirty_orders.json", "dirty_stores.json", "promotions.json"),
            produces=("n_orders", "n_stores", "question"),
        ))
        graph.add(nn.Node(
            "clean_detect", "op", call=f"{OPS}:clean_detect",
            reads=("dirty_orders.json", "dirty_stores.json"),
            writes=("issues.json",),
            produces=("issues_json", "n_issues"),
        ))
        graph.add(nn.Node(
            "clean_decide", "agent",
            prompt_template="{{fix_instruction}}\n\nIssues found:\n{{issues_json}}",
            knobs=("fix_instruction",),
            writes=("fix_decisions.txt",),
            produces=("fix_decisions",),
            tool_policy="none",
            role="solver",
        ))
        graph.add(nn.Node(
            "clean_apply", "op", call=f"{OPS}:clean_apply",
            reads=("dirty_orders.json", "dirty_stores.json", "issues.json"),
            writes=("clean.csv", "clean_orders.json", "clean_stores.json"),
            produces=("clean_rows",),
        ))

        # Stage 2: Summarize
        graph.add(nn.Node(
            "summarize_choose", "agent",
            prompt_template=(
                "{{breakdown_instruction}}\n\nQuestion: {{question}}\n\n"
                "Available columns: region, month, promo, revenue, order_count"
            ),
            knobs=("breakdown_instruction",),
            writes=("breakdown_choice.txt",),
            produces=("breakdown_choice",),
            tool_policy="none",
            role="solver",
        ))
        graph.add(nn.Node(
            "summarize_aggregate", "op", call=f"{OPS}:summarize_aggregate",
            reads=("clean_orders.json", "clean_stores.json", "promotions.json"),
            produces=("summary_json", "n_groups"),
        ))
        graph.add(nn.Node(
            "summarize_write", "op", call=f"{OPS}:summarize_write",
            writes=("summary.csv",),
            produces=("summary_rows",),
        ))

        # Stage 3: FindEffect
        graph.add(nn.Node(
            "effect_propose", "agent",
            prompt_template="{{propose_instruction}}\n\nSummary data:\n{{summary_json}}",
            knobs=("propose_instruction",),
            writes=("candidate_effects.txt",),
            produces=("candidate_effects",),
            tool_policy="none",
            role="solver",
        ))
        graph.add(nn.Node(
            "effect_test", "op", call=f"{OPS}:find_effect_test",
            writes=("candidates.json",),
            produces=("candidates_json", "n_candidates"),
        ))
        graph.add(nn.Node(
            "effect_select", "agent",
            prompt_template="{{select_instruction}}\n\nTest results:\n{{candidates_json}}",
            knobs=("select_instruction",),
            writes=("effect_selection.txt",),
            produces=("effect_selection",),
            tool_policy="none",
            role="solver",
        ))
        graph.add(nn.Node(
            "effect_write", "op", call=f"{OPS}:find_effect_write",
            writes=("effect.json",),
            produces=("effect_written", "effect_json"),
        ))

        # Stage 4: Report
        graph.add(nn.Node(
            "report_agent", "agent",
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
            "report_write", "op", call=f"{OPS}:report_write",
            writes=("report.md",),
            produces=("report_written",),
        ))

        graph.add(nn.Node(
            "finish", "op", call=f"{OPS}:done",
            writes=("done.json",), produces=("done",),
        ))

        # Connect stages
        graph.connect("prepare", "clean_detect")
        graph.connect("clean_detect", "clean_decide")
        graph.connect("clean_decide", "clean_apply")
        graph.connect("clean_apply", "summarize_choose")
        graph.connect("summarize_choose", "summarize_aggregate")
        graph.connect("summarize_aggregate", "summarize_write")
        graph.connect("summarize_write", "effect_propose")
        graph.connect("effect_propose", "effect_test")
        graph.connect("effect_test", "effect_select")
        graph.connect("effect_select", "effect_write")
        graph.connect("effect_write", "report_agent")
        graph.connect("report_agent", "report_write")
        graph.connect("data", "finish")
        return graph

    def score(self, run: nn.RunResult) -> float:
        scores = [entry["score"] for entry in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0
