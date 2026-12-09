"""Chain mode: clean -> summarize -> check_summary gate -> find_effect -> report.

Uses Chain/Component with real stage modes (by ID), item-field wires for
each handoff, Chain(task=) for data-node fusion, and between= for gate
placement.  Zero post-compile code.
"""
from __future__ import annotations

from dataclasses import replace as _replace

from refactory_dsh import nn
from refactory_dsh.nn.chain import Chain, Component
from refactory_dsh.nn.declarations import Port

TASK = "refactory_packages.sales_v1.tasks:SalesChainTask"


class SalesChain(nn.Mode):
    name = "sales_chain"
    description = (
        "full sales analysis chain: "
        "clean -> summarize -> check_summary -> find_effect -> report"
    )

    @classmethod
    def declare(cls) -> dict[str, nn.Knob]:
        return {
            "fix_instruction": nn.Knob(
                "You are given a list of data issues found in a sales dataset. "
                "For each ambiguous issue, decide whether to fix it and how. "
                "Reply with a JSON array of fix decisions. For typos, map to the "
                "closest standard region name. For duplicates, keep the first. "
                "For price outliers (cents), divide by 100. For missing values, "
                "use the column median or 'Unknown'.",
                "str",
                description="instruction for the model to decide ambiguous fixes",
            ),
            "breakdown_instruction": nn.Knob(
                "You are given clean sales data with orders, stores, and promotions. "
                "Choose which breakdowns best answer the analysis question. "
                "Reply with a JSON object: {\"breakdowns\": [...]}. "
                "Available dimensions: region, month, promo. "
                "The code will aggregate by your chosen dimensions.",
                "str",
                description="instruction for the model to choose breakdowns",
            ),
            "propose_instruction": nn.Knob(
                "You are given a summary of sales by region, month, and promotion. "
                "Propose which region/month combinations might have a genuine "
                "promotional effect on revenue. Reply with a JSON array of objects, "
                "each with 'region' and 'month' keys. Focus on combinations where "
                "revenue deviates notably from that region's baseline.",
                "str",
                description="instruction for the model to propose candidate effects",
            ),
            "select_instruction": nn.Knob(
                "You are given statistical test results for candidate effects. "
                "Select the one that is a genuine effect (significant positive CI "
                "that is not caused by a data error). Reply with a JSON object: "
                "{\"region\": ..., \"month\": ..., \"effect_pct\": ..., "
                "\"decoy_reported\": true/false}. Set decoy_reported to whether "
                "you believe any candidate is a data-error artefact rather than real.",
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
            Port("clean_csv", "clean/clean.csv", media_type="text/csv"),
            Port("summary_csv", "summarize/summary.csv", media_type="text/csv"),
            Port("effect_json", "find_effect/effect.json",
                 media_type="application/json"),
            Port("report_md", "report/report.md", media_type="text/markdown"),
        )

    def build(self) -> nn.Graph:
        chain = Chain(self, task=TASK)

        chain.add(Component("clean", "sales_v1/clean",
                            knobs={"fix_instruction": "fix_instruction",
                                   "data_parallelism": "data_parallelism"}))
        chain.add(Component(
            "summarize", "sales_v1/summarize",
            knobs={"breakdown_instruction": "breakdown_instruction"},
            wire={
                "clean_orders_json": "clean.clean_orders_file",
                "clean_stores_json": "clean.clean_stores_file",
            },
        ))
        chain.add(Component(
            "find_effect", "sales_v1/find_effect",
            knobs={"propose_instruction": "propose_instruction",
                   "select_instruction": "select_instruction"},
            wire={"summary_json": "summarize.summary_json"},
        ))
        chain.add(Component(
            "report", "sales_v1/report",
            knobs={"report_instruction": "report_instruction"},
            wire={"effect_json": "find_effect.effect_json"},
        ))

        chain.add(nn.Node(
            "check_summary", "gate",
            gate_kind="user",
            reads=("summarize/summary.csv",),
            notes="review the summary before proceeding to effect analysis",
            max_iterations=1,
            on_exhausted="continue",
        ), between=("summarize", "find_effect"))

        chain.connect("check_summary", "summarize.choose", "reloop")

        graph = chain.compile()

        # Summarize's ops read files via _load_json_fact (dynamic ctx.read_json
        # calls).  In the chain, namespace prefixes make the bare filenames
        # unresolvable.  Add read renames so every op resolves:
        #   clean_orders/stores → clean's namespace (upstream handoff)
        #   promotions          → summarize's own namespace (local write)
        file_reads = {
            "clean_orders.json": "clean/clean_orders.json",
            "clean_stores.json": "clean/clean_stores.json",
            "promotions.json": "summarize/promotions.json",
        }
        for nid in list(graph.nodes):
            if not nid.startswith("summarize__"):
                continue
            node = graph.nodes[nid]
            if node.kind not in ("op", "gate"):
                continue
            renames = dict(node.renames or {})
            reads = dict(renames.get("reads", {}))
            reads.update(file_reads)
            renames["reads"] = reads
            graph.nodes[nid] = _replace(node, renames=renames)

        return graph

    def score(self, run: nn.RunResult) -> float:
        scores = [entry["score"] for entry in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0
