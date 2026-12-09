"""Chain mode: clean -> summarize -> check_summary gate -> find_effect -> report.

Uses Chain/Component with real stage modes (by ID), file wires for the
clean->summarize handoff, Chain(task=) for data-node fusion, and between=
for gate placement.  Zero post-compile code.
"""
from __future__ import annotations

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
                            knobs={"data_parallelism": "data_parallelism"}))
        chain.add(Component(
            "summarize", "sales_v1/summarize",
            wire={
                "clean_orders.json": "clean.clean_orders.json",
                "clean_stores.json": "clean.clean_stores.json",
            },
        ))
        chain.add(Component(
            "find_effect", "sales_v1/find_effect",
            wire={"summary.json": "summarize.summary.json"},
        ))
        chain.add(Component(
            "report", "sales_v1/report",
            wire={"effect.json": "find_effect.effect.json"},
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

        return chain.compile()

    def score(self, run: nn.RunResult) -> float:
        scores = [entry["score"] for entry in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0
