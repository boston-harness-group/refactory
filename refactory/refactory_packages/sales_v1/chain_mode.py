"""Chain mode: clean -> summarize -> check_summary gate -> find_effect -> report.

Uses Chain/Component with explicit wires for each handoff.  The check_summary
gate is a chain-level user gate that auto-approves in headless runs (verdicts).

Inner modes are lightweight versions of the standalone modes, without data or
finish nodes.  After compile the chain inserts one data node at the top level
that wraps the entire per-item pipeline.
"""
from __future__ import annotations

import re
from dataclasses import replace

from refactory_dsh import nn
from refactory_dsh.nn.chain import Chain, Component, SEP
from refactory_dsh.nn.declarations import Port

OPS = "refactory_packages.sales_v1.ops"
TASK = "refactory_packages.sales_v1.tasks:SalesChainTask"

_SLOT_RE = re.compile(r"\{\{(\w+)\}\}")


# ---------------------------------------------------------------------------
# Inner component modes (no data/finish nodes)
#
# _auto_system_prompt_knobs is suppressed: the chain-level SalesChain mode
# runs it on the compiled graph so the knobs get the right namespaced names.
# ---------------------------------------------------------------------------

class _ChainInner(nn.Mode):
    def _auto_system_prompt_knobs(self) -> None:
        pass


class _CleanInner(_ChainInner):
    name = "clean_inner"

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
        }

    def build(self) -> nn.Graph:
        g = nn.Graph()
        g.add(nn.Node(
            "prepare", "op", call=f"{OPS}:pipeline_prepare",
            reads=("current_item.json",),
            produces=("dirty_orders_json", "dirty_stores_json",
                      "promotions_json", "question"),
        ))
        g.add(nn.Node(
            "detect", "op", call=f"{OPS}:clean_detect",
            writes=("issues.json",),
            produces=("issues_json", "n_issues"),
        ))
        g.add(nn.Node(
            "decide", "agent",
            prompt_template="{{fix_instruction}}\n\nIssues found:\n{{issues_json}}",
            knobs=("fix_instruction",),
            writes=("fix_decisions.txt",),
            produces=("fix_decisions",),
            tool_policy="none",
            role="solver",
        ))
        g.add(nn.Node(
            "apply", "op", call=f"{OPS}:clean_apply",
            writes=("clean.csv",),
            produces=("clean_rows", "clean_orders_json", "clean_stores_json"),
        ))
        g.connect("prepare", "detect")
        g.connect("detect", "decide")
        g.connect("decide", "apply")
        return g


class _SummarizeInner(_ChainInner):
    name = "summarize_inner"

    @classmethod
    def declare(cls) -> dict[str, nn.Knob]:
        return {
            "breakdown_instruction": nn.Knob(
                "You are given clean sales data with orders, stores, and promotions. "
                "Choose which breakdowns best answer the analysis question. "
                "Reply with a JSON object: {\"breakdowns\": [...]}. "
                "Available dimensions: region, month, promo. "
                "The code will aggregate by your chosen dimensions.",
                "str",
                description="instruction for the model to choose breakdowns",
            ),
        }

    def build(self) -> nn.Graph:
        g = nn.Graph()
        g.add(nn.Node(
            "choose", "agent",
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
        g.add(nn.Node(
            "aggregate", "op", call=f"{OPS}:summarize_aggregate",
            inputs=("question", "clean_orders_json", "clean_stores_json",
                    "promotions_json"),
            produces=("summary_json", "n_groups"),
        ))
        g.add(nn.Node(
            "write", "op", call=f"{OPS}:summarize_write",
            writes=("summary.csv",),
            produces=("summary_rows",),
        ))
        g.connect("choose", "aggregate")
        g.connect("aggregate", "write")
        return g


class _FindEffectInner(_ChainInner):
    name = "find_effect_inner"

    @classmethod
    def declare(cls) -> dict[str, nn.Knob]:
        return {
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
        }

    def build(self) -> nn.Graph:
        g = nn.Graph()
        g.add(nn.Node(
            "propose", "agent",
            prompt_template="{{propose_instruction}}\n\nSummary data:\n{{summary_json}}",
            knobs=("propose_instruction",),
            writes=("candidate_effects.txt",),
            produces=("candidate_effects",),
            tool_policy="none",
            role="solver",
        ))
        g.add(nn.Node(
            "test", "op", call=f"{OPS}:find_effect_test",
            inputs=("summary_json",),
            writes=("candidates.json",),
            produces=("candidates_json", "n_candidates"),
        ))
        g.add(nn.Node(
            "select", "agent",
            prompt_template="{{select_instruction}}\n\nTest results:\n{{candidates_json}}",
            knobs=("select_instruction",),
            writes=("effect_selection.txt",),
            produces=("effect_selection",),
            tool_policy="none",
            role="solver",
        ))
        g.add(nn.Node(
            "write", "op", call=f"{OPS}:find_effect_write",
            writes=("effect.json",),
            produces=("effect_written", "effect_json"),
        ))
        g.connect("propose", "test")
        g.connect("test", "select")
        g.connect("select", "write")
        return g


class _ReportInner(_ChainInner):
    name = "report_inner"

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
        }

    def build(self) -> nn.Graph:
        g = nn.Graph()
        g.add(nn.Node(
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
        g.add(nn.Node(
            "write", "op", call=f"{OPS}:report_write",
            writes=("report.md",),
            produces=("report_written",),
            inputs=("effect_json",),
        ))
        g.connect("write_report", "write")
        return g


# ---------------------------------------------------------------------------
# Post-compile fixups
# ---------------------------------------------------------------------------

def _add_intra_component_renames(graph: nn.Graph) -> None:
    """Add fact_reads renames so every node in a component can resolve every
    fact available within that component (produced locally or received via wire)."""
    by_component: dict[str, list[str]] = {}
    for nid, node in graph.nodes.items():
        if node.provenance:
            comp = node.provenance["component"]
            by_component.setdefault(comp, []).append(nid)

    for comp, node_ids in by_component.items():
        all_fact_map: dict[str, str] = {}
        prefix = comp + SEP
        for nid in node_ids:
            node = graph.nodes[nid]
            for p in node.produces:
                if p.startswith(prefix):
                    all_fact_map[p[len(prefix):]] = p
            if node.renames:
                for bare, ns in (node.renames.get("fact_reads") or {}).items():
                    if bare not in all_fact_map:
                        all_fact_map[bare] = ns

        for nid in node_ids:
            node = graph.nodes[nid]
            existing_renames = node.renames or {}
            existing_facts = existing_renames.get("facts", {})
            existing_reads = existing_renames.get("fact_reads", {})
            new_reads = dict(existing_reads)
            added = False
            for bare, ns in all_fact_map.items():
                if bare not in existing_facts and bare not in new_reads:
                    new_reads[bare] = ns
                    added = True
            if added:
                new_renames = dict(existing_renames)
                new_renames["fact_reads"] = new_reads
                graph.nodes[nid] = replace(node, renames=new_renames)


def _rewrite_agent_templates(graph: nn.Graph, knob_names: set[str]) -> None:
    """Rewrite agent templates so {{bare}} slots use their namespaced fact name.

    The validator (V15) checks that every template slot is produced upstream
    using the declared (namespaced) names.  At runtime, facts_view() resolves
    namespaced names from the shared facts dict, so {{clean__issues_json}}
    works the same as {{issues_json}} would with renames.
    """
    for nid, node in list(graph.nodes.items()):
        if node.kind != "agent":
            continue
        renames = node.renames or {}
        fact_reads = renames.get("fact_reads", {})
        facts = renames.get("facts", {})
        mapping = {**fact_reads, **facts}
        if not mapping:
            continue

        def _replace_slot(m: re.Match) -> str:
            name = m.group(1)
            if name in knob_names:
                return m.group(0)
            return "{{" + mapping.get(name, name) + "}}"

        new_prompt = _SLOT_RE.sub(_replace_slot, node.prompt_template or "")
        new_system = _SLOT_RE.sub(_replace_slot, node.system_prompt_template or "")
        if new_prompt != (node.prompt_template or "") or new_system != (node.system_prompt_template or ""):
            graph.nodes[nid] = replace(node,
                                       prompt_template=new_prompt,
                                       system_prompt_template=new_system)


# ---------------------------------------------------------------------------
# The chain mode
# ---------------------------------------------------------------------------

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
        chain = Chain(self)

        chain.add(Component(
            "clean", "sales_v1/clean",
            knobs={"fix_instruction": "fix_instruction"},
        ))
        chain.add(Component(
            "summarize", "sales_v1/summarize",
            knobs={"breakdown_instruction": "breakdown_instruction"},
            wire={
                "question": "clean.question",
                "clean_orders_json": "clean.clean_orders_json",
                "clean_stores_json": "clean.clean_stores_json",
                "promotions_json": "clean.promotions_json",
            },
        ))
        chain.add(Component(
            "find_effect", "sales_v1/find_effect",
            knobs={
                "propose_instruction": "propose_instruction",
                "select_instruction": "select_instruction",
            },
            wire={"summary_json": "summarize.summary_json"},
        ))
        chain.add(Component(
            "report", "sales_v1/report",
            knobs={"report_instruction": "report_instruction"},
            wire={"effect_json": "find_effect.effect_json"},
        ))

        g = chain.compile(component_modes={
            "clean": _CleanInner(),
            "summarize": _SummarizeInner(),
            "find_effect": _FindEffectInner(),
            "report": _ReportInner(),
        })

        # -- post-compile: replace the sequential edge summarize -> find_effect
        # with summarize -> check_summary gate -> find_effect ----------------
        g.edges = [
            e for e in g.edges
            if not (e.source == "summarize__write"
                    and e.target == "find_effect__propose")
        ]
        g.add(nn.Node(
            "check_summary", "gate",
            gate_kind="user",
            reads=("summarize/summary.csv",),
            notes="review the summary before proceeding to effect analysis",
            max_iterations=1,
            on_exhausted="continue",
        ))
        g.connect("summarize__write", "check_summary")
        g.connect("check_summary", "find_effect__propose", "proceed")
        g.connect("check_summary", "summarize__choose", "reloop")

        _add_intra_component_renames(g)

        # Collect all knob names (declared + auto-generated by chain modes)
        knob_names = set(self.declare())

        _rewrite_agent_templates(g, knob_names)

        # -- patch clean__prepare to read un-namespaced current_item.json ----
        prep = g.nodes["clean__prepare"]
        renames = dict(prep.renames or {})
        read_renames = dict(renames.get("reads", {}))
        read_renames["current_item.json"] = "current_item.json"
        renames["reads"] = read_renames
        g.nodes["clean__prepare"] = replace(
            prep, reads=("current_item.json",), renames=renames,
        )

        # -- wrap the pipeline in one chain-level data node ------------------
        g.add(nn.Node(
            "data", "data",
            subgraph_entry="clean__prepare",
            subgraph_exit="report__write",
            task_ref=TASK,
            writes=("current_item.json",),
            produces=("item_scores",),
            parallelism_knob="data_parallelism",
            knobs=("data_parallelism",),
        ))
        g.add(nn.Node(
            "finish", "op", call=f"{OPS}:done",
            writes=("done.json",), produces=("done",),
        ))
        g.connect("data", "finish")
        g.start = "data"

        return g

    def score(self, run: nn.RunResult) -> float:
        scores = [entry["score"] for entry in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0

    def component_scores(self, run: nn.RunResult) -> dict[str, float]:
        return {"clean": 0.0, "summarize": 0.0,
                "find_effect": 0.0, "report": 0.0}
