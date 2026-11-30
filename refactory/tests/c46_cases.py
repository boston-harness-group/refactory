"""The four strategies whose wiring V15 sent back in the 2026-11-30 create bench (C46).

Each keeps the node ids, kinds, prompt facts and declared ``produces`` of the run's first
strategy (lab ``create-bench/runs/<run>/.refactory/agent-delivery/*/previous/0/strategy.json``)
and the validator's feedback from ``.refactory/prompts/synthesize_strategy.feedback.md``.
"""
from __future__ import annotations

import json

#: The tail every V15 agent message shares (the runs' feedback, verbatim).
_TAIL = (", which some path to it does not produce first; an agent's inputs are required (a "
         "data pass's own files and facts stay inside its pass). A fact the runtime re-derives "
         "before each dispatch belongs in the node's feedback_keys, and an optional one goes "
         "inside {% if name %}...{% endif %}")

#: run -> the feedback.md text it got (one line each).
FEEDBACK = {
    "c1_m3": "- V15 [verifier]: needs {{brief}}" + _TAIL,
    "c1_m4": "- V15 [verifier]: needs {{brief}}" + _TAIL,
    "c1_m6": "- V15 [emit]: needs {{emit_scope}}, {{source_context}}" + _TAIL,
    "d2_m3": "- V15 [emit]: needs {{repo_manifest}}" + _TAIL,
}

#: run -> what the platform supplies, which code declares (C46): the run's task (`brief`)
#: and the worktree facts ``repo_change.locate`` returns (`emit_scope`).
PLATFORM = {"c1_m3": ["brief"], "c1_m4": ["brief"], "c1_m6": ["emit_scope"], "d2_m3": []}
#: run -> a real gap: a fact nothing in the platform makes, for the model repair.
GAP = {"c1_m3": [], "c1_m4": [], "c1_m6": ["source_context"], "d2_m3": ["repo_manifest"]}

#: run -> the facts its fix added to prepare's ``produces``.
FIX = {"c1_m3": ["brief"], "c1_m4": ["brief"], "c1_m6": ["emit_scope", "source_context"],
       "d2_m3": ["repo_manifest"]}

REPO_FACTS = ["target", "worktree", "branch", "base", "source", "check_root", "emit_scope",
              "setup", "generate", "probe_instruction", "design_probe_instruction"]
MATERIALISED = ["artifact", "files", "commit", "change", "emission_refused",
                "changed_functions", "consecutive_refusals", "empty_emission_fingerprint"]


def _agent(node_id: str, facts: list[str], produces: list[str]) -> dict:
    return {"id": node_id, "kind": "agent",
            "prompt_template": "Do the work. " + " ".join(f"{{{{{f}}}}}" for f in facts),
            "writes": [f"{node_id}.txt"], "produces": produces}


def _gate(node_id: str, produces: list[str]) -> dict:
    return {"id": node_id, "kind": "gate", "evaluator": f"pkg.ops:{node_id}",
            "produces": produces, "max_iterations": 3}


def _op(node_id: str, produces: list[str], knobs: list[str] = (), call: str = "") -> dict:
    return {"id": node_id, "kind": "op", "call": call or f"pkg.ops:{node_id}",
            "produces": produces, "knobs": list(knobs)}


def strategy(run: str, *, fixed: bool = False) -> str:
    """The run's first strategy, or with its fix (*fixed*): prepare declares the facts."""
    extra = FIX[run] if fixed else []
    if run in ("c1_m3", "c1_m4"):
        prepare = ["name", "bug_report_text", "feedback", *REPO_FACTS, "target_snapshot_of"]
        verifier = ["artifact", "brief", "change"] + (["branch"] if run == "c1_m3" else [])
        nodes = [_op("prepare", prepare + extra, ["bug_report"]),
                 _agent("emit", ["bug_report_text", "emit_scope", "feedback"], ["emit"]),
                 _op("materialise", MATERIALISED, call="refactory_dsh.repo_change:materialise"),
                 _gate("check", ["feedback", "attempts_used"]),
                 _agent("verifier", verifier, ["verification"]),
                 {**_gate("gate_verification", ["verification_gate"]),
                  "evaluator": "refactory_dsh.verification:gate_verification_generic"},
                 _op("report", ["result"])]
        edges = [("prepare", "emit", None), ("emit", "materialise", None),
                 ("materialise", "check", None), ("check", "verifier", "proceed"),
                 ("check", "emit", "reloop"), ("verifier", "gate_verification", None),
                 ("gate_verification", "report", "proceed"),
                 ("gate_verification", "emit", "reloop")]
    elif run == "c1_m6":
        nodes = [_op("prepare", ["bug_report_text", "repo_tree", "original_files", "feedback",
                                 "new_test_file", *extra], ["bug_report"]),
                 _agent("emit", ["bug_report_text", "emit_scope", "feedback", "repo_tree",
                                 "source_context"], ["emit"]),
                 _op("materialise", ["files"], call="refactory_dsh.repo_change:materialise_node"),
                 _gate("check", ["feedback", "attempts_used", "explanation"]),
                 _op("report", ["result"])]
        edges = [("prepare", "emit", None), ("emit", "materialise", None),
                 ("materialise", "check", None), ("check", "emit", "reloop"),
                 ("check", "report", "proceed")]
    else:
        nodes = [_op("prepare", ["repo_path", "defect_report", "file_count", "feedback", *extra],
                     ["bug_report"]),
                 _agent("emit", ["defect_report", "feedback", "repo_manifest"], ["check_script"]),
                 _gate("validate", ["check_catches_defect", "attempts_used"]),
                 _op("report", ["result"])]
        edges = [("prepare", "emit", None), ("emit", "validate", None),
                 ("validate", "emit", "reloop"), ("validate", "report", "proceed")]
    return json.dumps({
        "considered": [{"approach": "one", "why_not": ""}, {"approach": "two", "why_not": "x"}],
        "chosen": "one", "why": "simplest", "will_not": [], "closest_existing": "none",
        "knobs": [{"name": "bug_report", "kind": "str", "default": "", "description": "report"}],
        "nodes": nodes,
        "edges": [{"source": a, "target": b, "condition": c} for a, b, c in edges],
        "start": "prepare", "score": "result", "findings": {},
    })
