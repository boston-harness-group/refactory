"""The mode library: the ``nn`` of the harness world.

A mode is a Python class. Its architecture and parameters are a serializable
state dict, its score and its invariants are methods no optimizer can reach, and
every structural change is typed data validated before it costs anything.

    from refactory_dsh import nn

    class MyMode(nn.Mode):
        @classmethod
        def declare(cls):
            return {"rounds": nn.Knob(3, "int", lo=1, hi=8)}

        def build(self):
            graph = nn.Graph()
            graph.add(nn.Node("run", "op", call="mypkg.ops:run", knobs=("rounds",)))
            return graph

        def score(self, run):
            return float(run.facts["best"])
"""

from __future__ import annotations

from . import edits, resolve
from refactory_dsh.snippet import RUN as RUN, GATE as GATE, VERDICT as VERDICT
from .declarations import DeclarationError, Memory, Port
from .executor import (ExecutionError, Executor, ModelClient, RunContext, Step, Verdict,
                       by_declaration, declared_files, execute, fills_facts, names_matter)
from .graph import Edge, Graph, GraphError, Node
from .knob import KINDS, Knob, KnobError
from refactory_dsh.objective import Metric, Objective
from .mode import STATE_VERSION, Mode, RunResult, StateError, replace_in_knob_descriptions
from .package import Package, PackageError, check_name, mode_id, split, suggest_name
from .validate import (
    RULES,
    Invariant,
    Issue,
    declared_knobs,
    fact_produced,
    artifact_produced,
    on_path_nodes,
    produced_on_path,
    rules_text,
    validate,
    validate_state,
)

__all__ = [
    "DeclarationError",
    "Edge",
    "ExecutionError",
    "Executor",
    "GATE",
    "Graph",
    "GraphError",
    "Invariant",
    "Issue",
    "KINDS",
    "Knob",
    "KnobError",
    "Memory",
    "Metric",
    "Mode",
    "ModelClient",
    "Node",
    "Objective",
    "Package",
    "PackageError",
    "Port",
    "RUN",
    "RULES",
    "RunContext",
    "RunResult",
    "STATE_VERSION",
    "StateError",
    "Step",
    "VERDICT",
    "Verdict",
    "artifact_produced",
    "by_declaration",
    "check_name",
    "declared_files",
    "declared_knobs",
    "edits",
    "execute",
    "fact_produced",
    "fills_facts",
    "mode_id",
    "names_matter",
    "on_path_nodes",
    "produced_on_path",
    "replace_in_knob_descriptions",
    "resolve",
    "rules_text",
    "split",
    "suggest_name",
    "validate",
    "validate_state",
]
