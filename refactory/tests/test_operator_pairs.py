"""Every pair of core operators, one after the other, on three pipelines.

One operator is applied to a step, then every operator to that same step, to the step
next to it and to the steps the first one added, through the outer loop's own attempt.
Whatever is accepted must be a pipeline that runs as it should: every agent's prompt
renders with no slot left (a quoted prompt among them: ``{{knob | filled}}``), a sealed
step has in its workspace every file its prompt names that is there by then, the
pipeline's own steps run as they did, each added agent runs the way the pipeline's
agents do (their backend, timeout, retry and bound limits), and the text an edit gives
a step is in a prompt.
"""

from __future__ import annotations

import copy
import re
from pathlib import PurePosixPath
from types import SimpleNamespace
from typing import Any

import pytest

from refactory_dsh.nn.core_ops import CORE_OPS
from refactory_dsh.nn.executor.context import render
from refactory_dsh.nn.graph import Graph
from refactory_dsh.nn.validate import ANY_SLOT, template_names
from refactory_dsh.optim import Candidate, Optimizer, Proposal
from conftest import seed_candidate
from refactory_dsh.workspace import is_sealed, sealed_backend

import structure_fuzz as sf

def _steps_mode():
    from refactory_packages.spreadsheetbench_v2 import steps_mode

    return steps_mode.Steps()


#: The pipelines: the mode, the step the first operator works on and the one next to it,
#: and the tools a new agent names (a sealed pipeline's steps run tools).
PIPELINES = {
    "sealed steps": (_steps_mode, "plan", "implement", ["bash"]),
    "plain prompts": (lambda: sf.seeds()["livemath_skill_graph"].mode(), "compare", "decide", None),
    "knob prompts": (lambda: sf.seeds()["fuzz_draft_review"].mode(), "review", "finalize", None),
}
#: How many of the twelve operators are accepted after each first one, at least, per
#: pipeline (a fallback needs a per-item pass, a map a list to run over): the test is not
#: passing because everything was refused.
ACCEPTED_AT_LEAST = {
    "sealed steps": {"insert": 10, "remove": 10, "parallelize": 12, "serialize": 10,
                     "branch": 12, "rewire": 9, "loop": 9, "route": 10, "split": 9,
                     "merge": 9, "fallback": 10, "map": 10},
    "plain prompts": {"insert": 12, "remove": 11, "parallelize": 11, "serialize": 12,
                      "branch": 12, "rewire": 10, "loop": 11, "route": 12, "split": 11,
                      "merge": 10, "fallback": 12},
    "knob prompts": {"insert": 9, "remove": 11, "parallelize": 11, "serialize": 9,
                     "branch": 11, "rewire": 8, "loop": 8, "route": 9, "split": 8,
                     "merge": 9, "map": 9},
}

SETTINGS = ("role", "route", "timeout_s", "retry")


def _agent(text: str, tools: list[str] | None, **more: Any) -> dict[str, Any]:
    return {"kind": "agent", "text": text, **({"tools": list(tools)} if tools else {}), **more}


def _edits(op: str, state: dict, step: str, tools: list[str] | None) -> list[dict]:
    """The forms of ``op`` on ``step`` in the pipeline ``state``."""
    graph = Graph.from_state(state["graph"])
    forks = sorted(n.id for n in graph.nodes.values() if n.kind == "fork")
    after = sorted(e.target for e in graph.out_edges(step)) if step in graph.nodes else []
    before = sorted(e.source for e in graph.in_edges(step)) if step in graph.nodes else []
    if op == "insert":
        return [{"op": "insert", "after": step, **_agent("Review it.", tools)},
                {"op": "insert", "before": step, **_agent("Prepare it.", tools)}]
    if op == "remove":
        return [{"op": "remove", "step": step}]
    if op == "parallelize":
        return [{"op": "parallelize", "steps": [step], "copies": 2},
                {"op": "parallelize", "after": step,
                 "new": [_agent("One way.", tools), _agent("Another way.", tools)]}]
    if op == "serialize":
        return [{"op": "serialize", "fork": fork} for fork in forks]
    if op == "branch":
        return [{"op": "branch", "fork": fork, **_agent("One more way.", tools)}
                for fork in forks]
    if op == "rewire":
        return [{"op": "rewire", "step": step, "sees": ["task", *before[:1]]},
                {"op": "rewire", "step": step, "sees": ["task", *before[:1]],
                 "text": "Do it from these."}]
    if op == "loop":
        return [{"op": "loop", "step": step, "judge": "agent", "text": "Check it.",
                 **({"tools": list(tools)} if tools else {})}]
    if op == "route":
        return [{"op": "route", "after": step, "judge": "agent", "text": "Choose.",
                 **({"tools": list(tools)} if tools else {})}]
    if op == "split":
        return [{"op": "split", "step": step,
                 "into": [_agent("The first part.", None), _agent("The second part.", None)]}]
    if op == "merge":
        return [{"op": "merge", "steps": pair, "text": "Both parts."}
                for pair in ([[step, a] for a in after[:1]] + [[b, step] for b in before[:1]])]
    if op == "fallback":
        return [{"op": "fallback", "step": step, **_agent("A simpler way.", tools)}]
    if op == "map":
        return [{"op": "map", "after": step, "over": step, "text": "Do this one.", "max": 2,
                 "combine": _agent("Put them together.", tools),
                 **({"tools": list(tools)} if tools else {})}]
    raise AssertionError(op)


class Pipeline:
    def __init__(self, name: str) -> None:
        make, self.step, self.next, self.tools = PIPELINES[name]
        self.mode = make()
        self.seed = seed_candidate(self.mode)
        self.optimizer = Optimizer()
        self.optimizer.sealed_tools = (True, "")
        self.graph = Graph.from_state(self.seed.state["graph"])
        agents = [n.to_state() for n in self.graph.nodes.values() if n.kind == "agent"]
        #: What every agent of the pipeline has alike: how an added agent runs too.
        self.knobs = _values(self.seed.state)
        self.alike = {key: _setting(agents[0], key, self.knobs)
                      for key in (*SETTINGS, "limits", "backend")
                      if all(_setting(a, key, self.knobs) == _setting(agents[0], key, self.knobs)
                             for a in agents)}

    def attempt(self, parent: Candidate, edit: dict) -> Candidate | list[str]:
        return self.optimizer.attempt(
            Proposal(edits=[copy.deepcopy(edit)]), parent, self.mode.invariants(), True, (),
            protected=self.mode.edit_protected(), record=False)

    def problems(self, state: dict) -> list[str]:
        """What is wrong with the accepted pipeline ``state``; nothing, when it is right."""
        graph = Graph.from_state(state["graph"])
        knobs = _values(state)
        out = []
        for node in graph.nodes.values():
            if node.kind != "agent":
                continue
            texts = [str(node.bound(field, knobs) or "")
                     for field in ("system_prompt_template", "prompt_template")]
            names = set().union(*(template_names(text) for text in texts))
            for text in list(texts):
                for name in ANY_SLOT.findall(text):
                    if isinstance(knobs.get(name[0]), str):
                        names |= template_names(knobs[name[0]])
            ctx = SimpleNamespace(knobs=knobs, facts={n: "x" for n in names if n not in knobs})
            sent = [render(text, ctx) for text in texts]
            left = sorted({m.group(0) for text in sent for m in ANY_SLOT.finditer(text)
                           if m.group(2) or m.group(1) in knobs})
            if left:
                out.append(f"{node.id}: its prompt is sent with {left} unfilled")
            if is_sealed(node):
                # What a quoted step received, the step that quotes it has too: each file
                # the quote names that its step reads.
                has = {PurePosixPath(path).name for path in (*node.reads, *node.writes)}
                for quoted in {m.group(1) for text in texts for m in ANY_SLOT.finditer(text)
                               if m.group(2) and isinstance(knobs.get(m.group(1)), str)}:
                    lacks = sorted(
                        name for owner in graph.nodes.values()
                        if quoted in dict(owner.field_bindings).values()
                        for name in owner.reads
                        if PurePosixPath(name).name not in has
                        and re.search(r"(?<![\w./-])" + re.escape(PurePosixPath(name).name)
                                      + r"(?![\w-]|\.\w)", knobs[quoted]))
                    if lacks:
                        out.append(f"{node.id}: the prompt it quotes ({quoted}) names {lacks}, "
                                   "not in its workspace")
            was = self.graph.nodes.get(node.id)
            for key, value in self.alike.items():
                if was is not None and was.kind == "agent":
                    value = _setting(was.to_state(), key, self.knobs)
                elif key == "backend" and not node.tools and not self.tools:
                    continue
                now = _setting(node.to_state(), key, knobs)
                if now != value:
                    out.append(f"{node.id}: its {key} is {now!r}, not {value!r}")
        return out


def _values(state: dict) -> dict[str, Any]:
    return {name: entry.get("value") for name, entry in (state.get("knobs") or {}).items()}


def _setting(node: dict, key: str, knobs: dict | None = None) -> Any:
    if key == "limits":
        # Each limit by its value: a copy of a step holds it in a knob of its own.
        return sorted((pair[0], (knobs or {}).get(pair[1], pair[1]))
                      for pair in node.get("field_bindings") or ()
                      if str(pair[0]).startswith("route."))
    if key == "backend":
        return sealed_backend(node.get("tools") or ()) if node.get("tools") else None
    return node.get(key)


def _unsaid(edit: Any, state: dict) -> list[str]:
    """The texts ``edit`` gives its steps that no prompt of the pipeline ``state`` holds."""
    texts: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            texts.extend(v for k, v in value.items() if k == "text" and isinstance(v, str))
            for inner in value.values():
                walk(inner)
        elif isinstance(value, list):
            for inner in value:
                walk(inner)

    walk(edit)
    held = [str(v) for v in _values(state).values()] + [
        str(node.get(field) or "") for node in state["graph"]["nodes"].values()
        for field in ("prompt_template", "system_prompt_template")]
    return [f"no prompt holds the edit's text {text!r}" for text in texts
            if not any(text in prompt for prompt in held)]


def _added(pipeline: Pipeline, candidate: Candidate) -> list[str]:
    return sorted(set(candidate.state["graph"]["nodes"]) - set(pipeline.graph.nodes))


def pairs(pipeline: Pipeline, first: str) -> tuple[set[str], list[str]]:
    """``first`` on the pipeline's step or the one next to it, then every operator on
    those two and on what ``first`` added: the operators accepted after it, and what is
    wrong with any accepted pipeline."""
    wrong: list[str] = []
    accepted: set[str] = set()
    starts = [pipeline.seed]
    if first in ("serialize", "branch", "remove"):  # they need a fork, or a step to spare
        starts = [made for edit in _edits("parallelize", pipeline.seed.state, pipeline.step,
                                          pipeline.tools)
                  for made in [pipeline.attempt(pipeline.seed, edit)]
                  if isinstance(made, Candidate)]
    for start in starts:
        for edit in [e for at in (pipeline.step, pipeline.next, *_added(pipeline, start))
                     for e in _edits(first, start.state, at, pipeline.tools)]:
            one = pipeline.attempt(start, edit)
            if not isinstance(one, Candidate):
                continue
            wrong += [f"{edit}: {p}"
                      for p in pipeline.problems(one.state) + _unsaid(edit, one.state)]
            for second in CORE_OPS:
                for target in [pipeline.step, pipeline.next, *_added(pipeline, one)]:
                    for then in _edits(second, one.state, target, pipeline.tools):
                        two = pipeline.attempt(one, then)
                        if isinstance(two, Candidate):
                            accepted.add(second)
                            wrong += [f"{edit}, then {then}: {p}" for p in
                                      pipeline.problems(two.state) + _unsaid(then, two.state)]
    return accepted, wrong


@pytest.mark.parametrize("first", CORE_OPS)
@pytest.mark.parametrize("name", PIPELINES)
def test_two_operators_in_a_row_leave_a_pipeline_that_runs_as_it_should(name, first):
    accepted, wrong = pairs(Pipeline(name), first)
    assert not wrong, "\n".join(sorted(set(wrong))[:40])
    # Not passing because everything was refused.
    assert len(accepted) >= ACCEPTED_AT_LEAST[name].get(first, 0), sorted(accepted)
