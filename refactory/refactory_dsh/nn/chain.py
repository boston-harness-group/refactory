"""Chain: a mode built from other modes (its components).

A chain declares its components, wires them together, and compiles to one flat
graph that both runtimes run unchanged.  The outer loop optimises it on both
edit routes; the provenance on each node says which component it came from.

    from refactory_dsh import nn
    from refactory_dsh.nn.chain import Chain, Component

    class Pipeline(nn.Mode):
        name = "pipeline"

        @classmethod
        def declare(cls):
            return {"qc_threshold": nn.Knob(0.8, "float", lo=0.5, hi=1.0)}

        def build(self):
            chain = Chain(self)
            chain.add(Component("qc", "ingest/qc",
                                knobs={"threshold": "qc_threshold"}))
            chain.add(Component("analyze", "analysis/run"))
            return chain.compile()

        def score(self, run):
            return run.facts.get("analyze__accuracy", 0.0)
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Mapping

from .graph import Edge, Graph, GraphError, Node
from .package import _BARE

if TYPE_CHECKING:
    from .mode import Mode

SEP = "__"


class ChainError(GraphError):
    """A chain declaration or compilation is not valid."""


class Component:
    """One component of a chain: a named reference to a mode.

    ``knobs`` maps the component mode's knob names to the chain mode's knob
    names (a chain mode's ``declare()`` exposes them).  ``wire`` overrides the
    default sequential port wiring: ``{"input_port": "other_component.port"}``.
    """

    def __init__(
        self,
        name: str,
        mode_id: str,
        *,
        knobs: dict[str, str] | None = None,
        wire: dict[str, str] | None = None,
    ) -> None:
        if not _BARE.match(name or ""):
            raise ChainError(
                f"component name {name!r} must match [a-z][a-z0-9_]* "
                "(lower-case, no double underscores)"
            )
        if SEP in name:
            raise ChainError(
                f"component name {name!r} must not contain {SEP!r}: "
                "the first __ always splits component from inner name"
            )
        from .package import split
        split(mode_id)
        self.name = name
        self.mode_id = mode_id
        self.knobs = dict(knobs or {})
        self.wire = dict(wire or {})


def _load_component_mode(mode_id: str) -> "Mode":
    """Load a component's mode class from the registry and instantiate it."""
    from .package import split
    from ..registry import load

    pkg_name, mode_name = split(mode_id)
    package = load(pkg_name)
    mode_cls = package.mode(mode_name)
    return mode_cls()


class Chain:
    """Builder that collects components and chain-level nodes, then compiles.

    By default, ``compile()`` loads each component's mode from the registry.
    Pass ``component_modes={name: mode_instance}`` to ``compile()`` to supply
    pre-built mode instances (for testing without registered packages).
    """

    def __init__(self, owner: Mode) -> None:
        self._owner = owner
        self._components: list[Component] = []
        self._component_names: set[str] = set()
        self._bare_nodes: list[Node] = []
        self._connections: list[tuple[str, str, str | None]] = []

    def add(self, item: Component | Node) -> None:
        if isinstance(item, Component):
            if item.name in self._component_names:
                raise ChainError(f"duplicate component name {item.name!r}")
            if any(n.id == item.name for n in self._bare_nodes):
                raise ChainError(
                    f"component name {item.name!r} collides with a chain-level node"
                )
            self._component_names.add(item.name)
            self._components.append(item)
        elif isinstance(item, Node):
            if item.id in self._component_names:
                raise ChainError(
                    f"chain-level node {item.id!r} collides with a component name"
                )
            if SEP in item.id:
                raise ChainError(
                    f"chain-level node id {item.id!r} must not contain {SEP!r}"
                )
            self._bare_nodes.append(item)
        else:
            raise ChainError(
                f"chain.add() takes a Component or Node, got {type(item).__name__}"
            )

    def connect(self, source: str, target: str, condition: str | None = None) -> None:
        self._connections.append((source, target, condition))

    def compile(
        self,
        *,
        component_modes: Mapping[str, Mode] | None = None,
    ) -> Graph:
        if not self._components:
            raise ChainError("a chain needs at least one component")

        graph = Graph()
        all_ids: set[str] = set()
        component_graphs: dict[str, Graph] = {}
        component_modes_ = dict(component_modes or {})

        for comp in self._components:
            mode = component_modes_.get(comp.name)
            if mode is None:
                mode = _load_component_mode(comp.mode_id)
            comp_graph = mode.graph()
            component_graphs[comp.name] = comp_graph
            _namespace_and_merge(graph, comp_graph, comp, all_ids)

        for node in self._bare_nodes:
            if node.id in all_ids:
                raise ChainError(
                    f"chain-level node {node.id!r} collides with a namespaced id"
                )
            all_ids.add(node.id)
            graph.add(node)

        _wire_sequential(graph, self._components, component_graphs)
        _apply_explicit_connections(graph, self._connections, self._components,
                                   self._component_names, component_graphs)
        _validate_no_duplicate_writers(graph)

        if not graph.start:
            first_comp = self._components[0]
            first_graph = component_graphs[first_comp.name]
            graph.start = _prefixed_id(first_comp.name, first_graph.start)

        return graph


# ── namespacing ───────────────────────────────────────────────────────────


def _prefixed_id(prefix: str, name: str) -> str:
    return f"{prefix}{SEP}{name}"


def _prefix_file(prefix: str, path: str) -> str:
    return f"{prefix}/{path}"


def _namespace_and_merge(
    target: Graph,
    comp_graph: Graph,
    comp: Component,
    all_ids: set[str],
) -> None:
    prefix = comp.name

    for old_id in sorted(comp_graph.nodes):
        new_id = _prefixed_id(prefix, old_id)
        if new_id in all_ids:
            raise ChainError(
                f"id collision after prefixing: {new_id!r} "
                f"(component {comp.name!r}, node {old_id!r})"
            )
        all_ids.add(new_id)
        target.add(_namespace_node(comp_graph.nodes[old_id], prefix, comp))

    for edge in comp_graph.edges:
        target.connect(
            _prefixed_id(prefix, edge.source),
            _prefixed_id(prefix, edge.target),
            edge.condition,
        )


def _namespace_node(node: Node, prefix: str, comp: Component) -> Node:
    knob_map = comp.knobs

    new_knobs = tuple(
        knob_map.get(k, _prefixed_id(prefix, k)) for k in node.knobs
    )
    new_reads = tuple(_prefix_file(prefix, f) for f in node.reads)
    new_required_reads = tuple(_prefix_file(prefix, f) for f in node.required_reads)
    new_writes = tuple(_prefix_file(prefix, f) for f in node.writes)
    new_produces = tuple(_prefixed_id(prefix, f) for f in node.produces)
    new_inputs = tuple(_prefixed_id(prefix, f) for f in node.inputs)
    new_feedback_keys = tuple(_prefixed_id(prefix, f) for f in node.feedback_keys)
    new_targets = tuple(_prefixed_id(prefix, t) for t in node.targets)
    new_optional_targets = tuple(
        _prefixed_id(prefix, t) for t in node.optional_targets
    )
    new_sources = tuple(_prefixed_id(prefix, s) for s in node.sources)
    new_subgraph_entry = (
        _prefixed_id(prefix, node.subgraph_entry) if node.subgraph_entry else ""
    )
    new_subgraph_exit = (
        _prefixed_id(prefix, node.subgraph_exit) if node.subgraph_exit else ""
    )
    new_parallelism_knob = (
        knob_map.get(node.parallelism_knob,
                     _prefixed_id(prefix, node.parallelism_knob))
        if node.parallelism_knob else ""
    )
    new_field_bindings = tuple(
        (field, knob_map.get(knob, _prefixed_id(prefix, knob)))
        for field, knob in node.field_bindings
    )
    new_knob_outputs = None
    if node.knob_outputs is not None:
        new_knob_outputs = {}
        for out_name, knob_names in node.knob_outputs.items():
            new_out = (
                _prefixed_id(prefix, out_name)
                if out_name in node.produces
                else _prefix_file(prefix, out_name)
            )
            new_knob_outputs[new_out] = tuple(
                knob_map.get(k, _prefixed_id(prefix, k)) for k in knob_names
            )

    provenance = {"component": comp.name, "mode_id": comp.mode_id}

    return replace(
        node,
        id=_prefixed_id(prefix, node.id),
        knobs=new_knobs,
        reads=new_reads,
        required_reads=new_required_reads,
        writes=new_writes,
        produces=new_produces,
        inputs=new_inputs,
        feedback_keys=new_feedback_keys,
        targets=new_targets,
        optional_targets=new_optional_targets,
        sources=new_sources,
        subgraph_entry=new_subgraph_entry,
        subgraph_exit=new_subgraph_exit,
        parallelism_knob=new_parallelism_knob,
        field_bindings=new_field_bindings,
        knob_outputs=new_knob_outputs,
        provenance=provenance,
    )


# ── wiring ────────────────────────────────────────────────────────────────


def _wire_sequential(
    graph: Graph,
    components: list[Component],
    component_graphs: dict[str, Graph],
) -> None:
    for i in range(len(components) - 1):
        curr = components[i]
        nxt = components[i + 1]
        curr_graph = component_graphs[curr.name]
        nxt_graph = component_graphs[nxt.name]
        curr_terminals = curr_graph.terminals()
        if not curr_terminals:
            continue
        source = _prefixed_id(curr.name, curr_terminals[0])
        target = _prefixed_id(nxt.name, nxt_graph.start)
        if source in graph.nodes and target in graph.nodes:
            graph.connect(source, target)


def _apply_explicit_connections(
    graph: Graph,
    connections: list[tuple[str, str, str | None]],
    components: list[Component],
    component_names: set[str],
    component_graphs: dict[str, Graph],
) -> None:
    for source, target, condition in connections:
        src_id = _resolve_ref(source, graph, components, component_names,
                              component_graphs)
        tgt_id = _resolve_ref(target, graph, components, component_names,
                              component_graphs)
        graph.connect(src_id, tgt_id, condition)


def _resolve_ref(
    ref: str,
    graph: Graph,
    components: list[Component],
    component_names: set[str],
    component_graphs: dict[str, Graph],
) -> str:
    if ref in graph.nodes:
        return ref
    for comp in components:
        prefixed = _prefixed_id(comp.name, ref)
        if prefixed in graph.nodes:
            return prefixed
    if ref in component_names:
        for comp in components:
            if comp.name == ref:
                return _prefixed_id(comp.name, component_graphs[comp.name].start)
    raise ChainError(f"connect references unknown node {ref!r}")


# ── validation ────────────────────────────────────────────────────────────


def _validate_no_duplicate_writers(graph: Graph) -> None:
    writers: dict[str, list[str]] = {}
    for node in graph.nodes.values():
        for name in node.writes:
            writers.setdefault(name, []).append(node.id)
        for name in node.produces:
            writers.setdefault(name, []).append(node.id)
    dupes = {name: nodes for name, nodes in writers.items() if len(nodes) > 1}
    if dupes:
        first = next(iter(dupes))
        raise ChainError(
            f"duplicate writers for {first!r}: {dupes[first]}"
        )
