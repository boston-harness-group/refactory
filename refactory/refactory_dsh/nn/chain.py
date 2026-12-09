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

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, Mapping

from .graph import Edge, Graph, GraphError, Node
from .package import _BARE

if TYPE_CHECKING:
    from .mode import Mode

SEP = "__"


# ── state contract ───────────────────────────────────────────────────────


@dataclass(frozen=True)
class StateContract:
    """Preconditions, postconditions and capabilities on a component."""

    requires: frozenset[str] = frozenset()
    produces: frozenset[str] = frozenset()
    capabilities: tuple[str, ...] = ()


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
        contract: StateContract | None = None,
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
        self.contract = contract or StateContract()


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
        self._compiled_modes: dict[str, Mode] = {}

    def add(self, item: Component | Node | _ParallelSpec | _ConditionalSpec | _LoopSpec) -> None:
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
        elif isinstance(item, (_ParallelSpec, _ConditionalSpec, _LoopSpec)):
            for comp in _spec_components(item):
                if comp.name in self._component_names:
                    raise ChainError(f"duplicate component name {comp.name!r}")
                self._component_names.add(comp.name)
            self._components.append(item)  # type: ignore[arg-type]
        else:
            raise ChainError(
                f"chain.add() takes a Component, Node or composition spec, "
                f"got {type(item).__name__}"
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

        all_components = self._all_components()
        if all_components:
            _validate_contracts(all_components)

        graph = Graph()
        all_ids: set[str] = set()
        component_graphs: dict[str, Graph] = {}
        component_modes_ = dict(component_modes or {})

        # Track entries and exits for sequential wiring across items.
        item_entries: list[str] = []
        item_exits: list[str] = []

        for item in self._components:
            if isinstance(item, Component):
                mode = component_modes_.get(item.name)
                if mode is None:
                    mode = _load_component_mode(item.mode_id)
                self._compiled_modes[item.name] = mode
                comp_graph = mode.graph()
                component_graphs[item.name] = comp_graph
                _namespace_and_merge(graph, comp_graph, item, all_ids)
                entry = _prefixed_id(item.name, comp_graph.start)
                terminals = comp_graph.terminals()
                exit_id = _prefixed_id(item.name, terminals[0]) if terminals else entry
                item_entries.append(entry)
                item_exits.append(exit_id)
            elif isinstance(item, (_ParallelSpec, _ConditionalSpec, _LoopSpec)):
                entry, exit_id = _compile_spec(
                    item, self, graph, all_ids, component_graphs, component_modes_)
                item_entries.append(entry)
                item_exits.append(exit_id)

        for node in self._bare_nodes:
            if node.id in all_ids:
                raise ChainError(
                    f"chain-level node {node.id!r} collides with a namespaced id"
                )
            all_ids.add(node.id)
            graph.add(node)

        # Wire items sequentially.
        for i in range(len(item_exits) - 1):
            source = item_exits[i]
            target = item_entries[i + 1]
            if source in graph.nodes and target in graph.nodes:
                graph.connect(source, target)

        # Apply wire= overrides for plain components.
        plain_comps = [c for c in self._components if isinstance(c, Component)]
        _apply_wires(graph, plain_comps, self._component_names,
                     component_graphs)
        _apply_explicit_connections(graph, self._connections, plain_comps,
                                   self._component_names, component_graphs)
        _validate_no_duplicate_writers(graph)

        if item_entries:
            graph.start = item_entries[0]

        self._owner._chain = self  # type: ignore[attr-defined]
        return graph

    # ── aggregated metadata from components ──────────────────────────────

    def _all_components(self) -> list[Component]:
        """Flatten every Component from the items list (top-level and nested in specs)."""
        result: list[Component] = []
        for item in self._components:
            if isinstance(item, Component):
                result.append(item)
            elif isinstance(item, (_ParallelSpec, _ConditionalSpec, _LoopSpec)):
                result.extend(_spec_components(item))
        return result

    def protected_nodes(self) -> tuple[str, ...]:
        result: list[str] = []
        for comp in self._all_components():
            mode = self._compiled_modes.get(comp.name)
            if mode is not None:
                for nid in mode.protected_nodes():
                    result.append(_prefixed_id(comp.name, nid))
        return tuple(result)

    def grader_nodes(self) -> tuple[str, ...]:
        result: list[str] = []
        for comp in self._all_components():
            mode = self._compiled_modes.get(comp.name)
            if mode is not None:
                for nid in mode.grader_nodes():
                    result.append(_prefixed_id(comp.name, nid))
        return tuple(result)

    def invariants(self) -> tuple:
        from .validate import Invariant
        result: list[Invariant] = []
        for comp in self._all_components():
            mode = self._compiled_modes.get(comp.name)
            if mode is not None:
                for inv in mode.invariants():
                    prefix = comp.name
                    original_check = inv.check

                    def _make_check(orig_check, pfx):
                        def check(graph, values):
                            return orig_check(graph, values)
                        return check

                    result.append(Invariant(
                        name=_prefixed_id(prefix, inv.name),
                        description=f"[{prefix}] {inv.description}",
                        check=_make_check(original_check, prefix),
                    ))
        return tuple(result)

    def memory_declarations(self) -> list[dict[str, Any]]:
        from .declarations import Memory
        result: list[dict[str, Any]] = []
        for comp in self._all_components():
            mode = self._compiled_modes.get(comp.name)
            if mode is not None:
                for mem in mode.memory_declarations():
                    prefixed = Memory(
                        namespace=_prefixed_id(comp.name, mem.namespace),
                        kind=mem.kind,
                        retention=mem.retention,
                        description=f"[{comp.name}] {mem.description}",
                    )
                    result.append(prefixed.to_state())
        return result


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

    # Build renames so the component's unchanged op code works with
    # namespaced declarations. Maps original name → namespaced name.
    # For nested chains, compose: if the inner chain already maps
    # "accuracy" → "step__accuracy", the outer chain updates the
    # value to "first__step__accuracy", keeping the original key.
    old_renames: dict[str, dict[str, str | None]] = dict(node.renames or {})
    old_file_map = dict(old_renames.get("files") or {})
    old_read_map = dict(old_renames.get("reads") or {})
    old_fact_map = dict(old_renames.get("facts") or {})
    # Invert: old namespaced value → original key
    inv_files = {v: k for k, v in old_file_map.items() if v is not None}
    inv_reads = {v: k for k, v in old_read_map.items() if v is not None}
    inv_facts = {v: k for k, v in old_fact_map.items() if v is not None}
    file_renames: dict[str, str | None] = {}
    read_renames: dict[str, str | None] = {}
    fact_renames: dict[str, str | None] = {}
    for orig, ns in zip(node.writes, new_writes):
        if orig != ns:
            original_key = inv_files.get(orig, orig)
            file_renames[original_key] = ns
    for orig, ns in zip(node.reads, new_reads):
        if orig != ns:
            original_key = inv_reads.get(orig, orig)
            read_renames[original_key] = ns
    for orig, ns in zip(node.produces, new_produces):
        if orig != ns:
            original_key = inv_facts.get(orig, orig)
            fact_renames[original_key] = ns
    built_renames: dict[str, dict[str, str | None]] = {}
    if file_renames:
        built_renames["files"] = file_renames
    if read_renames:
        built_renames["reads"] = read_renames
    if fact_renames:
        built_renames["facts"] = fact_renames

    # Nested chains: compose the provenance path.
    if node.provenance:
        provenance = {
            "component": f"{comp.name}.{node.provenance['component']}",
            "mode_id": node.provenance["mode_id"],
        }
    else:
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
        renames=built_renames or None,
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


def _apply_wires(
    graph: Graph,
    components: list[Component],
    component_names: set[str],
    component_graphs: dict[str, Graph],
) -> None:
    """Apply ``wire=`` overrides: each entry maps a local input name to a
    ``component.port`` that supplies the value."""
    comp_outputs: dict[str, set[str]] = {}
    for comp in components:
        cg = component_graphs[comp.name]
        outputs: set[str] = set()
        for node in cg.nodes.values():
            for w in node.writes:
                outputs.add(w)
            for p in node.produces:
                outputs.add(p)
        comp_outputs[comp.name] = outputs

    for comp in components:
        if not comp.wire:
            continue
        cg = component_graphs[comp.name]
        all_inputs: set[str] = set()
        for node in cg.nodes.values():
            for r in node.reads:
                all_inputs.add(r)
            for inp in node.inputs:
                all_inputs.add(inp)
        for local_input, source_ref in comp.wire.items():
            if local_input not in all_inputs:
                raise ChainError(
                    f"wire on component {comp.name!r}: {local_input!r} is not "
                    f"a declared input (reads or inputs) of any node in "
                    f"{comp.mode_id!r}"
                )
            if "." not in source_ref:
                raise ChainError(
                    f"wire on component {comp.name!r}: {source_ref!r} must be "
                    f"'component.port'"
                )
            src_comp_name, src_port = source_ref.split(".", 1)
            if src_comp_name not in component_names:
                raise ChainError(
                    f"wire on component {comp.name!r}: source component "
                    f"{src_comp_name!r} does not exist"
                )
            if src_port not in comp_outputs[src_comp_name]:
                raise ChainError(
                    f"wire on component {comp.name!r}: port {src_port!r} is not "
                    f"a declared output of component {src_comp_name!r}"
                )
            _apply_single_wire(graph, comp.name, local_input, src_comp_name,
                               src_port, component_graphs)


def _apply_single_wire(
    graph: Graph,
    target_comp: str,
    local_input: str,
    source_comp: str,
    source_port: str,
    component_graphs: dict[str, Graph],
) -> None:
    """Rewrite a single wire: replace each node's reference to the local input
    with the source component's namespaced port."""
    target_cg = component_graphs[target_comp]
    source_cg = component_graphs[source_comp]

    is_fact = source_port in {p for n in source_cg.nodes.values() for p in n.produces}
    is_file = source_port in {w for n in source_cg.nodes.values() for w in n.writes}

    namespaced_local = (_prefixed_id(target_comp, local_input) if is_fact
                        else _prefix_file(target_comp, local_input))
    namespaced_source = (_prefixed_id(source_comp, source_port) if is_fact
                         else _prefix_file(source_comp, source_port))

    for node_id in list(graph.nodes):
        node = graph.nodes[node_id]
        if not node_id.startswith(target_comp + SEP):
            continue
        changed = False
        new_reads = node.reads
        new_inputs = node.inputs
        new_required_reads = node.required_reads
        renames = dict(node.renames or {})

        if is_file and namespaced_local in node.reads:
            new_reads = tuple(
                namespaced_source if r == namespaced_local else r
                for r in node.reads
            )
            if namespaced_local in node.required_reads:
                new_required_reads = tuple(
                    namespaced_source if r == namespaced_local else r
                    for r in node.required_reads
                )
            read_renames = dict(renames.get("reads") or {})
            read_renames[local_input] = namespaced_source
            renames["reads"] = read_renames
            changed = True

        if is_fact and namespaced_local in node.inputs:
            new_inputs = tuple(
                namespaced_source if i == namespaced_local else i
                for i in node.inputs
            )
            fact_reads = dict(renames.get("fact_reads") or {})
            fact_reads[local_input] = namespaced_source
            renames["fact_reads"] = fact_reads
            changed = True

        if changed:
            graph.nodes[node_id] = replace(
                node,
                reads=new_reads,
                inputs=new_inputs,
                required_reads=new_required_reads,
                renames=renames or None,
            )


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


def _merge_contracts(components: list[Component]) -> StateContract:
    """Merge contracts as RF does: union requires, union produces, requires minus produces."""
    requires: set[str] = set()
    produces: set[str] = set()
    capabilities: list[str] = []
    seen_caps: set[str] = set()

    for comp in components:
        requires |= comp.contract.requires
        produces |= comp.contract.produces
        for cap in comp.contract.capabilities:
            if cap not in seen_caps:
                capabilities.append(cap)
                seen_caps.add(cap)

    requires -= produces

    return StateContract(
        requires=frozenset(requires),
        produces=frozenset(produces),
        capabilities=tuple(capabilities),
    )


def _validate_contracts(components: list[Component]) -> None:
    """Check that every component's requirements are satisfied by earlier components
    or the chain's own declared requirements."""
    available: set[str] = set()
    for comp in components:
        unsatisfied = comp.contract.requires - available
        if unsatisfied:
            raise ChainError(
                f"component {comp.name!r} requires {sorted(unsatisfied)} "
                f"but no earlier component produces them"
            )
        available |= comp.contract.produces


# ── composition API ──────────────────────────────────────────────────────


def parallel(
    *components: Component,
    join: Literal["concatenate", "best_score", "all_must_pass"] = "concatenate",
    verdict_fact: str | None = None,
    score_fact: str | None = None,
) -> _ParallelSpec:
    """Declare components to run in parallel with a fork/join structure.

    Compiles to existing fork and join nodes; no runtime changes needed.
    For ``all_must_pass``, pass ``verdict_fact`` naming the fact each branch
    produces that holds its verdict.
    For ``best_score``, pass ``score_fact`` naming the fact each branch
    produces that holds its score.
    """
    if not components:
        raise ChainError("parallel() requires at least one component")
    if join == "all_must_pass":
        if verdict_fact is None:
            raise ChainError(
                "parallel(join='all_must_pass') requires verdict_fact=<name>")
        for comp in components:
            if verdict_fact not in comp.contract.produces:
                raise ChainError(
                    f"parallel(join='all_must_pass'): component {comp.name!r} "
                    f"does not produce {verdict_fact!r}")
    elif join == "best_score":
        if score_fact is None:
            raise ChainError(
                "parallel(join='best_score') requires score_fact=<name>")
        for comp in components:
            if score_fact not in comp.contract.produces:
                raise ChainError(
                    f"parallel(join='best_score'): component {comp.name!r} "
                    f"does not produce {score_fact!r}")
    return _ParallelSpec(list(components), join,
                         verdict_fact=verdict_fact, score_fact=score_fact)


def when(
    gate_node: Node,
    *,
    then: Component | _ParallelSpec,
    else_: Component | _ParallelSpec | None = None,
) -> _ConditionalSpec:
    """Declare a conditional: gate routes to then-branch (proceed) or else-branch (halt)."""
    if gate_node.kind != "gate":
        raise ChainError(f"when() gate must be a gate node, got {gate_node.kind!r}")
    return _ConditionalSpec(gate_node, then, else_)


def loop(
    body: Component | _ParallelSpec,
    gate_node: Node,
    *,
    max_iterations: int = 5,
) -> _LoopSpec:
    """Declare a loop: body runs, gate checks, reloop or proceed."""
    if gate_node.kind != "gate":
        raise ChainError(f"loop() gate must be a gate node, got {gate_node.kind!r}")
    return _LoopSpec(body, gate_node, max_iterations)


@dataclass
class _ParallelSpec:
    """Internal: a parallel composition waiting to be compiled."""
    components: list[Component]
    join: str
    verdict_fact: str | None = None
    score_fact: str | None = None


@dataclass
class _ConditionalSpec:
    """Internal: a conditional composition waiting to be compiled."""
    gate: Node
    then_branch: Component | _ParallelSpec
    else_branch: Component | _ParallelSpec | None


@dataclass
class _LoopSpec:
    """Internal: a loop composition waiting to be compiled."""
    body: Component | _ParallelSpec
    gate: Node
    max_iterations: int


def _spec_components(item: Component | _ParallelSpec | _ConditionalSpec | _LoopSpec) -> list[Component]:
    """Extract all Component objects from a spec tree."""
    if isinstance(item, Component):
        return [item]
    if isinstance(item, _ParallelSpec):
        return list(item.components)
    if isinstance(item, _ConditionalSpec):
        result = _spec_components(item.then_branch)
        if item.else_branch is not None:
            result += _spec_components(item.else_branch)
        return result
    if isinstance(item, _LoopSpec):
        return _spec_components(item.body)
    return []


def _compile_spec(
    spec: Component | _ParallelSpec | _ConditionalSpec | _LoopSpec | Node,
    chain: Chain,
    graph: Graph,
    all_ids: set[str],
    component_graphs: dict[str, Graph],
    component_modes_: dict[str, "Mode"],
) -> tuple[str, str]:
    """Compile a spec into the graph, returning (entry_id, exit_id)."""
    if isinstance(spec, Component):
        mode = component_modes_.get(spec.name)
        if mode is None:
            mode = _load_component_mode(spec.mode_id)
        chain._compiled_modes[spec.name] = mode
        comp_graph = mode.graph()
        component_graphs[spec.name] = comp_graph
        _namespace_and_merge(graph, comp_graph, spec, all_ids)
        entry = _prefixed_id(spec.name, comp_graph.start)
        terminals = comp_graph.terminals()
        exit_id = _prefixed_id(spec.name, terminals[0]) if terminals else entry
        return entry, exit_id

    if isinstance(spec, Node):
        if spec.id in all_ids:
            raise ChainError(f"node {spec.id!r} collides with an existing id")
        all_ids.add(spec.id)
        graph.add(spec)
        return spec.id, spec.id

    if isinstance(spec, _ParallelSpec):
        return _compile_parallel(spec, chain, graph, all_ids, component_graphs, component_modes_)

    if isinstance(spec, _ConditionalSpec):
        return _compile_conditional(spec, chain, graph, all_ids, component_graphs, component_modes_)

    if isinstance(spec, _LoopSpec):
        return _compile_loop(spec, chain, graph, all_ids, component_graphs, component_modes_)

    raise ChainError(f"unknown spec type: {type(spec).__name__}")


def _compile_parallel(
    spec: _ParallelSpec,
    chain: Chain,
    graph: Graph,
    all_ids: set[str],
    component_graphs: dict[str, Graph],
    component_modes_: dict[str, "Mode"],
) -> tuple[str, str]:
    """Compile a parallel spec into fork/join nodes."""
    comp_names = "_".join(c.name for c in spec.components)
    fork_id = f"fork_{comp_names}"
    join_id = f"join_{comp_names}"

    if fork_id in all_ids or join_id in all_ids:
        raise ChainError(f"fork/join id collision: {fork_id!r} or {join_id!r}")

    branch_entries: list[str] = []
    branch_exits: list[str] = []

    for comp in spec.components:
        entry, exit_id = _compile_spec(comp, chain, graph, all_ids, component_graphs, component_modes_)
        branch_entries.append(entry)
        branch_exits.append(exit_id)

    fork_node = Node(fork_id, "fork", targets=tuple(branch_entries))
    join_sources = tuple(branch_exits)
    join_node = Node(join_id, "join", sources=join_sources)

    all_ids.add(fork_id)
    all_ids.add(join_id)
    graph.add(fork_node)
    graph.add(join_node)
    graph.connect(fork_id, join_id)
    for exit_id in branch_exits:
        graph.connect(exit_id, join_id)

    final_exit = join_id

    if spec.join == "all_must_pass":
        verdict_facts = [
            _prefixed_id(comp.name, spec.verdict_fact)
            for comp in spec.components
        ]
        gate_id = f"gate_all_must_pass_{comp_names}"
        exit_amp_id = f"exit_all_must_pass_{comp_names}"
        if gate_id in all_ids or exit_amp_id in all_ids:
            raise ChainError(f"gate id collision: {gate_id!r}")
        all_ids.add(gate_id)
        all_ids.add(exit_amp_id)
        import json as _json
        gate_node = Node(
            gate_id, "gate", gate_kind="fn",
            evaluator=ALL_MUST_PASS_CALL,
            inputs=tuple(verdict_facts),
            notes=_json.dumps({"verdict_facts": verdict_facts}),
            max_iterations=1,
        )
        exit_node = Node(exit_amp_id, "op", call=NOOP_CALL, writes=())
        graph.add(gate_node)
        graph.add(exit_node)
        graph.connect(join_id, gate_id)
        graph.connect(gate_id, exit_amp_id, "proceed")
        final_exit = exit_amp_id

    elif spec.join == "best_score":
        score_facts = [
            _prefixed_id(comp.name, spec.score_fact)
            for comp in spec.components
        ]
        op_id = f"best_score_{comp_names}"
        if op_id in all_ids:
            raise ChainError(f"op id collision: {op_id!r}")
        all_ids.add(op_id)
        import json as _json
        best_node = Node(
            op_id, "op",
            call=BEST_SCORE_CALL,
            inputs=tuple(score_facts),
            notes=_json.dumps({"score_facts": score_facts}),
            produces=("best_branch", "best_score"),
        )
        graph.add(best_node)
        graph.connect(join_id, op_id)
        final_exit = op_id

    return fork_id, final_exit


def _compile_conditional(
    spec: _ConditionalSpec,
    chain: Chain,
    graph: Graph,
    all_ids: set[str],
    component_graphs: dict[str, Graph],
    component_modes_: dict[str, "Mode"],
) -> tuple[str, str]:
    """Compile a conditional (when) spec into gate + branches."""
    gate = spec.gate
    if gate.id in all_ids:
        raise ChainError(f"gate id {gate.id!r} collides with an existing id")
    all_ids.add(gate.id)
    graph.add(gate)

    comp_names = "cond"
    exit_id = f"join_{comp_names}_{gate.id}"
    exit_node = Node(exit_id, "op", call=NOOP_CALL, writes=())
    all_ids.add(exit_id)
    graph.add(exit_node)

    then_entry, then_exit = _compile_spec(
        spec.then_branch, chain, graph, all_ids, component_graphs, component_modes_)
    graph.connect(gate.id, then_entry, "proceed")
    graph.connect(then_exit, exit_id)

    if spec.else_branch is not None:
        else_entry, else_exit = _compile_spec(
            spec.else_branch, chain, graph, all_ids, component_graphs, component_modes_)
        graph.connect(gate.id, else_entry, "halt")
        graph.connect(else_exit, exit_id)
    else:
        graph.connect(gate.id, exit_id, "halt")

    return gate.id, exit_id


def _compile_loop(
    spec: _LoopSpec,
    chain: Chain,
    graph: Graph,
    all_ids: set[str],
    component_graphs: dict[str, Graph],
    component_modes_: dict[str, "Mode"],
) -> tuple[str, str]:
    """Compile a loop spec: body -> gate, reloop -> body, proceed -> exit."""
    gate = replace(spec.gate, max_iterations=spec.max_iterations)
    if gate.id in all_ids:
        raise ChainError(f"gate id {gate.id!r} collides with an existing id")

    body_entry, body_exit = _compile_spec(
        spec.body, chain, graph, all_ids, component_graphs, component_modes_)

    all_ids.add(gate.id)
    graph.add(gate)

    exit_id = f"exit_{gate.id}"
    exit_node = Node(exit_id, "op", call=NOOP_CALL, writes=())
    all_ids.add(exit_id)
    graph.add(exit_node)

    graph.connect(body_exit, gate.id)
    graph.connect(gate.id, body_entry, "reloop")
    graph.connect(gate.id, exit_id, "proceed")

    return body_entry, exit_id


# ── join strategy evaluators ─────────────────────────────────────────────

ALL_MUST_PASS_CALL = "refactory_dsh.nn.chain:_all_must_pass_evaluator"
BEST_SCORE_CALL = "refactory_dsh.nn.chain:_best_score_op"
NOOP_CALL = "refactory_dsh.nn.chain:_noop_op"


def _noop_op(ctx: Any) -> None:
    """A no-op: does nothing, produces nothing."""
    return None


def _all_must_pass_evaluator(ctx: Any) -> Any:
    """Gate evaluator for all_must_pass: proceed only if every branch verdict is truthy."""
    from .executor.context import Verdict
    verdict_facts = (ctx.snippet or {}).get("verdict_facts", [])
    for fact_name in verdict_facts:
        value = ctx.facts.get(fact_name)
        if not value:
            return Verdict("halt", reason=f"{fact_name} is falsy: {value!r}")
    return Verdict("proceed", reason="all branches passed")


_all_must_pass_evaluator.by_declaration = True  # type: ignore[attr-defined]


def _best_score_op(ctx: Any) -> dict[str, Any]:
    """Op for best_score: find the branch with the highest score and set best_branch."""
    score_facts = (ctx.snippet or {}).get("score_facts", [])
    best_name = None
    best_val: float = float("-inf")
    for fact_name in score_facts:
        value = ctx.facts.get(fact_name)
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            numeric = 0.0
        if numeric > best_val:
            best_val = numeric
            best_name = fact_name
    return {"best_branch": best_name or "", "best_score": best_val}


_best_score_op.by_declaration = True  # type: ignore[attr-defined]


# ── chain show / validate ────────────────────────────────────────────────


def show_chain(state: Mapping[str, Any], protected: tuple[str, ...] = ()) -> str:
    """Render a chain's graph using the pipeline view."""
    from .pipeline_view import render
    return render(state, protected)


def validate_chain(
    chain_instance: Chain,
    component_modes: Mapping[str, "Mode"] | None = None,
) -> list[str]:
    """Validate a chain's contracts and compilation.

    Returns a list of error messages (empty if valid).
    If the chain was already compiled (via build()), only contracts are
    re-checked; a second compile is skipped.
    """
    errors: list[str] = []

    try:
        _validate_contracts(chain_instance._all_components())
    except ChainError as exc:
        errors.append(str(exc))

    if not chain_instance._compiled_modes:
        try:
            chain_instance.compile(component_modes=component_modes)
        except (ChainError, GraphError) as exc:
            errors.append(f"compilation failed: {exc}")

    return errors
