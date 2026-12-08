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

    ``frozen=True`` keeps the component exactly as it is during outer-loop
    search: all its nodes become protected, all its knobs frozen, and the
    proposer sees it as a closed box.
    """

    def __init__(
        self,
        name: str,
        mode_id: str,
        *,
        knobs: dict[str, str] | None = None,
        wire: dict[str, str] | None = None,
        frozen: bool = False,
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
        self.frozen = bool(frozen)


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
        self._component_boundaries: dict[str, dict[str, Any]] = {}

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
            self._compiled_modes[comp.name] = mode
            comp_graph = mode.graph()
            component_graphs[comp.name] = comp_graph
            _namespace_and_merge(graph, comp_graph, comp, all_ids)
            self._component_boundaries[comp.name] = {
                "entry_id": _prefixed_id(comp.name, comp_graph.start),
                "exit_ids": [_prefixed_id(comp.name, t)
                             for t in comp_graph.terminals()],
            }

        for node in self._bare_nodes:
            if node.id in all_ids:
                raise ChainError(
                    f"chain-level node {node.id!r} collides with a namespaced id"
                )
            all_ids.add(node.id)
            graph.add(node)

        _wire_sequential(graph, self._components, component_graphs)
        _apply_wires(graph, self._components, self._component_names,
                     component_graphs)
        _apply_explicit_connections(graph, self._connections, self._components,
                                   self._component_names, component_graphs)
        _validate_no_duplicate_writers(graph)

        if not graph.start:
            first_comp = self._components[0]
            first_graph = component_graphs[first_comp.name]
            graph.start = _prefixed_id(first_comp.name, first_graph.start)

        # Store chain metadata on the owner mode so the loop can read it.
        self._owner._chain = self  # type: ignore[attr-defined]

        return graph

    # ── aggregated metadata from components ──────────────────────────────

    def protected_nodes(self) -> tuple[str, ...]:
        result: list[str] = []
        for comp in self._components:
            mode = self._compiled_modes.get(comp.name)
            if mode is None:
                continue
            if comp.frozen:
                for nid in sorted(mode.graph().nodes):
                    result.append(_prefixed_id(comp.name, nid))
            else:
                for nid in mode.protected_nodes():
                    result.append(_prefixed_id(comp.name, nid))
        return tuple(result)

    def frozen_knobs(self) -> tuple[str, ...]:
        """Knob names that are frozen because their component is frozen."""
        result: list[str] = []
        for comp in self._components:
            if not comp.frozen:
                continue
            mode = self._compiled_modes.get(comp.name)
            if mode is None:
                continue
            for knob_name in mode.knob_names():
                chain_name = comp.knobs.get(knob_name,
                                            _prefixed_id(comp.name, knob_name))
                result.append(chain_name)
        return tuple(result)

    def frozen_component_names(self) -> tuple[str, ...]:
        """Component names that are frozen."""
        return tuple(c.name for c in self._components if c.frozen)

    def component_node_ids(self) -> dict[str, list[str]]:
        """Map each component name to its namespaced node ids."""
        result: dict[str, list[str]] = {}
        for comp in self._components:
            mode = self._compiled_modes.get(comp.name)
            if mode is not None:
                result[comp.name] = [_prefixed_id(comp.name, nid)
                                     for nid in sorted(mode.graph().nodes)]
        return result

    def component_knob_names(self) -> dict[str, list[str]]:
        """Map each component name to its chain-level knob names."""
        result: dict[str, list[str]] = {}
        for comp in self._components:
            mode = self._compiled_modes.get(comp.name)
            if mode is not None:
                names: list[str] = []
                for knob_name in mode.knob_names():
                    chain_name = comp.knobs.get(knob_name,
                                                _prefixed_id(comp.name, knob_name))
                    names.append(chain_name)
                result[comp.name] = names
        return result

    def components(self) -> tuple[Component, ...]:
        """The chain's components, in order."""
        return tuple(self._components)

    def compiled_modes(self) -> dict[str, "Mode"]:
        """The compiled mode instances, keyed by component name."""
        return dict(self._compiled_modes)

    def chain_metadata(self) -> dict[str, Any]:
        """Metadata for the outer loop: component → node ids, knob names, frozen."""
        node_ids = self.component_node_ids()
        knob_names = self.component_knob_names()
        return {
            comp.name: {
                "mode_id": comp.mode_id,
                "node_ids": node_ids.get(comp.name, []),
                "knob_names": knob_names.get(comp.name, []),
                "frozen": comp.frozen,
                **self._component_boundaries.get(comp.name, {}),
            }
            for comp in self._components
        }

    def component_scores(self, facts: Mapping[str, Any]) -> dict[str, float]:
        """Each component's local score from the run's (namespaced) facts.

        Calls each compiled component mode's ``score()`` with a synthetic
        ``RunResult`` whose facts are the component's own (un-namespaced).
        Components whose mode has no non-default ``score`` are omitted.
        """
        from .mode import Mode, RunResult

        result: dict[str, float] = {}
        for comp in self._components:
            mode = self._compiled_modes.get(comp.name)
            if mode is None:
                continue
            if type(mode).score is Mode.score:
                continue
            prefix = comp.name + SEP
            local_facts: dict[str, Any] = {}
            for key, value in facts.items():
                if key.startswith(prefix):
                    local_facts[key[len(prefix):]] = value
            stub_run = RunResult(facts=local_facts)
            try:
                result[comp.name] = float(mode.score(stub_run))
            except Exception:
                pass
        return result

    def grader_nodes(self) -> tuple[str, ...]:
        result: list[str] = []
        for comp in self._components:
            mode = self._compiled_modes.get(comp.name)
            if mode is not None:
                for nid in mode.grader_nodes():
                    result.append(_prefixed_id(comp.name, nid))
        return tuple(result)

    def invariants(self) -> tuple:
        from .validate import Invariant
        result: list[Invariant] = []
        for comp in self._components:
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
        for comp in self._components:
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


# ── stage-1 refusal ──────────────────────────────────────────────────────


def _owning_component(
    name: str,
    chain_meta: Mapping[str, Any],
) -> str | None:
    """The component that owns ``name`` (a node id or knob name), or None."""
    for comp_name, info in chain_meta.items():
        if name in info.get("node_ids", ()) or name in info.get("knob_names", ()):
            return comp_name
    return None


def stage1_refusal(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    chain_meta: Mapping[str, Any],
) -> str | None:
    """Why ``after`` changed a component's internals relative to ``before``, or None.

    Compares the state before and after an edit.  Refuses with
    ``E-chain-component-internal`` if any node, edge or knob that belongs to a
    component changed — except knob *values* of non-frozen components (stage 1
    allows tuning those).

    ``chain_meta`` is ``Chain.chain_metadata()``: for each component, its
    ``node_ids``, ``knob_names`` and ``frozen`` flag.
    """
    if not chain_meta:
        return None

    node_to_comp: dict[str, str] = {}
    knob_to_comp: dict[str, str] = {}
    frozen_comps: set[str] = set()
    entry_ids: dict[str, str] = {}
    exit_id_sets: dict[str, set[str]] = {}
    for comp_name, info in chain_meta.items():
        if info.get("frozen"):
            frozen_comps.add(comp_name)
        for nid in info.get("node_ids", ()):
            node_to_comp[nid] = comp_name
        for kn in info.get("knob_names", ()):
            knob_to_comp[kn] = comp_name
        if "entry_id" in info:
            entry_ids[comp_name] = info["entry_id"]
        if "exit_ids" in info:
            exit_id_sets[comp_name] = set(info["exit_ids"])

    old_graph = Graph.from_state((before.get("graph") or {}))
    new_graph = Graph.from_state((after.get("graph") or {}))
    old_knobs = before.get("knobs") or {}
    new_knobs = after.get("knobs") or {}

    for nid, comp in sorted(node_to_comp.items()):
        old_node = old_graph.nodes.get(nid)
        new_node = new_graph.nodes.get(nid)
        frozen = comp in frozen_comps
        label = f"frozen component {comp!r}" if frozen else f"component {comp!r}"
        if old_node and not new_node:
            if frozen:
                return (
                    f"E-chain-component-internal node {nid!r} belongs to "
                    f"{label} and cannot be changed"
                )
            return (
                f"E-chain-component-internal node {nid!r} belongs to "
                f"{label}; stage-1 edits may not target nodes inside a component"
            )
        if old_node and new_node and old_node.to_state() != new_node.to_state():
            if frozen:
                return (
                    f"E-chain-component-internal node {nid!r} belongs to "
                    f"{label} and cannot be changed"
                )
            return (
                f"E-chain-component-internal node {nid!r} belongs to "
                f"{label}; stage-1 edits may not modify nodes inside a component"
            )

    old_edge_set = {(e.source, e.target, e.condition) for e in old_graph.edges}
    new_edge_set = {(e.source, e.target, e.condition) for e in new_graph.edges}

    def _check_edge(s: str, t: str, *, removed: bool) -> str | None:
        s_comp = node_to_comp.get(s)
        t_comp = node_to_comp.get(t)
        if s_comp is not None and s_comp == t_comp:
            frozen = s_comp in frozen_comps
            label = f"frozen component {s_comp!r}" if frozen else f"component {s_comp!r}"
            return (
                f"E-chain-component-internal edge {s!r} → {t!r} is internal to "
                f"{label}; stage-1 edits may not rewire component edges"
            )
        if not removed:
            if t_comp is not None:
                comp_entry = entry_ids.get(t_comp)
                if comp_entry is not None and t != comp_entry:
                    label = f"component {t_comp!r}"
                    return (
                        f"E-chain-component-internal edge into {t!r} bypasses "
                        f"the entry node of {label}; cross-component edges must "
                        f"enter at the entry node"
                    )
            if s_comp is not None:
                comp_exits = exit_id_sets.get(s_comp)
                if comp_exits is not None and s not in comp_exits:
                    label = f"component {s_comp!r}"
                    return (
                        f"E-chain-component-internal edge from {s!r} bypasses "
                        f"an exit node of {label}; cross-component edges must "
                        f"leave from an exit node"
                    )
        return None

    for s, t, _c in sorted(old_edge_set - new_edge_set):
        reason = _check_edge(s, t, removed=True)
        if reason is not None:
            return reason
    for s, t, _c in sorted(new_edge_set - old_edge_set):
        reason = _check_edge(s, t, removed=False)
        if reason is not None:
            return reason

    for kn, comp in sorted(knob_to_comp.items()):
        frozen = comp in frozen_comps
        label = f"frozen component {comp!r}" if frozen else f"component {comp!r}"
        had = kn in old_knobs
        has = kn in new_knobs
        if had and not has:
            return (
                f"E-chain-component-internal knob {kn!r} belongs to "
                f"{label}; stage-1 edits may not remove a component's knobs"
            )
        if not had and has:
            return (
                f"E-chain-component-internal knob {kn!r} belongs to "
                f"{label}; stage-1 edits may not add knobs to a component"
            )
        if had and has and old_knobs[kn] != new_knobs[kn] and frozen:
            return (
                f"E-chain-component-internal knob {kn!r} belongs to "
                f"{label} and cannot be changed"
            )
    return None
