"""Chain: a mode built from other modes (its components).

A chain declares its components, wires them together, and compiles to one flat
graph that both runtimes run unchanged.  The provenance on each node says which
component it came from.  In v1 the outer loop does not optimise chains: it refuses
one (`refuse_chain`) and says to optimise a stage's own mode instead.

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


CHAIN_REFUSE_MESSAGE = (
    "{mode_id} is a chain of {stages}. "
    "In this release the outer loop and edit mode work on single modes, not chains. "
    "{suggestion}, then run the chain again."
)

_EDIT_SUGGESTION = (
    'Pick the stage to change and edit it directly, e.g. '
    '`refactory edit "describe the change" --revise {first_stage}`'
)
_OPTIMIZE_SUGGESTION = (
    "Optimize a stage's own mode, e.g. `refactory optimize {first_stage}`"
)


def chain_stages(graph: "Graph") -> list[str]:
    """The component mode_ids in chain order, or an empty list for a non-chain graph.

    A graph is a chain when at least one node carries ``provenance`` with a
    ``"component"`` key set during ``Chain.compile()``.
    """
    seen: dict[str, str] = {}
    for node in graph.nodes.values():
        prov = node.provenance
        if prov and "component" in prov and "mode_id" in prov:
            comp = prov["component"].split(".")[0]
            if comp not in seen:
                seen[comp] = prov["mode_id"]
    return list(seen.values())


def chain_stages_from_class(cls: type) -> list[str] | None:
    """The component mode_ids set by ``Chain.compile()`` on the owner class.

    Returns the stage list when the class has been marked (even if ``compile()``
    then failed on a component import), or ``None`` when the class was never
    compiled as a chain.  Checks the class's own ``__dict__`` so a subclass
    does not inherit a parent's marker.
    """
    return cls.__dict__.get("_chain_stages")


def is_chain_class(cls: type) -> bool:
    """True when ``Chain.compile()`` has marked this class as a chain."""
    return "_chain_stages" in cls.__dict__


def refuse_chain(mode_id: str, stages: list[str], *, verb: str = "edit") -> str:
    """Format the refusal message for a chain mode."""
    if verb == "optimize":
        suggestion = _OPTIMIZE_SUGGESTION.format(first_stage=stages[0])
    else:
        suggestion = _EDIT_SUGGESTION.format(first_stage=stages[0])
    return CHAIN_REFUSE_MESSAGE.format(
        mode_id=mode_id,
        stages=", ".join(stages),
        suggestion=suggestion,
    )


def _item_view_op(ctx):
    """Build a component's item view: chain item + only this component's wired fields.

    Reads ``current_item.json`` (the chain task's item, written by the data
    node), overlays the wired upstream facts, and writes the result to the
    component's own path (declared in the node's ``writes``).  The component's
    entry reads that path through ``read_renames``, so it never sees another
    component's overlaid fields.
    """
    import json as _json
    item = _json.loads(ctx.path("current_item.json").read_text())
    for field in ctx.fact_renames:
        val = ctx.facts.get(field)
        if val is not None:
            item[field] = val
    out_name = ctx._declared[0]
    ctx.write_text(out_name, _json.dumps(item))
    return "done"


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


def _load_component_mode(mode_id: str, component_name: str = "") -> "Mode":
    """Load a component's mode class from the registry and instantiate it."""
    from .package import split
    from ..registry import load

    pkg_name, mode_name = split(mode_id)
    try:
        package = load(pkg_name)
    except Exception as exc:
        from refactory_dsh.package_env import PackageEnvError
        if isinstance(exc, PackageEnvError):
            raise ChainError(
                f"stage {component_name!r} (package {pkg_name!r}): environment "
                f"cannot be built: {exc}; check that the package's requirements.txt "
                f"is valid and its dependencies are available"
            ) from exc
        raise
    mode_cls = package.mode(mode_name)
    return mode_cls()


class Chain:
    """Builder that collects components and chain-level nodes, then compiles.

    By default, ``compile()`` loads each component's mode from the registry.
    Pass ``component_modes={name: mode_instance}`` to ``compile()`` to supply
    pre-built mode instances (for testing without registered packages).
    """

    def __init__(self, owner: Mode, *, task: str | None = None) -> None:
        self._owner = owner
        self._task = task
        self._components: list[Component] = []
        self._component_names: set[str] = set()
        self._bare_nodes: list[Node] = []
        self._connections: list[tuple[str, str, str | None]] = []
        self._compiled_modes: dict[str, Mode] = {}
        self._between_placements: list[tuple[str, tuple[str, str]]] = []

    def add(
        self,
        item: "Component | Node",
        *,
        between: tuple[str, str] | None = None,
    ) -> None:
        """Add a component or a chain-level node.

        ``between`` places a chain-level node between two components:
        ``chain.add(node, between=("a", "b"))`` compiles to
        ``a-exit → node → b-entry``, removing the automatic sequential edge.
        """
        if isinstance(item, Component):
            if between is not None:
                raise ChainError("between= is for chain-level nodes, not components")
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
            if between is not None:
                self._between_placements.append((item.id, between))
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

        type(self._owner)._chain_stages = [c.mode_id for c in self._components]

        graph = Graph(auto_start=False)
        all_ids: set[str] = set()
        component_graphs: dict[str, Graph] = {}
        component_modes_ = dict(component_modes or {})

        for comp in self._components:
            mode = component_modes_.get(comp.name)
            if mode is None:
                mode = _load_component_mode(comp.mode_id, comp.name)
            self._compiled_modes[comp.name] = mode
            comp_graph = mode.graph()
            component_graphs[comp.name] = comp_graph
            _namespace_and_merge(graph, comp_graph, comp, all_ids)

        _auto_expose_component_knobs(
            self._owner, self._components, self._compiled_modes,
        )

        for node in self._bare_nodes:
            if node.id in all_ids:
                raise ChainError(
                    f"chain-level node {node.id!r} collides with a namespaced id"
                )
            all_ids.add(node.id)
            graph.add(node)

        _fuse_data_nodes(graph, self._components, component_graphs,
                         chain_task_ref=self._task)
        _wire_sequential(graph, self._components, component_graphs)
        item_field_wires = _apply_wires(
            graph, self._components, self._component_names, component_graphs,
        )
        if item_field_wires:
            _insert_item_view_ops(graph, item_field_wires, component_graphs)
        _add_intra_component_reads(graph)
        _apply_explicit_connections(graph, self._connections, self._components,
                                   self._component_names, component_graphs)
        _apply_between_placements(graph, self._between_placements,
                                  self._components, self._component_names,
                                  component_graphs)
        _validate_no_duplicate_writers(graph)

        if not graph.start:
            first_comp = self._components[0]
            first_graph = component_graphs[first_comp.name]
            graph.start = _prefixed_id(first_comp.name, first_graph.start)

        return graph

    # ── aggregated metadata from components ──────────────────────────────

    def protected_nodes(self) -> tuple[str, ...]:
        result: list[str] = []
        for comp in self._components:
            mode = self._compiled_modes.get(comp.name)
            if mode is not None:
                for nid in mode.protected_nodes():
                    result.append(_prefixed_id(comp.name, nid))
        return tuple(result)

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

    # Strip auto system-prompt bindings added by the component mode's
    # _auto_system_prompt_knobs.  The chain mode's own pass will re-add
    # them with correctly namespaced names and register the knobs.
    _auto_sp = {knob for field, knob in node.field_bindings
                if field == "system_prompt_template" and knob.endswith("__system_prompt")
                and knob not in knob_map}

    new_knobs = tuple(
        knob_map.get(k, _prefixed_id(prefix, k)) for k in node.knobs
        if k not in _auto_sp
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
        if knob not in _auto_sp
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
    old_knob_map = dict(old_renames.get("knobs") or {})
    inv_knobs = {v: k for k, v in old_knob_map.items() if v is not None}
    knob_renames: dict[str, str | None] = {}
    for orig, ns in zip(node.knobs, new_knobs):
        if orig != ns:
            original_key = inv_knobs.get(orig, orig)
            knob_renames[original_key] = ns

    built_renames: dict[str, dict[str, str | None]] = {}
    if file_renames:
        built_renames["files"] = file_renames
    if read_renames:
        built_renames["reads"] = read_renames
    if fact_renames:
        built_renames["facts"] = fact_renames
    if knob_renames:
        built_renames["knobs"] = knob_renames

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


def _auto_expose_component_knobs(
    owner: "Mode",
    components: list[Component],
    compiled_modes: dict[str, "Mode"],
) -> None:
    """Expose each component's declared knobs on the chain mode.

    Every knob a component mode declares appears as ``<comp>__<knob>`` on the
    chain, with the component's own default, range and frozen flag, unless the
    chain's ``declare()`` already has that name or the component's explicit
    ``knobs`` mapping overrides it.
    """
    chain_declared = set(owner._knobs)
    for comp in components:
        mode = compiled_modes[comp.name]
        comp_knobs = mode.parameters()
        for name, knob in comp_knobs.items():
            if name.endswith("__system_prompt"):
                continue
            if name in comp.knobs:
                bad = comp.knobs[name]
                if bad not in chain_declared:
                    raise ChainError(
                        f"component {comp.name!r} maps knob {name!r} to "
                        f"{bad!r}, but the chain does not declare {bad!r}"
                    )
                continue
            ns_name = _prefixed_id(comp.name, name)
            if ns_name in chain_declared:
                continue
            owner._knobs[ns_name] = {
                "value": knob.default,
                "spec": knob.spec(),
            }

        for src_knob in comp.knobs:
            if src_knob not in comp_knobs:
                known = ", ".join(sorted(comp_knobs)) or "none"
                raise ChainError(
                    f"component {comp.name!r} maps knob {src_knob!r} but "
                    f"that component does not declare it; declared: {known}"
                )


def _add_intra_component_reads(graph: Graph) -> None:
    """Add ``fact_reads`` renames so every node in a component can resolve every
    fact available within that component (produced locally or received via wire).

    Without this, a template ``{{raw_data}}`` inside component ``clean`` would
    resolve to the bare name ``raw_data``, but the actual fact is namespaced as
    ``clean__raw_data``.  The runtime resolves it through fact_renames in the
    declarations; the validator resolves it through the node's renames (Fix 1).
    """
    by_component: dict[str, list[str]] = {}
    for nid, node in graph.nodes.items():
        if node.provenance and "component" in node.provenance:
            comp = node.provenance["component"].split(".")[0]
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


def _component_item_fields(comp_name: str, graph: Graph) -> set[str]:
    """The dataset input fields of a component's task, if any."""
    for nid, node in graph.nodes.items():
        if nid.startswith(comp_name + SEP) and node.kind == "data" and node.task_ref:
            try:
                from refactory_dsh.task import load_task
                task = load_task(node.task_ref)
                if hasattr(task, "_dataset") and hasattr(task._dataset, "inputs"):
                    return set(task._dataset.inputs)
            except Exception:
                pass
    if FUSED_DATA_ID in graph.nodes:
        prov = graph.nodes[FUSED_DATA_ID].provenance or {}
        comp_refs = prov.get("component_task_refs", {})
        ref = comp_refs.get(comp_name)
        if ref:
            try:
                from refactory_dsh.task import load_task
                task = load_task(ref)
                if hasattr(task, "_dataset") and hasattr(task._dataset, "inputs"):
                    return set(task._dataset.inputs)
            except Exception:
                pass
    return set()


def _apply_wires(
    graph: Graph,
    components: list[Component],
    component_names: set[str],
    component_graphs: dict[str, Graph],
) -> dict[str, dict[str, tuple[str, str]]]:
    """Apply ``wire=`` overrides: each entry maps a local input name to a
    ``component.port`` that supplies the value.

    Returns item-field wires: ``{comp_name: {field: (src_comp, src_port)}}``
    for wires that target a component's task dataset input rather than a node
    read or input.  These need an overlay op inserted by the caller.
    """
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

    item_field_wires: dict[str, dict[str, tuple[str, str]]] = {}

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
        item_fields = _component_item_fields(comp.name, graph)
        for local_input, source_ref in comp.wire.items():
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
            if local_input in all_inputs:
                _apply_single_wire(graph, comp.name, local_input, src_comp_name,
                                   src_port, component_graphs)
            elif local_input in item_fields:
                item_field_wires.setdefault(comp.name, {})[local_input] = (
                    src_comp_name, src_port,
                )
            else:
                raise ChainError(
                    f"wire on component {comp.name!r}: {local_input!r} is not "
                    f"a declared input (reads or inputs) of any node in "
                    f"{comp.mode_id!r}, nor an item field of its task"
                )

    return item_field_wires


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


def _component_entry(
    comp_name: str,
    graph: Graph,
    component_graphs: dict[str, Graph],
) -> str | None:
    """The actual entry for a component, accounting for ``_item_view`` overlay."""
    item_view = _prefixed_id(comp_name, "_item_view")
    if item_view in graph.nodes:
        return item_view
    cg = component_graphs[comp_name]
    for nid, n in cg.nodes.items():
        if n.kind == "data" and n.subgraph_entry:
            body_entry = _prefixed_id(comp_name, n.subgraph_entry)
            if body_entry in graph.nodes:
                return body_entry
    prefixed_start = _prefixed_id(comp_name, cg.start)
    if prefixed_start in graph.nodes:
        return prefixed_start
    return None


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
        entry = _component_entry(ref, graph, component_graphs)
        if entry is not None:
            return entry
    if "." in ref:
        comp_part, _, node_part = ref.partition(".")
        if comp_part in component_names:
            prefixed = _prefixed_id(comp_part, node_part)
            if prefixed in graph.nodes:
                return prefixed
    raise ChainError(f"connect references unknown node {ref!r}")


def _apply_between_placements(
    graph: Graph,
    placements: list[tuple[str, tuple[str, str]]],
    components: list[Component],
    component_names: set[str],
    component_graphs: dict[str, Graph],
) -> None:
    """Place chain-level nodes between two components.

    ``("gate", ("summarize", "find_effect"))`` replaces the automatic
    sequential edge ``summarize-exit → find_effect-entry`` with
    ``summarize-exit → gate → find_effect-entry``.
    """
    comp_by_name = {c.name: c for c in components}
    for node_id, (before_name, after_name) in placements:
        if node_id not in graph.nodes:
            raise ChainError(f"between: node {node_id!r} not in graph")
        if before_name not in comp_by_name:
            raise ChainError(
                f"between: {before_name!r} is not a component name"
            )
        if after_name not in comp_by_name:
            raise ChainError(
                f"between: {after_name!r} is not a component name"
            )
        before_comp = comp_by_name[before_name]
        after_comp = comp_by_name[after_name]
        before_cg = component_graphs[before_comp.name]
        after_cg = component_graphs[after_comp.name]

        source = None
        for nid, n in before_cg.nodes.items():
            if n.kind == "data" and n.subgraph_exit:
                source = _prefixed_id(before_comp.name, n.subgraph_exit)
                break
        if source is None or source not in graph.nodes:
            before_terminals = before_cg.terminals()
            if not before_terminals:
                raise ChainError(
                    f"between: component {before_name!r} has no terminal node"
                )
            source = _prefixed_id(before_comp.name, before_terminals[0])

        target = _component_entry(
            after_comp.name, graph, component_graphs,
        )

        graph.edges = [
            e for e in graph.edges
            if not (e.source == source and e.target == target
                    and e.condition is None)
        ]
        graph.connect(source, node_id)
        placed = graph.nodes[node_id]
        if placed.kind == "gate":
            graph.connect(node_id, target, "proceed")
        else:
            graph.connect(node_id, target)


# ── validation ────────────────────────────────────────────────────────────


def _validate_no_duplicate_writers(graph: Graph) -> None:
    writers: dict[str, list[str]] = {}
    for node in graph.nodes.values():
        for name in node.writes:
            writers.setdefault(name, []).append(node.id)
        for name in node.produces:
            writers.setdefault(name, []).append(node.id)

    def _component(node_id: str) -> str | None:
        return node_id.split(SEP, 1)[0] if SEP in node_id else None

    for name, nodes in writers.items():
        if len(nodes) <= 1:
            continue
        components = {_component(n) for n in nodes}
        if len(components) == 1 and None not in components:
            continue
        raise ChainError(
            f"duplicate writers for {name!r}: {nodes}"
        )


# ── data-node fusion ──────────────────────────────────────────────────────


FUSED_DATA_ID = "_data"


def _check_chain_task(
    chain_task_ref: str,
    comp_refs: dict[str, str],
    components: list[Component],
    comp_data: dict[str, str],
) -> None:
    """Validate that a chain-level task is compatible with every component task.

    Checks:
    1. Item IDs of each component task match the chain task's IDs.
    2. Every dataset input a component declares is either provided by the chain
       task's dataset or covered by a wire on that component.
    """
    from refactory_dsh.task import load_task

    try:
        chain_task = load_task(chain_task_ref)
    except Exception as exc:
        raise ChainError(
            f"cannot load chain task {chain_task_ref!r}: {exc}"
        ) from exc

    chain_ids = {inst.id for inst in chain_task.instances()}

    chain_inputs: set[str] = set()
    if hasattr(chain_task, "_dataset") and hasattr(chain_task._dataset, "inputs"):
        chain_inputs = set(chain_task._dataset.inputs)

    comp_by_name = {c.name: c for c in components}

    for name, ref in comp_refs.items():
        if ref == chain_task_ref:
            continue
        try:
            comp_task = load_task(ref)
        except Exception as exc:
            raise ChainError(
                f"cannot load component {name!r} task {ref!r}: {exc}"
            ) from exc

        comp_ids = {inst.id for inst in comp_task.instances()}
        if comp_ids != chain_ids:
            raise ChainError(
                f"component {name!r} task {ref!r} has item ids "
                f"{sorted(comp_ids)} that differ from chain task "
                f"{chain_task_ref!r} ids {sorted(chain_ids)}"
            )

        if (
            hasattr(comp_task, "_dataset")
            and hasattr(comp_task._dataset, "inputs")
            and chain_inputs
        ):
            comp_inputs = set(comp_task._dataset.inputs)
            wired = set(comp_by_name[name].wire.keys())
            missing = sorted(comp_inputs - chain_inputs - wired)
            if missing:
                raise ChainError(
                    f"component {name!r} reads item fields {missing} that "
                    f"chain task {chain_task_ref!r} does not provide and no "
                    f"wire covers"
                )


def _fuse_data_nodes(
    graph: Graph,
    components: list[Component],
    component_graphs: dict[str, Graph],
    *,
    chain_task_ref: str | None = None,
) -> None:
    """When every component has a data node over the same task, fuse them into
    one chain-level data pass.  Per item the component bodies run in chain
    order; ``current_item.json`` is mapped through renames so each component's
    ops read it unchanged.  A mix of data and non-data components, or
    different task_refs, is refused.

    When ``chain_task_ref`` is provided, the fused node uses it regardless of
    the component task_refs.  The chain task's item ids must match every
    component task's ids, and every component dataset input must be provided by
    the chain task or covered by a wire on the component."""
    comp_data: dict[str, str] = {}
    for comp in components:
        cg = component_graphs[comp.name]
        data_ids = [nid for nid, n in cg.nodes.items() if n.kind == "data"]
        if not data_ids:
            continue
        if len(data_ids) > 1:
            raise ChainError(
                f"component {comp.name!r} has {len(data_ids)} data nodes; "
                "chain fusion supports at most one per component"
            )
        comp_data[comp.name] = _prefixed_id(comp.name, data_ids[0])

    if not comp_data:
        return

    without = [c.name for c in components if c.name not in comp_data]
    if without:
        raise ChainError(
            f"cannot compile chain: components {sorted(comp_data)} have data "
            f"nodes but {without} do not; every component in a chain must "
            f"iterate the same task or none may have a data node"
        )

    if len(comp_data) < 2:
        return

    comp_refs = {name: graph.nodes[did].task_ref for name, did in comp_data.items()}

    if chain_task_ref is not None:
        task_ref = chain_task_ref
        _check_chain_task(chain_task_ref, comp_refs, components, comp_data)
    else:
        unique = set(comp_refs.values())
        if len(unique) > 1:
            raise ChainError(
                f"cannot fuse data nodes: components iterate different tasks "
                f"— {comp_refs}; consider declaring task= on the Chain to "
                f"provide a chain-level task"
            )
        task_ref = next(iter(unique))

    data_comps = [c for c in components if c.name in comp_data]
    first_data_comp = data_comps[0]
    last_data_comp = data_comps[-1]

    from refactory_dsh.items import SCORES_FACT

    entries: list[str] = []
    exits_: list[str] = []
    first_dnode = graph.nodes[comp_data[first_data_comp.name]]

    for comp in data_comps:
        did = comp_data[comp.name]
        dnode = graph.nodes[did]
        entries.append(dnode.subgraph_entry)
        exits_.append(dnode.subgraph_exit)

    all_post_loop: list[tuple[str, str | None]] = []
    for comp in data_comps:
        did = comp_data[comp.name]
        for e in graph.out_edges(did):
            all_post_loop.append((e.target, e.condition))

    for comp in data_comps:
        did = comp_data[comp.name]
        graph.edges = [
            e for e in graph.edges if e.source != did and e.target != did
        ]
        del graph.nodes[did]

    for i in range(len(data_comps) - 1):
        graph.connect(exits_[i], entries[i + 1])

    from .executor import CURRENT_ITEM

    for ci, comp in enumerate(data_comps):
        entry_id = entries[ci]
        entry_node = graph.nodes[entry_id]
        ns_item = _prefix_file(comp.name, CURRENT_ITEM)
        if ns_item not in entry_node.reads:
            continue
        new_reads = tuple(
            CURRENT_ITEM if r == ns_item else r for r in entry_node.reads
        )
        new_rr = tuple(
            CURRENT_ITEM if r == ns_item else r for r in entry_node.required_reads
        )
        renames = dict(entry_node.renames or {})
        read_renames = dict(renames.get("reads") or {})
        read_renames[CURRENT_ITEM] = CURRENT_ITEM
        renames["reads"] = read_renames
        graph.nodes[entry_id] = replace(
            entry_node, reads=new_reads, required_reads=new_rr, renames=renames,
        )

    prov = None
    produces: tuple[str, ...] = (SCORES_FACT,)
    if chain_task_ref is not None and len(set(comp_refs.values())) > 1:
        prov = {"component_task_refs": comp_refs}
        produces = produces + tuple(
            f"{name}{SEP}item_scores" for name in comp_refs
        )

    fused = Node(
        id=FUSED_DATA_ID,
        kind="data",
        task_ref=task_ref,
        subgraph_entry=entries[0],
        subgraph_exit=exits_[-1],
        writes=(CURRENT_ITEM,),
        produces=produces,
        parallelism=first_dnode.parallelism,
        parallelism_knob=first_dnode.parallelism_knob,
        knobs=first_dnode.knobs,
        limit=first_dnode.limit,
        provenance=prov,
    )
    graph.add(fused)
    if all_post_loop:
        first_target, first_cond = all_post_loop[0]
        graph.connect(FUSED_DATA_ID, first_target, first_cond)
        for i in range(len(all_post_loop) - 1):
            prev_target = all_post_loop[i][0]
            next_target = all_post_loop[i + 1][0]
            graph.connect(prev_target, next_target)
    graph.start = FUSED_DATA_ID

    orphans = set(graph.nodes) - graph.reachable()
    for nid in sorted(orphans):
        node = graph.nodes[nid]
        if node.provenance is None:
            continue
        graph.edges = [e for e in graph.edges if e.source != nid and e.target != nid]
        del graph.nodes[nid]


def _insert_item_view_ops(
    graph: Graph,
    item_field_wires: dict[str, dict[str, tuple[str, str]]],
    component_graphs: dict[str, Graph],
) -> None:
    """Insert overlay ops for item-field wires.

    For each component with item-field wires, an op node is added before the
    component's subgraph entry.  It reads the shared ``current_item.json``
    (written once per item by the data node), overlays the wired upstream facts,
    and writes the result to ``<component>/current_item.json`` — the component's
    own view.  The component's entry node is then remapped to read that path
    through ``read_renames``, so it never sees another component's overlaid
    fields and nothing else writes to the shared ``current_item.json``.
    """
    from .executor import CURRENT_ITEM

    fused = graph.nodes.get(FUSED_DATA_ID)
    if fused is None:
        return

    for comp_name, field_map in item_field_wires.items():
        overlay_id = _prefixed_id(comp_name, "_item_view")
        comp_item = _prefix_file(comp_name, CURRENT_ITEM)
        inputs_list: list[str] = []
        fact_renames: dict[str, str] = {}
        for field, (src_comp, src_port) in field_map.items():
            source_cg = component_graphs[src_comp]
            is_fact = src_port in {
                p for n in source_cg.nodes.values() for p in n.produces
            }
            if is_fact:
                ns_source = _prefixed_id(src_comp, src_port)
            else:
                ns_source = _prefix_file(src_comp, src_port)
            inputs_list.append(ns_source)
            fact_renames[field] = ns_source

        overlay_node = Node(
            id=overlay_id,
            kind="op",
            call="refactory_dsh.nn.chain:_item_view_op",
            reads=(CURRENT_ITEM,),
            writes=(comp_item,),
            inputs=tuple(inputs_list),
            renames={"fact_reads": fact_renames},
        )
        graph.add(overlay_node)

        cg = component_graphs[comp_name]
        data_ids = [nid for nid, n in cg.nodes.items() if n.kind == "data"]
        if data_ids:
            comp_entry = _prefixed_id(comp_name, cg.nodes[data_ids[0]].subgraph_entry)
        else:
            comp_entry = _prefixed_id(comp_name, cg.start)

        entry_node = graph.nodes[comp_entry]
        if CURRENT_ITEM in entry_node.reads:
            new_reads = tuple(
                comp_item if r == CURRENT_ITEM else r for r in entry_node.reads
            )
            new_rr = tuple(
                comp_item if r == CURRENT_ITEM else r for r in entry_node.required_reads
            )
            renames = dict(entry_node.renames or {})
            read_renames = dict(renames.get("reads") or {})
            read_renames[CURRENT_ITEM] = comp_item
            renames["reads"] = read_renames
            graph.nodes[comp_entry] = replace(
                entry_node, reads=new_reads, required_reads=new_rr, renames=renames,
            )

        for edge in list(graph.edges):
            if edge.target == comp_entry:
                graph.edges.remove(edge)
                graph.connect(edge.source, overlay_id, edge.condition)
        graph.connect(overlay_id, comp_entry)

        if fused.subgraph_entry == comp_entry:
            graph.nodes[FUSED_DATA_ID] = replace(
                fused, subgraph_entry=overlay_id,
            )
            fused = graph.nodes[FUSED_DATA_ID]
