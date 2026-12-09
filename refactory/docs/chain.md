# Chaining modes

A chain is a mode built from other modes (its *components*). It compiles to one
flat graph that both runtimes run unchanged.

## Writing a chain

```python
from refactory_dsh import nn
from refactory_dsh.nn.chain import Chain, Component

class NeuroPipeline(nn.Mode):
    name = "neuro_pipeline"

    @classmethod
    def declare(cls):
        return {"qc_threshold": nn.Knob(0.8, "float", lo=0.5, hi=1.0,
                                        description="minimum QC pass rate")}

    def build(self):
        self._chain = Chain(self)
        self._chain.add(Component("qc", "neuro_ingest/qc",
                            knobs={"threshold": "qc_threshold"}))
        self._chain.add(Component("sort", "spike_sort/review"))
        self._chain.add(Component("analyze", "neuro_analysis/analyze",
                            wire={"units": "sort.sorted_units"}))
        self._chain.add(nn.Node("check_units", "gate", evaluator="myops:check", max_iterations=2))
        self._chain.connect("sort", "check_units")
        self._chain.connect("check_units", "analyze", condition="proceed")
        self._chain.connect("check_units", "sort", condition="reloop")
        return self._chain.compile()

    def score(self, run):
        return run.facts.get("analyze__r_squared", 0.0)

    def protected_nodes(self):
        return self._chain.protected_nodes()

    def grader_nodes(self):
        return self._chain.grader_nodes()

    def invariants(self):
        return self._chain.invariants()
```

### Component names

A **component name** (`"qc"`) is the local name inside this chain. It must
match `[a-z][a-z0-9_]*` and must not contain `__`. The separator `__` always
splits at the first occurrence: `sort__solver__system_prompt` parses as
component `sort`, inner name `solver__system_prompt`.

### What gets namespaced

`compile()` prefixes every reference:

| Field | Rule | Example |
|---|---|---|
| Node ids | `component__id` | `sort__solver` |
| Edge endpoints | same | edge `sort__a → sort__b` |
| `subgraph_entry`, `subgraph_exit` | same | `sort__inner` |
| Fork `targets`, join `sources` | same | `sort__branch_a` |
| Knob names | mapped or `component__knob` | `qc_threshold` or `sort__rounds` |
| `parallelism_knob`, `field_bindings` | same | `sort__par` |
| `produces`, `inputs`, `feedback_keys` | `component__fact` | `sort__accuracy` |
| `writes`, `reads`, `required_reads` | `component/file` | `sort/output.json` |
| `knob_outputs` | keys follow fact or file rule | |

Provenance (`Node.provenance`) is set on every component node: `{"component":
"sort", "mode_id": "spike_sort/review"}`. Chain-level nodes have no provenance.

### Runtime name mapping (Node.renames)

Component code is unchanged inside a chain. The chain compiler populates
`Node.renames` on each component node, mapping original names to their
namespaced equivalents. The runtimes (walker and spine) use these to let the
op write `ctx.write_text("report.md")` while the graph declares
`sort/report.md`, and to let `ctx.set_fact("accuracy", v)` store under
`sort__accuracy` (and also under `accuracy` for same-component templates).

### Default wiring

Components are wired sequentially: each component's terminal connects to the
next component's start node.

### Wire overrides

`wire=` on a `Component` maps a local input name to another component's output:

```python
Component("analyze", "analysis/run",
          wire={"units": "sort.sorted_units"})
```

The wire is validated at compile time: the source component and port must exist.

### Protected nodes, grader nodes, invariants, memory

`Chain` aggregates these from each component, prefixed:

```python
def protected_nodes(self):
    return self._chain.protected_nodes()
```

### Nested chains

A chain used as a component of another chain compiles and flattens.
Provenance records the full path: `{"component": "outer.inner",
"mode_id": "pkg/inner_step"}`.

### Validation at compile time

- No id collisions after prefixing.
- Component names must not contain `__`.
- No duplicate writers (two nodes writing the same file or producing the same fact).
- Every `wire=` target resolves to a declared port.
- The flat graph passes the full validator.
