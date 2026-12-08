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
        chain = Chain(self)
        chain.add(Component("qc", "neuro_ingest/qc",
                            knobs={"threshold": "qc_threshold"}))
        chain.add(Component("sort", "spike_sort/review"))
        chain.add(Component("analyze", "neuro_analysis/analyze",
                            wire={"units": "sort.sorted_units"}))
        chain.add(nn.Node("check_units", "gate", evaluator="myops:check", max_iterations=2))
        chain.connect("sort", "check_units")
        chain.connect("check_units", "analyze", condition="proceed")
        chain.connect("check_units", "sort", condition="reloop")
        return chain.compile()

    def score(self, run):
        return run.facts.get("analyze__r_squared", 0.0)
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

### Default wiring

Components are wired sequentially: each component's terminal connects to the
next component's start node. Use `wire=` on a `Component` or `chain.connect()`
to override.

### Validation at compile time

- No id collisions after prefixing.
- Component names must not contain `__`.
- No duplicate writers (two nodes writing the same file or producing the same fact).
- The flat graph passes the full validator.
