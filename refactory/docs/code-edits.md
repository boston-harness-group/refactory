# Edits produce code

**The owner's rule (2026-12-03):** every change to a harness — a structural operator, a setting
change, a proposer's edit, create/edit's `graph-op` — produces **code**: an edit to the
harness's `mode.py` (`declare()` and `build()`). Nothing edits a graph's data and converts it
back. A graph exists only as what loading that code builds, and every check runs on it.

## The shape

```
edit request ──► plan (reads the LOADED graph, read-only) ──► code patch to mode.py
                                                                     │
                     same checks as today ◄── load the patched code ◄┘
```

* **Candidate = code.** A candidate holds the source of its `mode.py` (and its parent id); its
  graph and knobs are whatever loading that source gives. The journal records the source
  (or a diff against the parent's), so a run is reproducible from code alone.
* **Plan, then patch.** An operator's existing decision logic (where a judge goes, how a loop
  is wired, which inputs are guaranteed at a join) runs **read-only** on the loaded graph and
  returns a list of **code-patch primitives**. It never mutates a graph.
* **Load and check.** The patched source is loaded (`Mode` from source), and the result goes
  through exactly today's checks: `validate_state`, protected and grader nodes, frozen knobs,
  the exam guard, `E-new-node-tools`, the integrity judge. A refusal names the edit, as now.

## Code-patch primitives

Built on `render_mode`'s AST tools (the shared code writer, #847), working on **any**
`build()`/`declare()` body, hand-written or rendered:

| Primitive | What it changes in `mode.py` |
|---|---|
| `add_node(spec)` | appends a `graph.add(Node(...))` statement in `build()`, before `return graph` |
| `remove_node(id)` | removes the `graph.add(...)` whose `Node` id literal is `id`, and every `graph.connect` naming it |
| `connect(src, dst, condition)` / `disconnect(src, dst, condition)` | adds / removes a `graph.connect(...)` statement |
| `set_node_field(id, field, value)` | changes or adds one keyword argument of that node's `Node(...)` call |
| `add_knob(name, spec)` / `remove_knob(name)` | adds / removes an entry of the dict `declare()` returns |
| `set_knob_default(name, value)` | changes a knob's default in `declare()` |

**How a primitive finds its place in hand-written code.** Node ids and knob names are the
anchors: the primitive locates the `Node(...)` call whose first argument is the string literal
`id` (or a module constant that resolves to it), and the `declare()` dict entry whose key is
the knob name. When an anchor cannot be found statically — a node built in a loop, a helper
function, an id computed at runtime — the primitive **refuses** with a message naming what it
could not find (`E-code-anchor`), rather than guessing; the proposer or author then edits the
code directly. All shipped modes must be patchable (a test runs every operator on every mode).

## Settings

A setting change is `set_knob_default` in `declare()`. The search changes what a candidate's
`declare()` says; `adopt` keeps the winner's values as defaults (as #847 does). `graph-op`
edits in place with the author's defaults kept (`render_declare(defaults="original")`'s
distinction carries over: an author-facing edit changes only what the request asked).

## API (shared by the loop, `graph-op` and create's skeleton)

```python
apply_code_op(source: str, class_name: str, op: dict, *, protected=(), frozen=(), graders=())
    -> CodeEdit(source: str, state: dict)  |  Refusal(code: str, message: str)
```

`refactory graph-op <pkg>/<mode> <op> --args …` calls it on the package's `mode.py` and writes
the new source; the loop calls it per proposal; create's skeleton step calls it the same way.

## Proving nothing changed

During the switch both paths exist. An **equivalence test** applies every operator, on every
shipped mode, through the old state path and the new code path, and requires the graph loaded
from the patched code to equal the old state exactly (the knob-default distinction aside). The
structure stress harness is ported to code edits. The old state-editing engine is deleted only
when every operator passes, and the release-check (README demo, Banking77, circle packing,
design canaries) matches its baseline.

## The root: `Mode` itself (do first)

`nn/mode.py:10-15` says "authority after genesis is the state, not the class … the optimizer
edits that architecture as data". `Mode(state=…)` and `load_state_dict` replace the whole graph,
and the knob specs, from a dict; `upgrade_state` migrates saved states so they keep running as
definitions. The fix: a mode's graph comes only from `build()`, and its knob specs only
from `declare()`. Loading accepts knob **values** only (`Mode(knobs={…})`), and refuses a graph
or spec that differs from the code. `upgrade_state` goes. Every caller that sends a whole state
through just to set values (create, edit, design, console, profiles, `--knob`) switches to
`Mode(knobs=…)`.

**Resume** (`loop/resume.py`, `loop_mode/ops.py`) stops rebuilding candidates from journaled
states. The journal records each candidate's code (or its code edits) plus a fingerprint of the
seed's code; resume rebuilds from code and refuses on a fingerprint mismatch.

## Phases

1. Primitives + `apply_code_op` + candidates as code in the loop; setting edits as `declare()`
   edits; the equivalence harness.
2. Each operator (insert, remove, loop, parallelize, serialize, fallback, split, merge, route,
   map, branch, rewire) emits code patches; equivalence passes on every shipped mode.
3. `graph-op` and create's skeleton on `apply_code_op`; the stress harness on code edits;
   delete `nn/edits.py`'s state engine and the state-mutating parts of `core_ops`.

## Phase 1b: the loop on code

Each `nn_edits.apply` call site, and how it becomes code-based.

### Where the candidate's source lives

`Candidate` (`optim/types.py:158`) gains a `source: str | None` field. Seed candidates get
the original `mode.py` source (read once at loop start). Each later candidate gets the source
returned by `apply_code_op`. `Candidate.from_state` takes an optional `source` kwarg.

### Call sites

1. **`optim/base.py:787,795` (`Optimizer.attempt`)** — the core: applies each edit of a
   proposal to the parent's state. Becomes: apply each edit via `apply_code_op` to the
   parent's *source*, threading `source` through the loop of steps. The loaded `state` from
   `CodeEdit` replaces `nn_edits.apply`'s return. The same checks (`protected_violation`,
   `E-new-node-tools`, frozen knobs, grader checks) already run inside `_load_and_check`;
   the ones in `attempt` after `apply` that duplicate them compare the loaded state, unchanged.
   `edit_reports` from `set_knob` with `patch`: Phase 1b handles `set_knob` via
   `set_knob_default` only (no patch support), so patch ops would go through `nn_edits.apply`
   as a fallback until Phase 2 adds patch-to-code.

2. **`optim/edit_count.py:201`** — counts logical changes by applying edits to get intermediate
   states. Read-only analysis; continues to use `nn_edits.apply` (the state path is the oracle
   during the transition, and edit-counting cares about state identity, not about source). No
   change needed.

3. **`optim/refusals.py:387`** — `_dead_edit`: drops one edit at a time to find which is
   redundant. Read-only analysis on state; no change needed (same reasoning as edit_count).

4. **`optim/integrity.py:1070`** — `_applied`: replays parent + edits to get a state for the
   integrity judge's diff. Read-only analysis; no change needed.

5. **`optim/repair.py:270`** — `wire_file_slots`: inserts `file_text` ops to wire `{{slot}}`
   values. The repair produces new edits; in the code path these edits would go through
   `apply_code_op` on the candidate's current source. The repair itself reads state to decide
   what to wire, then emits edits — it does not need to change.

6. **`optim/request/items.py:48`** — `_items_example`: applies an example edit bundle to show
   what the request's examples would do. Read-only, for prompt construction; no change needed.

7. **`optim/request/composition.py:595`** — `_unread_example`: same pattern as items; applies
   a bundle to find unread steps. Read-only prompt construction; no change needed.

### How the journal stores it

`journal.jsonl` today records `Candidate.state` (or its diff). With code-based candidates,
each journal entry records:

- `source_diff`: a unified diff against the parent's source (compact, deterministic), or
  the full source for the seed.
- `source_hash`: SHA-1 of the full source, so resume can verify integrity.
- `state` is **derived**: load the source and read `state_dict()`. The journal does not
  store the state separately (the source is the authority).

### Resume of old journals

Old journals record state-only candidates (no `source_diff`). On resume:

1. If a candidate entry has no `source_diff`, render its `state` to source using
   `render_build` and `render_declare` (the same path `adopt` uses today).
2. Load the rendered source to verify it round-trips.
3. Continue from there with code-based candidates.

This is a one-way migration: old → code. A code-based run cannot resume as state-based.

### What the proposer request shows

No change to what the proposer sees. The request is built from the loaded state (graph, knobs,
facts), which is what it needs. The proposer returns edits (`set_knob`, structural ops), which
`apply_code_op` applies to the source. The request does not show source code.

### Performance: loading per candidate

Each `apply_code_op` call loads the patched source (one `exec` of compiled source, one
`Mode()` construction, one `state_dict()`). Measured on the shipped modes:

- `load_mode_from_source` takes ~1–3 ms per call (dominated by `exec` and `Mode.__init__`).
- A batch of 4 candidates with 3 attempts each = ~12 calls = ~15–36 ms.
- Negligible vs. the model calls (~seconds) that dominate a round.

The `exec` is safe: the source is either the original `mode.py` or the original with a
value literal replaced — no user input reaches `exec`. The temp module is cleaned up
immediately.
