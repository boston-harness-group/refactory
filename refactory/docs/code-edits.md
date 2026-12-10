# Search on graph data, write the winner back as code

**The rule (2026-12-08, replaces the 2026-12-03 "edits produce code" rule):** a harness's
code (`mode.py`: `declare()` and `build()`) is its definition, and the outer loop **searches
on graph data**: a candidate is a state, and an edit is `nn.edits.apply` on it, with every
check run on the result. The code is the **output**: when a winner is adopted, it is written
into a copy of the searched mode's `mode.py` as the smallest change that builds it
(`refactory_dsh/writeback.py`). The author's loops, helpers and comments stay, and the change
reads as a diff.

Chains are not yet supported: edit a stage's own mode and re-run the chain.

This replaced an earlier design where every candidate *was* code and every edit a code
patch (`edit_route="code"`). That design made the loop's correctness depend on patching any
author's code, and on keeping a code planner and a graph planner in agreement; the
write-back moves the patching to one place, once per adopted winner, where a fallback exists.

## The shape

```
search:  state ──► nn.edits.apply ──► checks ──► run ──► score      (graph data only)
adopt:   winner state ──► diff against the searched mode's own state
                     ──► code patches to a copy of mode.py ──► load ──► must build the winner
```

* **Candidate = state.** A candidate holds its graph, knobs, ports and memory. The journal
  records states; a run journaled by the code route is resumed and adopted from its states
  (the extra source keys are ignored).
* **Operators plan on graph data.** An operator's decision logic runs on the graph engine
  (`core_ops`); `code_edits.simulate_with_code` remains for planning on code where a caller
  asks for it, and `core_ops.on_graph_data()` forces graph planning inside it.
* **Every check.** `validate_state`, protected and grader nodes, frozen knobs, the exam guard,
  `E-new-node-tools`, the integrity judge -- unchanged.

## Writing the winner back

`refactory adopt <run>` diffs the searched mode's own state against the winner's
(`writeback.diff_states`: nodes, edges and knobs) -- the two endpoints, never the edit
history, so edits that cancelled out leave no trace -- and writes each difference into a copy
of `mode.py` with the code-patch primitives below, choosing the most local form that works.
Each change is recorded with its **tier**:

| Tier | What it means | Examples |
|---|---|---|
| 1 | an existing line was edited or deleted | a knob's default in `declare()`; a literal `Node("id", ...)` keyword; a literal `graph.connect` removed |
| 2 | a statement was added | a new `graph.add(Node(...))` or knob entry; `graph.nodes[id] = graph.nodes[id].with_fields(...)` for a loop- or helper-built node |
| (flattened) | `build()` and `declare()` rendered whole from the winner's state | `--flatten`, or the fallback below |

A changed node is written all on its own line (tier 1) or as one `with_fields(...)` statement
(tier 2), never split: its fields are checked against each other when it is built (a binding
names one of its knobs, a rename one of its files).

The written source is loaded and built, and the result must equal the winner's state
(`writeback.verify_round_trip`, which names the first difference: `graph mismatch`,
`knob 'x': spec mismatch`, or the load error). When writing raises or the check fails, adopt
**falls back** to the flattened render and says why (`note`). `--flatten` asks for the
flattened render outright. Either way `.adopted.json` carries a `writeback` record:
`{"minimal": true, "changes": [{description, tier}, ...], "in_place": n, "fallback": n}`, or
`{"minimal": false, "reason": ...}`.

The automatic system-prompt knob on an agent node (`<step>__system_prompt`) is left to the
mode only when the mode would make it exactly the same way by itself (same value, same
description). Otherwise -- the search changed the prompt, or a copied node's knob keeps the
original's description -- the knob is declared in `declare()`, and since the mode then no
longer adds it to the node, the node's `knobs` and its `system_prompt_template` binding are
written too (on the node's own line where it is literal, else in its `with_fields(...)`).
`test_writeback.py` runs every automatic prompt knob of every shipped mode through this.

`refactory graph-op` runs its op through `Optimizer.attempt` on graph data with the mode's
own guards, then writes the result into the mode's file the same way; a result that cannot be
written as a change is refused (`E-write-back`), never flattened over the author's code.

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
the knob name. When an anchor is found, the primitive patches it in place. When it is not — a
node built in a loop, a helper function, an id computed at runtime — the primitive writes an
imperative statement after the author's construction and before `return graph` (or a
`declare()` override entry), using Graph/Node's public API. For example,
`graph.nodes["x"] = graph.nodes["x"].with_field(...)` for a field change, or
`del graph.nodes["x"]` for a removal. This keeps every edit accepted regardless of how the
author wrote `build()`. The write-back's ``appended`` form works the same way: it addresses
the node by id on the built graph rather than by its construction
(`tests/test_attempt_operators.py` writes every operator's result back on the shipped modes).

## Settings

A setting change is `set_knob_default` in `declare()`, written in place on the knob's own
entry, so the adopted mode's defaults are the winner's values. `graph-op` edits in place with
the author's defaults kept (`render_declare(defaults="original")`'s distinction carries over:
an author-facing edit changes only what the request asked).

## API

```python
diff_states(seed_state, winner_state) -> StateDiff
write_back(original_source, class_name, seed_state, winner_state, *, package="",
           exclude_knob_values=None)
    -> WritebackResult(source, changes: list[WritebackChange(description, tier)])
verify_round_trip(source, class_name, winner_state, *, package="") -> str | None  # the mismatch
```

`apply_code_op(source, class_name, op, ...)` (one operator as a code patch) and the
primitives remain in `code_edits.py` for callers that edit code directly.

## How it is tested

* `tests/test_writeback.py`: the diff, anchored vs statement changes, and the round trip.
* `tests/test_attempt_operators.py`: every operator in `nn_edits._specs()` through
  `Optimizer.attempt`, each accepted result written back into its mode's code.
* `tests/test_adoption.py`: a knob winner is a one-line change; a structural winner keeps the
  author's build; `--flatten` and the fallback say so.
* `tests/test_graph_op.py`, `tests/test_core_op_fixes.py`: graph-op results written into
  hand-written and rendered modes, and the `E-write-back` refusal.

## History: the code route (2026-12-03 to 2026-12-08)

The sections below record the plan and findings of the code route, kept for the decisions
they explain. The code route itself (`edit_route`, candidates holding source,
`require_state_from_code`, `NoCodeToPlanOn`, the dual-route parity tests) was removed.

## The root: `Mode` itself (do first)

**Status:** partly done. A mode's graph comes from `build()` and the loop seeds every run from
the mode's code; `Mode(state=…)` and `load_state_dict` remain only to load recorded snapshots,
and `upgrade_state` remains. Resume reads each candidate's journaled code; there is no code
fingerprint yet. The plan as written:

`nn/mode.py:10-15` said "authority after genesis is the state, not the class … the optimizer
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

## Value-only callers (switched to `Mode(knobs=…)`)

These callers only set knob **values**, not graph structure. Switched in Phase 2:

| Caller | File | How |
|---|---|---|
| `interactive.prepare` | `interactive.py:184` | `Mode(knobs=…)` directly |
| `run_on_dsh` | `interactive.py:291` | `with_knobs(Mode, overrides)` |
| `interactive.run` | `interactive.py:432–433` | `Mode(knobs=_parse_knob_overrides(…))` |
| `console._knob_env` | `console.py:311` | `with_knobs(Mode, overrides)` |
| `profiles.launch` | `profiles.py:460–464` | `Mode(knobs=settings["knobs"])` |

## Create/edit/design call sites (old path, for the create session)

These callers still use `with_knobs(state_dict, …)` → `nn.edits.configure`, building
a full state dict. They switch when create/edit/design move to code-based edits:

| Caller | File:line |
|---|---|
| `create._apply_config` | `create.py:1216–1219` |
| `edit._apply_config` | `edit.py:104–107` |
| `design._prepare` | `design.py:927–933` |

## Switching over (owner, 2026-12-03, final)

Go for the code approach. When the equivalence test passes for every operator on every shipped
mode and the release-check matches its baselines, the code path is switched on and the state-
editing path is **deleted** in the same change. The rollback is git: the deletion is one
revertible merge, and its PR names the last commit with the state path.

## Code values are code files (owner, 2026-12-03)

Editable code inside a harness (a code step's program, `refactory_dsh.snippet:run`, and a
code gate's evaluator, `snippet:gate`) is today a plain `str` knob, so nothing marks it as
Python. Change:

1. **A `code` knob kind.** Its value must parse as Python and define the callable the step runs,
   checked before any candidate runs.
2. **Its source of truth is a file in the package** (e.g. `programs/<step>.py`), which the step
   runs. A loop edit to the knob writes that file; the harness reloads and the usual checks run.
   Authors and reviewers see a normal Python file; tests can import it.
3. **Migration:** discovery_math's three programs move from strings to files, proven equivalent
   (an identical loaded harness and identical scores on the demo and the real task).

Long prompts may optionally be backed by `prompts/*.md` files through the same mechanism; that
is not required.

**Status:** 1 and 3 are built (discovery_math's `program` knobs are `code` knobs whose defaults
are read from `programs/*.py`). 2 is not: a loop edit to a `code` knob writes the new program
into `mode.py` (the knob's `declare()` entry, or the helper that makes it), and the file keeps
the starting program. The same holds for the file-set plans below: a candidate is its
`mode.py` source today, and `adopt` writes that source.

## The general rule: content that is code, or long, lives in files (owner, 2026-12-03)

Executable content, and long content people review, lives in **files in the package**; the
harness's code refers to them; every edit (by people, create, edit or the outer loop) writes
files. Instances: code steps and code gates (`programs/<step>.py`, `code` knobs), long prompts
(optional, `prompts/*.md`), check and setup scripts for design and create runs (`checks/*.sh`;
create session).

- **Automatic, not left to the model.** An operator that adds a code step creates
  `programs/<step>.py` with the proposed code, adds the `Node(...)` that runs it, and declares a
  `code` knob backed by that file. Later edits to that knob rewrite the file. The proposer
  supplies only the code text, and its request shows code knobs as files.
- **A candidate is a set of files.** A candidate is the package's files (`mode.py` plus
  `programs/`, `prompts/`, ...), journaled as its changed files plus a fingerprint; `adopt` writes
  the winning file set; resume rebuilds from those files.

## Compatibility of file-backed values

- **The file is resolved into the knob's value when the harness loads.** Everything downstream is
  unchanged: the validator, the snippet runner (the sandbox needs no file access), the walker, the
  spine (the lowered JSON still carries the code), and the proposer's request (it shows the value,
  labelled with its file).
- **Fingerprints** used for resume and pins cover `programs/`, `prompts/` and `checks/` as well as
  `mode.py` and `ops.py`.
- **Packaging:** package-data ships those folders; a test installs a package and checks the
  files are present.
- **Program files are not package modules.** The sandbox runs them; the harness never imports them.
  Tests may load them explicitly.
- **Equivalence:** discovery_math with file-backed programs loads an identical harness and scores
  the same on the demo and the real task.

## The state dict carries values only (owner, 2026-12-03)

*Status (2026-12-05):* not done. The owner chose the run-time check above first; the full
values-only format follows after the test fest. Saved states still carry the compiled graph,
and the check refuses any state the candidate's code does not build.

In the final phase, together with deleting the state-editing path: `state_dict()` holds knob
**values** only, plus a fingerprint of the code it came from — the PyTorch "weights".
`load_state_dict()` accepts values only, so there is no graph to load. The graph is compiled
output: `mode.graph()` builds it from code, and everything that reads it (the validator,
lowering, the proposer's pipeline view, the UI, fingerprints) uses that. Records that keep a
compiled-graph snapshot label it as one, and no loader accepts it as input. This makes editing
the graph impossible, not just refused.

## Phases

1. Primitives + `apply_code_op` + the equivalence harness; settings as `declare()` edits.
2. The root: `Mode` builds its graph only from `build()`; resume rebuilds from code plus a
   fingerprint; candidates as code in the loop.
3. Each operator (insert, remove, loop, parallelize, serialize, fallback, split, merge, route,
   map, branch, rewire) emits code patches; equivalence passes on every shipped mode.
4. `graph-op` and create's skeleton on `apply_code_op`; the stress harness on code edits; the
   release-check matches its baselines; then delete the state path (one revertible merge).

## Phase 1b: each `nn_edits.apply` site → code-based

Every site that calls `nn_edits.apply(edit, state)` switches to `apply_code_op(source,
class_name, edit)`, producing patched source whose loaded state is the new candidate. The
candidate holds its `mode.py` source (or a diff against parent); the state is what loading
that source gives.

| # | Site | File:line | Role | How it becomes code-based |
|---|---|---|---|---|
| 1 | `Optimizer._apply_step` | `optim/base.py:787,795` | Main loop: applies one proposed edit to build a candidate. | Each candidate carries source; `apply_code_op` patches the parent's source. The result is `CodeEdit.source`, whose loaded state replaces the old `nn_edits.apply` result. `default_item_inputs` replay (line 795) patches the same source a second time. |
| 2 | `edit_count._replay` | `optim/edit_count.py:201` | Replays edits to count how many a candidate has. | Replays `apply_code_op` on successive sources. Each step's output source is the next step's input. Count stays the same; the edit list is still indexed. |
| 3 | `repair._add_readers` | `optim/repair.py:270` | Inserts `file_text` reader nodes for prompt slots that name files. | Applies `insert_before` on the candidate's source. When structural ops land (Phase 3), this uses `apply_code_op` with `insert_before`. |
| 4 | `refusals._essential_step` | `optim/refusals.py:387` | Leave-one-out: finds which edit in a bundle is essential. | Replays all-but-one edits on the seed source via `apply_code_op`. Comparison uses `candidate_id` on the loaded state, unchanged. |
| 5 | `integrity._replay` | `optim/integrity.py:1070` | Replays edits to build a state for the integrity judge's diff. | Same as site 2: sequential `apply_code_op` on source. The returned state is the loaded result. |
| 6 | `composition._unread_check` | `optim/request/composition.py:595` | Applies a bundle to check whether new steps read their predecessors' outputs. | Sequential `apply_code_op` on the example source. `core_ops.unread_by_bundle` runs on the loaded states, unchanged. |
| 7 | `items._apply_bundle` | `optim/request/items.py:48` | Applies a bundle to check item-input defaults for new steps. | Same as site 6: sequential `apply_code_op`, then `core_ops.unread_new_steps` on the loaded state. |

**Common pattern:** sites 2, 4, 5, 6, 7 replay a sequence of edits. With code-based
candidates, each carries its source; replay applies `apply_code_op` in sequence, each step's
`CodeEdit.source` feeding the next. The loaded state is obtained by
`load_mode_from_source(result.source, class_name)` when needed for validation or comparison.

**Dependency on Phase 3:** sites 3, 6, 7 use structural ops (`insert_before`, `remove`).
They switched once Phase 3 landed those ops in `apply_code_op`; every site above now patches
code.

## Structural comparison: `broad` preset

`optimize circle_packing/adaptive --optimizer random --preset broad --evaluator walker --epochs 2 --batch-size 4 --max-evaluations 8 --seed 5`

| | main | branch (code path) |
|---|---|---|
| seed score | 0.875 | 0.875 |
| best score | 0.955 | 0.955 |
| best edit | set_knob grid=18 | set_knob grid=18 |
| candidates | 4 | 4 |
| accepted ops | set_knob ×3 | set_knob ×3 |
| structural wins | 0 | 0 |
| nodes | 8 | 8 |

Edits, scores, and structure are identical. Candidate IDs differ because this branch's
`candidate_id` strips `spec.default` from the hash (spec defaults come from code, not
from the edit, so two candidates that differ only in what `declare()` bakes as the default
are the same candidate).

## Structural comparison: `knob_only` preset

`optimize circle_packing/adaptive --optimizer random --preset knob_only --evaluator walker --epochs 2 --batch-size 4 --max-evaluations 8 --seed 5`

Same result as `broad` (the random optimizer with this seed chose only knob edits in both
presets). Edits, scores, and structure match.
