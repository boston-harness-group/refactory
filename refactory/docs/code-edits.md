# Edits produce code

**The owner's rule (2026-12-03):** every change to a harness — a structural operator, a setting
change, a proposer's edit, create/edit's `graph-op` — produces **code**: an edit to the
harness's `mode.py` (`declare()` and `build()`). Nothing edits a graph's data and converts it
back. A graph exists only as what loading that code builds, and every check runs on it.

Chains are not yet supported: edit a stage's own mode and re-run the chain.

## Edit routes

The outer loop supports two edit routes, chosen per run via `LoopConfig.edit_route`:

| Route | Default | What a candidate holds | How an edit is applied |
|---|---|---|---|
| `"code"` | **yes** | source of `mode.py`, class name, package, launch values | `apply_edit_via_code` patches the parent's source; the loaded state is the result |
| `"graph"` | no | graph state dict (no source code) | `nn_edits.apply` edits the state directly |

Both routes keep every check: `validate_state`, protected and grader nodes, frozen knobs, the
exam guard, `E-new-node-tools`, the integrity judge. The route is set once at run start and
recorded in `config.json`, the journal and the report; a resume that asks for a different route
is refused (`LoopError`).

The routing logic lives in one module, `loop/edit_route.py` (`EditRoute`). No other module
inspects the route string directly; each site calls a method on the `EditRoute` object.

## The shape

```
edit request ──► plan (reads the LOADED graph, read-only) ──► code patch to mode.py
                                                                     │
                     same checks as today ◄── load the patched code ◄┘
```

* **Candidate = code.** A candidate holds the source of its `mode.py`, its class and package
  (and its parent id); its graph and knobs are whatever loading that source gives. The journal
  records each candidate's full source and the launch values that still apply (`run_inputs`)
  beside the state that code builds, so a run is reproducible from code alone. A run journaled
  before code edits resumes, but its candidates carry no code, so further edits on them are
  refused (`E-code-source`); start a new run.
* **Plan on the code, then patch.** An operator's decision logic (where a judge goes, how a
  loop is wired, which inputs are guaranteed at a join) plans on the candidate's code: each
  step of its plan is applied as a code patch and the patched code is loaded to see what it
  builds (`code_edits.simulate_with_code`). Strategies plan the same way: SkillOpt's proposer
  routes a multi-knob patch, spots a patch that changes nothing and finds a duplicate by
  patching the parent's code. Nothing plans by editing graph data, not even a copy; without
  code there is nothing to plan on, and the edit is refused (`E-code-source`).
  `tests/test_no_state_writes.py` forbids state edits in `loop/`, `optim/`, `code_edits.py`
  and the SkillOpt proposer.
* **Launch values.** A knob given a value at launch (`--knob`, `Mode(knobs=…)`) keeps it while
  edits leave that knob's own `declare()` entry alone. An edit that rewrites the entry writes
  the result into the code, and that launch value no longer applies (`CodeEdit.run_inputs`
  are the ones that still do).
* **Loads are kept.** Planning loads the same text several times (precheck, plan, final
  check), so the state a text builds is kept per exact text, class, package, file and launch
  values, and reused only while every file that build read (a program, a prompt) is unchanged.
  Each caller gets its own copy.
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
the knob name. When an anchor is found, the primitive patches it in place. When it is not — a
node built in a loop, a helper function, an id computed at runtime — the primitive writes an
imperative statement after the author's construction and before `return graph` (or a
`declare()` override entry), using Graph/Node's public API. For example,
`graph.nodes["x"] = graph.nodes["x"].with_field(...)` for a field change, or
`del graph.nodes["x"]` for a removal. This keeps every edit accepted regardless of how the
author wrote `build()`. All shipped modes are patchable (a test runs every operator on every
mode).

## Settings

A setting change is `set_knob_default` in `declare()`. The search changes what a candidate's
`declare()` says; `adopt` writes the winner's own code, followed by an `Adopted` subclass that
makes the run's launch values its defaults. Only a run journaled before code edits, whose
winner carries no code, is adopted by rendering `build()`/`declare()` from the recorded state,
and the adopt result says so (`note`). `graph-op`
edits in place with the author's defaults kept (`render_declare(defaults="original")`'s
distinction carries over: an author-facing edit changes only what the request asked).

## API (shared by the loop and `graph-op`)

```python
apply_code_op(source: str, class_name: str, op: dict, *, protected=(), frozen=(), graders=(),
              package="", knob_values=None)
    -> CodeEdit(source: str, state: dict, run_inputs: dict | None)  |  Refusal(code: str, message: str)
```

`knob_values` are the candidate's launch values; `CodeEdit.run_inputs` are the ones that still
apply after the patch (see *Launch values* above).

The loop calls it per proposal, through `Optimizer.attempt`. `refactory graph-op <pkg>/<mode>
<op> --args …` (`refactory_dsh/graph_op.py`) makes the same call on the mode's code: it loads
the class from its file, applies the op through `Optimizer.attempt` with the mode's own
invariants, protected and grading nodes and frozen knobs, and writes the patched source back
atomically (see [the command reference](cli.md#add-structure-with-the-outer-loops-operators)).

## Proving nothing changed

An **equivalence test** (`tests/test_code_edits_equivalence.py`) applies every operator, on
every shipped mode, through the state engine (`nn.edits`, kept only as the test's reference and
for create/edit/design) and through the code path, and requires the graph loaded from the
patched code to equal the state engine's result exactly (the knob-default distinction aside).
The outer loop's default route is code; the graph route (`edit_route="graph"`) reopens
the state path for runs that need it.

Operators plan only on code. When nothing sets the code simulator
(`code_edits.simulate_with_code`, which `apply_code_op` uses), an operator raises
`core_ops.NoCodeToPlanOn` instead of editing graph data. The graph engine is reached only
inside `core_ops.on_graph_data()`: the tests marked `graph_reference` (the equivalence test,
the structure fuzzer's checker, operator tests that build graphs) and
`scripts/probe_guard_pattern.py`. No run enters it. `tests/test_code_edits_standalone.py`
checks that an operator outside that context raises.

A run runs only a state its own code builds. Before a candidate is run (`loop/evaluate.py`,
and an incident's rerun in `loop/incidents.py`), `code_edits.require_state_from_code` builds
the candidate's code with its launch values and compares the result with the candidate's
state (`candidate_id`: graph and knob values). A candidate with no code, or whose state
differs, raises `StateNotFromCode`: a state edited as data is never run. The build is kept
per source text, so the check costs a lookup. Tests that need a particular state get it as
code: `tests/code_candidates.py` renders the state on a subclass of the mode (as `adopt`
does), or makes a child by a code edit.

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
