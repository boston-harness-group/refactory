# The refactory system, as built

Audience: someone who has to change this code, and needs to know what the pieces
are and why they are shaped that way. The descriptions follow the implementation; example outputs illustrate their recorded configuration and are not a guarantee for every model or workload.

This describes the system that exists now. It replaces an earlier one built on
`refactory_dsh.ops.scaffold` and `refactory_dsh.ops.outer_loop`, which are gone.
The requirements that earlier system failed to meet are recorded at the end, under
[Why it looks like this](#why-it-looks-like-this).

---

## 1. The one-sentence version

A **mode** is a Python class whose architecture and parameters are serializable
data, and the **outer loop** is a program that searches over those data for a
better one. The vocabulary is PyTorch's, deliberately.

## 2. The PyTorch mapping

| PyTorch | here | where |
|---|---|---|
| `nn.Module` | `Mode` | `refactory_dsh/nn/mode.py` |
| `nn.Parameter` | `Knob` | `refactory_dsh/nn/knob.py` |
| `state_dict()` | `Mode.state_dict()` | `mode.py` |
| `load_state_dict()` | `Mode.load_state_dict()`, strict | `mode.py` |
| `torch.optim` | `Optimizer` | `refactory_dsh/optim/` |
| forward pass | `Mode.run()` | `mode.py` |
| **loss / cost function** | **`Evaluator`** | `refactory_dsh/evaluators.py` |
| loss value | `Loop.loss_step()` | `refactory_dsh/loop.py` |
| backward pass | `Loop.backward()` | `loop.py` |
| `optimizer.step()` | `Loop.step()` | `loop.py` |
| training loop | `Loop` | `loop.py` |
| `torch.save` | `history.read_run` / the journal | `history.py`, `loop.py` |

**Three extension points, all seams.** `Optimizer` proposes and cannot run
anything; `OuterLoop` owns the search; `Evaluator` answers the one question the
loop's loss is built on — *given a mode and a state, run it and tell me what it
scored*. Each is a base class with a registry, so a new one is a new class and not
a new branch. The evaluator was a string compared against a literal inside
`Loop._evaluate` until issue #34.

**The code is the architecture, as in PyTorch.** The class's code (`declare()` and `build()`) is
the architecture, and setting values are the parameters. The graph is what `build()` produces;
the outer loop searches structure on a copy of it, and the result goes back into the code:

> The **code** is the authority. The search edits the graph it builds as data; the winner is
> written back into the code as the smallest change that builds it.

(See [Search on graph data, write the winner back as code](code-edits.md). From 2026-12-03 to
2026-12-08 every search edit was itself a code patch; that route was removed.)

A knob is therefore consumed by a node at run time and is never read by `build()`
to choose structure. The validator refuses a knob that no node consumes (`V7`), so
the two mechanisms cannot be confused.

`score()` and `invariants()` are **methods**, and are not in the state. No
proposal can reach them. That protection is structural, not defensive.

## 3. The state model

```python
state = {
  "version": 1,
  "graph":   {"start": "task_input", "nodes": {...}, "edges": [...]},
  "knobs":   {"grid": {"value": 10, "spec": {...}}},
  "ports":   [...],   # what the run publishes
  "memory":  [...],   # named namespaces, each with a retention policy
}
```

Serialize/parse is **canonical**: nodes sorted by id, edges by
`(source, target, condition)`. That is what makes `build() -> state -> build()` an
identity rather than an approximation — `refactory_dsh/nn/graph.py`.

The layer below a `Mode` is refactory's own language — `Graph`, `Node`, `Edge`,
`Workflow.to_dict()`. The graph is *data*: an optimizer edits this, never Python
source, which is what makes a candidate revertible, diffable and exactly validatable.

## 4. The validator

`refactory_dsh/nn/validate.py`. A candidate is judged *before* anything runs, so
an invalid proposal costs no evaluation budget. The codes are published to the
optimizer's prompt via `rules_text()`.

| code | rule |
|---|---|
| `V0` | the state must be readable: it needs a graph, and the graph must parse |
| `V1` | the graph must name a start node, and it must exist |
| `V2` | every node must be reachable from the start node |
| `V3` | the graph must have a terminal (a node with no out-edge) |
| `V4` | a non-gate node has at most one out-edge, and it carries no verdict |
| `V5` | a gate has at least two out-edges, each with its own condition, and no unconditional one (one is `proceed` when it declares `on_exhausted: continue`); a code or verdict gate's conditions are single words (no spaces or punctuation), as its answer is read as one word |
| `V6` | every file a node reads must be written by a node on a path from start to a terminal (an agent's reads are held to every path by V15) |
| `V7` | every knob a node consumes must be declared, and every declared knob must be consumed |
| `V8` | every call and evaluator must resolve to a real callable |
| `V9` | every knob value must be of the declared kind and within its bounds; a required knob must be non-empty |
| `V10` | every cycle passes a gate; after explicit `reloop` edges are removed, each cyclic region has one gate that owns its retry budget |
| `V11` | every declared port must be a file some node on a path writes |
| `V12` | a fork's targets, a join's sources and a data node's subgraph must name nodes that exist; a data node's entry reaches its exit, which is not a gate and has no out-edge; a pass is entered only through its data node and never leads back to it |
| `V13` | a data node must not appear inside a fork branch |
| `V14` | every field binding must name a declared knob of the field's kind (`str` for the two templates and `code`, `int` for `max_iterations`, `parallelism` and the route settings `route.max_completion_tokens`, `route.max_thinking_tokens`, `route.max_turns`, `route.bash_timeout_ms` and `route.bash_output_chars`), once per field; the field must be in the bindable allowlist, `parallelism` only on a data node and a `route.*` setting only on an agent (`Node.bound_route`: its knob's value on the step's own route on both runtimes, 0 leaving it unset) (the node must also list the knob in its `knobs`, checked when the node is built) |
| `V15` | a node's required inputs are produced upstream on every path to it (a data pass's own outputs stay in the pass): an agent's reads and every `{{name}}` its prompts fill in (not a knob, not in its `feedback_keys`, not inside an `{% if name %}` on the same name), an op's or a gate's `required_reads` and `inputs` (facts), and every `{{name}}` in a knob an op that fills facts reads; a `tool_policy: none` or `refused` agent declares exactly one write |
| `V16` | a fork has one unconditional out-edge, to its join, and each join belongs to one fork; branches are disjoint, never lead back to the fork or past the join, declare no shared facts or conflicting files, and a gate in a branch reloops only inside it; a join is entered only from its fork's branches and waits only for nodes every run of their branch visits |
| `V17` | no node outside the grader side (the data nodes, the mode's protected and grader nodes) consumes grader-derived data: what a data pass publishes, the runtime's grading files, a Task's `grader_outputs`, what a grader node writes or produces, and whatever a node consuming any of these writes or produces in turn -- through a prompt slot or an {% if %} condition on it (bound fields included), `feedback_keys`, reads, required_reads or `inputs`; see outer-loop.md |
| `V18` | a code node (`call` `refactory_dsh.snippet:run`, or `evaluator` `refactory_dsh.snippet:gate`) has code that parses, defines `main(inp)`, is at most 4096 bytes, imports only `re`, `json`, `math`, `collections`, `itertools`, `statistics`, `fractions`, `unicodedata` or `string`, and uses no `open`, `exec`, `eval`, `compile`, `__import__`, `getattr`/`setattr`/`delattr`, `globals`/`locals`/`vars` or dunder name or attribute (checked without running it); no other node carries code; a verdict gate (`refactory_dsh.snippet:verdict`) declares a `required_reads` file or an `inputs` fact to read its verdict from; see outer-loop.md |
| `V19` | a no-tools agent or a code op that sets no fact has a reader for what it writes: a step whose every file is written again by a no-tools agent, on every path from it, before any node reads it or may read it (a Python op or gate, an agent with tools, a data pass) and before the run or its pass ends, is refused, since its work is lost; a declared read, a `produces` fact, a code op that may skip the write, or the end of the run keeps it |
| `V20` | a `{{name}}` slot an edit leaves in a knob (one its parent did not already leave unfilled at the same node and knob; seeds and `--knob` values are not judged) is filled in only where a runtime fills it: an agent's `prompt_template` and `system_prompt_template` (so the knobs bound to them, such as `<id>__task` and `<id>__system_prompt`) and a knob read by an op marked `nn.fills_facts`; a slot in a knob any other node reads would reach it as written, so it is refused (a knob bound to a code node's code is Python, not a template); see outer-loop.md |
| `V21` | an op or gate whose callable finds its files by role (`nn.by_declaration` with `files`) finds each of its required reads as one role's file, and each role its `renames` `reads` names is one it was built with: it finds them by name (`nn.declared_files`), never by position, so an edit that renames or removes one of its reads leaves it knowing which file is which |
| `I:` | the mode's own rule, stated in `Mode.invariants()` |

Two properties of the implementation are themselves tested:

- The `RULES` table and the codes the code actually emits are the **same set, in
  both directions** — an AST test, so a new rule cannot be added without
  publishing it (`refactory/tests/test_integrity.py`).
- `on_path_nodes` is what `V6` and `V11` are computed against, so a node that is
  unreachable neither satisfies a read nor validates a port.

The validator is **naive on purpose**: it rejects, it never repairs. Repairing
hides the edit that caused the problem.

## 5. The edit algebra

`refactory_dsh/nn/edits.py`. The outer loop's edits: each applies to a state, and an adopted
winner is written back into the mode's code ([write-back](code-edits.md)). The operations:

- **15 operations**: `add_node`, `remove_node`,
  `add_edge`, `remove_edge`, `set_knob`, `add_knob`, `remove_knob`,
  `insert_after`, `insert_before`, `wrap`, `bypass`, `duplicate`, `split`,
  `reorder`, `loop`.
- The first seven are primitives; the rest are **macros** — literal compositions of
  primitives, so a macro cannot express anything a sequence of primitives could not.
- **3 presets** declare which operations a run may use: `broad` (15),
  `conservative` (4), `knob_only` (3).
- **`set_knob` is the one edit that moves a knob**, in exactly one of two forms:
  `value` replaces the whole value; `patch` is an ordered list of text edits,
  each `{"kind": <action>, "target": ..., "content": ...}` with the action
  (`replace`, `delete`, `insert_after`, `insert_before`, `append`) under
  `kind` (an entry without it is refused, naming the key), and
  `config` for the matching and protected-region policies, applied to a `str`
  knob as one patch. Both or neither is refused, and so is a patch on any other
  kind. A frozen knob refuses both forms. Random search samples only the `value`
  form, so seeded random runs are unchanged by the patch form.
- **Field bindings**: a node may declare that a knob sets one of its fields via
  `field_bindings`. Only fields in the `BINDABLE_FIELDS` allowlist
  (`system_prompt_template`, `prompt_template`, `max_iterations`, `parallelism`)
  may be bound; V14 refuses everything else. Both runtimes read a bound field
  through `Node.bound` (the walker at run time, lowering for the spine), so a run
  sees the knob's value wherever it would have seen the field.
- **Every agent node's system prompt is a knob.** `Mode` declares an open `str`
  knob `{node_id}__system_prompt` for each agent node, defaulting to its
  `system_prompt_template` (or `""`), and binds it to that field, so `set_knob`
  can change it; a `{{slot}}` in the original template must stay in every new
  value. The user prompt (`prompt_template`) is not a knob unless the
  author binds one. To keep a system prompt fixed, declare the knob yourself with
  `frozen=True` and bind it on the node, which stops the automatic one:

  ```python
  @classmethod
  def declare(cls):
      return {"solve__system_prompt": nn.Knob(SYSTEM_PROMPT, "str", frozen=True)}

  # in build():
  nn.Node("solve", "agent", ..., system_prompt_template=SYSTEM_PROMPT,
          knobs=("solve__system_prompt",),
          field_bindings=(("system_prompt_template", "solve__system_prompt"),))
  ```

  LiveMath freezes every agent node's system prompt this way, block by block
  (`livemath/blocks.py`), so the optimizer edits only the `skill` knob.

```bash
python -c "from refactory_dsh.nn import edits as E; print(E.names())"
```

## 6. The extension points

There are three kinds of thing that can be plugged into a run, and they are separate
on purpose:

- **`Optimizer`** — proposes. `propose()` returns `Proposal`s; the harness
  validates and evaluates them. It cannot run anything, so it cannot waste budget.
  Eight ship: `random`, `hill_climb`, `evolutionary`, `archive`, `islands`, `map_elites`, `pareto`, and `autoresearch` (which asks a model).
  The five that choose parents are also **parent pickers**: `parent_picker: map_elites`
  with `--optimizer autoresearch` pairs a picker (where to search) with a proposer (what
  to write) as one optimizer (`optim.compose.PickedParent`). Each step the picker
  chooses the candidate; the request the model reads describes that candidate's
  pipeline and knobs, says who picked it and why, and every proposal is applied to it.
  `map_elites` groups candidates by pipeline shape (`optim.pipeline_shape`: agent
  steps, a gate or verdict loop, a parallel fork, a code node, size), so a structurally
  new candidate is the best of its own group.
- **`OuterLoop`** — owns the search. `run()` is `init -> Run -> strategy ->
  report`, and every step a strategy would change (`select_parents`, `propose`,
  `batch_size`, `accepts`, `update`, `should_stop`, `on_epoch_end`) is a method to
  override rather than code to copy.
- **`Evaluator`** — runs a mode and reports what it scored: the loop's loss. Two
  ship. `walker` runs the graph in this process and is the fast one a search needs;
  `dsh` lowers the state to IR and runs it on the runtime that ships, at the cost of
  a process boot per candidate. `out_of_process` says which is which without
  matching on a name.

```bash
python -c "from refactory_dsh import evaluators as E; print(E.names())"
# ['dsh', 'walker']
```

All three take the same shape: a base class, a `REGISTRY` keyed by `name`, a
`create(name, ...)` that fails loud on an unknown one, and a `register()` for a new
implementation. `tests/test_evaluators.py` asserts that a third evaluator needs no
edit to `loop.py`, because that is what a seam is for.

`Run` is what a strategy is handed: `attempt` (apply a typed edit and validate it,
microseconds, no budget) and `evaluate` (one inner run, one unit of budget). The
API makes it impossible to blur those two.

**Search pieces any strategy can use** (`outerloop.py`). Selection on held-out parts
is the library's, not one strategy's:

- `ValidationGate` accepts a candidate only when its val score strictly beats the
  incumbent's (the current candidate, or a named one such as its parent), and keeps
  the best on val. Val scores are cached by `Candidate.id`, the id of the whole state
  (graph and every knob value), so a candidate is rolled out on val once whichever
  knob or node an edit changed. Its state is plain JSON, journaled with the
  strategy's.
- `FinalEvaluation` is the post-training block: the final candidate's val check
  (promoted to best when it beats it), then the seed, the best and the final
  candidate on test with the run seed, concurrently through `evaluate_many`, each
  phase saved so a resumed run continues where it stopped.
- `Run.keep` journals what it keeps and `Run.candidate(id)` returns it, so a strategy
  saves candidate ids (not knob values) and gets the candidates back after a resume.
  A candidate made from several parents (a crossover, a merge) names the ones besides
  `parent` in `Candidate.parents` (from `Proposal.parents`; lineage, not identity). The
  journal, a resume, the pending file and `describe` carry them, written only when there
  are any, and `Run.keep` refuses one the search does not hold or one named twice.

The default loop uses the gate whenever the parts manifest has val items, with any
optimizer (there is no switch), and then
evaluates as SkillOpt does; only where edit ideas come from differs. Train rollouts use
SkillOpt's per-epoch seed (`train_batch_seed`: `seed + epoch*1000 + 1`). Each candidate
evaluated on train, one whose train run failed included, is rolled out on val and is
accepted only when it beats the gate's current candidate there; that candidate is the
parent, for every optimizer; the optimizers, parent pickers and strategies that need
a population of parents (`archive`, `evolutionary`, `islands`, `map_elites`;
`autoscientists`, `best_of_n`, `reflective`) are refused with it. After a normal end the last epoch's proposals are scored,
and with a test part `FinalEvaluation` runs, so the held-out audit compares the winner's
val and test scores. A round's train evaluations run concurrently, then its val
rollouts, up to `max_concurrent_evaluations` at once under the run-wide item limit;
the gate's decisions are still taken in population order. The best on val among the accepted candidates a person has not
rejected is the winner, in the report and for `adopt`. Without the gate every built-in strategy
also scores the last epoch's proposals when the run ends normally (its epoch bound, or a
curriculum's last stage), so a run of N epochs scores all N proposal rounds; strategies
that drive their own epochs (`reflective`, `adaptive_meta`, the curricula) included.
Under the gate those strategies now get the same ending as the default loop: the last
proposals gated, then `FinalEvaluation`. `early_stop_patience: N` and `early_stop_at_full_val` on add SkillOpt's early
stop (see [outer-loop.md](outer-loop.md)). SkillOpt (`refactory_packages/skillopt`)
is built from the same pieces plus `SkillOptProposer`, its optimizer steps (analysts,
failure-first merge, ranked edit budget, patch, slow update, meta skill) as a part
whose output is `set_knob` edits, so another strategy can reuse it. It edits one text
knob (`skill` by default, the `knob` strategy option) or several (the `knobs` option).
With several, SkillOpt still sees one document: a header naming the graph's agent
steps, then each knob's text under a `<!-- SECTION <knob>: <use> -->` line. Its procedure
runs on that document unchanged, once per epoch, and the patch is mapped back as one
`set_knob` patch per knob it touches. An edit goes to the first knob whose text holds
its target. An append, or a target found nowhere, goes to the last knob, which also
holds the SLOW_UPDATE region. An edit whose target crosses a section boundary or a
SECTION line is refused on its own, never split, and the rest of the patch applies.

**Twelve of SRF's thirteen modes are ported, split across both buckets** (the
thirteenth, `ai_sci_v1`, was an earlier staged variant and was deleted in favour of
`staged_curriculum`), and the split is asserted so a port cannot go missing or be
filed wrongly:

```bash
python -c "import refactory_dsh.strategies as S, refactory_dsh.optim as O; \
print('loops  ', S.names()); print('propose', O.names())"
# loops   ['adaptive_meta', 'autoscientists', 'best_of_n', 'default', 'reflective',
#          'reflective_sampler', 'research_then_optimize', 'staged_curriculum',
#          'tree_search']
# propose ['archive', 'autoresearch', 'evolutionary', 'hill_climb', 'islands',
#          'map_elites', 'random']
```

Four of the twelve are **optimizers** — `scs`, `evox`, `openevolve` and `karpathy`
— plus `map_elites`, which lives in `srf/lab/` rather than among the modes and is
counted by `SRF_LAB_PORT_COUNT`. The other eight are outer loops. `SRF_PORT_COUNT` is
the total, so `12 - len(SRF_OPTIMIZER_PORTS)` is the loop count rather than a number
kept in step by hand.

They were all loops until issue #32, and the cause was the contract rather than the
filing: `Loop.optimizer_step` passed a proposer only the elite, and
`Candidate.describe()` carries a score and the edits that produced it but **not the
state**. A policy that needs a wider pool — islands, a niche grid, a tournament over
an archive — could not be written as a proposer. The loop hands over the evaluated
population now and the optimizer selects, which is why `ProposalContext` carries
`elite`: an optimizer with no parent policy of its own takes that many, so widening
the pool does not silently change what it proposes. Its `render()` also shows a
per-epoch sample of the edited candidate's train items in full: input, each step's
output, expected vs predicted (docs/outer-loop.md, "What the optimizer sees").

## 7. The loop

`refactory_dsh/loop.py`. The eight steps are named like a training loop, and they
are also the nodes of `loop_mode/loop` (see §9), which is what lets a further loop
search the loop.

| step | signature | what it does |
|---|---|---|
| `init` | `() -> None` | seed the population, refuse a target that cannot run |
| `forward` | `() -> int` | evaluate the batch; the only step that spends budget |
| `loss_step` | `() -> dict` | turn the batch into one number |
| `backward` | `() -> dict` | read the traces into the gradient |
| `optimizer_step` | `(run=None) -> (candidates, rejections)` | propose, validated before anything runs |
| `step` | `(candidates, run=None) -> list` | install offspring that are genuinely new points |
| `scheduler` | `(*, evaluated=0, proposed=0) -> bool` | close the epoch, say what bound the run |
| `report` | `() -> dict` | the visibility surface |

A candidate is a state dict plus its lineage. Evaluating one is a forward pass:
materialize the mode from the state, execute its graph, score the run. An invalid
candidate never reaches `forward` at all — it is refused with a reason, and the
reason is reported (`summarise_reasons`, `I:` first).

Confirmed by running the running example:

```bash
uv run refactory optimize circle_packing/adaptive \
  --epochs 2 --batch-size 4 --optimizer random --seed 5 --runs-root /tmp/walk
```

seed `0.875` → best `0.955`, bound `epochs`, 8 inner runs, no structural win, and refusals across
`V2 V3 V5 V6 V7`, `I:fact_produced`, `E-shape` — none of which cost a run.

## 8. Durability, and what a run leaves

A run is a **directory**, because a reader should not need a service to read it.
`refactory_dsh/history.py`, `observe.py`.

The loop's `--runs-root` names that directory. The console's `--runs-root` names a
**parent** of run directories, because `console start` gives every run a
subdirectory; to read a run the loop wrote directly, pass `console --run <the
directory>`.

- `journal.jsonl` — every event, append-only. This is the run's durable state, and
  the **only** place a candidate's whole state is written down. Resume replays it
  (`Loop(config.resume=True)`).
- `run.json` — the layout version. A reader fails loudly on a foreign layout
  rather than half-reading it (`RunVersionError`, `RUN_VERSION`).
- `report.json` / `report.md` — the visibility surface.
- `gradient.json`, `loss.json`, `state.json`, `config.json`.
- `progress.jsonl` — one line per candidate evaluated, not per epoch, so a reader
  can tail a run that is still going.
- `manifest.json` — what to render and as what; `rejections.jsonl`.
- `runs/<candidate-id>/candidate.json` — per-candidate measurement.
- `traces/<candidate-id>/...` — every evaluated item's full trace, a file per model
  call; written only, read by nothing in the run (`outer-loop.md`, "Item traces as files").

See [On-disk format compatibility](compatibility.md) for each format's version
field, what happens with older and newer files, and the compatibility rule.

The exception worth knowing: `report.json`'s `best` is a `describe()` — id, parent,
score, edits — and carries **no state dict**. To get a candidate's architecture you
read the journal. That is a known gap; see §11.

## 9. The two runtimes, and the tower

- The **walker** (`refactory_dsh/nn/executor/walker.py`) is an internal runtime: it
  executes a graph in-process.  The direct entry points (`python -m
  refactory_dsh.design`, `python -m refactory_dsh.create`, `python -m
  refactory_dsh.edit`) are internal; the public way is the `refactory` CLI.
- **DSH** is the runtime that ships. `refactory_dsh/lowering.py` lowers a mode
  state to the IR `refactory_dsh/ir.py` owns and writes `<mode>.graph.json` for the
  science bundle, which mounts `workflow-spine` and runs each node. The reference
  that IR was copied from is a test-time oracle: `tests/test_ir_parity.py` compares
  the two byte for byte over every shipped mode and asks the reference's validator
  to accept the result, recording the two modes it refuses as limits of that
  validator. It is installed only with `uv sync --group reference`.

A debug runtime that disagrees with the real one is worse than none, so two tests run
the same thing both ways and compare:

- `refactory/tests/test_equivalence.py` runs a deterministic mode (`circle_packing/adaptive`)
  on the walker and on a real DSH session, and compares the score and the facts. It makes
  real model calls, so it runs only with `--run-integration`.
- `refactory/tests/test_runtime_equivalence.py` runs one scripted design run on each
  runtime through its real entry point: `python -m refactory_dsh.design` on the walker,
  `refactory run` on the spine, with the real lowering, spine and workers, and one fake
  `dsh` answering by node id. It compares node visits and outcomes, gate verdicts, facts,
  run files, each agent's prompt and model route, the commits pushed and the pull request.
  It runs in the ordinary suite.

  Every difference it finds is either equal or explained by a named parity gap in its
  `GAPS`, each a strict xfail. **When you close a gap, remove it from `SCENARIO_GAPS`**:
  its xfail starts passing, which fails the suite until you do.

What the two share, rather than each doing its own way:

- **One prompt.** An agent node is sent its rendered template and nothing else: its
  notes say what it does (its event summary, a gate's question), and are not part of
  its prompt. A reloop's feedback is said once (`agent_delivery.with_feedback`: added
  unless the prompt already carries it as whole lines). When the agent a code gate
  reloops to cannot see a file the gate read (judged file by file: not in its reads, no
  fact its prompt reads from a node that reads or writes that file, no
  `feedback_keys`: `nn.loops.blind_reloops`), the feedback also carries those files
  under "## Why this step is being redone", unless a file adds nothing beyond the gate's
  reason (`run.with_unseen_reads`; the walker from the graph, the
  spine's node runner from the gate's `blind_reloops` declaration). A wired loop, as
  every shipped design, create and edit loop is, is unchanged. And
  the execution block lists its inputs in name order, as the lowered graph keeps them
  and as `Ledger.review` fingerprints a gate's. The session is opened with the node's
  role on both (`worker_node` reads it from the worker spec).
- **One set of run files.** The walker writes `facts.json` (`run.write_facts`) and
  `.refactory/spine-status.json` (`run_state.write_status`) as the spine does, keeping
  the completed nodes and each gate's last verdict by the spine's rules
  (`nn/record.py`). A gate's verdict is the run's record, in the spine's checkpoint and
  the walker's progress record (and `RunResult.gate_verdicts`), never a fact; a gate out
  of reloops is recorded `proceed` when its `on_exhausted` continues (and listed in
  `gate_exhausted`, so it reads apart from a pass) and `halt` otherwise, on both. Each status file names its `runtime` (`walker`
  or `spine`) and `owner_pid`. A walked run has no checkpoint, so whether it is still
  alive is its progress's and its walking process's to say (`run_state.walked`,
  `run_state.owner_pid`): the worktree, artifact-name and console readers ask those, the
  console reports its kind as `walker` and offers no graph controls, graph-control
  refuses it naming the walker's own resume command, and `invocations.prepare` archives a
  walked directory's files for a new run even when it was walked without declarations.
- **One set of run flags** (`run_flags`, dm-134). `refactory run` and the walker's mains
  (`python -m refactory_dsh.design | create | edit`) add the same flags, and turn them
  into the same `NAME=VALUE` knob list, model route and resource limits: the brief, the
  name and the check travel as knobs on both, not as the walker's task. `--verdict` is
  an alias of `--approve`, and `--attempts N` of the mode's attempts knob
  (`check_attempts` for design, `attempts` for create and edit). A flag a runtime cannot honour is refused with the
  equivalent named (the walker never waits at a gate, so it refuses `--timeout` and
  names `--max-elapsed-s`; an authoring run refuses `--intent` and `--source`), and a
  knob a mode does not declare is refused by name on both.
- **One run configuration** (dm-160). Both write `.refactory/run-config.json` through
  `run_preparation.prepare_run`: the mode, project, knobs, model route, resource
  limits, configuration fingerprints and driver record. Three fields name the runtime
  (`runtime`, `command`, `resume_command`); a spine run also records `owner_argv`, the
  fragment its supervisor restarts the owner with, and a walked run, which has no
  supervisor, records none.
- **One resume check** (dm-160). The walker's progress outcome is read as the spine's
  status (`recovery.WALKER_STATUSES`: pending→ready, completed→done, failed→failed,
  running or unknown→executing), and `recovery.resume_status_check` decides with the
  spine's allowed set and messages; only the command it names is the runtime's own. A
  walked run is refused, as the spine's is, while a dispatched worker's outcome is
  unknown, when a declared input or output changed since its progress record
  fingerprinted it (at every boundary, as the spine's checkpoint does), or when its
  prepared configuration changed. The driver checkout's own files are not held to their
  launch fingerprints on either: the spine re-runs under its pin, and the walker, which
  has none, goes on with the code checked out now, as it always has. `--acknowledge-failure` on the walker's mains is the
  spine's `graph-control acknowledge` plus `resume --acknowledge-failure` in one: it
  sets aside what the boundary cannot vouch for (`recovery.set_aside`, shared with
  graph-control), records the acknowledgement bound to the progress record, and the
  resume consumes it.
- **A gate waiting for a person is not a visit.** The walker reads a user gate's answer
  before the visit starts, so a gate nobody answered leaves the run `refused` with no
  started or failed node, as the spine logs none.
- **Verdict lifecycle.** A verdict's `consumed` field tracks its state through three
  values: `no` (pending), `used` (the walk applied it) and `expired` (consumed because
  the scope changed or the label was invalid). `take_verdict` marks the field on the
  original verdict entry in the ledger. `gate_corrections_due` counts only `used`
  verdicts as "went on", so an expired verdict's corrections are never re-applied (a
  `consumed: yes` left by a run from before the three values reads as pending).
- **Corrections with `proceed`.** A feedback note given with `proceed` at a gate
  (e.g. `refactory steer --verdict gate=proceed --kind correction --note ...`) is
  recorded as a correction on both runtimes. `pick_gate_corrections` collects it and
  `apply_corrections` applies it to `design.md` before the build.
- **Fork-shape validation on both runtimes.** The walker validates fork branches at
  dispatch (`nn/fork.py:_branches`), and lowering validates them at lowering time
  (`lowering.py`), both using directory-containment overlap: a branch writing `out`
  conflicts with a sibling reading `out/x.txt`. Both refuse a branch that writes
  inside `.refactory`.

**A run that stops is a failure with a name, on both.** On DSH the graph runner reads
the cursor's own status after the CEO's turn: anything but `done` writes a line naming
the status and the nodes still due and exits non-zero, so an abandoned graph cannot
report a score as if it had run. The CEO cannot abandon one in the first place — the
graph profile mounts the subagent tool foreground-only, because backgrounding a node's
subagent is what abandoning a graph looks like from the inside. On the walker the same
rule is structural: a node that fails ends the run with `exit_ok` false and the node's
name in `error`.

```bash
uv run python -m pytest refactory/tests/test_equivalence.py -q --run-integration
# 7 passed
```

#### Walker failure policy and limits

When `enable_recovery` is `True` (the default for all walker authoring runs and
outer-loop evaluations):

- **FnNode-only retry.** An op node (`kind="op"`) that raises gets one retry (a
  step with a fallback gets it with recovery off too, as on the spine).
  Gates (`kind="gate"`) are timed but never retried (their reloop mechanism via
  `max_iterations` is the graph-level retry). An agent node is retried only by
  its retry rule (`Node.retry`, or a data pass's default, below), on both runtimes;
  `DshModelClient` has its own transport retry with exponential backoff. Fork,
  join, and data nodes are structural.

- **Declared node recovery.** An agent node may declare
  `retry={"on": ["timeout"], "times": 1, "timeout_factor": 2}`: a session that
  times out, on inactivity or at its own `timeout_s`, is run once more, in a fresh
  session with twice its `timeout_s` (which a retry requires). A session that reaches
  its own `timeout_s` is the graph's limit: its item's `error_kind` is
  `declared_timeout`, also once its declared retry is spent; one still writing at the harness backstop is a `backstop`, the model's own failure; a grader or sandbox fault (`model.HarnessIncident`) is a `harness_incident`. The rule
  is the graph's, never a CEO's judgment, so a headless run recovers as a
  supervised one does. Both runtimes run it through `node_retry.deliver`: the
  walker from `_visit_agent`, the spine from the worker every dispatched agent
  runs (`worker_node.execute`), whose `command_timeout_s` reserves every
  attempt's limit plus the dispatch overhead (`node_retry.node_allowance_s`).
  Each attempt goes through the delivery bracket and its target guard; a
  timed-out attempt that changed the target is refused, not retried, and
  otherwise its outputs are set aside so the retry writes them afresh. A retry
  checks the run's budget first, is clamped to what is left of the node's
  envelope and the run's wall, and is recorded as a `node_retried` event that
  `console status` counts. Only a node that declares `outputs_only` (its
  outputs are its own declared report files) may declare a retry; validation
  refuses one on a node that may change the run's worktree or the target, and a
  timed-out attempt during which the run's worktree changed is not retried
  (another branch of its fork may have written there). Design mode
  declares it on agent nodes seen to time out; a node is
  added when it is seen to time out. A node without tools (`tool_policy: none`,
  or `refused`: offered Claude Code's own, each refused) may declare a retry too: its
  only effect is the reply the runtime captures.

- **Crashed steps in a data pass.** `retry.on` may also name `crash` and
  `output_limit`. A `crash` is a session the worker or product failed
  (`model.CompletionFailed` of kind `worker`: an invalid result, a worker error).
  `output_limit` is the model using its whole output allowance without answering:
  the model failing the question, which the graph should fix (a prompt that commits
  early, shorter attempts plus a check, a vote), so the runtime does not hide it by
  default. A wire that kept failing through the client's own attempts, or a
  provider error a product result reports (a 429, an overload), is `transport`,
  and a key, model name or prompt the provider refuses is `setup`: neither is
  retried, and the item fails as before. A product failure's free-text detail
  never decides whether the client replays a session (`model.without_product_detail`).
  The client itself never replays a crash, because the replay would run outside
  the node's delivery bracket. An agent step in a data pass that may safely run
  again (`outputs_only`, a workspace, or `tool_policy` `none` or `refused`) gets
  `{"on": ["crash"], "times": 2}` by default (`Graph.retry_rule`): each retry is a
  fresh session under the same limit, recorded as a `node_retried` event. A step
  that opts in to `output_limit` gets a retry whose prompt says the last attempt
  ran out of room. A timeout is not retried by default. When a data-pass step's
  retries are spent, or it runs out of output, it is missing rather than failed
  (`Graph.missing_on_crash`, `node_retry.leaves_no_answer`): it is recorded in
  `reviews/<step>-missing.txt` and the item's record (`missing_steps`, with cause
  and session count), a gate after it sees no answer and may reloop within its
  `max_iterations` and `on_exhausted`, a fork's join sees that branch without one,
  and the item is scored. When a later step cannot run because the missing step's
  output is absent (its error names one of that step's files or facts whole), the
  item has no answer: score 0, no error (`items.no_answer`). Ops that combine a
  fork's branches (LiveMath's judge and skill-graph prompts) go on with the
  branches that answered. Scores and seed caches carry `node_retry.SEMANTICS`, so
  evidence from before this rule is not mixed in. The lowering hands the rule and
  `missing_on_crash` to the spine; the worker records the step missing and the
  spine lets it fail and go on, as it does a fork's optional target.
  `retry: {"times": 0}` turns it off. Outside a data pass nothing is retried
  unless declared. Every session is a worker receipt of its own, so retried
  sessions count in usage, cost and time.

- **A session's transcript stays in the run folder (C60).** Each worker writes a
  receipt, `.refactory/workers/worker-<id>.json`. A DSH worker's full session is in the
  store beside it (`worker-<id>.dsh/sessions/`). A claude_code worker's Claude Code runs
  with `persistSession: false`, so the adapter writes every SDK message of the session
  (tool calls and their results included) to `worker-<id>.transcript.jsonl` beside the
  receipt, on both runtimes (the receipt path reaches it as `REFACTORY_WORKER_RECEIPT`),
  leaving out partial streaming chunks (the final messages hold them) and keeping the
  file under 16 MB (`REFACTORY_TRANSCRIPT_MAX_BYTES`): past it the older half goes and a
  note says so. Before, the run kept only the stub session of DSH's bridge. A codex worker's thread is
  ephemeral and is not yet kept.

- **Fact restore.** Before each op attempt, `ctx.facts` is deep-copied. On
  failure, facts are restored from the snapshot before retry.

- **Per-op timeout.** Derived from the shared `command_timeout_s()` formula in
  `lowering.py` (matching the DSH spine's lowering classification) clamped to
  the remaining budget with a 1 s floor. Nodes without a classification get
  DSH's 3600 s default (only for classified nodes). Ops and fn gates with a timeout run in a child process
  forked from a preloaded forkserver (via a module-level
  `multiprocessing.get_context("forkserver")` context whose
  `set_forkserver_preload` is called with `refactory_dsh.nn.executor`,
  `refactory_dsh.run`, and the modules the graph's ops and fn gates name).
  The forkserver is a separate single-threaded process, so forking from it is
  safe while the walker runs fork branches on threads; it has the same
  picklable-arguments contract as spawn. The parent kills the child at the
  limit via session-grouped SIGTERM→SIGKILL escalation (SIGTERM process group,
  ≥5 s grace, SIGKILL process group). An op that exceeds its timeout raises
  `OpTimeoutError` naming the node id with outcome `"failed"` (not `"unknown"`).

- **Child-process context.** The child gets the same context DSH's runner
  builds, via the shared `build_op_context()` helper: memory store, declared
  reads, declared facts. No budget — the parent's kill is the enforcement.
  Model identity (client kind and DSH context) flows to the child so
  prepare/create_ops decide correctly. Exceptions round-trip with type, message
  and traceback.

- **Budget readers with None.** Under `enable_recovery`, ops get no
  `ctx.budget`. Readers: `base_check.py:425,582,721` (skip budget-clamped timeout);
  `repo_change.py:1095,1148` (skip budget check); `delivery.py:1426` (skip
  budget check); `design_ops.py:636` (skip budget check);
  `create_ops.py:1592` (skip budget check).

- **Budget integration.** `BudgetExhausted` is never retried. `OpTimeoutError`
  is never retried. Per-op timeout is clamped to `remaining_s()`, so
  `--max-elapsed-s` cannot be overrun by a single op.

- **Fork branches.** `enable_recovery` is copied to fork-child `Executor`
  instances. Branch ops get the same retry and timeout policy.

- **DSH runtime parity.** `run_node()` in `run.py` (the DSH spine's per-node
  runner) applies the same one-retry policy for FnNode ops with fact restore.
  Gate callables are never retried. This ensures one policy for both runtimes.

#### Walker recovery in the outer loop

`WalkerEvaluator` enables `enable_recovery` by default. One transient op failure
does not end a candidate's evaluation, and one hung op does not hang the search.
`DshEvaluator` uses the spine's own `command_timeout_s` enforcement and does not
use `enable_recovery`. Child-process kill ensures clean trial boundaries: no
leaked processes or state between candidates.

**The tower.** `refactory_packages/loop_mode` expresses the loop itself as a mode:
eight step-nodes, a gate that loops back to `forward` or leaves for `report`, and
`score()` reading the best score the inner run reached. Because it is scorable, a
further loop can search the loop's own settings. It reaches the same best score and
evaluation count as `Loop` on the same seed, and runs end to end on DSH:

```bash
uv run python -m pytest refactory/tests/test_loop_as_mode.py -q --run-integration
# 21 passed
```

**And it has been searched.** `batch_size` is a real lever on the inner result —
deterministic on seed 0, a wider batch reaches a better inner score — so a run over
the tower has something to find:

```bash
uv run refactory optimize loop_mode/loop --epochs 1 --batch-size 3 \
  --optimizer random --seed 0 --runs-root /tmp/tower
# seed 0.705 -> best 0.87, raw 0.96, by `set_knob batch_size 4 -> 8`
```

That is D14's claim demonstrated rather than described: the loop's own settings are a
search surface, and searching them moved the inner result. `test_loop_as_mode.py`
runs the search and asserts the lever, because the test that stood here asserted only
that the knobs were *visible* — expressiveness, not use.

## 10. The meta-modes

Three modes whose *output* is a mode or an artifact, in the package `default_pack`,
which is the package a checkout starts with.
All three produce something **new** and never mutate their input.

| mode | also an entry point | input | output |
|---|---|---|---|
| `default_pack/create` | `uv run refactory run "…" --mode create --task <module:Class>\|--single` | a brief, and which of the two things it is building | a package: `__init__.py`, `mode.py`, `ops.py` |
| `default_pack/edit` | `uv run refactory run "…" --mode edit` | a brief + an existing mode | a revised package, recording `revision_of` **and the state it came from** |
| `default_pack/design` | `uv run refactory run "…" --mode design` | a brief | a checked software artifact |

They are discovered and validated like any other mode, and they are also entry
points because a creation is a thing you run once from a shell as often as from a
loop.

`create` and `edit` are the **create-v2** authoring modes, and `design` is
**design-v2**: a research director chooses what has to be learned and has a
subagent answer each question, a strategy director chooses the perspectives and
records which asks each one covers, `synthesize_strategy` compiles them into one
intent-faithful plan, and design-v2 adds `design` — the design document the
code is written from. Research, strategy and
design go straight to the person's gate: **no reviewer** sits between `design` and
`gate_strategy`, at either scale. Two deterministic steps run there. The
`check_design_claims` op verifies each claim in the subject-at-citation-quote format:
that the cited path names a file (as written, or the one tracked file that ends with it,
by the resolver `classify_scale` uses, and never a file outside the checkout), that the quoted line is within ±20 lines of the
citation (a quote with an ellipsis matches where its parts appear in order there,
within the cited lines plus two and never more than fifteen, the first part holding a
word; a line that drifted gets the note "cited N, found at M"), and that named identifiers from
the claim's subject are present (Python via `ast`, TypeScript via word-boundary search).
What it cannot confirm is an **unverified claim**; it never sends the design back. Then
`gate_design_review` checks the design itself.

**One design pass.** The design is written to a light template: `## Summary`,
`## Changes` (one bullet per file and what changes) and `## Tests` (repo-relative ids
and what each proves); `apply_corrections` adds `## Corrections at approval` when the
person corrected the design. Every other section is optional — Failure trace, Ask
mapping, Rule and sites with its markers, the two exemption sections, Anti-patterns,
Docs, Runtime coverage — and every consumer of one treats its absence as a design
without it. `gate_design_review` sends a design back only when `## Changes` is missing
or empty, at most `design_review_attempts` times (default 1). Everything else is
**advisory** and shown on the approval gate's card: unverified claims first, then the
claims check's notes, then a missing `## Summary` or `## Tests`, a citation past the end
of its file, a quotation the brief does not contain (or differs from only in
punctuation), rule-site marker and title formatting, and a high-risk pitfall the
design never mentions. The pitfalls are quoted, not judged: the card lists each one
with up to two of the design lines that cite it, under their headings, or "not
mentioned" (dm-262). An optional section a design leaves out is not checked. Research and perspective findings
the design does not cite are recorded in the `finding_coverage` fact and not listed at
all. When its rewrite is spent the gate proceeds to `gate_strategy` with the gap shown —
it never reads a review and never fails the run. In design mode the research and
pitfalls gates never fail the run either: each sends its step back once only when it
produced nothing parseable, and lists anything else it finds on the card. Create and
edit use design's research gate too (C36-2), its findings listed on create's card as
`research:` advisories; create has no `research_attempts` knob and no scoped research rule.
Create's person approves `design.md`, as in design mode (C36-3): after the strategy and its
review come `design`, `check_design_claims` (an edit's; a new package's is skipped with a
reason) and design's `gate_design_review`, then `gate_strategy` with design's card. A
send-back there is sorted as design's is (`classify_reloop`, `scope_reloop`): `document`
re-runs `design` only, `approach` re-runs `synthesize_strategy`, and `research` moves the old
research and perspectives aside and redoes them. docs/hardening.md, "One design pass", has the measurements
behind this.

**Design scale.** Scale is decided after research by a deterministic `classify_scale`
op node placed between `gate_research` and `pitfalls_researcher`. `prepare_design`
sets `research_scope` to `scoped` for a `--refine` run (with
`research_scope_reason` = `"refinement of an open pull request"`), or `full` with an
empty reason otherwise. After `gate_research` proceeds, `classify_scale` reads every
direction's `footprint` object from `research-plan.json` and applies a three-part
rule: the change is scoped only when it touches at most two existing functions, adds
nothing new, and changes no shared engine. Anything else is full; so is a direction
with no footprint key, or an entry without file:line evidence. In a new or empty
project (a checkout with no tracked file) everything is new: it is scoped when it adds
at most three new items and changes no shared engine, and full otherwise. The brief is never
read by the classifier. The `research_scope_reason` fact records why the run was
classed as it was, and the approval card's scale line shows it ("Scale: scoped —
<reason>"). A scoped change gets at most five pitfalls, and one step is left out:
`route_strategy` sends it from the pitfalls straight to `synthesize_strategy`, which
plans "the simplest thing that could pass the check" from the research and pitfalls
with no perspectives step. The routing gate answers `scoped` or `proceed` (also what a
person's skip of a gate sends on the spine), which both runtimes follow as edge labels.
Non-refine research is guided to 3 to 5 directions. A full design keeps the
perspectives step.

**Sizing before research.** On `route_refine_design`'s `proceed` edge the change is
sized before research, so a small fix gets a lean research plan (a refine never reaches
it: `route_refine_design` sends a refine straight to `design`). First the code is
mapped: `build_code_graph` starts the background graph build, `await_code_graph` waits up
to `code_graph_wait_s` for it, `fork_explore` starts `explore_code` (optional, 600 s, read
only), which maps the code the brief names with `refactory graph query|explain|path`, or
the files when there is no graph, into `graph-context.md`, and `record_graph_context`
heads that file with which it was made from and gives the later prompts its `## Code
context` (cut at 6000 characters there; the file keeps all of it). `clear_sizing` removes
an earlier visit's verdict; `fork_size` starts `size_change`, its only and optional
branch: a tool-using agent bounded by `SIZER_TIMEOUT_S` (600 s), told to read only, to
spawn no subagents and to use no web. It locates where a bug's behaviour lives, or where
a feature plugs in, starting from the code context and confirming it in the code, reads
that code, greps its callers and looks at the tests that pin it, and writes `sizing.json`: `[{size, why, footprint, cross_cutting}]`. `presize_scale`
turns it into `research_scope` and `presize_scope` with the same rule
(`scale_from_footprints`, which `classify_scale` applies to the research plan): the scale
is full unless the sizer answered `scoped`, saw no cross-cutting sign (an outside caller
counts only when the change forces a change in its code or tests), and cited code that
resolves in the target's checkout and passes the rule; a sizer that failed or timed out is
missing, and full. The research and strategy directors are given the scale and its reason
as context, never as a cap; only a change sized scoped before research tells the strategy
director that a small change usually needs few, short perspectives. After `classify_scale`, `widen_research` sends a lean research
back to `research_director` once, at full scope, when its footprint shows a shared engine,
more functions than a scoped change allows, a citation that does not resolve or no usable
footprint; new items alone do not widen it. The approval card's scale line adds the scale
before research, and the widening. A graph with no sizer keeps `prepare`'s full scope. At either scale the design cites a research finding only where it changes a
decision; the findings stay in `research/` and `strategy/` for the design writer to
read.

**Light refine.** A refine skips more than the perspectives step. `route_refine_design`,
right after `prepare`, answers `light` on every refine and the run goes straight to `design`: no research, pitfalls or strategy agent runs.
The gate writes those steps' files and facts as "skipped" sentinels, so every later node
finds its declared reads on both runtimes, and gives `design` the pull request it
follows up as `refine_context`: its description (framed as other people's words and
capped at 6,000 characters), and its diff stat and changed files against its base branch
as GitHub has it now ("unavailable" when that cannot be read, never "empty"). A person's
reloop at `gate_strategy` goes to `synthesize_strategy`, which gets the same block as its
`strategy_plan`, and the next design still gets `refine_context`. On any run that is
not a refine the gate answers `proceed` and the full phase runs; a refine never does
(the old `--refine-design full` is gone). Prepare reads the refine from the task
(the walker) or the `refine` knob (the spine, where a node's task names only the node).

The `deliverable_kind` fact, computed by `prepare_design`, distinguishes repository
changes from artifacts. The `review_instructions` fact renders `REPO_CHANGE_REVIEW_INSTRUCTIONS`
(composed from verification methods M2, M3, M11, M12) or `ARTIFACT_REVIEW_INSTRUCTIONS`
into each reviewer's prompt via `{{review_instructions}}`; create and edit runs, which
deliver a package of modes, get `PACKAGE_REVIEW_INSTRUCTIONS` instead. The `changed_functions` module
maps diff hunk line ranges onto function spans via `ast` (Python) and hunk-range entries
(TypeScript). It marks each entry `test` or `generated`, and keeps only the run's own
changes when the branch merged its base in. The product entries are rendered into prompts
as `{{changed_functions}}`.

For the post-build judging, `gate_judges` validates each of the three review files independently,
naming the reviewer and function in any refusal. Missing repository questions are
advisory: the gate proceeds, nothing is re-run, and the pull request lists them. The fast `gate_qa` validates `focused-qa.json`'s
`repo_questions` key and strips `[repo-questions]`-prefixed problems from `failure_kind`'s
word scan. `gate_strategy` now opens with a `design_review_status` fact, the approval
card: "Design review: PASS" or "Design review: FAIL, N unresolved" with the section
still missing, then the scale, the unverified claims, the claims check's notes and the
other advisories,
carried by fact substitution to all template-rendered surfaces (terminal, GUI,
headless refusal, `refactory status`). A **person answers `gate_strategy`** at that point, because a
run that can approve its own plan is not reviewed at all, so a walker run stops at
the gate and records the visit; a headless DSH run stops and prints the steer and resume commands;
the caller can supply the verdict up front via the ledger. Create and edit then run design mode's build loop (`build_loop.wire_build_loop`), the same nodes and ops, with a package's acceptance check (`package_check`) in place of the test command and an install in place of the pull request (`package_delivery`); docs/authoring-validation.md has the shape. Before the review fork, a **self-check** runs: an attempt's first runs the whole check once, beside an **early asks judge** that reads the diff against the brief's asks and the approved corrections, and a fix-up's runs the last failures and the tests that what the fix-up changed can break, in chunks within a time limit. The attempt's own failures and the asks the judge found not built go back to the builder together as a fix-up, amended into the same attempt, without spending an attempt or running the reviews; a failure the base shares is inherited unless the brief or a correction names it, in the self-check and in the whole check alike (docs/hardening.md, "Self-check inside the attempt"). In design mode the check runs **beside the reviews**, as a branch of the review fork, on the commit `prepare_check` settles first, reusing the first self-check's run while the attempt is unchanged, and `gate_check` routes on it after the join (docs/hardening.md, "The check beside the reviews"). Then two
reviews (a code review and an adversarial QA pass) run **in
parallel** and merge into one synthesis. In design, create and edit **judges decide**: a correction audit measures each correction's sites against the diff and its tests, and decides nothing; Overwatch reads that audit and the synthesis and writes a JSON verdict (pass, or redo with what must be fixed). Each gate reads its judge's JSON and never scans prose. Only an ask, a correction, or a critical or high defect sends the build back, a correction Overwatch finds unmet always does, and a judge whose verdict cannot be read is asked again once, judge only (docs/hardening.md, "Judges decide QA in design mode"). A **failure digest** is built from the check output per runner (pytest, vitest, node's test runner) and stored in `check-record.json`, which survives redo; the builder receives the digest rather than the raw output. The **builder works in a workspace**: a prepared clone of the last attempt, where it changes the code and runs the tests its change touches and the brief's own example (the check runs the full suite), and whose diff the runtime writes into `emit.txt` (docs/hardening.md, "Agent workspaces"). A **builder probe** is available during design: design agents can run commands (`--command`) in a throwaway clone to verify mechanisms the design relies on. At the post-build gates, **per-correction audit** checks each gate correction item by item: for every correction in the ledger it records the site in the diff, the test that reaches that site (via mechanical hunk-level revert), and the evidence scope (via AST-based patch-target detection); see docs/hardening.md §25-27. A QA or
overwatch reloop goes back to the emit step, not to the plan a person approved.

**Core and non-core findings.** Every post-build reviewer (the two reviews, and the fast
modes' focused QA) ends the first line of each BLOCKING finding with `[core]` when it breaks
an ask in the brief, an acceptance criterion, a correction or constraint the person
gave, or existing behaviour, and with `[non-core]` otherwise: extra tests, docs, edge
cases beyond the asks, refactors and style. An untagged finding, or one whose tag is
anywhere but the end of its first line, is core, so a missing or misplaced tag never
lets a core defect through; a finding one reviewer calls core is core even if another
calls it non-core. The QA judge and Overwatch decide
(above), and the findings they let through are recorded the same way. The findings a gate proceeded with are
the run's **follow-ups**: `reviews/follow-ups.json` and `reviews/follow-ups.md` list
them, `reviews/finding-sources.json` gives each finding its `class` and the fate
`follow-up`, and the pull request carries a "Follow-ups (non-core findings)" section
while its Verification says the reviews found no core defect. The delivery result
reads "…, with N follow-up(s)".

**Finding coverage.** Each research and perspective file carries finding ids in the format `FND-<slug>-<n>` (e.g. `FND-api-surface-1`). `gate_design_review` records, in the `finding_coverage` fact, which finding ids from `research/*.md` and `strategy/*.md` the design cites, read from the detail files rather than the summaries (`research-plan.json`, `strategy-plan.json`). A design cites a finding only where it changes a decision, so an uncited finding is neither listed at the person's gate nor a reason to send the design back; the findings stay in their files for the reviewer. Create mode's `review_design` gate runs the same check against the `findings` field of `strategy.json`, but only as advice: an unmapped or free-text finding is listed on the approval card under `Other advisories: N`, labelled `research:` or `perspective:` by its source, never a reason to send the strategy back. Only the graph validator's structural problems, and create's own V22 (a planned input left with no sample and no default while the brief names sample paths, or a path the brief names that the plan samples but nothing takes; a knob that is certainly a forgotten input is declared in code first, and everything else is only advice; never a wiring repair), send it back, at most `design_attempts` times (default 1, at most 2); a malformed strategy is such a problem, never a crash. Out of sends-back the strategy goes on, and the card shows `Strategy review: FAIL, N unresolved` with the problems; the run never stops there.

All authoring review uses the original brief, approved design and explicit user steering
as its acceptance baseline. User-approved non-goals remain valid; an author or
reviewer cannot waive a requested behavior by documenting a new limitation.
Observed noncompliance stays blocking unless the user explicitly changes that
requirement. Coordinators pass the returned node prompt in full, and the three
reviews receive both the brief and design. These are prompt and context safeguards,
not automatic semantic enforcement: fresh modeled acceptance is needed to assess
whether reviewers follow them, and existing artifacts/reviews are not repaired.

The [authoring validation contract](authoring-validation.md) defines execution ownership, current-source/intent bindings, requirement maps, unavailable dependencies and the Edit comparison branch.

The parallel reviews are a **fork/join** pair, and a mode may also declare a
**`data`** node that runs a subgraph once per item; both are node kinds in the mode
vocabulary (`Node.targets`, `Node.sources`, the DataNode's subgraph fields), lowered
to the IR's own fork/join/data nodes and checked by `V12`. Both runtimes execute a
fork by running each branch to its barrier. The Python walker schedules up to four
independent flat branches concurrently, isolates their contexts, refuses conflicting
declarations, and merges successful facts in target order before the join. A failed
fork keeps its pre-fork facts and resume position; its completed file artifacts remain
available for audit. See the [fork limits](concepts.md) for unsupported nested and
shared-memory scheduling fallback. Both runtimes execute a `data` node by loading the items
(`inline_items`, or a `directory`, `jsonl` or `csv` source, then the node's limit)
and running the subgraph once per item with the item written to `current_item.json`.
The loader is one implementation (`nn.executor.load_items`); the walker runs the whole
item loop in one process, while DSH's spine drives it from outside through
`refactory_dsh.items list|begin|end`, because a subgraph the cursor enters has to be
walked one node at a time. A failed item is recorded with `error_text` and
`error_kind` and does not end the run; the node fails only when every item fails
(the all-fail rule).

### The exceptions this package needs

`default_pack` is where the mode contract is deliberately stretched, and each stretch
is a declaration rather than a special case in the library:

- **Unscored, on purpose.** `create` and `design` do not override `score()`, because
  a creation is judged by whether what it produced works. Because `is_scored()` is
  derived, an unscored mode would otherwise be indistinguishable from one whose
  author forgot, so a mode says why with `Mode.unscored_reason`. The registry and
  the sandbox accept a stated reason and still refuse silence, and the outer loop
  still refuses such a mode as a search target — you cannot hill-climb on "did it
  work".
- **Their ops live in the library.** `create_ops` and `design_ops` ship with
  `refactory_dsh`, because a mode that writes a package needs the validator and the
  registry. A package may name any importable ops module. Where a design run works,
  and how its change lands and is checked, is `repo_change`'s, which any mode that
  changes a repository attaches (`fix_pack` is one); design is one
  such mode, not a special case of the engine.
- **A team can build the first attempt: `team_design/design`.** The product pack
  `team_design` ships one op, `team_build`, which stands where the build loop's first
  `emit` is: the team engine of the `team` pack works on the run's worktree with no
  `Run` -- each candidate a commit in a store in the run (`team_build/store.git`), each
  build an agent session sealed to a clone of its own outside the run, its HOME and
  TMPDIR in the clone's `.refactory/`, which no read-back carries (read back once every
  process it left in its seal is ended, through a git dir the op copied before the
  session, so what a build leaves only in git -- a stash, a file git ignores -- is not
  carried, and is named on the board and counted in the op's summary), each candidate
  graded by the run's test command run sealed in a clone on the seed's own test files and
  test runner configuration, with the approved new tests laid over them (a build's
  changes to the tests and to what a runner reads are set aside, by the rule whose
  patterns `approved_tests.py` defines (a builder's request spells it out,
  `approved_tests.DEFAULT`; the card sums it up in a line that points there): files
  named `test*.py`, `*_test.py`, `*_test.go`,
  `*.test.*`, `*.spec.*`, `*_spec.rb` or `spec_helper.rb`, files under a folder named
  `test`, `tests`, `__tests__`, `spec` or `testdata`, any `conftest.py`, and what a test
  runner reads or a test command runs (`pytest.ini`, `.pytest.ini`, `pytest.toml`,
  `.pytest.toml`, `tox.ini`, `setup.cfg`, `.coveragerc`, `noxfile.py`, `Makefile`,
  `pyproject.toml`, `package.json`, `jest.config.*`, `vitest.config.*`, `.mocharc*`,
  `karma.conf.*`, and the plugins a runner loads: files under a folder named
  `*.dist-info` or `*.egg-info`), whatever their case, plus the paths the grader names; a build that adds a file Python would import in
  place of a test module, such as a package `test_calc/` beside `test_calc.py`, or in
  place of a module an approved test imports from outside the repository, such as a
  `fractions.py` at the root, is refused; the command runs with Python's user site off;
  the score is the pass fraction, read from a report the op asks a unittest or pytest command for, or else from the
  final summary of pytest, unittest, vitest, jest, node's test runner or cargo, over the
  seed's count so tests a build adds cannot raise it (`pass_fraction`), and from the exit
  status alone for any other runner; a hidden
  rubric and the pairwise judge break ties) -- and writes the winner's change, never the
  seed, with the approved new tests, into `emit.txt` exactly as the single builder's is
  written, for materialise to apply. The starting project may be empty or nearly so (a
  repository holding only a README): the team builds from scratch as readily. It reads `team/brief.md`, `team/grader.json` (`{"command", "rubric", "tests"}`)
  and the new tests under `team/tests/` (each at its repository path beneath it), or else
  the run's brief and `--check`. Before any model call it refuses an approved new test
  the winner's change could not carry (by the emission's own rules: a path with
  whitespace, `=` or a quote, or one under `node_modules`, `.venv` or `.refactory`, or
  ignored by the repository's `.gitignore`). The seed's grading settles how builds are
  compared (`graded_by`): by the tests, or by the pairwise judge -- on the rubric, or on the
  brief as the design step wrote it -- when the tests cannot grade them: a seed the command
  cannot grade (with approved new tests, a command that counted zero tests: they do not run
  in the sandbox), a module the tests import that is not installed and a dependency file
  names (no sealed build could install it), approved tests whose ids cannot be named, or a
  seed that passes every test when there is no rubric (the tests then stay a floor). A
  check command that counts no tests (no report, no summary, no approved test) grades a
  build by its pass or fail (`pass_fail`), and the judge ranks the builds that pass. By the
  judge, the first build that finishes is the incumbent and a later one wins when the judge
  prefers it; tests are the stronger signal. The team never hands the first attempt to
  design's builder: when no build beat the seed's tests, its best attempt (the highest test
  score, the judge breaking ties) is the emission, and a run warning says no build passed
  more tests than the starting project; when no build made a usable change, the emission is
  empty, so materialise refuses it and design's check sends it back, as it does any empty
  emission. The `team_build` fact records `graded_by`, why the tests could not grade, and
  `beat_seed`;
  its knobs are `team_agents`, `team_builds`, `team_time_s`
  (a time envelope under the op's timeout), `team_grade_s` (the wall of one grading) and
  `team_seed`;
  every model call is charged to the run's budget, and a spent budget ends it with the
  best candidate so far; its `build_summary` and `new_tests_on_base` facts, made from
  counts, ids and fixed sentences alone (`team_design/summary.py`), are what the pull
  request's Verification and Tests sections and the run's ending say of it
  (`refactory_dsh.build_facts`). The pack's mode, `team_design/design`, is design with four
  changes to its graph: the design step also writes the team files and, when the
  repository's tests cannot show the brief's change, new tests, which are among the
  strategy gate's reads (so the verdict is bound to their hash, and the card shows them,
  `show_team`, saying where a file it cuts is whole, and warning, never refusing, when
  `team/brief.md` names a test file no build can change, or when the request asks for
  tests and `team/tests/` holds none, since builds cannot write them; it also grades the
  seed as the op will, sealed and with no model, and says first how builds will be
  compared: by the tests, with how many approved, or by the judge, and why); the card records
  the digests of what it showed (`team/approved.json`, a gate read too), and
  `team_build` refuses, before any model call, team files that changed after the card
  showed them (an upfront
  `--approve`, given before any card, binds no hash: the op then holds the files to the
  card no person saw); the first arrival at the builder goes to `team_build` instead
  (`route_build`), every later one to design's builder; after it, materialise takes the
  team's emission as it takes the builder's; after every materialise,
  `hold_approved_tests` puts back, byte for byte, any approved new test the attempt
  changed or deleted, amended into that attempt, so the check, the reviews and the
  delivery carry the tests the person approved (each one's digest is in
  `team/approved.json` and `team_build/inputs.json`); nothing the attempt wrote is
  dropped: its version is saved in the run (`team/restored/<round>/<path>`), and the
  `approved_tests_restored` fact (`files`, `round`, and a `restorations` entry for each
  file and round, with where it is saved, whether the edit only added to the file, with
  the tests and lines it added, or changed it, and the line a person reads) names it,
  built from paths and counts only; when a round edited an approved file (not deleted
  it) and its version holds tests whose names are not the approved file's (Python test
  functions, methods and classes by qualified name; for JavaScript that imports
  `node:test`, top-level statements holding `test`/`it`/`describe` calls, by title),
  `added_tests.py` moves those tests to a new file beside it: the round's version with the
  approved tests taken out, so the round's imports and helpers, changed ones included,
  stay. It is named after the approved file and the round (`tests/test_x_added_r2.py`,
  `tests/features.added-r2.test.mjs`, keeping the prefix or suffix a runner's default
  pattern finds, never over an existing file). It is moved only when sealed runs in a
  clone of the attempt, outcomes read per test from the grader's unittest or pytest report
  or node's TAP report, show that it passes on its own and that running it with the
  approved files in one process (node with `--test-isolation=none`) leaves every approved
  test's outcome as it was alone; node titles that repeat, a statement holding approved
  and new tests together, or outcomes that cannot be read also keep it from moving. The
  new file is amended into the same attempt, and the entry names it (`moved_to`,
  `tests_moved`), or says why the tests were not moved (`not_moved`), in which case they
  stay saved in the run only; an attempt that leaves them alone is untouched, and
  the design step is asked to write in design.md, which the builder reads, that the
  approved test files are fixed and new tests go in new files; and the team's knobs. A
  person starts it as design, with design's flags and the mode named:
  `refactory design "<brief>" --check "<command>" --mode team_design/design` (with
  `--target`, `--no-pr` and the rest as design takes them); a run with
  `--no-worktree` or `--source-project`, or on a machine or route that cannot seal a
  build, is refused before its run directory exists. A steering note given while
  the team builds (`refactory steer --run <run> --note "..." --kind constraint`) is a
  note on the team's boards and in every request made after it. Without `--mode`,
  `refactory design` is unchanged. The op's model client is the run's: it declares that
  it calls the run's model (`op_model.uses_run_model`), so the walker hands it the run's
  model context as the spine hands every node command (and the dollar limit refuses the
  op at its work line as it does an agent node, `Node.calls_model`), and it refuses to
  run without one rather than read the person's default DSH home; every team call's
  worker receipt is in
  the run (`.refactory/workers/`), none in the shared model scratch. The op's folder is
  its journal (`Package.journals`): a run stopped while the team builds (`refactory
  stop`), acknowledged and resumed (`graph-control acknowledge`, `graph-control resume`)
  keeps its folder, and the team goes on from its state file, nothing graded again; a
  state file it cannot validate, or one for another key, is set aside under
  `team_build/earlier/<n>/` and a fresh team starts, saying where the earlier work is and
  what the run had spent, with every steering note given since the strategy gate's
  approval on its boards. An earlier dispatch of the op that is still running (a stop
  that did not end its process) holds the journal's lock (`team_build/.lock`), and the
  resumed op refuses, naming that process, rather than write the journal beside it. Its
  known limits are in [Known gaps](known-gaps.md#team-design).
- **A plain folder is a target too, and only read (C31).** A `target` that no git
  repository holds is copied into the run as `<run>/target-snapshot/<name>` (writable,
  without `.factory`, nested `.git` directories, or the run folder when the target holds
  it, through `input_guard.copy_folder`), made a repository with one commit by a fixed author, and the
  run branches from that (`target_snapshot`). A target inside the run folder (the
  protected copy create's smoke makes there) is copied whole, and counts as plain even
  when the run folder sits in a git repository, unless a `.git` lies between it and the
  run folder or in the run folder itself. A link into the run folder from outside such a
  copy is never followed, so a copy never contains itself. Every file is committed, even one a
  `.gitignore` there names; a link into the folder stays a link, and one out of it is
  left out and named to emit and in the report. Snapshot git calls run without
  `GIT_DIR` and the other variables that point git elsewhere. The facts name it as
  `target_snapshot_of`, and the target guard watches the person's folder, so a step
  that writes there is refused.¹ `repo_change.report` gives the change back as `<run>/result/changes.patch` and
  the changed files under `<run>/result/files/`, with a sentence on applying them
  (`git apply`, or copy the files). Delivery opens no pull request for one, saying why.
  A folder *inside* a repository is still refused ("pass its root"), since which one was
  meant is the person's to say, and a repository with no commits is still refused too.
- **A built mode's git target is cloned, and only read too (C40).** A mode built on
  `repo_change` (fix_pack, a created package) never makes a branch, worktree, commit,
  config or index write in the person's repository, nor runs a hook or filter of
  theirs there. `locate` copies its `.git` into `<run>/target-snapshot/<name>/.git` as a
  mirror (`git clone --mirror --no-hardlinks --dissociate`: it only reads their `.git`,
  copies every branch, tag and remote-tracking ref, and borrows no alternates), makes
  that a work tree with no remote, and reads HEAD's commit into the index without
  checking it out, so a required smudge filter (git-lfs's, tested with a stand-in;
  git-crypt's works the same way but is untested) never runs there.
  The person's working state is then copied from their work tree and committed on top
  as one commit: staged, unstaged and untracked changes and deletions, as `git ls-files
  --cached --others --exclude-standard` lists them. Ignored files stay out; a staged and
  a different unstaged version of a file come in as the one on disk; a file
  sparse-checkout leaves out stays as committed; untracked files under `.factory` (runs,
  artifacts) stay out, tracked ones come in; an untracked repository inside is left out
  with a run warning. What the copy leaves out is listed by class, with counts and the
  first few names, in the report's `skipped`, in `result/skipped.json` and in the run's
  ending (C60): ignored files (an `.env`, a `build/`: never copied, so never sent to a
  model), submodules with changes of their own (the clone has only the commit the
  repository records; their changes are left out, said plainly), untracked nested
  repositories, and a plain folder's links out of it. Relative submodule URLs are resolved as the person's repository
  resolves them (against its default remote, or itself), so `git submodule update
  --init` in the run works. A `base` the run names, `origin/main` included, is resolved
  in the clone. The object store is copied once per run, so a large repository costs
  its size in disk and copy time at prepare; git's own steps keep their timeouts, and
  no wall clock bounds the model's work. The run then delivers as a plain folder's
  does: `result/changes.patch`, the files under `result/files/`, `result.json`'s
  `apply`, and a line listing the changed files on the command line. Such a run is not
  listed in `refactory projects`, which lists the repositories runs branched in; its
  result is in its run folder. The guard watches the repository, reading it without
  optional locks, fsmonitor, untracked cache or content filters (a `status` re-checking a
  file would run its clean filter, and git-lfs's writes `.git/lfs`), so nothing there is
  refreshed or run; a file a filter would clean then shows as changed at every watch alike.
  The `branch_in_target` knob (off by default) puts the run's branch and worktree in the
  repository instead, as before C40; it then also writes the repository's config once,
  `[extensions] worktreeConfig = true` (`git_hooks._isolate_hooks`), to give the run's
  worktree hooks of its own, as design's runs do. Design's prepare,
  which delivers a pull request from the person's repository at their request, and
  create's own scratch repository, keep working in the repository
  (`locate(..., clone_git_target=False)`); they declare no such knob.

  ¹ The refusal puts the folder back: the guard's restore (`target_guard.restore_target`)
  writes the refused step's changed files back to their earlier bytes, setting the
  step's versions aside in the run. That restore is the one write a run makes there.
- **They need a model.** No knob makes them run without one, so a run with no client
  fails at the first agent node rather than producing nothing.

## 11. Steering a run you are using

Two ways to change a run, and they are different acts on different things:

| | what changes | whose job |
|---|---|---|
| **structure** | the mode's graph and knobs | the outer loop, and a result is adopted as a new mode |
| **steering** | what the agents know | the person, while *using* the mode |

**The graph does not change when you steer.** That is what steering means during use:
you add context, correct something, or forbid something, and the run accounts for it.

The carrier is the **intent ledger** — an append-only, timestamped file in the run
directory, seeded from `--intent` and appended to while the run goes:

```bash
uv run refactory optimize circle_packing/adaptive --intent "make it better, no new deps"
uv run refactory steer --run <run> --note "no numpy" --kind constraint
uv run refactory steer --run <run>          # read it back
```

Three kinds, because they are not the same act: `info` (context), `correction`
(something is wrong), `constraint` (must be respected, not merely known).

**How it reaches the agents.** `steering.for_run` folds the ledger into **every**
agent node's prompt before a run, and **both runtimes call it**: the walker in
`execute`, and DSH as the transform `write_mode_graph` applies. Every node, not one
the author remembered to wire, so a mode author cannot be the thing that makes
steering work — which is also why this is a transform over the IR and not a field on
`nn.Node`. Modes stay Pythonic and unchanged, and `to_workflow` knows nothing about
any of it. A note added to the ledger mid-run therefore reaches the agent nodes that
run afterwards, which is what `console steer --note` is for.

**A search carries the ledger into each candidate.** `for_run` folds in the ledger of
the work directory it is handed, and the loop evaluates a candidate in
`runs/<id>/` while the ledger sits at the run root, so `Loop._carry_ledger` copies it
down before each evaluation. Without that copy an `optimize --intent` or a
`steer --note` was written, reported by `steer`, and read by nothing — in the one
place steering is most wanted, because a search is what runs for hours. The copy is
per candidate so the directory says what the person had said when it ran.

**Steering command supply (product/core boundary).** The workflow spine's
`wf_steer` tool requires a `steerCommand` and `steerArgs`. These are product
values — the product module `refactory_dsh.console` owns the steer verb. To
keep core clean, the product registers a `refactory.steer` Python entry point
(in `pyproject.toml`); the core module `refactory_dsh.steer_probe` discovers it
at import time via `importlib.metadata.entry_points`. At graph startup,
`startup.ts` runs `python -m refactory_dsh.steer_probe` and publishes the
result through the `graphStartup` Cordis service. The core YAML
(`cordis.patch.yml`) reads the steer fields via `!!js` expressions, so no core
file names a product Python module as a literal string. A core-only deploy
(without the entry point) boots successfully: startup publishes `steerCommand:
''` and logs a warning; `wf_steer` is not registered, and the spine degrades
gracefully. A stale build (new YAML, old startup.ts) is detected by the YAML's
own `!!js` comma expression, which warns once naming `pnpm run build`. The
interactive driver's preflight (`interactive.py`) calls the same `find_steer_module()`
helper in-process; a fresh start without the entry point refuses before the run
directory is created, naming `uv sync`.

**A person's gate answer is recorded and consumed for that review.** The ledger
keeps the decision and the hashes of the gate's declared review inputs. An
interactive answer or public `steer --verdict` authorizes one matching gate visit;
changed inputs expire an unused answer, and a later visit asks again even when the
files are identical. Legacy unscoped answers remain history, not authorization.
Explicit upfront `--approve` or `RunContext.verdicts` remains standing authorization
from the caller. A ledger-backed upfront approval remains active when that same
work directory is resumed; it has no separate invocation identifier. Without a
current scoped answer or standing authorization, a
walker run **stops** at the gate; a headless DSH run stops and prints the steer and resume commands.

**It is inert when unused.** An empty ledger renders the empty string and `annotate`
returns the workflow it was given. A run nobody steered is the run it would have been,
which is what lets the interactive and headless paths be compared at all.

**Steering context travels beside artifacts, not inside their syntax.**
`fidelity(ledger)` reports a ledger that is missing, empty, or holding the
placeholder; `Ledger.seed` refuses the old `"Build something useful."` default.
At agent dispatch, the runtime supplies the current ledger and records that context
under `.refactory/agent-delivery/<id>/`, alongside the exact prompt. Repeated DSH
node views retain the original file snapshot and archive any changed prompt/ledger
context; those receipts show what the runtime supplied to the CEO, not proof that
the CEO forwarded it verbatim to a worker. Completion
records the declared outputs' hashes and whether final text or a tool write supplied
them. `console steer` exposes these receipts and reports whether their output fingerprints still
match (a later node may legitimately enrich them); outputs that disappeared are
reported separately as missing. This establishes context delivery, not that the model read, understood, or
satisfied it. Old runs' inline `Serves:` citations remain readable, but new nodes are
not asked to append prose to Python, JSON, or other structured artifacts.

**Tool-written artifacts and final responses are separate.** The walker snapshots
declared outputs before calling the model. A newly written or changed output remains
unchanged when the model returns a status message. If the first declared output was
not freshly written, the walker retains its existing final-text capture contract for
that first file; additional declared outputs must have been delivered. A file left
untouched from an earlier pass cannot satisfy that requirement. A real rewrite to
identical bytes is recognized from file metadata as well as its hash. The exact final
response is kept separately as `final-response.txt`, never stripped or repaired, and
a text fact is populated from the delivered first artifact when one is declared
(binary or directory outputs retain the original final-response fact).
The file-writing DSH path checks declared delivery before accepting agent completion;
its original worker response remains in the DSH session transcript rather than being
invented or copied by the CEO into a receipt. Neither path automatically certifies the
meaning or format of arbitrary file contents; downstream checks still own that work.
Explicit structural controls such as skip and director expansion retain their existing
semantics; a graph edit is not an ordinary verified agent delivery.

A note given with a `proceed` verdict at `gate_strategy`, in the same steer call or a
later one before resuming, becomes a gate correction: `pick_gate_corrections` collects
it and `apply_corrections` rewrites `design.md` before the build, on both the walker
and DSH runtimes. A correction given later, while the change is built or reviewed, is
one too (dm-226): every send-back to the builder goes through `pick_corrections`, which
applies a correction it has not applied yet before the builder's next round, and
`gate_judges` sends back a change built without one rather than pass it. `steer`
says which will happen, or that a run past its final review will not build it. The rewrite covers every part a correction touches, `## Changes` and
`## Docs` included, because the builder reads the whole document. The pull request
lists the corrections, one short bullet each, under "Corrections given at approval",
after its Follow-ups.

### A run with a person at a gate — the command and what it showed

`refactory_packages/review_pack` exists for this: `review` is
`task_input -> draft -> check(fn) -> approve(user) -> publish|reject`. No earlier
mode declared a gate a person answers, so the path had nothing to exercise it.

```bash
uv run refactory run review_pack/review \
  --knob 'topic=circle packing' \
  --intent "draft a note about circle packing and let me approve it"
```

Run against this checkout, with the terminal answering `1` (proceed) at
`[gate approve]`:

- **The IR carries who answers.** `approve` lowers to `evaluator_type="user"` with
  **no** `evaluator_command`; `check` lowers to `"fn"` **with** one.
- **The runtime asks, the model cannot answer.** The spine refuses to route a `user`
  gate without an answerer, and ignores the model's `verdict` argument: a headless
  run of the same mode stops at the gate with
  `the graph did not finish: gate approve is answered by a person and could not be
  asked: no user-questions answerer accepted the request`. Before this, the CEO's
  invented `proceed` was routed and the run reported "approved by the person".
- **The answer is recorded without granting future approval.** The terminal and
  browser answer is recorded as consumed in the run's ledger. Reopening the same
  work directory asks a fresh question. If the draft changes while a question is
  pending, the old answer is refused and the current draft needs a new answer.
  Explicit upfront approval is the supported way to grant standing authorization.
- **A mid-run note reaches the agents.** `console steer --run <workdir> --note …
  --kind constraint` appends to the ledger, and `for_run` is what folds it into the
  agent nodes of a run that starts afterwards.

## 12. Known gaps

Recorded here rather than in a backlog, because each one is a place the system
promises more than it delivers.

- **The fidelity gate cannot judge the work.** `steering.fidelity` checks the ledger
  precondition and current delivery receipts (or legacy inline citations). A receipt
  establishes the context supplied and the artifact bytes delivered, not semantic
  compliance. Whether the work **satisfies** the intent still requires reviewing the
  actual output against the request.
- **Two suites are load-flaky.** `packages/boot/app-boot/tests/hmr-config.spec.ts`
  and `user-patches.spec.ts` poll file watchers with 20s and 10s deadlines and fail
  under full-suite contention while passing standalone; `hmr-config` is not in
  `processBoundTests` while its sibling `app-boot.spec.ts` is.

**Not a gap, but worth knowing.** Several strategies — `research_then_optimize`,
`staged_curriculum`, `tree_search`, `adaptive_meta`, `reflective` — make
a decision that is only readable by a proposer that reads `ProposalContext.strategy`.
The model proposer reads it: the request's "What this round is for" section shows the
decision as data (its purpose, its reason, and every other key the strategy
published), and it is absent when the strategy decided nothing, so the default loop's
request is unchanged. `random` does not read it, by definition: it samples the
catalogue, so under `--optimizer random` those strategies behave as `default` does.
`reflective`'s mutate branch decides what kind of edit the evidence points to
(`strategies.edit_kind_decision`): a pipeline-level change when the best and worst
candidates differ in shape, or when every candidate has one shape and the last few
prompt/knob edits stopped beating their parents; otherwise a prompt/knob-level change.
`best_of_n` and `autoscientists` ask a model proposer for their N samples of the seed
in one request; with `random` they keep sampling knob values.

**The edit-level portfolio** (`portfolio: prompt+pipeline`, off by default). The model
proposer, asked to choose, rates its prompt change more confident nearly every time,
and asked for one candidate it rarely writes a structural one. So under the portfolio
each round asks it for one candidate per edit level (`optim.base.EDIT_LEVELS`), the
loop refuses a second candidate of a level already covered (`E-level`, asking again
for the missing one), and both are evaluated and gated. The gate judges them
together, as it judges any round: each against the current candidate as the round
starts, the one with the highest val score accepted (a tie goes to the higher train
score, then to the one proposed first). A candidate that beat its parent can therefore
lose to its sibling; the report's Portfolio section shows each round's decisions and
marks such a candidate shadowed. A strategy that
publishes `edit_kind` for a round gets that level only (`reflective`'s settings-only
merge does). The report counts what the candidates beyond `--batch-size` cost in
evaluations, train and val runs both. The request's reference ("How nodes compose")
shows one short example of each composition shape the graph takes, with its own ids: a
new agent step, a parallel fork and join, a verdict loop, a route, a code op and an
agent step with tools (`optim.base.COMPOSITION_SHAPES`). Each says how the shape is
written, none is preferred, so no single shape reads as the way to grow a pipeline. Each
example applies to that graph as written and takes over no step's outputs; a shape the
graph refuses in every form tried (a frozen prompt, say) is named on one line with its
refusal, so the examples are never read as the full set.

## Why it looks like this

The system this replaced failed in ways worth remembering, and the shape above is
the response to them. These are the findings that survived the rewrite:

- **A search has to be given something *informative*, not merely something
  *valid*.** The first real run was correct in every structural sense and useless
  as a search: the starting population was sampled across the whole edit
  catalogue, so `set_knob` — three of the operations — was drowned by structural
  edits, and epoch one evaluated candidates that differed only in structure and
  all scored the same. A validator can only reject what is invalid; it cannot make
  a batch worth learning from. The response is that `init` **sweeps** instead of
  sampling: one candidate per movable knob, each at a value the default is not, so
  the first epoch produces a gradient with contrast in it. When the optimizer
  uses a model (`uses_model`), the sweep is skipped: the seed is scored alone in
  round 1, and from then on the model proposer writes all candidates. The same
  distinction is why `knob_attribution` carries `untried` — a value that failed
  and a value nobody tried are different facts.
- **The gradient was severed and everything downstream was blind.** The optimizer
  was not given what the run had learned. The response is that `backward()`
  produces a gradient that is an explicit part of the API, `knob_attribution`
  includes **untried** values (a value that failed and a value nobody tried are
  different facts), and the report says what the optimizer actually received.
- **Knobs that lie.** A declared parameter nothing consumed looked like a search
  axis and was not. The response is `V7`, and `unreachable_knobs()` reported as a
  warning naming the lens it is invisible through.
- **Mutation operators that destroy the graph.** Some rewrites produced structures
  that could not run, and a repair pass hid it. The response is that macros are
  literal compositions of primitives, the validator is naive and refuses rather
  than repairs, and every candidate is validated *before* it costs a run.
- **Visibility defects that made the surface lie.** Structural wins counted failed
  runs; duplicates silently vanished, so a batch tried fewer points than it
  claimed. The response is `E-duplicate` refused at the optimizer layer
  (`attempt == 0` asserted), `structural_wins` requiring `exit_ok`, and the
  progress/report split.
- **Requirements the run owner raised** while using the deleted system: artifacts
  invisible in the GUI; a created mode with no identity or home; created modes not
  runnable from where they land; nothing registered by name. Those are what
  `#14` (package lifecycle and registry), `#17` (the GUI), and the `ports`/
  `manifest` surface answer.

The two handoff notes those findings were extracted from lived in
`refactory/docs/learnings/`. They were 933 lines describing the mechanics of the
replaced system — module paths, presets, and run directories that no longer exist
— so they were removed once this section had absorbed what was still true: the
requirements they raised, and the lessons above. Keeping them would have made a
newcomer's first reading a description of the wrong system.

## Where to go next

- [The concepts](concepts.md) — the nouns first: a package, a mode, the outer loop
  and the GUI, with pointers into the detail here.
- [API reference](api/index.md) — every public module and symbol.
- [Tutorials](tutorials/index.md) — the running example, built up.
- [Packing a tool that is not Python](packing-tools.md) — how a package declares a
  toolchain it cannot import, how that requirement is checked before a run spends
  budget, and how its absence is reported.
- [Contributing](contributing.md) — for a coding agent or a person changing this:
  the commands, the environment and what it hides, the invariants, and what not to do.
- [Hardening](hardening.md) — what an adversarial audit of the finished work found,
  and what holds each fix in place.

### Fresh graph invocation ownership

Terminal `run` and console/GUI `wf_open` share `interactive.prepare`. Preparation
stages a complete lowering before retiring any previous state. Prior declared
outputs and runtime facts, run-retention memory, graph declarations/status and agent-delivery receipts
are archived under `.refactory/invocations/<id>/artifacts/`, with an `archive.json`
manifest; a failed installation restores the prior paths. Current facts start empty.
The new mode's external inputs, explicit item selection and intent ledger remain
in place, including documented standing upfront approvals. This is a fresh graph
invocation, not a resume or an implicit redo. Unmanaged files and declared cross-run
memory are not swept away; only recorded output ownership and runtime paths are
retired. An old run lacking ownership declarations refuses reuse rather than
guessing which files to move.

## Public capability coverage

See [discovery](discovery.md) for the shared parser/mode contract, semantic review
metadata, offline generation and extension checklist. Run `pnpm run docs:generate`
after reviewed changes and `pnpm run docs:check` before building. New public
operations, mode schemas and worker capabilities require current explanations,
examples and explicit CLI/chat/panel routes.

## Core/product boundary

The codebase is partitioned into **core** and **product** modules, in preparation
for splitting into two repositories (`refactory-core` and `refactory`).

**Core** contains the DSL (`nn/`), the engines (`dsh_runtime`, `evaluators`),
the workers (`model`, `workers`), the outer loop (`loop`, `outerloop`, `optim/`),
run state and control (`events`, `invocations`, `graph_control`, etc.),
`sandbox`, and `toolchain`.

**Product** contains the CLI (`cli`, `console`), modes (`design`, `create`,
`edit`, `fast`), delivery infrastructure (`repo_change`, `worktree`, `delivery`),
and supporting modules (`brief_guard`, etc.).

`target_guard` was reclassified as **core**: its only non-stdlib import is
`invocations.py` (core), and its functions (`watch`, `strayed`, `warn`,
`refusal`) are used by `agent_delivery` (core) and `repo_change`
(product → core, allowed).

**Dependency direction:** product → core only. A core module must never import a
product module.

### Classifying a new module

Add the module's dotted name to `refactory/refactory_dsh/data/boundary.json`,
in either `core` or `product`. Run `python -m pytest refactory/tests/test_boundary.py`
to verify. An unclassified module fails the test.

### Allow-listing a temporary leak

When a core module must temporarily import a product module (e.g. a concurrent
PR is changing both), add an entry to `allowed_leaks` in `boundary.json`:

    "refactory_dsh.<core>": [
      {"imports": "refactory_dsh.<product>", "reason": "<why>", "until": "<when removed>"}
    ]

The test verifies the leak still exists; once the import is removed, a stale
allow-list entry — one whose leak no longer exists — causes a test failure until
the entry is removed.

### Registering from product

When core needs to call product logic, product registers a callback that core
discovers at call time. The `importlib.metadata` entry-point mechanism is
preferred because it is independent of import order and of which process runs
the code.

Example: `worktree.py` provides a `_worktree_environment_overlay` function
registered as an entry point in `pyproject.toml`. `model.py`'s
`get_environment_overlay()` discovers and caches it on first use. With no
registration (core-only install), the overlay is `None` and the block is
skipped. A product registration is available only in processes whose
installed distribution declares the entry point.

### Product-supplied configuration

Two additional patterns let core consume product-defined behaviour without
naming product modules by string:

1. **Node properties (lowering).** Lowering detects smoke nodes by
   `SMOKE_PRODUCES.issubset(node.produces) and 'smoke_timeout_s' in node.knobs`
   — a two-factor predicate matching the `_is_check_node` pattern
   (`CHECK_PRODUCES` + `check_timeout_s`). A mode that wants the smoke
   envelope declares these in its node. Core reads the properties; it never
   matches a product module name. Product modes: `CreateMode` at
   `create.py:37`, `EditMode` at `edit.py:31`.

2. **Run-record fields (supervisor).** The supervisor reads `owner_argv`
   from `run-config.json`, written by `interactive.prepare()` at
   `interactive.py:139`. The stored argv omits `--workdir`; the supervisor
   appends the current root at call time, keeping its current-root behaviour
   and avoiding stale absolute paths. For backward compatibility with runs
   created before this change, the supervisor discovers the owner module
   from the `refactory.owner_module` entry point.  The supervisor fallback
   is the only owner-module lookup; it takes the first entry point without
   caching.

**Behaviour changes:** Behaviour is unchanged on both runtimes
(`python -m refactory_dsh.design` and `refactory run`). After pulling:
`uv sync` is needed to register the new entry point
(`refactory.owner_module`). Runs created before this change respawn through
the `refactory.owner_module` entry point, so `uv sync` is required. No
other manual action required. The `owner_argv` field in `run-config.json`
is written automatically by `interactive.prepare()` on new runs. Existing
in-progress runs use the entry-point fallback, which reproduces today's
behaviour exactly.

### Entry-point groups

These groups register product behaviour that core discovers at call time:

| Group | pyproject.toml key | Discoverer | Degradation | Stale-install guard |
|---|---|---|---|---|
| `refactory.environment_overlay` | `worktree = "…worktree:_worktree_environment_overlay"` | `model.get_environment_overlay()` | `None` → skip overlay | Yes — `RuntimeError` when worktree record exists |
| `refactory.worktree_state` | `worktree = "…worktree:_worktree_state_bridge"` | `agent_delivery.get_worktree_state()` | `None` → recorded returns None, skip shared_changed | Yes — `RuntimeError` when worktree record exists at workdir |
| `refactory.delivery_identity` | `authoring = "…authoring_evidence:delivery_identity"` | `agent_delivery.get_delivery_identity()` | `None` + not reviewer or no EVIDENCE → skip enrichment | Conditional — `RuntimeError` when node in REVIEWERS AND EVIDENCE file exists |
| `refactory.owner_module` | `interactive = "refactory_dsh.interactive"` | `supervisor._build_owner_argv()` | `None` → record start failure, supervisor exits cleanly | No — used only as fallback for old runs without `owner_argv` |
| `refactory.run_end` | `warm_clones = "…builder_probe:sweep_warm_clones"`, `workspaces = "…workspace:sweep"` | `nn.executor._run_end_cleanup()`, at the end of the walker's `execute` and of `dsh_runtime.evaluate_on_dsh` | none registered → no run-end cleanup; every registered cleanup runs, and one that fails is logged, never raised | No — a stale install leaves a builder probe's warm clone, or an agent's workspace, on disk after the run |
| `refactory.workspace_clone` | `clones = "…clones:prepare"` | `workspace.get_clone_preparer()` | `None` → a node that declares a clone workspace is refused | Yes — `RuntimeError` naming `uv sync` when a clone workspace is declared |

Each discoverer follows the same pattern: a module-level sentinel, at-most-one
`entry_points()` lookup, cache, and `None`. The stale-install guard fails
loudly when the entry point is missing but the run's state requires it.
`refactory.run_end` is the exception: `_run_end_cleanup` reads the group on
every call (under a millisecond, once per run) and runs every entry in it.

### Process traces

Every process that calls `model._environment()` gets the overlay through the
same entry-point discovery:

| Process | Path to model | Interpreter |
|---|---|---|
| Worker | `worker_node.execute` → `model` | .venv/bin/python |
| Interactive owner | `interactive.py` → `model` | .venv/bin/python |
| Console | `console` → `model` | .venv/bin/python |
| Supervisor child | reads `owner_argv` from run-config.json (the interactive owner) → `model` | sys.executable |
| FnNode ops | `python -m refactory_dsh.run` (startup.ts) → `model` | PATH python |
| Evaluator model judge | `evaluators.py` → sandbox → `model` | sys.executable (PYTHONPATH=refactory/) |

Every process that calls `agent_delivery.begin`/`finish` uses the worktree-state
and delivery-identity entry points:

| Process | Path to agent_delivery | Entry points used |
|---|---|---|
| Worker (`worker_node.execute`) | `worker_node` → `agent_delivery.begin`/`finish` | environment_overlay (via model), worktree_state, delivery_identity |
| Walker (`python -m refactory_dsh.design`) | in-process → `agent_delivery.begin`/`finish` | same |
| DSH bridge (`main()` via stdin) | `worker_bridge.mjs` → `agent_delivery.main()` | delivery_identity (for `_execution_contract`), worktree_state (for `finish`) |
| Console | `console.py` → `graph_control.request` | (reaches `recovery` for `CONSOLE_FILE`; `graph_control` for `DELIVER_ENTRY_POINTS` — both now core constants) |
| Graph-control commands | `graph_control.request('redeliver')` | (uses `DELIVER_ENTRY_POINTS` from `invocations`) |
| Interactive owner | `interactive.py` → `model` | environment_overlay |
| Supervisor's child | spawns `-m refactory_dsh.interactive`; reaches agent_delivery only through worker_node and the bridge | same as worker |

Sandbox children run `sys.executable` with `PYTHONPATH=refactory/` and keep
`REFACTORY_WORKDIR`. They find the entry point through the venv's dist-info or
`refactory/refactory_dsh.egg-info`, and `entry_points()` deduplicates the two,
so the more-than-one guard does not misfire.

**After pulling this change, every checkout must run `uv sync` (or
`./install.sh`)**, or every agent node in a worktree run stops with:

    RuntimeError: the worktree record exists but no environment overlay is
    installed; re-run `uv sync` or `./install.sh`

The same applies to the two new entry-point groups (`refactory.worktree_state`
and `refactory.delivery_identity`). A stale install that is missing any of these
produces a `RuntimeError` naming `uv sync` when the run's state requires the
entry point (e.g. a worktree record exists, or the node is a reviewer with an
evidence file).

The run's setup syncs only the worktree's own venv (`worktree.py`, first check
via `repo_change.py`). It does not re-install when only `refactory/pyproject.toml`
changes, because the install key covers the root manifests. The driver's
interpreter is synced only by `install.sh`; the `refactory-dsh` launcher runs
`.venv/bin/python` without syncing.

### Running the boundary test

    python -m pytest refactory/tests/test_boundary.py -v

The test enforces the boundary statically (AST scan), at runtime (import scan),
on TypeScript packages, and checks that allowed exceptions are still present
and that non-import references are tracked.
