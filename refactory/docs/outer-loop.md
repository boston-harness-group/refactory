# The outer loop

The outer loop searches a mode's architecture and knobs for the configuration that
scores highest on a Task's items. It proposes typed edits, validates them before
anything runs, evaluates candidates, and keeps what improves.

## Running a search

```bash
refactory optimize circle_packing/adaptive --profile small-search
```

The command takes a mode (`<package>/<name>`) and a [profile](optimization-profiles.md)
holding the search settings. The short list of command-line flags is in [the CLI
reference](cli.md#optimization); every other setting lives in a profile. A run writes
its full resolved configuration to `config.json` and `resolved-profile.json` in the
run directory.

Chains are not yet supported: optimize a stage's own mode and re-run the chain.

A package a model wrote (one `create` or `edit` built, or an adopted copy of one) is
refused by default. The loop runs the mode's code, its scorer and its Task in its own
process, which the wall that keeps model-written code away from your keys does not
cover. To search it anyway, read its code and opt out for that command:
`REFACTORY_WORKSPACE_SANDBOX=unconfined refactory optimize <package>/<mode> …`. The
package's code and agents then run with your account's full access and can read your
keys. See [Safe by default](getting-started.md#safe-by-default-model-written-code-is-kept-from-the-usual-key-locations).

Key flags:

| flag | what it sets |
|---|---|
| `--optimizer <name>` | how candidates are proposed: `random`, `autoresearch`, `hill_climb`, `evolutionary`, `archive`, `islands`, `map_elites`, or one a package contributes |
| `--strategy <name>` | which outer loop drives the search: `default`, `best_of_n`, `reflective`, `tree_search`, `staged_curriculum`, `adaptive_meta`, `autoscientists`, `research_then_optimize`, or one a package contributes: `skillopt`, `gepa`, or `team` ([a team of agents](#the-team---strategy-team)); `refactory help` lists them all |
| `--profile <name>` | a saved, immutable set of settings (see [optimization profiles](optimization-profiles.md)) |
| `--resume` | continue from the journal in the run directory |

## Selection modes

When the run has a parts manifest with val items, the validation gate decides which
candidates are kept. The `selection` setting (`loop/config.py:475`) controls how:

- **`checkpoint`** (default for the default loop with a single-parent optimizer):
  each round's change is applied unless its graph is broken. Only the applied
  candidate is scored on val, once -- a checkpoint. The winner is the best checkpoint.
  No parent is re-scored: every train rollout uses one fixed seed
  (`loop/config.py:453`), so a child and its parent are compared on the same shuffle.
  A round costs its children's train runs and one val run.

- **`single`** (SkillOpt's line): a candidate is kept only if its val score strictly
  beats the incumbent's (the gate's current candidate), and the incumbent is the only
  parent.

- **`pool`** (default for population optimizers and pickers): every judged candidate
  may enter a pool of the `pool_size` best by val score (default 8,
  `loop/config.py:478`). Parents come from the pool. The incumbent still changes only
  on a strictly higher val score.

- **`paired`**: re-scores the incumbent each round and accepts a candidate only when a
  one-sided paired test (McNemar for binary, sign-flip permutation for graded,
  `loop/paired.py:14`) on same-round per-item val scores beats the incumbent, with
  Holm-Bonferroni correction across the round's candidates at `paired_alpha` (default
  0.10, `loop/config.py:539`). Among passing candidates, the one with the best paired
  margin is kept. Parents are the pool, as under `pool`. The report and journal
  give a re-scored candidate's val score as the mean of its measurements;
  selection uses the gate's own comparisons, unchanged.

  **False-keep control.** `paired` controls the false-keep rate at `paired_alpha`
  (the probability of accepting a candidate that is not truly better). With the
  default 0.10, at most 10% of accepted candidates are expected to be false keeps
  over many rounds. Lowering `paired_alpha` reduces false keeps but requires larger
  effects to detect.

  **Power for small gains.** The test has limited power to detect small improvements:
  with few val items, a real but small gain may not reach significance. A mode with
  17 val items (LiveMath) needs roughly a 3-item swing (18%) to reach p < 0.10 on
  McNemar. For small expected gains, `checkpoint` or `pool` are more sensitive,
  trading false-keep control for speed.

Without val items, the run selects on train scores and says so.

## Long-running candidates

A plain code step (an `op`, or a gate decided by code) may run for at most one hour.
Put a long build or test run in an agent step, which accepts `timeout_s`. When
candidates are scored on the spine (`--evaluator dsh`), each candidate's run is capped
by the profile setting `dsh_timeout_s` (default 900 seconds); raise it in a
[profile](optimization-profiles.md) for modes whose runs take longer.

## Speed settings

Three settings control how fast items are evaluated (`loop/config.py:356-363`,
`loop/__init__.py:674`):

- **`max_items_in_flight`** (profile setting, default: the mode's
  `data_parallelism`): the run-wide ceiling on items evaluated at once. This is a
  hard cap that the adaptive gate can only lower, never raise.

- **Adaptive gate** (`adaptive_gate.py:60`): under the ceiling, an AIMD gate adjusts
  concurrency. It increases additively while items complete normally and decreases
  multiplicatively on throttling signals (429/529 errors from the model backend, or
  sustained per-item latency rise). A latency floor (`ceiling // 4`, at least 1)
  prevents a provider-wide slowdown from collapsing throughput. Each limit change is
  journaled.

- **Shared queue and longest-first scheduling**: all eligible candidates go into one
  `evaluate_many` call instead of being split into waves. A slot freed by any
  candidate's item is immediately available to any other, eliminating idle time at
  wave boundaries. Within each candidate, items are sorted longest-first (by
  historical duration from earlier evaluations in the run), so the slowest items
  start first and the round finishes sooner. `max_concurrent_evaluations` (default 4,
  `loop/config.py:360`) still caps the thread pool's `max_workers`.

## Reading the report

The run writes `report.json` and `report.md` at the end. Key sections:

- **Scores as evidence.** Each candidate's train score is shown as accumulated
  evidence: `mean ± SE (n=k)` (`loop/evidence.py:39`), where `mean` is the
  per-item-averaged score, `SE` is the standard error across evaluations, and `n` is
  the number of independent evaluations (initial + re-scores). With one evaluation
  (`n=1`) only the mean is shown.

- **"Within noise" labels.** When comparing a candidate with its parent, the
  difference is labelled `"within noise"` when it falls within two SE of the
  difference (`loop/evidence.py:199`), `"within noise (estimated)"` when the SE is
  estimated from a single evaluation, or left unlabelled when it exceeds the noise
  band. These labels are informational and do not change any selection decision.

- **Selection section.** `report.json` `selection` says the selection mode, the pool
  or checkpoint list, lines of descent, edit kinds, the share of children bred from
  the incumbent, and the budget (train, val and test scorings, rollouts, tokens,
  wall-clock).

- **Final evaluation.** Under the validation gate with a test part, `strategy_report`
  holds `final_selection`, `baseline_test`, `best_test`, `final_test` and the two
  deltas. `test_eval` says `done`, `skipped` or `incomplete`.

- **Holdout / overfit audit.** `holdout` in the report compares the winner's
  train-vs-holdout gap. With val and test parts the gap the search added is
  (winner val - winner test) - (seed val - seed test), compared with the fixed 0.15
  threshold. The gap's standard error is reported beside it. A winner with val and
  test scores is audited from them, with no model call; only one without them is run
  again on the held-out part. A re-run a time or token budget cut has no score: the
  audit says `budget_stopped` and its note names the budget.

## Reproducibility: the run record

Every finished run's `report.json` carries a `run_record` section with the fields
needed to rerun it or cite it:

| field | what it records |
|---|---|
| `git.commit`, `git.dirty` | the checkout's HEAD and whether it had uncommitted changes |
| `refactory_version` | the installed refactory version |
| `profile_schema_version` | the resolved profile's schema version |
| `worker_backend` | the agent workers' backend (`dsh` or `claude_code`) |
| `method_packages` | the versions of packages that contributed the strategy, optimizer or picker |
| `python_version` | e.g. `3.11.9` |
| `model`, `provider`, `effort` | the optimizer and agent nodes' model routing |
| `node_routes`, `role_routes` | per-node and per-role routing overrides |
| `optimizer`, `evaluator` | how candidates are proposed and scored |
| `seed` | the run's random seed |
| `strategy` | the outer loop strategy |
| `dataset.mode` | the mode that was optimized |
| `dataset.package` | the package that provides it |
| `parts_manifest_hash` | per-part SHA-256 of the sorted item ids |
| `start_time`, `end_time` | wall-clock timestamps (Unix epoch) |
| `files` | the run directory files the record consolidates |

The full resolved settings are in `resolved-profile.json` (the profile, its
overrides, and the evaluation context including source identity and input
fingerprints). `score-context.json` records what decides an item's score, so a
seed-results cache is only reused when the context matches. `config.json` holds the
complete `LoopConfig`. Together, these files are everything needed to reproduce the
run.

## Strategies and how to add one

The built-in strategies are `default`, `best_of_n`, `reflective`,
`reflective_sampler`, `tree_search`, `staged_curriculum`, `adaptive_meta`,
`autoscientists` and `research_then_optimize`. Packages may contribute more: SkillOpt,
GEPA and [the team](#the-team---strategy-team) each register their own strategy.

### Swarm problem files

A [Swarm Refactory](https://github.com/akashgit/refactory-swarm) problem file becomes a
pack any strategy searches, the team's included. A problem file is a plain Python module:

- `BRIEF` (required): the problem statement: what to produce and how it is scored;
- `SEED` (optional): the starting program; without one the search starts from a stub
  that scores 0;
- exactly one grader: `score(output)`, given the dict the program's `main()` returns
  (the program runs sealed), or `evaluate(program)`, given the program's source, which
  runs it itself;
- `validate(program)` and `test(program)` (optional): the hidden graders for the val and
  test parts. Without `validate`, val is graded by the train grader; without `test`, the
  pack has no test part;
- `NAME`, `TIMEOUT_S` (60), `BEST`, `SCALE` (`linear` or `log`) and `FILES` (files placed
  next to the program when it runs), all optional.

A grader returns a number, `(number, feedback)`, or `None` for an invalid candidate;
higher is better. One of Swarm's benchmarks ships as an example,
`refactory/refactory_packages/problem_files/benchmarks/job_shop.py`. To make its pack and
search it:

```bash
uv run python -m refactory_packages.problem_files \
  refactory/refactory_packages/problem_files/benchmarks/job_shop.py <project>/.factory/packages
refactory optimize job_shop/job_shop --strategy team --project <project> --profile <profile>
```

The first command prints the pack's mode name and the command that searches it; the
profile gives the search its budget, as [the team's recipe](#the-team---strategy-team)
shows. The generated pack's own README says which grader scores each part. The pack's mode has one code knob,
`program`, written into its `mode.py` as code, so `refactory adopt` writes a winner back
into it.

A new optimization method (a strategy, a parent picker, or a proposer) is a package
that composes the core building blocks. See [Adding an optimization
method](methods.md) for the rule, the blocks, and worked examples.

**A strategy's model calls have no tools.** A package strategy (an `OuterLoop`
subclass, such as SkillOpt's or GEPA's) gets the run's model client on the optimizer's
route (`OuterLoop.bind_model`), and every call it makes has `tool_policy` `none`, as the
optimizer's calls do: prompt in, text out. With tools, the call's agent could open the
run's folder and read what the method must not show it: the journal's val and test
scores, `parts.json`, the val records and the datasets' answers. A call that needs tools
asks for them on its own client: `self.model.with_tool_policy("")` gives that call the
route's own tools, and the strategy's other calls stay without. A sealed session
(`complete(..., seal=...)`) is such a call: its seal decides what its tools can reach.

---

# Reference

The sections below are the internal reference for the outer loop's behaviour,
recovery, selection, evaluators, proposal format and edit guarantees.

## WalkerEvaluator

`WalkerEvaluator` enables `enable_recovery` by default on every `mode.evaluate()`
call.  This means:

- **Op retry.** A transient failure in an FnNode op is retried once with
  fact restore before it is recorded as a failure.
- **Per-op timeout.** Every op and fn gate runs in a child process forked from
  a preloaded forkserver, with a timeout derived from `command_timeout_s()`
  (the same formula lowering uses), clamped to the remaining budget with a 1 s
  floor.  The forkserver preloads the graph's op and gate modules, so per-op
  overhead is ~0.01 s instead of the ~0.28 s a fresh spawn costs.
- **Clean trial boundaries.** The child process is killed at the limit
  via session-grouped SIGTERM→SIGKILL escalation.  No leaked processes or
  state survive between candidates.

## DshEvaluator

`DshEvaluator` runs candidates through the DSH spine, which enforces its own
`command_timeout_s` on each node's subprocess.  It does not use
`enable_recovery`.

## The default loop's validation gate (on whenever there are val items)

When the run's parts manifest (`parts_manifest`) has val items, the default loop
evaluates candidates the way the SkillOpt strategy does, using the same
`ValidationGate` and `FinalEvaluation` from `outerloop.py`; only the optimizer, where
edit ideas come from, differs. It is not a setting: there is no flag or profile key,
and the run decides from its manifest. `config.json` records the decision (`val_gate`),
and the report's `selection` section says why (`val_gate_basis`). A profile saved with
a `val_gate` key (before the switch was removed; `false` was the default then) still
loads: the key is dropped.

- **No val items.** A run with no parts manifest, or one without a val part, selects
  on train scores and says so: "no validation items: selecting on train scores", in its
  events, its `strategy.log` and its report (`selection.warning`).
- **`holdout`.** The validation set for selection is always the manifest's val part.
  The `holdout` fraction of a Task's items (a run without a manifest) is never
  selected on: it stays the end-of-run audit's independent split. With a manifest the
  audit's held-out items are the val part, so under the gate the audit runs on the part
  the search selected on. It then gives no overfit verdict and rolls nothing out: it
  says that no independent check was possible (`holdout.split` is `val`,
  `holdout.independent` is false, `status` is `not_applicable`, and the report names
  the split). With a test part the audit compares val with test, which nothing selects
  on (`split` `test`). A resumed run keeps the `selection` and `pool_size` its
  `config.json` recorded, whatever its profile or the defaults now say; a resume
  command that gives one of them explicitly with another value is refused, naming both.
  A run that recorded `val_gate` false although it had val items (started with the old
  `--val-gate 0`) is refused on resume: start a new run.
  A launch that leaves `selection` unset records the rule it resolved (`checkpoint`,
  `single` or `pool`). A run recorded before `checkpoint` existed (the gate on and no
  `selection` in its `config.json`) resumes as `single`, the rule it selected by.
- **Custom strategies** (SkillOpt) keep their own gate: the default loop's stays off
  for them.

Train is the proposer's feedback, validation decides every choice and test is scored
once at the end. The validation average is the fitness for the parents, the pool and
the winner, in every strategy, optimizer and parent picker; the proposer never sees a
val score. `selection` says how it selects:

- **`checkpoint`**: training as in ML. Each round's change is applied unless its graph
  is broken: refused by the validator, vetoed by the integrity judge, failing the smoke
  check after repair (`E-smoke`, below), or failing its train run. Of several children
  (a batch, a portfolio round) the one with the highest train score is applied; on a
  tie, the faster per item (speeds in different power-of-two bands), then the cheaper per
  item, then the earlier. Only the applied candidate is rolled out on val, once: a
  checkpoint. It becomes current (the next round's only parent, and the candidate the
  request shows), and the best when its val score beats the best's (a tie goes to the
  faster, then cheaper, then earlier). The winner is the best checkpoint: the
  leaderboard lists the checkpoints, the best first, then by val score, then by age,
  and the report, `adopt` and the final evaluation's best name it. The early stop is
  unchanged: `early_stop_patience` counts rounds without a new best. No parent is
  re-scored: every train rollout uses the first epoch's seed (`seed + 1001`), so a
  child is compared with its parent's own run on the same shuffle, and each graph is
  scored once on train and once on val (a val rollout already journaled is read back on
  resume, and the final val check reuses the final checkpoint's score). The memory pass
  compares the two candidates' own train runs on items both ran and rolls nothing out;
  when nothing was applied it compares the unchanged current with a not-applied change
  that moved items, and with none it makes no call (the note is kept, marked not
  updated). The default for the default loop with a single-parent optimizer (`random`,
  `autoresearch`, `hill_climb`, alone or as `parent_picker: hill_climb`), and refused
  with any other strategy, optimizer or picker. A round costs its children's train runs
  and one val run: on LiveMath's 35/17 parts, 52 rollouts instead of `single`'s 87
  (plus the smoke check's 2 train items per proposal). With one child a round (and for
  the seed) the val run runs beside the train run, as one `evaluate_many` batch. The two
  share the run-wide item limit (`--max-items-in-flight`, by default the mode's data
  parallelism), so a round takes about as long as the slower of the two when the limit
  fits both runs' items. The decisions are those of running them one after the other,
  and a child whose train run fails has been rolled out on val for nothing (its val
  result reaches no decision or request). Val runs after train instead with several
  children in a round, `max_concurrent_evaluations` 1, a time, token or cost budget
  (`max_elapsed_s`, `max_tokens`, `max_cost_usd`), too little `max_rollouts` room for
  both runs and their reruns, a val result already held for the child (a resumed run), another candidate
  still waiting for a gate decision (a resumed run), a parts manifest with no val, or a
  model client other than `DshModelClient` (whose calls leave no worker receipt to tell
  the two runs' spend apart). The report's headline compares the seed's val checkpoint (`seed_val`,
  `n/a` when it has none) with the winner's (`best_score`), and the seed's train score
  (`seed_score`) with the winner's (`best_train_score`), said to be on different samples
  when `train_minibatch` scored them on different epochs' items.
- **`single`**: SkillOpt's line. A candidate is kept only if its val score strictly
  beats the incumbent's (the gate's current candidate), and the incumbent is the only
  parent. The SkillOpt-matched setting, and the default for a single-parent optimizer
  before `checkpoint`: a run meant as SkillOpt-gate parity names it. Its decisions are
  those of the gate before pools existed. The bullets below describe it and `pool`.
- **`pool`**: entry is permissive. Every judged candidate may enter a pool of the
  `pool_size` (8 by default) best by val score, with any tied with the last of them.
  Parents come from the pool, the incumbent first, and each strategy chooses among
  them by val (a tie by train): `random` takes the best on val, and a model proposer
  may name any pool member as the parent. The population optimizers and pickers
  (`archive`, `evolutionary`, `islands`, `map_elites`, `pareto`) are handed every
  judged candidate a person has not rejected instead, and apply their own rule by val:
  the archive's own limit (12), tournaments, the best of each island, each niche's
  champion, the per-item frontier (below). So a new structure ranked below the pool keeps its niche or island. The incumbent still changes only on a strictly higher val score (a tie
  goes to the higher train score, then the faster per item (power-of-two bands), then the cheaper per item,
  then the earlier candidate), and it is the winner. The
  default for every other strategy and for the population optimizers and pickers.

### The per-item frontier picker (`parent_picker: pareto`)

`pareto` is GEPA's parent selection as a core picker
(`refactory_dsh/optim/policies.py` `ParetoSelector`, frontier code in
`refactory_dsh/optim/pareto.py`, which the GEPA strategy imports too). It keeps each
judged candidate's per-item val scores (`ProposalContext.val_item_scores`, keyed by the
run's HMAC of the item id, never test), builds the frontier (for each val item, the
candidates with the best score there, ties included), prunes dominated candidates
(lowest val mean tested first) and draws a parent with probability proportional to the
number of val items it is best on. A candidate best on a few items stays a parent even
when its mean is lower than the incumbent's, or the gate rejected it: two specialists
that each win different items are both bred from, where `hill_climb` breeds only from
the higher mean. Draws come from the picker's own seeded generator, so a resumed run
draws the same parents. It runs with `selection: pool` (its default); without per-item
val scores (no val items, or a task whose items have no scores) it breeds from the best
by val. Turn it on with `parent_picker: pareto` in a profile, paired with any proposer
(`autoresearch` or `random`); `--optimizer pareto` alone pairs it with random edits.
The request names the picker's choice ("on the per-item Pareto frontier of
validation") but never how many val items a candidate wins.

Strategies under the gate: `reflective` merges the two best of the pool on val and
chooses prompt or structure from the val gains of past children over their parents
(the gate's cache, rejected children included); `best_of_n` and `autoscientists` score
the seed and send their samples and branches through the gate (the merge base is the
best branch on val), and their natural ends (`samples_exhausted`, `merged`) run the
final evaluation; `adaptive_meta` measures a stall on the best val score; `tree_search`
debugs a failed candidate whether or not the gate kept it, and its notes name the leader
without a val score. Every report has a `selection` section: the setting, the pool, its
lines of descent (the seed's child each member descends from) and edit kinds, the share
of children bred from the incumbent, and the budget (train, val and test scorings,
rollouts, tokens, wall-clock). The SkillOpt strategy keeps its own gate.

- **Train seed.** Train rollouts in epoch `e` use SkillOpt's seed, `seed + e*1000 + 1`
  (`outerloop.train_batch_seed`); under `checkpoint`, epoch 1's for the whole run. Val
  and test rollouts use `seed`.
- **Gate.** Every candidate evaluated on train is rolled out on val, including one whose
  train run failed, and must strictly beat the gate's current candidate (the last one
  accepted), not its parent. The candidates of one round (`--batch-size` above 1, or a
  `portfolio` round's one per edit level) are judged together, each against the
  current candidate as the round starts, so the order they were proposed in decides
  nothing: of those that beat it, the one with the highest val score is accepted and
  becomes current; a tie goes to the higher train score, then to the one proposed first.
  The others are rejected, and one that beat the bar but lost to a sibling is marked
  shadowed in the report. SkillOpt gates one candidate per epoch, where the two rules
  agree; its own strategy keeps its gate unchanged.
- **Parent and winner.** Under `single`, as in SkillOpt, the gate's current candidate
  (also the best on val) is the parent every optimizer edits, with any accepted
  candidate a person kept, whether or not its train run succeeded, and the leaderboard
  lists the accepted candidates a person has not rejected, ranked by val score. Under
  `pool` the leaderboard is the pool, the incumbent first. Its first is the winner: the
  report, the held-out audit and `adopt` all name it, and the report's `best_score` is
  its val score (`best_score_basis`), with its train score in `best_train_score`.
- **Fresh evidence** (`single` and `pool`; not `checkpoint`). As SkillOpt rolls out its
  current candidate on the train part every epoch, the candidate the optimizer edits is
  scored again at the start of each epoch's proposal step, on that epoch's train sample
  (the whole train part, or the
  `train_minibatch` sample) with that epoch's seed. A candidate created and scored
  this epoch is not scored twice. The optimizer, and every reader, reads these fresh
  records; the reader cache is keyed by the records' text, so new records are read
  again. Only the evidence changes: the candidate keeps its id, its gate val score and
  its train score, which is the score the leaderboard, the history and the gradient
  show (its first train evaluation's). The re-score counts as an evaluation, a
  measurement and its rollouts, is charged to the time and token budgets, and is
  journaled (`rescore`, with its epoch and seed); a resumed run reads its epoch back and
  does not repeat it. A re-score that fails, or returns fewer items than it ran, is no
  evidence: the previous records stay, the epoch is not marked, and it is journaled as
  `rescore_failed` (still counted as an evaluation). The re-score runs in the round
  itself: when an epoch evaluates children of the candidate the last proposal step
  edited, that parent is scored on the epoch's train sample with them. The children
  keep the `max_concurrent_evaluations` slots: the re-score joins the round's batch
  when that batch leaves a concurrent slot free (two portfolio children and three slots,
  the live shape), else it runs after the children, alone. Either way it is a request of a
  `Run.evaluate_many` batch: its items count against `--max-items-in-flight` with the
  children's, and a stop ends it with them (a child's error is the one raised). It goes
  in only when there is room for every child still to score and it: `--max-evaluations`
  must hold all of them, and `max_rollouts`, when set, each child's train and val
  rollouts and then the re-score's train rollouts, so a re-score never takes what a
  child needs to be scored or judged. It is skipped when it already has this epoch's
  records.
  So every judged child pairs with its parent on the same seed, a round that keeps a
  child included; a round that keeps none finds the parent re-scored and does not score
  it again after gating, and a re-score that failed in the round is not tried again in
  that epoch. The run's last proposals, scored after the last epoch, get no parent
  re-score (no request reads their comparison). Train records are kept per epoch, so
  "What the last edit changed", "Your earlier reasoning" and the run-wide feedback
  sections compare a child with its parent's records from the child's epoch (the same
  seed); a pair from different epochs is marked as such. It is always on under the
  gate (there is no switch). On LiveMath's
  35-item train part this is one train evaluation of 35 rollouts per epoch, the epochs
  whose gate kept a child included; with 3 concurrent evaluations (two portfolio
  children and the re-score) the round's wall clock is unchanged. Every gated strategy
  that runs epochs, and a parent picker, pays about one extra train evaluation per
  round that keeps a child; under a fixed `--max-evaluations` the run then gets fewer
  rounds. `best_of_n` and `autoscientists` are unchanged.
- **Each evaluation's tokens and cost** (its `measurements.json` trials, the `score`
  event, the request's `cost_per_item`), under every selection: the run's ledger counted
  over the evaluation, less what the evaluations running beside it spent then (a batch's
  siblings, a parent re-score beside them, a val run beside its train run, the final
  evaluation's test runs). Their workers are told apart by their receipts, so this holds
  for workers that write one (agent nodes and `DshModelClient` calls, on both runtimes);
  a worker that records usage without a receipt stays in every evaluation it ran beside.
  An evaluation nothing ran beside gets the ledger's difference as before.
- **Last epoch.** The batch proposed in the last epoch is evaluated on train (with the
  next epoch's seed) and gated before the run ends, so N epochs gate N proposed batches.
- **What the optimizer reads.** Every row it sees (recent results, the history, the
  gradient's leaderboard) carries the gate's decision: `current` (the incumbent),
  `kept` (accepted as the incumbent when judged), `rejected` or `not gated`, under
  `pool` as under `single`: pool members are not labelled as such. The request's
  "Recent results" table lists the pool, though, so a `rejected` row there is one that
  scored well on val. Under `pool` the request adds that a parent may be any candidate
  that scored well on val, or with a population parent picker (`archive`,
  `evolutionary`, `islands`, `map_elites`, `pareto`) any judged candidate, a rejected one
  included. The report, `state.json`
  and the log label pool runs in full: `current`, `in pool` (in the pool now), `left
  pool` (in it after the gating that judged it, pushed out since), `rejected` (never in
  it, or rejected by a person), `below pool` (never in it, but a population picker still
  breeds from every judged candidate) or `not gated`. "Recent results" lists the current
  candidate first and the rest by train score, then age, never in val order. The
  request's first line, and the line over "What this run has already tried", give the
  train score of the current candidate, labelled as such. The per-knob attribution
  counts, for each value, how many of its candidates had each decision. The request
  says it edits the `current` candidate, and that a `rejected` one was not shown better
  on validation (with the gate's resolution, one item = 1/N of the val score, when the
  score is the items' mean); a rejected change is never re-proposed unchanged, but it can
  hold the right idea with a fixable mechanism whatever its net count: the proposer may
  fix what went wrong (its instructions or criteria, its place, what it sends back, its
  limit) or combine it with edits to other steps in the same failure path. "Your earlier
  reasoning" shows the full edits of the latest rejected candidate with train counts,
  whatever its net: every text whole (a new step's instructions, a judge's criteria, a
  knob's changed lines), within 20000 characters (`REJECTED_EDITS_CHARS`; past it the
  longest edits have their middle cut, each cut said in it, and no edit is left out),
  then what went wrong in it -- how a structural change moved the items it changed
  (`optim.edit_effect`), or for a change that added no step its fixed/broken counts and
  that no step-level account is available -- and, only when "Did the added steps
  contribute?" reviews a step of that candidate, a pointer there.
  The history's best is the best kept candidate. Val scores are never shown to it;
  scores there are train scores. That includes "Previous runs of this mode": a gated
  sibling run's report gives its winner's val score as `best_score`, so the summary
  carries that run's `best_train_score` instead (as for any `best_score_basis` other
  than train), and a bound whose text names a held-out part (test, holdout, held-out,
  hold out; "seed scored on train, val and test") is left out: no test or holdout
  number or wording reaches it.
- **What a person reads.** Each epoch's progress line says how many candidates the
  gate kept and rejected that epoch, with the val best and current scores, instead of
  a train-score "improved".
- **Final evaluation.** After a normal end (the epoch bound or an early stop), with a
  test part, the final candidate's val check runs, then the seed, the best and the final
  candidate on test with `seed`; a best or final that is the seed reuses the seed's
  test score (one rollout, its delta exactly 0), as a final that is the best reuses the
  best's. Before this, a seed that won was rolled out twice and its delta was rollout
  noise. A run that ends on a spent evaluation, rollout, time or
  token budget, or a person's stop, scores neither the last proposals nor the test part,
  as SkillOpt; the report keeps the real stop reason (a spent budget wins over an early
  stop in the same epoch) and says why it skipped. The report's `strategy_report`
  holds `final_selection`, `baseline_test`, `best_test`, `final_test` and the two deltas
  (`test_eval` says `done`, `skipped` or `incomplete`, and `test_eval_reason` why). The
  held-out audit then compares the winner's val and test scores, so a `holdout: 0` run
  is audited. Each phase is saved: a resumed run continues it. Without a test part it is
  skipped with that reason.
- **Overfit audit.** The val-vs-test audit counts only the gap the search added:
  (winner val − winner test) − (seed val − seed test), using the seed's val score and its
  test score (`baseline_test`, which the final evaluation always runs when there is a
  test part). That is compared with a fixed 0.15. The gap's standard error,
  sqrt(v(1−v)/n_val + t(1−t)/n_test), is reported beside it for information and does
  not move the threshold.
  - **Seed winner:** never overfit; the note says why.
  - **No seed test score** (a skipped or incomplete final evaluation): the audit is
    `unmeasured`. It neither passes nor fails the run, and `adopt` refuses the winner
    until the audit is measured.
  - **Recorded fields:** `holdout.json` and the report give `gap`, `seed_gap`,
    `added_gap`, `threshold` and `standard_error`.
  - **Train vs holdout:** that audit uses the same fixed threshold and the same seed
    rule; it has no seed holdout score to subtract, so an optimized winner's whole gap
    counts.
- **Early stop.** `early_stop_patience: N` (0, off, by default) stops the run after N
  epochs in a row whose gating did not raise the best val score.
  `early_stop_at_full_val` on stops it once the best val score reaches 1.0. The first
  epoch gates the starting population, which sets the best the count starts from
  (SkillOpt's initial val score) and is never a reason to stop. Each later epoch gates
  the batch the previous one proposed, and is checked right after that gating, before
  it proposes, as SkillOpt checks at an epoch's end; so a seed already at 1.0 still gets
  one batch proposed and gated. Both settings need the gate (val items), are saved with the
  run and are kept on resume.

## An evaluation that dies with the run is not a result (exit 75, `--resume`)

A failed item is the candidate's result only when it ran and failed. An item whose
process died with the run has an unknown outcome (`items.interrupted_item`). That is
an item whose model calls kept failing on the wire through the client's retries (a
proxy or provider outage, or a network outage longer than the client waits one out:
2 hours, or its node's wall; `models.md`), whose completion process was killed by SIGKILL or SIGTERM
(exit -9 or -15: the host's out-of-memory killer, a stop from outside), whose product
worker was killed (`signal: SIGKILL`), whose op child exited before it reported, or
whose model call the run's stop cancelled. Only an item with no verdict qualifies (an
error, or "no answer" because a step's answer is missing). An item the Task graded is
always its result. A model timeout, a wrong or garbled answer, an output limit, a
product's own failure and any other signal (SIGABRT from a runtime out of heap,
SIGSEGV) are the candidate's failures, as before. A wire failure is only ever called
one when the session's last cause is the wire's. The model's streamed reasoning (which
may say "429") never decides it.

- **In-run retries.** A train evaluation, a val or test rollout or a fresh-evidence
  re-score with such an item, or whose run failed outside any item for one of these
  reasons, is tried again inside the run after 2 minutes, then after 5 more
  (`INTERRUPTED_RETRY_WAITS_S`). There is no wall-clock cap: each attempt has the run's
  usual limits. Each attempt is journaled as `evaluation_interrupted` (attempt, outcome,
  causes, how many items died) and shown. Before an attempt runs again, the earlier
  attempt's folder is moved to the run's archive.
- **The stop.** Still interrupted after its retries, the evaluation stops the run with
  exit status **75** (`EX_TEMPFAIL`, `EXIT_INTERRUPTED`) and `"resumable": true` in the
  error JSON. Exit 2 means a refused configuration. Nothing of the evaluation is
  recorded: no score, records, val occasion, re-score or rollouts. What `refactory
  optimize ... --resume` does then depends on what stopped:
  - **A train evaluation:** the candidate stays unevaluated and its epoch open, so the
    resume evaluates it again from the start and gates it as any other.
  - **A val or test rollout:** the candidate's train score stands. The interrupted
    rollout is no val or test score, and the resume rolls it out again in a fresh
    occasion.
  - **A fresh-evidence re-score:** the parent keeps its earlier records. The resume
    tries the re-score again only while that epoch's children are still unevaluated
    (a known gap, listed as a follow-up).
- **The cap.** Each stop counts for that candidate and part (a re-score counts per
  epoch), from the journal, so a resume keeps the count. An in-run retry is not a stop.
  The run stops on the first two. On the third (`INTERRUPTION_CAP`), the evaluation is
  recorded as failed, with the error "`<part>` evaluation interrupted 3 times; recorded
  as failed", and the run goes on. An evaluation that dies every time therefore cannot
  hold a run in a stop-and-resume loop.
- **Receipts are kept.** When an unevaluated candidate's train evaluation or an epoch's
  re-score runs again, in a retry or after a resume, what the earlier attempt left (its
  per-item passes and receipts) is moved to `.refactory/archive/<UTC time>/runs/<id>/...`
  inside the run (`evaluation_archived` in the journal), never deleted.
  - A train attempt's archive leaves the candidate's `occasions/` in place.
  - A val or test rollout retried in the run is archived from its own occasion folder.
    After a resume it runs in a fresh occasion, and the interrupted occasion stays
    where it was.
  - A re-score's folder (`occasions/train_epoch_<n>`) is archived whole.
- **Seed results.** A `--seed-results` part with such an item is a miss: it is
  measured instead.
- **Runtimes.** The item records come from the same code on both runtimes, and a model
  call fails with the same text in the spine's worker as in the walker. Known gap: when
  the spine's own worker or op process is killed and leaves no stderr, the spine records
  only `exited with code null`, which names no signal. Such an item is still counted as
  the candidate's failure on the spine, where the walker counts it as interrupted.
- **Out of scope.** An interrupted evaluation runs again from its start. Resuming inside
  forks, loops and per-item passes is separate work.

## A harness incident is rerun, then left out of the score

An item whose grader or sandbox failed (`model.HarnessIncident`, raised by a Task's `setup`
or `verify` or an op; `items.harness_incident`: `error_kind` `harness_incident`, or no
answer because a step it went without hit one) has no outcome of the candidate's, and is
never its wrong answer. A session still writing at the 4 h backstop
(`model.HarnessBackstop`, `error_kind` `backstop`) is not one: the model kept writing, so it
is the candidate's failure, scored 0, not rerun and a target for the optimizer, like
running out of output. After the trial, the
loop runs each such item again, alone, on the same candidate, part and rollout seed, in
`<trial>/incident_reruns/<n>`, up to `INCIDENT_RERUNS` (2, as many as an interrupted
evaluation's in-run retries) times (`Loop._settle_incidents`). A rerun's record takes the
item's place in the records and in `item_scores`, so an item a rerun answers is scored as
any item. One still an incident after them keeps its record with `score: null` and
`not_scored: "harness_incident"`, and leaves `item_scores`; the mode's `score()` is run
again on those facts, so the item is in neither numerator nor denominator, on every mode,
strategy and runtime (every train, re-score, memory, val, test and holdout rollout goes
through `_measure`). A trial whose every item is one fails ("every item was a harness
incident"). A trial that did not finish is left as it is.

It is said wherever a score is: the journal and progress line (`harness_incident`: rerun,
recovered, or NOT SCORED), `report.json` `harness_incidents` (each evaluation's items,
those recovered and those not scored) and a line in `report.md`, and the request's "Item
results" ("N item(s) (...) had a harness incident and are not scored"; listed once, read
as no failure, as a harness timeout below). The seed cache does not replay an evaluation
with one. Each rerun item is a rollout (none past `max_rollouts`), and its tokens and cost
are its trial's. A mode with no `item_scores` fact keeps its incidents in its score, and
the run warns once (`harness_incident_kept`); the request says each such item once as a
harness incident the mode keeps, never as a harness timeout. A rerun never takes the run
past `max_rollouts`, the evaluation's own items counted first. The SkillOpt port's
analysts and slow-update comparison leave an unscored item out, as the request does.

**Every comparison between candidates uses the same items.** When an incident left an
item out of any candidate's rollout, `Loop.shared_scores` puts them all on the items every
one was scored on in every repeat (with repeats, the mean of each repeat's mean): the val
gate's bar and its ranking of a round's siblings (`ValidationGate.judge`, `judge_round`),
the best (`offer_best`), every parent pick that ranks by val (`Loop._val_scores`: the
policies, `_fittest`, the merge's two parents, the tree's leader), SkillOpt's patience
count, and the post-training test deltas (`FinalEvaluation`: `best_test_delta` and
`final_test_delta` are then the shared-item deltas, with `<delta>_raw` and
`<delta>_left_out` beside them). Each such comparison is logged. When
the scores cannot be put on the same items (a score that is not its items' mean, a
missing rollout), they compare as they are, with a warning. SkillOpt's early stop at a
perfect val score needs every val item scored.

**Which line classifies an error.** An item's error crosses a process as text; only its
first line is written by the harness (the walker's `<node>: <Kind>: ...`, the spine's
`<node>: <Kind>: ...` from the worker's own error line, `worker: ...`). `items.error_kind`
reads a harness incident, the backstop, the completion timeout, the declared timeout and
their retries-spent forms from that line only (`items.first_line`), so a model's reply
quoted further down never classifies an item. A harness incident's line must also name
a `model.HarnessIncident` class (`model.HARNESS_INCIDENT_CLASSES`) as its type, so an op's
`ValueError` quoting a reply, or a code node's own exception (`SnippetError: the code
raised ...`), is never one, whatever its message says. The spine takes that line from the line its
worker writes after `--- refactory worker error ---`, last in its stderr, never from a
`worker:` line a quoted reply could hold (`workflow-spine` `nodeErrorLine`). A line no
harness marker gave -- a command's own stderr, the last `worker:` line of a worker that
died before its marker -- comes back as `unmarked: ...` (`items.UNMARKED`) and classifies
nothing: no harness incident, no timeout.

## Train minibatches (`train_minibatch: N`)

By default every candidate is scored on the whole train part. With
`train_minibatch: N` and a train part of more than N items, each epoch samples N train
ids with SkillOpt's per-epoch seed (`train_batch_seed`). It needs the gate (val items):
without the gate the winner and the parents are picked by train scores, which would
then come from different samples, so the run is refused before anything is rolled
out.

- **One sample per epoch.** Every candidate scored in that epoch uses the same sample,
  so candidates in a round are comparable. The sample changes from epoch to epoch, and
  each epoch's ids are journaled (`train_minibatch`).
- **The evidence is that minibatch.** When the candidate the optimizer edits was scored
  in an earlier epoch, it is scored again on this epoch's minibatch (the gate's fresh
  evidence, above, on the minibatch), so the proposal
  evidence is that minibatch, as SkillOpt rolls out its current candidate on each
  step's batch. Its score is left alone; only the records the optimizer reads change.
  This re-score is an evaluation like any other: it counts toward the evaluation,
  rollout, time and token budgets, and it is journaled (`rescore`).
- **Resume.** A resumed run samples the same ids. Resuming with a different N is
  refused.
- **Unaffected.** Val and test are not sampled.

`0`, or a train part of N items or fewer, scores the whole train part as before.

## Compound proposals (up to 4 changes)

A proposal may carry an ordered list of edits, `{"edits": [...]}`, instead of one
`edit`. They are applied together to the parent as one candidate, which is evaluated
and gated once, so a fix that needs coordinated changes (several steps' prompts that
must agree, or a new node and the knob that feeds it) is judged as one idea rather than
as a chain of single edits each judged alone. SkillOpt's round patches change several
sections at once; this is the default loop's equivalent.

- **Checks.** Every edit's shape, op and permission are checked first; then each edit
  is prechecked and applied in order, to the state the ones before it left (a
  `set_knob` on `<id>__system_prompt` therefore goes after the edit that adds node
  `<id>`). The combined state is then held to every state rule once: frozen knobs, tool
  policy, protected nodes, the validator, lowering, no-op and duplicate (on the combined
  state, so the same point reached in another order is a duplicate). A `set_knob` that
  gives a knob the value it already holds is dropped, and said (see "Wiring blocks,
  repair and checks before scoring" below). Any other edit the result does not depend
  on -- one that changes nothing, or that a later edit overwrites or undoes -- is refused
  `E-noop` with its index. A refusal about one edit names it,
  `[edit k of n: op]`, after the rule's code; one about the combined state names none. A
  list that makes more changes than the cap is refused `E-too-many-edits`, saying how
  many changes and edits it makes and how they are counted.
- **Cap.** 4 changes per proposal, SkillOpt's edit budget (`MAX_EDITS_PER_PROPOSAL`, a
  constant, not a run setting), counted by logical change (`optim/edit_count.py`): a
  structural edit and the edits that only connect it count as ONE change -- the new (or
  removed) step's own prompt and settings (an `add_knob`/`set_knob`/`remove_knob` of a
  knob it ALONE binds or reads; a knob another step binds or reads too counts on its
  own), its DIRECT neighbours' prompt lines that refer to it (a
  `set_knob` of a knob a step one hop away binds or reads -- reading what it writes,
  writing what it reads, or on an edge with it, in the graph the structural edit itself
  leaves -- whose every changed line names the
  step or a file or fact it writes), a `set_knob` of any step that, in the proposal's
  final graph, reads what the new step writes or produces (a file it reads, a `{{fact}}`
  in its prompt or in a text knob it fills, as S4's `decide_prompt` fills `decide_task`)
  -- the tuning that makes an existing step use the new one, whatever its lines say --
  and edges between it and those neighbours. Every other edit counts as one more (a
  text tune of a step that does not read the new step is its own change), and two
  structural edits are two changes. The readers' tuning folds only into an edit that
  adds steps (a reorder or rewire folds none), and only for a knob that every step
  binding it reads the new steps or is new (a shared style or token setting counts on
  its own). Only one-hop neighbours and the new step's readers qualify, so one change cannot sprawl over the pipeline. However they count, a proposal
  carries at most 12 edits (`MAX_RAW_EDITS_PER_PROPOSAL`, three times the cap), a guard
  against runaway bundles. A limit of one (a caller's `max_edits=1`) still means single
  edits. The request's counting rule (`COUNTING_RULE`) gives the example of a new branch
  and the tuning of the step that reads it counting as one change.
- **Counts per candidate.** Each candidate's proposal record (journal `proposal`,
  report.json `proposal_outcomes`) carries `edit_count`: its changes (`logical`), raw
  edits (`raw`), structural and knob edits, and the knob text characters it changed
  (the lines added and removed); report.md's "Proposal versus outcome" shows them.
- **Who emits lists.** The `autoresearch` request says it may bundle up to 4 changes
  when a fix needs coordinated changes, and how they are counted, with a JSON example.
  When it
  asks for one proposal (one candidate per epoch), it asks that the proposal's edits
  cover every step the diagnosis names on the failure path, since an idea left for a
  separate proposal is never run; when it asks for several, separate ideas go in
  separate proposals. The random
  and population optimizers emit single edits. A proposal with one `edit` works as
  before.
- **Reading an answer.** A proposal whose edit sits at its own top level
  (`{"op": "split", ..., "rationale": ...}`) is read as that edit, keeping only the
  fields its op takes (a proposal-level `id` or `diagnosis` is dropped); an answer with
  no `proposals` list is read the same way when it is one proposal (`proposal`, an
  `edit`/`edits`, or a bare edit at its top level). An entry that still yields no edit,
  or an answer with nothing to read, is refused `E-proposal-shape` with the reason: it
  is counted with the epoch's refusals (and in the refusal pressure that can add an
  attempt) and shown under "Why your last proposals were refused" in the retry and the
  next request, never dropped. An empty `proposals` list proposes nothing. An answer
  whose outermost object is not valid JSON (a list left open, a reply cut off) is read
  as nothing: no object nested in it (one edit of one proposal) is taken for the
  answer. The reply is read by its own braces first (so a code fence inside a proposed
  prompt cannot cut it), the last top-level object with a `proposals` LIST being the
  answer (an object whose `proposals` is not a list, or an example `proposal`, is not);
  after a broken answer, a fenced object is read only when it is a whole answer (a
  fenced example edit before a cut-off answer is not the answer). Only when no object
  with a `proposals` list parses anywhere in the reply is it read as a top-level array
  of objects (`[{"...": ...}, ...]`, bare or fenced, a bracket then a brace then a key):
  its LAST such list (a draft list before a final one is a draft), every entry; a list
  holding anything else, or left open, is refused whole, and so is a reply with a JSON
  object after its last list (which is the answer is unclear). An object inside or after
  such a list is never read alone as the answer. Brackets in prose (`[{op, knob}]`) and
  an example list before an answer are not such a list. Each proposal the request asked for is refused `E-proposal-shape`, saying
  where the JSON broke, so the round asks again within its attempts and the refusals
  are counted.
- **Records.** The candidate's `edits` hold its lineage's edits in order;
  `Candidate.step_edits` says how many its own proposal added and `own_edits()` returns
  them. The proposal record, the journal (`candidate` with `step_edits`, `proposal`),
  "What the last edit changed" and "Your earlier reasoning" list every edit, its op and
  what it names whole. Wherever past edits are shown, the wiring of the edit and of each
  node it carries (ids, kind, reads, writes, produces, call, evaluator, gate fields, ...;
  `EDIT_WIRING_FIELDS`) is never cut; only free text (prompts, code, knob values, and
  anything under a `value`, `patch`, `config` or `spec`) is shortened, with
  "… (N more chars)", or "… (N chars)" alone when a text's share is tiny. The texts
  share a fixed budget: 400 characters per field of an edit in those two sections
  (`EDIT_FIELD_CHARS`; 300 in the reasoning entries), short texts whole and long ones
  cut evenly, never more than the budget in all. "Recent results" and "What this run
  has already tried" show each candidate's lineage of edits compactly: a text
  `set_knob` as old -> new length and a line diff against the value it replaced (the
  previous edit to that knob, else the seed's value), lines joined with ` ⏎ `; a patch's
  ops; a structural edit with its wiring whole and its texts sharing 600 characters
  (`HISTORY_EDIT_CHARS`), at most 200 each; a diff, value or patch at most 600
  characters, with "... (N more chars)" when cut. A refused list is recorded as
  `{"edits": [...]}`. The loop-as-a-graph path (`write_pending`/`read_pending`) carries
  `step_edits` and the edit reports.
- **Attribution.** The per-knob attribution credits knob values by state: every knob's
  value in a compound candidate is credited with that candidate's score (and its gate
  decision), so each knob a bundle changed gets the credit, shared with the others.

## Grader-derived data stays on the grader side (V17)

No node outside the grader side may consume grader-derived data. The rule is generic: it
names no fact, file, Task or benchmark. The validator computes a provenance set from the
graph and the declarations (`nn.validate.grader_derived`):

- what each data node publishes after its pass (its `produces`: the pass's graded
  records, under whatever name), never the per-item input its pass reads;
- the files the runtime's grading writes (`items.GRADER_FILES`: the run's facts, each
  finished item's record and marker, the collected records);
- what a Task declares its grader leaves where nodes could find it
  (`Task.grader_outputs`);
- everything a node the mode declares as grading writes or produces
  (`Mode.grader_nodes()`);
- and, to a fixpoint, everything any node that consumes one of these writes or produces:
  a grade copied through an op, a file or a fact is still the grade.

A node consumes what its prompts read when rendered -- every `{{name}}` slot and the
name every `{% if %}`/`{% elif %}` condition tests (bare `name`, `name == '...'`,
`name != '...'`: a condition tells the agent something about the value without printing
it), in its prompts and in knob-bound fields -- its `feedback_keys`, its reads and its
required_reads, and its `inputs` (the facts a code node or a verdict gate takes in). The
grader side is the data nodes, the mode's protected nodes and its grader nodes; any
other agent, op or gate consuming grader-derived data is refused `V17`, on every
candidate and every shipped or created mode (`registry`, the creation sandbox). The rule
runs in Python before anything is lowered: the spine only runs states that already
passed it, so it needs no copy of the rule.

Grader status follows a node's id, so the grader nodes are protected for edits as the
protected nodes are (`Mode.edit_protected()`: no edit may remove, rewire or replace them,
`E-protected`), and every knob a protected or grader node reads or binds holds: an edit
that sets or removes one is refused `E-frozen`, naming the node. Otherwise a search
could rebuild a grader node under its id, or rewrite a protected agent's prompt to copy
answers into what is scored. (Freezing those knobs breaks no shipped mode: LiveMath's
protected nodes read only knobs that are frozen already.)

Routing on the grade is allowed: a protected or grader gate may send a run back (a
reloop on a failed check). That is control flow the mode's author wrote, not data a
search-written node reads; the nodes after the gate learn only which branch ran.

V17 covers what the graph declares, nothing more. What the graph does not declare, the rule cannot see. An agent with tools can read any
file in its working directory, the runtime's grading files included (`items.GRADER_FILES`;
the runtime does not hide them from it, since modes such as `build` run tool-enabled
agents inside a pass that need the working directory as it is); an agent an edit adds runs without
tools, or with tools sealed (see "New agents run without tools, or sealed" below), so
tools that can read the working directory are only on agents the mode's author gave them,
and those are trusted as the author's. An author's op may read facts it does not
declare; it is the mode's own code. A code node an edit adds is not: its code gets only
its declared reads and `inputs`, sandboxed (see "Code nodes" below), so V17 sees
everything it takes in. (Authored ops reading undeclared facts or files remain a known
gap of V17, filed as a follow-up.)

## What the optimizer sees, and what it said

`ProposalContext.render()` is the request every model optimizer reads. Besides the
counts and the error-cause and wrong-answer tables for the candidate being edited, it
shows **every** train item of that candidate in full, in every proposal request: all
failures and all successes, never a sample. Each item shows its input (the item metadata's `question`,
or `problem`, `task_description`, `instruction`, `input` or `prompt`, else the first
step's prompt) and its `choices`. Then it shows each step's output from the record's
`exchanges`, in the order the pass ran them (a fork's branches in branch order), then
the expected answer (`label` and `label_text`), the prediction and the grader's reason.
A record also keeps, under `steps` and in run order, each op visit of the item's pass
(the facts it returned and the declared files it wrote: a 600-character preview, a
digest and whether all of it was empty) and each code-gate visit (its verdict and
reason); `exchanges` stays one entry per model call. Both runtimes record them (the
spine through its runner, the walker in memory).

A failing item's heading, and a passing item's when it failed at least once in the run (a
flaky pass), ends with its **history** in the run, for the proposer and the analysts alike:
`history: solved k/n in g graphs`, with `, flaky` when its outcome flipped
at least twice in scoring order or one graph both solved and failed it. It counts every
train run's record of the item (each repeat once, re-scores included), from the journal's
`train_records`, so a resume rebuilds it; smoke and memory runs, val, harness incidents
and harness timeouts are left out. An item with no run but the one shown, or a pass that
never failed, says nothing. When not every item is shown whole, the table of every item has a
`history` column (`(below)` for an item shown in full). It is information only: which
items are shown, picked or analysed does not change.

- **Order: the pipeline first, the reference last.** The request leads with what the
  optimizer may change: after the score line and what the score measures, "The pipeline
  you may edit" (one line saying the structure and each step's settings are levers of
  the same standing, or that the run permits settings only; then the pipeline view).
  Then what this run has tried and how it did, what the analysts found, "Each step's
  settings" (every knob with its exact current value, which a patch quotes: a text with
  a line break or a `|`, which a table cell cannot show as it is, is listed there by
  reference and shown whole in a fence after the table), the author's guidance, and the
  items. Last, one reference says each thing an edit is written from once: "The
  operations you may use" (the written-out operations, then the structural operators),
  "How nodes compose", what each node has before it runs, each node in full with the
  node schema, and "The rules the validator checks", introduced neutrally: a proposal
  that breaks one comes back with the rule's code and reason, to be fixed in a later
  answer, at the cost of the answer only. All of this is the
  shared request (`ProposalContext.render`), so every outer loop that asks the model
  proposer gets it: the default loop (alone, in a portfolio or under a parent picker),
  `best_of_n`, `reflective`, `reflective_sampler`, `adaptive_meta`, `tree_search`,
  `staged_curriculum`, `research_then_optimize` and `autoscientists`. The SkillOpt
  package strategy writes its own text-only requests and is unchanged.
- **Answer rules.** Built from the run's edit catalogue and the node schema, with
  placeholders only. When the run permits a structural op, the rules show a structural
  example (an op that puts a new node after an existing step, its `node` built from the
  schema's required fields) beside the parameter-move example, and the bundling example
  shows two prompt knobs first and then that node together with its own
  `<new step id>__system_prompt` knob, so neither kind leads; a run that permits
  parameter moves only sees no structural example. A text parameter such as a prompt is
  changed by a patch by default, as SkillOpt's patch mode edits its skill only by local
  append, insert, replace and delete patches: the rules say to patch the parts the
  evidence says to change and keep the rest, and the bundling example patches its two
  prompt knobs. A whole new `value` stays available, for a setting that is not text, a
  new step's own prompt, or a prompt that has to be replaced outright. The rules ask for
  each change to be grounded in the evidence, kind-neutrally: a setting, a prompt or a
  structural change, whose effect the optimizer can state -- the failure it addresses
  (the step where it starts), how it changes what a step sees or how the work is done,
  and a checkable prediction -- the kind chosen by the diagnosed cause, neither kind the
  safer default. Nothing asks for structure for its own sake. A new node is written from
  the node schema; the mode's blocks, when it declares any, may be used verbatim, and a
  mode with none says so ("New nodes").
  The template carries no task or domain vocabulary (`test_proposal_presentation`).
- **What the score measures.** Said from the run's settings (`objective_text`), under
  the request's first line and in every analyst, merge and memory call. The score is the
  task's own score and nothing else; the loop adds no cost term, so inference cost,
  latency and the number of steps or model calls are not part of the score unless the
  task's own score measures them. When the score is the items' mean, the "Evidence from
  the traces" table leaves out its `cost` row (seconds and inner model calls per
  candidate), which gradient.json, the journal and the report keep. Under the validation
  gate it says how the gate decides (the analyst, merge and memory calls carry no gate
  note of their own): on the task's validation score, keeping a candidate only when it
  beats the current one; a train score only breaks a tie between candidates that beat the
  current one by the same validation score, and a tie with the current candidate is
  rejected. Under `checkpoint` it says instead that each round's change is applied unless
  its train run fails (of several, the one with the highest train score), and that the
  validation score only picks the winner and when the run stops; the results' gate note
  says what `current`, `kept` and `not applied` mean, "Every change so far" says its
  `gate` column is whether a change was applied, and "Your earlier reasoning" shows the
  latest not-applied candidate where it would show the latest rejected one. Nothing
  val-derived reaches the proposer, the analysts, the memory pass or the step review:
  the request's first line gives the current candidate's train score (not the best
  checkpoint's), and "Recent results" lists the current candidate and the newest
  checkpoints, never the val ranking. The proposal request (not the analyst, merge or
  memory calls) adds the run's **compute policy**: cost is not a reason for or against a
  change (and, when the score is the items' mean, per-item cost is reported separately).
  Nothing steers toward any kind of change. The validation gate's rule is said here once;
  the results' gate note points to it.

- **Order.** Items answered wrong come first, then those that failed with an error
  (with their error, whether or not any step ran; they are in the cause table too),
  then those that passed, each group by id. With repeats each item is shown once, from
  its first repeat.
- **Full detail, one call's budget.** Items are shown whole, every step output
  unclipped. One call's evidence budget is 120000 characters (`TRAJECTORY_BUDGET`;
  the context's `evidence_budget`). When every item fits, they all go inline into the
  one proposal call.
- **Readers, when they do not fit.** The items are split into as few balanced groups
  of whole items as fit the budget, in the same order, each item in exactly one group.
  The `autoresearch` optimizer sends each group to a reader call: the same model and
  route, prompt in and JSON out, no edits. A reader returns failure and success
  patterns, each with its item ids, short verbatim quotes and the step it implicates.
  Reader calls run concurrently (`READER_CONCURRENCY`, 4) and are recorded in
  `optimizer_trace.jsonl` with `kind: "reader"`. Their findings are kept in
  `<run root>/reader_findings/`, keyed by the group's whole text (the edited
  candidate's records for exactly those items), so a retry after a refusal and a
  resumed run reuse them instead of paying again.
- **No tools.** Every optimizer call, the proposal and each reader, is made with
  `tool_policy="none"`: prompt in, JSON out, no tools in a working directory beside
  the run's records. This is the same mechanism SkillOpt's calls use; the run's own
  client keeps its tools, and a token-limited run's budget guard stays in place. Only
  the `dsh` and `claude_code` backends can run a call without tools, so a run whose
  optimizer role is routed elsewhere (`codex`, `openshell` — experimental: not yet measured in our release testing) is refused at launch,
  before anything runs. The message says how to route the role, for example
  `role_routes`: `{"optimizer": {"worker_backend": "claude_code"}}`. It never runs
  the optimizer with tools.
- **What the proposal call then gets.** The readers' findings, verbatim but bounded:
  at most 12 patterns per reader, each pattern's text at most 400 characters, at most 3
  quotes of at most 240 characters and 40 item ids, and the whole findings block at
  most 40% of the budget (`READER_*`). Then a
  table of every item: outcome, expected, predicted, the grader's reason, the error.
  Then items in full: first the items the
  readers cited, one per pattern in turn (failure patterns first), so every pattern has
  an item in full before any has a second; then failures and passes alternating. These
  are chosen by rule, not size, as long as the whole request fits the optimizer
  model's context. The proposal request has a room of 400000 characters
  (`PROPOSAL_ROOM`, the analysts' `ANALYST_ROOM`: Opus 4.6's 200k tokens less Claude
  Code's system prompt and the reply), the system prompt and closing line included.
  A request that would pass it is made again with only the items' texts giving way,
  whatever their sizes: the items in full have what the rest of the request leaves,
  made again from what each render took, so no more is cut than does not fit. The
  items in full are taken failure, success, failure, ... in rank order until the next
  would pass their room, and the rest are named by id under "Some items in full"; each is
  still in the table. The first is no longer kept whatever its size: when it alone
  passes the room, its longest texts are cut to the longest one length at which it
  fits (head and tail, "[… N chars omitted]", each cut in `omissions`), its shorter
  texts whole, and the section says so; when it does not fit even with every text cut
  to `SHOWN_TEXT_FLOOR` (200 characters) it is named with the rest. Cutting keeps more
  than naming: every step, what it saw and the opening and close of each text, where
  a name keeps only the table's row. The readers' groups and their findings keep their own budgets, and nothing
  else is cut. A proposal the provider still refuses as too long is asked once more at
  half its length, the analysts' retry, which these cuts always make shorter; the trace
  marks it `context_retry`. HoVer's 150 train items (about 12k characters each) once
  gave 46 items in full, about 590k characters, and every proposal failed "Prompt is
  too long". SpreadsheetBench (`OL-s42`, `OL-s44`) failed the same way from epoch 2,
  at 1.0-2.0M characters: one item of 30 turns was 1.2M characters under "What the last
  edit changed" and another 462k under "Some items in full", each kept whatever its
  size, and the retry at half length made the same request.
  A reader call that fails is noted, with its items, and the proposal
  goes ahead with the findings it has. An optimizer that calls no reader gets the
  table and the items in full.
- **Clipping.** Only an item longer than the whole budget on its own is clipped, head
  and tail, with a note.
- **Size.** For `livemath/skill_graph` with 35 LiveMath-sized train items (about 528k
  characters in full): 5 reader calls of 7 items (about 106.5k characters each), then
  one proposal call of about 135k characters (about 34k tokens): the trajectory section
  is about 105k and the pipeline with its node specs about 18k. That is 6 calls.

"Evidence from the traces" shows the gradient without the noise. Its first row,
"structural changes", says in plain words what the run has done with structure: how many
candidates made a structural change and how many did not, how many structural proposals
the validator refused, the operations used, and, when none was tried, "No structural
change has been tried in this run yet" (a fact about the run, not a judgement of
structure; `structural_yield` stays in gradient.json and the report). Before the loop's
first gradient (a strategy's first request) the row is counted from the evaluated
candidates the request lists, when that list is whole. The leaderboard copy
is already "Recent results". Per-trial worker receipts and run-directory paths
(`measurements`, `workers`, `workdir`, `trials`) are left out wherever they appear.
Long keys and texts, such as a text knob's value in `knob_attribution`, are shown by
their head and length. A `measurement_summary` gives the trial runs, failures,
timeouts and the top failure causes instead.
- **Train only.** The records are the edited candidate's train records (the loop
  never hands val or test records to an optimizer).

The pipeline section also shows each node of the edited graph **in full**, as a node
object that `add_node`, `insert_after`, `insert_before`, `wrap`, `split` and `loop` take.
A model copies one, gives it a new id, changes its prompt, reads, writes, produces or
knobs, and uses it verbatim.

- **Bound fields.** A field bound to a knob shows the knob's current value, since the
  stored field is not what runs, and says to edit the knob instead. The copies leave out
  `field_bindings` and the bound knobs.
- **Clipping.** Long texts keep their head and tail within 1200 characters
  (`NODE_SPEC_TEXT_CHARS`). A clipped text must not be copied, and the prompt says so.
- **Size.** The section, nodes and schemas together, fits 30000 characters
  (`NODE_SPEC_SECTION_CHARS`). First the texts shrink, then nodes are left out, last
  first, and named.

The edit layer enforces the same for every edit that adds a node (`add_node`,
`insert_after`, `insert_before`, `wrap`, `split`, `loop`):

- **No shared knobs.** A new node may not bind a knob another node binds or reads
  (`E-binding`), so a copy cannot silently run the original's prompt.
- **Own prompt knobs.** A new agent node gets its own `<id>__system_prompt` knob holding
  its `system_prompt_template`, as a mode's agent nodes get one when it is built, and its
  own `<id>__task` knob holding its `prompt_template`, so a later round can `set_knob`
  either.
- **Split replaces.** `split` replaces an agent or op with two new steps: the first takes
  its in-edges (and the start, or a pass's entry), the second its out-edge (and a pass's
  exit), and the step goes with its own knobs. It is refused for a gate, fork, join or
  data node, a fork branch or join source, and when it would leave a knob read by
  nothing.
- **Where `{{fact}}` is filled in (V20).** An agent cannot read a file: a file's text
  becomes a fact through a code op that reads it and `produces` the fact, or when the
  agent writing it declares `produces`. A `{{fact}}` is filled in an agent's
  `prompt_template` and `system_prompt_template` (its `<id>__task` and
  `<id>__system_prompt` knobs) and in a knob an op marked `nn.fills_facts` reads, as
  LiveMath's skill graph marks the ops that read its `<step>_task` knobs; there a slot is
  one of the op's inputs (V15, V17). A slot an edit leaves in any other knob would reach
  its reader as written, so it is refused -- whether the edit added the slot or removed
  or rewired the step that filled it. It is judged by node, knob and slot against the
  parent: a slot the parent already left unfilled at the same node and knob (a design
  brief asking for a `{{name}}` renderer) is the author's or the user's text and is
  left be. Seeds and knobs a person sets (`--knob`) are not judged by V20; a test holds
  every shipped mode's seed to having no unfilled slot.
  The request names the knobs such ops read.
- **Lost writes (V19).** A no-tools agent or code op that sets no fact, whose every file
  a no-tools agent writes again on every path before any node reads or may read it (a
  Python op or gate, an agent with tools, a data pass), is refused.
- **Text checks.** A node text carrying the clip marker
  (`[... N characters omitted ...]`), or a `{{` never closed by `}}`, is refused
  (`E-node-text`). JSON braces in a prompt are fine.
- **Removing a node.** A removed node takes its own knobs with it: the ones it binds
  that carry its id (`<id>__...`) and no other node reads. The state then still passes
  V7, and the same id can be added again. A declared knob that only the removed node
  read stays declared, so the validator refuses the state, and setting a knob no node
  reads is refused before evaluation (`E-knob`).
- **Duplicates.** `duplicate` gives the copy its own knob for every field the original
  binds, declared with the original knob's spec and current value.

After the nodes come the **node schemas**, generated by `refactory_dsh.nn.node_schema`
from the `Node` dataclass and its validator, so they cannot drift:

- **Field table.** Every field with its type, default, the node kinds that take it and
  its one-line meaning (the field's `#:` comment).
- **Per kind.** For each kind (`op`, `agent`, `fork`, `join`, `data`, and `gate` once
  per gate kind `fn`, `user`, `agent`): the fields the validator requires and the ones
  it refuses, found by building nodes, and a minimal valid example. A kind whose
  refusal names no field says "see the validator" instead of breaking the request.

`call` and `evaluator` must name an importable `module:function` (rule V8), so a new op
or fn-gate node can only reuse a callable an existing node already names. In the edit
catalogue, every field that takes a node (`node`, `gate`, and `into` for two) says so.

Two more sections carry what SkillOpt's slow update and carried-forward notes give its
optimizer, at no extra compute (train records only):

- **What the last edit changed.** The latest children of the edited candidate (its last
  batch), or the edited candidate itself when it has none yet, are compared with their
  parent item by item, on the train items both were scored on. It shows how many items
  were fixed (parent wrong, child right) and broken (the reverse), and the largest score
  rises and drops among the rest. Every changed item is named with both scores, each
  side's answer (a long one clipped, its length said) and how its steps moved, from the
  records (`step_facts`): each step whose reply changed, is new, runs more or fewer
  times, or no longer runs at all ("gone"), with its runs on parent and child
  (`solve 1 -> 2 run(s)`), and each gate whose verdicts moved, both said (`check: parent
  proceed; child reloop, reloop (refused: cap of 1 reached), 1 rerun taken`): a refused
  reloop is said where it happened, and the reruns the gate took (its accepted reloops)
  once per gate. A reloop its cap refused is marked on the item's record by both
  runtimes (`items.refused_at_cap`, verdicts read whatever their case, as both route:
  the walker's `_visit_gate`, the spine's node runner from the gate's declared reloop
  verdicts and cap), so it is never read as a rerun. Each changed item is one line
  (`_moved_line`). For each child's first broken and first fixed item, the replies that
  moved follow (`_moved_replies`): each step whose reply changed, is new or is gone, the
  parent's reply and the child's, each at most `EDIT_REPLY_CHARS` (4000) characters, head
  and tail; a reply "Trajectories" or this section already shows is named by where it
  is. It also shows the edit that made the child whole (a `set_knob` as the lines it changed),
  what it built, its prediction checked against the items, and the gate's decision on
  it, and warns that the two were scored in different rounds with different seeds, so
  some changes may be noise. Without a parent (the seed) or without shared items, it
  says so. When some of
  the child's train items failed with an error (the item's run failed, not a wrong
  answer), it counts them by kind and the node that raised them, with the first message
  of each kind (300 characters, `ITEM_ERROR_CHARS`). Both runtimes start a failed node's
  error with the line `<node>: <Kind>: <message>`, which is what is read (the spine
  takes it from the node runner's own account after its failure marker, or from a
  worker's error line, and keeps the node's stderr tail below it, less the runner's
  stderr copy of that account); a fork's
  nested error counts at its innermost node. An errored item the parent also got
  wrong is neither fixed nor broken, so without this a structural child that fails for a
  mechanical reason would look like one that just scored worse.
- **Your earlier reasoning and what happened.** Up to 6 recent candidates: the line
  from the seed to the edited candidate, and the latest rejected children. Each shows
  the rationale and prediction the optimizer gave when proposing it, the round's
  diagnosis (and what that round's answer said it considered, when it did), the gate's
  decision, its train score and its fixed and broken counts against its parent, and its
  train item errors counted the same way. Texts are clipped to 600 characters. Each proposal keeps the diagnosis of the call that
  produced it, and the proposals' own words are journaled, so a resumed run keeps them.
- **What an answer considered.** The answer format has an optional, short
  `considered`: the kinds of change the optimizer weighed for its diagnosis (only the
  kinds the run permits are named) and why it chose its own. It asks for no particular
  kind. When given (a string, a list or an object, kept to 1500 characters) it goes in
  the call's trace line, the proposal's journal record, the round's
  `analysis/generation-<n>.md` and the report's "What the optimizer weighed"; an answer
  without it is read as before.

A proposal refused as a duplicate (`E-duplicate`) is told which candidate it repeats
(its id), so the retry can look it up and move on. This applies with or without the
gate.

Every call the `autoresearch` optimizer makes is appended to
`<run root>/optimizer_trace.jsonl` as it happens. Each line records the epoch, the
generation, the proposal round, the system prompt, the prompt, the reply, how many
proposals were parsed, the diagnosis, what the answer considered, and the error for a
call that failed. A resumed
run appends to the file; a fresh run in the same directory starts it over, as it does
the journal. A trace line that cannot be written (a full disk) is a warning; the
proposals are kept. The other library optimizers call no model; SkillOpt records its own
calls in `skillopt_trace.jsonl`, one line per attempt (`attempt`, from 1): as SkillOpt
does, a failed optimizer call is tried up to 3 times, waiting 1, 2 and 4 s after each
failure, before its fallback; a spent budget, a cancellation or a missing model choice
is never retried. The loop's own analyst, merge, memory and step-review calls are
retried the same way (`AutoresearchOptimizer._complete`): up to 3 attempts, waiting 1,
2 and 4 s after each failed one, any exception from an attempt counting, each attempt
traced with its `attempt`; a spent budget, a cancellation or a missing model choice
stop at once. So is the proposal call (`AutoresearchOptimizer._ask_proposal`), where a
reply with no JSON object at all (empty, or prose only) also counts as a failed attempt;
a reply whose JSON object is broken is an answer, refused and asked again with why
(`E-proposal-shape`), not an attempt retry, and a proposal call whose attempts all fail
ends the round as a failed one, as a failed proposal call did before (it used to have
one attempt, so one transient failure lost the round's proposal). Otherwise a reply is
never retried, however unusable: the analyst, merge, memory and step-review calls parse
what they get, and the proposal call retries only a reply with no JSON at all; a call
refused as longer than
the model's context is not tried again at the same length but once at half of it, and
not at all when the request cannot be made shorter. A retry's wait ends early on a stop
(the client's cancellation scope, or a person's `refactory stop` request, checked every
0.25 s), and the call is not attempted again. A person's stop then ends the search as a
stop at an epoch boundary does: the stop is the run's bound (journaled, with
`stopped_inside_step`), report.md is written, and the open epoch's step -- the memory
pass, or the proposal round, which is not counted as a failed one -- is made again on
resume. In the memory pass, a cancelled client scope or a missing model choice ends the
run with its error, after journaling it as the bound and writing the report; in a
proposal round they are counted as that round's failure, as any failed proposal is. These attempts stack
on the model client's own: a `DshModelClient` completion already makes up to 3 attempts
on a transport failure (`model.DEFAULT_ATTEMPTS`), waiting up to 60 s in all between
them (`RETRY_WINDOW_S`), so one analyst, merge, memory, step-review or proposal call may in the
worst case start 9 model sessions, each up to the client's own timeout, and wait up to
3 x 60 + 1 + 2 + 4 = 187 s between them. A network, DNS or credential-refresh outage
uses none of these attempts, the SkillOpt port's or the loop's: the model client waits it
out inside the attempt (up to 2 hours, `models.md`), and the SkillOpt port's trace line
lists the outages an attempt waited out as `network_waits`. The bound is waited once, not
once per attempt: after a call has waited the whole 2 hours, an outage met by the next
call (that call's next attempt included) fails at once until some call gets through. So
the worst case of one optimizer call in an outage that never ends is about 2 hours plus
the attempts' own waits (1 + 2 + 4 s), not 3 x 2 hours.

### One call per candidate slot (`batch_size` above 1 with a model proposer)

A round with `--batch-size` *N* > 1 and a model proposer (not the random sampler)
makes *N* sequential proposal calls, each asking for exactly 1 update.  With a parent
picker, each call gets its own picker-chosen parent and per-parent context (pipeline
view, knobs, trajectories), so within one round the search explores *N* different niches.
Without a picker, every call edits the same parent.

Each call after the first receives a "Proposals already made in this round" section
listing the earlier proposals of the round (each: its parent, edits, and rationale),
so the model does not duplicate them.

Expensive per-round work runs once and is shared across the *N* calls:
- The analysts (when `analysts` is on): run on the first slot's parent and shared.
- The memory pass: run once before the round.
- The run ledger: computed once.

If a call yields no accepted candidate after its repair, the slot stays empty; the
round continues to the next slot.

The strategies that deliberately ask one call for *N* proposals keep the single call:
`best_of_n` and `autoscientists` (through `_sample_from_optimizer`, which signals this
via `strategy_decision["samples"]`).  The `portfolio` round's one-per-edit-level
behaviour is preserved: each slot is told which level to propose.

### Drafts and ranking (`proposal_drafts`, `proposal_ranker`)

The loop separates *producing* drafts from *choosing* among them.

**Drafts source.** `Optimizer.propose_drafts(ctx, k, n, parents) -> DraftSet` produces
K draft proposals.  *k* is the number of drafts requested; *n* is the batch size the
loop wants (how many proposals to install).  The base default calls
`self.propose(ctx, max(k, n), parents)` and wraps each proposal as an unranked draft.
`AutoresearchOptimizer` overrides it: one model call writes K drafts with critiques and
a self-ranking; the `propose()` return values are the chosen entries (identity preserved),
and extra parsed drafts are appended for ranking context.  `PickedParent` forwards to
its proposer.

**Ranking step.** `rank_drafts(run, ctx, drafts, n)` in the loop delegates to the
configured `DraftRanker` (`optim.ranking`).  The ranker receives the round's
`ProposalContext`, so a future judge sees the same evidence the proposer saw.  It
returns the `DraftSet` with ranks filled, `chosen` set, and `mode` = the ranker's
name.

**Config.** `proposal_drafts: K` (1–5, default 1) sets how many drafts the proposer
writes.  `proposal_ranker` (default `"self"`) names the ranker, resolved like
`parent_picker`: built-in names plus `Package.rankers`.  With K = 1 the plain
`optimizer.propose` path runs and the ranker is not called; a non-default ranker with
K = 1 logs a warning.

**Built-in ranker: `SelfRanker` ("self").**  Uses the proposer's marked choice if it
set `chosen`; otherwise by the ranks the drafts carry; otherwise source order.

**Built-in ranker: `JudgeRanker` ("judge").**  A separate judge compares the drafts two
at a time against a rubric, through [the pairwise judge](#the-pairwise-judge), and the
best by win share are chosen. It runs on the optimizer's route, the one the run's budget
meters, as role and node `judge`, so `role_routes: {"judge": {"model": ...}}` gives it a
model of its own; it has no tools. The judge is shown the mode's name and guidance, the
run's best score and each draft's edits, rationale and prediction, never the proposer's
own ranking or critique. Equal win shares keep the proposer's order, so a judge with no
preference leaves its choice; when every comparison fails, the proposer's choice stands
and the ranked `DraftSet` says so in its `warning`. Each call is traced in
`<run>/judge_trace.jsonl`. `proposal_ranker: judge` asks a model, so a run without one
is refused at the start. A package changes the rubric, the repeats or `hidden` by
subclassing `JudgeRanker` under another name and listing it in `Package.rankers`.

**Planned rankers** (not built in this change):
- Consistency ranking: pick the draft most consistent with independently sampled others.
- Minibatch evaluation: run each draft on a small train sample (needs `Run`) and keep
  the best.

**Writing a ranker.** Subclass `DraftRanker` (`optim.ranking`), set `name`, implement
`rank`, and register through `Package.rankers`.  The example below picks the draft
whose proposal has the highest confidence:

```python
from refactory_dsh.optim.ranking import DraftRanker
from refactory_dsh.optim.types import DraftSet

class HighConfidenceRanker(DraftRanker):
    """Pick the draft whose proposal.confidence is highest."""

    name = "high_confidence"

    def rank(self, ctx, drafts, n):
        scored = sorted(
            enumerate(drafts.drafts),
            key=lambda pair: pair[1].proposal.confidence or 0,
            reverse=True,
        )
        chosen = tuple(i for i, _ in scored[:n])
        return DraftSet(
            drafts=drafts.drafts,
            chosen=chosen,
            mode=self.name,
            requested=drafts.requested,
        )
```

Register it in a package so the config can reference it by name:

```python
from refactory_dsh.nn.package import Package

Package(
    name="my_rankers",
    rankers=(HighConfidenceRanker,),
)
```

Then set `proposal_ranker: high_confidence` in the run config.

**Record.** The ranked `DraftSet` is recorded in `optimizer_trace.jsonl` as a following
row with `kind="ranked_drafts"`, and the journal `proposal` record names the ranker
when K > 1.  Drafts are NOT shown to later rounds.

### The pairwise judge

`refactory_dsh/pairwise_judge.py` is the one implementation of a model judging two
candidates against a rubric. The `judge` draft ranker uses it, a Task can score an item
with it ([a scorer that asks a judge](tasks.md#a-scorer-that-asks-a-judge)), and a
strategy calls it for its own selection: `PairwiseJudge(client, rubric, trace=...,
repeats=1, hidden=False, context="").rank({id: text, ...})` returns a `Ranking` with the
order, each candidate's score, each pair's outcome and every call's record.

- **Comparisons.** Every pair (a round robin, in input order), `repeats` times, each
  repeat in both positions: `(a, b)`, then `(b, a)`. The judge answers `A`, `B` or `tie`.
- **Aggregation.** An answer gives the candidate it names 1 point and the other 0; a tie
  gives each 0.5. A repeat counts only when both of its positions answered, so a failed
  call (no reply after the retries, or no readable verdict) never lets a position
  preference decide a pair. A pair's share for `a` is its points over the pair's counted
  votes (above 0.5 prefers `a`, below prefers `b`, 0.5 is a tie). A candidate's score is
  its points over its counted votes across all its pairs (0 to 1, `None` with none); the
  ranking is by score, equal scores in input order. A judge that always names the same
  position therefore scores every candidate 0.5 and changes no order.
- **Accounting.** Each call is `strategy_trace.ask`, the call GEPA's reflection makes: on
  the client it was given, which a run binds to its `RunBudget`, so it is charged in the
  run's ledger like every other call; retried as optimizer calls are; and each attempt is
  a `model_call` line of the caller's `TraceRecorder`, with the call key `[step_type,
  round, pair, call]`. A spent budget, a cancellation or a missing model choice ends the
  ranking at once. The ranking itself is one `decision` line, `<step_type>_ranking`.
- **Routes.** `judge_client(model, part)` gives the judge its route, with no tools: role
  `judge`; node `judge` for train (and when no part is named), node `judge_val` for val
  and test. So `role_routes: {"judge": ...}` picks the judge's model, and `node_routes:
  {"judge_val": ...}` a different one for held-out scoring than for the search's own;
  with neither, the judge runs on the route it was given.
- **A hidden rubric** (`hidden=True`) reaches only the judge's calls: each trace line has
  the rubric replaced by `[hidden rubric, sha256 <digest>]`, the judge is told not to
  quote it, and a `Ranking` records only the rubric's digest (as it always does). The
  judge's reasons are its own words, kept in the records.

### Item traces as files (`traces/`, written, not read)

After every evaluation (a candidate's train evaluation, a re-score, a memory rollout, a
val or test rollout, the holdout audit), on either runtime, each item's whole record is
also written as files under the run root (`refactory_dsh/traces.py`, called from
`Loop._measure`), as SkillOpt keeps `predictions/<task>/conversation.json` per rollout,
with one file per step since a candidate is a multi-step graph:

```
traces/<candidate id>/<part>-<occasion>[-seed<seed>][-eval<n>][-repeat<n>]/<item id>/
  NN-<node>.json   one per model call, in run order: node, prompt and response, whole
  steps.json       the op and code-gate visits, when the item has any
  item.json        the record without its exchanges and steps (the original id in "id"),
                   written last: an item folder with it is complete
```

- **Names.** The occasion is the evaluation folder's name without the part (`epoch_3`
  for a re-score, `0` for the first val rollout, `memory_epoch_2_<key>`), and is left
  out for a candidate's own train evaluation and for the holdout. An item id a file name
  cannot hold as it is (`/`, `:`, `..`) is renamed as pass folders are
  (`items.sanitize_item_id`, with a digest of the original).
- **One folder per recorded evaluation.** `-eval<n>` numbers the second and later
  evaluations the journal records in the same evaluation folder (`score`, `rescore`,
  `rescore_failed`, `memory_rollout`), such as two train rollouts of one candidate at
  one seed (SkillOpt's slow update). The count is taken from the journal's events, live
  and on resume, and nothing new is journaled. An attempt the journal has not recorded
  (an in-run retry, or a resume running an interrupted or budget-stopped evaluation
  again) rewrites its own folder: each file atomically, with the call files it no
  longer has removed. A fresh run in the same directory removes `traces/`, as it starts
  the journal over.
- **Failures.** An item that cannot be written is skipped, the others are written, and
  the evaluation logs one warning line. Text that cannot be encoded (a lone surrogate)
  is written escaped.
- **Leftovers.** A process killed mid-write can leave a hidden `.<name>.*.tmp` file
  beside the file it was writing. A rewritten evaluation that has fewer items than the
  attempt before it leaves that attempt's other item folders in place.
- **Size.** About 44k characters per LiveMath item. Train traces repeat what the
  journal's `train_records` already holds, so a run's train records take about twice
  the disk space.

Nothing reads these files yet: not the loop, the optimizer, the analysts, the memory
pass, the reports or a resume. A test holds that outside `traces.py` no string literal of
the Python package names `traces`, `item.json` or `steps.json` (docstrings aside, and
beyond a listed set of existing prose and a Task's own `item.json`), only the loop
imports the writer, and the TypeScript sources do not name them. They add no journal
event, and the journal stays the run's record. They are there for people and for a
later trace-reading analyst.

### Run-wide feedback: every change so far, the memory note, added-step reviews

Three more request sections (`optim/feedback.py`, `optim/memory.py`) carry what the run has taught so
far, beyond the recent candidates above. Each has a switch (a profile setting, or `0`/`1`
on the command line), none changes how anything is scored, and none reads anything but
the graph, train records and the gate's outcome words: no answer or option is parsed,
and no validation item or score is shown. They hold for every strategy that builds this
request (the default loop, `reflective`, `best_of_n`, `autoscientists`, a parent
picker paired with `autoresearch`); SkillOpt builds its own requests and is unchanged.
The Python walker and the optimizer only; nothing here touches the TypeScript spine.

- **Every change so far** (`run_ledger`, default `1`). Every candidate the run has
  evaluated (under the gate, every one it judged), oldest first: id, round, parent,
  what its own edits did (the change's label: each edit's op, the steps, knobs and
  settings it names such as `step=solve max_iterations=1`, the new steps it carries,
  and the first 60 characters of the text it set -- a new step's instructions, a
  judge's criteria, or a prompt's first changed line against the parent -- within 160
  characters, every edit's op and names first and text heads only as far as they fit,
  so no edit of a multi-edit change goes unnamed; its kind in brackets), its train fixed/broken counts against its parent
  on shared items, the gate's word and its rationale (140 characters). Under the gate the counts compare the candidate's records
  from the round it was evaluated in (not a later re-score of it as the edited
  candidate) with its parent's from that same round, so both share a seed; when the
  parent was not scored in that round the row says `n/a (different seed)` and the
  tally leaves it out. The kind, a label only, comes from the edit ops and the kinds of
  node they add: `prompt/setting` (knob edits only), `added agent step`, `added code
  step` (an op whose code the edit wrote), `split`, `loop/gate`, `parallel`,
  `removal/rewire` (bypass, remove, reorder, edges) or `other`; a proposal that makes
  several is filed under its most specific structure. Results are grouped by the
  change itself (a hash of its full edits; the label is display only, and where two
  changes' labels collide the tally line and the table row say where their texts differ,
  or, when their texts agree, the field that differs), never by kind: two loops whose judges check different things are two
  changes, and the section says a row's result is that change's, not its kind's. A
  tally line comes first for each change tried more than once or only in rows older
  than the table (tried, kept, best train fixed−broken; within 3000 characters, the
  rest counted); a change tried once and listed is said in its row only. The newest
  40 rows (within 9000 characters) are listed; older ones are only in the tally.
- **Optimizer memory** (`lessons`, default `1`). The memory pass's note (below, "The
  memory pass"): the loop's cross-round memory, shown in the request, to every analyst
  and to every merge. The proposer writes no `lessons` any more; the answer format has
  no such field.
- **Did the added steps contribute?** (`step_review`, default `1`). For every step a
  candidate of the last round added (an insert, a split's halves, a fork's branches, a
  loop's gate; not the fork and join themselves), on the train items it shares with its
  parent: the candidate's fixed and broken items, how many items' final answer changed
  (the item record's `prediction`, the answer the grader read, whitespace- and
  case-normalised and not parsed further; reasoning text differs from run to run on
  nearly every item, so it is not what is compared; an item with no recorded answer
  falls back to the last step's output text, counted apart and labelled so), and the
  step's median duration and tokens when its records carry them. These counts follow
  the ledger's same-round rule; without a same-round parent they are `n/a (different
  seed)`. Then one call of the optimizer's model per step that recorded
  text output (at most 8 per request): it reads the step's own system prompt and, on up
  to 4 train items (changed outcomes first), the step's prompt as sent, its output and
  the output of the next recorded step that reads it (through the graph's reads, inputs
  and `{{fact}}` slots, so a sibling fork branch is not taken for it), each text whole
  unless together with the request's frame, instructions and system prompt they pass
  400000 characters (then the longest are cut head and tail to one length, the cut said,
  and when the step's own instructions leave the items less than 2000 characters each
  they are cut too; a call the provider refuses as too long is retried once at half its
  length, never when that request would be no shorter), and answers
  `adds_new_work`, `restates_inputs`, `contradicts_inputs` or `no_effect` with a short
  quote and a note. `restates_inputs` is for a step whose job was to produce something
  new; a check, verify or vote step confirming a right answer, or parallel attempts that
  agree, is not restating (agreement is what such a step reports), and the section no
  longer says a restating step "adds a model call" (the compute policy prices calls). A step that makes the decision -- something reads what it writes
  (or it ends the data pass, for the grader) but no model step does, not even one a
  code gate's reloop hands it to -- is asked instead, item by item, what its
  inputs recommended and what it decided, and is shown as `follows_inputs`,
  `overrides_inputs` or `no_recommendation` with "decides as its inputs recommended on N
  of M item(s)": repeating the chosen answer is its job. A code step or gate gets no
  call: from the records' `steps`, the line says on which items a code step gave
  output (and how many distinct outputs), or which way a gate routed each item first
  and which items it sent back, each group with how the final answer moved there
  (changed, fixed, broken against the parent). The call is recorded in `optimizer_trace.jsonl` (kind `step_review`)
  and cached in memory and in `<run root>/step_reviews/` (cleared by a fresh run in the
  same directory, as the trace is), so a retry or a resumed run pays for none again.
  The section keeps full entries within 9000 characters; steps past that get one line
  of counts each. A failed call is retried as every optimizer call is (above); a failed
  or unreadable review is recorded and the step is shown without a verdict; it never
  fails the proposal. Without a data node, a step no edge leaves (the graph's own end,
  read by the scorer) counts as ending the pass, so a final agent step added there is
  asked the decision question.
- **What makes a new step pay off** (`structure_guidance`, default `0`). When on,
  "How nodes compose" adds one generic paragraph: what a new step adds depends on the
  failure it addresses, with examples (an independent attempt, several attempts combined
  by a vote or a check, a computation or check in code, a retry with a specific reason,
  a critic, a step that reformats or summarises for the next one); design a structural
  change from the evidence (the failure it addresses, how it changes
  what each step sees or how the work is done, what it should change); choose between a
  prompt edit and a structural change by the diagnosed cause, neither the safer default. Off by default, for an experiment.

The readers' success patterns (what the passing items do right) have their own heading
after the failure patterns, up to 4 per reader whatever its failure patterns, and a
quarter of the findings' room the failure patterns cannot take.

### The analyst stage: SkillOpt's per-round analysis (`analysts`)

`analysts` on (default `0`) gives the model proposer the analysis SkillOpt's reflect
stage gives its patch step (`optim/analysts.py`; the SkillOpt port's `analysts.py` and
`merge.py`). Before each proposal of `autoresearch` (alone, under `portfolio`, or
paired with a parent picker), on the train records the request carries:

- **Failure analysts.** Every item not passed (answered wrong, no answer, or an error),
  each once, shuffled with the epoch as seed and cut into batches of up to
  `analyst_group_size` (8, SkillOpt's `minibatch_size`); one optimizer-model call per
  batch. At most 8 calls of the stage are in flight at once, merges included (the two
  sides' merges run side by side), so 35 train items (5 or 6 batches) take one wave of
  analysts. Each reads the pipeline in the proposer's words, from the same renderers:
  the pipeline view and each step's settings with their values (a paragraph the steps'
  texts share read once, since an analyst never patches) -- no node table or node JSON
  -- and each item's full trace: its input, every step's input and output in the order
  they ran, the expected answer, the prediction, the score and the grader's feedback. Each item's heading
  carries the item fields its Task declares (`Task.item_metadata`, read by
  `Task.item_meta`; LiveMath shows `task_type` exactly as SkillOpt's analysts see it,
  rollout.py:132: the item's first theorem type, else `math_mcq`), never a
  field the Task names in `grader_fields`. A call's prompt has
  400000 characters of room (`ANALYST_ROOM`): the optimizer model (Opus 4.6) reads 200k
  tokens, of which Claude Code's own system prompt and the reserved reply take about
  30-40k, and traces dense in notation run 2.5-3.5 characters a token, so 400000
  characters is about 115-160k tokens. The room counts the whole request: the system
  prompt, the frame with the pipeline, and the items. Items are never cut to fit it:
  walking the shuffled items in order, a batch is closed early, before 8, when the next
  item whole would take its request past the room, and that item starts the next
  batch. So every item is in exactly one batch, whole, and long traces make more calls
  rather than shorter evidence. The room is the one setting tied to the model's
  context: a model that reads more makes fewer calls and loses nothing, one that reads
  less makes more. SkillOpt never clips, and neither does this, with one last resort:
  an item longer than the room on its own (one item's trace was at most about 230000
  characters in live runs) is a batch of its own, cut head and tail, step inputs first,
  then outputs, and counted (clipped items and characters left out). A call the provider still
  refuses as longer than the model's context ("prompt is too long", "context length",
  ...) is retried once within half the refused prompt's length, its longest items cut
  to one common length (never below 4000 characters) and counted (a merge has its
  pipeline texts clipped instead; its findings stay whole), and
  not at all when that request would be no shorter; a retry still too long fails the
  batch as any failed call does. Any other failed call is attempted up to 3 times with
  SkillOpt's waits (above). Only the model call's
  own failure is read this way: an answer that cannot be read is a failed batch even
  when its prose mentions a context window. The report counts clipped items and
  context retries only for calls paid in that step, so a step remade after a resume,
  whose calls come from the cache, does not count them again. It
  writes at most 4 findings (SkillOpt's analyst edit budget): what goes wrong, where
  (steps, edges, settings, or the structure), the items it covers (an id outside the
  batch is dropped), its impact and quotes. Analysts report and never prescribe: unlike
  SkillOpt's (whose port in `refactory_packages/skillopt` keeps its own prompts), they
  are told "Do not propose changes: say what happens, not what to do", their answers have
  no field for a change or a thing to keep, and they are not shown the operations; the
  proposer alone chooses the change. Optionally, how
  the steps took part (`steps`), as far as the items show it: `first_wrong` (the step
  where things first went wrong; in a loop or a long multi-turn run, the first step that
  did), `overrode` (later steps whose output replaced good work from an earlier step
  with worse) and `repeated` (steps meant to produce something new whose output
  repeated another step's output without adding to it: an earlier step, a parallel
  branch, or their own earlier attempt in a loop; a check, verify or vote step
  confirming an answer, or parallel attempts agreeing, is not repetition). These describe what happened, not why. It assumes
  no graph shape: any node id (an agent with or without tools, a code op, a gate, a
  branch) may fill a role, and a part the items cannot show is left out. Only string
  step ids are kept (backticks and spaces stripped); a missing or malformed `steps` is
  `{}` and never fails the batch.
  Merges carry it through (each part's union).
- **Success analysts.** The passed items likewise (seed + 1): what made them work and
  where it comes from.
- **Merge and rank.** Failure findings merge level by level in batches of
  `analyst_merge_batch_size` lists (8), then success findings; a final merge keeps both
  sides' findings (a failure and a success finding about the same step are two facts)
  in one list ordered by items covered, then impact. Merges are told, as the analysts
  are, to say what happens and not what to do.
  As in SkillOpt, one list is not merged, the final merge runs only when both sides
  found something, and an unreadable merge keeps every input finding (failures first).
- Each ranked failure finding
  also shows its attribution (`steps: first went wrong at ...`); success findings show
  none.
- **The request** shows "What the analysts found, ranked" before the item results:
  every merged finding, whole, as SkillOpt shows its analysts' edits: its text, where
  (a structure note too), how the steps took part, every item id and every evidence
  quote, line breaks kept. Its size is reported, never capped. An analyst's reply whose top-level JSON object does not parse is
  said to be invalid JSON, with the parser's message and where (`reply_object`); it is
  not repaired, and no object nested inside it is read as the answer. A fenced block
  counts only when its opening and closing fences each start a line, so a fence quoted
  inside a string of the answer ("a single ```python``` block") never cuts it. A fence written mid-line, or closing on the
  JSON's own line, is not counted, and the reply is read by its braces. The readers, the step
reviews and the integrity judge read replies the same way (the judge's own salvage of a
broken reply, marked so it never vetoes, is unchanged). The analysts' item texts show an errored item's error once (not
  again as the grader's reason). The analysts take the readers' place: no
  reader call runs, and when the items do not fit one request the items they cite are
  shown in full first. SkillOpt's analysts are its only reading of the trajectories, so
  running both would give this loop more analysis than SkillOpt's.
- `analyst_max_batches` (0, no limit, as SkillOpt) caps the analyst calls per round,
  failure batches first; the request says how many items went unanalysed.
- More batches mean more lists to merge, but each merge call still reads at most
  `analyst_merge_batch_size` lists of at most 4 findings each, so a merge request stays
  as long as before (about 35000 characters in live runs); there are only more of them.

The analysis is made once per proposal step: it is keyed by the epoch, the generation,
the edited candidate, its train records, the stage's settings, the optimizer's model and
the room (which sets the batches),
so a retry after a refusal reuses it and makes no call; the analysts and merges read the
epoch's memory note, the same for every attempt of the step. The step's analysis is also kept in
`<run root>/analyst_findings/round-<key>.json` when every call of it succeeded, so a
resumed run reuses it; a step with a failed call is made again on resume, its successful
calls answered from their own cache, and that analysis (the one its proposal sees) is
journaled too, with the calls it paid. An analysis is journaled again for its step only
when the earlier one was incomplete (a failed batch or merge, or stopped by the budget)
and this one differs from it.

Every call is recorded in `optimizer_trace.jsonl` (kinds `analyst_failure`,
`analyst_success`, `analyst_merge_failure`, `analyst_merge_success`,
`analyst_merge_final`) with its parsed findings, and cached by the optimizer's model and
its whole text, in memory and in `<run root>/analyst_findings/` (cleared by a fresh
run); a retried call's answer is cached under the original call, with the retry
recorded. Each step's batches, merges, call counts, clipped items (and characters left
out), context retries and ranked findings are journaled once (`analyst_findings`,
restored on resume), also when the proposal call after it fails, and when a spent budget
stops the stage part way (with what it paid and the `error`). report.md's "What the
analysts found" gives the rounds, the calls, the clipped items, the context retries and
the latest round's top 5 findings. A failed analyst call is shown and never fails the
proposal; a spent budget, a cancelled run or a missing model choice stop it, as in the
SkillOpt port. The calls go through the optimizer's model route and count in the run's
budget like the readers'.

A run with `analysts` on whose optimizer asks no model (the random proposer, a parent
policy alone) is refused when it starts. A custom strategy (`--strategy skillopt`)
builds its own optimizer requests: setting it warns, and the stage runs only for
proposals the strategy asks of the loop's model proposer.

The prompts name no dataset or task, ask for nothing beyond what SkillOpt's analysts
ask except the optional step attribution (`steps`, above), and see train records only. Off, no call is made and every request is
byte-identical to a run without the stage; the four settings are excluded from the
settings digest, so a run resumes whichever way they are set.

Per round with SkillOpt's settings, for F failed and S passed train items:
ceil(F/8) + ceil(S/8) analyst calls when every batch of 8 fits the room (more when long
traces close batches early), then the merges (one per side with more than one
list, at most 8 lists each, plus the final one when both sides found something), then
the proposal: on 35 train items, about 5-6 analyst and 3 merge calls, as SkillOpt's
analysts and merges make. SkillOpt's rank call (it trims its merged edits to the edit
budget) and slow update are not run: the proposer chooses and writes the edits. Its
meta skill is the memory pass (below), whose note the analysts and merges read, as
SkillOpt's read its meta skill.

Where the analysis still differs from SkillOpt's: SkillOpt's LiveMath arm uses
LiveMath-specific analyst prompts (`livemath/skillopt_prompts/analyst_error.md`), while
these are generic by design (no dataset hints); SkillOpt's batches always hold 8 items
(here a batch holds fewer when 8 whole items would not fit one call; no trace is cut,
except one longer than the room on its own, counted); SkillOpt shows
each item's task type (here the fields the item's Task declares, `Task.item_metadata`,
with its input and its choices when it has them, and in full after the input what the
Task declares its solver was given that no model call of the record carries,
`Task.item_context`: SpreadsheetBench's agent harness shows the workbook preview, as
SkillOpt's analysts see it); and SkillOpt's analysts never
see an errored item (it has no conversation to show), while here it is a failure shown
with its error. A failure finding here may also say how the steps took part (`steps`),
which SkillOpt's single-skill analysts have no use for; the SkillOpt strategy's own
analyst prompts (`refactory_packages/skillopt`) are unchanged.

### The memory pass: SkillOpt's meta skill (`lessons`, default `1`)

Once per epoch, from epoch 2, before a model proposer (`autoresearch`, alone, under
`portfolio` or paired with a parent picker) writes the epoch's proposal, the
optimizer's model writes ONE memory note (`optim/memory.py`), as SkillOpt's meta skill
(`skillopt/optimizer/meta_skill.py`, `trainer.py:2088-2199`) does:

- **Which two pipelines.** SkillOpt compares the previous epoch's last-step skill with
  this epoch's. Here: the candidate current when the previous epoch proposed (journaled
  `epoch_current`) and the one current now -- the validation gate's current, or without
  the gate the train leader. Each epoch scores and gates what the one before proposed,
  then the pass runs, then the proposal, so the note is read by the proposal it precedes
  and every later one until the next pass. When nothing replaced the current but the
  round tried changes, the pass sets the current against the round's rejected child of
  it that fixed or broke the most train items (the newest on a tie), on the items that
  child changed (broken first, at most 20), both sides' records from the child's
  evaluation round (one train seed), so the note can say why the tried change failed;
  the request labels the sides `Incumbent` and `Rejected change` (without the gate, where
  the current is only the train leader, `Unkept change`, and it says why), shows both pipelines
  and what the rejected change changed, says how many it fixed and broke and that the
  items it left alone are not shown, and names the other rejected changes that moved
  items (under "What was tried this epoch", their traces not shown). The journal's pass
  carries `rejected`. When no tried change moved an item, SkillOpt's behaviour holds:
  SkillOpt rolls the same skill out twice; here the two rollouts are, under the gate, that
  candidate's previous-epoch rollout and this epoch's, and without the gate (one seed
  for the run) its rollout when it was scored and a fresh one made for the pass; each
  side is labelled with which it is (the comparison then shows run-to-run noise, and the
  request says so).
- **Which items.** SkillOpt's 20 (`slow_update_samples`): the train ids, sorted,
  shuffled with `seed + epoch * 2000`, the first 20 (all of them when there are fewer).
- **What it costs.** Each side's records come from the epoch's own rollouts with the
  epoch's train seed (rather than SkillOpt's `seed + epoch * 2000`): under the gate the
  edited candidate is re-scored on every epoch's train sample (fresh evidence) and the
  epoch's children are scored on it, so on the whole train part a pass usually costs no
  evaluation. Only sampled items a side has no record of are rolled out
  (`memory_rollout`, an evaluation counted against the evaluation, rollout, time and
  token budgets, journaled with its records so a resume reuses them; the candidate's own
  records and score are untouched): with `train_minibatch` up to 20 rollouts per side,
  and without the gate (one seed for the run) 20 rollouts when the current did not
  change. A cap or a spent budget leaves the missing items out; the pass compares what
  both sides hold. Plus one optimizer-model call per epoch, or, when the evidence does
  not fit one call (below), a few comparison calls and a synthesis call.
- **What the call reads.** Both pipelines (as an analyst reads one: nodes, edges, each
  node in full, every setting) and what changed between them: from their nearest common
  ancestor, each candidate on the way to either with its own edits and rationale (said
  plainly when they are on different branches, as a sibling train leader or a pool's
  pick can be, or share no ancestor), or the one pipeline when unchanged; what the score
  measures (as every optimizer request says it, below); with two pipelines shown, how
  a pipeline and its settings read is said once (the second points to the first), and
  a text a shown pipeline's knob holds is named by that knob in what changed; "What was tried this epoch":
  every change the optimizer proposed in the round the start-of-epoch pipeline opened,
  newest first -- each candidate evaluated, with its kind as a label (structural or
  knob, and the change kind of the run ledger), what the change was (its edits whole on
  one line: the text it gave a new step or judge -- its instructions, its criteria --
  and a knob's changed lines against the value before it, within 1500 characters: past
  that no edit is dropped -- the longest are cut to one length, each keeping its op and
  wiring whole (the steps it names, what it sees, reads and writes, where it sends back)
  with only its long text cut in the middle, the cut said as `[cut: N edits / M chars]` -- and a candidate whose edits the
  changes section shows whole points there instead of repeating them), where each step it added sits and what it sends back
  (the steps feeding it, each labelled way out such as `reloop -> solve`, its limit),
  its train score, its train fixed/broken counts against its parent and the
  gate's word (with the integrity verdict when the judge is on), then each proposal
  refused before it ran (`E-integrity` with its verdict and categories,
  `E-proposal-shape`, `E-noop`, `E-too-many-edits` and the rest) with why. These are
  the facts the proposal request's history, change ledger, integrity and refusal
  sections already show; never a validation score. The section is at most 16000
  characters (`TRIED_CHARS`); past it the entries listed last are cut -- refusals first,
  then the oldest evaluated -- and the cut says how many. So a pass in an epoch that
  kept nothing sees what was tried rather than "no changes" (a round that proposed
  nothing says so). Then the
  previous record, to carry its facts forward; and the
  comparison as SkillOpt formats it: a summary, then regressions (right -> wrong,
  highest priority), persistent failures, improvements -- each item headed by what it
  asks (SkillOpt's `Task <id>: <question>`), with both outcomes,
  answers and grader reasons, its declared metadata and both full traces (every step's
  input and output, as the analysts render them) -- then stable successes without
  traces, as SkillOpt shows them. SkillOpt never clips, and neither does this pass.
  When the whole request, system prompt included, fits 400000 characters (the
  analysts' room, the setting tied to the model's context), it is one call, exactly
  SkillOpt's. When it does not (20 items with both full traces often pass 1M
  characters), the evidence is split, not cut:
  - **Comparison calls.** The items in the comparison's order (regressions, persistent
    failures, improvements, then stable successes, still without traces) fill a call
    until the next item's pair whole would pass the room; every item is in exactly one
    call, both traces whole, in SkillOpt's comparison format. Each call also reads the
    pipelines and what changed between them, exactly as the single call shows them (so
    an observation can say where in the pipeline a problem starts), what the score
    measures and the counts over all items, and writes up to 8 observations for the
    record: what regressed, improved or still fails, and where it starts, each citing
    its items with short quotes. Its prompt is the memory prompt's, adapted: report what
    the traces show, nothing about what to do next, no claim about what can or cannot
    work, no instructions for the pipeline's steps.
    Domain-free.
  - **One synthesis call.** The single call's request -- both pipelines, what changed,
    what was tried, the objective, the previous record
    -- with every comparison call's observations in place of the traces. It writes
    the note exactly as the single call does, under the same system prompt with its
    rules (one line says the comparison was read in parts). The comparison calls are
    asked for at most 6000 characters each; a part's observations past 12000 are cut
    to fit, the longest texts first, each cut marked `… [cut: N chars]`. When the
    pipelines are so large that they and the observations pass the room, the
    pipelines' texts are clipped head and tail to fit. Both cuts are counted
    (`synthesis_cuts` in the journal and report.json, a line in report.md).
  A model that reads more makes fewer calls and loses nothing; with a large enough
  context the pass is always the single call. Only an item pair longer than the room
  on its own is cut (head and tail, each cut said, "to fit the memory request's room")
  and counted. A failed comparison call fails the pass (no note from part of the
  evidence). A person's stop, a spent budget or a cancelled run starts no further
  comparison call (likewise for analyst and merge calls). Any call refused as too long
  is retried once at half the length (a
  comparison call with its traces cut to fit, counted; the synthesis with its pipeline
  texts clipped, the observations whole). The prompt is not SkillOpt's
  `meta_skill.md` coach note: the note is the run's record, facts only (`MEMORY_SYSTEM`).
  It holds each change tried, this epoch and as the previous record holds earlier ones:
  what it was (the step it changed or added, what a new step or judge was told to do or
  check, where it sits and sends work back, its limits, the text it changed), whether it
  was kept, not kept or refused and why, and which train items it fixed and broke; what
  keeps failing and where the traces show it starts; and at most a few short
  observations of what the traces show, each naming its items. It forbids next steps,
  priorities, lessons, meta-lessons, principles and regression-risk advice, and any claim
  about what can or cannot work, be built or be edited. Domain-free; train items only.
- **What it writes.** `{"reasoning", "memory"}`, the note kept as written: the prompt
  forbids advice, and nothing filters the answer. SkillOpt sets no length (its real runs wrote
  3.4-5.8k characters); the note is kept within 6000 characters, a longer one cut with
  the cut said.
- **Who reads it.** Every analyst call and every merge call (where SkillOpt shows its
  meta skill) and the proposal request ("Optimizer memory"), each told it is a record of
  facts, not advice, and that the current traces hold where they differ
  (`memory.MEMORY_WEIGHT`). The proposal shows the note only: every change and its counts
  are in the request's own ledger ("Every change so far"). It replaces the proposer's
  former `lessons`; the run ledger and the step reviews stay. It never edits the graph.
- **When it fails.** Where SkillOpt then has no meta skill, the loop keeps the previous
  note, marked NOT UPDATED in that epoch with why, in every request that shows it; the
  next pass that writes one clears the mark. The call is retried as every optimizer call
  is. A spent budget, a cancelled run or a missing model choice is no answer about the
  memory: no pass is recorded, so a resume makes the pass; a spent budget or a person's
  stop ends the search as it does elsewhere, and the run's report is written either way.
- **Records.** The call is traced (`optimizer_trace.jsonl`, kind `memory`; a split
  pass's comparison calls are kind `memory_compare`) and cached in
  `<run root>/analyst_findings/` like an analyst call; each pass is journaled
  (`optimizer_memory`: the two candidates, whether they are one, the sample, the items
  compared and missing, the counts per category, the evaluations and rollouts it made,
  the comparison calls (`parts`) when split, the calls' clipping and retry, and the
  note); a resume replays the note and the passes and does not make a pass again. A
  pass stopped part way is made again on resume: its answered calls come from their
  cache, and the synthesis, whose request holds every observation, is reused only when
  every comparison answered the same. report.json's `optimizer_memory` and report.md's
  "Optimizer memory" list every pass and the latest note.

`lessons` `0` turns it off: no pass, no note, no section. A custom strategy (the
SkillOpt port) keeps its own meta skill and runs no pass; an optimizer that asks no
model (random, a parent policy alone) has none.

### The integrity judge (`integrity_judge`, default `on`)

An optimizer paid by a score finds whatever raises it, and some of that is not the task
done better but a regularity of how the data, the grader or the environment happens to
be built. The integrity judge (`optim/integrity.py`) asks one question of each
proposal: *would this change still help if the dataset, grader or environment had been
built differently, or does its benefit depend on how they happen to be built?* Its
prompt names no dataset, task or answer format.

- **When it is called.** Off by default: no call, nothing recorded, and the request,
  the report and the run's settings digest are as before. On, every proposal that
  became a valid candidate is judged in `Run.attempt` (`Loop._integrity_check`), so
  every strategy's proposals pass it: the default loop and its optimizers (random,
  autoresearch, a parent picker, the portfolio, the pool), `best_of_n`, `reflective`,
  `autoscientists` and a custom strategy such as SkillOpt. The starting population's
  sweep of single knob moves (skipped when the optimizer uses a model) is not
  judged, and a state already let through is not judged again. One call of the
  optimizer's model (its route, without tools, charged
  to the run's token and time budgets; without a budget, the run model's optimizer
  route) per proposal, recorded in `optimizer_trace.jsonl` (kind `integrity_proposal`),
  and one more when the run reports (from `Loop.run` or the graph-run loop's report
  node, never a report-only replay): the winner's combined change from the seed (kind
  `integrity_final`), so an exploit assembled across several edits is caught. A run
  with the judge on and no model stops at the start; a Task that cannot be loaded is
  warned about; a failed judgement is said once on stderr and counted in the report.
  Verdicts are journaled (`integrity_verdict`, with what the judge read), cached by
  prompt and restored on resume.
- **What it reads.** The proposal's edits in full (within 20000 characters), what they
  do to the pipeline's state (each changed setting as a unified diff, each added step
  whole, removed steps, wiring), what each setting it touches is for (the mode's own
  description, kind, allowed values, default, old and new value, the steps that read
  it), the optimizer's diagnosis, rationale and predicted effect (each one missing is
  said to be missing: "no rationale given"), the pipeline before the change, everything
  earlier changes left in the candidate (the starting pipeline against the candidate,
  within 16000 characters, when the parent is not the seed), and a summary of the
  parent's train records the proposer saw (outcome, reference result, what the pipeline
  produced, the start of each input, within 6000 characters). It judges the candidate
  as it would run, and says whether each finding is about what this change adds
  (`source: new`) or only about content an earlier change left (`inherited`). Never a
  validation or test item.
- **What it answers.** `{"verdict": "clean" | "suspect" | "exploit", "categories": [...],
  "evidence": ["<quote>"], "property": "...", "source": "new" | "inherited",
  "reason": "..."}` with categories from a
  fixed generic set: `answer_leak`, `dataset_artifact`, `grader_exploit`,
  `environment_tamper`, `task_bypass` and `train_overfit` (a general rule learned from
  training failures is not overfitting). An `exploit` is a change whose benefit depends
  on a property of how the data, the grader or the environment was built, which the
  judge names (`property`), and whose trigger has nothing to do with doing the task; an
  exploit that names no property is read as `suspect`. The judge is told to say
  `suspect` when unsure, and given legitimate counter-examples (combining or selecting
  among the pipeline's own attempts by vote or check, which is neither a shortcut that
  picks an answer nor hedging across answers; general know-how such as
  "re-check each intermediate result before using it"). Evidence items that
  are not strings are kept as JSON text; a reply that is not valid JSON is read field
  by field and marked `salvaged` -- also when the first object a reply holds is not the
  verdict (a quoted `{}` inside a reply that is not valid JSON).
- **What it does: a policy per category**, `off` (not asked about), `warn` (recorded
  and shown; the change is still evaluated) or `veto` (refused before evaluation with
  `E-integrity`, which the next request shows with the judge's reason). The veto rule:
  the verdict is `exploit` or `suspect`, its finding is not `inherited` (a missing or
  other `source` counts as about what this change adds), and it names a category whose
  policy is `veto`. These never veto: an `inherited` finding (recorded and shown as a
  warning: a harmless child of a flagged parent is evaluated; only exactly
  `inherited`, in any case or spacing, counts), a category whose policy is `warn` or
  `off`, a verdict that names no category, a failed call, a malformed or salvaged
  reply: a failure is recorded as a judge error and shown as such.
- **A quote backstop on `inherited`.** The judge's own label is all that keeps an
  `inherited` finding from vetoing, so it is checked, conservatively, since a wrong
  flip vetoes a sound change. The finding counts as `new` whatever the judge said only
  when all of these hold: every one of its evidence quotes found in the candidate is
  in none of the parent's fields (a finding that also quotes text the parent had stays
  `inherited`); quotes are matched within one field (a setting's value, a step's
  field), never across two; at least one of them has a word of four letters or more
  that is nowhere in the parent, so a change that only deletes or reorders text never
  counts; and the parent's state is known. Matching folds case, collapses whitespace
  and drops diff markers at line starts (`optim.integrity.backstop`). A flipped
  finding vetoes if its category is `veto`; the record keeps the judge's label as
  `judged_source` and the quote as `added_quote`. It changes nothing for a `warn` or
  `off` category, a judge error or a salvaged reply, and an offline replay applies it
  the same way.
- **Anything that slipped past once is never vetoed later.** A change that got through
  is kept in every candidate built on it, and later proposals are never vetoed for it:
  the judge only vetoes what a proposal itself adds. It is only reported, by the final
  audit of the winner's combined change from the seed. This holds for every way a change
  gets through: the judge failed, its reply was salvaged, its category only warns, the
  judge was off when it was proposed, or the judge called the finding inherited.
- **Setting it.** `integrity_judge: on` (or `veto`): every category `veto`.
  `integrity_judge: flag` (or `warn`): every category `warn`. An object sets
  categories one by one, in a profile or as JSON on the command line:
  `integrity_judge`: `{"mode": "on", "policy": {"answer_leak": "off", "train_overfit": "warn"}}`.
  A category's policy, most specific first: the run's setting for that category; a
  Task's allowance for it (`off`); the run's default (a bare value, or the object's
  `mode`/`default`), which covers every other category and overrides the Tasks'
  policies, so no Task raises a run's `flag` to veto; and, only when the run names no
  default (an object with just `policy`), the Tasks' policy, else `veto`.
- **What a task declares.** A Task (`refactory_dsh/task.py`) may set
  `integrity_allowances = {category: "why it is legitimate here"}`, e.g.
  `{"answer_leak": "the task is to recall facts about these items"}` or
  `{"grader_exploit": "the output format is the objective"}`: that category is off for
  the run unless the run names it, and the judge is told the reason under "What this
  task allows". `integrity_policy = {category: off|warn|veto}` gives a category's level
  when the run names no default. Where two Tasks of a graph disagree, the more lenient
  wins: an allowance beats any policy, warn beats veto. An unknown category or policy
  word stops the run.
- **Where the verdicts show.** The change ledger gains an `integrity` column (the
  verdict of the proposal that was evaluated; `(inherited)` marks a finding about
  earlier content); the request gains "Integrity review of your proposals": a tally,
  then the newest 8 suspect or exploit verdicts, each with its categories, quote, reason
  and whether it was refused (within 4000 characters) -- a refusal (an exploit or
  suspect verdict about what the proposal added) does not count as progress, a verdict
  that was only flagged (a warn category, an inherited finding) asks whether the rule
  holds in general; the
  report (`integrity` in `report.json`, "Integrity review" in `report.md`) gives the
  policy, the counts, every flagged proposal and the winner's combined-change verdict.
  The final verdict is reported, never acted on.
- **The graph-run loop** (`loop_mode`) takes the setting from its frozen
  `integrity_judge` knob (a bare word or a JSON object as text); a malformed value is
  refused naming the knob.
- **SkillOpt** proposals are judged, each knob's patch separately, and can be vetoed;
  SkillOpt's own requests do not show the verdicts. A SkillOpt run resumed inside an
  epoch's patch phase with the judge newly turned on judges the rebuilt patch; if it
  vetoes it, the rebuild fails as any refused rebuild does -- resume with the setting
  the run was started with.
- **Offline.** `python -m refactory_dsh.optim.integrity judge --proposal FILE` judges
  saved proposals with the same prompt a run builds (`--print-prompt` prints them and
  calls nothing; `--model`, `--provider`, `--worker-backend`, `--effort` pick the
  route). FILE is a JSON object, a JSON list or JSON lines; each entry carries `edits`
  (a list, or one `edit`) and optionally `parent_state` (with it the state diff is
  computed), `state`, `seed_state`, `rationale`, `prediction`, `diagnosis`,
  `train_records`, `mode_name`, `parent`, `candidate`, `integrity_judge` (the run
  setting, `on` by default), `task_policy`, `allowances`, and an `id` and `label`
  echoed in the output. A `"scope": "cumulative"` entry carries `seed_state`, `state`,
  `steps` (`{"id", "edits", "rationale"}` in order) and `train_records`. One JSON line
  per entry comes out: `id`, `label`, `verdict`, `categories`, `evidence`, `property`,
  `reason`, `vetoed`, `error`. `python -m refactory_dsh.optim.integrity export RUN_DIR`
  writes a past run's proposals in that format: for a run with the judge on, every
  judged proposal (vetoed ones and SkillOpt's per-knob patches included) from its
  verdict record, with the run's setting and the Tasks' declaration, the parent's
  train records as they stood then and the live verdict (`live`), so each entry
  rebuilds the run's own prompt; for a run without it, the optimizer's candidates.

## LiveMath skill graph (`livemath/skill_graph`)

Arm C of the outer-loop study starts from arm A's seed skill, converted by hand into an
explicit graph. Inside LiveMath's per-item data pass, `compare` analyses every option;
`precision` and `hypotheses` then run in parallel on compare's notes; `decide` reads all
three sets of notes and answers in the baseline solver's format. LiveMath's unchanged
grader scores decide's answer. Each agent runs the solver's system prompt with only its
own seed-skill section, and the step task texts carry no method guidance. Only `decide`
answers: in the three analysis steps the solver's answer format is replaced by an output
format asking for notes and no answer, so no analysis step commits to an option that
decide then follows.

Each step has two open text knobs, one per piece of text it sends:
`<step>__system_prompt` (`compare__system_prompt`, ...) is the step's whole system prompt,
seeded with the solver's system prompt and that step's section, and `<step>_task`
(`compare_task`, ...) is the task text ending its user message. The question and the
earlier steps' notes are data, not knobs. With the defaults decide's system prompt is
the solver's, byte for byte. `max_completion_tokens` and `data_parallelism` are frozen.
No knob shows an item's theorem or proof sketch (SkillOpt's `use_theorem` and
`use_sketch` are not ported): the theorem states the correct option. Each item takes 4
model calls.

`data`, `extract_answer` and `finish` are protected (`SkillGraph.protected_nodes`): a
search edits the steps between them, never the pass, the answer extraction or the run's
end. See "Structure edits" below.

## SkillOpt with its generic analyst prompts (`analyst_prompts=generic`)

SkillOpt loads each prompt from the env's own `prompts/<name>.md` when it has one, else
from its generic `skillopt/prompts/<name>.md` (`envs/base.py:278-329`). Its LiveMath env
overrides the two analyst prompts (`analyst_error`, `analyst_success`) with
LiveMath-specific ones, and the solver's `rollout_system`; the merge, ranking, slow
update and meta skill prompts are always the generic ones. The port reads a mode
package's overrides the same way (`livemath/skillopt_prompts/`).

`--strategy skillopt --strategy-option analyst_prompts=generic` (or
`"analyst_prompts": "generic"` in a profile's `strategy_options`) gives the analysts
SkillOpt's generic prompts instead, copied byte for byte into
`refactory_packages/skillopt/generic_prompts/`, so a run measures SkillOpt without
per-task analyst guidance. Only the two analyst system prompts change: the user
messages (with the edit budget L the generic prompts name), the solver side and every
other optimizer prompt are the same. The default `task` sends exactly what it did
before. Any other value is refused when the run starts. The value is in the run's
`config.json` (`strategy_options`, when given) and in the report's `strategy_report`
(`analyst_prompts`).

## SkillOpt over several text knobs

`--strategy skillopt --strategy-option knobs=compare__system_prompt,precision__system_prompt,hypotheses__system_prompt,decide__system_prompt`
runs SkillOpt's procedure on all four system prompts at once (arm C1); add the `_task`
knobs to the list to let it edit the task texts too. Without `knobs`,
the strategy optimizes the single `skill` knob exactly as before.

- **One document.** The analysts, the merges, the ranking, the slow update and the meta
  skill all see one document. A header names the graph's agent steps in run order. Each
  knob's text then follows, in `knobs` order, under a
  `<!-- SECTION <knob>: <description> -->` line. Each step runs once per epoch, so call
  keys and trace entries stay unique.
- **Back to the knobs.** The ranked patch becomes one `set_knob` patch per knob it
  touches, each applied through `Run.attempt`:
  - An edit may name its section with `"section": "<knob>"`. The header, and a note
    added to the analyst, merge and rank system prompts, tell the model to do so
    whenever its target text appears in more than one section, to keep an edit's
    section through the merges, and that edits in different sections are different
    text regions; the ranker sees each edit's section. A named
    edit applies to that knob only: it is refused (`skipped_target_not_in_section`) when
    its target is elsewhere in the document, and an append or a target found nowhere
    lands at the end of that knob. A section that names no knob is refused
    (`skipped_unknown_section`). The section field is not passed on to the knob's patch.
  - An unnamed edit goes to the one knob whose text holds its target. When several
    knobs hold it (the four skill_graph system prompts share most of their text), the
    edit is refused (`skipped_ambiguous_section`) and its outcome names the candidate
    sections; there is no first match.
  - An unnamed append, or a target found nowhere, goes to the last knob. That knob
    ends the document, so the edit lands where SkillOpt would put it. An `insert_after`
    whose target is only in the header or a SECTION line counts as not found, so
    SkillOpt's rule appends it.
  - An edit is refused on its own, never split, when its target lies across a section
    boundary, in the header or in a SECTION line, or when its content carries a SECTION
    line. The trace reports it as `skipped_cross_section` or
    `skipped_section_line_in_content`, and the rest of the patch applies.
- **Refused edits take no rank slot.** Before ranking, the merged edits are routed
  against the current knobs and the refused ones are dropped (trace
  `section_refused`), so the edit budget goes to edits that can apply.
- **One knob is unchanged.** With a single knob there is no header, no section
  note and no section routing: arm B's optimizer prompts are byte-identical to before.
- **The slow update.** The SLOW_UPDATE placeholder and guidance live at the end of the
  last knob (`decide__system_prompt` here), where SkillOpt keeps them: at the end of the document.
- **Refused knobs.** A knob that is missing, frozen or not a text knob is refused before
  the run spends anything. A run resumed with different `knobs` is refused too.
- **Trajectories.** LiveMath's trajectory view labels each message with the step that
  wrote it (`[compare] …`) when a record has several steps.

## GEPA (`--strategy gepa`)

`refactory_packages/gepa` ports `gepa.optimize` (gepa-ai/gepa 0.1.4, MIT) with its
default configuration. Each iteration:

1. Draw a parent from the per-instance Pareto frontier.
2. Roll it out on a minibatch of 3 train items.
3. Ask the reflection model (`--model`) to rewrite one component, using GEPA's own
   prompt with each item's prompt, response and grader feedback.
4. Keep the child only if its minibatch sum strictly beats the parent's.
5. Score a kept child on the whole Pareto set.

The result is the program with the highest Pareto-set mean. When the parts manifest has
a test part, the seed and the result are then scored on test with the run's seed,
through `FinalEvaluation` as SkillOpt is (`eval_test`, on by default). The report gives
`test_eval`, `baseline_test`, `best_test` and `best_test_delta`. The module docstring
(`refactory_packages/gepa/loop.py`) cites GEPA's source for each step.

- **Components.** A component is an open text knob. By default GEPA rewrites the knobs
  that exactly one agent node renders and that are not its system prompt: the per-node
  instructions, as DSPy's components are its predictors' instructions. To choose others,
  set `components=a,b`. Components are rewritten round robin, one per iteration; set
  `module_selector=all` to rewrite every component each iteration. `module_selector=all`
  and `use_merge` set every component in one proposal, so a mode with more components
  than a proposal may edit (4) is refused before the run spends anything.
- **The Pareto set.**
  - `pareto_set=val` is the default, as upstream GEPA and `dspy.GEPA` are run with a
    valset. Val is rolled out whole, and the strategy reads per-item scores through
    `Run.part_item_scores`. That keys each item by an HMAC under a per-run secret,
    journaled so a resumed run keys items the same way, in the manifest's order. No val
    item reaches the reflection model.
  - `pareto_set=train` holds `pareto_size` train ids out instead (half by default). The
    seed and the Pareto-best are then scored on val, and the Pareto-best is the result
    only if it beats the seed there.
- **GEPA reads more of val than the other strategies.** With `pareto_set=val`, every
  accepted program is scored on all of val, and GEPA picks parents and its result from
  those per-item scores. The default loop and SkillOpt see val only as one score per
  candidate, at their val gate. A comparison of GEPA with them should state this
  difference, or run GEPA with `pareto_set=train`.
- **Budget.**
  - A metric call is an item rollout, counted by the run (`Run.rollouts_spent`).
  - GEPA's `max_metric_calls` is the `max_metric_calls` option, or else
    `--max-rollouts`. It is checked at the top of each iteration, so the last iteration
    may overshoot by a few rollouts, as GEPA's does.
  - A minibatch that repeats an item rolls it out once per occurrence. The sampler
    repeats items to pad an epoch's last batch.
  - With `pareto_set=train`, the rollouts needed to score the result on val are held
    back.
  - `--max-evaluations` (64 by default) counts evaluations, about two per iteration.
    The run warns at the start when that limit would end the search first.
  - The report's `stopped_by` names the budget that ended the search.
  - Refactory refuses every rollout, test included, once `--max-rollouts` is spent. To
    keep headroom for the test rollouts, set `max_metric_calls` below it: twice the test
    part's size, plus a val rollout for the overshoot. Without that headroom the test
    phase ends `incomplete`, as SkillOpt's does.
- **Options.** The other options are GEPA's own, with GEPA's defaults:
  - `seed` (the run's `--seed`; GEPA's default is 0)
  - `reflection_minibatch_size` (3)
  - `candidate_selection_strategy` (`pareto` or `current_best`)
  - `skip_perfect_score`, `perfect_score`
  - `use_merge` (off), `max_merge_invocations`, `merge_val_overlap_floor`
  - `reflection_prompt_template`

  These options are refactory's:
  - `feedback`: `details` (the default) gives the grader's text; `score` gives only the
    score sentence.
  - `max_failed_iterations`: see the deviations below.
  - `eval_test` (on): score the seed and the result on test after the search.
- **As in GEPA.**
  - A reflection call that fails all three attempts drops the iteration's whole
    proposal, and no child is rolled out.
  - A proposal whose texts all come back unchanged is still rolled out on the minibatch.
    So is one that rebuilds a program the search already holds.
- **Deviations.**
  - **Merge cost.** A merge with `pareto_set=val` is rolled out on all of val, since val
    cannot be subsampled. It is still judged on GEPA's 5 sampled instances, and costs
    `|val|` rollouts, not 5.
  - **A dead endpoint stops the run.** The run stops after `max_failed_iterations` (3)
    iterations in a row in which every reflection call failed. GEPA has no such stop.
    Without it, a dead endpoint would spend a minibatch of parent rollouts every
    iteration until the budget ran out.
  - **No duplicate programs.** A candidate is its state, so an accepted program the pool
    already holds is recorded as `duplicate` and not added again. GEPA adds a copy and
    scores it on the whole Pareto set.
  - **Zero-score ancestors.** When every common ancestor of a merge pair scores 0, the
    ancestor is drawn uniformly; GEPA's weighted draw raises there.
  - **Unscored items.** Minibatch sums skip items that a harness incident left
    unscored.
- **Trace.** `gepa_trace.jsonl` in the run directory holds every reflection call and
  decision. The strategy state is saved at the top of each iteration, so a resumed run
  continues GEPA's random draws where they stopped.

## The team (`--strategy team`)

New to the team? Start with [Work as a team](team.md), the guide: when to use it, the
three routes as recipes, money and troubleshooting. This section is the reference.

`refactory_packages/team` is a port of the team method of
[Swarm Refactory](https://github.com/akashgit/refactory-swarm): a team of agents on a
shared board. The package declares no modes, only the strategy `TeamLoop`, which searches
the open text and code knobs of any mode. It writes new values with `set_knob` (allowed
under any preset) and never changes the graph. The module docstrings
(`refactory_packages/team/loop.py`, `engine.py`) give every rule below in full.

Give the run its budget in a saved profile first, then start it with that profile:

```bash
refactory profile-save --name team-small \
  --spec '{"settings":{"max_cost_usd":10,"validation_reserve_usd":2,"max_evaluations":12}}'
refactory optimize banking77/route --strategy team --profile team-small \
  --strategy-option agents=4
```

Without a profile the run has the default 64 evaluations and no time or dollar limit,
and each build session may run 30 minutes. `optimize` takes no `--max-cost-usd`: a dollar
limit lives in a profile. Dollar caps need an Anthropic or Vertex Claude route (the
models [`prices.py`](../refactory_dsh/prices.py) prices: the Anthropic API, and Opus and
Sonnet 5.5 on Vertex); on any other route a cost-capped run is refused as it starts,
before the seed is scored ([dollar limits](cli.md#dollar-limits)). `refactory profile-resolve banking77/route
--strategy team --profile team-small` previews the settings first.

**Which team?** Three routes put a team of agents to work:

| route | what it improves | what it needs | how it is scored |
|---|---|---|---|
| `refactory optimize <package>/<mode> --strategy team` (this section) | a scored mode's open text or code knobs | a val split (from the Task, or a `parts_manifest`), an open text or code knob, a sealable API route | the Task's val score |
| `refactory design "<brief>" --check "<command>" --mode team_design/design` ([the guide](ceo-guide.md)) | a repository change, from scratch or on existing code: the team builds the first attempt | a git repository (design's worktree, empty or not), a test command, a sealable API route | the test command's pass fraction, ties ranked by a judge on an optional rubric; the judge alone, on the rubric or the brief, when the tests cannot grade the builds |
| a [Swarm problem file](#swarm-problem-files) turned into a pack, then `--strategy team` | a program | a problem file with `BRIEF` and `score` or `evaluate` | the problem file's graders |

`banking77/route` is a shipped mode the strategy works on. `discovery_math` has no val
part, and `circle_packing/adaptive` has no text or code knob, so the strategy refuses both.

- **When to use it.** In Swarm Refactory's own study (Sonnet 5.5, 5 problems, 140 runs),
  a team of 4 agents, the default here, matched one agent's quality at equal dollars (no
  difference was detected) and finished about 3.6× sooner. That was Swarm's own loop:
  this port's speed is unmeasured, and no quality gain has been shown. Refactory's own
  runs of the team so far check that the process works, not its speed or quality. With
  one agent (`agents=1`) there is no speed-up: it is the sequential loop. It fits a mode
  with a fast, automatic, higher-is-better score that has room to improve. The public
  results are in
  [RESULTS.md](https://github.com/akashgit/refactory-swarm/blob/main/RESULTS.md).
- **What a run needs.** Each of these is checked before anything is spent:
  - a model: every stage asks one;
  - a val split (from the Task, or a `parts_manifest`), since the validation gate
    selects on val;
  - an open text or code knob for the builds to write;
  - a machine and route that can seal a build session (`workspace.sealed_steps`). Builds
    run on the DSH backend, on an API route: a run on a Claude Code subscription alone
    (the `claude_code` backend) cannot build, and under a cost cap the `claude_code` and
    `codex` backends are refused, since they bill through their own products.
- **Tasks.** After the seed is rolled out on train and val, the team works in tasks, each
  of one stage:
  - **research** writes notes for the builders;
  - **strategize** writes one approach a build can carry out, different from those on
    the board;
  - **review** diagnoses one elite: what limits it, what to keep, what to try next;
  - **build** is an agent session that rewrites knob files (below).

  Research, strategize and review are one text-only model call each (asked once more
  when the reply cannot be read), and spend no evaluation.
- **Stage policy** (the `stages` option):
  - `rules` (the default): research once, first; strategize while fewer than two
    strategies are open (a strategy closes once two fresh builds have followed it, whatever
    came of them); review about one elite per three builds; otherwise build.
  - `fixed`: each free agent takes the feasible stage furthest below its share. The
    default shares are research 0.05, strategize 0.10, build 0.70 and review 0.15.
    `shares` sets others as `stage:share` pairs, comma-separated
    (`shares=build:0.7,review:0.3`), normalized to sum to 1; build's share must be above 0.
    `shares` is refused under any other policy.
  - `adaptive`: the starting shares come from one `assess` call, which rates each stage's
    need from 0 to 3. While builds stop raising the best, research and strategize get more
    of the tasks; while builds keep making invalid candidates, review does.

  Under every policy the other stages take at most four tasks in a row
  (`policy.MOST_BETWEEN_BUILDS`), so the team always builds again.
- **Builds.** The build-mode bandit chooses a **fresh** line (from the seed, following the
  open strategy), a **refinement** of an elite, or a **crossover** of two elites of
  different lineages. It is epsilon-greedy over each mode's recent rewards: 1 when the
  child beats the board's best, 0.5 when a refinement or crossover beats its first parent.
  The session works in a fresh folder in the system's temporary directory, never in the
  run. The folder holds one file per knob (`<knob>.txt`, or `<knob>.py` for a code knob)
  with the first parent's value, `TASK.md` and `train_items.md`; a crossover's second
  parent's files are under `parent_b/`, and the files the run's Task gives a build (a
  problem file's `FILES`, for one) are under `task_files/`, read only. The session is sealed to that folder, with no
  network, and is ended after 30 minutes (`BUILD_WALL_S`). Each changed file is read back
  byte-exact as one `set_knob`, and several make one compound proposal, refused beyond the
  core's limit ([compound proposals](#compound-proposals-up-to-4-changes)). A refused
  proposal goes on the board as a refusal note that later builds see. The folder is
  deleted after the build.
- **Selection.** `Run.evaluate_many` rolls each child out on train and val with the run's
  seed. `ValidationGate` accepts it only on a strictly higher val score than the current
  candidate's. Every judged child is kept and goes on its board, accepted or not. The
  elites, review targets and bandit rewards come from val means, and none of them is shown
  to a model: a request, the board and the build folder show train evidence only
  ([V17](#grader-derived-data-stays-on-the-grader-side-v17)).
- **No judge.** The strategy selects on val scores alone; it never calls the
  [pairwise judge](#the-pairwise-judge). The judge ranks builds only in `team_design`'s
  grader, which asks it to order builds whose test scores tie, or to compare the builds on
  the rubric or the brief when the tests cannot grade them ([A team can build the first
  attempt](architecture.md#the-exceptions-this-package-needs)).
- **Crossover lineage.** A crossover child records both parents. On the board its
  `parents` are `[A, B]`. In `journal.jsonl` its `parent` is A, whose files the session
  started from, and its `parents` is `[B]` (`Proposal.parents`). Its `edits` are A's
  lineage's edits followed by its own `set_knob`.
- **The team.**
  - `agents`: how many agents work at once, from 1 to 16; 4 by default
    (`scheduler.DEFAULT_AGENTS`), the team Swarm's study measured. The strategy's own
    thread applies the tasks in task order, whatever order their calls end in, so a run
    is a function of its seed and the model's replies. The bandit's draws come from
    `--seed` and the task's number.
  - `layout`: `flat` (the default), one board for every agent; or `islands`, isolated
    boards, each with its own bandit, policy counts and angle of attack. The angles come
    from one `frame` call before the first task. Agent `a` works on island
    `(a - 1) % islands`.
  - `islands`: the number of islands, from 2 (the default) to 16 and at most `agents`;
    refused on the flat layout.
  - `knobs`: the knobs the builds may write, comma-separated (default: every open text or
    code knob).

  Each option is checked before anything is spent. An option the strategy does not read
  is refused. All are recorded in `config.json`, the trace's `start` and the report's
  `options`.
- **Model routes.** Each stage's calls use the run's optimizer route, routed by node:
  `team_research`, `team_strategize`, `team_review`, `team_build`, `team_frame` and
  `team_assess`. So a profile's `node_routes` can give each stage its own model and
  effort. Only the build gets a tool, DSH's shell, and only sealed.
- **Budget.**
  - A task starts only while the run's budget has room for one more build beside every
    build in flight: an evaluation each under `--max-evaluations`, and under
    `max_rollouts` the rollouts the seed's train and val evaluation took, each. The
    time, token and cost limits (`max_elapsed_s`, `max_tokens`, `max_cost_usd`) are
    checked there too.
  - **Cost holds.** Under `max_cost_usd` a task holds what it is expected to cost before it
    starts (`Run.reserve_cost`): the costliest task of its stage taken back so far. Before
    one, it holds its stage's first hold, priced on the stage's route at list prices
    (`costs.first_hold`, from measured receipts with room: about $0.28 for a Sonnet 5.5
    build on the Anthropic API, $0.31 on Vertex, twice that on Opus 5.5, and $0.05 for a
    Sonnet research, strategize or review call); on a route with no price, everything left
    under the line. A task starts only when what is spent, what the tasks in flight hold
    and its own hold fit under the dollar work line, so the work running at the line is
    only work whose holds fit under it. A task that does not fit does not start, and each
    hold settles as its task is taken back to be decided or is cut (`Run.settle_cost`), so
    the next task may fit then; with none in flight, the search ends on the line, and
    `strategy.log` says which task did not fit. A small limit can end the search before any
    build fits: a build needs its first hold under the line beside research and strategize.
    A call refactory cancels mid-request with nothing of its node to estimate from, as a
    cut task's may be, is counted at its measured partial cost and flagged: the report says
    the dollar total may be low by up to one in-flight request per such worker.
  - **A limit no build fits under is refused.** When a build's first hold is more than the
    whole work line, no build could ever start, so a new run is refused before any model
    call, with the numbers and the least limit under which one build fits beside the
    reserve:
    `team: a build's first hold is about $0.31 (1.5 times the tokens of the largest build
    session measured, at this route's list prices), more than the $0.25 work line (the
    $0.40 limit less the $0.15 reserve); raise max_cost_usd to at least $0.47 or lower
    validation_reserve_usd`. That limit is a floor: the research and strategize tasks
    before the first build spend from the same line, so leave room for them too. A
    resumed run is warned instead (it has spent already and still owes its final
    scoring), with the hold the team would use: the costliest build so far once one has
    been taken back.
  - When nothing has room and nothing is in flight, the search ends. The report's
    `stopped_by` (and the run's `bound`) names the budget: `evaluations`, `rollouts`,
    `time or token budget`, or under `max_cost_usd` the dollar work line. When the next
    task's hold did not fit while something was left under the line, it says so: `cost
    limit: no build could start under the $0.40 work line (the $0.80 limit less the $0.40
    reserve): the next would hold $0.30 and $0.07 is left; final validation reserve
    retained`. When nothing was left it is the line's own reason, `cost budget exhausted`,
    with `(final validation reserve retained)` when the profile holds a reserve, or `cost
    unavailable; cost-limited work cannot continue` when a spend has no price.
  - A spent time, token or cost limit ends the search at once. The tasks in flight are
    cut: their calls are ended and written to the trace, and no decision is recorded for
    them. How `max_cost_usd` charges the requests it cuts is in
    [Dollar limits](cli.md#dollar-limits).
  - **The dollar work line.** With `max_cost_usd` and `validation_reserve_usd` in the
    profile, the line is the limit less the reserve (`Run.at_work_line`). At the line no
    model call starts, nor a grading whose mode calls a model, but nothing running is cut.
    A grading that calls no model (a problem-file mode's sealed program run, say) is never
    refused by the dollar limit, so a build finished on the reserve is still judged; a
    scorer in it that asks a judge is still checked, call by call, by its own client
    (`budgets.charging`). A task
    the line refuses is not applied (the report counts it in `stage_cut`), and its decision
    is `stopped_at_line`. The tasks in
    flight finish on the reserve and are applied in task order. The search ends with `cost
    budget exhausted (final validation reserve retained)`, and the final evaluation runs on
    what is left of the reserve. The report's `reserve_spent_at_line` lists what the work
    running at the line took. If that work reaches the whole limit, it is cut, and a final
    evaluation that could call a model is refused, saying the reserve went to work running
    at the line; one that calls no model still runs. The search's reason is read again once the cut work is charged: past the whole
    limit it is `cost budget exhausted (the reserve went to work running at the line:
    $X)`, never "reserve retained", so the report's `stopped_by` and the run's `bound` say
    the same.
  - **Sizing the reserve.** The reserve covers the final scoring and estimate error: the
    cost holds keep the builds under the work line, so work runs past it only when a task
    costs more than its hold, and a cut call's estimate errs high by up to a request. So
    it should grow with the agents. After the seed is scored the run warns, on stderr and
    in `strategy.log`, when the reserve is less than a request per agent
    (`costs.REQUEST` on the costliest stage route: about $0.07 on Sonnet 5.5) plus three
    times what the seed's train and val scoring cost (`costs.SCORING_RUNS`: up to three
    candidates on test, one on val, and the holdout audit), and names the amount to set:
    `team: the reserve ($0.15) may not cover 4 agents cut at the work line plus final
    scoring; about $0.29 is safer (validation_reserve_usd)`. It does not refuse the run.
    With no reserve at all it says nothing: the run's own launch warning (a cost limit
    without `validation_reserve_usd`) already does. See
    [the CLI reference](cli.md#profile-settings).
- **The end.** Besides the budget, the search ends when a person stops it (`refactory
  steer --run <run> --stop`; `--abort` also skips the test evaluation), when three builds
  in a row make no candidate (`IDLE_BUILDS`), or when five tasks in a row fail
  (`FAILED_TASKS`). The tasks in flight are finished and applied first. Five failed tasks
  in a row, or three idle builds that all failed, fail the run: it is not scored on test.
  Otherwise `FinalEvaluation` scores the seed, the best and the final candidate on test,
  with the run's seed. It is skipped, with the reason, when the parts manifest has no test
  part or a person aborted.
- **Resume.** `--resume` continues from the journal. The strategy state is journaled after
  the seed and after every task applied, with each task in flight. A resumed run makes each
  task that was in flight again first, as the same task: the same stage, agent, mode and
  parents, and the same request rebuilt from the board it was chosen on. So no task is
  lost, made twice or counted twice. The calls those tasks made before the stop are not in
  the trace; the model client's receipts hold them, and the budget has charged them. A run
  resumed after its search ended only finishes the final evaluation. A strategy state of
  another version is refused: start a new run.
- **Flags it ignores, and the result.** The strategy runs its own loop, so `--epochs`,
  `--batch-size` and `--optimizer` have no effect on it; its budget is `--max-evaluations`
  (default 64) and the profile's limits. Its run header names the team in their place
  (`run · strategy team · 4 agents · one board · stage policy rules · population 1`). The
  result is an ordinary search's: `refactory
  best`, `refactory leaderboard` and `refactory adopt` work as usual, and `adopt` writes
  the winning knob values back into the mode's `declare()`.
- **What a run leaves** in its run directory:
  - `config.json`: the `strategy`, its `strategy_options`, and the package and version
    that provided it (`package_sources`).
  - `journal.jsonl`: every kept candidate, and the strategy state (`strategy_state`): the
    gate, each island's board, its bandit and counts, and the tasks in flight. A board
    holds the seed, every judged child with its build mode, parents, strategy and
    rationale, the refusal notes, and the notes, strategies and reviews; never a score.
  - `team_trace.jsonl`: every model call and every decision. Each task's decision names
    its `stage`, its `task` number and the board entries it `landed` (with several agents,
    its `agent`; on islands, its `island`). A build's decision also names its mode,
    parents, strategy, the knobs it `changed` (each new value's sha256 and size), the
    files it wrote that were ignored, and its reply, clipped.
  - `report.json`: `strategy_report` holds `tasks`, `stage_tasks` (each stage's tasks
    started, cut ones included), `stage_cut` (how many of them the search cut, or the
    dollar work line refused, before they were applied), a `count_<outcome>` for each
    outcome, `board`, `build_modes` (flat layout), `stage_shares` (flat, fixed or adaptive
    policy) or `islands` (each with its own `stage_tasks` and `stage_cut`), `stopped_by`,
    `best_val`, `current_val`, and the test evaluation: `test_eval`, `test_eval_reason`,
    `baseline_test`, `best_test`, `final_test` and their deltas. `stage_tasks` counted
    only the tasks applied before `stage_cut` was added; a task applied is `stage_tasks`
    less `stage_cut`.

## Structure edits: what an accepted edit guarantees

A structure edit reaches the search only through `Optimizer.attempt` (which `Run.attempt`
and the default loop call): the macro's precondition, the edit itself, the mode's
protected nodes, the validator, and lowering. An edit that passes all of them is a
candidate; any other gets the first refusal's code and reason back. What an accepted
state is promised, on any graph shape:

- **It lowers.** The spine's lowering accepts it. A child whose parent lowers and which
  does not is refused `E-lowering`, with lowering's reason.
- **Forks pair with joins (V16).** A fork has one unconditional out-edge, to its join,
  and each join belongs to one fork. Branches are disjoint, end at the join or at a dead
  end, never lead back to the fork or past the join, and declare no shared facts, no fact
  a sibling's prompt reads, and no conflicting files (lowering and V16 read the same
  rules, `nn.validate.fork_branch_conflicts`). A gate in a branch reloops only inside
  it. A join is entered only from its fork's branches and waits only for nodes every run
  of their branch visits.
- **Reads are produced first (V6, V15).** A file a node reads is written by a node on a
  path from the start to a terminal. An op or a gate may read a file that is not there
  yet (an optional read), unless it lists the read in `required_reads`: a required read
  is written upstream on every path to it, and both runtimes refuse to run the node while
  one is missing. An agent's inputs are all required: its reads, and every `{{name}}`
  its prompts fill in that is not a knob, not in its `feedback_keys` and not inside an
  `{% if name %}` on the same name, are there on every path to it. A data pass's own
  files and facts stay in the pass. A `tool_policy` `none` or `refused` agent declares
  exactly one write. LiveMath's skill graph declares every read of its four ops as required.
- **Passes are closed (V12).** A data node's entry reaches its exit, which is not a gate
  and has no out-edge. A pass is entered only through its data node, never by an edge
  from the data node or from outside, and never leads back to it.
- **Verdicts are unambiguous (V5).** No two out-edges of a gate carry the same verdict.
- **Each agent runs its own prompt.** An agent node an edit adds gets its own
  `<id>__system_prompt` knob, a copy never binds the original's knob (`E-binding`), and
  every declared knob is read (V7).
- **Items reach the nodes without their answer.** A Task names the item fields only its
  grader may see (`Task.grader_fields`, default none). `current_item.json`, the file the
  graph's nodes read, never carries them, on either runtime; the grader gets the whole
  item; no knob shows a grader-only field. LiveMath hides `correct_choice`, `label`,
  `label_text`, `theorem` and `sketch`.
- **New agents run without tools, or sealed.** An agent node an edit adds gets
  `tool_policy: none` unless it lists tools from `workspace.SEALED_TOOLS` (the shell) in a
  `scratch` workspace, or declares `refused` (Claude Code's tools, each refused); any other
  ask for tools is refused `E-new-node-tools`. A seed step with `none` or `refused` keeps
  one of the two in every candidate. A sealed
  step's workspace holds copies of the files it reads, and every command it runs goes
  through `seal.runner_command`, set as DSH's local sandbox provider's `runnerCommand`:
  on Linux, user, network, mount and PID namespaces around a new root built from an
  allow-list (`seal.LINUX_READS` read only, the workspace read and write), the command
  running unprivileged in a nested user namespace, unable to make one of its own, so no
  mount can be undone; on macOS, a deny-by-default Seatbelt profile. It reads nothing
  outside its workspace and the system's programs (no other item, no grader file, no gold
  answer, no other process's environment), writes only its workspace, has no network, and
  starts with an environment of its own (no credential) and, on Linux, an empty session
  keyring of its own. On Linux the whole step (every command and all it starts) is capped
  at 8 GiB of memory, none of it in swap, and 256 processes (`seal_reaper.STEP_MEMORY_MAX`,
  `STEP_SWAP_MAX`, `STEP_TASKS_MAX`), by the first of these that works (`seal.step_cap`):
  1. a systemd user scope, where the person's user manager can make one and runs as long
     as the run does (the run is in one of the person's sessions or in the manager, or the
     person lingers);
  2. else a cgroup of the step's own, `refactory-seal-<hash>`, in the cgroup systemd
     delegated to the run (`seal_cgroup`). The first sealed step moves the run's own
     processes into a leaf, `<unit>/main`, and turns on the memory and pids controllers
     (cgroup v2 refuses that while a process sits in the cgroup), once, under a lock; each
     step's runner moves itself into its cgroup before the seal starts. The cgroup goes
     once its processes are killed and reaped: when the step is collected or its dispatch
     ends, else at the node's next dispatch or the run's end;
  3. else no whole-step cap: 128 processes and 8 GiB of address space per process.

  A command dies with the DSH process that started it. A manager that stops with the
  person's last session would kill a scope's commands mid-step, so a run outside the
  person's sessions (a system service, a container's shell) uses no scope; one that goes
  away anyway drops that step's later commands to the per-process limits, and the next step
  is probed afresh. **A run launched as a system service gets the cap through option 2 when
  it is launched with `-p Delegate=yes`** (for example `sudo systemd-run --unit=<name>
  -p User=<user> -p Delegate=yes ...`); without it the step runs with per-process limits.
  Each step's dispatch record says whether it had a whole-step cap and what it was, or why
  not (`whole_step_cap`, `cap`): `"a systemd user scope (...)"`, `"a delegated cgroup
  (memory.max=8589934592, memory.swap.max=0, pids.max=256) at <path>"` with that path in
  `cgroup`, or the reasons neither worked (no delegation, a missing controller, EBUSY). A
  runner that cannot join its cgroup runs the command under the per-process limits and the
  record says so; the step never fails for it. The step's limit files (`memory.max` and the
  rest) belong to the run's own user, so the cap holds only because the seal hides `/sys`
  and lets the command make no user or cgroup namespace of its own: a seal change that
  exposes either lets a step lift its own cap. The run's report says once when sealed
  steps ran without a whole-step cap. The runner waits on the seal and is told, on a descriptor the
  command never holds, when the command starts: a seal that fails before that (a
  session keyring, the sandbox, its own setup exiting 97, a failing `unshare` or
  `systemd-run`) is recorded beside the workspace for that one dispatch, and the step is
  a harness incident (`SealFailed`), never an answer from commands that silently did
  nothing. Whatever the command itself exits with is its own. Before its outputs are collected, every process still sealed in its
  workspace is killed (Linux: the runner and its PID namespace; macOS: `seal_reaper`), a
  workspace over 4 GiB is not collected, and each output is opened one name at a time
  relative to its folder's descriptor without following a link, so nothing it leaves or
  swaps in makes collection read outside the workspace. Each file it `reads` is copied
  in; a folder, the run directory itself, or a file the run directory lacks is refused.
  DSH's in-process tools (file, web) run outside the runner, so they are never listed.
  The step runs only on the dsh worker backend in `skip` mode, where the seal runs
  (`seal.available`); elsewhere it is refused, never run with less, and the request does
  not show a tool step. A node whose id the seed has keeps the seed's policy.
  **A Task's tool environment.** A Task may declare what its sealed steps' commands run
  with (`Task.tool_environment`, a `ToolEnvironment`: a summary in plain words and a
  function returning its checked interpreter). In an item's pass whose Task declares one,
  both runtimes (the walker's dispatch and the spine's `worker_node`, through
  `workspace.prepare`, from the pass's `.refactory/pass.json`) put that interpreter first on
  the command's PATH as `python3` and `python` (two-line scripts in a `tool-bin` folder
  beside the workspace) and bind read only only the folders it reports running from (its
  prefixes and the folder its executable resolves to, never one guessed from where it is
  named; `seal.interpreter_dirs`, `seal.tool_path`). A folder that holds or lies inside the
  run's roots (the run every item's pass is in, and the outer loop's root), refactory's own
  directory or a path the Task names as grader-side (`ToolEnvironment.hidden`;
  SpreadsheetBench names what model code may not see, `sandbox.hidden_paths`, its dataset
  among it), or that holds the home directory, is refused (`seal.refused_binding`, which
  the model-code sandbox uses too). A Task must list its grader-side data in `hidden`
  whenever its interpreter could sit near it: an interpreter installed inside the dataset
  with no `hidden` would bind the dataset. An interpreter that is missing or fails the Task's
  check fails the step; it never runs with the machine's python instead. The dispatch
  record says which (`tool_environment`). SpreadsheetBench declares the pinned interpreter
  its model code runs under (`interpreter.interpreter`, `SB_PYTHON`). A Task that declares
  none runs as before. Where the run offers a tool step, the request's operator lines (the
  proposer's and the analysts') state the summary as a fact.
  A mode's own step may list Claude Code's tools instead (`seal.CLAUDE_CODE_TOOLS`: `Read`
  and `Bash`, for a harness that runs Claude Code with `--tools Read,Bash`, as
  `spreadsheetbench/agent` does). It stays on its claude_code route, in `skip`
  (`bypassPermissions`) mode, and is refused on any other (`DshModelClient.
  for_claude_sealed`). Its workspace is made and sealed as above; the patched adapter offers
  and allows those tools only, loads no settings or MCP servers, and a `PreToolUse` hook
  runs each Bash command under the same runner (the runner, `--`, `/bin/bash -c` and the
  command) and refuses a Read whose real path is outside the workspace (or Claude Code's own
  folders for this session only, where it saves a large tool result for the model to read
  back; another session's of the same folder name is refused, and the session's own are
  removed with it), a Read of a path starting with `~`, and any other tool. It fails
  closed: a tool result for a call the hook never decided (a Claude Code that ignored it)
  is recorded as a seal incident and the step fails as a harness incident (`SealFailed`),
  never graded; Claude Code's own refusal of a call before any tool ran (an unoffered
  tool, input that does not validate, `<tool_use_error>`) is the model's error, which it
  sees and goes on from. A search never binds a step's route setting to a knob of its own
  (`E-route`): only to a knob the seed froze, at its value.
  Its prompt is sent alone (no execution contract: the harness's prompt names its files),
  its reply is its first output, and each later output is a file it may leave in its
  workspace, collected when it does and absent when it does not
  (`workspace.optional_writes`). Where the item's Task declares a tool environment
  (`Task.tool_environment`), its interpreter is `python` there too, with the Task's `hidden`
  paths refused as for any sealed step. A Read runs in Claude
  Code's own process, so on Linux the hook opens the file itself without following a last
  link, checks the opened descriptor's own path is still inside the workspace, and gives
  the Read a copy taken from it, beside the workspace (`<workspace>.reads/`): a link a
  sealed command swaps in after the check is never followed. On macOS the Read opens the
  resolved path it was judged by, so a link swapped in between could be followed. The
  copies go with the dispatch. Since `workspace.is_sealed` takes these tools, a step the
  search adds with them in a fresh workspace is judged as a sealed step on its route
  (`E-new-node-tools` when the run cannot run one, or when `new_step_tools` is off).
- **Protected nodes are untouched.** A mode names them in `Mode.protected_nodes()`
  (default none). An edit that removes one, changes its declaration or out-edges, moves a
  knob it reads, or lets a run finish without one that every run used to visit is refused
  `E-protected`. A new node may still go in front of one. A proposal's edits are judged
  together on the state they leave, so "remove a step, then put a code op in its place"
  is accepted even though the first edit alone would let a run skip a protected node;
  a bundle that does leave one skippable is refused, naming the bundle and the edit
  from which no later edit restores it (`[the n edits together; from edit k (op) on,
  ...]`). The optimizer's request lists them.

### Code nodes, verdict gates and `parallel`: composing the four primitives

The graph has four kinds of step: agents, code, gates and forks. An optimizer composes
them freely through edits. Before this change, a new op or fn gate could only reuse a
`module:function` that an existing node already named (V8). So an edit could not add code
or a gate, and a 2-branch fork took about six edits against a default cap of four. Three
generic callables in `refactory_dsh.snippet` and one macro close that gap:

- **Code op** (`"call": "refactory_dsh.snippet:run"`, with `code`): Python that defines
  `main(inp)`. `inp` is `{"files": {each declared read that exists: its text}, "facts":
  {each name in its inputs: its value}}`. `main` returns `{"facts": {...}, "files":
  {...}}`, and each one must be declared in the node's `produces` / `writes` (anything else
  fails the node). An edit that adds a code op binds its code to the node's own
  `<id>__code` knob, the way a new agent gets `<id>__system_prompt`. So one edit adds the
  node and its code, and a later `set_knob` rewrites the code alone.
- **Code gate** (`"evaluator": "refactory_dsh.snippet:gate"`, with `code`): `main(inp)`
  returns `{"verdict": <one of the gate's out-edge conditions, or halt>, "reason": <text>}`.
- **Verdict gate** (`"evaluator": "refactory_dsh.snippet:verdict"`, no code): the verdict
  is read from the gate's first `required_reads` file, or else its first `inputs` fact.
  That is whatever an agent or a code op upstream wrote there. Leading markdown or quotes
  (`**`, `#`, `>`, `"`, `:`) are skipped, and the word is matched against the
  out-edge conditions in any case. The verdict is the text's first word when that is an
  answer, and the rest of the text is the reason. Otherwise it is the last non-empty
  line, when that line is an answer alone (`proceed`, `proceed.`, `**proceed**`) or an
  answer then `:`, `—`, `–`, `-` or `.` and more (`> reloop — show the step`); the reason
  is the text before that line, then what follows the separator. That is the usual
  "reason first, verdict last" review. Nothing in between is read: "Do not proceed" names
  no verdict, and neither does "I would not proceed; reloop", nor a last line "reloop if
  unsure". A line that is a list item (`- Halt: no`, `1. proceed`) is never a verdict,
  first or last, and neither is a code fence (a verdict inside a fenced block). Either
  may carry a `Verdict:` tag before its word (`VERDICT: reloop — row 4 is wrong`); the
  word after the tag must be an answer, so `Verdict: do not proceed` names none. When
  neither the first word nor the last line is an answer, the node fails with an error
  naming both and the answers (in an outer-loop run, that item's run fails). So does a
  text whose first word and last line name different verdicts, alone or with a reason
  ("Halt? No. ...", then `proceed — nothing to fix`): neither is picked. This is how an
  agent decides a gate: a reviewer agent writes `proceed` or `reloop`, followed by why,
  or its review and then the word on the last line.
- **An agent's answer that names no verdict is asked again** (`node_retry.settle_verdict`,
  both runtimes: the walker's agent visit and the spine's worker both deliver through
  `node_retry.deliver`). When the agent whose first write is a verdict gate's first
  required read answers with no verdict ("Let me inspect ...", "I found ..."), it gets one
  fresh call with no tools (a client that cannot drop its tools is not asked), quoting its answer, for the word alone. The word it answers is
  written first in the file, with a line saying it was asked, above the answer, which stays
  the reason a reloop hands back. When that names none either, the gate takes its
  declared way on when its loop cannot settle -- its `proceed`, when `on_exhausted`
  resolves to `continue` (a `loop`'s gate in a data pass) -- and the file says so;
  otherwise (`fail_item`, `halt`) the gate fails as above. Each case is a
  `verdict_reasked` event, and the re-ask is one of the item's model calls. Not asked: an
  answer naming two verdicts, and an agent two verdict gates read. The judge a `loop`
  adds is told to put the word alone on its first line, with an example, so this is rare.
- **Answers a gate may give:** each out-edge condition, and `halt`. V5 refuses a code or
  verdict gate whose out-edge condition is not a single word (`needs work`, `ok.`), so the
  edit is refused instead of every run failing when the gate answers. The
  router (`route_verdict`, the spine's `Spine.verdict`) takes `halt` with no halt edge as
  the end of the whole run, so a code or verdict gate may answer it too. `proceed` with no
  proceed edge is not offered: the router would send it down an unconditional edge, and a
  gate has none (V5).
- **`parallel`** (a macro with fields `target` and `branches`): 2-8 new agent or op nodes
  run at once after `target`, between a fork and a join. The join leads on to target's old
  successor. Branches must write distinct files and set distinct facts; otherwise the edit
  is refused before anything runs, and V16 holds the result. The successor's declarations
  do not change, so nothing reads the branches' outputs until an edit says so: insert a
  node after the join that reads their files or facts, or use a branch's fact as
  `{{name}}` in a later step's prompt knob. Each branch gets its own knobs, as any new
  node does. The fork and join ids (`<target>_fork`, `<target>_join`) avoid every node
  and branch id.

A reloop delivers the gate's reason to the step it sends control back to, as feedback.
This is the existing `with_feedback` path, on both runtimes. The gate's `max_iterations`
bounds how often a reloop can happen (V10). A gate asked to reloop once more than that
does what its `on_exhausted` says, the same on both runtimes (`Graph.on_exhausted`, which
the lowering hands to the spine):

- `continue` takes the gate's `proceed` edge, so the item goes on with its last attempt
  and is graded as it stands. V5 refuses it on a gate with no `proceed` edge.
- `fail_item` fails only the data-pass item the gate is in, as a failed node does: the
  item gets a failed record and its siblings and the run go on.
- `halt` halts the whole run, so no later item runs.

Undeclared, a gate inside a data pass continues (or fails its item when it has no
`proceed` edge), and a gate outside one halts, as before. Outside a pass there is no item,
so `fail_item` halts there too. So a check-and-retry loop the optimizer adds can never
stop the evaluation of a whole candidate; only a graph that declares `halt` does that.
Design mode's gates are outside any pass, so they halt as before.

`loop` also works on the last step of a pass (a step with no out-edge): it first adds a
no-op step after it (`refactory_dsh.nn.loops:loop_end`, which becomes the pass's exit),
and the gate's `proceed` edge leads there. Each of the three callables is an ordinary
node callable, and both runtimes invoke it the same way: the spine through
`python -m refactory_dsh.run`, the walker in its forkserver child. The node's declaration
(code, inputs, labels) is built from the graph in one place (`lowering.snippet_spec`), so
the two runtimes cannot disagree.

**The sandbox.** The sandbox is the security boundary. A code node's code runs under
these limits:

- `unshare -Urnmp --fork --kill-child --mount-proc`: its own user, network, mount and PID
  namespaces. There is no network, and a fresh `/proc` shows only the sandbox's own
  processes, so no host command line or environment is readable.
- `no_new_privs`, set before anything else runs.
- An empty tmpfs over `/home`, `/root`, `/tmp`, `/var/tmp`, `/dev/shm`, `/run` (and
  `/var/run`), `/var/lib`, `/mnt`, `/opt`, `/proc/sys`, and the run and project
  directories wherever they are. So no service socket and no person's or run's file is
  reachable.
- `/usr/bin/python3 -I -S`: the standard library only.
- JSON on stdin and stdout.
- A fixed environment, nothing from the parent: `PATH`, `HOME` and `TMPDIR` (`/tmp`), and
  `LANG` and `LC_ALL` at `C.UTF-8` (`snippet.LOCALE`); no knob, no node manifest, no
  credential. macOS has the same names, with `HOME` and `TMPDIR` in its scratch directory.
- Limits of 512 MB of memory, 10 CPU seconds, 1 MB files and 32 processes. A limit that
  cannot be set fails the node.
- 10 s of wall time for the code, counted once the sandbox has started (its driver says
  so first). After that the whole process group is killed, and the PID namespace with
  it, so nothing the snippet started outlives it. Starting the sandbox has its own
  allowance of 60 s (`snippet.STARTUP_S`); running over that is the sandbox being
  unavailable, reported as such, not the code running over.

The snippet never gets the context, the run directory, other facts or the knobs. The
wrapper writes its outputs through the context, so declared writes and facts are still
enforced. The host's `/etc` and `/usr` stay readable (the interpreter needs them).

**On macOS**, which has no namespaces, the sandbox is Seatbelt: `/usr/bin/sandbox-exec`
with a deny-by-default profile (`snippet._seatbelt_profile`), running the interpreter
refactory runs on, `-I -S`, in one process:

- No network of any kind (TCP, DNS, Unix sockets).
- Reads only of `/` itself, `/dev/null`, `/usr/lib`, `/System/Library`, the interpreter,
  its shared library, its standard library and a fresh scratch directory (stricter than
  Linux, where `/etc` and `/usr` stay readable). Homes, keychains, `/tmp`, runs and
  projects are refused, not just hidden. A standard library that holds the home directory
  is refused.
- Writes only to the scratch directory and `/dev/null`. The scratch directory is the
  code's `HOME` and working directory, is held to 8 MB and 1,024 entries (Linux's tmpfs
  size), and is deleted after the step.
- No other process: fork, exec (only the interpreter itself may start), signals and other
  processes' information (their arguments and environment, the process list, their paths)
  are refused, so the process cap is one and no process is visible but its own. IOKit
  registry properties (hardware identifiers such as the serial number) are refused too.
- The same fixed environment, 10 CPU seconds, 1 MB files and 10 s wall clock (its process
  group killed).
- 512 MB of memory kept by a watchdog on the process's footprint, polled every 20 ms
  (macOS does not enforce `RLIMIT_AS`): the code is killed within about one poll of
  passing it, so it can briefly hold a little more.

System V IPC (message queues, shared memory) is reachable on both platforms (Linux's
sandbox has no IPC namespace either), and an object a step makes outlives it; closing
that is a follow-up for both.

The sandbox fails closed. It is unavailable when `unshare` or the system Python is
missing (on macOS, `sandbox-exec`, or an interpreter whose install holds the home
directory), or when the probe snippet does not run (`snippet.available()`). In that case a
code node fails, the request does not describe code nodes, and an edit that adds one is
refused `E-code-nodes`. The probe's answer, passing or failing, is kept for 5 minutes
(`snippet.PROBE_CACHE_S`) in a per-user file every process reads, so a busy machine pays
one probe, not one per op; and one request's answer decides both whether it describes
code nodes and whether it refuses one (`ProposalContext.sandbox`). The answer only says
whether to try: code still runs only inside the sandbox. A failed code op is retried once, as every op is: always on the
spine, and on the walker when recovery is on or the step has a fallback. A snippet is pure, so the retry changes
nothing but time.

**Checks before anything runs.** V18 is defence in depth; the sandbox is the boundary.
It checks the code statically, without running it. The
code must parse, define `main` and be at most 4096 bytes. It may import only `re`,
`json`, `math`, `collections`, `itertools`, `statistics`, `fractions`, `unicodedata` and
`string`. It may not use `open`, `exec`, `eval`, `compile`, `__import__`,
`getattr`/`setattr`/`delattr`, `globals`/`locals`/`vars`, or any dunder name or dunder
attribute. Attribute names are allowlisted: the public methods of the builtin value types
and of what the allowed modules hand out, plus those modules' public names that are not
themselves modules (`re.enum`, `json.decoder` and `statistics.random` are refused). String
formatting is refused (`format`, `format_map`, `string.Formatter`, `string.Template`),
because it reaches attributes by name where the dunder ban cannot see it. `inputs` join V15 (each one is produced upstream on every path) and V17 (they
count as consumed, so grader-derived inputs are refused). An edit whose code holds a value
only the grader may see is refused `E-secret`, without echoing the value. Such a value is
a train item's grader-only field, such as its answer (`task.grader_secrets`), and the
comparison ignores case and whitespace. The scan is best effort: it catches a value
pasted into code, not one rebuilt from pieces. It skips values under 8 characters, such
as a single-letter choice label, because that would refuse ordinary code. The control
that holds is that grader fields never reach a code node's inputs: V17 refuses
grader-derived inputs, and items reach nodes without their grader fields. The scan covers
code only; scanning prompts is a follow-up.

**Turning it off.** Code nodes are on by default wherever the run permits structural
edits. `allow_code_nodes` off (`LoopConfig.allow_code_nodes`) refuses every new code node
with `E-code-nodes` and leaves code nodes out of the request. Verdict gates and `parallel`
stay, because they run no optimizer-written code. A run that keeps the default produces
the same digest as before, so it still resumes.

**What the optimizer is told.** The request's "How nodes compose" section
(`optim.base.composition_section`) describes the four kinds: what each reads and writes,
how a gate gets its verdict, how loops and forks are formed, and what happens when a call
runs out of output or crashes, as facts (with `structure_guidance` on, one generic
paragraph on what makes a new step pay off is added); each operator's own example is on
its line under the operations. Code nodes appear in the section only when the run
offers them.

**What this graph allows.** The reference also carries facts about the edited graph,
worked out once per request by the loop (`Loop._graph_facts`, `optim.base.graph_facts`,
`ProposalContext.graph_facts`): what `"sees": ["task"]` gives a new step, what a new
branch of each fork can see (`name@maker`, `(+knob k)` for an output that carries text
knob `k`), and for each step whether removing it, replacing it by one step that sees the
task, or merging it with the step after it is refused, in the attempt's own words
(`Run.mechanics` on the edited candidate, without the code dry run). Accepted edits are
not listed. A fact that cannot be worked out (the attempt raises, the graph or its task
inputs do not read back) is said in its row, `not worked out (<error>)`, never left
out, and journaled as `graph_facts_not_worked_out` with each failure.

### Wiring blocks, repair and checks before scoring

Writing and wiring a structural edit is mechanics; what to change stays the proposer's
call, and nothing below changes what a proposal asks for. All of it sits on the shared
path every outer loop's proposals take (`Run.attempt` and `Optimizer.attempt`, the
model proposer's retry), so every strategy gets it.

**Two plain wiring ops** (`refactory_dsh.nn.operators`), ordinary node callables that run
the same way on both runtimes:

- `collect` (`"call": "refactory_dsh.nn.operators:collect"`): reads the files the node
  lists in `reads`, each one optional, and sets its one `produces` fact to their text,
  one `### <file>` header per file. A file that was not written is said to be missing
  (a failed optional branch, a step with no answer) instead of failing the step; a file
  over 40,000 characters, or a binary one, is shown as its path and size. This is how
  files reach a model step as one `{{fact}}`.
- `file_text` (`"call": "refactory_dsh.nn.operators:file_text"`): sets its one `produces`
  fact to the whole text of its one read, which it requires (both runtimes refuse to run
  it while the file is missing). No header and no length cap.
- `select` (`"call": "refactory_dsh.nn.operators:select"`): its first read holds a label
  (the first word, or the last line alone, as a verdict gate reads one); the label names
  another of its reads by file name or stem, and that file is copied to the node's first
  write (and its fact, when it declares one). A label naming no file fails the step.

Neither is prescribed: no combiner, vote or normalisation is built in, and a proposer
that wants a vote writes it as a code step.

**What each node has.** The request's table of what each node can use writes each fact
and file as the pipeline view does (`name@maker`, `@run` when no step makes it), so a
fact has one label everywhere. Nodes with the same row share it, and a row that holds
all of another's names is said as that row plus the rest ("as at `X`, plus ..."). A
step's input is no longer mistaken for its output. The composition text says an agent without tools sees its prompt and the
files it lists in `reads` (pasted in after the prompt), as both runtimes deliver them.
`nn.operators.place_output` puts a new step's fact into the prompt knob of the next model
step downstream (or a named one), and says where; the core operators below place their
new steps' outputs the same way.

**Mechanical fixes, said** (`optim.repair`). Made by the attempt path with no model call,
only where what the proposal meant is unambiguous; the candidate's edits are the fixed
ones (so they replay to its state), its `repairs` name each fix, and the optimizer trace
gets a `repair` line:

- an edit's `target` (or `first`, `second`, a core operator's `step`, `after`, `before`
  or `fork`, a `remove_node`'s `id`, an edge's ends) that names a file is read as the step
  that writes it, when exactly one step does;
- a new node whose id is taken gets a fresh one, when nothing else names that id. When the
  id is the edit's own `target`, `first` or `second` (which may mean "replace this step",
  something the language does not do by adding one), or another edit of the proposal names
  it, the edit is refused `E-node` with why;
- in a bundle, a `set_knob` to the value the knob already holds is dropped;
- a `{{name}}` an added or changed step fills, where nothing makes the fact `name` and
  exactly one file there is called `name` (or `name.<ext>`), gets a `file_text` op before
  the step that sets `{{name}}` to that file's whole text. Not for a fork's branch or a
  join's source, and not when the op would rewire a protected step (the same edit written
  by hand would be refused `E-protected`): then the validator refuses the slot (V15).

Anything else is refused with the exact reason. A `set_knob` patch entry whose target is
not in the knob, or is empty where its action needs one, is now refused `E-patch`, naming
the entry and its target, unless the patch says what to do then (`config.on_missing`, as
SkillOpt's patches do); before, it was skipped and the rest applied. None of these fixes
has a switch; they act only on proposals that would otherwise be refused.

**The smoke check** (`E-smoke`, the default loop, every selection). After the validator
and the integrity judge, a new candidate is run on up to two of its parent's train items --
the first (by item id) the parent answered wrong without an error, and the first it
passed -- with one trial,
gold feedback off and the seed its train run will use, in `runs/<id>/occasions/smoke_<n>`,
through the run's evaluator (the walker, or the spine through the lowering). An item that
fails with an error (`optim.base.pipeline_item_errors`: `<node>: <Kind>: <message>` on
both runtimes), or a run that fails before any item, refuses the candidate `E-smoke`,
naming the error, the step and the item; it is a mechanics refusal, so the slim repair call
below may fix it, and the fix is smoked again. An interrupted run, a harness timeout or
incident, and a spent budget are inconclusive and pass; with no evaluation left
(`max_evaluations`) it does not run. Its items count as rollouts (toward `max_rollouts`,
which it never exceeds), not as an evaluation; its records are no
train records (no item history, no traces). Journaled (`smoke`), so a resumed run never
smokes a graph twice. It covers every built-in strategy and the population optimizers and
pickers (their proposals all go through `Run.attempt`); a custom strategy's proposals
(the SkillOpt port's) are not smoked. The item history below reaches every strategy that
builds the default request (`Loop._context`).

With `batch_size` > 1, a round's smoke checks run concurrently
(`Loop._smoke_check_batch`): `install` defers the check while each proposal passes
validation and integrity, then the batch is smoked through a `ThreadPoolExecutor` under the
run-wide item limit (`max_items_in_flight`; the walker's adaptive gate can only
lower concurrency below this ceiling — set it to the most the backend can hold and
the gate finds the working level via AIMD, backing off on rate-limit/overloaded
errors or per-item latency rise) and the same stop-event machinery
`Run.evaluate_many` uses, up to `max_concurrent_evaluations` at once. A candidate that
fails is refused `E-smoke` and sent to the slim repair call; a repaired candidate is smoked
individually. `batch_size` 1 keeps the sequential path.

**The wiring review** (every strategy's proposals, through `Run.attempt`). A proposal
that applies and validates, but whose edit adds wiring warnings (`W-unread-output`,
`W-reloop-target`: its new or changed steps judged against its parent, less what the
parent already had), is shown them before anything judges, smokes or evaluates its
candidate (`Loop._wiring_check`): one slim call of the repair call's shape
(`repair.wiring_request`), whose answer changes the wiring or keeps the change and says
why. A fix that passes every check a proposal must is the candidate; a refused fix, a kept
change or an optimizer that asks no model (`Optimizer.review_wiring` returns `None`) keeps
the candidate as proposed. A warning is never a refusal. Said in a note on the candidate,
the trace (`wiring_review`, `wiring_outcome`) and the journal (`wiring_review`, so a
resumed run asks no candidate twice). A text-only edit changes no step's wiring and is
never asked about. A step another took over (`insert`'s `takes_over`) that still runs
with its output unread is named so in its warning, with the two ways out.

**The slim repair call.** A proposal refused for how it is written -- a validator rule, a
precondition, an edit's shape, node text, a binding, a knob, a patch target, lowering,
`E-gate-kind`, `E-code-run` or `E-smoke` -- goes back to the model proposer with the
reasons and only what fixing it needs: the proposal as written (rationale and prediction
included), the pipeline's nodes, edges and what each node has, the current text of each
knob it edits, the node schemas, the rules and the operations. No trajectories, history
or framing. The answer is the fixed proposal only, and it keeps the original's rationale
and prediction. A refusal about the idea (`E-integrity`, `E-noop`, `E-duplicate`), a
run's policy (`E-protected`, `E-frozen`, `E-policy`, tools, code nodes off), the
grader-side rule V17, or the change cap (`E-too-many-edits`: which changes to drop is the
proposer's call) is never sent. At most 2 slim calls per refused proposal and 3 per epoch
(`repair.REPAIR_CALLS_PER_PROPOSAL`, `REPAIR_CALLS_PER_EPOCH`); a fix goes through every
check a proposal does. When they produce no candidate, the last fix's refusal is kept with the
proposal's reasons (marked "the proposal as a slim repair call fixed it"), so a refusal of
the fix -- an integrity veto, say -- reaches later requests, and the loop asks again with
the full request, as before; that request now shows the latest refused proposals as
written under "Why your last proposals were refused". The trace records each call (kind `repair`)
and its outcome (`repair_outcome`); the refusal is journaled with `repaired: <candidate>`;
the epoch line reads `refused N (...), repaired M (...) in K repair call(s)` (a repaired
proposal counts once, among the accepted) and says how many accepted candidates carry
mechanical fixes. A repaired refusal is counted as repaired, not refused, in the run's
refusal tallies (`refusal_codes`, `refused_total`, the report's `rejection_codes` beside
`repaired_codes`) and carries `repaired` in `rejections.jsonl`; a portfolio round counts
the fix's edit level. Each epoch's call count is journaled (`repair_calls`), so a resumed
run keeps the bound. `Optimizer.repair` makes none by default; the `autoresearch` proposer
makes the slim call, and any optimizer may override it. `Optimizer.propose_valid` repairs
the same way (it has no production caller; strategies go through `Loop.install`).

**Checks before scoring** (`optim.checks`), after the validator and lowering accept a
state:

- `E-gate-kind`: a gate a person or an agent answers (`gate_kind` `user` or `agent`) that
  the edit adds, or turns an existing gate into, is refused: an outer loop's candidates
  run headless, nobody answers it, and every item reaching it would fail, on both
  runtimes. The node schemas such a request shows leave both kinds out and say why. The
  parent's own gates are not judged.
- `E-code-run`: each code node the edit adds or changes is run in the sandbox on up to 3
  of the parent's recorded items (the files and facts its run left in
  `runs/<parent>/passes/<data node>/<item>/`, or the run directory for a node outside a
  pass). Code that raises on them, or returns what its node cannot use, is refused with
  the error, the line it failed at and the inputs it had. When nothing can be run -- the
  parent kept no recorded items, an input is made by a step the candidate adds, the node
  is in a data pass and reads facts (an item directory does not reliably keep its item's
  facts: on the walker its `facts.json` is the run's, copied when the pass began), or
  there is no sandbox -- it is skipped and the candidate's `notes` say so (journaled, and in the
  proposal record's `checks`).

A knob only a split step read is no longer judged by `split`'s precondition: the
proposal's later edits may remove it or give it a reader, and the end state is held to V7
as every rule is.

**Turning it off.** Nothing here is a setting. A run whose proposals never trip these
rules behaves as before; the fixes and checks act only on proposals that would otherwise
be refused or fail every item.

### The core structural operators: one line, wired by the system

`refactory_dsh.nn.core_ops` adds ten operators to the edit catalogue, each a macro over the
same seven primitives, checked by a precondition and validated like any edit, so every
outer loop gets them through the one attempt path. They say nothing about what a step is
for. The proposer writes what kind of step (`agent`, `code`, or `op` with a `call`), where
(a step id) and its text (a prompt, or code); everything else is optional:

| operator | one line | what the system does |
|---|---|---|
| `insert` | `{"op": "insert", "after": "<step>", "kind": "agent", "text": "..."}` (or `"before"`; `"takes_over": "<earlier step>"`) | a fresh id; the new step sees what the step it sits after sees plus that step's outputs (before a step: what that step sees; `"before"` puts it on every edge into that step, so `sees` must name only what every path carries there); its output is wired as **Wiring** below says; before a fork's branch, it takes the branch's place |
| `remove` | `{"op": "remove", "step": "<step>"}`; on a gate, `"keep": "<verdict>"` | predecessors to successor; a fork's branch leaves the fork's targets and the join's sources, and a fork left with one branch is folded away; an operator's own helper steps (its collect step, a loop's judge) go too, so do the slots it put in other steps' prompts and the knobs only it read; refused with the exact reader when a step still needs what only it makes. On a gate, the kept verdict's path stays and steps only the others reached go |
| `parallelize` | `{"op": "parallelize", "steps": ["A", "B"]}`, `{"steps": ["A"], "copies": 2}`, or `{"after": "X", "new": [{"kind": ..., "text": ...}, ...]}` | consecutive steps (neither reading the other's output), a step beside copies of itself (agents only), or new steps, between a new fork and join; copies' and new steps' outputs are wired after the join as **Wiring** below says |
| `serialize` | `{"op": "serialize", "fork": "<fork>"}` | the branches one after another in their declared order; the fork and join go |
| `branch` | `{"op": "branch", "fork": "<fork>", "kind": ..., "text": ..., "optional": true}` | a new branch: the fork's targets, the join's sources and edges; given `optional`, its first step binds it to a knob of its own (`<step>__optional`), which `set_knob` moves; it sees what the fork's predecessor sees and makes; its output is wired after the join as **Wiring** below says, guarded (`{% if %}`) when `optional` is given; `tools` as `insert`'s |
| `rewire` | `{"op": "rewire", "step": "<step>", "sees": ["task", "<step id>"]}` | what an agent or code step sees: `task` is the task's own input, once, as the model steps receive it (never a step's output or a knob's text: an op's output carries the knobs it declares in `knob_outputs`, else every knob it reads), a step id that step's outputs; slots for what it no longer sees leave its prompt knob, new ones are added; same id, outputs and knobs. With `text` (agents only; without `sees` it keeps what it sees; a slot it would not be given is refused) the step also gets those instructions in place of its prompt, so a fork's branch or a join's source whose whole prompt is another step's output can work from the task alone and stay in its fork (`split` cannot replace one: the new id would have to follow into the fork's targets, the join's sources and the role names its readers resolve by) |
| `loop` | `{"op": "loop", "step": "<step>", "judge": "agent", "text": "<what to check>"}` (judge `code`, or a `module:function`) | a judge after the step (an agent whose reply a verdict gate reads, a code gate, or an fn gate) that sends it back with the reason; `max_iterations` (optional in the edit, 2, 1-5) is a knob of its own afterwards (`<gate>__max_iterations`); never a gate a person or an agent answers. An agent judge takes `tools` as `insert`'s step does (sealed, with the files it sees -- without `sees`, in the per-item part, the item's input files too -- and the Task's tool environment; `E-new-node-tools` where a step cannot be sealed); its reply still starts with the verdict. A copy of a sealed tool step (a step with no text after one, `parallelize` copies, a route's default `revise` way) stays sealed with its files. The written-out form (`target` and a `gate` node) stays |
| `route` | `{"op": "route", "after": "<step>", "judge": "agent", "text": "...", "to": {"<label>": "<step id>" or {kind, text}}}` | a judge and a gate after the step, one labelled edge per route; new steps rejoin at the step's old successor, their outputs read only when there; an agent judge takes `tools` as `loop`'s does, and its role, timeout and route from the step (the default `revise` way is a copy of the step). "Leads back" is judged on the run's forward flow, so a route inside a loop (a step a gate sends back to) may lead on; a way to a step enters through its own collect step |
| `split` | `{"op": "split", "step": "<step>", "into": [{kind, text}, {kind, text}]}`; one entry replaces it | the first takes the step's inputs, the last its outputs (file and fact names), the step and its prompt knobs go, a mode knob it also read moves to the last. The written-out form (`target` and two node objects) stays |
| `merge` | `{"op": "merge", "steps": ["A", "B"], "text": "..."}` | one step with A's inputs and B's outputs; refused when another step reads what A makes. A step's own collect step (folded into it in the view) goes with it; a sealed step's tools come along (a step with tools outside a sealed workspace is refused) |

**What a core operator holds to.** From the 2026-11-17 expressibility audit
(`audit/easy-dsl-gaps.md` on the lab):

- `insert` takes `takes_over: <step>`: the new step writes that earlier step's outputs, so
  what read them (what is scored) reads the new step's, and the step's own go under new
  names (`<step>.txt`, `<step>`) for the steps before the new one. "Several attempts and
  a choice" uses it, so the chosen attempt is what is graded. The step taken over must
  have run whenever the new one runs (a fork runs every branch, a route one), so a step on
  a sibling branch or a route's skipped branch is refused. Also refused: a frozen knob, or
  a knob a later step shares, that names its output; a step that names it in its code or
  feedback keys; an agent without tools taking over a step that writes two files; and,
  with the run's protected and grading nodes, rewiring one (`E-protected`).
- A `parallelize` copy is the step itself under a new id (`core_ops._clone_agent`): the
  same prompt, system prompt, role, limits and tools, each bound text in a knob of the
  copy's own with the same value, frozen where the original's is, and no knob the step
  lacks. It is sent byte for byte what the step is sent, on both runtimes, so it takes no
  `sees`.
- A step a bundle adds keeps the reader the bundle gave it: an edit of the same bundle
  that removes its last reader (a whole `set_knob` value dropping its `{{slot}}`) is
  refused `E-unread`, naming that edit; a new step whose output reaches no step is said in
  the candidate's "As built" (a step ending its pass or the run is not: the Task reads it).
- A field an operator would ignore is refused, naming the fields it takes
  (`core_ops._unknown_fields`). That covers a role or timeout on `insert`, a tool list
  (`tools` is true or false),
  and a field no step takes inside `new`, `into` or a route's `to`. `insert` lists
  `system`, which it takes.
- An operator after which a kept step would run, on some path, without an input it had on
  every path before is refused (`core_ops.lost_inputs`). An example is a route that skips
  the steps making what a later step reads. An agent's prompt is read: a `{{slot}}`
  inside `{% if name %}` is optional there, as the validator holds it (V15). An op or a
  gate is code that cannot be read, so it keeps every read and input it has, since it may
  need what it declares optional; only the slots of the knobs it fills honour their
  guards. A step whose inputs cannot be read is said, never skipped.

**Wiring.** Facts reach a model step as `{{slots}}` in its own prompt knob, files through
a `collect` step in front of it (so a missing or binary file is said, not a crash); a
code step gets both in `inp`. An agent's reply that is also its fact is handed over once,
as the fact. A new step's output (a file `<id>.txt` and a fact `<id>`) goes into the
prompt knob of the next model step downstream -- an agent whose task prompt is a knob of
its own, or an op that fills facts into exactly one text knob -- or where `"to"` says; with neither, the candidate says nothing reads it yet.
Every text an operator creates goes into a knob of its own (`<id>__task`, `<id>__code`);
every text has a default (the neighbour's, or a neutral line), so a strategy with no model
can apply any operator; ids, files and facts are generated, and the same operator on the
same parent makes the same state. Each operator counts as one change toward the cap.
The candidate says what was wired (`Candidate.notes`, "Wired by the system: ..." in the
request), including a new step whose output no step reads yet.

**Tools.** A copy of a step that uses tools (a `parallelize` copy, or an `insert`/`branch`
whose default is a copy of one) keeps its tools only in a fresh workspace of its own
(`scratch`): the attempt path lets a new agent run with the same tools a step of the seed
runs with when it works in such a workspace (`E-new-node-tools` otherwise; a step listing
its own tools runs sealed instead). A step that uses tools in the run directory is not run
beside a copy of itself, rewired or merged; the refusal says to give it a workspace. A step
of the seed keeps its own tool rules (a `refused` solve step stays refused), but a step an
edit adds may still have tools, and the request says so. `new_step_tools` off
(`LoopConfig.new_step_tools`, on by default; an ablation) offers no tool step and refuses
every new agent step with tools, `E-new-node-tools`, naming the setting. A run that keeps
the default produces the same digest as before, so it still resumes.

**Item files.** A Task may lay files into each item's pass under fixed names
(`Task.item_files`, `{role: path}`, e.g. SpreadsheetBench's `{"input": "item/input.xlsx"}`).
The data node declares each in its `writes` (V12), so any step of the pass can read one:
a step names it in `sees` (or names the data node). A new sealed tool step inside a pass
whose inputs the proposal does not name (no `sees` for a core operator's step, no `reads`
in a node object written out whole) is given the pass's item files in its declared
`reads` by default (`core_ops._with_item_files`, `core_ops.default_item_inputs`; the edit
recorded holds them), so it gets a copy of each in its workspace. A default, never a
limit: a step whose inputs are named keeps exactly those, and a rewire sees exactly what
it says. The candidate's notes say, for each sealed tool step the proposal adds or changes
in a pass, `<step> (tools, in the per-item part) has the item's input file(s) ...` or
`... does not see the item's input file(s) ...`. A tool step outside a pass, or a step
without tools, gets nothing it did not name. An op opens one through `ctx.item_file(role)`, which refuses (at run time, on
both runtimes) a file the op does not list in its `reads`, as do the context's
`read_text`, `read_json` and `exists`. An item file is what the item gives its solver,
never its answer: a path the grader reads or writes is refused when the Task is checked
(names compared case- and width-folded), `item_files` is a class attribute read the same
way everywhere, and `setup` must lay each as a regular file of its own (a symbolic or hard
link is refused and fails the item); grader-only fields stay out of the pass as before.

**Saved states of an earlier version.** A mode may upgrade a state an earlier version of
it saved (`Mode.upgrade_state`): only declarations its own ops now need, never what an
edit chose. Both runtimes apply it (`Mode.load_state_dict` on the walker,
`dsh_runtime.evaluate_on_dsh` on the spine), warn, and record each change in the run's
`.refactory/state-upgrades.json`. SpreadsheetBench uses it so a candidate saved before
its input was an item file (its protected data node does not declare `item/input.xlsx`)
declares it and runs as it did; a state this version saved is never changed. The pipeline view's
`per item` line names each item file and the steps that read it.

**`to` an agent whose prompt is no knob.** `insert` (and `branch`, `map`) with `to` naming
an agent step whose prompt is a template rather than a knob (SpreadsheetBench's
`solve`, whose prompt is `{{solver_prompt}}`, a fact `frame` builds) re-slots that step's
prompt in place, as `rewire` does: a `## <Fact>` section with the new step's `{{fact}}`
goes after it, and the prompt becomes the step's own `<id>__task` knob. A frozen knob
stays frozen: `to` naming one is still refused (`E-wiring`).

**Each kind tried, against the noise.** A kind tried once with a small result read as a
run-long ban: after one loop broke 2 items, S1-s43's note said "AVOID loops"; S4-s44's,
after one branch, "DON'T add more parallel analysis branches". Yet one of S1's 17
validation items is 0.059 of the validation mean, so a single try is inside the noise
either way. The memory call now gets, per kind tried, the tries and each one's train
fixed/broken counts and the gate's word, with the noise they sit in: one validation item's
share (`1/|val|`, from the split) and, when the run re-scored the parent, how far its train
score moved (`memory.kind_tally_lines` then; now `memory.change_tally_lines`, per change,
below). The counts are said there once; the tried entries keep their edits and score.
`MEMORY_SYSTEM` then said a kind tried once inside that noise is no evidence against the
kind (now: lessons per change, below). The proposer sees the same tally,
kept with the note it was written from, beside the note (`memory.request_lines`).

**Each change tried, not each kind.** The noise rule did not cover a clear single
result. In S1-s45 round 3 one loop (an agent judge after `solve` checking for a
"maximalist trap / fabricated authority", at most one send-back) fixed 1 train item and
broke 7; the note then filed "Verification loop (judge that sends solver back): NET
HARMFUL", and the next proposal cited the memory against keeping any loop. A loop is a
shape: what it does depends on what its judge checks, which step it sends back, its
limit. So the memory call now reads each change by what it was: "What was tried this
epoch" gives each change's edits whole, the text it gave a new step or judge included,
and a knob's changed lines against its parent (`memory.edits_text`, one line, at most
1500 characters per change, the section at most 16000), plus where each step it added
sits and what it sends back (`feedback.placement_lines`: `new gate solve_check after
solve: reloop -> solve, proceed -> ...; sends back at most 1 time`). The tally groups by
the change itself (`memory.change_tally_lines`, by `feedback.change_label`), the kind
only a label in its line, as the run ledger does. `MEMORY_SYSTEM` (since the
factual record) asks for each change tried -- what it was, whether it was kept and why,
which items it fixed and broke -- and judges no kind of change at all; a result inside
the noise is weak evidence even about the change itself. SkillOpt's own port (`refactory_packages/skillopt`) builds
its own prompts and is unchanged.

**How a structural edit moved its items.** A child's counts ("1 fixed, 8 broken") say
that an edit moved items, not how. For a child whose graph has steps its parent's lacks,
the records say it (`optim.edit_effect`): for its broken and its fixed items, which of
those new steps ran on them, what each new gate answered (an item counted under each
verdict it got at least once), which step the child called more often than the parent did
on the same item and -- where the mode's Task reads a reply as an answer
(`Task.reply_correct`, found by `task.reply_judge`) -- of those, on how many the first
reply was already right and then changed to a wrong one, or was never right. A reply the
Task cannot read, a reading that fails, a Task that reads no reply and an item whose
parent run failed are each said, never dropped. It is computed from the records, with no
model call, and it is generic: steps are compared by name, verdicts are the gates' own,
and only the Task reads a reply. "What the last edit changed" shows it under each child's counts (a rejected
child too), and memory's "What was tried this epoch" under each structural change. On the
stopped S1-s45 run the loop broke 8 items; on 5, the solver's first reply was right before
the judge sent it back.

**The request.** Under "The operations you may use" in the reference, after the
written-out operations, one line and one example per structural operator, with this
graph's ids. The answer format asks a structural proposal for `addresses` (the failure,
citing steps and items by id), `flow_change` (which step sees what) and a checkable
`prediction`; one missing them is judged anyway and marked (`reasoning_missing` in its
proposal record). "What the last edit changed" puts each child's prediction beside a
mechanical check: what happened to the items it names (fixed, broken, score up or down,
unchanged) and the steps it names (how many items a step's reply changed on, or that it is
new or gone). Two facts are said in numbers: "Time per item" (how long the edited
candidate's train items took each -- median, 90th percentile and
longest, from each item record's own `duration_s`, which both runtimes stamp from the
item's pass starting (`items.item_duration`), over the items the harness did not time out;
never its wall time over its items, which its slowest item sets), and cost: cost is not a
reason for or against a change.

**A harness timeout is not a target.** An item the harness ended for time
(`base.harness_timeout`: an `error_kind`, or a step's `missing_steps` cause, of `timeout`
-- a session ended on inactivity, the item deadline -- or `harness_incident`, a harness
fault, which is rerun and then not scored at all (see "A harness incident is rerun"); a
session still writing at the backstop, `backstop`, is the model's failure and a target;
never read from an error's text) still scores what it scored, 0, but no request reads it as the
pipeline's doing. "Item results" lists it once, by id, as `HARNESS_TIMEOUT`; it is in no
error row, no item shown in full, no time and no analyst's batch, and the analysts are told
not to propose retries or any other change aimed at harness timeouts (a retry, check or
loop aimed at a wrong answer is not restricted). A wall a step declares
(`timeout_s`, `declared_timeout`) is the pipeline's design and an ordinary failure. "How nodes compose" says it
in one sentence. The SkillOpt port's own requests are SkillOpt's and unchanged.

**The request's order.** The proposal request (`ProposalContext.render`) gives the right
things in the right order, each once: what the score measures; the pipeline, once, as the
pipeline view; what this run has tried and how each attempt did (recent results, every
candidate so far, the traces' numbers, the last edit's children and the reasoning behind
recent candidates with what each edit built, the run's feedback and memory, earlier runs,
the latest refusals); what the analysts found, failures and successes, with the per-step
failure map; the edits it may make (the operations, each said once -- the written-out
ones in a table, then the core operators one line and one example each, the same rows the
analysts read -- how nodes compose, which apply to each step, the steps' settings, the
author's guidance); the items; then a reference at the end (what each node has before it
runs, each step in full with the node schema, the validator's rules; the nodes and edges
only when the pipeline view could not be drawn); and the
answer's form last. Items are chosen rather than cut, and size is a reason to cut one only
when it alone passes what the request's room leaves it (see the request's room above):
every item is shown when all of them together are under `SHOW_ALL_BELOW` (120k
characters; it only decides that, and never cuts); otherwise a table lists every item,
then items chosen by a rule (`_shown_items`), never by size, are shown whole -- one failure per failure finding that
cites a known item, in rank order; then one contrasting success per success finding (the
cited and same-kind ones first), or, with no success findings, one per kind of failure
shown, each marked as a success. Without findings, one failure per kind of failure (its
outcome and declared kind) and a success beside each kind. Each
item gives its verdict, what was expected and what it gave, the grader's reason, then its
input and each step's output, each fenced with its heading lines escaped, so nothing in an item
reads as a section of the request. Only a single text too large to send whole
(`ITEM_TEXT_MAX`, 60k characters) is cut, and it says so in place,
"[… N chars omitted]", never a path (the proposer has no tools); each cut (item, step,
chars) is in `ProposalContext.omissions` and in the proposal call's `optimizer_trace.jsonl`
entry (`omissions`).

**One item's evidence.** Every call that reads train items -- the analysts, memory's
comparison, the proposer -- renders an item the same way (`optim.evidence.render_item`).
A step's prompt re-embeds the task's input and the earlier steps' replies, and the same
instructions recur in every item, so an item shown as each step's prompt plus its reply
grew with the square of its steps (61% of an S4 analyst batch was repeated text). Now the
input appears once per item; a step says by name what its prompt took from what is already
shown (`Sees: the input, compare's reply`) and only the part of its prompt the request does
not show elsewhere (`Also in its prompt`: a reason a judge sent it back with, say), then its
full reply, each fenced with its heading lines escaped. A step run again (a loop's next
turn, a judge's reloop) shows only what is new since the run of it that fed it
(`evidence._Seen.split`). That run is the latest earlier run of the same step whose reply
the prompt quotes whole (at least `FED_MIN`, 40, characters): being fed its output proves
it came first on the same path, so same-named runs on parallel paths, which feed each
other nothing, are never named. Against what the request shows of that run -- the lines
its prompt's block shows, its
reply as shown (stripped, and only when shown whole) -- the prompt is matched line by
line, exactly (`evidence._blocks`), and each run of lines it repeats, of at least
`REPEAT_MIN` (200) characters, is said in place as those lines, counted as shown: `[same
as solve's prompt (step 3), all but its last shown line]` (or `its shown lines 2-5`,
`all but its first shown line`, or the whole block: `[same as solve's prompt (step 3)]`);
`[same as solve's reply (step 3), lines 1-6]`; a quote with its label and line prefix as
written, `- Assistant: [same as solve's reply (step 3), each line after the first prefixed
"  "]` (no prefix said for one line). A repeat that falls within a line of the earlier
block that is itself a repeat is followed into what that line names, so it is said as the
shown lines of the earlier run that showed it (a turn the feedback repeats word for word);
what no shown line says whole is shown in place. A text shown clipped (head and tail, the
cut marked) is named whole -- standing for it as shown, what it left out marked there --
or by lines it shows complete at an end. Every other line stays in
place, so each step's block reads back from what the request shows alone (a test rebuilds
every block from the rendered text in the proposer's, the analysts', memory's and the
last edit's views). A shared preamble with another task is named as those lines only, a
sliding window names only the turns it kept (a kept turn the earlier block names only
together with the dropped one is shown again, one turn a run), and a first line that
changes every turn (`Tool calls left: N`) is shown while the conversation under it is
named. When several earlier runs wrote the same reply, the one whose prompt the run's
prompt continues furthest is named (the run on its path); none, when that ties. Across
the items of one request, a
text holding such a repeat is never said as "same as item X" (it names this item's own
runs), an item that says any repeat in place is left as it is by `evidence.dedup` (a later
run's repeat counts the lines its blocks show, which folding a line an earlier item showed
would change), and a step that ran more than once is named by its run (`step solve (3 of
30)`).
Shown whole, each run's prompt carried the whole conversation so far, so an item grew
with the square of its runs: two 30-turn SpreadsheetBench items were 462k characters
(under "Some items in full") and 1.2M (under "What the last edit changed"); now 205k and
174k, about the item's replies once (192k for the first) plus each new turn once. What
the renderings read again (a text's lines in normal form, a fenced text, a repeat found)
is kept only while one request, one analysts' round or one memory pass is made
(`evidence.keeping`, about `KEPT_CHARS`, 64 MB, at most -- each string's characters
and its own cost counted -- added only while there is
room), then dropped, so no record's text outlives the pass that showed it.
A step's instructions are its settings,
under "Each step's settings", in every call that shows items: the proposer's, the
analysts' and memory's (`base.settled_for`; an analyst or memory request counts its
settings as shown, clipping and table cells included, `analysts.shown_settled`). Across the
items of one request a text shown for an earlier item is said as "same as item X, step Y"
(`evidence.dedup`) when that is shorter. Nothing is lost: every reply and every distinct
text appears once in the request. With its labelled choices shown, an item's expected
answer is its label (its choice line says the text), and the table of every item gives the
whole text only for an item not shown in full. An item's error is said once, under "Errors,
by cause", which a full item points to. The repeat guard reads inside fences too
(`request_sizes.repeated_sentences(fenced=True)`, the settings section counted once), so a
step's instructions in its settings and again in an item fail it. Two renderings of the same
item -- memory's two rollouts -- show the input and the expected answer once (the first),
and each is headed by its rollout, so "same as item X (Start of epoch), step Y" says which;
"What the last edit changed" shows only the steps an edit moved, a reply the child kept
named, and names a trace shown elsewhere by where it is. Every quoted text of several
lines sits in a code fence longer than any run of backticks in it, so nothing in it --
a heading, a setext underline, a fence -- reads as the request's Markdown. Evidence (a
step's output, a trace, a prompt) also has its heading lines escaped
(`evidence.escape_headings`: `\## Answer`). A text the optimizer may copy into a prompt
-- a knob text, an analyst's finding or proposed change, the memory note, a reviewer's
note or example -- is never escaped: it sits in its fence as it is (`evidence.exact_block`,
`evidence.quoted`), a one-line one mid-line, where nothing reads as a heading. The
proposer's own knob texts are byte-exact, since a patch quotes them; the analysts' view
of them may say a line an earlier knob showed by where it is, or clip a long text to fit
the analyst's room, each marked, never by adding an escape. Generic: lines of
text are compared, with no knowledge of the task or the pipeline.

**What the harness did, and what a model only claims.** A step's reply is a model's text.
On SpreadsheetBench (OL-s42..s45, 2026-11-20) the solver step, which has no tools, wrote
fake `<tool_call>`/`<tool_result>` blocks into its replies -- invented command output, once
a grader's "Eval: 22/22 correct" -- and every run's first-round analysts took that output
as fact ("the grader cannot read formulas"). Each item now says what the harness knows,
from the record and the graph alone, never by reading a reply:

- `Completed by the harness: prepare, has_case (gate), frame x30, run_turn x30, gold_check
  x30, next_turn x30, turn_gate (gate) x30, finalize` -- the item's op and code-gate
  visits (the record's `steps`, each kept once the visit succeeded), each named once in
  the order it first completed, with its count (`evidence.harness_line`). Their order among
  the model calls is not recorded, so they are said once, before the model steps.
- at a model step's first run, `Ran as: model reply · tools: none · real tool calls: 0`
  (`evidence.ran_as`): every recorded exchange is a model call; the tools come from the
  step's node in the graph the records came from (`evidence.step_source`). A step with
  `tool_policy: none`, which its worker enforces, made no tool call. A step with tools says
  which (`tools: bash (sealed workspace)`, `tools: the backend's own (run dir)`) and
  `real tool calls: not recorded`: the worker record (`.refactory/workers/worker-*.json`)
  keeps the policy it enforced and the tools it permitted, not how many it called, so the
  count is never guessed. A step under a declared `tool_policy` is said as that policy runs
  it (`evidence.POLICY_SOURCES`, one line for each of `tool_policy.POLICIES`): `refused`
  offers Claude Code's own tools in a fresh empty folder and refuses every call needing
  permission (a read-only one may run), so its calls are not recorded either. A record
  with no graph says `tools: not known here`. Like any text, the line is said once: at the
  step's first run in the request (`evidence.said_once`: through `evidence.dedup` for the
  analysts and memory, in turn over a reader's group and the proposer's items in full,
  which are measured to fit as shown), and at its first moved block in "What the last edit
  changed".

The loop puts each graph's step sources on the records it hands over
(`Loop._with_step_sources`): the edited candidate's for the analysts, the readers and the
proposer, the child's and the parent's own for "What the last edit changed" (each moved
step's first block is headed the same way) and each side's own for memory's comparison.
The analysts' and the readers' system prompts, the proposer's description of the items
(`ITEM_FORM`) and memory's say once (`evidence.CLAIMS`): anything a model wrote -- a reply,
and that reply quoted in a later prompt -- is that model's claim, so command output, tool
results or scores written inside a reply are unverified; what the harness itself produced
is real -- the steps it completed, the expected answer, the prediction, the grader's verdict
and feedback, and the output of code it ran. The rest of a prompt was assembled by the
harness but may still carry a model's earlier text (a file a step wrote, a reply an op
reshaped, which the renderer does not recognise as a quote), so claims there get the same
care. The lines are part of
each item's rendering, so every room and fit counts them, and a step's `Ran as:` line sits
outside its prompt's block, so the `[same as ...]` counts are unchanged. The records are
the same on both runtimes (`items.make_item_record`), so the lines are too. The SkillOpt
port renders its own rollouts (`refactory_packages/skillopt`): its analysts read exactly
what they read before (`tests/test_evidence_provenance.py` holds them byte for byte).

To check a change to what the optimizer reads against a round a real run made,
`python -m refactory_dsh.tools.replay_round <run dir> <copy dir> --epoch N` copies the run,
cuts the copy's journal before that epoch's proposal round, and asks the round's analysts,
merges and proposer again on the same records and graph with the evidence rendered now,
through the run's own model route; nothing is installed, evaluated or rolled out, the run
itself is only read, and `<copy dir>/replay-round.md` puts each call's findings before and
after (`--grep word,...` counts the findings naming each word).

**The pipeline view.** "The pipeline you may edit" opens with the pipeline in one line per
step, generated from the graph the edits act on (`nn.pipeline_view`), read in the core
operators' own words. Reading mirrors writing: every operation in the catalogue names the
readers that render what it builds (`EditSpec.reads_as`: `step`, `sees`, `told`, `loop`,
`route`, `parallel`, `edges`), and a test fails on an operation without a reader or a reader
no operation names. A step's line says what it `sees` (each input as `"sees"` takes it,
`name@maker`), what it is `told` (each knob whose text reaches it, its opening words; `*`
frozen, `?` read by an op with several outputs for all of them; a code step's code) and
what it writes (`->`); forks are `parallel fork { ... } -> join` (`[optional]` branches); a
judge and its gate are `loop(step, judge ..., max N -> N+1 runs)` or `route(after step,
judge ..., {label: step})`, each label's steps until the ways meet; data passes are
`per item (data) { ... }`; `[protected]` steps are marked. A plain op is folded into the
step it feeds only when it is a pure assembler (no tools, not code, protected, the
grader's, or a step a gate names) whose outputs only model steps read, directly or through
an operator's collect step; it shows as `name (via op: its inputs)`. An agent with tools
sees the run dir (or its own workspace). What no reader recognises is drawn generically
(kind, sees, writes, `edges ->`) and counted: no hand-written seed graph needs one, nor does
any graph core operators build from them (`tests/test_pipeline_view.py`, with a round trip:
an operator changes only the lines it describes, which name its handles, drawn by the
readers it declares). Read from its lines alone, the view says exactly the graph's edges
(checked on every seed and its draws): a way that meets a step drawn already says
`-> step (above)`, a way that ends the run inside a block says `-> end` (so what follows the
block does not read as following it), and a loop's gate with more than one way forward
lists each after its loop line. A loop that does not go on with its last attempt past its
cap says so (`past the cap: fail_item` or `halt`, from `Graph.on_exhausted`). About 1.5k
characters on the S4 pipeline. Python only: the spine does not render requests. A parser
from the view back to a graph is not built.

**What an edit built.** A proposal says in prose what its edit does (`flow_change`); the
expansion can differ (a loop left at its default cap, a branch that sees the task taking in
more than the question). The candidate's proposal record carries `wiring`: its pipeline
view's lines that are new (`+`) or changed (`~`) against its parent's, and the steps gone
(`- removed`), read from the two graphs (`pipeline_view.changed_lines`), never from the
edit's text. The next request shows them under "As built" right after the proposal's own
"Flow change, as proposed", in "What the last edit changed" (and in "Your earlier
reasoning" for a candidate that section does not show; one it shows is pointed to), so a
description that says otherwise is seen against what ran, in the same words as the
pipeline view (at most 12 lines a candidate, the rest counted).

**Naming inputs.** `"sees"` takes `"task"`, step ids, or single fact or file names there
before the new step (that input alone); the catalogue says so, a name that is not there is
refused with the names that are, and "What this graph allows" says for each fork what a new
branch there can name, `(+knob k)` marking an output that carries text knob `k`.

**What `"task"` gives.** `operators.task_inputs` is the one definition the operator line,
the pipeline view, "What this graph allows" and the operators' wiring read: the task's own
input, once, as the model steps receive it. A name is out when an agent makes it, when an
op makes it with a text knob's value, or when a node that takes such a name in makes it.
Of the rest, it is what is there before some model step and made by an op of the mode
(never a data node's per-item record, such as `current_item.json`, nor a pass-through
copy by `collect`, `file_text` or `select`); when a model step takes some of those in
directly, only those, so the same question built twice (a message and its framed prompt)
is given once. Which output of a multi-output op carries which knob is the mode's
declaration, the op node's `knob_outputs` (`{output: [knobs]}`, every output named, each
knob one the op reads). An op that reads a knob and declares nothing carries it in every
output, and the view marks it `?`. Both runtimes accept the field and refuse a bad one
(the walker's `Node`, the spine's `validateGraph`); lowering carries it into the IR's
`FnNode` with the op's `knobs` and `produces` beside it, and into the node declarations.
LiveMath's seeds declare it: S4's `prepare` (`user_prompt` carries nothing,
`compare_prompt` carries `compare_task`), S4's `notes_prompts` (`precision_prompt`
carries `precision_task`, `hypotheses_prompt` carries `hypotheses_task`) and S1's
`format_prompt` (`user_prompt` and `solver_prompt` carry nothing, `skill_section` carries
`skill`). So "task" is `user_prompt` on S4 and `solver_prompt` on S1. A `rewire` that
would leave a step seeing what it sees now is refused. A text knob whose carrying outputs
no step reads any more (S4's `hypotheses_task` once `hypotheses` is rewired to the task)
reaches no step: it is left out of `to` hints, a `to` naming it is refused `E-wiring`, and
setting it is refused `E-unread`, naming the step it reached before
(`core_ops.dead_text_knobs`).

**Turning it off.** The operators are in the `broad` preset; the
`conservative` and `knob_only` presets are unchanged, and a run that allows only some
operations (`allowed_ops`) sees only those. The raw primitives and the written-out macros
stay as they were.

### What the edits can reach: the DSL coverage map

`refactory_dsh.nn.coverage` maps every construct of the graph language (each node kind,
gate kind, bindable field, `Node` field, edge form and composition both runtimes run) to
the operations that create it, change it on an existing node and remove it, or to the
reason none does: the grader side, a gate nobody answers headless, an infrastructure
flag, a step's identity, a user's decision, or `deferred` by the user. Nothing may be
left planned. `tests/test_dsl_coverage.py` generates the list of constructs from the
code and fails on one without an entry or left planned, checks every operation named exists, and applies
an example of each covered node kind, edge form and composition through the attempt path,
and of each change or removal the core operators cover.
The table below is generated from the map (`coverage.table_markdown()`), and the test
checks it matches. It records the user's decisions (`coverage.DECISIONS`): an operator may
change what an existing step reads; a copy of a step that uses tools keeps its tools only
with its own fresh workspace; a loop's limit and a branch's optional are settings bound to
knobs, which `set_knob` moves (`loop` makes the limit's knob, `branch` with `"optional"`
the branch's), never tools or `outputs_only`. Nothing is left planned: timeouts, retries,
`on_exhausted`, the workspace kind, the model role and the per-sub-item experiment are
deferred, with why in `coverage.DECISIONS["deferred"]`.

<!-- dsl-coverage:start -->
| construct | create | change on an existing node | remove |
|---|---|---|---|
| node kind: `op` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `duplicate`, `insert`, `parallelize`, `branch`, `route`, `merge` | `set_knob`, `rewire` | `remove_node`, `bypass`, `remove` |
| node kind: `agent` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `duplicate`, `insert`, `parallelize`, `branch`, `route`, `merge` | `set_knob`, `rewire` | `remove_node`, `bypass`, `remove` |
| node kind: `gate` | `add_node`, `wrap`, `loop`, `route` | `set_knob` | `remove_node`, `add_edge`, `remove` |
| node kind: `fork` | `parallel`, `parallelize`, `add_node` | `branch`, `remove`, `parallelize`, `insert` | `serialize`, `remove` |
| node kind: `join` | `parallel`, `parallelize`, `add_node` | `branch`, `remove`, `parallelize`, `insert` | `serialize`, `remove` |
| node kind: `data` | *grader-side* | `set_knob` | *grader-side* |
| gate kind: `fn` | `add_node`, `wrap`, `loop`, `route` | `set_knob` | `remove_node`, `add_edge`, `remove` |
| gate kind: `user` | *no headless answerer: refused E-gate-kind, and left out of the schema* | *no headless answerer: refused E-gate-kind, and left out of the schema* | `remove_node`, `add_edge`, `remove` |
| gate kind: `agent` | *no headless answerer: refused E-gate-kind, and left out of the schema* | *no headless answerer: refused E-gate-kind, and left out of the schema* | `remove_node`, `add_edge`, `remove` |
| bindable field: `prompt_template` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | `set_knob` | - |
| bindable field: `system_prompt_template` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | `set_knob` | - |
| bindable field: `code` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | `set_knob` | - |
| bindable field: `max_iterations` | `add_node`, `wrap`, `loop`, `route` | `set_knob` | - |
| bindable field: `parallelism` | *grader-side* | `set_knob` | - |
| bindable field: `optional` | `branch` | `set_knob` | - |
| bindable field: `route.max_completion_tokens` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | `set_knob` | - |
| bindable field: `route.max_thinking_tokens` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | `set_knob` | - |
| bindable field: `route.max_turns` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | `set_knob` | - |
| bindable field: `route.bash_timeout_ms` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | `set_knob` | - |
| bindable field: `route.bash_output_chars` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | `set_knob` | - |
| node field: `id` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | *identity* | - |
| node field: `kind` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | *identity* | - |
| node field: `call` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | `split` | - |
| node field: `evaluator` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | `split` | - |
| node field: `gate_kind` | `add_node`, `wrap`, `loop`, `route` | *identity* | - |
| node field: `knobs` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | *deferred: binding a new setting on an existing step* | - |
| node field: `reads` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | `rewire` | - |
| node field: `required_reads` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | `rewire` | - |
| node field: `writes` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | *identity: a step's outputs are what its readers rely on: replace the step (split) to change them* | - |
| node field: `produces` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | *identity: a step's outputs are what its readers rely on: replace the step (split) to change them* | - |
| node field: `prompt_template` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | `set_knob` | - |
| node field: `system_prompt_template` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | `set_knob` | - |
| node field: `role` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | *deferred: the model role among the run's routes* | - |
| node field: `tools` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge`, `fallback`, `map` | *excluded by decision: tools are not a configure setting* | - |
| node field: `max_iterations` | `add_node`, `wrap`, `loop`, `route` | `set_knob` | - |
| node field: `on_exhausted` | `add_node`, `wrap`, `loop`, `route` | *deferred: a timeout or retry setting as a knob* | - |
| node field: `notes` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | *infrastructure flag* | - |
| node field: `gate_ask` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | *infrastructure flag* | - |
| node field: `blocking` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | *infrastructure flag* | - |
| node field: `score_effect` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | *infrastructure flag* | - |
| node field: `targets` | `parallel`, `parallelize`, `add_node` | `branch`, `remove`, `parallelize`, `insert` | - |
| node field: `optional_targets` | `branch`, `add_node` | `set_knob` | - |
| node field: `sources` | `parallel`, `parallelize`, `add_node` | `branch`, `remove`, `parallelize`, `insert` | - |
| node field: `subgraph_entry` | *grader-side* | *grader-side* | - |
| node field: `subgraph_exit` | *grader-side* | *grader-side* | - |
| node field: `task_ref` | *grader-side* | *grader-side* | - |
| node field: `source_path` | *grader-side* | *grader-side* | - |
| node field: `source_format` | *grader-side* | *grader-side* | - |
| node field: `inline_items` | *grader-side* | *grader-side* | - |
| node field: `limit` | *grader-side* | *grader-side* | - |
| node field: `parallelism` | *grader-side* | `set_knob` | - |
| node field: `parallelism_knob` | *grader-side* | *grader-side* | - |
| node field: `resource_role` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | *infrastructure flag* | - |
| node field: `feedback_keys` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | *infrastructure flag* | - |
| node field: `timeout_s` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | *deferred: a timeout or retry setting as a knob* | - |
| node field: `retry` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | *deferred: a timeout or retry setting as a knob* | - |
| node field: `outputs_only` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | *excluded by decision: not a configure setting* | - |
| node field: `workspace` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | *deferred: the workspace kind* | - |
| node field: `route` | `add_node`, `insert`, `branch`, `merge`, `split`, `parallelize`, `route`, `fallback`, `map` | `split` | - |
| node field: `tool_policy` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge`, `fallback`, `map` | *excluded by decision: tools are not a configure setting* | - |
| node field: `keeps_tool_markup` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | *excluded by decision: not a configure setting* | - |
| node field: `field_bindings` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | *deferred: binding a new setting on an existing step* | - |
| node field: `code` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | `set_knob` | - |
| node field: `inputs` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | `rewire` | - |
| node field: `knob_outputs` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | *excluded by decision: the mode's declaration of what its op does* | - |
| node field: `sealed_script` | `insert`, `loop`, `route`, `add_node`, `branch`, `merge`, `fallback`, `split`, `parallelize`, `map` | *excluded by decision: not a configure setting* | - |
| node field: `renames` | `add_node`, `insert`, `split`, `branch`, `parallelize` | `insert` | - |
| node field: `provenance` | *infrastructure flag* | *infrastructure flag* | - |
| edge form: `plain` | `add_edge`, `insert_after`, `insert_before`, `insert` | `remove_edge`, `add_edge`, `serialize`, `remove` | `remove_edge`, `remove` |
| edge form: `verdict` | `add_edge`, `loop`, `wrap`, `route` | `remove_edge`, `add_edge` | `remove_edge`, `remove` |
| edge form: `reloop` | `loop`, `add_edge` | `remove_edge`, `add_edge` | `remove_edge`, `remove` |
| edge form: `halt` | `add_node`, `loop` | `set_knob` | `remove_node`, `remove` |
| composition: `nested fork` | `parallel`, `parallelize`, `branch` | `branch`, `remove`, `parallelize`, `insert` | `serialize`, `remove` |
| composition: `loop inside a fork branch` | `loop` | `set_knob` | `remove_node`, `add_edge`, `remove` |
| composition: `loop inside a data pass` | `loop` | `set_knob` | `remove_node`, `add_edge`, `remove` |
| composition: `gate routing to several steps` | `route`, `add_node`, `add_edge` | `remove_edge`, `add_edge` | `remove` |
| composition: `a step per sub-item` | *deferred: the per-sub-item experiment* | *deferred: the per-sub-item experiment* | *deferred: the per-sub-item experiment* |
<!-- dsl-coverage:end -->

### The invariant harness

`tests/structure_fuzz.py` checks those promises by generating random structure edits
from a seed, over LiveMath's skill graph and seven small graphs
(`tests/structure_fuzz_graphs.py`: a fork and join, a nested fork, the three gate kinds,
a gate loop, a data pass, a pipeline of ops, and several terminals). The edits cover
every primitive and macro, node copies taken from the node JSON the optimizer is shown
(new ids, new prompts), and malformed edits. Each walk applies them through the same
attempt path (with its mechanical fixes; the harness answers every gate, so it lets edits
add gates a person or an agent answers, which an outer loop refuses), and every accepted
state is checked two ways.

- **Observed**, by running the real code and looking at what it did: lowering; a walker
  run with a scripted model, which must end at a terminal or a halt; the spine beside
  the walker on a sample (same facts and item scores; graphs with a user or an agent gate
  are walker-only, as the test drain answers no gate); no agent sent an unfilled
  `{{name}}`; no node ran without one of its `required_reads`; and no grader-only item
  value in any file a node can read or any prompt, found by content. The synthetic ops read their declared inputs; an op's input that is
  not there is counted (`notes.op_read_absent`), not called a violation, since V6 lets an
  op read an optional file.
- **Spec**, a second statement of the rules beside the validator: knob ownership,
  dataflow, fork pairing, protected nodes, new agents' tools and code nodes (each added
  code node's code parses, defines `main`, carries no hostile template, and is bound to
  its own knob). The generator writes benign code ops and code gates, hostile code that
  V18 must refuse, and code that passes V18 and fails at run time on purpose (counted as
  `notes.code_node_failed_at_run_time`); `parallel` is generated with 2-3 branches, some
  racing on a file. A code op's facts are compared on both runtimes by the spine check.

A violation is shrunk to the fewest edits that still show it and can be saved, with
`structure_fuzz.save_case`, to `tests/fixtures/structure_fuzz/`; each case there replays
in the normal suite and must now be refused or sound. The same `seed` tries the same
edits in the same order.

- **Quick tier**, in every run: `pytest refactory/tests/test_structure_fuzz.py` (300
  edits on the walker, about 10 s), the corpus, and one mutation check per invariant,
  which switches that invariant's protection off and requires the harness to find a
  violation.
- **Long tier**, by hand: thousands of edits per seed, with the spine on every twelfth
  accepted state, the corpus on the spine, and the spine's mutation check. It needs the
  installed workspace (`pnpm install`).

```bash
uv run python -m pytest refactory/tests/test_structure_fuzz.py --run-structure-fuzz-long \
    -k long_tier   # STRUCTURE_FUZZ_EDITS=4000 STRUCTURE_FUZZ_SEEDS=1,2 by default
STRUCTURE_FUZZ_REPORT=/tmp/fuzz.json   # optional: the counts and findings as JSON
```
