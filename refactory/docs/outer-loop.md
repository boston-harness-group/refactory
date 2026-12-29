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
| `--optimizer <name>` | how candidates are proposed: `random`, `autoresearch`, `agentic`, `hill_climb`, `evolutionary`, `archive`, `islands`, `map_elites`, or one a package contributes |
| `--strategy <name>` | which outer loop drives the search: `default`, `best_of_n`, `reflective`, `tree_search`, `staged_curriculum`, `adaptive_meta`, `autoscientists`, `research_then_optimize`, `structure_step`, or one a package contributes |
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
  threshold. The gap's standard error is reported beside it.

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
`autoscientists`, `research_then_optimize` and `structure_step`. Packages may
contribute more: SkillOpt and GEPA each register their own strategy.

A new optimization method (a strategy, a parent picker, or a proposer) is a package
that composes the core building blocks. See [Adding an optimization
method](methods.md) for the rule, the blocks, and worked examples.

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
  children in a round, `max_concurrent_evaluations` 1, a time or token budget
  (`max_elapsed_s`, `max_tokens`), too little `max_rollouts` room for both runs and their
  reruns, a val result already held for the child (a resumed run), another candidate
  still waiting for a gate decision (a resumed run), a parts manifest with no val, or a
  model client other than `DshModelClient` (whose calls leave no worker receipt to tell
  the two runs' spend apart). Under every selection the report's headline, and the last line
  `refactory optimize` prints, compare the seed's val score (`seed_val`,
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
  noise. A run whose search spends its evaluation or rollout budget (`max_evaluations`,
  `max_rollouts`) still runs the final evaluation, outside those caps: they bound the
  search, not its scoring. The proposals the budget left unscored stay unscored. A run
  that ends on a spent time or token budget with no validation reserve scores neither the
  last proposals nor the test part, as SkillOpt; the report keeps the real stop reason (a spent budget wins over an early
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
- **Test at the end (`final_test`).** On by default: a run scores test once, at its
  end (the seed and the winner). A driver that chains several runs into one experiment
  sets it off for its inner runs, so test is not touched until the experiment's final
  winner is scored, once, with `refactory rescore --part test`.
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
with one. Each rerun item is a rollout (none past `max_rollouts` during the search; the
final val and test scoring is outside that cap), and its tokens and cost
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

## A finished item gives up its steps' workspaces

A sealed step works in a folder of its own under the item's pass
(`.refactory/workspaces/<step>/scratch-N`), which stays there once its files are
collected: the copies of what it read, its tool folders and caches. On a real search
that was more than half of what the search held on disk. Nothing reads it once the item
is done, so in an evaluation of the outer loop (a run it named a part for) the folders go
when the item's record and `.done` are written (`items.mark_pass_complete`,
`workspace.release_pass`). What stays: the pass's files, the item's record, each step's
receipts, transcripts and session logs, earlier visits (`<step>/visit-N/`), handed
files (`.refactory/handed`), and each step's dispatch record. An item the platform kept
from an outcome (interrupted, a harness incident) keeps its workspaces, to be looked at.
Other runs keep theirs until the run ends, as before. There is no setting.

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
  `staged_curriculum`, `research_then_optimize`, `autoscientists` and
  `structure_step`. The SkillOpt package strategy writes its own text-only requests
  and is unchanged.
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
- **What the score measures.** Written from the objective the run's Tasks declare
  (`objective.said`, [Objectives](objectives.md)), under the request's first line and
  in every analyst, merge, memory, step-review and integrity-judge call: the primary
  metric and that the run's score is its mean over the items, each component of it,
  each constraint (an item that breaks one scores 0), each limit with its bound, the
  metrics that are reported and not optimized, and that winners are picked by the score
  within the limits and nothing else counts. Nothing the Tasks did not declare is
  stated: no inference cost, latency or step count, and the "Evidence from the traces"
  table leaves out its `cost` row (seconds and inner model calls per candidate), which
  gradient.json, the journal and the report keep. Under the validation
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
  checkpoints, never the val ranking.
- **Where points are lost.** In the computed summary, counted on the train items of the
  candidate being edited from what its Task's grader reported: for each declared
  component, how many failing items fell short of 1 and its mean over the graded items;
  for each constraint, how many items broke it; for each limit, the candidate's mean per
  item against its bound. The "Every item" table shows each item's component values.
  Facts only.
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
  (`PROPOSAL_ROOM`: Opus 4.6's 200k tokens less Claude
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
- **Placeholders stay.** A proposal's `set_knob` keeps every placeholder the knob's text
  holds (`{{name}}`, `{{name | filter}}`, `{% mark %}`): the ones the mode declared and the
  ones an operator wired in (an added step's reply in the step that receives it, the quote
  of a neighbour's task, the sentence naming a step's files). One that leaves any out is
  refused, naming them (`E-knob`), for a step of the original and an added step alike;
  an operator's own rewrite of a text (a `remove` taking a placeholder out) is no
  proposal's edit.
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

**Planned rankers** (not built in this change):
- A separate judge model that sees the round's evidence and the `ProposalContext`.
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

### The agentic proposer (`optimizer: agentic`)

`autoresearch` writes a change in one model call, without running anything. `agentic`
is a second proposer beside it, chosen with `--optimizer agentic` (the default stays
`autoresearch`): each proposal is one agent session in a fresh workspace, where the
agent inspects the parent's results, changes the pipeline, tries the change on train
items it names, and submits one change. Every strategy that asks the loop for a proposal
can use it, `structure_step` included: the strategy's purpose for the round is the
session's task.

What the session returns is a proposal like any other. Validation, refusals, the wiring
review, the integrity judge, the smoke check, the trial, the val gate and the journal
are the loop's, unchanged.

**The workspace** (`optim/agentic_workspace.py`) is a sealed `scratch` workspace on the
run's optimizer route, the sandbox a step with tools that an edit adds runs in
(`refactory_dsh.seal`): a fresh folder that is the agent's HOME, where each of its
commands reads and writes that folder and the operating system's programs and nothing
else: no run directory, no project, no home directory, no network. The session's tool is
the shell (on the `claude_code` backend, Claude Code's own `Read` and `Bash`). Where the
seal cannot run, or the optimizer's route cannot run a sealed session, the run is refused
before it starts. The workspace holds:

| in the workspace | what it is |
|---|---|
| `pipeline/` | the pipeline as it is now: `view.txt` (an outline), `mode.py` (its `build()` and `declare()`, rendered as adopt renders a winner) and `state.json`; written for reading |
| `edits.json` | the edits applied to the parent so far |
| `reference.md` | the edit language, in the one-call request's own lines for the same parent (`ProposalContext.workspace_reference`): what the score measures, how a change is selected and the rule against item text in an edit, the run's computed summary (noise, item stability), the wiring warnings, what the mode's author says, the operations, how steps compose (the format of a code step and of a code gate among them), every step in full with the step schema, and the validator's rules |
| `items.json`, `parent/<item>/` | the train items, and the parent's result on each: the loop's own train record (score, the task's feedback, every step's exchange) and the files the item's steps read and wrote |
| `facts.json` | what this run already tried: its candidates with their edits and train scores, and its refused proposals with why; empty lists at the start of a run |
| `tries/<n>/` | each try: its summary, and per item the record and the files |
| `step_runs/<n>/` | each run of one added step alone: its summary, and per item what went in, and what the step returned and wrote or its error |
| `refused.json` | in a reopened session only: the refused change it starts from and the run's reasons |
| `bin/` | `refactory-graph-op`, `refactory-try`, `refactory-run-step`, `refactory-reset`, `refactory-submit`, run from the workspace |
| `submission.json` | written by the agent: `edits`, `rationale`, `prediction`, and for a structural change `addresses` and `flow_change` |

**The commands run nothing in the workspace.** Each leaves a request for the run, which
answers it in its own process:

- `refactory-graph-op <package>/<mode> <operator> --args '<json>'` applies one edit (a
  structural operator, or `set_knob`), checked as the run checks every proposal
  (`Run.mechanics`: the permitted operations, the run's frozen knobs and protected
  steps, the states already tried, a structure step's own check). A refused edit prints
  its reasons and changes nothing. Setting a knob the session already set replaces its
  earlier edit of that knob.
- `refactory-try <item> [<item> ...]` runs the pipeline as it is now on the train items
  named, through the loop's own evaluation (`Loop._measure`) on the run's evaluator
  (`walker` or `dsh`), with the seed and feedback setting of the loop's train runs. Its
  items count as rollouts within `max_rollouts`; it is not an evaluation and adds no
  train record. Journaled as `try`. With no edit applied it runs the parent, and every
  try of a session runs with one seed, so a try of the parent is the baseline a change is
  compared with; it counts as a try. A try that could not finish before the session ends
  (the parent's time on its slowest named item is the least it needs) does not start. A
  try still running when the session ends is stopped through the run's stop event: no
  further item starts, the items in flight finish, and the try answers that time ran
  out, with the items that finished.
- `refactory-run-step <step> [<item> ...]` runs one code step or code gate the session
  added, alone, on up to 8 train items, in the sandbox and under the result rules of a
  real run (`optim/step_run.py`). It shows and stores, per item, what went in, and what
  the step returned and wrote or the error it raised. Nothing else of the pipeline
  runs; it is no try, counts no rollout and refuses nothing. Agent steps are not run, and
  the reply says so. A sealed step runs as in a run (`snippet.sealed_execute`: the
  Task's interpreter and commands or the package's libraries, the same limits), in a
  folder of its own per item, never the parent's: the files it declares to read are
  laid there as they were at its place, text or not, and what it wrote is shown, a
  file that is not text by its size and where it is in the workspace
  (`step_runs/<n>/<item>/`). On a machine that cannot seal a step the reply says so. The inputs are the files and facts
  as they were at the step's place in the parent's own train run: under this optimizer
  that run keeps what every step read and wrote on each item (the walker's step
  snapshots, `.refactory/step_snapshots` in the item's folder), and each name is taken
  from the step before the place, from the item's folder when no later step writes the
  file, or from the step after the place. Where the run does not say (a name another
  added step makes, a file a later step rewrites with no copy from that place, an item
  the run did not take that far), the item
  is reported unknown with the reason and the step is not run on it; a later file is
  never used instead. The same holds for what the session itself changed: what a step
  makes is unknown when the session changed it (its node, a knob it reads, the steps
  before it), when it came after a step the session removed and reads what that step
  made, or when it is given what such a step makes. An agent with tools, an op and a
  gate that calls the package's code may open any file whatever they declare, so they
  count as given everything made before them; a code step is given only what it
  declares. One consequence: a step added inside an existing loop whose steps are of
  those kinds is reported unknown, because its own output comes back around. A place on a
  gate's way is run only for an item the parent's run sent that way; for another item
  the reply says the item did not go that way, and when the gate is itself new or
  changed, or the run does not say, the item is unknown. In a loop the reply names
  the visit shown (the last). A step run does not start once the session's time is
  over, and stops at the wall: items left are reported as not run.
  The parent's run keeps those records only under this optimizer on the walker. A
  start from `--seed-results` whose cached train run kept none measures the train
  part for real (journaled `seed_cache_miss`, one line on stderr; val and test are
  still reused). A parent that arrives without them otherwise is not measured again:
  a run on the spine (`evaluator: dsh`), a parent measured before a resume by a
  version that kept none, or one whose results were carried in. For such a parent the
  README and the instructions do not offer the command, and the command answers
  once that the parent's run kept no step records; a parent that has them for some
  items reports the others as "kept no record", which is not "did not get to this
  place".
- `refactory-reset` returns to the parent.
- `refactory-submit` checks `submission.json` with the same checks, so a refused
  submission is fixed inside the session.

**One session per proposal round, and a refused change goes back.** When the session
ends, the submission as it stands goes to the loop, which checks it as any proposal. A
session that ends with edits applied and no submission that can be read first gets one
short last turn (at most 300 s of working time) to submit or to withdraw; no try runs in
it, it has a wall of its own (that working time), and nothing is ever submitted for
it. A reopened session that leaves the refused edits as they were has withdrawn and
gets no last turn. The loop does not ask for another proposal in
that round. A change it refuses for a reason a repair may fix (`repair.repairable`: its
mechanics, the smoke check, the trial audit; not the integrity judge) goes back to the
proposer: a reopened session in a fresh workspace with the refused edits applied and
the exact reasons, half a session's working time and tries, within the limits every
proposer's repair has (2 per proposal, 3 per epoch). A reopened session that answers
the refused change unchanged has repaired nothing: the change is not handed to the loop
again. `proposal_drafts` above 1 is
refused with this optimizer.

**Train items only.** The workspace holds no val or test item, no result of one (but
what the run made of an earlier session's change, below), and
nothing of the task or the grader beyond the feedback a train record already carries. A
try on any other id is refused without running. The seal keeps the rest of the run (its
journal, every candidate's run folder, the val and test results) out of the agent's reach.

**What earlier sessions tried** (`session_memory`, on unless the optimizer option is
set to `false`, which also leaves the prompt and the workspace as they are without
it). A session after the first finds `earlier.md` in its workspace: per earlier session,
from the run's records, every try it ran (the ones it dropped too) with each train
item's result beside the parent's on that item (pass or fail, the score and the Task's
components; for a session kept before its tries held them, from the try's item records
and the parent's train records in the journal; what the records do not hold is said as
not recorded), the change it submitted, and what the run made of
it (refused and why, or the candidate, its trial, its val score and its effect per item
against its parent, val items under the run's opaque keys, as the one-call request
shows structural changes). A candidate or parent scored on val more than once is shown
by the mean over every full scoring, with how many there were (a side scored once says
so; a scoring a budget stopped or that failed is not counted), and each item is then
compared by the mean over its scorings, not by one of them; with one scoring on each
side the entry reads as before. Apart from those records, and marked as that session's
opinion, come its own notes: the optional `learned` field of `submission.json` (at
most 1200 characters), what it found out and what it would look at next. Notes are kept
whatever becomes of the change, and when a session proposes none: a `submission.json`
holding `learned` and no `edits` withdraws and keeps them. `earlier.md` holds at most
6000 characters, newest session first; `earlier/` holds every session in full. With
the structure step's `memory_from`, the sessions of the earlier runs it names are read
the same way, whole or not at all: when any item an earlier run's sessions could see is
not a train item of this run (a val or test item here), or its records do not
establish what they saw (that takes its `parts.json`, or every session's own list of
its workspace's items; tries and train records alone do not), none of that run's sessions is carried (their notes are free
text), and the run says so once in its output, in its journal (`sessions_not_carried`)
and in `earlier.md`. Text a session or its edits wrote is shown escaped onto one line,
and notes quoted, so it never reads as the run's own line. In `earlier.md`, newest to
oldest, each session is shown with its last try up to the first that does not fit; the
ones from there on are counted and left to their folders. Room left over goes to the
earlier tries of the sessions shown, the newest session's first, each saying how many
it does not list. The newest is always there; a copied item record
over 200,000 bytes, or past 2,000,000 in all, is named in `earlier/omitted.json`
instead. This is the one place the workspace holds a val result: a score and opaque
keys, never an item.

**The structure step's rules** (`neutral_rules`, a `structure_step` strategy option, on
unless set to `false`) choose nothing between changes. An addition is one logical
change by any operator the run allows for it, which adds at least one step with a text
knob of its own and removes none; it is refused (`E-structure-place`) only when it is
by the same operator, at the same place, adding the same kind of step as a change
already kept in this round. `insert`, `insert_after` and `insert_before` count as one
operator. The place is where the added steps land in the changed graph, whatever field
of the edit named it: the steps of the parent that hand on to them and the steps they
hand on to (so an `add_node` is placed by its `position`, and a loop on a step is at
one place whatever it `sees`). The kind is the added step's (agent, code, op); a judge a loop
or a route adds counts by what answers it (agent, code, callable). The request, to
either proposer, states this and names the changes kept so far as facts. An agentic
session may also answer that no change it tried is worth judging (`submission.json`
with `no_change` and no edit; notes alone do not say it, and a session that leaves
only notes is recorded as one that proposed nothing): it is recorded as that answer (`outcome:
no_change`), not as a failed round, and its slot is not asked again. The trial of a
change an agentic session tried runs one more item beside its own: the item of the
session's tries of that change on which the most added steps ran (the first on a tie),
for the trial's mechanical checks only; its pass or fail decides nothing. When no try
ran an added step, the candidate is kept and marked `added steps not reached` (the
trial's `reach`, the kept entry's `trial_reach`); when the run has no rollout left for
the added item (`max_rollouts`), the trial runs its own items and says the item was
left out. With
`neutral_rules: false` the earlier rules hold: the kept additions must differ in kind,
the request says so, and a session without a change is a failed round.

**Replacing or rewiring a step** (`reshape`, a `structure_step` strategy option, off
unless set to `true`; it needs the neutral rules). With it, a slot of the additions may
also be filled by one change that replaces steps of the parent with steps it makes
(`split`, `merge`) or changes what one step is given (`rewire`). It is still one logical
change. No protected step is replaced, every output a step it keeps reads is still
made, each step it makes has a text knob of its own that is not frozen, and a `rewire`,
which makes no step, needs the step it rewires to have one and must change what that
step is given (new text alone is a knob's tuning). For the rule about changes
already kept, its place is the steps it works on (the steps replaced, or the step
rewired) and its kind that of the steps it makes; two rewires of one step are the same
change. The trial watches, and its audit judges, the steps it makes, and for a `rewire`
the step rewired. `serialize` and `remove` stay as they are. With the
option, a request and an agentic session's reference list only the operators the step
accepts a change by: in the addition phase none of `remove`, `serialize`, `reorder`,
`bypass` and `remove_node`, and in the removal phase `remove` alone, beside the edge
and knob edits that go with a change. Without it a request is what it was.

A `merge` whose step is an agent with `tools` writes the files of the first step that
later steps read, beside the second step's: each is a declared write of the merged
step. Without tools such a merge is refused, and the refusal says so; a fact of the
first step that a later step reads is made by no merged step.

A step made from another step is that step's work, so an agent a `split` or a `merge`
makes runs as the agents it replaces did, and the edit says only what it changes: the
same role and route, sealed workspace and tools (a tool the edit names is that
backend's tool of the same name, beside the tools they had), timeout and retry, and every setting
a knob holds for them (a turn cap, a bash limit), bound to the same knob, frozen or
not. Its system prompt starts as theirs, in a knob of its own, and its task is the
edit's `text` (a merge without one keeps the two prompts), in a knob of its own: no
knob of a step that is gone is read on. Two merged steps that ran differently keep the
looser limit (the longer timeout, the retry with more tries, the larger of two bound
numbers); steps with different roles or routes are not merged. A `rewire` that names
neither `sees` nor `text` is refused, listing what the step reads now: what it should
read is named in `sees`, never guessed from its prompt. One whose `sees` leaves out
something the step reads is taken, and the candidate's notes say what it no longer
reads; a slot of its kept prompt that would go unfilled is refused with the step that
makes it. An agent that used tools unsealed in a workspace of its own hands them to
the steps made from it, unless a piece names its own `tools`; one that used them in the run directory is not
split, as it is not merged. A `split` without `into` of a
step that writes its files with tools is refused (the copy's files would reach no
step): name the two pieces, and a file the first writes besides its reply is read by
the second. A route of its own that a replaced step had stays with the steps made from
it.

A `rewire` that only hands an existing step what the steps the same proposal adds
make, taking nothing away, goes with that addition as an edge to a new step does: the
two are one change with the option; without it a `rewire` stays a change of its
own. With the option, an edit a refusal names in the refused one's place is held to
the step's own check, so no request shows one the step would refuse.

**While a try or a step run is still running** (the agent's shell may have stopped
waiting for it), the other commands answer at once and say that one is running and
since when. Another try or step run is not started (exit code 4) and names the file
its result will be in; `refactory-submit` checks the submission as ever;
`refactory-graph-op` and `refactory-reset` change the pipeline for what runs next, and
the run in progress keeps the pipeline it started with. A turn does not end while one
runs: the session waits for it.

**The session's commands block until they answer.** A try takes as long as the pipeline
does. Each turn's shell tool waits for one command as long as the turn may last, by
default and at most, so the command stays in the foreground and the agent has nothing to
poll: Claude Code's `BASH_DEFAULT_TIMEOUT_MS` and `BASH_MAX_TIMEOUT_MS` (the session's
`bash_timeout_ms`), DSH's sandbox shell limit (`DshModelClient.with_command_wall`). Only
the session's own client: the pipeline's steps keep the limits their routes declare. The
wait is not working time, as before. An agent that names a shorter timeout on the call
itself does not cut its try short on Claude Code: the session's worker runs no command
in the background (`CLAUDE_CODE_DISABLE_BACKGROUND_TASKS`, as every sealed Claude Code
session: a command of a sealed step that passes its timeout is stopped there and answers
with what it printed and that it timed out), and the adapter's tool hook
gives a call of `refactory-try` or `refactory-run-step` the session's whole limit
whatever the call named. On DSH such a call is cut off at the timeout it named (DSH's
workspace shell never backgrounds one); the try runs on, and its answer, which no
command took, is handed back as below.

**A try whose answer never reached the agent is handed back.** Should the agent still
submit and stop without the result of a try (it was running when the agent stopped, or
its command had stopped waiting and never took the answer), and that try ran exactly the
edits submitted, the run waits for it and gives the session one more turn: where it is,
what the try's command printed, the working time and tries it has left. It may keep,
change or withdraw its submission (`handed_back_prompt.md`, `handed_back_reply.md`). The
turn continues the session's own conversation where the backend can (DSH); elsewhere it
is a new conversation in the same workspace. Once per session, in what is left of its
working time and inside its wall, and only with at least 60 seconds of each. The
session's record says what happened under `handed_back`: the `try`; whether its result
was `read`, and `why` not (the try failed, too little time was left, or the turn failed:
the submission then stands as it was); the `conversation` (`continued` or `new`); how
the turn `ended`; what became of the `submission` (`kept`, `changed`, `withdrawn`, or
`unreadable`); and `later_try_not_read`, a try started in that turn whose answer did not
reach the agent either. A try of other edits than the submission is not handed back.

**A try's rows show the parent beside the change.** Each item's row in
`tries/<n>/summary.json` holds its score, whether it passed and the Task's own `metrics`
and `components` where its record has them, and under `parent` the same from the parent's
train record of that item, or `{"recorded": false}` where the parent has none; the
command prints both lines per item. Facts only. A session folder kept before this has
rows without `parent`, and reads as before.

**Budgets** are the optimizer's options (`optimizer_options` in a profile, or
`LoopConfig(optimizer_options={...})`): `session_s` (1800), `max_tries` (8) and
`try_items` (4). `session_s` is the session's working time: the time a try or a step
run takes is not counted against it. A wall over the whole session still bounds it:
the working time plus `max_tries` × twice the parent's slowest item, since a try's
items run at the same time (a pipeline that works on fewer items at once than a try
may name gets that many rounds per try; the working time once more when the parent
has no item times), and never more than three times the working time (with the
defaults, 90 minutes however slow the items are); the record has it as
`budgets.wall_s`, and the seconds waited as `waited_s`. Once, when a fifth of the
working time is left, the next command's reply says how much. When a clock ends,
`submission.json` as it stands is the answer. A command waits for its answer no longer
than the session lasts. The session's own
tokens count toward the run's `max_tokens`, from its worker's receipt (`usage.tokens`,
measured or estimated): while it works where the worker reports as it goes (the `dsh`
backend), and at the check when it ends where the worker reports only then (the
`claude_code` backend's estimate), so there a session is not stopped mid-way by
`max_tokens`; `session_s` bounds it. When the run's budget is reached the session is
stopped, or its proposal dropped, and the run ends on that budget. The session's record
has `tokens`, `token_status` and `tokens_counted` (during the session, at its end only,
or never).

**Nothing falls back silently.** A session that fails, writes no submission, or writes
one that cannot be read proposes nothing: the round is recorded as a failed proposal
with the reason (`proposal_failed` in the progress stream, `proposal_failures` in the
report). Every session is journaled as `agentic_session` with how it ended, the budgets
it hit, the edits it submitted, whether they are the edits applied in the workspace,
whether a try ran exactly those edits, and its folder
under the run, `proposer/sessions/<n>/`, which keeps the prompt, the reply, the
submission, the applied edits and each try's summary and records.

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
  longer says a restating step "adds a model call" (what the score measures says what counts). A step that makes the decision -- something reads what it writes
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
  250000 characters of room (`ANALYST_ROOM`): the optimizer model (Opus 4.6) reads 200k
  tokens, of which Claude Code's own system prompt and the reserved reply take about
  30-40k. Measured on the recorded usage of 243 tool-using step sessions over
  spreadsheet contents, such text runs 2.03 characters a token (1.67 at the densest
  tenth), so 250000 characters is about 123k tokens, 150k at the densest: a call is not
  refused and retried at half its length, which would clip its items. On a model that
  declares a smaller window the room is that window's, at 1.67 characters a token. The room counts the whole request: the system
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
  proposer alone chooses the change. Optionally, the
  step where things first went wrong (`steps.first_wrong`), as far as the items show it;
  in a loop or a long multi-turn run, the first step that did. It says what happened,
  not why, and is the only role a step is given: any other part of a reply's `steps` is
  dropped. It assumes no graph shape: any node id (an agent with or without tools, a
  code op, a gate, a branch) may be named, and it is left out when the items cannot show
  it. Only a string step id is kept (backticks and spaces stripped); a missing or
  malformed `steps` is `{}` and never fails the batch.
  Merges carry it through (the first when they differ).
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
  (a structure note too), the step where it first went wrong, every item id and every evidence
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

**Steps with tools.** An item's record holds each step's prompt and closing reply, not
what the step did in between. With the analysts on, each train item is read with its
model steps' tool calls and their results too, after its steps: the visits the item's
pass kept (`step_visits.json`, the file a session of the agentic proposer finds in the
item's `files/`), as that JSON, and for a step that did not finish (it ran out of time)
every tool call its transcript holds until it stopped (`items.step_visits`). They are
taken from the item's folder in the edited candidate's own train run, by the train
records' ids: no val or test item's folder is opened. Tool outputs count toward the
call's room like every other text, so batches of long items close earlier (more calls,
none cut). An item longer than the room on its own has its tool calls' inputs and
outputs clipped first, head and tail, each cut marked with its size, then as before;
the findings' section says how many items were clipped and how many characters were
left out. An item whose steps made no tool call reads as it did.

**With the agentic proposer** the same stage (the same code, on the proposer's model
without tools) runs before the round's first session and its ranked findings are a file
of the session's workspace, `analysts.md`; the README says what it is (how many
analysts read how many failed and passed training items, and what of each: the steps'
prompts and replies and a tool step's calls and results) and nothing about its use.
The file lists every finding whole, each with all its item ids, and says once where an
item's files are (`parent/<item>/record.json`, `parent/<item>/files/`). The session's
prompt names the file beside `earlier.md`: what it is, and to read it before choosing
what to work on; nothing about which finding or what kind of change.
The analysis is the round's: every session on the same parent in the epoch has the same
file (its key leaves the generation out), a session after a stop reuses it, and it is
journaled once. A stage with a failed call fails the round as a fault of the platform
(`SessionFailed`); no session runs on fewer findings. Off, a session's workspace and
request are as they were.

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
with its error. A failure finding here may also name the step where things first went wrong (`steps`),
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
  When the whole request, system prompt included, fits 400000 characters
  (`MEMORY_ROOM`, the setting tied to the model's context), it is one call, exactly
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
  - `--max-rollouts` caps the search only: once it is spent Refactory refuses the
    search's rollouts, but the final val and test scoring still runs, outside the cap
    (its rollouts count in `rollouts`). For a hard total, lower the cap by twice the test
    part's size plus a val rollout.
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

## A clean run of several rounds (`scripts/clean_run.py`)

`scripts/clean_run.py` runs one whole search of several rounds as one experiment, in one
folder that holds everything of that run and nothing of any other:

```
python refactory/scripts/clean_run.py run --root R --arm structure --seed 1 \
    --mode PKG/NAME --profile BASE --from-project DIR --rounds 2
python refactory/scripts/clean_run.py run --root R      # goes on where it stopped
python refactory/scripts/clean_run.py test --root R     # once, after the last round
```

- **A round.** A `structure_step` search proposes up to `--changes` changes (3). The
  round's start and each change are tuned by one knob-only search with identical
  settings, and each tuned winner is scored 3 times on val. The change that gains most
  over the tuned start, when its gain is more than 1.5 times the noise of the gain and
  at least half an item (a smaller gain is not kept even when the scorings agree), is
  scored 3 more times, as is the tuned start; when it is above the bar on those too it
  is kept. The next round starts from the kept change, tuned; with none kept, from the
  tuned start (what its search selected: the start itself when tuning found nothing
  better), in both arms alike. The run's final pipeline is what its last round carries on.
- **A scoring counts** when it holds a score for every item of the part and was not
  interrupted. An item its pipeline failed on has a score, 0; an item has none when it
  was interrupted or a fault of the harness kept it from an outcome. A scoring in which
  every item failed and none was interrupted counts, all zeros; when it is the round's
  start that fails everywhere, the driver stops (no void): nothing can be compared with
  it. A scoring that does not count is recorded
  (`round-n/scorings-not-accepted/<branch>.jsonl`) and done again; after 3 in a row the
  driver stops (run again to go on).
- **Before every step** the driver compares with what it froze: the settings, the parts
  (`parts.json`, by hash), the code (the frozen commit, nothing uncommitted), the
  original package, and the environment. Of the environment it holds a short hash of
  `HOME` and every name the original mode's package reads (where its data, its
  grader and its interpreters are: `clean_run_check.env_reads` finds the names in the
  package's code), and for a name that can hold a key only whether it is set. `PATH`
  is not frozen (a new login shell has another); the Python that runs the driver is,
  by its resolved path. A difference in parts, code or package voids the run; another
  environment or another Python stops the driver until it is set back.
- **A search that was stopped goes on as if it had not been.** A search killed before
  its first candidate starts again (what it left is set aside as `<name>-not-begun-N`).
  Later, the loop takes up where the journal ends: a proposal round the stop cut off
  is made again and what it had left unscored is withdrawn (`round_withdrawn`); the
  last batch is gated even when the stop fell between its train scores and its gate;
  and a structure step asks each of its slots once, counting the sessions the journal
  holds as ended.
- **Each kind of search has its own proposer.** Both use the base profile's optimizer
  unless `run` names another for the propose search (`--proposer NAME`, and
  `--proposer-option K=V` with a JSON value, repeatable); the tuning searches keep the
  base's in both arms. `settings.json` names the proposer and its options per kind
  (`proposers`), the check compares each search with them, and an unknown name or
  option is refused before anything runs.
- **Analysts for the propose search.** `run --analysts` turns the analyst stage on in the
  propose profile alone (default: as the base profile); the tuning searches keep the
  base's in both arms. `settings.json` holds it per kind (`analysts`), the check
  compares each search with it, and a round's totals count the stage's model calls
  (`analyst_model_calls`, from the optimizer trace, among `proposer_model_calls`).
- **One driver on a root.** `run` and `test` lock the root; a second one says so and
  ends. A killed driver holds nothing.
- **A proposer that submits nothing.** When every session of the proposer ran to its
  own end and submitted no change, the round has no change: its start is tuned, scored
  and carried on (`changes_submitted` 0). When a fault ended a session, the driver stops
  (no void), keeps that search as `propose-failed-N`, and searches again at its next
  start.
- **A reworked change is named.** `result.json` says, per submitted change, when it came
  out of the proposer's repair of a refused change or of its answer to wiring warnings
  (`changes_reworked`: what was refused or warned of, and the edits submitted).
- **Side by side.** The tuning searches of a round, and the scorings and confirm scorings
  of different branches, run `--at-once` at a time (4; 1: one after the other), frozen
  with the run and the same in both arms; a branch's own scorings run one after the
  other. Each search and scoring writes in its own folder. When a branch fails or voids
  the run, no branch starts another step, the steps in flight end, and the run stops
  where a new start goes on (or void).
- **No audit rollout.** Both frozen profiles hold `holdout` 0: a search does not roll its
  winner out on val once more at its end, since the run scores every tuned winner itself.
- **`--arm tuning`** is the baseline with the same start and budget: each round tunes
  the unedited start as many times as the other arm tunes pipelines (4), each with its
  own seed, with the same scorings, winner, confirm and keep rule; the first plays the
  start's role. `report.json` holds, per round and phase, the rollouts and model calls
  really used; the propose search is what the structure arm has beyond the baseline.
- **Frozen.** `R/settings.json` is written before the first round: the code's commit,
  the original mode, the two search profiles, the parts, rounds, keep rule and seed.
  Every later step compares with it and refuses a difference. It holds no address, key
  or value of the inherited environment.
- **A model per role.** `settings.json` names the model of the pipelines' steps, of the
  tuner and of the proposer (`models`): the base profile's, or `--model-steps`,
  `--model-tuner`, `--model-proposer`. The steps run on the run's route; the tuner and
  the proposer are the optimizer role (`role_routes`) of their own searches, and the
  check compares what each search ran with.
- **Proposals are never edited.** The edits of each submitted change, and the graph and
  knob values they give, are hashed when the propose search ends; the pipeline is
  checked against them before tuning and before every scoring.
- **Clean.** After every search `scripts/clean_run_check.py` runs on the config that
  search wrote and in its environment: nothing of another run (memory, saved scores,
  profiles, packages, refactory's home and model scratch, worker settings from the
  environment), the frozen commit and no other code, test never scored by a search.
- **Sealed steps only.** A step with tools that is not sealed in a workspace
  (`workspace.is_sealed`) works in the run's folder and loads guidance from outside the
  run. An original mode with one is refused before anything is frozen, naming the step; a
  submitted change with one voids the run.
- **Void is final.** A broken rule writes `R/VOID.json` with the reason; nothing runs in
  that folder again.
- **Test** is scored by its own command, once: the original start and the final
  pipeline, once each (once in all when they are the same pipeline). A test scoring that
  was cut off before it recorded a score is done again (`test-started.json` records each
  start); a pipeline that has its score is never scored again.
- **Seeds.** `--seed` reaches every search; a model's own sampling is not seeded.

The next round's proposer is told what became of each change of the earlier rounds of
the same run, and of no other run: the driver writes `round_result.json` beside the
propose search's journal, and the memory of that search (`memory_from`) adds it to each
change's line as facts: each scoring of the tuned change and of the tuned start, the net
items and the noise the keep rule used, whether it was kept, how many val items went up
and down (never which), the train items fixed and broken, and per added step that
answers a verdict how many visits answered each. What the propose search itself saw of
the change is then labelled `Untuned, in its own round`.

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
- **A sealed step a gate sends back keeps the files it wrote.** Each visit of a sealed
  step starts in a fresh workspace holding only the files it reads, and the files of its
  previous visit are set aside before the new one runs. A visit a gate sent back
  (it carries the gate's reason) is given them again: its declared writes after the
  first (its reply, which the prompt already quotes), less those it reads anyway and its
  session log, copied in as it left them (`agent_delivery.earlier_outputs`), on both
  runtimes. Its prompt says so in one line after the feedback, naming them and saying
  nothing else of that visit is there: "Of what you made on your previous visit, only
  these files are in your working directory again: ... Nothing else from that visit is
  there." (a script or a note it never declared is not). What each held is noted with
  the visit's snapshot, so a visit that leaves one as it was is still delivered (the
  gate may have been wrong) and its receipt says `unchanged_since`: the file, and the
  visit it has not changed since. A first visit, and a visit with no feedback, is as
  before. This holds for every sealed step, a mode's own included, not only one the
  search added.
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
This is the existing `with_feedback` path, on both runtimes. Where that is another step than
the one the gate judged (a step put in front of it since, or an earlier step the loop
goes back to), the judged step takes the reason too (`loops.judged_step`). A route delivers its reason
the same way to the step its way chose: the first agent that way leads to
(`loops.reason_receivers`, which the lowering hands to the spine as the gate's
`reason_to`). That step runs for the first time, so it is shown no "previous output". The gate's `max_iterations`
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

**What the records say.** The item's record and the walker's event log say that visit
the same way: `verdict` is what the gate answered, `exhausted` and `cap` say its cap
refused it, and `took` says what the run did instead (`proceed`, `fail_item` or `halt`;
`items.mark_refused`). What each step said on each visit is in the item's pass folder,
which a proposer session reads: the latest visit's reply is the step's first write, and
the reply of a visit a later one replaced is kept in `<step>/visit-<n>/`
(`agent_delivery._keep_earlier_visit`), with its session log. A sealed Claude Code step
that declares no session log (one the search added) still leaves its tool calls in
`<step>/.refactory-session.json`, where a mode's own steps declare theirs
(`workspace.own_session_log`); a step on another backend has no such log. When the
pass ends the platform writes `step_visits.json` there (`items.agent_visits`): every
agent visit in run order, from its delivery receipt, with the step, the visit's number,
how it ended, its tool calls where there is a log (its reply is in the item's record), `unchanged_since` for
a visit that left a file of its previous visit as it was (the item's record lists those
visits under `unchanged`), and `verdict_asked_again` for a visit whose answer named no
verdict and was asked again for it (how that ended). In the item's record a code gate's
reason is whole, and a code step that wrote or changed a declared file is never `empty`. A package that writes files of its own about the steps can
build them from the same list: SpreadsheetBench V2's `conversation.json` and
`tool_calls.json` name every visit under the step that made it once an item ran more
than the mode's own steps once each, its turn totals then count every visit of every
step, and they are as before otherwise.
A code step's visit says, for each file it declares, whether the visit left other bytes
than it found (`files`: `new`, `changed`, `unchanged` or `missing`; `items.op_visit`),
so a step that wrote a file again as it was, or a file that is no text, does not read
as a visit that said nothing.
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
below may fix it, and the fix is smoked again. On a structure step's trial the run is also held to what the proposal
introduced, and to nothing else (`items.STRICT_SLOTS`): a `{{slot}}` the proposal put into a
step's prompt and the run leaves unfilled fails the item at that step, naming the slot and
the step that declares the fact (a slot the parent's prompt already had, and any slot on
any other run, stays a run warning; a slot inside an `{% if %}` that is not met is not
unfilled; of an added step, only a slot the proposal named itself, in a text it wrote
or a `sees` (in any form: a name, a list, a step id, `"task"`), or whose fact a step it added makes, is held: an input the platform copied
to the new step from the steps beside it is not); a code step the proposal added or changed that declares a fact or a file and does not
return it fails (`snippet.checked_result`; any other code step, and any other run, leaves
the fact unset and the file unwritten); and a judge whose answer names none of its gate's verdicts, also when
asked again, fails a gate the proposal added (`items.strict_gate`; any other gate takes its
declared way on). A held code step that fails while everything it reads was there is
the trial's failure, also when it is the fallback of a step that crashed; when a crashed
step made one of its inputs, or an input of a step that makes one, however far back, the item has no answer, as for any step after a crashed one
(`items.no_answer`). An item a step stopped at its own declared
`timeout_s` is a miss, not an error: it does not refuse the candidate (its train score
counts it). An interrupted run, a harness timeout or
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

**The files a new step writes.** A new agent step that writes more than its reply (the
files its edit names, or those of a step it takes over, as a route's way does) is told
each of them in one line of its prompt, after its own task and ahead of any quote: its
task may name only some, and a quote is addressed to the step it quotes. The prompt
holds a mark on a line of its own (`{% writes %}`, `executor.context.WRITES_MARK`) and each
delivery, on both runtimes, makes the sentence from the step's writes as they are then,
sorted (`executor.context.with_writes`), so a copy of the step is told its own files and
no edit has to rewrite the line. The prompt is a knob, so the mark may be tuned: however
it is spaced the sentence is said once, where the mark first stands, and no mark is ever
sent; a step left writing its reply alone is sent no such line; a quote of the prompt,
live or kept, leaves it out; a prompt tuned to drop the mark says nothing of the files.
The proposer's request says what the mark is in one line (`insert`'s). (The platform cannot add the
line by itself at delivery: nothing in a state tells an added step from a mode's own,
and a mode's own prompts are sent as written.)

**What the neighbour is told.** A new agent step attached to an agent (a loop's judge, a
route's judge and ways, an inserted step, a fallback, a branch, a map's runs and combine
step) is shown what that step is told under `## What <step> was asked to do`: its system
prompt, then its task, as the step gets them, between two lines of dashes, with one line
saying they were addressed to that step (`core_ops.build._anchor_instructions`). Its own
system prompt stays the neutral one unless the edit gives a `system`. The item's record
says the system prompt each
model call was sent with (`exchanges[].system`), on both runtimes. A
prompt bound to a knob is referenced as `{{<knob> | filled}}`, never copied: the
renderer fills that knob's text first, in a pass of its own, as its owner gets it
(conditions, slots, and a `| filled` slot inside it), then pastes it, so the quote
follows the knob as it is tuned. Only a knob's text is filled this way, never a fact.
A quote reads the knob and does not own it: the new step does not list it among its
`knobs`, so the knob stays its owner's alone to change, and everything that asks who
reads a knob counts the quoting step (`Graph.knob_consumers`, `Node.quoted_knobs`: a
knob still quoted is not unread, and a step is run again when a prompt it quotes is
tuned). The facts its slots name count as taken in by the new step and are not required
of it. A slot of a filled text that has no value yet is never sent as a slot (the quoted
step may be told of things made after the quoting step runs: the output of a step put
in before it): a section that holds nothing but such slots is left out, heading and
all, and such a slot elsewhere is left out alone (`executor.render`). When the quoted
step goes (a split, a merge, a removal), the quote becomes that text as it stood, in
the quoting step's own prompt, its slots filled as before and the same sections left
out; the prompt's field and its knob's default get that text too, and the sentence over
it says the step is no longer a step of the pipeline and, when another step writes its
output now (the file its reply was kept as: a split's last piece, a merged step), which
one: that step's send-back is what the quote opens with from then on, and the sentence
follows it through later edits (`core_ops.build._keep_quoted`, `_says_gone`). A prompt that quotes a knob the run does not declare
as text is refused (V7): no prompt is sent with a `| filled` slot left in it. A prompt that is no knob is the step's own template, which the
renderer fills the same way in the new step's prompt. The quoted step's own feedback
is filled only when it is there. When a gate sent the quoted step back, the quote opens
with what it was handed on its latest visit, under the heading that step saw it under
(`agent_delivery.with_received`, on both runtimes), so a judge of a second answer
reads what that answer was asked for; a visit handed nothing is quoted as before. A step made from others (`split`, `merge`) quotes
nothing: it starts with their system prompt and has a task of its own. A fact the quote shows gets no section of its own in the new step's prompt, a
setting gets its section only while it holds something, and a file the quote names is
the quoted step's: the new step is not refused for not reading one that step writes
(V15). One the quoted step reads, a step with sealed tools has in its workspace too (a
map's runs get them with the quote), and an edit that takes it away is refused (V15).
`"context": false` or an explicit `sees` leaves the quote out, as before.

**Running the way the neighbour does.** A new agent step takes, from the agent it is
attached to or is a copy of, its role, timeout and route (unless the edit names a
route), and also its retry rule and every route limit it binds to a knob
(`route.<field>`: a turn cap, a command timeout, an output cap), bound to the same knob,
so one value holds for both as it is tuned (`core_ops.build._beside`, read by the one
reader a split's and a merge's steps use, `_inherited`). A new node never binds its
text to a knob another node binds or reads; a setting's knob it may share. When the neighbour runs its
tools sealed, a new step with tools gets the neighbour's whole tool list, and a tool the
edit names is that backend's tool of the same name: `bash` beside a Claude Code step
becomes `Bash`, and `Bash` beside a step on DSH's shell becomes `bash`, so the two run
on one backend (`workspace.sealed_backend`). A tool the neighbour's backend does not
have is refused, naming the tools that are allowed. Beside a step that runs no sealed
tools a tool list is taken as written. A new tool step is given the item's input files
by default, except one it already reads a file of the same name of (the pipeline's
working copy). A code step takes no timeout from its neighbour. A new branch of a
fork runs the way a branch beside it does, else the agent before the fork. A step added
beside a step that is no agent (a fork, a join, a gate, a plain step) runs as the
nearest agent before it does, else the nearest after it (`_nearest_agent`). Steps on
different backends (role, route, or sealed tools of two backends) are not merged, and a
merged step has the tools of both.

**Wiring.** Facts reach a model step as `{{slots}}` in its own prompt knob, files through
a `collect` step in front of it (so a missing or binary file is said, not a crash); a
code step gets both in `inp`. An agent's reply that is also its fact is handed over once,
as the fact. A new step that declares the files it writes and no fact makes no fact: the
step that receives its work reads each file and its prompt names it in one generated
line ("Read the file `<file>`, written by the step `<id>`."). A step with a sealed
workspace that quotes that prompt is shown the line too, so it gets the file as well when
every path writes it before the step runs (`catalog._with_quoted_files`, which also
hands a step an operator adds every file its quote names); when it runs
before the file is written the edit stands as it is, the quote being what the other step
received. The candidate's notes say which (`<step> now gets the file ... too`, or
`<step> quotes what <other> was asked to do, which names the file ...; <step> does not
get that file`). A file the quoted prompt names in any other text is still required of
the quoting step (V15, `validate.quote_issues`). The files a new agent step
with tools names in `writes` are files it writes itself: its reply keeps a file of its
own, `<id>.txt`, first in the node's writes as when it names none (`build._step_nodes`,
for every operator that makes a step), and is handed on like the files beside it; the
line that tells the step its files (`{% writes %}`) names the declared ones, never the
reply. A step that takes over another's outputs, its reply's file among them (by
`insert` with `takes_over`, as the last or only piece of a `split`, or as a route's way),
keeps that step's reply file first, then the taken files, and the files its edit names
are added to them: declared, named in that line and read by the step that receives its
work, or the edit is refused where none can be told to read them (no model step after
it; a route's way, since the other ways leave no such file). Its own `<id>.txt` named
there is the reply, kept in that place. A step that takes over single files is told
them in the same line. A step without tools has only its reply, so the one file it
names is its reply; and a route's way hands on the files it names as before, its reply
as a fact or not at all (a file only one way leaves has no reader after the route). A file some path to the
receiver does not make (the new step is on one way of a route, the receiver after the
ways meet) cannot be a read of it: a `collect` step right after the new step
(`<id>_files`) hands it on as a fact, in a section the receiver's prompt has only on the
items that made the file; `remove` of the step takes both out. Otherwise a new step's
output (a file `<id>.txt` and a fact `<id>`) goes into the
prompt knob of the next model step downstream -- an agent whose task prompt is a knob of
its own, or an op that fills facts into exactly one text knob -- or where `"to"` says; with neither, the candidate says nothing reads it yet.
A `parallelize` copy that makes no fact hands on its reply's file: the step after the
join reads it. A `rewire` that states what an earlier edit of the same proposal already
wired stands.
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
`... does not see the item's input file(s) ...`. For every agent step the proposal
adds, by any operator, the same note also says what leaves the step
(`core_ops.catalog.leaves_note`): `later steps get from <step> its reply (...) and the
file(s) it declares (...)`, naming there only the outputs another step takes in, then
`no step reads its reply (...)` or `no step reads ...` for the rest (with `its pass's
Task may score a file it leaves` where that is so), and of a step with tools that any
other file it leaves in its workspace is handed to the steps with tools that receive its
reply (to no step, when no step with a workspace gets its reply: `workspace.hand_on`).

**A file an added step leaves without declaring it is handed on.** An agent step with
tools that an operator added, with a prompt of its own, carries `added` in the saved
graph (`graph.Node.added`; a plain copy of a step is what the step it copies is, the
pieces of a split are new, and so is each element of a map with tools, whose reply goes
to the op that joins the elements: a step without a workspace). After a visit of such a step whose reply is delivered, every
new regular file it left in its sealed workspace that it neither received nor declared
is kept under the pass's `.refactory/handed/<step>/` and laid, at its next dispatch, into
the workspace of each step with a sealed workspace that takes in that step's reply, and
of no other step (`workspace.hand_on`, `_collect_undeclared`, `deliver_handed`,
`handed_for`). That step's prompt ends with one generated sentence per writer, naming
the files that are there: ``The step `plan_review` also wrote `plan_review.md`; it is in
your workspace.`` Nothing is replaced: a name that is, or lies under or above, a file of
the pass or a name the receiving step has or declares (what it reads and writes, and the
names it builds its outputs under when another step took one over) is not handed on
(`name taken`), nor is a file the step received and changed (`received file changed`),
nor one over 16 MiB or past 64 MiB for the visit (`too large`); a visit that leaves more
than 50 such files hands on none, and the record says that, not their names; with no
receiving step that has a workspace the record says `the receiving step has no
workspace` or `no step receives its reply`. Hidden files, cache folders, links and
anything outside the workspace are left out, and so is a name that cannot be shown as it
is (not text, a control character, a line break, a backtick): the record counts those
and never holds the name. When the files of two steps are in each other's way for one
receiver (the same name, or one under the other), each is laid as `<step>/<name>`; a path
that is still in the way of another laid path is not laid. Where each file is laid is
computed once (`handed_for`): the workspace is laid from it, the sentence says it and the
records report it. Handing on never fails a step or an item: what cannot be kept or read
is left out and recorded (`could not be read`: a file that cannot be opened, a folder
that cannot be listed). A handed file is never under a name the receiving step's
outputs are collected from. A later visit's files take the place of the earlier visit's; a
visit that failed or is retried hands on nothing, and a new attempt at an item (its pass
begins again) starts with none. A handed file is never graded and is no output of the
pass. The delivery receipt says what the visit wrote without declaring and what was not
handed on and why; the step's visit record (`step_visits.json`) and the try's result
(`summary.json` and the text `refactory-try` prints) say besides which step got each
file and where. A step of the mode, and a saved graph without the mark, behave as before: what
such a step leaves undeclared stays in its workspace. The same on the walker and the
spine. A tool step outside a pass, or a step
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

**No `to`, and the next agent's prompt is no knob.** A proposal's new step (`insert`,
`branch`, `parallelize`, `map`, `split`, `route`) whose output goes to the next agent is
wired the same way when that agent's prompt is a template: the platform makes the agent's
`<id>__task` knob, marked `platform` in its spec, its default the declared prompt and its
value that prompt with the `## <Fact>` section. The step itself, its declared prompt
included, stays as the mode has it. As with `to`, the knob holds the whole prompt, so a
later round can set it. A proposal's `to` naming such an agent makes the same marked
knob. `remove` (of the step, or of a map) takes the section out, and
when nothing but the declared prompt is left the knob goes too: the candidate is its
parent again. A knob that still holds another step's section, or a text a later round
set, stays. Only a proposal's edit does this; a mode's own build is unchanged, and
writing a candidate back as code writes the knob as an ordinary one.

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
new or gone). No time or cost is said in numbers unless the run's objective limits it:
then "Where points are lost" gives the edited candidate's mean per item against the
bound (`time` from each item record's own `duration_s`, which both runtimes stamp from
the item's pass starting, `items.item_duration`; `cost` as the evaluation's cost over
its items).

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
  `real tool calls: not counted here`: the line is said from the graph, which does not hold
  how many it called. Where the run kept the calls, the analysts read them under the item. A step under a declared `tool_policy` is said as that policy runs
  it (`evidence.POLICY_SOURCES`, one line for each of `tool_policy.POLICIES`): `refused`
  offers Claude Code's own tools in a fresh empty folder and refuses every call needing
  permission (a read-only one may run), so its calls are not counted either. A record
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
| node field: `added` | `add_node`, `insert_after`, `insert_before`, `wrap`, `split`, `parallel`, `loop`, `insert`, `parallelize`, `branch`, `route`, `merge` | *excluded by decision: set by the operator that adds the step* | - |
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
