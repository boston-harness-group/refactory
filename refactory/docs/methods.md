# Adding an optimization method

refactory is meant to be the PyTorch of harnesses: an optimization method (an outer
loop, a parent policy, a proposer) is put together from building blocks that already
exist, not written as a private copy of them. This page lists those blocks, where they
live, and the rule for adding one.

## The rule

1. **Compose what exists.** A new method uses the core parent pickers, proposers,
   validation gate, final evaluation, budgets and trace below, rather than writing
   its own.
2. **Register through the package route.** A new parent picker or proposer goes in a
   package's `Package.optimizers`; a new outer loop goes in `Package.strategies`. Both are
   then selectable by name through the normal settings (`optimizer`, `parent_picker`,
   `strategy`), with no new CLI flag and no edit to a core table.
3. **A genuinely new general piece goes in core, once.** If the method needs something
   other methods could use (a selection rule, a frontier, a sampler), put it in
   `refactory_dsh` (one copy) and make the method import it. A method package keeps
   only what is specific to that method.
4. **A faithful port says so and pins it.** A port that must reproduce an upstream
   algorithm exactly says so in its module docstring and pins its behaviour with a
   fixed-seed test that compares the whole decision trace, so moving a shared piece
   into core cannot change it unnoticed.

Review checks this: a new method reuses the core pickers, proposers, gate, final
evaluation and trace, and any helper it duplicated has been moved to core.

## The building blocks

| block | where | what it gives a method |
|---|---|---|
| parent pickers: `archive`, `evolutionary`, `islands`, `hill_climb`, `map_elites`, `pareto` (GEPA's per-item frontier; its functions in `refactory_dsh/optim/pareto.py`) | `refactory_dsh/optim/policies.py` (`ParentSelector`) | which candidate to edit next. Write `select` only. Each picker gets `ProposalContext.val_scores` (one val mean per candidate); one that sets `uses_item_scores = True` (as `pareto` does) also gets `ProposalContext.val_item_scores` (each judged candidate's per-item val scores, keyed by the run's HMAC of the item id, never test; a proposer never sees them). It draws from `ParentSelector.rng`, so a resumed run picks again what it picked before |
| proposers: `autoresearch` (the model proposer), `random` | `refactory_dsh/optim/random_optimizer.py` (`Optimizer`) | the edits. Write `propose`. The base class validates every proposal before it costs an evaluation. A proposer that calls a model gets the run's model through `bind_model` |
| picker + proposer pairing | `refactory_dsh/optim/compose.py` (`PickedParent`) | a picker chooses the parent and any proposer writes the edits (`parent_picker` setting) |
| registration | two routes: `optim.register` / `strategies.register` for the library's own table, and `Package.optimizers` / `Package.strategies` (`refactory_dsh/nn/package.py`) for a package, found by `registry.contributed` | selectable by name. `optim.resolve` / `strategies.resolve` look in the library's table, then in the usable packages. A package that reuses a library name or another package's name (or lists a class of the wrong kind) is left out whole, as a package that fails to load is: listings show it under `unavailable_packages` with why, and a run or profile naming one of its pieces is refused with that reason. Profiles validate both, against the project's packages |
| the strategy API | `refactory_dsh/outerloop.py` (`OuterLoop`, `Run`) | `Run.attempt` (apply and validate a proposal), `Run.evaluate` / `Run.evaluate_many` (`EvalRequest`: a candidate, a part, chosen items, a seed), `Run.part_item_scores` (per-item val scores, HMAC-keyed, val only), `Run.shared_scores`, budgets (`Run.budget_left`, `Run.rollouts_left`, `BudgetStopped`; `Run.at_work_line`: at the dollar work line nothing starts and the calls running finish on the reserve, so a strategy with work in flight waits for it rather than cut it; `Run.reserve_cost` / `Run.settle_cost` / `Run.remaining_cost_usd`: hold an estimate of work before starting it, under the work line, priced after by `Run.workers_cost` of the workers `workers.noting_workers` noted, and `Run.work_line_reason` to end on when nothing more fits; `Run.cost_limit`: the dollar limit and its reserve, to warn at launch when the reserve looks small for the work), `Run.keep`, `Run.stop`, `Run.save_strategy_state` |
| validation gate | `outerloop.ValidationGate` | accept a candidate only on a strictly higher val score; the incumbent; shared-item scoring when an incident left an item out |
| final evaluation | `outerloop.FinalEvaluation` | score the winner and the seed on test once, at the end |
| strategy trace | `refactory_dsh/strategy_trace.py` (`TraceRecorder`, `ask`) | one JSONL trace of decisions and model calls, with retries and call keys, so a run can be replayed |
| pairwise judge | `refactory_dsh/pairwise_judge.py` (`PairwiseJudge`, `judge_client`) | a model compares candidates two at a time against a rubric, in both positions, with repeats and ties, every call charged to the run's budget and traced; an optional hidden rubric and a separate val judge route ([the pairwise judge](outer-loop.md#the-pairwise-judge)) |
| early stop | `OuterLoop.should_stop` | a hook a strategy overrides to end the search early |
| run header | `OuterLoop.run_shape` | a hook a strategy that runs its own loop, and so ignores the epochs and the batch size, overrides to say what shapes its search instead: the header then reads `run · strategy <name> · <shape>` (the team's: `4 agents · one board · stage policy rules`). It returns `""` by default, and a plain run's header is unchanged |
| train minibatches | `train_minibatch` setting (default loop); `EvalRequest.items` (strategies) | score a candidate on a sample of train rather than all of it |
| team blocks (package `team`; another pack imports them after naming `team` in its `Package.requires`, as `team_design` does) | `refactory_packages/team`: `engine.Engine` and the seams it reaches candidates through (`seams.Workspace`, `seams.Grader`), `scheduler.Agents` (several agents' calls at once, applied in task order), `board.Board`, `bandit.Bandit`, `policy` (`rules`, `by_shares`), `island.Island` | a team of agents on a shared board over any place candidates live: write a `Workspace` and a `Grader`, and a driver that subclasses `Engine` ([how the pieces fit](#the-teams-pieces)) |

## Worked examples

- **GEPA** (`refactory_packages/gepa`): the core per-item frontier
  (`refactory_dsh/optim/pareto.py`, the same code as the `pareto` picker) fed by
  `Run.part_item_scores`, plus GEPA reflection (its prompt, its instruction
  extractor, its merge), `ValidationGate`, `FinalEvaluation` and `TraceRecorder`. Its
  package keeps only the program pool and the GEPA-specific steps. It passes its one
  shared generator to the core frontier functions, so its draws are GEPA's, pinned by
  `test_fixed_seed_gepa_trace_is_unchanged`.
- **SkillOpt** (`refactory_packages/skillopt`): its analysts, merge and slow update
  (`SkillOptProposer`), plus `ValidationGate`, `FinalEvaluation`, `TraceRecorder`
  and `Run.evaluate_many`. Its early stop is the `should_stop` hook.
- **Team** (`refactory_packages/team`, run as `refactory optimize <package>/<mode>
  --strategy team`): a team of agents on a shared board, as one outer loop, `TeamLoop`.
  The package declares no modes:
  `Package(name="team", modes=(), strategies=(TeamLoop,))` registers the loop through
  `Package.strategies`, so `strategies.resolve("team")` finds it by package discovery; it
  is not in the library's `STRATEGIES` table. Each knob file a build changes becomes a `set_knob` edit, several
  making one compound proposal, which `Run.attempt` validates before anything is spent.
  `Run.evaluate_many` rolls the child out on train (the evidence later tasks see) and on
  val. `ValidationGate` accepts the child only on a strictly higher val score, and
  `Run.keep` keeps every judged child, accepted or not. `FinalEvaluation` scores the
  seed, the best and the final candidate on test. `TraceRecorder` writes
  `team_trace.jsonl`, and every model call goes through `strategy_trace.ask`. A task
  starts only while `Run.budget_left` and `Run.rollouts_left` have room for one more
  build, and `Run.at_work_line` lets the tasks in flight finish at the dollar work line.
  Under a cost limit (`max_cost_usd`) each task also holds what it is expected to cost
  before it starts (`Run.reserve_cost`: the costliest task of its stage so far, or, before
  one, its stage's first hold priced on its route, `costs.first_hold`), so the team starts
  only the tasks that fit under the work line, and the rest wait for a task in flight to be applied
  and its hold settled (`Run.settle_cost`); when none fits and none is in flight, the
  search ends on the line, its reason (from `Run.work_line_reason`) naming the task that
  could not start, its hold and what was left. A new run whose build's first hold is more
  than the whole work line (`Run.cost_limit`) is refused before any model call. Once the
  seed is scored it warns when the reserve (`Run.cost_limit`) is less than a request per agent
  and the end-of-run scoring (`costs.reserve_advice`).
  The package keeps only what is the team's: the engine, the board, the stage policy,
  the build-mode bandit, the scheduler and the islands. Its engine reaches candidates
  through two seams (`seams.py`: a `Workspace` and a `Grader`), so the `team_design`
  pack drives the same engine over git commits and a test command, with no `Run`. The
  policy and the bandit are ports of Swarm Refactory's;
  `test_a_fixed_seed_trace_is_unchanged` pins the bandit's choices. Its options and run
  files are in [the outer loop](outer-loop.md#the-team---strategy-team).

### The team's pieces

| piece | module | its job |
|---|---|---|
| driver | `team/loop.py` (`TeamLoop`, over a run) or `team_design/driver.py` (`TeamDriver`, over a repository) | subclasses `Engine`; tells it whether the budget has room and what ended it (`_room`, `_spent`, and under a cost limit `_reserve` and `_settle`), and saves and loads its state |
| engine | `team/engine.py` (`Engine`) | chooses each task, makes its call on an agent's thread, applies it on its own thread in task order, writes the trace |
| seams | `team/seams.py` (`Workspace`, `Grader`) | the only way the engine reaches candidates: where they live and how they are scored. `team/mode_state.py` implements both over a mode state; `team_design/git_workspace.py` and `team_design/grader.py` over git commits and a test command |
| board | `team/board.py` (`Board`) | every note, strategy, candidate, review and refused build, and the views a request shows (train evidence only) |
| stage policy | `team/policy.py` | which stage a free agent takes next: the rules, or fixed or adaptive shares |
| bandit | `team/bandit.py` (`Bandit`) | a build's mode: fresh, refinement or crossover |
| scheduler | `team/scheduler.py` (`Agents`) | runs the agents' calls at once and hands them back in task order |
| islands | `team/island.py` (`Island`) | one board, bandit and policy counts per island on the islands layout |
| costs | `team/costs.py` | under a cost limit, the dollar estimates a run has before it has measured its own: a stage's first hold (`first_hold`), the least limit a build fits under beside the reserve (`limit_for`) and the reserve a launch should keep (`reserve_advice`) |
| requests | `team/stages.py` and `team/build.py` (mode states), `team_design/requests.py` (repositories) | each stage's prompt and the reader of its reply |

The module docstrings hold the detail.

### Adding a stage to the team

The stages are written into several modules, which change together. A new stage (say
`critique`) touches:

1. `team/policy.py`: `STAGES`; `SHARE_STAGES` and `DEFAULT_SHARES` if a fixed share
   may name it; `rules` and `by_shares`, which choose it; `MOST_BETWEEN_BUILDS` if it
   changes how many tasks may come between builds.
2. `team/engine.py`: `NODES` (its model-route node, `team_<stage>`) and `ROLES` (who
   writes its board entries); the `_apply` dispatch and a new `_<stage>` method that
   applies its reply.
3. `team/seams.py`: a `<stage>_request` method on `Workspace`.
4. Both workspaces, which implement every request: `team/mode_state.py` and
   `team_design/git_workspace.py`.
5. Both prompt sets: `team/stages.py` and `team_design/requests.py`. They share the
   reply formats (`<STAGE>_REPLY`) and the reader (`stages.read_<stage>`), which live in
   `team/stages.py`, and the engine calls the reader where it asks the request.
6. `team/board.py`: the entry kind it writes and the views that show it.
7. The state versions: `STATE_VERSION` in `team/loop.py` and `team_design/driver.py`,
   each raised, with the old version refused.
8. The docs: the stage list in [the outer loop](outer-loop.md#the-team---strategy-team)
   and the node list a profile's `node_routes` may name.

## A picker and a proposer in a package

```python
from refactory_dsh.nn import Package
from refactory_dsh.optim import Optimizer, ParentSelector, Proposal


class Freshest(ParentSelector):
    """Breed from the newest candidate."""

    name = "freshest"
    policy = "the newest candidate"

    def select(self, ctx, n, parents):
        return list(parents[-1:]) * n


class SetTone(Optimizer):
    name = "set_tone"

    def __init__(self, *, k=3, seed=0):
        super().__init__(k=k)

    def propose(self, ctx, n, parents):
        return [Proposal(edit={"op": "set_knob", "name": "tone", "value": "terse"},
                         parent=parents[0].id)]


PACKAGE = Package(name="my_methods", optimizers=(Freshest, SetTone))
```

Where the package lives decides who can select it:

- **A project's packages** (`<project>/.factory/packages/<name>/`, put there by
  `python -m refactory_dsh.registry add <dir> --project <project>` or by create
  mode): selectable in runs and profiles of that project (`--project <project>` on
  the command line). `python -m refactory_dsh.registry disable <name>`
  switches a package off for the project, and its strategies and optimizers go with
  its modes.
- **Installed packages** (`refactory/refactory_packages/<name>/`, shipped with
  refactory): selectable everywhere.

Then a run selects them by name: `--optimizer set_tone`, or `parent_picker: freshest`
in a profile, paired with any proposer. A run records which package and version
provided each package strategy, optimizer and picker, and a resume refuses a
different one. A picker keeps `population = True` (the default) to get every judged
candidate under `selection: pool`, and set it to `False` for a single-line picker, as
`hill_climb` does, which keeps `selection: checkpoint` as its default.
`tests/test_package_optimizers.py` runs this route end to end through the command
line.

See [the outer loop](outer-loop.md) for how to run a search, the selection modes, speed
settings, reading the report and the run record.

More guides (benchmark packages, edit operations, node kinds and judges) will follow.
