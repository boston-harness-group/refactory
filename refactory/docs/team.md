# Work as a team

You can put a team of agents to work on a design run's first attempt, or on a search. The
agents share one board. Some research, some plan an approach, some build, some review the
best so far. Several builds run at once, each sealed in its own folder, and the best-scoring
build is kept. The team is opt-in: runs that don't ask for it behave exactly as before.

The team is a port of the team method of
[Swarm Refactory](https://github.com/akashgit/refactory-swarm). A few words this page uses:

- **the seed**: the starting version, the one every build tries to beat;
- **a scored mode**: a harness with a score, such as `banking77/route`;
- **a val split**: items held out to pick the winner, which builds never see;
- **an open text or code knob**: a setting the mode lets a search rewrite, such as a prompt
  or a function;
- **a pack**: a package of modes in your project's `.factory/packages`;
- **`<run>`**: the run's folder. A design run prints it when it stops at the card. A search
  prints it at the end; it is under `.factory/loop`, or where `--runs-root` says. Follow
  either kind of run with `refactory status --run <run> --follow`.

This page is the guide. The full rules are in
[the outer loop's team section](outer-loop.md#the-team---strategy-team),
[the CEO guide](ceo-guide.md) and [the command reference](cli.md).

## What it is

Every agent reads and writes one shared board:

```
  ┌────────────────────────────── the board ───────────────────────────────┐
  │  notes · strategies · reviews · every graded build and its parents     │
  └────▲──────────────────▲───────────────────▲───────────────────▲────────┘
       │                  │                   │                   │
   research          strategize             build               review
   notes for         one approach,     a sealed session:    what limits the
   the builders      new to the board  fresh, refine or     best, what to
                                       cross two builds     keep, what next
                                              │
                                              ▼
                                  graded; the best is kept
```

A free agent takes the next task: research once at the start, a strategy while fewer than
two are open, a review about every third build, otherwise a build. A build works on copies
of the files it may change, with no network and no view of the run's records. It is graded
as soon as it finishes.

In a design run the team makes only the first attempt. Design's own steps come before and
after it:

```
  your brief
      │
      ▼
  research and plan ──► the card: you approve the brief, the grader and the tests
                              │
                              ▼
  the team builds: up to 6 builds, 4 at a time, each in its own clone of your repository
                              │
                              ▼
  each build is graded: the test command's pass fraction, approved tests included;
  with a rubric, a judge ranks builds that tie
                              │
                              ▼
  the best build is design's first attempt ──► design's normal check and reviews
                                                  │ pass               │ fail
                                                  ▼                    ▼
                                      a pull request or branch    design's builder fixes it
```

## When to use it, and when not

Use it when:

- there is a fast, automatic score with room to improve: tests that fail today, or a metric
  that can go up;
- the how is open, so different builds can try different things;
- you would rather pay for several agents at once to get a result sooner.

Use plain `refactory design` or another strategy when:

- the brief already fixes the code. If it says exactly what to write, every build writes the
  same thing and there is nothing to choose between;
- nothing can score the builds automatically. A judge then compares them, which is a model's
  opinion, not a test run;
- the starting project already passes every test. Builds can at best tie it;
- you need a dollar cap on a design run. Design takes none (see [Money](#money));
- you need a dollar cap on a route Refactory cannot price, such as DeepSeek.

## Route 1: a team builds a design run's first attempt

```bash
refactory design "Give calc.py a History class that keeps the last 10 results, newest first" \
  --check "python3 -m unittest discover -s tests -t . -q" \
  --mode team_design/design --target ~/code/calc-app --headless
```

- `--target` is the git repository to change (here, your own `calc-app`). The run works in
  a worktree of it on its own branch, `refactory/run-<id>`, so your checkout is not touched. Leave `--target` out to
  build from scratch: the run starts a new project in `~/refactory-projects/<name>`, and the
  tests the design step writes grade the builds.
- `--check` is the test command. Prefer a pytest or unittest command: those are scored test
  by test. Other runners are scored by their final summary or exit status
  ([known gaps](known-gaps.md#team-design)).

**The card.** The run researches and plans, then stops at the strategy gate with a card.
Without `--headless` it asks you at the terminal. With `--headless` it prints the command
that answers, and `refactory steer --run <run> --gates` prints the card again, with the
files your answer approves. Read, in this order:

1. **How builds are compared** (in *Technical details*): `tests: N approved`, or that a judge
   compares the builds, and why the tests cannot.
2. **The brief** (`team/brief.md`): what every builder reads.
3. **The grader** (`team/grader.json`): the test command, and an optional rubric a judge uses
   to rank builds that tie. Builders never see the rubric.
4. **The approved tests** (`team/tests/`). They run with the project's own tests, and
   together they decide which build wins. Builders cannot write or change tests.
5. **Warnings.** The card warns when the brief names a test file, when you asked for tests
   and none were written, and when the starting project already passes every test.

**Answer at the card.** Approve, or send it back with what to change:

```bash
refactory steer --run <run> --verdict gate_strategy=proceed --resume
refactory steer --run <run> --verdict gate_strategy=reloop --note "also test an empty history" --resume
```

You can approve up front instead, with `--approve gate_strategy=proceed` on the design
command. That approves the grader and tests without anyone reading them, and the run warns
you. Keep it for scripts whose grader you have already checked.

**Steer while the team builds.** A note reaches every build that starts after it:

```bash
refactory steer --run <run> --note "keep the public names short" --kind info
refactory steer --run <run> --note "must not change evaluate()" --kind constraint
```

An `info` note is context. A `correction` or `constraint` is also audited after the
attempt, and if the attempt misses it, the work goes back to design's builder. A note given
with a `proceed` or `reloop` verdict and no `--kind` counts as a correction. Say
`--kind info` for a plain remark. More: [live control](live-control.md).

**What you get back.** Design's normal ending: a pull request when the reviews pass, or the
branch alone with `--no-pr`. The approved tests are delivered with the change. The run
folder keeps the team's records in `<run>/team_build/`:

- `trace.jsonl`: every team call and decision;
- `checks/`: each grading's output;
- `state.json`: the board;
- `inputs.json`: what the team was given;
- `store.git`: every build.

The run's `team_build` fact names the build kept, its scores, how builds were compared and
whether it beat the starting project. If no build beats the starting project, the best
attempt still goes on to design's checks and reviews, with a warning. If no build made a
usable change, design's own builder goes on from the unchanged project.

**Knobs** (`--knob name=value`):

| knob | default | what |
|---|---|---|
| `team_agents` | 4 | agents at once, at most 16; 1 gives no speed-up |
| `team_builds` | 6 | builds graded at most |
| `team_time_s` | 3000 | the team's time in seconds, at most 3300 |
| `team_grade_s` | 180 | seconds one grading may run |
| `team_seed` | 0 | the seed of the team's choices |

## Route 2: a team improves a scored mode

The mode needs a val split and an open text or code knob for the builds to write.
`banking77/route` has both. Set the budget in a saved profile, preview it, then run:

```bash
refactory profile-save --name team-small \
  --spec '{"settings":{"max_cost_usd":10,"validation_reserve_usd":2,"max_evaluations":12}}'
refactory profile-resolve banking77/route --strategy team --profile team-small
refactory optimize banking77/route --strategy team --profile team-small \
  --provider anthropic --model claude-sonnet-5-5 --effort low
```

On a route Refactory cannot price, such as DeepSeek, drop the dollar settings and bound the
run by evaluations instead: `refactory optimize banking77/route --strategy team
--max-evaluations 12`. Without any limit a run may take 64 evaluations.

`--effort low` matters. In Swarm's pilot, one Sonnet 5.5 build cost about $1.05 at the default
effort and $0.11 at `low`, and its study ran builds at `low`.

Options, each given as `--strategy-option key=value`:

| option | default | what |
|---|---|---|
| `agents` | 4 | agents at once, 1 to 16 |
| `layout` | `flat` | `flat`, one board; or `islands`, separate boards with their own angle |
| `islands` | 2 | islands, with `layout=islands` only |
| `stages` | `rules` | how tasks are chosen: `rules`, `fixed` or `adaptive` |
| `shares` | | `fixed` only: e.g. `build:0.7,review:0.3` |
| `knobs` | every open text or code knob | the knobs builds may write, comma-separated |

The team runs its own loop, so `--epochs`, `--batch-size` and `--optimizer` have no effect.
Every build is graded and goes on the board, but it is accepted only when it scores
strictly higher on val than the current best. The run's last lines print the best score,
the report and the command that keeps the winner:

```bash
refactory best --run <run>
refactory adopt --run <run> --as banking77_team
```

`adopt` writes the winner as a new package, with its knob values written into the mode's
code. To stop a run early: `refactory steer --run <run> --stop`.

## Route 3: a Swarm problem file, as a pack, searched by a team

A [Swarm problem file](outer-loop.md#swarm-problem-files) is a plain Python module:

- `BRIEF`: the problem statement;
- `SEED`: the starting program (optional), whose `main()` returns a dict;
- one grader: `score(output)`, given the dict `main()` returned, or `evaluate(program)`,
  given the program's source. It returns a number, or `(number, feedback)`, or `None` for
  an invalid candidate. Higher is better;
- optionally, the hidden `validate` and `test` graders.

Turn it into a pack in a project, a folder of your own (`<project>`), then search it. The
profile is saved in that project, so save it there too. From the Refactory checkout, with
the shipped example:

```bash
uv run python -m refactory_packages.problem_files \
  refactory/refactory_packages/problem_files/benchmarks/job_shop.py <project>/.factory/packages
refactory profile-save --project <project> --name team-small \
  --spec '{"settings":{"max_cost_usd":10,"validation_reserve_usd":2,"max_evaluations":12}}'
refactory optimize job_shop/job_shop --strategy team --project <project> --profile team-small \
  --provider anthropic --model claude-sonnet-5-5 --effort low
refactory adopt --run <run> --as job_shop_team --project <project>
```

For your own problem file, the first command prints the pack's mode name and the command
that searches it. The program runs sealed, and its grading calls no model, so a dollar cap
never refuses a grading.

## Money

- **Dollar caps.** `max_cost_usd` lives in a saved profile; `optimize` has no flag for it.
  `validation_reserve_usd` keeps part of it for the final scoring. At the *work line*, the
  cap less the reserve, no new model call starts.
- **Priced routes.** Refactory can price the Anthropic API's Claude models, and Opus 5.5 and
  Sonnet 5.5 on Vertex. A capped run on any other route is refused before the seed is
  scored. That includes DeepSeek, and the `claude_code` and `codex` backends, which bill
  through their own products. Use a priced route, or drop `max_cost_usd`
  ([dollar limits](cli.md#dollar-limits)).
- **How the team spends under a cap.** Before a task starts, it holds what it is expected to
  cost. A first Sonnet 5.5 build holds about $0.28 on the Anthropic API and $0.31 on Vertex
  (twice that on Opus 5.5). A research, strategy or review call holds about $0.05. A task
  starts only if its hold fits under the work line, and the search ends when none fits.
- **A cap too small for one build** is refused before any model call, with the least cap
  that fits: `raise max_cost_usd to at least $… or lower validation_reserve_usd`.
- **The reserve warning.** After the seed is scored, the run warns when the reserve looks
  too small for the agents and the final scoring, and names the amount. For example: `team:
  the reserve ($0.25) may not cover 4 agents cut at the work line plus final scoring; about
  $0.32 is safer (validation_reserve_usd)`. It does not stop the run. Set the amount it
  names next time.
- **The ledger can read slightly over the cap.** A request cut in flight is charged an
  estimate that errs high.
- **Design runs take no dollar cap**, so neither does their team. Bound them with
  `team_builds`, `team_time_s`, `--max-tokens` and `--max-elapsed-s`. `--max-tokens` counts
  every token, cache reads included. On Sonnet 5.5, allow about $1.70 per million tokens
  counted that way ([known gaps](known-gaps.md#team-design)). In acceptance runs, a small
  change cost about $1.30.

## What is known

- **Swarm Refactory's Study 2** (pre-registered): Claude Sonnet 5.5, a team of 4 against one
  agent, $3 per run, 5 problems, 140 runs.
  - No quality difference was detected. The standardized difference was −0.10 run-to-run
    standard deviations (95% interval −0.44 to +0.26, p = 0.56); the arms differed by at
    most 0.015 of the gap to the best known answer on every problem.
  - The team finished 3.2–4.1× sooner on every problem, about 3.6× overall.
  - Its limits: one model, one budget, one team size, and numerical and search problems,
    not software tasks.
  - [Swarm's results](https://github.com/akashgit/refactory-swarm/blob/main/RESULTS.md)
- **This port.** Its speed has not been measured, and no quality gain has been shown. In a
  design run the team builds only the first attempt. Research, planning, reviews and later
  attempts stay one at a time.
- **What the acceptance runs covered.** Real runs on Claude Sonnet 5.5 checked that every
  route works end to end, on a fresh clone of main after the merge:
  - plain design, unchanged;
  - a team design run graded by approved tests, with a steering note sent mid-build;
  - a team search of a problem-file pack under a $0.90 cap: 0.68 → 0.86, adopted, and scored
    the same in a fresh project.

  Earlier runs covered websites, a page built from nothing, a math library stopped and
  resumed, and an agent new to Refactory. These runs show that the pieces work together.
  They do not show that a team is faster or better.

## Troubleshooting

| You see | Why | Fix |
|---|---|---|
| `--mode team_design/design builds in a worktree of the target repository, so it takes no --no-worktree or --source-project` | the team builds in clones of a git worktree | give `--target <repo>`, or no target for a new project; or run plain `refactory design` |
| `… cannot run here: a build is an agent session whose shell is sealed …` (design) or `team: a build is an agent session whose shell is sealed … this run cannot seal one: …` (optimize) | the machine's sandbox (macOS `sandbox-exec`, or Linux user namespaces) did not pass its probe, or the build's route is not the DSH backend on an API route | run where the sandbox works (a container may block user namespaces); use an API route on DSH; or run plain design or another strategy |
| the seal refusal ends `a sealed step runs on the dsh backend with the run's model …, and no DSH provider is chosen for it` | the run is on the `claude_code` backend, and a Claude Code subscription alone cannot run a sealed build: builds run on DSH, on an API route | choose a DSH provider for the model, as the message says: `refactory model set --provider <provider> --model <model>`, with that provider's key ([models](models.md)) |
| `team: the validation gate needs val items, but …` | the mode has no val split, so nothing can select (`discovery_math` has none) | give the run a parts manifest with a val part, or pick a mode whose Task has one |
| `team: a build writes an open text or code knob, and the mode declares none` | builds have nothing to write (`circle_packing/adaptive` has no such knob) | pick a mode with an open text or code knob (`knobs=…` only narrows the ones a mode has) |
| `max_cost_usd is set, but the run's route cannot be priced: …` | a cap on an unpriced route, such as DeepSeek (`… has no price`), or the `claude_code` or `codex` backend (`… bills through its own product`) | a priced Claude route, or drop `max_cost_usd` and bound the run by `--max-evaluations` |
| `team: a build's first hold is about $… more than the $… work line …` | the cap less the reserve cannot fit even one build | raise `max_cost_usd` to the amount named, with room for research and a strategy, or lower the reserve |
| `team: the reserve ($…) may not cover …` | a warning: the reserve looks small for the agents | set `validation_reserve_usd` to the amount named |
| an option is refused | the team does not read it, or it needs another option (`shares` needs `stages=fixed`; `islands` needs `layout=islands`) | see the options table above |
| `optimize` has no `--max-cost-usd` | dollar caps live in a profile | `refactory profile-save`, then `--profile` |
| the card says a judge will compare the builds | the test command runs no test or cannot run, the approved tests cannot be named or run, a dependency is missing, or the starting project already passes every test and there is no rubric | answer `reloop` and ask for tests that work, or install what is missing; the card says which |
| every build scores the same | tests that every build passes cannot tell them apart; with a rubric a judge ranks them, and with none the first build is kept | approve tests the starting project fails, or a rubric; leave the how open in the brief |
| the run warns that no build beat the seed | the builds could at best tie it, or did worse | the best attempt still goes to design's checks; tighten the tests, or use plain design |
| the search stopped early: three builds in a row made no candidate (in design, none the grader accepted), or five tasks in a row failed | builds could not change anything useful, or the route kept failing | read the trace (`team_trace.jsonl` in a search, `team_build/trace.jsonl` in design); check the knobs builds may write, the tests and the route |

More known limits: [known gaps](known-gaps.md#team-design).
