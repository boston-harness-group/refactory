# Refactory

![Refactory — agentic harnesses, built to improve](refactory/docs/assets/refactory-hero.svg)

**A language for building agent harnesses, and an outer loop that improves them.**

An agent harness is everything around the model that turns it into a working system: which agents run, in what order, what gets checked, and when work goes back for another try. Refactory gives harnesses a language. You write a harness as a graph — a set of steps connected by the flow of work — in [Refactory's DSL](refactory/docs/tutorials/01-write-a-mode.md), and that graph runs, shows its progress and takes your steering as it works. Because the harness is written in a language rather than scattered across prompts and scripts, it can be improved like code. Refactory's outer loop takes a task with a score, rewrites the harness in that same language, tries the result, and keeps what measurably does better. The same language builds your workflows, runs them, and writes the optimizers that improve them, so a new search method is a few parts composed, not a new system.

[Get started](refactory/docs/getting-started.md) · [Terminal & GUI](refactory/docs/interfaces.md) · [Command reference](refactory/docs/cli.md) · [Write a mode](refactory/docs/tutorials/01-write-a-mode.md) · [Panel guide](refactory/docs/tutorials/07-pick-and-watch-from-the-panel.md) · [Upstream compatibility](refactory/docs/upstream-compatibility.md)

## What you can do

### Design: build a checked artifact

Build software, files or reports against a brief and a check command. Design works on its own branch in a git worktree and delivers a pull request when `gh` is logged in. Use `design_fast` for a smaller graph with one coder, one QA agent and one repair.

<!-- TODO(measured example): design_fast example, command + measured time, from the outer-loop session -->
_Example coming: a measured `design_fast` run._

[Authoring guide →](refactory/docs/tutorials/03-author-with-a-model.md)

### Create: turn a brief into a reusable harness

Create builds a package of modes from a brief — a single-run harness, or one bound to a dataset of inputs. Edit revises an existing mode with provenance and optional score comparison.

<!-- TODO(measured example): Game of 24: create builds a harness, command + measured time, from the outer-loop session -->
_Game of 24: `create` builds a harness — measured example coming._

### Outer loop: improve a harness against a task

Point the optimizer at a scored mode and a task. It proposes changes, evaluates candidates and keeps what measurably does better. [How it searches ↓](#outer-loop-in-detail)

<!-- TODO(measured example): Game of 24: optimize improves the harness, command + measured result, from the outer-loop session -->
_Game of 24: `optimize` improves the harness — measured example coming._

## Quickstart

Requires Git, [Node.js](https://nodejs.org/) `^22.19` or `>=24`, and [uv](https://docs.astral.sh/uv/). The installer sets up the pinned dependencies, Python environment and DSH profile.

```bash
git clone https://github.com/boston-harness-group/refactory.git
cd refactory
./install.sh
uv run refactory list
```

<!-- TODO(measured example): first real result in 10–15 min (Game of 24 create + optimize), with timed install -->
_Coming: your first real result in 10–15 minutes._

**No key needed — a 1-minute look at the mechanics.**

```bash
uv run refactory optimize circle_packing/adaptive \
  --optimizer random --preset knob_only --evaluator walker \
  --epochs 2 --batch-size 4 --max-evaluations 8 --seed 5 \
  --runs-root .factory/loop/first-search

uv run refactory leaderboard --run .factory/loop/first-search
uv run refactory best --run .factory/loop/first-search
```

This example needs no model key. It demonstrates candidate changes, scores and a recorded stopping condition. Use a new run directory for a separate search.

Keep the winner as a new package:

```bash
uv run refactory adopt --run .factory/loop/first-search --as first_tuned
uv run refactory package verify first_tuned
uv run refactory package smoke first_tuned/adaptive
```

The original package remains available. [Continue the walkthrough →](refactory/docs/getting-started.md)

## Create mode in detail

Create produces a package of modes from a brief — a single-run harness, or one bound to a [Task](refactory/docs/datasets.md) for repeated items. Generated packages live in `.factory/packages/`.

For small tasks, `create_fast` and `edit_fast` use one coder and one QA agent sequentially, with one repair by default. Full modes add research, reviewer fan-out, separate health/code/adversarial reviews and Overwatch. Canonical smoke runs inside bounded repair before QA sign-off; reviewers need evidence from that run. [Fast modes and budgets](refactory/docs/budgets-fast-modes.md)

Edit revises an existing mode: `--knob allow_regression=true` skips original-mode execution and score comparison while still validating the revised mode and preserving provenance. The default is false. [Evidence and graph details](refactory/docs/authoring-validation.md) · [Authoring guide →](refactory/docs/tutorials/03-author-with-a-model.md)

## Outer loop in detail

Graphs run on two runtimes: a TypeScript spine that runs interactive sessions from the terminal and browser, and a Python walker that the outer loop uses to evaluate candidates.

Start with a task: items and a scorer, written as a `tasks.Dataset` subclass or a small TOML card ([Tasks](refactory/docs/tasks.md)). Check it before you optimize: `refactory task check <task>` confirms that a correct answer passes and that empty or garbage output fails, that the answer cannot be read from what the workflow receives, and that IDs and splits are sound.

Then choose how to search:
- **Edits:** knob values and prompt text, and the graph's structure: inserting, removing, splitting or rewiring steps, a check that sends work back, parallel branches, and sealed code steps. Every proposal is validated before it is evaluated.
- **Proposers:** `autoresearch` is a model proposer that reads item traces and diagnoses failures (`--analysts 1` adds analysts that read every item in full); `random` proposes without a model; parent pickers choose what to build on: hill climb (the best so far) or a population (archive, evolutionary, islands, MAP-Elites, Pareto).
- **Strategies:** the default loop plus built-in strategies such as best-of-N, reflective, tree search, staged curriculum and Autoscientists. Packages add their own, such as SkillOpt and GEPA, built from the same library pieces. [Outer-loop reference](refactory/docs/outer-loop.md)
- **Selection:** with a validation split, candidates are kept by validation score under a selectable rule (`checkpoint`, `single`, `pool`, or `paired`, a paired statistical test), and the winner is audited on held-out items before adoption.

Save the settings as a named [optimization profile](refactory/docs/optimization-profiles.md), preview its objective and validation contract, and launch the same settings from CLI or GUI. Each run retains its exact resolved snapshot. Candidate comparison includes lineage, changes, raw and size-penalized scores, failures, trial count and spread (standard deviation, min, max), duration and available cost/usage.

During a search you can add instructions, keep or reject candidate branches, pause/resume/stop at generation boundaries, and request adoption. A failed or unaudited candidate cannot be treated as a verified winner. A run may finish without finding an improvement.

Run-wide token/elapsed caps are optional and unset by default; fast work is bounded by its graph, repair policy and operation timeouts. [Choose a budget](refactory/docs/budget-strategy.md) · [Optimization tutorial →](refactory/docs/tutorials/02-optimize-it.md)

## Terminal and browser

| Terminal | Browser |
|---|---|
| `refactory ceo` for conversation and approval gates | CEO chat for authoring and node-by-node interaction |
| `refactory optimize` for explicit search configuration | Modes panel for saved profiles, knobs, search and resource limits |
| `status`, `candidate`, `steer`, `adopt` for inspection and control | Run once, live graph/worker activity, questions and candidate comparison |

```bash
uv run refactory ui --port 3081 --no-open
```

Open the exact URL the server prints, token and all (`http://127.0.0.1:3081/?token=…`). Select the checkout as your workspace, then create a session.

Configure a model in **Settings → Models**, or run `uv run refactory model set --provider <provider> --model <model>`. [Model setup →](refactory/docs/models.md)

## Models and workers

DSH is the default worker runtime. Codex and Claude Code are optional worker backends. New workers default to **`skip`**, which bypasses native permission checks and sandbox restrictions — tools have the access available to your OS account. Choose `--permission-mode default` or **Native permission policy** in the GUI to retain the backend's checks. [Routing and worker guide →](refactory/docs/models.md)

## Updating

After `git pull`, run `./install.sh` again and restart any running `refactory ui`; it is safe to repeat. [More on updating](refactory/docs/getting-started.md#updating)

## Learn and contribute

| Start here | Go deeper |
|---|---|
| [Getting started](refactory/docs/getting-started.md) | [Architecture](refactory/docs/architecture.md) |
| [Concepts](refactory/docs/concepts.md) | [Python API](refactory/docs/api/index.md) |
| [Tutorials](refactory/docs/tutorials/index.md) | [Tasks and datasets](refactory/docs/datasets.md) |
| [Terminal and GUI](refactory/docs/interfaces.md) | [Verification](refactory/docs/verification.md) |
| [Models and credentials](refactory/docs/models.md) | [Contributing](refactory/docs/contributing.md) |

[Release validation record](refactory/docs/release-validation-20260926.md) · [Discovery and live help](refactory/docs/discovery.md) · [Worker routing](refactory/docs/worker-routing.md)
