# Refactory

![Refactory — agentic harnesses, built to improve](refactory/docs/assets/refactory-hero.svg)

**A language for building agent harnesses, and an outer loop that improves them.**

An agent harness is everything around the model that turns it into a working system: which agents run, in what order, what gets checked, and when work goes back for another try. Refactory gives harnesses a language. You write a harness as a graph, a set of steps connected by the flow of work, in [Refactory's DSL](refactory/docs/tutorials/01-write-a-mode.md), and that graph runs, shows its progress and takes your steering as it works. Because the harness is written in a language rather than scattered across prompts and scripts, it can be improved like code. Refactory's outer loop takes a task with a score, rewrites the harness in that same language, tries the result, and keeps what measurably does better. The same language builds your workflows, runs them, and writes the optimizers that improve them, so a new search method is a few parts composed, not a new system.

[Get started](refactory/docs/getting-started.md) · [Command reference](refactory/docs/cli.md) · [Write a mode](refactory/docs/tutorials/01-write-a-mode.md) · [Tasks](refactory/docs/tasks.md)

## How it works

**A harness is a graph.** Each node is one step, and edges carry the work from step to step:

| Node | What it does |
|---|---|
| `agent` | A model with tools does a piece of work (draft, solve, review…) in its own workspace |
| `op` | A code step: deterministic Python that prepares inputs, runs a check or scores |
| `gate` | Decides where work goes next. Code, a model judge, or you (an approval gate) give the verdict: move on, or send the work back |
| `fork` / `join` | Run branches in parallel and wait for all of them |
| `data` | Run the steps inside it over every item of a task |

![A harness is a graph: a data node runs solve → check → gate over every puzzle, and the gate sends wrong answers back; the five node kinds below](refactory/docs/assets/refactory-graph.svg)

**The outer loop improves the graph.**

![The outer loop: propose a change to prompts, settings or the graph, validate it, score it on training items, keep it if it does better on validation; when the search ends, check the winner on held-out items and adopt it](refactory/docs/assets/refactory-outer-loop.svg)

The proposer reads what went wrong on each item, so changes target real failures. Every proposal is checked before it runs. When the task has validation and held-out items, candidates are kept by their validation score and the winner is checked on items the search never saw; without them, the loop selects on training scores and says so.

## Install

Requires Git, [Node.js](https://nodejs.org/) `^22.19` or `>=24`, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/boston-harness-group/refactory.git
cd refactory
./install.sh                 # about 1 minute (measured on a fresh clone with a fast connection)
uv run refactory model set --provider <provider> --model <model>
```

## Quickstart: three things to try

In order, these take about ⟨TODO measured⟩ minutes together.

**1. Design: build something that passes a check.** Describe a tool and give a command that proves it works. Refactory plans it, builds it on its own branch, checks it, and opens a pull request (with `gh` logged in; otherwise the work stays on the run's branch).
```bash
uv run refactory ceo "Build wordcount.py: print a file's line, word and character counts like wc -l -w -m" \
  --mode design_fast --name wordcount \
  --check 'test "$(python wordcount.py sample.txt)" = "$(wc -l -w -m < sample.txt | xargs)"'
cd <worktree printed by the run> && python wordcount.py sample.txt     # try what it built
```
⟨TODO measured: time, check passed first try?, where the files land⟩

**2. Create: turn an idea into a harness.** Describe the job, point it at a task, and get a harness you can run, read and edit.
```bash
uv run refactory ceo "A harness that solves Game of 24 puzzles" --mode create_fast --name game24_pack --task game24
uv run refactory list                                  # find the new mode
uv run refactory ceo game24_pack/<mode>                # run it: your baseline score
```
⟨TODO measured: time, mode name, baseline accuracy⟩

**3. Outer loop: make the harness better.**
```bash
uv run refactory optimize game24_pack/<mode> --optimizer autoresearch \
  --epochs 3 --max-evaluations ⟨N⟩ --runs-root .factory/loop/game24
uv run refactory leaderboard --run .factory/loop/game24          # every candidate, its changes and score
uv run refactory adopt --run .factory/loop/game24 --as game24_better
uv run refactory ceo game24_better/<mode>                       # run the improved harness
```
**Result:** ⟨TODO measured: accuracy before → after, time, and what changed, e.g. "added a step that checks the arithmetic and sends wrong answers back"⟩

## What a harness looks like in code

⟨TODO: the Game of 24 harness above as a short DSL file (~15 lines), kept in `examples/` and run by a test so it can't go stale⟩

## Optimize your own task

**1. Describe the task:** items plus a scorer. The quickest form is a TOML card; subclass `tasks.Dataset` for anything custom ([Tasks →](refactory/docs/tasks.md)):
```toml
source = "data/questions.jsonl"
id = "qid"
inputs = ["question"]
answer = "answer"
scorer = "exact_match"
split = { val = 0.2, test = 0.2, seed = 0 }
```
**2. Check it** before spending anything on it: a correct answer must pass, empty or garbage output must fail, the answer must not be readable from what the harness sees, and IDs and splits must be sound.
```bash
uv run refactory task check my_task.toml
```
**3. Build a harness for it and optimize it,** as in the Quickstart, with `--task my_task.toml`.

What the loop can change, how it proposes, and how it selects: [Outer-loop reference →](refactory/docs/outer-loop.md) · [Optimization tutorial →](refactory/docs/tutorials/02-optimize-it.md)

⟨TODO verify: `task check` and `--task` accept a card path; show real output⟩

## Build your own optimizer

Strategies, proposers, parent pickers and rankers are library parts, so a new search method is a small class, not a fork of the system. SkillOpt and GEPA ship as packages built this way.

⟨TODO: a ~15-line, tested example (e.g. a custom ranker or strategy) and the one-line config that uses it⟩

[How to add a strategy →](refactory/docs/outer-loop.md#strategies-and-how-to-add-one)

## Examples

| Example | What it shows | Result |
|---|---|---|
| Game of 24 (`game24`) | Create a harness, then let the loop add a checker | ⟨TODO measured⟩ |
| Circle packing (`circle_packing/adaptive`) | A population search you can tune with no model key (1 min) | 0.795 → 0.875, random search over settings (measured) |
| Math discovery (`discovery_math`) | Circle packing, Heilbronn and C2 from *When Does the Harness Matter for LLM-Driven Discovery?* | ⟨TODO⟩ |
| LiveMath (`livemath`) | Multi-step math reasoning over a dataset | ⟨TODO⟩ |
| SpreadsheetBench (`spreadsheetbench_v2`) | Agents editing real spreadsheets, graded by recalculation | ⟨TODO⟩ |

## Results

⟨Coming soon: measured outer-loop results on public benchmarks, each with its protocol and run record.⟩

## When to use Refactory

- You want a working harness from a plain-words description, which you can then read, run and optimize.
- You have an agent workflow and a way to score it, and want it to get better without hand-tuning prompts.
- You want to compare search methods, including your own, on the same harness and task, with the same measurements.
- You want long agent runs you can watch, steer and resume, from a terminal or a browser.

## Terminal and browser

- **Terminal:** `refactory ceo` to run any mode with approvals, `refactory optimize` to search, `status` / `steer` / `adopt` to watch and control runs.
- **Browser:** `uv run refactory ui --port 3081 --no-open`, then open the URL it prints. The Modes panel runs and optimizes modes and shows the live graph.
- **Models and workers:** DSH is the default worker; Codex and Claude Code are optional. New workers run with your account's permissions (`skip`); use `--permission-mode default` to keep the backend's own checks. [Models →](refactory/docs/models.md)
- **Updating:** after `git pull`, run `./install.sh` again and restart `refactory ui`. [More →](refactory/docs/getting-started.md#updating)

## Learn more

[Getting started](refactory/docs/getting-started.md) · [Concepts](refactory/docs/concepts.md) · [Tutorials](refactory/docs/tutorials/index.md) · [Architecture](refactory/docs/architecture.md) · [Python API](refactory/docs/api/index.md) · [Contributing](refactory/docs/contributing.md)

**Acknowledgements:** the SkillOpt and GEPA strategies port their authors' methods, and the math discovery tasks derive from SkyDiscover (Apache-2.0). ⟨TODO: license line and citation⟩
