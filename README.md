# Refactory

![Refactory — agent harnesses, optimized for your task](refactory/docs/assets/refactory-hero.svg)

**A language for building agent harnesses, and an outer loop that improves them.**

A harness is everything around the model: which agents run, in what order, what gets checked, and when work goes back for another try. In Refactory you write a harness as a graph. The graph runs, shows its progress and takes your steering. The outer loop takes a task with a score, rewrites the harness, and keeps what measurably does better.

[Get started](refactory/docs/getting-started.md) · [Command reference](refactory/docs/cli.md) · [Write a mode](refactory/docs/tutorials/01-write-a-mode.md) · [Tasks](refactory/docs/tasks.md)

## Install

Requires Git, [Node.js](https://nodejs.org/) `^22.19` or `>=24`, and [uv](https://docs.astral.sh/uv/).

Tested on Linux. On macOS, key files (`~/.ssh`, `~/.aws`, a `.env`) are not hidden from model-written code yet; see [Known gaps](refactory/docs/known-gaps.md#safety).

```bash
git clone https://github.com/boston-harness-group/refactory.git ~/refactory
cd ~/refactory
./install.sh
```

## Choose a model

Save a key and pick a model. With a DeepSeek key, for example:

```bash
mkdir -p ~/.dsh && echo 'DEEPSEEK_API_KEY=sk-your-key' >> ~/.dsh/.env
uv run refactory model set --provider deepseek-official --model deepseek-v4-pro
uv run refactory doctor      # should end "local configuration ready (authentication not tested)"
```

Every run uses that model. `doctor` checks that the key is set; the first run is what tests it. CLI runs choose their model with `--provider` and `--model` for one run instead (pass both). `uv run refactory runtime` shows which model a run here would use. Anthropic, OpenAI and other providers: [Models](refactory/docs/models.md).

<details>
<summary>Any other provider that speaks the OpenAI or Anthropic API</summary>

Put a provider profile in `~/refactory/refactory.workers.json`:

```json
{
  "provider": "myprovider",
  "model": "my-model",
  "provider_config": {
    "myprovider": {
      "displayName": "My Provider",
      "api": "openai-completions",
      "apiKeyEnv": "MYPROVIDER_KEY",
      "baseURL": "https://api.example.com",
      "models": [{"id": "my-model", "contextWindow": 131072}]
    }
  }
}
```

`api` is `openai-completions`, `openai-responses`, `anthropic-messages` or `google-generative-ai`. Set `contextWindow` to your model's real context window, in tokens; a value that is too small makes long design and create steps stop with "max-tokens". Then:

```bash
export MYPROVIDER_KEY=your-key
uv run refactory model set --provider myprovider --model my-model
uv run refactory doctor
```

`doctor` ends with `local prerequisites ready; model configuration unverified (authentication not tested)`. Field reference: [Models](refactory/docs/models.md) · [Worker routing](refactory/docs/worker-routing.md)

</details>

## 1. Build a tool from one sentence (design)

The quickest real result: describe a small tool and a check it must pass. Design researches, plans, builds it on its own branch and reviews it (30–60 minutes). The target must be a git repository with one commit.

```bash
(mkdir -p ~/wordcount && cd ~/wordcount && git init -q && git commit -q --allow-empty -m init)
uv run refactory run \
  "Build wordcount.py, which prints a file's line, word and character counts as wc -l -w -m counts them, as three numbers separated by spaces, and a plain-ASCII sample.txt" \
  --mode design --name wordcount --target ~/wordcount \
  --check 'test "$(python wordcount.py sample.txt)" = "$(wc -l -w -m < sample.txt | xargs)"'
```

With a GitHub remote and `gh auth login` it opens a pull request; otherwise the work stays on the run's branch and `delivery.json` lists the commands that publish it. It stops once at the design for your approval, then ends with a `Results:` line naming the branch and folder; `cd` there and run `python wordcount.py sample.txt`. Add `--approve gate_strategy=proceed` to run it unattended. On a machine where git has never been used, set `git config --global user.name` and `user.email` first. [More on design, create and edit →](refactory/docs/getting-started.md)

## 2. Build a harness from a description (create)

Create builds a whole harness: describe the job in a sentence, point it at a Task (the items and how each is scored), and it researches the task, plans the steps, writes the code, runs it on the items and reviews its own work (60–120 minutes). You get a package you can run, read, edit and improve with the outer loop.

```bash
mkdir -p ~/my-harnesses && cd ~/my-harnesses
uv run --project ~/refactory refactory run "A harness that solves Game of 24 puzzles" \
  --mode create --name game24_pack --task refactory_packages.game24.tasks:Game24Task
```

It ends `refactory: Done. Package game24_pack installed (…)`; `refactory list` shows its mode. The code it writes runs walled off from your keys. To change the harness later, describe the change with `--mode edit` (a preview). Your own data works the same way: see [Your own task, end to end](#4-your-own-task-end-to-end). [Create and edit →](refactory/docs/tutorials/03-author-with-a-model.md)

What create builds is a graph of steps like this one ([Concepts](refactory/docs/concepts.md)):

![A harness is a graph: a data node runs solve → check → gate over every puzzle, and the gate sends wrong answers back; the five node kinds below](refactory/docs/assets/refactory-graph.svg)

## 3. Improve a harness automatically (outer loop)

No model key needed for this one.

Watch the outer loop improve a harness. The task: place 26 circles in a square so their radii add up to as much as possible. The harness is a small search program with settings (how fine its placement grid is, what order it places circles in, how much budget it gets); the outer loop tries different settings, scores each version on the task, and keeps the best.

```bash
uv run refactory optimize circle_packing/adaptive \
  --optimizer random --preset knob_only --evaluator walker \
  --epochs 2 --batch-size 4 --max-evaluations 8 --seed 5 \
  --runs-root .factory/loop/first-search

uv run refactory leaderboard --run .factory/loop/first-search
uv run refactory best --run .factory/loop/first-search
```

Expect 8 candidates, score 0.875 → 0.955. Keep the winner as a new package, written as ordinary Python you can read and edit:

```bash
uv run refactory adopt --run .factory/loop/first-search --as first_tuned
uv run refactory package verify first_tuned
uv run refactory package smoke first_tuned/adaptive
```

How the loop works:

![The outer loop: propose a change to prompts, settings or the graph, validate it, score it on training items, keep it if it does better on validation; when the search ends, check the winner on held-out items and adopt it](refactory/docs/assets/refactory-outer-loop.svg)

More: [Outer-loop reference](refactory/docs/outer-loop.md)

## 4. Your own task, end to end

Make a Task from your data, have create build a harness for it, score it, then let the outer loop try to improve it. Every command runs unattended. Set a model first ([Choose a model](#choose-a-model)).

The data is 20 support messages, each labelled with a team: `billing`, `technical`, `account` or `other`.

**1. Make a Task** (seconds). A Task is a set of items plus a scorer.

```bash
mkdir -p ~/tickets && cd ~/tickets
cp ~/refactory/examples/support-tickets/tickets.jsonl .
uv run --project ~/refactory refactory task from tickets.jsonl --scorer answer_match
uv run --project ~/refactory refactory task check tickets.toml
```

Expect `tickets.toml`, items split 12/4/4 into training, validation and test, and every check PASS or SKIP. The warnings about fewer than 10 items are expected. More: [Tasks](refactory/docs/tasks.md).

**2. Create a harness for it** (about 1.5 to 2 hours with DeepSeek V4.1 Flash). Watch it with `refactory status --follow` in another terminal.

```bash
uv run --project ~/refactory refactory create \
  "Route each support message to the team that should handle it: billing, technical, account or other" \
  --task tickets.toml --name tickets_pack --headless --approve gate_strategy=proceed
```

Expect `refactory: Done. Package tickets_pack installed (…)`. The package lives in `~/refactory-projects/tickets_pack`. The model names the mode; ours was `tickets_pack/route`. If yours differs, use the name `refactory list` shows. If create runs out of attempts it ends `refactory: Draft — <why>.`, says where the draft is, and exits with code 4. More: [Create mode](refactory/docs/tutorials/03-author-with-a-model.md).

**3. Score it** (under a minute).

```bash
cd ~/refactory-projects/tickets_pack
uv run --project ~/refactory refactory list
uv run --project ~/refactory refactory run tickets_pack/route --headless
```

Expect `refactory: Done. tickets_pack/route finished.` and a score: `Mean item score 1 on 20 items (20 passed)` in one of our runs, `0.8 on 20 items (16 passed)` in another.

**4. Try to improve it** (a minute to about 20 minutes): one round of two candidates, then keep the result and run it.

> **Warning: this command can expose your keys.** By default `optimize` refuses a package a model wrote. It goes on only when you opt out with `REFACTORY_WORKSPACE_SANDBOX=unconfined`. For that one command, the package's code and agents run with your account's full access and could read your keys. Read the package first (`.factory/packages/tickets_pack/`), or run this on a machine or account that holds no keys you care about. The adopted copy is a package a model wrote too, so the same holds for searching it. [Safe by default →](refactory/docs/getting-started.md#safe-by-default-model-written-code-is-kept-from-the-usual-key-locations)

```bash
REFACTORY_WORKSPACE_SANDBOX=unconfined uv run --project ~/refactory refactory optimize tickets_pack/route \
  --epochs 1 --batch-size 2 --runs-root .factory/loop/tickets
uv run --project ~/refactory refactory adopt --run .factory/loop/tickets --as tickets_tuned
uv run --project ~/refactory refactory run tickets_tuned/route --headless
```

Two outcomes we measured:

- **Nothing to improve.** The harness already scored 1, so the search ended `Best score 1.0 (started at 1.0) after 1 evaluations. … The best is the mode as it was, so there is nothing to adopt.` `adopt` still copied it (`Adopted as tickets_tuned: score 1.0 vs 1.0`).
- **Overfit caught.** The harness started at 0.75 on validation. One change reached 1.0 but scored 0.75 on the four test items, so the search ended with `the winner overfit (…)` and exit 1, and `adopt` refused it.

With four validation items, one item is 25 points, so a search this small can just as well keep the starting harness. Larger sets and longer searches are where it pays off. More: [Optimization tutorial](refactory/docs/tutorials/02-optimize-it.md) · [Outer-loop reference](refactory/docs/outer-loop.md)

## Work as a team (opt-in)

A team of agents can do a design run's first attempt, or a search. The agents research, plan, build and review on one shared board, several builds run at once, and the best-scoring build is kept. Runs that don't ask for a team behave exactly as before.

```bash
# design: a team builds the first attempt, graded by the tests you approve on the plan's card
uv run refactory design "<what you want>" --check "<test command>" --mode team_design/design

# optimize: a team improves a scored mode; --max-evaluations bounds it, since the DeepSeek route above takes no dollar cap
uv run refactory optimize banking77/route --strategy team --max-evaluations 12
```

A team spends more than one agent, and its speed in Refactory has not been measured. For what is known, see [Swarm Refactory's study](https://github.com/akashgit/refactory-swarm/blob/main/RESULTS.md): a team of 4 matched one agent's quality at equal dollars and finished about 3.6× sooner. Dollar caps (`max_cost_usd`, in a saved profile) need a Claude route (Anthropic, or Opus or Sonnet 5.5 on Vertex); on any other route a capped run is refused at the start. The real runs that checked the team used Claude Sonnet 5.5.

When to use it, the three routes step by step, money, and fixes for the refusals you may hit: [Work as a team](refactory/docs/team.md)

## Results

Measured with DeepSeek v4-pro as both the task model and the optimizer. Each line is one command you can rerun. Scores depend on the model.

| Task | Command | Start → result |
|---|---|---|
| Circle packing, 26 circles, maximise the sum of radii (best known 2.6360) | `refactory optimize discovery_math/circle_packing --optimizer autoresearch --epochs 4 --batch-size 4 --max-evaluations 17` | sum of radii 0.96 → **2.6175**, 99.3% of best known |
| Banking77 intent routing, 12 look-alike intents, 480 messages split 168/156/156 | `refactory optimize banking77/route --optimizer autoresearch --epochs 2 --batch-size 3 --max-evaluations 7` | held-out test 75–78% → **84.0–84.6%** in each of 4 runs |

## More to try

- **Build software that passes a check** with design mode, and **build or revise a harness from a description** with create and edit (edit is a preview): [Get started](refactory/docs/getting-started.md#4-choose-the-output-you-want) · [Create and Edit](refactory/docs/tutorials/03-author-with-a-model.md)
- **Browser UI:** run the command below, then open the exact URL it prints, token and all (`http://127.0.0.1:3081/?token=…`).

  ```bash
  uv run refactory ui --port 3081 --no-open
  ```
- **Other workers:** DSH is the default worker; Codex and Claude Code are optional. New workers run with your account's permissions (`skip`). `--permission-mode default` keeps the backend's own checks, but it does not hide your credentials. [Models](refactory/docs/models.md)
- **Let a model drive the search:** the same circle-packing search with `--optimizer autoresearch` instead of `--optimizer random` (needs a model key); measured 0.875 → 1.080 on two seeds, against 0.955 for random. [Outer loop](refactory/docs/outer-loop.md)
- **Write your own optimizer:** [How to add a strategy](refactory/docs/outer-loop.md#strategies-and-how-to-add-one)
- **Scripts and CI:** `refactory run` exits 0 the run finished (create: the package is installed; design: its pull request or branch is ready); 4 it delivered its best attempt as a draft (a create or edit package kept aside, not installed, or a design's draft pull request); 5 done, unverified (--unverified-ok makes it 0); any other code means it did not finish (a bad argument, a stop, a failure, or the worker's own exit code passed on). The run's last line says which. [Exit codes](refactory/docs/cli.md#exit-codes)
- **Updating:** after `git pull`, run `./install.sh` again and restart `refactory ui`. [More](refactory/docs/getting-started.md#updating)

## Learn more

[Getting started](refactory/docs/getting-started.md) · [Concepts](refactory/docs/concepts.md) · [Tutorials](refactory/docs/tutorials/index.md) · [Work as a team](refactory/docs/team.md) · [Contracts](refactory/docs/contracts.md) · [Chains (preview)](refactory/docs/chains.md) · [Known gaps](refactory/docs/known-gaps.md) · [Stability promise](refactory/docs/stability.md) · [Architecture](refactory/docs/architecture.md) · [Python API](refactory/docs/api/index.md) · [Contributing](refactory/docs/contributing.md) · [Changelog](CHANGELOG.md)

**Working on Refactory with a coding agent:** the guidance agents follow is the playbook (`AGENTS.md`, the area guides, the skills and the checked lessons). It is the source of truth for how to change this repository, and CI keeps it true. [The agent guide](refactory/docs/contributing.md#the-agent-guide-the-playbook)

**Acknowledgements:** the SkillOpt and GEPA strategies port their authors' methods, and the math discovery tasks derive from SkyDiscover (Apache-2.0).

## History

Refactory began as [remote-factory](https://github.com/boston-harness-group/remote-factory), a multi-agent harness that Akash Srivastava built for designing and evolving software. That first version lives on in [`v1/`](v1/).

Refactory is remote-factory rebuilt on DSH, the DeepSeek Harness. DSH supplies the agent runtime, tools, sessions and model adapters. On top of it, Refactory adds modes written as graphs, live steering and an outer loop that improves them.

Its newest piece is a swarm: the team method from [Swarm Refactory](https://github.com/akashgit/refactory-swarm), also Akash's project. A team of agents works on one shared board, for searches (`--strategy team`) and for design runs (`--mode team_design/design`).
