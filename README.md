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
| `gate` | Decides where work goes next. Code, a model, or you (an approval gate) give the verdict: move on, or send the work back |
| `fork` / `join` | Run branches in parallel and wait for all of them |
| `data` | Run the steps inside it over every item of a task |

![A harness is a graph: a data node runs solve → check → gate over every puzzle, and the gate sends wrong answers back; the five node kinds below](refactory/docs/assets/refactory-graph.svg)

**The outer loop improves the graph.**

![The outer loop: propose a change to prompts, settings or the graph, validate it, score it on training items, keep it if it does better on validation; when the search ends, check the winner on held-out items and adopt it](refactory/docs/assets/refactory-outer-loop.svg)

The proposer reads what went wrong on each item, so changes target real failures. Every proposal is checked before it runs. When the task has validation and held-out items, candidates are kept by their validation score and the winner is checked on items the search never saw; without them, the loop selects on training scores and says so.

## Install

Requires Git, [Node.js](https://nodejs.org/) `^22.19` or `>=24`, and [uv](https://docs.astral.sh/uv/).

Tested on Linux. On macOS, key files (`~/.ssh`, `~/.aws`, a `.env`) are not hidden from model-written code yet; see [Known gaps](refactory/docs/known-gaps.md#safety).

```bash
git clone https://github.com/boston-harness-group/refactory.git ~/refactory
cd ~/refactory
./install.sh
```

Then choose a model and save its key. With a DeepSeek key, for example:

```bash
mkdir -p ~/.dsh && echo 'DEEPSEEK_API_KEY=sk-your-key' >> ~/.dsh/.env
uv run refactory model set --provider deepseek-official --model deepseek-v4-pro
uv run refactory doctor      # should end "local configuration ready (authentication not tested)"
```

That stored choice is the model every run uses. CLI runs choose their model with `--provider` and `--model` for one run instead (pass both), and `uv run refactory runtime` shows which model a run here would use (look for the summary line on stderr: `model: <provider>/<model> (<source>) · ready: <yes|no|unverified>`; `yes` means the model's configuration and key were found, `no` means it is missing or the configuration is invalid, and `unverified` means it could not be checked here, so the first run tests it). For Anthropic, OpenAI and other providers, or to manage keys in the browser, see [Models](refactory/docs/models.md).

**Any other provider** that speaks the OpenAI or Anthropic API works through a `refactory.workers.json` file in the refactory checkout (`~/refactory/refactory.workers.json`), which runs read wherever you start them. A project you trusted (`refactory trust`, as create's own projects are) or the folder `REFACTORY_PROJECT` names may declare providers in its own `refactory.workers.json` too; for a provider both declare, the project's wins. A file in any other folder is not read. Create the file with a provider profile, export the key, and select the model:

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

`api` is `openai-completions`, `openai-responses`, `anthropic-messages` or `google-generative-ai`. Set `contextWindow` to your model's real context window, in tokens. The room a step has to write its answer is the window minus what is already in the conversation, so a value that is too small makes long design and create steps stop with "max-tokens". With 65536 they do; with 131072 the README's design run completed. Optionally, add `"maxTokens": <n>` to the model entry to cap how many tokens the model may write in one reply; without it, DSH uses the model's known limit, or 128,000. Export the key and check:

```bash
export MYPROVIDER_KEY=your-key
uv run refactory model set --provider myprovider --model my-model
uv run refactory doctor
```

`doctor` reports the model as **WARN** with "key MYPROVIDER_KEY is set … authentication not tested", and ends with `local prerequisites ready; model configuration unverified (authentication not tested)`. Unverified means refactory found the key but has not sent it to the provider: the first run is what tests it. `doctor` checks that the key is set and that `api` is one of those four, but the key itself is first tried by the first run. A missing key or another `api` value is a **MISS** that says which. See [Models](refactory/docs/models.md) and [Worker routing](refactory/docs/worker-routing.md) for the full field reference.

## Quickstart

**1. Build something that passes a check** (30–60 minutes). Design researches the problem, plans the approach, builds it on its own branch in a git worktree, and reviews its own work:

The target must be a git repository with at least one commit. On a machine where git has never been used, set your name first: `git config --global user.name "Your Name"` and `git config --global user.email you@example.com`.

```bash
(mkdir -p ~/wordcount && cd ~/wordcount && git init -q && git commit -q --allow-empty -m init)
uv run refactory run \
  "Build wordcount.py, which prints a file's line, word and character counts as wc -l -w -m counts them, as three numbers separated by spaces, and a plain-ASCII sample.txt" \
  --mode design --name wordcount --target ~/wordcount \
  --check 'test "$(python wordcount.py sample.txt)" = "$(wc -l -w -m < sample.txt | xargs)"'
```

The run researches, designs, builds, and reviews in sequence; each step is one model session.

Each step prints one line as it finishes; a step that is waiting on the model can be quiet for a few minutes, which is normal. Watch progress in another terminal with `refactory status --follow` (when one run is going, `--run` is not needed). The run ends with a `Results:` line naming the branch and where the files are. To try what it built:

```bash
cd <the worktree path from the Results line>
python wordcount.py sample.txt
```

An interactive run (a tty) pauses at the design card (`design.md` in the run folder) for approval. For unattended runs (scripts, CI, an agent), add `--approve gate_strategy=proceed` to the command. If a run already stopped at the gate, approve it with `refactory steer --run <workdir> --verdict gate_strategy=proceed --resume` (the exact command is printed when the run stops). `design` opens a pull request when the target has a GitHub remote and you have run `gh auth login`; without them, the work stays on the run's branch and `delivery.json` lists the commands that publish it.

**2. Watch the outer loop work** (no model key needed): a small search over the settings of a shipped circle-packing harness.

```bash
uv run refactory optimize circle_packing/adaptive \
  --optimizer random --preset knob_only --evaluator walker \
  --epochs 2 --batch-size 4 --max-evaluations 8 --seed 5 \
  --runs-root .factory/loop/first-search

uv run refactory leaderboard --run .factory/loop/first-search
uv run refactory best --run .factory/loop/first-search
```

8 candidates, score 0.875 → 0.955. Keep the winner as a new package — `adopt`
writes the winner's graph and knob defaults as readable `build()` and `declare()`
methods, so the adopted mode is ordinary Python you can read and edit:

```bash
uv run refactory adopt --run .factory/loop/first-search --as first_tuned
uv run refactory package verify first_tuned
uv run refactory package smoke first_tuned/adaptive
```

**3. Let a model drive it** (about 20 minutes on DeepSeek): a similar search, with the model reading each round's results and proposing the next changes instead of random settings. The model takes several minutes per round; `uv run refactory status --run .factory/loop/model-search` in another terminal shows what it is doing.

```bash
uv run refactory optimize circle_packing/adaptive \
  --optimizer autoresearch --evaluator walker \
  --epochs 2 --batch-size 4 --max-evaluations 8 --seed 5 \
  --runs-root .factory/loop/model-search
```

Each epoch proposes changes, evaluates candidates on the task, and keeps what scores better.

Measured on two seeds: 0.875 → 1.080 both times, against 0.955 for the random search.

**4. Build a harness from a description** (60–120 minutes), then **revise it** (about an hour). Create researches the task, plans the approach, writes the code, then runs and reviews its own work. It writes each new package into a project folder of its own under `~/refactory-projects/`, never into the refactory checkout ([Create mode →](refactory/docs/tutorials/03-author-with-a-model.md)):

```bash
mkdir -p ~/my-harnesses && cd ~/my-harnesses
uv run --project ~/refactory refactory run "A harness that solves Game of 24 puzzles" \
  --mode create --name game24_pack --task refactory_packages.game24.tasks:Game24Task
```

The run researches the task, writes the harness code, runs the check, and reviews the package. Watch progress with `refactory status --follow`.

Create also pauses at the design gate for approval; add `--approve gate_strategy=proceed` for unattended runs. The run ends with `refactory: Done. Package game24_pack installed (…)`; the brackets list the checks, such as `self-check passed after 1 build · all checks passed`. If create runs out of attempts, it ends with `refactory: Draft — <why>.` instead, says where the draft is kept and how to install it as it is, and exits with code 4. The installed package is in `~/refactory-projects/game24_pack/.factory/packages/game24_pack/`. `refactory list` shows its mode; the model names it, here `game24_pack/solve`. To change it, describe the change and pass the same `--name`, so edit revises the package in place instead of writing a new one:

```bash
cd ~/refactory-projects/game24_pack
uv run --project ~/refactory refactory run "Also report how many puzzles were solved and the average time per puzzle" \
  --mode edit --revise game24_pack/solve --name game24_pack
uv run --project ~/refactory refactory list    # still one game24_pack
```

If create or edit runs out of attempts, it still delivers its best attempt, as a draft: nothing is installed, the ending starts `refactory: Draft —` and the last line says where the draft is and the `refactory package add …` command that installs it as-is. Such a run exits 4, not 0 (see Exit status below), and any code other than 0, 4 or 5 is a failure.

The revised package's `.origin.json` records `revision_of`, its score after the edit (and before, when edit could compare them), and any default it changed.

Edit mode is a preview in this release. `CONTRACT.md` in the package folder shows what its modes take and give ([Contracts →](refactory/docs/contracts.md)). On Linux, the code create builds runs walled off from your keys, using bubblewrap or Landlock ([Safe by default →](refactory/docs/getting-started.md#safe-by-default-model-written-code-is-kept-from-the-usual-key-locations)). What is not finished yet: [Known gaps →](refactory/docs/known-gaps.md)

## Your own task, end to end

One whole cycle on a tiny example: make a Task from your data, have create build a harness for it, score the harness, then let the outer loop try to improve it. Every command runs unattended.

Every command uses the model you chose with `refactory model set` in [Install](#install) above; set it first.

The data is 20 support messages, each labelled with the team that should handle it: `billing`, `technical`, `account` or `other`. The labels follow a house rule that the brief below does not mention: changing or cancelling a plan goes to `account`, and anything broken goes to `technical`, even on a payment page.

**1. Make a Task** (seconds). A Task is a set of items plus a scorer. `task from` reads a data file, infers the fields, writes a card and checks it; `task check` runs the same checks again, for example after you edit the card:

```bash
mkdir -p ~/tickets && cd ~/tickets
cp ~/refactory/examples/support-tickets/tickets.jsonl .
uv run --project ~/refactory refactory task from tickets.jsonl --scorer answer_match
uv run --project ~/refactory refactory task check tickets.toml
```

It takes `message` as the input and `label` as the answer, splits the items 12/4/4 into training, validation and test (each team in every part), and writes `tickets.toml`. Every check reads PASS or SKIP. The warnings that the validation and test parts have fewer than 10 items are expected on a set this small. `answer_match` also accepts a reply such as "The answer is billing"; without `--scorer`, a card with labels gets exact matching, and `task check` warns that it is fragile. For anything custom, subclass `tasks.Dataset` ([Tasks →](refactory/docs/tasks.md)).

**2. Create a harness for it** (about 1.5 to 2 hours with DeepSeek V4.1 Flash, most of it design and review; `refactory status --follow` in another terminal shows what it is doing). Create researches the task, writes the harness, runs it on the items and reviews it ([authoring guide](refactory/docs/tutorials/03-author-with-a-model.md)):

```bash
uv run --project ~/refactory refactory create \
  "Route each support message to the team that should handle it: billing, technical, account or other" \
  --task tickets.toml --name tickets_pack --headless --approve gate_strategy=proceed
```

It ends `refactory: Done. Package tickets_pack installed (…)`, and the package lives in `~/refactory-projects/tickets_pack`. The model names the mode: in our run it was `tickets_pack/route`; if yours differs, use the name `refactory list` shows. For a mode create built, the inputs you pass with `--knob` (for example `target` or `bug`) are listed in its README; its contract card does not list them yet.

**3. Score it** (under a minute):

```bash
cd ~/refactory-projects/tickets_pack
uv run --project ~/refactory refactory list
uv run --project ~/refactory refactory run tickets_pack/route --headless
```

It ends `refactory: Done. tickets_pack/route finished.` and prints the score: `Mean item score 1 on 20 items (20 passed)` in one of our runs, `0.8 on 20 items (16 passed)` in another. Create reads the items while it researches, so its harness may already follow the house rule, or may miss parts of it.

**4. Try to improve it** (from a minute to about 20 minutes, depending on how much the model proposes), with a deliberately tiny search: one round of two candidates. Then keep the result as a new package and run it.

By default `optimize` refuses a package a model wrote. The loop runs the harness's code, its scorer and its Task in its own process, outside the wall that keeps model-written code away from your keys, so it goes on only when you opt out with `REFACTORY_WORKSPACE_SANDBOX=unconfined`. For that one command, the package's code and agents run with your account's full access and could read your keys. Read the package first (`.factory/packages/tickets_pack/`), or run this on a machine or account that holds no keys you care about ([Safe by default →](refactory/docs/getting-started.md#safe-by-default-model-written-code-is-kept-from-the-usual-key-locations)). The adopted copy is a package a model wrote too, so the same holds for searching it.

```bash
REFACTORY_WORKSPACE_SANDBOX=unconfined uv run --project ~/refactory refactory optimize tickets_pack/route \
  --epochs 1 --batch-size 2 --runs-root .factory/loop/tickets
uv run --project ~/refactory refactory adopt --run .factory/loop/tickets --as tickets_tuned
uv run --project ~/refactory refactory run tickets_tuned/route --headless
```

In our run the starting harness already scored 1 on the training, validation and test items, so the model proposed no change. The search ends `Best score 1.0 (started at 1.0) after 1 evaluations. … The best is the mode as it was, so there is nothing to adopt.` `adopt` still copies it as `tickets_tuned` (`Adopted as tickets_tuned: score 1.0 vs 1.0`), and that package's run ends `Mean item score 1 on 20 items (20 passed)`, after a warning that `tickets_tuned declares no INPUTS`. When the search does change the mode, its ending prints the `adopt` command to keep the winner.

In another run the starting harness scored 0.75 on the validation items; the model proposed two changes and one reached 1.0, but it scored 0.75 on the four test items, so the search ended with `the winner overfit (…)` and exit 1, and `adopt` refused it (`pass --allow-overfit to adopt it anyway`). That is the overfit guard working: with four test items, one item is 25 points.

Read this step as the machinery at work, not a promise: the loop runs the harness on the training items, reads which ones failed and why, proposes changes to the harness's code and settings, checks each candidate, and keeps one only if it does better on the validation items. With four validation items, one item is 25 points, so a search this small can just as well keep the starting harness. Larger sets and longer searches are where it pays off (see Results below; [Optimization tutorial →](refactory/docs/tutorials/02-optimize-it.md)).

What the loop can change, how it proposes, and how it selects: [Outer-loop reference →](refactory/docs/outer-loop.md)

## Results

Measured with DeepSeek v4-pro as both the task model and the optimizer, on this release and its release candidates. Each line is one command you can rerun.

| Task | Model | Command | Start → result |
|---|---|---|---|
| Circle packing, 26 circles, maximise the sum of radii (best known 2.6360) | DeepSeek v4-pro | `refactory optimize discovery_math/circle_packing --optimizer autoresearch --epochs 4 --batch-size 4 --max-evaluations 17` | sum of radii 0.96 → **2.6175**, 99.3% of best known (leaderboard score 0.36 → 0.99); a second run reached 2.6224 within its first 5 candidates; the model rewrote the starting program into a scipy optimiser over the centres with a linear program for the radii |
| Banking77 intent routing, 12 look-alike intents, 480 messages split 168/156/156 by intent | DeepSeek v4-pro | `refactory optimize banking77/route --optimizer autoresearch --epochs 2 --batch-size 3 --max-evaluations 7` | held-out test 75–78% → **84.0–84.6%** in each of 4 runs (+6.4 to +9.0 points; the audited run showed no overfit flag); the model wrote a decision procedure for the look-alike intents |

Scores depend on the model. A model with a smaller output limit scores lower where proposals rewrite a whole program (the circle-packing row): on a fast, low-output model the same command reached about 0.96 of the leaderboard score instead of 0.99.

The circle-packing task builds its sandboxed Python (numpy, scipy) on first use.

## Build your own optimizer

Strategies, proposers, parent pickers and rankers are library parts, so a new search method is a small class, not a fork of the system. SkillOpt and GEPA ship as packages built this way. [How to add a strategy →](refactory/docs/outer-loop.md#strategies-and-how-to-add-one)

## When to use Refactory

- You want a working harness from a plain-words description, which you can then read, run and optimize.
- You have an agent workflow and a way to score it, and want it to get better without hand-tuning prompts.
- You want to compare search methods, including your own, on the same harness and task, with the same measurements.
- You want long agent runs you can watch, steer and resume, from a terminal or a browser.

## Terminal and browser

- **Terminal:** `refactory run` to run any mode with approvals, `refactory optimize` to search, `status` / `steer` / `adopt` to watch and control runs.
- **Browser:** start the UI, then open the exact URL it prints, token and all (`http://127.0.0.1:3081/?token=…`); if port 3081 is taken, pick another, such as `--port 3082`. The Modes panel runs and optimizes modes and shows the live graph.

  ```bash
  uv run refactory ui --port 3081 --no-open
  ```
- **Models and workers:** DSH is the default worker; Codex and Claude Code are optional. New workers run with your account's permissions (`skip`); use `--permission-mode default` to keep the backend's own checks (it does not hide your credentials; see [Safe by default](refactory/docs/getting-started.md#safe-by-default-model-written-code-is-kept-from-the-usual-key-locations)). [Models →](refactory/docs/models.md)
- **Exit status** (scripts and CI) of `refactory run`: 0 the run finished (create: the package is installed; design: its pull request or branch is ready); 4 it delivered its best attempt as a draft (a create or edit package kept aside, not installed, or a design's draft pull request); 5 done, unverified (--unverified-ok makes it 0); any other code means it did not finish (a bad argument, a stop, a failure, or the worker's own exit code passed on). The run's last line says which. [Exit codes →](refactory/docs/cli.md#exit-codes)
- **Updating:** after `git pull`, run `./install.sh` again and restart `refactory ui`. [More →](refactory/docs/getting-started.md#updating)

## Learn more

[Getting started](refactory/docs/getting-started.md) · [Concepts](refactory/docs/concepts.md) · [Tutorials](refactory/docs/tutorials/index.md) · [Contracts](refactory/docs/contracts.md) · [Chains (preview)](refactory/docs/chains.md) · [Known gaps](refactory/docs/known-gaps.md) · [Stability promise](refactory/docs/stability.md) · [Architecture](refactory/docs/architecture.md) · [Python API](refactory/docs/api/index.md) · [Contributing](refactory/docs/contributing.md) · [Changelog](CHANGELOG.md)

**Acknowledgements:** the SkillOpt and GEPA strategies port their authors' methods, and the math discovery tasks derive from SkyDiscover (Apache-2.0).
