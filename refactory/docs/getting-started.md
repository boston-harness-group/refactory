# Get started

> **Quick version:** the [README](../../README.md#1-build-a-tool-from-one-sentence-design) walks through
> install, a first design run, the outer loop, and your own task end to end. This page is
> the extended reference.

Start with a small offline search, then connect a model for authoring and interactive work. Run commands from the repository root.

## 1. Install

You need Git, [Node.js](https://nodejs.org/) `^22.19` or `>=24`, and [uv](https://docs.astral.sh/uv/). The installer sets up the pinned Node dependencies, Python environment, UI bundles and DSH graph profile.

```bash
git clone https://github.com/boston-harness-group/refactory.git
cd refactory
./install.sh
uv run refactory list
```

The repository must be accessible to your GitHub account. `uv` manages the Python environment. Run `./install.sh` again after every pull, then restart any running GUI; see [Updating](#updating).

> **Multiple checkouts.** The DSH graph profile links to whichever checkout
> last ran `install.sh`. A run from a different checkout (a second clone, a
> worktree, a contributor's branch) will refuse and name the command that
> relinks the profile. Run `install.sh` from the checkout you want to use, or
> run the named `dsh plugin --profile graph add` command it prints.
>
> **Pinned runs.** When a run is resumed after the driver moved to a new
> commit, a pin is created: a `graph-pin-<commit12>` profile in your own
> `$DSH_HOME` (`~/.dsh` unless you set it), pointing to a prepared worktree of
> the original commit. Your credentials stay in `$DSH_HOME`, which is unchanged.
> `refactory pin list` shows active pins; `refactory pin prune` removes unused ones.

### Builds and restarts

A workspace-wide build stamp covers all TypeScript packages the runtime loads.
At launch, `require_build()` compares the stamp against the current source. When
the build is stale:

- **CLI** (`refactory run`, `refactory optimize`): the launcher automatically runs
  `pnpm run build` before starting the run, unless a live run uses the same
  checkout — in that case it warns and continues on the existing build.  When the
  rebuild itself fails (e.g. a syntax error in a TS source), the launch continues
  with a warning naming the stale packages and the command to rebuild manually.
- **GUI** (`refactory ui`): a stale build logs a warning naming the stale packages
  and the command to rebuild (`pnpm run build`).  The GUI does not rebuild `lib/`
  underneath itself.

After every `git pull`, run `./install.sh` and restart any running GUI.

## 2. Try a search without a model

The shipped circle-packing example is deterministic. These options keep proposal generation and evaluation offline:

```bash
uv run refactory optimize circle_packing/adaptive \
  --optimizer random --preset knob_only --evaluator walker \
  --epochs 2 --batch-size 4 --max-evaluations 8 --seed 5 \
  --runs-root .factory/loop/first-search
uv run refactory leaderboard --run .factory/loop/first-search
uv run refactory best --run .factory/loop/first-search
```

Read the candidate changes and their scores. This mode has no dataset split, so its holdout is explicitly not applicable. Use a fresh run directory for a separate experiment.

Keep the winner as a new package:

```bash
uv run refactory adopt --run .factory/loop/first-search --as first_tuned
uv run refactory package verify first_tuned
uv run refactory package smoke first_tuned/adaptive
```

Use another package name if `first_tuned` already exists. Adoption preserves the original package; in the new one, the winner's knob values are the defaults, so `first_tuned/adaptive` runs as the winner did without any `--knob` flags.

## 3. Open the GUI and configure a model

```bash
uv run refactory ui --port 3081 --no-open
```

Open the exact URL printed by the server, including its token (`http://127.0.0.1:3081/?token=…`); `--no-open` only stops it from opening a browser itself. Choose this checkout as the workspace, then create a new session. A blank session can open the right sidebar's **Modes** tab; no introductory model message is needed.

In **Settings → Models**, configure a provider and save its API key with **Edit → API key → Apply**. Use the managed credential store for nested authoring and validation. An exported key or a repository `.env` alone does not survive nested execution's secret scrub. See [model setup](models.md#credentials-for-nested-execution).

```bash
uv run refactory doctor
uv run refactory runtime
```

Doctor checks the chosen provider's local configuration, not authentication or quota. Choosing a model in **Settings → Models** (or with `uv run refactory model set --provider <provider> --model <model>`) is the one choice every terminal run uses, and a GUI session starts on it; a terminal run with none uses the only provider with a key and says so, asks at a terminal when several have keys, or is refused ([First run](models.md#first-run)). CLI runs choose their model with `--provider` and `--model` for one run instead; `uv run refactory runtime` shows the route a run would use and where it came from.

New coding workers default to **Skip permission checks**, including full native sandbox bypass for DSH/Codex. Their tools can access what your OS account can access; on Linux, refactory's own wall still hides the listed key locations from these agents' commands. To keep the backend's own checks instead, choose **Native permission policy** in the Modes panel or pass `--permission-mode default` in the CLI. `--permission-mode default` does not hide your credentials from the agents: refactory's key cover applies only in the standard mode (`skip`, the default). Use `default` only in an environment that holds no secrets. Existing saved profiles and runs preserve their policy. [Worker permissions](models.md#model-provider-versus-coding-agent)

## Targets, uncommitted changes and worktrees

A Design run works on the repository its `target` knob names (or a new project when empty). Pass `--target /path/to/repo` in the CLI, or pick one from the GUI's target selector, which lists the same projects as `refactory projects`.

To start a run from your uncommitted changes, set `--knob include_uncommitted=true`. The run copies your modified, staged and untracked files into its worktree and commits them as its own base. Your checkout is never changed.

**Which modes get a worktree:** Design uses a git worktree. Create and edit stage their package in a per-run directory (not a git worktree, because `.factory/` is gitignored). Loop and optimize write only into their run directory and need no isolation.

## 4. Choose the output you want

| Your goal | Use | Result |
|---|---|---|
| Build a reusable workflow | Create | A registered package of modes |
| Revise an existing workflow | Edit | A new package with provenance and comparison status |
| Build software or another artifact | Design | An artifact checked against the supplied command and brief |
| Use a workflow you already have | Run its mode | Its declared outputs and execution evidence |
| Improve a scored workflow | Optimize | Candidate comparisons, audit and a winner eligible for adoption |
| Put a team of agents on either (opt-in) | Optimize with `--strategy team`, or Design with `--mode team_design/design` | The same results, from several agents at once; start with [Work as a team](team.md) |

Start an interactive terminal run:

```bash
uv run refactory run counting_pack/fixed_step \
  --knob target=8 --knob step=2 --intent "Count to eight and explain the recorded result."
```

The knobs supply the operation's inputs; prose intent does not change deterministic inputs automatically. The conversational CEO uses a model even when the underlying mode is deterministic.

To author a small artifact:

```bash
(mkdir -p ~/wordcount && cd ~/wordcount && git init -q && git commit -q --allow-empty -m init)
uv run refactory run \
  "Build wordcount.py, which prints a file's line, word and character counts as wc -l -w -m counts them, as three numbers separated by spaces, and a plain-ASCII sample.txt." \
  --mode design --name wordcount --target ~/wordcount \
  --check 'test "$(python wordcount.py sample.txt)" = "$(wc -l -w -m < sample.txt | xargs)"'
```

Review the proposed design when asked. The check compares the script's counts with `wc`, so it fails when they are wrong, not only when the script crashes; a check that only runs the script would pass on wrong counts. Still read the check evidence and review findings.

Once the reviews pass, the run opens a pull request, which needs `gh` logged in (`gh auth login`). Without a login the files stay on the run's branch, which the run names (a new project's `main` stays empty), and `delivery.json` in the run directory lists the commands that publish them. Authoring can take substantial time because the current default modes include research and review stages.

To author a reusable mode, follow [Create and Edit](tutorials/03-author-with-a-model.md). Choose a [Task](datasets.md) for repeated items, or `--single` explicitly for a one-off harness.

### Task utilities

Before optimizing on your own data, generate a task card and check it:

```bash
uv run refactory task from data/questions.jsonl --out my_task.toml
uv run refactory task check my_task.toml
```

`task from` infers fields and writes a TOML card; `task check` validates the scorer, splits, IDs and leak resistance. See the [README's "Your own task, end to end"](../../README.md#4-your-own-task-end-to-end) section for a worked example.

### Create mode

Create builds a reusable package of modes from a description:

```bash
uv run refactory run "A harness that solves Game of 24 puzzles" \
  --mode create --name game24_pack \
  --task refactory_packages.game24.tasks:Game24Task
```

Edit revises an existing package in place:

```bash
uv run refactory run "Also report the average time per puzzle" \
  --mode edit --revise game24_pack/solve --name game24_pack
```

Both require a project folder; create writes a new one, edit works in an existing one. See the [authoring tutorial](tutorials/03-author-with-a-model.md).

Create shows what each new mode will take and give at its design gate, and checks the built package against it. `uv run refactory mode card <package>/<mode>` prints any mode's card; see [Contracts](contracts.md). Edit mode is a preview in this release; see [Known gaps](known-gaps.md).

### Safe by default: model-written code is kept from the usual key locations

A package that create or edit built is code a model wrote. On Linux and macOS, refactory runs that code walled off from your keys, however the mode is run: its steps, its agents' shell commands, and loading it (in a run, in create and design, in create's checks, and in `refactory package smoke`). Three exceptions: `refactory optimize`, `refactory adopt` (writing the winner back) and resuming an optimize run still load such a package's code (its module and `build()`) in your own process, without the wall; the steps a search runs stay walled off ([Known gaps](known-gaps.md)). A model-written package's declared tools are not run outside the wall: their version check is skipped, and their declared environment cannot change PATH, loading or confinement variables. The agents of create, design and edit get the same cover for their shell commands when they run on DSH, the agent harness refactory uses by default.

Walled off means:

- the usual places keys are kept read as empty (on macOS reading them is refused, and so is reading your keychain files in `~/Library/Keychains`): the model tools' keys and settings (`~/.dsh` and any other DSH home, `~/.claude`, `~/.codex`, `~/.config/anthropic`, `~/.config/openai`), `~/.ssh` and `~/.gnupg`, cloud and container tools (`~/.aws`, `~/.azure`, `~/.config/gcloud`, `~/.kube`, `~/.docker`), git and package-registry logins (`~/.git-credentials`, `~/.netrc`, `~/.config/gh`, `~/.npmrc`, `~/.pypirc`), files directly in your home named like `.env`, `.*-key`, `.*token*`, `.*secret*` or `.*credential*`, a `.env` one folder below your home, and the file a variable like `GOOGLE_APPLICATION_CREDENTIALS` names. This is a fixed list, not every key you have: shell startup files and history (`~/.bashrc`, `~/.zshrc`, `~/.bash_history`), a `.env` deeper than one folder below your home (such as `~/work/project/.env`), and tools not on the list stay readable. Keep keys in the listed places, not in a project's `.env` or your shell startup files;
- variables that look like credentials are dropped from the environment of the package's code and of agents' shell commands. The model client keeps the run's own model key, which it needs; a built package's agents get it too, and so do their shell commands. A package can also ask for named variables with `SECRETS = (...)` in its `__init__.py`, and gets them if they are set (see [Known gaps](known-gaps.md));
- unix sockets outside the run, such as a running ssh-agent or Docker's socket, cannot be reached, and other processes' environment is hidden;
- the package's code writes only inside its run folder and a temporary folder of its own (not the shared `/tmp`), with one exception: a model-built step can read or write other runs' files and refactory's own platform source, including other runs' working copies ([Known gaps](known-gaps.md#safety));
- the network is off unless the package declares `NETWORK = True` and the design document listed the same access (the `access` field in `design-contract.json`, so the driver recorded an approval hash at install), or you pass `--network`; a run of a package whose `NETWORK` was not approved is refused.

On Linux the wall uses [bubblewrap](https://github.com/containers/bubblewrap) (`bwrap`), or, when bubblewrap is missing, the Landlock launcher that `./install.sh` installs with DSH. Where user namespaces are off as well, the wall is Landlock alone, which is weaker: the network stays on, unix sockets such as a running ssh-agent stay reachable, and agents' commands can read files under `/tmp`; see [Known gaps](known-gaps.md). On macOS the wall uses Seatbelt (`sandbox-exec`), which every Mac has; it differs from Linux's in a few places (the keychain service, other processes, services macOS runs on request, the shared `/tmp` for create's, design's and edit's own agents), listed in [Known gaps](known-gaps.md#safety). If nothing works on your machine, refactory refuses rather than run the code with your full access. On Linux:

```text
refactory did not run my_pack: a model wrote its code, and nothing on this machine can keep that code and its agents away from your keys and inside the run folder <run folder> (neither bubblewrap nor DSH's Landlock launcher can confine a command on this machine). Install bubblewrap (`apt install bubblewrap` or `dnf install bubblewrap`) and run it again; or set REFACTORY_WORKSPACE_SANDBOX=unconfined to run it with your account's full access
```

On macOS, Seatbelt cannot be applied inside another sandbox (another tool's, or a CI's), and refactory says so:

```text
refactory did not run my_pack: a model wrote its code, and nothing on this machine can keep that code and its agents away from your keys and inside the run folder <run folder> (sandbox-exec cannot apply a profile here: sandbox-exec: sandbox_apply: Operation not permitted). macOS's Seatbelt (sandbox-exec) could not confine it here, which happens inside another sandbox: run refactory outside it and run it again; or set REFACTORY_WORKSPACE_SANDBOX=unconfined to run it with your account's full access
```

An agent of create, design or edit is refused the same way (`refactory did not start this agent: its commands could read your keys, ...`). On macOS, run refactory outside the other sandbox and run again. On Linux, install bubblewrap and run again:

```bash
sudo apt install bubblewrap     # Debian, Ubuntu
sudo dnf install bubblewrap     # Fedora, RHEL, CentOS
```

To run without the wall anyway, set `REFACTORY_WORKSPACE_SANDBOX=unconfined`. The code and agents then run with your account's full access and **can read your keys**. Each run says so in one warning:

```text
refactory: run warning: REFACTORY_WORKSPACE_SANDBOX=unconfined is set: my_pack's code and agents run with your account's full access and can read your keys
```

Packages create built with an earlier release (their `.origin.json` says `"trust": "generated"`) and a run's delivered draft (`"draft": true`) are code a model wrote too. They are now walled off the same way, and refused where no wall is possible unless you set `REFACTORY_WORKSPACE_SANDBOX=unconfined`. Unchanged, and not walled off: the packages refactory ships, a package with no `.origin.json`, and a package you promoted (`"trust": "trusted"`). A package refactory didn't create that you bring in with `refactory package add` or `import` runs with your account's full access, like any code you install; read it before you run it. Packages create or edit built, and their drafts, stay behind the wall, on Linux and macOS. See [Known gaps](known-gaps.md).

## 5. Stay involved

In GUI chat, ask: “Open counting_pack/fixed_step with target=8 and step=2. Walk it one node at a time.” Ask to pause before a node, correct an instruction, or answer a gate. In the Modes panel, choose a mode and set its knobs: **Run once** executes it, including authoring modes; **Start** optimizes a scored mode. Chat supports stepwise authoring and user gates.

Attach the run's exact directory with **Existing run directory → Read this run** to follow persisted live activity, worker receipts and pending questions. Reading a run does not execute it. Use **resume** explicitly for a supported saved boundary after its owner stops; completed work and consumed resources are retained. [Interface guide](interfaces.md) explains what is interactive, what updates automatically, and when controls take effect.

## Updating

After every pull, run the installer again and restart any running GUI:

```bash
git pull
./install.sh
```

`./install.sh` is safe to repeat: it re-syncs the Python and Node dependencies, rebuilds every package and updates the DSH profiles only when they changed. The checkout pins Python 3.12 (`.python-version`, the version CI uses), so the first `./install.sh` after updating rebuilds a `.venv` made with another Python. A running `refactory ui` or `./refactory-dsh` keeps the build it started with, so restart it afterwards.

`install.sh` points the DSH profiles at the checkout it runs in, and a machine has one set per DSH home. Re-run it in whichever checkout you want to use, and don't run it in a second clone while a run is live in the first: it refuses while a registered run is live there, saying which run, and `REFACTORY_INSTALL_FORCE_RELINK=1` overrides that. To keep two checkouts side by side, give the second its own DSH home — `DSH_HOME=~/.dsh-<name> ./install.sh` — and export the same `DSH_HOME` whenever you use that checkout.

If a run stops with `Workflow engine build is out of date … Run pnpm run build`, the source was updated without rebuilding. Run `./install.sh` (or `pnpm run build`) and restart.

What stays the same through 1.x, and what may change, is in the [stability promise](stability.md).

Next: [command reference](cli.md) · [optimization tutorial](tutorials/02-optimize-it.md) · [write your own mode](tutorials/01-write-a-mode.md).
