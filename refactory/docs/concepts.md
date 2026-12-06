# Concepts

Refactory makes an agentic workflow explicit, interactive and searchable. A mode can be small or elaborate: research and QA are graph choices, not requirements imposed on every harness.

![The mode and artifact workflows](assets/refactory-flow.svg)

## Packages, modes and Tasks

| Term | Meaning |
|---|---|
| **Package** | A named collection of Python modes and their supporting operations |
| **Mode** | An explicit graph, declared knobs and input/output contracts; a scored mode also defines the objective used by optimization |
| **Task** | The source of work items, per-item preparation and verification used by a mode's data node |
| **CEO** | The conversational coordinator that drives the graph and delegates its agent nodes |
| **Outer loop** | A search that proposes, validates and measures permitted changes to a mode |

Shipped packages live in `refactory/refactory_packages/`. Created, imported and adopted packages live in the project's `.factory/packages/`. Both use the same registry. A package may be disabled without deleting it.

Create produces a reusable package; Edit produces a revised package and records where it came from. Both build the package in the run's own scratch repository (`<run>/package-repo`, `package_delivery.open_repo`), whose base commit is the package an edit revises (or nothing for a creation), so every attempt is a commit and two parallel runs of the same package name never collide. A git worktree of the project is not used because `.factory/` is gitignored: a worktree of the project contains no `.factory/packages/`, and nothing written there becomes a commit. Only the reviewed commit is installed (`package_delivery.install_package`): it is copied atomically to the shared `.factory/packages/<name>/` (write a sibling directory, rename the old aside, rename the new in, then delete the old), and the install is refused — naming the other run — if the shared package's state differs from what prepare recorded (`source_hash`, `source_existed`), including when it now exists but did not before. The origin stamp in `.origin.json` identifies the installing run so a reloop does not refuse itself. Design produces software: commits on its own branch, in a git worktree of the repository it changes or of a new project in `~/refactory-projects/` (a run with its worktree off writes `.factory/artifacts/` instead). A Design run whose reviews pass delivers that branch as a pull request, which its approval gate names first; design_fast, which has no approval gate, leaves it on the branch. When a limit stops a Design run's build loop (the check, review, overall attempts or refusal limit) at an applied commit with current check evidence, that commit is delivered as a draft PR whose description lists what is unresolved first, marked `[check failing]` when its check fails; the `draft_delivery` fact carries the reason and the unresolved items. When delivery meets a merge conflict after the conflict's send-backs to the builder (`check_attempts`) are spent, the reviewed commit is delivered as a draft PR naming the conflicting files; that draft is decided at delivery, so its reason is in the delivery record (`delivery.json`, and `design.json`'s `delivery`), and the run fails only if not even the draft can be pushed. Any other stop still ends the run with no PR. Any mode that changes a repository can take the same steps: see [if your mode changes a repository](tutorials/01-write-a-mode.md#if-your-mode-changes-a-repository). Create, create_fast, edit and edit_fast also isolate their writes; see the [mode classification table](#mode-classification-table) below. Create and Design are deliberately unscored authoring modes: successful completion is governed by their graph's checks, not a numeric search objective. Standalone Design artifacts are not optimizer candidates.

### A package's own libraries

A package that needs Python libraries refactory does not ship (numpy, pandas, scipy, torch, ...) lists them in `requirements.txt` beside its `__init__.py`, in pip's format. Index lines work too, for example `--index-url https://download.pytorch.org/whl/cpu` for a CPU-only torch. A package without the file needs nothing.

- **Built once, outside any sandbox.** Loading the package (install, `refactory package verify`, the start of a run) compiles its requirements to a lock, constrained to the versions refactory itself runs with, and builds a virtual environment from it with `uv` on refactory's own interpreter (`refactory_dsh/package_env.py`, `ensure`).
  - Environments are kept under `~/.refactory/package-envs/` (`REFACTORY_HOME`), keyed by the lock and the Python version, so packages with the same libraries share one.
  - A first build that downloads a large library (torch) takes minutes and prints one line saying so. Keep refactory's home on the same filesystem as uv's cache, so libraries are linked rather than copied.
- **Used only where a step runs.** Each op runs in its own process on both runtimes: the walker's child (`nn/executor/op_child.py`) and the spine's `python -m refactory_dsh.run`. That process puts the environment's `site-packages` first on its path before importing the op (`activate_for`). It only reads: a sandboxed run is told where the environment is by the process that built it (`REFACTORY_PACKAGE_ENVS`), and never builds one.
- **Package ops never see credentials.** A package op's process (any op whose target is under `refactory_packages`) has credential-like environment variables stripped before it runs, on both runtimes. The rule matches the same names agent shells drop (`run_shield.sh`'s `dropped()`) and URL-embedded passwords (`://user:pass@`). Platform ops (`refactory_dsh.*`) keep their environment intact.
### SECRETS

A package that needs an external API key declares `SECRETS = ("SLACK_TOKEN",)` beside `PACKAGE` in its `__init__.py`. At run start the driver reads the matching values from the launching environment and holds them in memory — they are never written to run-config, facts, events, `.origin.json`, the journal or any file. Only that package's ops and agent shells receive the declared names; everything else stays stripped. Declaring `SECRETS` without `NETWORK = True` warns that the keys are useless offline. Names matching platform credentials (`ANTHROPIC_*`, `OPENAI_*`, `AWS_*`, etc.) are refused at load. The outer loop refuses to run a package with `SECRETS`, since proposer-written code must not hold live keys; a future version could run with dummy values and the network off. `secrets.mask(text)` replaces each granted value with `***<NAME>***` at every sink that persists text (the journal, delivery text, the run log), and a backstop sweep at run end redacts any value that slipped through. Masking protects refactory's own artifacts; a value an agent prints reaches the model provider.

**Dummy mode and the self-check.** Create's self-check runs with `REFACTORY_SECRETS_DUMMY=1`, which substitutes dummy values and forces the network off (even for a package that declares `NETWORK = True`). An op that calls the external service raises `outcomes.Unreachable` when the connection fails. The platform helper `secrets.expected_unreachable(exc, package_root)` returns True only when dummy mode is on, the exception is an `Unreachable`, and the named secret is declared by the package. A builder wires the self-check to treat `expected_unreachable` as "not reachable, expected" rather than a failure.

- **Agents use it too.** A run's start records its mode's package environment in the run folder (`.refactory/package-env.json`, `mark_run`), on both runtimes; a run whose package declares no libraries records none (`"env": null`), so a run started inside another run's folder never takes the outer run's environment. Each agent's model call reads the nearest record above the folder it works for (`for_run`).
  - An agent with tools gets the environment's `bin` first on its `PATH` and `VIRTUAL_ENV` set to it, so `python` and `python3` in its shell have the libraries. This is applied after a target worktree's or a workspace's own `PATH`, so in such a workspace too `python` is the package's environment; the project's other tools stay on `PATH` after it. An agent that must run the person's own tests or code calls the repository's interpreter explicitly (`.venv/bin/python`, or the path the project uses): a bare `python` would miss the repository's own libraries.
  - A confined agent (a mode create built, `run_confine`) can read the environment but not write it: it lives outside the run folder, and confinement makes everything outside the run read only.
  - A sealed step (an agent with sealed tools, or a sealed code step) whose Task declares no `tool_environment` runs the environment's interpreter as `python3` and `python`, its folder bound read only (`seal.step_environment`). A Task's own tool environment wins.
  - A code step that is not sealed still imports only the modules rule V18 allows; to use a declared library from code, make the step sealed.
- **Two rules.**
  - `mode.py` and `__init__.py` import no declared library: refactory reads them in its own process, and only the steps use the libraries. A package that does is refused at load, with a message saying so.
  - A package cannot use a different version of a library refactory itself uses: the lock is refused at build time, naming the library.
  - What a step returns (its facts) and writes are plain values and files: refactory reads them in its own process, which does not have the package's libraries. Convert a library's types first, for example `str(torch.__version__)`, `float(array.mean())` or `frame.to_dict()`.

### Mode classification table

| Mode | Writes today | Isolation method |
|---|---|---|
| design | worktree at `~/.refactory/worktrees/` (via `repo_change.locate`) | git worktree |
| design_fast | worktree at `~/.refactory/worktrees/` (via `repo_change.locate`) | git worktree |
| create | `.factory/packages/<name>/`, installed from the run's scratch repository | scratch repository (`<run>/package-repo`) |
| create_fast | `.factory/packages/<name>/`, installed from the run's scratch repository | scratch repository (`<run>/package-repo`) |
| edit | `.factory/packages/<name>/`, installed from the run's scratch repository | scratch repository (`<run>/package-repo`) |
| edit_fast | `.factory/packages/<name>/`, installed from the run's scratch repository | scratch repository (`<run>/package-repo`) |
| loop | `.factory/loop/<run-id>/` (run directory only) | none needed |
| optimize | `.factory/loop/<run-id>/` (run directory only) | none needed |

## What a graph contains

| Node | Work |
|---|---|
| `op` | Invoke a Python operation |
| `agent` | Delegate a tool-using agent task; it can involve multiple model turns |
| `gate` | Route on a deterministic, agent or user verdict |
| `fork` / `join` | Dispatch independent branches and wait for their results |
| `data` | Run a subgraph over a Task's items |

Nodes declare inputs, outputs and facts. Runtime validation catches structural violations; the mode's own checks establish its application requirements. Neither a file's existence nor an agent's statement proves its content correct.

A user gate is an explicit control point. The runtime asks the person or uses their deliberately configured authorization; the coordinator cannot invent approval.

## Graph execution and interactivity

The CLI and GUI present the same underlying workflows. The CEO uses workflow tools to open a graph, see the due node, dispatch workers and record completion. The runtime owns the cursor and the gates. Its guard disables the CEO's direct coding and skill tools during graph execution.

Workers may use skills as supporting instructions. The graph's structure and durable run state remain the execution mechanism. A graph does not depend on an agent remembering a checklist in a skill document.

Steering notes are recorded and supplied to subsequent work. Explicit prompt edits and reruns change a selected node's execution. Notes do not automatically rewrite deterministic operations, and delivery does not prove semantic compliance. See [Terminal and GUI](interfaces.md) for the current timing and UI boundaries.

## State, knobs and protected requirements

A Python mode declares its initial graph with `build()`. After that, `state_dict()` contains the graph and knobs as serializable data. The optimizer edits this state; it does not rewrite `build()` or arbitrary source files.

Knobs are declared inputs and parameters with types, bounds and mutability. Use them to pass actual values into deterministic operations. An intent such as “count to twenty” is context; `target=20` supplies the input.

A scored mode's `score()` and `invariants()` are methods outside the editable state. The validator enforces those declared boundaries before evaluating proposals. Required artifacts that are not part of a numeric score need meaningful invariants and acceptance checks; a higher score alone does not establish that every user requirement survived.

## The configurable outer loop

Three choices are independent:

| Choice | Responsibility |
|---|---|
| **Strategy / outer loop** | Organize selection, proposal rounds and stopping |
| **Optimizer** | Propose candidate edits |
| **Evaluator** | Execute a candidate and measure its result |

The default walker evaluates the graph in Python and supplies a model client to agent nodes. The DSH evaluator lowers the graph and runs it through the shipping DSH runtime. Both carry the run's selected model/worker context to agent nodes; see [Models](models.md#model-selection-across-execution-paths).

Permitted edits can include knobs, prompts, nodes and edges, subject to the selected preset and invariants. A proposal is validated before it can spend candidate evaluation budget. Execution failures are recorded but cannot win.

For Task-bound modes, candidates are evaluated on the training partition. The audit split depends on the run configuration:

- **Val split with a validation gate and a test part**: the search selects on val scores; the winner is audited on test items (independent of the selection).
- **Val split with a validation gate, no test part**: the audit is not applicable — the val part the search selected on is not independent, and no test part exists.
- **Val split with a custom strategy** (e.g. SkillOpt): the audit runs on val items; independence is unknown because the strategy keeps its own selection, which may read val scores.
- **Val split, no validation gate, no custom strategy**: selection uses train scores; the audit runs on the val part, which is independent of the selection.
- **No val split**: selection uses train scores; the audit runs on the holdout fraction of the Task's items, which nothing selected on.
- **No data node**: holdout is reported as not applicable.

A [profile](optimization-profiles.md) versions the search settings and objective; each run retains its own resolved snapshot. Opt-in repeats report actual trial count and variability, while shared budgets account for proposals, evaluations and validation. Adoption writes the exact eligible winner into a new package with its profile and audit provenance. It does not alter the source package or guarantee a future stochastic run will reproduce the same outputs. No-improvement searches are valid outcomes.

## Models, agents and runtimes

Cordis supplies plugin composition and service lifecycle. DSH supplies the current agent runtime, tools, sessions and model-provider adapters. Refactory supplies modes, graph execution/steering and the meta outer loop.

The model provider and coding-agent runtime are different choices. Today, choosing an OpenAI model still runs the DSH coding agent. Optional Codex and Claude Code workers require an explicit backend selection and their native setup; they are not enabled by a model-name change. [Worker capabilities](models.md#model-provider-versus-coding-agent) define the supported controls.

## What evidence means

Keep three questions separate:

1. Did the framework execute the declared graph and handle gates, steering, failure and cleanup correctly?
2. Did the artifact meet its declared acceptance checks?
3. How good was the model's output across the workload, and at what cost?

A checker can be too narrow, a valid workflow can generate a poor answer, and a model timeout can leave a correctly reported failed run. Preserve the exact result and use the appropriate measurements for each question.

Next: [get started](getting-started.md), [write a mode](tutorials/01-write-a-mode.md), [Tasks](datasets.md), or [architecture](architecture.md).
