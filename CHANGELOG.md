# Changelog

Each release lists what changed, and the behaviour changes a user would notice. Release candidates are measured on a fresh clone before they are tagged (the README's commands, plus the outer-loop runs in its Results table).

## Unreleased

### Added
- **Per-package SECRETS opt-in.** A package declares `SECRETS = ("SLACK_TOKEN",)` beside `PACKAGE` in its `__init__.py` to receive specific API keys at run time. At run start the driver reads the matching values from the launching environment; only that package's ops and agent shells receive them, and they are never written to any run file. `secrets.mask(text)` replaces granted values with `***<NAME>***` at every persistent sink, and a backstop sweep at run end redacts any that slipped through. The outer loop refuses to run a package with SECRETS (proposer-written code must not hold live keys). `Unreachable` outcome for dummy-mode self-checks. See [SECRETS](refactory/docs/concepts.md#a-packages-own-libraries).

### New
- **A package can use its own Python libraries.** A package lists them in `requirements.txt` beside its `__init__.py` (numpy, pandas, torch, ...). Loading the package builds a virtual environment for it with `uv`, outside any sandbox and cached under `~/.refactory/package-envs/`, and its steps run with that environment first on their path, on both runtimes. A package without the file is unchanged. See [A package's own libraries](refactory/docs/concepts.md#a-packages-own-libraries).
- **A package's agents and sealed steps use its own libraries too.** An agent with tools in such a package has the environment first on its `PATH` (`python` imports the libraries), on both runtimes. A sealed step (agent or code) whose Task declares no interpreter runs the package's environment as `python3`, bound read only; a Task's own `tool_environment` still wins. Code steps that are not sealed are unchanged (rule V18).
- **`refactory graph-op <package>/<mode> <operator> --args '<json>' [--dry-run]`.** Applies one of the outer loop's operators (a judge with a send-back, a routing judge, a step, parallel steps, a fallback, a step per list element, ...) to a mode as a change to its code, with the checks the outer loop gives a proposal. It prints the diff and records the op in the package's `.origin.json`. A refusal prints the reasons, exits 1 and changes nothing. Create's and edit's builders have it on their workspace PATH as `refactory-graph-op`; the ops a builder applies whose structure is in the delivered code are appended to `graph_ops` in the installed package's `.origin.json`.
- **`structure_via_operators` knob** on create, edit, create_fast and edit_fast (default off): on, the builder is told to add structure with `refactory-graph-op`. Off, nothing changes.
- **Public Python API declared.** `refactory_dsh.nn` and `refactory_dsh.tasks` are the public modules, each with `__all__`. The key names are re-exported from `refactory_dsh` itself (`from refactory_dsh import Mode, Task, …`); `refactory_dsh` has its own `__all__`. `nn` gains `RUN`, `GATE`, `VERDICT` (the sealed-script callable references) and `replace_in_knob_descriptions`. `tasks` gains `ToolEnvironment`, `TaskError`, `register_task` and the other task-protocol types as re-exports. The API reference now starts with the public modules and marks everything else as internal. A test enforces that example packages (Banking77, Game of 24, discovery math) import only from the public API.
- **Top-level authoring verbs.** `refactory design`, `refactory create`, `refactory edit` are real top-level verbs, each equivalent to `refactory ceo --mode design|create|edit` with the same flags. `refactory ceo --mode …` keeps working unchanged as the older form.
- **`--run <dir>` for every command.** `final-eval` and `replay-verifier` now take `--run <dir>`. The positional on `final-eval` and `--run-dir` on `replay-verifier` keep working as deprecated aliases with a one-line note on stderr.
- **Console verbs show real help.** `refactory --help` lists every verb with a one-line description, and `refactory <verb> --help` prints that verb's usage from the console's own parser.

### Fixed
- **Agents' commands run under bubblewrap on Ubuntu.** The shield covered docker's, the system bus's and other sockets by the paths it names, and on Ubuntu several go through `/var/run`, an absolute symlink to `/run`; bubblewrap resolves a mount's destination inside the new root, where such a link leads nowhere, so every confined command failed (`bwrap: Can't create file at /var/run/docker.sock`). The shield now resolves each path it covers or keeps read-only first.
- **A sandboxed process never builds a package's environment.** `package_env.ensure` returns a built environment without writing anything, and when the environment is not built and the process cannot write the cache (an agent's confined command, a sealed step) it refuses with where to build it (`refactory package verify <package>`, or a run's start) instead of failing part way through a compile or install.
- **The optimizer's calls are sized to the model's window.** A proposal, analyst or memory call's room is the model's context window (its `contextWindow`) less its output limit (at most half the window) and some framing, at 3 characters a token, capped at the fixed rooms (400,000 characters). DeepSeek V4.1-Flash (65,536 tokens, 32,000 for output) gets about 88,000 characters. Before, every LiveMath proposal request reached about 250,000 characters and Flash stopped after 2 characters, every round, so whole runs made no change. A call that still stops at the output limit is asked once more at half its length, as a "prompt is too long" refusal is. A model with no declared window keeps the fixed rooms.
- **Code edits refuse what the graph primitives refuse.** A step added under an id already taken, "after" a step with several ways out, or at a step that does not exist is refused when the edit is planned, with the primitive's reason (`E-shape`, `E-node`), so a compound proposal names the edit; before, it failed later as a load error or as a whole-proposal "not reachable" refusal naming no edit. Removing a knob that the class declares over its parent's removes it, instead of bringing the parent's value back. A data node added at its own pass's entry or exit keeps the entry and exit it names on both routes.
- **Undeclared writes in the run directory are warned** (#436, gap 16). An agent that writes files outside its declared outputs into the run directory now gets a run warning on both runtimes. The warning names the files; it does not fail the step.
- **The walker now records the gate verdict it took** (#436, route-strategy-merged). Gate events include the actual verdict label, so nodes with multiple conditions targeting the same successor are disambiguated. The runtime-equivalence test's last strict xfail is removed.

### Changed
- **Package ops no longer see credentials.** A package op's process (any op whose callable target is under `refactory_packages`) has credential-like environment variables stripped before it runs, on both runtimes: the walker's forkserver child and the spine's `python -m refactory_dsh.run`. The rule matches the same names agent shells drop (`run_shield.sh`'s `dropped()`) and URL-embedded passwords. Platform ops (`refactory_dsh.*`) keep their environment intact. Non-credential variables (`LANG`, custom settings) still reach the op. Who is affected: any package op that read a key from the environment — it now gets nothing. A `SECRETS` declaration (PR 2) will be the way for a package to receive a specific key.
- **Outer-loop edits are code patches.** Every edit the optimizer makes (a structural operator, a setting change, a proposer's edit) is applied as a minimal patch to the harness's `mode.py` (`declare()` and `build()`), then loaded and checked; nothing edits graph data any more. Operators plan on the candidate's code, the proposer's example edits are tried as patches of it, resume reloads the seed from its source file, and integrity replays patch code. Patched code is checked as its own file would load. The old graph-editing route is gone.
- **Walker entry points are internal.** `python -m refactory_dsh.design`, `create` and `edit` are internal; the public way is the `refactory` CLI. No behaviour change.

### Behaviour changes
- **LiveMath never loads its shortcut items.** An item whose choices include "One of the remaining options is correct, but a stronger result can be proven" (the correct answer in every item that offers it: 85 of SkillOpt's 177) is left out when LiveMath's data is loaded, so no run, split or tool can score on it. 92 items remain, the clean split (train 35, val 17, test 40). Who is affected: LiveMath runs. Scores are not comparable with runs on the original split. A parts manifest that names left-out items now prints a run warning instead of quietly running a smaller part.
- **A run runs only a state its own code builds.** Before a candidate is run, its state is checked against what its code builds with its launch values. A candidate with no code, or one whose state was changed as data, raises `StateNotFromCode` and is not run. Runs that make candidates by code edits are unaffected. Who is affected: code that builds a `Candidate` from a state and runs it (build it from the mode's code, or with `apply_code_op`); and a run journaled before code edits, whose candidates carry no code, can no longer be scored after resume (start a new run).
- **Operators plan only on code.** An operator applied with no code to plan on raises `NoCodeToPlanOn` instead of editing graph data. Runs are unaffected: the outer loop, `graph-op` and the proposer's examples already plan on code. Who is affected: code that called `nn.edits.apply` with an operator (`loop`, `insert`, …) on a state outside a run. Wrap it in `core_ops.on_graph_data()` when you mean the graph engine as a reference, or use `code_edits.apply_code_op` on the mode's code.
- **Candidate ids leave knob defaults out.** A candidate's id hashes its graph and knob values, not the defaults written in its code. Ids differ from earlier runs, and between candidates with exactly equal scores the outer loop's tie-break order can differ, so a run may take another, equally valid path. Scores of the same candidates are unchanged. To compare with an earlier run, compare scores and edits, not ids.
- **A candidate without code is refused.** `Optimizer.attempt` refuses a candidate that carries no source (`E-code-source`), and a run refuses to start when the mode's code does not build the graph it was given (`E-code-source`), instead of silently editing graph data. Who is affected: code that built candidates with `Candidate.from_state`; build them from the mode's code instead.
- **An edit that rewrites a launch-valued knob replaces the launch value.** An edit that rewrites a knob given a launch value (`--knob`, `Mode(knobs=...)`) writes the result into the code, and that launch value no longer applies to that candidate or its children. Before, the edit was accepted and the launch value kept. Launch values of knobs the edit leaves alone still apply.
- **Runs journaled before this release resume without code.** Their candidates carry no source, so further edits on them are refused (`E-code-source`); start a new run. Adopting such a run's winner still works: its `build()`/`declare()` are rendered from the recorded state, and the adopt result says so (`note`).
- **`adopt` writes the winner's own code.** The adopted `mode.py` is the winner's source (relative imports made absolute) followed by `class Adopted(<winner's class>)`, so `build()` and `declare()` are the winner's, byte for byte; the run's launch values become the adopted defaults. Before, both methods were regenerated from the winner's state.
- **A `code` knob kind.** A knob of kind `code` holds Python source: a value that does not parse as Python is refused (`E-knob`, or a `--knob` error at launch), the random optimizer moves it by dropping its last line or appending a comment line instead of by text mutations, and the console shows the kind as `code`. discovery_math's `program` knobs (circle_packing, heilbronn, c2) change from `str` to `code`, and their starting programs now live in `refactory_packages/discovery_math/programs/*.py`. Their default values are unchanged.
- **`spreadsheetbench_v2.tasks._preview` → `spreadsheetbench_v2.tasks.preview`.** Code that called the private name should use `preview` instead.
- **An agent of a package with its own libraries runs `python` from that package's environment.** This holds even in a target worktree or workspace that has its own virtual environment: the package's environment comes first on `PATH` and in `VIRTUAL_ENV`. Who is affected: only packages with a `requirements.txt`; others are unchanged. There is no switch: remove the package's `requirements.txt` to go back. A run of such a package whose environment is not built now stops at its start, naming the command that builds it, instead of at its first op.

### Removed
- **`--preset structure` is removed.** It was never implemented (it silently meant `broad`). Naming it now fails with a clear message saying to use `--preset broad`.
- **The `v1/` tree (remote-factory) is removed.** The modules the OpenShell sandbox backend needed have been moved into `refactory_dsh.contained`. Anyone who needs the v1 codebase should use the `v0.5.0` tag.

## v0.5.0 — 2026-12-02

### New
- **README rewritten** (#832): what refactory is, two diagrams (a graph, and the outer loop), and a measured quickstart. The quickstart covers design, the outer-loop demo with and without a model, bring-your-own-task, and a Results table.
- **Banking77 task** (#838): a real, fast classification benchmark (480 messages, 12 look-alike intents, CC BY 4.0), with a deliberately naive starting harness, `banking77/route`.
- **Stratified splits** (#837): classification tasks get train/val/test splits balanced by label; `split = { …, stratify = "answer" | <field> | false }`.

### Outer loop (#839)
- Selection uses the validation split whenever the task declares one. Before, task-provided splits were silently ignored and the loop selected on train.
- The integrity judge is on by default for model-driven searches with the default strategy. It sees the training inputs, so it catches pasted or paraphrased examples and item-keyed rules. A train_overfit or answer_leak veto gets one "rewrite it as a general rule" revision.
- Ties break by val, then train, then speed, then cost (default strategy only; SkillOpt and GEPA keep their order).
- The size penalty (0.01 per node) is removed; scores are the task's own.
- Every agent step a structural operation adds sees the instructions of the step it is attached to (live references), and the pipeline view lists every setting that reaches a step.
- Fake tool calls from a no-tools model call (including DeepSeek's format) get one correction, for optimizer calls and graph steps alike.

### Also since v0.4.1
- **Task authoring:** a public Dataset + Scorer API (#829, #831), `refactory task check` for offline sanity checks before spending on a task (#830, #834), and new tasks: discovery math (#833) and Game of 24 (#835).
- **Outer loop:** one selection pool with pluggable selectors (#800), an opt-in paired selector (#809), a shared item queue with adaptive concurrency (#810), a run record for reproducibility and a user guide (#811), stopped runs still scored on test (#812), and drafts written, critiqued and ranked in one call (opt-in, #821, #828).
- **Create mode:** QA runs the built mode and checks its results (#799), model-written code is confined (#798, #813), and a failed verifier makes the report say `verified: false` (#815).
- Plus about 40 fixes and refactors; `git log v0.4.1..v0.5.0` has the full list.

### Fixes (#840 and others)
- Sealed interpreters (discovery math, SpreadsheetBench) build themselves on first use.
- `refactory ui --port N` on a busy port prints one line with a free port to try, instead of a stack trace.
- `refactory runtime` prints a one-line summary of the active model.
- `refactory model set` warns on a model name the provider package doesn't list.
- `package smoke --model` samples 2 items with progress lines, instead of silently running the whole dataset.
- TOML task cards keep their own `id` field.
- A test-isolation bug that made CI fail at random.

### Behaviour changes
- **Tasks with a val split now select on val** and audit on test; before, they selected on train.
- **Resuming a run started before v0.5.0 is refused,** because scores changed (no size penalty): start a new run.
- **The integrity judge is on by default** for `refactory optimize` with a model optimizer and the default strategy. Turn it off with a profile: `refactory profile-save --name no-judge --spec '{"settings": {"integrity_judge": "off"}}'`, then `--profile no-judge`. SkillOpt and GEPA runs are unchanged.
- **Classification tasks are stratified by default.** Turn it off with `stratify = false` in the card's `split` table.
- **`package smoke --model` runs 2 items** per data node.
- **A step added by a structural edit sees the step it attaches to.** Turn it off with `"context": false` on the op, or an explicit `sees`.
- **Sealed interpreters build themselves.** Set `DM_PYTHON` or `SPREADSHEETBENCH_PYTHON` to keep your own.

### Known limits
- Create mode needs `REFACTORY_PROJECT` set when run from the refactory checkout; the next release removes this.
- The `--preset structure` setting does not yet force structural edits.
