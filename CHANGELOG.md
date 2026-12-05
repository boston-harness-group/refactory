# Changelog

Each release lists what changed, and the behaviour changes a user would notice. Release candidates are measured on a fresh clone before they are tagged (the README's commands, plus the outer-loop runs in its Results table).

## Unreleased

### New
- **In-session self-check command (`refactory-self-check`).** The builder can now run the same checks `prepare_check` runs — script import probe, targeted tests (design) or full package check (create/edit) — inside its own session, before it finishes. The command and `prepare_check` share one code path (`self_check_command.probe_script_imports`), so a passing in-session check passes there too. Sealed adversarial and authored cases stay sealed: pass/fail plus the one-line description, never the case file's content.
- **Session resume on full send-backs.** A send-back resumes the builder's last session instead of starting fresh (`fix_tier.cleared()` now sets `resume_session_of`). The builder sees its prior context and what it already tried, so it does not repeat the same mistake. Both runtimes (walker and spine) already call `workers.resumable()`.
- **Builder must-do checklist.** Every emit prompt (design, create, fast modes) starts with a 5-rule checklist: run `refactory-self-check` before stopping, use `$TMPDIR`, crash semantics, don't edit sealed cases, don't change frozen knobs.
- **Public Python API declared.** `refactory_dsh.nn` and `refactory_dsh.tasks` are the public modules, each with `__all__`. The key names are re-exported from `refactory_dsh` itself (`from refactory_dsh import Mode, Task, …`); `refactory_dsh` has its own `__all__`. `nn` gains `RUN`, `GATE`, `VERDICT` (the sealed-script callable references) and `replace_in_knob_descriptions`. `tasks` gains `ToolEnvironment`, `TaskError`, `register_task` and the other task-protocol types as re-exports. The API reference now starts with the public modules and marks everything else as internal. A test enforces that example packages (Banking77, Game of 24, discovery math) import only from the public API.
- **Top-level authoring verbs.** `refactory design`, `refactory create`, `refactory edit` are real top-level verbs, each equivalent to `refactory ceo --mode design|create|edit` with the same flags. `refactory ceo --mode …` keeps working unchanged as the older form.
- **`--run <dir>` for every command.** `final-eval` and `replay-verifier` now take `--run <dir>`. The positional on `final-eval` and `--run-dir` on `replay-verifier` keep working as deprecated aliases with a one-line note on stderr.
- **Console verbs show real help.** `refactory --help` lists every verb with a one-line description, and `refactory <verb> --help` prints that verb's usage from the console's own parser.
- **Create mode on design's build loop.** Create runs on the same build loop as design: one judge (the overwatch), every core finding tracked by id, and confirm-the-fix rounds that re-review only what was sent back.
- **Short front end for create_fast and design_fast.** Both fast modes get a short research and short design through the shared front end; the design card at the strategy gate auto-proceeds in headless runs.
- **Delta overwatch (option B).** On round 2 and later, the overwatch runs as a delta: it reads only the new or changed findings, the fix diff since the last round, and the prior verdict's corrections and accounting, skipping asks and corrections already proven. Must still account for every open finding id. The delta prompt is less than half the size of the full prompt. Affects design and create full modes (fast modes do not run overwatch).
- **Frozen-knob guard.** A revision that changes a frozen knob's default is refused: frozen knobs control speed or infrastructure, not quality. Turn it off with `allow_regression`.
- **Knob advice in hygiene.** The package check advises the builder when an unfrozen speed knob has no effect, detected by AST analysis of the ops.

### Fixed
- **A completed run exits 0.** A create/design run whose spine finished (`done`) but whose DSH process exited non-zero (model turn aborted, or shutdown timed out) now exits 0. The spine status is authoritative after `promote_unretried_failure`; a failed spine keeps its non-zero exit code. The 10 s shutdown grace in `owned_process.shutdown` is now inactivity-based (CPU ticks via `/proc`), not wall-clock, and the stop-condition path in both `run_owned` and `run_graph_command` swallows the RuntimeError from a forced kill so the caller gets a CompletedProcess.
- **Undeclared-files warning no longer blames agents for concurrent check receipts.** The check-beside-reviews op writes receipt files (`smoke.json`, `adversarial.json`, …) concurrently with the review agents. The agent delivery diff now excludes files that are declared writes of any other node in the graph, so only truly undeclared files are warned about.
- **A stuck adversarial case no longer blocks the self-check for ~20 min.** The graph executor's narration heartbeats (every 60 s) printed to DSH's stdout, and `_pump()` in `run_on_dsh` counted any output as activity, resetting the inactivity timer. A model call stuck for 871 s never triggered the 300 s inactivity limit; only the wall-clock backstop at ~1180 s stopped it. The fix: when a watched run has a `_watch_progress` thread monitoring file-based signs of work, `_pump()` no longer resets `_activity[0]` from DSH's stdout. Worker activity files, the watch mark, and state files are the activity signal; heartbeats are not. A case that loops until the backstop (actively making model calls) is now a finding against the package, not inconclusive — and its fix-up message names the case with its evidence (model calls, seconds). True inactivity (no progress) remains inconclusive.
- **Check copy environment installed in seconds, not minutes.** Three changes cut the check copy's environment setup from ~20 min to seconds: (1) `_seed_node_modules` hard-links `node_modules` from the run's worktree so `pnpm install` validates in place instead of recreating from scratch; (2) frozen pnpm installs add `--prefer-offline` to skip network fetches when the content-addressed store already has everything; (3) `prepare_check_copy` runs in a background thread inside `_prepare_attempt`, overlapping with the self-check's model calls and targeted tests. A changed lockfile still installs what changed; a background failure surfaces when `check_beside_reviews` retries.
- **reach_scan no longer flags file content as a path escape.** `findings()` scanned every string in a tool call's arguments, including the `content` of a `write` and the `old_string`/`new_string` of an `edit`. A builder following the rf-syspath recipe (`sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))`) triggered a false "reached outside its run folder" finding, causing a loop of 190+ min send-backs. The scan now checks only path-naming arguments (`file_path`, `path`, `command`, etc.); what a file's code does at run time is already covered by the fence and sandbox.
- **Frozen-knob send-back names the knob and values.** When a revision changes a frozen knob's default, the error message now includes the old → new values (e.g. `seed (7 → 42)`) and explicit guidance to keep the source's knob block in `declare()` as-is. The edit builder prompt now says "edit in place with minimal diffs — never regenerate a whole file" and explicitly forbids changing frozen knobs.
- **Subprocess confinement guidance** (RF-gap #1). The send-back for a mode whose agents ran subprocesses outside the run folder now quotes the exact offending command and path and says how to fix it (`subprocess.run(..., cwd=ctx.workdir)`). The builder prompt gains a concrete rule: ops and agents run subprocesses only inside the run folder or `$TMPDIR`.
- **Script import probe catches sys.path mismatches before reviews** (RF-gap #2). `prepare_check` now probes every generated Python script in a subdirectory: when an import resolves from the repo root but not from the script's own directory (the sys.path[0] the platform uses), the builder gets a fix-up with the file, line and a sys.path.insert recipe, before the expensive self-check runs. The emit scope also tells the builder that `python <path>` puts the script's directory on sys.path, not the repo root.
- **Undeclared writes in the run directory are warned** (#436, gap 16). An agent that writes files outside its declared outputs into the run directory now gets a run warning on both runtimes. The warning names the files; it does not fail the step.
- **The walker now records the gate verdict it took** (#436, route-strategy-merged). Gate events include the actual verdict label, so nodes with multiple conditions targeting the same successor are disambiguated. The runtime-equivalence test's last strict xfail is removed.
- **Prompt-trim review fixes.** `not_re_run` status handled correctly in evidence audit; template `{% else %}` replaces unsupported `{% if not … %}`; footprint definitions restored in sizer prompt; `knob_advice` moved to hygiene with AST-based unfrozen-speed-knob detection; duplicate `{{review_feedback}}` in judge context removed; reviewer/judge baselines restored with noncompliance lines; health-duties check #3 restored unconditionally; `RESEARCH_SCHEMA` no longer carries a placeholder footprint.
- **Narration: `start_success_author` classified as building phase.** The success-author op no longer creates a spurious attempt-2 transition in narration, keeping the first builder round as attempt 1.
- **Content-based finding IDs in gate_judges.** Two defects at the same file location with different descriptions now get distinct IDs (`content_id(where + ':' + what)`), so progress detection treats them separately.
- **Progress rule: at least one prior finding closed.** A repair round made progress iff at least one id that was open in the previous round is no longer open. New findings alone are not progress (that is churn). Check ids use the failing test ids when present, otherwise each distinct normalized failure line (durations, hex ids, temp paths and line numbers stripped) — one id per problem, not one hash of the whole output. Progress is compared per-source: a check round's ids compare only with the last check round, a judge round only with the last judge round, so an intervening round from a different source cannot cross-close findings.
- **Inconclusive adversarial cases in run summary.** Inconclusive adversarial cases now show individual case names and reasons in the check summary and judge prompt, instead of a bare "inconclusive" label.
- **Package check detail in validation fact.** When the package check passes, the validation fact now holds the full check summary (smoke scores, adversarial results, input-probe status) instead of "(the check passed)", so the judge's prompt includes the check's outcome detail.
- **Builder guidance states crash semantics.** The shared builder rules now explicitly state that when `outcomes.crashed` is true, the mode must raise an error and must not report success. The adversarial send-back quotes the case name and tells the builder which `outcomes` API to use. When both adversarial cases fail, the Finding includes all failing cases and progress detection uses per-case IDs, so fixing one of two cases shows progress and grants another repair round.

### Behaviour changes
- **Review fork: verifier dropped.** The design-blind verifier is removed from the review fork in all six authoring modes (create, create_fast, design, design_fast, edit, edit_fast). The verifier's probe-rerun pipeline (`rerun_probes` → `gate_probes` → `repair_probes`) is also removed; there is no knob or switch to bring it back. The code reviewer, QA director, deterministic check and overwatch judge remain. Across 51 measured runs the verifier produced 20 dismissed findings and 0 unique catches that survived to must-fix items. The `health_checker` node was already merged into `code_reviewer` (legacy alias only); no node change there. Affected outputs: the PR's "Reviews:" line no longer lists the verifier, the ending's "Checks:" line drops "the verifier passed it", and `reviews/verification*.md` and `probe-results.*` files are no longer written.
- **`--input` briefs whose sample path is not in the brief text no longer refuse.** When the brief text did not contain the sample path literally (wave 3 shape), `_adopt_strategy_samples` rejected the strategy's proposed sample, and the smoke refused every first build with "required input knob 'target' is empty." The strategy's proposed value is now kept as a fallback for `--input`-declared required inputs.
- **`package smoke` uses the mode's `smoke_items` knob.** External `package smoke --model` now samples the same number of items as the internal create smoke (the mode's `smoke_items` knob, default 3). Previously it used a hardcoded constant of 2, so per-item parity between internal and external smokes was not shown.
- **`package smoke` reuses the internal smoke's exact items and split.** A create/edit run now records its smoke's item count, split parameters and chosen item ids in `.origin.json` at delivery.  `refactory package smoke` reads that receipt and samples the same items with the same holdout, so the two always exercise exactly the same data.  With no receipt (older packages) it keeps today's behaviour, with a one-line note.  The output now includes `item_ids` and per-item `item_scores`.
- **Adversarial cases: package-code errors are findings.** An adversarial case whose package fails to load (ImportError, SyntaxError, ModuleNotFoundError) is now a finding, not inconclusive. Only platform failures (no model, budget exhausted, killed process) remain inconclusive. Affects create mode's self-check; packages that loaded before are unaffected.
- **Model-calling revision comparison is advisory.** A revision of a mode that calls a model no longer refuses the edit on a one-sample score drop; both scores are recorded and the drop is reported as advice. Deterministic modes keep the hard refusal. Turn off with `allow_regression=1`.
- **`repair_cap` knob for fast modes (frozen).** The hard cap on progress-based repair extensions is a frozen knob `repair_cap` (default 4, range 0–10). Previously hard-coded to 4. Frozen: a revision that changes it is refused. Affects create_fast, design_fast and edit_fast modes.

### Changed
- **Walker entry points are internal.** `python -m refactory_dsh.design`, `create` and `edit` are internal; the public way is the `refactory` CLI. No behaviour change.
- **Package verbs find the project.** `package smoke`, `verify` and `list` work from a project folder without `REFACTORY_PROJECT`; `create` run from the refactory checkout falls back to `~/refactory-projects/<name>`.
- **Edit bounds guidance.** The edit builder is told not to touch `score()`, `adversarial_samples.json`, `__init__.py` or ops imports unless the brief requires it; a scope advisory lists symbols changed outside the brief's apparent scope.

### Behaviour changes
- **`spreadsheetbench_v2.tasks._preview` → `spreadsheetbench_v2.tasks.preview`.** Code that called the private name should use `preview` instead.
- **Progress-based repair budget.** Repair rounds continue while findings get fixed and stop when stuck (unchanged findings). Exhausted rounds end as a draft with open findings. The `fix_rounds` knob (default 5, range 0–10) sets the hard cap; set it to 0 to skip repair entirely. Affects design and create modes; fast modes use `repair_attempts` instead.
- **QA run rule: "up to two times" (was "at least twice").** QA now runs the built mode up to two times beyond smoke, not at least twice. Affects create mode's QA director; runs that relied on more than two QA iterations will now see at most two.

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
