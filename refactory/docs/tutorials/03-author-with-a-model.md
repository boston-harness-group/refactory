# 3. Author with a model

Create, Edit and Design are ordinary graphs in `default_pack`. Run them interactively through terminal CEO or GUI chat, or use their Python APIs. They call a model; duration and output quality depend on the workload, model and review cycles.

| Mode | Output | Completion evidence |
|---|---|---|
| Create | A new registered package of modes | Structural validation, reviews and canonical smoke |
| Edit | A revised package with source provenance | The same checks, plus comparison status where meaningful |
| Design | An artifact | The supplied check command and reviews against the brief |

Configure [managed model credentials](../models.md#credentials-for-nested-execution) first. These examples are starting briefs; inspect actual results rather than assuming a particular generated mode name or score.

## Create a reusable harness

```bash
uv run refactory run \
  "Draft and check a project README from a supplied brief. Declare the input and output contract clearly." \
  --mode create --name readme_pack --single
```

`--single` deliberately chooses a single-run harness. For a class of work, use `--task module:TaskClass` (or a task card `.toml`) instead. The importable [Task](../datasets.md) lists inputs, prepares each item and verifies the result; Create binds the generated mode to it. The final `create.json` records the actual binding.

The current graph surveys existing packages, researches the problem, develops a strategy, asks you to approve it, emits files, validates them structurally, stages/registers the package, executes canonical smoke, then runs parallel reviews and an audit. Repair loops are bounded by the declared controls. Canonical smoke belongs to the runtime and returns repairable failures to the coder before sign-off. Reviews consume its receipts and use targeted checks for uncovered requirements.

A sample run does not establish quality on every future input. A failed inner execution is a failure, not a measured zero. Unavailable credentials/tools leave a blocked, unmeasured validation with an unblock reason; they do not trigger repeated coding or final success. Inspect `smoke.json`, `authoring-evidence.json`, `intent-audit.json` and the final report. See [the validation and audit contract](../authoring-validation.md).

The Task is bound when the mode is created. `refactory run` and `refactory optimize` use that Task and take no `--task`; to use a different Task, edit the mode or create it again.

To build on a workflow you already have, name its folder in the brief, for example "use the workflow in `~/my-flow` as a reference"; create's agents read it while they research and design. This is not create's own *reference package*: that is a refactory package create picks to copy the pattern of, written to `reference.md` in the run folder.

A plain code step (an `op`, or a gate decided by code) may run for at most one hour. If the harness runs a long build or test suite, ask in the brief for it to run in an agent step, which accepts `timeout_s`. To optimize such a mode, see [long-running candidates](../outer-loop.md#long-running-candidates).

When the mode needs a named input, declare it in the brief and through `--knob requires_input=<name>` on CEO. The Python Create entry point also supports `--input` and repeatable `--sample NAME=VALUE`; samples exercise supplied inputs rather than only defaults. Read that entry point's help for its own flags.

Inspect the generated package with:

```bash
uv run refactory package show readme_pack
uv run refactory package verify readme_pack
```

The catalogue/report names its generated mode IDs. Use the actual ID to run it. `package smoke` without `--model` is keyless; agent-containing modes need the model-backed path. Structural admission is not a guarantee of safe arbitrary generated code; see [hardening](../hardening.md).

## Edit an existing mode

```bash
uv run refactory run "Improve the search strategy while preserving its input and output contract" \
  --mode edit --revise circle_packing/adaptive --name revised_pack
```

Edit uses the Create graph with the source and revision intent. It writes a new package; the source remains available. The Python driver preserves the graph's canonical report rather than independently repeating keyless before/after passes.

Comparable deterministic executions use the same accepted sample inputs. A measured regression is refused by default; `--knob allow_regression=1` on CEO skips original execution and numerical comparison entirely, while still validating the revised mode. The default remains false. Model-dependent or incompatible-input comparisons are marked unavailable with a reason, not reported as non-regressions. Inspect `revision.json`, `before_score`, `after_score`, `regressed` and `revision_note`.

The Python entry point supports `--sample NAME=VALUE`, `--allow-regression` and `--resume RUN_DIR`. These are entry-point-specific flags, not all aliases on CEO. A supported resume keeps completed stages; rerunning an ordinary CEO launch is a fresh invocation, not generic continuation.

## Design an artifact

```bash
uv run refactory run \
  "Build wordcount.py for a UTF-8 input file. Include sample.txt and verify line, word and character counts." \
  --mode design --name wordcount --check "python wordcount.py sample.txt"
```

Design researches and prepares a design document for your approval, implements the artifact, executes the check and runs reviews. The research stage also produces `pitfalls.json` with risk-ranked pitfalls — tests that pin current behaviour, repository conventions, shared state, callers, imitated steps, and scope boundaries — before strategy. The approval card quotes the design lines that cite each pitfall and names any high-risk pitfall the design never mentions; whether a line answers its pitfall is yours to judge. The design cites a research or strategy finding (`FND-<slug>-<n>`) only where it changes a decision; the rest stay in the research and strategy files for the reviewer. The check executes in the run's worktree. Its exit status establishes only what the command checks; correct semantics may need additional evidence. Visual deliverables need a rendered inspection, and exchange files need a suitable independent consumer.

The original brief, approved design and explicit steering remain the acceptance baseline. A README limitation or reviewer summary cannot silently waive requested behavior. If an external validation dependency is missing, preserve the artifact and report the unmet requirement honestly.

With no `--target`, the run starts a new project, `~/refactory-projects/wordcount`, and the artifact is the run's branch of it, `refactory/run-<id>`: the files are in the worktree the report names as `artifact`, while the project's `main` stays empty until the work is delivered. A second run on the project starts from that empty `main` unless you pass `--base refactory/run-<id>`. To change a repository you already have, pass `--target <its root>`: the run gets a branch and a worktree of its own, and your checkout stays as it is. The run report names the branch, its base commit and a `diff_stat`; the full diff is `changes.diff` in the run directory. Design does not register a mode or produce a numeric optimization objective. Use it when the deliverable is the artifact itself.

Once its reviews pass, the run delivers its branch as a pull request. For a new project, its GitHub repository is created then, private and under your gh account, and its first pull request holds all of the code; for `--target`, the pull request goes into the branch the run started from when GitHub has it, and otherwise the repository's default branch. The approval gate shows which, in its question and in `delivery.md`; with `--approve gate_strategy=proceed`, the run prints it when it starts instead (`refactory: delivery — …`). Without a gh login, or with `--no-pr`, the work stays on the local branch; the run still writes `pull-request.md` with the text a pull request would carry, and `delivery.json` has the complete commands to push and open it. To follow up, run `uv run refactory run "<what to change>" --mode design --check "…" --refine <the pull request's URL>`: a new run starts from the pull request's branch, goes through the same reviews, and pushes onto it. `--review-comments` adds what its reviewers said to the run's steering.

## Approval, time and evidence

Leave user gates interactive when you want to review the plan. `--approve gate_strategy=proceed` supplies deliberate upfront authorization for unattended work. Approval history and scope matter; [the interactive tutorial](06-run-it-with-a-person.md) explains them.

Create/Edit's `smoke_timeout_s` knob bounds each full smoke pass (default 3600 seconds); it is separate from an agent completion deadline and does not bound total authoring time. API flags and graph knobs are documented by their respective help/catalogue surfaces.

While create runs, leave the project folder alone: a file added or changed there during a build makes the builder start that build again, and the change is removed.

Use the exact work directory returned by the launch. Research, design, review, progress and final report files belong to that run. Do not confuse authoring evidence with an optimizer's `analysis/generation-*.md` records.

Users can define their own modes; research and QA are graph choices, and the platform does not require every mode to use the full authoring pipeline.

Next: [run with a person](06-run-it-with-a-person.md) or [drive GUI chat](05-drive-it-from-the-gui.md).
