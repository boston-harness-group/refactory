# Command reference

Start with [Get started](getting-started.md) or [Terminal and GUI](interfaces.md). All commands below run from the repository root. Examples with `<placeholders>` need your own values. Model-backed authoring and execution incur provider usage.


Every command is `uv run refactory <verb>`. `uv run refactory <verb> --help` is the current truth for one verb.

What stays the same from 0.6.0 until 1.0 is in the [stability promise](stability.md). In the flag tables, a flag marked *advanced* is documented but may change; an unmarked flag is stable (this does not apply to the walker's flags below, which run internal entry points).

Saved configurations use [optimization profiles](optimization-profiles.md); durable observation and explicit recovery use [live controls](live-control.md).

## Create and build

| command | what it does |
|---|---|
| `refactory design "<what you want>" --check "<command>"` | design a checked artifact instead of a package; this is the default mode. |
| `refactory design "<what you want>" --check "<command>" --mode <package>/<mode>` | run a design variant in design's place, with design's flags. `team_design/design` has a team of agents build the first attempt, from scratch or on existing code, from a brief and a grader (a test command, and optionally a judge's rubric) that you approve with the plan; when the tests cannot grade the builds, a judge compares them on the rubric or the brief, and the card says so before you approve; set its team with knobs, e.g. `--knob team_agents=4 --knob team_builds=8` (more than one agent for any speed-up). Read the team's grader and tests on the strategy gate's card before approving: with an up-front `--approve gate_strategy=proceed` they go unreviewed, and the run warns so; answer at the card instead (`--headless`, then `refactory steer --run <dir> --gates`). A name that is not a shipped mode built on design is refused. The guide: [Work as a team](team.md). |
| `refactory create "<what you want>" --task <module:Class>` | build a harness for a class of work: the Task lists the items and judges each pass, and the produced package binds a `data` node to it. Research, a strategy you approve, a build, structural admission, registration and canonical smoke, then three parallel reviews and an audit; runtime depends on model latency and the number of review/repair cycles. |
| `refactory create "<what you want>" --single` | the special case: a harness that runs once, for one input, with no Task binding. |
| `refactory edit "<what you want>" --revise <package>/<mode>` | revise a mode; refuse a measured regression by default and report unavailable comparisons explicitly. |
| `refactory run <package>/<mode>` | run that mode instead of authoring anything. |
| `refactory trust [<folder>]` | let `run` and `list` run the packages of a project found by standing in it (see [Use a mode](#use-a-mode)). |

`refactory run --mode design|create|edit` is the older form and continues to work unchanged.

An edit inherits the source mode's Task and data-node requirements when no new
`task_ref` or `single_shot` knob is supplied. The final `create.json` describes the
emitted package's actual bindings, including `task_refs` and bindings per mode;
its legacy `task_ref` field is populated when there is exactly one distinct Task.

An empty or whitespace-only brief is refused before anything is provisioned.
The positional `what` argument must contain at least one non-whitespace
character for every authoring mode (design, create, edit). The refusal
names which argument was empty.

| option | what it does |
|---|---|
| `--mode <mode>` | *alias:* `design` (the default), `create`, `edit`, or `<package>/<mode>`. |
| `--name <name>` | the package or artifact name; without it your words become the name. |
| `--check "<command>"` | run in the Design run's worktree, or its artifact directory. The check must already run on the repository as it is when the run starts; a check that cannot run stops a worktree run before research starts; without a worktree it is a warning in the run's log and, where the mode has one, on the approval card. Failures enter the bounded repair path. |
| `--attempts <n>` | *advanced:* an alias of the mode's attempts knob: `check_attempts` for design, `attempts` for create and edit. A named mode, which may declare none, refuses it. |
| `--source-project <dir>` | *advanced:* Design: copy this directory into the artifact directory and apply the change there, instead of working in a worktree. |
| `--target <repo>` | Design: the git repository to change, given by its root. The run works in a worktree of it on its own branch, `refactory/run-<id>`, and your checkout is left as it is. Without it, the run starts a new project in `~/refactory-projects/<name>`. |
| `--base <rev>` | *advanced:* Design: the commit, branch or tag to start from (default: the target's HEAD, or a new project's `main`). |
| `--setup "<command>"` | *advanced:* Design: run in the worktree before each check, for example a build. |
| `--generate "<command>"` | *advanced:* Design: run in the worktree after dependencies are installed, before setup and each check; whatever it changes in tracked files is amended into the attempt. A generator that itself needs a build includes that build in its own command. |
| `--no-worktree` | *advanced:* Design: write the artifact under `.factory/artifacts/<name>` instead of a worktree. |
| `--no-graph` | *advanced:* Design: skip the code knowledge graph build. Also `REFACTORY_CODE_GRAPH=0` or `"code_graph": {"enabled": false}` in `refactory.workers.json`. The graph is on by default. Other modes refuse it. |
| `--no-pr` | *advanced:* Design: keep the work on the run's local branch; the run still writes `pull-request.md` with the title and body, and `delivery.json` records the complete commands to finish opening a pull request by hand. Without it, a run whose reviews pass opens a pull request: into the target's branch its base came from on GitHub (`--base <branch>`, or the checkout's upstream; otherwise the default branch), or, for a new project, in a GitHub repository created for it then, private and under your gh account (`--knob repo_owner=<account>` and `--knob repo_visibility=public` change that). The approval gate shows which, in its question and in `delivery.md`; a run whose gate you answer up front with `--approve` says it when it starts, as `refactory: delivery — …`, and keeps to it. |
| `--refine <PR>` | *advanced:* Design: follow up an open pull request, given by its URL or `owner/repo#number`, with what you want changed as the brief. A refine skips research and strategy and goes straight to the design, because the pull request already has a design and the refine's request is usually an exact list of fixes. The run starts from the pull request's branch in a worktree of its own, goes through the full review, and pushes onto that branch, after merging the base branch in when it has moved. It pushes nothing if the PR's own branch moved meanwhile, and never changes the pull request's title or description. Without `--target`, the clone to work in is found among `refactory projects`. |
| `--review-comments` | *advanced:* Design, with `--refine`: add the pull request's reviews and comments to the run's steering. |
| `--finish` | *advanced:* Design, with `--refine`: finish the pull request's `## Open items` (see [Finishing a pull request](#finishing-a-pull-request)). |
| `--items <id,id>` | *advanced:* Design, with `--finish`: the Open items to work on; default, every open item that is not a `judgment_call`. |
| `--worker-backend dsh\|codex\|claude_code` | *advanced:* the explicit coding-worker runtime; DSH is the default. |
| `--effort <value>` | *advanced:* DSH reasoning-effort override; external workers use native product settings. |
| `--setting-sources <list>` | *advanced:* claude_code workers only: the Claude Code settings they load, `none` or a comma list of `user`, `project` and `local` (as `claude --setting-sources`); a node or role route still overrides it. |
| `--claude-executable <path>` | *advanced:* claude_code workers only: the Claude Code they run, an absolute path, instead of the one bundled with the Agent SDK (2.1.281; the Claude 5 models need 2.1.280 or newer). Also `REFACTORY_CLAUDE_EXECUTABLE`, which the flag beats; a node or role route still overrides it. A route whose Claude Code cannot run its model is refused at launch. See [worker routing](worker-routing.md). |
| `--permission-mode <value>` | *advanced:* New workers default to `skip` (full native permission bypass). Choose `default` for native checks (it does not hide your credentials; see [Safe by default](getting-started.md#safe-by-default-model-written-code-is-kept-from-the-usual-key-locations)), or a supported backend-specific policy. Saved runs/profiles retain their policies; see [worker permissions](models.md#model-provider-versus-coding-agent). |
| `--model-timeout <seconds>` | *advanced:* seconds one model completion may take before it is called hung; default 1800 (30 min). Agent steps on DSH or Claude Code have no wall: they end on inactivity (`REFACTORY_MODEL_INACTIVITY_S`, default 600 s) or at the harness backstop (`REFACTORY_MODEL_BACKSTOP_S`, default 14400 s), unless the step declares `timeout_s`; this limit bounds the other calls (CEO turns, console calls, Codex steps, whose spine limit is `attempts × model-timeout + 600`). Not the same as `--timeout` (seconds to wait at a gate) or `--max-elapsed-s` (wall-clock cap on the entire run). |
| `--max-elapsed-s <n>` / `--max-tokens <n>` | *advanced:* the shared resource allocation, including nested work and validation. |
| `--validation-reserve-s <n>` / `--validation-reserve-tokens <n>` | *advanced:* keep part of that allocation available for required final validation. |
| `--warn-tokens <n>` | *advanced:* warn once per step when a step reaches this many tokens; the run goes on. |
| `--role-routes <JSON>` / `--node-routes <JSON>` | *advanced:* per-role and per-node worker routes; a node's route takes precedence over its role's, then the run's. |
| `--revise <package>/<mode>` | edit only: the mode being revised. |
| `--task <module:Class\|card.toml>` | create only: the class of work the produced harness binds a `data` node to, as a `module:Class`, a registered name, or a task card `.toml`. One of `--task` or `--single` is required. |
| `--single` | create only: build a harness for one run of one thing. |
| `--knob name=value` | set one of the authoring mode's knobs for this run, e.g. `allow_regression=1`. |
| `--workdir <dir>` | where the run's evidence lands (default `.factory/interactive/<package>-<mode>` in the project the working directory is in, or in the working directory when it is in none). |
| `--provider <route>` | the provider route that model is on, e.g. `deepseek-official`. |
| `--model <id>` | the model this run uses, e.g. `deepseek-v4-pro`. |
| `--approve <gate>=<value>` | answer a gate up front, e.g. `gate_strategy=proceed`, for a run with nobody at it; `--verdict` is an alias. Under `--mode team_design/design`, approving `gate_strategy` up front approves the team's grader and tests unseen, and the run warns so. In live mode, a user gate is shown at the terminal with its prompt and accepted verdicts; pick one and optionally add a multi-line note (end with a line containing only `.`) that is recorded as steering. Without `--approve`, run it and answer the gate when it reaches you. `modes` marks a person's gate `(user)`. |
| `--headless` | run without a conversation: one task, one report, then exit, for scripts and CI. It prints one line on stderr each time the run's phase changes (see [What a headless run prints](#what-a-headless-run-prints)). When a headless run reaches a user gate, it prints the one command that answers it and continues the run: `refactory steer --run <dir> --verdict <gate>=proceed [--note "..."] --resume`. `refactory steer --run <dir> --gates` prints the gate's card again, with the absolute paths of the files the answer approves (for `team_design/design`'s strategy gate, the brief, grader and approved tests under `<dir>/team/`). Without it the run is live — step progress prints as it happens during each turn, and a line you type between turns reaches the CEO. |
| `--unverified-ok` | *advanced:* exit 0 when the run finished but its independent verifier did not pass the result (`verified: false`). By default such a run is "done, unverified": exit status 5, its ending says so with the first finding, `refactory status` shows the state `finished_unverified`, and the console's `run` answers `ok: true` with `unverified: true` and that one line (`unverified_note`), which the GUI and the CEO's tool show as finished but not verified. A script that only asks whether the run finished passes this flag. Note that pytest uses exit status 5 too (no tests collected): a script that runs both reads the status per command. The walker's mains (design, create, edit) never end unverified: only the generic verification gate of built packages and fix_pack (`wire_verification`) records `verified: false`. |
| `--omit-steering` | *advanced:* omit the steering ledger from agent prompts (benchmark runs). Gate routing, correction audits and overwatch enforcement still apply. Default: steering included. |
| `--network` | *advanced:* allow outbound network for the built tool's confined agents; equivalent to `REFACTORY_RUN_NETWORK=1`. Without it, confined agents run with the network cut. The package itself can declare `NETWORK = True` in its mode. |
| `--allow-secret <NAME>` | *advanced:* allow a model-written package's declared secret for this run (repeatable; equivalent to `REFACTORY_ALLOW_SECRETS=NAME1:NAME2`). A package create or edit built gets a declared `SECRETS` name only when it was approved at install; this flag overrides that for one run. |
| `--timeout <seconds>` | *advanced:* bound the interactive graph process, including authoring; 0 supplies no separate wait limit. An explicit shared elapsed allocation can impose a shorter deadline. The walker's mains, which never wait at a gate, refuse it and name `--max-elapsed-s`. |

The walker's mains (`python -m refactory_dsh.design | create | edit`, below) take these same
run flags, and turn them into the same knobs, route and limits. A flag only for running a
named mode (`--intent`, `--source`, `--source-format`) is refused by an authoring run, which
takes its brief as its intent; it used to be dropped.

### Exit codes

`refactory run` (create, edit, design, or a named mode) and the walker's mains
(`python -m refactory_dsh.create | edit | design`) exit the same way:

Exit status: 0 the run finished (create: the package is installed; design: its pull request or branch is ready); 4 it delivered its best attempt as a draft (a create or edit package kept aside, not installed, or a design's draft pull request); 5 done, unverified (--unverified-ok makes it 0); any other code means it did not finish (a bad argument, a stop, a failure, or the worker's own exit code passed on). The run's last line says which.

| code | meaning |
|------|---------|
| 0 | finished: create installed the package; design's pull request or branch is ready |
| 4 | delivered a draft: a create or edit package kept aside, not installed, or a design's draft pull request |
| 5 | done, unverified (`--unverified-ok` overrides to 0) |
| any other | did not finish: a bad argument or setup error, a stop at a gate, a halt or a failure; a halted spine run passes on its worker's own exit code (often 1, the walker's mains use 2), so a script treats any other code as a failure and reads the run's last line |

Code 4 is returned when a build exhausts its review or repair attempts and delivers the best attempt as a draft (the owner's rule: create always delivers). The person's project is untouched; the ending starts `refactory: Draft —` and tells them how to install as-is, give guidance, or discard, and the run's last line says it is a draft, where it is and the `refactory package add …` command that installs it; it never says "installed". A design run that leaves a draft pull request (its build loop's limits spent) exits 4 too. Scripts and CI can distinguish a draft (4) from a hard failure (2). The console's `run`, `create`, `edit` and `design` (what the GUI and the CEO's tool call) answer a draft with `ok: true`, `draft: true`, `outcome: "draft"` and the run's draft line (`draft_note`), and exit 0: the GUI and the CEO's tool show it as finished with a draft, not as a failure. A supervisor that `graph-control resume` started treats an owner's exit 4 as a finished run, not a failed start.

### Finishing a pull request

A design run gets one fix round and always delivers a pull request; what it leaves is a
draft whose description has an Open items block, outside the sections delivery writes:

```markdown
<!-- refactory:open-items -->
## Open items

- [ ] **qa-1** (qa_finding): the empty-input case prints a traceback
  - evidence: tests/test_cli.py::test_empty_input
  - evidence: cli.py:42
- [ ] **env-1** (environment): the lab runner timed out
  - evidence: log `Timeout after 600 s`
<!-- /refactory:open-items -->
```

An item's kind is `change_failure`, `unfinished_ask`, `qa_finding`, `judgment_call` or
`environment`; a kind it does not know is kept as written and treated as a
`judgment_call`. Only an indented `- evidence:` line is evidence; any other line under an
item is a note. `[x]` marks an item resolved. You may tick a box or write anything in the
block or around it: a finish changes nothing it did not decide.

`refactory run "<brief>" --check "<command>" --refine <PR> --finish` finishes it, the way a
person would after review. It is a light refine (no research or strategy), and design
is given a short fix plan for exactly the selected items: every open item that is not a
`judgment_call`, or those `--items qa-1,cf-2` names. `--review-comments` adds the pull
request's reviews as usual; `--no-pr` is refused.

- **The approval gate is skipped** when every item the builder gets is concrete (a
  `change_failure`, `unfinished_ask` or `qa_finding` with an evidence line) and the design
  review passed: the run answers `gate_strategy` `proceed` for that one visit, scoped to
  the design it is about to show, with the reason in the ledger entry, the `finish_gate`
  fact and the pull request's `## Finish run` section. A `judgment_call` among them, or a
  design review out of rewrites, leaves the gate to you.
- **`environment` items are never given to the builder.** The run's own check re-evaluates
  them: the item is resolved when the check passes, or fails on none of the tests the item
  names with its output whole; otherwise it stays open.
- **Each item is resolved only on evidence.** A `change_failure` when the check passed and
  every test it names passed in it (none excused as a failure the base has too); a
  `qa_finding` or `unfinished_ask` when the run delivers ready for review and its QA judge
  confirms the item met, with evidence. Anything else is "attempted, not confirmed" and
  stays open.
- **One fix round.** A finish sets `check_attempts=2`, `check_attempt_cap=0` and
  `self_check_fixups=0` (it refuses `--attempts` and larger values), and every gate that
  sends the change back to the builder (`prepare_check`'s self-check, `gate_check`,
  `gate_judges`, `delivery_gate`) does so only while that one round is
  unspent (the `finish_rounds` fact counts it); after it, the run delivers a draft. A
  refused emission's retry is not a round.
- **Same pull request out.** The run pushes onto the pull request's branch. In the Open
  items it ticks what it resolved and adds a `- result:` line under each item it worked on
  or re-checked; every other line stays as it was. It opens no new pull request; if the
  branch cannot be pushed, it says so and keeps the work local, as any delivery does.

The CLI passes `--check` through the same declared `check` knob exposed in the
native form; use `--knob check_timeout_s=45` to bound that command separately.
Required checks and repair limits still apply.

The full create and design QA gate uses current `BLOCKING: <finding>` statements from
all three review reports. `BLOCKING: none` and scoped empty verdicts such as
`BLOCKING: none in the current emitted artifact` are clean verdicts. A section
title such as `## 11. BLOCKING: findings` is not itself a finding; actual findings
under it still need their own `BLOCKING:` marker. `BLOCKING: none, except ...`
remains blocking. Fenced transcripts and sections headed `Previous review`,
`Superseded`, or `Archived review` are
history; a `Current findings` heading resumes current findings. The synthesis
preserves the full reports and their digests, so changing a report after synthesis
requires fresh synthesis before the gate can proceed.

## Manage packages of modes

| command | what it does |
|---|---|
| `refactory list` | every package and mode this checkout can run. |
| `refactory list modes --json` | the catalogue as JSON, with each mode's `action`, parameters and guidance. |
| `refactory package verify <package>` | import every mode and validate its graph. |
| `refactory package show <package>/<mode>` | one mode, described. |
| `refactory mode card <package>/<mode> [--json]` | the mode's [contract card](contracts.md): what it takes, gives and needs, and whether it is scored. Also takes a package folder, and prints a card per mode. |
| `refactory package tools <package>` | the tools it declares, and whether this machine has them. |
| `refactory package add <dir>` | install a package from a directory (`--as` to rename). |
| `refactory package import <dir-or-git-url>` | import one, recording where it came from (`--ref`, `--as`). |
| `refactory package remove <package>` | remove it. |
| `refactory package enable/disable <package>` | include it, or leave it out of the catalogue. |
| `refactory package smoke <package>/<mode>` | run it once, in a sandbox, without a model (free). |
| `refactory package smoke <package>/<mode> --model` | score a mode whose graph has an `agent` node, by supplying a model. |

Package import uses the literal `PACKAGE.name` when available, even if the source
folder has a different name. `--as` copies the package under a new identity and
rewrites its literal self-qualified Python imports, module references and mode
identifiers. Relative imports, comments, docstrings and external dependencies are
preserved. A rename requires a direct literal `PACKAGE = Package(name=...)` (a
positional literal name also works); dynamic identities and self-qualified
f-strings must be prepared explicitly before import. Provenance records the source
path or git URL/ref and original package identity. A refused import leaves no
installed copy.

`refactory package` also accepts `--json`, `--force` and `--project`.

### Add structure with the outer loop's operators

| command | what it does |
|---|---|
| `refactory graph-op <package>/<mode> <operator> --args '<json>'` | apply one operator (`loop`, `route`, `insert`, `parallelize`, `fallback`, `map`, ...) to the mode as a change to its code, print the diff, and record it. |
| `refactory graph-op <package>/<mode> <operator> --args '<json>' --dry-run` | print the change it would make, and change nothing. |

Of the outer loop's checks on a proposal it leaves out three: the integrity judge (a
model call), the smoke run on train items, and the run's operator preset (any operator
in the catalogue may be named). The command imports the package and runs its code (its `__init__.py` and the mode's
module) to load the mode, so a package in a project's `.factory/packages` is refused
until you trust that project (`refactory trust <folder>`), as `refactory list` asks.
The mode's class is loaded from its source file, and the operator goes through the same
checks the outer loop gives a proposal (`Optimizer.attempt`): the mode's own invariants,
protected and grading steps, and frozen knobs. On success the mode's file is rewritten
in one step. The patch changes the statements of `build()` and `declare()` the operator
touches, and may also add imports, add a `build()` or `declare()` override to a class
that inherits one, and rewrite a list of edges the operator rewires; every other line
stays as it was. The op (`op`, `args`, `ts`, the mode and the resulting candidate id) is
appended to `graph_ops` in the package's `.origin.json`. A refusal prints each reason and
exits 1; nothing is written. Two graph-ops on one package run one after the other (a lock
on the package's folder; after 60 seconds of waiting it refuses with `E-busy`), and one
whose mode file changed while it worked refuses (`E-changed`). A structural step added beside one of the same kind (a second judge on a
step) is said in a `note:` line, not refused. `refactory graph-op --help` lists every
operator with its fields, read from the catalogue.

The package is found from the working directory: the folder whose `__init__.py` makes
`Package(name="<package>")`, or `.factory/packages/<package>` of the project you stand
in. The search stops at the first git repository root, so in a create or edit run's
workspace (a clone whose root is the package's root) it edits that copy, never the
package installed in your project. The runtime also names the workspace's clone to the
builder (`GRAPH_OP_BUILDER_CLONE`, on every backend), and graph-op refuses a package
outside it, or refuses outright inside a workspace without that name
(`E-workspace`). There the command is on the builder's PATH as
`refactory-graph-op` (the same command, on refactory's own interpreter), and the record
goes to the workspace's `.refactory/graph-ops.jsonl`, which the attempt's diff leaves
out. Each entry says what the op made: the steps and edges it added or removed, the
settings it added, and the values it set. At install the delivered mode is loaded from the
delivered code, and an op is carried only while everything it made is there; one whose
structure the builder later removed, or which never reached an attempt, is not; nor is
one whose step or mode was renamed afterwards (the install says how many it dropped and
why, and never fails over the record; the delivered code is read in the sandbox, never
in the install's own process). Ops recorded by an earlier create or edit are checked the
same way, and a record of the wrong shape, or one that shows no change, is not carried. Of several ops that added the same steps, only the
last is carried. The
install appends those ops to `graph_ops` in the installed package's `.origin.json`, after
any an earlier create or edit recorded that the delivered code still holds.
A package folder that is the root of your own git repository is not a workspace: its
ops go to its `.origin.json`. Create and edit tell their builder to use the command
when the `structure_via_operators` knob is on (off by default; off, the builder's
prompt is as it was).

## Use a mode

`refactory run <package>/<mode>` runs a mode you already have on DSH with your terminal attached, so a gate reaches you. Run it from the project the package is installed in, or any folder inside it: refactory looks for `.factory/packages` in the working directory and each folder above it, as git looks for `.git`, and resolves the mode there, once you trust that project. A project's packages are code, so a project found this way runs nothing until it is trusted: `refactory trust [<folder>]` records it (in refactory's own folder, `~/.refactory/trusted-projects.json`, keyed by its real path, never in the project, and makes `<folder>/.factory/packages` for a new one), and refactory's own create records the project it installs a package into. An untrusted project gets one line saying how to trust it; its packages are not imported, not even by `refactory list`, and its `refactory.workers.json`, read while you stand in it, may not set `worker_backend`, `permission_mode`, `setting_sources`, `claude_executable`, the OpenShell settings (experimental: not yet measured in our release testing) or `provider_config`. A project's package never replaces a built-in one of the same name: that is refused by name. `REFACTORY_PROJECT` names the project instead, counts as trust and wins when it is set; with neither, the mode is looked up in this checkout. `refactory list` lists the same project's packages. Only `run` and `list` look for the project you stand in: the outer loop's default project, design's model route and the workers file a run reads stay this checkout or `REFACTORY_PROJECT`, as before. It is the same `run` verb that authors a mode; a positional that names one is what says to run it. Only a whole `<package>/<mode>` identifier (lower-case letters, digits and underscores, each side starting with a letter, around one slash) counts. Anything else is a brief for the default design mode, including a brief that mentions a path, such as `"add a version flag to refactory/refactory_dsh/cli.py"`.

**A run is a live session.** Step transitions and the CEO's messages print as they happen during each turn, not only between turns; a gate a person owns is shown at the terminal with its prompt and accepted verdicts, and a line you type between turns reaches the CEO — which can amend a node's prompt and re-run it. `--headless` builds the older one-shot argv instead, for a script or CI, and then the run prints a line per phase change and its ending (below); when it stops at a user gate it prints the exact steer and resume commands.

### What a headless run prints

While it runs, one line on stderr each time its phase changes, read from the status records both runtimes already keep in the run's journal (`refactory_dsh.narration`), never more than one per change:

```text
refactory: started: setup
refactory: research done (4 min) · now: design
refactory: design done (9 min) · now: approval
refactory: waiting for you at the gate gate_strategy: approve it and continue with `refactory steer --run <dir> --verdict gate_strategy=proceed --resume` (add --note "..." to correct it)
refactory: approval done (12 min) · now: building, attempt 1
refactory: building, attempt 2: the self-check found 2 failing tests, fixing
refactory: building done (8 min) · now: reviews, 6 running
refactory: reviews done (14 min) · now: delivery
```

The authoring modes' nodes are grouped into setup, research, design, approval, building, reviews and delivery. A built mode's steps are not grouped: a line the first time each starts, and in a loop one `round N` line each time it goes round, never a line per step of a round. The walker's mains (`python -m refactory_dsh.create`, `design`, `edit`) print the same lines; their gate line names the steer command and then the main's own `--resume`, since `steer --resume` continues only a run the graph control resumes.

When it ends, the run says what it made (`refactory_dsh.ending`). A finished create or edit run:

```text
refactory: finished -- built the package wordcount (wordcount/count), installed at <project>/.factory/packages/wordcount
  Run it: cd <project> && refactory run wordcount/count --knob path=<file>
  Results: each run writes to <project>/.factory/interactive/wordcount-count/ (--workdir picks another folder); its README (...) lists the outputs
  Checks: self-check passed on attempt 1 · the check passed · smoke score 1.0
  The run's full report: <run>/.refactory/final-report.md
```

The run command is the package README's own, from the project folder. A halted run says why, where its work is kept and the one command that continues it (its `graph-control resume`, with `--acknowledge-failure` after a failure); a draft names the commit in its `package-repo` and the command that takes the draft into the project as it is. Any other finished run says where its results are: the patch under `result/changes.patch`, the changed files under `result/files/` and the command that applies them, a branch, a pull request, or the files in its run folder. An edit says its score before and after, and `regressed` when it did; a design run that delivered a draft says so, why, and what its check said when it failed. A run whose build step left a one-line summary (the `build_summary` fact, which `team_design/design`'s team leaves) says it under the first line, as plain text, and so do the approved tests a step put back (the `approved_tests_restored` fact, which `team_design/design`'s hold leaves, one line each); the run then puts its ending first in the final report, so a report written by a resumed session that did not see the build still says how it was made. The facts line the run recorded follows the ending. The CEO's whole final report is kept in `.refactory/final-report.md` (an earlier run's is removed when the run starts); the `final` field of the run's JSON carries its first 400 characters and names that file. The walker's mains print the ending on stderr, after their JSON.

| command | what it does |
|---|---|
| `refactory run <package>/<mode> --intent "<what it is for>"` | run the mode on DSH with your terminal attached, so a gate reaches you. |
| `refactory run <package>/<mode> --knob name=value` | set one of the mode's knobs for this run. |
| `refactory run <package>/<mode> --source <dir>` | read the items from here instead of the source the mode declares. |
| `refactory run <package>/<mode> --source-format directory\|jsonl\|csv` | how to read `--source` (default: a directory of one item per subdirectory). |
| `refactory run <package>/<mode> --workdir <dir>` | where the run's evidence lands. |
| `refactory run <package>/<mode> --timeout <seconds>` | how long to wait at a gate; `0` waits for you. |
| `refactory run <package>/<mode> --model <id> --provider <route>` | the model this run uses. |
| `refactory run <package>/<mode> --approve <gate>=<value>` | answer a gate before the run instead of at it, for a run nobody can ask. In live mode, a gate a person owns is shown at the terminal with its prompt and accepted verdicts; the person picks one. |

## Optimization

`refactory optimize <package>/<mode>` searches a mode's architecture and knobs: propose typed edits, validate, evaluate, keep what improves.

| option | what it does | default |
|---|---|---|
| `--epochs <n>` | *advanced:* rounds of propose → validate → evaluate → select | 2 |
| `--batch-size <n>` | *advanced:* candidates proposed per epoch | 4 |
| `--optimizer <name>` | *advanced:* how candidates are proposed: `random`, `hill_climb`, `evolutionary`, `archive`, `islands`, `map_elites`, `pareto`, `autoresearch`, or one a package contributes | `autoresearch` |
| `--strategy <name>` | *advanced:* which outer loop drives the search: `default`, `best_of_n`, `reflective`, `reflective_sampler`, `tree_search`, `staged_curriculum`, `adaptive_meta`, `autoscientists`, `research_then_optimize`, `skillopt`, `gepa`, `team` (a team of agents; set its budget in a profile, see the team section of [the outer loop](outer-loop.md)), or one a package contributes | the harness's own (`default`) |
| `--evaluator walker\|dsh` | *advanced:* which runtime scores a candidate: fast in-process (with op retry and per-op timeout enabled), or the one that ships | `walker` |
| `--preset <name>` | *advanced:* which edits are allowed: `broad`, `conservative`, `knob_only` | `broad` |
| `--profile <name>` / `--profile-version <n>` | *advanced:* load an immutable saved configuration; explicit overrides remain visible in the snapshot | none / latest |
| `--seed <n>` | *advanced:* seed the search RNG, and the seed every evaluation passes its Task (LiveMath shuffles each item's choices by item and seed, as SkillOpt does). The same seed shuffles the order of every data node's items within their part (which items are train or holdout, and `limit`, are unchanged), so items run and are recorded in a seeded order; model outputs can still vary | 0 |
| `--max-evaluations <n>` | *advanced:* a hard ceiling on evaluated candidates | 64 |
| `--max-items-in-flight <n>` | *advanced:* run-wide cap on items evaluated concurrently across all concurrent evaluations; when unset, uses the mode's data_parallelism | the mode's data_parallelism |
| `--runs-root <dir>` | *advanced:* the run directory itself; read it back with `--run <this path>` | `.factory/loop` |
| `--project <dir>` | *advanced:* the project root packages resolve against | the checkout |
| `--intent "<words>"` | *advanced:* what the run is for; seeds the ledger the agents read | empty |
| `--model <name>` | model for proposals and evaluated agent nodes; both evaluators carry the same routing context | the configured route |
| `--provider <route>` | the provider route that model is on | your settings default |
| `--effort <value>` | *advanced:* the workers' reasoning effort | the backend's default |
| `--resume` | *advanced:* continue a compatible saved search and retain consumed resources. A search that stopped with exit status 75 had an evaluation interrupted by its own processes dying (the wire to the model kept failing, a worker was killed). That evaluation was tried again in the run after 2 and 5 minutes, then the run stopped with nothing of it recorded. Resume it to evaluate the candidate again. The third such stop of one evaluation records it as failed instead (see [the outer loop](outer-loop.md)) | off |
| `--strategy-option KEY=VALUE` | *advanced:* strategy-specific option passed to the strategy's `configure()`; may be repeated. `--strategy skillopt` takes SkillOpt's settings (`max_epochs`, `early_stop_patience`, `seed`, …), `knob` (the text knob it optimizes, `skill` by default), `knobs` (several open text knobs, comma-separated, that SkillOpt sees as one document of sections; see `docs/outer-loop.md`), `analyst_prompts` (`task`, the default, gives the analysts the mode package's own SkillOpt analyst prompts; `generic` gives them SkillOpt's generic ones; see `docs/outer-loop.md`) and `eval_test`: after training it evaluates the initial, best and final skills on the parts manifest's test part, as SkillOpt does, when the manifest has one; `eval_test=false` skips that. The scores are in the report's `strategy_report`. `--strategy team` takes `agents` (4 by default, at most 16), `layout`, `islands`, `stages`, `shares` and `knobs` (see the team section of [the outer loop](outer-loop.md), and the guide, [Work as a team](team.md)) | none |
| `--knob NAME=VALUE` | a starting value for one of the mode's knobs; may be repeated, and adds to a profile's `knobs` | the mode's declared values |
| `--seed-results <path>` | *advanced:* seed results exported from an earlier run (`python -m refactory_dsh.seed_cache export`); the seed's first evaluation of each part is read from the file instead of run, when the seed, item set and score context match; a differing context stops the run (see [optimization profiles](optimization-profiles.md)) | none |
| `--verbose` | *advanced:* print every event, and each candidate's own run output, not only the meaningful ones | off |

Those are the only flags. A flag for any other setting is refused with the profile key that sets it, for example `refactory optimize: error: --holdout is not a command-line flag; it is the profile setting 'holdout'. Save it in a profile and run with that: refactory profile-save --name NAME --spec '{"settings": {"holdout": 0}}', then --profile NAME`. A profile holds every setting (see [optimization profiles](optimization-profiles.md)); the command line's flags override it, `--knob` and `--strategy-option` adding to its `knobs` and `strategy_options`.

### Profile settings

Set these in a profile (`refactory profile-save --name NAME --spec '{"settings": {...}}'`), then run with `--profile NAME`.

| profile setting | what it does | default |
|---|---|---|
| `parent_picker` | pair a parent picker (`archive`, `evolutionary`, `islands`, `hill_climb`, `map_elites`) with `--optimizer`: the picker chooses the candidate each step edits, the optimizer writes the edits against it, and the model's request describes that candidate and says why it was picked. Refused with an `--optimizer` that picks parents itself. Under the validation gate the picker ranks by val score, and every picker but `hill_climb` makes `selection` pool the default | none (the optimizer alone) |
| `portfolio` | with `--optimizer autoresearch`: each proposal round asks the model for one candidate per edit level (its best prompt/knob-level change and its best pipeline-level change) and evaluates both, so the model's confidence does not pick the level. The gate judges them together, each against the current candidate as the round starts, and accepts the one with the highest val score (a tie goes to the higher train score, then to the one proposed first), so a candidate that beats its parent can still lose to its sibling (the report marks it shadowed). A round where the strategy decided one level (`reflective`'s edit kind, or its settings-only merge) asks for that level only. Such a round's batch is one candidate per level asked; the report's Portfolio section counts the evaluations beyond `--batch-size` | off |
| `allowed_ops` | narrow the chosen preset to the listed edit operations (a list of names) | the preset |
| `frozen` | additional knobs protected from edits (a list of names) | mode-declared frozen knobs |
| `repeats` | independent trials per candidate and winner audit, from 1 to 10 | 1 |
| `elite` | how many parents each round proposes against | 3 |
| `max_rollouts` | per-item budget: how many item-level evaluations the run may perform | unlimited |
| `max_concurrent_evaluations` | how many evaluations run at once in evaluate_many and in each round of the default loop (its train evaluations, then its val-gate rollouts); 1 runs them one at a time | 4 |
| `holdout` | the share of a Task's items kept out of the search and used to audit the winner afterwards; one item cannot be split, which the audit records. With `parts_manifest` the audit runs the manifest's val items instead (none, or `holdout` 0: no holdout) and never its test items; under the validation gate those are the items the search selected on, and the audit says so (`split`, `independent`). The fraction is never used for selection | 0.3 |
| `attempts` | retries per batch after a refusal | 3 |
| `worker_backend` | worker runtime, independent of provider choice | `dsh` |
| `setting_sources` | claude_code workers' Claude Code settings sources (`none` or a comma list of `user`, `project`, `local`) | the backend's default |
| `claude_executable` | the Claude Code claude_code workers run, an absolute path; else `REFACTORY_CLAUDE_EXECUTABLE` | the one bundled with the Agent SDK |
| `role_routes` / `node_routes` | route overrides; node takes precedence over role, then run | empty |
| `max_elapsed_s` / `max_tokens` | shared limits for proposals, trials, nested work and final validation | unlimited |
| `max_cost_usd` | a shared limit in US dollars at list prices, checked where `max_tokens` is; the run stops with `cost budget exhausted`. Only Claude on the Anthropic API and Opus and Sonnet 5.5 on Vertex are priced; another route is refused under it. See [Dollar limits](#dollar-limits). Unset, nothing is priced | unlimited |
| `validation_reserve_s` / `validation_reserve_tokens` | part of the shared allocation reserved for validation: the holdout audit and the end-of-run val/test scoring (`FinalEvaluation`); a gated search stopped at the reserve still runs that scoring | 0 |
| `validation_reserve_usd` | the part of `max_cost_usd`, in US dollars, kept for the end-of-run scoring and for estimate error: at `max_cost_usd` less it (the work line) no new model call starts (`cost budget exhausted (final validation reserve retained)`), calls already running finish on the reserve and are measured in full (the report lists what they took), and the scoring may spend the rest. Size it for the scoring plus the work running at the line, up to one task per agent (a build session or a rollout each), so it grows with the agents. The `team` strategy admits a task only when its expected cost fits under the work line beside what is spent and held, so its builds stay under the line unless one costs more than expected; for it the reserve covers that error and the scoring, and the run warns at launch, with the amount to set, when the reserve is less than a request per agent plus its estimate of the scoring. If the work leaves too little, the scoring's refusal says so (a scoring that calls no model is never refused). Less than `max_cost_usd`, and refused without it. A search with a cost limit and no reserve warns as it starts and in its report: if the limit stops it, it ends without a test score and `adopt` refuses its winner | unset |
| `max_steps` | step ceiling for one inner run, enforced by the executor | 2000 |
| `history_limit` | how many evaluated candidates the optimizer is shown; bounded so a prompt cannot grow without limit | 200 |
| `prior_runs` | how many previous runs are summarised as a prior for this one | 3 |
| `dsh_timeout_s` | wall-clock ceiling for one inner run when the evaluator is DSH | 900 |
| `parts_manifest` | path to a parts.json manifest with train/val/test id lists; the loop copies it to the run root and every evaluation draws items from it. A manifest with val items turns on the default loop's validation gate (`outerloop.ValidationGate`, SkillOpt's protocol: per-epoch train seeds, every candidate rolled out once on val, val score as the fitness for the parents, the pool and the winner, and with a test part a final evaluation on test); there is no switch for it. Without val items the run selects on train scores and warns "no validation items: selecting on train scores"; a custom `--strategy` (SkillOpt) keeps its own gate | none |
| `selection` | with the validation gate (on when the parts manifest has val items, see [the outer loop](outer-loop.md)): `single` is SkillOpt's line (a candidate is kept only on a strictly higher val score than the incumbent, the only parent); `pool` keeps the `pool_size` best candidates on val (ties at the edge kept) as parents, every strategy and parent picker choosing among them by val, while the incumbent still changes only on a strictly higher val score and is the winner | `single` for the default loop with `random`, `autoresearch` or `hill_climb`; `pool` for every other strategy, optimizer or picker |
| `pool_size` | with `selection` pool: how many candidates the pool keeps by val score, plus any tied with the last | 8 |
| `early_stop_patience` | with the validation gate: stop after `n` consecutive epochs that do not raise the best val score, as SkillOpt's `early_stop_patience`; 0 turns it off | 0 |
| `early_stop_at_full_val` | with the validation gate: stop once the best val score reaches 1.0, as SkillOpt's `early_stop_at_full_val` | 0 |
| `allow_code_nodes` | let an edit add a code node: an op or a gate whose Python the optimizer writes, bound to the node's own `<id>__code` knob and run sandboxed (`refactory_dsh.snippet`); off, or where the sandbox is unavailable, a new code node is refused `E-code-nodes` and the request does not describe code nodes. Verdict gates and `parallel` are not affected | 1 |
| `new_step_tools` | let a step an edit adds have tools (`tools` on `insert`, `map` or `fallback`, or a copy of a seed step's tools): it runs sealed, seeing only the files it reads, with no network and no grader file; off (an ablation), the request offers no tool step and every new agent step with tools is refused `E-new-node-tools`. A step the seed has keeps its own tool rules either way | 1 |
| `run_ledger` | show the model proposer "Every change so far": every evaluated candidate of the run with what its own edits did (op, steps and settings, the head of the text it set; its kind as a label), train fixed/broken against its parent and the gate's word, after a tally per change, never per kind (see [the outer loop](outer-loop.md)) | 1 |
| `lessons` | the memory pass (SkillOpt's meta skill): once per epoch from epoch 2, one optimizer-model call compares the candidate current at the previous epoch's proposal with the one current now on 20 sampled train items (reusing the epoch's rollouts, evaluating only what is missing) and writes the memory note every analyst, merge and proposal request reads; journaled, restored on resume; a failed pass keeps the earlier note marked not updated (see [the outer loop](outer-loop.md)) | 1 |
| `step_review` | review each step the last round added: train fixed/broken, how often the final answer the grader read changed (the last step's output text where no answer is recorded, and said so), and one optimizer-model call per step (up to 8, on up to 4 train items) with a verdict, shown as "Did the added steps contribute?"; a failed review is shown, never fatal | 1 |
| `structure_guidance` | add a generic paragraph on what makes a new step pay off to the request's "How nodes compose" | 0 |
| `analysts` | run SkillOpt's per-round analysis before each model proposal: failure and success analysts read the edited candidate's train items in full (every step's input and output, the answer, the grader's feedback), one optimizer-model call per batch, and merges rank their findings into "What the analysts found, ranked", which replaces the readers' summaries (see [the outer loop](outer-loop.md)) | 0 |
| `analyst_group_size` | with `analysts` on: train items per analyst call (SkillOpt's `minibatch_size`) | 8 |
| `analyst_merge_batch_size` | with `analysts` on: finding lists per merge call, at least 2 (SkillOpt's `merge_batch_size`) | 8 |
| `analyst_max_batches` | with `analysts` on: the most analyst calls per round, failure batches first; 0 is no limit, as SkillOpt | 0 |
| `integrity_judge` | one optimizer-model call per proposal asks whether its benefit depends on how the data, grader or environment happen to be built (`docs/outer-loop.md`, "The integrity judge"); `on` (or `veto`, the default) refuses an `exploit` or `suspect` verdict about what the change adds before evaluation (`E-integrity`) in every category (never an inherited finding, a judge error or a salvaged reply), `flag` (or `warn`) only shows verdicts; `off` disables it entirely; `'{"mode": "on", "policy": {"answer_leak": "off", "train_overfit": "warn"}}'` sets categories one by one; precedence: the run's per-category setting, a Task's `integrity_allowances`, the run's default, then (with no run default) a Task's `integrity_policy` | on |
| `proposal_drafts` | drafts per proposal call (1–5); when K > 1, the proposer writes K drafts and the configured ranker (`proposal_ranker`) chooses among them; a single model call with no extra evaluation; the `DraftSet` is recorded in `optimizer_trace.jsonl` and not shown to later rounds (see `docs/outer-loop.md`, "Drafts and ranking") | 1 |
| `proposal_ranker` | which ranker chooses among K drafts when `proposal_drafts > 1`: `self` (the proposer's own choice), `judge` (a separate judge compares the drafts two at a time against a rubric, both ways round, on the optimizer's route as role and node `judge`; each call charged to the run's budget and traced in `judge_trace.jsonl`; see `docs/outer-loop.md`, "The pairwise judge") or one a package contributes (`Package.rankers`); no effect with K = 1 (a warning is logged) | self |
| `train_minibatch` | with the validation gate: score each epoch's candidates on `n` train items sampled with the per-epoch seed (the edited candidate too, so the optimizer's evidence is that minibatch); 0 or a train part of `n` items or fewer scores the whole train part; val and test are unaffected; refused without the gate and when changed on resume | 0 |

**For Task-bound modes, candidates use the training items and the winner is audited on held-out items.** Modes without a data split report holdout as not applicable. The part travels in the run directory (`subset.json` beside each candidate), not in a knob, so a search cannot choose its own exam; the audit lands in `<run root>/holdout.json` and in the report as `{"train", "holdout", "gap", "overfit", "threshold", "standard_error", "instances"}`, with `overfit` true when `train − holdout` exceeds 0.15; the gap's standard error from the two scores and the parts' sizes is reported beside it for information. A winner that is the seed, which the search did not change, is never overfit; the note says why. `refactory best` reports the audit, and `refactory adopt` refuses an overfit winner unless you pass `--allow-overfit`.

### Dollar limits

A dollar limit is the profile setting `max_cost_usd`, with `validation_reserve_usd` for
the end-of-run scoring; `optimize` has no flag for either. Save them in a profile
(`refactory profile-save --name NAME --spec '{"settings":{"max_cost_usd":10,"validation_reserve_usd":2}}'`)
and run with `--profile NAME`.

What is priced, at list prices ([`prices.py`](../refactory_dsh/prices.py)):

- the Anthropic API's Claude models;
- Opus 5.5 and Sonnet 5.5 on Vertex.

When the limit errs high (never low):

- it is exact when the worker's provider is declared under `provider_config` (refactory
  composes it for 5-minute cache writes) and, on Vertex, when a confined run grants it
  the `global` location;
- otherwise cache writes are priced at the 1-hour rate and Vertex calls at the regional
  endpoints' 10% premium, which measured ×1.72 the real spend of a cache-heavy capped
  session.

What the limit guarantees: measured spend stays within `max_cost_usd`. There the calls
still running are cut, and a request in flight when its call is cut is charged an estimate
that errs high (what the call measured plus one more request), so the ledger can read
slightly over the limit. In a real capped team run the ledger read $1.296 against a $1.20
cap: the 7 workers the cap cut were charged $0.104 in estimates, and the measured spend
was about $1.19.

What the limit refuses. Only a model call costs dollars, so the limit refuses only work
that can make one: a model call, or a node, graph or worker that calls a model (an agent
node, a gate an agent answers, or an op that declares it calls the run's model,
`op_model.uses_run_model`). Work that calls no model is never refused by it, however far
over the limit the ledger reads: a sealed program run, any evaluation of a problem-file or
other mode whose graph has no such node, its end-of-run val and test scoring and its
holdout audit (the time and token limits still apply). A model client the run's own code
makes while a graph runs (a scorer that asks a judge, say) is the run's: it is charged to
the run's ledger and checked before each call (`budgets.charging`), so past the line its
first call is refused before it reaches the provider.

What is refused before it spends, because it cannot be priced:

- another provider, or a model not in the table;
- the `codex` and `claude_code` backends, which bill through their own products;
- a model client that keeps no worker receipts;
- subagent providers that run outside the metered process.

A search checks its routes as it starts: the run's route and each `role_routes` and
`node_routes` entry. The first one that cannot be priced is refused before the seed is
scored, with what to do: `max_cost_usd is set, but the run's route cannot be priced:
deepseek-official/deepseek-v4-pro has no price (...). Use a priced Claude route (the
Anthropic API, or Opus or Sonnet 5.5 on Vertex), or drop max_cost_usd from the profile`.

Work cut mid-request. Only the whole limit cuts a model call mid-request: below it, a
call running at `validation_reserve_usd`'s line finishes on the reserve. A worker that a
limit's stop, refactory's own cancel (a person's stop, a search cut short), or its own
timeout, wall or harness backstop ends mid-request is charged an estimate from its
node's measured workers, never the partial cost its receipt measured, and the report
lists it. When nothing bounds it the cost is unknown, except for a cancel: a fork ends
its sibling branches as routine work, so a cancelled worker keeps the partial cost it
measured ($0 when none of its requests had finished), and the report says the dollar
total may be low by up to one in-flight request per such worker. A worker whose DSH
failed to start made no request, and costs $0.

## Read the run, and steer it

| command | what it does |
|---|---|
| `refactory runs` | every run under the root, newest first. |
| `refactory profiles` | list saved versions; `profile-save --name NAME --spec JSON` creates a new version. |
| `refactory profile-resolve <package>/<mode> --profile NAME` | preview the exact launch settings and fixed contract. |
| `refactory comparison --run <id>` | all measured, failed and unmeasured candidates, with trial/cost/latency evidence and audit. |
| `refactory status --run <id> --follow` | stream durable state changes without starting or owning work. |
| `refactory status --run <id>` | where it is, and the events since an offset. |
| `refactory leaderboard --run <id>` | candidates by score, each with its diff against its parent. |
| `refactory candidate <id> --run <id>` | one candidate, exactly what it changed. |
| `refactory best --run <id>` | the winner, with the state that scored it and the held-out audit of whether it works beyond its training items. The winner is the one the run's report names: under the validation gate the gate's choice, under a strategy that picks its own (SkillOpt's val-gated best) that strategy's, else the highest score. |
| `refactory artifacts --run <id> --contents` | what it left on disk. |
| `refactory adopt --run <id> --as <package>` | write the winner as a new package: a copy of the searched mode's `mode.py` with the winner written in as the smallest change (a line edited in place, or statements appended after the author's construction), input untouched. The winner's knob values become the new mode's defaults in `declare()`, so the adopted mode runs as the winner did with no flags. `.adopted.json` lists each change under `writeback.changes`; a winner that cannot be written as a change is rendered whole, with `writeback.minimal` false and the reason in `writeback.reason` and the result's `note`. |
| `refactory adopt --run <id> --as <package> --flatten` | render the winner's `build()` and `declare()` whole instead of writing it as a change. |
| `refactory adopt --run <id> --as <package> --allow-overfit` | adopt it anyway, with the audit recorded beside the package. |
| `refactory steer --run <id> --note "<words>" --kind info\|correction\|constraint [--scope product\|process] [--source user-relayed\|ceo]` | add what you said to the run's intent ledger. The proposer reads the ledger before every generation, so a note steers the next one. An info note records context that is not a testable requirement; correction and constraint entries become requirements the audit must cover. Use `--scope process` for notes about the run's own process (e.g. how the auditor should record something); process-scoped notes are visible to agents and recorded in the evidence payload, but do not become auditable requirements. Use `--source ceo` for the CEO's own observations (context only, not auditable); the CLI default is `user-relayed` (the person's words, auditable). When the CEO relays the person's words through `wf_steer`, it must set `source: "user-relayed"` so they become requirements the audit checks. |
| `refactory steer [--run <id>] "<words>"` | say what you want in plain words: approve (with corrections), correct, send back, pause, carry on, ask, or take what exists as a draft. It is read, said back in one line, and done, or held for your `yes` when it is unclear or costs work (`--confirm <id>` / `--decline <id>`). Without `--run`, the run you are in, else the project's one run going or waiting. See [live control](live-control.md#answering-in-your-own-words). |
| `refactory steer --run <id> --verdict <gate>=<value>` | record a gate's answer, so a resume replays it. A `--note` given with it and no `--kind` is a correction to what `proceed` or `reloop` answers; name `--kind info` for a remark. An answer for a gate that has already passed for what it shows is kept for its next visit, and the output says so: send a remark without the verdict. |
| `refactory steer --run <id> --pause` / `--resume` | hold a search at its next generation boundary, or release it. |
| `refactory steer --run <id> --stop` | end a search at its next boundary, recording that a person asked; the final test evaluation still runs. |
| `refactory steer --run <id> --abort` | end a search at its next boundary without the final test evaluation. |
| `refactory steer --run <id> --keep <candidate>` | follow that candidate up: it stays a parent even once a newer batch outscores it. Add `--lineage` for its descendants too. |
| `refactory steer --run <id> --reject <candidate>` | stop searching around that candidate: it leaves the leaderboard, so it cannot be proposed from, reported best or adopted. Add `--lineage` for the whole branch. |
| `refactory steer --run <id> --adopt [--as <package>]` | write the run's current winner as a package now, without ending the search. |
| `refactory final-eval --run <run-dir> [--test-passes N] [--force]` | score a stopped, aborted or killed run on test from its journal: only the final evaluation runs (seed, best and final, `--test-passes` times each, with 95% intervals and a paired comparison with the seed). It refuses when the run's recorded code commit differs from the current checkout, or none was recorded, unless `--force`. The positional `<run-dir>` is a deprecated alias for `--run`. |
| `refactory stop --run <id>` | request interruption of its recorded owned process; the receipt distinguishes requested cancellation from confirmed termination. |

**A search says what it is doing while it does it.** `refactory optimize` prints the meaningful events as they happen — each candidate's score, the best so far, what the optimizer kept and refused with the running rule tally, each epoch's best, and the held-out audit — while the final JSON stays on stdout for a caller to parse. `--verbose` adds every event and each candidate's own run output, and `refactory status --run <id>` shows the same records, which is what the Web panel reads.

The read verbs pass through the console's own `--project`, `--runs-root`, `--after`, `--limit`, `--state` and `--contents` options.

## Code knowledge graph

Design mode builds a code knowledge graph (using `graphifyy`) in the background after `prepare`. Before sizing, the code explorer step maps the code the brief names into `graph-context.md` in the run directory: `await_code_graph` waits up to `code_graph_wait_s` for the build, `explore_code` (read only, 600 s) runs `query`, `explain` and `path` on the graph, or explores the files when there is no graph, and `record_graph_context` heads the file with which of the two it was made from (and why, without a graph). The sizer, research, strategy and design carry the file once as their `## Code context` (the sizer is told to confirm it in the code); the builder is pointed at it. Their remaining graph paragraph is for follow-ups only, and is dropped when the graph failed or is off.

| command | what it does |
|---|---|
| `refactory graph explain NAME --graph <dir>` | Show a node's file:line, callers, callees, importers and contained items. |
| `refactory graph callers NAME --graph <dir>` | Show only the calls edges into a node, as `path:line caller`. |
| `refactory graph query WORDS... [--depth N] --graph <dir>` | Find the code nodes whose names or files match the words (code before tests), with their neighbours over code edges up to N hops. |
| `refactory graph path A B --graph <dir>` | Show the shortest chain of code edges (calls, imports, contains; never type references, never a test as a step) between two nodes. |

The `--graph` argument is the path to the run's `.refactory/code-graph/` directory (or the run directory that contains it); the graph is run state, outside the target checkout and the run's artifacts. When the graph is not ready the command prints one line saying so and exits 1. Every call, answered or not, appends a line to the graph's `queries.jsonl` (time, query kind, name, hits, status, ms), and the run's `design.json` reports a `code_graph` entry: the build's status and the query count, by node and by kind. A query counts under the node whose worker made it (`REFACTORY_NODE_ID`, which the model client sets on both runtimes); one from a route that sets none counts under the one node running at the time, `ambiguous` when several were, or `unattributed`.

| knob / setting | what it does |
|---|---|
| `code_graph` | Bool knob controlling the code knowledge graph. On by default. Turn it off with `--no-graph`, `--knob code_graph=0`, or persistently with `REFACTORY_CODE_GRAPH=0` or `"code_graph": {"enabled": false}` in `refactory.workers.json`. |
| `code_graph_timeout_s` | Seconds the background build may run before it is stopped (default 300); the run never waits for it. |
| `code_graph_max_files` | The most code files a worktree may have for the graph to be built (default 20000); a larger one is skipped. |
| `code_graph_wait_s` | Seconds the explorer step waits for a graph still being built (default 120) before it explores the files instead. |

The three are also persistent settings, read for design runs only: the project's `refactory.workers.json` may carry `"code_graph": {"enabled": false, "timeout_s": 600, "max_files": 50000}`, and `REFACTORY_CODE_GRAPH`, `REFACTORY_CODE_GRAPH_TIMEOUT_S` and `REFACTORY_CODE_GRAPH_MAX_FILES` set the same things. The project file wins over the environment, `--no-graph` over both, and `--knob` over everything. `install.sh` installs graphify with `uv tool install` (its own environment, so a later `uv sync` keeps it); if that fails it warns with the reason and design mode greps instead.

## Playbook

The playbook is the checked guide for coding agents working on this repository: the root `AGENTS.md`, an `AGENTS.md` per major area (copied to `.claude/rules/` for Claude Code), the skills under `.agents/skills/`, and the lessons under `playbook/lessons/`, one JSON file each, every one anchored to code and citing its evidence. The commands work on the git top level of the current folder, or on `--root DIR`.

| command | what it does |
|---|---|
| `refactory playbook query PATHS... [--changed [BASE]] [--phase P] [--limit N] [--graph DIR]` | Print the area guides for the paths (and those under a folder given), the skills by path for the agent to read the one that fits its task, and the 3 to 5 lessons that apply (scoped by path glob and phase: plan, implement, test, review, debug), each anchor re-checked; `--changed` adds the paths changed since BASE, a commit (default `origin/main`, else `main`): a BASE that is not a commit is refused, so give the paths before `--changed`; `--graph` adds how to ask the code graph about structure. |
| `refactory playbook verify [--stamp ID]... [--base REF]` | Check the lessons, guides, skills and rule copies; `--stamp` marks re-read lessons verified at the merge base with `--base`. |
| `refactory playbook render [--check]` | Generate `.claude/rules/*.md` from the area guides; `--check` writes nothing and exits 1 when a copy differs. |
| `refactory playbook propose SHA [--add] [--feedback]` | Print, as a diff of lesson files, the updates and deprecations a merged PR implies; `--add` drafts a new lesson citing the PR, `--feedback` folds in the local tally. Writes nothing. |
| `refactory playbook feedback [ID] (--helpful \| --harmful \| --clear)` | Record locally (under the main checkout's `.factory/`, also from a linked worktree) whether a lesson helped or misled; `--clear` zeroes the tally after propose's diff was merged. |
| `refactory playbook eval [--commit SHA]... [--last N] [--seeds N] [--condition C]... --model M [--provider P] [--out FILE]` | Replay merged PRs from their parent under the conditions `none`, `l0`, `l0-l2` and `all`, judged by each PR's own tests; print resolve rate, turns, tokens and wall time per condition. |

`verify` exits 1 when a lesson file breaks the schema, an active lesson's anchor no longer resolves (deprecating the lesson expires it), evidence does not resolve offline (a `PR #N` that no first-parent commit's title ends with, an unknown commit, a missing heading), a guide or skill links to a missing file or heading or names an anchor that does not resolve, a skill's frontmatter is not the agentskills form, the root `AGENTS.md` grows past its bound, or a rule copy is stale. It reports, with exit 0, the lessons whose anchored code changed since they were last verified (their `last_verified_sha`, or the commit that landed their `--stamp`), those whose sha is not in the branch's history (`unverifiable: re-verify <id>`), and evidence that is a link, which it does not fetch. CI runs it on every pull request.

`eval` calls a model (`--model` is required) and needs your saved model credentials; it refuses when the model home holds a personal `AGENTS.md`. Each trial's agent works on the parent's files in a fresh repository of one commit, so the PR it replays is not in its history, and the oracle restores every test file the PR changed (fixtures and `conftest.py` too). A trial that raises is recorded with its error and left out of the resolve rate. Usage numbers come from the dsh backend only; a value it did not measure is printed `unavailable` and left out of the means.

## Everything else

| command | what it does |
|---|---|
| `refactory doctor` | check local configuration and missing setup; this does not test authentication or quota. Doctor reports which checkout the DSH graph profile's bundle comes from. If it names a different checkout, the profile was last provisioned by that checkout's `install.sh`. Run `install.sh` from the checkout you want to use, or run the `dsh plugin --profile graph add` command that doctor names. Its `claude_code executable` row names the Claude Code a claude_code worker would run (the bundled one, or the chosen one and where the choice came from) and its version; it warns when the optional adapter is not installed and fails when a chosen executable cannot run. |
| `refactory help [--topic <topic>]` | the operating guide, and the current mode and operation schemas. |
| `refactory docs [--page <page>]` | search and read the documentation shipped with this checkout. |
| `refactory workers` | the coding-agent worker configuration and the capabilities each backend reports. |
| `refactory runtime` | the resolved runtime and model route a run would use, and where it came from: a flag, the project file, the environment, the stored choice, or a node or role route. |
| `refactory projects [--json]` | the projects Design runs work on, with each run's branch and how it ended. |
| `refactory projects prune [<name>] [--succeeded]` | remove the worktrees and branches that ended runs no longer need; `--succeeded` also removes succeeded runs' worktrees, keeping their branches. |
| `refactory profile-save --name <name> --spec <JSON>` | save an immutable configuration version. |
| `refactory graph-control [--node <id>]` | control a graph run through the spine: pause, resume, stop, acknowledge, amend-command, or withdraw a control. |
| `refactory model set --provider <route> --model <id>` | store the model every run uses, where Settings → Models keeps it (only that entry changes); `--provider`/`--model` on a command override it for that run. |
| `refactory model show` | print the stored model choice and its file as JSON; exits 1 when none is chosen. |
| `refactory ui --port <n> --no-open` | start the [browser GUI](interfaces.md) without opening a browser. |


## Model selection and runtime limits

Read [Models](models.md) for managed credentials, resolved routing, worker receipts and unsupported backend capabilities. A random seed does not make provider responses deterministic. Candidate counts, elapsed time and tokens have separate limits; repeated trials and final holdout measurements consume the shared resource allocation. Token enforcement occurs at usage boundaries and can overshoot during an in-flight request.

For samples and resume on authoring APIs, use the documented Python Create/Edit/Design entry points and their `--help`; those flags are not all aliases on `refactory run`. [Authoring guide](tutorials/03-author-with-a-model.md).

## Walker (direct Python execution)

The walker's `python -m` entry points are internal ([stability promise](stability.md)): they may change in any release. Use the `refactory` commands above. The walker runs the same graphs in-process:

```
python -m refactory_dsh.design --name <n> --brief <text> --check <cmd>
python -m refactory_dsh.create --name <n> --brief <text> [--single | --task <ref>]
python -m refactory_dsh.edit --mode <pkg>/<mode> --name <n>
```

### Common flags

The walker's mains take `refactory run`'s run flags, spelled and parsed the same way
(`run_flags`): `--name`, `--check`, `--knob`, `--workdir`, `--target` and the other
worktree and delivery flags, `--worker-backend`, `--effort`, `--setting-sources`, `--claude-executable`, `--permission-mode`,
`--role-routes`, `--node-routes`, `--model-timeout`, the resource limits, `--provider`,
`--model` and `--approve`. A run started either way gets the same knobs and route.

| flag | what it does |
|---|---|
| `--brief <text>` | what to build (required for design and create when not resuming) |
| `--resume <dir>` | continue a stopped run; no other arguments needed, and any flag that would change the run is refused |
| `--acknowledge-failure` | with `--resume`: go on from a failed boundary, or one whose last node's outcome is unknown, once you have inspected it; what it left that the run cannot vouch for is set aside first |
| `--approve <gate>=<value>` | answer a user gate up front (repeatable); `--verdict` is an alias |
| `--attempts <n>` | an alias of the mode's attempts knob: `check_attempts` (design), `attempts` (create, edit) |

The walker never waits at a gate, so it refuses `--timeout` and names `--max-elapsed-s`.
An authoring run takes its brief as its intent, so both commands refuse `--intent` and
`--source`. A knob a mode does not declare (`--repair-attempts` on design, `--check` on
create) is refused by name, on both.

### Resume

A resume is checked as the spine's is: a stopped gate, a halt or a boundary between
nodes goes on; a failed boundary, or one stopped mid-node, needs `--acknowledge-failure`;
and a run whose declared inputs or outputs, or prepared configuration, changed since is
refused (`input/output 'design.md' changed; dependent results need explicit
invalidation`). A run is resumed by the main that started it.

### Gate flow

At a `user` gate the walker stops and prints the steer command. Answer with:

```
refactory steer --run <dir> --verdict <gate>=<verdict> [--note "..."]
```

Then resume:

```
python -m refactory_dsh.design --resume <dir>
```

`halt` at any user gate ends the run. A reloop verdict's note becomes a correction
in the intent ledger. A note given with `proceed`, in the same call or a later one
before resuming, becomes a gate correction written into `design.md` before the build.
An up-front `--verdict gate_strategy=proceed` is persisted as a run-scoped ledger
entry and survives a resume.

## Task from

`refactory task from <source>` generates a TOML task card from a data source, infers field roles and kind, and runs `task check`.

```
refactory task from <source> [--id F] [--inputs F,...] [--answer F] [--kind K] [--scorer S]
                             [--val 0.2 --test 0.2 --seed 0] [--stratify F|none] [--limit N]
                             [--out my_task.toml] [--force]
```

Sources: a `.jsonl` or `.csv` path, or `hf:<dataset>[:<config>]:<split>` (requires `pip install datasets`).

| option | what it does |
|---|---|
| `--id F` | *advanced:* field name for item IDs (default: inferred from `id`/`qid`/`uid`) |
| `--inputs F,...` | *advanced:* comma-separated input fields (default: every field except id and answer) |
| `--answer F` | *advanced:* gold-answer field (default: inferred from `answer`/`label`/`target`/`output`) |
| `--kind K` | *advanced:* task kind: `classification`, `exact-answer`, `numeric`, `score-only` (default: inferred) |
| `--scorer S` | *advanced:* scorer name or `module:fn` (default: per kind) |
| `--val`, `--test`, `--seed` | *advanced:* split fractions and seed (defaults: 0.2, 0.2, 0) |
| `--stratify F\|none` | *advanced:* stratify field, or `none` to disable |
| `--limit N` | *advanced:* use only the first *N* rows |
| `--out FILE` | *advanced:* output card path (default: `<source-stem>.toml`) |
| `--force` | *advanced:* overwrite an existing output file |

Every inferred choice is printed with its reason. Exit code 0 when `task check` passes, 1 otherwise. The card stays on disk either way.

## Task check

`refactory task check <task-ref>` runs cheap (no model calls) checks that tell
whether a task is sound before anyone optimizes on it. Six checks:

1. **Reference-output scoring** — the gold answer scores full marks; empty and
   garbage outputs score zero; a scorer that passes the bare form but fails
   typical reply wrappers is flagged as *format-fragile* (WARN).
2. **Scorer determinism** — the same output scored twice gives the same result.
3. **Leaks** — the answer readable from the item file nodes actually receive
   (whole-token match; short/common answers and the declared `choices_field`
   are exempt).
4. **IDs and split** — unique IDs, no ID in two parts, part sizes reported.
5. **Label balance** — distribution of correct labels; WARN when any label
   holds more than 1.5× its fair share.
6. **Scorer callable** — a score-only task's scorer (no answer field) can be
   called on an item without raising.

A check with nothing to work on says SKIP: a Task with no reference output
(no `reference_output` hook and no `--cases`) skips the checks that need one.

| option | what it does |
|---|---|
| `--json` | *advanced:* machine-readable JSON output |
| `--items N` | *advanced:* limit checks to *N* items |
| `--part P` | *advanced:* select one part from the split |
| `--cases DIR` | *advanced:* a directory of gold-output files, layout `<item_id>/<case_name>/<files>`; accepted case names: `gold`, `gold_pred` |
| `--project DIR` | *advanced:* project root: card paths are relative to it, and a `module:Class` Task in one of its packages (`refactory_packages.<package>.tasks:MyTask`) is found there, as `refactory run` finds the package (not one create or edit built: that Task runs only walled off, through `refactory run`). Default: the trusted project you stand in, or `REFACTORY_PROJECT` |

Exit code 0 when no check FAILs, 1 otherwise. WARN does not fail the run.

## Pin management

| Command | Description |
|---|---|
| `refactory pin list` | List all pins with commit (first 12 chars), creation time and driver checkout. |
| `refactory pin prune` | Remove pins no run refers to. Also removes their `graph-pin-<commit12>` profiles from the person's DSH home. Never removes a pin that a live or resumable run refers to. |

## Verifier replay

| Command | Description |
|---|---|
| `refactory replay-verifier --run <path> [--commit <hash>] [--provider <p> --model <m>] [--effort <e>]` | Replay the verifier on an existing run directory and a commit. Reads `brief.json` from the run directory and invokes the verifier's model session. When `--commit` is given, a temporary worktree of that commit is checked out, used, and removed. The model route resolves as for `refactory run`: the flags, then the environment, the project file and the stored choice; half a route is refused. `--run-dir` is a deprecated alias for `--run`. |
