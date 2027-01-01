# Models

DSH is the default coding worker. Configure its model routes in **Settings → Models**, or in a profile's patch under `$DSH_HOME/profiles/` (below). The Modes panel exposes **Worker routing and shared resources** for Run once and saved optimization profiles. Supported entry points accept `--model` and `--provider` overrides without changing saved settings. The table below explains which execution paths receive those overrides.

## Where the list comes from

The adapter's catalogue is **advisory**: it is what pickers offer, not what the route accepts. The DeepSeek route ships `deepseek-v4-flash`, `deepseek-v4-pro` and `deepseek-v4-flash-vision-exp`, and it will send any id you name — so a model that is not listed still works, it just is not offered.

## In the GUI

**Settings → Models.** Add a provider, paste its API key, optionally a base URL, and list the models — or press **Fetch available models** and pick from what the provider reports. **Add a custom provider** takes an id, a display name, one of three wire protocols (`openai-completions`, `openai-responses`, `anthropic-messages`) and a base URL, which is how a local server (Ollama, LM Studio, vLLM) is reached. The page writes the GUI profile's patch and the credential store for you; the composer's model picker then offers the new models.

## In the terminal

The model every run uses is **one choice**: the `agent-default-model` entry of the GUI's `refactory` profile, `$DSH_HOME/profiles/refactory/cordis.patch.yml`. Settings → Models writes it, and so does the terminal:

```bash
uv run refactory model set --provider deepseek-official --model deepseek-v4-pro
uv run refactory model show
```

`model set` changes only that entry and leaves every other byte of the file as it was. Refactory passes the choice to every DSH process it starts: to the `graph` profile as `--provider`/`--model`, and to a `headless` worker as an `agent-default-model` row in the worker's own `--patch` layer, which holds for that process only and is never written back. It never reads the `graph` or `headless` profile's own default, and a run with no choice is refused before any model call (see [First run](#first-run)).

The pinned harness (0.2.2-rc.5, as since 0.2.0-rc.2) keeps settings in each profile's own patch, not in a global `settings.yaml`: a `$DSH_HOME/settings.yaml` is imported once, into whichever profile boots first, and renamed `settings.yaml.imported`. Provider routes for nested workers and the credential check live in the `headless` profile, by hand:

```yaml
# $DSH_HOME/profiles/headless/cordis.patch.yml (and the same rows in graph)
- id: llm-pi-ai
  name: '@deepseek-ai/dsh-llm-pi-ai'
  config:
    providers:
      openai:
        apiKeyEnv: OPENAI_API_KEY   # the *name* of the variable, never the key
      anthropic:
        apiKeyEnv: ANTHROPIC_API_KEY
        models:
          - id: claude-sonnet-4-5
            contextWindow: 200000
      ollama:                       # a local OpenAI-compatible server
        displayName: Ollama
        api: openai-completions
        baseURL: http://127.0.0.1:11434/v1
        models:
          - id: qwen3-coder
            contextWindow: 262144
```

Keys are read from the environment (`DEEPSEEK_API_KEY`, `OPENAI_API_KEY`, …, including a `.env` at the checkout root) or from the managed store at `$DSH_HOME/.credentials.yaml` that the Models page writes. An `llm-deepseek` row (`name: '@deepseek-ai/dsh-llm-deepseek-api-key'`) overrides the direct DeepSeek route the same way: `models:`, `baseURL:`, `apiKeyEnv:`, `thinking:`, `reasoningEffort:`. `uv run refactory doctor` reports whether the key of the chosen provider's `headless` route is configured.

A provider declared in the project's `refactory.workers.json` (`provider_config`, with `apiKeyEnv`) authenticates from the variable it names: export it and a run's workers receive it on both runtimes (the spine hands the variable of each provider a route of the run uses on to its node commands by name; DSH does not pass credential-shaped names on otherwise). A step of a package never sees it, and neither do the commands a worker runs. The variable is one of the provider's own: not `PATH`, `HOME`, a `REFACTORY_*`, `SRF_*` or `DSH_*` name, nor a built-in provider's key under another provider's name; such a file is refused when it is read. Declared and not set anywhere, a confined agent's run says which variable is missing.

**Context window and output limit.** Each model entry's `contextWindow` is the model's context window in tokens; set your provider's real value. The room a step has to write its answer is the window minus what is already in the conversation, so a value that is too small makes long steps (design and create in particular) stop with "max-tokens" (at 65536 they do; at 131072 a full design run completed). `maxTokens` is optional: it caps how many tokens the model may write in one reply; without it, DSH uses the model's known limit, or 128,000.

A local OpenAI-compatible server works through the same route, and still needs *a* key — pi-ai's OpenAI protocol asks for one, so name a dummy variable and export any value (`apiKeyEnv: LOCAL_TEST_KEY`, then `LOCAL_TEST_KEY=dummy`), or set an `Authorization` header.

### Claude on Google Cloud Vertex AI

pi-ai's `google-vertex` route serves Claude as well as Gemini, through a compatibility patch (see [Upstream compatibility](upstream-compatibility.md)). It offers `claude-opus-5-5`, `claude-opus-5`, `claude-opus-4-8`, `claude-opus-4-7`, `claude-opus-4-6`, `claude-sonnet-5-5`, `claude-sonnet-5`, `claude-sonnet-4-6` and `claude-haiku-5-5`. It needs no key: it signs in with Google Application Default Credentials.

1. Sign in once: `gcloud auth application-default login`, or use a service-account file.
2. Put the project, the location and the credentials file in `$DSH_HOME/.env`:

   ```bash
   GOOGLE_CLOUD_PROJECT=your-project
   GOOGLE_CLOUD_LOCATION=global
   GOOGLE_APPLICATION_CREDENTIALS=/home/you/.config/gcloud/application_default_credentials.json
   ```

   Give the credentials file's absolute path. A workspace worker's `HOME` is its own folder, so gcloud's default location is not found there. The location can be `global`, a multi-region location (`us` or `eu`), or a region such as `us-east5`. A sign-in through DSH's provider login (Application Default Credentials, or a service-account file) stores the same three settings in its credential record, and works in place of `.env`.
3. Declare the route in each profile's `llm-pi-ai` row (`headless`, `graph`, and the GUI's `refactory`):

   ```yaml
   - id: llm-pi-ai
     name: '@deepseek-ai/dsh-llm-pi-ai'
     config:
       providers:
         google-vertex: {}
   ```

4. Choose the model: `uv run refactory model set --provider google-vertex --model claude-opus-5-5`.

Workers get these settings the way they get a key. A confined run's model worker and a sandboxed check's workers are given them, and when no credentials file is named, gcloud's default file under your home is named for them. A package's code and an agent's commands never see them. `refactory doctor` reports the route as `native-auth-unverified`, because no key reference is involved.

## Choose a model for a run

Every run uses the stored model choice unless it says otherwise. Above it, unchanged: `--provider` and `--model` on the command line, then the project's `refactory.workers.json` and the environment, then `node_routes`, which override `role_routes`, which override the run's route. Refactory hands the result to every DSH process it starts — the CEO and each worker — as `--provider` and `--model`, and never consults a DSH profile's own default.

```bash
uv run refactory run counting_pack/fixed_step --provider deepseek-official --model deepseek-v4-pro
uv run refactory run "an idea" --mode create --single --provider deepseek-official --model deepseek-v4-pro
uv run refactory optimize circle_packing/adaptive --provider deepseek-official --model deepseek-v4-pro
```

`--model` names the id and `--provider` the route; both override the stored choice for that run only, and neither writes anything back. Pass both. `--model` alone keeps the stored provider; `--provider` alone keeps the stored model only when it names the stored provider, and is otherwise refused (`No model chosen: the run names provider … but no model`) rather than paired with another provider's model. The same holds for a provider set in the environment or the project file. A route that does not exist is a loud failure (`NO_ADAPTER: no adapter registered for provider …`), not a quiet return to the default. The same two flags exist one level down, on `dsh --profile headless|graph`, which is what `refactory` calls.

### First run

A run that has no stored choice, and no flag or route that names a model, never falls back to a profile's default or to whichever provider has a key. It asks the credential store which providers have a key — whether one is set, never its value — and:

- **one provider has a key:** the run uses that provider with the first model its route lists, stores it as the choice, and says so once: `Using <provider>/<model>, the only provider with a key; change it with refactory model set`. Later runs read the stored choice and say nothing.
- **several have keys:** at a terminal it lists them and asks once, then stores the answer; a headless run, or a bare `console open` that names no model, is refused with the list and the command to choose.
- **none has a key:** the run is refused: `No model chosen: pick one in Settings → Models or with refactory model set --provider <provider> --model <model>`.

A stored choice is never replaced this way. A run of deterministic nodes only, headless, needs no model and is not asked. `uv run refactory doctor` shows which of these a first run would take.

A GUI run does not reach this: the GUI opens a run with the session's model (`wf_open` passes it), so it is never refused. The session's model is what Settings → Models chose, or, when nothing was ever saved there, the harness's built-in default — which the chat shows.

## Model selection across execution paths

| Path | Where its model comes from |
|---|---|
| Terminal `run` (CEO and workers) | `--provider`/`--model`, else the project file or environment, else the stored choice; route maps apply per node. Both the CEO and every worker get it as `--provider`/`--model` |
| Python Create/Edit/Design agent nodes | The supplied `DshModelClient`, resolved the same way; carried to supported nested validation |
| Optimization with the default `walker` evaluator | The search's model client, resolved the same way, serves the reasoning proposer and evaluated agent nodes |
| Optimization with the separate `dsh` evaluator | The same client context is forwarded to the CEO and to workers dispatched through the same node bridge and route as the walker |
| GUI CEO and children | The session's model, passed to the run's workers as its route by `wf_open`: Settings → Models' choice (the same stored choice) unless the session picked another, or the harness's built-in default when nothing was ever saved |
| `package smoke --model`, `doctor` | The stored choice, or `--provider`/`--model` |
| `--worker-backend codex` / `claude_code` | Workers keep their product's own model settings; a local CEO still runs on the stored choice |
| `openshell` worker backend (experimental: not yet measured in our release testing) | Out of the stored choice's scope: the run's graph runs in the sandbox, whose only inference path is the OpenShell gateway's verified `claude-code` provider. No route is passed in: workers in the sandbox run on the sandbox's own default, a gateway without that provider is refused at dispatch, and a run that needs the CEO is refused by the graph runner, which takes no default |

`refactory runtime` shows the route a run here would use and where each part came from (`model_route`: `flag`, `project file`, `environment`, `stored choice`, or `none`, plus each `node route` and `role route`); `.refactory/workers/*.json` receipts establish the selected backend, observed runtime route, version and usage. Requested settings are separate from observed settings. Explicit `node_routes` override `role_routes`, which override the run settings; an empty DSH route takes the stored choice. Switching backend clears inherited provider/model/effort unless the override supplies them. A provider route declared in one DSH profile's settings is invisible to the nested headless runtime a DSH worker runs; declare such routes for workers with [`provider_config`](worker-routing.md) in `refactory.workers.json`.

A random seed does not make model outputs deterministic. Changing provider/model can change tool use, latency, cost and output quality; support for a protocol is not a performance guarantee.

## Model provider versus coding agent

DSH remains the default coding-agent runtime. It supplies the tool loop, sessions, delegation and working context; an OpenAI or Anthropic model can answer through its provider adapters. Choosing an OpenAI model does not switch the worker to Codex, and choosing a Claude model does not launch Claude Code.

Select `--worker-backend codex` or `--worker-backend claude_code` explicitly for an external node worker; `--worker-backend dsh` returns to DSH. The optional dependencies reuse DSH's named-provider registry, Codex app-server and Claude Agent SDK. They are dormant until selected and can be omitted from an installation that uses only DSH. A missing selected provider fails before execution. Native product settings and authentication remain authoritative; DSH credentials are not copied to either product.

For example, the direct interactive interface accepts:

```bash
python -m refactory_dsh.interactive counting_pack/fixed_step --worker-backend codex --model YOUR_CODEX_MODEL --headless
```

Refactory dispatches only the agent node's self-contained task, retains its declared outputs and runs graph-owned checks. The worker never owns graph order, user gates or scoring.

Each node worker receives its node identity, exact working directory, absolute
input/output paths and selected Python interpreter alongside the task and current
instructions. It uses the supplied API/reference context, performs that node's
required checks, writes its outputs and returns a brief completion response.
Delivery receipts and downstream graph operations remain runtime-owned; workers
are instructed not to rediscover that protocol from adjacent run histories or
repeat later stages. This orientation is active in both the Python executor and
native workflow path; it is guidance, not proof that a worker followed it.

New workers default to `--permission-mode skip` in the CLI, API and **Worker permission mode** control. This grants workers the access available to the OS account: DSH uses `danger-full-access` with approval policy `never`; Codex uses `dangerously-bypass-approvals-and-sandbox`; Claude Code uses `bypassPermissions`. The setting applies to each launched runtime and does not change personal product settings. Use this mode only for tasks and inputs you trust.

Because workers can write anywhere, a Design run works in a git worktree of its own, through the steps any mode that changes a repository takes ([`repo_change`](tutorials/01-write-a-mode.md#if-your-mode-changes-a-repository)). Its target is the repository its `target` knob names (`--target` on the command line; a relative path is taken from the project the run belongs to) or, without one, a new project in `~/refactory-projects/<name>` whose first commit is empty. `prepare` pins the base commit (the `base` knob; by default the target's HEAD, or a new project's `main`) and adds a worktree under `~/.refactory/worktrees/` on the branch `refactory/run-<id>`. Your checkout is never changed: uncommitted work there is reported and left out of the run unless the `include_uncommitted` knob is set, in which case tracked and untracked uncommitted changes are copied into the worktree, committed as the run's own base, and recorded with their content hashes. Work you go on doing there does not affect the run. A new project's `main` stays empty until its work is delivered, so a second run on it starts from `main` and names the earlier runs' branches; pass `base=<branch>` to build on one of them.

Each attempt is one commit on the run's branch, building on the last, so a retry changes only what it needs to, and the reviewers judge the branch's diff from the base, which is also saved as `changes.diff`. The worktree is the run's own, so a tracked file that its check, setup command or a reviewer changes, and an untracked file one leaves there, is put back before the next attempt and reported; your repository's git hooks do not run there: each worktree has its own hooks path via `extensions.worktreeConfig`, and refactory's own git commands override it with `/dev/null`. Every environment a run uses — the check, the wrapper, the install, and the agent workers — sets `LEFTHOOK=0` and `HUSKY=0`, so a package manager's postinstall does not install hooks into the person's checkout. Additionally, every worktree a run creates gets its own hooks path: refactory enables `extensions.worktreeConfig` on the target (the only change to the target's shared config) and sets a per-worktree `core.hooksPath` pointing to an isolated directory, so a hook manager's install writes into the worktree's own hooks, not the shared `.git/hooks/`. When the target's config sets `core.bare=true` or `core.worktree`, hook isolation is skipped and a run warning names the reason; the existing suppress-and-detect behaviour still applies. The shared git configuration and hooks are checked at the end of every agent step, not only at materialise and the check; a change is reported as a run warning naming the step, or as a failure when the step should not have caused one. Whatever is reported this way is a run warning: the CEO is given it, the run's journal records it, and a run started with `refactory run` lists it again when it ends.

The check runs in the worktree, with the worktree's own environment. Its dependencies are installed when its manifests change (`uv sync --all-groups`, pnpm, npm or yarn, submodules), through the sandbox and under the run's budget, without secret-looking variables other than a package registry's own. git's environment configuration (`GIT_CONFIG_COUNT` with its `GIT_CONFIG_KEY_<n>` and `GIT_CONFIG_VALUE_<n>`) reaches the install whole, or not at all when a setting looks like a credential (an extra header, a credential helper, a token) or the set is incomplete: a count without its keys would stop every git command of the install (C63). An install is frozen while the attempt leaves a manifest as the base has it. When the attempt changes one, the lockfile the install writes is amended into the attempt, so a change that adds a dependency carries its lockfile, and a new JavaScript project gets one. An installer that is missing stops the run as unavailable rather than asking for a code repair. The `generate` knob's command, when set, runs next: whatever it changes in tracked files is amended into the attempt, and the `commit`, `files` and `changes.diff` facts follow; a generator that itself needs a build includes that build in its own command. The `setup` knob's command runs after generate, and nothing of Refactory's own, such as `PYTHONPATH` or `REFACTORY_*`, reaches the check. When a check needs built output — compiled JavaScript from a TypeScript workspace, Python extension modules, or other build artifacts — set `setup` to the project's build command (e.g. `pnpm run build`). Without it, the check fails on missing build output and the run cannot fix that by changing code. Its HOME is a directory in the run, so tool caches stay out of the diff; pnpm is still pointed at the store its install used. The check, in a worktree or not, is bounded by its time limit, `check_timeout_s`, rather than by memory: it has no memory cap, its file-size limit is 16 GB (`DEFAULT_FILE_MB`, matching the install limit), because Node reserves far more address space than it uses and fails under any practical cap once it starts worker threads, as vitest does, and its CPU limit is that time on every core, so a test runner's worker threads are not stopped early. A shell-wrapped signal death (exit 128+N) from a resource limit or the OOM killer (SIGKILL, SIGXCPU, SIGXFSZ) is classified as infrastructure, not as a code failure, by a narrow signal allowlist; see `_RESOURCE_EXIT_CODES` in `authoring_evidence.py`. When the time runs out, everything the check started is stopped with it. The step's overall spine limit covers the dependency installs, generate, setup and the check itself, so a check that `check_timeout_s` allows is not killed by the spine before it can finish. A check is given no input, so nothing it runs can wait on the terminal refactory was started from. A process killed by a signal (not a timeout) is retried once; if it dies again, the run reports it as an infrastructure failure naming the signal, does not count it as a code attempt, and does not reloop emit. Before the run starts, the workflow-spine build must exist; a missing build is refused at once, naming `pnpm run build` as the fix.

Before a failed check spends a code attempt, it is compared with the same check on the unchanged base commit. The base check runs in a **separate git worktree** of the target at the base commit, with its own environment, prepared the way the attempt's is (installs, then generate, then setup), never by checking out the base inside the attempt's worktree. That includes its own HOME (`.refactory/base-check-home`, not the attempt's `.refactory/check-home`): a setup that writes into HOME and keeps what it finds there, such as a tool's profile link, would otherwise leave every later check of the attempt reading the base's. A failure that the base has too — identified by test name where the output names tests (pytest `FAILED` and `ERROR` lines, vitest `FAIL` lines), and conservatively where it does not (no failure is excused when individual tests cannot be identified) — is inherited, not the attempt's, only if all three conditions hold: (a) the same test identifier fails on both base and attempt; (b) its test file is not one the attempt changes; (c) its test id or leaf name appears in neither the brief text nor `design.md`. Matching names is not enough on its own: nothing is excused unless the failing runner (pytest, vitest or jest, named in the command) is the check's last step, it does not stop at its first failure (`-x`, `--maxfail`, `--bail`), and its own summary counts exactly the failures named — otherwise a later step, a module that does not import, or the tests skipped behind an inherited failure would go unaccounted for, and `check.txt` says which. If every failure is inherited and meets all three conditions, the attempt passes the check, the `validation` fact names the inherited failures, and the evidence record is updated with a passing status so that downstream gates see a valid runtime receipt. If the base check itself cannot run because of a crash (a signal-killed install, setup, generate or check command), the base environment (HOME, worktree and cache) is discarded and rebuilt from scratch; on double failure the base environment is discarded again so the next check gets a fresh start, the run continues without excusals, and a note appears in `check.txt` and the PR's Verification section. A deterministic base-preparation failure (a non-signal non-zero exit) is cached and stops the run as unavailable. The base check runs once per run, cached by the base commit, setup, generate and check command. Inherited failure names are written to `check.txt` and the `validation` fact, so emit knows not to try to fix or stub them. When the attempt adds or changes test files, those tests are also run against the base source (copied into the base worktree along with their helper and fixture files): a new test that fails with an assertion error on the base is guarding the change, one that cannot be collected or imported on the base is reported as "cannot run on the base" rather than as guarding, and one that passes is reported as not guarding it. This record is written to `test-guardedness.json` after every check (passing and failing), computed per attempt, and flows to QA reviewers and the overwatch audit through the evidence receipts. The pull request's Verification names the inherited failures it excused, and how many of the new tests fail on the base, pass there, or cannot run there.

A generate or setup command that fails is compared against the unchanged base: the same command runs on the base commit in an isolated HOME; when the base succeeds, or the failure names files the attempt changed that the base's error does not, the failure is the change's fault and goes to the builder for repair with the exact error, labelled as generate, setup or install, spending an attempt like any failed check.  A failure the base has too (with no changed file uniquely named), or an infrastructure fault (a signal kill, a timeout, a missing executable), keeps today's handling.  A signal-killed preparation step (install, generate, setup) that survives `run_command`'s retry is classified as infrastructure, not `code_failure`, naming the command and the signal. The amendment takes every tracked change the generate command left.

Before the review fork, `prepare_check` runs a self-check: the tests the change
can break (the tests it touched, the last check's failures, the tests that import
a module it changed, and the engine tests first when it changed a module most
tests import), in chunks within `min(self_check_timeout_s, check_timeout_s // 3)`.
A failure the base does not share goes back to the builder as a fix-up, spending
no attempt and running no review, and the next emission is amended into the same
attempt; past `self_check_fixups` (2) fix-ups an attempt, the early stop spends it.
The repository's `docs:generate`, the generate step design runs on refactory-dsh,
also regenerates the lowering snapshots (a few seconds, in the attempt and in the
base, check-copy and probe worktrees that run generate too). See
docs/hardening.md, "Self-check inside the attempt (b41a)".

Design's `emit` worker works in a prepared clone of the last
attempt (`workspace: clone of attempt, collect: diff`): it makes the change there and
runs the tests its change touches and the brief's own example as often as it needs,
leaving the full suite to the check, and the runtime writes `emit.txt` from the clone's
diff. The clone is prepared once per run
and installs again only when the manifests change. See docs/hardening.md, "Agent
workspaces". Design's emit prompt no longer names the builder probe; `design` still
uses it (`--command`), below.

The `design` worker can also probe the current codebase
via `--command` (no `--emission`), to verify mechanisms the design relies on.
The probe runs at the run's base (no candidate emission), with the same isolation
guarantees: throwaway standalone clone, hooks off, isolated HOME/DSH_HOME, deleted
afterwards, not an attempt.  Probes record verifiable evidence:
`run_design_probe` writes `{id, command, status}` to `probes.jsonl`, and the
claims checker verifies cited probe ids against that file.  This applies
to both runtimes (DSH and the walker), since `steering.for_run` injects the
instruction.

The `emit` worker must answer only through `emit.txt`: `===FILE:` with a whole file, `===EDIT:` with search-and-replace edits to the file as the last attempt committed it (each edit's search text is exact text that must appear exactly once in the file, and may start and end inside a line, as a sentence in a paragraph kept on one line does; several `===EDIT:` blocks for the same file are applied in order), or `===DELETE:`. A path in a block header may contain any characters except whitespace, `=`, backtick, single quote, and double quote; structural safety (relative only, no `..`, no backslash, and no control character (Unicode category Cc, such as DEL or a C1 control) or hidden format character (a bidirectional control like U+202E, a zero-width space, a word joiner, a byte-order mark), refused by name; joiners such as U+200C stay allowed) is enforced separately. A line that looks like a header (`===FILE:`, `===EDIT:`, or `===DELETE:`) but does not parse is refused with a message quoting the offending line; in create, as in design mode, that refusal goes back to the builder (`emit`) instead of ending the run, and so does a path create mode cannot place inside the package. Every worktree git call runs with `GIT_LITERAL_PATHSPECS=1`, so an emitted path such as `app/[id]/page.ts` is always that one file, never a pattern. A file may not appear in both a `===FILE:` and a `===EDIT:` or `===DELETE:` block. Editing keeps a small change to a long file small. When `materialise` cannot apply `emit.txt` (a malformed block, an edit whose text is not in its file, text the read tool had cut short, or an emission that changes nothing because every file and edit is already in the last attempt), the run does not end: the check sends the reason back to `emit` directly, and the refused emission does not count against `check_attempts`; the gate's own iteration limit still bounds retries. A CEO redo (`wf_redo`) preserves the check attempt counter and the gate's iteration count; only a person's `graph-control rerun` resets them. An emission that changes nothing is refused back to emit, including when materialise is replayed on an emit.txt the last attempt already holds. emit writes only into the run directory; a change it makes to the run's worktree fails the step and names what changed; a change to the person's checkout fails the step for a worktree run (where the agent must write to its worktree instead) and is a run warning for a non-worktree run; a change to the launcher's checkout is always a run warning naming the files. When any agent node is re-dispatched — after a materialise refusal, a failed check, a CEO redo or a rerun — each declared output that is write-only (not also declared as a read) and still exists on disk is moved under the latest receipt's `.refactory/agent-delivery/` folder at the start of dispatch, so the worker writes a fresh one. An output the node also reads stays in place (it must be read before writing anyway). An output with no receipt from this node is left alone. The previous copies' locations are supplied in the execution contract's `set_aside` field, so a step that revises its own work can read its last version there.

A run that failed, or whose run directory a later run has reused, loses its worktree after 24 idle hours (`REFACTORY_WORKTREE_IDLE_HOURS`); a run that goes on afterwards gets it back from its branch. The branch goes after 14 days, with `git branch -D`, since a failed run's commits were never merged. One that succeeded keeps both, and so does a halted or cancelled run (including one whose cursor emptied before reaching a graph sink, which names the nodes it never reached), which can still be resumed. Removing a worktree clears the untracked files the run left there, but a worktree with an edited tracked file, or with an untracked file newer than the run's last step, is kept and reported. `refactory projects` lists the projects and how each run stands, and `refactory projects prune` cleans up without waiting for the next run; `--succeeded` also removes succeeded runs' worktrees, keeping their branches. `REFACTORY_PROJECTS_DIR` and `REFACTORY_HOME` move the two folders.

## Model completion timeout

`--model-timeout SECONDS` sets how long one model completion may take before it is
called hung, for every agent step in a `refactory run` run. The default is 1800
seconds (30 minutes), defined as `DEFAULT_TIMEOUT_S` in `model.py`. The same flag
exists on the standalone `design`, `create` and `edit` commands.

Each dispatched agent node's spine limit is computed by
`node_session_budget_s(attempts, timeout_s) = attempts × timeout_s + 600`, where
`attempts` defaults to 3 and 600 is `NODE_DISPATCH_OVERHEAD_S`. The per-node
`command_timeout_s` overrides the spine's global `commandTimeoutMs`, so a
`--model-timeout` larger than the profile's default does not get silently cut. A node
that declares a retry (`Node.retry`) reserves every attempt instead: its own `timeout_s`
(which a retry on timeout requires), each retry's limit `timeout_factor` times the last,
and one 600 s overhead. A crash retry on a node without `timeout_s` (the default an agent
step in a data pass gets, `architecture.md`) reserves one route envelope per session.

The value is saved in `model_context` (as the `timeout_s` key) in
`run-config.json`, and inherited by nested workers via `REFACTORY_WORKER_CONTEXT`.
A resumed run uses the saved value; `--model-timeout` given with `--resume` is
refused.

## Design-document contract

The design node writes `design.md` to a light template (`design_contract.prompt_contract`). Three sections are required, after an H1 heading that says what the change does (never the run name or artifact name):

1. **`## Summary`** — the problem and the change, in two to four sentences.
2. **`## Changes`** — one bullet per file the change adds or modifies, and what changes in it. This is the one section the build cannot proceed without.
3. **`## Tests`** — one bullet per test: its repo-relative id and what it proves.

When the person corrects the design at the approval gate, `apply_corrections` adds **`## Corrections at approval`**: each correction, quoted, and the sections that now carry it.

Every other section is **optional**, and every consumer of one treats its absence as a design without it:

| Optional section | Its consumer, and what a design without it gets |
|---|---|
| `## Failure trace` | Not checked. |
| `## Ask mapping` | Not checked. |
| `## Rule and sites` (with `[changed]` / `[left: <reason>]` markers) | `gate_design_review` lists unmarked or reasonless sites only when there are sites; the PR body's "Changes" lists the diff's files; the check's feedback carries no `[left]` design constraints; for finding coverage a site is a backticked `path:line` citation anywhere in the design, the entry itself included, whose file is in the checkout or named in `## Changes`, so an entry answered with the site that handles it (`tool.py:12`) counts and a made-up one does not. |
| `## Test guardedness exemptions` | `enforce_guardedness` exempts nothing, so a new test that passes on the base is rejected. |
| `## Site revert exemptions` | The correction audit exempts no site. |
| `## Anti-patterns to avoid` | The card quotes the lines elsewhere in the design that cite each pitfall, or says it is not mentioned; lines in this section are quoted first when it exists (dm-262). |
| `## Docs`, `## Runtime coverage` | Not read by any step. |

`design_contract.parse` reads a design with `## Summary` and `## Changes` as a contract design (`has_contract`); delivery's fallback is kept for a design written before the contract or by hand, and `_validate_design_after_corrections` restores the pre-correction design only when it had one of those two and the corrected design lost it or left it empty. A design that never had `## Summary` keeps its corrections.

**Citation format for claims about existing code:** Use the subject-at-citation-quote form: `` `name()` at `path/to/file.py:42`: `def name(self):` ``. The subject (the backtick span before `at`) names the function, attribute or class the claim is about; the quote (the backtick span after `:`) is the line content at that position. This form is mechanically checked by `check_design_claims`. Bare citations without a quoted line (for files being added, or site markers) are not claims and are not checked by the claims checker. Site markers are accepted in bare, bold, backtick-wrapped, and colon-description forms (`[changed]`, `**[changed]**`, `` `[changed]` ``, `[changed: description]`), with the bare form as canonical; `[new]` is treated as equivalent to `changed`, and a colon description is carried into the PR body's "Changes" for a file no `## Changes` bullet describes.

**Before the design gate (one design pass):** No reviewer sits between `design` and the person's gate. A deterministic `check_design_claims` op verifies each claim in the subject-at-citation-quote format: that the cited path names a file (as written, or the one tracked file that ends with it; a path that is absolute, holds `..`, or is a symlink out of the checkout names none), that the quoted line is within ±20 lines of the citation (with the note "cited N, found at M" when it drifted; a quote with "…" or "..." matches where its parts appear in order within the cited lines plus two, at most fifteen, and its first part must hold a word, not only punctuation), and that named identifiers from the claim's subject are present (Python via `ast`, TypeScript via word-boundary search). It never sends the design back: what it cannot confirm is an unverified claim, listed first on the approval card. `gate_design_review` sends a design back to `design` only when `## Changes` is missing or empty, at most `design_review_attempts` times (default 1). Every other finding is listed as advisory at the person's gate: a missing `## Summary` or `## Tests`, a citation past the end of its file, a quotation the brief does not contain, a rule site marked `[left]` without a reason or with no marker, and a title that is the run name. It never reads a review.

**Probe evidence in claims (dm-133):** A claim line can carry an inline `(probe <id>: <status>)` annotation, where `<id>` is the 12-hex-char probe identifier returned by `run_design_probe` and written to `probes.jsonl`. `check_design_claims` verifies that the cited id exists in `probes.jsonl` with the stated status; an unknown id or a mismatched status is an unverified claim. Probe evidence supplements but never replaces static checks: a static mismatch with a valid probe annotation is still unverified. The `design_probe_instruction` fact is injected by `steering.for_run` into the structurally identified design writer — an agent whose output a person's gate reads, checked by a step between it and the gate that sends it back (found by graph pattern match, not mode names) — so this applies to both runtimes (DSH and the walker).

### Routing design to a stronger model

`design` uses the default `ceo` role. To route it to a stronger model, use
`node_routes` in `refactory.workers.json`:

```json
{
  "node_routes": {
    "design": {"model": "claude-opus-4-20250514"}
  }
}
```

The worker receipt for each node records `requested_route` and `actual_route`,
so the run report and pull request's Verification section show which model
planned it. See [worker-routing.md](worker-routing.md) for the general
`node_routes` mechanism and priority order (node > role > run).

**Repository questions:** The post-build reviewers' repository questions (duplicates, callers, shared state, with `path:line` evidence) are checked at `gate_judges`. Design mode has no design reviewer, so nothing asks them at design time.

**Gate presentation (dm-127, dm-163):** `gate_strategy`'s card is the `design_card` fact, plain text with no markdown headings: "Design: " and the first sentences of design.md's `## Summary`, then the `design_review_status` fact ("Design review: PASS, nothing blocks the build" on the card), then "Pitfalls: N" with one line each quoting the design lines that cite it (`- PIT-001 (high): § Changes: "…"`) or saying it is "not mentioned", never a verdict (dm-262), or the one line saying why they were not listed; each item is a paragraph of its own. When the spine asks a person, the gate's last paragraph, the ask, is the one-line question, followed by the reloops left (dm-141), and the card above it, with the CEO's observations, is the question's detail: the GUI's question card renders the detail as text under the question, and the terminal answerer prints it, paragraphs kept, before the gate line. The `design_review_status` fact is: "Design review: PASS", or "Design review: FAIL, N unresolved" followed by the section the build needs that is still missing. Then, in order: "Scale: <scoped|full> — <reason>", where `<reason>` is the `research_scope_reason` fact; "Unverified claims (high, advisory): N" with one "- unverified claim: …" line each; "Claims check (advisory): N notes" ("cited N, found at M"); and "Other advisories: N" with the gate's other items and what the research and pitfalls gates let through (prefixed `research:` and `pitfalls:`). Nothing below the headline sent the design back. Both facts are set by `gate_design_review` on pass and exhaust. The card is in every place the gate's prompt is shown: the GUI's question card and the terminal answerer (through the question's detail), the refactory panel (which keeps the prompt's line breaks) and the CEO's view of the gate; the headless refusal and `refactory status` print `design_review_status`.

**Pitfall citations (dm-262):** When `pitfalls.json` exists (produced by the `pitfalls_researcher` node in the research stage), `gate_design_review` quotes, for each pitfall, up to two design lines that cite its id, each under its heading (lines in `## Anti-patterns to avoid` first), or says it is "not mentioned". It never judges whether a line answers its pitfall: that is the person's call at the gate. A high-risk pitfall the design never mentions is listed as advisory at the approval gate. Design mode's `gate_pitfalls` never fails the run: it sends the step back once only when `pitfalls.json` holds no parseable pitfalls, and lists anything else `validate_pitfalls` finds on the card. Modes without a research stage skip the pitfall listing with a recorded reason.

**Finding coverage.** When `research/*.md` or `strategy/*.md` files exist with `FND-<slug>-<n>` ids (assigned by the research and strategy directors), `gate_design_review` records which finding ids the design cites in the `finding_coverage` fact, read from the detail files rather than the summaries. The design cites a finding only where it changes a decision, so an uncited finding is neither listed at the person's gate nor a reason to send the design back. Create mode's `review_design` gate and edit mode (which inherits create) run the same check against the `findings` field of `strategy.json`, where each finding maps to a declared node or knob or to `[set-aside: reason]`. Create's research gate is design's (`gate_design_research`). As at design's gate, coverage never sends the strategy back: a finding left unmapped, or mapped in free text, is listed on the approval card under `Other advisories: N`, labelled by its source (`research:` for `research/*.md`, `perspective:` for `strategy/*.md`; `strategy_review_advisory`). Create's own V22 checks the plan's inputs against the samples the brief names (skipped for `--input`). First, in code, a knob the plan forgot in its `inputs` is added to them (`declare_sampled_inputs`), with no model call, when it is certainly an input: its sample is an existing path the brief names, no input takes it, it has no default of its own, and it is no output (its name, or a node writing there). Then two things are binding (`plan_input_problems`): an input left with no sample and no default while the brief names sample paths (when it names none, and for an edit, only advice), and a path the brief names that the plan samples under a knob but that no input's sample or knob default takes. Any other named path is only advice on the card. Only the graph validator's structural problems and those V22 problems reloop `synthesize_strategy` (shown the advisories too, to fix while it is there; V22 is never a wiring repair, which cannot add an input), at most `design_attempts` times (default 1, at most 2, as design's `design_review_attempts`); `_review` turns a strategy of any shape (not JSON, a field of the wrong type, an entry that is not an object) into such a problem, never an exception. Out of sends-back, the review never stops the run: the strategy goes on to the design as it is (its declared inputs adopted, for the person to approve or correct), and the card reads `Strategy review: FAIL, N unresolved` with each unresolved problem (`strategy_review_status`).

**Create's approval (C36-3).** The person approves the design document the package is built from, as in design mode, not `strategy.json`: strategy and its review, then `design` (design's light template in a package's words), then `check_design_claims` (design's claims check for an edit, whose design cites the package it revises; a new package's is skipped with the reason in `claims_check`), then design's `gate_design_review` (sends the design back only for a missing or empty `## Changes`, at most `design_review_attempts` times, default 1, at most 2 in code as well as by the knob; everything else is advisory; a graph with no pitfalls step shows no pitfalls line), then `gate_strategy`. Its card is design's `design_card`: the Summary, `Design review: …`, `Strategy review: …`, unverified claims, and `Other advisories` (the strategy's findings and what the research gate let through); `refactory status` shows the same while the gate waits. A send-back there is sorted as design's is (`classify_reloop`, then `scope_reloop`, with design's prompt and router): `document` re-runs `design` only, told to revise design.md; `approach` re-runs `synthesize_strategy` from the research and perspectives already there, with the person's words in its prompt; `research` moves the old research and perspectives aside (`research-superseded/<n>/`) and redoes them. A note given with `proceed` reaches design.md through `pick_corrections` and `apply_corrections` before the first build. No path sends a plan or design back more than twice automatically. Graphs whose gate declares no detail-file directories as reads skip the finding check with a recorded reason.

**Create's front-end switches (C49, temporary).** Three frozen knobs choose create's (and edit's) front end for an A/B, so every arm runs at the same commit; their defaults are the two-step front above. `plan_step=merged` replaces `synthesize_strategy` and `design` with one `plan` step that writes `strategy.json` and its design (`plan-design.md`, which `route_design` makes `design.md` once the review passes the strategy) in one session from both steps' inputs; the review, the design's checks, the card and the gate read the same files as before, and every send-back that went to either step goes to `plan`. `perspectives=false` skips the strategy director (`route_perspectives`, as design's scoped change does), and the plan weighs the approaches itself. `codespec=true` has a merged plan also write a code spec, `codespec/`: the package drafted file by file, laid out as its root, written before the design and the design from it (with the switch off the plan writes only `codespec/NOTES.md`, saying there is none; no effect with `plan_step=split`). The person sees only the design: the card adds one line, `Code spec: N files, the builder's starting point; not reviewed`, and the files it and the design's `## Changes` do not share (`check_codespec`, no model call, never a send-back). `apply_corrections` corrects the spec with the design until the builder's first attempt (no `commit` fact yet), deleting a spec file it cannot correct with confidence. The builder's first round starts from the spec (copying it in, or for an edit bringing its files into the package with targeted edits) and makes it right; design.md, its corrections and the brief win over it, and every check stays binding. The reviewers are told it is neither a requirement nor evidence, and create's design-blind verifier is told not to read it. Without a spec every one of these prompt parts renders empty, and today's front (`plan_step=split`) reads, writes and is told what it was before; the probe-instruction finder (`steering.design_probe_steps`) looks through the routers, so `design` and `plan` both get it. Routers `route_perspectives`, `route_plan`, `route_design` and `route_redesign` (`refactory_dsh/plan_step.py`) route `proceed` on today's path. Removal: once the A/B decides, keep the winning path, delete the losing nodes, the routers and the three knobs, and connect the edges directly.

Pitfall evidence accepts three forms. A **file:line citation** (`path/to/file.py:42`) names a line in the repository; the gate checks file existence with a skip-not-block policy for shortened paths. An **absence claim** (`absent: <path or glob>`) states that a file or glob pattern does not exist in the worktree; the gate verifies this mechanically and refuses a false claim, naming the path or matches that do exist. A **run-file citation** (`brief.json` or `research/<slug>.md`) names an artifact the run itself produced; the gate checks that the cited file exists in the run directory.

**Delivery:** `_title` and `_body` use the contract, and the description is short (2026-10-26): `## Summary`, `## Changes`, `## Tests`, `## Verification`, `## Follow-ups` and `## Corrections given at approval`, between the markers `<!-- delivery:body -->` and `<!-- /delivery:body -->`. For a contract design, the PR title comes from the H1 heading (never the run name) and the Summary from `## Summary` (the brief when the design has none). "Changes" has one bullet per file in the branch's diff, in the design's words (dm-191, `design_contract.describe_changes`): the text of the `## Changes` bullets that name the file, else its `[changed]` sites' descriptions, else its name; a bullet or site whose file the diff does not change is left out with a run warning, and a bullet that names no file is not listed. "Tests" names the design's `## Tests` ids, then how many of the new tests fail without the change; where that check did not run them and the build step ran them on the base, its count stands in ("New tests on the base: 5 of 96 passed (run by the team's grader)": the `new_tests_on_base` fact, `build_facts.base_tests_line`, taken only when its counts are whole numbers with passed at most total and its runner one of a fixed set). "Verification" is one line for the check (with the test runners' counts, the merge it ran on, and failures the base has too), the build step's one-line summary when it left one (the `build_summary` fact, rendered as plain text: one line, at most 300 characters, markdown and HTML escaped, `build_facts.summary_line`), the approved tests a step put back when any were (the `approved_tests_restored` fact that `team_design/design`'s hold leaves: one sub-bullet each, its line rendered as the summary is, at most ten shown, `build_facts.restored_lines`; a file whose new tests the hold moved to a new file says where, "its 2 new tests moved to tests/test_x_added_r2.py"), and one for the reviews, plus the overwatch's judgment of each correction when the person gave any. For a pre-contract design, the title is extracted from the heading with `Design:` stripped and the run name with its separator stripped; when nothing is left, the brief's first sentence is used as the fallback. The summary is the first prose paragraph after the heading, skipping sub-headings like `## Problem`. No second parser exists: delivery imports and calls `design_contract.parse` once. The PR body recommends no merge method. A later delivery to the same pull request (a refine, a redeliver) replaces only what is between its markers; a description without them is left as it is, and the delivery result says so.

**Overwatch:** the overwatch audit is instructed to enumerate each constraint's and correction's clauses itself, in intent-audit.json: a `clauses` array on each constraint or correction row only (no other row gets one, since nothing reads it), each clause with its own evidence from the diff and a `sites` array naming the exact file:line, test(s) and evidence scope. `audit_problems` refuses a constraint or correction row whose clause list is empty, or a clause with no evidence from the diff. At the post-build gates, `correction_audit_problems` mechanically checks each clause's sites (in-diff, revert-reachability, scope enforcement) and `compute_site_reverts` runs the named test against the reverted site.

A Design run whose reviews pass delivers its branch as a pull request. A run whose work is kept local — because `pr` is off, the plan changed, or GitHub was unreachable — still writes `pull-request.md` and records the title, body-file path, and finishing commands in `delivery.json`, so nothing is left to write by hand: the push and `gh pr create`; for a new project with no repository yet, `gh repo create --source` with its pushes and first pull request; for a repository with no GitHub remote, the local merge. They start with `gh auth login` when gh was not logged in, and the result names the branch the files are on (dm-260). `prepare` decides how before anything is built and writes it to `delivery.md`, which the approval gate reads with the design, so approving one approves the other; the gate's own question says it in one line too, so the approval card names the repository a run would create, and who can see it. It is one of three: a pull request from the run's branch into the target's repository on GitHub, into the branch the run's base came from (the branch `--base` names, or the checkout's upstream, when GitHub has it and it holds the base; otherwise the default branch), so a run on a branch of a stack carries only its own commits; for a new project, a GitHub repository created at delivery, private and under the account gh is logged in to unless the `repo_owner` and `repo_visibility` knobs say otherwise (`--knob` on the command line, or knobs at `wf_open`; the console `design` verb takes neither), whose `main` is the empty first commit and whose first pull request holds all of the code; or no pull request, and why. A run whose gate is answered up front (`--approve gate_strategy=proceed` on the command line, or a verdict given to the console's `design`) prints the plan when it starts, because that gate is not asked again, and keeps to it: if `prepare` then plans otherwise, the work stays local. The `deliver` step runs after `report`, so a run that fails never reaches it, and it does no more than the gate showed: a plan that has changed by then keeps the work local. When the target branch has moved since the run started, delivery merges it into the run's branch with a merge commit before pushing. Conflicts in files the run's generate command produces are resolved by re-running the generate command; a conflict in any other (authored) file causes delivery to stop without pushing — the run loops back to the builder via `delivery_gate`, which resolves the conflict automatically. The merged result is re-checked in the same environment as the attempt's check; if it fails, nothing is pushed and the run stops or loops. A failure the target branch's tip has too is not the run's (`base_check.judge_failures`, the rule every check uses): the merged check passes only when every failure the runner's summary counts is named, each fails on the tip as well -- run in a worktree of the tip prepared as the base is, with its install, generate and setup -- or does not fail again, and no step of the check was skipped behind an earlier failure. Otherwise it fails, and the record says why the failures were not excused. A merged tree identical to one whose full check already passed in this run (a delivery redone with main unmoved) is not checked again: the pull request says the check was reused from that commit. It never force-pushes, pushes to a default branch (other than a new repository's empty `main`), pushes a base commit GitHub does not have (for an existing repository it suggests `--base origin/<default>` instead; for a new project, its base may add nothing to the empty `main`), pushes into an existing repository that has a new project's name, or opens a second pull request for a branch or edits one's title or description. A credential-like `NAME=value` in the brief or the check is hidden from the pull request. It checks that the pull request's head is the reviewed commit, and records the pull request in `delivery.json`, `design.json`, the run's facts (`pull_request`, and `delivery_result` beside the plan's `delivery`) and `refactory projects`. Its commits are the run's attempts, each committed by Refactory, so the pull request recommends a squash merge. Delivery runs as a node command with your own HOME, not the check's. It names github.com over HTTPS with gh's login as its only credential helper (a `url.<base>.insteadOf` of your own still applies, so a rewrite to SSH uses your key), and nothing prompts: a missing credential is a failure, not a wait. Without gh, a login or the network, the run ends with its local branch and says so as a run warning ("GitHub CLI is not logged in" when `gh auth status` finds no login, asked before anything reaches GitHub, and never with an IP address), and says too when the branch already reached GitHub before delivery stopped, so a redo of `deliver` finishes it. A run planned while gh was logged out delivers nothing even after you log in, because its approval covered no pull request: the next run does. `pr=0` (`--no-pr`) keeps the work local by choice.

`refine=<pull request>` (`--refine`), given by URL or `owner/repo#number`, follows up an open pull request from a branch of the same repository: in the clone `refactory projects` knows it from, or the one `target` names. The run starts from the pull request's head in a worktree of its own, with the request as its brief and a steering note naming the pull request; `review_comments=1` (`--review-comments`) adds what its reviewers said, marked as other people's words rather than yours. It goes through the full review, and delivery pushes onto the pull request's branch, after merging the base branch in when it has moved, or not at all if that branch (the PR's own branch) moved since the run started. A delivery interrupted part way is not replayed automatically, like any node whose outcome is unknown; a redo of `deliver` finishes it without a second pull request.

When the target branch has moved since the run started, delivery merges it into the run's branch with a merge commit before pushing. Conflicts in files the run's generate command produces are resolved by re-running the generate command; a conflict in any other (authored) file causes delivery to stop without pushing — the run loops back to the builder via `delivery_gate`, automatically. The builder resolves the conflicts; materialise commits a merge with main's tip as the second parent. On a failed merged check, an abandoned merge, or a crash, nothing is pushed.

With `worktree=0` (`--no-worktree`), a run writes its artifact under `.factory/artifacts/<name>`, from whole files only (an emission it cannot apply goes back to `emit`, as above), and watches its project instead: the directory Refactory runs from, where `.factory/` and `refactory.workers.json` live. `prepare` records the project's commit, branch and uncommitted changes, later steps warn when any of them changes, and `emit` fails if the project changed while it ran. This detects changes; it does not prevent them.

Choose `--permission-mode default` (**Native permission policy** in the GUI) to retain the backend's native policy, which may deny file creation; it does not hide your credentials from the agents ([Safe by default](getting-started.md#safe-by-default-model-written-code-is-kept-from-the-usual-key-locations)). Existing saved runs and profiles preserve their permission settings; historical snapshots without a recorded policy keep the native default. A backend switch resets an inherited backend-specific policy to `skip`. Codex also accepts `never`, `approve-for-me` and its full bypass name. Claude Code also accepts `dontAsk`, `acceptEdits`, `auto`, `plan` and `bypassPermissions`. Unsupported route combinations and permissions fail before launch. External per-call provider overrides remain unsupported. `--effort` is supported for DSH and Claude Code nodes; the Claude Code adapter passes it as the Agent SDK query option. The pinned `@anthropic-ai/claude-agent-sdk` is version 0.3.281 in `pnpm-lock.yaml` (an override in `pnpm-workspace.yaml`: its bundled Claude Code 2.1.281 is new enough for `claude-opus-5-5`, which the API refuses below 2.1.280); its `sdk.d.ts` declares `EffortLevel = 'low' | 'medium' | 'high' | 'xhigh' | 'max'` and `QueryOptions.effort?: EffortLevel`. The accepted values are `low`, `medium`, `high`, `xhigh` and `max`; the adapter rejects other Claude Code effort values before launch. Requested effort is recorded separately from the runtime's observed route/model metadata. To run a different Claude Code (a newer one, or one a model needs), point claude_code workers at it with `--claude-executable`, `REFACTORY_CLAUDE_EXECUTABLE` or `claude_executable` in `refactory.workers.json` ([worker routing](worker-routing.md)); a run is refused at launch when its Claude Code is too old for its model. A Claude Code step waits for its background subagents and tasks before it finishes, with no wall: it ends on inactivity, every streamed message counting as activity (`REFACTORY_MODEL_INACTIVITY_S`). A Claude Code worker always compacts its conversation as it fills, whatever `autoCompactEnabled` says in your own `~/.claude.json` (that setting stays yours, unchanged) and whatever `DISABLE_*COMPACT` switch the launching shell carries; see [worker routing](worker-routing.md).

| Adapter capability | DSH node | Codex node | Claude Code node |
|---|---|---|---|
| Model selection | Yes | Yes | Yes |
| Cancellation/deadline | Owned runtime shutdown | Owned runtime shutdown | Owned runtime shutdown |
| Steering | Next node boundary | Next node boundary | Next node boundary |
| Resume in-flight worker / images / human questions | Not exposed by this one-shot bridge | Unsupported | Unsupported |
| Observed route | DSH model request | Native thread startup and reroute events | Native SDK initialization and observed model list |
| Token reporting | Measured request totals, including nested DSH agents | Measured native thread totals; nested coverage not established | Estimated SDK query totals, including Task workers; excludes helper calls outside that pipeline |

External workers refuse token-limited launches because complete nested accounting is not established. They support elapsed limits. Missing usage stays unavailable, never measured zero. Codex/Claude product sessions are ephemeral: receipts retain their identity for provenance, but never offer resume. A failed or cancelled worker is not automatically replayed. New instructions are delivered at an explicitly chosen node boundary; an already executing external worker cannot receive an in-flight edit. The native panel disables unsupported provider/effort/token controls for external backends and displays these limits. Switching backend clears incompatible inherited values; explicit unsupported overrides still fail validation.

Observe-only patches on the pinned DSH providers emit whitelisted route/usage metadata through Cordis. They do not copy raw protocol traffic, prompts, commands, paths, reasoning or credentials into the parent conversation. The protocol and product lifecycle remain owned by the existing provider bundles. Official integration contracts: [Codex App Server](https://learn.chatgpt.com/docs/app-server), [Codex SDK](https://learn.chatgpt.com/docs/codex-sdk), [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk/overview).

Worker receipts also feed [live activity](live-control.md); saved [profiles](optimization-profiles.md) retain requested routes in their exact launch snapshot. Configuration readiness is not execution evidence. DSH completed the bounded CLI and native GUI task. Codex and Claude Code completed the CLI task with explicit edit permissions and the native GUI task with the new `skip` default. Earlier native-policy failures remain documented as permission controls; see the [validation record](../../docs/archive/refactory-docs/release-validation-20260926.md).

### Where worker sessions are kept

Three kinds of DSH process that refactory starts keep their DSH sessions in their own store in the run directory, not in the shared `$DSH_HOME/sessions` and `$DSH_HOME/storages`:

- every `DshModelClient` completion: walker nodes, spine-dispatched node commands, the optimizer's calls and the CLI's one-off calls; the store is `.refactory/workers/<worker-id>.dsh/` beside the completion's receipt;
- the spine's coordinator (its CEO and in-process subagents), with a model client (`GraphTelemetry`): `.refactory/workers/<worker-id>.dsh/` beside the coordinator receipt;
- the spine's coordinator started without a model client (`run_on_dsh` / `DshEvaluator` with no client): `.refactory/workers/coordinator-<id>.dsh/`, from the patch beside it.

Each store holds `sessions/` (the session log) and `storages/` (DSH's projection cache). Other DSH processes are not covered: the DSH GUI and any `dsh` a person starts keep the shared store, as do profile commands (`dsh plugin`), which store no sessions.

DSH looks a session up by probing every project directory under its root and loads the whole projection cache when it starts, so a shared store made every helper slower and larger with each run the machine had ever done (52k stored sessions: 3.7 GB per helper and billions of failed path lookups in the kernel). A store per process holds only its own sessions. Nothing in refactory reads a worker's DSH session back; the store stays with the run as evidence and goes when the run directory is deleted. A completion without a run directory (the shared scratch directory) deletes its store when it ends. `DSH_HOME` itself is unchanged, so credentials, settings and profiles are the person's, and the run's evaluation context is the same: a run started before this resumes as it was.

`REFACTORY_DSH_SESSIONS=shared`, set where the run starts, keeps the old shared store (for example to open worker sessions in the DSH GUI). The rule for where the choice comes from:

- A model client takes an explicit `dsh_sessions`, else the worker context it inherits (`REFACTORY_WORKER_CONTEXT`), else `REFACTORY_DSH_SESSIONS`, else `run`. Its context records the choice only when it is `shared`.
- The spine's coordinator with a client follows the run's context alone: no field means `run`.
- A node command the spine starts rebuilds its client from the worker spec's context by the first rule, and it sees the launching shell's environment, `REFACTORY_DSH_SESSIONS` included. A `shared` context gives `shared`; a default context (no field) falls back to the variable.
- A coordinator without a client has no context, so it reads `REFACTORY_DSH_SESSIONS` when it starts.
- So a run started with the default and resumed (spine or walker) from a shell that sets `REFACTORY_DSH_SESSIONS=shared` keeps a per-process store for a spine coordinator with a client, while its workers' remaining calls use the shared store. Nothing reads the sessions back, so only where the evidence lands changes. To keep a run on one store, set the variable the same way for its resume as for its start.

## Credentials for nested execution

Create/edit smoke and panel optimization launch further DSH processes. Their environment
is deliberately scrubbed, and the smoke process has a workspace-local `HOME`. Save the
provider key once through **Settings → Models** in the DSH home used by the run:
open the provider row with **Edit**, enter its **API key**, and choose **Apply**. The
product passes that nonsecret home location to nested model processes; keys remain in
DSH's managed store and are resolved by its credential service. Do not copy `.env`
files into generated packages or smoke directories. If an exported key shadows the
reference, the UI reports “Provided by the launch environment (read-only)”; launch
without that override before saving. DSH resolves keys in this order: inherited launch
environment, managed store, invocation-directory `.env`, then DSH-home `.env`. A stored
key overrides both `.env` layers, but not an inherited environment override. The launch
environment is a startup snapshot; changing the launching shell afterward does not
change the running GUI's credential source.

A package's op runs in a child without `DSH_HOME` or `REFACTORY_MODEL_DSH_HOME`
(`sandbox.drop_credentials`). An op that calls the run's model declares it in its code
(`op_model.uses_run_model`) and checks it was handed the run's model context before it
makes its client (`op_model.require_home`). The spine hands every node command that
context (`REFACTORY_WORKER_CONTEXT`); the walker hands it only to an op that declares it.
Its client then calls on the run's DSH home and model choice and keeps its receipts in
the run (`DshModelClient.with_receipts`). A client made in an op that declares nothing
would take the person's default DSH home (`~/.dsh`) instead of the run's, so
`require_home` refuses rather than make one.

`refactory doctor --provider deepseek-official --model deepseek-flash` checks local
credential configuration through the same scrubbed subprocess boundary as smoke. Create
and edit perform this check before research. The check makes no model request: a
configured key is not proof of valid authentication, available quota, or network access.
The later real model smoke remains required. Provider-native authentication without an
API-key reference is reported as `native-auth-unverified`, not as a verified credential.

The local diagnostic uses the installed headless profile's supported file-backed
credential/settings services and adapter schemas. A replaced service or dynamic `!!js`
configuration, an external `DSH_CLI`, or a source-checkout launcher is reported as
`diagnostic-unavailable`: the doctor prints **WARN** and authoring continues with an
explicit unverified-readiness warning. The actual selected runtime performs its normal
checks. Confirmed missing references and malformed known credential/settings configuration
still stop authoring before research. The diagnostic never guesses a credential location.
DSH's normal profile loader may initialize a missing shipped headless profile; the check
makes no model request and does not write credential values. The local managed store is owner-only. On Linux, code
a model wrote runs walled off from it and from your other keys; see
[Safe by default](getting-started.md#safe-by-default-model-written-code-is-kept-from-the-usual-key-locations).

For a DSH source checkout, set `DSH_ROOT` to its root after installing its dependencies.
The source launcher resolves `tsx` and the checkout's TypeScript configuration there;
agent processes still run in their item directories. `DSH_CLI` continues to select an
external executable directly. A custom/source runtime must support the flags supplied
to it. Headless workers need no fork extension for their model: refactory selects it
with an `agent-default-model` row in the worker's `--patch` layer, which an upstream
headless profile reads as is.

## Inspect context before an interactive workflow

The CEO can use the existing `refactory` tool with `action: "runtime"` before `wf_open`. It reads the current session selection and the host-owned DSH home, then uses the same nested credential diagnostic as create/edit. It never asks you to copy credentials into a run or change a configured home. Missing and invalid configuration are reported as such; unsupported diagnostics stay unverified. Current-session reasoning effort is shown separately because credential readiness does not prove nested reasoning selection.

From the terminal, `refactory runtime` reports nested defaults as JSON; `--provider` and `--model` inspect an explicit route without changing settings. There is no current CEO session in that CLI call. The diagnostic does not authenticate or launch a mode. As with doctor, the normal DSH loader may initialize a missing shipped headless profile, but it does not write credentials.

## Completion deadlines and interruption

Worker contexts retain the selected Python environment (`VENV_BIN`, defaulting to
the checkout's `.venv/bin`). Tool commands see the target project's own environment
by default: when a worktree exists, its `.venv/bin` and `node_modules/.bin` lead
`PATH`, matching `worktree.check_environment()`. Refactory's own source is not
placed on `PYTHONPATH`, so a target that is refactory itself is tested from its
worktree, not from the launcher's checkout. Refactory's own nested dispatch
(worker_node, sandboxed validation) and its graph-runtime commands (data loader,
agent delivery, steering) use absolute interpreter paths and do not depend on the
worker's `PATH` or `PYTHONPATH`. An op node's command is the portable `python -m
refactory_dsh.run` (no machine path is baked into a graph), so the graph's command
environment keeps the run's interpreter first on `PATH` to resolve it; an agent's
own `PATH` is replaced by the worktree's when it is dispatched. DSH's normal credential scrub still applies to
child processes. A Design run's check in a worktree uses the worktree's own
environment (`check_environment`), and every role is given `.refactory/in-worktree`,
which switches to the worktree directory and runs with a clean `env -i` environment.

Token- and cost-limited DSH runs require the shipped in-process `spawn` and `fork` provider
composition. An additional named provider with unverified nested telemetry is
refused before a model request. Without a token or cost limit, native descendants may run,
but their observations remain separate from the DSH parent's route: known DSH
tokens stay visible and total usage is explicitly unavailable. A completed DSH
request without valid usage likewise prevents claiming a measured total.

Under a token limit two workers that end before answering are recorded from what ended
them, and the ledger entry says on what basis (`token_basis`). A worker whose DSH failed to
start (`dsh: startup failed: ...`) and whose receipt shows no request counts 0 tokens,
rather than making the run's usage unavailable. A worker that a limit's stop or
refactory's own cancel (Ctrl-C, a fork ending its sibling branches) ended mid-request is
estimated, never measured, since its receipt misses the request in flight: what it measured
plus one request as large as its node's largest, or its node's largest measured worker
when it measured nothing. When no measured worker of its node bounds it, a limit's stop
leaves its usage unavailable, since the run is ending anyway. A cancel then keeps what its
receipt says, as before estimates existed, because a fork ends its sibling branches as
routine work. A measured partial count kept so may be short: the entry is marked
`cancelled, partial only`, and a search report says how many such workers there were.

A `DshModelClient` deadline fails the completion without replaying its prompt: the
agent may already have written files or started tool work.

**Network outages are waited out.** A completion that fails because the network, DNS,
a credential refresh or the local model proxy is down (`model.is_infrastructure_failure`:
`getaddrinfo`, `ENOTFOUND`, `EAI_AGAIN`, `ECONNREFUSED`, `ECONNRESET`, `ETIMEDOUT`,
`ENETUNREACH`, `EHOSTUNREACH`, `socket hang up`, `fetch failed`, `Could not resolve host`,
`Connection error`, a failed OAuth token refresh, or a gateway 502/503/504 as the error
line's own status, `API Error: 503` or `TRANSPORT: 502 Bad Gateway`) is asked again once
the network is back, without using an attempt: the client waits 5 s, doubling to 60 s
between tries, each wait drawn within 20% of that so the calls one outage stopped do not
all ask again at once, for up to 2 hours per call (`NETWORK_WAIT_S`). Only what the CLI
and the worker report decide it (`diagnostic_lines`), never the model's streamed
reasoning or output. The match is conservative: a rate limit (429), an overloaded
provider (529, `overloaded`), any other status the error line reports (a 500, a 401 or
403, even when words like `Connection error` follow it), a refused credential
(`invalid_grant`, `permission denied`, `unauthorized`, an invalid key), an output or
context limit, a refusal and a timed-out session are never outages, and are handled as
below. Two rules keep a request that itself fails from being taken for an outage: a call
whose tries ran 300 s or more before failing 3 times (`NETWORK_SLOW_TRY_S`,
`NETWORK_SLOW_TRIES`: the network carried each long generation; the request then ran past
the proxy's timeout, say) stops waiting and fails; and once a call has waited the whole
bound, an outage met by any later call in the process fails at once
(`NETWORK_GIVEN_UP`), until some call answers or fails for another reason. So the worst
case is one bound's wait per outage, not one per attempt of a retrying caller. On the `claude_code` route a DNS failure is only in the product
adapter's detail (`API Error: getaddrinfo ENOTFOUND oauth2.googleapis.com`), which decides
only for a session without tools. Waits happen where the client may ask again at all: on
the `dsh` backend and, on any backend, for a session without tools (the optimizer's calls,
no-tools agent nodes such as LiveMath's solver); a native session with tools still makes
one attempt. Both runtimes go through this client (the spine's dispatched agent nodes
rebuild it in `worker_node`), so the waits hold on each. A wait ends early, raising the
failure it was waiting out, when it would leave a node's wall under a minute. A person's
stop (`refactory stop`; the outer loop binds its check with
`DshModelClient.with_stop_check`) ends it at the next poll (1 s) with `RunStopped`, as an
optimizer call's retry wait ends: the search ends as a stop, and an item it ends reads as
stopped. A cancelled scope raises `CancelledError` at the next poll, and a spent budget
ends the call at the next try. A call that gives up fails
as a `transport` failure that says it failed on the wire, so an evaluation reads the item
as interrupted, not answered (below and `outer-loop.md`). While waiting, the run log
(stderr) says `waiting for network: <cause>` once a minute; each outage is a
`model_call_waiting_for_network` event, `state: waiting` when it starts and then its end
(`recovered`, `gave_up`, `stopped` or `cancelled`) with `started_at`, `ended_at`,
`waited_s`, the failed tries and their usage, if any reported it (the receipt adds that
usage to the call's total as for a retry). Callers can collect the outages their calls
waited out with `model.observe_network_waits()`; the SkillOpt port puts them on each
attempt's trace line as `network_waits`, and its three attempts per optimizer call
(`trace.ask`) now see only real failures.

Other explicit transport failures retain their bounded retry policy: up to `attempts` completions (3 by
default), with waits between them that double and add up to `retry_window_s` (60 s by
default), so a provider blip of up to about a minute does not fail the node (dm-218). These retries happen on the `dsh` backend and, for a session without tools
(`tool_policy: none`, such as the optimizer's text-only calls and no-tools agent nodes),
on every backend, `claude_code` and `codex` included; a native session with tools makes
one attempt, since replaying it could repeat real work. The count follows each node's
own route, not the run's default, on both runtimes: in a `dsh` run, a node routed to
`claude_code` with tools makes one attempt and the spine gives it one completion's
time limit (1800 + 600 s by default; it used to inherit the run's 3 attempts and
3 x 1800 + 600 s); in a `claude_code` run, a node routed to `dsh` gets 3 attempts and
3 x 1800 + 600 s, as in a `dsh` run (it used to be held to one attempt and 2400 s). Each
retry is recorded as a `model_call_retried` event with its cause, the attempt number and
the discarded attempt's usage, and the worker receipt adds up the usage of every session
under it (`usage` is the total, `session_usage` the last session's own, and
`earlier_sessions` keeps each earlier session's ids and usage; a session that ended before
reporting counts as none). A node with a wall has that one limit on every backend,
`claude_code` and `codex` included: each attempt runs for at most `timeout_s` and never
past the wall, so retries spend what remains of the wall rather than a fresh `timeout_s`
each. When the wait before a retry uses up the wall, no attempt starts: the call fails
with the wire's cause as a `transport` failure, which a node's timeout retry does not rerun.

A worker whose cleanup fails after it answered keeps its answer. The worker bridge exits
0 when the answer is on stdout and only the cleanup failed (for example waiting for the
worker's process scope to empty under load), printing
`dsh: worker teardown failed after its answer: ...`; the client also keeps the answer when
a runtime exits 1 with a teardown failure after a clean CLI exit (`stage: teardown; ...;
exit code: 0` in the worker's own `dsh: worker failed:` line) and the answer on stdout.
Either way it records a `worker_teardown_failed` warning event (for a session with tools
it says the tool processes may still be running, since the cleanup that failed was theirs) and does not ask again, with or without tools: it
used to re-ask a session without tools, discarding a finished answer.

A node's completion is one turn, so it runs without DSH's goal tools (`create_goal`,
`get_goal`, `update_goal`), the `/goal` command and the goal-round driver
(`refactory_dsh/patches/agent-node.yml`); the interactive CEO keeps them. A builder that
opened a goal and completed its turn used to have a goal round start while DSH's one-shot
runner wrapped up: the run then reported no outcome (`reason: null`, exit 1) and the step
ran again. A teardown failure
with no answer, after a nonzero exit, or after the worker stopped without completing, is
not kept and not retried. A completion whose deadline passed and whose runtime then did
not finish shutting down is still a timeout (`CompletionTimeout`, error kind `timeout`):
the shutdown failure is appended to its message and recorded as a
`model_shutdown_unconfirmed` warning event, and a node's retry rule does not rerun it,
since its tools may still be running. Any other
failure the client does not replay is raised as `CompletionFailed`, whose `kind` says what
happened: `output_limit` (`dsh: max-tokens:`, or Claude Code's `category: output-limit`,
which names the tokens spent and the per-response cap), `setup` (a key, model name or prompt
the provider refuses, or a Claude Code worker that is not logged in), `transport` or `worker`. A node's retry rule may answer `worker` as a
`crash`, and `output_limit` only when the node opts in (`architecture.md`). A worker spec or run configuration saved before `retry_window_s` existed
carries `backoff_s`, which keeps its old meaning: the first wait, doubling. On POSIX, a deadline or caller
`KeyboardInterrupt` raised in the thread calling `complete()` sends one SIGTERM
to the selected CLI and allows ten seconds for shutdown. The Python walker's
concurrent fork also owns a cooperative cancellation scope: a main-thread
interrupt stops queued branches and asks active shipped DSH clients to shut down
before propagating that original interruption. Cancelled branches are recorded at
the fork, without merging their facts or acknowledging its join. Each fork binds
an independent client copy; cancellation does not change the original client or
other runs. Completion polling retains one absolute deadline and accumulated
output, and cancellation also stops retry launches and backoff waits. The shipped CLI disposes its context and managed subprocesses,
including ordinary tool jobs launched in separate process groups. A separate CLI
session prevents terminal Ctrl-C from also delivering a second shutdown signal.
Valid work that finishes inside the deadline follows normal CLI disposal.

This is runtime-owned cleanup, not a scan or kill of process names. A runtime that
does not settle within the grace is forced to exit; the error says child cleanup
is unconfirmed and no retry follows. Custom launchers must implement their own
shutdown, and Windows termination does not provide the POSIX graceful signal
path. The local provider's macOS process-group fallback cannot contain arbitrary
descendants that escape its managed range. Python SIGKILL, abrupt parent death,
still need external supervision. Default process-wide SIGTERM now unwinds the owned Python model subprocess before exit.
Arbitrary in-flight Python operations are awaited, not forcibly interrupted;
custom model clients retain caller-thread serial execution and their own cleanup
contract. The client does not undo files written before failure or certify their reuse.

## Project defaults and discovery

[Worker routing](worker-routing.md) documents `refactory.workers.json`, coder-only
selection and precedence. [Live help and docs](discovery.md) provide current-build
read-only discovery in chat and the terminal without source inspection.

### Explicit no-tools agents

Set `tool_policy="none"` on an agent node to disable acting tools. An omitted policy keeps existing defaults; an empty `tools` list alone does not disable them.

The DSH runtime restricts the actual scoped tool registry, guards execution, and refuses a provider request if tools remain exposed. Claude Code receives `tools: []`, `mcpServers: {}`, `settingSources: []`, and `strictMcpConfig: true`. Unsupported routes, including Codex and OpenShell (experimental: not yet measured in our release testing), refuse this policy before calling a model.

Set `tool_policy="refused"` to offer the model Claude Code's own default tools and have
Claude Code refuse them, as `claude -p --permission-mode dontAsk` does (SpreadsheetBench's
solver, matching SkillOpt's harness). Nothing about the tools is changed: Claude Code's
`dontAsk` refuses every call that needs permission (a write, a command that is not
read-only, a read outside its directory) with its usual "Permission to use ... has been
denied" result. What needs none still runs: a read-only command (`pwd`, `ls`, `sleep`),
Read in its directory, ToolSearch, a subagent under the same rules, a write to the memory
folder Claude Code's prompt names. The session works in a fresh empty directory, also its
one added directory, and loads no settings, CLAUDE.md or MCP servers, whatever the route's
`setting_sources` say (project ones would also be found in the folders above it, such as a
shared `/tmp`); the record's `setting_sources_ignored` says what the route asked for. Its
directory, and Claude Code's project, temporary and session-env folders for it, are
removed when it ends. It needs the `claude_code` backend with permission mode `dontAsk`;
anything else is refused before calling a model. The worker record shows
`enforced_tool_policy: "refused"`, the `tools_offered` and the `working_directory`.

A mode may pin the Claude Code version a step runs (`Mode.claude_code_versions`), as a
reproduction of another harness does: `refactory optimize`, `refactory run`, the
console's open, design, create and edit refuse, before the run directory exists, a run
whose Claude Code for that step reports any other version (a suffixed build included).

A no-tools or refused node declares exactly one reply output. The runtime supplies declared input file contents, omits the file-writing execution contract, and saves the raw reply to that output. Checks, retries, steering, and separate system and user channels continue to apply. Receipts distinguish configured policy from observed provider requests. Search candidates cannot grant tools forbidden by the original seed, including after resume or deletion and re-addition of a node.
