# Known gaps

This release is stable for what the README shows: design, create, the outer loop
on single modes, and contract cards. The gaps below are known. Each says what to
do in the meantime.

## Safety

- **macOS has no credential shield yet.** On Linux, code a model wrote (a package
  create or edit built) and agents' shell commands run walled off from your keys
  ([Safe by default](getting-started.md#safe-by-default-model-written-code-cant-read-your-keys)).
  On macOS, credential variables are dropped from their environment, but key
  files on disk (`~/.ssh`, `~/.aws`, a `.env`, ...) are not hidden from them.
  *Meanwhile:* run model-built packages on Linux, or on macOS only when you have
  read their code.
- **Optimizing, adopting and resuming run a model-built package's code in your
  own process.** Three commands load a package that create or edit built in
  refactory's own process, with your access and without the wall:
  `refactory optimize` (its search loop), `refactory adopt` (when it writes the
  winner back as code), and resuming an optimize run. The package's module code
  and its mode's `build()` run there. The steps a search runs are still walled
  off. *Meanwhile:* read a model-built package's `__init__.py` and `mode.py`
  before you optimize it, adopt its winner, or resume its search.
- **Landlock alone is a weaker wall.** Without bubblewrap, refactory uses
  Landlock. Where user namespaces are also off, Landlock alone can't turn the
  network off, and it can't block unix sockets, so a running ssh-agent stays
  usable to the package's code and agents' commands. Agents' commands can also
  read files under `/tmp`, including a key file kept there. Key files elsewhere
  and credential variables are still hidden. And walled-off code can't read a
  project that sits beside your home folder (for example `/home/projects`)
  rather than inside it. *Meanwhile:* keep projects under your home folder, or
  install bubblewrap (`apt install bubblewrap` or `dnf install bubblewrap`).
- **Create's builder checks its package with less protection.** When create's
  builder runs its own package check from its shell, the package is loaded
  there with your key files hidden and credential variables dropped, but its
  writes and network are only what the agent's own sandbox allows. Create's
  checks after the build use the full wall. *Meanwhile:* nothing to do; the
  full wall applies to every run of the finished package.
- **A built package's agents get the run's model key.** The agents in a package
  create built need the run's own model key to call the model, so it is passed to
  them, and their shell commands can read it. Your other keys are still hidden.
  *Meanwhile:* use a model key you can rotate, with a spending limit.
- **A custom provider's key must be a variable.** In `refactory.workers.json`,
  `apiKeyEnv` must be the name of an environment variable, such as
  `MYPROVIDER_KEY`. A stored-key reference such as `@scope/name` is refused.
  *Meanwhile:* export the key under a plain variable name.
- **A model-built package's step can write into other runs' working copies**
  (their git worktrees), not only its own run folder. A fix follows this release.
  *Meanwhile:* don't run a package you have not read while another run you care
  about is in progress.
- **Pre-0.6.0 packages with SECRETS or NETWORK have no approval hash.** A
  package created before the design document carried an `access` field
  (arriving with the rc7 design-doc branch) has no `secrets_approval` in its
  `.origin.json`. Running it is refused until you pass `--allow-secret NAME`
  or `--network`. *Meanwhile:* pass the flag on the first run, or re-create
  the package.

## Create, design and edit

- **Edit mode is a preview.** Revising a package with `refactory edit` (or
  `--mode edit`) works and checks that the change did not make things worse, but
  it has not been measured against the bar create meets. *Meanwhile:* read the
  diff and the scores in `.origin.json` before you keep a revision.
- **Create's claim check can be passed by a check that proves nothing.** When the
  tool you ask create for starts from a claim (a bug report, a defect), create
  checks that the tool confirms the claim before it changes anything. In some
  cases a constant script (one that always reports the same result) passes that
  check. The independent guard is held-out grading on items the builder never
  saw. *Meanwhile:* give create a task with held-out items (`--task`), and trust
  the held-out score over the claim check.
- **Design is slower than its target on large changes.** A large multi-file
  change can take well over an hour. *Meanwhile:* watch with
  `refactory status --follow`, and split very large briefs.

## Outer loop

- **Results depend on the model.** How much a search improves a harness depends
  on the model that proposes the changes. Models with smaller output limits score
  lower on changes that rewrite a whole program.
  *Meanwhile:* use a model with a large output limit for program-rewriting
  searches, and compare runs on the same model.

## Chains and contracts

- **Chains are a preview.** See [Chains](chains.md#limits-in-this-release). The
  outer loop, `refactory edit`, `refactory adopt` and `refactory graph-op` refuse
  a chain. *Meanwhile:* improve one stage's own mode, then run the chain again.
- **Chains don't wire themselves.** You write each `wire=`. Create cannot build
  "the next stage after" an existing mode yet.
- **No breaking-change warnings.** Changing a stage does not warn the chains that
  use it, and no command labels a change as compatible or breaking.
  *Meanwhile:* compare the stage's [contract card](contracts.md) before and after.
- **Contracts are recorded, not enforced.** The card says what a mode declares.
  A step that reads or writes something it did not declare is not stopped.
  Schemas beyond a file's format, settings and gates are not on the card yet.

## Platform

- **macOS and other models** are supported but have not had the same full README
  run this release did on Linux.
- **The Python import path will be renamed** from `refactory_dsh` to `refactory`
  in a later release. The current path will keep working.
