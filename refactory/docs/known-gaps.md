# Known gaps

This release is stable for what the README shows: design, create, the outer loop
on single modes, and contract cards. The gaps below are known. Each says what to
do in the meantime.

## Safety

- **macOS's wall is Seatbelt, which differs from Linux's in a few places.** On
  both platforms code a model wrote (a package create or edit built) and agents'
  shell commands run walled off from your keys
  ([Safe by default](getting-started.md#safe-by-default-model-written-code-is-kept-from-the-usual-key-locations)):
  on Linux with bubblewrap or Landlock, on macOS with Seatbelt (`sandbox-exec`).
  On macOS the same key locations are refused (an error, where Linux shows an
  empty folder), and so are your keychain files (`~/Library/Keychains`);
  credential variables are dropped; unix sockets outside the run (a running
  ssh-agent, Docker's socket) cannot be reached; and the network is off unless
  the package declares it. What differs:
  - *Temporary files.* A built mode's agents and a built package's code get a
    temporary folder of their own and cannot write the shared `/tmp`: package code
    a fresh one for each process, an agent the run's own, kept between its
    commands. On macOS they cannot write your account's temporary folder
    (`/var/folders/.../T`) either, where other programs keep what they later read
    or run. macOS's own `mktemp` makes what it is given no template for there,
    whatever `TMPDIR` says, so the wall puts a `mktemp` of its own first on their
    `PATH` that makes it in `TMPDIR`; a program that calls `/usr/bin/mktemp` by its
    path without a template, or asks macOS for that folder itself, is refused with
    "Operation not permitted". The agents of create, design and
    edit (hand-written modes) keep the shared `/tmp` and DSH's temporary folder
    writable, as DSH's own sandbox lets them, with their keys still covered; their
    `TMPDIR` names a folder of their own inside DSH's, kept between commands, where
    their own unix sockets go, and every other unix socket (another program's in the
    shared temporary folders, ssh-agent's, Docker's) is closed to them. On Linux they
    get a `/tmp` of their own. Files in the shared `/tmp` stay readable on macOS.
  - *The keychain service.* Seatbelt refuses the keychain files, but not macOS's
    keychain service, which secure web connections need: an item your unlocked
    login keychain hands out without asking can still be read through it.
  - *Other processes.* macOS has no process isolation like Linux's: a walled-off
    command still sees that other processes exist, but not their arguments or
    environment, and cannot signal them. What it leaves running in its process
    group is stopped with it (asked to stop, then killed two seconds later if it
    has not), and a stop of the command (DSH's, or refactory's) reaches the whole
    group; a process that starts a session of its own can outlive it, still inside
    the same wall.
  - *Inside another sandbox.* Seatbelt cannot be applied inside another sandbox
    (another tool's, or a CI's). There refactory refuses to run model-written code,
    says why, and names the `REFACTORY_WORKSPACE_SANDBOX=unconfined` opt-out, as it
    does on a Linux machine without bubblewrap.
  - *Network off.* On macOS a walled-off command without `NETWORK = True` or
    `--network` has no loopback either: a test that starts a server on `localhost`
    and connects to it fails there with "Operation not permitted". On Linux such a
    command has a loopback of its own (a network namespace, `--unshare-net`), so the
    same test passes.
  - *Network on.* With `NETWORK = True` or `--network` the host's loopback stays
    closed (`127.0.0.1` and `::1`: Seatbelt names only `localhost`, so each address
    family is denied by its own rule), but a service on your machine that listens on
    every address is reachable at your machine's own network address, or at another
    loopback address (`127.0.0.2`), as from your local network.
  - *Terminals.* A walled-off command cannot open a new pseudo-terminal on macOS
    (`os.openpty`, `pexpect`, `script`): Seatbelt refuses the write to `/dev/ptmx`, as
    DSH's own Seatbelt profile does for an agent working in a workspace, and allowing
    it would let the command write to every terminal of yours too. On Linux bubblewrap
    gives the command terminal devices of its own, so such a test passes there.
  - *Programs macOS starts for a command.* A walled-off command cannot submit a
    launchd job (`launchctl submit`), open anything through LaunchServices (`open`,
    whose `lsopen` check alone does not hold `open -R`, so LaunchServices' and Apple
    events' own services are closed to it by name) or send an Apple event (`osascript`
    telling another app), each of which would run a program outside the wall. Other
    services macOS runs on request stay reachable over their own channels (mach ports,
    which the socket rule does not cover); one that reads or runs what a command hands
    it does so with your access.
  - *Other names for a key.* A key is refused by its name, where it leads, its name
    in any case of its (ASCII) letters and its path through
    `/System/Volumes/Data`, and a command cannot hard-link it. A hard link to a key
    that already exists elsewhere on your disk, made before the run, is not
    covered.
  - *Denials in agents' output.* A file effect Seatbelt denies says "Operation not
    permitted". DSH marks such a failure as the sandbox's (`[sandbox: file access
    denied ...]`, "do not retry another way") through refactory's patch of its
    sandbox provider, as it marks bubblewrap's and Landlock's on Linux.
  *Meanwhile:* keep the keychain items you would not hand a model's code behind a
  prompt, and run refactory outside other sandboxes.
- **`--permission-mode default` drops the agents' key cover.** Refactory's wall
  around create, design and edit agents' shell commands on Linux and macOS applies
  only in the standard mode (`skip`, the default, on DSH). With
  `--permission-mode default` the agents do not get it and can read the listed
  key locations. *Meanwhile:* use `default` only in an environment that holds no
  secrets.
- **Optimizing, adopting and resuming run a model-built package's code in your
  own process.** Three commands load a package that create or edit built in
  refactory's own process, with your access and without the wall:
  `refactory optimize` (its search loop), `refactory adopt` (when it writes the
  winner back as code), and resuming an optimize run. The package's module code
  and its mode's `build()` run there. The steps a search runs are still walled
  off. *Meanwhile:* read a model-built package's `__init__.py` and `mode.py`
  before you optimize it, adopt its winner, or resume its search.
- **The wall hides a fixed list of key locations, not every key.** It covers the
  model tools' keys and settings, `~/.ssh`, cloud and container tools, git and
  package-registry logins, key-like files directly in your home, and a `.env` one
  folder below your home ([the full list](getting-started.md#safe-by-default-model-written-code-is-kept-from-the-usual-key-locations)).
  Shell startup files and history, a project's `.env` deeper than that, and tools
  not on the list stay readable to model-written code. *Meanwhile:* keep keys in
  the listed places, not in a project's `.env` or your shell startup files.
- **A built package's own `SECRETS` and `NETWORK` are honoured without asking.**
  A package can declare `SECRETS = ("SOME_KEY",)` and `NETWORK = True` in its
  `__init__.py`. When it runs, refactory gives it those variables from your
  environment, if they are set, and lets its code and its agents' commands reach the network.
  Nothing asks you first; the model providers' and cloud tools' own variable
  names are refused. *Meanwhile:* before you run a package create built, open its
  `__init__.py` and check what `SECRETS` and `NETWORK` say; remove what it should
  not have.
- **A package you add or import runs with your full access.** `refactory package
  add` and `refactory package import` of a package refactory didn't create (someone
  else's code) run it like any code you install, without the wall. Packages
  create or edit built, and their drafts, stay behind the wall. *Meanwhile:* read
  someone else's package before you add it.
- **Landlock alone is a weaker wall.** Without bubblewrap, refactory uses
  Landlock. Where user namespaces are also off, Landlock alone can't turn the
  network off, and it can't block unix sockets, so a running ssh-agent stays
  usable to the package's code and agents' commands. Agents' commands can also
  read files under `/tmp`, including a key file kept there. The listed key files
  elsewhere and credential variables are still hidden. And walled-off code can't read a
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
- **A model-built package's step can read or write other runs' files and platform
  source.** It can write into other runs' working copies (their git worktrees), not
  only its own run folder, and can read other runs' files and refactory's own
  platform source. A fix follows this release.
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

## Team design

`team_design/design` has a team of agents build a design run's first attempt
([the guide](ceo-guide.md); how it works:
[architecture](architecture.md#the-exceptions-this-package-needs)).

- **Its speed is unmeasured.** Swarm Refactory's 3.6× speed-up was measured on its own
  loop; here the team builds only the first attempt, and research, design, review and
  every later attempt stay serial. An acceptance run of a small change took about 15
  minutes, against about 6 for a plain design run of another small brief.
  *Meanwhile:* use it when the design leaves the how open, with `team_agents` above 1.
- **No dollar cap.** Design takes no `max_cost_usd`, so neither does the team.
  *Meanwhile:* bound it with `team_builds`, `team_time_s`, `--max-tokens` and
  `--max-elapsed-s`. `--max-tokens` counts every token: input, output, cache writes and
  cache reads. In acceptance runs (Sonnet 5.5 on Vertex, December 2026) a team design run
  cost about $0.40 to $1.70 per million tokens counted that way, most of them $1.10 to
  $1.70, so to keep under a dollar amount, divide it by about $1.70 per million.
- **When the tests cannot grade the builds, a judge does, and it is a weaker signal.** A
  test command that cannot grade anything on the starting project (it runs no test, the
  shell cannot find it, it runs over its time; approved tests it does not run in the
  sandbox), approved tests whose ids cannot be named, a declared dependency not installed
  where the tests run, or a starting project that already passes every test with no
  rubric: the pairwise judge then compares the builds, each shown as its change, on the
  rubric or on the brief, a model's opinion rather than a run. The first build to finish
  is kept unless the judge prefers a later one. A check command that counts no tests
  (`test -s index.html`, say) tells builds only pass from fail; the judge ranks those
  that pass. When no build beats the starting
  project's tests, the best attempt goes on to design's checks and reviews; with no judge
  (tests, no rubric) a tie among such builds keeps the earliest. *Meanwhile:* approve
  tests the brief's change must pass under `team/tests/`, or a rubric; the strategy
  gate's card says before you approve how builds will be compared.
- **Approved tests whose ids only their run makes leave the builds to the judge.** The
  tests of an approved module the seed cannot import are read from its file, so these
  cannot be named before any build, and the judge compares the builds instead of the
  tests: a parametrizing decorator, fixture `params`, a `pytest_generate_tests`
  hook, a `subTest` under pytest, a `load_tests` function, a test defined under an `if`
  or a loop or made by an assignment, or a test class deriving from a class another file
  defines. The reading follows pytest's default naming, not a `python_functions` or
  `python_classes` setting. *Meanwhile:* write approved tests as plain test functions or
  methods.
- **Only unittest and pytest are scored test by test.** Every candidate is scored on one
  fixed set of tests, named from the seed's report before any build. Another runner is
  scored by its output's final summary (vitest, jest, node's test runner, cargo), with no
  test ids to hold a build to, and a runner whose summary is none of these (`go test`,
  say) by its exit status alone. A summary is counted over the seed's count, each test
  beyond it taken off the passed ones, so tests a build adds cannot raise its score, and
  a build's own new test that fails lowers it. *Meanwhile:* prefer a pytest or unittest
  command.
- **A missing dependency no file declares wastes builds.** A seed whose tests fail because
  a module they import is not installed has the judge compare the builds when the
  repository's dependency files name it (`requirements*.txt`, `pyproject.toml`, `setup.cfg`, `setup.py`,
  `Pipfile`, `environment.yml`). When none does, the module may be one the change is to
  write, so the tests grade the builds and the team spends `IDLE_BUILDS` builds that
  cannot do better. *Meanwhile:* run the test command once on the seed and install what it lacks
  before you start.
- **A test module that fails to load counts as one failed test.** A test module of the
  seed's own that fails to load on the seed counts as one failed test, and a build that
  makes it load is refused for running tests outside the set; a test the seed's run skips
  counts for no candidate, an approved one included. *Meanwhile:* check that the seed's
  own tests load before you start.
- **A grading is not proof against monkeypatching.** The op's test runner binds what
  writes the report before any of the repository's code, so a module of the candidate's
  cannot stand in for it, but code under test can still change the runner's objects as
  it runs. The judge does not stand against it either: it only orders builds whose test
  scores tie. *Meanwhile:* design's own check of the emitted attempt and its reviews
  still run.
- **New tests a later round writes into an approved test file are not always
  delivered.** An approved test file is put back as approved after every later attempt.
  The round's new tests (names the approved file does not have) move to a new file beside
  it only for Python, and for JavaScript that imports `node:test`; only when the new file
  passes on its own and leaves every approved test's result as it was when run with the
  approved files (checked by running, not proven); and only when the approved file's name
  has the prefix or suffix a runner's default pattern finds (`test_*.py`, `*_test.py`,
  `*.test.mjs`, ...). Otherwise, as with repeated node test titles, a statement holding
  approved and new tests together, a test title that is not a plain string, or another
  runner (jest, vitest, mocha), the tests stay saved in the run only
  (`team/restored/<round>/`), and the pull request says why. A Python runner is run on the
  files by name, so one set up to collect other names than its defaults may not run the
  new file, and a Python test defined inside an `if` block or a function is not looked at. *Meanwhile:* the builder is told to put new tests in new files; copy a
  saved test into one yourself when the pull request names it.
- **A resumed run with a raised budget still ends on its old stop.** *Meanwhile:* start a
  new run.
- **What git does as it reads a build back still happens.** A build's clone is read back
  by git, through the op's own copy of its git dir, as core reads every clone after a
  session (`clone_git`, #1090), without the run's generated files or skip list. The stock
  git-lfs filter core carries from the person's own git config (`clone_git.carried`) runs
  when a `.gitattributes` the session left names it; the stashes the session left are
  listed with its own objects borrowed, so an alternates file it wrote there is followed;
  and a very large stash log can stall the read-back. A clone itself holds its own
  objects, fetched from the store at depth 1, with no alternates.

## Outer loop

- **Results depend on the model.** How much a search improves a harness depends
  on the model that proposes the changes. Models with smaller output limits score
  lower on changes that rewrite a whole program.
  *Meanwhile:* use a model with a large output limit for program-rewriting
  searches, and compare runs on the same model.
- **The team strategy's speed is unmeasured.** `--strategy team` defaults to 4 agents,
  the team Swarm Refactory's study measured on its own loop (no quality difference
  detected, about 3.6× faster); this port's speed and quality are unmeasured.
  *Meanwhile:* compare its run time and score with a default search on the same mode and
  budget before relying on it.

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
- **DSH, the agent harness refactory runs on, has no stable release yet.** This
  release pins its newest version, 0.2.2-rc.5, and will move to a stable one
  when it ships.
