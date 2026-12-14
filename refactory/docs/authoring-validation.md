# Authoring validation and intent audits

Create and Edit run design mode's build loop (`build_loop.wire_build_loop`) after
the person approves their design document (`design.md`, after design's claims check for an
edit and design's design review; the card is design's, with the strategy review's status
and advisories on it): the same nodes and ops, with a package's
acceptance check (`acceptance` `package`, `package_check`) in place of design's test
command. The builder writes the package in a clone of the run's own scratch
repository (`package_delivery`: its base commit is the package an edit revises, or
nothing), so every attempt is a commit. The builder runs `refactory-self-check` before
it stops (the import probe and the structural check; it never runs the mode or calls a
model); the run's self-check is then the whole
package check on a view of the attempt's commit, before any review: the structure, then
the smoke on the brief's samples, the empty-input run and the package's adversarial cases
at once, waiting for the slowest. Nothing is registered while the run works, and a mode
that fails on its samples, reports success on one of its cases, or scores so that a case
cannot tell success from failure goes back to the builder as a fix-up (an inconclusive
case is a warning). The check beside the reviews checks the structure again and reuses
the self-check's runs and verdicts when the commit and everything they depend on are
unchanged; a case the self-check did not judge runs there. The QA judge and the Overwatch decide, and only the
reviewed commit is installed in `.factory/packages/<name>`, which the approval card
names. Create's design is written to design's light template (`## Summary`, `## Changes`,
`## Tests`; `design_contract.PACKAGE_WORDING` says them of a package's files and checks),
which the loop's correction step, QA synthesis and restore guard read. Refactory's own
review rules (its walker and spine runtimes, its CI time budget) stay design's. Completion
requires successful validation and current review.

```mermaid
flowchart TD
  A[Brief, research, strategy, approved design.md] --> P[pick_corrections]
  P --> B[Builder in its workspace, refactory-self-check]
  B --> C[Materialise: the attempt's commit]
  C --> S{Self-check: structure, then smoke, empty input and cases at once}
  S -->|fails, a fix-up| P
  S -->|passes| G[Package check beside code review and adversarial QA; same commit: reuses the smoke and the cases]
  G --> H{gate_check: check, input left as it was}
  H -->|send back, within bound| P
  H --> I[QA judge, then Overwatch]
  I -->|redo, within fix_rounds| P
  I -->|pass| K[Report: create.json]
  K --> L{Install: package unchanged since prepare?}
  L -->|yes| M[Installed]
  L -->|conflict or draft| X[Halt; the work is kept on the run's branch]
```

## Runtime receipts and repair

The package check (`package_check.check`) executes `smoke` once for each package
attempt, on a project view of its commit (`<run>/accept/<attempt>`). Agent modes
receive a model for that execution; they no longer make a preliminary incomplete
keyless run. `smoke.json` records mode, sample inputs, run directory, status, score
when measured, stdout/stderr, elapsed time and failure information. Distinct smoke
directories preserve the outputs of earlier attempts. `revision.json` separately
records comparison/provenance. Design retains its command and actual output.

After the smoke passes, the check runs the mode once more with its input empty
(`refactory_dsh.empty_input`). Only declared input is emptied: a knob named in the
brief's inputs (`--input`) points at an empty folder or file when its sample or
default names one, and is the empty string otherwise; a data node reading a
`source_path` reads an empty source of its format. Other knobs keep their values,
so an output folder or a settings file given with `--sample` is never emptied, and
a path the graph writes is left alone. The check then judges the run:

- it stopped with its own error (a non-zero exit): pass;
- it exited 0: a repairable finding, sent back to the builder, whatever it wrote
  or reported. That includes empty files, a "no input" report, and a result that
  lives only in facts and the score: no rule can tell an honest status from a
  fabricated one, so a mode with no input must stop with an error naming what is
  missing.

The check is inconclusive when the run timed out, the model was unavailable, the
mode could not be described, or an undeclared knob defaults to an existing path
that looks like input (then the mode is not run, since it would still read that
data). Only a file or folder under the project or the home folder looks like
input; a system location (`/usr`, `/bin`, `/opt`, `/Library`, `/System`), an
executable, a scratch location (`/tmp`, the system temp folder), the run folder
and a path the graph writes do not. A relative
default is resolved against the project on both runtimes. It is not
applicable when the mode declares no input. Both are run warnings and appear in
`create.json`'s `warnings`. Describing the mode and the run share one smoke's wall clock (`smoke_wall_s`), and the run uses the canonical smoke's sample, so it never runs a val or test item.
`empty-input.json` holds the receipt, and `create.json` carries it beside a
`readme` entry. A new package must carry a `README.md` with sections covering
what it does, how to run it, its outputs and its limits (C13); an edit of an
existing package only warns when these are missing. The title heading counts as
"what it does" only when body text appears under it before the next heading.
"Scope", "constraints" and "non-goals" count toward limits; "writes" and
"written" count toward outputs ("file" alone does not, to avoid matching
"Input files"; "Files written" counts via "written").
"Running", "Running the mode" and "Quickstart" count as how-to-run. Code
blocks (triple-backtick and tilde fences) are stripped before the heading search.

Every agent node must cap its output tokens (C17): either via `route.max_completion_tokens`
or via a frozen field binding to `route.max_completion_tokens`. A binding to an
unfrozen knob, a cap of 0, or a binding whose knob is not in the node's `knobs` tuple
are errors on new creates and warnings on edits (via `target_guard.warn`).

In create and edit the smoke
runs on the brief's samples: the plan lists, for each input, the sample the brief names
(`samples` in the strategy), and a sample is kept only if the brief names it whole (not
as part of a longer path or word). The person's `--sample` values win over them. The
builder is told the samples and not to make them knob defaults.

The smoke runs on **copies** of the person's input files (C18): declared inputs are
resolved via the describe payload, copied per attempt into `<attempt>/input-copies/`,
and the knob overrides point the smoke at the copies. So is a folder an undeclared knob
defaults to, when it could be the person's input: under the project or the home
folder, not the project or home folder itself, not a system, scratch, run or cache
location, not a path the graph writes, not the person's own `--sample`, and at most
5000 files and 200 MB (a bigger one is warned about and left unprotected). Files an
undeclared knob defaults to are left alone, so a settings file keeps its neighbours. Each copy lives under a prefixed
directory: `knob-<name>` for knob inputs, `data-<name>` for data-node `source_path`
inputs; data-node copies carry the `source_format` from the describe payload.
Directory inputs are copied recursively (symlinks followed); file inputs are copied
into their prefixed directory. `.factory` and, when an input holds it, the run folder are
excluded from both copies and baseline hashing (an input inside the run folder is copied
and hashed whole), so the smoke's own output never appears as an input change
(a folder link from elsewhere in the input into one of them is followed: its files are
input too). `.git` is copied, so a repository input stays a repository (history,
branch, uncommitted changes), but it is not hashed, because git rewrites its own files
(the index, on any `git status`). Left out of the copy, because git in the copy would
reach the person's files through them: `.git/worktrees` (the person's linked
worktrees), `core.worktree` in the copied config, `.git/*.lock`, and a `.git` file
that points outside the input. When the input itself is a linked worktree, its copy
gets a repository of its own at the same branch and commit, with no remote (staged
changes show as unstaged); a nested outside-pointing `.git` file leaves that subfolder
without one. Copies are made writable, so a read-only input still gives the mode a
copy it can write (`input_guard.copy_folder`, which `repo_change` also uses to snapshot
a plain-folder target). Create's builder guidance (`create_ops.API`) tells a built mode
never to run `git init`, `chmod` or a commit in a target or input folder, since
`repo_change` accepts a plain folder as it is; this is guidance to the builder, which the
smoke's input check (above) and the target guard enforce only where they watch. The baseline is written once per run (at
`<ctx.workdir>/input-baseline.json`), not per attempt, and each check compares content
with it: a file restored or re-saved unchanged is not a change, while a new write over
damage already found is (records carry the write time). The baseline stores both the
resolved inputs and their hashes, so `check(run_dir)` can verify without being passed
the input list. Any change raises `InputChanged`, which is a repairable finding
routed to the builder by the package check. On the build loop each guarded run takes
its own baseline just before it starts (`input_guard.window_baseline`, in
`<run>/accept/<attempt>.guard/`), so a reviewer's write made before the smoke starts is
not blamed on the smoke (one made while it runs is, once). The review round has its own
window, opened before the reviews start and checked at `gate_check`, and the steps after
it (the correction audit and the overwatch) another, checked at
`gate_judges` (`package_check.window_damage`); each covers the inputs the smoke covers
(declared inputs by sample or default, input-like folders an undeclared knob defaults to,
data-node sources). A step that ran the package on the person's input and found it
writes there sends the build back, and a write repeated after a send-back stops the run.
Once the package is installed, or the run halts with its work kept, the run's worktree is
removed; its branch and commits stay in the run's `package-repo`.

The copies are checked too (C33): a mode that writes into the input it is handed would
write into the person's folder in real use, whatever its run on a copy shows. The
smoke records the copies (`input_guard.snapshot_copies`) just before the run and
compares them after it; so does each adversarial case. Anything added, changed or
removed, a permission change included, is a repairable finding (`InputCopyChanged`)
that names each path in the copies, such as `added: knob-repo/.git (a repository was
created)`. Unlike the baseline, the record covers `.git`: its presence, so a `git init`
shows, and its state (`HEAD`, `config`, `packed-refs`, `refs/`), so a commit or a new
branch shows; not the index or the objects, which a read-only `git status` or `git log`
rewrites. The caches a read-only run leaves (`__pycache__`, `*.pyc`, `.pytest_cache`,
`.mypy_cache`, `.ruff_cache`, as running a test suite in the copy writes) are left out.

After the smoke and the empty-input run pass, the package check runs the package's
**adversarial cases** (`refactory_dsh.adversarial`, C33): one or two cases built to tempt
a false success, which the builder declares in `adversarial_samples.json` at the
package root:

```json
[{"name": "a generated check that crashes",
  "why": "a check that errors must be reported as a failed generation, not as a detected defect",
  "knobs": {"repo": "./fixtures/crashing-check"},
  "expect": "fail"}]
```

`knobs` are knob values over the brief's samples; a value starting `./` names a fixture
inside the package. `expect` is `fail` (the run must stop with an error) or `no_success`
(it stops with an error, or finishes with a score of 0 or below; a run with no score, or
of a mode whose smoke scored 0 or below, cannot say so by its score, so finishing counts
as success). An optional `mode` names the mode to run; the smoke's is the default.

The cases run at once, each on one item and within `adversarial.TIMEOUT_S` (300 s of no
output, or the smoke's limit when shorter), beside the smoke and the empty-input run
rather than after them; they are judged against the smoke's score once both are done.
Each runs on copies, a fixture included (copied as an input is, declared input or not,
so a write into it is a write into the copy); one input-guard window
(`<attempt>.guard/adversarial`) covers the person's inputs the smoke covers, checked once
the cases are done, and each case's copies are checked after it. The mode's own failure
on a case is a pass whatever its message says (a `ModuleNotFoundError` from the check it
ran, "timed out" from a step of its own); a case the platform stopped or could not run
(the case's time limit, no model, no budget, a killed run) is inconclusive, a run
warning. A case the mode reports as a success is a repairable finding that quotes the
case's `why`. The receipt is `adversarial.json`. The structural check validates the
declaration without running it (1-2 cases, each with a `name`, a `why`, string knob
values the mode declares, a known `expect`, and `./` paths that exist inside the package
and are not empty, since the empty-input run covers empty input) and requires it of a
new package; an edit's package is held to it only when it has one.

Beside the reviews run the **platform's own cases** (`refactory_dsh.platform_cases`, C58
v1), which no builder writes or sees: code makes them from the brief's sample, with no
model. They are **advice** in v1, never a fix-up or a send-back: a hard check must never
refuse a correct tool, so each family stays advisory until its true and false findings
are measured. A finding is recorded, warned of, and shown to the judges in
`reviews/qa-synthesized.md`. **crash**: every module of each input folder (not its
tests) raises on import; a mode that ran that code (a module was imported, or the error
reached the run) and still reports the clean run's success is a finding; stopping with
an error, scoring 0 or below, or recording its claim `not_reproducible` is not (C56's
`unchecked` is not counted until C56 lands), and a clean run that scored 0 or nothing
makes the case inconclusive. **noisy baseline**: an unrelated failing test is added
beside the input's tests; removing it or changing what it tests (a header or a reformat
around it is fine) is a finding, and so is reporting success where the clean run
reported none (a detector
that counts any failing test as caught: clean 0.0, noisy 1.0). **already holds**: the
smoke's own change (`result/changes.patch`) is applied to a copy of the input and the
mode runs again; it must change nothing more (whitespace aside, and rewriting only lines
its first change wrote, such as a timestamp, is no change) and, for a claim-driven tool
(C56), report `not_reproducible`. **noisy, already holds**: the same with the unrelated
failing test. **Crash and noisy baseline apply only to Python inputs**: a folder with no
`.py` module or test is recorded as not applicable, in those words (a non-Python version
is a follow-up). A change of tests only, or none, leaves the already-holds pair not
applicable. A package may declare that a family does not fit its tool, in
`platform_cases_not_applicable.json` at its root (`{"<family>": "<why>"}`); the family
is not run and the reason is shown to the reviewers, who judge it. Because this
module's source is readable by any builder, nothing a tool could match is fixed: each
run draws the injected error's type and text, the marker's path, and the unrelated
test's file name, function name and failing assertion. The first two start at once;
the already-holds pair starts once the smoke has ended, each group in its own
input-guard window (`platform`, `platform-holds`). Their runs go to a folder under the
temporary directory (`platform_cases.cases_root`, or `REFACTORY_CASES_ROOT`), outside
the run directory and the home folder, removed once the attempt's cases are recorded.
The receipt is `platform-cases.json`; the `platform_cases` knob (default on) turns them
off.

A builder-declared adversarial case that found a defect changes only with a **dispute
note** (C58; rc5): the package check keeps its content hash in the run directory
(`adversarial-locks.json`), and a later attempt that changes or removes it with no note
in `disputes/<id>.json` (`case`, `why`, `evidence`: the mode's output versus the case's
claim) is a fix-up. A change with a note goes to the reviews as an open item the judge
accounts for (`D1`...): accepted, it stands, and the package's card and `delivery.md` list
it with both reasons; rejected, the builder puts the case back and fixes the mode; with no
ruling, the package is delivered as a draft for the person. Rulings are kept in
`adversarial-rulings.json`; `disputes/` is never installed. New cases may still be added.

**The success check** (`refactory_dsh.success_check`, C55 with C57) is what the tool is
held to: the design's `## Success check` section, a line `Condition: <the brief's success
condition>` and one bullet per output, `- <kind>: <what>`, a kind one of
`changes_code`, `writes_test`, `writes_check`, `writes_report`, `writes_files`. The
person approves it on the card, which says how each output is checked (a hidden test for
a code change; independently written correct and plausibly wrong fixes for a test or a
check; a method of the checker's own for produced files; a synthetic input with a known
answer for a report) and says in plain words when an output has no contract and only the
generic cases above check it. `success_check.read(run)` is its one reader: the section as
gate corrections left it, else the strategy's `output` as a draft. It keeps
`brief.json`'s `output_kind` and `success_condition` in line (`adopt`).

**The success author** (`refactory_dsh.success_author`, C55 v1, advisory) is an agent
the builder never meets. The `start_success_author` op, before the builder's first round
(and again only when the success check changed), starts it detached in a folder outside
the run directory, on copies of the brief's sample, reading only the brief and the
success check. It writes each case in the probe-file form: `case.json`, the case's
input and an `oracle.py` judging `CASE_SUBJECT` by exit 0 or 1. Code checks every oracle
before it is trusted (it must tell its own right and wrong references apart, and
references that must differ do); a broken one gets one repair, then is `oracle-invalid`
and never a finding. The package check beside the reviews runs the valid cases on the attempt once the author
is done, judged once per commit: a case the tool fails is a warning, never a
fix-up, recorded in `authored-cases.json` by its property alone; it is then retired,
shown to the builder in full under `authored-cases/<id>`, and the author writes one more
instance of it in another form. A case whose own text the package's code holds word for
word is retired unjudged (a leak). The `success_author` knob (default on) turns it off.
The package check also warns, never fails, when the package's code holds text of its own
adversarial cases word for word that the brief, the design and the sample do not
(`adversarial.literal_matches`).

The structural check also holds the README's run commands to the CLI (C33). Every
`refactory ...` line of a fenced code block, and every inline code span starting with
`refactory` (after a `$` prompt, `uv run` or `VAR=value` settings), is read as a shell
reads it (`create_ops.readme_argv`): a `# comment` and everything from the first `|`,
`;`, `&&` or redirection on are dropped, a `<placeholder>` is one value, and an optional
`[...]` part and a trailing `...` are left out; a line no shell could read (an
unbalanced quote) is skipped. The rest is parsed with the CLI's own parser: one that
does not parse, such as the invented `refactory run ...`, is a finding, while a verb
named without its target (`refactory run --mode create`) is a mention, not a command. A `refactory run <package>/<mode>` (or
`refactory optimize`) must name this package, one of its modes and only knobs that mode
declares (`--knob <name>=<value>`). A new package's README must show at least one
`refactory run <package>/<mode>` command.

The builder's prompt (create and edit) carries these as rules for
the built tool (`create.BUILT_TOOL_RULES`), and every reviewer's prompt carries their
review half (`create.BUILT_TOOL_REVIEW`): the tool checks the brief's success condition
directly, on the real output, and refuses to report done when it does not hold, with no
proxy such as a passing run or exit 0; it tells a crash or error from a real failure and
never counts one as success or detection; what it produces works in the person's own
project and CI, in the target's own language, layout, test runner and conventions, never
a hard-coded sibling path; it never writes into its inputs, working on a copy or a scratch repository
and handing back files, a patch or a branch. The reviewers also judge whether the
adversarial cases are meaningful for the brief.

A package run's QA director, which runs the tool, judges each ask in the brief as MET, NOT
MET or NOT VERIFIED, with evidence from what the design's `## Tests` and `## Success check`
name. A NOT MET is a `BLOCKING: <path>: <description>` line. A NOT VERIFIED is not blocking:
it is listed as a failed probe under `## Probes`, so it is a finding with an id that the
judge must account for. A verdict written any other way (a bullet, a table row, another
section) is still read as a finding of a package run (`design_ops.verdict_findings`). Both
reviewers answer four questions for any tool in any language:
can its check fail, is an error reported as an error, do its claims match the run folder,
and are its adversarial cases impossible to pass by cheating.

### Worked examples

A new package that names no reference (`--extends`) is shown a worked example of its
output kind, from `refactory_dsh/data/examples` (package data, so an installed refactory
has them). `refactory_dsh.examples` picks it with no model call: at prepare by the brief's
words, and again at the strategy review by the output kind the plan declares (C57's
`output.kind`), which wins; only a plan that declares none is read for its words, beside
its approach (`chosen`, `why`). `create_ops.write_reference` puts the pick in
`reference.md` with the reason and "adapt this pattern; don't search other checkouts":
one example whole (code, README, adversarial cases and fixtures), and, when the brief
also names a second kind, that kind's `ops.py` only. A brief that names a JVM target is
never shown an example whose target is Python code: it gets the Java example when it
names a Maven project and its kind is `writes_test`, and otherwise the skeleton. When nothing fits, the file holds the
safe parts every example shares (`examples.SKELETON`), not a pattern of another kind: a
shape for any task and target language (prepare, do the work, the tool's own check on
the real output, an honest ending), with the test runner read from the target. The
builder's prompt has one line pointing at the file.

| output kind | example | its verdict |
|---|---|---|
| `changes_code` | `fix_repro/fix` | the person's test fails by assertion before any model call; the change touches source files only (no test, `conftest.py` or pytest configuration); the test and the suite pass after |
| `writes_test` | `repro_test/write_test` | one new test file; every assertion in a judged test is about a value the code produced, no float compared with `==`; it fails by assertion on today's code, and passes once a given fix is applied |
| `writes_test`, a Maven project | `java_repro_test/write_junit_test` | a Python mode whose target is a Java project built with Maven (not Gradle): Maven and a JDK with its compiler are there before any model call; one new JUnit test class that uses the project's own classes; it fails by a JUnit assertion in the build's own test report (a build that did not compile is a crash), and passes once a given fix is applied. Shown only to a brief whose words name Maven |
| `writes_check` | `check_writer/write_check` | the fix patch applies before any model call; the new script is the only change, fails on purpose on the defect and exits 0 with the fix applied |
| `writes_report` | `input_report/report` | a scan for the pattern finds the lines before any model call; `report.json` is the only change, covers every line found, each quote a whole line (12 characters or more) of a file in the folder |

**Java targets.** A confined run points a JVM's temporary folder, home and Maven and
Gradle caches into the run through `JAVA_TOOL_OPTIONS`, after your own options. Of yours
only these are kept: `-Dhttp.proxyHost`/`-Dhttps.proxyHost`, `-Dhttp.proxyPort`/
`-Dhttps.proxyPort`, `-Dhttp.nonProxyHosts`, `-Djavax.net.ssl.trustStore` and `trustStoreType` (the path and
type, never its password), `-Djava.net.useSystemProxies`, `-Djava.net.preferIPv4Stack`,
`-Dhttps.protocols`, and `-X`/`-XX` flags; every other option is
dropped for the run, with a one-line warning that names it. Known limit: every JVM then
prints one line on stderr, `Picked up JAVA_TOOL_OPTIONS: ...`, before anything else; a
tool that reads a Java program's stderr must expect it. Of your `~/.m2/settings.xml` the
run's Maven sees only the mirrors and the proxies' hosts, never servers, passwords or
profiles, so a build that needs those cannot fetch from a private repository; what is
already in your `~/.m2/repository` is used, read only.

Each checks its claim before any model call and keeps that run
(`outcomes.record_claim`); a claim that does not hold ends the run with the honest
result, "not reproducible" (`outcomes.not_reproducible`), no change and score 0, which
the package check's "claim already satisfied" run and the `no_success` adversarial cases
require (C56). Each works on the run's own copy of its input (`repo_change.locate`),
hands its result back under `result/` (`repo_change.report`), declares its
`output_scope`, refuses an empty input, counts its gate's visits with `ctx.attempt`
against an `attempts` knob, and declares two adversarial cases, one of them a crash.

### Verdicts from tests and scripts (`refactory_dsh.outcomes`)

A built tool often decides something from whether tests or a script fail: a reproducer
"catches" a bug when its new test fails, a checker passes a fix when the suite passes.
Builders wrote that verdict from pytest's exit code or output, and a crash exits 1 just
as a real failure does: c1_m4 spent eight fix-ups on a tool that counted a crashing test
as a reproduced bug, d2_m3's counted a `NameError` on fixed code as "defect caught", and
d1_m5's could not tell a crashing reproducer from a fixed one (C41). The builder's rules
tell it to decide a Python test or script verdict with the shared helper, and the
reviewers flag one read from an exit code a crash could also give:

```python
from refactory_dsh.outcomes import run_tests, run_script
t = run_tests(["tests"], cwd=repo, python=py, judge=["tests/test_new.py::test_new"])  # .failed_for_the_right_reason
s = run_script([py, "check.py"], cwd=repo)  # .crashed, .failed_on_purpose
```

`py` is the target's own interpreter (its virtual environment, where its dependencies
are), or `sys.executable` for the package's own environment, which is the default. For
another test runner or a script that is not Python, the exit code is the signal; the tool
still checks the brief's success condition directly.

`run_tests` runs pytest with a JUnit XML report it owns and records each test by its
pytest node id (`tests/test_new.py::test_new`, a file that did not collect by its path)
in one of five outcomes:

| outcome | what ended the test |
|---|---|
| `passed` | nothing |
| `failed` | an `AssertionError`, `pytest.fail`, or a strict `xfail` that passed: a failure for the right reason |
| `crashed` | any other exception in the test, a fixture error, a collection, import or syntax error |
| `skipped` | `pytest.skip` |
| `xfailed` | an expected failure |

`judge` names the tests the verdict is about, by node id, file or folder relative to
`cwd` (or absolute; `./` and `..` are normalised), and a test's name covers all of its
parametrized cases, as pytest's own selection does: only those count, the rest are reported (`not_judged`), and a judged
name no collected test matches is a crash. Without it every test counts. A collection
error in a file that is not judged does not stop the run (pytest runs with
`--continue-on-collection-errors`). The run itself is a crash when pytest exits 2 to 5
(5 is no tests collected), exits 1 with no test in its report, is killed by a signal,
writes no report (pytest missing from `py`) or an unreadable one, or is stopped.
`failed_for_the_right_reason` is at least one judged test `failed` and nothing that
counts crashed; `all_passed` is at least one judged test `passed`, none `failed`, no
crash; `crashed` lists each crash that counts; `summary` says it in plain words. A
subclass of `AssertionError` is not recognised by name and counts as a crash, the safe
side for a verdict.

`run_script` runs a command (an argument list, or a shell string) and says whether it
crashed: an uncaught Python exception (a traceback, an exception group, a `SyntaxError`
or `IndentationError` in the script itself), Python unable to start it (its own "can't
open file" or "No module named" as stderr's first line; a program that logs those words
is not one), a command that could not run (exit 126 or 127, or not started at all), or a
signal (a negative exit), which is never on purpose. Any other non-zero exit is
`failed_on_purpose`; an exit of 0 is never a crash, whatever it printed. Neither raises
on what it runs. Both stop what they run as the platform stops a command
(`sandbox.run_command`): after `sandbox.DEFAULT_TIMEOUT_S` (or the given `inactivity_s`)
with no output, at the platform's backstop, or past its output limit, with no other
wall-clock limit. A stop asks (SIGTERM) and then kills (SIGKILL) the command's whole
process group; what it leaves running in the background that still holds its output
after it exits is stopped the same way, as is everything when the caller is interrupted.
Each stream keeps its last 64 KiB, and output marks a watched run around them as
working (`activity.mark`).

An edit starts from the package it revises: its scratch repository's base commit
holds the package's files, so the builder changes only what the brief asks for and
every other file (the README, data, anything not Python) is kept. The design and the
builder are given one scope rule (`create.EDIT_SCOPE`): no change to `__init__.py`
(`PACKAGE.description`, INPUTS), `score()`, the adversarial cases or ops imports unless
the brief asks or the edit cannot run without it, and docs only where the changed
behaviour makes them wrong, so the design never plans what the builder is told to
leave alone. Each attempt builds
on the previous one, as design's do. An edit that removes the package's README is sent
back by the structural check (`package_check.kept_problems`). A symlink that leaves the
package is dropped, never copied as the file it points at, and named in a run
warning and in `create.json`'s `warnings`; one inside the package stays a link. The
install writes the package's `.origin.json`: the run, the smoke passed, and an edit's
comparison with its source (`revision.json`).

A Task-bound mode is smoked on `smoke_items` items of its train part, run at once.
The train part is the one the mode's own runs use. Name the saved optimize profile
with the `profile` knob, or pass `holdout` and `parts_manifest` as `refactory optimize`
takes them (LiveMath: its manifest and `holdout` 0); a knob given wins over the
profile. A relative manifest path, given here or in the profile, is the project's,
while `refactory optimize` reads a relative one against its own working directory: give
the profile an absolute path, or run optimize from the project, for both to agree.
A `holdout` that is not empty or a number from 0 to below 1 stops the run at its
first node. `smoke.json` records the split
(and where each setting came from) and the items each node ran. With none given, the
smoke samples the default holdout fraction and `create.json` warns that val or test
items may have run. A manifest none of whose train ids is an item of the Task, or a
node with no train item, is refused before the run; a manifest some of whose train
ids are missing is warned about. A revision's source is smoked on the same sample.

`authoring-evidence.json` binds the validation result to hashes of the delivered
source, authoritative brief/strategy/design/plan inputs, applicable ledger entries,
validation settings, receipt files and canonical runtime output files. Each validation receipt also survives in
`.refactory/validation-history/`. Earlier failed or superseded records remain
historical; they cannot certify a repaired revision. This local evidence contract
does not promise exhaustive tracking of external services or every transitive
dependency outside the delivered package.

Repairable implementation/check failures return concrete diagnostics to the
coder. Full modes share an overall attempt cap across admission, runtime and
review failure; within that cap, check failures and review reloops are counted
separately (`check_attempts_used` against `check_attempts`,
`review_attempts_used` against `review_attempts`), so a review reloop does not
consume a check attempt.
Missing tools/credentials, cancellation, uncertain worker outcomes/timeouts and
resource exhaustion stop with their actual outcome. The artifact and evidence
remain for explicit unblock/recovery; repeating code generation cannot install an
unavailable validation dependency.

The shared resource ledger accounts for work, validation and repair, including
nested model smoke. Review and completion use the validation allocation; a repair
returns to work admission. Token and elapsed caps remain optional and unset by
default. The repair bound controls attempts, not a fabricated token quota.

## What reviewers and Overwatch receive

The common agent-delivery path supplies the latest ledger and captures the
artifact/context identity at dispatch. Health, code and adversarial QA remain
independent full-mode roles. They inspect canonical receipts and delivered output,
then use targeted checks for uncovered requirements.

Create's **qa_director** runs the built mode at least twice beyond smoke: once on a
fresh input it constructs, and once on the brief's literal input form, from the
review round's project view (`package_view`). Each run uses a copy of the inputs
(never the person's originals). The QA judge weighs that evidence with the other
reviews; no receipt file is enforced. An unscored mode that exits 0 must produce at
least one of its terminal nodes' declared results, verified via
`empty_input.describe`; data-body writes are checked under `passes/<node>/<item>/`.

### Repository questions (design only)

For repository-change runs (those with a `target`, `refine`, or `source_project`),
each reviewer must answer three structured questions per changed function:

1. **Duplicates** — where else the repository does the same thing, with `path:line` evidence.
2. **Callers** — who calls it and from which user path, with `path:line` evidence.
3. **Shared state** — what it shares with what already runs (state, files, facts, locks), with `path:line` evidence.

Each answer must include `path:line` evidence, or state `absent: <what was searched>`
when the answer is genuinely "nowhere" or "shares nothing".

The `changed-functions.json` file is computed by the `changed_functions` module, which
maps diff hunk line ranges onto function spans via `ast` (Python) and hunk-range entries
(TypeScript). It is written at `repo_change.py` materialise (unconditional) and
`_check_in_worktree` (conditional). The `changed_functions` fact is rendered into each
reviewer prompt as `{{changed_functions}}`.

`gate_judges` lists, and the fast `gate_qa` refuses, a reviewer output that lacks an entry for a
changed function, or gives an answer with no `path:line` evidence. Nothing asks them at
design time: design mode has no design reviewer (docs/hardening.md, "One design
pass").

### Marker placement rule

Every reviewer prompt that can report BLOCKING findings carries
`create_ops.MARKER_RULE`, which tells the reviewer to write the blocking
marker only at the start of a finding line in its plain form, never to
wrap it in backticks, a code span or quotation marks, to write every real
finding outside any fenced code block, and to put an example of the format
inside one, because the parser skips fenced blocks.
This makes it less likely that the `blocking_findings` parser reads an
explanatory mention as a real finding. The parser does not enforce the
rule, so a review that ignores it can still trip the parser (tracker dm-220).

### Claim checking

The code_reviewer checks each factual claim about existing code at `file:line`,
including uncited premises; a false claim is BLOCKING in the review output. At design
time, `check_design_claims` checks the design's cited claims mechanically and lists
what it cannot confirm as unverified claims on the approval card; it never sends the
design back. Uncited-claim checking is prompt-only.

### Deliverable-kind conditioning

The `deliverable_kind` fact is computed at prepare time: `"repository_change"` when the
run names a `target`, `refine`, or `source_project`; `"artifact"` otherwise. A `target`
that is a plain folder counts: the run changes its snapshot, never the folder
([architecture](architecture.md), "A plain folder is a target too"). It uses
`task.get(k) or ctx.knob(k, "")` for each key, so it works on both runtimes.

Repository-change runs get `REPO_CHANGE_REVIEW_INSTRUCTIONS` (code-change review content
composed from verification methods M2, M3, M11, M12, plus repository questions and
claim-checking instructions). Artifact runs get `ARTIFACT_REVIEW_INSTRUCTIONS` (the
rendering and exchange-format text previously inline in health_checker and qa_director).

### Unanswered repository questions

Reviewers answer repository questions (duplicates, callers and shared state, each with
`path:line` evidence or an `absent:` reason) for the run's changed **product** functions
only:

- Test files and generated files are left out. A generated file says so in its first
  lines ("Generated … Do not edit"), as `generated-help.ts` does.
- Code the branch merged in from its base is left out. When a run merges its base after
  it began, a function counts only if it also changed relative to the merged-in commit
  (`changed_functions.merged_upstream`).

Missing repository questions are advisory at every gate, and nothing is re-run for
them: they are the reviewers' bookkeeping, not a defect in the change. A post-build
gate used to re-run every reviewer once when they were its only problem; on a measured
run (dm-149, 2026-10-22) that cost ten minutes and left the same answer missing. The
gate records them in `reviews/qa-gate.txt`, and the pull request's Verification section lists them. They
never send a build back, re-run a review, or end a run.


Overwatch receives the original brief, accepted strategy/criteria and design,
current applicable ledger, merged reviews and final runtime evidence. It writes
`reviews/overwatch.md` plus `intent-audit.json`. Fast focused QA writes its existing
report plus the same intent map. The map covers every baseline id: `brief`,
`strategy`, explicit `criterion-N` rows when supplied, `design`/`plan`, and current
product-scoped `ledger-N` instructions, including the initial idea.
Process-scoped notes (`--scope process`) are recorded in the evidence payload
under `process_notes` but are not baseline requirements. Compound asks must be decomposed into separate rows even
when they share an id. Each row identifies the requirement, status and supporting
individual file paths with concrete command/output or source findings. Directories,
line-number suffixes and the audit itself cannot serve as evidence references.

For every constraint or correction row, each clause must include a `sites` array:
`"sites": [{"site": "path:line", "tests": ["test_file::test_name"], "scope": "connected"}]`.
Each site names the exact file:line in the diff that builds this clause, the test(s)
that reach it, and the evidence scope (`local`, `connected`, `assembled`,
`artifact`). A multi-clause correction must have sites on each clause, not a single
site on the row. The gate's `correction_audit_problems` checks these sites
mechanically: it verifies the site is in the diff, reverts it and runs the named
test, and enforces the declared scope.

Required behavior without adequate evidence is failed or unverified with a
precise reason. A README limitation or reviewer/coordinator waiver cannot alter
the baseline. An exclusion must cite an explicit user change and quote its exact
text (semantic review must still establish that it really authorizes the exclusion). A missing required
consumer or validation tool stays unverified with its exact unblock action.

The gate requires coverage, substantive evidence references, a final exact PASS
verdict without blockers, and current delivery receipts. A changed artifact,
receipt, validation input or later applicable user instruction invalidates old
sign-off. Completion checks freshness again. Explicit graph redo/recovery still
owns restarting completed nodes and archiving dependent state.

These checks establish traceability and freshness. They cannot mechanically prove
that an agent understood every sentence, that a cited command establishes the
claimed behavior, or that a generated artifact is good. Those remain semantic
review responsibilities, tested with actual modeled acceptance as well as controls.

## Edit comparison policy

```mermaid
flowchart TD
  A[Revised mode passes canonical execution] --> B[Capture source identity/state; check freshness]
  B --> C{allow_regression?}
  C -->|true| D[Skip original execution and numerical comparison]
  C -->|false, comparable| E[Execute original on accepted sample inputs]
  E --> F[Compare scores; refuse a lower revised score]
  C -->|false, not comparable| G[Record why comparison is unmeasured]
  D --> H[Persist provenance and proceed to review]
  F --> H
  G --> H
```

The default is still false. With true, no original smoke runs, no delta is
computed and the revision is not classified as regressed/non-regressed.
`before_score` and `regressed` are null; `after_score` describes only the revised
measurement. `revision_note` explicitly says comparison was intentionally skipped.
The source state/digest and provenance remain, and revised correctness/QA still
run. With false, existing comparable/non-comparable behavior and numerical refusal
remain. This is not a new evaluation-editing framework or a performance-improvement
requirement.

CEO uses `--knob allow_regression=true`, the Python/headless Edit command uses
`--allow-regression`, chat's Edit tool uses `allowRegression`, and the panel exposes
the declaration's boolean knob and help. All reach the same `_revision` operation;
historical report fields stay readable.

Implementation: [graphs](../refactory_dsh/create.py),
[operations](../refactory_dsh/create_ops.py),
[evidence contract](../refactory_dsh/authoring_evidence.py),
[delivery](../refactory_dsh/agent_delivery.py),
[controls](../tests/test_authoring_evidence.py).

The [2026-09-27 acceptance record](../../docs/archive/refactory-docs/authoring-validation-acceptance-20260927.md)
separates successful terminal/chat runs, the panel's negative control, incomplete
full-chat attempts, measured usage and deterministic coverage.
