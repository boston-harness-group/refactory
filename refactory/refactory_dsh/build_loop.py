"""The build loop: from the builder's emission to delivery, shared by the modes that build.

Design mode's loop, moved here whole so that every mode that builds runs the same one
(create on design's loop, plan step 1): the builder (``emit``) in a clone of the last
attempt (`BUILDER_WORKSPACE`), ``materialise``, ``prepare_check`` (the self-check), the
review fork (``fork_qa``: the code reviewer, which also runs the artifact, the QA
director's live runs, the advisory design-blind verifier and the binding check), ``join_qa`` and
``gate_check``, the judged QA (`wire_judged_qa`), ``pick_corrections`` and
``apply_corrections``, then ``report``, delivery and ``done``, with every edge back to
the builder.

`wire_build_loop` adds it to a graph. A mode keeps its own front (research, strategy,
the design and its approval gate) and connects its approval to `ENTRY`. What differs
between modes is a parameter: the builder's prompt and reads, the report's op and file,
the delivery nodes, the kind of acceptance check, and a reviewer's own rules. Design
mode calls it with its test check and pull request; create and edit with the package
check (``acceptance`` ``package``, `package_check`) and the install
(`package_delivery`). `build_loop_knobs` declares the knobs the loop's nodes read, and
`LoopLimits` makes the limits a run's knobs set reach both runtimes.

Public reusable blocks
~~~~~~~~~~~~~~~~~~~~~~
``wire_judged_qa`` — a subgraph builder that adds the QA-judging nodes (``rerun_probes``
through ``gate_judges``: one judge, ``overwatch``, and its gate, C62) and their internal and boundary edges to a graph, alongside ``wire_reviews``
(``authoring_evidence``).
"""

from __future__ import annotations

from typing import Any, Mapping

from refactory_dsh import judges, repo_change
from refactory_dsh.code_graph import GRAPH_CONTEXT
from refactory_dsh.authoring_evidence import CORRECTION_SITES
from refactory_dsh.create_ops import MARKER_RULE, SEVERITY_RULE
from refactory_dsh.design_ops import CORRECTIONS_PICKED, FINDINGS_FILE, UPDATED_TESTS
from refactory_dsh.invocations import CHECK_PREP, CHECK_VERDICT, EVIDENCE, SELF_CHECK_RECORD
from refactory_dsh.model import DEFAULT_INACTIVITY_S
from refactory_dsh.nn import Graph, Knob, Node
from refactory_dsh.repair_budget import OPEN_FINDINGS_FACT, ROUNDS_USED_FACT

OPS = "refactory_dsh.design_ops"

#: Where a mode's front joins the loop: its approval gate's proceed edge comes here, and
#: every send-back to the builder comes back here.
ENTRY = "pick_corrections"

#: The acceptance checks the loop knows (`design_ops.ACCEPTANCES`). ``tests``: the brief's
#: check is a test command, run with targeted selection in the self-check and in full beside
#: the reviews. ``package``: the attempt is a package of modes, checked as create mode
#: checks one (`package_check`): its structure in the self-check, and its structure, smoke
#: and empty-input run beside the reviews.
ACCEPTANCE_KINDS = ("tests", "package")

#: The knobs a package check reads (`package_check.check`: the smoke's budget, samples,
#: split and items, and an edit's comparison), on the nodes that may run it.
PACKAGE_CHECK_KNOBS = ("smoke_timeout_s", "smoke_items", "sample_knobs", "profile", "holdout",
                       "parts_manifest", "allow_regression", "platform_cases", "success_author")

#: The receipts a package check writes in the run directory (`package_check.check`): the
#: smoke's, an edit's comparison, the empty-input run's, the adversarial cases', the input
#: probe's (`input_probe`), the claim check's (`claim_check`), and the input guard's record
#: of damage to the person's input.
PACKAGE_CHECK_WRITES = ("smoke.json", "revision.json", "empty-input.json", "adversarial.json",
                        "probe.json", "input-damage.json", "platform-cases.json",
                        "authored-cases.json", "authored-cases/", "adversarial-locks.json",
                        "package-advice.md", "claim-check.json")

#: What design mode's builder reads (`wire_build_loop`'s ``emit_reads``). A declared input
#: must exist on the spine, so a mode whose front writes no code map leaves it out.
DESIGN_EMIT_READS = ("brief.json", "design.md", "check.txt", "check-record.json", GRAPH_CONTEXT)

#: The reviewers whose prompts a mode may add its own rules to (`wire_build_loop`'s
#: ``review_notes``).
REVIEWERS = ("code_reviewer", "qa_director")

#: The timeout recovery rule (`Node.retry`): a session that times out, on inactivity or
#: at its `timeout_s` (the graph's own limit, `model.DeclaredTimeout`, recorded
#: ``declared_timeout``), is run once more, fresh, with twice its `timeout_s`.
#: Remote-factory's CEO did this by judgment; here it
#: is the graph's rule, on both runtimes. Both the verifier and the builder declare it.
#: The verifier uses `outputs_only`; the builder uses its workspace, which provides the
#: same isolation: each attempt gets a fresh workspace via `workspace.dispatched(fresh=True)`.
TIMEOUT_RETRY = {"on": ["timeout"], "times": 1, "timeout_factor": 2}

#: The builder's hard maximum: the most wall time one of its model sessions may take (the
#: `builder_timeout_s` knob overrides it for a run). A session that reaches it is the
#: graph's own limit (`model.DeclaredTimeout`), retried once under `TIMEOUT_RETRY`; what normally stops a
#: stuck builder is the model client's inactivity limit (`model.DEFAULT_INACTIVITY_S`, 600 s
#: without model output or a running tool command; a command silent that long is itself
#: stopped, `quiet_guard`). It was a plain 1800 s wall, which killed
#: a builder that was busy on 5-7 minute test runs (trialR-fix-B, 2026-10-31). 4 h is more
#: than any build the shipped modes have needed, so it is only reached by a builder that is
#: endlessly busy; the run's own wall and budget still apply.
BUILDER_TIMEOUT_S = 14400

#: The builder's timeout retry: one fresh session on the same limits (factor 1). A stuck
#: session is retried on inactivity, so the retry needs no longer limit, and the hard maximum
#: is not doubled for it.
BUILDER_RETRY = {"on": ["timeout"], "times": 1, "timeout_factor": 1, "keep_workspace": True}

#: What the merged code reviewer also does (C62): the health checker's run of the artifact,
#: and three checks a person makes when a tool is handed to them.
HEALTH_DUTIES = (
    "Then run it the way a user would: targeted checks for requirements nothing else covers "
    "(the check runs at the same time, so do not run it again). And check two "
    "things a person checks first:\n"
    "1. The person's own files and repository are unchanged: diff them against how they "
    "were (git status and git diff in the person's checkout, and the input folders the "
    "artifact reads). Anything the artifact changed there is BLOCKING.\n"
    "2. The README's run command works as written: run it exactly as the README gives it.\n"
    "3. Every knob the artifact declares is read by its code: a declared knob nothing reads "
    "is a finding.\n"
)

#: The QA director runs the built pipeline itself (C62, owner: "the key thing is that QA
#: does run the pipeline so we know it works end to end"): one or two live runs, never
#: bounded by time, and the self-check's own runs read rather than redone.
QA_LIVE_RUN = (
    "## Run it end to end yourself\n"
    "Before your adversarial checks, run the built pipeline end to end at least once "
    "yourself, the way a person would run it on the brief's samples, and inspect what it "
    "produces: one or two live runs, no more. The run's own smoke, empty-input and "
    "adversarial runs are already in `smoke.json`, `empty-input.json` and "
    "`adversarial.json` in the run directory when the artifact is a package, and the "
    "check's result arrives beside you: read them instead of redoing them.\n\n"
)

#: The verifier is advisory (C62): its probes are evidence, and only the judge, under the
#: re-test rule, makes one hold the change back.
VERIFIER_ADVISORY_NOTE = (
    "\n## Your findings are advisory\nYour report and your probes are evidence for the "
    "judge. A failing probe does not send the change back on its own: the judge decides, "
    "and re-runs what it sets aside.\n"
)


#: Design mode's verifier runs beside the check, in the review fork.
BESIDE_CHECK_VERIFIER_NOTE = (
    "\n\n## The check runs beside this review\n"
    "The check `{{check}}` runs at the same time, on the same commit, and is judged on "
    "its own. Do not run the whole check yourself.\n"
)

#: PR CI's per-test time budget (`--time-budget` in `.github/workflows/ci.yml`): a test
#: whose call takes longer fails there unless it is marked `slow` (run nightly).
CI_TIME_BUDGET_S = 90

#: How a builder writes tests, in both design modes' emit prompts.
TEST_RULES = (
    "{% if target_is_refactory %}"
    "- Test logic in-process, with one full spine or walker run per feature for runtime "
    "parity, not one per case.\n"
    "{% endif %}"
    "- No real sleeps in tests: use an injected clock.\n"
    "- Extend the module's existing test file, and retire tests the change supersedes.\n"
    "- No dependence on machine state: use temp paths, and skip with a reason when a resource "
    "is unavailable.\n"
    "{% if target_is_refactory %}"
    f"- A test over the CI time budget ({CI_TIME_BUDGET_S} s) needs an explicit `slow` mark and "
    "a reason.\n"
    "{% else %}"
    "- Run the repo's own tests for the changed code.\n"
    "{% endif %}"
)

#: The same rules for both design modes' code reviewers: findings like any other.
TEST_REVIEW_RULES = (
    "A test that breaks a test-writing rule is a finding, tagged as any other: "
    "{% if target_is_refactory %}"
    "it runs a full "
    "spine or walker per parametrized case instead of testing the logic in-process (one "
    "runtime run per feature for parity); "
    "{% endif %}"
    "it sleeps for real instead of using an injected "
    "clock; it adds a test file where the module's existing one could be extended; it "
    "depends on machine state (absolute paths, host "
    "resources) instead of temp paths and a skip with a reason"
    "{% if target_is_refactory %}"
    f"; it runs over the CI time "
    f"budget ({CI_TIME_BUDGET_S} s) without a `slow` mark and its reason"
    "{% endif %}.\n"
)

#: Where design mode's builder works (`workspace.py`): a prepared clone of the last
#: attempt, whose diff the runtime writes into emit.txt. design_fast's builder too.
BUILDER_WORKSPACE = {"kind": "clone", "of": "attempt", "collect": "diff"}

#: The must-do checklist every builder sees first, before the detailed rules. It names the
#: critical rules that repeated failures show builders miss when they are buried in a long
#: prompt. The self-check command (`refactory-self-check`) runs the static check and import
#: probe; the run then runs the full check (smoke, adversarial, claim) with the real ctx
#: and model route (`_package_self_check`), and a failure comes back as a fix-up.
BUILDER_CHECKLIST = (
    "## Must-do checklist (read first)\n"
    "1. Before you stop, run `refactory-self-check` and fix what it reports. "
    "Repeat until it passes. It checks the structure and your imports. "
    "The run then runs your package on the samples and its adversarial cases "
    "right after you finish; a failure comes back to you in this same session.\n"
    "2. Use `$TMPDIR` for temporary files, never `/tmp`. Stay inside the run folder.\n"
    "3. A crash, an import error, or a non-reproducing input is a failure — "
    "raise an error or report it as failing; never report success.\n\n"
)

#: How design mode's builder is told to work in its workspace, which tests to run there,
#: and when to stop. It runs only the test files of the code it changed and its new tests
#: (owner, 2026-11-30): in measure11-structural the builder finished its edits in minutes
#: and then tested for 60 more, sweeping some 20 files with ``refactory-targeted-tests``
#: and reverting to prove its tests; remote-factory's builder runs one test file. The
#: self-check, the full check (beside the reviews in ``fork_qa``), test guardedness and the
#: correction audit's site reverts all run after it. The workspace still has
#: ``refactory-targeted-tests`` (``targeted_tests``); the briefing no longer asks for it.
#: The briefing's opening, every builder's: where it works and how it edits.
_WORKSPACE_OPENING = (
    "## Your workspace\n"
    "Your workspace is a prepared clone of the last attempt, with its dependencies "
    "installed and its setup and generate commands run; its path is in the execution "
    "block above. Make the change there. `git diff HEAD` there shows what you changed "
    "since the last attempt; the run's base commit is {{base}}.\n"
    "Change existing files with targeted edits (`edit`), not by rewriting the whole file.\n"
)
#: A full mode's builder (design, create, edit) may ask subagents for short analysis.
WORKSPACE_INTRO = _WORKSPACE_OPENING + (
    "Make the edits in this session; use subagents only for short, read-only analysis in "
    "parallel.\n"
)
#: A fast mode's builder (`fast.py`) works alone: one coder, then one focused QA.
WORKSPACE_INTRO_FAST = _WORKSPACE_OPENING + (
    "Make the edits in this session yourself; do not delegate to or launch subagents.\n"
)

#: The briefing's close, every builder's: when to stop, and what its answer is.
WORKSPACE_STOP = (
    "When you are done, stop: the workspace's diff is your answer. The runtime turns it "
    "into the next attempt, which the check and the reviews then judge. Return a short "
    "completion message.\n"
)

#: Which tests a builder runs (design's and create's): narrow, as remote-factory's.
#: Defined in ``fix_tier`` so the fix prompt uses the same instruction.
from refactory_dsh.fix_tier import TEST_SCOPE

WORKSPACE_BRIEFING = WORKSPACE_INTRO + TEST_SCOPE + (
    "Run the brief's own example or CLI path there too.\n"
    f"A command that prints nothing for {DEFAULT_INACTIVITY_S // 60} minutes is stopped.\n"
) + WORKSPACE_STOP
WORKSPACE_BRIEFING_FAST = WORKSPACE_BRIEFING.replace(WORKSPACE_INTRO, WORKSPACE_INTRO_FAST)
assert WORKSPACE_BRIEFING_FAST != WORKSPACE_BRIEFING

ACCEPTANCE_BASELINE = (
    "Acceptance baseline: the original brief and explicit user steering, then any "
    "approved design. The brief's asks and every form it pins (a name, a field, a value, "
    "a test form) stand as written unless a person's explicit correction changed them; "
    "approving a design is not agreement to a narrowing inside it. A design's \"already "
    "works\", \"no change needed\" or \"handled elsewhere\" for an ask is a claim to "
    "check in the code on every runtime the brief names, not a waiver. Preserve "
    "non-goals the brief or the person's steering set. A README limitation, proposed "
    "exclusion, coordinator summary or reviewer note cannot waive a requested "
    "behavior without explicit user agreement to that change. Report conflicts "
    "instead of silently narrowing scope.\n\n"
)

#: The acceptance baseline as a reviewer reads it: what it holds the change to, and how
#: it marks a shortfall. Builders and authors get `ACCEPTANCE_BASELINE` without that line.
REVIEWER_BASELINE = ACCEPTANCE_BASELINE + (
    "Reviews must mark observed noncompliance as BLOCKING even when the limitation is "
    "documented.\n\n"
)

#: The acceptance baseline as a judge reads it: a judge writes no markers, so
#: noncompliance is a defect to judge rather than a line to mark.
JUDGE_BASELINE = ACCEPTANCE_BASELINE + (
    "Observed noncompliance is a defect even when the limitation is documented.\n\n"
)

#: Where a reviewer reports a finding (the build loop's health checker, code reviewer and
#: QA director): one rule, so a finding about the design lands where it can be fixed.
FINDING_PATH_RULE = (
    "where <path> is the file the builder must change to fix the problem. A defect in the "
    "code is reported against the code file, even when the requirement it misses, or a "
    "false claim it relies on, comes from design.md or the brief. A problem only in a run "
    "document (design.md, strategy.json, or another file an earlier step wrote) is reported "
    "with that document's path."
)

#: What holds a change back, for the judge: remote-factory design-v2's rule. The
#: reviews report; a judge decides on substance, so a review's wording or markers decide
#: nothing, and its gate applies the same rule to what the judge names (`judges.blocks`).
JUDGE_RULE = (
    "Send the change back (`redo`, with a must_fix item) only for: an ask in the brief or a "
    "correction the person gave that was not built (`kind` `ask`); the check failing, "
    "including a failed health check, where the artifact does not run as a user runs it "
    "(`kind` `check`); or a critical or high defect in product code (`kind` `defect`: "
    "wrong behaviour, data loss, a crash or a security problem, or a regression, with the "
    "test or path:line that shows it).\n"
    "A weakened existing test — an assertion removed, relaxed, or made trivially true, an "
    "expected value changed to match new behaviour, or a test marked skip/xfail — is "
    "reported with `kind` `test` and `breaks` set to what it breaks (e.g. `correction`). "
    "The gate does NOT block on it: an expected value updated to match a behaviour the "
    "brief asked for is the required edit, and no detector tells the two apart, so a "
    "person judges it.\n"
    "A form the brief pins for a test (e.g. \"through the real executor\") is part of "
    "its ask: a test not in that form leaves the ask unbuilt (`kind` `ask`). "
    "An ask whose only evidence is a test that cannot fail is not shown built either: "
    "when a review reverted the ask's code and its test still passed, or when the test "
    "supplies the behaviour itself (a stub, or a helper doing what the product code "
    "should), report it with `kind` `ask`, not `test`. "
    "Nor is an ask on a runtime the brief names (the walker or the spine) shown built when "
    "nothing in the reviews or the tests ran it on that runtime: a review that left it "
    "UNCHECKED or only read the code there, or a design's \"already works\" claim, is not "
    "such a run. Unless a test or probe that runs on that runtime already shows it, "
    "report it with `kind` `ask` and say in its `what` that a test or probe on that "
    "runtime clears it. If that runtime cannot be run in this environment at all (not "
    "merely that a review ran out of time or hit an environment error it could fix), "
    "treat it as an unavailable tool (see below) instead. "
    "Otherwise a merely missing test, a missing edge-case test, or a tautological "
    "new test is a follow-up with `kind` `test` and `breaks` `none`.\n"
    "These are always follow-ups, never must_fix: docs wording, style, dead code, minor "
    "refactors, and any low or medium finding. Put them in `follow_ups`. If you list one in "
    "must_fix anyway, label it with its `kind` (`test`, `docs` or `style`, or a `defect` of "
    "`medium` or `low` severity): the gate moves it to the follow-ups and the pull request "
    "lists it.\n"
    "Give each must_fix item its `kind` (`ask`, `check`, `defect`, `test`, `docs` or "
    "`style`), its `severity` (`critical`, `high`, `medium` or `low`) and what it `breaks` "
    "(`ask`, `correction`, `health` or `none`). Answer `redo` only when at least one item "
    "holds the change back by this rule.\n\n"
)

#: The clause of `JUDGE_RULE` about refactory's own two runtimes (the walker and the
#: spine): a design run's target is refactory, or a repository like it, but a package a
#: create run builds has neither, so its judges are not given it (`judge_rule`).
RUNTIME_CLAUSE = (
    "Nor is an ask on a runtime the brief names (the walker or the spine) shown built when "
    "nothing in the reviews or the tests ran it on that runtime: a review that left it "
    "UNCHECKED or only read the code there, or a design's \"already works\" claim, is not "
    "such a run. Unless a test or probe that runs on that runtime already shows it, "
    "report it with `kind` `ask` and say in its `what` that a test or probe on that "
    "runtime clears it. If that runtime cannot be run in this environment at all (not "
    "merely that a review ran out of time or hit an environment error it could fix), "
    "treat it as an unavailable tool (see below) instead. "
)
assert RUNTIME_CLAUSE in JUDGE_RULE


def judge_rule(runtime_rules: bool = True) -> str:
    """`JUDGE_RULE`, without `RUNTIME_CLAUSE` for a loop whose artifact is not built for
    refactory's own runtimes (a package's)."""
    return JUDGE_RULE if runtime_rules else JUDGE_RULE.replace(RUNTIME_CLAUSE, "")


JUDGE_UNAVAILABLE = (
    "If a tool or credential needed to judge an ask is unavailable, answer `redo` with "
    "one must_fix item whose `what` starts with `" + judges.UNAVAILABLE + "` and names "
    "the dependency and the exact action that unblocks it: the run then stops for a "
    "person instead of sending the builder a defect it cannot fix."
)

MUST_FIX_SHAPE = (
    '{"finding_id": "<its id under Findings to account for, or empty>", '
    '"source": "<the review it came from>", "where": "<path:line>", "what": "<the defect>", '
    '"why": "<the ask, correction or behaviour it breaks>", '
    '"kind": "ask" | "check" | "defect" | "test" | "docs" | "style", '
    '"severity": "critical" | "high" | "medium" | "low", '
    '"breaks": "ask" | "correction" | "health" | "none"}'
)

#: What the code reviewer adds to its report for the correction audit when the person gave
#: corrections or constraints (C52): each correction's sites in the diff, so the audit can measure them
#: before both judges start (`authoring_evidence.correction_sites`, `audit_corrections`).
CORRECTION_SITES_RULE = (
    "\n## Where each correction is built\n"
    "When the requirements baseline in this prompt has a correction or constraint (`kind` "
    "`correction` or `constraint`), "
    "end `reviews/code-review.md` with one JSON object naming where the change builds each "
    "of them: "
    '{"correction_sites": [{"id": "<its id in that baseline, such as ledger-5>", '
    '"clauses": [{"clause": "<one distinct obligation in its text>", "sites": [{"site": '
    '"path:line", "tests": ["test_file::test_name"], "scope": "local" | "connected" | '
    '"assembled" | "artifact"}]}]}]}'
    ". A site is the line in the diff that builds the clause (code, not a test file), with "
    "the tests that reach it; a clause no code builds gives empty `sites` and a `kind`: "
    "`prohibition` with the forbidden `pattern`, `doc` with the changed doc's `path`, or "
    "`design` with the design.md `heading`. The correction audit reverts each site and runs "
    "its tests, as evidence for the judges. With none, leave the object out.\n"
)


#: How the judge treats a failing probe (a verifier's probe file the runtime reran).
#: The gate clears a failing probe only when the judge dismissed it as a brief conflict
#: (`design_ops.gate_judges`).
PROBE_CONFLICT_RULE = (
    "A failing probe blocks; dismiss one only when meeting it breaks another brief ask, "
    "naming its file in `probe` and that ask in `conflicts_with`: the person settles the "
    "conflict. Check the conflict is real: if both asks can be met, the unmet one is "
    "unbuilt. A real conflict's unmet side is not an unbuilt ask and alone never makes "
    "`redo`. A probe that fails for a reason of its own, not the change's (its fixture, "
    "its permissions or its environment differ from how the run itself runs the artifact), "
    "is dismissed too: its file in `probe`, `conflicts_with` empty, and in `why` the "
    "evidence that the run's own copies behave otherwise. "
    + "A review's form is never a finding: a PROBED line that names no probe file, or a "
    "step reported without its transcript, is a follow-up, not must_fix. But if the ask "
    "it was for has no real verification — a probe that checks nothing, or a test that "
    "supplies the behaviour itself — the ask is unbuilt (`kind` `ask`), not the probe's "
    "form."
)

#: The ``dismissed`` list both judges write (`judges.Judgment.dismissed`).
DISMISSED_SHAPE = (
    '"dismissed": [{"finding_id": "<its id under Findings to account for>", '
    '"source": "<the review>", "finding": "<what it said, quoted as written>", '
    '"why": "<why it does not hold, or is not a finding>", "rerun": "<the command you re-ran '
    'and what it showed>", "demoted_to": "", "not_a_finding": false, "probe": "", '
    '"conflicts_with": ""}]'
)

#: A judge may not throw away a reviewer's core finding on its say-so (C52 follow-up,
#: 2026-11-30: across 15 runs the judges raised nothing of their own, and the QA judge
#: dismissed or demoted at least 7 real defects). The gate holds it to this
#: (`judges.unproven`, `design_ops.gate_judges`), whether one judge or two.
DISMISS_RULE = (
    "You may not dismiss a reviewer's core finding, or demote it to a follow-up or a lower "
    "severity, on reading alone: re-run a check that shows it is not real -- the "
    "reviewer's own command, a probe, a test -- and record it in that finding's `dismissed` "
    "entry: its `finding_id`, `rerun` with the command and what it showed, and "
    "`demoted_to` when you keep it lower. A listed finding that only quotes a format, an "
    "example or a reviewer's tally is not a finding: mark its entry `not_a_finding`. A "
    "dismissal or demotion without a re-run does not stand: the gate sends the finding "
    "back to the builder as must_fix."
)

#: Every core finding is accounted for in the verdict, by its id (C62): the gate checks it
#: in code (`judges.unaccounted`, `design_ops.gate_judges`).
ACCOUNT_RULE = (
    "Account for every finding listed under `## Findings to account for` in "
    "qa-synthesized.md, by its id: keep it in a must_fix item (`finding_id`), or set it "
    "aside in a `dismissed` entry (`finding_id`) under the rule below. A finding you do not "
    "account for is sent back to the builder as must_fix.")

#: What the code reviewer and the QA director read about the tests the builder updated
#: (dm-270): the lines its completion messages gave (`design_ops.note_updated_tests`).
UPDATED_TESTS_NOTE = (
    "## Tests the builder says it updated\n{{updated_tests}}\n"
    "A test weakened to pass after it failed (assertions removed, weakened or made "
    "trivially true), unless the update follows an ask or correction that retires the "
    "behaviour it pinned, is a finding tagged `[non-core]`, naming the test: it does not "
    "hold the change back, because nothing tells it from an expected value the brief "
    "asked to change, so a person judges it.\n\n"
)

#: The single judge (C62): what holds the change back, decided from the reviews and the
#: check by the one judge, which keeps the overwatch's duties (the person's corrections,
#: acceptance, the evidence map). Node ``overwatch``, verdict ``overwatch-verdict.json``.
#:
#: On round 2 and later (``delta_overwatch`` set), the overwatch runs as a delta: it reads
#: only the new or changed findings, the fix diff since the last round, and the prior
#: verdict's corrections and accounting.  It skips re-verifying corrections already met and
#: asks already proven.  It must still account for every open finding id.

#: The preamble shared by both the full and delta overwatch prompts: artifact identity,
#: the correction audit, and what sent this attempt back.
_OVERWATCH_PREAMBLE = (
    "Artifact name: {{name}}\n"
    "Artifact directory (absolute): {{artifact}}\n"
    "The check it must pass: {{check}}\n\n"
    "## The correction audit\n{{correction_audit}}\n\n"
    "## What sent this attempt back\n{{review_feedback}}\n\n"
)

#: The context section of a full (round 1) overwatch prompt.
_OVERWATCH_FULL_HEAD = (
    "Brief: {{brief}}\n"
    "Read and run the delivered files at this exact path; do not infer it "
    "from your working directory. {{change}}\n\n"
    "## Corrections the person gave when approving the design\n{{gate_corrections}}\n\n"
    "## What to read\n"
    "In the run directory: `reviews/qa-synthesized.md` holds, in full, this attempt's "
    "code review and the QA director's live runs, the design-blind verifier's report and "
    "its probes as the runtime reran them, the check's result, the diff stat, the design's "
    "Changes, and the findings you must account for, each with its id. `design.md` holds "
    "the approved design, `brief.json` the brief, `changes.diff` the change, and, when it "
    "is there, `correction-audit.json` the audit above, per clause and site.\n\n"
    + JUDGE_BASELINE
    + "You are the judge. The reviewers report; you decide whether this change goes on or "
    "back to the builder, and you verify acceptance. Nobody judges after you, so judge "
    "each finding on its substance and against the code, never by its wording or its "
    "markers: a line that quotes a finding's format, an example or a review rule is not "
    "a finding. The check has already passed on this attempt and stays binding; do not "
    "run it again.\n\n"
    "Verify acceptance rather than repeating the reviews: take each ask in the brief and "
    "each correction above and say what proves it (a test that fails without the change, "
    "or a command and its output) or that nothing does. Run the 2–3 most critical "
    "CORE requirements yourself, with the exact command and its output. For the rest, "
    "judge from evidence (reviews, tests, transcripts) and mark each `not_re_run` — "
    "not `unverified` or `blocking`. Do not promote a "
    "syntax check, file-presence check, self-report or label-string check into semantic "
    "evidence. If required validation is unavailable, keep that requirement unverified "
    "and say what would unblock it: an unverified requirement is listed for the person, "
    "and holds the change back only when an ask is in fact not built.\n\n"
    "The updated-tests section of qa-synthesized.md lists which tests were modified "
    "after failing; apply the weakened-test rule in the verdict section below.\n\n"
    "The correction audit is evidence, not a verdict. For each correction it took the "
    "sites the code reviewer named (`" + CORRECTION_SITES + "`), checked each is in the "
    "diff, and reverted it to see whether the named tests fail. A site whose code the "
    "change deletes is removed. A site the change leaves as the base has it is unchanged, "
    "and the audit counts it as not met for you to decide: a correction that dropped a "
    "planned change is met by it, and a correction the change never applied is not. A "
    "site no named test catches, or that is not where the code reviewer says, is a "
    "question for you, not a defect by itself: decide from the code and the tests whether "
    "the correction is met. Decide every correction yourself, with evidence. A correction "
    "you find not met (`\"met\": false`) sends the change back whatever your verdict.\n\n"
    "The design-blind verifier is advisory: its report and its probes are evidence and "
    "findings for you. A failing probe holds the change back only when you keep it, under "
    "the rule below. "
)

#: The context section of a delta (round 2+) overwatch prompt.
_OVERWATCH_DELTA_HEAD = (
    "## Delta overwatch — re-judge only what changed since your last verdict\n"
    "## Your prior verdict\n{{delta_overwatch_prior}}\n\n"
    "## What to read\n"
    "In the run directory: `reviews/qa-synthesized.md` holds this attempt's reviews, "
    "the check's result, the diff stat, and the findings you must account for, each "
    "with its id. `changes.diff` holds the change. Read the `## Findings to account "
    "for` section of qa-synthesized.md and the correction audit.\n\n"
    "You are the judge, in a delta round. The builder repaired the findings your prior "
    "verdict sent back. Focus on what changed:\n"
    "- For each **correction you already found met** in your prior verdict, carry it "
    "forward as met unless the correction audit now shows it regressed.\n"
    "- For each **correction you found not met**, check whether the repair addressed it.\n"
    "- For each **ask you already verified** (ran a command or cited evidence), carry it "
    "forward unless the repair broke it.\n"
    "- For **new or changed findings** in this round's reviews, judge each on its "
    "substance against the code.\n"
    "- You may raise new findings **only on lines the repair changed**.\n\n"
)

#: The tail shared by both the full and delta overwatch prompts: the rules, the verdict
#: format, and the reread/finish conditionals.
_OVERWATCH_TAIL = (
    ACCOUNT_RULE + " " + DISMISS_RULE + " " + PROBE_CONFLICT_RULE + "\n\n"
    + JUDGE_RULE
    + "Two reviewers reporting the same defect is one must_fix item.\n"
    "Write `" + judges.OVERWATCH_VERDICT + "` in the run directory holding one JSON "
    "object and nothing else that is JSON:\n"
    '{"verdict": "pass" | "redo", "must_fix": [' + MUST_FIX_SHAPE + '], '
    '"follow_ups": ["<a real finding that does not hold the change back>"], '
    '"fixed_follow_ups": ["<id of a prior follow-up the fix resolved>"], '
    + DISMISSED_SHAPE + ', '
    '"corrections": [{"id": "<its requirement id in authoring-evidence.json, such as '
    'ledger-5>", "met": true | false, "evidence": "<test id or path:line>"}]}\n'
    "List every correction and constraint the person gave in `corrections`. `redo` names "
    "at least one must_fix item that holds the change back, or a correction that is not "
    "met. " + JUDGE_UNAVAILABLE + "\n"
    "{% if finish_items_check %}{{finish_items_check}}{% endif %}"
    "{{overwatch_reread}}"
)

OVERWATCH_PROMPT = (
    _OVERWATCH_PREAMBLE
    + "{% if delta_overwatch %}" + _OVERWATCH_DELTA_HEAD
    + "{% else %}" + _OVERWATCH_FULL_HEAD + "{% endif %}"
    + _OVERWATCH_TAIL
)


def prepare_check_iterations(knobs: dict[str, Any]) -> int:
    """prepare_check's iteration limit: one more than the most reloops its knobs allow.

    It reloops for a fix-up, an early stop or a refused emission. Attempts reach at most
    ``check_attempt_cap`` (when it is above ``check_attempts``), the run's fix-ups are at
    most ``self_check_fixups x check_attempts``, and each applied
    emission comes after at most ``refusal_attempts - 1`` refusals, so the reloops are at
    most ``(attempts + fixups + 1) x refusals + fixups + attempts``:
    (8 + 6 + 1) x 2 + 6 + 8 + 1 = 45 with the defaults.  Past that, b39b's stop has already
    ended the run.
    """
    attempts = int(knobs.get("check_attempts", 3))
    reach = max(attempts, int(knobs.get("check_attempt_cap", 8)))
    fixups = int(knobs.get("self_check_fixups", 2)) * attempts
    refusals = max(int(knobs.get("refusal_attempts", 3)) - 1, 0)
    return (reach + fixups + 1) * refusals + fixups + reach + 1



def builder_timeout(values: dict[str, Any]) -> int:
    """The builder's session limit, from the knob a person may set."""
    return int(values.get("builder_timeout_s") or BUILDER_TIMEOUT_S)


def build_loop_knobs() -> dict[str, Knob]:
    """The knobs the build loop's nodes read, as design mode declares them.

    A mode that calls `wire_build_loop` declares all of these. The order is design
    mode's: `DesignMode.declare` places them among its own, and the lowered graph lists
    knobs in declaration order.
    """
    return {
        "check_attempts": Knob(
            3, "int", lo=1, hi=5,
            description="how many times the emit step may be retried when the "
                        "artifact does not pass its check",
        ),
        "review_attempts": Knob(
            3, "int", lo=1, hi=5,
            description="how many times the review gates may reloop before "
                        "stopping; defaults to the same as check_attempts",
        ),
        "check_timeout_s": Knob(
            180, "int", lo=10, hi=1800,
            description="inactivity limit for the brief's check (seconds of no output); "
                        "the command is stopped only when it has produced no stdout/stderr "
                        "for this many seconds, and the shared backstop is the absolute wall cap",
        ),
        "check_attempt_cap": Knob(
            8, "int", lo=0,
            description="hard cap on total check attempts including convergence grants; "
                        "0 or a value at or below check_attempts disables the extension",
        ),
        "fix_rounds": Knob(
            5, "int", lo=0, hi=10,
            description="hard cap on repair rounds; a round is granted while the run "
                        "makes progress (findings fixed or changed), and denied when "
                        "stuck or at this cap",
        ),
        "refusal_attempts": Knob(
            3, "int", lo=1, hi=10, frozen=True,
            description="consecutive refused emissions before the run stops",
        ),
        "judge_rereads": Knob(
            1, "int", lo=0, hi=3, frozen=True,
            description="how many times a round a judge whose verdict could not be read "
                        "is asked again, with no builder round, before its gate goes on "
                        "without it",
        ),
        "self_check_fixups": Knob(
            2, "int", lo=0, hi=5,
            description="how many times the self-check may send an attempt back to emit, "
                        "spending nothing, before the early stop spends it; a run gets "
                        "this many times check_attempts",
        ),
        "self_check_timeout_s": Knob(
            300, "int", lo=10, hi=600,
            description="inactivity limit for the self-check's tests (seconds of no output); "
                        "never more than a third of check_timeout_s",
        ),
        "builder_timeout_s": Knob(
            BUILDER_TIMEOUT_S, "int", lo=60, hi=43200, frozen=True,
            description="the most wall time the builder's model session may take (a "
                        "backstop: it is stopped sooner after 10 minutes with no model "
                        "output and no running command); its retry gets the same",
        ),
    }


class LoopLimits:
    """The build loop's limits that follow a run's knobs, for a `Mode` that calls
    `wire_build_loop` (mixed in before `Mode`).

    ``prepare_check``'s iteration limit follows the knobs (`prepare_check_iterations`), and
    the builder's session limit follows ``builder_timeout_s`` (`builder_timeout`), in the
    graph a run walks and in the state a lowered run (the spine) is given, so both
    runtimes get the same limits.
    """

    #: The gates whose iteration limits follow the knobs' values.
    _LIMITS = {"prepare_check": prepare_check_iterations}

    def graph(self) -> Graph:
        """The graph, with prepare_check's limit following the knobs."""
        graph = super().graph()  # type: ignore[misc]
        for name, limit in self._LIMITS.items():
            if name in graph.nodes:
                graph.nodes[name].max_iterations = limit(self.values())  # type: ignore[attr-defined]
        builder = graph.nodes.get("emit")
        if builder is not None and builder.retry is not None:
            builder.timeout_s = builder_timeout(self.values())  # type: ignore[attr-defined]
        return graph

    def state_dict(self) -> dict[str, Any]:
        """The state, with those limits following the knobs' values, so a lowered run (the
        spine) gets the limits the walker does."""
        state = super().state_dict()  # type: ignore[misc]
        for name, limit in self._LIMITS.items():
            node = state["graph"].get("nodes", {}).get(name)
            if node is not None:
                node["max_iterations"] = limit(self.values())  # type: ignore[attr-defined]
        node = state["graph"].get("nodes", {}).get("emit")
        if node is not None and node.get("retry") is not None:
            node["timeout_s"] = builder_timeout(self.values())  # type: ignore[attr-defined]
        return state


def wire_judged_qa(
    graph: Graph,
    *,
    back_to: str,
    report: str,
    runtime_rules: bool = True,
) -> None:
    """Add the QA-judging subgraph to *graph*: the probe rerun, the synthesis, the
    correction audit, and the one judge with its gate (C62).

    *runtime_rules* off leaves refactory's own runtime rule out of the judge's prompt
    (`judge_rule`): a package a create run builds has no walker or spine.

    ``rerun_probes`` → ``synthesize_qa`` → ``audit_corrections`` → ``overwatch`` (the
    judge) → ``read_overwatch`` → ``gate_judges``.

    The judge reads the synthesis, which lists every core finding with an id
    (`design_ops.design_findings`), and the correction audit. Its read gate asks it again,
    judge only, when its verdict could not be read or leaves a finding unaccounted for;
    ``gate_judges`` sends the builder one list (*back_to*, ``reloop``), or goes on to
    *report*.
    The caller adds its own edge into ``rerun_probes``. ``wire_reviews``
    (``authoring_evidence``) must run after this function: it adds the review context,
    the evidence map (the judge writes it) and the evidence reads to these nodes by name.
    """
    from refactory_dsh import delta_review, fix_tier
    from refactory_dsh.authoring_evidence import CORRECTION_SITES

    # ── the verifier's probe files, rerun by deterministic code (refactory_dsh.probe_rerun) ──
    graph.add(Node(
        "rerun_probes", "op", call="refactory_dsh.probe_rerun:rerun_probes",
        # Not reviews/verification.md: the verifier is optional, and a declared input
        # must exist on the spine. Its probe files are read from its workspace clone.
        writes=("reviews/probe-results.md", "reviews/probe-results.json"),
        produces=("probe_results",),
        resource_role="final_validation",
        notes="rerun each probe file the verifier wrote on the attempt in a scratch clone "
              "(120 s each, 600 s total, shared with the base rerun); the same probes "
              "run on the base in parallel for discrimination (wall-clock seconds in "
              "probe-results.json); a probe failing for the product is a blocking "
              "defect, one failing of its own error goes back to the verifier, a PROBED "
              "claim without a probe file of its own is unverified, a requirement "
              "no probe tells apart from the base is advisory",
    ))
    # A probe that failed of its own error goes back to the verifier once (C50).
    from refactory_dsh.probe_rerun import PROBE_REPAIR_PROMPT, REPAIR_NODE
    from refactory_dsh.verification import DESIGN_VERIFIER_TIMEOUT_S
    graph.add(Node(
        "gate_probes", "gate", evaluator="refactory_dsh.probe_rerun:gate_probes",
        reads=("reviews/probe-results.json",),
        writes=("reviews/probe-results.md", "reviews/probe-results.json"),
        produces=("probe_repair_ask", "probe_repairs_used", "probe_repairs_commit"),
        max_iterations=12,
        notes="a probe that failed of its own error (an import of a module it faked, a "
              "setup or name error in its own code) goes back to the verifier to repair, "
              "once an attempt; past that it is dropped with a note; never to the builder",
    ))
    graph.add(Node(
        REPAIR_NODE, "agent",
        retry=TIMEOUT_RETRY, outputs_only=True,
        workspace={"kind": "clone", "of": "attempt", "collect": "files"},
        prompt_template=PROBE_REPAIR_PROMPT,
        timeout_s=DESIGN_VERIFIER_TIMEOUT_S,
        reads=("reviews/probe-results.md",),
        writes=("reviews/probe-repair.md",),
        # Its reply (what it fixed in each probe): the rerun's table shows the repaired
        # probes themselves.
        produces=("probe_repair",),
        role="code_reviewer",
        resource_role="final_validation",
        notes="the verifier repairs its broken probes, in a clone of the attempt",
    ))
    # ── the reviews report, and the judge decides (refactory_dsh.judges) ──
    graph.add(Node(
        "synthesize_qa", "op", call=f"{OPS}:synthesize_qa",
        reads=("reviews/code-review.md", "reviews/qa.md", "reviews/verification.md",
               "check-record.json", "design.md"),
        writes=("reviews/qa-synthesized.md", FINDINGS_FILE),
        # It starts each round's judging: the last round's verdict is set aside and the
        # judge's rereads start again.
        produces=("qa", "qa_missing", "overwatch_rereads", "overwatch_reread",
                  "correction_audit", *delta_review.OVERWATCH_FACTS),
        notes="put this attempt's reviews, its check and its scope in one document, "
              "unread; an absent review is not a passed one",
    ))
    # The correction audit measures the sites the code reviewer named for each correction,
    # as evidence both judges read; it routes nothing. Code, before the judges, so that
    # neither judges without it.
    graph.add(Node(
        "audit_corrections", "op", call=f"{OPS}:audit_corrections",
        reads=("authoring-evidence.json", "reviews/code-review.md", "design.md"),
        writes=(CORRECTION_SITES, "correction-audit.json", "site-revert-results.json"),
        produces=("correction_audit",),
        resource_role="final_validation",
        notes="measure each correction's sites in the diff and their tests, as evidence "
              "for both judges",
    ))
    graph.add(Node(
        "overwatch", "agent",
        prompt_template=(OVERWATCH_PROMPT if runtime_rules
                         else OVERWATCH_PROMPT.replace(JUDGE_RULE, judge_rule(False)))
        + fix_tier.JUDGE_FIX_NOTE,
        # Not correction-audit.json: a declared input must exist on the spine, and a
        # correction audit a person skipped leaves none this round (synthesize_qa sets the
        # last round's aside). The prompt reads it when it is there.
        reads=("brief.json", "design.md", "reviews/qa-synthesized.md",
               "changes.diff"),
        writes=(judges.OVERWATCH_VERDICT,),
        produces=("overwatch",),
        # The one judge (C62): what holds the change back, and acceptance.
        notes="judge the reviews' findings, every one accounted for, verify acceptance "
              "with the correction audit as evidence, map every requirement to its "
              "evidence, and decide",
    ))
    graph.add(Node(
        "read_overwatch", "gate", evaluator=f"{OPS}:read_overwatch",
        reads=(judges.OVERWATCH_VERDICT,),
        writes=("reviews/overwatch-gate.txt",),
        produces=("overwatch_rereads", "overwatch_reread"),
        knobs=("judge_rereads",),
        max_iterations=4,
        resource_role="final_validation",
        notes="ask the judge again, once, when its verdict could not be read or leaves a "
              "finding unaccounted for; a dependency it says is unavailable stops the run",
    ))
    graph.add(Node(
        "gate_judges", "gate", evaluator=f"{OPS}:gate_judges",
        reads=(judges.OVERWATCH_VERDICT, "correction-audit.json", FINDINGS_FILE,
               "reviews/code-review.md", "reviews/qa.md", "changed-functions.json"),
        writes=("reviews/qa-gate.txt", "reviews/overwatch-gate.txt", "reviews/follow-ups.json",
                "reviews/follow-ups.md"),
        produces=("qa_gate", "overwatch_review", "draft_delivery", "qa_unresolved",
                  "overwatch_unresolved", "finish_rounds",
                  OPEN_FINDINGS_FACT, ROUNDS_USED_FACT,
                  *fix_tier.FACTS, *delta_review.FACTS,
                  *delta_review.OVERWATCH_FACTS),
        knobs=("fix_rounds",),
        max_iterations=6,
        notes="decide from the judge's verdict: what it holds the change back for, and "
              "any finding it left unaccounted for, goes to the builder as one list, or, at "
              "the review limit, on as a draft; unverified requirements and follow-ups go "
              "to the pull request",
    ))
    # ── internal edges ──
    graph.connect("rerun_probes", "gate_probes")
    graph.connect("gate_probes", "synthesize_qa", condition="proceed")
    graph.connect("gate_probes", REPAIR_NODE, condition="repair")
    graph.connect(REPAIR_NODE, "rerun_probes")
    graph.connect("synthesize_qa", "audit_corrections")
    graph.connect("audit_corrections", "overwatch")
    graph.connect("overwatch", "read_overwatch")
    # A judge-only reread: the verdict could not be read, or leaves a finding unaccounted
    # for, so the judge alone is asked again, with no builder round (`judge_rereads`).
    graph.connect("read_overwatch", "overwatch", condition="reread")
    graph.connect("read_overwatch", "gate_judges", condition="proceed")
    # ── boundary edges ──
    graph.connect("gate_judges", back_to, condition="reloop")
    graph.connect("gate_judges", report, condition="proceed")


#: What ``apply_corrections`` is told when the front may write a code spec behind the
#: design (`wire_build_loop`'s *codespec*; create's merged plan, C49, TEMPORARY): the spec
#: is corrected with the design until the builder has started, and left alone after.
CODESPEC_CORRECTIONS = (
    # Only before the builder's first attempt (no ``commit`` yet): after it the builder
    # works from its own attempt, and the spec is not read again.
    "{% if codespec == 'yes' %}{% if commit %}{% else %}"
    "The run also has a code spec, `codespec/` in the run directory: the planner's draft "
    "of the package, which the builder's first round starts from. Make the spec do what "
    "the corrected design says too, editing the spec files the corrections touch, and "
    "delete a spec file you cannot correct with confidence (the builder then writes it "
    "from the design). "
    "{% endif %}{% endif %}"
)


def wire_build_loop(
    graph: Graph,
    *,
    emit_prompt: str,
    report: str,
    deliver: Node,
    delivery_gate: Node,
    acceptance: str,
    defaults: Mapping[str, Any],
    values: Mapping[str, Any],
    emit_reads: tuple[str, ...] = DESIGN_EMIT_READS,
    pitfalls: bool = True,
    review_notes: Mapping[str, str] | None = None,
    report_writes: tuple[str, ...] = ("design.json",),
    report_produces: tuple[str, ...] = ("designed",),
    codespec: bool = False,
) -> None:
    """Add the build loop to *graph*: its nodes, its edges and its review wiring.

    The caller has added its front, and connects its approval gate to `ENTRY`
    (``pick_corrections``) once this returns. The loop ends at ``done``.

    The seams, where a mode that builds differs from design mode:

    - *emit_prompt*: the builder's prompt template (``emit``). The builder works in a
      clone of the last attempt (`BUILDER_WORKSPACE`) whatever the prompt says.
    - *report*: the ``report`` op's call (``module:function``), run after the judged QA
      passes, or for a draft.
    - *deliver* and *delivery_gate*: the delivery nodes, in that order between
      ``report`` and ``done``. The gate routes ``reloop`` back to the builder (through
      `ENTRY`) and ``proceed`` to ``done``. Design mode's open a pull request.
    - *acceptance*: the kind of check that decides acceptance, one of
      `ACCEPTANCE_KINDS`. The mode's prepare publishes it as the ``acceptance`` fact,
      which the check, the self-check and the builder's workspace read.
    - *emit_reads*: the run files the builder is given (`DESIGN_EMIT_READS` by default).
    - *pitfalls*: whether the code reviewer checks the change against the pitfalls a
      ``pitfalls_researcher`` wrote (``pitfalls.json``); a front without one passes False.
    - *review_notes*: a mode's own rules for a reviewer (`REVIEWERS`), added to the end
      of its prompt.
    - *report_writes* and *report_produces*: the report op's file and fact.
    - *codespec*: whether the front may write a code spec behind the design
      (`plan_step.CODESPEC`, create's merged plan, C49, TEMPORARY): ``apply_corrections``
      then corrects it with the design until the builder's first attempt. The mode's front
      publishes the ``codespec`` fact the prompt branches on; without a spec the prompt
      renders as before.

    *defaults* are the mode's knob defaults, from which ``prepare_check``'s iteration
    limit is set (`prepare_check_iterations`; a mode's ``graph`` follows the knobs'
    values), and *values* its knob values, from which the builder's session limit is
    set (`builder_timeout`). The mode declares `build_loop_knobs`.
    """
    if acceptance not in ACCEPTANCE_KINDS:
        raise ValueError(f"unknown acceptance check {acceptance!r}: the build loop knows "
                         + ", ".join(ACCEPTANCE_KINDS))
    extra = dict(review_notes or {})
    unknown = sorted(set(extra) - set(REVIEWERS))
    if unknown:
        raise ValueError(f"review notes for {', '.join(unknown)}, which are not reviewers: "
                         + ", ".join(REVIEWERS))
    from refactory_dsh import delta_review, fix_tier

    graph.add(Node(
        "emit", "agent",
        # A pending fix (a narrow round's items, or a self-check's failures) gets the short
        # fix prompt, in the builder's own resumed session where the runtime can (C51).
        prompt_template=fix_tier.emit_template(emit_prompt, acceptance),
        reads=tuple(emit_reads),
        writes=(repo_change.EMIT_FILE,),
        produces=("emit",),
        feedback_keys=("validation", "qa_gate", "overwatch_review"),
        workspace=dict(BUILDER_WORKSPACE),
        # Behaviour change: emit gains timeout_s and retry, which changes the
        # candidate id; runs in flight at this commit cannot be resumed.  The
        # spine reservation for the builder is its hard maximum twice (the retry
        # has the same) plus overhead and preparation.
        timeout_s=builder_timeout(values),
        retry=BUILDER_RETRY,
        knobs=("builder_timeout_s",),
        notes="make the change in a clone of the last attempt; its diff is the emission",
    ))
    graph.add(repo_change.materialise_node(
        call=f"{OPS}:design_materialise",
        # check.txt: at the refusal bound, the check's receipt is put back for the draft
        # (`design_ops._draft_for_stop`). updated-tests.json: what the builder says it
        # updated (`design_ops.note_updated_tests`).
        writes=("changes.diff", "changed-functions.json", "check.txt", UPDATED_TESTS),
        produces=("artifact", "files", "commit", "change", "emission_refused",
                  "changed_functions", "consecutive_refusals", "draft_delivery",
                  "updated_tests", "empty_emission_fingerprint"),
        knobs=("refusal_attempts",),
    ))
    # ── the check, beside the reviews ──
    # prepare_check settles the commit the check and the reviewers both see; the
    # check runs as a branch of the review fork and records its decision; gate_check
    # routes on it once the reviews are done, because a node inside a fork may not
    # send the run outside it.
    check_produces = ("validation", "check_attempts_used", "review_attempts_used",
                      "attempts_used", "runtime_evidence", "base_unavailable",
                      "check_failures_history", "check_blocker_history",
                      "convergence_extras_used", "convergence_granted", "inherited_failures",
                      "empty_emission_fingerprint")
    check_writes = ("check.txt", "validation.txt", "authoring-evidence.json",
                    "check-record.json", "test-guardedness.json", CHECK_VERDICT,
                    "timeout-output.txt",
                    *(PACKAGE_CHECK_WRITES if acceptance == "package" else ()))
    check_knobs = ("check_attempts", "check_timeout_s", "check_attempt_cap",
                   *(PACKAGE_CHECK_KNOBS if acceptance == "package" else ()))
    self_check_produces = (*check_produces, *repo_change.CHECK_PRODUCES,
                           "review_feedback", "review_baseline",
                           "self_check_fixup_count", "total_self_check_fixups_used",
                           "builder_tests", "draft_delivery",
                           "finish_rounds", "fix_now",
                           "resume_session_of")
    graph.add(Node(
        "prepare_check", "gate", evaluator=f"{OPS}:prepare_check", role="validation",
        resource_role="final_validation",
        reads=("brief.json",),
        writes=(*check_writes, *repo_change.CHECK_WRITES, CHECK_PREP, SELF_CHECK_RECORD),
        # A package run's reviewers run the package from a project view of the attempt
        # (`package_check.open_review_window`).
        produces=(*self_check_produces, *(("package_view",) if acceptance == "package" else ())),
        knobs=(*check_knobs, "self_check_fixups",
               "self_check_timeout_s", "fix_rounds"),
        # From the knobs, so the build loop's stop always comes first: 45 with the
        # defaults (`prepare_check_iterations`; `DesignMode.graph` follows the knobs).
        max_iterations=prepare_check_iterations(defaults),
        notes="settle the commit the check and the reviews see; every attempt's "
              "self-check runs the tests the change touches here (first or fix-up): "
              "a failure goes back to emit as a fix-up, spending no attempt and running "
              "no review; the full check runs beside the reviews in fork_qa; a limit "
              "stop with an applied commit and current check evidence goes to the "
              "report as a draft",
    ))
    graph.add(Node(
        "check", "op", call=f"{OPS}:check_beside_reviews", role="validation",
        resource_role="final_validation",
        reads=("brief.json", CHECK_PREP),
        writes=check_writes, produces=check_produces,
        knobs=check_knobs, max_iterations=8,
        notes="run the brief's check, in a sandbox, beside the reviews",
    ))
    graph.add(Node(
        "gate_check", "gate", evaluator=f"{OPS}:gate_check", role="validation",
        resource_role="final_validation",
        reads=(CHECK_PREP, CHECK_VERDICT, "reviews/code-review.md", "reviews/qa.md",
               "reviews/verification.md"),
        # It runs the whole check itself when no decision stands for this attempt.
        writes=(*check_writes, *repo_change.CHECK_WRITES),
        produces=(*check_produces, *repo_change.CHECK_PRODUCES, "draft_delivery",
                  "combined_sendback_count",
                  "finish_rounds", OPEN_FINDINGS_FACT, ROUNDS_USED_FACT,
                  *fix_tier.FACTS, *delta_review.FACTS),
        knobs=(*check_knobs, "fix_rounds"), max_iterations=8,
        notes="compose one send-back from check failures and review findings without "
              "spending an attempt; the combined send-back names every failing test "
              "and every review finding of the round; a failing check skips the judge "
              "by graph topology (gate_check → pick_corrections bypasses synthesize_qa → "
              "overwatch); at its limit, deliver "
              "the attempt as a draft marked check failing; when the check and all "
              "reviews passed, proceed",
    ))

    # ── design-v2's three reviews, in parallel, and the overwatch pass ──
    from refactory_dsh.verification import (DESIGN_VERIFIER_TIMEOUT_S, DESIGN_VERIFIER_PROMPT,
                                            RUNTIMES_SWEEP)
    graph.add(Node(
        "verifier", "agent",
        retry=TIMEOUT_RETRY, outputs_only=True,
        workspace={"kind": "clone", "of": "attempt", "collect": "files"},
        # A package has none of refactory's runtimes to sweep (`verification.RUNTIMES_SWEEP`).
        prompt_template=(DESIGN_VERIFIER_PROMPT if acceptance == "tests"
                         else DESIGN_VERIFIER_PROMPT.replace(RUNTIMES_SWEEP, ""))
        + BESIDE_CHECK_VERIFIER_NOTE + VERIFIER_ADVISORY_NOTE,
        timeout_s=DESIGN_VERIFIER_TIMEOUT_S,
        # Not test-guardedness.json: the check beside it writes that file.
        reads=("brief.json", "changes.diff", "changed-functions.json"),
        writes=("reviews/verification.md",),
        produces=("verification",),
        role="code_reviewer",
        resource_role="final_validation",
        notes="design-blind verification: apply the evidence log's methods "
              "to the brief, diff and repo; for each behaviour-changing requirement, "
              "revert the implementing hunk in the workspace clone, run the specific "
              "test, and report caught/not caught",
    ))
    graph.add(Node("fork_qa", "fork",
                   targets=("code_reviewer", "qa_director", "verifier", "check"),
                   optional_targets=("verifier",),
                   notes="start the code review, the QA director's live runs, the "
                         "advisory verifier and the binding check (C62)"))
    graph.add(Node(
        "code_reviewer", "agent",
        prompt_template=(
            ("## Pitfalls\n{{pitfalls}}\n\n"
             "Check the built change against every high-risk pitfall. A high pitfall "
             "the code contradicts is BLOCKING.\n\n" if pitfalls else "")
            + "Artifact directory (absolute): {{artifact}}\n"
            "Read and run the delivered files at this exact path; do not infer it "
            "from your working directory. {{change}}\n\n"
            "Brief: {{brief}}\n\n"
            "## The design\nRead the approved design from `design.md` in the run directory.\n\n"
            "## The emitted source\nRead what was emitted from `emit.txt` in the run directory. "
            "In a worktree it may edit or delete files rather than write them whole, so judge "
            "the result: the files at the artifact path, and the diff named above.\n\n"
            + REVIEWER_BASELINE
            + UPDATED_TESTS_NOTE
            # refactory's own test-writing rules (its runtimes and its CI's time budget):
            # design's, whose target is refactory or a repository like it, not a package's.
            + (TEST_REVIEW_RULES if acceptance == "tests" else "")
            + "You are the code reviewer. Read the delivered files against the design "
            "and the brief: is every file the design names present, does it do what "
            "the design says, and would it run? "
            # An artifact's input parsing (f622c6beef); a repository change has its own
            # review instructions (`authoring_evidence.REPO_CHANGE_REVIEW_INSTRUCTIONS`).
            "{% if deliverable_kind != 'repository_change' %}Trace input values through "
            "parsing to the delivered artifact: count/role binding, signs, units, and "
            "unsupported input must preserve the request or explicitly reject it. "
            "A matching number elsewhere in prose is not evidence for the requested "
            "field.\n\n{% endif %}" + HEALTH_DUTIES +
            "Record findings, and every command with its exact output, in "
            "`reviews/code-review.md`. A defect that would stop the artifact working, or "
            "anything above that fails, is written as BLOCKING: <path>: <description> "
            + FINDING_PATH_RULE + " A check you did not run is not a check that passed.\n"            + SEVERITY_RULE + " " + MARKER_RULE + "\n"
            "{{review_instructions}}\n"
            "Changed functions:\n{{changed_functions}}\n"
            + CORRECTION_SITES_RULE + "\n"
            + extra.get("code_reviewer", "")
        ),
        reads=("brief.json", "design.md", "emit.txt", *(("pitfalls.json",) if pitfalls else ()),
               "changed-functions.json"),
        writes=("reviews/code-review.md",),
        produces=("code_review",),
        notes="review the emitted files against the design, and run them: the person's "
              "files untouched, the README's command, every knob read (C62)",
    ))
    graph.add(Node(
        "qa_director", "agent",
        prompt_template=(
            "Artifact directory (absolute): {{artifact}}\n"
            "Read and run the delivered files at this exact path; do not infer it "
            "from your working directory. {{change}}\n\n"
            "Brief: {{brief}}\nThe check it must pass: {{check}}\n\n"
            "## The approved design\nRead the approved design from `design.md` in the run directory.\n\n"
            "## The plan\nRead the synthesis strategy from `strategy.json` in the run directory.\n\n"
            + REVIEWER_BASELINE
            + UPDATED_TESTS_NOTE
            + QA_LIVE_RUN
            + "You are the QA director. Design adversarial checks on the artifact — "
            "the cases a friendly reviewer would not try — and run them. Vary one "
            "semantic property at a time and inspect the actual output, not just "
            "the exit code. {% if deliverable_kind != 'repository_change' %}Include "
            "conflicting nearby numbers, unsupported counts, and alternative sign/unit "
            "encodings when the interface parses them. {% endif %}"
            "Accepted output must match the request; unsupported input must fail "
            "clearly without silently substituting a valid case.\n\n"
            "Coverage rule: every core requirement in the brief, and every runtime when the "
            "brief names both, must be covered by at least one probe you actually run, "
            "reported with the exact command and its output. A requirement with no run "
            "probe is NOT_VERIFIED.\n\n"
            "Write "
            "`reviews/qa.md` with each check and its exact result. Anything that "
            "breaks an ask in the brief is written as BLOCKING: <path>: <description> "
            + FINDING_PATH_RULE + "\n"
            + SEVERITY_RULE + " " + MARKER_RULE + "\n"
            "{{review_instructions}}\n"
            "Changed functions:\n{{changed_functions}}\n\n"
            + extra.get("qa_director", "")
        ),
        reads=("brief.json", "design.md", "strategy.json",
               "changed-functions.json"),
        writes=("reviews/qa.md",),
        produces=("qa_review",),
        notes="attack the artifact against the brief",
    ))
    graph.add(Node("join_qa", "join",
                   sources=("check", "code_reviewer", "qa_director", "verifier"),
                   notes="wait for the check, the two reviews and the verifier"))
    graph.add(Node(
        "report", "op", call=report,
        writes=tuple(report_writes),
        produces=tuple(report_produces),
        notes="summarise what was designed",
    ))
    # After the report, so only a run whose reviews passed and whose sign-offs held
    # reaches anything outside it (#350), or a draft: a limit stop with an applied
    # commit and current check evidence (`design_ops._draft_for_stop`).
    graph.add(Node(
        "pick_corrections", "gate", evaluator=f"{OPS}:pick_gate_corrections",
        produces=("gate_corrections", "design_corrections_applied",
                  "requirements_and_corrections", CORRECTIONS_PICKED),
        max_iterations=2,
        notes="deterministically extract the person's corrections to the approved design "
              "from the ledger, after the approval and on every send-back to the builder; "
              "skip the agent when none is new",
    ))
    graph.add(Node(
        "apply_corrections", "agent",
        prompt_template=(
            "Read `design.md` from the run directory.\n\n"
            "The person gave the following corrections when approving the design, or "
            "since:\n\n"
            "{{gate_corrections}}\n\n"
            "Update `design.md` so that every part of it the corrections touch says what "
            "they say: the heading (H1), ## Summary, ## Changes and ## Tests, and any "
            "optional section the design has (such as ## Rule and sites or ## Docs) "
            "whose wording, example text or file list a correction replaces or adds "
            "to. Leave no part stating what a correction overrides, because the "
            "builder reads the whole document. Keep the sections the corrections do "
            "not touch as they are, and keep the document's section headings and "
            "structure. Then add a `## Corrections at approval` section, or bring the "
            "one the design has up to date: one bullet "
            "per correction, quoting it and naming the section(s) of the design that "
            "now carry it. Write the updated `design.md`. "
            + (CODESPEC_CORRECTIONS if codespec else "")
            + "Return a short message listing what was changed."
        ),
        reads=("design.md",),
        writes=("design.md",),
        notes="revise design.md with the person's corrections before the builder runs",
    ))
    # The delivery nodes are the mode's (design's open a pull request): the gate after them
    # routes `reloop` back to the builder and `proceed` to done.
    graph.add(deliver)
    graph.add(delivery_gate)
    graph.add(Node(
        "done", "op", call="refactory_dsh.design_ops:noop",
        notes="terminal node after delivery succeeds",
    ))

    # Every send-back to the builder goes through pick_corrections, so a correction the
    # person gives after the approval is applied to design.md before the builder's next
    # round (dm-226); with nothing new it skips straight to emit.
    graph.connect("pick_corrections", "apply_corrections", condition="proceed")
    if acceptance == "package":
        # The success author (C55, advisory) starts before the builder's first round, from
        # the success condition as the person approved it, corrections applied, and works
        # beside the build; a later round starts it again only when that changed.
        graph.add(Node(
            "start_success_author", "op", call="refactory_dsh.success_author:start",
            reads=("brief.json", "design.md"), writes=("brief.json",),
            produces=("success_author",),
            knobs=("platform_cases", "success_author", "sample_knobs"),
            notes="start the success author, detached, outside the run directory: it "
                  "writes cases of the brief's success condition from the brief and the "
                  "design's success check, never the package",
        ))
        graph.connect("pick_corrections", "start_success_author", condition="skip")
        graph.connect("apply_corrections", "start_success_author")
        graph.connect("start_success_author", "emit")
    else:
        graph.connect("pick_corrections", "emit", condition="skip")
        graph.connect("apply_corrections", "emit")
    graph.connect("emit", "materialise")
    graph.connect("materialise", "prepare_check")
    graph.connect("prepare_check", ENTRY, condition="reloop")
    graph.connect("prepare_check", "fork_qa", condition="proceed")
    graph.connect("prepare_check", "report", condition="draft")
    graph.connect("fork_qa", "join_qa")
    # No explicit edge from the verifier to join_qa:
    # the fork→join drains all targets (forwardWalk adds fork targets),
    # and join_qa.sources includes it for uncompleteBetween on reloop.
    # An explicit edge would cause advance() to add join_qa to the cursor
    # when one branch completes, before the other branches finish.
    graph.connect("join_qa", "gate_check")
    wire_judged_qa(graph, back_to=ENTRY, report="report",
                   runtime_rules=acceptance == "tests")
    graph.connect("gate_check", ENTRY, condition="reloop")
    graph.connect("gate_check", "rerun_probes", condition="proceed")
    graph.connect("gate_check", "report", condition="draft")
    graph.connect("report", deliver.id)
    graph.connect(deliver.id, delivery_gate.id)
    graph.connect(delivery_gate.id, ENTRY, condition="reloop")
    graph.connect(delivery_gate.id, "done", condition="proceed")
    from refactory_dsh.authoring_evidence import wire_reviews
    wire_reviews(graph, check_beside=True, audit_node="overwatch", judge_nodes=("overwatch",))
    narrow_reviews(graph)


def narrow_reviews(graph: Graph) -> None:
    """In a narrow round (C51, `fix_tier`), each reviewer re-reviews only the items it
    raised, against the fix diff, and the verifier has nothing to do. In a delta round,
    reviewers get their prior findings by ID and must answer fixed/not_fixed/rebutted.
    Wrapped around the whole prompt once `wire_reviews` has added its context, so a narrow
    round's prompt carries none of the full review's."""
    from dataclasses import replace

    from refactory_dsh import fix_tier
    from refactory_dsh.delta_review import RISKIEST_FIRST, delta_reviewer_prompt_full

    for name in fix_tier.REVIEWERS:
        node = graph.nodes[name]
        extra = QA_LIVE_RUN if name == "qa_director" else ""
        # Layer: fix_tier (narrow) wraps the full prompt, then delta wraps the result.
        fix_wrapped = fix_tier.reviewer_template(
            name, node.prompt_template, node.writes[0], fix_extra=extra)
        graph.nodes[name] = replace(node, prompt_template=delta_reviewer_prompt_full(
            name, fix_wrapped, node.writes[0]))
    idle = {"verifier": ("reviews/verification.md",
                         "the line `A fix round: the verifier did not run.`", "")}
    for name, (writes, line, who) in idle.items():
        node = graph.nodes[name]
        graph.nodes[name] = replace(node, prompt_template=fix_tier.idle_template(
            node.prompt_template, writes, line, who))
