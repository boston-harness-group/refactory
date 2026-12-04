"""create-mode: a mode whose output is a whole package.

Internal entry point.  The public way to run create mode is ``refactory ceo``
or ``refactory create`` (the CLI).  ``python -m refactory_dsh.create`` is the
walker's direct entry point, kept for debugging and the test suite.

Creating a mode is the same shape as building any artifact: research, an approved
strategy and design, then design mode's build loop (`build_loop.wire_build_loop`), the
same nodes and ops design runs, with a package's acceptance check:

    prepare -> survey -> research -> strategy -> review -> design -> the claims check (an
    edit) -> the design review -> gate_strategy (the person approves design.md; a send-back
    is sorted: the document is revised, the approach planned again, or research redone)
    -> the build loop: pick_corrections -> emit (a workspace builder) ->
    materialise -> prepare_check (the structural package check) -> the reviews beside
    the package check (structure, smoke, empty input) -> gate_check -> the QA judge ->
    the overwatch -> report -> install -> done

The package is built in the run's own scratch repository (`package_delivery`), each
attempt a commit, checked on a view of that commit (`package_check`), and installed in
the person's project only once its reviews and judges pass. Every send-back goes to the
builder within the loop's bounds; what no builder can fix stops the run with its reason.

The check is deterministic. A model's package is parsed, its graph is built in a
subprocess, every call it names is resolved, and its score is checked to be real; then
it runs on the brief's samples, on copies, with its input empty and on the cases the
package declares to tempt a false success (`adversarial`).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from refactory_dsh import build_loop, design_contract, plan_step, registry, repo_change, steering
from refactory_dsh.paths import project_root, project_for_nodes, scoped_project
from refactory_dsh.create_ops import (API_FILE, CREATE_RESEARCH_SCHEMA, CREATION_DIRECTIVE,
                                      REFERENCE_FILE, STRATEGY_SCHEMA, STRATEGY_SENDBACKS_CAP,
                                      SURVEY_FILE)
from refactory_dsh.design import (COVER_EVERY_ASK, RESEARCH_DIRECTOR_ROLE, RESEARCH_DIRECTOR_SPAWN,
                                  RESEARCH_DIRECTOR_WRITE, STRATEGY_DIRECTOR_ROLE)
from refactory_dsh.build_loop import (ACCEPTANCE_BASELINE, TEST_SCOPE, WORKSPACE_INTRO, WORKSPACE_STOP,
                                      build_loop_knobs, wire_build_loop)
from refactory_dsh.model import DEFAULT_TIMEOUT_S
from refactory_dsh.design_ops import DESIGN_RELOOP_SCOPES, reloop_classifier_prompt
from refactory_dsh.sandbox import DEFAULT_MODEL_SMOKE_TIMEOUT_S
from refactory_dsh.nn import Graph, Knob, Mode, Node, RunResult

OPS = "refactory_dsh.create_ops"

#: What an edit's design writer is told about citing the package it revises, so design's
#: claims check can confirm each claim (C36-3; design's wording, said of a package).
REVISION_CLAIMS = (
    "Claims about the package being revised use the subject-at-citation-quote form, with "
    "paths as the reference package lists them: `name()` at `modes/x.py:42`: "
    "`def name(self):`. The subject names the function, attribute or class; the quote is "
    "the line at that position. This form is mechanically checked, and a claim the check "
    "cannot confirm is shown to the person who approves the design.\n\n"
)

#: How create's gate sorts a send-back (`design_ops.reloop_classifier_prompt`, C36-8):
#: the document (design's wording), the approach, planned again from what was learned,
#: or new research first.
CREATE_RELOOP_SCOPES = (
    DESIGN_RELOOP_SCOPES[0],
    ("approach", "the feedback rejects or changes the chosen approach, the graph, its nodes "
                 "or knobs, its score, what it will or will not do, or how the strategy is "
                 "written — what the research found is enough to answer it."),
    ("research", "the feedback says something must be learned first: a question the research "
                 "did not ask, a source or package it did not read, or a finding it got "
                 "wrong."),
)

#: What the QA director is told about running the built mode beyond smoke.
QA_RUN_RULE = (
    "Run the built mode through its public interface at least twice beyond "
    "smoke, each on a COPY of the inputs (never the person's originals):\n"
    "(a) a fresh input you construct that differs from the sample — a second "
    "report, a variant repo, a different data file — exercising the same entry "
    "point smoke uses (`sandbox.smoke` or the package run path);\n"
    "(b) the brief's literal input form — for example a plain folder when the "
    "brief gives a folder, not a git repo.\n"
    "Record each command and its full output. Check the result against the "
    "brief's asks. Checksum (`sha256`) the person's real inputs and the copy each run "
    "gets, before and after it: a change to either breaks rule (d) below.\n"
)

#: Coding-tool checks the QA director must run when they apply.
QA_CODING_TOOL_RULE = (
    "Coding-tool checks (run each that applies):\n"
    "- If the mode has its own check or gate, show that the check FAILS on a "
    "deliberately wrong answer; a check that passes on wrong output is BLOCKING.\n"
    "- Show that model-written code never receives the person's real path; "
    "it must receive a copy. Any real path in a model-written command is BLOCKING.\n"
    "- Turn each claim in the README or report, and each stated constraint, into a probe "
    "and run it. A rule said only in a prompt (\"do not edit tests\") or a test guard that "
    "misses conftest.py or pytest config is unbacked: BLOCKING when an ask relies on it.\n"
)

#: How a reviewer runs the package: it is installed nowhere until the reviews pass, so
#: each review round has a project view of the attempt (`package_check.open_review_window`).
PACKAGE_VIEW_NOTE = (
    "\n## Running the package\n"
    "The artifact directory is the package's root. It is not installed in the person's "
    "project until the reviews pass: run it as a person would from the project view "
    "{{package_view}}, where it is `.factory/packages/{{name}}` and the person's project "
    "is linked in around it (set `REFACTORY_PROJECT={{package_view}}`, and run from "
    "there). The package check runs beside you: its smoke runs the mode on the brief's "
    "samples and with its input empty, and its receipts (`smoke.json`, "
    "`empty-input.json`) are in the run directory once it is done; what it could not be "
    "sure of is in `package-advice.md` there: check each item.\n"
)

#: What create's QA director adds to the build loop's: run the built mode beyond the smoke.
QA_DIRECTOR_PACKAGE_NOTE = (
    PACKAGE_VIEW_NOTE + "\n" + QA_RUN_RULE + "\n"
    "Use the smallest input that exercises the mode (one item, one short sentence, one "
    "tiny file). The run time is part of the cost; large inputs waste it without better "
    "coverage.\n\n"
    + QA_CODING_TOOL_RULE
)

#: How a Task-bound or data-fed harness takes its items, stated once (create's and
#: create_fast's emit prompts). Rendered only when the run's harness has a `data` node:
#: `prepare` publishes ``data_node`` as "yes" when a Task is named or a data node asked
#: for (`create_ops._binding_metadata`).
TASK_BINDING_RULES = (
    "{% if data_node == 'yes' %}"
    "## The Task and the `data` node\n"
    "A harness is for a class of work, not for one instance of it. When a "
    "Task is bound, the harness reads its input from that Task's item — the "
    "`data` node writes `current_item.json` before each pass — or accepts "
    "it as one of the declared inputs below, and it must not hardcode a "
    "single sample. Bound to a Task, the mode accepts that Task's per-item prompt as its "
    "input and produces what its `verify()` scores, and the graph's start node is the "
    "`data` node, whose `subgraph_entry` and `subgraph_exit` delimit the per-item "
    "subgraph. The "
    "`data` node is the input port and stays feedable at "
    "run time: declare `task_ref`, or `source_path` with a `source_format` "
    "of `directory`, `jsonl` or `csv`, and never `inline_items`. Any item "
    "of the class may arrive, with whatever path or fields it names, so "
    "assume nothing about a particular one. Treat the Task input's documented JSON "
    "values and strings as data; do not reject ordinary quoted prose just because it "
    "resembles Python syntax.\n\n"
    "A Task-bound `data` node should declare a `data_parallelism` knob "
    "(`nn.Knob(8, \"int\", lo=1, hi=64, frozen=True, description=\"concurrent items\")`) "
    "and set `parallelism_knob=\"data_parallelism\"` on the node, with the knob in its "
    "`knobs` tuple, so items run concurrently. Use default 1 instead when items share one "
    "mutable target (e.g. a repo-change tool editing one checkout) or the brief says "
    "serial; write the reason in the knob description.\n\n"
    "{% endif %}"
)

#: What a harness's code must hold to (create's emit prompt, kept for the build loop's).
#: Protecting ungraded deliverables with invariants() and refusing missing input are the
#: API's to say (`create_ops.API`, the ``api`` fact both emit prompts show).
HARNESS_RULES = TASK_BINDING_RULES + (
    "If the required content is absent, fail or retry instead of publishing "
    "a success-shaped fallback. Content checks should enforce "
    "the promised structure and substantive content. Identify unresolved "
    "fields in their actual template context; punctuation, braces, or "
    "ordinary words alone are not evidence of a placeholder. Keep guards "
    "small and specific to a stated contract violation.\n\n"
)

#: Where a package's files go and what it must hold (create's emit prompt, for a builder
#: that writes files in its workspace instead of emit.txt blocks).
PACKAGE_RULES = (
    "## The package\n"
    "Your workspace's root is the **package's own root**: the manifest is exactly "
    "`__init__.py` there, not `{{name}}/__init__.py`, not "
    "`refactory/refactory_packages/{{name}}/__init__.py`, and not "
    "`.factory/packages/{{name}}/__init__.py`. The package is installed where it belongs; "
    "a path that repeats its directory buries the package inside itself. Write "
    "`__init__.py` (with `PACKAGE = nn.Package(...)` and `INPUTS`, the tuple of knobs that "
    "name the person's inputs, `()` if none), a `README.md`, the ops module, and "
    "any module the ops or the mode need (the README as below). A mode that changes a "
    "repository through `repo_change` says under its outputs that the change lands in the "
    "run folder's `result/` (`changes.patch`, and the changed files under `result/files/`; "
    "`result.json`'s `apply` says how to apply them) and that the target is only read, "
    "unless `branch_in_target` is on. Use the declared ops "
    "module path in every `call` and `evaluator`.\n"
    "{% if revision_of %}A revision starts from the package it revises, already in your "
    "workspace: change only what the brief asks for, with targeted edits, and keep every "
    "other file as it is, its README, data and other non-Python files included. Remove a "
    "file only when the brief asks for it to go.\n{% endif %}\n"
)

#: The README every built package carries (create's and edit's builder prompts, through
#: `BUILT_TOOL_RULES`): run from the project folder, and where the results land, because
#: a person who reads only the README must be able to run the mode and find what it made.
#: `ending.results_line` says the same about the run folder when a create run ends.
README_OUTLINE = (
    "## The README\n"
    "Write `README.md` to this outline (the headings may be worded differently, the "
    "content not):\n"
    "```markdown\n"
    "# {{name}}\n"
    "<what the mode does, in a paragraph>\n\n"
    "## How to run it\n"
    "From the project folder, or any folder inside it (refactory finds the package in the "
    "project's `.factory/packages/`):\n"
    "`refactory ceo {{name}}/<mode> --knob <name>=<value>`\n"
    "<each knob it needs, and what it means>\n\n"
    "## Outputs\n"
    "Each run writes to its run folder, `.factory/interactive/{{name}}-<mode>/` in the "
    "project unless `--workdir` names another: <the files it writes there, and what each "
    "holds>.\n\n"
    "## Limits\n"
    "<what it does not do>\n"
    "```\n"
    "The run command takes only knobs the mode declares; there is no `refactory run`.\n\n"
)

#: What a built tool must guarantee, so it never lies about success (C33): in create's and
#: edit's builder prompts (and their fast variants'), beside `BUILT_TOOL_REVIEW` for the
#: reviewers. The package check enforces (d), the cases and the run command.
BUILT_TOOL_RULES = (
    "## What the built tool must guarantee\n"
    "- (a) It checks the brief's success condition itself and reports failure when it does "
    "not hold. No proxy: \"pytest passed\" or exit 0 is not the condition (a migration "
    "finds every remaining old call by name, whatever import brought it in).\n"
    "- (b) A step, test or check that errors (an exception, a collection error) is "
    "reported as an error: never as success, never as a detected defect.\n"
    "- (c) What it produces (tests, checks, patches) works in the person's own repo and "
    "CI: normal imports and pytest's `tmp_path`, no hard-coded sibling folder or run path.\n"
    "- (d) It never writes into its inputs (no `git init`, commit, chmod or edit there): it "
    "works on a copy or scratch repository and hands back files, a patch or a branch. "
    "The package check runs it on copies and sends back any write into them.\n"
    "- (e) It touches only its own run folder. The run copies each input in `INPUTS` into "
    "the run and points its knob at the copy (a repo_change `target` at the run's snapshot or "
    "clone); never reach the person's original by any other route. A script the person "
    "gives (a reproducer, a check) may write: run it only on the run's own copy (the "
    "snapshot, clone or worktree inside the run). Its agents may write only inside their run "
    "folder (the run refuses writes anywhere else, and reads of other runs' folders) and "
    "use `$TMPDIR`, which is inside the run, never a fixed `/tmp/...` path. Their commands "
    "have no network unless `__init__.py` declares `NETWORK = True` (outbound only, for an "
    "agent that must install or fetch); the person's credentials are hidden from them. "
    "Give an agent "
    "what it needs as a declared read or in its prompt, never by having it search. The "
    "package check runs the mode with each input script swapped for a probe, and sends "
    "back a run on the person's folder or an agent that reached outside its run.\n"
    "- (f) Read every knob; a retry limit is a knob, compared with `ctx.attempt` (from 1). "
    "A mode that changes files declares `output_scope` (globs).\n\n"
    "## Test and script verdicts\n"
    "Decide a verdict on a Python test or script failing with `refactory_dsh.outcomes`, "
    "never its exit code: a crash exits 1 too.\n"
    "```python\n"
    "from refactory_dsh.outcomes import run_tests, run_script\n"
    "t = run_tests([\"tests\"], cwd=repo, python=py, judge=[\"tests/test_new.py::test_new\"])"
    "  # .failed_for_the_right_reason\n"
    "s = run_script([py, \"check.py\"], cwd=repo)  # .crashed, .failed_on_purpose\n"
    "```\n"
    "Only judged tests count. `py` is the target's Python. Other runners: use the exit "
    "code, and check the success condition itself.\n"
    "A tool acting on a claim (brief.json's `claim`) checks it on the original first, before "
    "any agent: `outcomes.record_claim(..., outcomes.BEFORE, ...)`, then `AFTER` on the "
    "result; when it does not hold, it returns `outcomes.not_reproducible` and changes "
    "nothing.\n\n"
    "## Adversarial cases\n"
    "A new package declares one or two cases that tempt a false success for this brief "
    "(an edit keeps and updates its package's): a crashing check for a check writer, an "
    "unusual import or call form for a migration, a non-reproducing report for a patcher. "
    "Write them in `adversarial_samples.json` at the package root as a JSON list of "
    "`{\"name\", \"why\": <the false success it tempts>, \"knobs\": {<knob>: <value>}, "
    "\"expect\": \"fail\" | \"no_success\"}`; a value starting `./` is a small, non-empty "
    "fixture you ship in the package. `fail`: the run must stop with an error; "
    "`no_success`: it errors or finishes scoring 0 or below. When the brief binds a Task "
    "(`task_ref`), do NOT write adversarial cases: the Task's scorer decides success, the "
    "harness has no scoring logic of its own, and no case can tempt a false success. "
    "The package check runs each "
    "on copies and sends back a mode that claims success on one. A case that finds a "
    "defect is locked for the rest of the run: fix the tool, never the case; a locked "
    "case changed or removed comes back to you. New cases may still be added.\n"
    "Beside the reviews the package check also runs cases of the platform's own, on "
    "copies of the brief's sample, which you never see: the input's code made to crash "
    "on import (the mode must not report success on a check that crashed), an unrelated "
    "failing test added beside the input's tests (the mode must leave it alone, and it "
    "must not raise the result), and the mode run again on its own result (where the "
    "condition already holds it changes nothing and reports nothing to do). They are "
    "advice for the reviewers and the person. A family that does not fit your tool (a "
    "formatter that rewrites every test too, a reporter of crashing suites) is declared "
    "in `platform_cases_not_applicable.json` at the package root, "
    "`{\"<crash|noisy_baseline|already_holds|noisy_already_holds>\": \"<why>\"}`; the "
    "reviewers judge the reason.\n\n"
    + README_OUTLINE
)

#: The reviewers' half of `BUILT_TOOL_RULES` (`wire_build_loop`'s ``review_notes``).
BUILT_TOOL_REVIEW = (
    "\n## Honest built tools\n"
    "Each of these, broken, is BLOCKING against the file that breaks it: (a) the mode "
    "checks the brief's success condition directly and refuses to report done when it does "
    "not hold (a proxy such as \"pytest passed\" is a finding); (b) a crash or error is told "
    "from a real failure and never counted as success or as detection (raise one on "
    "purpose and see it reported as an error); (c) the tests, "
    "checks or patches it produces work in the person's own repo and CI (normal imports, "
    "pytest `tmp_path`, no hard-coded sibling paths: run one from a fresh copy of the repo "
    "to see); (d) it never writes into its inputs; (e) it runs the person's scripts only on "
    "the run's own copy, never on the path the person named, and its agents never search "
    "outside their run, read other runs or write a fixed `/tmp` path. "
    "`adversarial_samples.json` must hold one "
    "or two cases matched to the brief that tempt a false success (a crashing check, an "
    "unusual import or call form, a report that does not reproduce); a missing, trivial or "
    "off-brief case is a finding. A Python test or script verdict read from an exit code "
    "a crash could also give, not from `refactory_dsh.outcomes`, is a finding. (e) A tool "
    "acting on a claim checks it on the original before any change, keeps both checks "
    "through `outcomes`, and stops with \"not reproducible\" when it does not hold. (f) Its "
    "knobs are read, its retry limits are knobs, and its change stays in `output_scope`. The "
    "README's run command is `refactory ceo {{name}}/<mode> --knob <name>=<value>`, run "
    "from the project folder; a README that does not say so, or does not say where a run's "
    "results land (its run folder, `.factory/interactive/{{name}}-<mode>/`, and the files "
    "there), is a finding. A "
    "family declared in `platform_cases_not_applicable.json` with a reason that does not "
    "hold for this tool is a finding.\n"
)


#: The strategy's job: create's ``synthesize_strategy``'s, and the first file of the merged
#: ``plan`` step's (`plan_step`, C49).
STRATEGY_TASK = (
    "Compile the perspectives into one plan, the strategy. " + COVER_EVERY_ASK
    + "Then decide the approach: consider at least two, say why the one you chose wins, "
    "say what it will not do, name the existing mode it is closest to, and "
    "describe the graph you intend to write.\n\n"
    "The research detail files (`research/*.md`) and strategy detail "
    "files (`strategy/*.md`) are available as reads. Each carries finding "
    "ids (`FND-<slug>-<n>`). Include a `findings` field in the strategy "
    "mapping every finding id to the node or knob that handles it, or "
    "`[set-aside: reason]`.\n\n"
)

#: The design's job: create's ``design`` step's, and the merged ``plan`` step's second
#: file (`plan_step`, C49).
DESIGN_TASK = (
    "Read the API and write the design for the package: every "
    "operation, every node, every knob, and what score() reads. Be concrete "
    "and complete — the next step writes the code from your design alone. "
    "For each required deliverable, name its meaningful content, producer, "
    "run-time check, and whether score() measures it. A placeholder or "
    "same-named fallback is not the "
    "requested output. Design for the whole class of work, not for one "
    "sample."
    "{% if data_node == 'yes' %} When a Task is bound, the harness reads its "
    "input from that Task's item or accepts it as a declared input. The `data` "
    "node is the harness's input port, so its items come from the Task it binds "
    "or from a `source_path` with a `source_format` at run time, never from a "
    "list baked into the graph.{% endif %}\n\n"
)

#: design.md's layout, said of a package: the build loop's steps read its sections
#: (apply_corrections, the QA synthesis, the restore guard).
DESIGN_LAYOUT = (
    "{% if revision_of %}" + REVISION_CLAIMS + "{% endif %}"
    + design_contract.prompt_contract(design_contract.PACKAGE_WORDING)
    + "\nThe person who approves the design reads it before anything is "
    "built: keep it short.\n"
)

#: The merged plan's code spec (`plan_step.CODESPEC`, C49, TEMPORARY): with the switch
#: on, the package drafted file by file, the builder's starting point; off, the one line
#: that says so (the plan writes every output it declares).
CODESPEC_TASK = (
    "\n{% if codespec == 'yes' %}"
    "## 2. The code spec: `" + plan_step.CODESPEC + "`\n"
    "Write the package as you intend it under `" + plan_step.CODESPEC + "`, laid out as the "
    "package's root (`" + plan_step.CODESPEC + "__init__.py`, the mode and ops modules, "
    "`" + plan_step.CODESPEC + "README.md`, `" + plan_step.CODESPEC
    + "adversarial_samples.json`): complete, runnable files that do what the strategy says, "
    "not outlines or signatures. {% if revision_of %}For a revision, draft only the files "
    "it adds or changes, each whole, as it will read after the change. {% endif %}The builder copies them into its workspace as its "
    "starting point, then runs the package check and fixes what fails. No reviewer checks "
    "them: the spec is a head start, never a requirement, so it holds to the same rules "
    "as the package, the API, the reference package and the acceptance baseline above, "
    "and these:\n\n"
    + BUILT_TOOL_RULES
    + "Put what you could not settle in `" + plan_step.CODESPEC + plan_step.CODESPEC_NOTES
    + "`, which is not a package file. Then write the design from the spec: every file "
    "in the spec is named in the design's `## Changes`, and every file named there is in "
    "the spec.\n"
    "{% else %}"
    "## 2. `" + plan_step.CODESPEC + plan_step.CODESPEC_NOTES + "`\n"
    "This run has no code spec: write `" + plan_step.CODESPEC + plan_step.CODESPEC_NOTES
    + "` with the one line `" + plan_step.NO_CODESPEC + "` and nothing else under `"
    + plan_step.CODESPEC + "`.\n"
    "{% endif %}"
)

#: The merged ``plan`` step's prompt (`plan_step`, C49, TEMPORARY until the A/B decides):
#: synthesize_strategy's inputs and design's, then both their jobs in one session, the
#: strategy first and the design written from it. Each file's contract is unchanged, so
#: the review (`create_ops.review_design`), the design checks and the gate read them as
#: they read the two steps' files.
PLAN_PROMPT = (
    "{{intent}}\n\n"
    "Package name: {{name}}\nBrief: {{brief}}\n\n"
    "## The class of work this harness is for\n{{class_of_work}}\n\n"
    "## What already exists\n{{survey}}\n\n"
    "## What the research found\n{{research}}\n\n"
    "## The perspectives\n{{strategy_plan}}\n\n"
    "## What went wrong last time\n{{design_review}}\n\n"
    "## What the design checks found\n{{design_review_feedback}}\n\n"
    "## Approval gate feedback\n{{gate_strategy_feedback}}\n\n"
    "{{gate_revision_instruction}}\n\n"
    "## What this mode must take as input\n{{requires_input}}\n\n"
    "## API\n{{api}}\n\n"
    "## Reference package\n{{reference}}\n\n"
    + ACCEPTANCE_BASELINE
    + "You plan the package in one step and write, in the run directory, the strategy, "
    "{% if codespec == 'yes' %}then the code spec, {% endif %}then the design written from "
    "{% if codespec == 'yes' %}them{% else %}it{% endif %}. They must agree: every node, "
    "knob and file the design names is the strategy's. When your earlier files exist (your "
    "execution contract's `set_aside` names where), start from them and change only what "
    "the feedback above asks for; when the instruction above says to revise design.md "
    "only, write strategy.json back exactly as your earlier copy holds it.\n\n"
    "## 1. The strategy: `strategy.json`\n"
    + STRATEGY_TASK
    + STRATEGY_SCHEMA.replace("Write one JSON object and nothing else:",
                              "Write `strategy.json` as one JSON object and nothing else:", 1)
    + CODESPEC_TASK
    + "\n## 3. The design: `" + plan_step.PLAN_DESIGN + "`\n"
    "Once the strategy passes its review, this file becomes design.md, the document the "
    "person approves. To revise the design, read design.md when it exists and write the "
    "revision here.\n\n"
    + DESIGN_TASK
    + DESIGN_LAYOUT
    + "\n## Claims check feedback\n{{claims_check_feedback}}\n\n"
    "Return a short message naming the files you wrote."
)


#: What every package builder runs before it stops (`package_check.COMMAND`).
_PACKAGE_STRUCTURE_CHECK = (
    "Before you stop, run `refactory-package-check` and fix what it reports: it checks "
    "the package's files, README, graph and contracts without running it. "
)
_SAMPLES_AS_GIVEN = (
    "So write it to take the brief's samples as they are, in the form the brief gives "
    "them. "
)

#: How create's builder checks its package before it stops, and what the run checks next:
#: the whole package check as its self-check, before any review
#: (`design_ops._package_self_check`). That check, not the builder, proves the mode
#: catches what it should: it runs the adversarial cases and the empty input.
PACKAGE_SELF_CHECK = (
    TEST_SCOPE + _PACKAGE_STRUCTURE_CHECK
    + "As soon as you stop, the run itself runs the mode on the brief's samples (on "
    "copies, with a model), with its input empty, on its adversarial cases and with its "
    "input scripts swapped for a probe, all at once, before any review: a mode that fails "
    "there, reports success on one of its cases, runs a script on the person's folder or "
    "whose agent reaches outside its run, comes back to you to fix. " + _SAMPLES_AS_GIVEN
    + "Never run the mode on the person's input itself.\n"
)

#: The fast builder's: its focused check (`fast_ops.focused_check`, the whole
#: `package_check.check`) runs the samples, the empty input and the adversarial cases at
#: once, before its focused QA.
PACKAGE_SELF_CHECK_FAST = (
    TEST_SCOPE + _PACKAGE_STRUCTURE_CHECK
    + "As soon as you stop, the run's focused check runs the mode on the brief's samples "
    "(on copies, with a model), with its input empty, on its adversarial cases and with its "
    "input scripts swapped for a probe, before the focused QA: a mode that fails there, "
    "reports success on one of its cases, runs a script on the person's folder or whose "
    "agent reaches outside its run, comes back to you to fix. " + _SAMPLES_AS_GIVEN
    + "Never run the mode on the person's input itself.\n"
)

#: The switch that has create's and edit's builders (and their fast variants') told about
#: `refactory graph-op` (`GRAPH_OP_GUIDANCE`). Off by default until an on-vs-off comparison;
#: off, the builder's prompt renders as it did before the switch existed.
STRUCTURE_VIA_OPERATORS = "structure_via_operators"

#: What a builder is told about `refactory graph-op` (`graph_op`) when
#: `STRUCTURE_VIA_OPERATORS` is on: structure through the outer loop's operators, as a
#: change to the mode's code, with their checks. The example's operator and fields are the
#: catalogue's (tests/test_graph_op.py checks them).
GRAPH_OP_GUIDANCE = (
    "{% if " + STRUCTURE_VIA_OPERATORS + " %}"
    "## Structure through operators\n"
    "When a mode needs structure (a judge that sends work back, a routing judge, another "
    "step, parallel steps, a fallback, a step per list element), add it with `refactory "
    "graph-op` from your workspace rather than writing the wiring yourself. It applies one "
    "of the outer loop's operators as a change to the mode's `build()` and `declare()`, with "
    "the outer loop's checks, and prints the diff; when it refuses, it says why and changes "
    "nothing. Then write the new steps' contents. `--dry-run` shows the change first, and "
    "`refactory graph-op --help` lists every operator and its fields "
    "(`python -m refactory_dsh.graph_op` is the same command). For example:\n"
    "`refactory graph-op {{name}}/<mode> loop --args "
    "'{\"step\": \"<step>\", \"judge\": \"agent\", \"text\": \"<what the judge checks>\"}'`\n\n"
    "{% endif %}"
)

#: How create's builder uses a merged plan's code spec (C49, TEMPORARY): its first round
#: starts from it, everything else still checks it, and the design and the brief win.
CODESPEC_START = (
    # Only before the first attempt (no ``commit`` yet): from then on the builder's own
    # attempt is its starting point.
    "{% if codespec == 'yes' %}{% if commit %}{% else %}"
    "## The code spec\n"
    "`" + plan_step.CODESPEC + "` in the run directory is the planner's draft of this "
    "package, written with the design and never reviewed. This is your first round: start "
    "from it. "
    "{% if revision_of %}Your workspace holds the package as it is now, and the spec "
    "drafts the files the revision adds or changes (all but `" + plan_step.CODESPEC_NOTES
    + "`, which lists what the planner left open): bring them into the package with "
    "targeted edits, keeping every other file as it is. "
    "{% else %}Copy its files into your workspace (all but `" + plan_step.CODESPEC_NOTES
    + "`, which lists what the planner left open). {% endif %}"
    "Then make the package right: check each behaviour against the design and the brief, "
    "and run the checks below. Where the spec disagrees with design.md (its "
    "`## Corrections at approval` first) or with the brief, they win: a behaviour is never "
    "right because the spec has it. After this round your last attempt is your starting "
    "point, and the spec is not used again.\n"
    "{% if codespec_check %}How the spec compares with the design, file by file: "
    "{{codespec_check}}\n{% endif %}\n"
    "{% endif %}{% endif %}"
)

#: What create's design-blind verifier is told of a code spec (C49, TEMPORARY).
CODESPEC_BLIND = (
    "{% if codespec == 'yes' %}\nDo not read `" + plan_step.CODESPEC + "` either: it is the "
    "planner's draft, and you verify against the brief and the repository only.\n{% endif %}"
)

#: What create's reviewers are told of a code spec (C49, TEMPORARY): never evidence.
CODESPEC_REVIEW = (
    "{% if codespec == 'yes' %}"
    "\n## The code spec\n"
    "`" + plan_step.CODESPEC + "` in the run directory is the planner's unreviewed draft "
    "the builder started from. It is neither a requirement nor evidence: judge the "
    "package against the brief, the approved design and its corrections; a behaviour is "
    "never right because the spec has it.\n"
    "{% endif %}"
)

#: create's builder prompt (`build_loop.wire_build_loop`'s ``emit_prompt``): the build
#: loop's workspace builder, with create's package rules.
#: The builder's one line on `reference.md` (create's and create_fast's builder prompts):
#: the worked example of the brief's kind, or the package it extends or revises, is there
#: (`create_ops.write_reference`).
REFERENCE_LINE = ("Read `reference.md` in the run directory first and adapt its pattern; "
                  "don't search other checkouts.\n\n")

CREATE_EMIT_PROMPT = (
    "Write the package `{{name}}` as complete, runnable Python.\n\n"
    "{{intent}}\n\n"
    "Brief: {{brief}}\n\n"
    "## The class of work this harness is for\n{{class_of_work}}\n\n"
    + HARNESS_RULES
    + "## The design\nRead the approved design from `design.md` in the run directory. It "
    "contains the package design with all operations, nodes, knobs, and score "
    "definitions.\n\n"
    + CODESPEC_START
    + "## What this mode must take as input\n{{requires_input}}\n\n"
    "## API\n{{api}}\n\n"
    "## Reference package\n{{reference}}\n"
    + REFERENCE_LINE +
    "## What went wrong last time\n{{validation}}\n\n"
    "## What the reviews refused\n{{qa_gate}}\n{{overwatch_review}}\n\n"
    + ACCEPTANCE_BASELINE
    + PACKAGE_RULES
    + BUILT_TOOL_RULES
    + WORKSPACE_INTRO
    + PACKAGE_SELF_CHECK
    + GRAPH_OP_GUIDANCE
    + WORKSPACE_STOP
)

#: What create's builder reads: design's, without the code map create's front never writes
#: (a declared input must exist on the spine).
CREATE_EMIT_READS = ("brief.json", "design.md", "check.txt", "check-record.json", API_FILE,
                     REFERENCE_FILE)


def create_delivery_nodes() -> tuple[Node, Node]:
    """create's delivery (`build_loop.wire_build_loop`'s ``deliver`` and
    ``delivery_gate``): install the reviewed package in the person's project, then end the
    run; a conflict or a draft halts it with the work kept (`package_delivery`)."""
    return (
        Node(
            "install", "op", call="refactory_dsh.package_delivery:install_package",
            resource_role="final_validation",
            reads=("create.json",),
            writes=("create.json", "registered.json"),
            produces=("install_result", "install_note", "package_path", "registered",
                      "created", "smoke_score", "smoke_ok", "smoke_model", "before_score",
                      "after_score", "regressed", "revision_note"),
            notes="install the reviewed commit's package in the person's project, unless "
                  "another run changed it since this run's prepare",
        ),
        Node(
            "install_gate", "gate", evaluator="refactory_dsh.package_delivery:gate_install",
            max_iterations=2,
            notes="done once installed; a conflict or a draft halts the run, the work kept "
                  "on its branch",
        ),
    )


class CreateMode(build_loop.LoopLimits, Mode):
    """Emit a package of modes from a brief.

    Unscored on purpose: its run is judged by whether the package it produced
    imports, validates and smoke-scores, which the graph itself checks. Its build loop
    is design's (`build_loop.wire_build_loop`), and so are its limits
    (`build_loop.LoopLimits`).

    ``intent`` is what the run is *for*, and it is a class attribute because a
    revision is this same graph with a different brief: survey, choose, review,
    design, emit, validate. Subclassing to change the intent is cheaper and truer
    than a second copy of the graph.
    """

    name = "create"
    description = "design, emit and validate a whole package from a brief"
    unscored_reason = "it is judged by whether the package it produced imports, validates and smoke-scores"
    intent = "Make a new package of modes."

    @classmethod
    def declare(cls) -> dict[str, Knob]:
        loop = build_loop_knobs()
        return {
            # The build loop's knobs (`build_loop.build_loop_knobs`), as design declares them.
            **loop,
            # The front end's A/B switches (C49), TEMPORARY: today's front by default.
            **plan_step.plan_step_knobs(),
            "design_attempts": Knob(
                0, "int", lo=0, hi=STRATEGY_SENDBACKS_CAP,
                description="how many times a strategy with form problems is sent back "
                            "before it goes on, its problems on the approval card (default "
                            "0: advice only); a graph that does not wire up is sent back at "
                            "least once; research coverage never sends it back",
            ),
            # Design's design review (`design_ops.gate_design_review`), bounded by the
            # owner's rule: never more than two automatic sends-back (C36-3).
            "design_review_attempts": Knob(
                0, "int", lo=0, hi=STRATEGY_SENDBACKS_CAP,
                description="how many times a design whose ## Changes section is missing "
                            "or empty is sent back for a rewrite before it goes to the "
                            "approval gate as it is; every other finding is advisory and "
                            "never sends it back",
            ),
            # create-v2's two creation directives: a Task class the produced mode
            # must satisfy, and whether the package iterates data per item.
            "task_ref": Knob(
                "", "str",
                description="a Task class the produced mode must satisfy, as "
                            "`module:Class` or a registered name (empty for none)",
            ),
            "single_shot": Knob(
                False, "bool",
                description="build the harness for one run of one thing, with no Task "
                            "binding; the explicit alternative to naming a Task, and "
                            "one of the two is required",
            ),
            "smoke_timeout_s": Knob(
                DEFAULT_MODEL_SMOKE_TIMEOUT_S, "int", lo=1, hi=86400,
                description="seconds a smoke pass may go with no sign of work before it is "
                            "stopped. Work is: any output of the smoke or of a node "
                            "command; a node's declared writes; the run's own state files "
                            "(status, checkpoint, events, progress, facts); a worker's "
                            "receipt and activity file; an item pass's marker and record, "
                            "up to four levels of nested passes. A plain file written "
                            "anywhere else, or output a node captures from its own "
                            "subprocesses, is not. A wall-clock backstop (four times this, "
                            "capped at 4 hours by default) still ends each pass",
            ),
            "smoke_items": Knob(
                3, "int", lo=1,
                description="number of items to run from a task-bound data node "
                            "during smoke; the full item set is not exercised",
            ),
            # The split the produced mode's real runs use, as `refactory optimize` takes
            # it: the smoke samples that train part only, so it never runs an item those
            # runs hold out. One source of truth is the saved optimize profile; the two
            # settings given here win over it.
            "profile": Knob(
                "", "str",
                description="a saved optimize profile (`refactory profile-save`) whose "
                            "holdout and parts_manifest the smoke samples by; holdout and "
                            "parts_manifest given here win (empty: none)",
            ),
            "holdout": Knob(
                "", "str",
                description="the holdout fraction the produced mode's runs use, from 0 to "
                            "below 1; the smoke samples only the train part of that split. "
                            "Ignored for the split when a parts manifest is given (empty: "
                            "the profile's, else the outer loop's default 0.3)",
            ),
            "parts_manifest": Knob(
                "", "str",
                description="the parts manifest (parts.json with train/val/test id lists) "
                            "the produced mode's runs use; the smoke samples only its train "
                            "ids. A relative path, here or in the profile, is the project's "
                            "(`refactory optimize` reads one against its working directory) "
                            "(empty: the profile's, else the holdout fraction's split)",
            ),
            "sample_knobs": Knob(
                "", "str",
                description="knob values a validation run should use, as a JSON array "
                            "of \"NAME=VALUE\" strings; without them the smoke runs the "
                            "declared defaults, which for an input-taking mode is the "
                            "built-in fixture",
            ),
            # What the brief says the mode operates on. `validate` cannot read the
            # brief, so this is how "the mode must take a Python package" becomes
            # something checked instead of something assumed.
            "requires_input": Knob(
                "", "str",
                description="the inputs the produced mode must accept, comma-separated "
                            "(e.g. `package` or `source_tree`); each must be received "
                            "as a knob named after it or read from the run directory",
            ),
            "data_node": Knob(
                False, "bool",
                description="build the package as a DataNode that runs its subgraph "
                            "once per data item; naming a Task implies this, so the "
                            "knob is only for a caller that wants to be explicit",
            ),
            # What to build, and what to call it. The walker passes these in the run's
            # task; a run on DSH has no task to pass, so they travel as knobs and the
            # prepare op reads whichever it was given. One *thing* either way: the
            # brief is what the run is for, and naming it is how the package is found.
            "name": Knob(
                "", "str",
                description="the package to create (empty takes the name from the brief)",
            ),
            "brief": Knob(
                "", "str", required=True,
                description="what the package should do, in the asker's words",
            ),
            # `--mode edit`'s subject: the mode being revised. The walker passes it in
            # the run's task; a run on DSH carries it here, and without it an "edit"
            # is a creation that never compares itself to anything.
            "revision_of": Knob(
                "", "str",
                description="for an edit: the <package>/<mode> being revised",
            ),
            # The escape hatch from the smoke step's regression refusal. A person may
            # intend to trade score for something the score does not measure, and that
            # has to be sayable before the run rather than discovered as a failure.
            # The platform's own adversarial cases (C58 v1, `platform_cases`): on by
            # default; off leaves the package check to the package's own cases.
            "platform_cases": Knob(
                True, "bool",
                description="run the platform's own cases in the package check beside the "
                            "smoke: the input's code crashing, an unrelated failing test, "
                            "and the mode run again on its own result; off skips them "
                            "(default true)",
            ),
            # The success author's cases (C55 v1, advisory, `success_author`).
            "success_author": Knob(
                True, "bool",
                description="have an agent separate from the builder write cases of the "
                            "brief's success condition from the design's success check, "
                            "run in the package check as advice for the person; off skips "
                            "them (default true)",
            ),
            "allow_regression": Knob(
                False, "bool",
                description="for an edit: skip original-mode execution and score comparison; "
                            "still validate the revised mode (default false)",
            ),
            STRUCTURE_VIA_OPERATORS: Knob(
                False, "bool",
                description="tell the builder to add structure (judges, send-backs, steps, "
                            "parallel steps, fallbacks) with `refactory graph-op`, the outer "
                            "loop's operators applied as code; off (the default) leaves the "
                            "builder's prompt as it was",
            ),
        }

    def build(self) -> Graph:
        graph = Graph()
        graph.add(Node(
            "prepare", "op", call=f"{OPS}:prepare_create",
            # What to build (`name`, `brief`) and the creation directives
            # (`task_ref`, `single_shot`, `data_node`) are read here and published as
            # facts. The walker passes the first two in the run's task; on DSH they
            # are knobs. Naming no Task and not asking for `single_shot` is refused
            # here, before the first model call.
            knobs=("name", "brief", "task_ref", "single_shot", "data_node",
                   "revision_of", "requires_input", "smoke_timeout_s", "holdout"),
            writes=("brief.json", "research-review.txt", "strategy-review.txt", "validation.txt",
                    "check-record.json", "check.txt", "feedback-initial.json", "delivery.md",
                    "reviews/design-review-feedback.txt", API_FILE, REFERENCE_FILE),
            produces=("name", "brief", "extends", "revision_of", "intent", "validation",
                      "design_review", "api", "reference", "task_ref", "class_of_work",
                      "data_node", "requires_input", "research_review", "qa_gate",
                      "overwatch_review", "source_hash", "source_existed", "dest_hash",
                      "dest_existed", "check", "acceptance", "delivery",
                      "deliverable_kind", "review_instructions", "verification_methods",
                      "stub_warning", "requirements_and_corrections", "finish_items_check",
                      "design_review_feedback", "design_review_status", "claims_check_feedback",
                      "gate_strategy_feedback", "gate_revision_instruction",
                      *repo_change.produces()),
            notes="read the brief, open the run's worktree on its own package repository, "
                  "and publish to the prompts",
        ))
        graph.add(Node(
            "survey", "op", call=f"{OPS}:survey",
            writes=("survey.json", SURVEY_FILE),
            produces=("survey", "existing"),
            notes="enumerate what already exists, before anything is invented",
        ))

        # ── create-v2: the research director ───────────────────────────────
        # v2 replaced v1's fixed three-researcher fork with a director that chooses
        # the directions itself. Ours spawns one subagent per direction, which is
        # this runtime's way of fanning out, and the plan it leaves behind is what
        # the strategy director reads — the fan-out is not a side effect.
        graph.add(Node(
            "research_director", "agent",
            prompt_template=(
                "{{intent}}\n\n"
                "Package name: {{name}}\nBrief: {{brief}}\n\n"
                "## What already exists\n{{survey}}\n\n"
                + RESEARCH_DIRECTOR_ROLE
                + "between three and five questions, each one answerable from this "
                "checkout, from the reference package or from the API. "
                + RESEARCH_DIRECTOR_SPAWN + RESEARCH_DIRECTOR_WRITE
                + "## What was wrong with the last plan\n{{research_review}}\n\n"
                "## The plan's shape\n" + CREATE_RESEARCH_SCHEMA + "\n"
                "## API\n{{api}}\n\n## Reference package\n{{reference}}\n"
            ),
            reads=("brief.json", "survey.json", "research-review.txt", SURVEY_FILE, API_FILE,
                   REFERENCE_FILE),
            writes=("research-plan.json",),
            produces=("research",),
            notes="choose the research directions and have a subagent answer each one",
        ))
        # The plan says what was learned; these two make sure it is a plan at all, and
        # that the findings it names exist before the strategy stage reads them. A
        # node's `writes` contract is satisfied by any bytes, so the stage that was
        # supposed to ground the design could narrate its intent and pass.
        graph.add(Node(
            "record_findings", "op", call=f"{OPS}:record_findings",
            reads=("research-plan.json",),
            writes=("research/",),
            produces=("findings_recorded",),
            notes="write each direction's finding where the reviews will look for it",
        ))
        # Design's research gate (`design_ops.gate_design_research`, C36): it re-asks once
        # only when there is no parseable plan, then proceeds; what is off goes on the
        # approval card as ``research:`` advisories (`create_ops.review_design`).
        graph.add(Node(
            "gate_research", "gate", evaluator="refactory_dsh.design_ops:gate_design_research",
            reads=("research-plan.json",),
            writes=("research-review.txt",),
            produces=("research_review", "research_attempts_used", "research_advisory"),
            max_iterations=8,
            notes="reloop once only when there is no parseable plan; otherwise proceed, "
                  "with what is off listed on the approval card",
        ))
        # ── the front end's A/B switches (C49, TEMPORARY: `plan_step`) ──
        # Each router routes ``proceed`` on today's path; the knobs' defaults keep it.
        graph.add(Node(
            "route_perspectives", "gate", evaluator="refactory_dsh.plan_step:route_perspectives",
            writes=("strategy-plan.json", "strategy/"),
            produces=("strategy_plan",),
            knobs=("perspectives",),
            max_iterations=16,
            notes=(steering.ROUTER_MARK + " TEMPORARY (C49): the perspectives run, or the plan "
                   "weighs the approaches itself"),
        ))
        graph.add(Node(
            "route_plan", "gate", evaluator="refactory_dsh.plan_step:route_plan",
            produces=("codespec",),
            knobs=("plan_step", "codespec"),
            max_iterations=16,
            notes=(steering.ROUTER_MARK + " TEMPORARY (C49): plan in two steps "
                   "(synthesize_strategy, design) or one (plan)"),
        ))
        graph.add(Node(
            "route_design", "gate", evaluator="refactory_dsh.plan_step:route_design",
            # Not plan-design.md as a read: only the merged path writes it, and a declared
            # input must exist on the spine.
            writes=("design.md",),
            knobs=("plan_step",),
            max_iterations=16,
            notes=(steering.ROUTER_MARK + " TEMPORARY (C49): after the review, write the design, "
                   "or make the plan's design design.md"),
        ))
        graph.add(Node(
            "route_redesign", "gate", evaluator="refactory_dsh.plan_step:route_plan_step",
            knobs=("plan_step",),
            max_iterations=16,
            notes=(steering.ROUTER_MARK + " TEMPORARY (C49): a design sent back is rewritten by "
                   "design, or by plan"),
        ))
        graph.add(Node(
            "synthesize_strategy", "agent",
            prompt_template=(
                "{{intent}}\n\n"
                "Package name: {{name}}\nBrief: {{brief}}\n\n"
                "## What already exists\n{{survey}}\n\n"
                "## What the research found\n{{research}}\n\n"
                "{% if strategy_plan %}"
                "## The perspectives\n{{strategy_plan}}\n\n"
                "{% else %}"
                + STRATEGY_DIRECTOR_ROLE
                + " For a package, one perspective says what its acceptance criteria must "
                "be, and an ask no perspective covers is named rather than left out.\n\n"
                "## Reference package\n{{reference}}\n\n"
                "Once you have written the perspectives and `strategy-plan.json`, compile "
                "them into the strategy.\n\n"
                "{% endif %}"
                "## What went wrong last time\n{{design_review}}\n\n"
                "## Approval gate feedback\n{{gate_strategy_feedback}}\n\n"
                "## What this mode must take as input\n{{requires_input}}\n\n"
                + ACCEPTANCE_BASELINE
                + STRATEGY_TASK + STRATEGY_SCHEMA
            ),
            reads=("brief.json", "survey.json", "research-plan.json",
                   "strategy-review.txt",
                   "research/", SURVEY_FILE, REFERENCE_FILE),
            writes=("strategy.json",),
            produces=("strategy",),
            notes="spawn perspectives if needed, then compile them into one strategy",
        ))
        # The merged plan (C49, TEMPORARY until the A/B decides): synthesize_strategy's
        # and design's jobs in one session, the same two files for the same readers.
        graph.add(Node(
            "plan", "agent",
            prompt_template=PLAN_PROMPT,
            reads=("brief.json", "survey.json", "research-plan.json",
                   "strategy-plan.json", "strategy-review.txt",
                   "research/", "strategy/", SURVEY_FILE,
                   "reviews/design-review-feedback.txt", API_FILE, REFERENCE_FILE),
            writes=("strategy.json", plan_step.PLAN_DESIGN, plan_step.CODESPEC),
            produces=("strategy",),
            notes="TEMPORARY (C49): write the strategy and the design from it in one step",
        ))
        graph.add(Node(
            "check_codespec", "op", call="refactory_dsh.plan_step:check_codespec",
            reads=(plan_step.PLAN_DESIGN, plan_step.CODESPEC),
            produces=("codespec_card", "codespec_check"),
            notes="TEMPORARY (C49): compare the code spec's files with the design's, for "
                  "the card and the builder; never a send-back",
        ))
        graph.add(Node(
            "review", "gate", evaluator=f"{OPS}:review_design",
            reads=("strategy.json", "brief.json", "research/", "strategy/"),
            # strategy.json and the strategy fact, when it declares a platform fact in code.
            writes=("strategy-review.txt", "brief.json", "strategy.json",
                    "strategy-repair-input.json", REFERENCE_FILE),
            produces=("strategy", "design_review", "design_attempts_used",
                      "finding_coverage", "strategy_review_status", "strategy_review_advisory",
                      "requires_input", "strategy_repair", "strategy_repair_pending",
                      "strategy_repairs_used", "strategy_declared", "reference"),
            knobs=("design_attempts",),
            # Each strategy is reviewed again after its one repair (C46).
            max_iterations=16,
            notes="check the intended graph before any code exists",
        ))
        # C46: a strategy whose only binding problems are wiring (the validator's V-rules,
        # e.g. V15 "needs {{brief}}") is repaired by one small call, not a whole synthesis;
        # review checks the result again, and a repair that fails falls back to the
        # send-back. The problems name the node to fix where it can be inferred.
        graph.add(Node(
            "repair_strategy", "agent",
            tool_policy="none",
            prompt_template="{{strategy_repair}}",
            writes=("strategy.json",),
            produces=("strategy",),
            notes="make the smallest edit to strategy.json that fixes its wiring problems",
        ))
        # ── sort the person's send-back at gate_strategy, as design does (C36-8) ──
        # classify_reloop reads the person's feedback and says whether it is about the
        # document (design revises design.md only), the approach (synthesize_strategy
        # plans again from the research and perspectives it has), or asks for something to
        # be learned first (research again, then the perspectives). Design's prompt and
        # router (`design_ops`), create's scopes.
        graph.add(Node(
            "classify_reloop", "agent",
            tool_policy="none",
            prompt_template=reloop_classifier_prompt("design", CREATE_RELOOP_SCOPES),
            writes=("reloop-scope.json",),
            notes="classify the person's gate feedback as document, approach or research",
        ))
        graph.add(Node(
            "scope_reloop", "gate",
            evaluator=f"{OPS}:scope_strategy_reloop",
            reads=("reloop-scope.json",),
            # A research send-back moves the old research and perspectives aside
            # (`create_ops._supersede_research`), so the new round writes them afresh.
            writes=("research-superseded/", "research/", "strategy/", "research-plan.json",
                    "strategy-plan.json"),
            produces=("reloop_scope", "reloop_scope_reason", "gate_strategy_feedback",
                      "gate_revision_instruction"),
            max_iterations=4,
            notes="route to the design's writer (document) or the plan (approach), through "
                  "the front end's switches (design or plan; synthesize_strategy or plan), or "
                  "to research_director (research)",
        ))
        graph.add(Node(
            "design", "agent",
            prompt_template=(
                "{{intent}}\n\n"
                "Package name: {{name}}\nBrief: {{brief}}\n\n"
                "## The class of work this harness is for\n{{class_of_work}}\n\n"
                + DESIGN_TASK
                + "## The approach that was chosen\n{{strategy}}\n\n"
                "## What this mode must take as input\n{{requires_input}}\n"
                "## API\n{{api}}\n\n"
                "## Reference package\n{{reference}}\n\n"
                # What design's design review and the person's gate sent back (C36-3).
                "## What the design checks found\n{{design_review_feedback}}\n\n"
                "## Approval gate feedback\n{{gate_strategy_feedback}}\n\n"
                "{{gate_revision_instruction}}\n\n"
                + DESIGN_LAYOUT
                + "\n## Claims check feedback\n{{claims_check_feedback}}"
            ),
            reads=("brief.json", "strategy.json", "reviews/design-review-feedback.txt",
                   API_FILE, REFERENCE_FILE),
            writes=("design.md",),
            produces=("design",),
            notes="plan the package before any code is written",
        ))
        # Design's checks between the design and the person (C36-3): the claims check for
        # an edit, whose design cites the package it revises (a new package's is skipped,
        # with the reason recorded), then design's design review, which sends the design
        # back only for a missing or empty ## Changes and lists the rest on the card.
        graph.add(Node(
            "check_design_claims", "op",
            call=f"{OPS}:check_package_claims",
            reads=("design.md",),
            produces=("claims_check", "claims_check_feedback"),
            notes="an edit's design claims about the package it revises are checked "
                  "deterministically; a new package's are skipped, with the reason",
        ))
        graph.add(Node(
            "gate_design_review", "gate",
            evaluator=f"{OPS}:gate_package_design_review",
            reads=("design.md", "brief.json", "research/", "strategy/"),
            writes=("reviews/design-review-feedback.txt",),
            produces=("design_review_feedback", "design_review_attempts_used",
                      "design_review_rewrites", "design_review_findings", "pitfall_coverage",
                      "finding_coverage", "design_review_status", "design_card",
                      "design_review_advisory", "design_review_blocking",
                      "gate_strategy_feedback", "reloop_scope", "reloop_scope_reason",
                      "gate_revision_instruction", "finish_gate"),
            knobs=("design_review_attempts",),
            max_iterations=6,
            notes="reloop to design only for a missing or empty ## Changes; list "
                  "everything else on the approval card; never fail the run",
        ))
        # The person approves the design document the package is built from, as in design
        # mode (C36-3): the strategy is a decision the person owns, and a run that can
        # approve its own design is not reviewed at all. A walker run stops at it; a
        # headless DSH run stops and prints the steer and resume commands. The approval
        # covers delivery too, as design's does (#350): delivery.md says where the package
        # is installed once its reviews pass. The card is design's (`design_ops.design_card`).
        graph.add(Node(
            "gate_strategy", "gate", gate_kind="user",
            reads=("design.md", "brief.json", "delivery.md"),
            max_iterations=4,
            notes=(
                "{{design_card}}\n\n"
                "Approve the design before any code is written? The package is built "
                "from it. Then, {{delivery}}; delivery.md there says more. Answer proceed "
                "to build it and install it that way (a note corrects the design first), "
                "or reloop with what to change: the document is revised, the approach is "
                "planned again, or the research is redone first when you ask for something "
                "to be learned. Declared inputs: {{requires_input}}"
            ),
        ))
        # ── the build loop, emit through done: design's (`build_loop`), with create's
        # builder prompt, report and delivery, and a package's acceptance check ──
        install, install_gate = create_delivery_nodes()
        wire_build_loop(
            graph,
            emit_prompt=CREATE_EMIT_PROMPT,
            report="refactory_dsh.package_delivery:report_created",
            deliver=install,
            delivery_gate=install_gate,
            acceptance="package",
            defaults={name: knob.default for name, knob in self.declare().items()},
            values=self.values(),
            emit_reads=CREATE_EMIT_READS,
            # Create's front has no pitfalls step.
            pitfalls=False,
            review_notes={"code_reviewer": PACKAGE_VIEW_NOTE + BUILT_TOOL_REVIEW + CODESPEC_REVIEW,
                          "qa_director": (QA_DIRECTOR_PACKAGE_NOTE + BUILT_TOOL_REVIEW
                                          + CODESPEC_REVIEW)},
            report_writes=("create.json",),
            report_produces=("created",),
            # A merged plan's code spec, corrected with the design (C49, TEMPORARY).
            codespec=True,
        )

        # The builder reads the switch its graph-op guidance shows on (`GRAPH_OP_GUIDANCE`).
        emit = graph.nodes["emit"]
        graph.nodes["emit"] = replace(emit, knobs=(*emit.knobs, STRUCTURE_VIA_OPERATORS))

        # The design-blind verifier is told to leave a merged plan's code spec alone too, in
        # create only and only with one: its prompt is design mode's otherwise (C49).
        verifier = graph.nodes["verifier"]
        graph.nodes["verifier"] = replace(verifier,
                                          prompt_template=verifier.prompt_template + CODESPEC_BLIND)

        graph.connect("prepare", "survey")
        graph.connect("survey", "research_director")
        graph.connect("research_director", "record_findings")
        graph.connect("record_findings", "gate_research")
        graph.connect("gate_research", "research_director", condition="reloop")
        graph.connect("gate_research", "route_perspectives", condition="proceed")
        graph.connect("route_perspectives", "route_plan", condition="proceed")
        graph.connect("route_perspectives", "route_plan", condition="skip")
        graph.connect("route_plan", "synthesize_strategy", condition="proceed")
        graph.connect("route_plan", "plan", condition="merged")
        graph.connect("synthesize_strategy", "review")
        graph.connect("plan", "check_codespec")
        graph.connect("check_codespec", "review")
        graph.connect("review", "route_plan", condition="reloop")
        graph.connect("review", "repair_strategy", condition="repair")
        graph.connect("repair_strategy", "review")
        graph.connect("review", "route_design", condition="proceed")
        graph.connect("route_design", "design", condition="proceed")
        # The merged plan wrote the design with the strategy: on to the design's checks.
        graph.connect("route_design", "check_design_claims", condition="merged")
        graph.connect("design", "check_design_claims")
        graph.connect("check_design_claims", "gate_design_review")
        graph.connect("gate_design_review", "route_redesign", condition="reloop")
        graph.connect("gate_design_review", "gate_strategy", condition="proceed")
        graph.connect("route_redesign", "design", condition="proceed")
        graph.connect("route_redesign", "plan", condition="merged")
        graph.connect("gate_strategy", "classify_reloop", condition="reloop")
        graph.connect("classify_reloop", "scope_reloop")
        graph.connect("scope_reloop", "route_redesign", condition="document")
        graph.connect("scope_reloop", "route_plan", condition="approach")
        graph.connect("scope_reloop", "research_director", condition="research")
        # The approval joins the build loop where every send-back to the builder does
        # (`build_loop.ENTRY`, pick_corrections): a correction given at the approval is
        # applied to design.md before the builder's first round.
        graph.connect("gate_strategy", build_loop.ENTRY, condition="proceed")
        return graph


@dataclass
class CreateConfig:
    """What to create, and how hard to try."""

    name: str
    brief: str
    extends: str = ""
    attempts: int = 3
    workdir: Path = Path(".factory/create")
    max_steps: int = 200
    seed: int = 0
    #: Wall-clock ceiling for one model completion. A create-v2 node writes and runs
    #: code, so the ceiling exists to catch a hung subprocess rather than to bound the
    #: work; raise it for a slower route or a larger package.
    model_timeout_s: int = DEFAULT_TIMEOUT_S
    #: Wall-clock seconds for each full mode validation pass, separate from one completion.
    smoke_timeout_s: int = DEFAULT_MODEL_SMOKE_TIMEOUT_S
    #: A Task class the produced mode must satisfy (create-v2's `--task`).
    task_ref: str = ""
    #: The inputs the brief says the mode takes, comma-separated. Checked against the
    #: produced mode's knobs and reads, so a mode that hardcodes a fixture instead of
    #: accepting the input is refused rather than shipped.
    requires_input: str = ""
    #: Knob values the validation run uses, as `NAME=VALUE` strings. They are how the
    #: brief's inputs are exercised: without one the smoke runs the defaults.
    samples: list[str] = field(default_factory=list)
    #: Whether the produced graph is a DataNode iterating a subgraph per item. A
    #: `task_ref` implies it; this is only for a caller that wants to be explicit.
    data_node: bool = False
    #: The explicit special case: one run of one thing, with no Task binding. Without
    #: it or a `task_ref`, `create` refuses before its first model call.
    single_shot: bool = False
    #: Verdicts for gates a person answers. `gate_strategy` is one, so a walker
    #: run stops at it; a headless DSH run stops and prints the steer and resume commands.
    verdicts: dict[str, str] = field(default_factory=dict)
    fast: bool = False
    repair_attempts: int = 2
    check: str = ""
    check_timeout_s: int = 60
    resource_limits: dict[str, Any] | None = None
    #: The run's knobs as its flags gave them (`run_flags.knobs`), applied last, as
    #: `refactory ceo` applies its own: the same flags configure the same run.
    knobs: list[str] = field(default_factory=list)


@dataclass
class CreateResult:
    """What the run produced."""

    package: str
    mode: str
    path: Path
    files: list[str] = field(default_factory=list)
    smoke_score: float | None = None
    iterations: int = 0
    duration_s: float = 0.0

    def describe(self) -> dict[str, Any]:
        return {
            "package": self.package,
            "mode": self.mode,
            "path": str(self.path),
            "files": self.files,
            "smoke_score": self.smoke_score,
            "iterations": self.iterations,
            "duration_s": self.duration_s,
        }


def parse_verdicts(pairs: list[str]) -> dict[str, str]:
    """The gate verdicts a headless authoring run was given, as ``gate=value``.

    ``create``, ``edit`` and ``design`` each contain a gate a person answers
    (``gate_strategy``), and a headless run must be *given* that answer rather than
    invent one: a creation that approved its own plan is not a reviewed creation. The
    spelling matches ``console steer --verdict``, so the same answer can be recorded
    on a paused run and stated up front on a new one.
    """
    verdicts: dict[str, str] = {}
    for pair in pairs:
        gate, separator, value = str(pair).partition("=")
        gate, value = gate.strip(), value.strip()
        if not separator or not gate or not value:
            raise ValueError(f"--verdict takes <gate>=<value>, not {pair!r}")
        verdicts[gate] = value
    return verdicts


def create(config: CreateConfig, client: Any = None, *, enable_recovery: bool = False) -> CreateResult:
    """Run create-mode once. Returns what was created, or raises why it was not."""
    # Before the mode is loaded and long before the first model call: a creation that
    # says neither what class of work it is for nor that it is the single-shot special
    # case has not said what it is building.
    if not config.task_ref and not config.single_shot:
        raise CreateError(CREATION_DIRECTIVE)
    if not 1 <= config.smoke_timeout_s <= 86400:
        raise CreateError("smoke_timeout_s must be between 1 and 86400 seconds")
    from refactory_dsh.fast import CreateFastMode

    mode = CreateFastMode() if config.fast else CreateMode()
    state = mode.state_dict()
    if config.fast:
        state["knobs"]["repair_attempts"]["value"] = int(config.repair_attempts)
        state["knobs"]["check"]["value"] = config.check
        state["knobs"]["check_timeout_s"]["value"] = int(config.check_timeout_s)
    else:
        state["knobs"]["check_attempts"]["value"] = int(config.attempts)
    state["knobs"]["smoke_timeout_s"]["value"] = int(config.smoke_timeout_s)
    state["knobs"]["task_ref"]["value"] = config.task_ref
    state["knobs"]["single_shot"]["value"] = bool(config.single_shot)
    state["knobs"]["data_node"]["value"] = bool(config.data_node)
    state["knobs"]["requires_input"]["value"] = config.requires_input
    state["knobs"]["sample_knobs"]["value"] = json.dumps(list(config.samples))
    from refactory_dsh.interactive import with_knobs

    try:
        state = with_knobs(state, list(config.knobs))
    except ValueError as exc:
        raise CreateError(str(exc)) from exc
    mode.load_state_dict(state)

    workdir = Path(config.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    mode_name = "create_fast" if config.fast else "create"
    from refactory_dsh.run_ownership import ownership
    from refactory_dsh.nn.executor import GateStop, HaltStop

    with ownership(workdir):
        # Run preparation.
        from refactory_dsh.run_preparation import prepare_run, walker_context
        from refactory_dsh import steering
        from refactory_dsh.projects import ensure_project_for_authoring

        project = ensure_project_for_authoring(config.name)
        with scoped_project(project):
            prepare_run(
                state, workdir,
                invocation_name=f"default_pack-{mode_name}",
                mode_id=f"default_pack/{mode_name}",
                intent=config.brief,
                transform=lambda workflow, stage_dir=None: steering.for_run(workflow, stage_dir or workdir),
                runtime="walker",
                command=f"python -m refactory_dsh.create",
                resume_command=f"python -m refactory_dsh.create --resume {workdir}",
                fast=config.fast,
                worker_backend=client.route().get("worker_backend", "") if client and callable(getattr(client, "route", None)) else "",
                project=project,
                knobs=list(config.knobs),
                model_context=walker_context(client),
                omit_steering=getattr(config, 'omit_steering', False),
            )

            # Persist up-front verdicts as run-scoped ledger entries.
            ledger = steering.Ledger(workdir)
            for gate, value in config.verdicts.items():
                ledger.verdict(gate, value, approval=True)

            run = mode.run(
                workdir,
                model=client,
                task={
                    "name": config.name,
                    "brief": config.brief,
                    "extends": config.extends,
                    "task_ref": config.task_ref,
                    "single_shot": config.single_shot,
                    "data_node": config.data_node,
                    "requires_input": config.requires_input,
                },
                max_steps=config.max_steps,
                resource_limits=config.resource_limits,
                enable_recovery=enable_recovery,
            )
    if run.gate_stop:
        return RunResult(exit_ok=False, error=run.error, gate_stop=run.gate_stop, workdir=workdir)
    if run.halted:
        return RunResult(exit_ok=False, error=run.error, halted=True, workdir=workdir)
    if not run.exit_ok:
        raise CreateError(f"creating {config.name!r} failed: {run.error}")

    name = str(run.facts.get("name") or config.name)
    package = registry.load(name, project)
    return CreateResult(
        package=name,
        mode=package.ids()[0],
        path=registry.where(name, project) or registry.workspace_root(project) / name,
        files=list(run.facts.get("files") or []),
        smoke_score=run.facts.get("smoke_score"),
        iterations=run.iterations,
        duration_s=run.duration_s,
    )


class CreateError(RuntimeError):
    """create-mode could not produce a working package."""


def result_from_run(run: RunResult) -> dict[str, Any]:
    """The facts of a create-mode run, for a caller that drove the executor itself."""
    return dict(run.facts)


def main(argv: list[str] | None = None) -> int:
    """``python -m refactory_dsh.create --name <n> --brief <text> [--extends <mode>]``.

    The walker's main. Its run flags are `refactory ceo`'s (`run_flags`, dm-134).
    """
    import argparse
    import sys

    from refactory_dsh import run_flags
    from refactory_dsh.run_preparation import ACKNOWLEDGE_HELP, RESUME_HELP

    parser = argparse.ArgumentParser(
        prog="python -m refactory_dsh.create",
        description="Create a package of modes from a brief.",
    )
    parser.add_argument("--brief", required=False, default="", help="what the package should do")
    parser.add_argument("--extends", default="", help="a <package>/<mode> to use as a reference")
    parser.add_argument("--fast", action="store_true", help="use the inspectable create_fast graph with focused QA")
    run_flags.add_arguments(parser)
    # The two creation directives, reachable from the shell. One of them is required:
    # a Task names the class of work, and naming one implies the data node.
    parser.add_argument(
        "--data-node", action="store_true", default=False, dest="data_node",
        help="build the package as a DataNode that runs its subgraph once per item; "
             "naming a Task implies this, so it is only for a caller that wants to be "
             "explicit",
    )
    parser.add_argument(
        "--input", action="append", default=[], metavar="NAME", dest="inputs",
        help="an input the produced mode must accept, named the way a knob or a file "
             "would be (repeatable). The mode must receive it as a knob or read a file "
             "under that name, or validation refuses it",
    )
    parser.add_argument(
        "--sample", action="append", default=[], metavar="NAME=VALUE", dest="samples",
        help="a knob value the validation run should use (repeatable). Give it when the "
             "brief's inputs are real, so the smoke exercises the input path instead of "
             "the built-in fixture",
    )
    parser.add_argument(
        "--task", default=None, metavar="TASK_REF", dest="task_ref",
        help="a Task class (module:Class or a registered name) naming the class of work "
             "the produced harness is for; the harness gets a `data` node bound to that "
             "Task and runs its subgraph once per item",
    )
    parser.add_argument(
        "--single", action="store_true", default=False, dest="single_shot",
        help="build a harness for one run of one thing, with no Task binding — the "
             "explicit alternative to --task; one of the two is required",
    )
    parser.add_argument(
        "--resume", default="", metavar="RUN_DIR", help=RESUME_HELP,
    )
    parser.add_argument("--acknowledge-failure", action="store_true", help=ACKNOWLEDGE_HELP)
    parser.add_argument(
        "--smoke-timeout", type=int, default=DEFAULT_MODEL_SMOKE_TIMEOUT_S, dest="smoke_timeout_s",
        help="seconds for each full mode validation pass (default: 3600); independent of --model-timeout",
    )
    args = parser.parse_args(argv)
    if args.acknowledge_failure and not args.resume:
        parser.error("--acknowledge-failure goes with --resume: it acknowledges the boundary a run stopped at")
    if args.resume:
        problem = run_flags.resume_refusal(parser, args)
        if problem:
            parser.error(problem)
    else:
        if not args.name:
            parser.error("--name is required when not resuming")
        if not args.brief:
            parser.error("--brief is required when not resuming")
        from refactory_dsh.nn.package import check_name

        problem = check_name(args.name)
        if problem:
            parser.error(problem)
        mode_id = "default_pack/create_fast" if args.fast else "default_pack/create"
        problem = run_flags.refusal(args, mode_id, runtime=run_flags.WALKER,
                                    label="create --fast" if args.fast else "create")
        if problem:
            parser.error(problem)

    from refactory_dsh.model import DshModelClient, ModelChoiceError, require_model_choice
    from refactory_dsh.paths import project_root
    from refactory_dsh.workers import agent_roles, claude_code_preflight

    try:
        # Every agent node calls a model, so the route is settled before anything runs (dm-258).
        client = require_model_choice(
            DshModelClient(project=None) if args.resume
            else DshModelClient(project=project_root(), **run_flags.model_options(args)),
            interactive=sys.stdin.isatty())
    except ModelChoiceError as exc:
        print(f"refactory: {exc}", file=sys.stderr)
        return 1
    try:
        # A Claude Code too old for a node's model would fail at its first call. A resume
        # learns its graph only from the run, so its node routes are checked as ``worker``.
        roles, pins = None, None
        if not args.resume:
            from refactory_dsh.fast import CreateFastMode
            run_mode = (CreateFastMode if args.fast else CreateMode)()
            roles, pins = agent_roles(run_mode.state_dict()), run_mode.claude_code_versions()
        claude_code_preflight(client, roles=roles, pins=pins)
    except ValueError as exc:
        print(f"refactory: {exc}", file=sys.stderr)
        return 1
    if args.resume:
        workdir = Path(args.resume)
        from refactory_dsh.fast import CreateFastMode
        from refactory_dsh.run_preparation import resume_walked

        from refactory_dsh import ending, narration

        try:
            with narration.follow(workdir):
                mode_class, run = resume_walked(workdir, "create", (CreateMode, CreateFastMode), model=client,
                                                max_steps=200, acknowledge_failure=args.acknowledge_failure,
                                                resource_limits=run_flags.resource_limits(args))
        except Exception as exc:
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
            return 2
        if run.gate_stop:
            from refactory_dsh.run_preparation import print_gate_stop
            print_gate_stop(run.gate_stop, workdir, graph=mode_class().build())
            return 2
        if run.halted:
            print(json.dumps({"halted": True, "error": run.error}), file=sys.stderr)
            ending.say(workdir)
            return 2
        name = str(run.facts.get("name") or args.name)
        print(json.dumps({
            "resumed": str(workdir),
            "name": name,
            "exit_ok": run.exit_ok,
            "error": run.error,
            "facts": {key: value for key, value in run.facts.items() if key in
                      ("name", "files", "package_path", "smoke_score", "validation")},
        }, indent=2, default=str))
        ending.say(workdir)
        return 0 if run.exit_ok else 2

    from refactory_dsh import ending, narration

    workdir = Path(args.workdir or f".factory/create/{args.name}")
    try:
        with narration.follow(workdir):
            result = create(
                CreateConfig(
                    name=args.name,
                    brief=args.brief,
                    extends=args.extends,
                    workdir=workdir,
                    data_node=bool(args.data_node),
                    task_ref=str(args.task_ref or ""),
                    single_shot=bool(args.single_shot),
                    requires_input=", ".join(args.inputs),
                    samples=list(args.samples),
                    model_timeout_s=int(args.model_timeout_s or DEFAULT_TIMEOUT_S),
                    smoke_timeout_s=int(args.smoke_timeout_s),
                    verdicts=parse_verdicts(args.verdict),
                    fast=args.fast,
                    resource_limits=run_flags.resource_limits(args),
                    # The attempts, the check and every other knob the flags set travel as
                    # the knobs `refactory ceo` gives the spine.
                    knobs=run_flags.knobs(args, mode_id, brief=args.brief, name=args.name),
                ),
                client=client,
                enable_recovery=True,
            )
    except (CreateError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        ending.say(workdir)
        return 2
    from refactory_dsh.nn.mode import RunResult
    if isinstance(result, RunResult):
        if result.gate_stop:
            from refactory_dsh.run_preparation import print_gate_stop
            from refactory_dsh.fast import CreateFastMode
            print_gate_stop(result.gate_stop, workdir, graph=(CreateFastMode if args.fast else CreateMode)().build())
            return 2
        if result.halted:
            print(json.dumps({"halted": True, "error": result.error}), file=sys.stderr)
            ending.say(workdir)
            return 2
    print(json.dumps(result.describe(), indent=2, default=str))
    ending.say(workdir)
    return 0


if __name__ == "__main__":  # pragma: no cover - the entry point
    raise SystemExit(main())
