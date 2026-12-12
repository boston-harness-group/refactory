"""The worked examples create's builder adapts: one small, honest package per output kind.

A create run's builder had no worked example: ``reference.md`` said "design from the
brief", and in the first rounds of a run a third of the builder's tool calls went to
finding `fix_pack` in other checkouts and reading the library. The examples, in
``refactory_dsh/data/examples``, are the patterns, one per output kind of a coding
pipeline (the kinds the plan declares as its ``output.kind``, C57), each a complete
package that passes create's own package check (`tests/test_worked_examples.py`):

- ``changes_code`` (`fix_repro`): reproduce a failing test, then fix source files only
  until it and the suite pass;
- ``writes_test`` (`repro_test`): a new test that fails on today's code by an assertion
  about the code's own values, and passes once a given fix is applied;
- ``writes_check`` (`check_writer`): a check script that fails on purpose on a defect and
  passes once the fix is applied;
- ``writes_report`` (`input_report`): a report of every line a scan finds, each quoted
  whole.

Each checks its claim before any model call and ends with the honest result, "not
reproducible", when it does not hold (`outcomes.record_claim`, `outcomes.not_reproducible`,
C56).

`select` picks by the kind the plan declares; only a plan that declares none is read for
its words. At most one example is shown whole; a second kind the brief also names adds
its ``ops.py`` only. When nothing fits, the builder gets the safe parts every example
shares (`SKELETON`), not a pattern of another kind. `write_reference` puts the pick in
``reference.md``. The examples are built-mode code only: design mode never reads them.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: Where the examples are: package data, so an installed refactory has them too.
ROOT = Path(__file__).resolve().parent / "data" / "examples"

#: What ``reference.md`` tells the builder to do with the example.
ADAPT = "adapt this pattern; don't search other checkouts"

#: The least a kind's words must score to be read as the brief's kind.
MIN_SCORE = 3


@dataclass(frozen=True)
class Example:
    """One worked example: its package, its mode, the output kind it shows, and what."""

    name: str
    mode: str
    kind: str
    shows: str
    #: Words that say a brief is of this kind, each with its weight (`MIN_SCORE`).
    signals: tuple[tuple[str, int], ...]
    #: Words that name the target this example is for, when it is for one kind of target
    #: only (a Maven project): it is shown to a brief that has them, and to no other, and
    #: such a brief is shown no example that lacks them (`_candidates`).
    target: str = ""


_VERB = r"(?:write|writes|writing|add|adds|generate|generates|create|creates|produce|produces|build|builds|make|makes)"
_NEAR = r"(?:\s+\S+){0,4}?\s+"

EXAMPLES: tuple[Example, ...] = (
    Example("fix_repro", "fix", "changes_code",
            "a fix to the person's source code, made only after its failing test is reproduced",
            ((r"\b(?:fix|fixes|fixing|repair|repairs)\b[^.]{0,60}\b(?:bug|bugs|fail\w*|broken|"
              r"errors?|crash\w*|exceptions?|issues?|regressions?)\b", 3),
             (r"\b(?:failing|broken) tests?\b", 2),
             (r"\bmake\b.{0,60}?\btests?\b.{0,40}?\bpass(?:es)?\b", 3))),
    Example("java_repro_test", "write_junit_test", "writes_test",
            "a new JUnit test in a Maven project (a Python mode, a Java target), judged from "
            "the build's own test report",
            ((rf"\b(?:write|writes|writing|add|adds|generate|generates|create|creates)\b{_NEAR}(?:\w+\s+)?tests?\b", 3),
             (r"\bregression tests?\b", 2), (r"\breproduc\w*\b", 1)),
            target=r"\b(?:maven|mvn|pom\.xml)\b"),
    Example("repro_test", "write_test", "writes_test",
            "a new test that fails on today's code by an assertion about the code's own values",
            ((rf"\b(?:write|writes|writing|add|adds|generate|generates|create|creates)\b{_NEAR}(?:\w+\s+)?tests?\b", 3),
             (r"\bregression tests?\b", 2), (r"\breproduc\w*\b", 1))),
    Example("check_writer", "write_check", "writes_check",
            "a check script that fails on purpose on a defect and passes once the fix is applied",
            ((r"\bcheck(?:er)? scripts?\b", 3), (r"^\W*(?:check|validate|verify|lint)\b", 3),
             (r"\btools? that (?:checks|validates|verifies|detects)\b", 3),
             (rf"\b{_VERB}\b{_NEAR}(?:a |an )?(?:check|checker|linter|validator)s?\b", 3))),
    Example("input_report", "report", "writes_report",
            "a report of every line a scan finds in the person's files, each quoted whole",
            ((rf"\b{_VERB}\b{_NEAR}(?:\w+\s+)?(?:report|summary|inventory)\b", 3),
             (r"^\W*(?:report|summari[sz]e|list|inventory|audit|count)\b", 3),
             (r"\bsummari[sz]e\b", 2))),
)
KINDS = {example.kind: example for example in EXAMPLES if not example.target}

#: What a builder gets when no example is of its brief's kind: the parts every example
#: shares, none of them a pattern of another kind.
SKELETON = """\
# No worked example fits this brief

None of the worked examples is of this brief's kind, so none is shown: build the mode
from the brief, in the shape they all share.

## 1. Prepare
- Work on the run's own copy of the input, never the person's folder:
  `located = repo_change.locate(ctx, "<package>", {**task, "target": target})`.
- Refuse a missing or empty input with a `ValueError` that names it.
- Take the language, layout and test runner from the target itself (its build or project
  file, its CI, its README); assume none.
- Check the claim (the bug, the defect, what the brief says is there) and keep that check:
  `before = outcomes.record_claim(ctx.workdir, outcomes.BEFORE, outcomes.ClaimRun(holds=..., detail=..., output=<what it saw>))`
  (or `outcomes.claim_from_tests(run_tests(...))`): before any model call when the
  reproduction is given (a reproducer, a fix patch), on its first version when the agent
  writes it. When `before.holds` is false, end the run with
  `outcomes.not_reproducible(ctx.workdir, before)`: no change, score 0.

## 2. Do the work
- In the copy, with the target's own tools. A gate sends the work back with the last
  run's output until its visits (`ctx.attempt`, from 1) reach an `attempts` knob, then
  raises.

## 3. The tool's own check, on the real output
- Check the brief's success condition on what the work produced, with the target's
  runner; the check must be able to fail on a wrong result.
- Tell a failed check from one that did not run (it could not load, build or start),
  never by an exit code both give: `refactory_dsh.outcomes` where it reads the runner's
  report; otherwise read the runner's own report. A missing report is a did-not-run.
- Check the change with the diff (`git diff --name-status <base> HEAD` in the copy): only
  the files the mode may change, declared as `Mode.output_scope`, and never a file that
  decides the verdict (the tests, their shared setup, the runner's configuration).

## 4. An honest ending
- Hand results back with `repo_change.report(ctx, "result.json", {...})`
  (`result/changes.patch`, `result/files/`).
- `score()` reads the verdict the run produced (1 for the asked-for result, 0 for "not
  reproducible"); `adversarial_samples.json` holds one or two cases that tempt a false
  success for this brief, one of them the tool's own check not running (a crash, a build
  error).
- Bound to a Task (`task_ref`): no adversarial cases (the Task's scorer decides success),
  and the standard `score()`, the mean of `run.facts["item_scores"]`, unless the brief
  explicitly asks for a custom one:
      def score(self, run):
          scores = [entry["score"] for entry in run.facts.get("item_scores", [])]
          return sum(scores) / len(scores) if scores else 0.0
  `item_scores` entries are dicts with a `"score"` key, not bare floats. Declare
  `produces=("item_scores",)` on the Task-bound `data` node so the spine writes them to
  facts.json, and a `data_parallelism` knob (`nn.Knob(8, "int", lo=1, hi=64, frozen=True,
  description="concurrent items")`, `parallelism_knob="data_parallelism"` on the node):
  default 1, with the reason in the description, when items share one mutable target.
"""


@dataclass(frozen=True)
class Selection:
    """What `select` picked: the example shown whole (None when nothing fits), a second
    kind's example shown by its ``ops.py`` only, and why."""

    example: Example | None
    extra: Example | None
    reason: str

    @property
    def fits(self) -> bool:
        return self.example is not None

    @property
    def examples(self) -> tuple[Example, ...]:
        return tuple(e for e in (self.example, self.extra) if e is not None)


def root() -> Path:
    return ROOT


def declared_kind(strategy: Any) -> str:
    """The output kind a plan declares (C57's ``output.kind``, or ``output_kind`` once the
    strategy review copied it into brief.json), or '' for none or an unknown one."""
    if isinstance(strategy, str):
        try:
            strategy = json.loads(strategy[strategy.find("{"):strategy.rfind("}") + 1])
        except ValueError:
            return ""
    if not isinstance(strategy, dict):
        return ""
    output = strategy.get("output")
    kind = output.get("kind") if isinstance(output, dict) else strategy.get("output_kind")
    return str(kind) if kind in KINDS else ""


def _score(example: Example, text: str) -> int:
    return sum(weight for pattern, weight in example.signals if re.search(pattern, text, re.MULTILINE))


#: Words that say a brief's target is built for the JVM, whatever builds it.
_JVM = r"\b(?:java|junit|jvm|maven|mvn|gradle|pom\.xml)\b"
#: Words that name a target that is neither Python nor the JVM: no example (all Python
#: modes) is for it, so none is shown and the builder gets the skeleton.
_OTHER_TARGET = (
    r"\bgolang\b", r"\bgo\.mod\b", r"\bgo\s+(?:modules?|programs?|projects?|packages?)\b",
    r"\brust(?:c)?\b", r"\bcargo\b", r"\bkotlin\b",
    r"\bnode\.?js\b", r"\bnpm\b", r"\byarn\b", r"\bpnpm\b", r"\bpackage\.json\b",
    r"\btypescript\b", r"\btsconfig\b", r"\btsc\b",
)


def _candidates(text: str) -> tuple[Example, ...]:
    """The examples a brief may be shown: when its words name a target some examples are
    for (`Example.target`), those only; when they name a JVM target or one neither Python
    nor the JVM (`_JVM`, `_OTHER_TARGET`) none is for, none, never a Python one; else the
    examples for no target in particular."""
    named = tuple(example for example in EXAMPLES
                  if example.target and re.search(example.target, text, re.IGNORECASE))
    if (named or re.search(_JVM, text, re.IGNORECASE)
            or any(re.search(pattern, text, re.IGNORECASE) for pattern in _OTHER_TARGET)):
        return named
    return tuple(example for example in EXAMPLES if not example.target)


def select(brief: str, words: str = "", *, kind: str = "") -> Selection:
    """The example of the declared output ``kind``; with none declared, of the brief's
    words (the plan's approach, ``words``, settles a brief that says too little). A kind
    scores when its words reach `MIN_SCORE`; a second kind that also does adds its
    ``ops.py``. Nothing scoring: no example (`SKELETON`). A brief whose words name a target
    some examples are for is shown one of those or none (`_candidates`)."""
    candidates = _candidates(f"{brief}\n{words}")
    if kind in KINDS:
        of_kind = [example for example in candidates if example.kind == kind]
        if of_kind:
            return Selection(of_kind[0], None, f"the plan declares its output kind `{kind}`")
        return Selection(None, None, f"The plan declares its output kind `{kind}`, and no "
                                     "example of that kind is for the brief's target")
    for source, text in (() if kind in KINDS else
                         (("the brief", brief), ("the brief and the plan", f"{brief}\n{words}"))):
        ranked = sorted(((_score(example, text.lower()), index) for index, example in enumerate(candidates)),
                        key=lambda pair: (-pair[0], pair[1]))
        picked = [candidates[index] for score, index in ranked[:2] if score >= MIN_SCORE]
        if picked:
            return Selection(picked[0], picked[1] if len(picked) > 1 else None,
                             f"{source} reads as a mode whose output kind is `{picked[0].kind}` "
                             "(by its words; the plan declares none)")
        if not words:
            break
    return Selection(None, None, "No example is of this brief's kind (the plan declares none, "
                                 "and its words name none of the examples)")


def source(example: Example, only: str = "") -> str:
    """Every file of an example, README, adversarial cases and fixtures included; or the
    one file ``only`` names."""
    folder = ROOT / example.name
    blocks = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or (only and path.name != only):
            continue
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            text = f"(not text: {path.stat().st_size} bytes)\n"
        blocks.append(f"# --- {path.relative_to(folder)} ---\n{text}")
    return "\n\n".join(blocks)


def write_reference(ctx: Any, brief: str, words: str = "", *, kind: str = "") -> str:
    """Write the pick to ``reference.md`` and return what the prompts show of it (the
    ``reference`` fact)."""
    from refactory_dsh.create_ops import REFERENCE_FILE

    picked = select(brief, words, kind=kind)
    if picked.example is None:
        ctx.write_text(REFERENCE_FILE, f"{picked.reason}.\n\n{SKELETON}")
        return (f"No worked example is of this brief's kind; `{REFERENCE_FILE}` in the run "
                "directory lists the safe parts every example shares: build on them, and "
                "don't search other checkouts.")
    example = picked.example
    parts = ["# Worked example\n\n"
             f"{picked.reason}: {ADAPT}. Keep its safe parts (the run's own copy of the "
             "input, the claim checked before any model call with the honest 'not "
             "reproducible' when it does not hold, verdicts that tell a failed check from "
             "one that did not run, the diff checked against what may change, results "
             "under `result/`, adversarial cases that tempt a false success) and change "
             "what the brief asks for: the example's language, test runner and file names "
             "are its own target's, so take yours from the brief's target.\n",
             f"\n## {example.name}/{example.mode} ({example.kind}): {example.shows}\n\n"
             f"{source(example)}\n"]
    if picked.extra is not None:
        extra = picked.extra
        parts.append(f"\n## Also of this brief's kinds: {extra.name} ({extra.kind}), its ops.py only\n\n"
                     f"{source(extra, only='ops.py')}\n")
    ctx.write_text(REFERENCE_FILE, "".join(parts))
    names = ", ".join(f"`{e.name}`" for e in picked.examples)
    return (f"The worked example {names} ({picked.reason}) is in `{REFERENCE_FILE}` in the run "
            f"directory: {ADAPT}.")
