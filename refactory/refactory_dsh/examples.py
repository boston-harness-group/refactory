"""The worked examples create's builder adapts: one small, honest package per common kind.

A create run's builder had no worked example: ``reference.md`` said "design from the
brief", and in the first rounds of the C1 and D1 runs a third of the builder's tool calls
went to finding `fix_pack` in other checkouts and reading the library, before it adapted a
code-changing pattern to a test writer. The examples in ``refactory/examples`` are the
patterns, one per kind of coding pipeline, each a complete package that passes create's
own package check (`tests/test_worked_examples.py`):

- ``changes_code`` (`fix_repro`): reproduce a failing test, then fix the code until it and
  the suite pass;
- ``writes_tests`` (`repro_test`): a new test that fails on today's code for the right
  reason, source untouched;
- ``writes_check`` (`check_writer`): a check script that fails on purpose on a defect and
  passes once it is fixed;
- ``writes_report`` (`input_report`): findings in the person's files in a stated format,
  each quoted from its file.

`select` picks the example (or two) of a brief's kind by its words, and the strategy's
when the brief says too little: no model call, because the words decide. `write_reference`
puts the pick's whole source in ``reference.md``, with the reason, and says to adapt it.
The examples are built-mode code only: design mode never reads them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: Where the examples are, beside the library in the checkout.
ROOT = Path(__file__).resolve().parent.parent / "examples"

#: What ``reference.md`` tells the builder to do with the example.
ADAPT = "adapt this pattern; don't search other checkouts"


@dataclass(frozen=True)
class Example:
    """One worked example: its package, its mode, its kind and what it shows."""

    name: str
    mode: str
    kind: str
    shows: str
    #: Words that say a brief is of this kind, each with its weight.
    signals: tuple[tuple[str, int], ...]


EXAMPLES: tuple[Example, ...] = (
    Example("repro_test", "write_test", "writes_tests",
            "a new test that must fail on today's code by its own assertion, source untouched",
            ((r"\b(write|writes|writing|add|adds|generate|create)s?\b[^.]{0,40}\btests?\b", 3),
             (r"\breproduc", 2), (r"\bregression tests?\b", 2), (r"\bpytest\b", 1))),
    Example("check_writer", "write_check", "writes_check",
            "a check script that fails on purpose on a defect and passes once the fix is applied",
            ((r"\bcheck(er)? script\b", 3), (r"\b(write|writes|build|create)s?\b[^.]{0,30}\b(check|checker|lint\w*)\b", 2),
             (r"\b(detects?|catch(es)?)\b", 2), (r"\bpasses once\b", 1))),
    Example("input_report", "report", "writes_report",
            "a report in a stated format whose every finding quotes the file it is in",
            ((r"\breports?\b", 3), (r"\bsummar", 2), (r"\b(audit|findings|inventory)\b", 2),
             (r"\bread (a|the) (folder|directory|files?|logs?)\b", 2), (r"\bcit(e|ing)\b", 1))),
    Example("fix_repro", "fix", "changes_code",
            "a fix to the person's code, made only after its failing test is reproduced",
            ((r"\bfix(es)?\b", 3), (r"\bchange the code\b", 3), (r"\bpatch\b", 2),
             (r"\b(implement|refactor|migrate|repair)\b", 2), (r"\bbug\b", 1))),
)

#: The example a brief that names no kind is closest to: a mode on a repository's copy.
CLOSEST = "fix_repro"


@dataclass(frozen=True)
class Selection:
    """What `select` picked, whether it is of the brief's kind, and why."""

    examples: tuple[Example, ...]
    fits: bool
    reason: str


def root() -> Path:
    return ROOT


def _score(example: Example, text: str) -> int:
    return sum(weight for pattern, weight in example.signals if re.search(pattern, text))


def select(brief: str, strategy: str = "") -> Selection:
    """The example of the brief's kind, by its words; the strategy's words settle a brief
    that says too little. A second example joins when its kind scores at least half as
    high. Nothing scoring: the closest (`CLOSEST`), said to be no fit."""
    for source, text in (("the brief", brief), ("the brief and the strategy", f"{brief}\n{strategy}")):
        lowered = text.lower()
        scores = sorted(((_score(example, lowered), index) for index, example in enumerate(EXAMPLES)),
                        key=lambda pair: (-pair[0], pair[1]))
        best = scores[0][0]
        if best > 0:
            picked = [EXAMPLES[index] for score, index in scores[:2] if score * 2 >= best and score > 0]
            kinds = " and ".join(example.kind.replace("_", " ") for example in picked)
            return Selection(tuple(picked), True,
                             f"{source} reads as a mode that {kinds} (by its words)")
        if not strategy:
            break
    closest = next(example for example in EXAMPLES if example.name == CLOSEST)
    return Selection((closest,), False,
                     "No example is of this brief's kind; the closest pattern is a mode that "
                     f"works on a copy of the person's repository: {closest.name}")


def source(example: Example) -> str:
    """Every file of an example, README, adversarial cases and fixtures included."""
    folder = ROOT / example.name
    blocks = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            try:
                text = path.read_text()
            except UnicodeDecodeError:
                text = f"(not text: {path.stat().st_size} bytes)\n"
            blocks.append(f"# --- {path.relative_to(folder)} ---\n{text}")
    return "\n\n".join(blocks)


def write_reference(ctx: Any, brief: str, strategy: str = "") -> str:
    """Write the picked examples to ``reference.md`` and return what the prompts show of it
    (the ``reference`` fact)."""
    from refactory_dsh.create_ops import REFERENCE_FILE

    picked = select(brief, strategy)
    head = ("# Worked examples\n\n"
            f"{picked.reason}: {ADAPT}. Keep its safe parts (the run's "
            "own copy of the input, verdicts from `refactory_dsh.outcomes` or the input "
            "itself, results under `result/`, adversarial cases with a crash) and change "
            "what the brief asks for.\n"
            + ("" if picked.fits else "Nothing here is of this brief's kind: take only what applies.\n"))
    parts = [head]
    for example in picked.examples:
        parts.append(f"\n## {example.name}/{example.mode} ({example.kind.replace('_', ' ')}): "
                     f"{example.shows}\n\n{source(example)}\n")
    ctx.write_text(REFERENCE_FILE, "".join(parts))
    names = ", ".join(f"`{example.name}`" for example in picked.examples)
    return (f"The worked example {names} ({picked.reason}) is in `{REFERENCE_FILE}` in the run "
            f"directory: {ADAPT}.")
