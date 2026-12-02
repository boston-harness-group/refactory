"""The package's success condition, and how each of its outputs is checked: one reader
for every consumer (C55, shared with C57's verifier).

The single source of truth is the approved design's ``## Success check`` section, which the
person approves at the gate and corrects there (`build_loop`'s ``apply_corrections`` keeps
``design.md`` up to date with each correction). The strategy's ``output`` (``{"kind",
"success"}``, C57) is the planner's first draft: `read` falls back to it only while the
design has no section. Every consumer reads through `read`: the verifier (C57), the
``output_kind`` and ``success_condition`` fields of ``brief.json`` (`adopt`), the approval
card (`card`) and the success author's cases (`success_author`). So a correction to the
condition at the gate reaches all of them.

The section, in a package's ``design.md``::

    ## Success check
    Condition: <the brief's success condition, in the brief's words>
    - changes_code: the fix to the person's repository
    - writes_test: the regression test it writes

Each bullet is one output the tool hands back, ``<kind>: <what it is>``, a kind one of
`OUTPUT_KINDS` (C57's, plus ``writes_files``). Each kind has a contract (`CONTRACTS`), the
way a checker independent of the builder checks that output; an output of any other kind
has none and is checked only by the platform's generic cases (`platform_cases`), which
the card says in plain words.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: The section's heading.
HEADING = "Success check"

#: What each output kind is, and when it has succeeded (C57's `verification.OUTPUT_KINDS`,
#: with ``writes_files`` for files the tool hands back that are not code, tests or a report).
OUTPUT_KINDS: dict[str, str] = {
    "changes_code": "a change to code: the change does what the brief asks, in the code it "
                    "names",
    "writes_test": "a test: it tests what the brief describes; a test written to reproduce a "
                   "defect fails on the code as it is, for the reason the brief gives, and is "
                   "correct output when it does -- the defect is not this run's to fix",
    "writes_check": "a check (a command, script or rule that decides pass or fail): it passes "
                    "on what the brief calls good and fails on what it calls bad",
    "writes_report": "a report: what it says is true of its inputs, and it covers what the "
                     "brief asks it to",
    "writes_files": "files the tool produces: each one is what the brief asks for, and "
                    "resolves or parses as its kind of file does",
}

#: How a checker independent of the builder checks each kind of output (C55).
CONTRACTS: dict[str, str] = {
    "changes_code": "a hidden test written from the brief, run on the tool's change",
    "writes_test": "several independently written fixes, correct and plausibly wrong, that "
                   "the tests must tell apart",
    "writes_check": "several independently written fixes, correct and plausibly wrong, that "
                    "the check must tell apart",
    "writes_files": "the produced files resolved or parsed by a method of the checker's own",
    "writes_report": "a synthetic input whose answer is known, against the report's verdict",
}

#: What an output with no contract is checked by, in the card's words.
GENERIC = ("only the platform's generic cases, which are advice: the input's code crashing "
           "and an unrelated failing test (for Python inputs only), and the tool run again "
           "on its own result")

_SECTION = re.compile(r"^##[ \t]+" + re.escape(HEADING) + r"[ \t]*\n(.*?)(?=^##[ \t]|\Z)",
                      re.M | re.S | re.I)
_CONDITION = re.compile(r"^\s*condition\s*:\s*(.+?)\s*$", re.M | re.I)
_OUTPUT = re.compile(r"^\s*[-*]\s*`?([A-Za-z][\w-]*)`?\s*:\s*(.+?)\s*$", re.M)


@dataclass(frozen=True)
class Output:
    """One output the tool hands back: its kind, and what it is."""

    kind: str
    what: str = ""

    @property
    def contract(self) -> str:
        """How it is checked independently of the builder, or '' when its kind has none."""
        return CONTRACTS.get(self.kind, "")


@dataclass(frozen=True)
class SuccessCheck:
    """The success condition and the outputs. ``source`` is where it was read: ``design``
    (the approved section), ``strategy`` (the plan's draft) or ``""`` (neither)."""

    condition: str = ""
    outputs: tuple[Output, ...] = ()
    source: str = ""
    problems: tuple[str, ...] = ()

    @property
    def kind(self) -> str:
        """The first output's kind, for a consumer that judges one (C57's verifier)."""
        return self.outputs[0].kind if self.outputs else ""

    @property
    def contracted(self) -> tuple[Output, ...]:
        return tuple(output for output in self.outputs if output.contract)

    def to_json(self) -> dict[str, Any]:
        return {"condition": self.condition, "source": self.source,
                "outputs": [{"kind": o.kind, "what": o.what, "contract": o.contract}
                            for o in self.outputs]}


def parse(design: str) -> SuccessCheck | None:
    """The design's section, or None when it has none; ``problems`` says what is wrong."""
    match = _SECTION.search(design or "")
    if match is None:
        return None
    body = match.group(1)
    found = _CONDITION.search(body)
    condition = found.group(1).strip().strip("\"'“”").strip() if found else ""
    outputs = tuple(Output(kind.strip().lower(), what.strip())
                    for kind, what in _OUTPUT.findall(body) if kind.strip().lower() != "condition")
    problems = []
    if not condition:
        problems.append(f"`## {HEADING}` has no `Condition:` line with the brief's success "
                        "condition")
    if not outputs:
        problems.append(f"`## {HEADING}` lists no output (`- <kind>: <what>`, a kind one of "
                        + ", ".join(OUTPUT_KINDS) + ")")
    return SuccessCheck(condition, outputs, "design", tuple(problems))


def from_strategy(strategy: Any) -> SuccessCheck | None:
    """The plan's ``output`` (``{"kind", "success"}``, C57) as a draft, or None."""
    if isinstance(strategy, str):
        try:
            strategy = json.loads(strategy[strategy.index("{"): strategy.rindex("}") + 1])
        except (ValueError, json.JSONDecodeError):
            return None
    output = strategy.get("output") if isinstance(strategy, dict) else None
    if not isinstance(output, dict):
        return None
    kind = str(output.get("kind") or "").strip()
    if not kind:
        return None
    condition = str(output.get("success") or "").strip() or OUTPUT_KINDS.get(kind, "")
    return SuccessCheck(condition, (Output(kind, str(output.get("what") or "")),), "strategy")


def read(run: Path | str) -> SuccessCheck:
    """The run's success check: the approved design's section (as corrections left it),
    else the strategy's draft, else an empty one with the reason in ``problems``."""
    run = Path(run)
    try:
        design = (run / "design.md").read_text()
    except (OSError, UnicodeDecodeError):
        design = ""
    found = parse(design)
    if found is not None:
        return found
    try:
        drafted = from_strategy((run / "strategy.json").read_text())
    except (OSError, UnicodeDecodeError):
        drafted = None
    if drafted is not None:
        return drafted
    return SuccessCheck(problems=(f"neither the design's `## {HEADING}` nor the strategy's "
                                  "`output` names the success condition",))


def adopt(run: Path | str) -> SuccessCheck:
    """Bring ``brief.json``'s ``output_kind`` and ``success_condition`` (C57) in line with
    `read`, so a correction to the section reaches every reader of the brief."""
    run = Path(run)
    check = read(run)
    path = run / "brief.json"
    try:
        brief = json.loads(path.read_text())
    except (OSError, ValueError):
        return check
    if not isinstance(brief, dict):
        return check
    if check.kind:
        brief.update({"output_kind": check.kind, "success_condition": check.condition,
                      "success_check": check.to_json()})
    else:
        for key in ("output_kind", "success_condition", "success_check"):
            brief.pop(key, None)
    path.write_text(json.dumps(brief, indent=2) + "\n")
    return check


def card(check: SuccessCheck) -> str:
    """The approval card's lines: the condition, and how each output is checked; an output
    with no contract, or a design with no section, said in plain words."""
    if not check.outputs:
        return (f"Success check: none is named, so the tool is checked by {GENERIC}."
                + "".join(f"\n- {problem}" for problem in check.problems
                          if check.source == "design"))
    where = "" if check.source == "design" else " (the plan's draft; the design names none)"
    lines = [f"Success check{where}: {check.condition or '(no condition given)'}"]
    for output in check.outputs:
        how = output.contract or f"nothing of its own (no contract for {output.kind!r}), so {GENERIC}"
        what = f" ({output.what})" if output.what else ""
        lines.append(f"- {output.kind}{what}: checked by {how}")
    lines.extend(f"- {problem}" for problem in check.problems)
    return "\n".join(lines)
