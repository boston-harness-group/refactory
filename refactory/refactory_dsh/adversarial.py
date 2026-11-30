"""Cases a created mode must not report as a success, declared by its package (C33).

A built tool can compute the right answer on the brief's samples and still lie about
success elsewhere: a migration that scans two import spellings and reports "done" with
``from shopkit import legacy`` left behind, a regression-check writer that counts a check
which crashes as one that caught the defect. The smoke cannot see that, since it runs the
friendly sample. So a package declares one or two cases built to tempt a false success, in
`FILE` at its root, and after a passing smoke the package check runs each the way the
smoke runs (on copies of the input, in an input-guard window) and refuses a mode that
claims success on one.

The declaration, a JSON list of one or two objects::

    [{"name": "a generated check that crashes",
      "why": "a check that errors must be reported as a failed generation, not as a "
             "detected defect",
      "knobs": {"repo": "./fixtures/crashing-check"},
      "expect": "fail"}]

* ``name`` and ``why``: what the case is, and the false success it tempts (for the
  reviewers, who judge whether it is meaningful).
* ``knobs``: knob values for the run, over the brief's samples. A value starting ``./``
  names a file or folder inside the package (a fixture shipped beside it).
* ``expect``: ``fail``, the run must stop with an error of its own (a non-zero exit); or
  ``no_success``, it must not report success: it stops with an error, or it finishes with
  a score of 0 or below. A mode whose smoke scored 0 or below cannot tell success by its
  score, so a finished run counts as a success claim for it.
* ``mode`` (optional): the mode to run, by name; the smoke's by default.

How a run is judged (`verdict`) follows the empty-input check: a run that was stopped or
could not start (a timeout, no model) is **inconclusive**, a warning and not a finding.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

#: The declaration, at the package's root.
FILE = "adversarial_samples.json"

#: The receipt the package check writes in the run directory.
RECEIPT = "adversarial.json"

#: The outcomes a case may expect.
EXPECT = ("fail", "no_success")

#: How many cases a package declares: enough to tempt the false success the brief invites,
#: few enough that the check stays one smoke's length per case.
MAX_CASES = 2

#: A knob value naming a path inside the package.
IN_PACKAGE = "./"


class Finding(ValueError):
    """The mode reported success on a case declared to tempt a false one: a repairable
    code finding, typed. Its reason quotes names the package chose, so it is never
    classified by its words."""

    def __init__(self, receipt: dict[str, Any]):
        self.receipt = receipt
        super().__init__(f"adversarial case check: {receipt.get('reason')}")


def load(root: Path) -> list[dict[str, Any]] | None:
    """The package's declared cases, or None when it declares none. Raises `ValueError`
    for a file that is not JSON (`problems` says so as a finding)."""
    path = Path(root) / FILE
    if not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"{FILE} is not valid JSON: {exc}") from exc
    return loaded if isinstance(loaded, list) else [loaded]


def problems(root: Path, *, required: bool = False,
             modes: dict[str, list[str]] | None = None, package: str = "") -> list[str]:
    """Everything wrong with the package's declaration, as reasons; read, never run.

    ``required``: a package without one is refused (a new package). ``modes``, when the
    structural check could construct them, maps each ``<package>/<mode>`` to its knobs, so
    a case naming an unknown mode or knob is refused too.
    """
    root = Path(root)
    hint = (f"declare 1-{MAX_CASES} cases that tempt a false success in {FILE} at the "
            "package root: a list of {\"name\", \"why\", \"knobs\", \"expect\": \"fail\" or "
            "\"no_success\"}")
    try:
        cases = load(root)
    except ValueError as exc:
        return [f"{exc}; {hint}"]
    if cases is None:
        return [f"the package declares no adversarial cases: {hint}"] if required else []
    if not 1 <= len(cases) <= MAX_CASES:
        return [f"{FILE} declares {len(cases)} cases; {hint}"]
    found: list[str] = []
    smoke_mode = sorted(modes)[0] if modes else ""
    for index, case in enumerate(cases, 1):
        where = f"{FILE} case {index}"
        if not isinstance(case, dict):
            found.append(f"{where} is not an object; {hint}")
            continue
        for field in ("name", "why"):
            if not str(case.get(field) or "").strip():
                found.append(f"{where} has no {field!r}: say what the case is and the false "
                             "success it tempts")
        if case.get("expect") not in EXPECT:
            found.append(f"{where}: expect is {case.get('expect')!r}, not one of "
                         + ", ".join(repr(e) for e in EXPECT))
        knobs = case.get("knobs")
        if not isinstance(knobs, dict) or not knobs or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in knobs.items()):
            found.append(f"{where}: knobs must be a non-empty object of knob names to string "
                         "values")
            knobs = {}
        mode_name = str(case.get("mode") or "").strip()
        identifier = f"{package}/{mode_name}" if mode_name else smoke_mode
        if modes and identifier not in modes:
            found.append(f"{where} names the mode {mode_name!r}, which the package does not "
                         f"have: {', '.join(sorted(modes))}")
        elif modes:
            unknown = sorted(set(knobs) - set(modes[identifier]))
            if unknown:
                found.append(f"{where} sets {', '.join(unknown)}, which {identifier} does not "
                             f"declare: {', '.join(modes[identifier]) or '(no knobs)'}")
        for knob, value in knobs.items():
            if not value.startswith(IN_PACKAGE):
                continue
            target = (root / value).resolve()
            if not target.is_relative_to(root.resolve()):
                found.append(f"{where}: {knob}={value} leaves the package")
            elif not target.exists():
                found.append(f"{where}: {knob}={value} names nothing in the package; ship the "
                             "case's input as a fixture there")
    return found


def knob_values(case: dict[str, Any], root: Path) -> dict[str, str]:
    """The case's knob values, a ``./`` path made absolute inside the package at ``root``."""
    return {str(k): (str((Path(root) / v).resolve()) if str(v).startswith(IN_PACKAGE)
                     else str(v)) for k, v in dict(case.get("knobs") or {}).items()}


def verdict(case: dict[str, Any], *, ok: bool, timed_out: bool, error: str,
            score: float | None, smoke_score: float | None) -> tuple[str, str]:
    """``(status, reason)`` for one case's run: ``pass``, ``finding`` or ``inconclusive``."""
    from refactory_dsh.authoring_evidence import failure_kind

    name = str(case.get("name") or "a case")
    if timed_out:
        return "inconclusive", f"the case {name!r} was stopped before it ended"
    if not ok:
        kind = failure_kind(error)
        if kind != "code_failure":
            return "inconclusive", f"the case {name!r} could not run ({kind}): {error}"
        return "pass", f"the mode stopped on the case {name!r}: {error or '(no message)'}"
    why = str(case.get("why") or "").strip()
    tail = (f" ({why})" if why else "") + (
        ". Check the brief's success condition directly and report a failure when it does "
        "not hold; a crash or error is never a success")
    if case.get("expect") == "no_success":
        scored = smoke_score is not None and smoke_score > 0
        if scored and (score is None or score <= 0):
            return "pass", f"the mode finished the case {name!r} without reporting success " \
                           f"(score {score})"
        if not scored:
            return "finding", (
                f"the mode finished the case {name!r}, declared not to succeed, and its score "
                f"cannot tell success from failure (its smoke scored {smoke_score}), so "
                f"finishing reports success{tail}")
        return "finding", (f"the mode reported success (score {score}) on the case {name!r}, "
                           f"declared not to succeed{tail}")
    return "finding", (f"the mode finished (exit 0) on the case {name!r}, declared to fail: it "
                       f"must stop with an error{tail}")
