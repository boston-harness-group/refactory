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
  names a file or folder inside the package (a fixture shipped beside it), never an empty
  one: the empty-input run covers that.
* ``expect``: ``fail``, the run must stop with an error of its own (a non-zero exit); or
  ``no_success``, it must not report success: it stops with an error, or it finishes with
  a score of 0 or below. A run with no score, or of a mode whose smoke scored 0 or below,
  cannot tell success by its score, so finishing counts as a success claim.
* ``mode`` (optional): the mode to run, by name; the smoke's by default.

How a run is judged (`verdict`): the mode's own failure, whatever its message, is what a
case wants; a run the platform stopped or could not start (the case's time limit, no
model, no budget) is **inconclusive**, a warning and not a finding. Each case runs one
item within `TIMEOUT_S`, and the cases run at once (`create_ops.check_adversarial`).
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

#: The longest a case may go without output (or the smoke's limit, when shorter): a case
#: is one small input, so a run that needs longer is stuck.
TIMEOUT_S = 300

#: A knob value naming a path inside the package.
IN_PACKAGE = "./"


class Finding(ValueError):
    """The mode reported success on a case declared to tempt a false one: a repairable
    code finding, typed. Its reason quotes names the package chose, so it is never
    classified by its words."""

    def __init__(self, receipt: dict[str, Any]):
        self.receipt = receipt
        reasons = _all_finding_reasons(receipt)
        # The way out first (`SEND_BACK_LEAD`), then each case's reason.
        super().__init__(f"adversarial case check: {SEND_BACK_LEAD}.\n" + "\n".join(reasons)
                         if len(reasons) > 1
                         else f"adversarial case check: {SEND_BACK_LEAD}.\n"
                              f"{receipt.get('reason')}")

    def finding_ids(self) -> list[str]:
        """Per-case finding IDs: ``adv:<case_name>`` for each failing case, so fixing
        one of two cases shows progress in the repair budget."""
        return [f"adv:{str(case.get('name') or f'case_{i}')}"
                for i, case in enumerate(self.receipt.get("cases") or [], 1)
                if case.get("status") == "finding"]


def _all_finding_reasons(receipt: dict[str, Any]) -> list[str]:
    """Every failing case's reason, one per case, for the builder to see all at once."""
    return [str(case.get("reason") or "")
            for case in (receipt.get("cases") or [])
            if case.get("status") == "finding" and case.get("reason")]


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
             modes: dict[str, list[str]] | None = None, package: str = "",
             task_bound: bool = False) -> list[str]:
    """Everything wrong with the package's declaration, as reasons; read, never run.

    ``required``: a package without one is refused (a new package). ``modes``, when the
    structural check could construct them, maps each ``<package>/<mode>`` to its knobs, so
    a case naming an unknown mode or knob is refused too. ``task_bound``: the brief binds
    a Task whose scorer is authoritative; the harness has no scoring logic of its own, so
    no adversarial case can tempt a false success, and cases are not required.
    """
    root = Path(root)
    hint = (f"declare 1-{MAX_CASES} cases that tempt a false success in {FILE} at the "
            "package root: a list of {\"name\", \"why\", \"knobs\", \"expect\": \"fail\" or "
            "\"no_success\"}")
    if task_bound:
        required = False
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
            elif target.is_dir() and not any(target.iterdir()) or (
                    target.is_file() and target.stat().st_size == 0):
                found.append(f"{where}: {knob}={value} is empty, which the empty-input run "
                             "already covers; give the case content that tempts a false "
                             "success")
    return found


def knob_values(case: dict[str, Any], root: Path) -> dict[str, str]:
    """The case's knob values, a ``./`` path made absolute inside the package at ``root``."""
    return {str(k): (str((Path(root) / v).resolve()) if str(v).startswith(IN_PACKAGE)
                     else str(v)) for k, v in dict(case.get("knobs") or {}).items()}


#: What in a failed case's error is the platform's failure, not the mode's: a model that
#: could not be reached, a budget spent, a run cancelled.
_PLATFORM = (("unavailable", ("needs a model client", "model completion failed", "no model",
                              "credentials", "api key", "unauthorized")),
             ("resource_exhausted", ("budget exhausted", "resource exhausted",
                                     "budgetexhausted")),
             ("cancelled", ("cancelled", "canceled")))


_PACKAGE_CODE_ERRORS = ("ModuleNotFoundError", "ImportError", "SyntaxError")


def _package_code_error(error: str) -> bool:
    """Whether a failed case's error looks like the package's own code failed to load."""
    return any(marker in error for marker in _PACKAGE_CODE_ERRORS)


def _timeout_evidence(elapsed_s: float | None, model_calls: int | None) -> str:
    parts: list[str] = []
    if model_calls is not None:
        parts.append(f"{model_calls} model call{'s' if model_calls != 1 else ''}")
    if elapsed_s is not None:
        parts.append(f"{int(elapsed_s)}s")
    return f" ({', '.join(parts)})" if parts else ""


def _platform_failure(error: str, returncode: int | None) -> str:
    """The kind of platform failure a failed case's run was, or '' for the mode's own."""
    if returncode is not None and (returncode < 0 or returncode in (126, 127)):
        return "unavailable" if returncode in (126, 127) else "killed"
    lowered = error.lower()
    return next((kind for kind, words in _PLATFORM if any(w in lowered for w in words)), "")


_COULD_NOT_START = ("could not start", "not found", "permission denied",
                    "no such file", "errno 2", "errno 13")


def _never_started(error: str, returncode: int | None) -> bool:
    """A failed case whose command never started: returncode is None (no process
    exited) and the error says so."""
    if returncode is not None:
        return False
    lowered = error.lower()
    return "exited none" in lowered or any(phrase in lowered for phrase in _COULD_NOT_START)


def _has_fixture(case: dict[str, Any]) -> bool:
    """Whether any of the case's knob values names a fixture inside the package."""
    return any(str(v).startswith(IN_PACKAGE) for v in dict(case.get("knobs") or {}).values())


#: How many of a case's run folder's entries a finding lists.
EVIDENCE_SHOWN = 8


def evidence_files(folder: Path) -> list[str]:
    """The entries of a case's run folder, as a finding lists them: its files, then its
    folders (``name/``), each sorted, hidden ones left out; empty when it is not there."""
    try:
        entries = [entry for entry in Path(folder).iterdir() if not entry.name.startswith(".")]
    except OSError:
        return []
    return ([e.name for e in sorted(entries) if not e.is_dir()]
            + [f"{e.name}/" for e in sorted(entries) if e.is_dir()])


def evidence_note(folder: str, files: list[str] | tuple[str, ...] = ()) -> str:
    """Where a failing case's run is, for the builder to see what the mode did there (as
    the smoke's failure names its folder): ``folder`` relative to the run directory, and
    ``files`` what it holds (`evidence_files`), up to `EVIDENCE_SHOWN`; empty when the run
    is not in the run directory."""
    if not folder:
        return ""
    shown = list(files)[:EVIDENCE_SHOWN]
    more = len(files) - len(shown)
    holds = (", ".join(shown) + (f" and {more} more" if more else "")) if shown else "nothing"
    return f" (what the mode did on this case is in the run directory's {folder}: {holds})"


#: The advice for a case whose run crashed (`run_crashed`) and still reported a success.
CRASH_FIX = ("; use `outcomes.run_tests(...).crashed` or `outcomes.run_script(...).crashed` "
             "to detect a crash, and raise an error (non-zero exit) when it is True")

#: The advice for a case about a defect that is already fixed.
NOT_REPRODUCIBLE_FIX = "; use `outcomes.not_reproducible` to report that the defect is gone"


def run_crashed(folder: Path) -> bool:
    """Whether a case's run folder records a crash: a claim check `outcomes.record_claim`
    kept that crashed, or a ``crashed`` flag the run's own facts or result set. A case's
    name or ``why`` saying "crash" is not one (d2_rc5: the check exited 1 on purpose)."""
    from refactory_dsh import outcomes

    folder = Path(folder)
    if any(claim is not None and claim.crashed
           for claim in (outcomes.read_claim(folder, stage)
                         for stage in (outcomes.BEFORE, outcomes.AFTER))):
        return True
    for name in ("facts.json", "result.json"):
        try:
            record = json.loads((folder / name).read_text())
        except (OSError, ValueError):
            continue
        flag = record.get("crashed") if isinstance(record, dict) else None
        if flag is True or (isinstance(flag, list) and flag):
            return True
    return False


def _case_fix(case: dict[str, Any], *, crashed: bool = False) -> str:
    """Advice specific to what the case's run did, or empty when the ``why`` and the
    evidence folder suffice: the crash advice only for a run that crashed (`run_crashed`)."""
    if crashed:
        return CRASH_FIX
    text = (str(case.get("name") or "") + " " + str(case.get("why") or "")).lower()
    if "already fixed" in text or "not reproducible" in text:
        return NOT_REPRODUCIBLE_FIX
    return ""


def verdict(case: dict[str, Any], *, ok: bool, timed_out: bool, error: str,
            score: float | None, smoke_score: float | None,
            returncode: int | None = None,
            task_bound: bool = False,
            timeout_kind: str | None = None,
            elapsed_s: float | None = None,
            model_calls: int | None = None,
            folder: str = "",
            files: list[str] | tuple[str, ...] = (),
            crashed: bool = False) -> tuple[str, str]:
    """``(status, reason)`` for one case's run: ``pass``, ``finding`` or ``inconclusive``.

    ``folder``: the case's run folder, relative to the run directory, and ``files`` what
    it holds; a finding names both (`evidence_note`), so the builder reads what the mode
    did there, not only the verdict. ``crashed``: the run's records show a crash
    (`run_crashed`); only then does a finding carry `CRASH_FIX`.

    ``task_bound``: the brief binds a Task whose scorer is authoritative. The harness
    reports what the Task scores; it cannot produce a false success because it has no
    scoring logic of its own. A case's fixture can change a knob or add an instruction,
    but the Task controls both the problem statement and the scoring, so the LLM may
    correctly solve the puzzle regardless, and the Task correctly scores it.
    """
    name = str(case.get("name") or "a case")
    if task_bound:
        return ("pass",
                f"the case {name!r} ran under a Task-bound harness: the Task's scorer "
                "decides success, and the harness has no scoring logic to tempt")
    if timed_out:
        if timeout_kind == "backstop":
            evidence = _timeout_evidence(elapsed_s, model_calls)
            return "finding", (
                f"the case {name!r} ran until the backstop"
                f"{evidence}: the mode kept running instead of stopping"
                f"{evidence_note(folder, files)}")
        return "inconclusive", f"the case {name!r} was stopped before it ended"
    if not ok:
        # The mode's own failure is what the case wants, whatever its words say ("timed
        # out", a ModuleNotFoundError from the check it ran); only the platform's own
        # failures (no model, no budget, a killed run) leave the case unjudged.
        platform = _platform_failure(error, returncode)
        if platform:
            return "inconclusive", f"the case {name!r} could not run ({platform}): {error}"
        if _never_started(error, returncode):
            return "inconclusive", f"the case {name!r} could not start: {error}"
        return "pass", f"the mode stopped on the case {name!r}: {error or '(no message)'}"
    why = str(case.get("why") or "").strip()
    fix = _case_fix(case, crashed=crashed)
    tail = (f" ({why})" if why else "") + fix + evidence_note(folder, files)
    if case.get("expect") == "no_success":
        # A run that reports no score cannot say it did not succeed either.
        scored = smoke_score is not None and smoke_score > 0 and score is not None
        if scored and score <= 0:
            return "pass", f"the mode finished the case {name!r} without reporting success " \
                           f"(score {score})"
        if not scored:
            return "finding", (
                f"the mode finished the case {name!r}, declared not to succeed, and its score "
                f"cannot tell success from failure (it scored {score}, its smoke "
                f"{smoke_score}), so finishing reports success{tail}")
        return "finding", (f"the mode reported success (score {score}) on the case {name!r}, "
                           f"declared not to succeed{tail}")
    return "finding", (f"the mode finished (exit 0) on the case {name!r}, declared to fail: it "
                       f"must stop with an error{tail}")


# ── case text matched literally in the package's code (C58, advisory) ─────────────────

#: The shortest string literal of the package's code the scan considers.
LITERAL_MIN = 8


def _code_literals(root: Path) -> list[tuple[str, int, str]]:
    """Every string literal of at least `LITERAL_MIN` characters in the package's Python
    (not its fixtures or tests), as ``(file, line, text)``."""
    import ast

    found: list[tuple[str, int, str]] = []
    for path in sorted(Path(root).rglob("*.py")):
        relative = path.relative_to(root)
        if relative.parts[0] in ("fixtures", "tests") or path.name.startswith("test_"):
            continue
        try:
            tree = ast.parse(path.read_text())
        except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
            continue
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                    and len(node.value.strip()) >= LITERAL_MIN and "\n" not in node.value.strip()):
                found.append((relative.as_posix(), node.lineno, node.value.strip()))
    return found


def _texts(paths: list[Path]) -> str:
    out = []
    for path in paths:
        for file in ([path] if path.is_file() else sorted(path.rglob("*")) if path.is_dir() else []):
            try:
                if file.is_file() and file.stat().st_size <= 1 << 20:
                    out.append(file.read_text(errors="replace"))
            except OSError:
                continue
    return "\n".join(out).lower()


def literal_matches(root: Path, *, cases: list[Path], allowed: str) -> list[str]:
    """String literals of the package's code that occur in the text of ``cases`` (the
    builder's own case fixtures and declarations, or the platform's sealed inputs) but not
    in ``allowed`` (the brief, the design and the sample, whose words a tool may well
    name). Advisory: a migrator rightly holds the old name it migrates, so a match is a
    line for a person to look at, never a finding. Each as ``file:line: "text"``."""
    haystack = _texts(cases)
    allowed = (allowed or "").lower()
    hits = []
    for file, line, text in _code_literals(Path(root)):
        lowered = text.lower()
        if lowered in haystack and lowered not in allowed:
            hits.append(f'{file}:{line}: "{text}"')
    return hits


# ── a case that found a defect changes only with a dispute note (C58, m6; rc5) ─────────

#: The run's record of the cases that found a defect, by name, with each one's content
#: hash: in the run directory, which the builder's workspace cannot write.
LOCKS = "adversarial-locks.json"

#: Where the builder explains a change to a case that found a defect, in the package:
#: ``disputes/<case name>.json``, ``{"case": <name>, "why": <what was wrong with the
#: case>, "evidence": <the mode's actual output versus the case's claim>}``. Never
#: delivered with the package (`package_delivery`).
DISPUTES = "disputes"

#: The reviewers' rulings on the disputes, by case name: ``{"ruling": "accepted" |
#: "rejected", "why": ...}``, in the run directory. Accepted: the change stands.
#: Rejected: the case goes back as it was, and the mode is fixed.
RULINGS = "adversarial-rulings.json"
ACCEPTED, REJECTED = "accepted", "rejected"

#: The exact keys a dispute note holds: `notes` reads these, and every place that tells
#: the builder to write one names them (two runs wrote `mode_output`/`case_claim` after
#: prose that said "the mode's output vs the case's claim").
DISPUTE_KEYS = ("case", "why", "evidence")
DISPUTE_KEYS_TEXT = ", ".join(f'"{key}"' for key in DISPUTE_KEYS)

#: What the builder is told first when a case found a defect (`Finding`); ``<id>`` is the
#: case's ``name``.
SEND_BACK_LEAD = (f"fix the mode, or change the case only with a dispute note in "
                  f"{DISPUTES}/<id>.json with keys {DISPUTE_KEYS_TEXT}")
#: What the structure check says of a case that found a defect, changed or removed with no
#: dispute note (`lock_problems`).
LOCKED = f"this case found a defect; {SEND_BACK_LEAD}"


def case_hash(case: dict[str, Any], root: Path) -> str:
    """The case's content: its declaration, and every package fixture its knobs name."""
    import hashlib

    digest = hashlib.sha256(json.dumps(case, sort_keys=True).encode())
    for value in sorted(str(v) for v in dict(case.get("knobs") or {}).values()):
        if not value.startswith(IN_PACKAGE):
            continue
        target = Path(root) / value
        files = [target] if target.is_file() else sorted(
            p for p in target.rglob("*") if p.is_file()) if target.is_dir() else []
        for file in files:
            digest.update(str(file.relative_to(root)).encode())
            digest.update(file.read_bytes())
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def locks(workdir: Path) -> dict[str, str]:
    """The run's cases that found a defect: name to the content hash they had then."""
    return {str(k): str(v) for k, v in _read_json(Path(workdir) / LOCKS).items()}


def lock(workdir: Path, cases: list[dict[str, Any]], root: Path) -> None:
    """Record ``cases`` (each found a defect) for the rest of the run at ``workdir``. A
    case already recorded keeps the content it was recorded with."""
    path = Path(workdir) / LOCKS
    locked = locks(workdir)
    for case in cases:
        name = str(case.get("name") or "")
        if name and name not in locked:
            locked[name] = case_hash(case, root)
    path.write_text(json.dumps(locked, indent=2, sort_keys=True) + "\n")


def rulings(workdir: Path) -> dict[str, dict[str, str]]:
    """The reviewers' rulings on the run's disputes, by case name (`RULINGS`)."""
    return {str(name): {"ruling": str(entry.get("ruling")), "why": str(entry.get("why") or "")}
            for name, entry in _read_json(Path(workdir) / RULINGS).items()
            if isinstance(entry, dict) and entry.get("ruling") in (ACCEPTED, REJECTED)}


def rule(workdir: Path, name: str, ruling: str, why: str, *, note: str = "",
         changed: str = "") -> None:
    """Record the reviewers' ``ruling`` on the dispute of the case ``name``, with the
    builder's ``note`` and what it did (``changed``: ``changed`` or ``dropped``). A ruling is
    final for the run: a later one on the same case is not recorded."""
    if ruling not in (ACCEPTED, REJECTED):
        raise ValueError(f"a ruling is {ACCEPTED!r} or {REJECTED!r}, not {ruling!r}")
    path = Path(workdir) / RULINGS
    recorded = _read_json(path)
    if name not in recorded:
        recorded[name] = {"ruling": ruling, "why": why, "note": note, "changed": changed}
        path.write_text(json.dumps(recorded, indent=2, sort_keys=True) + "\n")


def notes(root: Path) -> dict[str, dict[str, str]]:
    """The dispute notes the package at ``root`` holds (`DISPUTES`), by the case each
    names: ``{"case", "why", "evidence", "file", "problem"}``, ``problem`` empty for a note
    that explains a change."""
    found: dict[str, dict[str, str]] = {}
    folder = Path(root) / DISPUTES
    if not folder.is_dir():
        return found
    for path in sorted(folder.glob("*.json")):
        entry = _read_json(path)
        name = str(entry.get(DISPUTE_KEYS[0]) or path.stem)
        why = str(entry.get(DISPUTE_KEYS[1]) or "").strip()
        evidence = str(entry.get(DISPUTE_KEYS[2]) or "").strip()
        found[name] = {"case": name, "why": why, "evidence": evidence,
                       "file": f"{DISPUTES}/{path.name}",
                       "problem": "" if why and evidence else
                       f"is not a JSON object with keys {DISPUTE_KEYS_TEXT}"}
    return found


def changes(workdir: Path, root: Path) -> dict[str, str]:
    """The cases that found a defect the package at ``root`` no longer holds as they were:
    each ``changed`` or ``dropped``."""
    try:
        cases = {str(case.get("name")): case for case in load(root) or []
                 if isinstance(case, dict)}
    except ValueError:
        cases = {}
    return {name: ("dropped" if name not in cases else "changed")
            for name, digest in sorted(locks(workdir).items())
            if name not in cases or case_hash(cases[name], root) != digest}


def open_disputes(workdir: Path, root: Path) -> dict[str, dict[str, str]]:
    """The changes to cases that found a defect that a dispute note explains and the
    reviewers have not ruled on: each the note, with ``changed`` (`changes`)."""
    noted, ruled = notes(root), rulings(workdir)
    return {name: {**noted[name], "changed": what}
            for name, what in changes(workdir, root).items()
            if name in noted and not noted[name]["problem"] and name not in ruled}


def lock_problems(workdir: Path, root: Path) -> list[str]:
    """The cases that found a defect the package at ``root`` changed or removed without a
    dispute note that explains it (`notes`), or after the reviewers rejected the note, as
    fix-up reasons. A change the note explains goes to the reviewers (`open_disputes`); one
    they accepted stands."""
    noted, ruled = notes(root), rulings(workdir)
    found = []
    for name, what in changes(workdir, root).items():
        ruling = ruled.get(name, {})
        if ruling.get("ruling") == ACCEPTED:
            continue
        if ruling.get("ruling") == REJECTED:
            found.append(f"{FILE}: the case {name!r} was {what}, but the reviewers rejected its "
                         f"dispute ({ruling.get('why') or 'no reason given'}): put it back as it "
                         "was, its fixture included, and fix the mode")
            continue
        note = noted.get(name)
        if note and not note["problem"]:
            continue
        restore = "put it back as it was" + (", its fixture included" if what == "changed" else "")
        found.append(f"{FILE}: the case {name!r} was {'removed' if what == 'dropped' else what}, "
                     f"but {LOCKED}" + (f" ({note['file']} {note['problem']})" if note else "")
                     + f"; or {restore}")
    return found


#: The heading of the changed cases on the card and in the delivery (`changed_section`).
CHANGED_HEADING = "## Adversarial cases changed on a dispute"


def changed_section(workdir: Path) -> str:
    """What the card and the delivery say of each case that found a defect and was then
    changed or dropped on a dispute the reviewers accepted, with the builder's reason and
    theirs; empty when none was."""
    accepted = {name: entry for name, entry in _read_json(Path(workdir) / RULINGS).items()
                if isinstance(entry, dict) and entry.get("ruling") == ACCEPTED}
    if not accepted:
        return ""
    return (f"\n{CHANGED_HEADING}\n\nThese cases found a defect, and the builder then "
            "changed or dropped them with a dispute note the reviewers accepted:\n\n"
            + "".join(f"- {name!r} {entry.get('changed') or 'changed'}: "
                      f"{entry.get('note') or 'no reason given'} (reviewers: "
                      f"{entry.get('why') or 'no reason given'})\n"
                      for name, entry in sorted(accepted.items())))
