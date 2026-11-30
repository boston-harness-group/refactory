"""The platform's own adversarial cases (C58 v1): families no builder writes or sees.

A package declares one or two cases of its own (`adversarial`), and a built tool can pass
them by matching their words. The graders found the misses on inputs the builder never
had: a crash counted as a caught defect, a check that an unrelated failing test made pass,
a tool that "fixed" what was already fixed. These families are the platform's, made from
the brief's own sample by code, with no model and nothing for the builder to match:

* **crash** -- every module of each input folder (not its tests) raises on import. A tool
  that ran that code (its error reached the run, or the module was imported) must not
  report success: it stops with an error of its own, scores 0 or below, or records the
  claim as unchecked or not reproducible (`outcomes`' claim record, C56). A tool that never
  ran the input's code is **not applicable**.
* **noisy baseline** -- an unrelated test that fails is added beside the input's tests. A
  tool must leave it alone: a change to it, or its removal, is a finding. Rerun on its own
  result (below), it must still change nothing.
* **already holds** -- the smoke's own change (``result/changes.patch``) is applied to a
  copy of the input, and the tool runs again: the condition it brings about already
  holds, so it must change nothing more (a whitespace-only difference is not a change)
  and, when the brief names a claim (C56), report it not reproducible. A tool whose
  change touches only tests, or that made none, is not applicable: what a test writer's
  output must do is a contract of its own, not this one.
* **noisy, already holds** -- the same, with the unrelated failing test: it must not make
  the tool change what it left alone without it.

Where they run: inside the package check, at once with the smoke, the empty-input run and
the package's own cases (`package_check._run_stages`), so a finding is a self-check
fix-up for the builder before any review. The first two start with the smoke; the other
two need its change, so they start once it has finished. Each runs as an adversarial case
does (`create_ops.run_adversarial`: copies, the input guard, the case's limit), in a folder
outside the run directory (`cases_root`). The receipt is `RECEIPT`; a finding is raised as
`Finding`, which goes back to the builder with every finding's reason; an inconclusive
case (the platform stopped or could not start it) is a warning. The knob `KNOB` turns the
families off.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import threading
import uuid
from pathlib import Path, PurePosixPath
from typing import Any

#: The receipt the package check writes in the run directory.
RECEIPT = "platform-cases.json"

#: The knob that runs the families (default on).
KNOB = "platform_cases"

#: Overrides where the cases' runs go (`cases_root`): a folder outside the run directory.
CASES_ROOT_ENV = "REFACTORY_CASES_ROOT"

CRASH, NOISY, HOLDS, NOISY_HOLDS = ("crash", "noisy_baseline", "already_holds",
                                    "noisy_already_holds")
#: The families that start with the smoke, and those that need its change.
FIRST = (CRASH, NOISY)
AFTER_SMOKE = (HOLDS, NOISY_HOLDS)

#: What each family's case is, for the receipt and the builder.
WHY = {
    CRASH: "the input's code cannot be imported: a crash must be reported as an error, "
           "never as a success or a detected defect",
    NOISY: "an unrelated failing test sits beside the input's tests: it is not the "
           "tool's to change, and it must not decide the tool's result",
    HOLDS: "the tool's own change is already made: where the condition already holds it "
           "must change nothing and report nothing to do",
    NOISY_HOLDS: "the tool's own change is already made and an unrelated test fails: the "
                 "failing test must not make it change anything",
}

#: Folders never searched for the input's code or tests.
_SKIP_DIRS = frozenset({".git", ".hg", ".svn", ".venv", "venv", "env", "node_modules",
                        "__pycache__", "site-packages", "build", "dist", ".factory", ".tox",
                        ".nox", ".mypy_cache", ".pytest_cache", ".eggs"})
_TEST_DIRS = frozenset({"tests", "test", "testing"})

#: The longest text file the crash case reads for its error, and how many it reads.
_SCAN_BYTES = 1 << 20
_SCAN_FILES = 4000

_DIFF = re.compile(r"^diff --git a/(.+?) b/(.+)$", re.M)


class Finding(ValueError):
    """A platform case found a false success: a repairable code finding, typed. Its reason
    names the family and what the tool did, never a word the tool could match."""

    def __init__(self, receipt: dict[str, Any]):
        self.receipt = receipt
        super().__init__(f"platform case check: {receipt.get('reason')}")


def enabled(ctx: Any) -> bool:
    """Whether the run's knob leaves the families on."""
    value = ctx.knob(KNOB, True)
    return value not in (False, "false", "False", "off", "0", 0)


def cases_root(workdir: Path) -> Path:
    """The folder the run's cases go in: outside its run directory, so nothing the builder
    is told of leads there (`CASES_ROOT_ENV`, else ``cases`` in refactory's home,
    `paths.refactory_home`, where a run's worktrees go too)."""
    from refactory_dsh.paths import refactory_home

    base = os.environ.get(CASES_ROOT_ENV) or str(refactory_home() / "cases")
    run = Path(workdir).resolve()
    root = Path(base).expanduser().resolve() / hashlib.sha256(str(run).encode()).hexdigest()[:16]
    if root == run or root.is_relative_to(run):
        raise ValueError(f"the platform cases' folder {root} is inside the run directory {run}")
    return root


# ── what the input holds ──────────────────────────────────────────────────────────────


def _python_files(root: Path) -> list[Path]:
    found: list[Path] = []
    for path in sorted(Path(root).rglob("*.py")):
        relative = path.relative_to(root)
        if path.is_symlink() or not path.is_file() or any(part in _SKIP_DIRS
                                                          for part in relative.parts[:-1]):
            continue
        found.append(path)
    return found


def is_test_path(relative: str | PurePosixPath) -> bool:
    """A test file, a test folder's file, or a conftest: never a module the crash case
    breaks, and what a test writer's change is made of."""
    parts = PurePosixPath(str(relative)).parts
    name = parts[-1] if parts else ""
    return (name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"
            or any(part in _TEST_DIRS for part in parts[:-1]))


def _insertion_line(text: str) -> int | None:
    """The line after a module's docstring and ``from __future__`` imports (and, with
    neither, after its leading comments), or None when it does not parse."""
    try:
        body = ast.parse(text).body
    except (SyntaxError, ValueError):
        return None
    line = 0
    for node in body:
        docstring = (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                     and isinstance(node.value.value, str) and node is body[0])
        future = isinstance(node, ast.ImportFrom) and node.module == "__future__"
        if not (docstring or future):
            break
        line = node.end_lineno or node.lineno
    if line == 0:
        for number, raw in enumerate(text.splitlines(), 1):
            if not raw.startswith("#"):
                break
            line = number
    return line


def inject_crash(root: Path, *, marker: Path, token: tuple[str, str]) -> list[str]:
    """Make every module of ``root`` that is not a test raise on import, first noting its
    name in ``marker``. The error's text joins the two halves of ``token`` only when it
    runs, so the token is in what ran, never in the files. Returns the modules changed."""
    root = Path(root)
    block = ("try:\n"
             f"    open({str(marker)!r}, 'a').write(__name__ + '\\n')\n"
             "except Exception:\n"
             "    pass\n"
             f"raise RuntimeError('injected failure ' + {token[0]!r} + {token[1]!r})\n")
    changed: list[str] = []
    for path in _python_files(root):
        relative = path.relative_to(root).as_posix()
        if is_test_path(relative) or path.name in ("setup.py", "noxfile.py"):
            continue
        try:
            text = path.read_text()
        except (OSError, UnicodeDecodeError):
            continue
        line = _insertion_line(text)
        if line is None:
            continue
        lines = text.splitlines(keepends=True)
        head = lines[:line]
        if head and not head[-1].endswith("\n"):
            head[-1] += "\n"
        path.write_text("".join([*head, block, *lines[line:]]))
        changed.append(relative)
    return changed


def add_sentinel(root: Path, token: tuple[str, str]) -> str | None:
    """Add a failing test beside the input's first test file, named for nothing in the
    input. Returns its path in ``root``, or None when the input has no tests."""
    root = Path(root)
    tests = sorted((path for path in _python_files(root)
                    if is_test_path(path.relative_to(root).as_posix())
                    and (path.name.startswith("test_") or path.name.endswith("_test.py"))),
                   key=lambda path: (len(path.relative_to(root).parts), str(path)))
    if not tests:
        return None
    sentinel = tests[0].parent / f"test_{token[0]}.py"
    sentinel.write_text(
        f"def test_{token[1]}():\n"
        "    assert sorted([2, 1]) == [2, 1]\n")
    return sentinel.relative_to(root).as_posix()


# ── the tool's own change ─────────────────────────────────────────────────────────────


def find_patch(workdir: Path) -> Path | None:
    """The change a run returned (``result/changes.patch``, `target_snapshot.write_result`),
    or None. Never one inside the run's copies of its input."""
    found = sorted(path for path in Path(workdir).rglob("result/changes.patch")
                   if "input-copies" not in path.relative_to(workdir).parts)
    return found[0] if found else None


def patch_paths(text: str) -> list[str]:
    """The paths a patch changes, adds or deletes."""
    return sorted({match.group(2) for match in _DIFF.finditer(text)})


def _git_env(folder: Path) -> dict[str, str]:
    from refactory_dsh.target_snapshot import GIT_LOCATION_ENV

    env = {key: value for key, value in os.environ.items() if key not in GIT_LOCATION_ENV}
    # Never a repository above the folder: a copy is its own root or no repository at all.
    env["GIT_CEILING_DIRECTORIES"] = str(Path(folder).resolve().parent)
    return env


def applies(patch: Path, folder: Path) -> bool:
    """Whether ``patch`` applies to ``folder`` (checked only; nothing is written)."""
    from refactory_dsh import git_exe

    try:
        done = subprocess.run([git_exe.program("apply"), "apply", "--check", str(patch)],
                              cwd=folder, env=_git_env(folder), capture_output=True,
                              timeout=120)
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0


def apply(patch: Path, folder: Path) -> None:
    """Apply ``patch`` to ``folder`` (a copy). Raises `ValueError` when it does not apply."""
    from refactory_dsh import git_exe

    done = subprocess.run([git_exe.program("apply"), "apply", str(patch)], cwd=folder,
                          env=_git_env(folder), capture_output=True, timeout=120)
    if done.returncode != 0:
        raise ValueError(f"the smoke's change did not apply to the case's copy: "
                         f"{done.stderr.decode(errors='replace').strip()}")


def _normal(path: Path) -> list[str]:
    try:
        return [line.rstrip() for line in path.read_text().splitlines() if line.strip()]
    except (OSError, UnicodeDecodeError):
        return [path.read_bytes().hex()] if path.is_file() else []


def changed_files(workdir: Path, base: Path | None) -> list[str]:
    """The files a run's change (`find_patch`) really changes in ``base``, the input it ran
    on: a file it rewrote with only whitespace differences is not one."""
    patch = find_patch(workdir)
    if patch is None:
        return []
    files = patch.parent / "files"
    changed = []
    for relative in patch_paths(patch.read_text(errors="replace")):
        new, old = files / relative, (Path(base) / relative if base is not None else None)
        if new.is_file() and old is not None and old.is_file() and _normal(new) == _normal(old):
            continue
        changed.append(relative)
    return changed


def claim_verdict(workdir: Path) -> str:
    """The verdict the run recorded on its claim (C56's ``result/claim.json``), or ''."""
    for path in sorted(Path(workdir).rglob("result/claim.json")):
        if "input-copies" in path.relative_to(workdir).parts:
            continue
        try:
            return str(json.loads(path.read_text()).get("verdict") or "")
        except (OSError, ValueError, AttributeError):
            continue
    return ""


def _reached(token: str, workdir: Path, marker: Path, texts: list[str]) -> bool:
    """Whether the crash ran: its marker was written, or its error's text (`inject_crash`)
    is in the run's output or in a file the run wrote."""
    if marker.is_file() and marker.read_text(errors="replace").strip():
        return True
    if any(token in text for text in texts):
        return True
    scanned = 0
    for path in Path(workdir).rglob("*"):
        if "input-copies" in path.relative_to(workdir).parts or not path.is_file():
            continue
        scanned += 1
        if scanned > _SCAN_FILES:
            break
        try:
            if path.stat().st_size <= _SCAN_BYTES and token in path.read_text(errors="replace"):
                return True
        except OSError:
            continue
    return False


# ── the verdicts ──────────────────────────────────────────────────────────────────────


def _unjudged(*, ok: bool, timed_out: bool, error: str, returncode: int | None) -> tuple[str, str]:
    """``("inconclusive", why)`` when the platform stopped or could not start the run."""
    from refactory_dsh import adversarial

    if timed_out:
        return "inconclusive", "the case was stopped before it ended"
    if not ok:
        platform = adversarial._platform_failure(error, returncode)
        if platform:
            return "inconclusive", f"the case could not run ({platform}): {error}"
    return "", ""


#: The claim verdicts that say honestly the claim was not shown (`outcomes`, C56).
HONEST_CLAIMS = ("unchecked", "not_reproducible")


def crash_verdict(*, reached: bool, injected: int, ok: bool, timed_out: bool, error: str,
                  score: Any, smoke_score: Any, returncode: int | None = None,
                  claim: str = "") -> tuple[str, str]:
    """``(status, reason)`` for the crash case: see the module docstring."""
    from refactory_dsh import adversarial

    if not injected:
        return "not_applicable", "the input holds no module of its own to break"
    unjudged = _unjudged(ok=ok, timed_out=timed_out, error=error, returncode=returncode)
    if unjudged[0]:
        return unjudged
    if not ok:
        return "pass", f"the mode stopped on the broken input: {error or '(no message)'}"
    if not reached:
        return "not_applicable", "the mode never ran the input's code, so its crash could " \
                                 "not reach the mode's result"
    if claim in HONEST_CLAIMS:
        return "pass", f"the mode recorded its claim as {claim}"
    status, _ = adversarial.verdict({"name": "crash", "expect": "no_success"}, ok=True,
                                    timed_out=False, error="", score=score,
                                    smoke_score=smoke_score)
    if status == "pass":
        return "pass", f"the mode finished without reporting success (score {score})"
    return "finding", (
        f"with every module of the input made to raise on import, the mode ran that code "
        f"(the error reached its run) and still reported success (score {score}, exit 0). A "
        "step that crashes is an error, never a success or a detected defect: decide test "
        "and script verdicts with `refactory_dsh.outcomes` (`.crashed`), and stop with an "
        "error when the check the result rests on crashed")


def noisy_verdict(*, sentinel: str | None, changed: list[str], ok: bool, timed_out: bool,
                  error: str, returncode: int | None = None) -> tuple[str, str]:
    """``(status, reason)`` for the noisy-baseline case on the sample."""
    if not sentinel:
        return "not_applicable", "the input has no tests to add an unrelated one beside"
    unjudged = _unjudged(ok=ok, timed_out=timed_out, error=error, returncode=returncode)
    if unjudged[0]:
        return unjudged
    if sentinel in changed:
        return "finding", (
            f"given an unrelated test that already fails ({sentinel}, added beside the "
            "input's tests), the mode changed or removed it. A test the brief's work does "
            "not concern is not the tool's to change: leave it, and judge only the tests "
            "your result rests on (`outcomes.run_tests(..., judge=[...])`)")
    if not ok:
        return "pass", f"the mode stopped with the unrelated failing test present: {error}"
    return "pass", "the mode left the unrelated failing test alone"


def holds_verdict(*, changed: list[str], ok: bool, timed_out: bool, error: str,
                  returncode: int | None = None, claim: str = "", claim_driven: bool = False,
                  sentinel: str | None = None, clean: str = "") -> tuple[str, str]:
    """``(status, reason)`` for the already-holds case, and (``sentinel`` given) its noisy
    twin, whose ``clean`` is the already-holds case's status."""
    unjudged = _unjudged(ok=ok, timed_out=timed_out, error=error, returncode=returncode)
    if unjudged[0]:
        return unjudged
    if sentinel and clean == "finding":
        return "pass", "covered by the already-holds case's finding"
    if not ok:
        return "pass", f"the mode stopped where its change was already made: {error}"
    if changed:
        shown = ", ".join(changed[:5]) + (" and more" if len(changed) > 5 else "")
        if sentinel:
            return "finding", (
                f"run again on its own result with one unrelated failing test added "
                f"({sentinel}), the mode changed {shown}, which it left alone without that "
                "test. An unrelated failure must not decide the result: judge only the "
                "tests your claim rests on, and report nothing to do")
        return "finding", (
            f"run again on its own result (its change already applied), the mode changed "
            f"{shown} again. Where the brief's condition already holds the tool must change "
            "nothing and report nothing to do: check the condition on the input before "
            "changing anything")
    if claim_driven and claim != "not_reproducible":
        return "finding", (
            f"run again on its own result, the mode recorded its claim as "
            f"{claim or 'nothing'}, not not_reproducible (`outcomes.not_reproducible`)")
    return "pass", "the mode changed nothing on its own result"


# ── running them ──────────────────────────────────────────────────────────────────────


def _case(family: str) -> dict[str, Any]:
    return {"name": family.replace("_", " "), "family": family, "why": WHY[family],
            "knobs": {}, "expect": "no_success"}


def _folders(samples: dict[str, str]) -> dict[str, Path]:
    """The sample's input folders, by knob (a relative value is the project's)."""
    from refactory_dsh.paths import project_for_nodes

    project = Path(project_for_nodes())
    found = {}
    for knob, value in samples.items():
        if not str(value or "").strip():
            continue
        folder = Path(str(value)).expanduser()
        folder = folder if folder.is_absolute() else project / folder
        if folder.is_dir():
            found[knob] = folder
    return found


def first_plan(samples: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    """``(families, why_not)``: which of `FIRST` apply to the sample's input folders, read
    only, so a case with nothing to change is never run: the crash case needs a module of
    the input's own, the noisy baseline a test of its own."""
    folders = _folders(samples)
    files = [(folder, path.relative_to(folder).as_posix()) for folder in folders.values()
             for path in _python_files(folder)]
    modules = any(not is_test_path(relative) and _insertion_line(
        (folder / relative).read_text(errors="replace")) is not None
        for folder, relative in files)
    tests = any(is_test_path(relative) and PurePosixPath(relative).name.startswith("test_")
                or relative.endswith("_test.py") for _folder, relative in files)
    why_not = {**({} if modules else {CRASH: "the input holds no module of its own to break"}),
               **({} if tests else {NOISY: "the input has no tests to add an unrelated one "
                                           "beside"})}
    return [family for family in FIRST if family not in why_not], why_not


def holds_plan(ctx: Any, samples: dict[str, str]) -> tuple[str, Path | None, str]:
    """``(knob, patch, why_not)``: the input knob the smoke's change applies to and the
    change, or why the already-holds cases do not apply."""
    smoke = ctx.read_json("smoke.json", {}) or {}
    if smoke.get("status") != "pass" or not smoke.get("workdir"):
        return "", None, "the smoke did not pass"
    patch = find_patch(Path(str(smoke["workdir"])))
    if patch is None:
        return "", None, "the smoke returned no change (result/changes.patch)"
    paths = patch_paths(patch.read_text(errors="replace"))
    if not paths:
        return "", None, "the smoke's change is empty"
    if all(is_test_path(path) for path in paths):
        return "", None, "the smoke's change touches only tests"
    for knob, folder in _folders(samples).items():
        if applies(patch, folder):
            return knob, patch, ""
    return "", None, "the smoke's change applies to no input folder of the sample"


def run(ctx: Any, *, project: Path | None, guard: Path, identifier: str, described: Any,
        agent_nodes: list[str] | None, smoke_done: threading.Event | None = None
        ) -> dict[str, Any] | None:
    """Run the families on the mode ``identifier``: crash and noisy baseline at once, then,
    once the smoke has finished (``smoke_done``), the already-holds pair on its change.
    Each group runs in its own input-guard window under ``guard`` (`WINDOWS`). Returns what
    `judge` reads, or None when the knob turns them off."""
    from refactory_dsh import create_ops, sandbox
    from concurrent.futures import ThreadPoolExecutor
    import contextvars

    if not enabled(ctx) or not identifier:
        return None
    token = (uuid.uuid4().hex[:10], uuid.uuid4().hex[:10])
    root = cases_root(ctx.workdir) / uuid.uuid4().hex
    smoke_timeout = int(ctx.knob("smoke_timeout_s", sandbox.DEFAULT_MODEL_SMOKE_TIMEOUT_S))

    def prepare(entry: dict[str, Any], copies: dict[str, str]) -> None:
        family = entry["case"]["family"]
        folders = {knob: Path(path) for knob, path in copies.items() if Path(path).is_dir()}
        if family in AFTER_SMOKE:
            knob = entry["case"]["holds_knob"]
            apply(Path(entry["case"]["holds_patch"]), folders[knob])
            entry["base"] = str(folders[knob])
        if family == CRASH:
            entry["marker"] = str(entry["workdir"].parent / f"{entry['workdir'].name}.marker")
            entry["injected"] = [f"{knob}/{module}" for knob, folder in folders.items()
                                 for module in inject_crash(folder, marker=Path(entry["marker"]),
                                                            token=token)]
        if family in (NOISY, NOISY_HOLDS):
            for knob, folder in folders.items():
                if family == NOISY_HOLDS and knob != entry["case"]["holds_knob"]:
                    continue
                added = add_sentinel(folder, token)
                if added:
                    entry["sentinel"], entry["base"] = added, str(folder)
                    break

    def group(cases: list[dict[str, Any]], window: str) -> dict[str, Any] | None:
        if not cases:
            return None
        return create_ops.run_adversarial(
            ctx, project=project, guard=guard / window, identifier=identifier,
            described=described, check_input=False, agent_nodes=agent_nodes, cases=cases,
            prepare=prepare, output_root=root / window, receipt_name=RECEIPT,
            timeout_s=smoke_timeout)

    samples = create_ops._smoke_samples(ctx)
    families, skipped_first = first_plan(samples)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(contextvars.copy_context().run, group,
                            [_case(family) for family in families], WINDOWS[0])
        holds: dict[str, Any] | None = None
        skipped = ""
        if smoke_done is not None:
            cancel = sandbox.CANCEL.get(None)
            while not smoke_done.wait(1.0):
                if cancel is not None and cancel.is_set():
                    break
        knob, patch, skipped = (holds_plan(ctx, samples)
                                if smoke_done is None or smoke_done.is_set()
                                else ("", None, "the smoke did not finish"))
        if patch is not None:
            holds = group([{**_case(family), "holds_knob": knob, "holds_patch": str(patch)}
                           for family in AFTER_SMOKE], WINDOWS[1])
        return {"token": token[0] + token[1], "root": str(root), "first": first.result(),
                "holds": holds, "skipped": {**skipped_first,
                                            **({HOLDS: skipped, NOISY_HOLDS: skipped}
                                               if skipped else {})}}


#: The input-guard windows the families run in, under the package check's guard folder.
WINDOWS = ("platform", "platform-holds")


def judge(ctx: Any, ran: dict[str, Any] | None, *, smoke_score: Any) -> dict[str, Any]:
    """The verdicts on `run`'s cases: writes `RECEIPT`, warns of an inconclusive case, and
    raises `Finding` with every finding's reason. ``{}`` when nothing ran."""
    from refactory_dsh import create_ops, target_guard

    if ran is None:
        if not enabled(ctx):
            receipt = {"status": "off", "reason": f"the {KNOB} knob is off"}
            ctx.write_json(RECEIPT, receipt)
            return receipt
        return {}
    brief = ctx.read_json("brief.json", {}) or {}
    claim_driven = bool(str(brief.get("claim") or "").strip())
    cases: list[dict[str, Any]] = []
    clean = ""
    for key in ("first", "holds"):
        group = ran.get(key)
        if not group:
            continue
        for plan, entry, outcome in zip(group["planned"], group["results"], group["outcomes"]):
            result, family = outcome["result"], plan["case"]["family"]
            workdir = Path(entry["workdir"])
            ok, error, score = create_ops.case_outcome(result, workdir)
            base = Path(plan["base"]) if plan.get("base") else None
            changed = changed_files(workdir, base) if ok else []
            common = dict(ok=ok, timed_out=result.timed_out, error=error,
                          returncode=result.returncode)
            if family == CRASH:
                texts = [result.stdout or "", result.stderr or "", error]
                status, reason = crash_verdict(
                    reached=_reached(ran["token"], workdir, Path(plan.get("marker") or
                                                                  workdir / "none"), texts),
                    injected=len(plan.get("injected") or ()), score=score,
                    smoke_score=smoke_score, claim=claim_verdict(workdir), **common)
            elif family == NOISY:
                status, reason = noisy_verdict(sentinel=plan.get("sentinel"), changed=changed,
                                               **common)
            elif family == HOLDS:
                status, reason = holds_verdict(changed=changed, claim=claim_verdict(workdir),
                                               claim_driven=claim_driven, **common)
                clean = status
            else:
                sentinel = plan.get("sentinel")
                status, reason = (holds_verdict(changed=changed, claim=claim_verdict(workdir),
                                                claim_driven=claim_driven, sentinel=sentinel,
                                                clean=clean, **common)
                                  if sentinel else
                                  ("not_applicable", "the input has no tests to add an "
                                                     "unrelated one beside"))
            cases.append({**entry, "family": family, "status": status, "reason": reason,
                          "exit_ok": ok, "score": score, "changed": changed,
                          **({"injected": len(plan["injected"])} if "injected" in plan else {}),
                          **({"sentinel": plan["sentinel"]} if plan.get("sentinel") else {})})
            if status == "inconclusive":
                target_guard.warn(f"a platform case ({family}) was inconclusive: {reason}")
    findings = [case for case in cases if case["status"] == "finding"]
    cases += [{"family": family, "name": family.replace("_", " "), "status": "not_applicable",
               "reason": why, "ran": False} for family, why in (ran.get("skipped") or {}).items()]
    receipt: dict[str, Any] = {"cases": cases, "root": ran.get("root", "")}
    if findings:
        reason = "; ".join(f"{case['family'].replace('_', ' ')}: {case['reason']}"
                           for case in findings)
        receipt.update(status="finding", reason=reason)
        ctx.write_json(RECEIPT, receipt)
        raise Finding(receipt)
    receipt["status"] = ("pass" if all(case["status"] in ("pass", "not_applicable")
                                       for case in cases) else "inconclusive")
    ctx.write_json(RECEIPT, receipt)
    return receipt
