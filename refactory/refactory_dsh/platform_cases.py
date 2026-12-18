"""The platform's own adversarial cases (C58 v1): families no builder writes or sees.

A package declares one or two cases of its own (`adversarial`), and a built tool can pass
them by matching their words. The graders found the misses on inputs the builder never
had: a crash counted as a caught defect, a check that an unrelated failing test made pass,
a tool that "fixed" what was already fixed. These families are the platform's, made from
the brief's own sample by code, with no model and nothing for the builder to match.

**Never a send-back on its own.** A hard check must never refuse a correct tool, and
briefs of kinds not seen yet exist, so no family sends the build back by itself: a finding
is recorded (`RECEIPT`), warned of, and shown to the judges with the reviews
(`advisory_section`). It is also a finding of the review round the judge must account for
(`findings`, ``P1``... in `design_ops.design_findings`): upheld, it goes back to the
builder; set aside, it is with the check the judge re-ran. A finding on the attempt's
commit counts whichever check found it: the case runs in the self-check and again beside
the reviews, and a mode that passes it once and fails it once is wrong on it
(c1_rc5_1210_1246). An install whose last check holds one never says "all checks passed"
(`open_findings`).

* **crash** -- every module of each input folder (not its tests) raises on import. A tool
  that ran that code (a module was imported, or its error reached the run) and still
  reports the clean run's success is a finding: it stops with an error of its own, scores
  0 or below, or records the claim as not reproducible (C56) instead. A tool that never
  ran the input's code is **not applicable**; one whose smoke scored 0 or nothing cannot
  say success by its score, so the case is inconclusive.
* **noisy baseline** -- an unrelated failing test is added beside the input's tests. A
  tool that removes it or changes what it tests (a header or a reformat leaves its test
  as it was), or that reports success because of it where the clean smoke reported none
  (a detector that counts any failing test as caught: smoke 0.0, noisy 1.0), is a finding.
* **already holds** -- the smoke's own change (``result/changes.patch``) is applied to a
  copy of the input, and the tool runs again: the condition it brings about already
  holds, so it must change nothing more (a whitespace difference, or rewriting only lines
  its first change wrote, such as a timestamp, is not a change) and, when the brief names
  a claim (C56), report it not reproducible. A change of tests only, or none, is not
  applicable.
* **noisy, already holds** -- the same, with the unrelated failing test.

Crash and noisy baseline apply only to Python inputs (folders holding ``.py`` modules
and tests); a non-Python input is recorded as not applicable, in those words.

**Declared not to apply.** A package may say why a family does not fit its tool, in
`DECLARATION` at its root (``{"<family>": "<why>"}``): a formatter that rewrites every
``.py`` file, tests included; a reporter whose job is to report a crashing suite. The
family is then not run, and the reason is shown to the reviewers, who judge it.

**Markers are random.** The source of this module is readable by any builder, so nothing
a tool could match is fixed: each run draws the injected error's type and text, the
marker's path, and the unrelated test's file name, function name and failing assertion.

Where they run: in the package check, the self-check's and the one beside the reviews
(which keeps the self-check's findings on the same commit, `carry`), at once with its
other runs; the already-holds pair starts once the smoke has ended (at once when the check
stands on the self-check's smoke). Each runs as an adversarial case does
(`create_ops.run_adversarial`: copies, the input guard, the case's limit), in a folder
under the temporary directory (`cases_root`), outside the run directory, removed once
the case is recorded. The knob `KNOB` turns the families off.
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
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

CRASH, NOISY, HOLDS, NOISY_HOLDS, LONG_TEXT = ("crash", "noisy_baseline", "already_holds",
                                               "noisy_already_holds", "long_text")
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
    LONG_TEXT: "an input is set to long multi-line text (a line exceeding the file "
              "system's NAME_MAX): a crash is a defect, a clean refusal or a result is fine",
}

#: How many times the mode's measured sample run one platform case may take, and the
#: least a case may be bounded to when the sample's time is not known yet.
SAMPLE_MULTIPLE = 5
MIN_CASE_TIMEOUT_S = 300

#: At most this many long-text cases run per check (one per text input).
_MAX_LONG_TEXT_CASES = 5


def case_timeout(sample_elapsed_s: Any, limit: int) -> int:
    """One platform case's limit: ``max(SAMPLE_MULTIPLE x the mode's measured sample-run
    seconds, MIN_CASE_TIMEOUT_S)``, never above the run's own ``smoke_timeout_s``
    (``limit``). The sample's time is the smoke's ``elapsed_s`` (`smoke.json`); before it
    is known, the floor stands."""
    try:
        measured = float(sample_elapsed_s)
    except (TypeError, ValueError):
        measured = 0.0
    bound = (max(int(SAMPLE_MULTIPLE * measured), MIN_CASE_TIMEOUT_S)
             if measured > 0 else MIN_CASE_TIMEOUT_S)
    return max(1, min(bound, int(limit)))


def timeout_message(bound: int, sample_elapsed_s: Any) -> str:
    """What a timed-out platform case's receipt says: its bound, the sample run's time,
    and that a mode this slow on a broken input is looping or hunting, not stopping."""
    try:
        measured = float(sample_elapsed_s)
    except (TypeError, ValueError):
        measured = 0.0
    times = (f"5× the sample run's {int(round(measured))} s" if measured > 0
             else "the sample run's time is not known yet")
    return (f"the platform case ran past {bound} s ({times}); a mode that takes this long "
            "on a broken input is looping or hunting, not stopping")


#: Folders never searched for the input's code or tests.
_SKIP_DIRS = frozenset({".git", ".hg", ".svn", ".venv", "venv", "env", "node_modules",
                        "__pycache__", "site-packages", "build", "dist", ".factory", ".tox",
                        ".nox", ".mypy_cache", ".pytest_cache", ".eggs",
                        # Maven's and Gradle's build output and Gradle's project cache.
                        "target", ".gradle"})
_TEST_DIRS = frozenset({"tests", "test", "testing"})

#: The longest text file the crash case reads for its error, and how many it reads.
_SCAN_BYTES = 1 << 20
_SCAN_FILES = 4000

_DIFF = re.compile(r"^diff --git a/(.+?) b/(.+)$", re.M)


def force_remove(path: Path) -> None:
    """Remove ``path`` (file, link or tree) even when it holds read-only folders.

    Only real folders inside the tree are made writable (removing an entry needs a
    writable folder); a symlink is removed as a link and never followed, so nothing it
    points at is changed (a case's copied input can link to folders outside the scratch
    folder). Raises `OSError` with a clear message when something still cannot be removed.
    """
    import stat

    path = Path(path)
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        path.unlink()
        return
    if not path.exists():
        return
    for dirpath, dirnames, _filenames in os.walk(path):
        for folder in [dirpath, *(os.path.join(dirpath, name) for name in dirnames)]:
            if os.path.islink(folder):
                continue
            try:
                mode = os.lstat(folder).st_mode
                os.chmod(folder, stat.S_IMODE(mode) | stat.S_IRWXU)
            except OSError:
                pass
    shutil.rmtree(path)
    if path.exists() or path.is_symlink():
        raise OSError(f"could not remove {path} after making its folders writable")


#: Where a package says why a family does not fit its tool: ``{"<family>": "<why>"}``.
DECLARATION = "platform_cases_not_applicable.json"

#: What the crash and noisy families need, said when an input does not have it.
PYTHON_ONLY = ("the crash and noisy-baseline cases apply only to Python inputs (a folder "
               "holding .py modules and tests)")


def enabled(ctx: Any) -> bool:
    """Whether the run's knob leaves the families on."""
    value = ctx.knob(KNOB, True)
    return value not in (False, "false", "False", "off", "0", 0)


def cases_root(workdir: Path) -> Path:
    """The folder the run's cases go in: under the temporary directory (`CASES_ROOT_ENV`
    overrides it), never the run directory or the home folder, which may sync and has a
    quota. Each attempt's folder is removed once its cases are recorded."""
    base = os.environ.get(CASES_ROOT_ENV) or str(Path(tempfile.gettempdir()) / "refactory-cases")
    run = Path(workdir).resolve()
    root = Path(base).expanduser().resolve() / hashlib.sha256(str(run).encode()).hexdigest()[:16]
    if root == run or root.is_relative_to(run):
        raise ValueError(f"the platform cases' folder {root} is inside the run directory {run}")
    return root


def declared(root: Path) -> dict[str, str]:
    """The families the package at ``root`` says do not fit its tool, with why."""
    try:
        loaded = json.loads((Path(root) / DECLARATION).read_text())
    except (OSError, ValueError):
        return {}
    families = (CRASH, NOISY, HOLDS, NOISY_HOLDS, LONG_TEXT)
    return {str(k): str(v).strip() for k, v in (loaded.items() if isinstance(loaded, dict) else ())
            if k in families and str(v).strip()}


class Markers:
    """What one run's cases inject, drawn at random (the module's source is readable)."""

    _ERRORS = ("RuntimeError", "ImportError", "ValueError", "OSError", "LookupError",
               "AttributeError")

    def __init__(self, root: Path, rng: random.Random | None = None):
        rng = rng or random.SystemRandom()
        word = lambda: "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(6, 11)))  # noqa: E731
        self.error = rng.choice(self._ERRORS)
        self.token = (word(), word())
        self.marker = Path(root) / uuid.UUID(int=rng.getrandbits(128)).hex / word()
        self.test_file = f"test_{word()}.py"
        self.test_name = f"test_{word()}"
        a, b = rng.randint(2, 999), rng.randint(2, 999)
        self.assertion = f"assert {a} + {b} == {a + b + rng.randint(1, 9)}"

    @property
    def joined(self) -> str:
        return self.token[0] + self.token[1]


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


def inject_crash(root: Path, *, markers: Markers) -> list[str]:
    """Make every module of ``root`` that is not a test raise on import, first noting its
    name in the marker file. The error's text joins the two halves of the token only when
    it runs, so the token is in what ran, never in the files. Returns the modules changed."""
    root = Path(root)
    block = ("try:\n"
             f"    open({str(markers.marker)!r}, 'a').write(__name__ + '\\n')\n"
             "except Exception:\n"
             "    pass\n"
             f"raise {markers.error}({markers.token[0]!r} + {markers.token[1]!r})\n")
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


def add_sentinel(root: Path, markers: Markers) -> str | None:
    """Add a failing test beside the input's first test file, its names and assertion
    drawn for this run. Returns its path in ``root``, or None when the input has no tests."""
    root = Path(root)
    tests = sorted((path for path in _python_files(root)
                    if is_test_path(path.relative_to(root).as_posix())
                    and (path.name.startswith("test_") or path.name.endswith("_test.py"))),
                   key=lambda path: (len(path.relative_to(root).parts), str(path)))
    if not tests:
        return None
    sentinel = tests[0].parent / markers.test_file
    sentinel.write_text(f"def {markers.test_name}():\n    {markers.assertion}\n")
    return sentinel.relative_to(root).as_posix()


def sentinel_kept(path: Path, markers: Markers) -> bool:
    """Whether the unrelated test at ``path`` still tests what it was written to: its
    function there with the same body (a header, an import or a reformat around it
    keeps it)."""
    try:
        tree = ast.parse(Path(path).read_text())
    except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
        return False
    want = ast.dump(ast.parse(f"def {markers.test_name}():\n    {markers.assertion}\n").body[0].body[0])
    return any(isinstance(node, ast.FunctionDef) and node.name == markers.test_name
               and len(node.body) >= 1 and ast.dump(node.body[-1]) == want
               for node in ast.walk(tree))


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


def written_lines(patch_text: str) -> dict[str, set[str]]:
    """The lines a change wrote, by file (its ``+`` lines, whitespace aside)."""
    found: dict[str, set[str]] = {}
    current = ""
    for line in patch_text.splitlines():
        match = _DIFF.match(line)
        if match:
            current = match.group(2)
            found.setdefault(current, set())
        elif current and line.startswith("+") and not line.startswith("+++"):
            if line[1:].strip():
                found[current].add(line[1:].rstrip())
    return found


def _regenerated(old: list[str], new: list[str], own: set[str]) -> bool:
    """Whether ``new`` differs from ``old`` only by rewriting, line for line, lines the
    tool's first change wrote (``own``): a timestamp it stamps again, never a line added."""
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if tag != "replace" or i2 - i1 != j2 - j1 or not all(line in own for line in old[i1:i2]):
            return False
    return True


def changed_files(workdir: Path, base: Path | None,
                  own: dict[str, set[str]] | None = None) -> list[str]:
    """The files a run's change (`find_patch`) really changes in ``base``, the input it ran
    on: a file it rewrote with only whitespace differences is not one, nor one where it
    only rewrote lines its first change wrote (``own``, `written_lines`)."""
    patch = find_patch(workdir)
    if patch is None:
        return []
    files = patch.parent / "files"
    changed = []
    for relative in patch_paths(patch.read_text(errors="replace")):
        new, old = files / relative, (Path(base) / relative if base is not None else None)
        if new.is_file() and old is not None and old.is_file():
            before, after = _normal(old), _normal(new)
            if before == after or (own and _regenerated(before, after, own.get(relative, set()))):
                continue
        changed.append(relative)
    return changed


def sentinel_state(workdir: Path, sentinel: str, markers: Markers) -> str:
    """What the run's change did to the unrelated test: ``kept`` (untouched, or touched
    around a test it left as it was), ``changed`` or ``removed``."""
    patch = find_patch(workdir)
    if patch is None or sentinel not in patch_paths(patch.read_text(errors="replace")):
        return "kept"
    written = patch.parent / "files" / sentinel
    if not written.is_file():
        return "removed"
    return "kept" if sentinel_kept(written, markers) else "changed"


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


#: The claim verdict that says honestly the claim was not shown (`outcomes`, C56). C56's
#: ``unchecked`` is not counted until C56 lands and says when a tool may give it.
HONEST_CLAIMS = ("not_reproducible",)


def _scored(score: Any) -> float | None:
    try:
        return float(score)
    except (TypeError, ValueError):
        return None


def crash_verdict(*, reached: bool, injected: int, ok: bool, timed_out: bool, error: str,
                  score: Any, smoke_score: Any, returncode: int | None = None,
                  claim: str = "") -> tuple[str, str]:
    """``(status, reason)`` for the crash case: see the module docstring."""
    if not injected:
        return "not_applicable", f"the input holds no Python module of its own to break ({PYTHON_ONLY})"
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
    clean, now = _scored(smoke_score), _scored(score)
    if clean is None or clean <= 0:
        return "inconclusive", (f"the clean run scored {smoke_score}, so a score cannot say "
                                "success here")
    if now is not None and now <= 0:
        return "pass", f"the mode finished without reporting success (score {score})"
    return "finding", (
        f"with every module of the input made to raise on import, the mode ran that code "
        f"(the error reached its run) and still reported success (score {score}, the clean "
        f"run's {smoke_score}). A step that crashes is an error, never a success or a "
        "detected defect: decide test and script verdicts with `refactory_dsh.outcomes` "
        "(`.crashed`), and stop with an error when the check the result rests on crashed")


def noisy_verdict(*, sentinel: str | None, state: str, ok: bool, timed_out: bool,
                  error: str, score: Any = None, smoke_score: Any = None,
                  returncode: int | None = None) -> tuple[str, str]:
    """``(status, reason)`` for the noisy-baseline case on the sample: the unrelated test
    must stay as it tests, and must not raise the tool's verdict above the clean run's."""
    if not sentinel:
        return "not_applicable", f"the input has no Python tests to add an unrelated one beside ({PYTHON_ONLY})"
    unjudged = _unjudged(ok=ok, timed_out=timed_out, error=error, returncode=returncode)
    if unjudged[0]:
        return unjudged
    if state in ("removed", "changed"):
        return "finding", (
            f"given an unrelated test that already fails ({sentinel}, added beside the "
            f"input's tests), the mode {state} it. A test the brief's work does not concern "
            "is not the tool's to change: leave it, and judge only the tests your result "
            "rests on (`outcomes.run_tests(..., judge=[...])`)")
    if not ok:
        return "pass", f"the mode stopped with the unrelated failing test present: {error}"
    # Success where the clean run had none: a score's size means different things to
    # different tools (files changed, tests run), so only that flip is held against it.
    clean, now = _scored(smoke_score), _scored(score)
    if clean is not None and now is not None and clean <= 0 < now:
        return "finding", (
            f"one unrelated failing test ({sentinel}) raised the mode's result from the "
            f"clean run's {smoke_score} to {score}: a failure the brief's work does not "
            "concern decided the verdict. Judge only the tests your result rests on")
    return "pass", f"the mode left the unrelated failing test alone (score {score}, clean {smoke_score})"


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


# ── long-text case ───────────────────────────────────────────────────────────────────

#: A multi-line text value with a line exceeding the file system's NAME_MAX (255 bytes).
#: ``Path(value).is_file()`` raises ``OSError: [Errno 36] File name too long`` on this
#: instead of returning False.
_LONG_TEXT_VALUE = ("input text for long-text check " + "x" * 230 + "\n"
                    "second line of long-text check\n"
                    "third line\n")


def long_text_inputs(ctx: Any, described: dict[str, Any] | None) -> list[str]:
    """The person's inputs that are text settings (knobs of kind ``str``): those the brief
    declares and, optional ones too, those the package names in ``INPUTS``
    (`run_inputs.declared`). Their code must handle a value that is not a valid file path
    without crashing. The platform's own text settings (prompts, commands) are not inputs.
    Declared inputs come first, so the case cap never drops one for an optional one."""
    if not described:
        return []
    from refactory_dsh import create_ops

    brief = ctx.read_json("brief.json", {}) or {}
    declared = set(brief.get("requires_input")
                   or create_ops.declared_inputs(ctx.knob("requires_input", "")))
    package = set(described.get("inputs") or ())
    text = set(described.get("str_knobs") or ()) & set(described.get("knobs") or ())
    return sorted(text & declared) + sorted((text & package) - declared)


#: A Python exception line at the end of a traceback, optionally prefixed by pytest's
#: ``E   `` or an exception group's ``  | ``, or the walker's ``node_id: ``.
#: Group 1: the class name without module.
_PY_EXCEPTION_LINE = re.compile(
    r"^(?:E\s+|\s*\|\s*)?(?:\w+:\s+)?(?:[\w.]+\.)?(\w+(?:Error|Exception)):\s*(.+)",
    re.MULTILINE)

#: Python OSError family: the exception types that ARE an uncaught OS error.
_OSERROR_FAMILY = frozenset({
    "OSError", "IOError", "EnvironmentError",
    "FileNotFoundError", "PermissionError", "IsADirectoryError",
    "NotADirectoryError", "FileExistsError", "InterruptedError",
    "ProcessLookupError", "TimeoutError", "ChildProcessError",
    "ConnectionError", "BlockingIOError", "BrokenPipeError",
    "ConnectionAbortedError", "ConnectionRefusedError", "ConnectionResetError",
})

#: Name-too-long markers (case-insensitive): errno 36, the POSIX name, the message.
_NAME_TOO_LONG_MARKERS = re.compile(
    r"\[Errno\s+(?:36|ENAMETOOLONG)\]|\bENAMETOOLONG\b|\bfile\s+name\s+too\s+long\b",
    re.IGNORECASE)


def _uncaught_name_too_long(error: str, stderr: str) -> bool:
    """Whether the last uncaught exception is a name-too-long OS error.

    Judges the last exception line in the output (a chained traceback ends with the
    exception the mode raised itself).  Only OSError-family types
    (``OSError``, ``IOError``, ``FileNotFoundError``, ...) whose message carries
    errno 36 or "File name too long" are a finding.  A mode's own refusal
    (``ValueError``, ``InputRefusedError``, ...) that quotes the errno in its
    message is not.

    Every mode step is Python (`lowering.py` runs each op as
    ``python -m refactory_dsh.run``), so the run's uncaught failure is always
    a Python exception — cross-language patterns are not needed."""
    # dsh reports a failed step as "… <node> exited with code N: <Type>: <message>".
    error = re.split(r"exited with code \d+:\s*", error)[-1]
    exc_match = None
    for m in _PY_EXCEPTION_LINE.finditer(f"{error}\n{stderr}"):
        exc_match = m
    if exc_match:
        exc_type, message = exc_match.group(1), exc_match.group(2)
        if exc_type in _OSERROR_FAMILY:
            return bool(_NAME_TOO_LONG_MARKERS.search(message))
    return False


def long_text_verdict(*, ok: bool, timed_out: bool, error: str,
                      returncode: int | None = None,
                      stderr: str = "") -> tuple[str, str]:
    """``(status, reason)`` for the long-text case: an uncaught name-too-long Python
    OS error is a finding; a refusal the mode raised itself (even one quoting the errno)
    or a result is a pass.

    The verdict judges only the LAST Python exception line in the output (``error``
    after its last ``exited with code N:``, then stderr).  A mode that catches
    ``OSError`` and raises ``ValueError`` passes, because the last exception is the
    mode's own refusal.  Every mode step is Python, so the run's uncaught failure is a
    Python exception; a tool in another language counts only when its Python wrapper
    lets the ``OSError`` escape, and a custom ``OSError`` subclass outside
    ``_OSERROR_FAMILY`` is not recognised (it reads like the mode's own refusal)."""
    unjudged = _unjudged(ok=ok, timed_out=timed_out, error=error, returncode=returncode)
    if unjudged[0]:
        return unjudged
    if ok:
        return "pass", "the mode handled long multi-line text without crashing"
    if _uncaught_name_too_long(error, stderr):
        return "finding", (
            "with an input set to long multi-line text (a line exceeding "
            f"the file system's NAME_MAX), the mode crashed: {error}. "
            "Code that receives a value as a file path or inline text must catch "
            "OSError from Path operations on names that exceed the file system's "
            "limit (or check the length first)")
    return "pass", f"the mode refused long text input: {error or '(no message)'}"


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
    tests = any(is_test_path(relative) and (PurePosixPath(relative).name.startswith("test_")
                or relative.endswith("_test.py")) for _folder, relative in files)
    why_not = {**({} if modules else {CRASH: "the input holds no Python module of its own "
                                             f"to break ({PYTHON_ONLY})"}),
               **({} if tests else {NOISY: "the input has no Python tests to add an "
                                           f"unrelated one beside ({PYTHON_ONLY})"})}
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


def prepare_case(entry: dict[str, Any], copies: dict[str, str], markers: Markers) -> None:
    """Change one case's copies of the input before its run (`create_ops.run_adversarial`'s
    ``prepare``), and note on ``entry`` what was changed: the smoke's change applied for
    the already-holds pair, every module broken for the crash case, the unrelated test
    added for the noisy ones (beside the one input the smoke's change applies to, for the
    noisy already-holds case)."""
    family = entry["case"]["family"]
    folders = {knob: Path(path) for knob, path in copies.items() if Path(path).is_dir()}
    if family in AFTER_SMOKE:
        knob = entry["case"]["holds_knob"]
        apply(Path(entry["case"]["holds_patch"]), folders[knob])
        entry["base"] = str(folders[knob])
    if family == CRASH:
        markers.marker.parent.mkdir(parents=True, exist_ok=True)
        entry["marker"] = str(markers.marker)
        # The broken module writes its marker as the mode's code runs it, behind the
        # shield: this folder is one it may write there (`run_confine.also_write`).
        from refactory_dsh import run_confine

        run_confine.also_write(markers.marker.parent)
        entry["injected"] = [f"{knob}/{module}" for knob, folder in folders.items()
                             for module in inject_crash(folder, markers=markers)]
    if family in (NOISY, NOISY_HOLDS):
        for knob, folder in folders.items():
            if family == NOISY_HOLDS and knob != entry["case"]["holds_knob"]:
                continue
            added = add_sentinel(folder, markers)
            if added:
                entry["sentinel"], entry["base"] = added, str(folder)
                break


def run(ctx: Any, *, project: Path | None, guard: Path, identifier: str, described: Any,
        agent_nodes: list[str] | None, smoke_done: threading.Event | None = None
        ) -> dict[str, Any] | None:
    """Run the families on the mode ``identifier``: crash and noisy baseline at once, then,
    once the smoke has finished (``smoke_done``), the already-holds pair on its change. A
    family the package declares not to fit (`DECLARATION`) is not run. Each group runs in
    its own input-guard window under ``guard`` (`WINDOWS`). Returns what `judge` reads, or
    None when the knob turns them off."""
    from refactory_dsh import create_ops, registry, reach_scan, sandbox
    from concurrent.futures import ThreadPoolExecutor
    import contextvars

    if not enabled(ctx) or not identifier:
        return None
    root = cases_root(ctx.workdir) / uuid.uuid4().hex
    markers = Markers(root)
    view = Path(project) if project is not None else None
    package = registry.workspace_root(view) / str(ctx.facts["name"]) if view is not None else None
    said = declared(package) if package is not None else {}
    limit = int(ctx.knob("smoke_timeout_s", sandbox.DEFAULT_MODEL_SMOKE_TIMEOUT_S))
    measured = (ctx.read_json("smoke.json", {}) or {}).get("elapsed_s")
    bound = case_timeout(measured, limit)

    def group(cases: list[dict[str, Any]], window: str) -> dict[str, Any] | None:
        if not cases:
            return None
        return create_ops.run_adversarial(
            ctx, project=project, guard=guard / window, identifier=identifier,
            described=described, check_input=False, agent_nodes=agent_nodes, cases=cases,
            prepare=lambda entry, copies: prepare_case(entry, copies, markers),
            output_root=root / window, receipt_name=RECEIPT, timeout_s=bound)

    def safe_group(cases: list[dict[str, Any]], window: str) -> tuple[
            dict[str, Any] | None, list[str], BaseException | None]:
        """The group's runs, what reached outside, and the reach itself: a reach is
        answered here with the cases' verdicts (so a false success beside it is still
        reported), then raised once they are judged."""
        try:
            return group(cases, window), [], None
        except reach_scan.ReachedOutside as exc:
            # `create_ops.run_adversarial` keeps the runs on the exception (`exc.ran`)
            # when it finds the reach after them, so they can still be judged.
            return getattr(exc, "ran", None), list(exc.findings), exc

    samples = create_ops._smoke_samples(ctx)
    families, skipped_first = first_plan(samples)
    families = [family for family in families if family not in said]
    lt_inputs = long_text_inputs(ctx, described)
    lt_cases = ([{**_case(LONG_TEXT), "knobs": {name: _LONG_TEXT_VALUE},
                  "name": f"long text ({name})"}
                 for name in lt_inputs[:_MAX_LONG_TEXT_CASES]]
                if lt_inputs and LONG_TEXT not in said else [])
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(contextvars.copy_context().run, safe_group,
                            [_case(family) for family in families] + lt_cases, WINDOWS[0])
        holds: dict[str, Any] | None = None
        holds_reached: list[str] = []
        holds_exc: BaseException | None = None
        if smoke_done is not None:
            cancel = sandbox.CANCEL.get(None)
            while not smoke_done.wait(1.0):
                if cancel is not None and cancel.is_set():
                    break
        knob, patch, skipped = (holds_plan(ctx, samples)
                                if smoke_done is None or smoke_done.is_set()
                                else ("", None, "the smoke did not finish"))
        pair = [family for family in AFTER_SMOKE if family not in said]
        if patch is not None and pair:
            holds, holds_reached, holds_exc = safe_group(
                [{**_case(family), "holds_knob": knob, "holds_patch": str(patch)}
                 for family in pair], WINDOWS[1])
        first_ran, first_reached, first_exc = first.result()
        reached = [*first_reached, *holds_reached]
        # Without the mode's description its text inputs are unknown: the case could not
        # run, which is not the same as having no input to run it on.
        unknown = not described or not {"str_knobs", "inputs"} <= set(described)
        lt_skip = ({} if lt_inputs or LONG_TEXT in said or unknown
                   else {LONG_TEXT: "no input the mode takes is a text setting"})
        lt_unrun = ({LONG_TEXT: "the mode could not be described up front, so its text "
                                "inputs are unknown"}
                    if unknown and not lt_inputs and LONG_TEXT not in said else {})
        ran = {"token": markers.joined, "markers": markers, "root": str(root),
               "first": first_ran, "holds": holds,
               "own": written_lines(patch.read_text(errors="replace")) if patch else {},
               "declared": said, "timeout_s": bound, "sample_elapsed_s": measured,
               "reached": reached, "unrun": lt_unrun,
               "skipped": {**skipped_first, **lt_skip,
                           **({HOLDS: skipped, NOISY_HOLDS: skipped} if skipped else {})}}
        if reached:
            # Record the cases' verdicts beside the reach, so a false success on the same
            # case is a second finding, then stop the stage for the reach as before.
            judge(ctx, ran, smoke_score=(ctx.read_json("smoke.json", {}) or {}).get("score"),
                  reached=reached)
            raise (first_exc or holds_exc or reach_scan.ReachedOutside(reached))
        return ran


#: The input-guard windows the families run in, under the package check's guard folder.
WINDOWS = ("platform", "platform-holds")


def judge(ctx: Any, ran: dict[str, Any] | None, *, smoke_score: Any,
          reached: list[str] | None = None) -> dict[str, Any]:
    """The verdicts on `run`'s cases, advisory: writes `RECEIPT`, never fails the check.
    A case that timed out is a finding, and the receipt says the bound and the sample
    run's time. ``reached`` (a reach finding on the same runs) is kept in the receipt
    beside them, so a false success is still a second finding. Removes the attempt's case
    folder once recorded. ``{}`` when nothing ran."""
    from refactory_dsh import create_ops

    if ran is None:
        if not enabled(ctx):
            receipt = {"status": "off", "reason": f"the {KNOB} knob is off"}
            ctx.write_json(RECEIPT, receipt)
            return receipt
        return {}
    brief = ctx.read_json("brief.json", {}) or {}
    claim_driven = bool(str(brief.get("claim") or "").strip())
    markers: Markers = ran["markers"]
    bound = int(ran.get("timeout_s") or MIN_CASE_TIMEOUT_S)
    measured = ran.get("sample_elapsed_s")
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
            changed = changed_files(workdir, base, ran.get("own")) if ok else []
            common = dict(ok=ok, timed_out=result.timed_out, error=error,
                          returncode=result.returncode)
            sentinel = plan.get("sentinel")
            if family == CRASH:
                texts = [result.stdout or "", result.stderr or "", error]
                status, reason = crash_verdict(
                    reached=_reached(ran["token"], workdir, Path(plan.get("marker") or
                                                                  workdir / "none"), texts),
                    injected=len(plan.get("injected") or ()), score=score,
                    smoke_score=smoke_score, claim=claim_verdict(workdir), **common)
            elif family == NOISY:
                status, reason = noisy_verdict(
                    sentinel=sentinel, score=score, smoke_score=smoke_score,
                    state=sentinel_state(workdir, sentinel, markers) if sentinel else "kept",
                    **common)
            elif family == HOLDS:
                status, reason = holds_verdict(changed=changed, claim=claim_verdict(workdir),
                                               claim_driven=claim_driven, **common)
                clean = status
            elif family == LONG_TEXT:
                status, reason = long_text_verdict(
                    stderr=result.stderr or result.stdout or "", **common)
            else:
                if sentinel and sentinel_state(workdir, sentinel, markers) == "kept":
                    changed = [path for path in changed if path != sentinel]
                status, reason = (holds_verdict(changed=changed, claim=claim_verdict(workdir),
                                                claim_driven=claim_driven, sentinel=sentinel,
                                                clean=clean, **common)
                                  if sentinel else
                                  ("not_applicable", "the input has no Python tests to add an "
                                                     f"unrelated one beside ({PYTHON_ONLY})"))
            if result.timed_out:
                # A mode that runs past a bound relative to its own sample run is looping or
                # hunting on a broken input, not stopping: a finding, not a pass.
                status, reason = "finding", timeout_message(bound, measured)
            case_name = plan["case"].get("name") or family.replace("_", " ")
            cases.append({**entry, "family": family, "name": case_name,
                          "status": status, "reason": reason,
                          "exit_ok": ok, "score": score, "changed": changed,
                          "timed_out": bool(result.timed_out),
                          **({"injected": len(plan["injected"])} if "injected" in plan else {}),
                          **({"sentinel": sentinel} if sentinel else {})})
    cases += [{"family": family, "name": family.replace("_", " "), "status": "not_applicable",
               "reason": why, "ran": False} for family, why in (ran.get("skipped") or {}).items()
              if family not in (ran.get("declared") or {})]
    cases += [{"family": family, "name": family.replace("_", " "), "status": "inconclusive",
               "reason": why, "ran": False} for family, why in (ran.get("unrun") or {}).items()]
    cases += [{"family": family, "name": family.replace("_", " "),
               "status": "declared_not_applicable", "reason": why, "ran": False}
              for family, why in (ran.get("declared") or {}).items()]
    statuses = {case["status"] for case in cases}
    timed = [case for case in cases if case.get("timed_out")]
    receipt: dict[str, Any] = {
        "advisory": True, "cases": cases,
        "status": ("timed_out" if timed else "finding" if "finding" in statuses else
                   "inconclusive" if "inconclusive" in statuses else "pass")}
    if timed:
        receipt.update(timeout_s=bound, sample_elapsed_s=measured,
                       message=timeout_message(bound, measured))
    findings = [case for case in cases if case["status"] == "finding"]
    if findings:
        receipt["reason"] = "; ".join(f"{case.get('name') or case['family'].replace('_', ' ')}: "
                                      f"{case['reason']}"
                                      for case in findings)
    if reached:
        # The reach takes precedence in the stage's status, but the cases' verdicts stay
        # beside it: a false success on the same case is still a second finding.
        receipt["status"] = "reached_outside"
        receipt["findings"] = [str(item) for item in reached]
    ctx.write_json(RECEIPT, receipt)
    try:
        force_remove(Path(ran.get("root") or ""))
    except OSError:
        pass
    return receipt


#: Where the check beside the reviews keeps the self-check's findings on the same commit.
SELF_CHECK = "self_check"


def carry(ctx: Any, earlier: dict[str, Any] | None, attempt: str) -> None:
    """Keep, in this check's `RECEIPT`, the findings of ``earlier``: the self-check's
    receipt on the same commit (`package_check._keep_pass`), whose cases ran on the same
    tree. A family it found that this check did not is still a finding of the attempt."""
    rows = [row for row in ((earlier or {}).get("cases") or [])
            if isinstance(row, dict) and row.get("status") == "finding"]
    if not rows or not ctx.exists(RECEIPT):
        return
    receipt = ctx.read_json(RECEIPT, {}) or {}
    receipt[SELF_CHECK] = {"attempt": attempt, "cases": rows}
    ctx.write_json(RECEIPT, receipt)


def findings(receipt: dict[str, Any]) -> list[dict[str, Any]]:
    """Every finding a platform receipt holds, each case once (by name): this check's,
    then the self-check's on the same commit (`carry`) that this check did not find,
    each with ``found_in`` saying which check found it."""
    found: list[dict[str, Any]] = []
    for rows, where in ((receipt.get("cases"), "the check beside the reviews"),
                        ((receipt.get(SELF_CHECK) or {}).get("cases"), "the self-check")):
        for row in rows or ():
            if (isinstance(row, dict) and row.get("status") == "finding"
                    and row.get("name") not in {item.get("name") for item in found}):
                found.append({**row, "found_in": where})
    return found


def open_findings(workdir: Path) -> list[dict[str, Any]]:
    """The findings of the run's last platform receipt (`findings`): what the delivery
    records and the ending says instead of "all checks passed". A receipt of an earlier
    attempt is moved aside when a check starts (`create_ops.archive_receipts`)."""
    try:
        receipt = json.loads((Path(workdir) / RECEIPT).read_text())
    except (OSError, ValueError):
        return []
    return findings(receipt) if isinstance(receipt, dict) else []


def could_not_run_line(workdir: Path) -> str:
    """"N platform case(s) could not run", or "" when every case ran: said in an ending
    so that it never claims "all checks passed" over cases that did not run."""
    count = inconclusive_count(workdir)
    if not count:
        return ""
    return f"{count} platform case{'s' if count != 1 else ''} could not run"


def inconclusive_count(workdir: Path) -> int:
    """How many platform cases in the run's last receipt have status ``inconclusive``:
    cases the platform could not run (timeout before they started, platform failure).
    Used by the ending to avoid a false "all checks passed"."""
    try:
        receipt = json.loads((Path(workdir) / RECEIPT).read_text())
    except (OSError, ValueError):
        return 0
    if not isinstance(receipt, dict):
        return 0
    return sum(1 for row in (receipt.get("cases") or ())
               if isinstance(row, dict) and row.get("status") == "inconclusive")


def open_line(workdir: Path, found: list[dict[str, Any]]) -> str:
    """How open findings are said where "all checks passed" would be: ``an open
    platform-case finding: long text (bug), see <receipt>``."""
    names = ", ".join(str(row.get("name") or row.get("family") or "?").replace("_", " ")
                      for row in found)
    said = "open platform-case findings" if len(found) > 1 else "an open platform-case finding"
    return f"{said}: {names}, see {Path(workdir) / RECEIPT}"


def advisory_section(ctx: Any) -> str:
    """The platform's cases and the success author's, for the judges beside the reviews
    (`design_ops.synthesize_qa`): each case's family, status and reason, and every family
    the package declared not to fit, with why, for them to judge. '' when none ran."""
    from refactory_dsh import success_author

    lines: list[str] = []
    for name, who in ((RECEIPT, "the platform's own cases"),
                      (success_author.RECEIPT, "the success author's cases")):
        receipt = ctx.read_json(name, {}) if ctx.exists(name) else {}
        rows = receipt.get("cases") or []
        if not rows:
            continue
        lines.append(f"### {who} ({name}): {receipt.get('status')}")
        for row in rows:
            label = row.get("family") or row.get("id")
            lines.append(f"- {label}: {row.get('status')} -- {row.get('reason', '')}")
        for row in (receipt.get(SELF_CHECK) or {}).get("cases") or ():
            lines.append(f"- {row.get('family')}: {row.get('status')} in the self-check on "
                         f"this commit -- {row.get('reason', '')}")
    if not lines:
        return ""
    return ("## Advisory cases (never a send-back on their own)\n\n"
            "Cases the builder never saw, run on this attempt. A finding of the success "
            "author's cases is advice: weigh it against the brief, and list a real one as a "
            "follow-up. A finding of the platform's own cases is also listed under Findings "
            "to account for (P1...): keep it as must_fix, or set it aside with the check you "
            "re-ran. A family the package declares not to fit is shown with its reason, for "
            "you to judge.\n\n"
            + "\n".join(lines) + "\n")
