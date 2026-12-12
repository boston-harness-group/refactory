"""The operations `write_junit_test` calls: check a given fix first, judge the test with
Maven, report. The mode is Python; the repository it works on is Java.
Borrowed from remote-factory's contributed workflows (`swebench`, `featurebench`): a
deterministic study of the repository before the model works, "do not guess, read the
source", and the last run's output fed back on a reloop. Not borrowed: their gates grep
the build's output and trust the builder's account; this one reads `outcomes`.

What a Java target changes, and what it does not:
- Maven exits 1 for a failed assertion, a test that threw, and code that did not compile
  alike, so its exit decides nothing. The verdict is its Surefire report, read by
  `outcomes.read_report`: a test ended by a JUnit assertion failed, one ended by any
  other exception crashed, and no report at all (nothing compiled) is a crash.
- Build output (`target/`) is never part of the change: it is removed after each run.
- What ties the test to the bug is the same: it uses the project's own classes and
  declares none of them itself; with a fix patch it must also pass once the fix is
  applied, the only check that it fails *because of this bug*.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

from refactory_dsh import outcomes, repo_change, worktree
from refactory_dsh.nn import Verdict
from refactory_dsh.outcomes import run_script

FEEDBACK = "feedback.txt"
MAIN, TESTS = "src/main/java", "src/test/java"
#: Maven, never asking. Its output is let through, so a build that says what it is doing
#: is not stopped however long it takes.
MAVEN = ("mvn", "--batch-mode")
#: Seconds without a word before a Maven run is stopped: a compiler or a test can be
#: silent for minutes, longer than a command's usual limit.
SILENCE_S = 600
CLASS_NAME = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")


def prepare(ctx: Any) -> dict[str, Any]:
    """Refuse empty input, a folder that is not a Maven project and a machine that cannot
    build one (`toolchain_problem`); with a fix patch, check before any model call that the bug's code is there
    (the patch applies) and not already fixed (it applies in reverse)."""
    task = dict(getattr(ctx, "task", {}) or {})
    target = str(task.get("target") or ctx.knob("target", "") or "").strip()
    from refactory_dsh import run_inputs
    check_target = run_inputs.original(ctx.workdir, run_inputs.TARGET) or target
    folder = Path(check_target).expanduser() if check_target else None
    if folder is None or not folder.is_dir() or not any(
            path.is_file() for path in folder.rglob("*") if ".git" not in path.parts):
        raise ValueError(f"write_junit_test needs a Maven project with code in it; target "
                         f"{check_target!r} is missing or empty")
    if not (folder / "pom.xml").is_file():
        raise ValueError(f"write_junit_test needs a Maven project; {check_target!r} has no pom.xml")
    problem = toolchain_problem()
    if problem:
        raise ValueError(f"write_junit_test cannot build the project on this machine: {problem}")
    bug = str(ctx.knob("bug", "") or "").strip()
    if not bug:
        raise ValueError("write_junit_test needs the bug to reproduce (the `bug` knob)")
    test_class = str(ctx.knob("test_class", "ReproTest")).strip()
    if not CLASS_NAME.fullmatch(test_class) or not test_class.endswith("Test"):
        raise ValueError(f"test_class {test_class!r} must be a class name ending in Test")
    test_file = f"{TESTS}/{test_class.replace('.', '/')}.java"
    located = repo_change.locate(ctx, "java_repro_test", {**task, "target": check_target})
    copy = Path(worktree.recorded(ctx.workdir).path)
    files = sorted(str(p.relative_to(copy)) for p in copy.rglob("*")
                   if p.is_file() and not {".git", "target"} & set(p.relative_to(copy).parts))
    ctx.write_text("study.md", "# The repository's files\n\n" + "\n".join(f"- {f}" for f in files) + "\n")
    ctx.write_text(FEEDBACK, "(no test has run yet)\n")
    holds = True
    patch = str(ctx.knob("fix_patch", "") or "").strip()
    ctx.write_text("fix.patch", Path(patch).expanduser().read_text() if patch else "")
    if patch:
        forward, backward = (_applies(copy, ctx.workdir / "fix.patch", reverse) for reverse in (False, True))
        if not forward and not backward:
            raise ValueError(f"the fix patch {patch!r} does not apply to the repository")
        holds = outcomes.record_claim(ctx.workdir, outcomes.BEFORE, outcomes.ClaimRun(
            holds=forward, detail="the fix patch applies: the code it fixes is there" if forward
            else "the fix patch is already applied: the bug is not in this code",
            output=f"git apply --check: {forward}; git apply --check --reverse: {backward}")).holds
    return {"name": "java_repro_test", "bug": bug, "test_class": test_class, "test_file": test_file,
            "claim_holds": holds, "feedback": "(no test has run yet)", **located}


def toolchain_problem() -> str:
    """Why this machine cannot build a Maven project, in plain words, or '': no Maven, no
    Java, or a Java runtime without a compiler, which is on `PATH` just like a JDK and
    otherwise fails late, inside the build, as if the code were wrong."""
    if shutil.which(MAVEN[0]) is None:
        return "Maven (`mvn`) is not on PATH; install Maven 3.9 or later"
    home = os.environ.get("JAVA_HOME", "")
    java = Path(home) / "bin" / "java" if home else Path(shutil.which("java") or "")
    if not java.is_file():
        return (f"JAVA_HOME ({home}) holds no Java" if home else "`java` is not on PATH") + "; install a JDK"
    if not (java.resolve().parent / "javac").is_file():
        return (f"the Java at {java.resolve().parent.parent} is a runtime without a compiler (it "
                "has no `javac`), so nothing can be compiled; install a full JDK, or set "
                "JAVA_HOME to one")
    return ""


def _applies(repo: Path, patch: Path, reverse: bool) -> bool:
    try:
        worktree.git(repo, "apply", "--check", *(["--reverse"] if reverse else []), str(patch))
        return True
    except ValueError:
        return False


def reproduced(ctx: Any) -> str:
    return "proceed" if ctx.facts.get("claim_holds") else "honest"


def honest(ctx: Any) -> dict[str, Any]:
    """The bug is not in this code: report "not reproducible", change nothing."""
    verdict = outcomes.not_reproducible(ctx.workdir, outcomes.read_claim(ctx.workdir, outcomes.BEFORE))
    ctx.write_json("result.json", {"bug": ctx.facts["bug"], **verdict})
    return {"claim_verdict": verdict["verdict"]}


def maven_test(repo: Path, test_class: str) -> tuple[Any, str, str]:
    """Run the one test class with Maven in ``repo`` and read its Surefire report: the run,
    its verdict (`outcomes.FAILED` when its failing tests all failed by a JUnit assertion,
    `outcomes.PASSED`, or `outcomes.CRASHED` for any other exception, a build that wrote
    no report, or no test at all), and the verdict in words."""
    built = (repo / "target").exists()
    ran = run_script([*MAVEN, f"-Dtest={test_class.rsplit('.', 1)[-1]}",
                      "-Dsurefire.failIfNoSpecifiedTests=false", "test"], cwd=repo, inactivity_s=SILENCE_S)
    tests = outcomes.read_report(repo / "target" / "surefire-reports" / f"TEST-{test_class}.xml") or []
    if not built:
        shutil.rmtree(repo / "target", ignore_errors=True)
    crashed = [f"{test.nodeid}: {test.error_type}: {test.message}" for test in tests
               if test.outcome == outcomes.CRASHED]
    if ran.crashed:
        crashed.insert(0, f"Maven did not run: {ran.error_type}: {ran.message}")
    elif not tests:
        crashed.append(f"Maven wrote no test report for {test_class}: {_errors(ran.stdout + ran.stderr)}")
    if crashed:
        return ran, outcomes.CRASHED, "crashed: " + "; ".join(crashed[:3])
    failed = [test.nodeid for test in tests if test.outcome == outcomes.FAILED]
    if failed:
        return ran, outcomes.FAILED, f"{len(failed)} failed by a JUnit assertion, nothing crashed"
    passed = [test.nodeid for test in tests if test.outcome == outcomes.PASSED]
    return ran, outcomes.PASSED if passed else outcomes.CRASHED, f"{len(passed)} passed, none failed"


def _errors(said: str) -> str:
    """What Maven said went wrong: its first error lines."""
    lines = [line.strip() for line in said.splitlines() if line.startswith("[ERROR]") and line[7:].strip()]
    return " | ".join(lines[:6]) or (said.strip().splitlines() or ["(no output)"])[-1]


def untied(source: str, copy: Path) -> str:
    """Why a test's source is not tied to the project's code, or '': it must name a class
    of the project (`src/main/java`), declare none of them itself, and call an assertion.
    Read from the text, comments and strings left out: not a Java parser."""
    code = re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"', " ", source, flags=re.S)
    classes = {path.stem for path in (copy / MAIN).rglob("*.java")}
    own = sorted(set(re.findall(r"\b(?:class|interface|enum|record)\s+([A-Za-z_]\w*)", code)) & classes)
    if own:
        return (f"the test declares {', '.join(own)} itself instead of using the project's; a "
                "stand-in for the code under test reproduces nothing")
    if not any(re.search(rf"\b{re.escape(name)}\b", code) for name in classes):
        return (f"the test uses no class of the project ({MAIN}); a failure that does not "
                "come from the code reproduces nothing")
    if not re.search(r"\bassert[A-Z]\w*\s*\(", code):
        return "the test calls none of JUnit's assertions (assertEquals, assertThrows, ...)"
    return ""


def judge(ctx: Any) -> Any:
    """Proceed only when the new test class is the only change, it is tied to the project's
    code and fails by a JUnit assertion now, and passes with the fix when given."""
    refused = repo_change.refused(ctx)
    if refused:
        return _again(ctx, f"emit.txt could not be applied ({refused}); before that: "
                           f"{ctx.facts.get('feedback')}")
    found = worktree.recorded(ctx.workdir)
    copy, test_file, test_class = Path(found.path), str(ctx.facts["test_file"]), str(ctx.facts["test_class"])
    changes = worktree.git(copy, "diff", "--name-status", "--no-renames", found.base, "HEAD").splitlines()
    if changes != [f"A\t{test_file}"]:
        return _again(ctx, f"only the new file {test_file} may change; this attempt changed {changes or 'nothing'}")
    loose = untied((copy / test_file).read_text(), copy)
    if loose:
        return _again(ctx, loose)
    ran, verdict, now = maven_test(copy, test_class)
    ctx.write_json("verdict.json", {"judged": test_class, "today": now})
    ctx.set_fact("verdict", now)
    if verdict == outcomes.CRASHED:
        return _again(ctx, f"the test crashed, which reproduces nothing: {now}")
    before = outcomes.record_claim(ctx.workdir, outcomes.BEFORE, outcomes.claim_from_script(ran))
    if not before.holds:
        # The test that ran does not fail on today's code: the claim cannot be reproduced
        # here, so end honestly at once rather than retry until the attempts run out (a
        # retry only hides the honest result behind an eventual error).
        return "honest"
    if not ctx.read_text("fix.patch").strip():
        ctx.set_fact("claim_verdict", "reproduced")
        return "proceed"
    fixed = Path(ctx.workdir) / "fixed-copy"
    shutil.rmtree(fixed, ignore_errors=True)
    shutil.copytree(copy, fixed, ignore=shutil.ignore_patterns(".git", "target"))
    # A plain folder, not a repository: git must not find the run's enclosing one.
    worktree.git(fixed, "apply", str(Path(ctx.workdir) / "fix.patch"),
                 env={**os.environ, "GIT_CEILING_DIRECTORIES": str(fixed.parent)})
    ran, verdict, then = maven_test(fixed, test_class)
    after = outcomes.record_claim(ctx.workdir, outcomes.AFTER, outcomes.claim_from_script(ran))
    ctx.write_json("verdict.json", {"judged": test_class, "today": now, "fixed": then})
    if verdict == outcomes.PASSED and not after.holds:
        ctx.set_fact("claim_verdict", outcomes.RESOLVED)
        return "proceed"
    return _again(ctx, f"the test does not pass once the fix is applied, so it does not test this "
                       f"bug: {then}")


def _again(ctx: Any, feedback: str) -> Verdict:
    """Another attempt with what went wrong, until this gate's visits (`ctx.attempt`, from
    1) reach the `attempts` knob; then an error."""
    if ctx.attempt >= int(ctx.knob("attempts", 2)):
        raise ValueError(f"no reproducing test after {ctx.attempt} attempt(s): {feedback}")
    ctx.write_text(FEEDBACK, feedback + "\n")
    ctx.set_fact("feedback", feedback)
    return Verdict("reloop", feedback)


def report(ctx: Any) -> dict[str, Any]:
    """The test as `result/changes.patch` and `result/files/`, and how it ran."""
    payload = repo_change.report(ctx, "result.json", {
        "test_file": ctx.facts["test_file"], "verdict": ctx.facts.get("verdict"),
        "claim": ctx.facts.get("claim_verdict")})
    return {"result": json.dumps(payload, default=str)}
