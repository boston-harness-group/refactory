"""The playbook's tools: render, skills, propose, feedback, eval, the CLI and CI wiring.

Each test builds its own git repository under ``tmp_path`` (`test_playbook.make_repo`);
only `test_committed_rules_fresh` and `test_ci_runs_playbook_verify` read this checkout,
read-only. The evaluator is driven with a stub agent: no model is called.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from refactory_dsh import cli, detached_worktree, playbook_eval, playbook_feedback, playbook_render
from refactory_dsh.playbook_eval import ReplayCase, format_summary, prepare, run_eval, select_cases
from refactory_dsh.playbook_items import LessonError, parse_lesson
from refactory_dsh.playbook_propose import NotAMergedPR, propose
from refactory_dsh.playbook_query import match, query
from refactory_dsh.playbook_verify import verify
from test_playbook import CORE, REPO, _git_identity, commit, git, make_repo, put_lesson, run_cli, write

__all__ = ["_git_identity"]  # the autouse fixture applies here too


# ── render ───────────────────────────────────────────────────────────────────

def test_render_check_drift(tmp_path, capsys):
    repo, _ = make_repo(tmp_path)
    assert playbook_render.check(repo) == []
    copy = repo / ".claude/rules/pkg.md"
    assert copy.read_text().splitlines()[1:3] == ["paths:", '  - "pkg/**"']
    copy.write_text(copy.read_text() + "\nA hand edit.\n")
    assert any("differs from its source" in line for line in playbook_render.check(repo))
    code, out = run_cli(capsys, "playbook", "render", "--check", "--root", str(repo))
    assert code == 1 and ".claude/rules/pkg.md" in out
    assert not verify(repo).ok
    code, _ = run_cli(capsys, "playbook", "render", "--root", str(repo))
    assert code == 0 and playbook_render.check(repo) == []


def test_render_paths_match_query(tmp_path):
    repo, _ = make_repo(tmp_path)
    write(repo, "pkg/sub/AGENTS.md", "# sub\n\nBack to [the root guide](../../AGENTS.md).\n")
    playbook_render.write(repo)
    rendered = playbook_render.render(repo)
    assert "](../../AGENTS.md)" in rendered[".claude/rules/sub.md"]
    samples = ["pkg/core.py", "pkg/sub/x.py", "pkg/sub/deep/y.ts", "pkgx/a.py", "web/app.ts",
               ".claude/rules/pkg.md", "AGENTS.md"]
    for name, text in rendered.items():
        glob = re.search(r'^  - "(.+)"$', text, re.MULTILINE).group(1)
        source = re.search(r"render from (\S+);", text).group(1)
        for path in samples:
            assert match(glob, path) == (source in query(repo, [path]).l1), (name, path)


def test_render_keeps_hand_written_rule(tmp_path):
    repo, _ = make_repo(tmp_path)
    hand = write(repo, ".claude/rules/generated-files.md",
                 "# Generated files: do not edit them by hand\n\nRegenerate them instead.\n")
    assert playbook_render.check(repo) == []
    playbook_render.write(repo)
    assert hand.is_file(), "only this tool's own copies are removed"


def test_committed_rules_fresh():
    if not (REPO / ".git").exists():
        pytest.skip("not a git checkout, so the area guides cannot be listed")
    assert playbook_render.check(REPO) == []
    assert sorted(path.name for path in (REPO / ".claude/rules").glob("*.md")) == [
        "packages.md", "refactory-dsh.md", "refactory-packages.md", "team-design.md", "team.md",
        "v1.md"]


def test_skill_frontmatter_links(tmp_path):
    repo, _ = make_repo(tmp_path)
    write(repo, ".agents/skills/good-skill/SKILL.md",
          "---\nname: good-skill\ndescription: Does one thing.\n---\n\nSee [usage](../../../docs/guide.md#usage).\n")
    assert verify(repo).failures == []
    write(repo, ".agents/skills/bad-name/SKILL.md", "---\nname: Bad_Name\ndescription: x\n---\n")
    write(repo, ".agents/skills/no-description/SKILL.md", "---\nname: no-description\n---\n")
    write(repo, ".agents/skills/dead-link/SKILL.md",
          "---\nname: dead-link\ndescription: x\n---\n\n[gone](../../../docs/none.md)\n")
    failures = verify(repo).failures
    assert any("bad-name/SKILL.md: name 'Bad_Name'" in f for f in failures)
    assert any("no-description/SKILL.md: description is missing" in f for f in failures)
    assert any("dead-link/SKILL.md: link ../../../docs/none.md" in f for f in failures)
    assert not any("good-skill" in f for f in failures)


# ── propose ──────────────────────────────────────────────────────────────────

def _touch_forget(repo: Path, title: str) -> str:
    write(repo, "pkg/core.py", CORE.replace("            return 1\n        finally",
                                            "            return 11\n        finally"))
    return commit(repo, title)


def test_propose_update(tmp_path):
    repo, _ = make_repo(tmp_path)
    sha = _touch_forget(repo, "Change forget (#3)")
    text = propose(repo, sha)
    assert "# update forget-in-finally: PR #3 changed pkg/core.py::Store.forget" in text
    assert "re-read the claim" in text
    assert f'+  "last_verified_sha": "{sha}",' in text
    changed = [line for line in text.splitlines()
               if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))]
    assert len(changed) == 2, "an update is one line of one lesson, never a rewrite"


def test_propose_deprecation(tmp_path):
    repo, _ = make_repo(tmp_path)
    write(repo, "pkg/core.py", CORE.replace("    def forget(self):\n        try:\n            return 1\n"
                                            "        finally:\n            pass\n\n", ""))
    write(repo, "pkg/AGENTS.md", "# pkg\n")
    playbook_render.write(repo)
    sha = commit(repo, "Remove forget (#3)")
    assert not verify(repo).ok
    text = propose(repo, sha)
    assert "# deprecate forget-in-finally: PR #3 removed pkg/core.py::Store.forget" in text
    assert '+  "status": "deprecated"' in text
    patch = tmp_path / "deprecate.diff"
    patch.write_text(text)
    git(repo, "apply", str(patch))
    report = verify(repo)
    assert report.ok, "applying the proposer's deprecation turns verify green"


def test_propose_skips_deprecation_when_anchor_came_back(tmp_path):
    repo, _ = make_repo(tmp_path)
    write(repo, "pkg/core.py", CORE.replace("    def forget(self):", "    def renamed(self):"))
    sha = commit(repo, "Rename forget (#3)")
    write(repo, "pkg/core.py", CORE)
    commit(repo, "Bring forget back (#4)")
    assert '"status": "deprecated"' not in propose(repo, sha)


def test_propose_older_pr(tmp_path):
    repo, first = make_repo(tmp_path)
    assert propose(repo, first).startswith("# no lesson changes proposed for PR #1")
    sha = _touch_forget(repo, "Change forget (#3)")
    patch = tmp_path / "update.diff"
    patch.write_text(propose(repo, sha))
    git(repo, "apply", str(patch))
    commit(repo, "Re-read forget-in-finally (#4)")
    write(repo, "pkg/core.py", CORE.replace("            return 1\n        finally",
                                            "            return 14\n        finally"))
    later = commit(repo, "Change forget again (#5)")
    assert propose(repo, sha).startswith("# no lesson changes proposed for PR #3"), \
        "a PR already covered by the stamp never moves it back"
    assert f'+  "last_verified_sha": "{later}",' in propose(repo, later)


def test_propose_add_stub(tmp_path):
    repo, _ = make_repo(tmp_path)
    write(repo, "pkg/other.py", "def other():\n    return 1\n")
    sha = commit(repo, "Change other (#3)")
    text = propose(repo, sha, add=True)
    assert "+++ b/playbook/lessons/pr-3-lesson.json" in text and "--- /dev/null" in text
    body = text.split("+++ b/playbook/lessons/pr-3-lesson.json\n", 1)[1]
    draft = json.loads("".join(line[1:] + "\n" for line in body.splitlines() if line.startswith("+")))
    assert draft["evidence"] == ["PR #3"] and draft["anchors"] == ["pkg/other.py::other"]
    with pytest.raises(LessonError) as raised:
        parse_lesson(draft, stem="pr-3-lesson")
    assert "claim is still a TODO" in str(raised.value)
    draft.update(claim="Return the right value from other.", why="PR #3 fixed it.")
    assert parse_lesson(draft, stem="pr-3-lesson").evidence == ("PR #3",)


def test_propose_writes_nothing(tmp_path, capsys):
    repo, _ = make_repo(tmp_path)
    sha = _touch_forget(repo, "Change forget (#3)")
    before = git(repo, "status", "--porcelain", "--untracked-files=all")
    worktrees = git(repo, "worktree", "list")
    code, out = run_cli(capsys, "playbook", "propose", sha, "--add", "--root", str(repo))
    assert code == 0
    assert git(repo, "status", "--porcelain", "--untracked-files=all") == before
    assert git(repo, "worktree", "list") == worktrees
    headers = [line.split(" ", 1)[1] for line in out.splitlines() if line.startswith(("+++ ", "--- "))]
    assert headers and all(header == "/dev/null" or re.fullmatch(r"[ab]/playbook/lessons/[a-z0-9-]+\.json", header)
                           for header in headers), headers
    plain = commit(repo, "A commit that is not a pull request")
    with pytest.raises(NotAMergedPR):
        propose(repo, plain)
    assert cli.main(["playbook", "propose", plain, "--root", str(repo)]) == 2


# ── feedback ─────────────────────────────────────────────────────────────────

def test_feedback_tally_fold(tmp_path, capsys):
    repo, _ = make_repo(tmp_path)
    for vote in ("--helpful", "--helpful", "--harmful"):
        assert cli.main(["playbook", "feedback", "forget-in-finally", vote, "--root", str(repo)]) == 0
    assert cli.main(["playbook", "feedback", "no-such-lesson", "--helpful", "--root", str(repo)]) == 2
    stored = json.loads((repo / ".factory/memory/playbook.feedback.json").read_text())
    assert stored == {"forget-in-finally": {"helpful": 2, "harmful": 1}}
    assert git(repo, "status", "--porcelain") == "", "the tally is git-ignored"
    write(repo, "pkg/other.py", "def other():\n    return 5\n")
    sha = commit(repo, "Unrelated (#3)")
    capsys.readouterr()
    text = propose(repo, sha, feedback=True)
    assert '+  "helpful": 2,' in text and '+  "harmful": 1,' in text
    assert "# feedback forget-in-finally: +2 helpful, +1 harmful" in text
    assert cli.main(["playbook", "feedback", "--clear", "--root", str(repo)]) == 0
    assert "helpful" not in propose(repo, sha, feedback=True)


# ── eval ─────────────────────────────────────────────────────────────────────

def _agent_files(checkout: Path) -> set[str]:
    found = set()
    for path in checkout.rglob("*"):
        rel = path.relative_to(checkout).as_posix()
        if rel.startswith(".git") and not rel.startswith((".gitignore",)):
            continue
        if path.is_file() and (path.name in ("AGENTS.md", "CLAUDE.md")
                               or rel.startswith((".claude/", ".agents/", "playbook/"))):
            found.add(rel)
    return found


def _case(repo: Path, sha: str, task: str, task_paths: tuple[str, ...] = ("pkg/core.py",)) -> ReplayCase:
    return ReplayCase(sha=sha, parent=git(repo, "rev-parse", f"{sha}^"), pr=3, task=task,
                      test_ids=(), test_files=(), task_paths=task_paths)


def test_eval_conditions_overlay(tmp_path):
    repo, _ = make_repo(tmp_path)
    write(repo, "web/CLAUDE.md", "# A guide only the parent has\n")
    write(repo, ".agents/skills/one-skill/SKILL.md", "---\nname: one-skill\ndescription: x\n---\n")
    commit(repo, "Add a parent-only guide (#3)")
    sha = _touch_forget(repo, "Change forget (#4) in pkg/core.py")
    git(repo, "rm", "-q", "web/CLAUDE.md")
    write(repo, "AGENTS.md", "# The playbook being measured\n")
    case = _case(repo, sha, "Change forget in pkg/core.py")
    l0 = {"AGENTS.md", "CLAUDE.md"}
    l2 = l0 | {"pkg/AGENTS.md", ".claude/rules/pkg.md", ".agents/skills/one-skill/SKILL.md"}
    expected = {"none": set(), "l0": l0, "l0-l2": l2,
                "all": l2 | {"playbook/lessons/forget-in-finally.json"}}
    for condition, files in expected.items():
        with detached_worktree.detached(repo, case.parent) as checkout:
            assert "web/CLAUDE.md" in _agent_files(checkout)
            extra = prepare(checkout, condition, repo, case)
            assert _agent_files(checkout) == files, condition
            if condition != "none":
                assert (checkout / "AGENTS.md").read_text() == "# The playbook being measured\n"
            assert bool(extra) == (condition == "all")
    with pytest.raises(ValueError):
        prepare(repo, "everything", repo, case)


def test_eval_excludes_leaks(tmp_path):
    repo, first = make_repo(tmp_path)
    write(repo, "pkg/core.py", CORE + "\n\ndef added_by_pr():\n    return 5\n")
    write(repo, "pkg/other.py", "def other():\n    return 9\n")
    sha = commit(repo, "Fix forget (#3)\n\nThe bug is in pkg/core.py.")
    put_lesson(repo, id="cites-the-pr", evidence=["PR #3"], last_verified_sha=first)
    put_lesson(repo, id="cites-a-later-pr", evidence=["PR #4"], last_verified_sha=first)
    put_lesson(repo, id="anchor-from-the-pr", anchors=["pkg/core.py::added_by_pr"], last_verified_sha=first)
    put_lesson(repo, id="only-other-file", anchors=["pkg/other.py::other"], last_verified_sha=first,
               scope={"paths": ["pkg/other.py"], "phases": ["implement"]})
    put_lesson(repo, id="link-only", evidence=["https://github.com/o/r/actions/runs/9"],
               last_verified_sha=first)
    playbook_render.write(repo)
    task = git(repo, "log", "-1", "--format=%B", sha)
    task_paths = playbook_eval.named_paths(repo, task, f"{sha}^")
    assert task_paths == ("pkg/core.py",), "only what the task text names, not pkg/other.py"
    case = _case(repo, sha, task, task_paths)
    with detached_worktree.detached(repo, case.parent) as checkout:
        text = prepare(checkout, "all", repo, case)
        lessons = {path.stem for path in (checkout / "playbook/lessons").glob("*.json")}
    assert "forget-in-finally" in text
    for leaked in ("cites-the-pr", "cites-a-later-pr", "anchor-from-the-pr", "link-only"):
        assert leaked not in text and leaked not in lessons
    assert "only-other-file" in lessons and "only-other-file" not in text


def _receipt(tokens: int | None, calls: int, seconds: float) -> dict:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    usage = ({"status": "measured", "tokens": tokens, "calls": calls} if tokens is not None
             else {"status": "unavailable", "tokens": None, "calls": calls})
    return {"usage": usage, "started": start.isoformat(),
            "finished": (start + timedelta(seconds=seconds)).isoformat()}


def test_eval_oracle_stub_agent(tmp_path):
    repo, _ = make_repo(tmp_path)
    write(repo, "pkg/calc.py", "def double(x):\n    return x + x + 1\n")
    write(repo, "refactory/tests/test_calc.py", "def test_kept():\n    assert True\n")
    commit(repo, "Add calc (#3)")
    write(repo, "pkg/calc.py", "def double(x):\n    return x + x\n")
    write(repo, "refactory/tests/test_calc.py",
          "from pkg.calc import double\n\n\ndef test_kept():\n    assert True\n\n\n"
          "def test_double():\n    assert double(2) == 4\n")
    sha = commit(repo, "Fix double in pkg/calc.py (#4)")
    runner = playbook_eval.pytest_runner(f"{sys.executable} -m pytest -q -p no:cacheprovider -p no:randomly")
    cases = select_cases(repo, [sha, git(repo, "rev-parse", "HEAD~1")], run_tests=runner)
    assert [case.test_ids for case in cases] == [("refactory/tests/test_calc.py::test_double",)]
    assert cases[0].task_paths == ("pkg/calc.py",)

    def agent(prompt: str, cwd: Path) -> dict:
        if "the playbook's answer" in prompt:
            (cwd / "pkg/calc.py").write_text("def double(x):\n    return 2 * x\n")
        return _receipt(100, 2, 3.0)

    report = run_eval(repo, cases, seeds=2, agent_fn=agent, run_tests=runner, backend="stub")
    rates = {condition: row["resolve_rate"] for condition, row in report["summary"].items()}
    assert rates == {"none": 0.0, "l0": 0.0, "l0-l2": 0.0, "all": 1.0}
    assert len(report["trials"]) == 8
    assert report["summary"]["all"]["tokens"]["mean"] == 100
    assert report["cases"][0]["guides_after_parent"] == []


def test_eval_unavailable_usage(tmp_path):
    repo, _ = make_repo(tmp_path)
    sha = _touch_forget(repo, "Change forget (#3)")
    case = _case(repo, sha, "Change forget")
    measured = {**_receipt(50, 2, 1.0), "runtime": {"backend": "dsh"}}
    receipts = iter([_receipt(None, 3, 2.0), _receipt(None, 5, 4.0), _receipt(None, 1, 1.0), measured])
    write(repo, "AGENTS.md", "# A guide newer than the replayed parent\n")
    report = run_eval(repo, [case], conditions=("none", "all"), seeds=2,
                      agent_fn=lambda prompt, cwd: next(receipts),
                      run_tests=lambda checkout, ids: True, backend="claude_code")
    none, everything = report["summary"]["none"], report["summary"]["all"]
    assert none["tokens"] == {"n": 0, "mean": None, "min": None, "max": None}
    assert none["turns"]["mean"] == 4 and none["wall_s"]["mean"] == 3.0
    assert everything["tokens"]["n"] == 1 and everything["tokens"]["mean"] == 50
    table = format_summary(report)
    none_row = next(line for line in table.splitlines() if line.startswith("none |"))
    assert none_row.split(" | ")[4] == "unavailable"
    assert "backend: claude_code" in table
    assert [trial["backend"] for trial in report["trials"]] == ["claude_code"] * 3 + ["dsh"]
    assert report["cases"][0]["guides_after_parent"] == ["AGENTS.md"]
    assert "1 case(s) replayed with guides newer than their parent" in table


def test_eval_restores_test_fixtures(tmp_path):
    repo, _ = make_repo(tmp_path)
    write(repo, "pkg/calc.py", "def double(x):\n    return x + x + 1\n")
    commit(repo, "Add calc (#3)")
    write(repo, "pkg/calc.py", "def double(x):\n    return x + x\n")
    write(repo, "refactory/tests/data/expected.txt", "4\n")
    write(repo, "refactory/tests/test_calc.py",
          "from pathlib import Path\n\nfrom pkg.calc import double\n\n\n"
          "def test_double():\n"
          "    expected = (Path(__file__).parent / 'data' / 'expected.txt').read_text()\n"
          "    assert double(2) == int(expected)\n")
    sha = commit(repo, "Fix double (#4)")
    runner = playbook_eval.pytest_runner(f"{sys.executable} -m pytest -q -p no:cacheprovider -p no:randomly")
    cases = select_cases(repo, [sha], run_tests=runner)
    assert [case.test_files for case in cases] == [("refactory/tests/data/expected.txt",
                                                    "refactory/tests/test_calc.py")]

    def agent(prompt: str, cwd: Path) -> dict:
        (cwd / "pkg/calc.py").write_text("def double(x):\n    return 2 * x\n")
        return {}

    report = run_eval(repo, cases, conditions=("none",), seeds=1, agent_fn=agent, run_tests=runner,
                      backend="stub")
    assert report["summary"]["none"]["resolve_rate"] == 1.0, "the fixture reaches the oracle"


def test_eval_trial_has_no_history_and_survives_errors(tmp_path):
    repo, _ = make_repo(tmp_path)
    sha = _touch_forget(repo, "Change forget (#3)")
    case = _case(repo, sha, "Change forget")
    seen = []

    def agent(prompt: str, cwd: Path) -> dict:
        def run(*args: str) -> subprocess.CompletedProcess:
            return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True)
        seen.append((len(run("log", "--all", "--format=%H").stdout.split()),
                     run("cat-file", "-e", f"{sha}^{{commit}}").returncode == 0,
                     run("status", "--porcelain").stdout))
        if len(seen) == 1:
            raise RuntimeError("provider down")
        return {}

    report = run_eval(repo, [case], conditions=("none", "all"), seeds=1, agent_fn=agent,
                      run_tests=lambda checkout, ids: True, backend="stub")
    assert seen == [(1, False, ""), (1, False, "")], "one commit, no PR, nothing uncommitted"
    assert [trial["error"] for trial in report["trials"]] == ["RuntimeError: provider down", None]
    assert report["summary"]["none"]["errors"] == 1
    assert report["summary"]["none"]["resolve_rate"] is None
    assert report["summary"]["all"]["resolve_rate"] == 1.0
    assert "1 trial(s) raised" in format_summary(report)


def test_eval_refuses_home_guide(tmp_path, monkeypatch, capsys):
    repo, _ = make_repo(tmp_path)
    home = tmp_path / "dsh-home"
    write(home, "AGENTS.md", "# My personal guide\n")
    monkeypatch.delenv("REFACTORY_TOOL_DSH_HOME_SOURCE", raising=False)
    monkeypatch.setenv("REFACTORY_MODEL_DSH_HOME", str(home))
    built: list[dict] = []

    class Recording:
        def __init__(self, **kwargs):
            built.append(kwargs)

    from refactory_dsh import model as model_mod

    monkeypatch.setattr(model_mod, "DshModelClient", Recording)
    with pytest.raises(playbook_eval.EvalRefused):
        playbook_eval.model_agent("some-model", home=home)
    code = cli.main(["playbook", "eval", "--model", "some-model", "--root", str(repo)])
    assert code == 1 and "AGENTS.md" in capsys.readouterr().err
    assert cli.main(["playbook", "eval", "--root", str(repo)]) == 2
    assert built == []


# ── the command line, the shared worktree helper, CI ─────────────────────────

def test_cli_verify_exit_codes(tmp_path, capsys):
    repo, _ = make_repo(tmp_path)
    code, out = run_cli(capsys, "playbook", "verify", "--root", str(repo))
    assert code == 0 and out.rstrip().endswith("OK")
    write(repo, "pkg/core.py", CORE.replace("    def forget(self):", "    def renamed(self):"))
    code, out = run_cli(capsys, "playbook", "--root", str(repo), "verify")
    assert code == 1 and "FAIL lesson forget-in-finally" in out


def test_detached_worktree_runs_no_hook(tmp_path):
    repo, first = make_repo(tmp_path)
    marker = tmp_path / "hook-ran"
    hook = repo / ".git" / "hooks" / "post-checkout"
    hook.parent.mkdir(parents=True, exist_ok=True)
    hook.write_text(f"#!/bin/sh\ntouch '{marker}'\n")
    hook.chmod(0o755)
    with detached_worktree.detached(repo, first) as checkout:
        assert (checkout / "pkg/core.py").is_file()
    assert not marker.exists()


def test_feedback_kept_in_main_checkout(tmp_path):
    repo, _ = make_repo(tmp_path)
    linked = tmp_path / "linked"
    git(repo, "worktree", "add", "-q", "--detach", str(linked))
    playbook_feedback.record(linked, "forget-in-finally", helpful=True)
    assert playbook_feedback.tally(repo) == {"forget-in-finally": {"helpful": 1, "harmful": 0}}
    assert not (linked / ".factory").exists()


def test_detached_worktree_lift(tmp_path, monkeypatch):
    repo, first = make_repo(tmp_path)
    with detached_worktree.detached(repo, first) as checkout:
        assert not (checkout / "pkg/AGENTS.md").exists()
        assert str(checkout) in git(repo, "worktree", "list")
    assert not checkout.parent.exists()
    assert str(checkout) not in git(repo, "worktree", "list")

    calls = []
    real_add = detached_worktree.add

    def recording_add(source, commit_, *, prefix):
        calls.append((Path(source), commit_, prefix))
        return real_add(source, commit_, prefix=prefix)

    monkeypatch.setattr(detached_worktree, "add", recording_add)
    run_dir = tmp_path / "run"
    write(run_dir, ".refactory/worktree.json", json.dumps({"path": str(repo), "head": first}))
    checkout, source = cli._replay_verifier_checkout(run_dir, None)
    try:
        assert calls == [(repo, first, "refactory-replay-verifier-")]
        assert (checkout / "pkg/core.py").is_file()
    finally:
        detached_worktree.remove(source, checkout)
    assert not checkout.parent.exists()


def test_ci_runs_playbook_verify():
    workflow = (REPO / ".github/workflows/ci.yml").read_text()
    job = re.search(r"(?ms)^  fast-checks:\n(.*?)(?=^  [a-z][a-z0-9-]*:\n)", workflow)
    assert job, "the fast-checks job is gone"
    step = re.search(r"(?ms)^      - name: Playbook \(.*?(?=^      - name: )", job.group(1))
    assert step, "the playbook step is gone"
    text = step.group(0)
    assert re.search(r"(?m)^\s+report=\$\(uv run refactory playbook verify\) \|\| status=\$\?$", text)
    assert '>> "$GITHUB_STEP_SUMMARY"' in text and "Add a lesson" in text
    assert text.rstrip().endswith('exit "$status"'), "the step still fails when verify fails"
    assert "fetch-depth: 0" in job.group(1), "verify resolves PR evidence from the full history"
