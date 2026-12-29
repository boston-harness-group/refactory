"""The playbook: the lesson schema, anchors, the verifier and the query.

Every test builds its own git repository under ``tmp_path``; only
`test_real_playbook_verifies`, `test_docs_name_the_playbook_as_the_source` and
`test_l0_size_and_rule` read this checkout, read-only.
No model, no network, no code graph.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from refactory_dsh import cli, paths, playbook_render
from refactory_dsh.playbook_anchors import resolve
from refactory_dsh.playbook_items import LessonError, find_root, parse_lesson
from refactory_dsh.playbook_query import format_result, match, query
from refactory_dsh.playbook_verify import GUIDE as PLAYBOOK_GUIDE
from refactory_dsh.playbook_verify import L0_MAX_BYTES, format_report, verify

REPO = Path(__file__).resolve().parents[2]

CORE = '''\
class Base:
    def shared(self):
        return 1


class Store(Base):
    def forget(self):
        try:
            return 1
        finally:
            pass

    def other(self):
        return 2


LIMIT: int = 3


def helper():
    return 3


def unrelated():
    return 4
'''

GUIDE = "# Guide\n\nIntro.\n\n## Usage\n\nUse it.\n\n## Limits\n\nNone.\n"
APP = "export function render(): string {\n  return 'x';\n}\n\nexport const VALUE = 1;\n"


@pytest.fixture(autouse=True)
def _git_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Commits in the temporary repositories need an author; none is read from the machine."""
    for name, value in (("GIT_AUTHOR_NAME", "t"), ("GIT_AUTHOR_EMAIL", "t@example.com"),
                        ("GIT_COMMITTER_NAME", "t"), ("GIT_COMMITTER_EMAIL", "t@example.com"),
                        ("GIT_CONFIG_NOSYSTEM", "1")):
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "commit.gpgsign=false", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


def write(repo: Path, rel: str, text: str) -> Path:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def commit(repo: Path, message: str) -> str:
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "--allow-empty", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def lesson_data(**over: object) -> dict:
    data = {
        "id": "forget-in-finally",
        "scope": {"paths": ["pkg/core.py"], "phases": ["implement", "review"]},
        "claim": "Forget run memory in a finally block.",
        "why": "A crash skipped it once.",
        "anchors": ["pkg/core.py::Store.forget"],
        "evidence": ["PR #1", "docs/guide.md#usage"],
        "helpful": 0,
        "harmful": 0,
        "last_verified_sha": "0" * 40,
        "status": "active",
    }
    data.update(over)
    return data


def put_lesson(repo: Path, **over: object) -> Path:
    data = lesson_data(**over)
    return write(repo, f"playbook/lessons/{data['id']}.json", json.dumps(data, indent=2) + "\n")


def make_repo(tmp_path: Path) -> tuple[Path, str]:
    """A repository with a root guide, one area guide, code, a doc and one lesson.

    Returns the repository and the first commit, which the lesson was verified at.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    write(repo, ".gitignore", ".factory/\n")
    write(repo, "AGENTS.md", "# Guide\n\n- Read [the guide](docs/guide.md#usage).\n")
    write(repo, "CLAUDE.md", "@AGENTS.md\n")
    write(repo, "pkg/core.py", CORE)
    write(repo, "pkg/other.py", "def other():\n    return 0\n")
    write(repo, "docs/guide.md", GUIDE)
    write(repo, "web/app.ts", APP)
    first = commit(repo, "Seed the repository (#1)")
    write(repo, "pkg/AGENTS.md",
          "# pkg\n\nSee [usage](../docs/guide.md#usage); `pkg/core.py::Store.forget` forgets.\n")
    put_lesson(repo, last_verified_sha=first)
    playbook_render.write(repo)
    commit(repo, "Add the playbook (#2)")
    return repo, first


def run_cli(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    code = cli.main(list(argv))
    return code, capsys.readouterr().out


# ── the item schema ──────────────────────────────────────────────────────────

def test_schema_accepts_valid_item():
    data = lesson_data()
    lesson = parse_lesson(data, stem="forget-in-finally")
    assert lesson.to_json() == json.dumps(data, indent=2) + "\n"
    assert parse_lesson(json.loads(lesson.to_json()), stem=lesson.id) == lesson


def test_schema_rejects_bad_fields():
    data = lesson_data(notes="extra", helpful="1", anchors="pkg/core.py")
    del data["why"]
    with pytest.raises(LessonError) as raised:
        parse_lesson(data, stem="forget-in-finally")
    problems = " | ".join(raised.value.problems)
    assert "unknown field(s): notes" in problems
    assert "missing field(s): why" in problems
    assert "helpful must be an integer" in problems
    assert "anchors must be a list of strings" in problems


@pytest.mark.parametrize(("over", "stem", "expected"), [
    ({"status": "retired"}, "forget-in-finally", "unknown status"),
    ({"scope": {"paths": ["pkg/**"], "phases": ["deploy"]}}, "forget-in-finally", "unknown phase"),
    ({"harmful": -1}, "forget-in-finally", "harmful must not be negative"),
    ({}, "another-name", "must equal the file name"),
    ({"claim": "TODO: write it."}, "forget-in-finally", "claim is still a TODO"),
    ({"claim": "No final full stop"}, "forget-in-finally", "ending in '.'"),
    ({"claim": "Do this. Then do that."}, "forget-in-finally", "one imperative sentence"),
    ({"claim": "Is this a claim? It is not one sentence."}, "forget-in-finally", "one imperative sentence"),
    ({"evidence": ["see the PR"]}, "forget-in-finally", "must be 'PR #N'"),
    ({"anchors": ["../outside.py::x"]}, "forget-in-finally", "relative to the root"),
    ({"last_verified_sha": "main"}, "forget-in-finally", "last_verified_sha must be a commit sha"),
])
def test_schema_rejects_bad_values(over, stem, expected):
    with pytest.raises(LessonError) as raised:
        parse_lesson(lesson_data(**over), stem=stem)
    assert expected in str(raised.value)


def test_schema_accepts_run_link_evidence(tmp_path):
    run = "https://github.com/o/r/actions/runs/1"
    assert parse_lesson(lesson_data(evidence=[run]), stem="forget-in-finally").evidence == (run,)
    assert parse_lesson(lesson_data(claim="Use nn.edits.apply, e.g.for a knob."),
                        stem="forget-in-finally")
    repo, first = make_repo(tmp_path)
    put_lesson(repo, last_verified_sha=first, evidence=[run])
    report = verify(repo)
    assert report.ok
    assert report.unchecked == [f"unchecked: forget-in-finally: {run} (a link, not fetched offline)"]


# ── anchors ──────────────────────────────────────────────────────────────────

def test_anchor_resolves_python(tmp_path):
    repo, _ = make_repo(tmp_path)
    assert resolve(repo, "pkg/core.py::helper").start == 20
    assert resolve(repo, "pkg/core.py::Store.forget") is not None
    assert resolve(repo, "pkg/core.py::LIMIT") is not None
    assert resolve(repo, "pkg/core.py::Base.shared") is not None
    # No inheritance is followed: the method is Base's, not Store's.
    assert resolve(repo, "pkg/core.py::Store.shared") is None
    assert resolve(repo, "pkg/core.py::missing") is None
    assert resolve(repo, "pkg/core.py") is not None
    assert resolve(repo, "pkg/absent.py") is None


def test_anchor_resolves_ts_and_md(tmp_path):
    repo, _ = make_repo(tmp_path)
    span = resolve(repo, "web/app.ts::render")
    assert (span.start, span.end) == (1, 4)
    assert resolve(repo, "web/app.ts::VALUE") is not None
    assert resolve(repo, "web/app.ts::missing") is None
    assert resolve(repo, "docs/guide.md::usage") is not None
    assert resolve(repo, "docs/guide.md::nowhere") is None


# ── the verifier ─────────────────────────────────────────────────────────────

def test_verify_fails_broken_anchor(tmp_path):
    repo, _ = make_repo(tmp_path)
    assert verify(repo).failures == []
    write(repo, "pkg/core.py", CORE.replace("    def forget(self):", "    def renamed(self):"))
    failures = verify(repo).failures
    assert any("lesson forget-in-finally: anchor no longer resolves: pkg/core.py::Store.forget" in line
               for line in failures), failures


def test_report_says_how_to_fix(tmp_path):
    repo, _ = make_repo(tmp_path)
    assert "How to fix" not in format_report(verify(repo)), "a clean report adds nothing"
    write(repo, "pkg/core.py", CORE.replace("    def forget(self):", "    def renamed(self):"))
    (repo / ".claude/rules/pkg.md").write_text("hand edit\n")
    report = format_report(verify(repo))
    steps = report.split(f"How to fix (see {PLAYBOOK_GUIDE}):\n", 1)[1].splitlines()
    assert [step.split(":", 1)[0] for step in steps] == [
        "- A lesson (playbook/lessons/<id>.json)", "- A rule copy", "- A guide or skill",
        "- A stale or unverifiable lesson", "- Then run uv run refactory playbook verify again."]
    assert "deprecated" in steps[0] and "playbook render" in steps[1] and "--stamp <id>" in steps[3]


def test_report_says_how_to_handle_stale(tmp_path):
    repo, _ = make_repo(tmp_path)
    write(repo, "pkg/core.py", CORE.replace("            return 1\n        finally",
                                            "            return 10\n        finally"))
    commit(repo, "Change forget (#3)")
    report = format_report(verify(repo))
    assert report.startswith("Playbook:") and "OK (1 stale" in report
    assert "- A stale or unverifiable lesson:" in report and "--stamp <id>" in report
    assert "- A lesson (" not in report and "- A rule copy" not in report


def test_verify_skips_deprecated_anchor(tmp_path):
    repo, first = make_repo(tmp_path)
    write(repo, "pkg/core.py", CORE.replace("    def forget(self):", "    def renamed(self):"))
    write(repo, "pkg/AGENTS.md", "# pkg\n")
    playbook_render.write(repo)
    assert not verify(repo).ok
    put_lesson(repo, last_verified_sha=first, status="deprecated")
    report = verify(repo)
    assert report.failures == [] and report.stale == []


def test_verify_fails_broken_schema(tmp_path):
    repo, first = make_repo(tmp_path)
    put_lesson(repo, id="second-lesson", status="retired", last_verified_sha=first)
    write(repo, "playbook/lessons/broken.json", "{not json")
    report = verify(repo)
    assert not report.ok
    assert any("second-lesson.json: unknown status 'retired'" in line for line in report.failures)
    assert any("broken.json: not readable JSON" in line for line in report.failures)


def test_verify_fails_bad_evidence(tmp_path):
    repo, first = make_repo(tmp_path)
    put_lesson(repo, last_verified_sha=first,
               evidence=["PR #99", "commit " + "1" * 40, "docs/guide.md#gone"])
    failures = [line for line in verify(repo).failures if "evidence" in line]
    assert len(failures) == 3, failures
    assert any("PR #99" in line for line in failures)
    assert any("commit 1111" in line for line in failures)
    assert any("docs/guide.md#gone" in line for line in failures)
    put_lesson(repo, last_verified_sha=first,
               evidence=["PR #1", f"commit {first}", "docs/guide.md#limits", "https://example.com"])
    assert verify(repo).failures == []


def test_verify_pr_evidence_needs_its_title(tmp_path):
    repo, first = make_repo(tmp_path)
    commit(repo, "Tidy the guide (#3)\n\nFollows the still open PR (#7).")
    put_lesson(repo, last_verified_sha=first, evidence=["PR #7"])
    assert any("PR #7" in line for line in verify(repo).failures), "a body mention is not a merge"
    put_lesson(repo, last_verified_sha=first, evidence=["PR #3"])
    assert verify(repo).failures == []


def test_verify_reports_stale_item(tmp_path, capsys):
    repo, first = make_repo(tmp_path)
    write(repo, "pkg/core.py", CORE.replace("            return 1\n        finally",
                                            "            return 10\n        finally"))
    commit(repo, "Change forget (#3)")
    report = verify(repo)
    assert report.ok
    assert len(report.stale) == 1 and report.stale[0].startswith("stale: forget-in-finally:")
    code, out = run_cli(capsys, "playbook", "verify", "--root", str(repo))
    assert code == 0
    assert "stale: forget-in-finally" in out


def test_verify_stamp_clears_stale(tmp_path, capsys):
    repo, _ = make_repo(tmp_path)
    git(repo, "checkout", "-q", "-b", "pr")
    write(repo, "pkg/core.py", CORE.replace("            return 1\n        finally",
                                            "            return 12\n        finally"))
    commit(repo, "Change forget")
    assert [line.split(":")[1].strip() for line in verify(repo).stale] == ["forget-in-finally"]
    code, out = run_cli(capsys, "playbook", "verify", "--root", str(repo),
                        "--stamp", "forget-in-finally", "--base", "main")
    assert code == 0 and "stamped playbook/lessons/forget-in-finally.json" in out
    merge_base = git(repo, "merge-base", "HEAD", "main")
    lesson = json.loads((repo / "playbook/lessons/forget-in-finally.json").read_text())
    assert lesson["last_verified_sha"] == merge_base
    assert verify(repo).stale == [], "a stamp in the working tree is a re-read just now"
    commit(repo, "Re-read the lesson")
    assert verify(repo).stale == []
    git(repo, "checkout", "-q", "main")
    git(repo, "merge", "-q", "--squash", "pr")
    commit(repo, "Change forget (#5)")
    report = verify(repo)
    assert report.ok and report.stale == [] and report.unverifiable == []
    write(repo, "pkg/core.py", CORE.replace("            return 1\n        finally",
                                            "            return 13\n        finally"))
    commit(repo, "Change forget again (#6)")
    assert [line.split(":")[1].strip() for line in verify(repo).stale] == ["forget-in-finally"]


def test_verify_skips_unchanged(tmp_path):
    repo, _ = make_repo(tmp_path)
    write(repo, "pkg/core.py", CORE.replace("    return 4", "    return 40"))
    write(repo, "web/app.ts", APP.replace("VALUE = 1", "VALUE = 2"))
    commit(repo, "Change something else (#3)")
    report = verify(repo)
    assert report.ok and report.stale == [] and report.unverifiable == []


def test_verify_unverifiable_sha(tmp_path):
    repo, _ = make_repo(tmp_path)
    git(repo, "checkout", "-q", "-b", "side")
    side = commit(repo, "A side commit")
    git(repo, "checkout", "-q", "main")
    put_lesson(repo, last_verified_sha=side)
    put_lesson(repo, id="unknown-sha", last_verified_sha="abcdef1" * 5 + "abcde")
    report = verify(repo)
    assert report.ok
    assert sorted(line.split(" (")[0] for line in report.unverifiable) == [
        "unverifiable: re-verify forget-in-finally", "unverifiable: re-verify unknown-sha"]


def test_verify_fails_layer_links(tmp_path):
    repo, _ = make_repo(tmp_path)
    write(repo, "AGENTS.md", "# Guide\n\n- Read [this](docs/missing.md).\n")
    write(repo, "pkg/AGENTS.md", "# pkg\n\nSee [limits](../docs/guide.md#gone) and "
                                 "`pkg/core.py::Store.vanished`.\n\n```\n[ignored](nowhere.md)\n```\n")
    playbook_render.write(repo)
    failures = verify(repo).failures
    assert any("AGENTS.md: link docs/missing.md points at a file that does not exist" in f for f in failures)
    assert any("pkg/AGENTS.md: link ../docs/guide.md#gone names a heading" in f for f in failures)
    assert any("anchor `pkg/core.py::Store.vanished` no longer resolves" in f for f in failures)
    assert not any("nowhere.md" in f for f in failures), "a link inside a code block is not a link"


def test_verify_legacy_header_sync(tmp_path):
    repo, _ = make_repo(tmp_path)
    block = "<!-- playbook:legacy-header -->\n> Legacy.\n<!-- /playbook:legacy-header -->\n"
    write(repo, "old/AGENTS.md", "<!-- Keep in sync -->\n" + block + "# Old\n")
    write(repo, "old/CLAUDE.md", "# Old for Claude\n")
    playbook_render.write(repo)
    assert any("old/CLAUDE.md does not repeat old/AGENTS.md's legacy block" in f
               for f in verify(repo).failures)
    write(repo, "old/CLAUDE.md", block + "# Old for Claude\n")
    assert verify(repo).failures == []


def test_root_is_git_toplevel(tmp_path, monkeypatch, capsys):
    repo, _ = make_repo(tmp_path)
    assert find_root(repo / "pkg") == repo.resolve()
    assert find_root(repo / "pkg") != paths.REPO_ROOT
    monkeypatch.chdir(repo / "pkg")
    code, out = run_cli(capsys, "playbook", "query", "core.py")
    assert code == 0
    outside = tmp_path / "plain"
    outside.mkdir()
    monkeypatch.chdir(outside)
    assert cli.main(["playbook", "verify"]) == 2


# ── the query ────────────────────────────────────────────────────────────────

def test_glob_star_and_double_star():
    assert match("pkg/*", "pkg/a.py")
    assert not match("pkg/*", "pkg/sub/a.py")
    assert match("pkg/**", "pkg/sub/a.py")
    assert not match("pkg/**", "pkgx/a.py")
    assert match("**/a.py", "a.py") and match("**/a.py", "pkg/sub/a.py")
    assert match("pkg/**/a.py", "pkg/a.py") and match("pkg/**/a.py", "pkg/x/y/a.py")
    assert match("pkg/?.py", "pkg/a.py") and not match("pkg/?.py", "pkg/ab.py")
    assert match("pkg/core.py", "./pkg/core.py")


def test_glob_dot_directories():
    assert match(".claude/**", ".claude/rules/x.md")
    assert not match("claude/**", ".claude/rules/x.md")
    assert not match(".claude/**", "claude/rules/x.md")
    assert not match("*.py", ".x/a.py")
    assert match("./pkg/*.py", "pkg/a.py")


def test_query_l1_files(tmp_path):
    repo, _ = make_repo(tmp_path)
    write(repo, "pkg/sub/AGENTS.md", "# sub\n")
    assert query(repo, ["pkg/sub/x.py"]).l1 == ["pkg/AGENTS.md", "pkg/sub/AGENTS.md"]
    assert query(repo, ["pkg/core.py"]).l1 == ["pkg/AGENTS.md"]
    assert query(repo, ["web/app.ts"]).l1 == []
    assert query(repo, ["pkgx/a.py"]).l1 == []
    assert query(repo, [str(repo / "pkg" / "core.py")]).l1 == ["pkg/AGENTS.md"]


def test_query_folder_target(tmp_path, capsys):
    repo, first = make_repo(tmp_path)
    put_lesson(repo, id="deep-only", last_verified_sha=first,
               scope={"paths": ["pkg/sub/**"], "phases": ["implement"]})
    write(repo, "pkg/sub/mod.py", "X = 1\n")
    for target in ("pkg", "pkg/", "./pkg"):
        result = query(repo, [target], phase="implement")
        assert result.l1 == ["pkg/AGENTS.md"]
        assert [hit.lesson.id for hit in result.hits] == ["forget-in-finally", "deep-only"], target
    assert [hit.lesson.id for hit in query(repo, ["pkg/sub"]).hits] == ["deep-only"]
    assert query(repo, ["web"]).hits == []
    code, out = run_cli(capsys, "playbook", "query", "pkg", "--root", str(repo))
    assert code == 0 and "Lessons (2 of 2 that apply)" in out


def test_query_folder_lists_guides_under_it(tmp_path):
    repo, _ = make_repo(tmp_path)
    write(repo, "pkg/sub/AGENTS.md", "# sub\n")
    write(repo, "pkg/sub/mod.py", "X = 1\n")
    assert query(repo, ["pkg"]).l1 == ["pkg/AGENTS.md", "pkg/sub/AGENTS.md"]
    assert query(repo, ["pkg/sub"]).l1 == ["pkg/AGENTS.md", "pkg/sub/AGENTS.md"]
    assert query(repo, ["web"]).l1 == []


def test_query_lists_skills(tmp_path):
    repo, _ = make_repo(tmp_path)
    assert query(repo, ["pkg/core.py"]).skills == []
    assert "Procedures" not in format_result(query(repo, ["pkg/core.py"]))
    write(repo, ".agents/skills/run-tests/SKILL.md",
          "---\nname: run-tests\ndescription: Run the tests a change touches.\n---\n\n# Run\n")
    result = query(repo, ["web/app.ts"])
    assert result.skills == [(".agents/skills/run-tests/SKILL.md", "Run the tests a change touches.")]
    assert ".agents/skills/run-tests/SKILL.md: Run the tests a change touches." in format_result(result)


def test_query_changed_refuses_a_path_as_base(tmp_path, capsys):
    repo, _ = make_repo(tmp_path)
    assert cli.main(["playbook", "query", "--changed", "pkg/core.py", "--root", str(repo)]) == 2
    assert "is not a commit here" in capsys.readouterr().err
    git(repo, "branch", "-q", "base", "HEAD~1")
    code, out = run_cli(capsys, "playbook", "query", "web/app.ts", "--changed", "base", "--root", str(repo))
    assert code == 0 and "pkg/AGENTS.md" in out, "the paths changed since base are queried too"


def test_query_scope_phase_limit(tmp_path):
    repo, first = make_repo(tmp_path)
    for number in range(6):
        put_lesson(repo, id=f"in-scope-{number}", last_verified_sha=first,
                   scope={"paths": ["pkg/**"], "phases": ["implement"]})
    put_lesson(repo, id="retired-one", status="deprecated", last_verified_sha=first,
               scope={"paths": ["pkg/**"], "phases": ["implement"]})
    put_lesson(repo, id="review-only", last_verified_sha=first,
               scope={"paths": ["pkg/**"], "phases": ["review"]})
    put_lesson(repo, id="web-only", last_verified_sha=first,
               scope={"paths": ["web/**"], "phases": ["implement"]})
    result = query(repo, ["pkg/other.py"], phase="implement", limit=3)
    ids = [hit.lesson.id for hit in result.hits]
    assert len(ids) == 3 and result.applicable == 6
    assert all(identifier.startswith("in-scope-") for identifier in ids)
    every = [hit.lesson.id for hit in query(repo, ["pkg/other.py"], limit=5).hits]
    assert "retired-one" not in every and "web-only" not in every
    reviewed = query(repo, ["pkg/other.py"], phase="review", limit=5)
    assert [hit.lesson.id for hit in reviewed.hits] == ["review-only"]
    with pytest.raises(ValueError):
        query(repo, ["pkg/other.py"], limit=6)


def test_query_ranking_stable(tmp_path):
    repo, first = make_repo(tmp_path)
    put_lesson(repo, id="b-folder", last_verified_sha=first, scope={"paths": ["pkg/**"], "phases": ["implement"]})
    put_lesson(repo, id="a-folder", last_verified_sha=first, scope={"paths": ["pkg/**"], "phases": ["implement"]})
    put_lesson(repo, id="z-voted", helpful=5, harmful=1, last_verified_sha=first,
               scope={"paths": ["pkg/**"], "phases": ["implement"]})
    put_lesson(repo, id="z-anywhere", last_verified_sha=first, scope={"paths": ["**"], "phases": ["implement"]})
    orders = [[hit.lesson.id for hit in query(repo, ["pkg/core.py"], limit=5).hits] for _ in range(3)]
    assert orders[0] == ["forget-in-finally", "z-voted", "a-folder", "b-folder", "z-anywhere"]
    assert orders[0] == orders[1] == orders[2]


def test_query_flags_dead_anchor(tmp_path, capsys):
    repo, _ = make_repo(tmp_path)
    write(repo, "pkg/core.py", CORE.replace("    def forget(self):", "    def renamed(self):"))
    code, out = run_cli(capsys, "playbook", "query", "pkg/core.py", "--root", str(repo))
    assert code == 0
    assert ("anchor no longer resolves: pkg/core.py::Store.forget "
            "(re-verify before relying on it)") in out
    assert "forget-in-finally" in out and "pkg/AGENTS.md" in out


def test_query_graph_pointer(tmp_path, capsys):
    repo, _ = make_repo(tmp_path)
    graph = tmp_path / "code-graph"
    code, out = run_cli(capsys, "playbook", "--root", str(repo), "query", "pkg/core.py",
                        "--graph", str(graph))
    assert code == 0 and f"No code graph at {graph}" in out and "refactory graph query" not in out
    graph.mkdir()
    code, out = run_cli(capsys, "playbook", "--root", str(repo), "query", "pkg/core.py",
                        "--graph", str(graph))
    assert code == 0 and f"refactory graph query WORDS... --graph {graph}" in out
    code, out = run_cli(capsys, "playbook", "query", "pkg/core.py", "--root", str(repo))
    assert code == 0 and "refactory graph" not in out
    assert "refactory graph" not in format_result(query(repo, ["pkg/core.py"]))
    assert cli.main(["playbook", "query", "--root", str(repo)]) == 2


# ── this repository's own playbook ───────────────────────────────────────────

def test_real_playbook_verifies():
    if not (REPO / ".git").exists():
        pytest.skip("not a git checkout, so lesson evidence cannot be resolved")
    shallow = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--is-shallow-repository"],
                             capture_output=True, text=True)
    if shallow.stdout.strip() == "true":
        pytest.skip("a shallow clone lacks the merged-PR history the evidence cites")
    report = verify(REPO, staleness=False)
    assert report.failures == []
    assert report.checked["lessons"] >= 9


def test_docs_name_the_playbook_as_the_source():
    """The README and the contributor guide say where agent guidance lives (read-only)."""
    readme = (REPO / "README.md").read_text()
    guide = (REPO / "refactory/docs/contributing.md").read_text()
    assert "(refactory/docs/contributing.md#the-agent-guide-the-playbook)" in readme
    assert "## The agent guide (the playbook)" in guide
    assert "never put agent guidance anywhere else" in guide


def test_l0_size_and_rule():
    text = (REPO / "AGENTS.md").read_text(encoding="utf-8")
    assert len(text.encode()) <= L0_MAX_BYTES == 2078
    flat = " ".join(text.split())
    assert "Every change (outer-loop edits" not in flat
    assert "is a code change" not in flat
    assert ("An agent never hand-edits a state dict or a graph — not a copy, not to plan, "
            "not as a fallback") in flat
    assert "refactory/refactory_dsh/nn/edits.py::apply" in flat
    assert "refactory/refactory_dsh/writeback.py::write_back" in flat
    assert resolve(REPO, "refactory/refactory_dsh/nn/edits.py::apply") is not None
    assert resolve(REPO, "refactory/refactory_dsh/writeback.py::write_back") is not None
    assert "@AGENTS.md" in (REPO / "CLAUDE.md").read_text(encoding="utf-8")
