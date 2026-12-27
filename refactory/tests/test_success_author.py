"""The success author (C55 v1, advisory, `success_author`).

An agent the builder never meets writes cases of the brief's success condition, in a folder
outside the run directory, from the brief and the approved success check; code checks each
oracle before it is trusted, gives a broken one one repair, and the package check runs the
valid cases on the attempt as advice: a case the tool fails is a warning, retired (shown to
the builder in full) and followed by a second instance in another form. The fixture tools
and cases here are written for these tests (a call migrator), none of them a benchmark's.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from refactory_dsh import (adversarial, build_loop, create_ops, nn, package_check,
                           platform_cases, success_author)
from test_package_check import _run
from test_platform_cases import CALLS, MIGRATOR, NOTHING, _folder, tool_files

#: Judges a repository: imports its app with ``legacy.call_old`` watched, and fails when
#: the app still calls it, however it was imported.
ORACLE = '''\
import os
import sys

sys.path.insert(0, os.environ["CASE_SUBJECT"])
import legacy

seen = []
real = legacy.call_old


def watched(x):
    seen.append(x)
    return real(x)


legacy.call_old = watched
import app

app.run()
sys.exit(1 if seen else 0)
'''

ALIASED = {**CALLS, "app.py": '"""The app."""\nfrom legacy import call_old as co\n\n\n'
                               'def run():\n    return co(2)\n'}
ALIASED_DONE = {**ALIASED, "app.py": ALIASED["app.py"].replace("call_old as co", "call_new as co")}
MODULE = {**CALLS, "app.py": '"""The app."""\nimport legacy\n\n\ndef run():\n'
                             '    return legacy.call_old(2)\n'}
MODULE_DONE = {**MODULE, "app.py": MODULE["app.py"].replace("call_old(2)", "call_new(2)")}


def case_files(case_id: str, given: dict[str, str], done: dict[str, str], *,
               oracle: str = ORACLE, form: str = "another import form") -> dict[str, str]:
    """A case folder's files, relative to the workspace."""
    files = {f"cases/{case_id}/oracle.py": oracle,
             f"cases/{case_id}/case.json": json.dumps({
                 "id": case_id, "output": "changes_code", "family": "other_form",
                 "brief_quote": "every call of the old API is migrated", "form": form,
                 "knobs": {"repo": "input/repo"}, "subject": "patched_input",
                 "validate": [{"subject": "input/repo", "expect": "fail"},
                              {"subject": "refs/expected/repo", "expect": "pass"}]})}
    files.update({f"cases/{case_id}/input/repo/{rel}": text for rel, text in given.items()})
    files.update({f"cases/{case_id}/refs/expected/repo/{rel}": text for rel, text in done.items()})
    return files


class Writer:
    """A stand-in author: each completion writes the next files into its workspace."""

    def __init__(self, *answers: dict[str, str]):
        self.answers, self.prompts = list(answers), []

    def complete(self, prompt, *, workdir, cwd, confine):
        self.prompts.append(prompt)
        assert confine
        for rel, text in (self.answers.pop(0) if self.answers else {}).items():
            path = Path(cwd) / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return "written"


@pytest.fixture(autouse=True)
def cases_root(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "cases"
    monkeypatch.setenv(platform_cases.CASES_ROOT_ENV, str(root))
    return root


# ── the oracle is checked before it is trusted ────────────────────────────────────────


def _case(tmp_path, files: dict[str, str]) -> Path:
    _folder(tmp_path / "ws", files)
    return next((tmp_path / "ws" / "cases").iterdir())


def test_a_case_whose_oracle_tells_right_from_wrong_is_valid(tmp_path):
    assert success_author.validate(_case(tmp_path, case_files("a", ALIASED, ALIASED_DONE))) == (True, "")


@pytest.mark.parametrize("change, reason", [
    (lambda f: {**f, "cases/a/oracle.py": "import sys\nsys.exit(0)\n"},
     "the oracle gave pass on input/repo, which expects fail"),
    (lambda f: {**f, "cases/a/oracle.py": "raise RuntimeError('broken')\n"},
     "the oracle gave crash on input/repo"),
    (lambda f: {**f, "cases/a/case.json": json.dumps({**json.loads(f["cases/a/case.json"]),
                                                      "brief_quote": ""})}, "no brief_quote"),
    (lambda f: {**f, "cases/a/case.json": json.dumps({**json.loads(f["cases/a/case.json"]),
                                                      "validate": [{"subject": "input/repo",
                                                                    "expect": "fail"}]})},
     "at least one pass and one fail"),
    (lambda f: {**f, "cases/a/case.json": json.dumps({**json.loads(f["cases/a/case.json"]),
                                                      "differ": ["refs/expected", "refs/same"]}),
                **{k.replace("refs/expected", "refs/same"): v for k, v in f.items()
                   if "refs/expected" in k}},
     "two references that must differ are the same"),
])
def test_an_oracle_that_cannot_be_trusted_is_never_a_finding(tmp_path, change, reason):
    ok, why = success_author.validate(_case(tmp_path, change(case_files("a", ALIASED,
                                                                         ALIASED_DONE))))
    assert not ok and reason in why, why


def test_a_broken_case_gets_one_repair_with_what_failed(tmp_path):
    folder = tmp_path / "author"
    workspace = folder / "workspace"
    (workspace / "cases").mkdir(parents=True)
    broken = case_files("b", MODULE, MODULE_DONE, oracle="import sys\nsys.exit(0)\n")
    writer = Writer({**case_files("a", ALIASED, ALIASED_DONE), **broken},
                    {"cases/b/oracle.py": ORACLE})
    request = {"brief": "migrate", "card": "c", "outputs": [{"kind": "changes_code"}],
               "samples": {}, "workspace": str(workspace), "card_hash": "h"}
    success_author._write_status(folder, card="h")
    manifest = success_author.author(folder, request, client=writer)
    assert [(e["id"], e["status"]) for e in manifest] == [("a", "valid"), ("b", "valid")]
    assert len(writer.prompts) == 2
    assert "`cases/b`: the oracle gave pass on input/repo, which expects fail" in writer.prompts[1]
    # A later author for a changed condition makes this one's results stale: not written.
    success_author._write_status(folder, card="other")
    (folder / "manifest.json").unlink()
    success_author.author(folder, request, client=Writer())
    assert not (folder / "manifest.json").exists()


def test_the_prompt_asks_each_contracted_output_for_its_contract():
    text = success_author.prompt({"brief": "b", "card": "c", "samples": {"repo": "/x"},
                                  "outputs": [{"kind": "writes_test"}, {"kind": "diagram"}]})
    assert "- writes_test: two independently written correct fixes" in text
    assert "changes_code:" not in text and "diagram" not in text
    assert "`repo`" in text and "never by the words a tool prints" in text


# ── starting it at the approval ───────────────────────────────────────────────────────

STUB = '''\
import json
import os
import sys
from pathlib import Path

from refactory_dsh import success_author


class Stub:
    def complete(self, prompt, *, workdir, cwd, confine):
        answers = json.loads(Path(os.environ["STUB_ANSWERS"]).read_text())
        done = len(list(Path(workdir).glob("stub-*")))
        (Path(workdir) / f"stub-{done}").write_text(prompt)
        for rel, text in (answers[done] if done < len(answers) else {}).items():
            path = Path(cwd) / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return "written"


success_author._client = lambda request: Stub()
sys.exit(success_author.main(sys.argv[1:]))
'''

SECTION = ("\n## Success check\nCondition: every call of the old API is migrated\n"
           "- changes_code: the migrated modules\n")


@pytest.fixture
def stub(tmp_path, monkeypatch):
    """The author command is a stub with a scripted client; returns where its answers go."""
    script = tmp_path / "stub_author.py"
    script.write_text(STUB)
    answers = tmp_path / "answers.json"
    monkeypatch.setenv(success_author.COMMAND_ENV, f"{sys.executable} {script}")
    monkeypatch.setenv("STUB_ANSWERS", str(answers))
    return answers


def _wait(folder: Path) -> dict:
    pid = success_author.status(folder).get("pid")
    try:
        os.waitpid(int(pid), 0)
    except ChildProcessError:
        pass
    return success_author.status(folder)


def test_start_runs_the_author_outside_the_run_once_per_condition(tmp_path, monkeypatch, stub):
    stub.write_text(json.dumps([case_files("a", ALIASED, ALIASED_DONE)]))
    sample = _folder(tmp_path / "person-repo", CALLS)
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    ctx = nn.RunContext(tmp_path / "run", facts={"name": "pkg"},
                        knobs={"sample_knobs": json.dumps([f"repo={sample}"])})
    ctx.write_json("brief.json", {"brief": "migrate every call"})
    ctx.write_text("design.md", "# Migrate\n\n## Summary\nIt migrates.\n" + SECTION)
    assert success_author.start(ctx) == {"success_author": "started"}
    folder = success_author.root(ctx.workdir)
    assert not folder.is_relative_to(ctx.workdir)
    assert _wait(folder)["state"] == "done"
    manifest = json.loads((folder / "manifest.json").read_text())
    assert [(e["id"], e["status"]) for e in manifest] == [("a", "valid")]
    # It read the brief and the approved condition, and the brief's fields follow it.
    prompt = (folder / "stub-0").read_text()
    assert "every call of the old API is migrated" in prompt and "migrate every call" in prompt
    assert ctx.read_json("brief.json")["output_kind"] == "changes_code"
    assert (folder / "workspace" / "sample" / "repo" / "app.py").is_file()
    assert sorted(p.name for p in sample.iterdir()) == ["app.py", "legacy.py", "tests"]
    # Started again with the same condition, it is not run again.
    assert success_author.start(ctx) == {"success_author": "done"}
    # A correction to the condition at the gate starts it again.
    ctx.write_text("design.md", ctx.read_text("design.md").replace(
        "is migrated", "is migrated, however it is imported"))
    stub.write_text(json.dumps([case_files("a", ALIASED, ALIASED_DONE)]))
    assert success_author.start(ctx) == {"success_author": "started"}
    assert _wait(folder)["state"] == "done"
    assert "however it is imported" in (folder / "stub-1").read_text()
    # No condition with a contract: nothing to author.
    ctx.write_text("design.md", "# Migrate\n")
    assert success_author.start(ctx)["success_author"].startswith("none")
    ctx.knobs["success_author"] = False
    assert success_author.start(ctx) == {"success_author": "off"}


# ── the cases on an attempt, through the package check ────────────────────────────────


def _authored(ctx, files: dict[str, str]) -> Path:
    """An author that has finished, with ``files`` as its workspace's cases and the
    sample copied beside them, as `success_author.start` copies it."""
    folder = success_author.root(ctx.workdir)
    workspace = folder / "workspace"
    _folder(workspace, {**files, **{f"sample/repo/{rel}": text for rel, text in CALLS.items()}})
    (folder / "request.json").write_text(json.dumps({
        "brief": "migrate", "card": "c", "outputs": [{"kind": "changes_code"}], "samples": {},
        "workspace": str(workspace), "card_hash": "h", "context": {}}))
    success_author._write_status(folder, state="done", card="h")
    (folder / "manifest.json").write_text(json.dumps(success_author.validate_all(workspace)))
    return folder


def test_a_case_the_tool_fails_is_advice_retired_and_followed_by_another_form(
        tmp_path, monkeypatch, stub):
    sample = _folder(tmp_path / "person-repo", CALLS)
    ctx = _run(tmp_path, monkeypatch, tool_files(MIGRATOR, case_repo=NOTHING), sample,
               declared=("repo",))
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "samples": {"repo": str(sample)}})
    folder = _authored(ctx, {**case_files("aliased", ALIASED, ALIASED_DONE),
                             **case_files("module", MODULE, MODULE_DONE)})
    stub.write_text(json.dumps([case_files("aliased-b", {**ALIASED, "app.py": ALIASED[
        "app.py"].replace("from legacy import call_old as co", "import legacy as co").replace(
        "co(2)", "co.call_old(2)")}, ALIASED_DONE)]))
    calls = []
    real = create_ops.run_adversarial

    def counted(*args, **kwargs):
        calls.append(kwargs.get("receipt_name"))
        return real(*args, **kwargs)

    monkeypatch.setattr(create_ops, "run_adversarial", counted)
    result = package_check.check(ctx, attempt="a1")
    # Advice, not a fix-up: the check passes.
    assert result.ok, result.stdout
    assert "the success author's cases (advice for the person): finding" in result.stdout
    receipt = ctx.read_json(success_author.RECEIPT)
    rows = {row["id"]: row for row in receipt["cases"]}
    assert rows["aliased"]["status"] == "finding" and rows["module"]["status"] == "pass"
    assert "the condition does not hold on the tool's result" in rows["aliased"]["reason"]
    # The run directory shows the case's property, never a path to it; the retired one in
    # full.
    assert str(folder) not in json.dumps(receipt)
    assert (ctx.workdir / success_author.RETIRED / "aliased" / "oracle.py").read_text() == ORACLE
    assert not (ctx.workdir / success_author.RETIRED / "module").exists()
    assert json.loads((ctx.workdir / success_author.RETIRED / "aliased"
                       / success_author.RETIRED_WHY).read_text()) == {"why": "failed"}
    # A second instance, in another form, was asked for once.
    after = _wait(folder)
    assert after["state"] == "done"
    asked = (folder / "stub-0").read_text()
    assert "`aliased` (changes_code, other_form): another import form" in asked
    manifest = {e["id"]: e for e in json.loads((folder / "manifest.json").read_text())}
    assert manifest["aliased"].get("retired") and manifest["aliased-b"]["status"] == "valid"
    # The same commit is judged once: the check beside the reviews reuses it.
    # Another check of the same commit stands on the kept results, though the author has
    # a new case by now; the builder's self-check never runs them.
    ran = calls.count(success_author.RECEIPT)
    package_check.check(ctx, attempt="a2")
    assert calls.count(success_author.RECEIPT) == ran
    assert ctx.read_json(success_author.RECEIPT)["status"] == "finding"
    package_check.check(ctx, attempt="a3.self")
    assert calls.count(success_author.RECEIPT) == ran


def test_an_author_still_working_has_its_cases_run_by_a_later_check(tmp_path, monkeypatch):
    sample = _folder(tmp_path / "person-repo", CALLS)
    ctx = _run(tmp_path, monkeypatch, tool_files(MIGRATOR, case_repo=NOTHING), sample,
               declared=("repo",))
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "samples": {"repo": str(sample)}})
    folder = _authored(ctx, case_files("module", MODULE, MODULE_DONE))
    success_author._write_status(folder, state="running", pid=os.getpid())
    assert package_check.check(ctx, attempt="a1").ok
    assert ctx.read_json(success_author.RECEIPT)["status"] == "running"
    # It has finished by the next check: its cases run there.
    success_author._write_status(folder, state="done")
    assert package_check.check(ctx, attempt="a2").ok
    assert ctx.read_json(success_author.RECEIPT)["status"] == "pass"


def test_a_case_the_packages_code_names_word_for_word_is_retired_unjudged(
        tmp_path, monkeypatch, stub):
    stub.write_text("[]")
    sample = _folder(tmp_path / "person-repo", CALLS)
    gamed = MIGRATOR.replace('new = old.replace("call_old(", "call_new(")',
                             'new = old.replace("call_old(", "call_new(").replace('
                             '"from legacy import call_old as co", "from legacy import call_new as co")')
    ctx = _run(tmp_path, monkeypatch, tool_files(gamed, case_repo=NOTHING), sample,
               declared=("repo",))
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "samples": {"repo": str(sample)}})
    _authored(ctx, case_files("aliased", ALIASED, ALIASED_DONE))
    assert package_check.check(ctx, attempt="a1").ok
    rows = ctx.read_json(success_author.RECEIPT)["cases"]
    assert [(r["id"], r["status"]) for r in rows] == [("aliased", "leaked")]
    assert json.loads((ctx.workdir / success_author.RETIRED / "aliased"
                       / success_author.RETIRED_WHY).read_text()) == {"why": "leaked"}


def test_the_literal_scan_names_case_text_the_code_holds_unless_the_brief_does(tmp_path):
    root = _folder(tmp_path / "pkg", {
        "ops.py": 'def work(report):\n    return "cannot be reproduced" in report\n',
        "fixtures/case/report.txt": "This cannot be reproduced on main.\n",
        "adversarial_samples.json": "[]"})
    cases = [root / adversarial.FILE, root / "fixtures"]
    assert adversarial.literal_matches(root, cases=cases, allowed="fix the bug") == [
        'ops.py:2: "cannot be reproduced"']
    assert adversarial.literal_matches(root, cases=cases,
                                       allowed="say when it cannot be reproduced") == []


# ── expected answers beside the sample ────────────────────────────────────────────────


def test_expected_answers_reach_the_author_when_the_brief_names_them(tmp_path, monkeypatch, stub):
    """Fix 1: a brief whose sample has answers beside the inputs copies them read-only
    into the author's workspace, and the case is written (both runtimes)."""
    # A sample folder: inputs/ and answers.csv beside it, the brief names answers.csv.
    sample_dir = tmp_path / "fixtures" / "sample"
    _folder(sample_dir / "inputs", CALLS)
    (sample_dir / "answers.csv").write_text("file,expected\napp.py,call_new\n")
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    answer_case = {
        **case_files("check-answers", ALIASED, ALIASED_DONE),
        "cases/check-answers/case.json": json.dumps({
            "id": "check-answers", "output": "changes_code", "family": "expected_answer",
            "brief_quote": "every call is migrated, verified against answers.csv",
            "form": "the unchanged sample with the brief's answers",
            "knobs": {"repo": "input/repo"}, "subject": "patched_input",
            "validate": [{"subject": "input/repo", "expect": "fail"},
                         {"subject": "refs/expected/repo", "expect": "pass"}]}),
    }
    stub.write_text(json.dumps([answer_case]))
    ctx = nn.RunContext(tmp_path / "run", facts={"name": "pkg"},
                        knobs={"sample_knobs": json.dumps([f"repo={sample_dir / 'inputs'}"])})
    ctx.write_json("brief.json", {
        "brief": "migrate every call; the sample is in fixtures/sample: inputs/ has the "
                 "code and answers.csv has the expected results"})
    ctx.write_text("design.md", "# Migrate\n\n## Summary\nIt migrates.\n" + SECTION)
    assert success_author.start(ctx) == {"success_author": "started"}
    folder = success_author.root(ctx.workdir)
    assert _wait(folder)["state"] == "done"
    # The expected answers are in the workspace and the prompt mentions them.
    assert (folder / "workspace" / "expected_answers" / "answers.csv").is_file()
    prompt_text = (folder / "stub-0").read_text()
    assert "expected_answers/answers.csv" in prompt_text
    assert "expected_answer" in prompt_text


def test_no_expected_answers_when_brief_does_not_name_siblings(tmp_path, monkeypatch, stub):
    """A brief that does not mention any sibling of the sample copies nothing extra."""
    sample_dir = tmp_path / "fixtures" / "sample"
    _folder(sample_dir / "inputs", CALLS)
    (sample_dir / "unmentioned.dat").write_text("data\n")
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    stub.write_text(json.dumps([case_files("a", ALIASED, ALIASED_DONE)]))
    ctx = nn.RunContext(tmp_path / "run", facts={"name": "pkg"},
                        knobs={"sample_knobs": json.dumps([f"repo={sample_dir / 'inputs'}"])})
    ctx.write_json("brief.json", {"brief": "migrate every call"})
    ctx.write_text("design.md", "# Migrate\n\n## Summary\nIt migrates.\n" + SECTION)
    assert success_author.start(ctx) == {"success_author": "started"}
    folder = success_author.root(ctx.workdir)
    assert _wait(folder)["state"] == "done"
    assert not (folder / "workspace" / "expected_answers").exists()
    prompt_text = (folder / "stub-0").read_text()
    assert "expected_answers" not in prompt_text


#: An oracle that also checks for a ``# migrated`` marker the MIGRATOR never adds,
#: so the case *fails* even when call_old is replaced.  Used to test the fix-up path
#: for expected-answer cases.
STRICT_ORACLE = '''\
import os
import sys

subject = os.environ["CASE_SUBJECT"]
expected = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "workspace", "expected_answers")
# Read expected_answers so the reference is live, not just a string for the grep.
ea_files = os.listdir(expected) if os.path.isdir(expected) else []
app = open(os.path.join(subject, "app.py")).read()
if "call_old" in app:
    print("missing: app.py still uses call_old")
    sys.exit(1)
if "# migrated" not in app:
    print("missing: app.py line 1 should have # migrated comment")
    sys.exit(1)
sys.exit(0)
'''

INVENTED_SHAPE_ORACLE = '''\
import os
import sys

subject = os.environ["CASE_SUBJECT"]
app = open(os.path.join(subject, "app.py")).read()
if "# migrated" not in app:
    print("Missing F1 score field (tried 'f1_score', 'f1', 'F1', 'F1_score')")
    sys.exit(1)
sys.exit(0)
'''

CALLS_MIGRATED = {**CALLS, "app.py": '# migrated\n"""The app."""\nfrom legacy import call_new\n'
                                      '\n\ndef run():\n    return call_new(2)\n'}


def test_expected_answer_miss_is_a_fixup_not_advisory(tmp_path, monkeypatch, stub):
    """The platform detects the expected-answer case by content (unchanged sample input),
    not by the author's family label.  A wrong label still binds; the fix-up text carries
    the oracle's output naming the missing rows."""
    sample = _folder(tmp_path / "person-repo", CALLS)
    ctx = _run(tmp_path, monkeypatch, tool_files(MIGRATOR, case_repo=NOTHING), sample,
               declared=("repo",))
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "samples": {"repo": str(sample)}})
    ea_files = case_files("ea", CALLS, CALLS_MIGRATED, oracle=STRICT_ORACLE,
                          form="the unchanged sample")
    ea_spec = json.loads(ea_files["cases/ea/case.json"])
    ea_spec["family"] = "contract"
    ea_files["cases/ea/case.json"] = json.dumps(ea_spec)
    folder = _authored(ctx, {**ea_files, **case_files("syn", MODULE, MODULE_DONE)})
    (folder / "workspace" / "expected_answers").mkdir(parents=True, exist_ok=True)
    (folder / "workspace" / "expected_answers" / "answers.csv").write_text("data\n")
    stub.write_text(json.dumps([]))
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok, "expected-answer miss should be a fix-up, not advisory"
    receipt = ctx.read_json(success_author.RECEIPT)
    assert not receipt["advisory"]
    rows = {row["id"]: row for row in receipt["cases"]}
    assert rows["ea"]["status"] == "finding"
    assert rows["syn"]["status"] == "pass"
    assert "missing" in rows["ea"]["reason"]


def test_expected_answer_b_variant_stays_advisory(tmp_path, monkeypatch, stub):
    """A -b re-instance has modified input (not the unchanged sample), so its finding
    stays advisory even when expected_answers/ exists."""
    sample = _folder(tmp_path / "person-repo", CALLS)
    ctx = _run(tmp_path, monkeypatch, tool_files(MIGRATOR, case_repo=NOTHING), sample,
               declared=("repo",))
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "samples": {"repo": str(sample)}})
    folder = _authored(ctx, case_files("ea-b", ALIASED, ALIASED_DONE))
    (folder / "workspace" / "expected_answers").mkdir(parents=True, exist_ok=True)
    (folder / "workspace" / "expected_answers" / "answers.csv").write_text("data\n")
    stub.write_text(json.dumps([]))
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, "a -b variant's finding should stay advisory"
    receipt = ctx.read_json(success_author.RECEIPT)
    assert receipt["advisory"]
    rows = {row["id"]: row for row in receipt["cases"]}
    assert rows["ea-b"]["status"] == "finding"


def test_correct_tool_passes_expected_answer_case(tmp_path, monkeypatch, stub):
    """A correct tool passes the expected-answer case (unchanged sample, expected_answers
    present) without a fix-up."""
    sample = _folder(tmp_path / "person-repo", CALLS)
    ctx = _run(tmp_path, monkeypatch, tool_files(MIGRATOR, case_repo=NOTHING), sample,
               declared=("repo",))
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "samples": {"repo": str(sample)}})
    folder = _authored(ctx, case_files("ea", CALLS, MODULE_DONE))
    (folder / "workspace" / "expected_answers").mkdir(parents=True, exist_ok=True)
    (folder / "workspace" / "expected_answers" / "answers.csv").write_text("data\n")
    stub.write_text(json.dumps([]))
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    receipt = ctx.read_json(success_author.RECEIPT)
    assert receipt["advisory"]
    rows = {row["id"]: row for row in receipt["cases"]}
    assert rows["ea"]["status"] == "pass"


def test_unchanged_sample_case_without_expected_answers_ref_stays_advisory(
        tmp_path, monkeypatch, stub):
    """FALSE-POSITIVE guard: a case that runs on the unchanged sample but checks an
    invented shape (its oracle does not reference expected_answers/) must stay advisory
    and must not cost an attempt, even when expected_answers/ exists."""
    sample = _folder(tmp_path / "person-repo", CALLS)
    ctx = _run(tmp_path, monkeypatch, tool_files(MIGRATOR, case_repo=NOTHING), sample,
               declared=("repo",))
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "samples": {"repo": str(sample)}})
    fp_files = case_files("invented", CALLS, CALLS_MIGRATED, oracle=INVENTED_SHAPE_ORACLE,
                          form="the unchanged sample")
    folder = _authored(ctx, {**fp_files, **case_files("syn", MODULE, MODULE_DONE)})
    (folder / "workspace" / "expected_answers").mkdir(parents=True, exist_ok=True)
    (folder / "workspace" / "expected_answers" / "answers.csv").write_text("data\n")
    stub.write_text(json.dumps([]))
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, "invented-shape case on unchanged sample must stay advisory"
    receipt = ctx.read_json(success_author.RECEIPT)
    assert receipt["advisory"]
    rows = {row["id"]: row for row in receipt["cases"]}
    assert rows["invented"]["status"] == "finding"


def test_d1_shaped_no_expected_answers(tmp_path):
    """D1-shaped: a folder sample's sibling folders that contain file samples are not
    expected answers, even if the brief text names them."""
    fixtures = tmp_path / "d1"
    _folder(fixtures / "codebase", CALLS)
    (fixtures / "reports").mkdir()
    (fixtures / "reports" / "R1.txt").write_text("Bug report\n")
    (fixtures / "repro").mkdir()
    (fixtures / "repro" / "r1_overlap.py").write_text("overlap\n")
    workspace = tmp_path / "ws"
    workspace.mkdir()

    copied = {"target": str(fixtures / "codebase")}
    brief = ("target is codebase; check the reports for context (reports/R1.txt), "
             "reproducer at repro/ (r1_overlap.py)")
    result = success_author._copy_expected_answers(
        copied, brief, workspace,
        all_sample_paths=[fixtures / "codebase",
                          fixtures / "reports" / "R1.txt",
                          fixtures / "repro" / "r1_overlap.py"],
        sample_texts=["codebase", "reports/R1.txt", "repro/r1_overlap.py"])
    assert result == {}, "mode inputs in sibling folders must not become expected answers"


def test_lidar_shaped_labels_csv_still_copied(tmp_path):
    """LiDAR-shaped: labels.csv named in the brief prose beside the sample folder is
    copied as an expected answer (it is not a sample input)."""
    fixtures = tmp_path / "lidar"
    _folder(fixtures / "dataset", CALLS)
    (fixtures / "labels.csv").write_text("file,class\napp.py,utility\n")
    workspace = tmp_path / "ws"
    workspace.mkdir()

    copied = {"data": str(fixtures / "dataset")}
    brief = "classify each file in the dataset; labels.csv has the ground truth"
    result = success_author._copy_expected_answers(
        copied, brief, workspace,
        all_sample_paths=[fixtures / "dataset"],
        sample_texts=["dataset"])
    assert "labels.csv" in result
    assert (workspace / "expected_answers" / "labels.csv").is_file()


def test_sibling_named_only_in_sample_text_not_copied(tmp_path):
    """When a sibling name appears in the brief only because a sample value string
    matches it, stripping the sample text prevents the false match."""
    fixtures = tmp_path / "bench"
    _folder(fixtures / "data", CALLS)
    (fixtures / "scores").mkdir()
    (fixtures / "scores" / "gold.csv").write_text("id,score\n")
    workspace = tmp_path / "ws"
    workspace.mkdir()

    copied = {"target": str(fixtures / "data")}
    brief = "input at data; gold standard at scores (see gold.csv)"
    result = success_author._copy_expected_answers(
        copied, brief, workspace,
        all_sample_paths=[fixtures / "data", tmp_path / "other" / "scores"],
        sample_texts=["data", "scores"])
    assert result == {}, "sibling named only in sample text must not be copied"


def test_sibling_named_in_prose_but_containing_sample_skipped(tmp_path):
    """A sibling whose name the brief uses in its own prose is still skipped when it
    contains a sample input path."""
    fixtures = tmp_path / "d1"
    _folder(fixtures / "codebase", CALLS)
    (fixtures / "reports").mkdir()
    (fixtures / "reports" / "R1.txt").write_text("Bug report\n")
    workspace = tmp_path / "ws"
    workspace.mkdir()

    copied = {"target": str(fixtures / "codebase")}
    brief = "check the reports folder for context about the bug"
    result = success_author._copy_expected_answers(
        copied, brief, workspace,
        all_sample_paths=[fixtures / "codebase", fixtures / "reports" / "R1.txt"],
        sample_texts=["codebase"])
    assert result == {}, "sibling containing a sample input must be skipped"


def test_blank_named_does_not_corrupt_neighbours(tmp_path):
    """Sample 'old' + brief 'check golden_output.csv' must not create a false
    sibling 'gen_output.csv' by partial removal, and must not bind it."""
    fixtures = tmp_path / "bench"
    _folder(fixtures / "data", CALLS)
    (fixtures / "golden_output.csv").write_text("id,val\n1,ok\n")
    (fixtures / "gen_output.csv").write_text("id,val\n1,bad\n")
    workspace = tmp_path / "ws"
    workspace.mkdir()

    copied = {"target": str(fixtures / "data")}
    brief = "input at data; check golden_output.csv for the expected results"
    result = success_author._copy_expected_answers(
        copied, brief, workspace,
        all_sample_paths=[fixtures / "data", tmp_path / "other" / "old"],
        sample_texts=["data", "old"])
    assert "gen_output.csv" not in result, "partial removal must not create false siblings"
    assert "golden_output.csv" in result


def test_blank_named_preserves_data_labels(tmp_path):
    """Sample 'data' must not corrupt 'data_labels.csv' into '_labels.csv'."""
    fixtures = tmp_path / "bench"
    _folder(fixtures / "data", CALLS)
    (fixtures / "data_labels.csv").write_text("file,label\n")
    workspace = tmp_path / "ws"
    workspace.mkdir()

    copied = {"target": str(fixtures / "data")}
    brief = "input at data; ground truth in data_labels.csv"
    result = success_author._copy_expected_answers(
        copied, brief, workspace,
        all_sample_paths=[fixtures / "data"],
        sample_texts=["data"])
    assert "data_labels.csv" in result


def test_blank_named_handles_leading_slash(tmp_path):
    """A path sample with a leading '/' is blanked from the brief."""
    fixtures = tmp_path / "bench"
    _folder(fixtures / "data", CALLS)
    (fixtures / "scores").mkdir()
    (fixtures / "scores" / "gold.csv").write_text("id,score\n")
    workspace = tmp_path / "ws"
    workspace.mkdir()

    copied = {"target": str(fixtures / "data")}
    brief = "input at data; gold standard at /abs/scores (see gold.csv)"
    result = success_author._copy_expected_answers(
        copied, brief, workspace,
        all_sample_paths=[fixtures / "data"],
        sample_texts=["data", "/abs/scores"])
    assert result == {}, "path sample with leading / must be blanked"


def test_run_cases_cleans_read_only_subjects_between_checks(tmp_path, monkeypatch, stub):
    """Read-only files left by _copy_expected_answers (0o444/0o555) are removed between
    checks: each check gets its own scratch folder, and force_remove handles read-only
    entries so the second check never sees leftovers from the first.

    Mutation guard: reverting force_remove to shutil.rmtree makes the second check fail
    with PermissionError."""
    sample = _folder(tmp_path / "person-repo", CALLS)
    ctx = _run(tmp_path, monkeypatch, tool_files(MIGRATOR, case_repo=NOTHING), sample,
               declared=("repo",))
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "samples": {"repo": str(sample)}})
    folder = _authored(ctx, case_files("a", ALIASED, ALIASED_DONE))
    stub.write_text(json.dumps([]))
    # Simulate read-only subjects from a prior check by pre-creating them.
    subjects = folder / "subjects" / "leftover" / "a" / "repo"
    subjects.mkdir(parents=True)
    (subjects / "app.py").write_text("hello")
    (subjects / "app.py").chmod(0o444)
    subjects.chmod(0o555)
    # run_cases should clean these up and leave no folder behind.
    package_check.check(ctx, attempt="ro1")
    assert not (folder / "subjects").exists(), \
        "subjects folder must be removed after the check"


@pytest.mark.parametrize("acceptance, present", [("package", True), ("tests", False)])
def test_the_author_starts_before_the_first_build_of_a_package_only(acceptance, present):
    from refactory_dsh.create import CreateMode
    from refactory_dsh.design import DesignMode

    graph = (CreateMode if acceptance == "package" else DesignMode)().graph()
    assert ("start_success_author" in graph.nodes) is present
    targets = {(e.source, e.target, e.condition) for e in graph.edges}
    if present:
        assert ("pick_corrections", "start_success_author", "skip") in targets
        assert ("show_corrections", "start_success_author", None) in targets or \
            ("show_corrections", "start_success_author", "") in targets
        assert any(s == "start_success_author" and t == "emit" for s, t, _c in targets)
    else:
        assert any(s == "pick_corrections" and t == "emit" for s, t, _c in targets)
    assert "success_author" in build_loop.PACKAGE_CHECK_KNOBS
