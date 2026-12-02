"""fix_pack/make_pass, a mode written on `repo_change`'s steps, end to end.

It is the example the mode-author docs point at, so what it shows is tested: a fix
lands as commits on the run's own branch, a failed check is tried again with what it
said, an emission materialise cannot apply goes back to emit, the attempts knob bounds
the tries, and the person's checkout is left as it is. A fake model answers; the
repository, the worktree and the check are real.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from refactory_dsh import nn, registry, repo_change, worktree
from refactory_dsh.paths import REPO_ROOT
from tests_support import FakeModel, VERIFICATION_ANSWER, git, git_repo, render, stub

CHECK = 'python -c "from app import answer; assert answer() == 42, answer()"'


@pytest.fixture
def repo(tmp_path) -> Path:
    """A checkout whose check fails: `answer()` is off by one."""
    root = git_repo(tmp_path / "repo")
    (root / "app.py").write_text("def answer():\n    return 41\n")
    git(root, "commit", "-qam", "off by one")
    return root


def _edit(name: str, search: str, replacement: str) -> str:
    return (f"===EDIT: {name}===\n{repo_change.SEARCH}\n{search}{repo_change.DIVIDER}\n"
            f"{replacement}{repo_change.REPLACE}\n")


def _run(workdir: Path, *emits: str, **knobs):
    mode = registry.resolve(REPO_ROOT, "fix_pack/make_pass")[1]()
    state = mode.state_dict()
    task = {"check": CHECK}
    for name, value in knobs.items():
        if name == "target":
            task["target"] = value
        else:
            state["knobs"][name]["value"] = value
    mode.load_state_dict(state)
    # The verifier runs once after the final passing check, so append one
    # VERIFICATION_ANSWER at the end.  Failed-check reloops go back to emit
    # without reaching the verifier, so earlier emits consume their answers
    # directly.
    model = FakeModel([*emits, VERIFICATION_ANSWER])
    return mode.run(workdir, model=model, task=task), model


def test_the_example_is_a_valid_unscored_mode_on_the_steps():
    mode = registry.resolve(REPO_ROOT, "fix_pack/make_pass")[1]()
    assert nn.validate_state(mode.state_dict(), invariants=mode.invariants(), resolve_calls=True) == []
    assert not mode.is_scored() and mode.unscored_reason
    assert set(repo_change.knob_names()) <= set(mode.declare())
    assert "deliver" not in mode.graph().nodes, "nothing approves a pull request, so none is opened"


def test_a_fix_lands_on_the_runs_branch_and_the_checkout_is_left_alone(repo, tmp_path):
    head = git(repo, "rev-parse", "HEAD")
    result, model = _run(tmp_path / "run", _edit("app.py", "    return 41\n", "    return 43\n"),
                         _edit("app.py", "    return 43\n", "    return 42\n"), target=str(repo))
    assert result.exit_ok, result.error
    payload = json.loads((tmp_path / "run" / "result.json").read_text())
    # The run works in its own clone of the repository (C40), which it branched from HEAD.
    clone = Path(payload["target"])
    assert clone.is_relative_to(tmp_path / "run") and payload["snapshot_of"] == str(repo.resolve())
    assert (payload["base"], payload["attempts"]) == (head, 2)
    assert git(clone, "show", f"{payload['branch']}:app.py") == "def answer():\n    return 42"
    assert git(clone, "rev-list", "--count", f"{head}..{payload['branch']}") == "2"
    assert (git(repo, "rev-parse", "HEAD"), (repo / "app.py").read_text()) == (head, "def answer():\n    return 41\n")
    assert git(repo, "branch", "--list", "refactory/*") == "", "no branch in the person's repository"
    assert "AssertionError: 43" in model.prompts[1], "the retry prompt is told what the check said"


def test_fix_pack_has_verifier_node():
    """fix_pack's graph includes the verifier and gate_verification nodes."""
    mode = registry.resolve(REPO_ROOT, "fix_pack/make_pass")[1]()
    graph = mode.graph()
    assert "verifier" in graph.nodes, "fix_pack must have the verifier"
    assert "gate_verification" in graph.nodes


def test_the_lockfile_an_install_writes_is_part_of_the_fix(repo, tmp_path, monkeypatch):
    """The check's install amends the attempt, so the branch holds what the check ran."""
    stub(tmp_path / "bin", "npm", "echo '{\"lockfileVersion\": 3}' > package-lock.json")
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    fix = render({"package.json": "{}\n"}) + _edit("app.py", "    return 41\n", "    return 42\n")
    result, _ = _run(tmp_path / "run", fix, target=str(repo))
    assert result.exit_ok, result.error
    payload = json.loads((tmp_path / "run" / "result.json").read_text())
    assert "package-lock.json" in git(Path(payload["target"]), "ls-tree", "--name-only", payload["branch"]).splitlines()
    assert payload["head"] == result.facts["commit"]

def test_the_generate_command_amends_its_changes_into_the_fix(repo, tmp_path):
    """A generate command that rewrites a tracked file sees it amended into the attempt."""
    (repo / "generated.txt").write_text("old\n")
    git(repo, "add", "generated.txt")
    git(repo, "commit", "-q", "-m", "add generated file")
    fix = _edit("app.py", "    return 41\n", "    return 42\n")
    result, _ = _run(tmp_path / "run", fix, target=str(repo),
                     generate="echo new > generated.txt")
    assert result.exit_ok, result.error
    payload = json.loads((tmp_path / "run" / "result.json").read_text())
    assert "generated.txt" in git(Path(payload["target"]), "ls-tree", "--name-only", payload["branch"]).splitlines()
    assert git(Path(payload["target"]), "show", f"{payload['branch']}:generated.txt") == "new"
    assert payload["head"] == result.facts["commit"]


def test_an_emission_that_cannot_be_applied_goes_back_to_emit(repo, tmp_path):
    # Refused emissions reloop to emit without reaching the verifier, so
    # VERIFICATION_ANSWER is needed only once, after the final passing check.
    mode = registry.resolve(REPO_ROOT, "fix_pack/make_pass")[1]()
    task = {"check": CHECK, "target": str(repo)}
    model = FakeModel([
        _edit("app.py", "    return 40\n", "    return 42\n"),  # refused
        _edit("app.py", "    return 41\n", "    return 42\n"),  # succeeds
        VERIFICATION_ANSWER,
    ])
    result = mode.run(tmp_path / "run", model=model, task=task)
    assert result.exit_ok, result.error
    assert "materialise could not apply emit.txt" in model.prompts[1]


def test_the_attempts_knob_bounds_the_tries(repo, tmp_path):
    mode = registry.resolve(REPO_ROOT, "fix_pack/make_pass")[1]()
    state = mode.state_dict()
    state["knobs"]["attempts"]["value"] = 1
    task = {"check": CHECK, "target": str(repo)}
    mode.load_state_dict(state)
    model = FakeModel([_edit("app.py", "    return 41\n", "    return 43\n"), VERIFICATION_ANSWER])
    result = mode.run(tmp_path / "run", model=model, task=task)
    assert not result.exit_ok
    assert "the check still fails after 1 attempt(s)" in str(result.error)


def test_a_name_that_is_not_one_directory_is_refused_before_anything_is_made(repo, tmp_path):
    """`repo_change.locate` checks the name itself: a new project and an artifact are named by it."""
    result, _ = _run(tmp_path / "run", target=str(repo), name="../escape")
    assert not result.exit_ok
    assert "artifact name must be one directory name" in str(result.error)
    assert not worktree.root().exists()


def test_with_its_worktree_off_it_writes_the_artifact_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path / "project"))
    mode = registry.resolve(REPO_ROOT, "fix_pack/make_pass")[1]()
    state = mode.state_dict()
    state["knobs"]["worktree"]["value"] = False
    state["knobs"]["name"]["value"] = "answer"
    mode.load_state_dict(state)
    model = FakeModel([render({"app.py": "def answer():\n    return 42\n"}), VERIFICATION_ANSWER])
    result = mode.run(tmp_path / "run", model=model, task={"check": CHECK})
    assert result.exit_ok, result.error
    assert result.facts["artifact"] == str((tmp_path / "project" / repo_change.ARTIFACTS / "answer").resolve())
    assert not worktree.root().exists()


def test_with_its_worktree_off_the_check_writes_no_guardedness_placeholder(tmp_path, monkeypatch):
    """`ops.check` passes on a worktree-off run without writing a test-guardedness.json
    stand-in: only a worktree run has a base to run the new tests on."""
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path / "project"))
    mode = registry.resolve(REPO_ROOT, "fix_pack/make_pass")[1]()
    state = mode.state_dict()
    state["knobs"]["worktree"]["value"] = False
    state["knobs"]["name"]["value"] = "answer"
    mode.load_state_dict(state)
    model = FakeModel([render({"app.py": "def answer():\n    return 42\n"}), VERIFICATION_ANSWER])
    result = mode.run(tmp_path / "run", model=model, task={"check": CHECK})
    assert result.exit_ok, result.error
    # The check ran and passed (the run succeeded); verify it left no guardedness placeholder.
    assert result.gate_verdicts.get("check") == "proceed", "the check ran and passed"
    assert not (tmp_path / "run" / "test-guardedness.json").exists(), \
        "test-guardedness.json should not be written on no-worktree runs"


VERIFY_FAIL = "BLOCKING: app.py:2: answer() is hard-coded, not computed\n\nVERDICT: FAIL"


def test_a_verifier_that_did_not_pass_makes_the_report_say_so(repo, tmp_path, capsys):
    """c1/c2_1129: the verifier named the defect and the run reported done. Still no
    builder round for it (#475), but the report says verified: false."""
    fix = _edit("app.py", "    return 41\n", "    return 42\n")
    mode = registry.resolve(REPO_ROOT, "fix_pack/make_pass")[1]()
    model = FakeModel([fix, VERIFY_FAIL])
    result = mode.run(tmp_path / "run", model=model, task={"check": CHECK, "target": str(repo)})

    assert result.exit_ok, result.error
    assert len(model.prompts) == 2, "no builder round for the verifier"
    payload = json.loads((tmp_path / "run" / "result.json").read_text())
    assert payload["verified"] is False
    assert len(payload["verification_unresolved"]) == 1
    assert "answer() is hard-coded" in payload["verification_unresolved"][0]
    unresolved = (tmp_path / "run" / "reviews" / "verification-unresolved.md").read_text()
    assert "answer() is hard-coded" in unresolved and "did not state" not in unresolved
    assert "not verified" in capsys.readouterr().err


def test_a_passing_verifier_leaves_the_report_clean(repo, tmp_path):
    fix = _edit("app.py", "    return 41\n", "    return 42\n")
    result, _model = _run(tmp_path / "run", fix, target=str(repo))
    assert result.exit_ok, result.error
    payload = json.loads((tmp_path / "run" / "result.json").read_text())
    assert "verified" not in payload and "verification_unresolved" not in payload


def test_a_later_clean_verification_clears_an_earlier_result(tmp_path):
    from refactory_dsh import verification

    class Ctx:
        workdir = tmp_path

        def path(self, name):
            return tmp_path / name

        def exists(self, name):
            return (tmp_path / name).exists()

        def read_text(self, name):
            return (tmp_path / name).read_text()

        def write_text(self, name, text):
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_text(text)

    ctx = Ctx()
    ctx.write_text(verification.VERIFICATION_RESULT_FILE, '{"verified": false, "unresolved": ["old"]}')
    ctx.write_text("reviews/verification-unresolved.md", "old\n")
    ctx.write_text("reviews/verification.md", "No blocking findings.\n\nVERDICT: PASS")

    assert verification.gate_verification_generic(ctx) == "proceed"
    assert not ctx.exists(verification.VERIFICATION_RESULT_FILE)
    assert not ctx.exists("reviews/verification-unresolved.md")


def test_design_fast_reports_are_not_marked_by_the_generic_gate(tmp_path):
    """design_fast writes verification-unresolved.md for its own never-blocking
    verifier; only the generic gate's result file marks a report unverified."""
    from refactory_dsh import repo_change

    class Ctx:
        def exists(self, name):
            return (tmp_path / name).exists()

        def read_json(self, name, default=None):
            return json.loads((tmp_path / name).read_text())

    (tmp_path / "reviews").mkdir()
    (tmp_path / "reviews" / "verification-unresolved.md").write_text("a follow-up\n")
    assert repo_change._verification_result(Ctx()) == {}


def test_only_a_failed_verification_result_marks_the_report(tmp_path):
    from refactory_dsh import repo_change, verification

    class Ctx:
        def exists(self, name):
            return (tmp_path / name).exists()

        def read_json(self, name, default=None):
            return json.loads((tmp_path / name).read_text())

    (tmp_path / "reviews").mkdir()
    (tmp_path / verification.VERIFICATION_RESULT_FILE).write_text('{"verified": true}')
    assert repo_change._verification_result(Ctx()) == {}
