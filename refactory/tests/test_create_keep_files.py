"""An edit keeps every file of the package it revises that its answer leaves alone.

`materialise` used to clear the staged package and write only the emitted files, and
`register` then swapped that in whole: an edit that rewrote `ops.py` deleted the
package's README, its data and anything else that is not Python. Since create moved onto
design's build loop, an edit's run has its own scratch repository whose base commit is
the package it revises (`package_delivery.open_repo`): each attempt is a commit on top,
so a file the builder leaves alone is kept, a `===DELETE: <path>===` block (or a builder
deleting the file in its workspace) removes one, and the reviewed commit is what is
installed (`package_delivery.install_package`). A create (an empty base) holds what it
wrote.

Each test drives the production steps on a real package in a project of its own:
`prepare_create` -> `repo_change.materialise` (as the build loop's materialise applies an
emission) -> `install_package`, with the registry reading the result in the sandbox.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import create_ops, nn, package_delivery, registry, repo_change
from refactory_dsh.create_ops import parse_emission, parse_files, prepare_create
from tests_support import good_files, render

NAME = "keep_files_pkg"

README = "# keep_files_pkg\n\nCounts to a target. Thresholds live in `data/plate.csv`.\n"
PLATE = "well,value\nA1,0.25\nA2,0.75\n"
NOTES = "kept beside the code; not Python\n"


class Ctx:
    """The parts of a run context these steps use, writing into the run directory."""

    def __init__(self, workdir: Path, facts: dict[str, Any] | None = None):
        self.workdir = workdir
        self.facts: dict[str, Any] = dict(facts or {})
        self.knobs: dict[str, Any] = {}
        self.task: dict[str, Any] = {}
        self.model = None
        self.budget = None

    def knob(self, name: str, default: Any = None) -> Any:
        return self.knobs.get(name, default)

    def read_text(self, name: str) -> str:
        return (self.workdir / name).read_text()

    def write_text(self, name: str, content: str) -> None:
        path = self.workdir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    def read_json(self, name: str, default: Any = None) -> Any:
        path = self.workdir / name
        return json.loads(path.read_text()) if path.exists() else default

    def write_json(self, name: str, payload: Any) -> None:
        self.write_text(name, json.dumps(payload, indent=2, default=str))

    def set_fact(self, name: str, value: Any) -> None:
        self.facts[name] = value

    def exists(self, name: str) -> bool:
        return (self.workdir / name).exists()


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    return project


def _prepared(revision_of: str):
    return lambda ctx: {"name": NAME, "brief": "revise the counter", "revision_of": revision_of}


def _install_source(project: Path) -> Path:
    """The package an edit starts from: working code, a README, data and a text file."""
    root = registry.workspace_root(project) / NAME
    for relative, content in {**good_files(NAME), "README.md": README,
                              "data/plate.csv": PLATE, "notes.txt": NOTES}.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(content)
    return root


def _start(tmp_path: Path, monkeypatch, *, edit: bool = True) -> nn.RunContext:
    monkeypatch.setattr(create_ops, "prepare", _prepared(f"{NAME}/counter" if edit else ""))
    ctx = nn.RunContext(tmp_path / "run", knobs={"refusal_attempts": 3})
    ctx.facts.update(prepare_create(ctx))
    return ctx


def _emit(ctx: nn.RunContext, answer: str) -> dict[str, Any]:
    """The builder's answer applied as the build loop's materialise applies it: a commit."""
    ctx.write_text("emit.txt", answer)
    produced = repo_change.materialise(ctx)
    ctx.facts.update(produced)
    return produced


def _tree(ctx: nn.RunContext, rev: str = "") -> list[str]:
    """The files of ``rev`` (by default the run's branch, its last attempt) in the run's
    scratch repository, which keeps them after the install removes the worktree."""
    repo = ctx.facts["target"]
    return sorted(subprocess.run(["git", "-C", repo, "ls-tree", "-r", "--name-only",
                                  rev or ctx.facts["branch"]],
                                 capture_output=True, text=True, check=True).stdout.split())


def _install(ctx: nn.RunContext) -> Path:
    produced = package_delivery.install_package(ctx)
    assert produced["install_result"] == "installed", produced
    ctx.facts.update(produced)
    return Path(produced["package_path"])


NEW_OPS = good_files(NAME)["ops.py"].replace(
    '"""Operations for the counter mode."""', '"""Operations for the counter mode, revised."""'
)
SOURCE_FILES = sorted([*good_files(NAME), "data/plate.csv", "notes.txt"])


def test_an_edit_that_emits_only_ops_keeps_the_readme_and_the_data(tmp_path, project, monkeypatch):
    _install_source(project)
    ctx = _start(tmp_path, monkeypatch)
    assert _tree(ctx, ctx.facts["base"]) == SOURCE_FILES, "the base is the source package"
    produced = _emit(ctx, render({"ops.py": NEW_OPS}))
    assert produced["files"] == ["ops.py"]
    shared = _install(ctx)

    assert shared == registry.workspace_root(project) / NAME
    # The run's worktree is gone once the package is installed; its branch stays.
    assert not Path(ctx.facts["worktree"]).exists()
    assert "ops.py" in _tree(ctx)
    assert (shared / "README.md").read_text() == README, "the edit deleted the README"
    assert (shared / "data" / "plate.csv").read_text() == PLATE, "the edit deleted the data"
    assert (shared / "notes.txt").read_text() == NOTES
    assert (shared / "mode.py").read_text() == good_files(NAME)["mode.py"]
    assert (shared / "ops.py").read_text() == NEW_OPS
    # The change is the one file, in the diff the reviewers read.
    diff = ctx.read_text("changes.diff")
    assert "ops.py" in diff and "README.md" not in diff and "plate.csv" not in diff


def test_an_explicit_delete_removes_its_file_and_keeps_the_rest(tmp_path, project, monkeypatch):
    _install_source(project)
    ctx = _start(tmp_path, monkeypatch)
    _emit(ctx, render({"ops.py": NEW_OPS}) + "===DELETE: data/plate.csv===\n")
    shared = _install(ctx)

    assert not (shared / "data" / "plate.csv").exists(), "the deletion did not happen"
    assert (shared / "README.md").read_text() == README
    assert (shared / "notes.txt").read_text() == NOTES
    assert "data/plate.csv" not in _tree(ctx)


def test_a_second_attempt_builds_on_the_first_from_the_same_base(tmp_path, project, monkeypatch):
    """Each attempt is a commit on the last, as design's are: a fix-up changes what the
    first attempt left, and the base -- the source package -- stays where it was."""
    _install_source(project)
    ctx = _start(tmp_path, monkeypatch)
    base = ctx.facts["base"]
    _emit(ctx, render({"ops.py": NEW_OPS, "extra.py": "X = 1\n"}) + "===DELETE: notes.txt===\n")
    assert "extra.py" in _tree(ctx) and "notes.txt" not in _tree(ctx)

    _emit(ctx, render({"notes.txt": NOTES}) + "===DELETE: extra.py===\n")
    assert _tree(ctx) == SOURCE_FILES
    assert ctx.facts["base"] == base and _tree(ctx, base) == SOURCE_FILES


def test_a_create_holds_only_what_it_wrote(tmp_path, project, monkeypatch):
    ctx = _start(tmp_path, monkeypatch, edit=False)
    assert _tree(ctx, ctx.facts["base"]) == [], "a create starts from an empty commit"
    _emit(ctx, render(good_files(NAME)))
    assert _tree(ctx) == sorted(good_files(NAME))
    shared = _install(ctx)
    assert sorted(p.name for p in shared.iterdir() if p.name != "__pycache__") == [
        ".origin.json", "README.md", "__init__.py", "adversarial_samples.json", "mode.py",
        "ops.py"]


def test_a_deletion_of_a_file_the_package_lacks_goes_back_to_emit(tmp_path, project, monkeypatch):
    _install_source(project)
    ctx = _start(tmp_path, monkeypatch)
    produced = _emit(ctx, render({"ops.py": NEW_OPS}) + "===DELETE: data/missing.csv===\n")
    assert "data/missing.csv" in produced["emission_refused"]
    # Nothing was applied: the run is still at its base, the source.
    assert _tree(ctx) == SOURCE_FILES
    found = Path(ctx.facts["worktree"])
    assert (found / "ops.py").read_text() == good_files(NAME)["ops.py"]


def test_the_report_says_when_the_package_has_no_readme(tmp_path, project):
    """C13: every package is meant to carry a README. The run's report says when the
    package it leaves has none, and writes none itself."""
    root = _install_source(project)
    ctx = nn.RunContext(tmp_path / "run", facts={"name": NAME, "package_path": str(root)})
    assert create_ops._readme_report(ctx) == {"readme": "README.md"}
    (root / "README.md").unlink()
    reported = create_ops._readme_report(ctx)
    assert reported["readme"] is None
    assert "has no README" in reported["warnings"][0]
    assert not (root / "README.md").exists(), "the report must not fabricate a README"


# ── the emission format ───────────────────────────────────────────────────


def test_parse_emission_reads_files_and_deletions():
    files, deletes = parse_emission(
        "===FILE: ops.py===\nx = 1\n===DELETE: data/a.csv===\n===DELETE: b.txt===\n"
    )
    assert files == {"ops.py": "x = 1\n"}
    assert deletes == ["data/a.csv", "b.txt"]
    assert parse_files("===FILE: ops.py===\nx = 1\n===DELETE: b.txt===\n") == {"ops.py": "x = 1\n"}


@pytest.mark.parametrize("answer, said", [
    ("===DELETE: a.py===\nsome text\n", "has text after it"),
    ("===FILE: a.py===\nx = 1\n===DELETE: a.py===\n", "both writes and deletes"),
    ("===DELETE: `a.py`===\n", "malformed emission header"),
])
def test_parse_emission_refuses_a_malformed_deletion(answer, said):
    with pytest.raises(ValueError, match=said):
        parse_emission(answer)


def test_a_second_prepare_keeps_the_base_it_started_from(tmp_path, project, monkeypatch):
    """A run that prepares again (a redo of its first step) keeps its scratch repository
    and the base it pinned: the package it revises, as it was when the run started."""
    shared = _install_source(project)
    ctx = _start(tmp_path, monkeypatch)
    base = ctx.facts["base"]
    (shared / "notes.txt").unlink()
    ctx.facts.update(prepare_create(ctx))
    assert ctx.facts["base"] == base and "notes.txt" in _tree(ctx, base)
    _emit(ctx, render({"ops.py": NEW_OPS}))
    assert "notes.txt" in _tree(ctx) and "README.md" in _tree(ctx)


def test_links_out_of_the_package_are_dropped_and_links_inside_stay_links(tmp_path, project,
                                                                           capsys, monkeypatch):
    """A symlink is never copied as the file it points at. One that leaves the package
    (absolute or escaping) is dropped from the base, as it was when an edit kept only what
    it wrote; one inside the package stays the same link through the run and the install."""
    import os

    shared = _install_source(project)
    outside = tmp_path / "secret.txt"
    outside.write_text("not part of the package\n")
    os.symlink(outside, shared / "absolute_out.txt")
    os.symlink(os.path.relpath(outside, shared / "data"), shared / "data" / "escaping.txt")
    os.symlink("plate.csv", shared / "data" / "latest.csv")
    ctx = _start(tmp_path, monkeypatch)
    warned = capsys.readouterr().err
    assert "absolute_out.txt" not in _tree(ctx) and "data/escaping.txt" not in _tree(ctx)
    _emit(ctx, render({"ops.py": NEW_OPS}))
    installed = _install(ctx)

    # Each dropped link is said: a run warning naming it, and the report's warnings.
    assert ctx.read_json("brief.json")["dropped_links"] == ["absolute_out.txt",
                                                           "data/escaping.txt"]
    for link in ("absolute_out.txt", "data/escaping.txt"):
        assert f"run warning: the symlink {link!r}" in capsys.readouterr().err + warned
    report = create_ops.result_payload(ctx, {}, package_dir=str(installed))
    assert [w for w in report["warnings"] if "symlink" in w] == [
        create_ops._dropped_link_warning(NAME, "absolute_out.txt"),
        create_ops._dropped_link_warning(NAME, "data/escaping.txt")]

    assert "data/latest.csv" in _tree(ctx)
    for root in (installed,):
        assert not os.path.lexists(root / "absolute_out.txt"), "a link out was copied"
        assert not os.path.lexists(root / "data" / "escaping.txt"), "a link out was copied"
        assert (root / "data" / "latest.csv").is_symlink()
        assert os.readlink(root / "data" / "latest.csv") == "plate.csv"
        assert (root / "data" / "latest.csv").read_text() == PLATE


def test_a_write_in_place_clears_what_an_earlier_answer_left(tmp_path, project):
    """Without `prepare_create` there is no source package: the directory holds what the
    answer writes, and a file an earlier answer left there is gone."""
    root = registry.workspace_root(project) / NAME
    root.mkdir(parents=True)
    (root / "stale.py").write_text("LEFT = True\n")
    ctx = Ctx(tmp_path / "run", {"name": NAME})
    ctx.workdir.mkdir()
    ctx.write_text("emit.txt", render(good_files(NAME)))
    produced = create_ops.materialise(ctx)
    assert Path(produced["package_path"]) == root
    assert not (root / "stale.py").exists(), "an earlier answer's file survived"
    assert (root / "ops.py").read_text() == good_files(NAME)["ops.py"]
    assert ctx.read_json("staging/manifest.json")["kept"] == []


def test_a_failing_read_back_leaves_the_worktree(tmp_path, project, monkeypatch):
    """Review round 2: the worktree is released only once the registry reads the installed
    package back, so a read-back that fails leaves the reviewed commit where a retry of the
    install finds it."""
    from refactory_dsh import sandbox

    ctx = _start(tmp_path, monkeypatch, edit=False)
    _emit(ctx, render(good_files(NAME)))
    monkeypatch.setattr(sandbox, "describe_package", lambda name, **kw: sandbox.SandboxResult(
        ok=False, returncode=1, stderr="it does not import"))
    with pytest.raises(ValueError, match="installed but not readable"):
        package_delivery.install_package(ctx)
    assert Path(ctx.facts["worktree"]).is_dir()
