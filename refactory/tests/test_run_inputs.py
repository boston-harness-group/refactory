"""A built mode's inputs are copied into its run before anything runs (`run_inputs`).

d1_m3_1130_0941 ran the person's reproducer on the person's own folder: its op had the
original path as well as the run's copy. Now a confined run copies each input its package
declares in ``INPUTS`` into ``<run>/inputs/`` and points the knob at the copy; a
repo_change ``target`` points at the run's snapshot or clone; the original is kept only for
delivery; and no fact names it (``target_snapshot_of`` is gone).
"""

from __future__ import annotations

import json
import stat
import uuid
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import registry, repo_change, run_confine, run_inputs, target_snapshot
from refactory_dsh.nn.edits import configure

ROOT = Path(__file__).resolve().parents[2]

_INIT = '''\
from refactory_dsh import nn
from .mode import Runner

PACKAGE = nn.Package(name="{name}", description="run a script on a folder", modes=(Runner,))
{inputs}
'''
#: d1's op: it runs the given script on the given folder, the knob's value.
_MODE = '''\
import subprocess, sys
from pathlib import Path
from refactory_dsh import nn


def check(ctx):
    folder = Path(str(ctx.knob("data_dir", "")))
    done = subprocess.run([sys.executable, str(ctx.knob("script", "")), str(folder)],
                          capture_output=True, text=True)
    if done.returncode:
        raise ValueError(done.stderr)
    ctx.write_json("seen.json", {{"data_dir": str(folder), "script": str(ctx.knob("script", ""))}})
    return {{}}


class Runner(nn.Mode):
    name = "runner"
    description = "run a script on a folder"

    @classmethod
    def declare(cls):
        return {{"data_dir": nn.Knob("", "str", description="folder"),
                "script": nn.Knob("", "str", description="script to run on it")}}

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("check", "op", call="refactory_packages.{name}.mode:check",
                          knobs=("data_dir", "script"), writes=("seen.json",)))
        return graph
'''
_WRITES = ('import pathlib, sys\n'
           '(pathlib.Path(sys.argv[1]) / "written.txt").write_text("the script wrote here\\n")\n')


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    monkeypatch.delenv(run_inputs.IN_PLACE, raising=False)
    return project


@pytest.fixture
def person(tmp_path) -> tuple[Path, Path]:
    folder = tmp_path / "persons" / "data"
    folder.mkdir(parents=True)
    (folder / "a.txt").write_text("a\n")
    script = tmp_path / "persons" / "check.py"
    script.write_text(_WRITES)
    return folder, script


def _built(project: Path, *, inputs: str = 'INPUTS = ("data_dir", "script")',
           origin: dict[str, Any] | None = None) -> Any:
    name = f"built_{uuid.uuid4().hex[:8]}"
    root = registry.workspace_root(project) / name
    root.mkdir(parents=True)
    (root / "__init__.py").write_text(_INIT.format(name=name, inputs=inputs))
    (root / "mode.py").write_text(_MODE.format(name=name))
    (root / registry.ORIGIN).write_text(json.dumps(origin or {"run_id": "r", "smoke": "passed", "confined": True}))
    return registry.resolve(project, f"{name}/runner")[1]()


def _with(mode: Any, **knobs: str) -> Any:
    state = mode.state_dict()
    for name, value in knobs.items():
        state = configure(state, name, value)
    mode.load_state_dict(state)
    return mode


def _listing(folder: Path) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def test_d1_the_op_gets_copies_and_the_persons_folder_is_untouched(project, person, tmp_path):
    folder, script = person
    before, script_before = _listing(folder), script.read_text()
    mode = _with(_built(project), data_dir=str(folder), script=str(script))
    run = tmp_path / "run"
    result = mode.run(run)
    assert result.exit_ok, result.error
    seen = json.loads((run / "seen.json").read_text())
    assert seen == {"data_dir": str(run / "inputs" / "data_dir"),
                    "script": str(run / "inputs" / "script" / "check.py")}
    assert (run / "inputs" / "data_dir" / "written.txt").is_file(), "the script wrote into the copy"
    assert _listing(folder) == before and script.read_text() == script_before
    record = (run / run_inputs.RECORD).read_text()
    # The inputs record (inputs.json) holds no original path; the originals are
    # kept in a separate file the fence denies reads to (inputs-originals.json).
    assert str(folder.resolve()) not in record and str(script.resolve()) not in record
    originals_file = run / run_inputs.ORIGINALS
    assert originals_file.is_file(), "per-run originals store must exist"
    non_originals = [p for p in run.rglob("*")
                     if p.is_file() and p != originals_file]
    assert not any(str(folder.resolve()) in path.read_text(errors="replace")
                   for path in non_originals)
    assert run_inputs.original(run, "data_dir") == str(folder.resolve())
    assert run_inputs.original(run / "passes" / "x", "script") == str(script.resolve())


def test_the_spine_lowers_the_copies(project, person, tmp_path, monkeypatch):
    from refactory_dsh import dsh_runtime

    folder, script = person
    mode = _with(_built(project), data_dir=str(folder), script=str(script))
    seen: list[dict[str, Any]] = []

    def stop(state, workdir, **kwargs):
        seen.append({name: entry["value"] for name, entry in state["knobs"].items()})
        raise RuntimeError("stopped before DSH")

    monkeypatch.setattr(dsh_runtime, "run_on_dsh", stop)
    run = tmp_path / "run"
    with pytest.raises(RuntimeError, match="stopped before DSH"):
        dsh_runtime.evaluate_on_dsh(mode, mode.state_dict(), run)
    assert seen[0]["data_dir"] == str(run.resolve() / "inputs" / "data_dir")
    assert seen[0]["script"] == str(run.resolve() / "inputs" / "script" / "check.py")


def test_a_redo_keeps_the_copies_it_made(project, person, tmp_path):
    folder, script = person
    mode = _with(_built(project), data_dir=str(folder), script=str(script))
    run = (tmp_path / "run").resolve()
    run_confine.mark_run(run, mode)
    first = run_inputs.rewrite(run, mode, mode.values())
    (Path(first["data_dir"]) / "work.txt").write_text("the run's own work\n")
    again = run_inputs.rewrite(run, mode, mode.values())
    assert again == first and (Path(again["data_dir"]) / "work.txt").is_file()


def test_a_hand_written_run_and_an_input_the_person_keeps_in_place_are_not_copied(
        project, person, tmp_path, monkeypatch, capsys):
    folder, script = person
    mode = _with(_built(project), data_dir=str(folder), script=str(script))
    values = mode.values()
    assert run_inputs.rewrite(tmp_path / "unconfined", mode, values) == values
    monkeypatch.setenv(run_inputs.IN_PLACE, "data_dir")
    run = (tmp_path / "run").resolve()
    run_confine.mark_run(run, mode)
    rewritten = run_inputs.rewrite(run, mode, values)
    assert rewritten["data_dir"] == str(folder) and rewritten["script"] != str(script)
    assert json.loads((run / run_inputs.RECORD).read_text())["data_dir"]["how"] == "in place"
    assert "used where it is" in capsys.readouterr().err


def test_a_package_built_before_inputs_runs_as_before_with_a_warning(project, person, tmp_path, capsys):
    folder, script = person
    mode = _with(_built(project, inputs=""), data_dir=str(folder), script=str(script))
    run = (tmp_path / "run").resolve()
    run_confine.mark_run(run, mode)
    assert run_inputs.rewrite(run, mode, mode.values()) == mode.values()
    assert f"declares no {run_inputs.NAME}" in capsys.readouterr().err


def test_a_large_input_is_copied_and_its_cost_said(project, person, tmp_path, monkeypatch, capsys):
    folder, script = person
    monkeypatch.setattr(run_inputs, "LARGE_FILES", 0)
    mode = _with(_built(project), data_dir=str(folder), script=str(script))
    run = (tmp_path / "run").resolve()
    run_confine.mark_run(run, mode)
    run_inputs.rewrite(run, mode, mode.values())
    err = capsys.readouterr().err
    assert "was copied into the run in" in err and f"{run_inputs.IN_PLACE}=data_dir" in err


def test_a_package_a_person_added_is_not_rewritten_and_an_earlier_creates_is(project, person, tmp_path):
    """A package added from outside (``trust: imported``, no ``confined`` mark) and
    promoted is the person's own: it is not confined and its inputs are not copied. One
    create built before 0.6.0 (``trust: generated``) is code a model wrote: confined, and
    its declared inputs are copied into the run like a package's built now.

    Mutation: ask only for the ``confined`` mark in is_built → the earlier create's
    package is handed the person's own folder."""
    folder, script = person
    mode = _with(_built(project, origin={"origin": "/elsewhere", "trust": "trusted"}),
                 data_dir=str(folder), script=str(script))
    run = (tmp_path / "run").resolve()
    assert not run_confine.mark_run(run, mode)
    values = mode.values()
    assert run_inputs.rewrite(run, mode, values) == values
    assert not (run / run_inputs.RECORD).exists()
    earlier = _with(_built(project, origin={"origin": "create-mode", "trust": "generated"}),
                    data_dir=str(folder), script=str(script))
    run = (tmp_path / "earlier").resolve()
    assert run_confine.mark_run(run, earlier)
    rewritten = run_inputs.rewrite(run, earlier, earlier.values())
    assert rewritten["data_dir"] != str(folder) and (run / run_inputs.RECORD).exists()


# ── an input given as text ────────────────────────────────────────────────────

def _start(runtime: str, mode: Any, run: Path, monkeypatch) -> dict[str, Any]:
    """The knob values a run starts with, on the walker (`Mode.run`'s own call,
    `run_confine.copy_inputs`) or on the spine (what `dsh_runtime.evaluate_on_dsh` lowers)."""
    if runtime == "walker":
        assert run_confine.mark_run(run, mode)
        return run_confine.copy_inputs(run, mode, mode.values())
    from refactory_dsh import dsh_runtime

    seen: list[dict[str, Any]] = []

    def stop(state, workdir, **kwargs):
        seen.append({name: entry["value"] for name, entry in state["knobs"].items()})
        raise RuntimeError("stopped before DSH")

    monkeypatch.setattr(dsh_runtime, "run_on_dsh", stop)
    try:
        dsh_runtime.evaluate_on_dsh(mode, mode.state_dict(), run)
    except RuntimeError as error:
        if "stopped before DSH" not in str(error):
            raise
    return seen[0]


RUNTIMES = pytest.mark.parametrize("runtime", ["walker", "spine"])
#: Text no path lookup can take: one part longer than a file name may be; lines of short
#: parts, longer together than a path may be; a null byte; and a leading ``~name`` for a
#: user no machine has.
TEXTS = {"long": "Summarise the notes below in three lines. " * 8,
         "lines": "see notes/2024 and drafts/a, then\n" * 150,
         "null byte": "first part\0second part",
         "unknown user": "~no-such-user-0b7e/ is how the note begins"}


@RUNTIMES
@pytest.mark.parametrize("kind", sorted(TEXTS))
def test_an_input_given_as_text_is_left_as_it_is_and_a_path_beside_it_is_copied(
        project, person, tmp_path, monkeypatch, runtime, kind):
    """An ``INPUTS`` knob may hold the input itself, not a path to it. The run start
    looked every value up as a path and stopped on text a lookup cannot take
    (``OSError: [Errno 36] File name too long`` on 300 characters).

    Mutation: look the value up without the text rule (`run_inputs._named`) → each kind
    raises here."""
    folder, _script = person
    text = TEXTS[kind]
    assert len(text) > (4096 if kind == "lines" else 300 if kind == "long" else 0)
    mode = _with(_built(project), data_dir=str(folder), script=text)
    run = (tmp_path / "run").resolve()
    values = _start(runtime, mode, run, monkeypatch)
    assert values["script"] == text
    assert values["data_dir"] == str(run / "inputs" / "data_dir")
    assert (run / "inputs" / "data_dir" / "a.txt").read_text() == "a\n"
    record = json.loads((run / run_inputs.RECORD).read_text())
    assert sorted(record) == ["data_dir"] and record["data_dir"]["how"] == "copied"
    assert run_inputs.original(run, "script") is None
    assert not (run / "inputs" / "script").exists()


def _locked(tmp_path: Path) -> tuple[str, type | tuple[type, ...], Path | None]:
    """A file in a folder the run may not look into (``EACCES``)."""
    import os

    if os.geteuid() == 0:
        pytest.skip("root may look into any folder")
    locked = tmp_path / "persons" / "locked"
    locked.mkdir()
    (locked / "check.py").write_text(_WRITES)
    locked.chmod(0)
    return str(locked / "check.py"), PermissionError, locked


def _loop(tmp_path: Path) -> tuple[str, type | tuple[type, ...], Path | None]:
    """A link that leads back to itself: ``ELOOP``, which pathlib reports as a
    RuntimeError on some Pythons."""
    first, second = tmp_path / "persons" / "first", tmp_path / "persons" / "second"
    first.symlink_to(second)
    second.symlink_to(first)
    return str(first), (OSError, RuntimeError), None


def _too_long_a_path(tmp_path: Path) -> tuple[str, type | tuple[type, ...], Path | None]:
    """Longer than a path may be, in parts a path could have, on one line: it may be a
    real file too deep to look at, so it is not text."""
    return str(tmp_path / "persons" / "/".join(["d" * 200] * 22) / "check.py"), OSError, None


def _real_path_with_a_null_byte(tmp_path: Path) -> tuple[str, type | tuple[type, ...], Path | None]:
    """The person's script, a null byte in its path: the file is there without it."""
    script = str(tmp_path / "persons" / "check.py")
    return script[:-3] + "\0" + script[-3:], ValueError, None


@RUNTIMES
@pytest.mark.parametrize("given", [_locked, _loop, _too_long_a_path, _real_path_with_a_null_byte],
                         ids=["no access", "a symlink loop", "too long a path",
                              "a null byte in a real path"])
def test_a_path_the_run_cannot_look_at_still_stops_the_run(
        project, person, tmp_path, monkeypatch, runtime, given):
    """Only text is left alone. A value that may name the person's file, which the run
    cannot look at, is not text: read as text, the mode would be handed the person's own
    path, uncopied. The run stops there instead, on any Python.

    Mutations: read every OSError as "text" in `run_inputs._named`, or take
    PermissionError as "nothing there" (what ``Path.exists`` does on newer Pythons) → no
    error for "no access"; take every ENAMETOOLONG as text → none for "too long a path"."""
    folder, _script = person
    value, error, locked = given(tmp_path)
    try:
        mode = _with(_built(project), data_dir=str(folder), script=value)
        run = (tmp_path / "run").resolve()
        with pytest.raises(error) as raised:
            _start(runtime, mode, run, monkeypatch)
        assert "stopped before DSH" not in str(raised.value)
    finally:
        if locked is not None:
            locked.chmod(0o755)


@RUNTIMES
def test_a_folder_really_named_like_an_unknown_users_home_is_copied(
        project, tmp_path, monkeypatch, runtime):
    """``~name`` with no such user is taken as written, not as text: a folder of the
    project that is called that is the person's input, and the run gets a copy.

    Mutation: read the failed home lookup as "text" → the knob keeps the person's path."""
    folder = project / "~no-such-user-0b7e"
    folder.mkdir()
    (folder / "a.txt").write_text("a\n")
    mode = _with(_built(project), data_dir="~no-such-user-0b7e", script="")
    run = (tmp_path / "run").resolve()
    values = _start(runtime, mode, run, monkeypatch)
    assert values["data_dir"] == str(run / "inputs" / "data_dir")
    assert (run / "inputs" / "data_dir" / "a.txt").read_text() == "a\n"
    assert run_inputs.original(run, "data_dir") == str(folder.resolve())


def test_only_what_cannot_be_a_path_is_read_as_text(tmp_path, monkeypatch):
    """`run_inputs._named`: a missing path and each kind of text name nothing; any other
    failure to look at the path is raised, whatever it is."""
    import errno
    import os

    (tmp_path / "there.txt").write_text("x\n")
    assert run_inputs._named("there.txt", tmp_path) == tmp_path.resolve() / "there.txt"
    assert run_inputs._named("missing.txt", tmp_path) is None
    assert run_inputs._named("there.txt/inside", tmp_path) is None          # ENOTDIR
    for text in TEXTS.values():
        assert run_inputs._named(text, tmp_path) is None
    with pytest.raises(ValueError):
        run_inputs._named("there\0.txt", tmp_path)
    real_stat = os.stat

    def fails(error: OSError):
        def stat(path, *args, **kwargs):
            if str(path).endswith("there.txt"):
                raise error
            return real_stat(path, *args, **kwargs)
        return stat

    for code in (errno.EIO, errno.EACCES, errno.ELOOP, errno.ENAMETOOLONG):
        with monkeypatch.context() as patch, pytest.raises((OSError, RuntimeError)):
            patch.setattr(os, "stat", fails(OSError(code, os.strerror(code))))
            run_inputs._named("there.txt", tmp_path)


# ── a repo_change target ──────────────────────────────────────────────────────

_FIX_INIT = '''\
from refactory_dsh.nn import Package
from .mode import Built

PACKAGE = Package(name="{name}", description="a built fix", modes=(Built,),
                  ops=("refactory_packages.fix_pack.ops", "refactory_dsh.repo_change"))
INPUTS = ("target",)
'''
_FIX_MODE = '''\
from refactory_packages.fix_pack.mode import MakePass


class Built(MakePass):
    pass
'''


def test_a_repo_change_target_points_at_the_runs_snapshot_and_delivery_names_the_original(
        project, tmp_path):
    from tests_support import FakeModel
    from test_target_snapshot import CHECK

    fix = (f"===EDIT: app.py===\n{repo_change.SEARCH}\n    return 41\n{repo_change.DIVIDER}\n"
           f"    return 42\n{repo_change.REPLACE}\n")

    folder = tmp_path / "persons" / "folder"
    folder.mkdir(parents=True)
    (folder / "app.py").write_text("def answer():\n    return 41\n")
    for path in (folder / "app.py", folder):
        path.chmod(path.stat().st_mode & ~0o222)
    name = f"fixbuilt_{uuid.uuid4().hex[:8]}"
    root = registry.workspace_root(project) / name
    root.mkdir(parents=True)
    (root / "__init__.py").write_text(_FIX_INIT.format(name=name))
    (root / "mode.py").write_text(_FIX_MODE)
    (root / registry.ORIGIN).write_text('{"run_id": "r", "confined": true}')
    mode = _with(registry.resolve(project, f"{name}/make_pass")[1](), target=str(folder))
    model = FakeModel([fix])
    run = (tmp_path / "run").resolve()
    try:
        result = mode.run(run, model=model, task={"check": CHECK})
        assert result.exit_ok, result.error
        snapshot = run / target_snapshot.SNAPSHOTS / "folder"
        assert result.facts["target"] == str(snapshot) and "target_snapshot_of" not in result.facts
        assert json.loads((run / run_inputs.RECORD).read_text())["target"] == {
            "copy": str(snapshot), "how": "repo_change"}
        assert run_inputs.original(run, "target") == str(folder.resolve())
        assert not any(str(folder.resolve()) in prompt for prompt in model.prompts)
        payload = json.loads((run / "result.json").read_text())
        assert str(folder.resolve()) in payload["apply"], "delivery names the person's folder"
        assert (folder / "app.py").read_text() == "def answer():\n    return 41\n"
        assert not (run / run_inputs.FOLDER).exists(), "the target is not copied twice"
    finally:
        for path in (folder, folder / "app.py"):
            path.chmod(path.stat().st_mode | stat.S_IWUSR)


def test_repo_change_target_knob_is_not_rewritten_to_future_clone_path(project, tmp_path):
    """Bug 1: copy_inputs must NOT rewrite the target knob to the future clone path.
    The clone/snapshot does not exist yet when copy_inputs runs; rewriting the knob
    would make _open_worktree see a non-existent path in a confined run where the
    originals store is unreachable."""
    folder = tmp_path / "persons" / "repo"
    folder.mkdir(parents=True)
    (folder / "main.py").write_text("x = 1\n")
    name = f"fixrc_{uuid.uuid4().hex[:8]}"
    root = registry.workspace_root(project) / name
    root.mkdir(parents=True)
    (root / "__init__.py").write_text(_FIX_INIT.format(name=name))
    (root / "mode.py").write_text(_FIX_MODE)
    (root / registry.ORIGIN).write_text('{"run_id": "r", "confined": true}')
    mode = _with(registry.resolve(project, f"{name}/make_pass")[1](), target=str(folder))
    run = (tmp_path / "run").resolve()
    run_confine.mark_run(run, mode)
    rewritten = run_inputs.rewrite(run, mode, mode.values())
    clone_path = run / target_snapshot.SNAPSHOTS / "repo"
    assert not clone_path.exists(), "the clone must not exist yet"
    assert rewritten["target"] != str(clone_path), \
        "the target knob must NOT be rewritten to the future clone path"
    assert rewritten["target"] == str(folder), \
        "the target knob should keep the original value"
    record = json.loads((run / run_inputs.RECORD).read_text())
    assert record["target"]["how"] == "repo_change"
    assert record["target"]["copy"] == str(clone_path)
    assert run_inputs.original(run, "target") == str(folder.resolve())


def test_repo_change_target_redo_does_not_rewrite_knob(project, tmp_path):
    """Bug 1 redo path: a redo of a repo_change run must also not rewrite the target
    knob. The clone may or may not exist; the knob stays at the original."""
    folder = tmp_path / "persons" / "repo"
    folder.mkdir(parents=True)
    (folder / "main.py").write_text("x = 1\n")
    name = f"fixrd_{uuid.uuid4().hex[:8]}"
    root = registry.workspace_root(project) / name
    root.mkdir(parents=True)
    (root / "__init__.py").write_text(_FIX_INIT.format(name=name))
    (root / "mode.py").write_text(_FIX_MODE)
    (root / registry.ORIGIN).write_text('{"run_id": "r", "confined": true}')
    mode = _with(registry.resolve(project, f"{name}/make_pass")[1](), target=str(folder))
    run = (tmp_path / "run").resolve()
    run_confine.mark_run(run, mode)
    first = run_inputs.rewrite(run, mode, mode.values())
    assert first["target"] == str(folder)
    again = run_inputs.rewrite(run, mode, mode.values())
    assert again["target"] == str(folder), "redo must not rewrite the target knob either"



# ── what a package declares ───────────────────────────────────────────────────

@pytest.mark.parametrize("text, required, expected", [
    ('INPUTS = ("data_dir",)', True, []),
    ("INPUTS = ()", True, ["leaves out data_dir"]),
    ("", True, ["declares no INPUTS"]),
    ("", False, []),
    ('INPUTS = ("data_dir", "nope")', True, ["names nope, which no mode declares"]),
    ('INPUTS = ("script",)', True, ["leaves out data_dir"]),
    ("INPUTS = [1]", True, ["must be a tuple of knob names"]),
    ("INPUTS = make()", True, ["must be a literal tuple"])])
def test_the_structure_check_holds_a_new_package_to_its_inputs(tmp_path, text, required, expected):
    (tmp_path / "__init__.py").write_text(f"PACKAGE = None\n{text}\n")
    found = run_inputs.problems(tmp_path, modes={"p/runner": ["data_dir", "script"]},
                                requires_input=("data_dir",), required=required)
    assert len(found) == len(expected) and all(e in f for e, f in zip(expected, found)), found


def test_check_package_refuses_a_new_package_without_inputs(tmp_path, monkeypatch):
    from refactory_dsh import create_ops

    project = tmp_path / "project"
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    name = f"chk_{uuid.uuid4().hex[:8]}"
    root = registry.workspace_root(project) / name
    root.mkdir(parents=True)
    (root / "__init__.py").write_text(_INIT.format(name=name, inputs=""))
    (root / "mode.py").write_text(_MODE.format(name=name))
    (root / "README.md").write_text("# x\n")
    found = create_ops.check_package(name, project_override=project, is_new=True)
    assert any("declares no INPUTS" in problem for problem in found), found


def test_a_persons_run_on_the_spine_lowers_the_copies(project, person, tmp_path):
    from refactory_dsh import interactive

    folder, script = person
    mode = _built(project)
    identifier = f"{mode.__module__.split('.')[1]}/runner"
    run = (tmp_path / "run").resolve()
    name, graphs = interactive.prepare(identifier, workdir=run, project=project,
                                       knobs=[f"data_dir={folder}", f"script={script}"])
    record = json.loads((run / run_inputs.RECORD).read_text())
    assert record["data_dir"]["copy"] == str(run / "inputs" / "data_dir")
    lowered = (graphs / f"{name}.graph.json").read_text()
    assert str(run / "inputs" / "data_dir") in lowered and str(folder) not in lowered
