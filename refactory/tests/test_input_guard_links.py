"""C18 input protection: links, unreadable inputs, the run folder, and path words."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from refactory_dsh import create_ops, input_guard, registry, sandbox
from refactory_dsh.run import BuildLoopStop


def _inp(path: Path) -> input_guard.DeclaredInput:
    return input_guard.DeclaredInput(kind="knob", name="input_path", path=path.resolve())


def test_dangling_link_and_link_loop_are_hashed_and_copied(tmp_path):
    data = tmp_path / "data"
    (data / "d").mkdir(parents=True)
    (data / "file.txt").write_text("original")
    os.symlink(tmp_path / "nowhere", data / "stale-link")
    os.symlink(data, data / "d" / "loop")  # a link back into its own ancestor
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    hashes = input_guard.baseline(run_dir, [_inp(data)])
    assert str(data / "file.txt") in hashes
    assert hashes[str(data / "stale-link")] == "symlink:" + str(tmp_path / "nowhere")
    assert not any("/loop/" in key for key in hashes), "a link loop is walked once"

    knobs, _ = input_guard.copy([_inp(data)], tmp_path / "copies", run_dir=run_dir)
    copied = Path(knobs["input_path"])
    assert (copied / "file.txt").read_text() == "original"
    assert not (copied / "stale-link").exists() and not (copied / "stale-link").is_symlink()
    assert not (copied / "d" / "loop").exists()
    input_guard.check(run_dir)  # nothing changed


def test_retargeting_a_dangling_link_counts_as_a_change(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    os.symlink(tmp_path / "nowhere", data / "stale-link")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    input_guard.baseline(run_dir, [_inp(data)])
    (data / "stale-link").unlink()
    os.symlink(tmp_path / "elsewhere", data / "stale-link")
    with pytest.raises(input_guard.InputChanged) as exc:
        input_guard.check(run_dir)
    assert any("stale-link" in change for change in exc.value.changes)


def test_files_in_the_run_folder_inside_the_input_are_not_changes(tmp_path):
    """Input '.' holds the run folder, here not under '.factory': the run's own writes
    must never count as a change to the person's input."""
    project = tmp_path / "proj"
    project.mkdir()
    (project / "file.txt").write_text("original")
    run_dir = project / "runs" / "r1"
    run_dir.mkdir(parents=True)
    input_guard.baseline(run_dir, [_inp(project)])
    (run_dir / "smoke.json").write_text("{}")
    (run_dir / "nested").mkdir()
    (run_dir / "nested" / "out.txt").write_text("x")
    input_guard.check(run_dir)


def _smoke(tmp_path, monkeypatch, data_dir: Path, project: Path):
    """The smoke as the package check runs it (`package_check.check`): `create_ops.smoke`
    as a node, its failure judged by `create_ops.smoke_failure` -- a halt stops the build,
    anything else goes back to the builder (recorded in ``repaired``)."""
    from refactory_dsh import authoring_evidence as evidence, empty_input as _ei, lowering, nn
    from refactory_dsh.run import run_node
    from refactory_dsh.sandbox import SandboxResult
    from test_sandbox import NAME, _stage
    from tests_support import good_files, smoke_state

    _stage(project, good_files(NAME))
    workdir = tmp_path / "run"
    (workdir / ".refactory").mkdir(parents=True)
    lowering.write_declarations(smoke_state(), workdir)
    package = registry.workspace_root(project) / NAME
    (workdir / "facts.json").write_text(json.dumps(
        {"name": NAME, "revision_of": "", "package_path": str(package)}))
    (workdir / "brief.json").write_text(json.dumps({"requires_input": ["input_path"]}))
    calls: list[int] = []
    monkeypatch.setattr(sandbox, "smoke", lambda *a, **k: calls.append(1) or SandboxResult(
        ok=True, payload={"score": None, "iterations": 1}))
    monkeypatch.setattr(sandbox, "describe_package", lambda name, **kw: SandboxResult(
        ok=True, payload={"ids": [f"{name}/mode"], "describe": {}}))
    monkeypatch.setattr(_ei, "describe", lambda *a, **kw: {"values": {"input_path": str(data_dir)}})
    monkeypatch.setattr(create_ops, "project_for_nodes", lambda: project)
    monkeypatch.setattr(create_ops, "_model_context", lambda ctx: {})
    monkeypatch.setattr(create_ops, "_agent_nodes", lambda name: [])
    monkeypatch.setattr(evidence, "record", lambda *a, **k: {})
    monkeypatch.setenv(lowering.KNOBS_ENV, json.dumps(
        {"smoke_items": 1, "sample_knobs": json.dumps([f"input_path={data_dir}"])}))
    repaired: list[list[str]] = []
    monkeypatch.chdir(workdir)

    def run():
        try:
            run_node("refactory_dsh.create_ops:smoke", workdir=workdir, node_id="smoke")
        except BuildLoopStop:
            raise
        except Exception as exc:  # noqa: BLE001 - judged as the package check judges it
            ctx = nn.RunContext(workdir, facts=json.loads((workdir / "facts.json").read_text()),
                                enforce_writes=False)
            action, detail = create_ops.smoke_failure(ctx, exc)
            if action == "halt":
                raise BuildLoopStop(detail) from exc
            repaired.append([detail])

    return run, calls, repaired


@pytest.mark.parametrize("dirname", ["data", "credentials"])
def test_the_smoke_runs_with_a_dangling_link_in_the_input(tmp_path, monkeypatch, dirname):
    project = tmp_path / "proj"
    data_dir = project / dirname
    data_dir.mkdir(parents=True)
    (data_dir / "file.txt").write_text("original")
    os.symlink(project / "nowhere", data_dir / "stale-link")
    run, calls, repaired = _smoke(tmp_path, monkeypatch, data_dir, project)
    run()
    assert calls, "the smoke must run on the copies"
    assert not any("stale-link" in r for reasons in repaired for r in reasons)


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads any file")
def test_an_unreadable_input_stops_the_smoke_plainly_never_word_scanned(tmp_path, monkeypatch):
    """A copy failure is the person's input, not the mode's code: stop with a plain
    message, never repair, and never classify the path words ('credentials')."""
    project = tmp_path / "proj"
    data_dir = project / "credentials"
    data_dir.mkdir(parents=True)
    secret = data_dir / "keys.json"
    secret.write_text("{}")
    secret.chmod(0)
    try:
        run, calls, repaired = _smoke(tmp_path, monkeypatch, data_dir, project)
        with pytest.raises(BuildLoopStop) as exc:
            run()
    finally:
        secret.chmod(0o600)
    text = str(exc.value)
    assert type(exc.value) is BuildLoopStop
    assert "could not copy your input" in text
    assert "code repair was not attempted" in text
    assert "validation unavailable" not in text
    assert not calls and not repaired

# ── keep going after damage: content against the original, only new writes blamed ──

def _rewrite_later(path: Path, text: str) -> None:
    before = path.stat().st_mtime_ns if path.exists() else 0
    path.write_text(text)
    os.utime(path, ns=(before + 10**9, before + 10**9))


def _guarded(tmp_path: Path) -> tuple[Path, Path, list]:
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.txt").write_text("original")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    inputs = [_inp(data)]
    input_guard.baseline(run_dir, inputs)
    return data, run_dir, inputs


def test_restoring_the_input_mid_run_is_not_blamed(tmp_path):
    data, run_dir, inputs = _guarded(tmp_path)
    _rewrite_later(data / "a.txt", "tampered")
    with pytest.raises(input_guard.InputChanged):
        input_guard.check(run_dir, inputs)
    _rewrite_later(data / "a.txt", "original")  # the person restores it, as told
    input_guard.check(run_dir, inputs)
    assert input_guard.still_changed(run_dir) == []
    assert input_guard.damage(run_dir) == [f"modified: {data.resolve() / 'a.txt'}"]
    assert "Still changed" not in input_guard.damage_notice(run_dir)


def test_resaving_an_unchanged_file_is_not_damage(tmp_path):
    data, run_dir, inputs = _guarded(tmp_path)
    _rewrite_later(data / "a.txt", "original")  # an editor re-save, `git checkout`
    input_guard.check(run_dir, inputs)
    assert input_guard.damage(run_dir) == []


def test_a_new_write_over_known_damage_is_blamed_and_repeated(tmp_path):
    data, run_dir, inputs = _guarded(tmp_path)
    _rewrite_later(data / "a.txt", "tampered")
    with pytest.raises(input_guard.InputChanged):
        input_guard.check(run_dir, inputs)
    input_guard.check(run_dir, inputs)  # nothing new: the old damage is not blamed again
    _rewrite_later(data / "a.txt", "tampered")  # the same bytes written again later
    with pytest.raises(input_guard.InputChanged) as exc:
        input_guard.check(run_dir, inputs)
    assert exc.value.repeated, "a clean check in between (smoke on copies) does not reset it"
    assert input_guard.damage(run_dir) == [f"modified: {data.resolve() / 'a.txt'}"], "listed once"


def test_an_added_file_written_again_is_repeated(tmp_path):
    data, run_dir, inputs = _guarded(tmp_path)
    _rewrite_later(data / "out.json", "{}")
    with pytest.raises(input_guard.InputChanged) as first:
        input_guard.check(run_dir, inputs)
    assert first.value.changes == [f"added: {data.resolve() / 'out.json'}"]
    _rewrite_later(data / "out.json", "{}")
    with pytest.raises(input_guard.InputChanged) as again:
        input_guard.check(run_dir, inputs)
    assert again.value.repeated


def test_damage_that_cannot_recur_is_named_as_unverified(tmp_path):
    """A deleted file cannot be deleted again: later attempts pass, and the ending says
    the fix could not be shown for it."""
    data, run_dir, inputs = _guarded(tmp_path)
    (data / "a.txt").unlink()
    with pytest.raises(input_guard.InputChanged):
        input_guard.check(run_dir, inputs)
    input_guard.check(run_dir, inputs)
    notice = input_guard.damage_notice(run_dir)
    assert "removed:" in notice and "could not show" in notice
    assert input_guard.still_changed(run_dir) == [str(data.resolve() / "a.txt")]


def test_a_fifo_in_the_input_neither_hangs_nor_is_copied(tmp_path):
    data, run_dir, inputs = _guarded(tmp_path)
    os.mkfifo(data / "pipe")
    hashes = input_guard._hash_path(data)
    assert hashes[str(data / "pipe")].startswith("special:")
    knobs, _ = input_guard.copy(inputs, tmp_path / "copies", run_dir=run_dir)
    assert not (Path(knobs["input_path"]) / "pipe").exists()
    assert (Path(knobs["input_path"]) / "a.txt").read_text() == "original"


def test_a_link_above_the_input_is_left_out_of_hashes_and_copies_alike(tmp_path):
    data, run_dir, inputs = _guarded(tmp_path)
    os.symlink(tmp_path, data / "up")
    hashes = input_guard._hash_path(data)
    assert not any("/up/" in key for key in hashes)
    knobs, _ = input_guard.copy(inputs, tmp_path / "copies", run_dir=run_dir)
    assert not (Path(knobs["input_path"]) / "up").exists()


def test_a_run_that_runs_out_of_attempts_names_the_input_damage(tmp_path, monkeypatch):
    from refactory_dsh.run import BuildLoopStop
    from refactory_dsh import create_ops

    data, run_dir, inputs = _guarded(tmp_path)
    _rewrite_later(data / "a.txt", "tampered")
    with pytest.raises(input_guard.InputChanged):
        input_guard.check(run_dir, inputs)

    def out_of_attempts(*a, **k):
        raise BuildLoopStop("authoring unresolved after 3 attempt(s)")

    monkeypatch.setattr(create_ops, "_repair_full", out_of_attempts)

    class Ctx:
        workdir = run_dir

    with pytest.raises(BuildLoopStop) as exc:
        create_ops.repair(Ctx(), ["x"])
    assert str(exc.value).startswith("Your input was changed"), "the notice leads the stop"
    assert "authoring unresolved" in str(exc.value) and "a.txt" in str(exc.value)


def test_folders_linking_to_each_other_are_hashed_and_copied_once(tmp_path):
    data = tmp_path / "in"
    (data / "a").mkdir(parents=True)
    (data / "b").mkdir()
    (data / "a" / "f").write_text("1")
    (data / "b" / "g").write_text("2")
    os.symlink(data / "b", data / "a" / "tob")
    os.symlink(data / "a", data / "b" / "toa")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    hashes = input_guard.baseline(run_dir, [_inp(data)])
    assert sorted(Path(k).name for k in hashes) == ["f", "g"]
    knobs, _ = input_guard.copy([_inp(data)], tmp_path / "c", run_dir=run_dir)
    copied = Path(knobs["input_path"])
    assert (copied / "a" / "f").read_text() == "1" and (copied / "b" / "g").read_text() == "2"
    assert not (copied / "a" / "tob").exists()


def test_the_same_file_hit_again_in_another_way_is_repeated(tmp_path):
    """Modified on one attempt and deleted right after the fix: the same file again."""
    data, run_dir, inputs = _guarded(tmp_path)
    _rewrite_later(data / "a.txt", "tampered")
    with pytest.raises(input_guard.InputChanged):
        input_guard.check(run_dir, inputs)
    (data / "a.txt").unlink()
    with pytest.raises(input_guard.InputChanged) as exc:
        input_guard.check(run_dir, inputs)
    assert exc.value.changes == [f"removed: {data.resolve() / 'a.txt'}"]
    assert exc.value.repeated


def test_a_write_only_qa_makes_repeats_after_the_fix(tmp_path):
    """Smoke on copies is clean, QA writes into the input; after the fix, smoke is clean
    again and QA writes the same file: the fix did not stop it."""
    data, run_dir, inputs = _guarded(tmp_path)
    input_guard.check(run_dir, inputs)  # smoke, attempt 1
    _rewrite_later(data / "a.txt", "qa wrote")
    with pytest.raises(input_guard.InputChanged) as first:
        input_guard.check(run_dir, inputs)  # QA, attempt 1
    assert not first.value.repeated
    input_guard.check(run_dir, inputs)  # smoke, attempt 2
    _rewrite_later(data / "a.txt", "qa wrote")
    with pytest.raises(input_guard.InputChanged) as again:
        input_guard.check(run_dir, inputs)  # QA, attempt 2
    assert again.value.repeated


def test_a_link_into_a_skipped_folder_of_the_input_is_followed(tmp_path):
    """`train -> .factory/datasets/train`: the real folder is never walked, so the link
    is the only way to its files; they are copied and guarded."""
    proj = tmp_path / "proj"
    real = proj / ".factory" / "datasets" / "train"
    real.mkdir(parents=True)
    (real / "x.csv").write_text("1")
    os.symlink(real, proj / "train")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    inputs = [_inp(proj)]
    input_guard.baseline(run_dir, inputs)
    knobs, _ = input_guard.copy(inputs, tmp_path / "c", run_dir=run_dir)
    assert (Path(knobs["input_path"]) / "train" / "x.csv").read_text() == "1"
    _rewrite_later(real / "x.csv", "DAMAGED")
    with pytest.raises(input_guard.InputChanged):
        input_guard.check(run_dir, inputs)


def test_a_file_the_mode_added_and_the_person_removed_is_not_still_changed(tmp_path):
    data, run_dir, inputs = _guarded(tmp_path)
    _rewrite_later(data / "out.json", "{}")
    with pytest.raises(input_guard.InputChanged):
        input_guard.check(run_dir, inputs)
    (data / "out.json").unlink()
    input_guard.check(run_dir, inputs)
    assert input_guard.still_changed(run_dir) == []


def test_the_stop_notice_is_short_and_first(tmp_path):
    data, run_dir, inputs = _guarded(tmp_path)
    for n in range(30):
        _rewrite_later(data / (f"file_{n:02d}_" + "x" * 80 + ".csv"), "{}")
    with pytest.raises(input_guard.InputChanged):
        input_guard.check(run_dir, inputs)
    notice = input_guard.stop_notice(run_dir)
    assert notice.startswith("Your input was changed") and "and 29 more" in notice
    assert len(notice) < 500 and input_guard.DAMAGE_FILE in notice


def test_a_check_with_an_old_file_and_a_new_one_is_not_a_repeat(tmp_path):
    """Only when every file written again was blamed before is it a repeat."""
    data, run_dir, inputs = _guarded(tmp_path)
    _rewrite_later(data / "a.txt", "tampered")
    with pytest.raises(input_guard.InputChanged):
        input_guard.check(run_dir, inputs)
    _rewrite_later(data / "a.txt", "tampered")
    _rewrite_later(data / "new.txt", "x")
    with pytest.raises(input_guard.InputChanged) as exc:
        input_guard.check(run_dir, inputs)
    assert not exc.value.repeated


def test_a_write_the_shield_refused_is_found_in_the_persons_input_only(tmp_path, monkeypatch):
    """`input_guard.refused_writes` names the person's files a run was refused (EPERM from
    Seatbelt, EACCES from Landlock, EROFS from a read-only bind), as Python, Node and the
    shell say it, by the absolute name the run gave, through a link too; never a relative
    name (a file of the run's own folder, even where refactory's folder is the input),
    never a refusal elsewhere, never a copy's file, never another error on the person's
    file, and never the same file twice. `InputWriteRefused` is a write into the input as
    the copy's is: the same typed, repairable finding.

    Mutation: resolve a relative name against refactory's folder -> 'out.csv' is blamed."""
    person = tmp_path / "person"
    person.mkdir()
    (tmp_path / "link").symlink_to(person)
    monkeypatch.chdir(person)
    copy = tmp_path / "run" / "input-copies" / "knob-repo"
    text = "\n".join((
        f"work: PermissionError: [Errno 1] Operation not permitted: '{person}/touched.txt'",
        f"[Errno 13] Permission denied: '{tmp_path}/link/a.txt'",
        f"OSError: [Errno 30] Read-only file system: '{person}/b.txt' -> '{tmp_path}/out.txt'",
        f"[Errno 1] Operation not permitted: \"{person}/it's.txt\"",
        f"Error: EPERM: operation not permitted, open '{person}/node.txt'",
        f"bash: line 1: {person}/shell file.txt: Operation not permitted",
        f"cp: {person}/cp.txt: Read-only file system",
        f"[Errno 1] Operation not permitted: '{person}/touched.txt'",
        "[Errno 13] Permission denied: 'out.csv'",
        f"[Errno 2] No such file or directory: '{person}/missing.txt'",
        f"cat: {person}/gone.txt: No such file or directory",
        f"[Errno 1] Operation not permitted: '{copy}/c.txt'",
        f"[Errno 1] Operation not permitted: '{tmp_path}/elsewhere.txt'"))
    assert input_guard.refused_writes(text, [_inp(person)]) == [
        f"refused: {person}/touched.txt", f"refused: {tmp_path}/link/a.txt", f"refused: {person}/b.txt",
        f"refused: {person}/it's.txt", f"refused: {person}/node.txt",
        f"refused: {person}/shell file.txt", f"refused: {person}/cp.txt"]
    assert input_guard.refused_writes(text, []) == []
    found = input_guard.InputWriteRefused([f"refused: {person}/touched.txt"])
    assert isinstance(found, input_guard.InputCopyChanged) and found.changes == [f"refused: {person}/touched.txt"]
    assert "sandbox refused" in str(found) and f"{person}/touched.txt" in str(found)
