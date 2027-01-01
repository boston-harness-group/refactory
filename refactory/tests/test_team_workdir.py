"""A build session's folder (``refactory_packages/team/workdir.py``).

The folder is made outside the run, holds one file per editable knob with the parent's
value byte-exact, the notes the caller gives, for a crossover the second parent's files
and, read only, the Task's own files; reading it back gives the knobs whose files
changed, refuses (never repairs) a removed, linked, oversized or non-UTF-8 knob file, and
names everything else the session wrote, which is ignored. The seal the loop runs a
session under is checked here for what the folder needs: a sealed command rewrites a knob
file and cannot read a run's records.
Each test fails when the behaviour it names is reverted.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path

import pytest

from refactory_dsh import seal
from shield_support import need

from refactory_packages.team import workdir
from refactory_packages.team.workdir import (
    ITEMS_FILE, MAX_VALUE_BYTES, OTHER, TASK_FILE, TASK_FILES, file_names, materialise, opened,
    read_back,
)

PROMPT = "Solve the item.\r\n```\nThink first.\n```"
CODE = "def solve(item):\n    return 'ALPHA'"
STATE = {"knobs": {
    "instruction": {"value": PROMPT, "spec": {"kind": "str", "description": "what to do"}},
    "solver": {"value": CODE, "spec": {"kind": "code"}},
    "temperature": {"value": 0.2, "spec": {"kind": "float"}},
    "empty": {"value": None, "spec": {"kind": "str"}},
}}
OTHER_STATE = {"knobs": {
    "instruction": {"value": "Say BETA.", "spec": {"kind": "str"}},
    "solver": {"value": "def solve(item):\n    return 'BETA'\n", "spec": {"kind": "code"}},
}}
KNOBS = ["instruction", "solver"]
NOTES = {TASK_FILE: "TASK: BUILD (refine)\n", ITEMS_FILE: "### Item t1 — passed\n"}


@pytest.fixture
def own_temp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The system's temporary folder, for this test alone (``tempfile.tempdir``): the
    shared one is where every other test worker, and any other run on the machine, makes
    and removes build folders while this test looks."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


def test_the_folder_holds_the_knob_files_byte_exact_the_notes_and_nothing_else():
    with opened(STATE, [*KNOBS, "empty"], notes=NOTES) as folder:
        assert folder.files == {"instruction": "instruction.txt", "solver": "solver.py",
                                "empty": "empty.txt"}
        assert (folder.path / "instruction.txt").read_bytes() == PROMPT.encode()
        assert (folder.path / "solver.py").read_bytes() == CODE.encode()
        assert (folder.path / "empty.txt").read_bytes() == b""
        assert (folder.path / TASK_FILE).read_text() == NOTES[TASK_FILE]
        assert sorted(p.name for p in folder.path.iterdir()) == sorted(
            ["instruction.txt", "solver.py", "empty.txt", TASK_FILE, ITEMS_FILE])
        assert read_back(folder).changed == {} and read_back(folder).ignored == []


def test_the_folder_is_a_fresh_temporary_one_and_is_removed_however_the_block_ends(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(RuntimeError):
        with opened(STATE, KNOBS) as folder:
            path = folder.path
            assert path.name.startswith(workdir.PREFIX)
            assert path.parent == Path(tempfile.gettempdir()).resolve()
            assert not path.is_relative_to(run.resolve())
            raise RuntimeError("the session died")
    assert not path.exists()
    with opened(STATE, KNOBS) as first, opened(STATE, KNOBS) as second:
        assert first.path != second.path


def test_a_crossover_puts_the_second_parents_files_beside_and_never_reads_them_back():
    with opened(STATE, KNOBS, other=OTHER_STATE) as folder:
        assert (folder.path / OTHER / "instruction.txt").read_text() == "Say BETA."
        assert (folder.path / OTHER / "solver.py").read_text().endswith("'BETA'\n")
        (folder.path / OTHER / "instruction.txt").write_text("edited B")
        back = read_back(folder)
        assert back.changed == {} and back.ignored == [f"{OTHER}/instruction.txt"]


def test_a_changed_file_is_its_knobs_new_value_whole_and_byte_exact():
    with opened(STATE, KNOBS, notes=NOTES) as folder:
        new = "Always answer ALPHA.\r\n\n  trailing  \n"
        (folder.path / "instruction.txt").write_bytes(new.encode())
        back = read_back(folder)
        assert back.changed == {"instruction": new} and back.refusals == []
        (folder.path / "solver.py").write_text(CODE + "\n")
        assert read_back(folder).changed == {"instruction": new, "solver": CODE + "\n"}


def test_files_the_session_wrote_besides_the_knob_files_are_ignored_and_named():
    with opened(STATE, KNOBS, notes=NOTES) as folder:
        (folder.path / "notes.md").write_text("my plan")
        (folder.path / "scratch").mkdir()
        (folder.path / "scratch" / "try.py").write_text("print(1)")
        (folder.path / TASK_FILE).write_text("rewritten task")
        (folder.path / workdir.OWN / "dsh-home").mkdir(parents=True)
        (folder.path / workdir.OWN / "dsh-home" / "session.json").write_text("{}")
        back = read_back(folder)
        assert back.changed == {} and back.refusals == []
        assert back.ignored == [TASK_FILE, "notes.md", "scratch/try.py"]
        for index in range(workdir.IGNORED_SHOWN + 5):
            (folder.path / f"extra{index:03d}.txt").write_text("x")
        ignored = read_back(folder).ignored
        assert len(ignored) == workdir.IGNORED_SHOWN + 1 and ignored[-1] == "... and 8 more"


def test_the_tasks_files_sit_read_only_in_their_folder_and_are_never_read_back():
    data = b"4 3\n0 2 1 3\n\x00binary"
    given = {"vm.py": data, "j.txt": b"x"}
    with opened(STATE, KNOBS, notes=NOTES, task_files=given) as folder:
        held = folder.path / TASK_FILES / "vm.py"
        assert held.read_bytes() == data
        assert (folder.path / TASK_FILES / "j.txt").read_bytes() == b"x"
        assert held.stat().st_mode & 0o777 == 0o444
        assert read_back(folder).ignored == []
        held.chmod(0o644)
        held.write_bytes(b"edited")
        back = read_back(folder)
        assert back.changed == {} and back.ignored == [f"{TASK_FILES}/vm.py"]
    with opened(STATE, KNOBS) as folder:
        assert not (folder.path / TASK_FILES).exists()


@pytest.mark.parametrize("name", ["../escape.py", "sub/vm.py", ".hidden", ""])
def test_a_task_file_that_is_no_plain_file_name_is_refused_before_anything_is_written(
        name, own_temp):
    with pytest.raises(ValueError, match="no plain file name"):
        materialise(STATE, KNOBS, task_files={name: b"x"})
    assert list(own_temp.glob(f"{workdir.PREFIX}*")) == []


@pytest.mark.parametrize("damage, says", [
    (lambda p: p.unlink(), "the session removed `instruction.txt`, the file of knob instruction,"),
    (lambda p: (p.unlink(), p.symlink_to("/etc/hosts")),
     "replaced `instruction.txt`, the file of knob instruction, with a link or a folder"),
    (lambda p: (p.unlink(), p.mkdir()), "with a link or a folder"),
    (lambda p: p.write_bytes(b"x" * (MAX_VALUE_BYTES + 1)),
     f"holding {MAX_VALUE_BYTES + 1:,} bytes; a knob's value is at most {MAX_VALUE_BYTES:,}"),
    (lambda p: p.write_bytes(b"caf\xe9!"), "not UTF-8 text (invalid continuation byte at byte 3)"),
])
def test_a_knob_file_that_cannot_be_a_value_refuses_the_build_saying_why(damage, says):
    with opened(STATE, KNOBS) as folder:
        (folder.path / "solver.py").write_text("changed")
        damage(folder.path / "instruction.txt")
        back = read_back(folder)
        assert len(back.refusals) == 1 and says in back.refusals[0], back.refusals
        assert "instruction" not in back.changed


def test_a_value_exactly_at_the_bound_is_read_back():
    with opened(STATE, KNOBS) as folder:
        (folder.path / "instruction.txt").write_bytes(b"y" * MAX_VALUE_BYTES)
        assert read_back(folder).changed == {"instruction": "y" * MAX_VALUE_BYTES}


@pytest.mark.parametrize("knobs, state, says", [
    (["temperature"], STATE, "knob 'temperature' is float; a build session edits str or code"),
    (["missing"], STATE, "knob 'missing' is not declared"),
    (["../up"], {"knobs": {"../up": {"spec": {"kind": "str"}}}}, "cannot name a file"),
    (["TASK.md"], {"knobs": {"TASK.md": {"spec": {"kind": "str"}}}}, "cannot name a file"),
    (["Rule", "rule"], {"knobs": {"Rule": {"spec": {"kind": "str"}},
                                  "rule": {"spec": {"kind": "str"}}}},
     "knobs 'Rule' and 'rule' would share the file 'rule.txt'"),
])
def test_a_knob_that_cannot_be_a_plain_file_of_its_own_is_refused(knobs, state, says, own_temp):
    with pytest.raises(ValueError, match=None) as refused:
        file_names(state, knobs)
    assert says in str(refused.value)
    with pytest.raises(ValueError):
        materialise(state, knobs)
    assert list(own_temp.glob(workdir.PREFIX + "*")) == []


def test_a_sealed_command_in_the_folder_rewrites_a_knob_file_and_cannot_read_the_run(tmp_path):
    """The loop runs a build session sealed (`seal.runner_command` in front of each of its
    shell's commands): such a command rewrites a knob file, and cannot read a file of the
    run's directory by its absolute path, list the folder above its own, write outside
    it, reach the network or see the run's variables."""
    ok, why = seal.available()
    need(ok, f"no seal here: {why}")
    run = tmp_path / "run"
    run.mkdir()
    (run / "journal.jsonl").write_text("val item_scores\n")
    with opened(STATE, KNOBS, notes=NOTES) as folder:
        os.environ["REFACTORY_TEAM_PROBE"] = str(run)
        try:
            result = seal.run(folder.path, ["/bin/sh", "-c", (
                f"cat {run}/journal.jsonl; echo read=$?; ls -A ..; echo up=$?; "
                f"echo x > {run}/written; echo outside=$?; env | grep -c REFACTORY; "
                "printf 'Always answer ALPHA.\\n' > instruction.txt; echo wrote=$?")])
        finally:
            del os.environ["REFACTORY_TEAM_PROBE"]
        # The seals differ by platform: macOS's Seatbelt denies (exit 1), Linux's mount
        # namespace shows nothing outside (the run's path does not exist, exit 1 or 2, and
        # the folder above holds only this folder, hidden entries too). Either way nothing
        # of the run is readable, listable or writable.
        codes = dict(re.findall(r"^(read|up|outside)=(\d+)$", result.stdout, re.M))
        assert set(codes) == {"read", "up", "outside"}, result
        assert codes["read"] != "0" and "item_scores" not in result.stdout, result
        listed = result.stdout.split("read=" + codes["read"] + "\n", 1)[1].split("up=", 1)[0]
        assert codes["up"] != "0" or set(listed.split()) <= {folder.path.name}, result
        assert codes["outside"] != "0" and not (run / "written").exists(), result
        assert "\n0\n" in result.stdout, "no REFACTORY_* variable reaches a sealed command"
        assert "wrote=0" in result.stdout
        assert read_back(folder).changed == {"instruction": "Always answer ALPHA.\n"}


#: What a project's tests and tools leave where a shell's HOME and TMPDIR say -- a
#: temporary folder of the tests' own (as node's ``fs.mkdtempSync(os.tmpdir())`` or Python's
#: ``tempfile.mkdtemp`` makes one), a tool's cache and its dotfile -- after printing both,
#: once each is a folder. ``test_team_design_workspace`` runs it in a design build's clone.
LITTER = ('[ -d "$HOME" ] && [ -d "$TMPDIR" ] && echo "HOME=$HOME" "TMPDIR=$TMPDIR"; '
          'mkdir -p "$HOME/.cache/tool" && echo cache > "$HOME/.cache/tool/blob.txt"; '
          'echo "setting = 1" > "$HOME/.toolrc"; '
          'notes="$(mktemp -d "$TMPDIR/field-notes-XXXXXX")" '
          '&& echo "<p>built</p>" > "$notes/index.html"; ')


def test_what_a_build_s_shell_leaves_where_its_home_and_tmpdir_say_is_never_named(tmp_path):
    """A knob build's shell runs each command under its session's runner
    (``KnobWorkspace.session``), with its HOME and TMPDIR in the folder's own
    ``.refactory/`` (`workspace.OWN`), each a folder before the command runs, which the
    read-back leaves out: the temporary folder a project's tests make there, a tool's cache
    and dotfile are not named among the files the session wrote, and its knob change still
    comes back."""
    from refactory_packages.team.mode_state import KnobWorkspace

    ok, why = seal.available()
    need(ok, f"no seal here: {why}")
    knobs = KnobWorkspace(None, KNOBS)  # a session's runner and read-back reach no run
    with opened(STATE, KNOBS, notes=NOTES) as folder:
        runner = knobs.session(folder)["seal"]["runner"]
        # As DSH runs a command under it: its sandbox profile's arguments, then ``--``.
        ran = subprocess.run([*runner, "--ro-bind", "/", "/", "--", "bash", "-c",
                              LITTER + "printf 'Say ALPHA.' > instruction.txt"],
                             cwd=folder.path, capture_output=True, text=True, timeout=120)
        where = Path(os.path.realpath(folder.path))
        back = knobs.read_back(folder)
    assert ran.returncode == 0, ran
    assert back.refusals == [] and back.changed == {"instruction": "Say ALPHA."}
    assert list(back.ignored) == []
    assert ran.stdout.split() == [f"HOME={where}/.refactory/home",
                                  f"TMPDIR={where}/.refactory/tmp"], ran
