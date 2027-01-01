"""One command run sealed in a folder, under the whole-step cap (``sealed_command.run``).

The first test runs the seal for real (Linux namespaces, or Seatbelt on macOS), skipping
where this machine has none and failing there where CI requires it
(`shield_support.REQUIRED`). The rest stand a runner in for the seal's, one that runs the
command as it is, so only what ``run`` adds is under test: the cap, its release, the
output kept, the timeout and a seal that cannot be set up.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from shield_support import REQUIRED
from refactory_dsh import seal, sealed_command

#: The stand-in for the seal's runner: it runs the command after ``--`` in its own place.
RUNNER = [sys.executable, "-c", "import os, sys\nos.execvp(sys.argv[2], sys.argv[2:])"]


def _sealable() -> None:
    ok, why = seal.available()
    if not ok:
        if REQUIRED:
            pytest.fail(f"the seal must run on this machine: {why}")
        pytest.skip(f"no seal here: {why}")


@pytest.fixture
def stand_in(monkeypatch) -> dict[str, list]:
    """The seal's runner and the cgroup release stood in for; what each was given."""
    capped = seal.StepCap(True, "a test cap", cgroup="/sys/fs/cgroup/test-step")
    seen: dict[str, list] = {"cap": [capped], "given": [], "released": [], "reaped": []}

    def runner(workspace: Path, cap: object = None, tools: object = None) -> list[str]:
        seen["given"].append(cap)
        return list(RUNNER)

    monkeypatch.setattr(seal, "step_cap", lambda workspace: capped)
    monkeypatch.setattr(seal, "runner_command", runner)
    monkeypatch.setattr(sealed_command, "release_cgroup",
                        lambda path, cgroup: seen["released"].append((str(path), cgroup)))
    monkeypatch.setattr(sealed_command.seal_reaper, "reap",
                        lambda path: seen["reaped"].append(str(path)))
    return seen


def test_a_sealed_command_returns_its_exit_and_output_and_writes_only_its_folder(tmp_path):
    _sealable()
    folder = tmp_path / "work"
    folder.mkdir()
    (tmp_path / "outside.txt").write_text("outside")
    done = sealed_command.run(folder, ["/bin/sh", "-c", "echo made > made.txt; cat made.txt; "
                                       "cat ../outside.txt 2>/dev/null; exit 3"],
                              timeout_s=60)
    assert (done.exit, done.output.strip(), done.timed_out) == (3, "made", False)
    assert (folder / "made.txt").read_text() == "made\n"
    assert done.seconds >= 0 and done.cap


def test_the_command_runs_under_the_whole_step_cap_and_releases_it(tmp_path, stand_in):
    done = sealed_command.run(tmp_path, [sys.executable, "-c", "print('hello')"], timeout_s=60)
    assert (done.exit, done.output, done.cap) == (0, "hello\n", "a test cap")
    assert stand_in["given"] == stand_in["cap"]
    assert stand_in["released"] == [(os.path.realpath(tmp_path), "/sys/fs/cgroup/test-step")]


def test_error_output_is_merged_in_order_and_kept_to_its_last_characters(tmp_path, stand_in):
    code = ("import sys\nprint('one', flush=True)\nprint('two', file=sys.stderr, flush=True)\n"
            "print('three', flush=True)\nsys.exit(1)")
    done = sealed_command.run(tmp_path, [sys.executable, "-c", code], timeout_s=60)
    assert (done.exit, done.output) == (1, "one\ntwo\nthree\n")
    tail = sealed_command.run(tmp_path, [sys.executable, "-c", code], timeout_s=60,
                              output_chars=6)
    assert tail.output == "three\n"


def test_output_that_is_not_utf8_is_read_with_the_rest_replaced(tmp_path, stand_in):
    code = "import sys\nsys.stdout.buffer.write(b'ok \\xff done')"
    done = sealed_command.run(tmp_path, [sys.executable, "-c", code], timeout_s=60)
    assert done.output == "ok \ufffd done"


def test_a_command_over_its_time_is_ended_and_reaped_with_its_output_so_far(tmp_path,
                                                                           stand_in):
    code = "import time\nprint('so far', flush=True)\ntime.sleep(60)"
    done = sealed_command.run(tmp_path, [sys.executable, "-c", code], timeout_s=1)
    assert (done.exit, done.timed_out) == (None, True)
    assert done.output == "so far\n" and done.seconds < 30
    assert stand_in["reaped"] == [os.path.realpath(tmp_path)]
    assert len(stand_in["released"]) == 1


def test_a_seal_that_cannot_be_set_up_is_a_seal_error_and_the_cap_is_still_released(
        tmp_path, stand_in):
    code = (f"import sys\nprint('starting')\nprint({seal.FAILURE!r} + 'no namespaces here')\n"
            f"sys.exit({sealed_command.SEAL_FAILED})")
    with pytest.raises(seal.SealError, match="^refactory-seal: no namespaces here$"):
        sealed_command.run(tmp_path, [sys.executable, "-c", code], timeout_s=60)
    assert len(stand_in["released"]) == 1
    # The same exit without the seal's line is the command's own.
    done = sealed_command.run(tmp_path, [sys.executable, "-c",
                                         f"raise SystemExit({sealed_command.SEAL_FAILED})"],
                              timeout_s=60)
    assert done.exit == sealed_command.SEAL_FAILED
