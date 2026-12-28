"""What tool-less model calls write when several run at once in one scratch folder.

A clean run's tuning searches run side by side, and each one's tuner and proposer calls
(`optim.random_optimizer.text_only`) work in the run's one model scratch folder. Here the
real client makes such calls from four threads at once, on both worker backends, with a
stand-in for the DSH command below it: each call has files of its own name, the one
file they share is appended whole lines, and every call gets its own answer.
"""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest

from refactory_dsh.model import DshModelClient
from refactory_dsh.optim.random_optimizer import text_only

STAND_IN = '''import json, pathlib, sys, time
prompt = sys.stdin.read()
argv = sys.argv[1:]
patches = [argv[i + 1] for i, a in enumerate(argv) if a == "--patch"]
time.sleep(0.3)
with open({log!r}, "a") as out:
    out.write(json.dumps({{"prompt": prompt, "cwd": str(pathlib.Path.cwd()), "patches": patches}}) + "\\n")
print("ANSWER to " + prompt.strip().splitlines()[-1])
'''
ROUTES = {"claude_code": {"worker_backend": "claude_code", "model": "claude-opus-4-6",
                          "permission_mode": "skip", "effort": "medium"},
          "dsh": {"worker_backend": "dsh", "provider": "fake", "model": "m"}}


@pytest.mark.parametrize("backend", sorted(ROUTES))
def test_calls_at_once_in_one_scratch_folder_keep_apart(backend, tmp_path, monkeypatch):
    scratch, home, log = tmp_path / "scratch", tmp_path / "dsh-home", tmp_path / "calls.jsonl"
    monkeypatch.setenv("REFACTORY_MODEL_SCRATCH", str(scratch))
    script = tmp_path / "stand_in.py"
    script.write_text(STAND_IN.format(log=str(log)))
    cli = tmp_path / "dsh"
    cli.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{script}" "$@"\n')
    cli.chmod(0o755)
    answers: dict[tuple[int, int], str] = {}

    def search(number: int) -> None:
        client = text_only(DshModelClient(**ROUTES[backend], dsh_cli=str(cli), attempts=1,
                                          timeout_s=60, dsh_home=home))
        for call in range(3):
            answers[(number, call)] = client.complete(
                f"You are the tuner.\nquestion {number}-{call}", system=f"search {number}")

    threads = [threading.Thread(target=search, args=(number,)) for number in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert ({key: answer.strip() for key, answer in answers.items()}
            == {(n, c): f"ANSWER to question {n}-{c}" for n in range(4) for c in range(3)})
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    work = scratch / "refactory-model"
    assert {call["cwd"] for call in calls} == {str(work)} and len(calls) == 12
    # Each call's own patch, under a name no other call has; the shared one is packaged.
    own = [p for call in calls for p in call["patches"] if Path(p).is_relative_to(scratch)]
    assert len(own) == len(set(own)) == 12
    written = sorted(str(p.relative_to(work)) for p in work.rglob("*") if p.is_file())
    workers = [name for name in written if name.startswith(".refactory/workers/worker-")]
    assert sorted(set(written) - set(workers)) == [".refactory/events.jsonl"]
    assert len(workers) == 24 and len({Path(name).name.split(".")[0] for name in workers}) == 12
    # The one shared file: whole lines, each a record.
    events = [json.loads(line) for line in (work / ".refactory/events.jsonl").read_text().splitlines()]
    assert {event["worker_id"] for event in events} == {Path(name).name.split(".")[0] for name in workers}
    # Nothing is written into the model's DSH home by the calls themselves.
    assert not home.exists() or not [p for p in home.rglob("*") if p.is_file()]
