"""A live run's terminal is the person's: the launcher leaves the DSH child's stdout alone.

A live run's stdout carries what the person must see -- the CEO's messages, a `user`
gate's card and its `> ` prompt, the chat prompt -- and the answerer reads the gate's
answer from the same terminal. #879 sent that whole stream to
`.refactory/run-summary.json` to keep the runner's end-of-run JSON off the terminal, and
every live run then waited at its first gate with nothing on the screen. Only a headless
run's stdout is that JSON, so only a headless run's goes to the file; a live run's runner
writes the report to the file itself (`reportResult` in dsh-graph, runner.spec.ts).

These go through `refactory run` itself, with only the DSH child stood in for, because
the redirect was in the launcher, where no test of the runner could see it.
"""
from __future__ import annotations

import pytest

from refactory_dsh import cli, interactive
from refactory_dsh.workers import RUN_SUMMARY


@pytest.fixture(autouse=True)
def _own_home(tmp_path, monkeypatch):
    monkeypatch.setenv("REFACTORY_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("REFACTORY_PROJECT", raising=False)


def _launch(monkeypatch, tmp_path, *flags: str) -> tuple[dict, object]:
    """Run `refactory run counting_pack/fixed_step` with the DSH child stood in for."""
    seen: dict = {}

    class Done:
        returncode = 0

    def graph_command(argv, **kwargs):
        seen.update(argv=argv, kwargs=kwargs)
        # What the child would find already in the summary file when it starts.
        summary = tmp_path / "run" / RUN_SUMMARY
        seen["summary_at_start"] = summary.read_text() if summary.is_file() else None
        return Done()

    monkeypatch.setattr(interactive, "require_build", lambda **_kwargs: None)
    monkeypatch.setattr("refactory_dsh.dsh_profile.require", lambda **_kwargs: None)
    monkeypatch.setattr("refactory_dsh.workers.run_graph_command", graph_command)
    monkeypatch.setattr(interactive, "run_owned", graph_command)
    code = cli.main(["run", "counting_pack/fixed_step", "--knob", "target=4",
                     "--workdir", str(tmp_path / "run"), *flags])
    return seen, code


def test_a_live_run_leaves_the_childs_stdout_on_the_terminal(tmp_path, monkeypatch, capsys):
    seen, code = _launch(monkeypatch, tmp_path)
    assert code == 0, capsys.readouterr().err
    assert "--chat" in seen["argv"], "a run without --headless is a live session"
    # No `stdout` passed: Popen inherits the terminal, where the gate is shown and answered.
    assert "stdout" not in seen["kwargs"], seen["kwargs"].get("stdout")


def test_a_live_run_does_not_start_beside_an_earlier_runs_report(tmp_path, monkeypatch, capsys):
    stale = tmp_path / "run" / RUN_SUMMARY
    stale.parent.mkdir(parents=True)
    stale.write_text('{"ok": false, "status": "failed"}\n')
    seen, code = _launch(monkeypatch, tmp_path)
    assert code == 0, capsys.readouterr().err
    assert seen["summary_at_start"] is None


def test_a_headless_run_sends_the_childs_stdout_to_the_summary_file(tmp_path, monkeypatch, capsys):
    seen, code = _launch(monkeypatch, tmp_path, "--headless")
    assert code == 0, capsys.readouterr().err
    assert "--chat" not in seen["argv"]
    stdout = seen["kwargs"].get("stdout")
    assert stdout is not None and stdout.name == str(tmp_path / "run" / RUN_SUMMARY)
    assert stdout.closed, "the launcher closes the summary file once the child has exited"
