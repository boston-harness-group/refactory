"""What a person who makes a mode over their own examples is told along the way: create a
mode with a Task, run it, read its score; and when something stops, a message that says
what to do next.

- `refactory run <package>/<mode> --task REF` on a mode that already binds its Task says
  so, instead of "no knob 'task_ref'".
- A finished run of a scored mode says its score.
- A run DSH refused before it recorded anything points at the route's source.
- A draft's README names why the check failed, and the CEO's report starts with the
  run's own ending, so the two never disagree on "installed".
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from refactory_dsh import ending, interactive


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value))


# ── run <package>/<mode> --task ─────────────────────────────────────────────────────────


def _mode_binding(task_ref: str, knobs: tuple[str, ...] = ("attempts",)):
    graph = SimpleNamespace(nodes={
        "items": SimpleNamespace(kind="data", task_ref=task_ref),
        "solve": SimpleNamespace(kind="agent", task_ref=""),
    })

    class _Mode:
        def knob_names(self):
            return sorted(knobs)

        def graph(self):
            return graph

    return _Mode


@pytest.fixture
def forwarded(monkeypatch):
    from refactory_dsh import cli

    seen: list[list[str]] = []
    monkeypatch.setattr(cli, "_forward", lambda module, argv: seen.append(argv) or 0)
    return seen


def _bind(monkeypatch, mode_cls):
    from refactory_dsh import registry

    monkeypatch.setattr(registry, "resolve", lambda project, identifier: (object(), mode_cls))


def test_run_with_another_task_says_the_mode_already_uses_its_task(monkeypatch, capsys, forwarded):
    from refactory_dsh.cli import main

    _bind(monkeypatch, _mode_binding("pkg.tasks:Theirs"))
    code = main(["run", "pkg/fix", "--task", "pkg.tasks:Mine", "--headless"])
    err = capsys.readouterr().err
    assert code == 2
    assert "--task is for create; pkg/fix already uses its Task pkg.tasks:Theirs" in err
    assert "no knob" not in err
    assert forwarded == []


def test_run_with_the_mode_own_task_is_refused_too(monkeypatch, capsys, forwarded):
    """Even naming the Task the mode already uses: --task is create's flag."""
    from refactory_dsh.cli import main

    _bind(monkeypatch, _mode_binding("pkg.tasks:Theirs"))
    assert main(["run", "pkg/fix", "--task", "pkg.tasks:Theirs", "--headless"]) == 2
    assert "already uses its Task pkg.tasks:Theirs" in capsys.readouterr().err
    assert forwarded == []


def test_a_mode_that_declares_the_knob_still_gets_it(monkeypatch, forwarded):
    from refactory_dsh.cli import main

    _bind(monkeypatch, _mode_binding("", knobs=("task_ref",)))
    assert main(["run", "pkg/fix", "--task", "pkg.tasks:Mine", "--headless"]) == 0
    assert "task_ref=pkg.tasks:Mine" in forwarded[0]


# ── the score at the end ────────────────────────────────────────────────────────────────


def _finished_run(tmp_path: Path, records=None) -> Path:
    run = tmp_path / "run"
    _write(run / ".refactory" / "spine-status.json", {"status": "done"})
    _write(run / ".refactory" / "run-config.json", {"mode": "pkg/fix"})
    _write(run / "facts.json", {"x": 1})
    if records is not None:
        _write(run / "item_records.json", records)
    return run


def test_a_finished_scored_run_says_its_score(tmp_path):
    run = _finished_run(tmp_path, [
        {"id": "a", "score": 1.0, "passed": True}, {"id": "b", "score": 0.5, "passed": False},
        {"id": "c", "score": 1.0, "passed": True}, {"id": "d", "score": 1.0, "passed": True},
        {"id": "e", "score": 1.0, "passed": True}])
    said = ending.ending(run).splitlines()
    assert said[0] == "refactory: Done. pkg/fix finished."
    assert said[1] == "  Mean item score 0.9 on 5 items (4 passed)"


def test_the_score_line_counts_each_item_once_and_its_errors(tmp_path):
    run = _finished_run(tmp_path, [
        {"id": "a", "score": 0.0, "passed": False},          # superseded by its rerun
        {"id": "a", "score": 1.0, "passed": True},
        {"id": "b", "score": 0.0, "passed": False, "error": "crashed"},
        {"id": "c", "score": float("nan"), "passed": False}])
    assert ending.score_line(run) == "Mean item score 0.5 on 3 items (1 passed, 2 errored)"


def test_an_unscored_run_says_no_score(tmp_path):
    said = ending.ending(_finished_run(tmp_path)).splitlines()
    assert not any("Mean score" in line for line in said), said


# ── a run DSH refused before it started ─────────────────────────────────────────────────


def test_a_run_that_stopped_unrecorded_points_at_the_route(tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    interactive.say_end(run, 1)
    err = capsys.readouterr().err
    assert ("The run stopped before recording why (exit 1); see the lines above. For a "
            "model-route error, run `refactory doctor`.") in err
    assert "docs/" not in err


def test_a_waiting_run_gets_no_route_line(tmp_path, capsys):
    run = tmp_path / "run"
    _write(run / ".refactory" / "spine-status.json", {"status": "waiting_user"})
    interactive.say_end(run, 1)
    assert "stopped before recording" not in capsys.readouterr().err


@pytest.mark.parametrize("status", ["running", "ready", "refused"])
def test_a_run_with_any_status_gets_no_route_line(tmp_path, capsys, status):
    run = tmp_path / "run"
    _write(run / ".refactory" / "spine-status.json",
           {"status": status, "error": "gate g is answered by a person"})
    interactive.say_end(run, 1)
    assert "stopped before recording" not in capsys.readouterr().err


def test_an_interrupted_run_gets_no_route_line(tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    interactive.say_end(run, 130)
    assert "stopped before recording" not in capsys.readouterr().err


def test_no_adapter_in_a_recorded_stop_names_doctor():
    said = ending._plain_error('dsh: NO_ADAPTER: no adapter registered for provider "anthropic"')
    assert "refactory.workers.json" in said and "refactory doctor" in said


# ── a draft's README and the CEO's report ───────────────────────────────────────────────


def test_a_drafts_known_issues_name_the_failing_checks_cause(tmp_path):
    from refactory_dsh.package_delivery import _add_known_issues

    package = tmp_path / "pkg"
    package.mkdir()
    (package / "README.md").write_text("# pkg\n")
    _add_known_issues(package, "check attempts exhausted after 3 check failure(s)", [],
                      check_failure="its contract card could not be generated: No module "
                                    "named 'refactory_packages.pkg'")
    text = (package / "README.md").read_text()
    assert "check attempts exhausted after 3 check failure(s)" in text
    assert "The check failed: its contract card could not be generated: No module" in text


def _draft_run(tmp_path: Path) -> tuple[Path, Path]:
    project = tmp_path / "project"
    run = tmp_path / "run"
    draft = run / "delivered" / "pkg"
    _write(draft / "README.md", "# draft\n")
    _write(run / "facts.json", {"name": "pkg", "install_result": "delivered-draft",
                                "draft_path": str(draft)})
    _write(run / "create.json", {"package": "pkg", "install_result": "delivered-draft",
                                 "draft_path": str(draft), "draft": True,
                                 "draft_reason": "check attempts exhausted after 3 check failure(s)"})
    _write(run / ".refactory" / "spine-status.json", {"status": "done"})
    _write(run / ".refactory" / "run-config.json", {"mode": "default_pack/create",
                                                    "project": str(project)})
    return run, draft


def test_the_ceo_report_of_a_draft_starts_with_the_runs_own_ending(tmp_path, capsys):
    run, draft = _draft_run(tmp_path)
    report = run / ending.FINAL_REPORT
    _write(report, "The package was installed as a draft. The workflow is complete.\n")
    ending.say(run)
    ending.say(run)  # said again (a resume, a supervisor): stamped once
    text = report.read_text()
    assert text.count("<!-- run-outcome -->") == 1
    assert f"> Draft kept at: {draft} (not installed at run end)" in text
    assert "> Draft — check attempts exhausted after 3 check failure(s)." in text
    assert text.index("not installed") < text.index("The package was installed as a draft")
    assert "(not installed at run end)" in capsys.readouterr().err


def test_a_finished_runs_report_is_left_as_written(tmp_path):
    run = _finished_run(tmp_path)
    report = run / ending.FINAL_REPORT
    _write(report, "All done.\n")
    ending.say(run)
    assert report.read_text() == "All done.\n"


#: A build step's summary (``build_facts``), and what a hostile hand might put there: a
#: link, an image tag, two headings.
TEAM_SUMMARY = ("Built by a team: 3 builds graded; winner c1 passes 96 of 96 approved tests "
                "(the seed passed 5). The team went on from its journal after a stop.")
HOSTILE = "[click](https://evil.invalid) <img src=x onerror=1> # Heading\n## Injected"
HOSTILE_INERT = ("\\[click\\](https\\://evil.invalid) &lt;img src=x onerror=1&gt; \\# Heading "
                 "\\#\\# Injected")


def test_a_finished_run_says_how_its_build_was_made_and_its_report_starts_with_it(tmp_path):
    """A report a resumed session wrote may not have seen the build: the run's ending says
    the build step's summary under its first line, and stamps it first in the report, once."""
    run = _finished_run(tmp_path)
    _write(run / "facts.json", {"x": 1, "build_summary": TEAM_SUMMARY})
    report = run / ending.FINAL_REPORT
    _write(report, "All done.\n")
    assert ending.ending(run).splitlines() == [
        "refactory: Done. pkg/fix finished.", f"  {TEAM_SUMMARY}",
        f"  Results: the run folder {run.resolve()}/", f"  The run's full report: "
        f"{(run / ending.FINAL_REPORT).resolve()}"]
    ending.say(run)
    ending.say(run)
    text = report.read_text()
    assert text.count("<!-- run-outcome -->") == 1 and f"> {TEAM_SUMMARY}\n" in text
    assert text.index(TEAM_SUMMARY) < text.index("All done.")


def test_a_build_summary_reaches_the_ending_and_the_report_as_plain_text(tmp_path):
    """No link, image, heading or tag of the summary reaches the report as such, and a long
    one is cut short: the same rendering as the pull request's (``build_facts.inert``)."""
    from refactory_dsh import build_facts

    run = _finished_run(tmp_path)
    _write(run / "facts.json", {"x": 1, "build_summary": HOSTILE})
    report = run / ending.FINAL_REPORT
    _write(report, "All done.\n")
    ending.say(run)
    text = report.read_text()
    assert f"> {HOSTILE_INERT}\n" in text
    assert "<img" not in text and "\n## Injected" not in text and "\n# Heading" not in text
    _write(run / "facts.json", {"x": 1, "build_summary": "word " * 200})
    said = ending.ending(run).splitlines()[1]
    assert said.endswith("…") and len(said.strip()) <= build_facts.SUMMARY_CHARS


def test_a_run_without_a_build_summary_ends_and_leaves_its_report_as_before(tmp_path):
    run = _finished_run(tmp_path)
    assert ending.ending(run) == ("refactory: Done. pkg/fix finished.\n"
                                  f"  Results: the run folder {run.resolve()}/")
    report = run / ending.FINAL_REPORT
    _write(report, "All done.\n")
    ending.say(run)
    assert report.read_text() == "All done.\n"


#: A path a model named (the design step's), with code spans, a link, a newline and a tag.
HOSTILE_PATH = "tests/`rm -rf`[x](https://evil.invalid)\n<script>alert(1)</script>.py"


def test_the_approved_tests_a_step_put_back_reach_the_ending_and_the_report_as_plain_text(
        tmp_path):
    """The approved tests a later attempt changed and a step put back are said under the
    build summary, one line each, and stamped first in the report, once; a path a model
    named reaches both escaped, as the summary does (``build_facts.inert``)."""
    from refactory_dsh import build_facts

    saved = f"team/restored/2/{HOSTILE_PATH}"
    restored = {"files": [HOSTILE_PATH], "round": 2, "restorations": [{
        "file": HOSTILE_PATH, "round": 2, "saved": saved, "change": "deleted",
        "said": f"{HOSTILE_PATH}: restored to the approved version; the round-2 attempt "
                f"deleted it, and its last version is saved at {saved}"}]}
    run = _finished_run(tmp_path)
    _write(run / "facts.json", {"x": 1, "build_summary": TEAM_SUMMARY,
                                "approved_tests_restored": restored})
    report = run / ending.FINAL_REPORT
    _write(report, "All done.\n")
    lines = ending.ending(run).splitlines()
    assert lines[:3] == ["refactory: Done. pkg/fix finished.", f"  {TEAM_SUMMARY}",
                         f"  {build_facts.RESTORED_HEADING}:"]
    said = lines[3]
    assert said.startswith("    - tests/\\`rm -rf\\`\\[x\\](https\\://evil.invalid) "
                           "&lt;script&gt;alert(1)&lt;/script&gt;.py: restored")
    assert lines[4].startswith("  Results: the run folder")
    ending.say(run)
    ending.say(run)
    text = report.read_text()
    assert text.count("<!-- run-outcome -->") == 1
    assert f"> {said.strip()}\n" in text and text.index(said.strip()) < text.index("All done.")
    assert "<script" not in text and "](https://" not in text
    assert "`" not in text.replace("\\`", "")


def test_the_approved_tests_put_back_alone_stamp_the_report(tmp_path):
    """Without a build summary, the approved tests a step put back still reach the ending
    and the top of the report."""
    run = _finished_run(tmp_path)
    _write(run / "facts.json", {"x": 1, "approved_tests_restored": {"restorations": [
        {"file": "test_sub.py", "said": ""}]}})
    report = run / ending.FINAL_REPORT
    _write(report, "All done.\n")
    assert ending.ending(run).splitlines()[2] == (
        "    - test\\_sub.py: restored to the approved version")
    ending.say(run)
    assert report.read_text().startswith("<!-- run-outcome -->")


def test_a_new_run_in_a_reused_folder_forgets_the_old_item_scores(tmp_path, monkeypatch):
    """The spine writes item_records.json only when a run is done, so a new run in a reused
    folder that ends early must not show the earlier run's score."""

    class Stop(Exception):
        pass

    def _prepare(*args, **kwargs):
        assert not (workdir / "item_records.json").exists()
        raise Stop()

    from refactory_dsh import dsh_profile

    monkeypatch.setattr(interactive, "require_build", lambda *a, **k: None)
    monkeypatch.setattr(dsh_profile, "require", lambda *a, **k: None)
    monkeypatch.setattr(interactive, "prepare", _prepare)
    workdir = tmp_path / "run"
    _write(workdir / "item_records.json", [{"id": "a", "score": 1.0, "passed": True}])
    root = Path(interactive.__file__).resolve().parents[2]
    with pytest.raises(Stop):
        interactive.run("counting_pack/fixed_step", workdir=workdir, project=root, headless=True)
