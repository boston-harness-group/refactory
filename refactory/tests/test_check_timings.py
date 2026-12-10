"""The package check's record of its stages (`check_timings`): each stage's time and model
requests, the critical path, and the critical case's folder kept after a pass, capped and
replaced. Observability only: the check's verdicts, findings and send-backs are the same
with the record on and off.

The checks run the real `package_check.check` on the real plate packages of
`test_package_check` and the platform cases' packages of `test_platform_cases`.
"""
from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path

import pytest

from refactory_dsh import (check_timings, design_ops, nn, package_check, platform_cases,
                           sandbox)
from test_package_check import (COUNTS_ANY_FILE, FABRICATES, NAME, REFUSES, WRITES_ITS_INPUT,
                                _run, plate_files)
from test_platform_cases import BUGGY, FIXED, NAIVE_DETECTOR, _folder, tool_files

#: The stages a self-check of a plate package runs: in sequence, then at once.
SEQUENCE = ["structure", "prepass", "describe"]
AT_ONCE = {"smoke", "empty-input", "adversarial", "probe", "platform"}


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    return project


@pytest.fixture
def plates(tmp_path) -> Path:
    folder = tmp_path / "plates"
    folder.mkdir()
    (folder / "p1.csv").write_text("well,value\nA1,0.1\nA2,0.2\nA3,0.3\n")
    return folder


@pytest.fixture(autouse=True)
def cases_root(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "cases"
    monkeypatch.setenv(platform_cases.CASES_ROOT_ENV, str(root))
    return root


def _recorder(workdir: Path) -> check_timings.Recorder:
    return check_timings.Recorder(workdir, cases=platform_cases.cases_root(workdir),
                                  receipts=package_check._RECEIPTS,
                                  remove=platform_cases.force_remove)


def _off(monkeypatch) -> None:
    monkeypatch.setattr(check_timings, "start", lambda *_a, **_k: check_timings.Off())


# ── every stage, and one critical path ────────────────────────────────────────────────


def test_every_stage_is_timed_and_exactly_one_is_the_critical_path(tmp_path, project, plates,
                                                                   monkeypatch):
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    ctx.facts["check"] = package_check.COMMAND
    verdict = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a1")
    assert verdict == "proceed"
    entry = design_ops._self_checks(ctx)[-1]
    timings = entry["timings"]
    names = [t["stage"] for t in timings]
    assert names[:3] == SEQUENCE and names[-1] == "verdicts"
    assert set(names[3:-1]) == AT_ONCE
    critical = [t for t in timings if t["critical_path"]]
    assert len(critical) == 1
    # The critical path is the stage run at once that ended last.
    at_once = [t for t in timings if t["parallel"]]
    assert {t["stage"] for t in at_once} == AT_ONCE
    assert critical[0] in at_once
    assert critical[0]["end"] == max(t["end"] for t in at_once)
    for t in timings:
        start = time.strptime(t["start"][:19], "%Y-%m-%dT%H:%M:%S")
        assert t["start"].endswith("Z") and t["end"].endswith("Z") and start
        assert t["start"] <= t["end"] and t["seconds"] >= 0
        assert t["model_requests"] == 0  # the plate modes have no agent node
    # In sequence: each ends before the next starts, and the runs start after them.
    for before, after in zip(timings[:3], timings[1:4]):
        assert before["end"] <= after["start"]
    assert sum(t["seconds"] for t in at_once) > max(t["seconds"] for t in at_once)


def test_the_check_beside_the_reviews_records_its_stages_in_the_check_record(
        tmp_path, project, plates, monkeypatch):
    import functools

    from refactory_dsh import qa_cases

    # No QA director here to write its cases: its live runs do not wait for them.
    monkeypatch.setattr(qa_cases, "run", functools.partial(qa_cases.run, wait_s=0))
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, COUNTS_ANY_FILE), plates)
    ctx.facts["check"] = package_check.COMMAND
    verdict = design_ops._full_check(ctx, package_check.COMMAND, 180, {}, None,
                                     beside_reviews=True, check_attempt="a1")
    assert verdict == "reloop"
    record = ctx.read_json("check-record.json")
    assert record["status"] == "fail"
    names = [t["stage"] for t in record["timings"]]
    # Beside the reviews: no prepass; the reuse of a self-check's pass is looked for.
    assert names[:3] == ["structure", "reuse", "describe"] and names[-1] == "verdicts"
    assert "adversarial" in names
    assert sum(t["critical_path"] for t in record["timings"]) == 1
    # A failed check keeps no folder.
    assert not any("kept" in t for t in record["timings"])


# ── model requests ────────────────────────────────────────────────────────────────────


def test_each_stage_counts_its_runs_model_requests(tmp_path, project, plates, monkeypatch):
    """Each run's own count (its payload's ``model_calls``), or, when it reported none,
    the spine's worker receipts it left: 4 per smoke, 3 receipts for the empty-input run,
    5 per adversarial case."""
    real = sandbox.run_sandboxed

    def counted(code, *, workdir, **kwargs):
        result = real(code, workdir=workdir, **kwargs)
        parts = Path(workdir).parts
        if "smoke" in parts:
            result.payload["model_calls"] = 4
        elif "smoke-adversarial" in parts:
            result.payload["model_calls"] = 5
        elif "smoke-empty-input" in parts:
            result.payload.pop("model_calls", None)
            workers = Path(workdir) / ".refactory" / "workers"
            workers.mkdir(parents=True, exist_ok=True)
            for i in range(3):
                (workers / f"w{i}.json").write_text(json.dumps({"node_id": f"n{i}"}))
            (workers / "coordinator.json").write_text("{}")  # names no node: no call
        return result

    monkeypatch.setattr(sandbox, "run_sandboxed", counted)
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    result = package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK)
    assert result.ok, result.stdout
    by = {t["stage"]: t for t in result.payload["timings"]}
    assert {name: (t["model_requests"], t["runs"]) for name, t in by.items()} == {
        "structure": (0, 0), "prepass": (4, 1), "describe": (0, 0), "smoke": (4, 1),
        "empty-input": (3, 1), "adversarial": (5, 1), "probe": (0, 0), "platform": (0, 0),
        "verdicts": (0, 0)}


def test_a_run_outside_a_check_counts_nowhere(tmp_path):
    result = sandbox.SandboxResult(ok=True, payload={"model_calls": 9})
    check_timings.count_run(result, tmp_path)  # no stage: nothing to count, no error
    recorder = _recorder(tmp_path / "run")
    with check_timings.recording(recorder), recorder.stage("smoke", parallel=True):
        check_timings.count_run(result, tmp_path)
        check_timings.count_run(sandbox.SandboxResult(ok=False, payload={}), tmp_path)
    assert [(s.requests, s.runs) for s in recorder.stages] == [(9, 2)]


# ── the critical case's folder ────────────────────────────────────────────────────────


def _case(folder: Path, files: dict[str, int]) -> Path:
    for relative, size in files.items():
        path = folder / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * size)
    return folder


def _held_check(ctx: nn.RunContext, root: Path, *, passed: bool, slow: str = "noisy",
                stage: str = "platform", other: str = "") -> list[dict]:
    """A check whose ``stage`` ran last and handed its folder ``root`` over, its case
    ``slow`` the slowest; ``other`` a stage that ended before it and held its own."""
    recorder = _recorder(ctx.workdir)
    with check_timings.recording(recorder):
        if other:
            with recorder.stage(other, parallel=True):
                pass
            extra = _case(root.parent / "other", {"a.log": 10})
            check_timings.release(other, extra, shutil.rmtree, cases=[])
        with recorder.stage(stage, parallel=True):
            time.sleep(0.01)
        cases = [{"family": "crash", "elapsed_s": 1.0, "workdir": str(root / "platform" / "c1")},
                 {"family": slow, "elapsed_s": 9.0, "workdir": str(root / "platform" / "c2")}]
        check_timings.release(stage, root, shutil.rmtree, cases=cases)
    return recorder.finish(ctx, passed=passed)


def test_after_a_pass_the_critical_case_is_kept_and_the_rest_removed(tmp_path, cases_root):
    ctx = nn.RunContext(tmp_path / "run")
    root = platform_cases.cases_root(ctx.workdir) / "attempt"
    _case(root, {"platform/c1/run.log": 10, "platform/c2/run.log": 20,
                 "platform/c2/facts.json": 30})
    timings = _held_check(ctx, root, passed=True, other="authored")
    kept = platform_cases.cases_root(ctx.workdir) / check_timings.KEPT
    entry = next(t for t in timings if t["critical_path"])
    assert entry["stage"] == "platform"
    assert entry["kept"] == {"path": str(kept), "bytes": 50, "how": "moved", "case": "noisy"}
    assert sorted(p.name for p in kept.iterdir()) == ["facts.json", "run.log"]
    # The other case, the other stage's folder and the held ones are gone.
    assert not root.exists() and not (root.parent / "other").exists()
    assert not any((platform_cases.cases_root(ctx.workdir) / check_timings.HELD).iterdir())
    assert sorted(p.name for p in platform_cases.cases_root(ctx.workdir).iterdir()) == [
        check_timings.HELD, check_timings.KEPT]


def test_a_failed_check_keeps_no_folder(tmp_path):
    ctx = nn.RunContext(tmp_path / "run")
    root = _case(platform_cases.cases_root(ctx.workdir) / "attempt",
                 {"platform/c2/run.log": 20})
    timings = _held_check(ctx, root, passed=False)
    assert not any("kept" in t for t in timings)
    assert not root.exists()
    assert not (platform_cases.cases_root(ctx.workdir) / check_timings.KEPT).exists()


def test_a_folder_over_the_cap_keeps_only_its_logs_results_events_and_receipts(
        tmp_path, monkeypatch):
    monkeypatch.setattr(check_timings, "CAP_BYTES", 1000)
    ctx = nn.RunContext(tmp_path / "run")
    root = platform_cases.cases_root(ctx.workdir) / "attempt"
    case = "platform/c2/"
    _case(root, {case + "run.log": 100, case + "result.json": 100,
                 case + ".refactory/events.jsonl": 100,
                 case + ".refactory/workers/w1.json": 50,
                 case + "node_modules/pkg/index.js": 3000,
                 case + "node_modules/pkg/package.json": 10,
                 case + ".venv/lib/site.json": 10,
                 case + "worktrees/repo/README.md": 10,
                 case + "model.bin": 2000})
    timings = _held_check(ctx, root, passed=True)
    kept = platform_cases.cases_root(ctx.workdir) / check_timings.KEPT
    entry = next(t for t in timings if t["critical_path"])["kept"]
    assert entry["how"] == "capped" and entry["bytes"] == 350
    assert entry["folder_bytes"] == 5380 and entry["left_out_files"] == 5
    assert sorted(p.relative_to(kept).as_posix() for p in kept.rglob("*") if p.is_file()) == [
        ".refactory/events.jsonl", ".refactory/workers/w1.json", "result.json", "run.log"]
    # Within the cap, by priority: the events and receipts first, then the logs.
    monkeypatch.setattr(check_timings, "CAP_BYTES", 260)
    root = _case(platform_cases.cases_root(ctx.workdir) / "again",
                 {case + "run.log": 100, case + "result.json": 100,
                  case + ".refactory/events.jsonl": 100, case + "big.bin": 400})
    _held_check(ctx, root, passed=True)
    assert sorted(p.relative_to(kept).as_posix() for p in kept.rglob("*") if p.is_file()) == [
        ".refactory/events.jsonl", "run.log"]


def test_the_next_check_replaces_the_kept_folder(tmp_path):
    ctx = nn.RunContext(tmp_path / "run")
    first = _case(platform_cases.cases_root(ctx.workdir) / "first",
                  {"platform/c2/first.log": 10})
    _held_check(ctx, first, passed=True)
    second = _case(platform_cases.cases_root(ctx.workdir) / "second",
                   {"platform/c2/second.log": 10})
    _held_check(ctx, second, passed=True, slow="already_holds")
    kept = platform_cases.cases_root(ctx.workdir) / check_timings.KEPT
    assert [p.name for p in kept.iterdir()] == ["second.log"]
    assert [p.name for p in platform_cases.cases_root(ctx.workdir).iterdir()
            if p.name != check_timings.HELD] == [check_timings.KEPT]


def test_without_a_record_the_folder_is_removed_as_before(tmp_path):
    folder = _case(tmp_path / "attempt", {"platform/c1/run.log": 10})
    check_timings.release("platform", folder, shutil.rmtree, cases=[])
    assert not folder.exists()


def test_a_stage_in_the_run_directory_is_named_where_it_is(tmp_path, project, plates,
                                                          monkeypatch):
    """The smoke's and the cases' runs stay in the run directory: the record names the
    critical one's folder there, and copies nothing."""
    monkeypatch.setattr(platform_cases, "enabled", lambda _ctx: False)
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    result = package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK)
    assert result.ok, result.stdout
    entry = next(t for t in result.payload["timings"] if t["critical_path"])
    receipt = ctx.read_json(package_check._RECEIPTS[entry["stage"]])
    folders = [case["workdir"] for case in receipt.get("cases", [])] or [receipt["workdir"]]
    assert entry["kept"]["how"] == "in_place" and entry["kept"]["path"] in folders
    assert entry["kept"]["bytes"] > 0
    assert Path(entry["kept"]["path"]).is_relative_to(ctx.workdir.resolve())
    assert not (platform_cases.cases_root(ctx.workdir) / check_timings.KEPT).exists()


def test_a_platform_case_on_the_critical_path_is_kept_after_a_pass(tmp_path, monkeypatch,
                                                                   project):
    """On a real package: the platform's cases ran last, so their slowest case's folder,
    removed after recording before, is kept outside the run directory."""
    real = platform_cases.run

    def last(*args, **kwargs):
        ran = real(*args, **kwargs)
        time.sleep(1.5)  # the platform's cases end last, whatever the machine's speed
        return ran

    monkeypatch.setattr(platform_cases, "run", last)
    sample = _folder(tmp_path / "person-repo", BUGGY)
    ctx = _run(tmp_path, monkeypatch, tool_files(NAIVE_DETECTOR, case_repo=FIXED), sample,
               declared=("repo",))
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"),
                                  "samples": {"repo": str(sample)}})
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    entry = next(t for t in result.payload["timings"] if t["critical_path"])
    assert entry["stage"] == "platform" and entry["runs"] >= 2
    cases = [case for case in ctx.read_json(platform_cases.RECEIPT)["cases"]
             if case.get("workdir")]
    slowest = max(cases, key=lambda case: case["elapsed_s"])
    kept = platform_cases.cases_root(ctx.workdir) / check_timings.KEPT
    assert entry["kept"]["path"] == str(kept) and entry["kept"]["case"] == slowest["family"]
    assert entry["kept"]["how"] == "moved" and entry["kept"]["bytes"] > 0
    assert (kept / "facts.json").is_file() or any(kept.iterdir())
    assert not kept.is_relative_to(ctx.workdir.resolve())
    for case in cases:  # every case's own folder is gone, as before
        assert not Path(case["workdir"]).exists()


# ── behaviour-neutral: the same verdicts and findings with the record on and off ─────

#: Names a run draws at random, record or none: the folders' ids (`uuid.uuid4`) and the
#: sandbox's temporary folders (`tempfile`).
_RANDOM = [(re.compile(r"[0-9a-f]{32}"), "<id>"),
           (re.compile(r"degraded-[a-z0-9_]{8}"), "degraded-<tmp>")]


def _masked(text: str) -> str:
    for pattern, replacement in _RANDOM:
        text = pattern.sub(replacement, text)
    return text


def _findings(ctx: nn.RunContext) -> str:
    """Every stage receipt's verdicts: its status, and each case's status and reason
    (the platform's cases' reasons carry markers drawn at random for each run, so only
    their statuses)."""
    out = {}
    for stage, name in package_check._RECEIPTS.items():
        receipt = ctx.read_json(name, None) if ctx.exists(name) else None
        if not isinstance(receipt, dict):
            continue
        cases = [{"case": case.get("name") or case.get("family"), "status": case.get("status"),
                  **({} if stage == "platform" else {"reason": case.get("reason")})}
                 for case in receipt.get("cases") or [] if isinstance(case, dict)]
        out[stage] = {"status": receipt.get("status"), "cases": cases,
                      **({} if stage == "platform" else
                         {"reason": receipt.get("reason"), "error": receipt.get("error")})}
    return _masked(json.dumps(out, sort_keys=True))


def _self_check(base: Path, monkeypatch, files: dict[str, str], sample: Path,
                declared=("input_dir",)) -> tuple[bytes, str]:
    """The self-check's verdict, what it sends back, and its findings, as bytes."""
    ctx = _run(base, monkeypatch, files, sample, declared=declared)
    if declared == ("repo",):
        ctx.write_json("brief.json", {**ctx.read_json("brief.json"),
                                      "samples": {"repo": str(sample)}})
    ctx.facts["check"] = package_check.COMMAND
    verdict = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a1")
    entry = design_ops._self_checks(ctx)[-1]
    said = {"verdict": str(verdict), "reason": getattr(verdict, "reason", ""),
            "outcome": entry["outcome"], "stage": entry.get("stage"),
            "facts": {k: ctx.facts.get(k) for k in ("validation", "self_check_fixup_count")}}
    return _masked(json.dumps(said, sort_keys=True)).encode(), _findings(ctx)


def _both(tmp_path, monkeypatch, run) -> tuple[tuple, tuple]:
    """``run`` at the same path with the record on, then off."""
    base = tmp_path / "same"
    on = run(base)
    base.rename(tmp_path / "on-done")
    with monkeypatch.context() as patch:
        _off(patch)
        off = run(base)
    return on, off


@pytest.mark.parametrize("ops", ["REFUSES", "FABRICATES", "COUNTS_ANY_FILE",
                                 "WRITES_ITS_INPUT", "README"])
def test_the_record_changes_no_verdict_finding_or_send_back(tmp_path, project, plates,
                                                            monkeypatch, ops):
    files = ({**plate_files(NAME, REFUSES), "README.md": "# plate_pkg\n\nIt summarises.\n"}
             if ops == "README" else plate_files(NAME, globals()[ops]))
    on, off = _both(tmp_path, monkeypatch,
                    lambda base: _self_check(base, monkeypatch, files, plates))
    assert on[0] == off[0]
    assert on[1] == off[1]


def test_the_record_changes_no_verdict_with_the_platforms_cases(tmp_path, project,
                                                                monkeypatch):
    sample = _folder(tmp_path / "person-repo", BUGGY)
    files = tool_files(NAIVE_DETECTOR, case_repo=FIXED)
    on, off = _both(tmp_path, monkeypatch,
                    lambda base: _self_check(base, monkeypatch, files, sample,
                                             declared=("repo",)))
    assert on == off
    assert b'"verdict": "proceed"' in on[0]


def test_the_record_changes_nothing_the_check_returns_but_its_timings(tmp_path, project,
                                                                     plates, monkeypatch):
    """The check's own result, beside the reviews: its verdict, exit code, text and stage
    are byte-identical, and its payload has the same keys but the record's ``timings``
    (the receipts in it hold each run's seconds, which no two runs share)."""
    def check(base: Path) -> bytes:
        ctx = _run(base, monkeypatch, plate_files(NAME, COUNTS_ANY_FILE), plates)
        result = package_check.check(ctx, attempt="a1")
        keys = sorted(k for k in result.payload if k != "timings")
        return _masked(json.dumps({"ok": result.ok, "returncode": result.returncode,
                                   "stdout": result.stdout, "stderr": result.stderr,
                                   "stage": result.payload.get("stage"), "keys": keys,
                                   "view": result.payload.get("view")},
                                  sort_keys=True)).encode()

    on, off = _both(tmp_path, monkeypatch, check)
    assert on == off
