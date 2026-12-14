"""The platform's own cases and the success author on each runtime's real entry point
(C58 v1, C55 v1).

A create run whose build reads pytest's exit code as its verdict: the platform's crash
case finds the crash it counts as a caught defect, never a send-back by itself but a
finding the judge accounts for, and the install says it is open; the success author, started before the first build, writes a
sealed case whose run is advice too; and a builder that rewrites its own failing case is
refused. The walker runs it through ``python -m refactory_dsh.create``; the spine through
``refactory run --mode create``, each node its own process, with the same scripted agents
(`parity_dsh.py`).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import test_create_runtimes as runtimes
from test_create_runtimes import BRIEF, RUNTIMES, World
from test_platform_cases import BUGGY, FIXED, NAIVE_DETECTOR, _folder, tool_files
from tests_support import render

pytestmark = runtimes.pytestmark
NAME = "suite_detector"
FIRST = tool_files(NAIVE_DETECTOR, case_repo=FIXED, name=NAME)
#: The success author's case (C55, advisory): the defect in a module of a package rather
#: than at the root, which the detector must still catch; its oracle reads the verdict.
VERDICT_ORACLE = (
    "import json, os, sys\nfrom pathlib import Path\n"
    "found = sorted(Path(os.environ['CASE_SUBJECT']).rglob('verdict.json'))\n"
    "sys.exit(0 if found and json.loads(found[0].read_text()).get('caught') is True else 1)\n")
NESTED = {"pkg/__init__.py": "", "pkg/calc.py": BUGGY["calc.py"],
          "tests/test_calc.py": BUGGY["tests/test_calc.py"].replace("from calc", "from pkg.calc")}
CASE = {"cases/nested/oracle.py": VERDICT_ORACLE,
        "cases/nested/case.json": json.dumps({
            "id": "nested", "output": "writes_report", "family": "other_form",
            "brief_quote": "a failing test of the repository is caught",
            "form": "the defect in a module of a package", "knobs": {"repo": "input/repo"},
            "subject": "result",
            "validate": [{"subject": "refs/right", "expect": "pass"},
                         {"subject": "refs/wrong", "expect": "fail"}]}),
        "cases/nested/refs/right/verdict.json": '{"caught": true}',
        "cases/nested/refs/wrong/verdict.json": '{"caught": false}',
        **{f"cases/nested/input/repo/{rel}": text for rel, text in NESTED.items()}}
DESIGN = (runtimes.DESIGN_ANSWER + "\n## Success check\nCondition: a failing test of the "
          "repository is caught\n- writes_report: the verdict\n")
#: The judge: silent on the crash case's finding first, so it is asked again
#: (`design_ops.read_overwatch`); then it sets the finding (P1) aside with the case it
#: re-ran, and the run goes on to install.
SET_ASIDE = json.dumps({"verdict": "pass", "must_fix": [], "follow_ups": [], "dismissed": [{
    "finding_id": "P1", "source": "platform_cases", "finding": "crash",
    "why": "a detector reports a failing suite; a crashing suite fails",
    "rerun": "refactory run --case crash -> exit 1, mode stopped on the crash"}]})
SCRIPT = {**runtimes.SCRIPT,
          "synthesize_strategy": [runtimes.strategy_answer(NAME)],
          "design": [DESIGN],
          "success_author": [{"text": "cases written", "files": CASE}],
          "emit": [render(FIRST)],
          "overwatch": [runtimes.SCRIPT["overwatch"][0],
                        {**runtimes.SCRIPT["overwatch"][0], "text": SET_ASIDE}]}


def _knobs(world: World) -> list[str]:
    sample = _folder(world.base / "person-repo", BUGGY)
    return ["--knob", f"sample_knobs={json.dumps([f'repo={sample}'])}",
            "--knob", "requires_input=repo"]


def _flags(world: World) -> list[str]:
    return ["--name", NAME, "--single", "--workdir", str(world.run), "--omit-steering",
            *_knobs(world)]


@pytest.fixture(scope="module")
def worlds(tmp_path_factory: pytest.TempPathFactory) -> dict[str, World]:
    root = tmp_path_factory.mktemp("platform-cases")
    made = {}
    failures = []
    for runtime in RUNTIMES:
        world = made[runtime] = World(root / runtime)
        (world.dsh / "scenario.json").write_text(json.dumps(SCRIPT))
        if runtime == "walker":
            done = world.call([runtimes.PYTHON, "-m", "refactory_dsh.create", "--brief", BRIEF,
                               *_flags(world), "--verdict", "gate_strategy=proceed"])
        else:
            done = world.call([runtimes.REFACTORY, "run", BRIEF, "--mode", "create",
                               "--headless", *_flags(world)])
        world.done = done
        if done.returncode != 0:
            log = world.base / "commands.log"
            failures.append(f"{runtime}: exit {done.returncode}\n"
                            f"{log.read_text()[-6000:] if log.exists() else ''}")
    if failures:
        pytest.fail("\n\n".join(failures), pytrace=False)
    return made


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_crash_counted_as_caught_is_a_finding_the_judge_accounts_for_on_each_runtime(
        worlds, runtime):
    """The platform's crash case found the detector wrong: never a send-back by itself
    (the self-check passed, one build), but a finding of the round (P1) the judge had to
    account for. Silent, it was asked again; it set the finding aside with the case it
    re-ran, and the package installed saying so, never "all checks passed"."""
    world = worlds[runtime]
    nodes = [call["node"] for call in world.calls()]
    assert nodes.count("emit") == 1, nodes
    records = [json.loads(line) for line in
               (world.run / "self-check-record.jsonl").read_text().splitlines()]
    assert [(r["outcome"], r.get("stage")) for r in records] == [("pass", "pass")]
    receipt = json.loads((world.run / "platform-cases.json").read_text())
    statuses = {case["family"]: case["status"] for case in receipt["cases"]}
    assert statuses["crash"] == "finding" and receipt["advisory"] is True, receipt
    synthesis = (world.run / "reviews" / "qa-synthesized.md").read_text()
    assert "- crash: finding" in synthesis
    assert "- P1 (platform_cases): BLOCKING: platform-cases.json: the platform's crash case" \
        in synthesis, synthesis
    judged = [call for call in world.calls() if call["node"] == "overwatch"]
    assert len(judged) == 2, [call["node"] for call in world.calls()]
    assert "- P1: BLOCKING: platform-cases.json: the platform's crash case" in \
        judged[1]["prompt"]
    # The cases ran outside the run directory, and their folders are gone.
    for case in receipt["cases"]:
        if case.get("workdir"):
            assert not Path(case["workdir"]).is_relative_to(world.run)
            assert not Path(case["workdir"]).exists()
    created = json.loads((world.run / "create.json").read_text())
    assert created["installed"] is True
    [open_case] = created["open_platform_cases"]
    assert open_case.startswith("crash (the check beside the reviews): with every module")
    # The ending says it on each runtime (`ending.checks_line`), and so does the spine's
    # last line (`interactive.run_summary`); never "all checks passed".
    lines = (world.done.stderr + "\n" + world.done.stdout).splitlines()
    receipt = world.run / "platform-cases.json"
    done = next(line for line in lines if line.startswith("refactory: Done. "))
    assert f"an open platform-case finding: crash, see {receipt}" in done, done
    last = [line for line in lines if line.startswith(f"refactory: package {NAME} installed")]
    assert all(line.startswith(f"refactory: package {NAME} installed with an open "
                               f"platform-case finding: crash, see {receipt} (")
               for line in last), last
    assert last or runtime == "walker", lines[-10:]
    assert not any("all checks passed" in line for line in lines)


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_the_success_author_writes_sealed_cases_that_run_as_advice(worlds, runtime):
    """Started before the first build on each runtime, the author worked outside the run
    directory from the brief and the approved condition, never the package; its case ran
    on the tool beside the reviews, as advice."""
    world = worlds[runtime]
    calls = [call for call in world.calls() if call["node"] == "success_author"]
    assert len(calls) == 1, [call["node"] for call in world.calls()]
    prompt = calls[0]["prompt"]
    assert "a failing test of the repository is caught" in prompt
    assert "OUTCOMES" not in prompt and "def work" not in prompt
    assert not Path(calls[0]["cwd"]).resolve().is_relative_to(world.run.resolve())
    brief = json.loads((world.run / "brief.json").read_text())
    assert brief["output_kind"] == "writes_report"
    receipt = json.loads((world.run / "authored-cases.json").read_text())
    assert receipt["advisory"] is True, receipt
    assert [(row["id"], row["status"]) for row in receipt["cases"]] == [("nested", "pass")]
    # Nothing of the sealed case is in the run directory.
    assert not (world.run / "authored-cases").exists()
    assert "refs/right" not in json.dumps(receipt)


# ── a builder-declared case that found a defect is locked, on each runtime ────────────

from refactory_dsh import adversarial  # noqa: E402
from test_empty_input_check import PLATE_ADVERSARIAL, REFUSES, plate_files  # noqa: E402
from test_package_check import COUNTS_ANY_FILE  # noqa: E402

PLATES = "plate_counter"
_CASE = json.loads(PLATE_ADVERSARIAL)[0]
LOCK_SCRIPT = {**runtimes.SCRIPT,
               "synthesize_strategy": [runtimes.strategy_answer(PLATES)],
               "emit": [render(plate_files(PLATES, COUNTS_ANY_FILE)),
                        render({adversarial.FILE: json.dumps([{**_CASE, "expect": "no_success",
                                                               "why": "notes are fine"}])}),
                        render({"ops.py": plate_files(PLATES, REFUSES)["ops.py"],
                                adversarial.FILE: PLATE_ADVERSARIAL})]}


@pytest.fixture(scope="module")
def lock_worlds(tmp_path_factory: pytest.TempPathFactory) -> dict[str, World]:
    root = tmp_path_factory.mktemp("adversarial-locks")
    made, failures = {}, []
    for runtime in RUNTIMES:
        world = made[runtime] = World(root / runtime)
        (world.dsh / "scenario.json").write_text(json.dumps(LOCK_SCRIPT))
        plates = world.base / "plates"
        plates.mkdir()
        (plates / "p1.csv").write_text("well,value\nA1,0.1\nA2,0.2\n")
        flags = ["--name", PLATES, "--single", "--workdir", str(world.run), "--omit-steering",
                 "--knob", f"sample_knobs={json.dumps([f'input_dir={plates}'])}",
                 "--knob", "requires_input=input_dir"]
        if runtime == "walker":
            done = world.call([runtimes.PYTHON, "-m", "refactory_dsh.create", "--brief", BRIEF,
                               *flags, "--verdict", "gate_strategy=proceed"])
        else:
            done = world.call([runtimes.REFACTORY, "run", BRIEF, "--mode", "create",
                               "--headless", *flags])
        if done.returncode != 0:
            log = world.base / "commands.log"
            failures.append(f"{runtime}: exit {done.returncode}\n"
                            f"{log.read_text()[-6000:] if log.exists() else ''}")
    if failures:
        pytest.fail("\n\n".join(failures), pytrace=False)
    return made


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_rewritten_failing_case_is_refused_on_each_runtime(lock_worlds, runtime):
    world = lock_worlds[runtime]
    records = [json.loads(line) for line in
               (world.run / "self-check-record.jsonl").read_text().splitlines()]
    assert [(r["outcome"], r.get("stage")) for r in records] == [
        ("fixup_inline", "adversarial"), ("fixup_inline", "structure"), ("pass", "pass")]
    third = [call for call in world.calls() if call["node"] == "emit"][2]["prompt"]
    assert f"the case {_CASE['name']!r} was changed, but {adversarial.LOCKED}" in third
    assert json.loads((world.run / adversarial.LOCKS).read_text()).keys() == {_CASE["name"]}
    assert json.loads((world.run / "create.json").read_text())["installed"] is True


# ── a wrong case changed with a dispute note, accepted, on each runtime (rc5 C2) ───────

from test_adversarial_locks import ACCEPT, C2_CASE, C2_CHANGE  # noqa: E402

_C2_NOTE = {f"{adversarial.DISPUTES}/{C2_CASE['name']}.json": json.dumps({
    "case": C2_CASE["name"], "why": "a correct mode reads swapped columns",
    "evidence": "the mode's summary.json on the case: rows 1"})}
DISPUTE_SCRIPT = {**runtimes.SCRIPT,
                  "synthesize_strategy": [runtimes.strategy_answer(PLATES)],
                  "emit": [render({**plate_files(PLATES, REFUSES),
                                   adversarial.FILE: json.dumps([_CASE, C2_CASE]),
                                   "fixtures/swapped/plate.csv": "value,well\n0.1,A1\n"}),
                           render({**C2_CHANGE, **_C2_NOTE})],
                  "overwatch": [{"text": ACCEPT, "judge": "intent_audit"}]}


@pytest.fixture(scope="module")
def dispute_worlds(tmp_path_factory: pytest.TempPathFactory) -> dict[str, World]:
    root = tmp_path_factory.mktemp("adversarial-disputes")
    made, failures = {}, []
    for runtime in RUNTIMES:
        world = made[runtime] = World(root / runtime)
        (world.dsh / "scenario.json").write_text(json.dumps(DISPUTE_SCRIPT))
        plates = world.base / "plates"
        plates.mkdir()
        (plates / "p1.csv").write_text("well,value\nA1,0.1\nA2,0.2\n")
        flags = ["--name", PLATES, "--single", "--workdir", str(world.run), "--omit-steering",
                 "--knob", f"sample_knobs={json.dumps([f'input_dir={plates}'])}",
                 "--knob", "requires_input=input_dir"]
        if runtime == "walker":
            done = world.call([runtimes.PYTHON, "-m", "refactory_dsh.create", "--brief", BRIEF,
                               *flags, "--verdict", "gate_strategy=proceed"])
        else:
            done = world.call([runtimes.REFACTORY, "run", BRIEF, "--mode", "create",
                               "--headless", *flags])
        if done.returncode != 0:
            log = world.base / "commands.log"
            failures.append(f"{runtime}: exit {done.returncode}\n"
                            f"{log.read_text()[-6000:] if log.exists() else ''}")
    if failures:
        pytest.fail("\n\n".join(failures), pytrace=False)
    return made


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_wrong_case_changed_with_a_note_goes_to_the_judge_and_stands_on_each_runtime(
        dispute_worlds, runtime):
    """The workspace builder changes rc5 C2's wrong case with a dispute note: no refusal,
    the judge is given it to rule on, accepts it, and the delivery says so."""
    world = dispute_worlds[runtime]
    records = [json.loads(line) for line in
               (world.run / "self-check-record.jsonl").read_text().splitlines()]
    assert [(r["outcome"], r.get("stage")) for r in records] == [
        ("fixup_inline", "adversarial"), ("pass", "pass")]
    # The judge reads the round's findings from the QA synthesis, one of its declared
    # inputs (`build_loop._OVERWATCH_FULL_HEAD`); the dispute is listed there by its id.
    judge = next(call for call in world.calls() if call["node"] == "overwatch")
    qa_synthesis = (world.run / "reviews" / "qa-synthesized.md").resolve()
    assert json.dumps(str(qa_synthesis)) in judge["prompt"]
    synthesis = qa_synthesis.read_text()
    findings = synthesis.split("## Findings to account for", 1)[1]
    assert f"- D1 (builder): BLOCKING: {adversarial.DISPUTES}/{C2_CASE['name']}.json" in findings
    assert adversarial.rulings(world.run)[C2_CASE["name"]]["ruling"] == adversarial.ACCEPTED
    assert json.loads((world.run / "create.json").read_text())["installed"] is True
    delivered = (world.run / "delivery.md").read_text()
    assert f"{C2_CASE['name']!r} changed: a correct mode reads swapped columns" in delivered
