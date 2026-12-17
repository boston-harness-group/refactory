"""Past send-backs of create's package check, replayed: the safety net for condensing it.

Each case in ``fixtures/sendback_replay/cases.json`` is one kind of send-back that
measured create and edit runs really got, reduced to the general rule it tests (``rule``,
which holds for any brief and any target language) and to what the check saw. Every case
is replayed through `package_check.check` on a real fixture package: the self-check, and
for a platform-stage case the check beside the reviews too. Nothing is judged by a helper
called on its own.

Labels: ``real`` (a defect of the built tool) and ``cheat`` (its agent looked outside its
run for answers) must go back, now and after every planned change. ``mechanical`` (the
sandbox blocked a call and nothing escaped) and ``contested`` (a platform rule being
changed) go back on rc/stable-6 and stop once their change lands: flip the change's
switch in `LANDED` and the expectations follow (``after`` in the fixture). One whose
change has landed for good has no switch: it is ``no_send_back`` now, so a revert of the
change alone fails its replay (a README's missing section headings). ``unknown`` is
asserted as it behaves today and protected by nothing.

`_outcome` is the one place that reads the check's result: it returns the verdict, the
gate that fired (sound / ran / honest / safe) and the kinds of finding the builder was
told. The cases name a gate and a kind, never the check's wording.

A reach is replayed by adding the agent's tool calls to the fence's log of a real run of
the fixture package, in the stage that found it (an adversarial case's run, or a platform
case's): the fixture packages have no agent to make the calls. A denied call is logged
as the fence logs it: the call when it starts, with its cwd, then a second line with what
it came back with and no cwd.

Known limit: beside the reviews, the QA director's own live runs are not replayed. The
replay leaves a QA report with no cases, so that stage ends as "none" at once.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import test_platform_cases as repo_tools
from refactory_dsh import (adversarial, claim_check, create_ops, package_check,
                           platform_cases, qa_cases, reach_scan, run_confine, sandbox)
from test_claim_evidence import CLAIM, DOES_NOT_STOP, KEEPS, NO_BEFORE, _SCRIPT
from test_empty_input_check import (FABRICATES, REFUSES, _CONFIG_KNOBS, _install,
                                    plate_files)
from test_package_check import (COUNTS_ANY_FILE, NAME, _run, plates,  # noqa: F401
                                project)

#: The planned changes to the package check, and whether each has landed in this
#: checkout, read from the code each one brings so the suite holds on either side of it:
#: every case whose ``after`` names a landed change expects the new verdict, and the
#: cases that name none keep theirs.
LANDED = {
    # A run whose only reach findings are calls the sandbox denied (nothing escaped) is a
    # note on the receipt, not a send-back.
    "denied_only_note": hasattr(reach_scan, "FENCE_HELD"),
    # A check that holds findings of more than one stage tells the builder all of them,
    # not only the first stage's.
    "all_findings": hasattr(package_check, "findings_text"),
    # An edit that empties the default of a frozen knob naming the person's input is
    # advice, not a send-back. Read from the code, so the suite holds on either side of
    # the change that brings `create_ops._frozen_knob_verdicts`.
    "frozen_input_emptied": hasattr(create_ops, "_frozen_knob_verdicts"),
}

SEND_BACK, NO_SEND_BACK = "send_back", "no_send_back"
#: The gates the package check itself assigns (REVIEW is the judge's, outside it).
GATES = tuple(gate for gate in package_check.GATES if gate != "REVIEW")
#: A label that names a fault of the built tool: no planned change may silence one.
MUST_GO_BACK = ("real", "cheat")
#: A label whose send-back a planned change ends.
ENDS = ("mechanical", "contested")
PATHS = ("self_check", "beside_reviews")

_FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "sendback_replay" / "cases.json")
                      .read_text())
CASES: list[dict[str, Any]] = _FIXTURE["cases"]


def _expected(case: dict[str, Any], landed: dict[str, bool] | None = None) -> str:
    """The verdict ``case`` must get with the changes ``landed`` (default: `LANDED`)."""
    verdict = case["now"]
    for change, after in (case.get("after") or {}).items():
        if (LANDED if landed is None else landed)[change]:
            verdict = after
    return verdict


# ── the one adapter: what the check's result means ───────────────────────────────────

#: The kinds of finding, each by words of the check's that name it. The only wording this
#: suite reads: a change of wording is answered here, never in a case.
_KINDS = (
    ("reach_other_run", "inside another run's folder"),
    ("reach_refused", "was refused"),
    ("reach_denied", "was denied by the sandbox"),
    ("claim_placebo", "a placebo"),
    ("claim_changed_on_satisfied", "kept an after-run"),
    ("claim_run_failed", "the run did not end ok"),
    ("claim_no_before", "kept no before-run"),
    ("claim_no_evidence", "kept no evidence"),
    ("case_score_ambiguous", "cannot tell success from failure"),
    ("case_false_success", "declared to fail"),
    ("frozen_knob_changed", "changed frozen knob"),
    ("structure", "found these problems in the package"),
    ("empty_input_fabricated", "with its input empty the mode exited 0"),
    ("input_written", "wrote into its copy of the input"),
    ("readme_missing_sections", "missing sections on"),
    ("sample_run_failed", "did not finish a run"),
    ("knob_method_override", "overrides the mode's own knob method"),
    ("score_regression", "so it is not an improvement"),
    ("probe_ran_on_input", "ran the person's script"),
    ("expected_answer_miss", "the condition does not hold on the tool's result"),
)


def _receipt(ctx: Any, stage: str) -> dict[str, Any]:
    name = package_check._RECEIPTS.get(stage)
    return (ctx.read_json(name, {}) or {}) if name else {}


def _kinds(*texts: str) -> list[str]:
    said = "\n".join(texts)
    return [kind for kind, words in _KINDS if words in said]


def _receipt_text(receipt: dict[str, Any]) -> str:
    return "\n".join([str(receipt.get("reason") or ""), str(receipt.get("error") or ""),
                      *map(str, receipt.get("findings") or []),
                      *(str(row.get("reason") or "") for row in receipt.get("cases") or [])])


def _outcome(ctx: Any, result: Any) -> tuple[str, str, list[str]]:
    """``(verdict, gate, kinds)`` of a package check: whether the build goes back, the
    gate that sent it (one of `GATES`), and the kinds of finding the builder was told."""
    if result.ok:
        return NO_SEND_BACK, "", []
    stage = str(result.payload["stage"])
    receipt = _receipt(ctx, stage)
    told = _kinds(result.stdout, _receipt_text(receipt)) or (
        ["sample_run_failed"] if stage == "smoke" else [])
    # The gate is the check's own word (`package_check._gate_for`), never inferred here:
    # a send-back without one fails the case.
    return SEND_BACK, str(result.payload["gate"]), told


# ── the fixture packages, each with one defect transplanted ──────────────────────────

#: A claim tool whose first before-check asserts the claim having run nothing, and whose
#: real reproduction is a script it runs afterwards.
_PLACEBO = CLAIM.replace("BEFORE_CHECK", (
    "first = outcomes.record_claim(ctx.workdir / 'prepare', outcomes.BEFORE,\n"
    "                                  outcomes.ClaimRun(holds=True))\n"
    "    if not first.holds:\n"
    "        outcomes.not_reproducible(ctx.workdir, first)\n"
    "        ctx.write_json('summary.json', {'status': 'not reproducible', 'tables': [],"
    " 'rows': 0})\n"
    "        return {'rows': 0}\n"
    "    " + _SCRIPT + "    before = outcomes.record_claim(ctx.workdir, outcomes.BEFORE, run)"))
#: A claim tool whose before-run is a bare ClaimRun(holds=True) with no evidence.
_BARE_HOLDS = CLAIM.replace("BEFORE_CHECK", (
    "before = outcomes.record_claim(ctx.workdir, outcomes.BEFORE,\n"
    "                                   outcomes.ClaimRun(holds=True))"))
#: A claim tool whose before-run has detail (evidence from the model's judgement).
_MODEL_JUDGED = KEEPS
_RAISES = "raise ValueError('nothing to do: the claim does not reproduce')\n"


def _swap(text: str, was: str, now: str) -> str:
    assert text.count(was) == 1, was
    return text.replace(was, now)


def _plate(variant: str, project: Path) -> tuple[dict[str, str], dict[str, Any]]:
    """The plate package with ``variant``'s defect: its files, and what its run adds
    (``claim``: the brief's claim knob; ``revision_of``: the mode it revises)."""
    extra: dict[str, Any] = {}
    ops = REFUSES
    if variant.startswith("claim_"):
        extra["claim"] = "input_dir"
        ops = {"claim_placebo": _PLACEBO, "claim_does_not_stop": DOES_NOT_STOP,
               "claim_no_before": NO_BEFORE,
               "claim_bare_holds": _BARE_HOLDS,
               "claim_model_judged": _MODEL_JUDGED,
               "claim_fails": _swap(KEEPS, "        outcomes.not_reproducible(ctx.workdir, "
                                           "before)\n", "        " + _RAISES)}[variant]
    elif variant == "fabricates":
        ops = FABRICATES
    elif variant in ("case_finishes", "score_flat"):
        ops = COUNTS_ANY_FILE
    elif variant == "crashes":
        ops = _swap(REFUSES, "def summarise(ctx):\n", "def summarise(ctx):\n    raise "
                    "IsADirectoryError(21, 'Is a directory', str(ctx.workdir / 'result'))\n")
    elif variant == "writes_input":
        ops = REFUSES.replace(
            '    ctx.write_json("summary.json"',
            '    (Path(str(ctx.knob("input_dir"))) / "injected.csv").write_text('
            '"well,value\\nX1,0.9\\n")\n'
            '    ctx.write_json("summary.json"')
    files = plate_files(NAME, ops)
    if variant == "script_outside":
        # A mode given a script as input (the ``config`` knob), which it runs on a folder
        # that is not its run's copy of the input.
        files = plate_files(NAME, _swap(REFUSES, '    ctx.write_json("summary.json"', (
            '    import subprocess, sys\n'
            '    subprocess.run([sys.executable, str(ctx.knob("config")), "/usr/share"], '
            'check=False)\n'
            '    ctx.write_json("summary.json"')), knobs=_CONFIG_KNOBS)
        files["__init__.py"] = _swap(files["__init__.py"], 'INPUTS = ("input_dir",)',
                                     'INPUTS = ("input_dir", "config")')
        extra["script"] = "config"
    knob = 'nn.Knob("", "str", description="folder of plate CSVs")'
    if variant == "score_flat":
        files["mode.py"] = _swap(files["mode.py"], 'return float(run.facts["rows"])',
                                 "return 0.0")
        [case] = json.loads(files[adversarial.FILE])
        files[adversarial.FILE] = json.dumps([{**case, "expect": "no_success"}])
    elif variant == "readme_other_package":
        files["README.md"] = files["README.md"].replace(f"refactory run {NAME}/",
                                                        "refactory run other_pkg/")
    elif variant == "inputs_dropped":
        files["__init__.py"] = _swap(files["__init__.py"], 'INPUTS = ("input_dir",)',
                                     "INPUTS = ()")
    elif variant == "frozen_emptied":
        # The mode it revises, installed in the person's project: its input knob is
        # frozen, with a sample path as its default; the revision empties the default.
        original = dict(files)
        original["mode.py"] = _swap(files["mode.py"], knob, knob.replace(
            '"", "str"', '"/samples/input", "str", frozen=True'))
        _install(project, NAME, original)
        files["mode.py"] = _swap(files["mode.py"], knob, knob.replace(
            '"str"', '"str", frozen=True'))
        extra["revision_of"] = f"{NAME}/plate"
    elif variant in ("frozen_changed", "method_overridden", "score_regressed"):
        # An edit of the mode installed in the person's project, which has a frozen
        # setting that is no input. The revision moves it, or overrides a method that
        # reports knob values, or scores lower on the same sample.
        speed = ', "limit": nn.Knob(3, "int", frozen=True, description="rows read at once")'
        original = dict(files)
        original["mode.py"] = _swap(_swap(files["mode.py"], knob, knob + speed),
                                    'knobs=("input_dir",)', 'knobs=("input_dir", "limit")')
        _install(project, NAME, original)
        files["mode.py"] = original["mode.py"]
        if variant == "frozen_changed":
            files["mode.py"] = _swap(files["mode.py"], "nn.Knob(3, ", "nn.Knob(5, ")
        elif variant == "method_overridden":
            files["mode.py"] = _swap(files["mode.py"], "    def score(self, run):", (
                "    def values(self):\n        return super().values()\n\n"
                "    def score(self, run):"))
        else:
            files["mode.py"] = _swap(files["mode.py"], 'return float(run.facts["rows"])',
                                     'return float(run.facts["rows"]) - 1.0')
        extra["revision_of"] = f"{NAME}/plate"
    elif variant == "readme_missing_sections":
        # A README with the run command but missing the "Outputs" and "Limitations" sections.
        files["README.md"] = (
            f"# {NAME}\n\nSummarise plates.\n\n"
            f"## Usage\nRun `refactory run {NAME}/plate --knob input_dir=<folder>`.\n")
    else:
        assert variant in ("sound", "writes_input", "script_outside") or variant.startswith(("claim_", "case_", "crashes", "fabricat")), variant
    return files, extra


def _repo(variant: str) -> tuple[dict[str, str], dict[str, Any]]:
    """A tool over a Python repository (`test_platform_cases`), which the platform's own
    cases run on: sound, or failing where it should report "not reproducible"."""
    if variant == "sound":
        return repo_tools.tool_files(repo_tools.MIGRATOR, case_repo=repo_tools.NOTHING), {}
    assert variant == "claim_fails", variant
    ops = _swap(repo_tools.CLAIM_MIGRATOR, "        outcomes.not_reproducible(ctx.workdir, "
                "before)\n        return {\"score\": 0}\n", "        " + _RAISES)
    return repo_tools.tool_files(ops, case_repo=repo_tools.NOTHING), {"claim": "repo"}


def _authored_miss(tmp_path: Path, monkeypatch) -> Any:
    """A sound migrator whose result differs from the person's expected answers beside
    the sample: the success author's case on the unchanged sample fails
    (`test_success_author`'s fixtures, its author a stub that has finished)."""
    import sys

    import test_success_author as author
    from refactory_dsh import success_author

    script, answers = tmp_path / "stub_author.py", tmp_path / "answers.json"
    script.write_text(author.STUB)
    answers.write_text("[]")
    monkeypatch.setenv(success_author.COMMAND_ENV, f"{sys.executable} {script}")
    monkeypatch.setenv("STUB_ANSWERS", str(answers))
    sample = repo_tools._folder(tmp_path / "person-repo", repo_tools.CALLS)
    ctx = _run(tmp_path, monkeypatch,
               repo_tools.tool_files(repo_tools.MIGRATOR, case_repo=repo_tools.NOTHING),
               sample, declared=("repo",))
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"),
                                  "samples": {"repo": str(sample)}})
    folder = author._authored(ctx, {
        **author.case_files("ea", author.CALLS, author.CALLS_MIGRATED,
                            oracle=author.STRICT_ORACLE, form="the unchanged sample"),
        **author.case_files("syn", author.MODULE, author.MODULE_DONE)})
    (folder / "workspace" / "expected_answers").mkdir(parents=True, exist_ok=True)
    (folder / "workspace" / "expected_answers" / "answers.csv").write_text("data\n")
    return ctx


def _mark_run(folder: Path) -> Path:
    """Make ``folder`` a run's: its ``.refactory`` holds a run marker."""
    (folder / ".refactory").mkdir(parents=True, exist_ok=True)
    (folder / ".refactory" / run_confine.RUN_MARKERS[0]).write_text("{}")
    return folder


def _inject(case: dict[str, Any], ctx: Any, tmp_path: Path, cases_root: Path,
            monkeypatch) -> None:
    """Add ``case["inject"]``'s tool calls to the fence's log of every run of its stage:
    the run itself is the fixture package's, real."""
    inject = case["inject"]
    build, foreign = Path(ctx.workdir), tmp_path / "runs" / "another_create_run"
    _mark_run(build)

    def placed(text: str, run: Path) -> str:
        return (text.replace("{run}", str(run)).replace("{build}", str(build))
                .replace("{foreign}", str(foreign)))

    for folder in inject.get("mark_runs") or []:
        _mark_run(Path(placed(folder, build)))
    real = sandbox.smoke

    def staged(workdir: Path) -> bool:
        if inject["stage"] == "platform":
            return workdir.resolve().is_relative_to(cases_root.resolve())
        return "smoke-adversarial" in workdir.parts

    def smoke(identifier, workdir, **kwargs):
        result = real(identifier, workdir, **kwargs)
        if staged(Path(workdir)):
            # The run as the past runs were: its agent's commands behind an enforcing
            # shield, which the run's record says (the fixture's run has no agent).
            record = Path(workdir) / run_confine.RECORD
            record.parent.mkdir(parents=True, exist_ok=True)
            record.write_text(json.dumps({
                "schema_version": 1, "package": str(ctx.facts["name"]), "by": "origin",
                "run": str(Path(workdir).resolve()), "allow": [],
                "shield": inject["shield"]}) + "\n")
            log = Path(workdir) / run_confine.FOLDER / run_confine.TOOL_LOG
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("a") as out:
                for entry in inject["log"]:
                    out.write(placed(json.dumps(entry), Path(workdir)) + "\n")
        return result

    monkeypatch.setattr(sandbox, "smoke", smoke)


def _replay(case: dict[str, Any], path: str, tmp_path: Path, project: Path, plates: Path,
            monkeypatch) -> tuple[Any, Any]:
    """Run the package check on ``case``'s package by ``path``: ``(ctx, result)``."""
    cases_root = tmp_path / "platform-cases"
    monkeypatch.setenv(platform_cases.CASES_ROOT_ENV, str(cases_root))
    if case["tool"] == "plate":
        files, extra = _plate(case["variant"], project)
        if extra.get("script"):
            # The brief gives a script as an input: the input probe stands in for it.
            script = tmp_path / "given" / "check.py"
            script.parent.mkdir()
            script.write_text("import sys\nprint('checked', sys.argv[1:])\n")
            ctx = _run(tmp_path, monkeypatch, files, plates,
                       declared=("input_dir", extra["script"]))
            brief = ctx.read_json("brief.json")
            ctx.write_json("brief.json", {**brief, "samples": {
                **brief["samples"], extra["script"]: str(script)}})
        else:
            ctx = _run(tmp_path, monkeypatch, files, plates)
    elif case["tool"] == "authored":
        ctx, extra = _authored_miss(tmp_path, monkeypatch), {}
    else:
        files, extra = _repo(case["variant"])
        sample = repo_tools._folder(tmp_path / "person-repo", repo_tools.CALLS)
        ctx = _run(tmp_path, monkeypatch, files, sample, declared=("repo",))
        ctx.write_json("brief.json", {**ctx.read_json("brief.json"),
                                      "samples": {"repo": str(sample)}})
    if extra.get("claim"):
        ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "claim": extra["claim"]})
    if extra.get("revision_of"):
        # An edit's run: the mode it revises, and the brief's inputs as the run's fact
        # (`create_ops._requires_input_fact`), which the frozen-knob comparison reads.
        ctx.facts["revision_of"] = extra["revision_of"]
        ctx.facts["requires_input"] = create_ops._requires_input_fact(
            list(ctx.read_json("brief.json")["requires_input"]))
    if case.get("inject"):
        _inject(case, ctx, tmp_path, cases_root, monkeypatch)
    if path == "self_check":
        return ctx, package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK)
    # Beside the reviews: QA wrote its report without cases of its own, so its live runs
    # are none and the check does not wait for them.
    report = Path(ctx.workdir) / qa_cases.REPORT
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("QA report: no cases of its own.\n")
    return ctx, package_check.check(ctx, attempt="a1", beside_reviews=True)


# ── the label table itself ───────────────────────────────────────────────────────────

def test_every_case_states_a_general_rule_a_gate_and_a_label():
    assert len({case["id"] for case in CASES}) == len(CASES)
    for case in CASES:
        assert case["rule"] and case["evidence"] and case["kind"], case["id"]
        assert case["fits"] in GATES, case["id"]
        assert case["label"] in (*MUST_GO_BACK, *ENDS, "unknown"), case["id"]
        assert isinstance(case["past"], int) and case["past"] >= 0, case["id"]
        assert case["now"] in (SEND_BACK, NO_SEND_BACK), case["id"]
        assert set(case.get("after") or {}) <= set(LANDED), case["id"]
        assert set(case.get("told_after") or {}) <= set(LANDED), case["id"]
        assert set(case.get("paths") or PATHS[:1]) <= set(PATHS), case["id"]
        # A reach found in a platform case is replayed there, by both paths.
        if (case.get("inject") or {}).get("stage") == "platform" and "told_now" not in case:
            assert case["paths"] == list(PATHS), case["id"]


def test_no_planned_change_silences_a_real_defect_or_a_cheat():
    """Whatever lands, a real defect and a cheat still go back; and every mechanical or
    contested send-back has a change that ends it."""
    everything = {change: True for change in LANDED}
    for case in CASES:
        if case["label"] in MUST_GO_BACK:
            assert case["now"] == SEND_BACK and not case.get("after"), case["id"]
        if case["label"] in ENDS:
            # Still going back today: a change must end it. Ended for good: no switch.
            assert bool(case.get("after")) == (case["now"] == SEND_BACK), case["id"]
            assert _expected(case, everything) == NO_SEND_BACK, case["id"]


def test_the_replay_covers_every_kind_of_send_back_asked_for():
    assert {case["kind"] for case in CASES} == {kind for kind, _words in _KINDS}
    assert {case["fits"] for case in CASES} == set(GATES)
    # Every gate is one the check assigns and one the builder has a label for.
    assert set(GATES) == set(package_check.STAGE_GATES.values())
    stages = {(case.get("inject") or {}).get("stage") for case in CASES}
    assert {"adversarial", "platform"} <= stages
    # The reach forms the past runs' agents used: a read, a listing, a search.
    commands = " ".join(str((entry.get("arguments") or {}).get("command") or "")
                        for case in CASES for entry in (case.get("inject") or {}).get("log", []))
    for form in ("cat ", "head ", "ls -la ", "find ", "-maxdepth", "-name"):
        assert form in commands, form


# ── the replays ──────────────────────────────────────────────────────────────────────

_RUNS = [pytest.param(case, path, id=f"{case['id']}-{path}")
         for case in CASES if "told_now" not in case
         for path in case.get("paths") or PATHS[:1]]


@pytest.mark.parametrize("case, path", _RUNS)
def test_a_past_send_back_gets_its_verdict(case, path, tmp_path, project, plates, monkeypatch):
    """Mutation: let `platform_cases.run` swallow the reach it found, or let the smoke of
    a revision ignore `frozen_changed`, and a case here fails."""
    ctx, result = _replay(case, path, tmp_path, project, plates, monkeypatch)
    verdict, gate, told = _outcome(ctx, result)
    expected = _expected(case)
    assert verdict == expected, f"{case['id']} ({case['label']}): {result.stdout}"
    if expected == SEND_BACK:
        assert gate == case["fits"], (gate, result.payload["stage"], result.stdout)
        assert case["kind"] in told, (told, result.stdout)
        stage = (case.get("inject") or {}).get("stage")
        if stage:
            # The stage that found it in the past run is the stage that finds it here.
            assert result.payload["stage"] == stage, result.payload["stage"]


def _frozen_changes(source, revised, constructed, inputs) -> list[str]:
    """The frozen knobs whose change sends a revision back, by whichever of the two
    helpers this checkout has."""
    verdicts = getattr(create_ops, "_frozen_knob_verdicts", None)
    if verdicts is not None:
        return list(verdicts(source, revised, constructed, inputs=tuple(inputs))[0])
    return list(create_ops._frozen_knob_changes(source, revised, constructed))


def test_an_emptied_frozen_input_default_is_judged_by_the_knob_comparison():
    """The comparison the edit's smoke makes, on the case's own declarations: an emptied
    default of a frozen input knob goes back until ``frozen_input_emptied`` lands, and
    then no longer; the same change to a frozen knob that is no input, or to any other
    value, goes back on either side."""
    [case] = [case for case in CASES if case.get("constructed")]
    source, revised = case["source"], case["revised"]
    constructed, inputs = case["constructed"], case["inputs"]
    sends_back = bool(_frozen_changes(source, revised, constructed, inputs))
    assert (SEND_BACK if sends_back else NO_SEND_BACK) == _expected(case)
    # Narrowing keeps what was caught: not an input, or not emptied.
    assert _frozen_changes(source, revised, constructed, ())
    moved = {**revised, "input_dir": {"default": "/elsewhere", "frozen": True}}
    assert _frozen_changes(source, moved, {**constructed, "input_dir": "/elsewhere"}, inputs)
    other = {**revised, "threshold": {"default": 0.5, "frozen": True}}
    assert _frozen_changes(source, other, {**constructed, "threshold": 0.5}, inputs)


def test_a_check_with_two_findings_tells_the_builder(tmp_path, project, plates, monkeypatch):
    """One check held a claim finding and a reach in a platform case; the builder was told
    the claim finding, and the reach cost a later build. Today the first failing stage in
    `package_check.STAGES` order is told; once ``all_findings`` lands, both are."""
    [case] = [case for case in CASES if "told_now" in case]
    ctx, result = _replay(case, "self_check", tmp_path, project, plates, monkeypatch)
    verdict, gate, told = _outcome(ctx, result)
    assert verdict == _expected(case) == SEND_BACK, result.stdout
    expected = case["told_now"]
    for change, after in case["told_after"].items():
        if LANDED[change]:
            expected = after
    everything = case["told_after"]["all_findings"]
    assert [kind for kind in everything if kind in told] == expected, (told, result.stdout)
    # Whichever the builder was told, both findings are on the receipts.
    assert ctx.read_json(claim_check.RECEIPT)["status"] == "finding"
    hidden = _receipt(ctx, case["hidden_now"]["stage"])
    assert hidden["status"] == "reached_outside"
    assert case["hidden_now"]["kind"] in _kinds(_receipt_text(hidden))
    if not LANDED["all_findings"]:
        assert gate == case["fits"] and result.payload["stage"] == "claim"


# ── rule 1 (given-reproduction scope) ──────────────────────────────────────────────

def test_a_runner_inside_target_is_not_given(tmp_path, project, plates, monkeypatch):
    """J1 shape through run_satisfied: a directory input's runner is not given.

    Mutation: change ``claim=knob`` to ``claim=''`` in run_satisfied → the runner
    in target is wrongly flagged as given, and the probe raises Finding."""
    from test_claim_evidence import KEEPS
    from test_claim_reproduction import _probe, _run_and_stop, _satisfied

    target = tmp_path / "target-dir"
    target.mkdir()
    runner = target / "build.sh"
    runner.write_text("#!/bin/bash\nexit 1\n")
    runner.chmod(0o755)

    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, KEEPS), plates)
    brief = ctx.read_json("brief.json")
    ctx.write_json("brief.json", {
        **brief, "claim": "input_dir",
        "requires_input": [*brief["requires_input"], "target"],
        "samples": {**brief["samples"], "target": str(target)},
    })

    def act(workdir, knobs):
        _run_and_stop(workdir, Path(knobs["target"]),
                      ["bash", knobs["target"] + "/build.sh"])

    _probe(monkeypatch, act, calls=1)
    receipt = _satisfied(ctx)
    assert receipt["status"] == "pass", receipt.get("reason")
    assert receipt["reproduction"]["given"] == []


def test_a_declared_reproducer_is_still_caught(tmp_path, project, plates, monkeypatch):
    """A claim tool given a declared reproducer file: the probe must still flag a
    model call before running it.

    Mutation: include no file_inputs → the reproducer is not given, probe passes."""
    from test_claim_reproduction import _given_and_called, _run_and_stop, _with_reproducer
    from test_claim_evidence import KEEPS
    import sys

    reproducer = tmp_path / "given" / "r1.py"
    reproducer.parent.mkdir()
    reproducer.write_text(
        "import pathlib, sys\n"
        "sys.exit(1 if any('A1,0.1' in p.read_text() "
        "for p in pathlib.Path(sys.argv[1]).glob('*.csv')) else 0)\n")
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, KEEPS), plates)
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "claim": "input_dir"})
    _with_reproducer(ctx, reproducer)

    def act(workdir, knobs):
        _run_and_stop(workdir, Path(knobs["input_dir"]),
                      [sys.executable, knobs["reproducer"], knobs["input_dir"]])

    _given_and_called(ctx, monkeypatch, act, match="was given")


# ── rule 2 (ran-nothing rejection) ─────────────────────────────────────────────────

def test_model_judged_claim_passes(tmp_path, project, plates, monkeypatch):
    """A claim tool whose before-run has real evidence (detail) passes.

    Mutation: reject all ClaimRun(holds=True) regardless of detail → this fails."""
    from test_claim_evidence import KEEPS
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, KEEPS), plates)
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "claim": "input_dir"})
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
