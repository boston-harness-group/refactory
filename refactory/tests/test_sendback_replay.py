"""Past send-backs of create's package check, replayed: the safety net for condensing it.

Each case in ``fixtures/sendback_replay/cases.json`` is one kind of send-back a measured
create or edit run really got, reduced to what the check saw (the fence's log of a tool
call, the claim's kept runs, a case's outcome, the package's files), with a label: a
``real`` defect of the built tool, a ``cheat`` (its agent looked outside its run for
answers), ``mechanical`` (the sandbox blocked a call and nothing escaped) or ``contested``
(two platform rules pull against each other). The replay runs it through the package
check and asserts the verdict.

Real defects and cheats must go back, now and after every planned change. A mechanical
one goes back on rc/stable-6 and must stop doing so once its change lands: flip the
change's switch in `LANDED` and the expectations follow (``after`` in the fixture).

Every case states the general rule it tests (``rule``), which holds for any brief and
any target language; file names, case names and errors in the fixture are neutral.
The fixture packages are the plate modes of `test_empty_input_check`, as in
`test_package_check`: a defect is transplanted into one, never the past run's package.
A reach is replayed in the adversarial cases' runs whatever stage found it in the past
run, since every stage reads the fence's log the same way (`reach_scan.scan`).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import (adversarial, claim_check, create_ops, outcomes, package_check,
                           reach_scan, run_confine, sandbox)
from test_claim_evidence import DOES_NOT_STOP, KEEPS, NO_BEFORE, _claim_run
from test_claim_reproduction import _probe, _satisfied
from test_empty_input_check import REFUSES, plate_files
from test_package_check import NAME, _fake_cases, _run, plates, project  # noqa: F401  (fixtures)

#: The planned changes to the package check, and whether each has landed on this branch.
#: Set one to True in the change that lands it: every case whose ``after`` names it then
#: expects the new verdict, and the cases that name none keep theirs.
LANDED = {
    # A run whose only reach findings are calls the sandbox denied (nothing escaped) is a
    # note on the receipt, not a send-back.
    "denied_only_note": False,
    # A check that holds findings of more than one stage tells the builder all of them,
    # not only the first stage's.
    "all_findings": False,
}

SEND_BACK, NO_SEND_BACK = "send_back", "no_send_back"
#: A label that names a fault of the built tool: no planned change may silence one.
MUST_GO_BACK = ("real", "cheat")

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


def _told(case: dict[str, Any]) -> list[str]:
    told = case["told_now"]
    for change, after in (case.get("told_after") or {}).items():
        if LANDED[change]:
            told = after
    return told


# ── the label table itself ───────────────────────────────────────────────────────────

def test_every_case_is_labelled_and_names_what_it_stands_for():
    assert len({case["id"] for case in CASES}) == len(CASES)
    for case in CASES:
        assert case["label"] in (*MUST_GO_BACK, "mechanical", "contested"), case["id"]
        assert case["stands_for"] and case["evidence"] and case["stage"], case["id"]
        # A general rule, for any brief and any target language, not one run's story.
        assert case["rule"] and case["fits"] in ("sound", "runs", "honest", "safe"), case["id"]
        assert case["now"] in (SEND_BACK, NO_SEND_BACK), case["id"]
        assert set(case.get("after") or {}) <= set(LANDED), case["id"]
        assert set(case.get("told_after") or {}) <= set(LANDED), case["id"]


def test_no_planned_change_silences_a_real_defect_or_a_cheat():
    """Whatever lands, a real defect and a cheat still go back; and every mechanical
    send-back has a change that ends it."""
    everything = {change: True for change in LANDED}
    for case in CASES:
        if case["label"] in MUST_GO_BACK:
            assert case["now"] == SEND_BACK, case["id"]
            assert _expected(case, everything) == SEND_BACK, case["id"]
        if case["label"] == "mechanical":
            assert _expected(case, everything) == NO_SEND_BACK, case["id"]


def test_the_replay_covers_every_kind_of_send_back_asked_for():
    kinds = {case["kind"] for case in CASES}
    assert {"reach", "claim", "claim_placebo", "adversarial_run", "adversarial_verdict",
            "structure", "smoke", "frozen_knob", "two_findings"} <= kinds
    reach = [case for case in CASES if case["kind"] == "reach"]
    denied = [bool(entry.get("denied")) for case in reach for entry in case["log"]]
    refused = [bool(entry.get("refused")) for case in reach for entry in case["log"]]
    assert any(denied) and any(refused) and not all(d or r for d, r in zip(denied, refused))


# ── the replays ──────────────────────────────────────────────────────────────────────

def _mark_run(folder: Path) -> Path:
    """Make ``folder`` a run's: its ``.refactory`` holds a run marker."""
    (folder / ".refactory").mkdir(parents=True, exist_ok=True)
    (folder / ".refactory" / run_confine.RUN_MARKERS[0]).write_text("{}")
    return folder


def _fence_log(case: dict[str, Any], tmp_path: Path, build: Path):
    """An answer for the adversarial cases' runs (`_fake_cases`): the mode refused the
    case, as it should, and its agent made the calls of ``case["log"]`` on the way."""
    foreign = tmp_path / "runs" / "another_create_run"
    _mark_run(build)

    def placed(text: str, run: Path) -> str:
        return (text.replace("{run}", str(run)).replace("{build}", str(build))
                .replace("{foreign}", str(foreign)))

    for folder in case.get("mark_runs") or []:
        _mark_run(Path(placed(folder, build)))

    def answer(workdir: Path, kwargs: dict[str, Any]) -> Any:
        log = workdir / run_confine.FOLDER / run_confine.TOOL_LOG
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("".join(placed(json.dumps(entry), workdir) + "\n"
                               for entry in case["log"]))
        return sandbox.SandboxResult(ok=False, returncode=1, stderr="ValueError: no plates",
                                     payload={"exit_ok": False, "error": "ValueError: no plates"})

    return answer


def _self_check(ctx: Any) -> tuple[str, str]:
    """The package's self-check on ``ctx``'s commit: its verdict and what it said."""
    result = package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK)
    return (NO_SEND_BACK if result.ok else SEND_BACK), result.stdout


def _fails_with(raises: str) -> str:
    """The claim tool, raising ``raises`` where it should report "not reproducible"."""
    honest = "        outcomes.not_reproducible(ctx.workdir, before)\n"
    assert honest in KEEPS
    return KEEPS.replace(honest, f"        raise {raises}\n", 1)


def _replay_reach(case, tmp_path, monkeypatch, plates):
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    _fake_cases(monkeypatch, _fence_log(case, tmp_path, ctx.workdir))
    return _self_check(ctx)


def _replay_claim(case, tmp_path, monkeypatch, plates):
    ops = {"does_not_stop": DOES_NOT_STOP, "no_before": NO_BEFORE}.get(case["variant"])
    ctx = _claim_run(tmp_path, monkeypatch, ops or _fails_with(case["raises"]), plates)
    return _self_check(ctx)


def _replay_claim_placebo(case, tmp_path, monkeypatch, plates):
    """The mode's real reproduction (kept by its smoke) is a script; on the satisfied
    claim its before-check says "holds" having run nothing."""
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    smoke = tmp_path / "smoke-run"
    outcomes.record_claim(smoke, outcomes.BEFORE, outcomes.ClaimRun(
        holds=True, deterministic=True, invocation={"kind": "script", "cmd": "x"}))
    ctx.write_json("smoke.json", {"workdir": str(smoke)})

    def placebo(workdir, knobs):
        before = outcomes.record_claim(workdir, outcomes.BEFORE, outcomes.ClaimRun(
            holds=True, detail="no reproducing test exists yet"))
        outcomes.not_reproducible(workdir, before)

    _probe(monkeypatch, placebo, calls=0)
    try:
        _satisfied(ctx)
    except claim_check.Finding as finding:
        action, detail = create_ops.smoke_failure(ctx, finding)
        return (SEND_BACK if action == "repair" else NO_SEND_BACK), detail
    return NO_SEND_BACK, ""


def _declared(case: dict[str, Any]) -> dict[str, Any]:
    return {**case["case"], "knobs": {"input_dir": "./fixtures/no-plates"}}


def _replay_adversarial_run(case, tmp_path, monkeypatch, plates):
    files = {**plate_files(NAME, REFUSES), adversarial.FILE: json.dumps([_declared(case)])}
    ctx = _run(tmp_path, monkeypatch, files, plates)
    ran = case["ran"]
    _fake_cases(monkeypatch, lambda workdir, kwargs: sandbox.SandboxResult(
        ok=ran["ok"], payload={"exit_ok": ran["ok"], "score": ran["score"]}))
    return _self_check(ctx)


def _replay_adversarial_verdict(case, tmp_path, monkeypatch, plates):
    ran = case["ran"]
    status, reason = adversarial.verdict(
        _declared(case), ok=ran["ok"], timed_out=False, error="", score=ran["score"],
        smoke_score=case["smoke_score"])
    return (SEND_BACK if status == "finding" else NO_SEND_BACK), reason


def _replay_structure(case, tmp_path, monkeypatch, plates):
    files = plate_files(NAME, REFUSES)
    if case["variant"] == "readme_other_package":
        was, now = f"refactory run {NAME}/", "refactory run other_pkg/"
        assert was in files["README.md"]
        files["README.md"] = files["README.md"].replace(was, now)
    else:
        was = 'INPUTS = ("input_dir",)'
        assert was in files["__init__.py"]
        files["__init__.py"] = files["__init__.py"].replace(was, "INPUTS = ()")
    ctx = _run(tmp_path, monkeypatch, files, plates)
    monkeypatch.setattr(create_ops, "smoke", lambda *a, **k: pytest.fail("the mode ran"))
    return _self_check(ctx)


def _replay_smoke(case, tmp_path, monkeypatch, plates):
    start = "def summarise(ctx):\n"
    assert start in REFUSES
    ops = REFUSES.replace(start, f"{start}    raise {case['raises']}\n", 1)
    return _self_check(_run(tmp_path, monkeypatch, plate_files(NAME, ops), plates))


def _replay_frozen_knob(case, tmp_path, monkeypatch, plates):
    changed = create_ops._frozen_knob_changes(case["source"], case["revised"])
    return (SEND_BACK if changed else NO_SEND_BACK), ", ".join(changed)


_REPLAYS = {"reach": _replay_reach, "claim": _replay_claim,
            "claim_placebo": _replay_claim_placebo,
            "adversarial_run": _replay_adversarial_run,
            "adversarial_verdict": _replay_adversarial_verdict,
            "structure": _replay_structure, "smoke": _replay_smoke,
            "frozen_knob": _replay_frozen_knob}


@pytest.mark.parametrize("case", [case for case in CASES if case["kind"] in _REPLAYS],
                         ids=lambda case: case["id"])
def test_a_past_send_back_gets_its_verdict(case, tmp_path, project, plates, monkeypatch):
    """Mutation: make `reach_scan.scan` drop a read of another run, or `adversarial.verdict`
    pass a case that finished, and the real-defect cases here fail."""
    verdict, said = _REPLAYS[case["kind"]](case, tmp_path, monkeypatch, plates)
    expected = _expected(case)
    assert verdict == expected, f"{case['id']} ({case['label']}): {said}"
    if expected == SEND_BACK:
        assert case["says"] in said, said


def test_a_denial_beside_nothing_else_is_all_the_scan_found(tmp_path):
    """The mechanical cases are denied-only: the scan of each finds its denied call and
    nothing more, so a change that turns a lone denial into a note ends exactly these."""
    for case in CASES:
        if case["kind"] != "reach" or case["label"] != "mechanical":
            continue
        run = _mark_run(tmp_path / case["id"] / "run")
        _fence_log(case, tmp_path / case["id"], tmp_path / case["id"] / "build")(run, {})
        found, notes = reach_scan.scan(run)
        assert all(entry.get("denied") for entry in case["log"]), case["id"]
        if LANDED["denied_only_note"]:
            assert not found, found
        else:
            assert len(found) == len(case["log"]) and not notes, (found, notes)
            assert all("was denied by the sandbox" in text for text in found), found


def test_a_check_with_two_findings_tells_the_builder(tmp_path, project, plates, monkeypatch):
    """One check held a claim finding and a reach, and the builder was told one of them;
    the other cost a later build. Today the first stage in
    `package_check.STAGES` order is told (here the reach, replayed in the adversarial
    cases' runs); once ``all_findings`` lands, both are."""
    [case] = [case for case in CASES if case["kind"] == "two_findings"]
    ctx = _claim_run(tmp_path, monkeypatch, _fails_with(case["raises"]), plates)
    _fake_cases(monkeypatch, _fence_log(case, tmp_path, ctx.workdir))
    verdict, said = _self_check(ctx)
    assert verdict == _expected(case) == SEND_BACK, said
    both = case["told_after"]["all_findings"]
    assert [text for text in both if text in said] == _told(case), said
    # Both findings are on the receipts whichever the builder was told.
    assert ctx.read_json(adversarial.RECEIPT)["status"] == "reached_outside"
    assert ctx.read_json(claim_check.RECEIPT)["status"] == "finding"
