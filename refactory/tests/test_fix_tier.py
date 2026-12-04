"""Small fix rounds (C51, `refactory_dsh.fix_tier`): what makes a round narrow, the
builder's fix prompt, and resuming the builder's own session on DSH."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from refactory_dsh import fix_tier, workers
from refactory_dsh.model import DshModelClient
from refactory_dsh.nn import RunContext
from refactory_dsh.nn.executor import render
from refactory_dsh.nn.validate import required_slots


@pytest.fixture
def attempt(tmp_path) -> Path:
    """An attempt's checkout with a few files."""
    root = tmp_path / "attempt"
    (root / "pkg").mkdir(parents=True)
    for name in ("pkg/ops.py", "pkg/mode.py", "pkg/check.py", "pkg/report.py", "README.md"):
        (root / name).write_text("x\n")
    return root


def item(where="pkg/ops.py:12", what="returns the wrong score", kind="defect", **more):
    return {"source": "code_reviewer", "where": where, "what": what, "kind": kind,
            "severity": "high", "breaks": "none", **more}


@pytest.mark.parametrize("found, why", [
    (item(), ""),
    (item(kind="check", where="pkg/check.py"), ""),
    (item(kind="test", where="README.md:3"), ""),
    (item(kind="ask"), "unbuilt ask, which is design-level"),
    (item(where="design.md:4"), "a run document"),
    (item(where="reviews/probes/R1-1.py"), "a run document"),
    (item(where="pkg/missing.py:1"), "not a file of the attempt"),
    (item(where=""), "names no file"),
    (item(what=" "), "states no problem"),
    (item(scope="broad"), "a judge marked it broad"),
])
def test_one_item_is_exact_only_when_it_names_a_file_of_the_attempt_and_a_fixable_kind(
        attempt, found, why):
    said = fix_tier.exact(found, attempt)
    assert (said == "") if not why else (why in said), said


def test_a_round_is_narrow_only_when_every_item_is_exact_and_nothing_else_rides_along(attempt):
    two = [item(), item(where="pkg/mode.py:3", what="crashes on an empty list")]
    assert fix_tier.classify(two, attempt) == (True, "2 exact item(s) in 2 file(s)")
    narrow, why = fix_tier.classify([*two, item(kind="ask")], attempt)
    assert not narrow and "design-level" in why
    assert fix_tier.classify(two, attempt, others=["correction ledger-2: NOT met"])[0] is False
    assert fix_tier.classify(two, attempt, others=["", ""])[0] is True
    narrow, why = fix_tier.classify(two, attempt, after_narrow=True)
    assert not narrow and "fix round" in why
    assert fix_tier.classify([], attempt) == (False, "it names no item")
    six = [item(what=f"defect {n}") for n in range(fix_tier.MAX_ITEMS + 1)]
    assert fix_tier.classify(six, attempt)[0] is False
    assert fix_tier.classify(six[:fix_tier.MAX_ITEMS], attempt)[0] is True
    four_files = [item(where=f"{name}:1") for name in
                  ("pkg/ops.py", "pkg/mode.py", "pkg/check.py", "pkg/report.py")]
    narrow, why = fix_tier.classify(four_files, attempt)
    assert not narrow and "4 files" in why
    assert fix_tier.classify(four_files[:fix_tier.MAX_FILES], attempt)[0] is True
    # Without the attempt's checkout no file can be shown to be the attempt's.
    assert fix_tier.classify(two, None)[0] is False


def test_the_narrow_facts_give_each_reviewer_only_its_own_items():
    found = [item(), item(source="reviews/qa.md", where="pkg/mode.py:3", what="crashes"),
             item(source="overwatch", where="pkg/check.py:9", what="misreads the exit code")]
    facts = fix_tier.facts_for(found, base="abc123")
    assert facts["fix_round"] == "review" and facts["fix_base"] == "abc123"
    assert facts["fix_files"] == "pkg/check.py, pkg/mode.py, pkg/ops.py"
    assert facts["fix_for_code_reviewer"].count("\n- ") == 0 and "wrong score" in facts["fix_for_code_reviewer"]
    assert "crashes" in facts["fix_for_qa_director"] and "wrong score" not in facts["fix_for_qa_director"]
    assert "fix_for_health_checker" not in facts  # C62: merged into the code reviewer
    assert all(line.startswith("- ") for line in facts["fix_items"].splitlines())
    cleared = fix_tier.cleared()
    assert set(facts) < set(cleared)
    assert cleared["resume_session_of"] == fix_tier.BUILDER
    assert not any(v for k, v in cleared.items() if k != "resume_session_of")
    assert set(cleared) - set(facts) == {"prior_follow_ups"}


FULL = "Write the package `{{name}}`.\n\nBrief: {{brief}}\n\n## API\n{{api}}\n"


def test_the_builder_gets_the_fix_prompt_only_while_a_fix_is_pending(tmp_path):
    template = fix_tier.emit_template(FULL)
    facts = {"name": "pkg", "brief": "count to a target", "api": "A" * 8000}
    full = render(template, RunContext(tmp_path, facts=facts))
    assert full == render(FULL, RunContext(tmp_path, facts=facts))
    fixing = render(template, RunContext(tmp_path, facts={
        **facts, **fix_tier.facts_for([item()], base="abc")}))
    assert fix_tier.FIX_MARK in fixing and "returns the wrong score" in fixing
    assert "(pkg/ops.py)" in fixing and "## API" not in fixing and "A" * 100 not in fixing
    assert len(fixing.encode()) < 2048
    # A fix slot asks no step to produce it on a path with no fix (V15): the template
    # needs exactly what the full prompt needs.
    assert required_slots(template) == required_slots(FULL)


def test_a_reviewer_in_a_fix_round_re_reviews_only_its_items(tmp_path):
    template = fix_tier.reviewer_template("code_reviewer", "FULL REVIEW {{artifact}}",
                                          "reviews/code-review.md")
    base = {"artifact": "/a"}
    assert render(template, RunContext(tmp_path, facts=base)) == "FULL REVIEW /a"
    facts = {**base, **fix_tier.facts_for([item()], base="abc")}
    mine = render(template, RunContext(tmp_path, facts=facts))
    assert "returns the wrong score" in mine and "git diff abc..HEAD" in mine
    assert "FULL REVIEW" not in mine
    other = render(fix_tier.reviewer_template("qa_director", "FULL", "reviews/qa.md"),
                   RunContext(tmp_path, facts=facts))
    assert other.strip().endswith("`No finding of mine was fixed this round.` and stop.")
    assert required_slots(template) == {"artifact"}


# ── resuming the builder's own session on DSH ─────────────────────────────────────

def _session(run: Path, session: str = "session-abc", *, store: bool = True,
             node: str = "emit", finished: str = "2026-11-30T10:00:00") -> Path:
    """An earlier completed emit session's receipt, with its store as DSH left it."""
    receipt = run / ".refactory" / "workers" / f"worker-{session}-{finished[-2:]}.json"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps({"node_id": node, "state": "completed", "finished": finished,
                                   "runtime_session_id": session}))
    if store:
        found = workers.session_store(receipt)
        (found / "sessions" / "--ws-emit--" / session).mkdir(parents=True)
        (found / "sessions" / "--ws-emit--" / session / "session.v4.jsonl").write_text("{}\n")
    return receipt


def _completions(monkeypatch, refuse: bool = False) -> list[dict]:
    seen: list[dict] = []

    def run(self, cmd, run_dir, stop_at=None, budget_s=None, task=None, target_workdir=None):
        seen.append({"cmd": list(cmd), "receipt": self._worker_receipt})
        if refuse and "--session-id" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "", 'session "x" does not exist; omit '
                                               '--session-id to start a new Session')
        return subprocess.CompletedProcess(cmd, 0, "fixed", "")
    monkeypatch.setattr(DshModelClient, "_run_completion", run)
    return seen


def _client() -> DshModelClient:
    return DshModelClient(provider="p", model="m").for_node("emit")


@pytest.fixture(autouse=True)
def _own_store(monkeypatch):
    monkeypatch.delenv(workers.SESSIONS_ENV, raising=False)


def test_a_fix_resumes_the_builders_last_session_with_its_store(monkeypatch, tmp_path):
    run = tmp_path / "run"
    _session(run, "session-old", finished="2026-11-30T09:00:00")
    earlier = _session(run, "session-abc")
    seen = _completions(monkeypatch)
    client = workers.resumable(_client(), run, "emit", {"fix_now": "- x", "resume_session_of": "emit"})
    assert client.complete("fix it", workdir=run) == "fixed"
    [call] = seen
    flag = call["cmd"].index("--session-id")
    assert call["cmd"][flag + 1] == "session-abc" and call["cmd"][-1] == "-"
    copied = workers.session_store(call["receipt"]) / "sessions" / "--ws-emit--" / "session-abc"
    assert (copied / "session.v4.jsonl").is_file()
    assert (workers.session_store(earlier) / "sessions").is_dir(), "the earlier store is kept"
    receipt = json.loads(call["receipt"].read_text())
    assert receipt["resumed_session"] == {"session": "session-abc", "from": str(earlier)}


@pytest.mark.parametrize("node, facts, store", [
    ("emit", {}, True),                        # no fix pending: a full round starts fresh
    ("emit", {"resume_session_of": ""}, True),
    ("code_reviewer", {"fix_now": "- x", "resume_session_of": "emit"}, True),  # only the node it names
    ("emit", {"fix_now": "- x", "resume_session_of": "emit"}, False),     # no store to copy
])
def test_nothing_is_resumed_without_a_pending_fix_or_a_session(monkeypatch, tmp_path, node,
                                                                facts, store):
    run = tmp_path / "run"
    _session(run, store=store)
    seen = _completions(monkeypatch)
    workers.resumable(_client(), run, node, facts).complete("task", workdir=run)
    assert "--session-id" not in seen[0]["cmd"]


def test_another_backend_runs_the_fix_in_a_fresh_session(monkeypatch, tmp_path):
    run = tmp_path / "run"
    earlier = _session(run)
    client = _client().with_resume(earlier)
    client._worker_backend = "codex"
    client._worker_receipt = workers.begin(run, client.route(), node="emit")
    from refactory_dsh.model import _adopt_session
    assert _adopt_session(client) == ""


def test_a_session_dsh_will_not_adopt_falls_back_to_a_fresh_one(monkeypatch, tmp_path):
    run = tmp_path / "run"
    _session(run)
    seen = _completions(monkeypatch, refuse=True)
    client = workers.resumable(_client(), run, "emit", {"fix_now": "- x", "resume_session_of": "emit"})
    assert client.complete("fix it", workdir=run) == "fixed"
    assert ["--session-id" in call["cmd"] for call in seen] == [True, False]


def test_the_last_session_is_the_latest_completed_one_with_an_id(tmp_path):
    run = tmp_path / "run"
    assert workers.last_session(run, "emit") is None
    old = _session(run, "s-old", finished="2026-11-30T08:00:00")
    assert workers.last_session(run, "emit") == old
    new = _session(run, "s-new", finished="2026-11-30T09:00:00")
    _session(run, "s-other", node="verifier", finished="2026-11-30T11:00:00")
    assert workers.last_session(run, "emit") == new
