"""Fixes from the audit of the 2026-11-10 LiveMath full run (outer loop, both runtimes).

- A round's siblings all reach "What the last edit changed", whatever ``batch_size`` says.
- A reloop to a step that cannot see what its gate read (not in its reads, not through a
  fact its prompt reads) hands it those files, the same on the walker and the spine; a
  wired loop's prompts are byte-identical to before; a reloop to an op whose review
  reaches no re-run step is warned of.
- A new or edited step whose output nothing reads is warned of.
- A round's candidates are gated together against the current candidate as the round
  starts: the highest val wins, ties go to the higher train score, then the earlier.
- The sandbox's start-up check has its own limit and says the sandbox was unavailable.
- "structural" is the candidate's own edit, not its lineage's.
- Reader item ids outside the reader's own group are dropped and said.
- Request labels: raw scoring at parsimony 0, the mean named for what it is over, and
  frozen knobs left out of the knob attribution.

Each test fails when the behaviour it names is reverted.
"""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from refactory_dsh import nn
from refactory_dsh.loop import Loop
from refactory_dsh.optim.base import Candidate, ProposalContext, _edit_change_lines
from refactory_dsh.outerloop import OuterLoopError, RoundStopped, ValidationGate

from test_loop_exhaustion import needs_spine
from test_skillopt import _patch_mode
from test_val_gate import LevelProbe, ScriptedLevels, _gated, _level, _loop
from test_walker_run_record import FakeModel

TESTS = Path(__file__).resolve().parent


# ── a round's siblings all reach "What the last edit changed" ───────────────


def test_every_sibling_of_the_last_round_is_compared_with_its_parent(tmp_path, monkeypatch):
    """Seed 5 gets two children in one round (4 and 3, both rejected, so 5 stays the
    edited candidate). With batch_size 1 -- a portfolio round makes one child per edit
    level whatever the batch size -- both children are still in the comparison."""
    monkeypatch.setattr(Loop, "_seed_population", lambda self, seed: None)
    loop, _proposer, _report = _gated(tmp_path, monkeypatch, [[(5, 4), (5, 3)], []],
                                      epochs=2, batch_size=2)
    by_level = {_level(c): c.id for c in loop.population}
    assert loop._gate().current_id == by_level[5], "setup: the seed stays current"
    loop.config = dataclasses.replace(loop.config, batch_size=1)
    pairs = loop._edit_pairs(loop.leaderboard())
    assert [p["child"] for p in pairs] == [by_level[4], by_level[3]]
    assert {p["parent"] for p in pairs} == {by_level[5]}


def test_every_sibling_s_changed_items_are_shown():
    """Two children with three changed items each: every one of each child is named under
    its own child, in one line."""
    def record(item: str, passed: bool) -> dict[str, Any]:
        return {"id": item, "passed": passed, "score": float(passed),
                "exchanges": [{"node": "s", "prompt": "p", "response": "z" * 2000}]}

    def pair(child: str) -> dict[str, Any]:
        return {"child": child, "parent": "p", "edit": [],
                "parent_records": [record(f"i{k}", True) for k in range(3)],
                "child_records": [record(f"i{k}", False) for k in range(3)]}

    text = "\n".join(_edit_change_lines([pair("A"), pair("B")]))
    assert "### Child A of p" in text and "### Child B of p" in text
    for child in "AB":
        for k in range(3):
            assert text.count(f"- Item i{k} -- broken (child {child})") == 1


# ── a reloop the redone step cannot see, on both runtimes ───────────────────


def _review_loop(wired: bool | str) -> nn.Graph:
    """write -> review -> check (a verdict gate on review.txt) -> done; check sends write
    back on ``reloop``.

    - ``False``, blind: write is shown nothing of the review (B-s44's decide/meta_review).
    - ``True``: write reads review.txt.
    - ``"fact"``: the review's answer is a fact write's prompt renders when set, as design
      mode's steps render their gate's feedback.
    - ``"brief"``: the gate also reads brief.json, which an op writes and whose fact
      ``brief`` write's prompt renders; the review is still not shown.
    - ``"answer"``: the gate also reads write's own answer.txt, whose fact ``answer``
      write's prompt tests; the review is still not shown.
    """
    from refactory_dsh import snippet

    graph = nn.Graph()
    prompt = ("Write it." + ("{% if review_note %}\nLast review: {{review_note}}{% endif %}"
                             if wired == "fact" else "")
              + ("\nBrief: {{brief}}" if wired == "brief" else "")
              + ("{% if answer %}{% endif %}" if wired == "answer" else ""))
    graph.add(nn.Node("write", "agent", prompt_template=prompt, writes=("answer.txt",),
                      reads=(("review.txt",) if wired is True else ()),
                      produces=(("answer",) if wired == "answer" else ())))
    graph.add(nn.Node("review", "agent", prompt_template="Review it.", reads=("answer.txt",),
                      writes=("review.txt",), produces=(("review_note",) if wired == "fact" else ())))
    extra = {"brief": ("brief.json",), "answer": ("answer.txt",)}.get(str(wired), ())
    graph.add(nn.Node("check", "gate", evaluator=snippet.VERDICT, reads=("review.txt", *extra),
                      required_reads=("review.txt",), max_iterations=2))
    graph.add(nn.Node("done", "op", call="loop_ops:noop", reads=("answer.txt",)))
    first = {True: ("start", "loop_ops:no_review_yet", ("review.txt",), ()),
             "brief": ("start", "loop_ops:write_brief", ("brief.json",), ("brief",))}.get(wired)
    if first is not None:  # what write reads or renders exists before the first review
        graph.add(nn.Node(first[0], "op", call=first[1], writes=first[2], produces=first[3]))
        graph.connect("start", "write")
        graph.start = "start"
    graph.connect("write", "review")
    graph.connect("review", "check")
    graph.connect("check", "write", condition="reloop")
    graph.connect("check", "done", condition="proceed")
    return graph


#: The reviewer's answers in turn: a bare ``reloop`` (no reason), then ``proceed``.
REVIEWS = ["reloop", "proceed"]


class Reviewer(FakeModel):
    def __init__(self) -> None:
        super().__init__()
        self.turn = 0

    def complete(self, prompt: str, *, system: str = "") -> str:
        super().complete(prompt, system=system)
        if "Review it." in prompt:
            self.turn += 1
            return REVIEWS[(self.turn - 1) % len(REVIEWS)]
        return "B"


#: Where the delivery's run-specific preamble ends and the node's own prompt begins.
_TASK_AFTER = "<!-- end refactory worker execution -->\n\n"


def _task(prompt: str) -> str:
    """A worker prompt without its delivery preamble (paths that differ run to run)."""
    return prompt.split(_TASK_AFTER, 1)[-1]


def _walked_writes(graph: nn.Graph, run: Path) -> list[str]:
    model = Reviewer()
    result = nn.execute(graph, run, model=model)
    assert result.exit_ok, result.error
    return [_task(prompt) for _system, prompt in model.prompts if "Review it." not in prompt]


def test_which_reloops_are_blind():
    from refactory_dsh.nn.loops import blind_reloops

    assert blind_reloops(_review_loop(False)) == {"check": {"reloop": {"write": ["review.txt"]}}}
    assert blind_reloops(_review_loop(True)) == {}, "it reads the review"
    assert blind_reloops(_review_loop("fact")) == {}, "its prompt renders the review's fact"
    # Judged file by file: a fact from another of the gate's files shows not the review.
    assert blind_reloops(_review_loop("brief")) == {"check": {"reloop": {"write": ["review.txt"]}}}
    assert blind_reloops(_review_loop("answer")) == {"check": {"reloop": {"write": ["review.txt"]}}}
    keys = _review_loop(False)
    keys.nodes["write"] = dataclasses.replace(keys.nodes["write"], feedback_keys=("note",))
    assert blind_reloops(keys) == {}, "its facts are re-derived from the run's files"
    # A file no step writes (the run's own input): read by the step, it is seen.
    given = _review_loop(False)
    given.nodes["check"] = dataclasses.replace(given.nodes["check"], reads=("review.txt", "brief.md"))
    assert blind_reloops(given) == {"check": {"reloop": {"write": ["review.txt", "brief.md"]}}}
    given.nodes["write"] = dataclasses.replace(given.nodes["write"], reads=("brief.md",))
    assert blind_reloops(given) == {"check": {"reloop": {"write": ["review.txt"]}}}
    given.nodes["check"] = dataclasses.replace(given.nodes["check"], reads=("brief.md",),
                                               required_reads=("brief.md",))
    assert blind_reloops(given) == {}, "it reads every file the gate reads"
    person = _review_loop(False)
    person.nodes["check"] = dataclasses.replace(person.nodes["check"], gate_kind="user",
                                                evaluator="")
    assert blind_reloops(person) == {}, "a person's note is the feedback"


def test_the_walker_hands_a_blind_redo_what_the_gate_read(tmp_path):
    writes = _walked_writes(_review_loop(False), tmp_path)
    assert len(writes) == 2 and "Why this step is being redone" not in writes[0]
    assert writes[1].startswith("## Feedback for this visit\n\n## Why this step is being redone\n"
                                "Gate `check` sent this step back (`reloop`) without giving a "
                                "reason.\nIt read these files, which this step is not given:"
                                "\n\n`review.txt`:\nreloop\n\nWrite it.")


def test_a_wired_redo_is_byte_identical_to_before(tmp_path, monkeypatch):
    """A loop whose redone step already sees the review gets exactly the prompts it got
    before this change (the hand-over switched off)."""
    import refactory_dsh.run as runner

    for wired in (True, "fact"):
        now = _walked_writes(_review_loop(wired), tmp_path / f"now-{wired}")
        with monkeypatch.context() as patch:
            patch.setattr(runner, "sent_back", lambda verdict, *_a, **_k: verdict)
            patch.setattr(runner, "with_unseen_reads", lambda feedback, *_a, **_k: feedback)
            before = _walked_writes(_review_loop(wired), tmp_path / f"before-{wired}")
        assert now == before and len(now) == 2, wired
        assert "Why this step is being redone" not in now[1]
    assert "Last review: reloop" in now[1]


def _told(verdict, files, run, gate="g"):
    """What a step that cannot see ``files`` is told of ``verdict``, the gate's: the
    gate signs its reason (`run.sent_back`), the step's delivery adds its files."""
    from refactory_dsh.run import sent_back, with_unseen_reads

    label = str(verdict).lower()
    signed = sent_back(verdict, gate, {label: {"step": files}}, run)
    return with_unseen_reads(str(getattr(signed, "reason", "") or ""), {gate: {label: files}}, run)


def test_a_reason_that_already_says_the_file_adds_nothing(tmp_path):
    from refactory_dsh.run import sent_back, with_unseen_reads

    (tmp_path / "review.txt").write_text("reloop\n\nOption C was dismissed without proof.")
    given = nn.Verdict("reloop", reason="Option C was dismissed without proof.")
    # Nothing to show any step: the gate's verdict is left as it is.
    assert sent_back(given, "g", {"reloop": {"step": ["review.txt"]}}, tmp_path) is given
    assert _told(given, ["review.txt"], tmp_path) == given.reason
    assert sent_back(given, "g", {"other": {"step": ["review.txt"]}}, tmp_path) is given
    assert sent_back(nn.Verdict("proceed"), "g", {"reloop": {"step": ["review.txt"]}}, tmp_path) == "proceed"
    # Feedback no gate signed (a person's note, a wired loop's reason) is left as it is.
    assert with_unseen_reads(given.reason, {"g": {"reloop": ["review.txt"]}}, tmp_path) == given.reason
    (tmp_path.parent / "secret.txt").write_text("SECRET")
    out = _told(nn.Verdict("reloop"), ["../secret.txt"], tmp_path)
    assert "SECRET" not in out and "without giving a reason" in out
    # A short reason contained in a longer review does not hide the review.
    (tmp_path / "long.txt").write_text("reloop\n\n- tests failed\n- the lint step failed too")
    terse = _told(nn.Verdict("reloop", reason="tests failed"), ["long.txt"], tmp_path)
    assert "`long.txt`:\nreloop\n\n- tests failed\n- the lint step failed too" in terse
    added = _told(nn.Verdict("reloop", reason="not one of A-E"), ["review.txt"], tmp_path)
    assert added.startswith("not one of A-E\n\n## Why this step is being redone\n")
    assert "`review.txt`:\nreloop\n\nOption C" in added


#: Sends back once (``look`` says so), then proceeds; reads no file that is not text.
_CHECK = ("def main(inp):\n"
          "    if 'again' in inp['files']['look.txt']:\n"
          "        return {'verdict': 'reloop', 'reason': 'The total is wrong.'}\n"
          "    return {'verdict': 'proceed', 'reason': 'fine'}\n")


class _Maker(FakeModel):
    """``make`` writes a workbook that is not text; ``look`` asks for one redo."""

    def __init__(self, run: Path) -> None:
        super().__init__()
        self.run, self.looks = run, 0

    def complete(self, prompt: str, *, system: str = "") -> str:
        super().complete(prompt, system=system)
        if "Look at it." in prompt:
            self.looks += 1
            (self.run / "report.md").write_text(f"Report {self.looks}.")
            return "again" if self.looks == 1 else "good"
        (self.run / "book.bin").write_bytes(b"PK\x03\x04\xff\xfe" * 50)
        return "made"


def test_both_runtimes_tell_each_step_its_own_files(tmp_path):
    """[both runtimes] The walker, run whole, and the spine's worker, given the feedback
    file the spine writes: ``make`` is told the reason and the two files it cannot see;
    ``look``, which reads the workbook and wrote the rest, only the rules."""
    from refactory_dsh import lowering, worker_node
    from refactory_dsh.run import NODE_ENV, sent_back
    from refactory_dsh.nn.loops import blind_reloops

    graph = _two_step_loop()
    walk = tmp_path / "walk"
    walk.mkdir()
    (walk / "rules.md").write_text("Totals add up.")
    model = _Maker(walk)
    result = nn.execute(graph, walk, model=model)
    assert result.exit_ok, result.error
    walked = {name: [_task(p) for _s, p in model.prompts if text in p]
              for name, text in (("make", "Make it."), ("look", "Look at it."))}
    files = ("It read these files, which this step is not given:\n\n`look.txt`:\nagain\n\n"
             "`report.md`:\nReport 1.\n\n`rules.md`:\nTotals add up.")
    signed = "The total is wrong.\n\n## Why this step is being redone\nGate `check` sent this step back (`reloop`)."
    assert [len(v) for v in walked.values()] == [2, 2]
    assert walked["make"][1].startswith(f"## Feedback for this visit\n\n{signed}\n{files}\n\n")
    rules = "It read these files, which this step is not given:\n\n`rules.md`:\nTotals add up."
    assert walked["look"][1].startswith(f"## Feedback for this visit\n\n{signed}\n{rules}\n\n")
    assert "book.bin" not in walked["make"][1] and "look.txt" not in walked["look"][1]

    # The spine: the gate's runner signs the reason, the spine writes it to each step's
    # feedback file, and each step's worker adds its own files.
    spine = tmp_path / "spine"
    spine.mkdir()
    lowering.write_declarations({"graph": graph.to_state()}, spine)
    (spine / "book.bin").write_bytes(b"PK\x03\x04\xff\xfe" * 50)
    (spine / "look.txt").write_text("again")
    (spine / "report.md").write_text("Report 1.")
    (spine / "rules.md").write_text("Totals add up.")
    reason = sent_back(nn.Verdict("reloop", reason="The total is wrong."), "check",
                       blind_reloops(graph)["check"], spine).reason
    assert reason == signed
    (spine / "fb.md").write_text(reason + "\n")
    sent: dict[str, str] = {}

    class Client:
        def __init__(self, **_kw: Any) -> None: ...
        def for_node(self, _node: str, role: str = "worker") -> "Client": return self
        def context(self) -> dict: return {}
        def route(self) -> dict: return {"worker_backend": "dsh"}

    def deliver(_workdir: Path, node: str, *, prompt: str, **_kw: Any):
        sent[node] = prompt
        return "done", {"node": node, "status": "delivered"}

    for name, text in (("make", "Make it."), ("look", "Look at it.")):
        step = graph.nodes[name]
        spec = {"schema_version": 1, "node_id": name, "prompt": text, "reads": list(step.reads),
                "writes": list(step.writes), "model_context": {"provider": "test", "model": "test"}}
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv(NODE_ENV, json.dumps({"id": name, "feedback_file": str(spine / "fb.md")}))
            patch.setattr("refactory_dsh.model.DshModelClient", Client)
            patch.setattr("refactory_dsh.node_retry.deliver", deliver)
            patch.setattr("refactory_dsh.workers.resumable", lambda client, *_a, **_k: client)
            try:
                worker_node.execute(spec, spine)
            except Exception:  # noqa: BLE001 - only what it sent is read here
                assert name in sent
    assert sent["make"].startswith(walked["make"][1].split("Make it.")[0].split("### Your output")[0].rstrip())
    assert f"{signed}\n{files}" in sent["make"] and "book.bin" not in sent["make"].split("Make it.")[0]
    assert f"{signed}\n{rules}" in sent["look"] and "look.txt" not in sent["look"].split("Look at it.")[0]


def test_both_runtimes_say_the_files_a_step_writes_where_its_prompt_has_the_line(tmp_path):
    """[both runtimes] A prompt with the line for its step's files (`WRITES_MARK`) is sent
    with that step's writes after its reply, as they are declared when it runs; a step
    with no such line is sent none."""
    from refactory_dsh import lowering, worker_node
    from refactory_dsh.nn.executor.context import WRITES_MARK, WRITES_RULE
    from refactory_dsh.run import NODE_ENV

    graph = _two_step_loop()
    # Declared in one order, lowered in another (the spine's workers get the reply's
    # file first and the rest sorted): the sentence names them in one order on both.
    graph.nodes["make"] = dataclasses.replace(
        graph.nodes["make"], prompt_template=f"Make it.\n\n{WRITES_MARK}",
        writes=("make.txt", "notes.md", "book.bin"))
    said = WRITES_RULE.format(files="`book.bin`, `notes.md`")
    walk = tmp_path / "walk"
    walk.mkdir()
    (walk / "rules.md").write_text("Totals add up.")

    class Noting(_Maker):
        def complete(self, prompt: str, *, system: str = "") -> str:
            if "Make it." in prompt:
                (self.run / "notes.md").write_text(f"notes {len(self.prompts)}")
            return super().complete(prompt, system=system)

    model = Noting(walk)
    ran = nn.execute(graph, walk, model=model)
    assert ran.exit_ok, ran.error
    makes = [p for _s, p in model.prompts if "Make it." in p]
    looks = [p for _s, p in model.prompts if "Look at it." in p]
    assert makes and all(f"Make it.\n\n{said}" in p and WRITES_MARK not in p for p in makes)
    assert looks and not any(said.split(":")[0] in p for p in looks)

    spine = tmp_path / "spine"
    spine.mkdir()
    lowering.write_declarations({"graph": graph.to_state()}, spine)
    sent: dict[str, str] = {}

    class Client:
        def __init__(self, **_kw: Any) -> None: ...
        def for_node(self, _node: str, role: str = "worker") -> "Client": return self
        def context(self) -> dict: return {}
        def route(self) -> dict: return {"worker_backend": "dsh"}

    def deliver(_workdir: Path, node: str, *, prompt: str, **_kw: Any):
        sent[node] = prompt
        return "done", {"node": node, "status": "delivered"}

    step = graph.nodes["make"]
    spec = {"schema_version": 1, "node_id": "make", "prompt": step.prompt_template,
            "reads": list(step.reads), "writes": ["make.txt", "book.bin", "notes.md"],
            "model_context": {"provider": "test", "model": "test"}}
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(NODE_ENV, json.dumps({"id": "make"}))
        patch.setattr("refactory_dsh.model.DshModelClient", Client)
        patch.setattr("refactory_dsh.node_retry.deliver", deliver)
        patch.setattr("refactory_dsh.workers.resumable", lambda client, *_a, **_k: client)
        try:
            worker_node.execute(spec, spine)
        except Exception:  # noqa: BLE001 - only what it sent is read here
            assert "make" in sent
    assert f"Make it.\n\n{said}" in sent["make"] and WRITES_MARK not in sent["make"]


def _quoting_loop() -> nn.Graph:
    """The review loop, its reviewer told what ``write`` was asked to do, as a step an
    operator adds beside ``write`` is (`core_ops.build._anchor_instructions`)."""
    from refactory_dsh.nn.core_ops.build import _anchor_instructions

    graph = _review_loop(False)
    quote, _knobs = _anchor_instructions(graph.nodes["write"], {"knobs": {}})
    graph.nodes["review"] = dataclasses.replace(
        graph.nodes["review"], prompt_template=f"Review it.\n\n{quote}")
    return graph


class _Critic(FakeModel):
    """Sends ``write`` back once, saying why."""

    def __init__(self) -> None:
        super().__init__()
        self.reviews = 0

    def complete(self, prompt: str, *, system: str = "") -> str:
        super().complete(prompt, system=system)
        if "Review it." in prompt:
            self.reviews += 1
            return "reloop\n\nShow the step." if self.reviews == 1 else "proceed"
        return "B"


_QUOTE = ("## What `write` was asked to do\nBetween the two lines of dashes is what the step "
          "`write` received, quoted whole. It was addressed to `write`.\n----------\n")


def test_a_quote_of_a_step_sent_back_says_what_it_received_on_that_visit(tmp_path):
    """[both runtimes] A step that quotes what ``write`` received is shown ``write``'s
    prompt on its first visit, and the send-back ``write`` was handed with it on the
    second: its two prompts differ. The walker run whole; the spine's worker for each
    step in turn."""
    from refactory_dsh import worker_node
    from refactory_dsh.agent_delivery import received
    from refactory_dsh.run import NODE_ENV

    graph = _quoting_loop()
    model = _Critic()
    result = nn.execute(graph, tmp_path / "walk", model=model)
    assert result.exit_ok, result.error
    reviews = [_task(p) for _s, p in model.prompts if p.count("Review it.")]
    assert reviews == [f"Review it.\n\n{_QUOTE}Write it.\n----------",
                       f"Review it.\n\n{_QUOTE}## Feedback for this visit\n\nShow the step.\n\n"
                       "Write it.\n----------"]
    assert received(tmp_path / "walk", "write") == "Show the step."

    spine = tmp_path / "spine"
    (spine / "prompts").mkdir(parents=True)
    (spine / "prompts" / "fb.md").write_text("Show the step.\n")
    sent: list[str] = []

    class Client:
        def __init__(self, **_kw: Any) -> None: ...
        def for_node(self, _node: str, role: str = "worker") -> "Client": return self
        def context(self) -> dict: return {}
        def route(self) -> dict: return {"worker_backend": "dsh"}

    def deliver(_workdir: Path, node: str, *, prompt: str, **_kw: Any):
        sent.append(prompt)
        return "done", {"node": node, "status": "delivered"}

    def worker(name: str, feedback: bool) -> None:
        step = graph.nodes[name]
        spec = {"schema_version": 1, "node_id": name, "prompt": step.prompt_template, "reads": [],
                "writes": list(step.writes), "model_context": {"provider": "test", "model": "test"}}
        manifest = {"id": name, **({"feedback_file": str(spine / "prompts" / "fb.md")} if feedback else {})}
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv(NODE_ENV, json.dumps(manifest))
            patch.setattr("refactory_dsh.model.DshModelClient", Client)
            patch.setattr("refactory_dsh.node_retry.deliver", deliver)
            patch.setattr("refactory_dsh.workers.resumable", lambda client, *_a, **_k: client)
            try:
                worker_node.execute(spec, spine)
            except Exception:  # noqa: BLE001 - only what it sent is read here
                pass

    for name, feedback in (("write", False), ("review", False), ("write", True), ("review", False),
                           ("write", False), ("review", False)):
        worker(name, feedback)
    assert len(sent) == 6
    # The same two prompts as on the walker; a later visit handed nothing quotes none.
    assert [sent[1], sent[3], sent[5]] == [reviews[0], reviews[1], reviews[0]]
    assert sent[2].startswith("## Feedback for this visit\n\nShow the step.\n\n")


def _two_step_loop() -> nn.Graph:
    """``make`` writes a workbook, ``look`` reports on it, a code gate reads all of it
    and its own rules and sends back to ``make``; ``look`` is the step it judged."""
    from refactory_dsh import snippet

    graph = nn.Graph()
    graph.add(nn.Node("make", "agent", prompt_template="Make it.", writes=("make.txt", "book.bin")))
    graph.add(nn.Node("look", "agent", prompt_template="Look at it.", reads=("book.bin",),
                      writes=("look.txt", "report.md")))
    graph.add(nn.Node("check", "gate", evaluator=snippet.GATE,
                      reads=("book.bin", "look.txt", "report.md", "rules.md"),
                      max_iterations=2, code=_CHECK))
    graph.add(nn.Node("done", "op", call="loop_ops:noop", reads=("book.bin",)))
    graph.connect("make", "look")
    graph.connect("look", "check")
    graph.connect("check", "make", condition="reloop")
    graph.connect("check", "done", condition="proceed")
    return graph


def test_each_step_a_reason_goes_to_is_told_only_the_files_it_cannot_see(tmp_path):
    """One reason goes to the step the gate goes back to and to the step it judged. Each
    is told its own files: none it reads or wrote, a file that is not text by name only,
    and the gate's reason whole, however long the files are."""
    from refactory_dsh import lowering
    from refactory_dsh.nn.loops import blind_reloops, unseen_reads
    from refactory_dsh.run import REASON_LIMIT, _clipped, declarations, sent_back, with_unseen_reads

    graph = _two_step_loop()
    blind = blind_reloops(graph)
    # ``look`` reads the workbook and wrote its reply and report: only the rules are new
    # to it. ``make`` wrote the workbook.
    assert blind == {"check": {"reloop": {"make": ["look.txt", "report.md", "rules.md"],
                                          "look": ["rules.md"]}}}
    lowering.write_declarations({"graph": graph.to_state()}, tmp_path)
    assert declarations(tmp_path, "make")["unseen_reads"] == unseen_reads(blind, "make") == {
        "check": {"reloop": ["look.txt", "report.md", "rules.md"]}}
    assert declarations(tmp_path, "look")["unseen_reads"] == {"check": {"reloop": ["rules.md"]}}
    assert "unseen_reads" not in declarations(tmp_path, "check")
    (tmp_path / "look.txt").write_text("All fine.")
    (tmp_path / "report.md").write_bytes(b"PK\x03\x04" + bytes(range(1, 256)) * 40)  # no NUL in it
    reason = "\n".join(f"REGRESSION cell {n}: was 1, now 2" for n in range(116))
    assert REASON_LIMIT - 250 < len(reason) < REASON_LIMIT - 100
    signed = sent_back(nn.Verdict("reloop", reason=reason), "check", blind["check"], tmp_path)
    # As the spine hands it on: the runner prints it under its limit, and nothing is cut.
    feedback = _clipped(signed.reason)
    assert feedback == signed.reason and feedback.startswith(reason)
    made = with_unseen_reads(feedback, unseen_reads(blind, "make"), tmp_path)
    assert made == (f"{reason}\n\n## Why this step is being redone\n"
                    "Gate `check` sent this step back (`reloop`).\n"
                    "It read these files, which this step is not given:\n\n"
                    "`look.txt`:\nAll fine.\n\n"
                    "`report.md`: not text (10204 bytes), so it is not shown here.")
    # Only the files of the gate that sent it back, on that verdict.
    for other in ({"other": {"reloop": ["look.txt"]}}, {"check": {"redo": ["look.txt"]}}):
        assert with_unseen_reads(feedback, other, tmp_path) == reason
    # The rules are not there: ``look`` has nothing to be shown, and is told the reason.
    assert with_unseen_reads(feedback, unseen_reads(blind, "look"), tmp_path) == reason
    # A reason over the runner's limit keeps head and tail; the gate's line is its tail.
    long = sent_back(nn.Verdict("reloop", reason=reason * 2), "check", blind["check"], tmp_path)
    cut = with_unseen_reads(_clipped(long.reason), unseen_reads(blind, "make"), tmp_path)
    assert "`look.txt`:\nAll fine." in cut and cut.startswith(reason[:1500])


def test_the_spines_runner_signs_only_what_lowering_declared_blind(tmp_path):
    """The spine's node runner (``python -m refactory_dsh.run``) prints the gate's reason
    before its verdict; the spine hands those lines to the steps the reason goes to.
    Blind: the gate's line, to which the step's worker adds the review, the walker's
    text exactly. Wired: nothing is added."""
    from refactory_dsh import lowering
    from refactory_dsh.run import NODE_ENV, WORKDIR_ENV, declarations, with_unseen_reads

    for wired in (False, True):
        run = tmp_path / str(wired)
        run.mkdir()
        graph = _review_loop(wired)
        lowering.write_declarations({"graph": graph.to_state()}, run)
        (run / "review.txt").write_text("reloop\n")
        env = {**os.environ, WORKDIR_ENV: str(run),
               NODE_ENV: json.dumps({"id": "check", "type": "GateNode", "reads": ["review.txt"]}),
               "PYTHONPATH": os.pathsep.join([str(TESTS), os.environ.get("PYTHONPATH", "")])}
        done = subprocess.run([sys.executable, "-m", "refactory_dsh.run", "refactory_dsh.snippet:verdict"],
                              env=env, cwd=run, capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr
        lines = done.stdout.strip().splitlines()
        assert lines[-1] == "reloop"
        reason = "\n".join(lines[:-1]).strip()
        if wired:
            assert reason == "" and "unseen_reads" not in declarations(run, "write")
        else:
            assert reason == ("## Why this step is being redone\n"
                              "Gate `check` sent this step back (`reloop`) without giving a reason.")
            told = with_unseen_reads(reason, declarations(run, "write")["unseen_reads"], run)
            assert told == _told(nn.Verdict("reloop"), ["review.txt"], run, gate="check")
            assert told.endswith("which this step is not given:\n\n`review.txt`:\nreloop")


def _spine_writes(graph: nn.Graph, run: Path, tmp_path: Path, monkeypatch: Any) -> list[str]:
    """The prompts write's worker is handed on the real spine drain: the prompt the spine
    rendered, with the reloop feedback the live state holds, as the worker sends them."""
    from refactory_dsh.agent_delivery import with_feedback
    from test_livemath_blocks import _spine

    record = tmp_path / f"drain-{run.name}.jsonl"
    monkeypatch.setenv("DRAIN_RECORD", str(record))
    rc = _spine(graph, run, tmp_path, agent_responses={"review": REVIEWS, "write": "B"})
    assert rc == 0
    sent = [json.loads(line) for line in record.read_text().splitlines()]
    # The worker renders the node's prompt with its feedback (`worker_node`), then the
    # delivery adds its preamble, as the walker does.
    from refactory_dsh.run import declarations, with_unseen_reads

    unseen = declarations(run, "write").get("unseen_reads")
    # The worker adds the gate's files as they are when the step is sent back: the
    # review then, not the one the finished run left.
    (run / "review.txt").write_text(REVIEWS[0])
    return [with_feedback(_task(e["prompt"]), with_unseen_reads(e.get("feedback", ""), unseen, run))
            for e in sent if e.get("node") == "write"]


@needs_spine
def test_both_runtimes_give_the_same_redo_prompts(tmp_path, monkeypatch):
    """[both runtimes] The blind loop's redo carries the review on the walker and on the
    spine, the same text; the wired loop's prompts are the same on both, with nothing
    added; a step shown another of the gate's files (the brief, its own answer) still
    gets the review, and only the review."""
    for wired in (False, True, "brief", "answer"):
        graph = _review_loop(wired)
        walker = _walked_writes(graph, tmp_path / f"walker-{wired}")
        spine = _spine_writes(graph, tmp_path / f"spine-{wired}", tmp_path, monkeypatch)
        assert walker == spine and len(walker) == 2, (wired, walker, spine)
        handed = wired is not True
        assert ("Why this step is being redone" in walker[1]) is handed
        assert ("`review.txt`:\nreloop" in walker[1]) is handed
        assert "`brief.json`" not in walker[1] and "`answer.txt`" not in walker[1]


def test_a_reloop_to_a_step_that_is_not_an_agent_is_warned_of():
    from refactory_dsh.nn.validate import wiring_warnings

    graph = nn.Graph()
    graph.add(nn.Node("build", "op", call="loop_ops:noop", writes=("prompt.txt",)))
    graph.add(nn.Node("decide", "agent", prompt_template="Decide.", reads=("prompt.txt",),
                      writes=("answer.txt",)))
    graph.add(nn.Node("gate", "gate", evaluator="loop_ops:three_passes", max_iterations=2,
                      reads=("answer.txt",), produces=("passes",)))
    graph.add(nn.Node("done", "op", call="loop_ops:noop", reads=("answer.txt",)))
    graph.connect("build", "decide")
    graph.connect("decide", "gate")
    graph.connect("gate", "build", condition="reloop")
    graph.connect("gate", "done", condition="proceed")
    warnings = wiring_warnings(graph)
    assert len(warnings) == 1 and warnings[0].startswith("W-reloop-target [gate]")
    assert "'build'" in warnings[0]
    text = ProposalContext(wiring_warnings=warnings).render()
    assert "Wiring warnings" in text and "W-reloop-target [gate]" in text
    good = nn.Graph()
    for node in graph.nodes.values():
        good.add(node)
    good.connect("build", "decide")
    good.connect("decide", "gate")
    good.connect("gate", "decide", condition="reloop")
    good.connect("gate", "done", condition="proceed")
    assert wiring_warnings(good) == []
    # An op that iterates on its own output (no agent wrote what the gate reads): no warning.
    counter = nn.Graph()
    counter.add(nn.Node("step", "op", call="loop_ops:noop", writes=("state.json",)))
    counter.add(nn.Node("check", "gate", evaluator="loop_ops:three_passes", max_iterations=2,
                        reads=("state.json",), produces=("passes",)))
    counter.add(nn.Node("done", "op", call="loop_ops:noop", reads=("state.json",)))
    counter.connect("step", "check")
    counter.connect("check", "step", condition="retry")
    counter.connect("check", "done", condition="proceed")
    assert wiring_warnings(counter) == []
    # A gate target takes the reason itself (design mode's send-backs, dm-226).
    to_gate = nn.Graph()
    for node in good.nodes.values():
        to_gate.add(node)
    to_gate.add(nn.Node("pick", "gate", evaluator="loop_ops:three_passes", max_iterations=2,
                        produces=("passes",)))
    to_gate.connect("build", "decide")
    to_gate.connect("decide", "gate")
    to_gate.connect("gate", "pick", condition="reloop")
    to_gate.connect("gate", "done", condition="proceed")
    to_gate.connect("pick", "build", condition="again")
    to_gate.connect("pick", "done", condition="proceed")
    assert not [w for w in wiring_warnings(to_gate) if "'pick'" in w]


def test_an_edit_that_adds_the_warning_is_told_so_in_its_reasoning_entry():
    """The loop names the warnings a candidate's own edit added (its state's, less its
    parent's), and the reasoning section says them, so a rejected edit's wiring is
    explained too."""
    from refactory_dsh.loop import _wiring_warnings
    from refactory_dsh.optim.base import _reasoning_lines

    graph = nn.Graph()
    graph.add(nn.Node("build", "op", call="loop_ops:noop", writes=("prompt.txt",)))
    graph.add(nn.Node("review", "agent", prompt_template="Review.", writes=("review.txt",)))
    graph.add(nn.Node("gate", "gate", evaluator="loop_ops:three_passes", max_iterations=2,
                      reads=("review.txt",), produces=("passes",)))
    graph.add(nn.Node("done", "op", call="loop_ops:noop", reads=("prompt.txt",)))
    graph.connect("build", "review")
    graph.connect("review", "gate")
    graph.connect("gate", "build", condition="reloop")
    graph.connect("gate", "done", condition="proceed")
    warnings = [w for w in _wiring_warnings({"graph": graph.to_state()})
                if w.startswith("W-reloop-target")]
    assert warnings and warnings[0].startswith("W-reloop-target")
    assert _wiring_warnings({"graph": {"nodes": "not a graph"}}) == []
    text = "\n".join(_reasoning_lines([{"id": "c", "epoch": 1, "gate": "rejected",
                                        "warnings": warnings, "edit": []}]))
    assert f"Wiring warning this edit added: {warnings[0]}" in text


def _prompt_built_by_an_op(with_check: bool) -> nn.Graph:
    """compare -> [meta_check] -> decide_prompt (an op that reads only compare's notes
    and sets the prompt fact) -> decide -> finish: B-s45 3eb923de5c6b's shape."""
    graph = nn.Graph()
    graph.add(nn.Node("compare", "agent", prompt_template="Compare.", writes=("compare_notes.txt",)))
    if with_check:
        graph.add(nn.Node("meta_check", "agent", prompt_template="Check the meta-option.",
                          reads=("compare_notes.txt",), writes=("meta_check.txt",)))
    graph.add(nn.Node("decide_prompt", "op", call="loop_ops:noop", reads=("compare_notes.txt",),
                      produces=("decide_prompt",)))
    graph.add(nn.Node("decide", "agent", prompt_template="{{decide_prompt}}\nWeigh ALL the notes above.",
                      writes=("answer.txt",)))
    graph.add(nn.Node("finish", "op", call="loop_ops:noop", reads=("answer.txt",)))
    order = ["compare", *(["meta_check"] if with_check else []), "decide_prompt", "decide", "finish"]
    for source, target in zip(order, order[1:]):
        graph.connect(source, target)
    return graph


def test_a_new_step_whose_output_nothing_reads_is_warned_of():
    from refactory_dsh.nn.validate import wiring_warnings

    seed, edited = _prompt_built_by_an_op(False), _prompt_built_by_an_op(True)
    warnings = wiring_warnings(edited, seed)
    assert len(warnings) == 1 and warnings[0].startswith("W-unread-output [meta_check]")
    assert "'meta_check.txt'" in warnings[0] and "`reads`" in warnings[0]
    assert wiring_warnings(seed, seed) == [], "the mode's own steps are not judged"
    # Once a later step declares the file, the step is read.
    wired = _prompt_built_by_an_op(True)
    wired.nodes["decide_prompt"] = dataclasses.replace(
        wired.nodes["decide_prompt"], reads=("compare_notes.txt", "meta_check.txt"))
    assert wiring_warnings(wired, seed) == []
    # A step that sets a fact, or the last step (its files are the output), is left alone.
    facts = _prompt_built_by_an_op(True)
    facts.nodes["meta_check"] = dataclasses.replace(facts.nodes["meta_check"], produces=("meta",))
    assert wiring_warnings(facts, seed) == []
    last = _prompt_built_by_an_op(False)
    last.nodes["finish"] = dataclasses.replace(last.nodes["finish"], writes=("result.txt",))
    assert wiring_warnings(last, seed) == [], "the last step's files are the output"


def test_the_loop_says_an_unread_step_beside_the_pipeline_and_in_the_edits_entry():
    from refactory_dsh.loop import _wiring_warnings

    seed = {"graph": _prompt_built_by_an_op(False).to_state()}
    edited = {"graph": _prompt_built_by_an_op(True).to_state()}
    assert [w.split(" ", 2)[:2] for w in _wiring_warnings(edited, seed)] == [
        ["W-unread-output", "[meta_check]:"]]
    assert _wiring_warnings(edited, edited) == []


# ── a round is gated together ───────────────────────────────────────────────


class _NoRollouts:
    def evaluate(self, *_args: Any, **_kwargs: Any) -> None:
        raise OuterLoopError("the rollout budget is spent")


def _gate(current: float, scores: dict[str, float]) -> ValidationGate:
    gate = ValidationGate()
    gate.current_id, gate.current_score = "cur", current
    gate.best_id, gate.best_score = "cur", current
    gate.cache = dict(scores)
    return gate


def _cand(cid: str, train: float | None) -> Candidate:
    return Candidate(id=cid, parent="cur", state={}, score=train)


def test_a_round_is_judged_against_its_starting_candidate_whatever_the_order():
    for order in (("a", "b"), ("b", "a")):
        gate = _gate(0.5, {"a": 0.6, "b": 0.7})
        accepted, rejected = gate.judge_round(_NoRollouts(), [_cand(c, 0.1) for c in order])
        assert [c.id for c in accepted] == ["b"] and [c.id for c in rejected] == ["a"]
        assert (gate.current_id, gate.current_score, gate.best_id) == ("b", 0.7, "b")


def test_a_val_tie_goes_to_the_higher_train_score_then_to_the_earlier():
    gate = _gate(0.5, {"a": 0.7, "b": 0.7})
    accepted, _ = gate.judge_round(_NoRollouts(), [_cand("a", 0.2), _cand("b", 0.3)])
    assert [c.id for c in accepted] == ["b"]
    gate = _gate(0.5, {"a": 0.7, "b": 0.7})
    accepted, _ = gate.judge_round(_NoRollouts(), [_cand("a", None), _cand("b", 0.0)])
    assert [c.id for c in accepted] == ["b"], "a failed train run counts lowest"
    gate = _gate(0.5, {"a": 0.7, "b": 0.7})
    accepted, _ = gate.judge_round(_NoRollouts(), [_cand("a", 0.3), _cand("b", 0.3)])
    assert [c.id for c in accepted] == ["a"]


def test_a_round_that_beats_nothing_keeps_the_current_candidate():
    gate = _gate(0.5, {"a": 0.5, "b": 0.4})
    accepted, rejected = gate.judge_round(_NoRollouts(), [_cand("a", 0.9), _cand("b", 0.9)])
    assert accepted == [] and [c.id for c in rejected] == ["a", "b"]
    assert gate.current_id == "cur"


def test_a_refused_rollout_judges_what_was_scored_and_leaves_the_rest():
    gate = _gate(0.5, {"a": 0.6})
    with pytest.raises(RoundStopped) as stopped:
        gate.judge_round(_NoRollouts(), [_cand("a", 0.1), _cand("b", 0.1), _cand("c", 0.1)])
    assert [c.id for c in stopped.value.accepted] == ["a"] and stopped.value.rejected == []
    assert gate.current_id == "a"


def test_the_loop_keeps_the_rounds_tie_winner_on_train_score(tmp_path, monkeypatch):
    """B-s42 round 3: two siblings tie on val above the current candidate. 7 comes first,
    6 has the higher train score (LevelProbe's train score falls as the level rises):
    6 is kept and becomes current, 7 is rejected."""
    monkeypatch.setattr(Loop, "_seed_population", lambda self, seed: None)
    val = (lambda run, cand: 0.5 if _level(cand) == 5 else 0.8)
    loop, _proposer, _report = _gated(tmp_path, monkeypatch, [[(5, 7), (5, 6)], []],
                                      val=val, epochs=2, batch_size=2)
    by_id = {c.id: c for c in loop.population}
    assert by_id[[c.id for c in loop.population if _level(c) == 6][0]].score > \
        by_id[[c.id for c in loop.population if _level(c) == 7][0]].score, "setup"
    assert [_level(by_id[cid]) for cid in loop._gate_accepted] == [5, 6]
    assert [_level(by_id[cid]) for cid in loop._gate_rejected] == [7]
    assert _level(by_id[loop._gate().current_id]) == 6


# ── the sandbox's start-up is not the code's time ───────────────────────────


def _slow_start(monkeypatch: Any, delay: float) -> None:
    """Stand the sandbox in with the bare driver behind a ``delay`` of start-up, so the
    two clocks can be told apart on any machine (no namespaces needed)."""
    from refactory_dsh import snippet

    command = ["bash", "-c", f'sleep {delay}; exec "$0" -I -S -c "$1"', sys.executable,
               snippet._DRIVER]
    # Linux's runner and macOS's alike.
    monkeypatch.setattr(snippet, "_command", lambda extra: command)
    monkeypatch.setattr(snippet, "_mac_command", lambda scratch, extra: command)
    # Only the clocks are under test: keep the preexec's own session (a timeout kills the
    # group) and leave out its caps, whose prctl(PR_SET_NO_NEW_PRIVS) is Linux-only.
    monkeypatch.setattr(snippet, "_confine", os.setsid)
    monkeypatch.setattr(snippet, "_confine_mac", os.setsid)


def test_a_slow_sandbox_start_is_not_counted_against_the_code(monkeypatch):
    """Two seconds to start and a one-second code limit: the code still runs, because
    the code's clock starts once the sandbox has (``STARTED``)."""
    from refactory_dsh import snippet

    _slow_start(monkeypatch, 2)
    assert snippet._sandboxed("def main(inp):\n    return inp + 1\n", 41, timeout_s=1,
                              extra=(), startup_s=30) == 42


def test_a_start_over_its_allowance_is_the_sandbox_unavailable_not_the_code(monkeypatch):
    from refactory_dsh import snippet

    _slow_start(monkeypatch, 3)
    monkeypatch.setattr(snippet, "STARTUP_S", 0.5)
    monkeypatch.setattr(snippet, "available", lambda: (True, ""))
    with pytest.raises(snippet.SandboxUnavailable,
                       match="cannot run here: the sandbox was unavailable: the sandbox did "
                             "not start within 0.5 s") as raised:
        snippet.execute("def main(inp):\n    return 1\n", {})
    assert "ran over" not in str(raised.value)
    # The code's own overrun is still the code's.
    _slow_start(monkeypatch, 0)
    with pytest.raises(snippet.SnippetTimeout, match="the code ran over its 1 s limit"):
        snippet._sandboxed("def main(inp):\n    while True:\n        pass\n", {},
                           timeout_s=1, extra=(), startup_s=30)


def test_a_failed_check_is_kept_for_a_bounded_time_across_processes(tmp_path, monkeypatch):
    """A busy machine pays one check per PROBE_CACHE_S, not one per op: a failed check is
    read back from the shared file by a fresh process, and taken again once it is old."""
    import time

    from refactory_dsh import snippet

    monkeypatch.setenv("REFACTORY_HOME", str(tmp_path))
    checks: list[int] = []

    def check():  # type: ignore[no-untyped-def]
        checks.append(1)
        return False, "the sandbox was unavailable: it did not start within 60 s"

    monkeypatch.setattr(snippet, "_check_sandbox", check)
    monkeypatch.setattr(snippet, "_PROBED", None)
    assert snippet.available()[0] is False and len(checks) == 1
    monkeypatch.setattr(snippet, "_PROBED", None)  # a fresh process
    assert snippet.available() == (False, "the sandbox was unavailable: it did not start "
                                          "within 60 s")
    assert len(checks) == 1, "read from the shared file, not checked again"
    later = time.time() + snippet.PROBE_CACHE_S + 1
    monkeypatch.setattr(snippet, "_PROBED", None)
    monkeypatch.setattr(time, "time", lambda: later)
    snippet.available()
    assert len(checks) == 2, "an old answer is checked again"


def test_the_offer_and_the_refusal_use_one_answer_per_request(tmp_path, monkeypatch):
    """The request's answer (``ProposalContext.sandbox``) decides both: the loop asks
    once per request, and the refusal judges by that answer, never asking again."""
    from refactory_dsh import snippet
    from refactory_dsh.optim.base import _code_node_refusals

    answers = iter([(True, ""), (False, "busy")])
    asked: list[int] = []

    def flipping():  # type: ignore[no-untyped-def]
        asked.append(1)
        return next(answers)

    monkeypatch.setattr(snippet, "available", flipping)
    monkeypatch.setattr(ValidationGate, "val_score", staticmethod(lambda run, c: _level(c) / 10))
    with _patch_mode(LevelProbe):
        loop = _loop(tmp_path, val_gate=True, epochs=1, allow_code_nodes=True)
        loop.init()
        ctx = loop._context()
    assert ctx.sandbox == (True, "") and ctx.code_nodes is True and len(asked) == 1
    proposer = ScriptedLevels([])
    proposer.propose_valid(ctx, 1, parents=[])
    assert proposer.sandbox == (True, "")
    coded = nn.Graph()
    coded.add(nn.Node("c", "op", call=snippet.RUN, code="def main(inp):\n    return {}\n"))
    code_node = {"graph": coded.to_state()}
    monkeypatch.setattr(snippet, "available", lambda: pytest.fail("asked again"))
    assert _code_node_refusals({}, code_node, True, (True, "")) == []
    assert "busy" in _code_node_refusals({}, code_node, True, (False, "busy"))[0]


# ── "structural" is the candidate's own edit ────────────────────────────────


def test_a_prompt_child_of_a_structural_parent_is_not_structural():
    edits = [{"op": "add_node", "node": {}, "position": {"start": True}},
             {"op": "set_knob", "name": "x", "value": 1}]
    child = Candidate(id="c", parent="p", state={}, edits=edits, step_edits=1)
    assert not child.is_structural() and child.describe()["structural"] is False
    assert child.lineage_is_structural()
    parent = Candidate(id="p", parent="s", state={}, edits=edits[:1], step_edits=1)
    assert parent.is_structural()
    compound = Candidate(id="d", parent="s", state={}, edits=edits, step_edits=2)
    assert compound.is_structural()


def test_structural_wins_count_only_a_structural_step(tmp_path, monkeypatch):
    """``_structural_wins`` and ``_structural_stats`` label a candidate by its own edit."""
    edits = [{"op": "add_node", "node": {}, "position": {"start": True}},
             {"op": "set_knob", "name": "x", "value": 1}]
    parent = Candidate(id="p", parent=None, state={}, edits=[], score=0.1, evaluated=True)
    child = Candidate(id="c", parent="p", state={}, edits=edits, step_edits=1, score=0.5,
                      evaluated=True)
    fake = SimpleNamespace(population=[parent, child], rejections=[], _row=lambda c: {"id": c.id},
                           _op_mix=lambda: {}, config=SimpleNamespace(val_gate=False),
                           _custom_strategy=None)
    assert Loop._structural_wins(fake, [child, parent]) == []
    assert Loop._structural_stats(fake)["structural_candidates"] == 0


# ── reader item ids ─────────────────────────────────────────────────────────


def test_a_readers_ids_outside_its_group_are_dropped_and_said(tmp_path):
    from refactory_dsh.optim.base import _trajectories
    from refactory_dsh.optim.random_optimizer import AutoresearchOptimizer

    class Reader:
        def complete(self, prompt: str, *, system: str = "") -> str:
            return json.dumps({"failure_patterns": [
                {"pattern": "skips option C", "step": "decide", "items": ["a", "v:8"],
                 "evidence": ["q"]}], "success_patterns": []})

    optimizer = AutoresearchOptimizer(Reader(), k=1)
    findings, failures = optimizer._read(ProposalContext(mode_name="m"),
                                         [[("a", "block a")], [("b", "block b")]])
    assert not failures
    first = findings[0]["failure_patterns"][0]
    assert first["items"] == ["a"] and first["not_in_group"] == ["v:8"]
    records = [{"id": i, "passed": False, "score": 0.0, "prediction": "x" * 3000,
                "exchanges": [{"node": "s", "prompt": "p", "response": "r" * 3000}]}
               for i in ("a", "b")]
    text = "\n".join(_trajectories(records, budget=6000, findings=findings))
    assert "items a; it also named v:8, not an item of its group, so dropped)" in text


# ── request labels ──────────────────────────────────────────────────────────


def test_scoring_is_always_raw():
    result = Loop.scoring(SimpleNamespace(config=SimpleNamespace()))
    assert result["compared"] == "raw"
    assert "penalized" not in json.dumps(result)


def test_the_mean_is_named_for_what_it_is_over(tmp_path, monkeypatch):
    text = ProposalContext(mean_score=0.25, mean_over=7).render()
    assert "Mean over the 7 candidate(s) scored so far: 0.25." in text
    assert "Batch mean" not in text
    seen: list[ProposalContext] = []

    class Recording(ScriptedLevels):
        def propose(self, ctx, n, parents):  # type: ignore[no-untyped-def]
            seen.append(ctx)
            return super().propose(ctx, n, parents)

    monkeypatch.setattr(ValidationGate, "val_score", staticmethod(lambda run, c: _level(c) / 10))
    with _patch_mode(LevelProbe):
        loop = _loop(tmp_path, val_gate=True, epochs=2)
        loop.optimizer = Recording([[(5, 6)], []])
        loop.run()
    assert seen and all(ctx.mean_over > 0 for ctx in seen)
    assert "Mean over the" in seen[-1].render() and "Batch mean" not in seen[-1].render()


def test_frozen_knobs_are_left_out_of_the_knob_attribution(tmp_path, monkeypatch):
    monkeypatch.setattr(ValidationGate, "val_score", staticmethod(lambda run, c: _level(c) / 10))
    with _patch_mode(LevelProbe):
        loop = _loop(tmp_path, val_gate=True, epochs=2)
        loop.optimizer = ScriptedLevels([[(5, 6)], []])
        loop.run()
    evaluated = loop._evaluated()
    for candidate in evaluated:
        candidate.state["knobs"]["workers"] = {
            "value": 4, "spec": {"kind": "int", "default": 1, "lo": 1, "hi": 64, "frozen": True}}
    attribution = loop._knob_attribution(evaluated)
    assert "level" in attribution and "workers" not in attribution
    loop.config = dataclasses.replace(loop.config, frozen=("level",))
    assert "level" not in loop._knob_attribution(evaluated)
    loop.config = dataclasses.replace(loop.config, frozen=())
    loop.parameters = {**loop.parameters,
                       "level": dataclasses.replace(loop.parameters["level"], frozen=True)}
    assert "level" not in loop._knob_attribution(evaluated)


# ── the portfolio report's shadowed rule ────────────────────────────────────


def test_a_sibling_beaten_by_one_proposed_after_it_is_shadowed(tmp_path, monkeypatch):
    """Seed 5 gets 6 (proposed first) and then 7: both beat 5 on val, 7 wins the round.
    6 is rejected although it beat its parent: shadowed, though the winner came after."""
    monkeypatch.setattr(Loop, "_seed_population", lambda self, seed: None)
    loop, _proposer, _report = _gated(tmp_path, monkeypatch, [[(5, 6), (5, 7)], []],
                                      epochs=2, batch_size=2)
    by_level = {_level(c): c.id for c in loop.population}
    for level, edit_level in ((6, "prompt_knob"), (7, "pipeline")):
        loop.proposals[by_level[level]]["level"] = edit_level
    report = loop._portfolio_report()
    [round_] = [entry["candidates"] for entry in report["per_round"]
                if {c["id"] for c in entry["candidates"]} == {by_level[6], by_level[7]}]
    first, second = round_
    assert (first["id"], first["gate"], first["shadowed"]) == (by_level[6], "rejected", True)
    assert second["id"] == by_level[7] and second["kept"] and not second["shadowed"]


# ── design mode declares what synthesize_qa reads ───────────────────────────


def test_design_modes_judging_leaves_no_unread_output():
    """Since C52 there is no coverage re-run (``qa_director_rerun``) to declare a reader
    for; the wiring check still finds a reader for every output of the judging."""
    from refactory_dsh.design import DesignMode
    from refactory_dsh.nn.graph import Graph
    from refactory_dsh.nn.validate import wiring_warnings

    graph = Graph.from_state(DesignMode().state_dict()["graph"])
    assert "reviews/qa-rerun.md" not in graph.nodes["synthesize_qa"].reads
    assert "qa_director_rerun" not in graph.nodes
    assert not [w for w in wiring_warnings(graph) if w.startswith("W-unread-output")]
