"""The platform wires what a structural proposal adds: every operator, asked with its shape
only (operator, position, kind, text) and none of the data fields (``produces``, ``writes``,
``reads``, ``sees``, ``context``, ``to``, ``takes_over``, ``sealed``), on the walker and the
spine. Each case runs the edited pass on one item and reads, from the prompts the run sent,
that the added step was given its inputs and that its output reached the step after it; for
a gate, that its verdict steered the pass and its reason arrived.

Two operators take a field by definition and keep it: ``map`` takes ``over`` (what it maps
over), and ``rewire`` takes ``sees`` (what a step is given is all it changes)."""
from __future__ import annotations

import dataclasses
import types

import pytest

import structure_fuzz as sf
from refactory_dsh import nn
from test_crashed_step_retry import WORKER_CRASH, needs_spine
from test_strict_wiring import _run
from combo_mode import SEED_PROMPT
from trial_audit_mode import Polished

DATA_FIELDS = {"produces", "writes", "reads", "context", "to", "takes_over", "sealed"}
RUNTIMES = ["walker", pytest.param("spine", marks=needs_spine)]
BASE = {"Polish ": ["OK:t1 polished"], "Item ": ["OK:t1", "OK:t1 again"]}


def _code(step: str) -> str:
    """A code step that says, in the fact named after it, everything it was given."""
    return ("def main(inp):\n"
            "    seen = ' | '.join(f'{k}={v}'.strip() for k, v in "
            "sorted({**inp['facts'], **inp['files']}.items()))\n"
            f"    return {{'facts': {{{step!r}: 'CODE-{step} saw ' + seen}}}}\n")


def _judge(back: str) -> str:
    """A code judge: ``back`` with a reason the first time, ``proceed`` once redone."""
    return ("def main(inp):\n"
            "    seen = ' '.join(str(v) for v in {**inp['facts'], **inp['files']}.values())\n"
            f"    return {{'verdict': 'proceed' if 'again' in seen or 'revised' in seen else "
            f"{back!r}, 'reason': 'MARK-REASON'}}\n")


_WRITE_ANSWER = ("def main(inp):\n"
                 "    return {'files': {'answer.txt': 'OK:' + inp['facts']['question'] + ' %s'}}\n")
_JOIN = ("def main(inp):\n"
         "    files = inp['files']\n"
         "    return {'facts': {'joined': 'CODE-joined saw ' + ' '.join([\n"
         "        files.get('solve_map_1.txt') or '-', files.get('solve_map_2.txt') or '-',\n"
         "        files.get('solve_map_3.txt') or '-', files.get('solve_map_4.txt') or '-'])}}\n")
_UNDECLARED = ("def main(inp):\n"
               "    return {'files': {'report.md': 'MARK-report ' + inp['files']['answer.txt']}}\n")
_TWO = [{"kind": "agent", "text": "Critique A."}, {"kind": "agent", "text": "Critique B."}]
_CRITICS = {"Critique A": ["MARK-crit-a"], "Critique B": ["MARK-crit-b"]}
_REVIEW = {"op": "insert", "after": "solve", "kind": "agent", "text": "Review the answer.",
           "id": "review"}

# name: (edits, scripted answers by a piece of the prompt, {prompt piece: what it must hold})
CASES: dict[str, tuple[list[dict], dict[str, list[str]], dict[str, list[str]]]] = {
    "insert-agent": (
        [{"op": "insert", "after": "solve", "kind": "agent", "text": "Review the answer."}],
        {"Review ": ["MARK-review"]},
        {"Review ": ["t1", "OK:t1"], "Polish ": ["MARK-review"]}),
    "insert-code": (
        [{"op": "insert", "after": "solve", "kind": "code", "id": "digest",
          "text": _code("digest")}], {},
        {"Polish ": ["CODE-digest saw answer.txt=OK:t1 | question=t1"]}),
    "insert-before-agent": (
        [{"op": "insert", "before": "solve", "kind": "agent", "text": "Plan the answer."}],
        {"Plan ": ["MARK-plan"]},
        {"Plan ": ["t1"], "Item ": ["MARK-plan"]}),
    "remove": (
        [_REVIEW, {"op": "remove", "step": "review"}], {},
        {"Polish ": ["OK:t1"]}),
    "parallelize-copies": (
        [{"op": "parallelize", "steps": ["solve"], "copies": 2}], {},
        {"Polish ": ["### solve_copy1.txt\nOK:t1", "### solve_copy2.txt\nOK:t1"]}),
    "parallelize-agent-code": (
        [{"op": "parallelize", "after": "solve",
          "new": [{"kind": "agent", "text": "Critique A."},
                  {"kind": "code", "id": "crit_b", "text": _code("crit_b")}]}],
        _CRITICS,
        {"Critique A": ["t1", "OK:t1"],
         "Polish ": ["MARK-crit-a", "CODE-crit_b saw answer.txt=OK:t1 | question=t1"]}),
    "serialize": (
        [{"op": "parallelize", "after": "solve", "new": _TWO},
         {"op": "serialize", "fork": "solve_fork"}], _CRITICS,
        {"Critique A": ["OK:t1"], "Critique B": ["OK:t1"],
         "Polish ": ["MARK-crit-a", "MARK-crit-b"]}),
    "branch-agent": (
        [{"op": "parallelize", "after": "solve", "new": _TWO},
         {"op": "branch", "fork": "solve_fork", "kind": "agent", "text": "Critique C."}],
        {**_CRITICS, "Critique C": ["MARK-crit-c"]},
        {"Critique C": ["t1", "OK:t1"], "Polish ": ["MARK-crit-c"]}),
    "branch-code": (
        [{"op": "parallelize", "after": "solve", "new": _TWO},
         {"op": "branch", "fork": "solve_fork", "kind": "code", "id": "crit_c",
          "text": _code("crit_c")}], _CRITICS,
        {"Polish ": ["CODE-crit_c saw answer.txt=OK:t1 | question=t1"]}),
    "rewire": (
        [_REVIEW, {"op": "rewire", "step": "review", "sees": ["question"]}],
        {"Review ": ["MARK-review"]},
        {"Review ": ["## Question\nt1"], "Polish ": ["MARK-review"]}),
    "loop-agent": (
        [{"op": "loop", "step": "solve", "judge": "agent", "text": "Is it right?"}],
        {"Is it right": ["reloop\nMARK-REASON", "proceed\nfine"]},
        {"Is it right": ["t1", "OK:t1"], "Item ": ["## Feedback for this visit\nMARK-REASON"],
         "Polish ": ["OK:t1 again"]}),
    "loop-code": (
        [{"op": "loop", "step": "solve", "judge": "code", "text": _judge("reloop")}], {},
        {"Item ": ["## Feedback for this visit\nMARK-REASON"], "Polish ": ["OK:t1 again"]}),
    "route-agent": (
        [{"op": "route", "after": "solve", "judge": "agent", "text": "Choose."}],
        {"Choose.": ["revise\nMARK-REASON"], "Review the work above": ["OK:t1 revised"]},
        {"Choose.": ["t1", "OK:t1"],
         "Review the work above": ["MARK-REASON", "### answer.txt\nOK:t1"],
         "Polish ": ["OK:t1 revised"]}),
    "route-code": (
        [{"op": "route", "after": "solve", "judge": "code", "text": _judge("revise")}],
        {"Review the work above": ["OK:t1 revised"]},
        {"Review the work above": ["MARK-REASON", "### answer.txt\nOK:t1"],
         "Polish ": ["OK:t1 revised"]}),
    "split-agent": (
        [{"op": "split", "step": "solve",
          "into": [{"kind": "agent", "text": "Draft."}, {"kind": "agent", "text": "Finish."}]}],
        {"Draft.": ["MARK-draft"], "Finish.": ["OK:t1 finished"]},
        {"Draft.": ["t1"], "Finish.": ["MARK-draft"], "Polish ": ["OK:t1 finished"]}),
    "split-code": (
        [{"op": "split", "step": "solve",
          "into": [{"kind": "code", "id": "pre", "text": _code("pre")},
                   {"kind": "agent", "text": "Finish."}]}],
        {"Finish.": ["OK:t1 finished"]},
        {"Finish.": ["CODE-pre saw question=t1"], "Polish ": ["OK:t1 finished"]}),
    "merge-agent": (
        [{"op": "merge", "steps": ["solve", "polish"], "text": "Do both."}],
        {"Do both.": ["OK:t1 merged"]},
        {"Do both.": ["t1"]}),
    "merge-code": (
        [{"op": "merge", "steps": ["solve", "polish"], "kind": "code",
          "text": _WRITE_ANSWER % "merged"}], {}, {}),
    "fallback-agent": (
        [{"op": "fallback", "step": "solve", "kind": "agent", "text": "Answer simply."}],
        {"Answer simply": ["OK:t1 simply"], "Item ": [WORKER_CRASH]},
        {"Answer simply": ["t1"], "Polish ": ["OK:t1 simply"]}),
    "fallback-code": (
        [{"op": "fallback", "step": "solve", "kind": "code", "text": _WRITE_ANSWER % "by code"}],
        {"Item ": [WORKER_CRASH]},
        {"Polish ": ["OK:t1 by code"]}),
    "map-agent": (
        [{"op": "map", "after": "solve", "over": "solve", "text": "Check this line.",
          "combine": {"kind": "agent", "text": "Combine."}}],
        {"Check this line": ["MARK-line"], "Combine.": ["MARK-combined"]},
        {"Check this line": ["Element 1 of 1\nOK:t1"], "Combine.": ["MARK-line"],
         "Polish ": ["MARK-combined"]}),
    "map-code": (
        [{"op": "map", "after": "solve", "over": "solve", "text": "Check this line.",
          "combine": {"kind": "code", "id": "joined", "text": _JOIN}}],
        {"Check this line": ["MARK-line"]},
        {"Check this line": ["Element 1 of 1\nOK:t1"],
         "Polish ": ["CODE-joined saw MARK-line"]}),
}
MERGED = {"merge-agent": "OK:t1 merged", "merge-code": "OK:t1 merged"}


class KnobPolished(Polished):
    """The toy mode with each agent's prompt a knob of its own, as a mode's prompts
    usually are: an operator puts a new step's output into the next step's knob, and
    ``remove`` takes it out again."""

    @classmethod
    def declare(cls) -> dict[str, nn.Knob]:
        return {**super().declare(),
                "solve_task": nn.Knob("Item {{question}}", "str", description="solve's task"),
                "polish_task": nn.Knob("Polish {{question}}", "str", description="polish's task")}

    def build(self) -> nn.Graph:
        graph = super().build()
        for step in ("solve", "polish"):
            graph.nodes[step] = dataclasses.replace(
                graph.nodes[step], knobs=(*graph.nodes[step].knobs, f"{step}_task"),
                field_bindings=(*graph.nodes[step].field_bindings,
                                ("prompt_template", f"{step}_task")))
        return graph


def _applied(edits: list[dict], mode: type = KnobPolished) -> dict:
    """The seed with ``edits`` applied the way a proposal's are (`Run.attempt`)."""
    applier = sf.Applier(sf.Seed("polished", mode))
    current = applier.seed_candidate()
    seen: set[str] = set()  # a remove that undoes an insert gives the seed again
    for edit in edits:
        given = {key for step in (edit, *edit.get("new", ()), *edit.get("into", ()),
                                  edit.get("combine") or {}) for key in step}
        assert not given & DATA_FIELDS, given & DATA_FIELDS
        current = applier.attempt(current, edit, seen)
        assert not isinstance(current, list), current
        seen.add(current.id)
    return current.state


def _flat(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.splitlines() if line.strip())


#: The toy mode with its agents' prompts knobs of their own, and as it is: no prompt a knob.
MODES = {"knobs": KnobPolished, "no-knobs": Polished}


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("runtime", RUNTIMES)
def test_an_operator_given_no_data_field_is_wired_by_the_platform(tmp_path, runtime, mode,
                                                                 name):
    edits, plan, expected = CASES[name]
    state = _applied(edits, MODES[mode])
    # A new step's own text is matched before the seed's: its prompt may quote what the
    # step beside it was told, which holds the seed's text too.
    dsh, item, error = _run(runtime, state, tmp_path, {**plan, **{k: v for k, v in BASE.items() if k not in plan}})
    assert error is None, error
    for key, pieces in expected.items():
        sent = [_flat(prompt) for prompt in dsh.prompts(key)]
        assert sent, (key, "was sent no prompt")
        for piece in pieces:
            assert any(piece in prompt for prompt in sent), (key, piece, sent)
    answer = (item / "answer.txt").read_text().strip()
    assert answer == MERGED.get(name, "OK:t1 polished")
    if name == "remove":
        assert not dsh.prompts("Review "), "the removed step still ran"
        assert all("{{review}}" not in prompt and "## Review" not in prompt
                   for prompt in dsh.prompts("Polish "))


@pytest.mark.xfail(strict=True, reason="a code step's file reaches the next step only when "
                   "the step declares it: the runner refuses a returned file that is not "
                   "declared, and a step's reads are fixed before the run")
@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_code_steps_undeclared_file_reaches_the_step_after_it(tmp_path, runtime):
    state = _applied([{"op": "insert", "after": "solve", "kind": "code", "id": "digest",
                       "text": _UNDECLARED}])
    dsh, _item, _error = _run(runtime, state, tmp_path, BASE)
    assert any("MARK-report OK:t1" in prompt for prompt in dsh.prompts("Polish "))


_BARE = {
    "insert-agent": {"op": "insert", "after": "solve", "kind": "agent", "id": "review",
                     "text": "Review the answer."},
    "insert-code": {"op": "insert", "after": "solve", "kind": "code", "id": "review",
                    "text": _code("review")},
    "insert-before": {"op": "insert", "before": "solve", "kind": "agent", "id": "review",
                      "text": "Plan the answer."},
}


def _seed() -> dict:
    return sf.Applier(sf.Seed("polished", Polished)).seed_state


def _receiver(edit: dict) -> str:
    return "solve" if "before" in edit else "polish"


@pytest.mark.parametrize("name", list(_BARE))
def test_a_step_before_one_whose_prompt_is_no_knob_is_wired_by_a_knob_the_platform_makes(name):
    """The receiving agent stays as the seed has it, its declared prompt too; the one new
    thing is its ``<id>__task`` knob, marked as the platform's, its default that prompt and
    its value that prompt with the section for the new step's output."""
    seed, state = _seed(), _applied([_BARE[name]], Polished)
    step = _receiver(_BARE[name])
    made = state["knobs"][f"{step}__task"]
    declared = seed["graph"]["nodes"][step]["prompt_template"]
    assert made["spec"]["platform"] is True and made["spec"]["default"] == declared
    assert made["value"] == f"{declared}\n\n## Review\n{{{{review}}}}"
    before, after = seed["graph"]["nodes"][step], state["graph"]["nodes"][step]
    assert after["knobs"] == [*before["knobs"], f"{step}__task"]
    assert after["field_bindings"] == [*before.get("field_bindings", []),
                                       ["prompt_template", f"{step}__task"]]
    assert {k: v for k, v in after.items() if k not in ("knobs", "field_bindings")} \
        == {k: v for k, v in before.items() if k not in ("knobs", "field_bindings")}
    assert set(state["knobs"]) - set(seed["knobs"]) - {f"{step}__task"} \
        <= {"review__task", "review__system_prompt", "review__code"}


@pytest.mark.parametrize("name", list(_BARE))
def test_removing_the_added_step_gives_the_seed_back_exactly(name):
    state = _applied([_BARE[name], {"op": "remove", "step": "review"}], Polished)
    assert state == _seed()


def test_removing_the_added_step_keeps_a_prompt_knob_the_mode_declared():
    state = _applied([_BARE["insert-agent"], {"op": "remove", "step": "review"}], KnobPolished)
    assert state == sf.Applier(sf.Seed("polished", KnobPolished)).seed_state


def test_the_platforms_knob_stays_while_it_holds_more_than_the_declared_prompt():
    """A second added step's output, or a text a later round set, keeps the knob: only the
    removed step's section goes."""
    two = {"op": "parallelize", "after": "solve",
           "new": [{"kind": "agent", "id": "review", "text": "Review the answer."},
                   {"kind": "agent", "id": "audit", "text": "Audit the answer."}]}
    state = _applied([two, {"op": "remove", "step": "review"}], Polished)
    assert _flat(state["knobs"]["polish__task"]["value"]) == "Polish {{question}}\n## Audit\n{{audit}}"
    assert _applied([two, {"op": "remove", "step": "review"},
                     {"op": "remove", "step": "audit"}], Polished) == _seed()
    tuned = "Polish {{question}} with care.\n\n## Review\n{{review}}"
    state = _applied([_BARE["insert-agent"],
                      {"op": "set_knob", "name": "polish__task", "value": tuned},
                      {"op": "remove", "step": "review"}], Polished)
    assert state["knobs"]["polish__task"]["value"] == "Polish {{question}} with care."
    assert state["knobs"]["polish__task"]["spec"]["platform"] is True


def test_a_mode_built_outside_a_proposal_is_not_given_a_knob():
    """The platform makes a knob only for a proposal's edit: the same operator applied
    while a mode is built leaves the next step's prompt as it is declared."""
    from refactory_dsh.nn import edits as nn_edits

    state = nn_edits.apply(_BARE["insert-agent"], _seed())
    assert "polish__task" not in state["knobs"]
    assert state["graph"]["nodes"]["polish"] == _seed()["graph"]["nodes"]["polish"]


_ECHO = {"op": "insert", "after": "solve_revise", "kind": "code", "id": "echo",
         "writes": ["echo.txt"], "to": "polish",
         "text": "def main(inp):\n    return {'files': {'echo.txt': 'MARK-echo'}}\n"}


def _routed_echo(verdict: str) -> dict:
    """A route after ``solve`` (``verdict`` is its judge's), then a code step on its
    ``revise`` way that only writes a file, handed to ``polish``, where the ways meet."""
    applier = sf.Applier(sf.Seed("polished", KnobPolished))
    current = applier.seed_candidate()
    for edit in ({"op": "route", "after": "solve", "judge": "code", "text": _judge(verdict)},
                 _ECHO):
        current = applier.attempt(current, edit, set())
        assert not isinstance(current, list), current
    return current.state


@pytest.mark.parametrize("taken", [True, False], ids=["way-taken", "way-not-taken"])
@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_file_made_on_one_way_reaches_the_step_where_the_ways_meet(tmp_path, runtime, taken):
    """The file is no read of ``polish`` (not every path makes it): a collect step right
    after the writer hands it on as a fact, in a section ``polish`` has only on an item
    that took the way."""
    state = _routed_echo("revise" if taken else "proceed")
    assert "echo.txt" not in state["graph"]["nodes"]["polish"]["reads"]
    assert state["graph"]["nodes"]["echo_files"]["reads"] == ["echo.txt"]
    assert state["knobs"]["polish_task"]["value"].endswith(
        "{% if echo_files %}## Echo files\n{{echo_files}}{% endif %}")
    plan = {"Review the work above": ["OK:t1 revised"], **BASE}
    dsh, item, error = _run(runtime, state, tmp_path, plan)
    assert error is None, error
    [polish] = [_flat(prompt) for prompt in dsh.prompts("Polish ")]
    assert ("## Echo files\n### echo.txt\nMARK-echo" in polish) is taken, polish
    assert "{{" not in polish and "{%" not in polish, polish
    assert (item / "answer.txt").read_text().strip() == "OK:t1 polished"


def test_removing_the_writer_takes_its_collect_step_and_section_with_it():
    applier = sf.Applier(sf.Seed("polished", KnobPolished))
    routed = applier.attempt(applier.seed_candidate(), {
        "op": "route", "after": "solve", "judge": "code", "text": _judge("revise")}, set())
    echoed = applier.attempt(routed, _ECHO, set())
    back = applier.attempt(echoed, {"op": "remove", "step": "echo"}, set())
    assert not isinstance(back, list), back
    assert back.state == routed.state


def test_a_file_every_path_makes_stays_a_read_of_the_step_after_it():
    applier = sf.Applier(sf.Seed("polished", KnobPolished))
    out = applier.attempt(applier.seed_candidate(), {**_ECHO, "after": "solve"}, set())
    assert not isinstance(out, list), out
    assert "echo.txt" in out.state["graph"]["nodes"]["polish"]["reads"]
    assert "echo_files" not in out.state["graph"]["nodes"]


@pytest.mark.parametrize("mode", list(MODES))
def test_removing_the_writer_gives_a_to_step_its_prompt_back(mode):
    """'to' naming a step, its prompt a knob or not: `remove` of the step that wrote the
    file gives the candidate before it back, the receiver's prompt as it was."""
    applier = sf.Applier(sf.Seed("polished", MODES[mode]))
    routed = applier.attempt(applier.seed_candidate(), {
        "op": "route", "after": "solve", "judge": "code", "text": _judge("revise")}, set())
    echoed = applier.attempt(routed, _ECHO, set())
    assert not isinstance(echoed, list), echoed
    back = applier.attempt(echoed, {"op": "remove", "step": "echo"}, set())
    assert not isinstance(back, list), back
    assert back.state == routed.state


def test_removing_a_map_gives_a_knobless_step_its_declared_prompt_back():
    """A map's combine is wired into the next agent's prompt by a knob the platform makes
    (`map_op._unplaced` takes it back): removing the map is the seed again."""
    from refactory_dsh.nn.operators import MAP_CALL

    applier = sf.Applier(sf.Seed("polished", Polished))
    mapped = applier.attempt(applier.seed_candidate(), {
        "op": "map", "after": "solve", "over": "solve", "text": "Check this line.",
        "combine": {"kind": "agent", "text": "Combine."}}, set())
    assert not isinstance(mapped, list), mapped
    assert mapped.state["knobs"]["polish__task"]["spec"]["platform"] is True
    [op] = [name for name, node in mapped.state["graph"]["nodes"].items()
            if node.get("call") == MAP_CALL]
    back = applier.attempt(mapped, {"op": "remove", "step": op}, set())
    assert not isinstance(back, list), back
    assert back.state == _seed()


# ── a new step is shown what the step beside it is told, whole ────────────


_QUOTE = "----------"


def _quoted(prompt: str) -> str:
    """What a prompt quotes between its two lines of dashes."""
    return prompt.split(_QUOTE)[1].strip()


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_new_step_is_shown_what_its_neighbour_is_told_with_the_slots_filled(tmp_path, runtime):
    """``solve``'s task is a knob that holds a slot: the judge an edit adds is sent it as
    ``solve`` gets it, the slot filled, under a heading that says whose it is. Its system
    prompt is ``solve``'s, following that knob, and is not quoted a second time."""
    edits, plan, _expected = CASES["loop-agent"]
    state = _applied(edits, KnobPolished)
    assert "{{solve_task | filled}}" in state["knobs"]["solve_check_judge__task"]["value"]
    assert state["knobs"]["solve_check_judge__system_prompt"]["value"] == "{{solve__system_prompt | filled}}"
    dsh, item, error = _run(runtime, state, tmp_path, {**plan, **BASE})
    assert error is None, error
    sent = dsh.prompts("Is it right")
    assert sent and all("## What `solve` was asked to do" in prompt for prompt in sent)
    # The item's record says the system prompt each call was sent with: the judge's is
    # ``solve``'s, filled, on both runtimes.
    import json

    calls = json.loads((item / ".item_record.json").read_text())["exchanges"]
    systems = {call["node"]: call.get("system") for call in calls}
    assert systems["solve_check_judge"] == systems["solve"] == SEED_PROMPT, systems
    assert all(call.get("system") for call in calls), systems
    assert all(SEED_PROMPT not in _quoted(prompt) and "Item t1" in _quoted(prompt)
               for prompt in sent), sent
    assert not any("{{" in prompt for prompt in sent), sent
    # What ``solve`` itself is sent is as it was.
    assert _flat(dsh.prompts("Item ")[0]).startswith("Item t1")


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_step_put_in_before_another_is_never_sent_a_slot_for_its_own_output(tmp_path, runtime):
    """``solve`` is told of the new step's output under a heading of its own; the new step
    quotes what ``solve`` is told and runs first, so its quote leaves that section out,
    heading and all, and it is sent no slot. ``solve`` gets the section, filled."""
    edits, plan, _expected = CASES["insert-before-agent"]
    state = _applied(edits, KnobPolished)
    [added] = set(state["graph"]["nodes"]) - set(_applied([], KnobPolished)["graph"]["nodes"]) \
        - {name for name in state["graph"]["nodes"] if name.endswith("_inputs")}
    told = state["knobs"]["solve_task"]["value"]
    assert "{{" + added + "}}" in told, told
    heading = told.split("{{" + added + "}}")[0].rstrip().splitlines()[-1]
    assert heading.startswith("## "), heading
    dsh, _item, error = _run(runtime, state, tmp_path, {**plan, **BASE})
    assert error is None, error
    sent = dsh.prompts("Plan ")
    assert sent and all("## What `solve` was asked to do" in prompt for prompt in sent)
    assert all("{{" not in prompt and heading not in prompt for prompt in sent), sent
    assert all("Item t1" in _quoted(prompt) for prompt in sent), sent
    solved = dsh.prompts("Item ")
    assert any(heading + "\nMARK-plan" in prompt for prompt in solved), solved


def test_a_filled_text_leaves_out_what_has_no_value_yet():
    """In a filled text (``{{knob | filled}}``) a section that holds only slots with no
    value yet goes, heading and all; such a slot beside other text goes alone; a section
    with a value stays. The same text sent as a prompt of its own keeps its slots."""
    from refactory_dsh.nn.executor.context import render

    text = ("Do {{item}}.\n\n## Later\n{{later}}\n\n## Notes\n{{notes}}\n\n"
            "## Mixed\nSee {{later}} and {{notes}}.\n\n## Last\n{{later}}\n{{other}}")
    ctx = types.SimpleNamespace(knobs={"told": text}, facts={"item": "t1", "notes": "N"})
    assert render("Q:\n{{told | filled}}\n--", ctx) == (
        "Q:\nDo t1.\n\n## Notes\nN\n\n## Mixed\nSee  and N.\n--")
    assert render(text, ctx).count("{{later}}") == 3
    # A slot with an empty value is a value: its section stays, as its owner gets it.
    ctx.facts["later"] = ""
    assert "## Later\n\n" in render("{{told | filled}}", ctx)


def test_what_a_new_step_quotes_follows_the_knob_and_leaves_it_its_owners():
    from refactory_dsh.nn import edits as nn_edits
    from refactory_dsh.nn.executor import render

    edits, _plan, _expected = CASES["loop-agent"]
    state = _applied(edits, KnobPolished)
    graph = nn.Graph.from_state(state["graph"])
    judge = graph.nodes["solve_check_judge"]
    # Quoted, so read (tuning it reaches the judge), and not owned: the task knob is
    # still ``solve``'s alone, so an edit that puts an input into ``solve``'s prompt
    # finds it.
    values = {name: entry["value"] for name, entry in state["knobs"].items()}
    assert graph.knob_consumers(values)["solve_task"] == ["solve", "solve_check_judge"]
    assert graph.knob_consumers(quotes=False)["solve_task"] == ["solve"]
    assert "solve_task" not in judge.knobs
    tuned = nn_edits.apply({"op": "set_knob", "name": "solve_task",
                            "value": "Answer {{question}} briefly."}, state)
    values = {name: entry["value"] for name, entry in tuned["knobs"].items()}
    ctx = types.SimpleNamespace(knobs=values, facts={"question": "q7"})
    shown = render(str(judge.bound("prompt_template", values)), ctx)
    assert "Answer q7 briefly." in _quoted(shown) and "Item" not in _quoted(shown)


def test_only_a_knobs_text_is_filled_again_never_a_fact():
    from refactory_dsh.nn.executor import render

    ctx = types.SimpleNamespace(
        knobs={"task": "Do {{thing}} {% if extra %}and {{extra}}{% endif %}{{inner | filled}}",
               "inner": "[{{thing}}]", "plain": "kept {{thing}}"},
        facts={"thing": "T {{plain}}", "said": "{{task | filled}}"})
    # A plain slot pastes its value as written, as before.
    assert render("{{plain}} / {{thing}}", ctx) == "kept {{thing}} / T {{plain}}"
    # Filled: the knob's own conditions and slots, and a filled slot inside it; what a
    # fact holds is pasted as written.
    assert render("{{task | filled}}", ctx) == "Do T {{plain}} [T {{plain}}]"
    assert render("{{ task|filled }}", ctx) == "Do T {{plain}} [T {{plain}}]"
    # A fact is never filled again, nor a name that is no knob.
    assert render("{{said | filled}} {{thing | filled}} {{nothing | filled}}", ctx) == (
        "{{said | filled}} {{thing | filled}} {{nothing | filled}}")
    # A knob that names itself ends.
    loop = types.SimpleNamespace(knobs={"a": "x{{a | filled}}"}, facts={})
    assert render("{{a | filled}}", loop).startswith("xxx")


def test_a_quoted_prompts_slots_count_as_taken_in_but_are_not_required():
    from refactory_dsh.nn.validate import consumed, template_facts

    edits, _plan, _expected = CASES["loop-agent"]
    state = _applied(edits, KnobPolished)
    judge = nn.Graph.from_state(state["graph"]).nodes["solve_check_judge"]
    values = {name: entry["value"] for name, entry in state["knobs"].items()}
    values["solve_task"] = "Item {{question}} {{later}}"
    assert ("fact", "later") in consumed(judge, values)
    assert "later" not in template_facts(judge, values)


def test_a_step_that_takes_its_neighbours_place_does_not_keep_its_prompt_knob():
    state = _applied(CASES["split-agent"][0], KnobPolished)
    assert "solve_task" not in state["knobs"]
    assert not any("| filled" in str(entry.get("value")) for entry in state["knobs"].values())
