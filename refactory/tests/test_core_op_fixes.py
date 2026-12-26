"""Core-operator correctness, from the expressibility audit (audit/easy-dsl-gaps.md):

1. a choice among attempts reaches what is scored (``insert`` 'takes_over');
2. a ``parallelize`` copy is sent exactly what the step it copies is sent;
3. a field an operator would ignore is refused, never dropped;
5. an edit after which a step would run without an input it had is refused at edit time.

Each holds for any graph and on both runtimes where it runs."""

from __future__ import annotations

import json

import pytest

import structure_fuzz as sf
from conftest import adopted_candidate, seed_candidate
from refactory_dsh.nn import core_ops, validate_state
from refactory_dsh.nn import edits as nn_edits
from refactory_dsh.nn.graph import Graph
from test_livemath_blocks import _facts, _patch_task, _spine, needs_spine
from test_livemath_skill_graph import _StepModel
from test_pipeline_view import _mode


def _solver(*edits: dict) -> tuple[object, dict]:
    """S1 with ``edits`` made as one proposal on its code: the mode that code builds, and
    its state."""
    out = _s1(*edits)
    assert not isinstance(out, list), out
    assert validate_state(out.state) == [], validate_state(out.state)
    return _code_mode(out), out.state


def _attempt_on(mode, *edits: dict, parent=None):
    """`Optimizer.attempt` of ``edits`` as one proposal on ``parent`` (default: ``mode``'s
    own seed), with the mode's invariants and protection. An accepted candidate is written
    back into the mode's code as adopt writes it, so it runs as the harness it would be."""
    from refactory_dsh.optim import Optimizer, Proposal
    from refactory_dsh.writeback import write_back

    seed = parent if parent is not None else seed_candidate(mode)
    out = Optimizer().attempt(Proposal(edits=list(edits)), seed, mode.invariants(), True, (),
                              protected=mode.edit_protected())
    if not isinstance(out, list):
        base = seed_candidate(mode)
        out.source = write_back(base.source, base.class_name, base.state, out.state,
                                package=base.package).source
        out.class_name, out.package, out.source_file = (base.class_name, base.package,
                                                         base.source_file)
    return out


def _code_mode(out):
    """The mode an accepted candidate's written-back code builds, checked to build exactly
    the candidate's state."""
    from refactory_dsh.code_edits import load_mode_from_source
    from refactory_dsh.writeback import verify_round_trip

    mismatch = verify_round_trip(out.source, out.class_name, out.state, package=out.package)
    assert mismatch is None, mismatch
    mode, _built = load_mode_from_source(out.source, out.class_name, package=out.package,
                                         source_file=out.source_file)
    return mode


def _walk(mode, model, tmp_path, monkeypatch, name="walker"):
    _patch_task(monkeypatch)
    workdir = tmp_path / name
    workdir.mkdir(parents=True, exist_ok=True)
    result = mode.run(workdir, model=model)
    assert result.exit_ok, result.error
    return result


# ── 1. a choice reaches what is scored ─────────────────────────────────────


CHOICE = [
    {"op": "parallelize", "steps": ["solve"], "copies": 2},
    {"op": "insert", "after": "solve_join", "kind": "agent", "id": "solve_choose",
     "text": "Name the best attempt: solve, solve_copy1 or solve_copy2."},
    {"op": "insert", "after": "solve_choose", "kind": "op", "call": core_ops.select_call(),
     "takes_over": "solve"},
]
ATTEMPTS = {"solve": "<answer>A</answer>", "solve_copy1": "<answer>C</answer>",
            "solve_copy2": "<answer>D</answer>"}


@pytest.mark.parametrize("pick,label", [("solve_copy1", "C"), ("solve", "A")])
def test_the_chosen_attempt_is_what_is_graded_on_the_walker(pick, label, tmp_path, monkeypatch):
    mode, state = _solver(*CHOICE)
    nodes = state["graph"]["nodes"]
    assert nodes["solve_choose_next"]["writes"] == ["answer.txt"]
    assert nodes["solve"]["writes"] == ["solve.txt"]
    result = _walk(mode, _StepModel({**ATTEMPTS, "solve_choose": pick}), tmp_path, monkeypatch)
    assert {r["prediction"] for r in result.item_records} == {label}


@needs_spine
def test_the_chosen_attempt_is_what_is_graded_on_the_spine(tmp_path, monkeypatch):
    mode, state = _solver(*CHOICE)
    _patch_task(monkeypatch)
    spine_dir = tmp_path / "spine"
    rc = _spine(mode.graph(), spine_dir, tmp_path,
                agent_responses={**ATTEMPTS, "solve_choose": "solve_copy1"}, mode_state=state)
    assert rc == 0
    records = json.loads((spine_dir / "item_records.json").read_text())
    assert records and {r["prediction"] for r in records} == {"C"}
    assert _facts(spine_dir)["item_scores"]


def test_taking_over_renames_the_step_s_outputs_for_the_steps_before_only():
    """Any graph: the step taken over writes under new names, the steps before the new one
    read them there, and the steps after it read the new step's under the old names."""
    state = sf.Applier(sf.seeds()["fuzz_draft_review"]).seed_state
    after = nn_edits.apply({"op": "insert", "after": "review", "kind": "code",
                            "id": "pick", "takes_over": "draft"}, state)
    assert validate_state(after) == []
    graph = Graph.from_state(after["graph"])
    assert graph.nodes["pick"].writes == ("draft.txt",) and graph.nodes["pick"].produces == ("draft",)
    assert graph.nodes["draft"].writes != ("draft.txt",)
    from refactory_dsh.nn.validate import consumed

    values = {k: e["value"] for k, e in after["knobs"].items()}
    review_takes = {n for _k, n in consumed(graph.nodes["review"], values)}
    finalize_takes = {n for _k, n in consumed(graph.nodes["finalize"], values)}
    assert "draft" not in review_takes and graph.nodes["draft"].produces[0] in review_takes
    assert "draft" in finalize_takes


def test_taking_over_a_step_that_runs_after_is_refused():
    state = sf.Applier(sf.seeds()["fuzz_draft_review"]).seed_state
    reason = nn_edits.precheck({"op": "insert", "after": "draft", "kind": "code",
                                "takes_over": "review"}, state)
    assert reason and "does not run before the new step" in reason


# ── 1b. sees refusals name producers, missing paths and valid placements ──


def _skip_graph_state() -> dict:
    """A graph with a gate whose proceed path goes through a producer and whose skip
    path bypasses it: prepare → has_case; has_case --proceed--> work → finalize;
    has_case --skip--> finalize.  ``work`` writes ``output.xlsx`` and produces
    ``work_result``."""
    from refactory_dsh.nn.graph import Node

    g = Graph()
    g.add(Node("prepare", "agent", prompt_template="Prepare"))
    g.add(Node("has_case", "gate", evaluator="nn.operators:identity_gate",
               max_iterations=1))
    g.add(Node("work", "agent", prompt_template="Do work",
               writes=["output.xlsx"], produces=["work_result"]))
    g.add(Node("finalize", "agent", prompt_template="Finalize"))
    g.connect("prepare", "has_case")
    g.connect("has_case", "work", condition="proceed")
    g.connect("work", "finalize")
    g.connect("has_case", "finalize", condition="skip")
    return {"graph": g.to_state(), "knobs": {}}


def test_sees_file_not_on_every_path_names_producer_and_placement():
    """A file in ``sees`` that exists in the graph but is missing on the skip path:
    the refusal names the producer, the missing edge, and a valid placement."""
    state = _skip_graph_state()
    with pytest.raises(nn_edits.EditError) as exc:
        nn_edits.apply({"op": "insert", "before": "finalize", "kind": "code",
                        "sealed": True, "sees": ["output.xlsx"],
                        "text": "def main(inp): pass"}, state)
    msg = str(exc.value)
    assert "produced by work" in msg
    assert "has_case --skip--> finalize" in msg
    assert '"after" one of [work]' in msg
    assert "every path" in msg


def test_sees_step_not_on_every_path_names_missing_edge_and_placement():
    """A step id in ``sees`` whose outputs are not on every path: the refusal names
    the missing edge and a valid placement, not just 'outputs are not there'."""
    state = _skip_graph_state()
    with pytest.raises(nn_edits.EditError) as exc:
        nn_edits.apply({"op": "insert", "before": "finalize", "kind": "code",
                        "sees": ["work"], "text": "def main(inp): pass"}, state)
    msg = str(exc.value)
    assert "has_case --skip--> finalize" in msg
    assert '"after" one of [work]' in msg


def test_sees_fact_not_on_every_path_names_producer_and_placement():
    """A fact produced by a step on the proceed path only: the refusal names the
    producer and the valid anchor."""
    state = _skip_graph_state()
    with pytest.raises(nn_edits.EditError) as exc:
        nn_edits.apply({"op": "insert", "before": "finalize", "kind": "code",
                        "sees": ["work_result"], "text": "def main(inp): pass"}, state)
    msg = str(exc.value)
    assert "produced by work" in msg
    assert '"after" one of [work]' in msg


def test_sees_nonexistent_name_says_no_step_produces_it():
    """A name no step writes or produces: the refusal says so clearly."""
    state = _skip_graph_state()
    with pytest.raises(nn_edits.EditError) as exc:
        nn_edits.apply({"op": "insert", "before": "finalize", "kind": "code",
                        "sees": ["nonexistent"], "text": "def main(inp): pass"}, state)
    msg = str(exc.value)
    assert "no step produces it" in msg
    assert "'sees' names 'nonexistent'" in msg


def test_suggested_placement_is_accepted():
    """The placement the refusal suggests (``"after": "work"``) is accepted when applied."""
    state = _skip_graph_state()
    after = nn_edits.apply({"op": "insert", "after": "work", "kind": "code",
                            "sealed": True, "sees": ["output.xlsx"],
                            "text": "def main(inp): pass", "id": "guard"}, state)
    graph = Graph.from_state(after["graph"])
    assert "guard" in graph.nodes


def test_many_producers_are_capped_in_the_refusal():
    """When many steps produce the same name the refusal lists at most
    ``_PLACEMENT_SHOWN`` and says "(+N more)"."""
    from refactory_dsh.nn.graph import Node

    cap = core_ops._PLACEMENT_SHOWN
    total = cap + 3
    g = Graph()
    g.add(Node("start", "agent", prompt_template="Start"))
    g.add(Node("gate", "gate", evaluator="nn.operators:identity_gate",
               max_iterations=1))
    g.connect("start", "gate")
    prev = "gate"
    for i in range(total):
        nid = f"w{i}"
        g.add(Node(nid, "agent", prompt_template="Work",
                   writes=["shared.txt"], produces=[f"fact_{i}"]))
        g.connect(prev, nid, condition="proceed" if prev == "gate" else None)
        prev = nid
    g.add(Node("end", "agent", prompt_template="End"))
    g.connect(prev, "end")
    g.connect("gate", "end", condition="skip")
    state = {"graph": g.to_state(), "knobs": {}}
    with pytest.raises(nn_edits.EditError) as exc:
        nn_edits.apply({"op": "insert", "before": "end", "kind": "code",
                        "sees": ["shared.txt"], "text": "def main(inp): pass"}, state)
    msg = str(exc.value)
    assert f"(+{total - cap} more)" in msg
    assert msg.count("produced by") == 1
    producer_part = msg.split("produced by ")[1].split(";")[0]
    names_before_plus = producer_part.split(" (+")[0]
    assert names_before_plus.count(",") == cap - 1


# ── 2. a copy is sent what the step is sent ────────────────────────────────

#: One copy of solve, and a step reading both that takes solve over, so the copy changes a
#: result (the attempt refuses a copy nothing reads, E-unread).
COPY = [{"op": "parallelize", "steps": ["solve"], "copies": 1},
        {"op": "insert", "after": "solve_join", "kind": "agent", "id": "choose",
         "text": "Pick the best.", "sees": ["solve", "solve_copy1"], "takes_over": "solve"}]


def test_a_copy_is_sent_exactly_what_the_step_is_sent_on_the_walker(tmp_path, monkeypatch):
    mode, state = _solver(*COPY)
    knobs = state["knobs"]
    assert knobs["solve_copy1__system_prompt"]["value"] == knobs["solve__system_prompt"]["value"]
    assert knobs["solve_copy1__system_prompt"]["spec"].get("frozen") \
        == knobs["solve__system_prompt"]["spec"].get("frozen")
    model = _StepModel({})
    _walk(mode, model, tmp_path, monkeypatch)
    sent = {}
    for node, prompt, system in model.log:
        sent.setdefault(node, []).append((prompt, system))
    assert sent["solve"] and sent["solve_copy1"] == sent["solve"]


@needs_spine
def test_a_copy_is_sent_exactly_what_the_step_is_sent_on_the_spine(tmp_path, monkeypatch):
    mode, state = _solver(*COPY)
    _patch_task(monkeypatch)
    spine_dir = tmp_path / "spine"
    assert _spine(mode.graph(), spine_dir, tmp_path, agent_responses={}, mode_state=state) == 0
    lowered = json.loads(next((tmp_path / f"graphs-{spine_dir.name}").glob("*.graph.json"))
                         .read_text())["nodes"]
    assert lowered["solve_copy1"]["system_prompt"] == lowered["solve"]["system_prompt"]
    for record in json.loads((spine_dir / "item_records.json").read_text()):
        prompts = {}
        for exchange in record["exchanges"]:
            prompts.setdefault(exchange["node"], []).append(exchange["prompt"])
        assert prompts["solve_copy1"] == prompts["solve"], record["id"]


def test_a_copy_takes_no_sees():
    reason = nn_edits.precheck({"op": "parallelize", "steps": ["solve"], "copies": 1,
                                "sees": ["task"]}, _mode("livemath/solver").state_dict())
    assert reason and "a copy is sent exactly what the step is sent" in reason


# ── 3. an ignored field is refused ─────────────────────────────────────────


@pytest.mark.parametrize("edit,said", [
    ({"op": "insert", "after": "solve", "text": "x", "role": "judge"}, "'role'"),
    ({"op": "insert", "after": "solve", "text": "x", "timeout_s": 60, "retry": {}},
     "'retry', 'timeout_s'"),
    ({"op": "split", "step": "solve", "into": [{"kind": "agent", "text": "a", "role": "x"}]},
     "a new step does not take 'role'"),
])
def test_a_field_an_operator_would_ignore_is_refused(edit, said):
    reason = nn_edits.precheck(edit, _mode("livemath/solver").state_dict())
    assert reason and said in reason and "would be ignored" in reason, reason


def test_system_is_offered_where_insert_takes_it():
    """'system' worked on insert but was not in its fields: it is now listed, from the
    same source the precondition checks."""
    assert "system" in core_ops.OPERATORS["insert"]["fields"]
    assert nn_edits.precheck({"op": "insert", "after": "solve", "kind": "agent", "text": "x",
                              "system": "S"}, _mode("livemath/solver").state_dict()) is None


# ── 5. no edit makes a step run without an input it had ────────────────────


def test_a_route_skipping_the_steps_a_later_step_reads_is_refused():
    """The audit's route_skip_existing: on the easy path decide_prompt would run with
    neither fork step's notes and fail every item that takes it."""
    s4 = _mode("livemath/skill_graph").state_dict()
    with pytest.raises(nn_edits.EditError) as refused:
        nn_edits.apply({"op": "route", "after": "compare", "judge": "agent", "text": "x",
                        "to": {"hard": "notes_prompts", "easy": "decide_prompt"}}, s4)
    assert "'decide_prompt' would run without" in str(refused.value)
    assert "precision_notes.txt (made by precision)" in str(refused.value)


def test_routes_that_keep_every_input_and_removals_are_still_taken():
    s4 = _mode("livemath/skill_graph").state_dict()
    assert nn_edits.apply({"op": "route", "after": "compare", "judge": "agent", "text": "x",
                           "to": {"a": "notes_prompts",
                                  "b": {"kind": "agent", "text": "y"}}}, s4)
    assert nn_edits.apply({"op": "remove", "step": "precision"}, s4)


def test_the_lost_input_rule_holds_on_any_graph():
    """A skip on a graph with no LiveMath in it: a route from intake straight to finalize
    leaves finalize without what draft and review make."""
    state = sf.Applier(sf.seeds()["fuzz_draft_review"]).seed_state
    graph = Graph.from_state(state["graph"])
    assert {"intake", "draft", "review", "finalize"} <= set(graph.nodes)
    with pytest.raises(nn_edits.EditError, match="would run without"):
        nn_edits.apply({"op": "route", "after": "intake", "judge": "agent", "text": "x",
                        "to": {"long": "draft", "short": "finalize"}}, state)


# ── review: what 'takes_over' may rewire ───────────────────────────────────


def _fuzz(name: str) -> dict:
    return sf.Applier(sf.seeds()[name]).seed_state


def test_a_step_on_a_sibling_branch_cannot_be_taken_over():
    """right_a runs beside left, not before it: the new step would never see it."""
    reason = nn_edits.precheck({"op": "insert", "after": "left", "kind": "code", "id": "pick",
                                "takes_over": "right_a"}, _fuzz("fuzz_fork_join"))
    assert reason and "on every path to it" in reason


def test_a_branch_of_a_fork_whose_join_comes_first_can_be():
    state = _fuzz("fuzz_fork_join")
    after_join = {"op": "insert", "after": "merge", "kind": "code", "id": "pick",
                  "takes_over": "right_a"}
    assert nn_edits.precheck(after_join, state) is None


def test_a_knob_an_earlier_and_a_later_step_share_is_refused():
    """review reads {{draft}} through a knob finalize reads too: renamed, finalize would
    read the new step's output under the old name only if the knob kept it."""
    state = _fuzz("fuzz_draft_review")
    graph = Graph.from_state(state["graph"])
    shared = next((k for k in graph.nodes["review"].knobs if k in graph.nodes["finalize"].knobs),
                  None)
    if shared is None:
        shared = "shared_text"
        state = nn_edits.apply({"op": "add_knob", "name": shared,
                                "spec": {"default": "Check {{draft}}.", "kind": "str"}}, state)
        for node_id in ("review", "finalize"):
            node = state["graph"]["nodes"][node_id]
            node["knobs"] = [*node.get("knobs", []), shared]
    state["knobs"][shared]["value"] = "Check {{draft}}."
    reason = nn_edits.precheck({"op": "insert", "after": "review", "kind": "code", "id": "pick",
                                "takes_over": "draft"}, state)
    assert reason and "both read" in reason and repr(shared) in reason


def test_a_fact_a_reader_names_in_its_code_is_refused():
    state = nn_edits.apply({"op": "insert", "after": "draft", "kind": "code", "id": "count",
                            "sees": ["draft"],
                            "text": "def main(inp):\n    return {'count': len(inp['draft'])}\n"},
                           _fuzz("fuzz_draft_review"))
    reason = nn_edits.precheck({"op": "insert", "after": "review", "kind": "code", "id": "pick",
                                "takes_over": "draft"}, state)
    assert reason and "in its code or feedback keys" in reason and "'count'" in reason


def test_a_protected_reader_or_target_comes_back_e_protected():
    state = _fuzz("fuzz_draft_review")
    take = {"op": "insert", "after": "review", "kind": "code", "id": "pick", "takes_over": "draft"}
    with pytest.raises(nn_edits.EditError) as reader:
        nn_edits.apply(take, state, protected=("review",))
    assert reader.value.code == "E-protected" and "'review'" in str(reader.value)
    with pytest.raises(nn_edits.EditError) as target:
        nn_edits.apply(take, state, protected=("draft",))
    assert target.value.code == "E-protected" and "'draft'" in str(target.value)


def test_a_grading_reader_is_never_rewired():
    from refactory_dsh.optim import Optimizer, Proposal

    seed = sf.Applier(sf.seeds()["fuzz_draft_review"]).seed_candidate()
    refused = Optimizer().attempt(
        Proposal(edit={"op": "insert", "after": "review", "kind": "code", "id": "pick",
                       "takes_over": "draft"}),
        seed, (), True, (), graders=("review",))
    assert isinstance(refused, list) and refused[0].startswith("E-protected"), refused
    assert "'review' grades" in refused[0]


def test_an_agent_cannot_take_over_a_step_writing_two_files():
    reason = nn_edits.precheck({"op": "insert", "after": "plot", "kind": "agent", "text": "x",
                                "takes_over": "plot"}, _fuzz("fuzz_file_output"))
    graph = Graph.from_state(_fuzz("fuzz_file_output")["graph"])
    if len(graph.nodes["plot"].writes) < 2:
        pytest.skip("fuzz_file_output's plot writes one file")
    assert reason and "writes only its reply" in reason


def test_a_copy_has_exactly_the_knobs_of_the_step_it_copies():
    s4 = _mode("livemath/skill_graph").state_dict()
    nodes = nn_edits.apply({"op": "parallelize", "steps": ["decide"], "copies": 1},
                           s4)["graph"]["nodes"]
    own = [k.replace("decide__", "") for k in nodes["decide"]["knobs"]]
    copy = [k.replace("decide_copy1__", "") for k in nodes["decide_copy1"]["knobs"]]
    assert own == copy and "decide_copy1__task" not in nodes["decide_copy1"]["knobs"]


@pytest.mark.parametrize("tools,refused", [(["bash"], False), (False, False), (True, True),
                                           (["Bash"], False), (["Read", "bash"], True),
                                           ("yes", True)])
def test_tools_is_a_list_from_the_sealed_set_or_false(tools, refused):
    edit = {"op": "insert", "after": "solve", "kind": "agent", "text": "x", "tools": tools}
    reason = nn_edits.precheck(edit, _mode("livemath/solver").state_dict())
    assert bool(reason and "lists the tools a new step uses, from bash" in reason) == refused, reason


# ── finding 16: a bundle keeps the reader it gave a new step ────────────────


S4_BUNDLE = [{"op": "branch", "fork": "step_fork", "kind": "agent", "id": "independent",
              "text": "Solve it yourself.", "sees": ["task"]},
             {"op": "set_knob", "name": "independent__system_prompt", "value": "You are careful."}]


def _s4_attempt(*more: dict):
    return _attempt_on(_mode("livemath/skill_graph"), *S4_BUNDLE, *more)


def test_a_whole_value_that_drops_the_new_step_s_slot_is_refused():
    """S4-s43's kept 192548858db6: decide's prompt held independent's reply on 0 of 33."""
    refused = _s4_attempt({"op": "set_knob", "name": "decide_task", "value": "Decide now."})
    assert isinstance(refused, list) and refused[0].startswith("E-unread"), refused
    assert ("edit 3 (set_knob decide_task value) removes {{independent}}, the only read of "
            "the output of new step 'independent' (by decide_prompt)") in refused[0]


def _reaches(tmp_path, monkeypatch):
    patched = _s4_attempt({"op": "set_knob", "name": "decide_task",
                           "patch": [{"kind": "append", "content": "Weigh the independent answer."}]})
    assert not isinstance(patched, list), patched
    return _code_mode(patched), patched.state


def test_with_a_patch_the_new_step_reaches_decide_on_the_walker(tmp_path, monkeypatch):
    mode, _state = _reaches(tmp_path, monkeypatch)
    model = _StepModel({"independent": "INDEPENDENT-REPLY"})
    _walk(mode, model, tmp_path, monkeypatch)
    decide = [prompt for node, prompt, _s in model.log if node == "decide"]
    assert decide and all("INDEPENDENT-REPLY" in prompt for prompt in decide)


@needs_spine
def test_with_a_patch_the_new_step_reaches_decide_on_the_spine(tmp_path, monkeypatch):
    from refactory_dsh import lowering

    mode, state = _reaches(tmp_path, monkeypatch)
    _patch_task(monkeypatch)
    # The candidate's knob values, as the DSH runtime hands them to its ops
    # (`dsh_runtime`: ``--knobs``); the test drain takes them from the environment.
    monkeypatch.setenv(lowering.KNOBS_ENV, lowering.knob_environment(state)[lowering.KNOBS_ENV])
    spine_dir = tmp_path / "spine"
    assert _spine(mode.graph(), spine_dir, tmp_path,
                  agent_responses={"independent": "INDEPENDENT-REPLY"}, mode_state=state) == 0
    for record in json.loads((spine_dir / "item_records.json").read_text()):
        decide = [e["prompt"] for e in record["exchanges"] if e["node"] == "decide"]
        assert decide and all("INDEPENDENT-REPLY" in p for p in decide), record["id"]


def test_as_built_says_a_new_step_no_step_reads():
    """The S4 bundle applied edit by edit (no attempt check): independent's output reaches
    no step, and the candidate's As built says so; with the slot kept, it does not."""
    from refactory_dsh.nn import pipeline_view

    parent = _mode("livemath/skill_graph").state_dict()
    state = parent
    for edit in [*S4_BUNDLE, {"op": "set_knob", "name": "decide_task", "value": "Decide now."}]:
        state = nn_edits.apply(edit, state)
    line = "! new step independent: its output reaches no step"
    assert line in pipeline_view.changed_lines(parent, state)
    kept = parent
    for edit in S4_BUNDLE:
        kept = nn_edits.apply(edit, kept)
    assert line not in pipeline_view.changed_lines(parent, kept)


def test_a_frozen_knob_naming_the_target_s_output_is_refused():
    state = _fuzz("fuzz_draft_review")
    knob = next(k for k in Graph.from_state(state["graph"]).nodes["review"].knobs
                if "{{draft}}" in str(state["knobs"][k]["value"]))
    state["knobs"][knob]["spec"] = {**state["knobs"][knob].get("spec", {}), "frozen": True}
    reason = nn_edits.precheck({"op": "insert", "after": "review", "kind": "code", "id": "pick",
                                "takes_over": "draft"}, state)
    assert reason and f"frozen {knob!r}" in reason


def test_a_new_step_ending_the_pass_leaves_its_output_to_the_task():
    """The choice step taking over solve ends the pass; the Task reads what it writes."""
    from refactory_dsh.nn import pipeline_view

    parent = _mode("livemath/solver").state_dict()
    _mode_, chosen = _solver(*CHOICE)
    assert not [line for line in pipeline_view.changed_lines(parent, chosen)
                if "reaches no step" in line]


# ── re-review: what a skip loses, and the readers a takeover renames ────────


ROUTE_SKIPPING_REVIEW = {"op": "route", "after": "draft", "judge": "agent", "text": "x",
                         "to": {"needs_review": "review", "fine": "finalize"}}


def test_a_route_skipping_a_step_a_later_prompt_reads_only_under_a_guard_is_taken():
    """finalize reads {{review}} only inside {% if review %}: a route that skips review
    loses nothing finalize needs (the validator's own rule for an optional slot)."""
    state = _fuzz("fuzz_draft_review")
    with pytest.raises(nn_edits.EditError, match="'finalize' would run without review"):
        nn_edits.apply(ROUTE_SKIPPING_REVIEW, state)
    guarded = nn_edits.apply({"op": "set_knob", "name": "finalize_task", "value": (
        "Write the final answer.\n\n## Draft\n{{draft}}"
        "{% if review %}\n\n## Review\n{{review}}{% endif %}")}, state)
    assert validate_state(nn_edits.apply(ROUTE_SKIPPING_REVIEW, guarded)) == []


def test_a_slot_a_knob_fills_is_never_lost():
    """A {{name}} a knob of that name fills is there on every path: no step need make it."""
    state = _fuzz("fuzz_draft_review")
    state = nn_edits.apply({"op": "add_knob", "name": "review",
                            "spec": {"default": "No review.", "kind": "str"}}, state)
    assert core_ops.lost_inputs(state, _skip_review(state)) is None


def _skip_review(state: dict) -> dict:
    """The state the route leaves, without the operator's own check."""
    steps = nn_edits._specs()["route"].expand(ROUTE_SKIPPING_REVIEW, dict(state))
    for step in steps:
        state = nn_edits.apply(step, state)
    return state


def test_a_pass_after_the_new_step_reads_the_new_step_s_output():
    """A takeover before a data node: the pass's steps run after the new one, so they
    read the new step's output under the old name, never the taken-over step's."""
    state = _fuzz("fuzz_data_pass")
    state = nn_edits.apply({"op": "add_node", "position": {"start": True}, "node": {
        "id": "guide", "kind": "agent", "prompt_template": "Write a hint for every item.",
        "writes": ["guide.txt"], "produces": ["guide"]}}, state)
    state["graph"]["nodes"]["solve"]["prompt_template"] = "Solve: {{question}}\nHint: {{guide}}"
    assert validate_state(state) == []
    after = nn_edits.apply({"op": "insert", "after": "guide", "kind": "code", "id": "pick",
                            "takes_over": "guide"}, state)
    graph = Graph.from_state(after["graph"])
    from refactory_dsh.nn.validate import consumed

    values = {k: e["value"] for k, e in after["knobs"].items()}
    assert ("fact", "guide") in consumed(graph.nodes["solve"], values)
    assert graph.nodes["pick"].produces == ("guide",)


def test_a_reader_whose_code_cannot_be_read_is_refused():
    """An op that takes the target's fact as an input reads it by name in code no
    renaming reaches: refused, whatever the op is."""
    state = _fuzz("fuzz_draft_review")
    old = state["graph"]["nodes"]["review"]
    state["graph"]["nodes"]["review"] = {
        "id": "review", "kind": "op", "call": "loop_ops:noop", "inputs": ["draft"],
        "writes": list(old.get("writes") or []), "produces": list(old.get("produces") or [])}
    state["knobs"] = {k: v for k, v in state["knobs"].items() if not k.startswith("review")}
    reason = nn_edits.precheck({"op": "insert", "after": "review", "kind": "code", "id": "pick",
                                "takes_over": "draft"}, state)
    assert reason and "'review' reads 'draft'" in reason and "in its code or feedback" in reason


def test_a_fact_a_reader_takes_as_feedback_is_refused():
    state = _fuzz("fuzz_draft_review")
    state["graph"]["nodes"]["review"]["feedback_keys"] = ["draft"]
    reason = nn_edits.precheck({"op": "insert", "after": "review", "kind": "code", "id": "pick",
                                "takes_over": "draft"}, state)
    assert reason and "'review' reads 'draft'" in reason


def test_a_copy_keeps_the_step_s_current_text_not_its_default():
    s4 = nn_edits.apply({"op": "set_knob", "name": "decide__system_prompt",
                         "value": "TUNED SYSTEM PROMPT"}, _mode("livemath/skill_graph").state_dict())
    assert s4["knobs"]["decide__system_prompt"]["spec"].get("default") != "TUNED SYSTEM PROMPT"
    after = nn_edits.apply({"op": "parallelize", "steps": ["decide"], "copies": 1}, s4)
    assert after["knobs"]["decide_copy1__system_prompt"]["value"] == "TUNED SYSTEM PROMPT"


def test_a_step_whose_inputs_cannot_be_read_is_said_not_skipped(monkeypatch):
    import importlib

    validate = importlib.import_module("refactory_dsh.nn.validate")
    state = _fuzz("fuzz_draft_review")
    after = _skip_review(state)

    def unreadable(node, values):
        raise ValueError("bad template")

    monkeypatch.setattr(validate, "template_facts", unreadable)
    said = core_ops.lost_inputs(state, after)
    assert said and "inputs cannot be read (ValueError: bad template)" in said


# ── a judge's reply is a verdict: default code cannot take it over ─────────


def test_a_judge_is_not_split_into_code_that_cannot_answer_its_verdict():
    """The fuzz found it: a loop's judge split into code steps with no text left the
    verdict gate reading what the default code joins, which never starts with a verdict, so
    every run failed. Refused, saying what to give; code with its own text is taken."""
    state = nn_edits.apply({"op": "loop", "step": "left", "judge": "agent"},
                           sf.Applier(sf.seeds()["fuzz_fork_join"]).seed_state)
    edit = {"op": "split", "step": "left_check_judge", "into": [{"kind": "code"}, {"kind": "code"}]}
    assert nn_edits.precheck(edit, state) == (
        "'left_check' reads its verdict from what 'left_check_judge' writes; a code step "
        "taking that over needs its own 'text' (code whose output starts with the verdict), "
        "or make it an agent")
    own = "def main(inp):\n    return {'files': {'left_check_judge.txt': 'proceed'}}\n"
    assert nn_edits.precheck({**edit, "into": [{"kind": "code"}, {"kind": "code", "text": own}]},
                             state) is None


# ── smoke dry run: an added step's output reaches a reader; 'reads' is never ignored ──


def _s4(*edits: dict):
    return _attempt_on(_mode("livemath/skill_graph"), *edits)


def test_an_insert_whose_output_nothing_reads_is_refused_naming_where_it_could_go():
    """S4: decide's prompt is built by decide_prompt from decide_task and is no knob of
    its own, so the platform gives a step inserted before decide a section in decide's
    prompt (a knob it makes for that); 'to' still puts it in decide_task. After compare
    the next prompts are several, and the refusal names them."""
    wired = _s4({"op": "insert", "before": "decide", "kind": "agent", "text": "Check.",
                 "id": "check"})
    assert not isinstance(wired, list), wired
    made = wired.state["knobs"]["decide__task"]
    assert made["spec"]["platform"] is True and made["spec"]["default"] == "{{decide_prompt}}"
    assert made["value"] == "{{decide_prompt}}\n\n## Check\n{{check}}"
    taken = _s4({"op": "insert", "before": "decide_prompt", "kind": "agent", "text": "Check.",
                 "to": "decide_task"})
    assert not isinstance(taken, list), taken
    # After compare, notes_prompts fills two prompts, so which one is the proposer's to say.
    refused = _s4({"op": "insert", "after": "compare", "kind": "agent", "text": "Check."})
    assert "in 'to': precision_task, hypotheses_task, decide_task" in refused[0], refused


def test_a_to_whose_reader_runs_before_the_new_step_is_refused():
    refused = _s4({"op": "insert", "before": "decide", "kind": "agent", "text": "Check.",
                   "to": "decide_task"})
    assert isinstance(refused, list) and refused[0].startswith("E-wiring"), refused
    assert "decide_prompt, which runs before" in refused[0], refused


def test_a_reader_a_later_edit_of_the_same_proposal_adds_is_a_reader():
    """Edits are judged as a batch: an insert with no reader of its own, then a patch that
    puts its output into a prompt, is taken."""
    alone = {"op": "insert", "after": "compare", "kind": "agent", "id": "check", "text": "Check."}
    assert isinstance(_s4(alone), list)
    taken = _s4(alone, {"op": "set_knob", "name": "decide_task",
                        "patch": [{"kind": "append", "content": "\n\n{{check}}"}]})
    assert not isinstance(taken, list), taken


@pytest.mark.parametrize("op", ["fallback", "map"])
def test_the_other_ops_that_add_a_step_are_held_to_the_same_rule(op):
    """A fallback writes its step's outputs, so what read them reads it; a map's combine is
    placed as insert's step is, and refused the same way when nothing takes it."""
    if op == "fallback":
        out = _s4({"op": "fallback", "step": "compare", "kind": "agent", "text": "Simpler."})
        assert not isinstance(out, list), out
    else:
        out = _s4({"op": "map", "after": "decide", "over": "decide", "text": "One."})
        assert isinstance(out, list) and out[0].startswith("E-unread"), out


@pytest.mark.parametrize("mode_id,after", [("livemath/solver", "solve"),
                                           ("livemath/skill_graph", "compare")])
@pytest.mark.parametrize("kind", ["agent", "code"])
def test_reads_on_an_agent_or_code_step_is_refused_pointing_at_sees(mode_id, after, kind):
    state = _mode(mode_id).state_dict()
    for edit in ({"op": "insert", "after": after, "kind": kind, "reads": ["answer.txt"]},
                 {"op": "fallback", "step": after, "kind": kind, "reads": ["answer.txt"]},
                 {"op": "map", "after": after, "over": after, "text": "One.",
                  "combine": {"kind": kind, "reads": ["answer.txt"]}}):
        reason = nn_edits.precheck(edit, state)
        assert reason and "gets a file by naming it in 'sees'" in reason, (edit, reason)
    # An op step's reads are its own (`_step_nodes`), and stay taken.
    assert nn_edits.precheck({"op": "insert", "after": after, "kind": "op",
                              "call": core_ops.select_call(), "reads": []}, state) is None


SEES_FILE = {"op": "insert", "after": "compare", "kind": "agent", "id": "check",
             "text": "Check the notes.", "sees": ["compare_notes.txt"], "to": "decide_task"}


def _sees_file_mode():
    out = _s4(SEES_FILE)
    assert not isinstance(out, list), out
    return _code_mode(out), out.state


def test_a_file_named_in_sees_reaches_the_step_and_its_output_decide_on_the_walker(
        tmp_path, monkeypatch):
    mode, _state = _sees_file_mode()
    model = _StepModel({"compare": "COMPARE-NOTES", "check": "CHECKED"})
    _walk(mode, model, tmp_path, monkeypatch)
    check = [prompt for node, prompt, _s in model.log if node == "check"]
    decide = [prompt for node, prompt, _s in model.log if node == "decide"]
    assert check and all("COMPARE-NOTES" in prompt for prompt in check)
    assert decide and all("CHECKED" in prompt for prompt in decide)


@needs_spine
def test_a_file_named_in_sees_reaches_the_step_and_its_output_decide_on_the_spine(
        tmp_path, monkeypatch):
    from refactory_dsh import lowering

    mode, state = _sees_file_mode()
    _patch_task(monkeypatch)
    monkeypatch.setenv(lowering.KNOBS_ENV, lowering.knob_environment(state)[lowering.KNOBS_ENV])
    spine_dir = tmp_path / "spine"
    assert _spine(mode.graph(), spine_dir, tmp_path, mode_state=state,
                  agent_responses={"compare": "COMPARE-NOTES", "check": "CHECKED"}) == 0
    for record in json.loads((spine_dir / "item_records.json").read_text()):
        prompts = {e["node"]: e["prompt"] for e in record["exchanges"]}
        assert "COMPARE-NOTES" in prompts["check"] and "CHECKED" in prompts["decide"], record["id"]


def test_a_to_inside_a_parallel_or_route_step_is_honoured_never_ignored():
    """'to' is a step field: a step parallelize's 'new' or a route's 'to' adds goes where it
    says, and a 'to' whose reader runs before the step is refused, as insert's is."""
    applier = sf.Applier(sf.seeds()["livemath_skill_graph"])
    from refactory_dsh.optim import Candidate

    parent = applier.seed_candidate()
    routed = applier.attempt(parent, {
        "op": "route", "after": "compare", "judge": "agent", "text": "Which?",
        "to": {"proceed": "notes_prompts",
               "other": {"kind": "agent", "id": "alt", "text": "Alt.", "to": "decide_task"}}},
        {parent.id})
    assert isinstance(routed, Candidate), routed
    assert "{{alt}}" in routed.state["knobs"]["decide_task"]["value"]
    assert "{{alt}}" not in routed.state["knobs"]["precision_task"]["value"]
    early = applier.attempt(parent, {
        "op": "route", "after": "decide_prompt", "judge": "agent", "text": "Which?",
        "to": {"proceed": "decide",
               "other": {"kind": "agent", "id": "alt", "text": "Alt.", "to": "decide_task"}}},
        {parent.id})
    assert isinstance(early, list) and early[0].startswith("E-wiring"), early
    # After compare, notes_prompts fills two prompts: only 'to' says which one takes each.
    beside = applier.attempt(parent, {"op": "parallelize", "after": "compare", "new": [
        {"kind": "agent", "id": "bg", "text": "BG.", "to": "hypotheses_task"},
        {"kind": "agent", "id": "ex", "text": "EX.", "to": "precision_task"}]}, {parent.id})
    assert isinstance(beside, Candidate), beside
    knobs = beside.state["knobs"]
    assert "{{bg}}" in knobs["hypotheses_task"]["value"] and "{{ex}}" in knobs["precision_task"]["value"]
    assert "{{ex}}" not in knobs["hypotheses_task"]["value"]


# ── review: the result is what the Task grades; where a hint can send the output ──


def _s1(*edits: dict):
    return _attempt_on(_mode("livemath/solver"), *edits)


def test_a_step_ending_the_run_with_names_of_its_own_is_refused_naming_the_take_over():
    """S1: the Task grades answer.txt (livemath/tasks.py), so a step after solve writing
    solve_next.txt changes no score; taking over solve, it writes answer.txt, and is taken."""
    refused = _s1({"op": "insert", "after": "solve", "kind": "agent", "text": "Check."})
    assert isinstance(refused, list) and refused[0].startswith("E-unread"), refused
    assert "give it 'takes_over': solve" in refused[0], refused
    taken = _s1({"op": "insert", "after": "solve", "kind": "agent", "text": "Check.",
                 "takes_over": "solve"})
    assert not isinstance(taken, list), taken
    assert taken.state["graph"]["nodes"]["solve_next"]["writes"] == ["answer.txt"]


def test_at_the_last_agent_step_the_hint_names_the_take_over_never_an_impossible_rewire():
    """S4's decide and S1's solve have only plain ops after them: the hint names a step
    that takes over decide/solve, and that pattern is taken."""
    copies = _s4({"op": "parallelize", "steps": ["decide"], "copies": 1})
    assert "insert one seeing it with 'takes_over': decide" in copies[0], copies
    assert "rewire" not in copies[0], copies
    after = _s4({"op": "insert", "after": "decide", "kind": "agent", "text": "Check."})
    assert "give it 'takes_over': decide" in after[0] and "rewire" not in after[0], after
    chosen = _s1({"op": "parallelize", "steps": ["solve"], "copies": 2},
                 {"op": "insert", "after": "solve_join", "kind": "agent", "id": "choose",
                  "text": "Pick the best.", "sees": ["solve", "solve_copy1", "solve_copy2"],
                  "takes_over": "solve"})
    assert not isinstance(chosen, list), chosen


def test_a_map_combine_s_to_is_honoured_and_two_tos_are_refused():
    combine = {"kind": "agent", "text": "Combine.", "to": "precision_task"}
    taken = _s4({"op": "map", "after": "compare", "over": "compare", "text": "One.",
                 "combine": combine})
    assert not isinstance(taken, list), taken
    knobs = taken.state["knobs"]
    assert "{{compare_map_combine}}" in knobs["precision_task"]["value"]
    assert "{{compare_map_combine}}" not in knobs["decide_task"]["value"]
    both = _s4({"op": "map", "after": "compare", "over": "compare", "text": "One.",
                "combine": combine, "to": "decide_task"})
    assert isinstance(both, list) and "name it once" in both[0], both


def test_a_map_run_an_edit_removes_is_refused_not_a_crash():
    """Found by the fuzz walk: removing a map's run left its fork naming no node, and V6's
    map check read that node."""
    applier = sf.Applier(sf.seeds()["fuzz_file_output"])
    _states, refusal = applier.replay([
        {"op": "insert", "before": "plot"},
        {"op": "map", "after": "plot_prep_inputs", "over": "plot_prep_inputs"},
        {"op": "remove_node", "id": "plot_prep_inputs_map_4"}])
    assert refusal and not any("KeyError" in r for r in refusal), refusal


# ── re-review: a take-over reaches a later reader; a route way rewrites in place ──


def test_a_take_over_that_nothing_after_the_new_step_reads_is_refused():
    """compare's readers (notes_prompts, decide_prompt) run before a step after decide:
    taking compare over there would be a model call that changes nothing."""
    refused = _s4({"op": "insert", "after": "decide", "kind": "agent", "text": "Check.",
                   "takes_over": "compare"})
    assert isinstance(refused, list) and "nothing after the new step reads 'compare''s" \
        in refused[0], refused
    for edit in ({"op": "insert", "after": "decide", "kind": "agent", "text": "Check.",
                  "takes_over": "decide"},
                 {"op": "insert", "after": "step_join", "kind": "agent", "text": "Check.",
                  "takes_over": "precision"}):
        assert not isinstance(_s4(edit), list), edit


REVISE = {"op": "route", "after": "decide", "judge": "agent", "text": "Good enough?",
          "to": {"proceed": "extract_answer",
                 "revise": {"kind": "agent", "id": "rev", "text": "Redo it.",
                            "takes_over": "decide"}}}


def _revise_mode():
    out = _s4(REVISE)
    assert not isinstance(out, list), out
    nodes = out.state["graph"]["nodes"]
    assert nodes["rev"]["writes"] == ["answer.txt"] == nodes["decide"]["writes"]
    return _code_mode(out), out.state


#: decide answers A; the revise way's step answers C.
REVISE_ANSWERS = {"decide": "<answer>A</answer>", "rev": "<answer>C</answer>"}


@pytest.mark.parametrize("verdict,label", [("revise", "C"), ("proceed", "A")])
def test_a_route_way_rewrites_the_taken_step_s_answer_on_the_walker(verdict, label, tmp_path,
                                                                    monkeypatch):
    mode, _state = _revise_mode()
    model = _StepModel({**REVISE_ANSWERS, "decide_route_judge": f"{verdict}: because"})
    result = _walk(mode, model, tmp_path, monkeypatch)
    assert {r["prediction"] for r in result.item_records} == {label}


@needs_spine
@pytest.mark.parametrize("verdict,label", [("revise", "C"), ("proceed", "A")])
def test_a_route_way_rewrites_the_taken_step_s_answer_on_the_spine(verdict, label, tmp_path,
                                                                   monkeypatch):
    from refactory_dsh import lowering

    mode, state = _revise_mode()
    _patch_task(monkeypatch)
    monkeypatch.setenv(lowering.KNOBS_ENV, lowering.knob_environment(state)[lowering.KNOBS_ENV])
    spine_dir = tmp_path / "spine"
    assert _spine(mode.graph(), spine_dir, tmp_path, mode_state=state, agent_responses={
        **REVISE_ANSWERS, "decide_route_judge": f"{verdict}: because"}) == 0
    records = json.loads((spine_dir / "item_records.json").read_text())
    assert records and {r["prediction"] for r in records} == {label}


def test_a_route_way_takes_over_only_a_step_every_run_passes_before_it():
    refused = _s4({**REVISE, "after": "compare",
                   "to": {"proceed": "notes_prompts", "revise": REVISE["to"]["revise"]}})
    assert isinstance(refused, list) and "does not run before the route" in refused[0], refused
    unread = _s4({**REVISE, "to": {"proceed": "extract_answer",
                                   "revise": {"kind": "agent", "text": "Redo it."}}})
    assert "give the way's new step 'takes_over': decide" in unread[0], unread


# ── final check: a later take-over renames a route way's in-place writer with it ──


TAKE_DECIDE = {"op": "insert", "before": "extract_answer", "kind": "agent", "id": "x",
               "text": "Give the final letter.", "takes_over": "decide"}


def _revised_then_taken():
    out = _s4(REVISE, TAKE_DECIDE)
    assert not isinstance(out, list), out
    nodes = out.state["graph"]["nodes"]
    assert nodes["decide"]["writes"] == nodes["rev"]["writes"] == ["decide.txt"]
    assert nodes["x"]["writes"] == ["answer.txt"]
    return _code_mode(out), out.state


@pytest.mark.parametrize("verdict,seen", [("revise", "<answer>C</answer>"),
                                          ("proceed", "<answer>A</answer>")])
def test_a_take_over_after_a_revise_way_sees_the_way_that_ran_on_the_walker(
        verdict, seen, tmp_path, monkeypatch):
    mode, _state = _revised_then_taken()
    model = _StepModel({**REVISE_ANSWERS, "decide_route_judge": f"{verdict}: because",
                        "x": "<answer>D</answer>"})
    _walk(mode, model, tmp_path, monkeypatch)
    prompts = [prompt for node, prompt, _s in model.log if node == "x"]
    assert prompts and all(seen in prompt for prompt in prompts), prompts[:1]


@needs_spine
def test_a_take_over_after_a_revise_way_sees_the_way_that_ran_on_the_spine(tmp_path,
                                                                           monkeypatch):
    from refactory_dsh import lowering

    mode, state = _revised_then_taken()
    _patch_task(monkeypatch)
    monkeypatch.setenv(lowering.KNOBS_ENV, lowering.knob_environment(state)[lowering.KNOBS_ENV])
    spine_dir = tmp_path / "spine"
    assert _spine(mode.graph(), spine_dir, tmp_path, mode_state=state, agent_responses={
        **REVISE_ANSWERS, "decide_route_judge": "revise: because",
        "x": "<answer>D</answer>"}) == 0
    for record in json.loads((spine_dir / "item_records.json").read_text()):
        prompts = [e["prompt"] for e in record["exchanges"] if e["node"] == "x"]
        assert prompts and all("<answer>C</answer>" in p for p in prompts), record["id"]


def test_the_default_route_revises_the_step_in_place_where_that_reaches_the_result():
    """With no 'to', the revise way redoes the step it follows (S4: decide's answer.txt)."""
    out = _s4({"op": "route", "after": "decide", "judge": "agent"})
    assert not isinstance(out, list), out
    assert out.state["graph"]["nodes"]["decide_revise"]["writes"] == ["answer.txt"]


def test_a_way_step_taking_over_a_step_before_the_fork_sees_what_it_rewrites():
    """compare runs before step_fork; a way after hypotheses (inside the fork) rewriting
    compare's notes is given them to read, though hypotheses itself does not see them."""
    out = _s4({"op": "route", "after": "hypotheses", "judge": "agent", "text": "?",
               "to": {"proceed": "step_join",
                      "revise": {"kind": "agent", "id": "redo", "text": "Redo the notes.",
                                 "takes_over": "compare"}}})
    assert not isinstance(out, list), out
    nodes = out.state["graph"]["nodes"]
    assert nodes["redo"]["writes"] == ["compare_notes.txt"]
    assert "compare_notes.txt" in nodes["redo_inputs"]["reads"], nodes["redo_inputs"]


# ── a writer joins the take-over's group only where the new step is on its way ──


TAKE_REV = {"op": "insert", "after": "rev", "kind": "agent", "id": "y",
            "text": "Check the redo.", "takes_over": "rev"}


def _rev_taken():
    out = _s4(REVISE, TAKE_REV)
    assert not isinstance(out, list), out
    nodes = out.state["graph"]["nodes"]
    # decide's way to extract_answer (proceed) passes no y: decide keeps answer.txt.
    assert nodes["decide"]["writes"] == ["answer.txt"] == nodes["y"]["writes"]
    assert nodes["rev"]["writes"] == ["rev.txt"] and nodes["y_inputs"]["reads"] == ["rev.txt"]
    assert "answer.txt" in nodes["rev_inputs"]["reads"]
    return _code_mode(out), out.state


@pytest.mark.parametrize("verdict,label", [("revise", "D"), ("proceed", "A")])
def test_a_take_over_of_a_way_s_writer_leaves_the_other_way_s_on_the_walker(
        verdict, label, tmp_path, monkeypatch):
    mode, _state = _rev_taken()
    model = _StepModel({**REVISE_ANSWERS, "decide_route_judge": f"{verdict}: because",
                        "y": "<answer>D</answer>"})
    result = _walk(mode, model, tmp_path, monkeypatch)
    assert {r["prediction"] for r in result.item_records} == {label}
    if verdict == "revise":
        prompts = [prompt for node, prompt, _s in model.log if node == "y"]
        assert prompts and all("<answer>C</answer>" in p for p in prompts)


@needs_spine
@pytest.mark.parametrize("verdict,label", [("revise", "D"), ("proceed", "A")])
def test_a_take_over_of_a_way_s_writer_leaves_the_other_way_s_on_the_spine(
        verdict, label, tmp_path, monkeypatch):
    from refactory_dsh import lowering

    mode, state = _rev_taken()
    _patch_task(monkeypatch)
    monkeypatch.setenv(lowering.KNOBS_ENV, lowering.knob_environment(state)[lowering.KNOBS_ENV])
    spine_dir = tmp_path / "spine"
    assert _spine(mode.graph(), spine_dir, tmp_path, mode_state=state, agent_responses={
        **REVISE_ANSWERS, "decide_route_judge": f"{verdict}: because",
        "y": "<answer>D</answer>"}) == 0
    records = json.loads((spine_dir / "item_records.json").read_text())
    assert records and {r["prediction"] for r in records} == {label}


def test_a_co_writer_whose_callable_names_its_outputs_is_refused():
    """A fallback op that sets decide's answer.txt by its own name cannot be renamed with
    decide, so taking decide over after it is refused, naming it."""
    refused = _s4({"op": "fallback", "step": "decide", "kind": "op", "id": "ofb",
                   "call": "refactory_packages.livemath.ops:finish"},
                  {"op": "insert", "before": "extract_answer", "kind": "agent", "id": "x",
                   "text": "Final.", "takes_over": "decide"})
    assert isinstance(refused, list), refused
    assert "'ofb' writes 'decide''s outputs too" in refused[0], refused


# ── a fork's branch works from the task only: rewire with its own text ─────


#: S4's hypotheses branch reads its whole prompt from notes_prompts (built from compare's
#: notes); this one edit makes it work from the task alone, in its fork.
OWN = "Work from the question alone: list the hypotheses each option needs."
BRANCH_REWIRE = {"op": "rewire", "step": "hypotheses", "sees": ["task"], "text": OWN}
REPLIES = {"compare": "COMPARE-NOTES", "hypotheses": "HYPOTHESES-REPLY",
           "precision": "PRECISION-REPLY", "indep": "INDEP-REPLY"}
#: A branch S4 does not have, whose prompt is a knob of its own (`indep__task`).
INDEP = {"op": "branch", "fork": "step_fork", "kind": "agent", "id": "indep",
         "text": "Solve it.", "sees": ["task"]}
TUNED = {"op": "set_knob", "name": "indep__task",
         "value": "Solve it carefully.\n\n## User prompt\n{{user_prompt}}"}
#: What the S4 bundle needs so indep's reply reaches decide (finding 16).
INDEP_READ = {"op": "set_knob", "name": "decide_task",
              "patch": [{"kind": "append", "content": "Weigh the independent answer."}]}


def _accepted(*edits: dict):
    out = _s4(*edits)
    assert not isinstance(out, list), out
    return out


def _knob_value(out, name: str) -> str:
    return str(out.state["knobs"][name]["value"])


def _walker_prompts(out, tmp_path, monkeypatch) -> list[dict[str, list[str]]]:
    """Each model step's prompts on the walker, as one record (all items together), for
    the accepted candidate ``out`` (the mode its code builds)."""
    model = _StepModel(REPLIES)
    _walk(_code_mode(out), model, tmp_path, monkeypatch)
    prompts: dict[str, list[str]] = {}
    for node, prompt, _system in model.log:
        prompts.setdefault(node, []).append(prompt)
    return [prompts]


def _spine_prompts(out, tmp_path, monkeypatch) -> list[dict[str, list[str]]]:
    """Each model step's prompts on the spine, one record per item."""
    from refactory_dsh import lowering

    state = out.state
    _patch_task(monkeypatch)
    monkeypatch.setenv(lowering.KNOBS_ENV, lowering.knob_environment(state)[lowering.KNOBS_ENV])
    spine_dir = tmp_path / "spine"
    assert _spine(_code_mode(out).graph(), spine_dir, tmp_path, agent_responses=REPLIES,
                  mode_state=state) == 0
    out = []
    for record in json.loads((spine_dir / "item_records.json").read_text()):
        prompts: dict[str, list[str]] = {}
        for exchange in record["exchanges"]:
            prompts.setdefault(exchange["node"], []).append(exchange["prompt"])
        out.append(prompts)
    return out


RUNTIMES = [pytest.param(_walker_prompts, id="walker"),
            pytest.param(_spine_prompts, id="spine", marks=needs_spine)]


def test_a_rewire_with_text_keeps_a_branch_in_its_fork_seeing_the_task_only():
    out = _accepted(BRANCH_REWIRE)
    graph = Graph.from_state(out.state["graph"])
    assert graph.nodes["step_fork"].targets == ("precision", "hypotheses")
    assert graph.nodes["step_join"].sources == ("precision", "hypotheses")
    branch = graph.nodes["hypotheses"]
    assert branch.writes == ("hypotheses_notes.txt",)
    assert ("prompt_template", "hypotheses__task") in branch.field_bindings
    task = _knob_value(out, "hypotheses__task")
    assert task.startswith(OWN) and "{{user_prompt}}" in task
    assert "hypotheses_prompt" not in task
    # The other branch keeps the shared op's other output.
    assert graph.nodes["precision"].prompt_template == "{{precision_prompt}}"
    assert "precision_prompt" in graph.nodes["notes_prompts"].produces


@pytest.mark.parametrize("prompts_of", RUNTIMES)
def test_the_rewired_branch_works_from_the_task(prompts_of, tmp_path, monkeypatch):
    for prompts in prompts_of(_accepted(BRANCH_REWIRE), tmp_path, monkeypatch):
        assert prompts["hypotheses"] and all(OWN in p and "COMPARE-NOTES" not in p
                                             for p in prompts["hypotheses"])
        assert prompts["precision"] and all("COMPARE-NOTES" in p for p in prompts["precision"])
        assert prompts["decide"] and all("HYPOTHESES-REPLY" in p and "PRECISION-REPLY" in p
                                         for p in prompts["decide"])


def test_a_branch_whose_whole_prompt_is_a_fact_names_the_rewire_that_applies():
    """Without 'text' the rewire would leave the branch no instructions (and a split cannot
    replace a fork's branch): the refusal names the rewire with 'text', which applies."""
    refused = _s4({"op": "rewire", "step": "hypotheses", "sees": ["task"]})
    assert isinstance(refused, list), refused
    assert "replace it with" not in refused[0]
    hint = json.JSONDecoder().raw_decode(refused[0].split(core_ops.OWN_TEXT_HINT, 1)[1])[0]
    assert hint == {"op": "rewire", "step": "hypotheses", "sees": ["task"],
                    "text": "<what it does>"}, refused
    _accepted(hint)


@pytest.mark.parametrize("edit,reason", [
    ({**BRANCH_REWIRE, "text": " "}, "'text' is the step's new instructions"),
    ({"op": "rewire", "step": "prepare", "sees": ["task"], "text": "x"}, "is a plain op"),
    # The proposer's own slots are never stripped silently: a fact it would not see...
    ({**BRANCH_REWIRE, "text": "Use {{compare_notes}}."},
     "'text' names {{compare_notes}}, which 'hypotheses' would not see; add compare to 'sees'"),
    ({**BRANCH_REWIRE, "text": "{{hypotheses_prompt}}"},
     "which 'hypotheses' would not see; add notes_prompts to 'sees'"),
    # ...or a knob it does not read.
    ({**BRANCH_REWIRE, "text": "Use {{decide_task}}."},
     "'text' names knob {{decide_task}}, which 'hypotheses' does not read"),
    # ...or its own system prompt, which it is already given.
    ({**BRANCH_REWIRE, "text": "Follow {{hypotheses__system_prompt}}."},
     "'text' names {{hypotheses__system_prompt}}, 'hypotheses''s own system prompt"),
    # A file of a step it sees comes in through its collect step's one slot.
    ({**BRANCH_REWIRE, "sees": ["task", "compare"], "text": "Use {{compare_notes}} well."},
     "the files 'hypotheses' sees reach it together as {{hypotheses_inputs}}; use that slot"),
])
def test_a_rewire_s_text_is_an_agent_s_own_instructions(edit, reason):
    refused = _s4(edit)
    assert isinstance(refused, list) and reason in refused[0], refused


def test_a_slot_the_text_names_is_given_once_its_step_is_seen():
    out = _accepted({**BRANCH_REWIRE, "sees": ["task", "compare"],
                     "text": "Check these notes:\n{{hypotheses_inputs}}"})
    assert "{{hypotheses_inputs}}" in _knob_value(out, "hypotheses__task")


# ── H1: a knob whose text reaches no step any more ───────────────────────


def test_a_knob_left_reaching_no_step_is_said_and_never_offered():
    out = _accepted(BRANCH_REWIRE)
    assert any("knob 'hypotheses_task' now reaches no step (notes_prompts fills it into "
               "hypotheses_prompt, which no step reads)" in note for note in out.notes), out.notes
    assert core_ops.reader_knobs(out.state, "prepare") == ["precision_task", "hypotheses__task", "decide_task"]
    from refactory_dsh.nn import pipeline_view

    view = pipeline_view.render(out.state, (), ())
    assert "hypotheses_task" not in view, view
    # Before the rewire it reached hypotheses only (notes_prompts declares which prompt
    # carries which knob), not precision.
    assert core_ops.reader_knobs(_mode("livemath/skill_graph").state_dict(), "prepare") == [
        "precision_task", "hypotheses_task", "decide_task"]


@pytest.mark.parametrize("more,code,reason", [
    ({"op": "set_knob", "name": "hypotheses_task", "value": "Look harder."}, "E-unread",
     "knob 'hypotheses_task' reaches no step: op 'notes_prompts' fills it into "
     "hypotheses_prompt, which no step reads any more (it reached hypotheses before)"),
    ({"op": "insert", "after": "compare", "kind": "agent", "text": "Check.",
      "to": "hypotheses_task"}, "E-wiring",
     "'to' 'hypotheses_task': knob 'hypotheses_task' reaches no step"),
])
def test_a_knob_reaching_no_step_is_neither_set_nor_a_to(more, code, reason):
    for bundle in ([BRANCH_REWIRE, more], [more]):
        if len(bundle) == 2:
            refused = _s4(*bundle)
        else:
            # A later round: the rewire's accepted candidate (its code) is the parent.
            from refactory_dsh.optim import Optimizer, Proposal

            refused = Optimizer().attempt(Proposal(edits=bundle), _accepted(BRANCH_REWIRE),
                                          (), True, (), protected=("data", "extract_answer",
                                                                   "finish"))
        assert isinstance(refused, list) and refused[0].startswith(code), refused
        assert reason.split(" (it reached")[0] in refused[0], refused
    # Through a later round's parent (the rewire already made) the step it reached is not
    # known; in the same bundle it is.
    assert reason in _s4(BRANCH_REWIRE, more)[0] or code == "E-wiring"


def test_any_op_built_prompt_left_unread_is_a_dead_knob():
    """Not S4's fork alone: decide rewired to the task leaves decide_prompt (and so
    decide_task) unread."""
    out = _accepted({"op": "rewire", "step": "decide", "sees": ["task"], "text": "Decide."})
    assert "decide_task" in core_ops.dead_text_knobs(out.state)
    assert "decide_task" not in core_ops.reader_knobs(out.state, "prepare")


def _shared_decide_task() -> dict:
    """S4 with decide_prompt2, a copy of decide_prompt between it and decide that also
    fills decide_task and whose output nothing reads: decide_task still reaches decide
    through decide_prompt."""
    import copy

    state = _mode("livemath/skill_graph").state_dict()
    nodes, edges = state["graph"]["nodes"], state["graph"]["edges"]
    copied = copy.deepcopy(nodes["decide_prompt"])
    copied.update(id="decide_prompt2", produces=["decide_prompt2"])
    nodes["decide_prompt2"] = copied
    for edge in edges:
        if edge["source"] == "decide_prompt" and edge["target"] == "decide":
            edge["target"] = "decide_prompt2"
    edges.append({"source": "decide_prompt2", "target": "decide", "condition": None})
    assert validate_state(state) == []
    return state


@pytest.mark.parametrize("edit", [
    {"op": "set_knob", "name": "decide_task", "value": "## Your Task\nWeigh it all."},
    {"op": "insert", "before": "decide_prompt", "kind": "agent", "text": "Check.",
     "to": "decide_task"},
])
def test_a_knob_is_dead_only_when_no_reader_of_it_reaches_a_step(edit):
    from refactory_dsh.optim import Optimizer, Proposal

    # The hand-made variant adopted as code once; from here on the candidate is that code.
    parent = adopted_candidate(_shared_decide_task())
    state = parent.state
    graph = Graph.from_state(state["graph"])
    assert "decide_task" in core_ops._dead_in(graph, graph.nodes["decide_prompt2"], state)
    assert core_ops.dead_text_knobs(state) == {}
    out = Optimizer().attempt(Proposal(edits=[edit]), parent, (), True, (),
                              protected=("data", "extract_answer", "finish"))
    assert not isinstance(out, list), out


# ── H2: new text alone keeps what the step sees ──────────────────────────


TEXT_ONLY = {"op": "rewire", "step": "decide", "text": "Decide from the notes below."}


def test_text_without_sees_keeps_what_the_step_sees():
    out = _accepted(TEXT_ONLY)
    task = _knob_value(out, "decide__task")
    assert task.startswith(TEXT_ONLY["text"]) and "{{decide_prompt}}" in task
    assert core_ops.dead_text_knobs(out.state) == {}


@pytest.mark.parametrize("prompts_of", RUNTIMES)
def test_text_without_sees_runs_with_the_step_s_inputs(prompts_of, tmp_path, monkeypatch):
    for prompts in prompts_of(_accepted(TEXT_ONLY), tmp_path, monkeypatch):
        assert prompts["decide"] and all(
            TEXT_ONLY["text"] in p and "HYPOTHESES-REPLY" in p and "COMPARE-NOTES" in p
            for p in prompts["decide"]), prompts["decide"]


# ── M1, L4: a step whose prompt is a knob of its own, tuned, then rewired ─


@pytest.mark.parametrize("rewire", [
    {"op": "rewire", "step": "indep", "sees": ["task", "compare"]},
    {"op": "rewire", "step": "indep", "sees": ["task", "compare"], "text": "Use the notes."},
])
def test_a_tuned_own_prompt_knob_takes_the_rewire_s_new_slots(rewire):
    out = _accepted(INDEP, TUNED, INDEP_READ, rewire) if "text" not in rewire else \
        _accepted(INDEP, INDEP_READ, rewire)
    task = _knob_value(out, "indep__task")
    assert "{{indep_inputs}}" in task
    assert task.startswith("Use the notes." if "text" in rewire else "Solve it carefully.")
    graph = Graph.from_state(out.state["graph"])
    assert "indep_inputs" in graph.nodes["step_fork"].targets
    assert "compare_notes.txt" in graph.nodes["indep_inputs"].reads


@pytest.mark.parametrize("prompts_of", RUNTIMES)
def test_a_tuned_and_rewired_branch_runs(prompts_of, tmp_path, monkeypatch):
    out = _accepted(INDEP, TUNED, INDEP_READ,
                    {"op": "rewire", "step": "indep", "sees": ["task", "compare"]})
    for prompts in prompts_of(out, tmp_path, monkeypatch):
        assert prompts["indep"] and all("Solve it carefully." in p and "COMPARE-NOTES" in p
                                        for p in prompts["indep"]), prompts["indep"]
        assert all("INDEP-REPLY" in p for p in prompts["decide"])


def test_a_rewire_with_text_on_a_step_with_a_mode_prompt_knob_sets_that_knob():
    """L4: fuzz_draft_review's review reads its prompt from the mode's knob review_task:
    the new text lands in that knob, with the slots for what it sees."""
    applier = sf.Applier(sf.seeds()["fuzz_draft_review"])
    parent = applier.seed_candidate()
    out = applier.attempt(parent, {"op": "rewire", "step": "review", "sees": ["task"],
                                   "text": "Review the brief alone."}, {parent.id})
    assert not isinstance(out, list), out
    task = str(out.state["knobs"]["review_task"]["value"])
    assert task.startswith("Review the brief alone.") and "{{brief}}" in task
    assert "{{draft}}" not in task
    review = Graph.from_state(out.state["graph"]).nodes["review"]
    assert ("prompt_template", "review_task") in review.field_bindings
    assert "review__task" not in out.state["knobs"]
    assert sf.check_state(applier, out.state, walker=True) == []


# ── w12 bug 3: agent {node_id}_reply fact ────────────────────────────────


def _single_agent_graph():
    """A one-node graph: agent 'solve'. No data node, no fork."""
    from refactory_dsh.nn.graph import Graph, Node

    g = Graph()
    g.add(Node("solve", "agent", prompt_template="Solve this."))
    return g


def test_agent_reply_fact_is_set_on_the_walker(tmp_path, monkeypatch):
    """The walker records each agent's conversational reply as ``{node_id}_reply``."""
    from refactory_dsh.nn.executor import execute

    _patch_task(monkeypatch)
    workdir = tmp_path / "reply-walker"
    workdir.mkdir(parents=True)
    model = _StepModel({"solve": "AGENT-DIRECT-REPLY"})
    result = execute(_single_agent_graph(), workdir, model=model, enforce_writes=False)
    assert result.exit_ok, result.error
    assert result.facts.get("solve_reply") == "AGENT-DIRECT-REPLY"


@needs_spine
def test_agent_reply_fact_is_set_on_the_spine(tmp_path, monkeypatch):
    """The spine records each agent's conversational reply as ``{node_id}_reply``."""
    _patch_task(monkeypatch)
    spine_dir = tmp_path / "reply-spine"
    rc = _spine(_single_agent_graph(), spine_dir, tmp_path,
                agent_responses={"solve": "SPINE-REPLY"})
    assert rc == 0
    assert _facts(spine_dir).get("solve_reply") == "SPINE-REPLY"


def _forked_agent_graph():
    """Two agents in parallel (a fork with no data node)."""
    from refactory_dsh.nn.graph import Graph, Node

    g = Graph()
    g.add(Node("fork1", "fork", targets=("left", "right")))
    g.add(Node("left", "agent", prompt_template="Left."))
    g.add(Node("right", "agent", prompt_template="Right."))
    g.add(Node("join1", "join", sources=("left", "right")))
    g.connect("fork1", "join1")
    g.connect("left", "join1")
    g.connect("right", "join1")
    return g


def test_reply_fact_survives_a_fork_on_the_walker(tmp_path, monkeypatch):
    """Agent _reply facts from fork branches are merged back to the parent."""
    from refactory_dsh.nn.executor import execute

    _patch_task(monkeypatch)
    workdir = tmp_path / "fork-reply"
    workdir.mkdir(parents=True)
    model = _StepModel({"left": "LEFT-REPLY", "right": "RIGHT-REPLY"})
    result = execute(_forked_agent_graph(), workdir, model=model, enforce_writes=False)
    assert result.exit_ok, result.error
    assert result.facts.get("left_reply") == "LEFT-REPLY"
    assert result.facts.get("right_reply") == "RIGHT-REPLY"


@needs_spine
def test_reply_fact_survives_a_fork_on_the_spine(tmp_path, monkeypatch):
    """Agent _reply facts from fork branches survive on the spine."""
    _patch_task(monkeypatch)
    spine_dir = tmp_path / "fork-reply-spine"
    rc = _spine(_forked_agent_graph(), spine_dir, tmp_path,
                agent_responses={"left": "LEFT-REPLY", "right": "RIGHT-REPLY"})
    assert rc == 0
    facts = _facts(spine_dir)
    assert facts.get("left_reply") == "LEFT-REPLY"
    assert facts.get("right_reply") == "RIGHT-REPLY"


def test_agent_reply_fact_mutation(tmp_path, monkeypatch):
    """Mutation: without _internal_fact, the _reply fact would not exist."""
    from refactory_dsh.nn.executor import execute

    _patch_task(monkeypatch)
    workdir = tmp_path / "reply-mut"
    workdir.mkdir(parents=True)
    model = _StepModel({"solve": "REPLY-TEXT"})
    result = execute(_single_agent_graph(), workdir, model=model, enforce_writes=False)
    assert result.exit_ok, result.error
    assert "solve_reply" in result.facts, (
        "the reply fact must be present — removing _internal_fact loses it")
