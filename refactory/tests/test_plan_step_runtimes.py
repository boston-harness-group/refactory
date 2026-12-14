"""The merged front end (C49, TEMPORARY: `refactory_dsh.plan_step`), through each runtime.

`test_create_runtimes`'s scenario with ``plan_step=merged`` and ``perspectives=false``: no
strategy director, no synthesize_strategy and no design step; one ``plan`` step writes the
strategy and the design, the review passes the strategy, ``route_design`` makes the plan's
design design.md, and the person's approval, the build and the install go as before. The
arms: without a code spec; with one; with one and every send-back a run can take before the
build (the review's, the person's "document" one, then an approval with a correction); and
an edit with one. The walker runs each through ``python -m refactory_dsh.create`` (or
``.edit``); the spine through ``refactory run``. Both drive the same scripted agents
(`parity_dsh.py`).
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from test_create_runtimes import (BRIEF, FILES, NAME, PYTHON, REFACTORY, SCRIPT, World, _flags,
                                  pytestmark)  # noqa: F401  (the module's skip marks)
from tests_support import DESIGN_ANSWER, strategy_answer

from refactory_dsh.design_ops import DOCUMENT_REVISION
from refactory_dsh.plan_step import CODESPEC, CODESPEC_NOTES, NO_CODESPEC, PLAN_DESIGN

MERGED = ["--knob", "plan_step=merged", "--knob", "perspectives=false"]
SPEC = [*MERGED, "--knob", "codespec=true"]

#: What the person says at the gate: a send-back about the document, then a correction.
FEEDBACK = "FEEDBACK-DOC: say in the summary that the count starts at zero."
CORRECTION = "CORRECTION-AT-APPROVAL: the README names the target knob."
#: What the review sends a strategy back for (`create_ops._structural_problems`).
REVIEW_PROBLEM = "only 1 approach was considered"

_BASE = {node: answers for node, answers in SCRIPT.items()
         if node not in ("synthesize_strategy", "design")}


def _plan(*, spec: dict[str, str] | None, strategy: str | None = None) -> dict[str, Any]:
    """The plan's answer: the strategy, the design and, with a spec, the package drafted;
    without one, the spec folder's one note (it writes every output it declares)."""
    files = {"strategy.json": strategy or strategy_answer(NAME), PLAN_DESIGN: DESIGN_ANSWER}
    if spec is None:
        files[CODESPEC + CODESPEC_NOTES] = NO_CODESPEC + "\n"
    else:
        files.update({CODESPEC + CODESPEC_NOTES: "open: nothing\n",
                      **{CODESPEC + name: text for name, text in spec.items()}})
    return {"text": "wrote the plan", "files": files}


def _one_approach() -> str:
    strategy = json.loads(strategy_answer(NAME))
    strategy["considered"] = strategy["considered"][:1]
    return json.dumps(strategy)


#: The edit revises the installed counter: its README gains a line, in the spec and built.
EDITED = {**FILES, "README.md": FILES["README.md"] + "\nThe count starts at zero.\n"}


def _emit(files: dict[str, str]) -> list[Any]:
    from tests_support import render
    return [render(files)]


ARMS: dict[str, dict[str, Any]] = {
    "merged": {"knobs": MERGED, "script": {**_BASE, "plan": [_plan(spec=None)]}},
    "codespec": {"knobs": SPEC, "script": {**_BASE, "plan": [_plan(spec=FILES)]}},
    # The review sends the first strategy back (design_attempts=1 makes its form binding);
    # the person sends the design back as a matter of the document, then approves it with a
    # correction, which apply_corrections writes into the design and the spec.
    # The scripted judges audit design mode's corrections (`parity_dsh._intent_audit`), not
    # this package's, so the build is sent back and halts once its emissions repeat: the
    # arm checks the front and the builder's first round, not the delivery.
    "sendback": {
        "may_halt": True,
        "knobs": [*SPEC, "--knob", "design_attempts=1"],
        "answers": [{"selected": "reloop", "custom": FEEDBACK},
                    {"selected": "proceed", "custom": CORRECTION}],
        "script": {**_BASE,
                   "plan": [_plan(spec=FILES, strategy=_one_approach()), _plan(spec=FILES),
                            _plan(spec=FILES)],
                   "classify_reloop": [json.dumps({"scope": "document", "reason": "wording"})],
                   "apply_corrections": [{"text": "applied the correction", "files": {
                       "design.md": DESIGN_ANSWER + "\n## Corrections at approval\n\n- "
                       + CORRECTION + " (## Changes)\n",
                       CODESPEC + "README.md": FILES["README.md"] + "\nCORRECTED-SPEC\n"}}]}},
    "edit": {"knobs": SPEC, "edit": True,
             "script": {**_BASE, "plan": [_plan(spec={"README.md": EDITED["README.md"]})],
                        "emit": _emit(EDITED)}},
}

RUNTIMES = ("walker", "spine")
EDIT_BRIEF = "Say in the README that the count starts at zero."


def _steer(world: World, verdict: str, note: str) -> None:
    done = world.call([PYTHON, "-m", "refactory_dsh.console", "steer", "--run", str(world.run),
                       "--verdict", f"gate_strategy={verdict}", "--kind", "correction",
                       "--note", note])
    assert done.returncode == 0, done.stderr[-3000:]


def _walker(world: World, arm: dict[str, Any]) -> None:
    if arm.get("edit"):
        first = world.call([PYTHON, "-m", "refactory_dsh.edit", "--mode", f"{NAME}/counter",
                            "--brief", EDIT_BRIEF, "--name", NAME, "--workdir", str(world.run),
                            "--omit-steering", *arm["knobs"], "--verdict", "gate_strategy=proceed"])
        assert first.returncode == 0, first.stderr[-5000:]
        return
    answers = arm.get("answers")
    verdicts = [] if answers else ["--verdict", "gate_strategy=proceed"]
    done = world.call([PYTHON, "-m", "refactory_dsh.create", "--brief", BRIEF, *_flags(world),
                       *arm["knobs"], *verdicts])
    for answer in answers or ():
        # The walker stops at the person's gate; they answer it, and the run resumes.
        assert done.returncode == 2 and "gate_strategy" in done.stderr, done.stderr[-3000:]
        _steer(world, answer["selected"], answer["custom"])
        done = world.call([PYTHON, "-m", "refactory_dsh.create", "--resume", str(world.run)])
    if arm.get("may_halt"):
        assert done.returncode == 0 or "halted" in done.stdout + done.stderr, done.stderr[-5000:]
        return
    assert done.returncode == 0, done.stderr[-5000:]


def _spine(world: World, arm: dict[str, Any]) -> None:
    if arm.get("edit"):
        argv = [REFACTORY, "run", EDIT_BRIEF, "--mode", "edit", "--revise", f"{NAME}/counter",
                "--headless", "--name", NAME, "--workdir", str(world.run), "--omit-steering"]
    else:
        argv = [REFACTORY, "run", BRIEF, "--mode", "create", "--headless", *_flags(world)]
    done = world.call([*argv, *arm["knobs"]])
    if arm.get("may_halt"):
        status = json.loads((world.run / ".refactory/spine-status.json").read_text())["status"]
        assert done.returncode == 0 or status in ("halted", "done"), (status, done.stderr[-5000:])
        return
    assert done.returncode == 0, done.stderr[-5000:]


def _world(base, arm: dict[str, Any]) -> World:
    world = World(base)
    (world.dsh / "scenario.json").write_text(json.dumps(arm["script"]))
    if arm.get("answers"):
        (world.dsh / "owner-script.json").write_text(json.dumps({"answers": arm["answers"]}))
    if arm.get("edit"):
        # The package being revised, installed in the person's project.
        installed = world.project / ".factory" / "packages" / NAME
        for relative, text in FILES.items():
            (installed / relative).parent.mkdir(parents=True, exist_ok=True)
            (installed / relative).write_text(text)
    return world


@pytest.fixture(scope="module")
def worlds(tmp_path_factory: pytest.TempPathFactory) -> dict[tuple[str, str], World]:
    root = tmp_path_factory.mktemp("create-merged")
    made = {(arm, runtime): _world(root / arm / runtime, ARMS[arm])
            for arm in ARMS for runtime in RUNTIMES}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {key: pool.submit(_walker if key[1] == "walker" else _spine, world, ARMS[key[0]])
                   for key, world in made.items()}
    failures = []
    for key, future in futures.items():
        try:
            future.result()
        except BaseException as error:  # noqa: BLE001 - every arm's failure is reported
            log = made[key].base / "commands.log"
            failures.append(f"{key}: {error}\n{log.read_text()[-6000:] if log.exists() else ''}")
    if failures:
        pytest.fail("\n\n".join(failures), pytrace=False)
    return made


def _facts(world: World) -> dict:
    return json.loads((world.run / "facts.json").read_text())


def _prompts(world: World, node: str) -> list[str]:
    return [call["prompt"] for call in world.calls() if call["node"] == node]


@pytest.mark.parametrize("arm", ["merged", "codespec"])
@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_merged_front_plans_once_and_builds_from_the_plans_design(worlds, arm, runtime):
    world = worlds[arm, runtime]
    nodes = [call["node"] for call in world.calls()]
    # One planning session; neither of the two steps it replaces, nor the perspectives.
    assert nodes.count("plan") == 1, nodes
    for skipped in ("synthesize_strategy", "design"):
        assert skipped not in nodes, (skipped, nodes)
    assert nodes.index("research_director") < nodes.index("plan") < nodes.index("emit")
    # Its prompt carries the perspectives' job instead of their notes.
    assert "Weigh at least two approaches yourself" in _prompts(world, "plan")[0]
    # The plan's design is design.md, the document the builder read.
    assert (world.run / "design.md").read_text() == DESIGN_ANSWER
    emit = next(call for call in world.calls() if call["node"] == "emit")
    assert emit["available_design"] == DESIGN_ANSWER
    # The review read the plan's strategy as it reads synthesize_strategy's.
    assert json.loads((world.run / "strategy.json").read_text())["chosen"]
    assert (world.run / "strategy-review.txt").read_text().startswith("ok")
    # The perspectives' files are there, empty, for the steps that declare them.
    assert json.loads((world.run / "strategy-plan.json").read_text()) == []
    # Built once, and the reviewed package installed.
    assert nodes.count("emit") == 1, nodes
    installed = world.project / ".factory" / "packages" / NAME
    for relative, text in FILES.items():
        assert (installed / relative).read_text() == text, relative


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_without_the_switch_the_builder_is_told_of_no_spec(worlds, runtime):
    world = worlds["merged", runtime]
    assert "## The code spec" not in _prompts(world, "emit")[0]
    assert not _facts(world).get("codespec_card")
    assert "Code spec" not in str(_facts(world).get("design_card") or "")
    assert not _prompts(world, "verifier"), "verifier removed from design mode"


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_with_a_spec_the_card_names_it_and_the_builder_starts_from_it(worlds, runtime):
    world = worlds["codespec", runtime]
    facts = _facts(world)
    # The card names the spec and how its files differ from the design's ## Changes.
    card = str(facts.get("design_card") or "")
    assert "Code spec: 5 files, the builder's starting point; not reviewed" in card, card
    assert "the design names `modes/counter.py`, which the spec does not draft" in card
    # The builder is told to start from it, with the same comparison.
    emit = _prompts(world, "emit")[0]
    assert "## The code spec" in emit and "Copy its files into your workspace" in emit
    assert "the design names `modes/counter.py`, which the spec does not draft" in emit
    # The reviewers are told it is not evidence.
    for node in ("code_reviewer", "qa_director"):
        assert "It is neither a requirement nor evidence" in _prompts(world, node)[0], node
    assert (world.run / CODESPEC / "ops.py").read_text() == FILES["ops.py"]


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_every_send_back_reaches_the_plan_and_the_correction_reaches_the_spec(worlds, runtime):
    world = worlds["sendback", runtime]
    nodes = [call["node"] for call in world.calls()]
    plans = _prompts(world, "plan")
    assert len(plans) == 3, nodes
    # The review's send-back: its reason reaches the plan through route_plan, in the
    # `design_review` fact the review set before it sent the strategy back.
    assert REVIEW_PROBLEM not in plans[0] and REVIEW_PROBLEM in plans[1]
    # The person's "document" send-back: their words and the revise-the-document
    # instruction reach the plan through route_redesign.
    assert "classify_reloop" in nodes
    assert FEEDBACK in plans[2] and DOCUMENT_REVISION in plans[2]
    assert FEEDBACK not in plans[1]
    # The approval's correction reaches apply_corrections, told to correct the spec too,
    # before the builder's first round.
    corrections = _prompts(world, "apply_corrections")
    assert len(corrections) == 1 and CORRECTION in corrections[0]
    assert "Make the spec do what the corrected design says too" in corrections[0]
    assert nodes.index("apply_corrections") < nodes.index("emit")
    assert "CORRECTED-SPEC" in (world.run / CODESPEC / "README.md").read_text()
    # The builder gets the spec, with the corrected design.
    emit = next(call for call in world.calls() if call["node"] == "emit")
    assert "## The code spec" in emit["prompt"]
    assert CORRECTION in emit["available_design"]


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_an_edit_brings_the_spec_into_the_package_it_revises(worlds, runtime):
    world = worlds["edit", runtime]
    emit = _prompts(world, "emit")[0]
    assert "## The code spec" in emit
    assert "Your workspace holds the package as it is now" in emit
    assert "Copy its files" not in emit
    plan = _prompts(world, "plan")[0]
    assert "For a revision, draft only the files it adds or changes" in plan
    installed = world.project / ".factory" / "packages" / NAME
    assert (installed / "README.md").read_text() == EDITED["README.md"]


#: The heading the run output prints over the design's ``## Corrections at approval``.
SHOWN = "how your note at the approval was taken"


def _shown(world: World) -> list[dict]:
    from refactory_dsh import live
    from refactory_dsh.narration import CORRECTIONS_SHOWN

    return [record for record in live.events(world.run)[0]
            if record.get("kind") == CORRECTIONS_SHOWN]


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_an_approval_with_a_note_prints_how_the_note_was_taken(worlds, runtime):
    """The person approved at the real gate with a note: once apply_corrections wrote the
    section, the run output (the run's stderr: its terminal and log) prints it once, and
    the journal the GUI's activity reads carries it."""
    from refactory_dsh.design_contract import CORRECTIONS, section_body

    world = worlds["sendback", runtime]
    section = section_body((world.run / "design.md").read_text(), CORRECTIONS)
    assert CORRECTION in section
    [record] = _shown(world)
    assert record["text"] == section and CORRECTION in record["summary"]
    # After it was written: the record follows apply_corrections' journal and precedes
    # the builder's first start.
    from refactory_dsh import live
    from refactory_dsh.narration import _ids

    records = live.events(world.run)[0]
    running = [(index, _ids(r.get("running_nodes")) or _ids(r.get("nodes")))
               for index, r in enumerate(records) if r.get("kind") == "graph_state"]
    at = records.index(record)
    assert any("apply_corrections" in nodes and index < at for index, nodes in running)
    assert not any("emit" in nodes and index < at for index, nodes in running)
    output = "".join(world.stderr)
    assert output.count(SHOWN) == 1, output[-4000:]
    assert f"  {section.splitlines()[0]}" in output.split(SHOWN, 1)[1]


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_plain_approval_prints_nothing_extra(worlds, runtime):
    world = worlds["merged", runtime]
    assert not _shown(world)
    assert SHOWN not in "".join(world.stderr)
    assert "corrections_shown" not in _facts(world)
