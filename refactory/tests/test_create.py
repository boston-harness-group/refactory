"""create-mode: a brief in, a validated and registered package out.

Phase 7 gate of ``docs/plans/pythonic-modes.md``.
"""

from __future__ import annotations

import json
import re
import os
import tempfile
from pathlib import Path

import pytest

from refactory_dsh.run import BuildLoopStop

from refactory_dsh import create as create_module
from refactory_dsh import plan_step, registry
from refactory_dsh.create import CreateConfig, CreateError, CreateMode
from refactory_dsh import create_ops, sandbox
from refactory_dsh.create_ops import parse_files
from refactory_dsh.paths import REPO_ROOT, project_for_nodes
import c46_cases
from tests_support import (
    smoke_state,
    OVERWATCH_PASS,
    DESIGN_ANSWER,
    FakeModel,
    RESEARCH_ANSWER,
    REVIEW_ANSWERS,
    baked_data_files,
    circle_revision_files,
    create_answers,
    create_script,
    good_data_files,
    good_files,
    prompts_of,
    render,
    strategy_answer,
    unfed_data_files,
)

NAME = "created_pkg"

#: A passing review round on the build loop: the three reviews and the verifier, then
#: the overwatch's verdict (the QA judge proceeds by default, `tests_support.FakeModel`).
LOOP_REVIEWS = [*REVIEW_ANSWERS[:2], OVERWATCH_PASS]

#: The Task the per-item fixture binds to: the one `dataset_probe` ships, so the
#: binding is to a real class of work rather than to a string in a prompt.
TASK = "refactory_packages.dataset_probe.tasks:CountingTask"


def _config(**overrides) -> CreateConfig:
    """A create config standing in for the person's answers.

    `gate_strategy` is a `user` gate, carried over from create-v2: the strategy is
    a decision the person owns. A walker run stops at it; a test that wants a
    package passes the approval it is standing in for. The default is `single_shot`
    because the package these fixtures emit has no Task binding; a test that names a
    Task overrides it, and naming a Task wins.
    """
    return CreateConfig(
        verdicts={"gate_strategy": "proceed"}, single_shot=True, **overrides
    )



@pytest.fixture(autouse=True)
def _project(tmp_path, monkeypatch):
    """Every run here writes its packages into a project of its own: never refactory's
    checkout, which a run now refuses as a project (C1), and which these tests used to
    fill with packages and lock files."""
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    # Started from inside it, as a person runs one: what a step finds relative to the
    # working directory (`.factory/artifacts`, the workspace) is the same project.
    monkeypatch.chdir(project)
    return project


# ── T2: @-path accepted by parse_files ─────────────────────────────────────
def test_parse_files_keeps_at_path():
    files = parse_files("===FILE: packages/@types/index.d.ts===\ncontent\n")
    assert "packages/@types/index.d.ts" in files
    assert files["packages/@types/index.d.ts"] == "content\n"


# ── T6: malformed header refused by parse_files ───────────────────────────
@pytest.mark.parametrize("answer, fragment", [
    ("===FILE: has space.txt===\ncontent\n", "has space.txt"),
    ("===FILE:===\ncontent\n", "===FILE:===")])
def test_parse_files_refuses_malformed_header(answer, fragment):
    import re as _re
    with pytest.raises(ValueError, match=_re.escape(fragment)):
        parse_files(answer)


# ── T7: create-mode loop-back on malformed header (full graph) ────────────
def test_create_mode_loops_back_on_malformed_header(tmp_path):
    """A builder that leaves its workspace unchanged goes back to it, with the reason,
    through the full create graph (the build loop's refused-emission rule): here its first
    answer's only block has a malformed header, so it changes no file. The run succeeds,
    the builder runs twice, and the retry prompt says why."""
    bad_emission = "===FILE: has space.txt===\ncontent\n"
    model = FakeModel([*create_script(NAME, [])[:3], bad_emission, render(good_files(NAME)),
                       *LOOP_REVIEWS])
    result = create_module.create(
        _config(name=NAME, brief="count to a target", workdir=tmp_path / "run"),
        client=model,
    )
    assert result.package == NAME
    from refactory_dsh.fix_tier import FIX_MARK
    emit_prompts = [p for p in model.prompts if "Write the package" in p or FIX_MARK in p]
    assert len(emit_prompts) == 2, "emit must run twice"
    assert "no change from the last attempt" in emit_prompts[-1], "the retry must say why"


# ── T8: EDIT headers refused by parse_files (whole files only) ──────────
# A ===DELETE: block is accepted: it is how an edit removes a file
# (test_create_keep_files.py).
@pytest.mark.parametrize("header", [
    "===EDIT: src/main.py==="])
def test_parse_files_refuses_edit_header_with_whole_files_message(header):
    """EDIT headers are refused by parse_files, quoting the line and saying this
    mode takes whole files only."""
    import re as _re
    answer = f"{header}\nsome body\n"
    with pytest.raises(ValueError, match=_re.escape(header)) as exc_info:
        parse_files(answer)
    assert "whole files only" in str(exc_info.value)
    assert "===FILE: <path>===" in str(exc_info.value)


# ── T9b: backtick- and quote-wrapped paths refused by parse_files ──────────
@pytest.mark.parametrize("answer, fragment", [
    ("===FILE: `src/a.py`===\ncontent\n", "`src/a.py`"),
    ("===FILE: 'src/a.py'===\ncontent\n", "'src/a.py'"),
    ('===FILE: "src/a.py"===\ncontent\n', '"src/a.py"')])
def test_parse_files_refuses_backtick_and_quote_wrapped_paths(answer, fragment):
    import re as _re
    with pytest.raises(ValueError, match=_re.escape(fragment)):
        parse_files(answer)


def test_the_command_line_carries_the_persons_approval():
    """`--verdict gate=value` is how a headless create is told the person's answer.

    Without it the run stops at `gate_strategy`; the flag is the same spelling
    `console steer --verdict` uses, so one answer can be stated up front or recorded
    on a paused run.
    """
    from refactory_dsh.create import parse_verdicts

    assert parse_verdicts(["gate_strategy=proceed"]) == {"gate_strategy": "proceed"}
    assert parse_verdicts(["a=1", "b=reloop"]) == {"a": "1", "b": "reloop"}
    assert parse_verdicts([]) == {}
    for bad in ("proceed", "gate_strategy=", "=proceed", ""):
        with pytest.raises(ValueError, match="--verdict takes"):
            parse_verdicts([bad])


def test_parse_files_splits_marked_blocks():
    answer = (
        "===FILE: __init__.py===\nvalue = 1\n"
        "===FILE: ops.py===\nx = 2\n"
    )
    files = parse_files(answer)
    assert sorted(files) == ["__init__.py", "ops.py"]
    assert files["__init__.py"] == "value = 1\n"
    assert files["ops.py"] == "x = 2\n"


def test_parse_files_returns_nothing_for_a_bare_answer():
    assert parse_files("here is some prose") == {}


def test_create_mode_is_itself_a_mode():
    """create is its front (research, strategy, the person's gate, the design) and then
    design's build loop (`build_loop.wire_build_loop`), with create's install."""
    from test_build_loop import LOOP_NODES

    mode = CreateMode()
    graph = mode.graph()
    front = {"prepare", "survey", "prepare_research", "research_director", "record_findings", "gate_research",
             "write_perspectives", "record_perspectives",
             "synthesize_strategy", "review", "repair_strategy", "design",
             "check_design_claims", "gate_design_review", "gate_strategy",
             "classify_reloop", "scope_reloop",
             # The front end's A/B switches and the merged plan (C49, TEMPORARY).
             "plan", "check_codespec", *plan_step.ROUTERS}
    loop = (LOOP_NODES - {"deliver", "delivery_gate"}) | {"install", "install_gate",
                                                         "start_success_author"}
    assert set(graph.nodes) == front | loop, "the graph is create's front and design's loop"
    assert {node.kind for node in graph.nodes.values()} == {
        "op", "agent", "gate", "fork", "join",
    }
    assert mode.is_scored() is False, "creating is judged by the package, not by a number"


@pytest.mark.usefixtures("configured_model_home")
def test_a_brief_alone_names_the_package(tmp_path):
    """"Make me a thing that counts teapots" is a complete request.

    The name is how the result is found later, so it has to exist -- but refusing to
    start over a missing name, when the brief already says what is wanted, is the
    wrong thing to be strict about. The brief's own words become the name.
    """
    from refactory_dsh import create_ops
    from refactory_dsh.nn import RunContext

    ctx = RunContext(
        tmp_path,
        knobs={"brief": "count the teapots in a tray", "single_shot": 1},
        facts={},
        task={},
    )
    assert create_ops.prepare(ctx)["name"] == "count_the_teapots"


# prepare() checks the model credential, here a placeholder in the test's own home (dm-257).
@pytest.mark.usefixtures("configured_model_home")
def test_prepare_reads_the_knobs_a_run_on_dsh_carries(tmp_path):
    """The walker passes name/brief in the task; DSH has no task, so they are knobs."""
    from refactory_dsh import create_ops
    from refactory_dsh.nn import RunContext

    ctx = RunContext(
        tmp_path,
        knobs={"name": "knob_pack", "brief": "from the knobs", "single_shot": 1},
        facts={},
        task={},
    )
    published = create_ops.prepare(ctx)
    assert published["name"] == "knob_pack"
    assert published["brief"] == "from the knobs"


# prepare() checks the model credential, here a placeholder in the test's own home (dm-257).
@pytest.mark.usefixtures("configured_model_home")
def test_prepare_reads_the_mode_to_revise_from_the_knobs(tmp_path):
    """`--mode edit`'s subject travels as a knob, because a DSH run has no task."""
    from refactory_dsh import create_ops
    from refactory_dsh.nn import RunContext

    ctx = RunContext(
        tmp_path,
        knobs={"name": "revised", "brief": "fewer steps", "revision_of": "counting_pack/fixed_step"},
        facts={},
        task={},
    )
    assert create_ops.prepare(ctx)["revision_of"] == "counting_pack/fixed_step"


def test_prepare_refuses_a_run_with_nothing_to_build(tmp_path):
    from refactory_dsh import create_ops
    from refactory_dsh.nn import RunContext

    with pytest.raises(ValueError, match="empty or whitespace-only"):
        create_ops.prepare(RunContext(tmp_path, knobs={}, facts={}, task={}))


def test_a_good_answer_creates_registers_and_smoke_scores(tmp_path):
    model = FakeModel(create_answers(NAME, good_files(NAME)))
    result = create_module.create(
        _config(name=NAME, brief="count to a target", workdir=tmp_path / "run"),
        client=model,
    )
    assert result.package == NAME
    assert result.mode == f"{NAME}/counter"
    assert result.smoke_score and result.smoke_score > 0
    assert f"{NAME}/counter" in registry.render_catalogue(project_for_nodes())
    assert (result.path / "mode.py").exists()
    assert result.path.resolve().is_relative_to(
        registry.workspace_root(project_for_nodes()).resolve()
    ), "a generated package must not be written into the source tree"


def test_the_created_mode_runs_and_scores(tmp_path):
    model = FakeModel(create_answers(NAME, good_files(NAME)))
    create_module.create(
        _config(name=NAME, brief="count", workdir=tmp_path / "run"), client=model
    )
    _package, mode_class = registry.resolve(project_for_nodes(), f"{NAME}/counter")
    workdir = tmp_path / "smoke"
    result = mode_class().evaluate(workdir)
    assert result.exit_ok, result.error
    assert result.score == 3.0
    assert result.facts["value"] == 3


def test_a_broken_package_is_refused_and_then_regenerated(tmp_path):
    broken = {
        "__init__.py": "PACKAGE = object()\n",
        "ops.py": "def nothing():\n    return None\n",
        "mode.py": "X = 1\n",
    }
    model = FakeModel(create_script(NAME, [render(broken), render(good_files(NAME))]))
    result = create_module.create(
        _config(name=NAME, brief="count", attempts=3, workdir=tmp_path / "run"),
        client=model,
    )
    assert result.smoke_score and result.smoke_score > 0
    # The last agent call is overwatch now, so the retry is the last *emit* prompt.
    # The retry is a self-check fix-up: the short fix prompt (C51, `fix_tier`).
    from refactory_dsh.fix_tier import FIX_MARK
    emit_prompts = [prompt for prompt in model.prompts
                    if "Write the package" in prompt or FIX_MARK in prompt]
    retry_prompt = emit_prompts[-1]
    assert len(emit_prompts) == 2, "the run must have retried the emit once"
    assert "## What to fix" in retry_prompt
    assert "PACKAGE" in retry_prompt, (
        "the retry must say what was wrong; the AST check reports the manifest"
    )


def test_a_package_that_never_works_fails_loudly(tmp_path):
    """A package that never passes the package check is delivered as a draft (not installed):
    the build loop sends it back within its bounds, then delivers the best attempt with
    known issues.  The person's project is untouched."""
    broken = {"__init__.py": "PACKAGE = object()\n"}
    retouched = [render({"__init__.py": f"PACKAGE = object()  # try {n}\n"}) for n in range(12)]
    model = FakeModel([*create_script(NAME, [])[:3], render(broken), *retouched])
    result = create_module.create(
        _config(name=NAME, brief="count", attempts=2, workdir=tmp_path / "run"),
        client=model,
    )
    assert not result.exit_ok
    assert result.outcome == "draft"
    assert str(result.facts.get("install_result")) == "delivered-draft"
    assert not (registry.workspace_root(project_for_nodes()) / NAME).exists()
    from refactory_dsh.fix_tier import FIX_MARK
    prompts = [p for p in model.prompts if "Write the package" in p or FIX_MARK in p]
    assert len(prompts) > 1 and "PACKAGE" in prompts[1]


def test_the_gate_refuses_a_mode_with_no_signal(tmp_path):
    """A mode with no score() and no knobs is not a deliverable."""
    hollow = dict(good_files(NAME))
    hollow["mode.py"] = (
        "from refactory_dsh import nn\n"
        "OPS = 'refactory_packages.created_pkg.ops'\n\n"
        "class Counter(nn.Mode):\n"
        "    name = 'counter'\n"
        "    def build(self):\n"
        "        graph = nn.Graph()\n"
        "        graph.add(nn.Node('finish', 'op', call=OPS + ':finish',"
        " writes=('best.json',), produces=('best',)))\n"
        "        return graph\n"
    )
    model = FakeModel(create_script(NAME, [render(hollow), render(hollow), render(good_files(NAME))]))
    result = create_module.create(
        _config(name=NAME, brief="count", attempts=3, workdir=tmp_path / "run"),
        client=model,
    )
    assert result.smoke_score and result.smoke_score > 0
    combined = "\n".join(model.prompts)
    assert "score()" in combined, "the retry must say the mode produces no signal"
    assert "knobs" in combined, "the retry must say there is nothing to optimize"


def test_extends_hands_the_model_the_reference_source(tmp_path):
    model = FakeModel(create_answers(NAME, good_files(NAME)))
    create_module.create(
        _config(
            name=NAME, brief="count", extends="circle_packing/adaptive",
            workdir=tmp_path / "run",
        ),
        client=model,
    )
    combined = "\n".join(model.prompts)
    assert "The reference package `circle_packing`" in combined and "`reference.md`" in combined
    assert "greedy_pack" in (tmp_path / "run" / "reference.md").read_text()


# ── the phases create-v2 had and this did not ──────────────────────────────
def _tmpdir() -> Path:
    import tempfile

    return Path(tempfile.mkdtemp(prefix="create-phase-"))


def test_the_survey_names_what_already_exists():
    """It makes "does this already exist?" a question the system can answer."""
    from refactory_dsh.run import run_node

    from refactory_dsh.lowering import DECLARATIONS

    workdir = _tmpdir()
    # The runner enforces the declarations it is given, and outside a graph the
    # caller supplies them.
    (workdir / DECLARATIONS).parent.mkdir(parents=True, exist_ok=True)
    (workdir / DECLARATIONS).write_text(json.dumps({
        "survey": {"reads": [], "writes": [], "produces": ["survey", "existing"]}
    }))
    facts = run_node("refactory_dsh.create_ops:survey", workdir=workdir, node_id="survey")
    assert "circle_packing/adaptive" in facts["survey"]
    assert "annealing_pack/anneal" in facts["survey"]
    assert "circle_packing" in facts["existing"]


def test_the_strategy_prompt_carries_the_survey_and_the_schema():
    model = FakeModel(create_answers(NAME, good_files(NAME)))
    create_module.create(
        _config(name=NAME, brief="count", workdir=_tmpdir()), client=model
    )
    strategy_prompt = model.prompts[2]
    assert "What already exists" in strategy_prompt
    assert "circle_packing/adaptive" in strategy_prompt
    assert '"considered"' in strategy_prompt, "the schema must be in the prompt"
    assert "evaluator" in strategy_prompt, "a gate declares an evaluator, not a call"


def test_the_design_prompt_carries_the_chosen_approach():
    model = FakeModel(create_answers(NAME, good_files(NAME)))
    create_module.create(
        _config(name=NAME, brief="count", workdir=_tmpdir()), client=model
    )
    design_prompt = model.prompts[3]
    assert "## The approach" in design_prompt
    assert "strategy.json" in design_prompt


def _coherent() -> dict:
    return json.loads(strategy_answer(NAME))


def _review(strategy: dict) -> list[str]:
    from refactory_dsh.create_ops import _review as review

    return review(json.dumps(strategy))


def test_a_coherent_design_passes_review():
    assert _review(_coherent()) == []


def test_review_insists_on_a_real_choice():
    strategy = _coherent()
    strategy["considered"] = [{"approach": "the only one", "why_not": ""}]
    assert any("at least two" in p for p in _review(strategy))


def test_review_requires_each_explanatory_field():
    for field in ("chosen", "why", "score"):
        strategy = _coherent()
        strategy[field] = ""
        assert any(field in p for p in _review(strategy)), field


def test_review_refuses_a_closest_existing_that_is_not_installed():
    strategy = _coherent()
    strategy["closest_existing"] = "nowhere/mode"
    assert any("not an installed mode" in p for p in _review(strategy))


def test_review_accepts_none_as_an_answer_about_what_is_closest():
    strategy = _coherent()
    strategy["closest_existing"] = "none"
    assert _review(strategy) == []


def test_review_refuses_a_design_with_no_knobs():
    strategy = _coherent()
    strategy["knobs"] = []
    assert any("no knobs" in p for p in _review(strategy))


def test_review_refuses_a_declared_graph_that_does_not_hold_together():
    """The same validator the loop uses, applied before any code exists."""
    strategy = _coherent()
    strategy["nodes"].append({"id": "orphan", "kind": "op", "call": "x:y",
                              "reads": [], "writes": [], "produces": [], "knobs": []})
    problems = _review(strategy)
    assert any("V2" in p or "not reachable" in p for p in problems), problems


def test_review_refuses_a_gate_that_is_not_a_gate():
    strategy = _coherent()
    for node in strategy["nodes"]:
        if node["id"] == "check":
            node.pop("evaluator")
            node["call"] = "x:y"
    assert any("evaluator" in p for p in _review(strategy))


def test_review_refuses_an_answer_that_is_not_json():
    from refactory_dsh.create_ops import _review as review

    assert review("prose, with no object at all")[0].startswith(
        "the strategy answer is not a JSON object"
    )


def test_the_gate_reloops_once_then_the_person_decides_with_its_reasons(tmp_path):
    """A design that never holds together is sent back once, then goes to the person's
    gate with its reasons on the card; the review never stops the run (C34)."""
    bad = _coherent()
    bad["considered"] = []
    model = FakeModel([RESEARCH_ANSWER, json.dumps(bad), json.dumps(bad), json.dumps(bad),
                       DESIGN_ANSWER, render(good_files(NAME))])
    result = create_module.create(
        CreateConfig(name=NAME, brief="count", single_shot=True, workdir=tmp_path / "run"),
        client=model,
    )
    assert result.gate_stop == "gate_strategy", result.error
    facts = json.loads((tmp_path / "run" / "facts.json").read_text())
    assert facts["strategy_review_status"].startswith("Strategy review: FAIL, 1 unresolved\n"
                                                      "- only 0 approach was considered")


@pytest.mark.parametrize("attempts, writes", [(None, 1), (1, 2)])
def test_a_design_without_changes_goes_to_the_gate_with_fail(tmp_path, attempts, writes):
    """Design's design review, which advises (C42): a design missing ## Changes goes to the
    person with the gap on the card; raising ``design_review_attempts`` restores a rewrite."""
    from refactory_dsh.nn.executor import RunContext, render as render_notes

    no_changes = DESIGN_ANSWER.split("## Changes")[0] + "## Tests\n\n- run it\n"
    model = FakeModel([RESEARCH_ANSWER, strategy_answer(NAME),
                       *[no_changes] * writes])
    knobs = [] if attempts is None else [f"design_review_attempts={attempts}"]
    result = create_module.create(
        CreateConfig(name=NAME, brief="count", single_shot=True, workdir=tmp_path / "run",
                     knobs=knobs), client=model)
    assert result.gate_stop == "gate_strategy", result.error
    designs = _step_prompts(model.prompts, "design")
    assert len(designs) == writes
    if writes == 2:
        assert "missing the section the build needs" in designs[1]
    ctx = RunContext(tmp_path / "run")
    ctx.facts = json.loads((tmp_path / "run" / "facts.json").read_text())
    question = render_notes(CreateMode().build().nodes["gate_strategy"].notes, ctx)
    assert "| Design review | gaps |" in question, question
    assert "missing the section the build needs" in question, question
    knob = CreateMode.declare()["design_review_attempts"]
    assert (knob.default, knob.hi) == (0, 2)


# ── a generated package is never loaded in this process ────────────────────
#
# Issue #23: create-mode writes Python, and deciding whether it is usable means
# loading it — which means executing model-written code. The rule is that the
# *driver* never does. These hold it, because the failure is silent: an import
# that succeeds looks exactly like a package that was never imported.


def _valid_package(name: str) -> dict[str, str]:
    """A minimal package that passes every check, so a failure is about loading."""
    ops = f"refactory_packages.{name}.ops"
    return {
        "__init__.py": (
            "from refactory_dsh.nn import Package\n"
            "from .mode import Counter\n\n"
            f"PACKAGE = Package(name={name!r}, modes=(Counter,), ops=({ops!r},))\n"
            "INPUTS = ()\n"
        ),
        "ops.py": (
            "def start(ctx):\n"
            "    ctx.write_json('state.json', {'value': 0})\n"
            "    return {'value': 0}\n\n"
            "def finish(ctx):\n"
            "    ctx.write_json('best.json', {'best': ctx.knob('target', 3)})\n"
            "    return {'best': ctx.knob('target', 3)}\n"
        ),
        "mode.py": (
            "from refactory_dsh import nn\n"
            f"OPS = {ops!r}\n\n"
            "class Counter(nn.Mode):\n"
            "    name = 'counter'\n"
            "    @classmethod\n"
            "    def declare(cls):\n"
            "        return {'target': nn.Knob(3, 'int', lo=1, hi=9)}\n"
            "    def build(self):\n"
            "        g = nn.Graph()\n"
            "        g.add(nn.Node('start', 'op', call=OPS + ':start',"
            " writes=('state.json',), produces=('value',), knobs=('target',)))\n"
            "        g.add(nn.Node('finish', 'op', call=OPS + ':finish',"
            " writes=('best.json',), produces=('best',)))\n"
            "        g.connect('start', 'finish')\n"
            "        return g\n"
            "    metrics = {'best': nn.Metric('the value the finish step reports', 'maximize')}\n"
            "    def score(self, run):\n"
            "        return float(run.facts['best'])\n"
        ),
        "README.md": (
            "# Overview\nA counter mode for testing.\n"
            f"# Usage\nRun `refactory run {name}/counter`.\n"
            "# Output\nProduces a best.json with the target value.\n"
            "# Limitations\nTest-only; not for production.\n"
        ),
    }


def _stage(tmp_path: Path, name: str, files: dict[str, str]) -> None:
    from refactory_dsh import registry

    root = registry.workspace_root(tmp_path) / name
    root.mkdir(parents=True, exist_ok=True)
    for filename, body in files.items():
        (root / filename).write_text(body)
    registry.install_workspace(tmp_path)


def _record_package_imports(monkeypatch, name: str) -> list[str]:
    """Every import of this package, from anywhere in this process."""
    import importlib
    from refactory_dsh import registry

    module_name = f"{registry.ROOT_PACKAGE}.{name}"
    imported: list[str] = []
    real = importlib.import_module

    def recording(target: str, *args, **kwargs):
        if target == module_name or target.startswith(module_name + "."):
            imported.append(target)
        return real(target, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", recording)
    return imported


def test_check_package_never_imports_the_package_it_checks(tmp_path, monkeypatch):
    """The whole point of #23: the check must not run model code in the driver."""
    _stage(tmp_path, "spied_pkg", _valid_package("spied_pkg"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("REFACTORY_PROJECT")  # the working directory is the project
    imported = _record_package_imports(monkeypatch, "spied_pkg")
    problems = create_ops.check_package("spied_pkg")
    assert problems == [], problems
    assert imported == [], (
        f"check_package imported the generated package in this process: {imported}"
    )


def test_reading_a_package_manifest_does_not_import_it(tmp_path, monkeypatch):
    """`register` and `smoke` need the mode ids, not the module in this process."""
    _stage(tmp_path, "manifest_pkg", _valid_package("manifest_pkg"))
    imported = _record_package_imports(monkeypatch, "manifest_pkg")
    described = sandbox.describe_package("manifest_pkg", project=tmp_path)
    assert described.ok, described.stderr
    assert described.payload["ids"], "the manifest names no mode"
    assert imported == [], f"describe_package imported it here: {imported}"


def test_a_creation_asked_for_a_data_node_is_checked_for_one():
    """`--data-node` was prompt text; the gate now checks what it asked for.

    A run asked for a mode that iterates data could emit one that never iterates and
    validate cleanly, so the run looked successful and the mode did nothing the brief
    asked for.
    """
    import shutil as _shutil

    from refactory_dsh import registry
    from refactory_dsh.create_ops import check_package
    from tests_support import good_files

    root = registry.workspace_root(project_for_nodes()) / "checked_pkg"
    _shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    for filename, body in good_files("checked_pkg").items():
        (root / filename).write_text(body)
    try:
        registry.install_workspace(Path.cwd())
        assert check_package("checked_pkg") == [], "the fixture package should be clean"
        problems = check_package("checked_pkg", requires_data_node=True)
        assert any("DataNode" in problem for problem in problems), (
            f"a data-node creation was not told its mode does not iterate: {problems}"
        )
        bound = check_package("checked_pkg", requires_task_ref="probe:Task")
        assert any("probe:Task" in problem for problem in bound), (
            f"a Task-bound creation was not told its mode is unbound: {bound}"
        )
    finally:
        _shutil.rmtree(root, ignore_errors=True)


def test_task_bound_data_node_without_item_scores_is_blocked(tmp_path, monkeypatch):
    """A Task-bound data node must declare item_scores in produces."""
    files = good_data_files("no_scores_pkg", TASK)
    files["mode.py"] = files["mode.py"].replace(
        'produces=("item_scores",)', 'produces=()')
    _stage(tmp_path, "no_scores_pkg", files)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("REFACTORY_PROJECT", raising=False)
    problems = create_ops.check_package(
        "no_scores_pkg", requires_task_refs=(TASK,))
    assert any("item_scores" in p and "produces" in p for p in problems), (
        f"a Task-bound data node without item_scores was not blocked: {problems}"
    )


def test_task_bound_data_node_with_item_scores_passes(tmp_path, monkeypatch):
    """A Task-bound data node declaring item_scores passes the check."""
    files = good_data_files("scores_pkg", TASK)
    _stage(tmp_path, "scores_pkg", files)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("REFACTORY_PROJECT", raising=False)
    problems = create_ops.check_package(
        "scores_pkg", requires_task_refs=(TASK,))
    assert not any("item_scores" in p for p in problems), (
        f"a Task-bound data node with item_scores was wrongly blocked: {problems}"
    )


def test_evaluate_on_dsh_exit_zero_no_facts_message(tmp_path, monkeypatch):
    """Exit 0 with no facts says 'recorded no results', not 'dsh run failed'."""
    from unittest.mock import patch

    from refactory_dsh.dsh_runtime import DshRun, evaluate_on_dsh

    run = tmp_path / "run"
    run.mkdir()

    class _Mode:
        __module__ = "refactory_dsh.test_mode"
        name = "test"
        def score(self, result):
            return 0.0
        def graph(self):
            return None

    ended = DshRun(facts={}, workdir=run, returncode=0,
                   stdout="", stderr="", duration_s=1.0)
    with patch("refactory_dsh.dsh_runtime.run_on_dsh", return_value=ended):
        result = evaluate_on_dsh(_Mode(), {}, workdir=run)
    assert not result.exit_ok
    assert "recorded no results" in result.error
    assert "item_scores" in result.error
    assert "dsh run failed" not in result.error


# ── a harness is for a class of work ───────────────────────────────────────
#
# A Task names a class of work, and naming one is the data-node directive: the
# produced package binds a `data` node to that Task, and the executor runs its
# subgraph once per item. The single-shot harness is the special case, and it has
# to be asked for by name.


def test_naming_only_a_task_yields_a_data_node_harness_bound_to_it(tmp_path):
    """A Task alone is the data-node directive: no second flag is asked for."""
    model = FakeModel(create_answers(NAME, good_data_files(NAME, TASK)))
    run_dir = tmp_path / "run"
    result = create_module.create(
        _config(name=NAME, brief="process every item a Task lists", task_ref=TASK,
                workdir=run_dir),
        client=model,
    )
    assert result.package == NAME
    # The Task's own verdicts, on the sample a smoke runs: at most `smoke_items` items of
    # the train part. CountingTask's two items split into alpha (train) and beta
    # (holdout), so the smoke runs alpha alone, which the Task scores 1.0.
    assert result.smoke_score == 1.0
    # The self-check's smoke runs it once: the check beside the reviews, on the same
    # commit, stands on that smoke.
    passes = sorted(path.name for path in run_dir.glob("smoke/*/passes/*/*") if path.is_dir())
    assert passes == ["alpha_0"], passes

    problems = create_ops.check_package(
        NAME, requires_data_node=True, requires_task_ref=TASK
    )
    assert problems == [], problems

    _package, mode_class = registry.resolve(project_for_nodes(), f"{NAME}/chore")
    bound = [
        node for node in mode_class().build().nodes.values()
        if node.kind == "data" and node.task_ref == TASK
    ]
    assert bound, "naming a Task did not bind a data node to it"
    assert bound[0].subgraph_entry and bound[0].subgraph_exit

    recorded = json.loads((run_dir / "create.json").read_text())
    assert recorded["task_ref"] == TASK, "the run's own facts must name the Task"
    assert "once per item" in recorded["class_of_work"]
    assert recorded["data_node"] == "yes"
    assert create_ops.baked_item_problems(result.path) == [], (
        "the harness must take its items from the Task at run time, not from the "
        "items the authoring run seeded"
    )


def test_a_harness_that_bakes_its_items_in_is_refused(tmp_path, monkeypatch):
    """`inline_items` is read before the Task, so it closes the harness's input port.

    A package whose items are baked in is the hardcoded-sample failure one level up:
    it runs the items the authoring run seeded and never the ones the class of work
    supplies.
    """
    _stage(tmp_path, NAME, baked_data_files(NAME, TASK))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("REFACTORY_PROJECT")  # the working directory is the project
    problems = create_ops.check_package(NAME)
    assert any("inline_items" in problem for problem in problems), problems
    assert any("run time" in problem for problem in problems)


def test_a_data_node_that_names_no_source_is_refused(tmp_path, monkeypatch):
    """A data node with no Task and no source iterates nothing, so it is not a harness."""
    _stage(tmp_path, NAME, unfed_data_files(NAME))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("REFACTORY_PROJECT")  # the working directory is the project
    problems = create_ops.check_package(NAME)
    assert any("no way to be fed at run time" in problem for problem in problems), problems


def test_prepare_refuses_a_creation_that_names_no_task_and_is_not_single(tmp_path):
    """The refusal is before the first model call: `prepare` is the first node."""
    from refactory_dsh import create_ops
    from refactory_dsh.nn import RunContext

    ctx = RunContext(
        tmp_path, knobs={"name": "nowhere_pack", "brief": "count"}, facts={}, task={}
    )
    with pytest.raises(ValueError, match="--single") as raised:
        create_ops.prepare(ctx)
    assert "--task" in str(raised.value)
    assert "--single" in str(raised.value)


# prepare() checks the model credential, here a placeholder in the test's own home (dm-257).
@pytest.mark.usefixtures("configured_model_home")
def test_an_edit_is_not_a_creation_and_needs_no_directive(tmp_path):
    """`edit` walks the same graph with a mode to revise, which is not a creation."""
    from refactory_dsh import create_ops
    from refactory_dsh.nn import RunContext

    ctx = RunContext(tmp_path, knobs={"name": "revised", "brief": "fewer steps"}, facts={})
    ctx.task = {"name": "revised", "brief": "fewer steps", "mode": "counting_pack/fixed_step"}
    facts = create_ops.prepare(ctx)
    assert facts["revision_of"] == "counting_pack/fixed_step"


@pytest.mark.parametrize("bad_name", ["UpperCase", "has spaces", "123abc"])
def test_prepare_refuses_an_invalid_package_name(tmp_path, bad_name):
    """An invalid name is rejected at the first node, before research.

    Mutation check: removing the check_name call in prepare() must make this fail;
    without it, the name reaches downstream code (Package.__post_init__) and raises
    PackageError rather than the ValueError with the suggestion this test expects.
    """
    from refactory_dsh import create_ops
    from refactory_dsh.nn import RunContext

    ctx = RunContext(
        tmp_path, knobs={"name": bad_name, "brief": "count", "single_shot": 1},
        facts={}, task={},
    )
    with pytest.raises(ValueError, match="not valid") as exc_info:
        create_ops.prepare(ctx)
    assert "try" in str(exc_info.value), "must suggest a valid alternative"


def test_neither_a_task_nor_single_is_refused_before_any_model_call(tmp_path):
    """The default is the class of work; silence is refused, not quietly defaulted."""
    model = FakeModel(create_answers(NAME, good_files(NAME)))
    with pytest.raises(CreateError, match="--single") as raised:
        create_module.create(
            CreateConfig(
                name=NAME, brief="count", workdir=tmp_path / "run",
                verdicts={"gate_strategy": "proceed"},
            ),
            client=model,
        )
    message = str(raised.value)
    assert "--task" in message and "--single" in message
    assert model.prompts == [], "the refusal must happen before any model call"


def test_single_still_produces_the_single_shot_package(tmp_path):
    """`--single` is the old product, asked for by name: no Task, no data node."""
    model = FakeModel(create_answers(NAME, good_files(NAME)))
    result = create_module.create(
        _config(name=NAME, brief="count", workdir=tmp_path / "run"), client=model
    )
    assert result.smoke_score and result.smoke_score > 0
    assert create_ops.check_package(NAME) == []
    _package, mode_class = registry.resolve(project_for_nodes(), f"{NAME}/counter")
    assert not [n for n in mode_class().build().nodes.values() if n.kind == "data"]


def test_the_command_line_carries_single_and_task(monkeypatch, capsys):
    """The two shell spellings reach the config, and one of them is required."""
    seen: list[CreateConfig] = []

    class Result:
        def describe(self) -> dict:
            return {}

    monkeypatch.setattr("refactory_dsh.model.DshModelClient", lambda **kwargs: None)
    monkeypatch.setattr(
        create_module, "create",
        lambda config, client=None, **kwargs: (seen.append(config), Result())[1],
    )
    assert create_module.main(["--name", "one_pack", "--brief", "count", "--single"]) == 0
    assert seen[0].single_shot is True and seen[0].task_ref == ""
    assert create_module.main(
        ["--name", "one_pack", "--brief", "count", "--task", TASK]
    ) == 0
    assert seen[1].task_ref == TASK
    capsys.readouterr()


def test_the_command_line_refuses_a_creation_with_neither(monkeypatch, capsys):
    """Without `--task` or `--single`, the shell command exits with the reason."""
    monkeypatch.setattr("refactory_dsh.model.DshModelClient", lambda **kwargs: None)
    assert create_module.main(["--name", "nowhere_pack", "--brief", "count"]) == 2
    reported = capsys.readouterr().err
    assert "--task" in reported and "--single" in reported


def test_walker_refuses_an_invalid_package_name(monkeypatch, capsys):
    """An uppercase name is rejected by the walker main before any model call."""
    monkeypatch.setattr("refactory_dsh.model.DshModelClient", lambda **kwargs: None)
    with pytest.raises(SystemExit, match="2"):
        create_module.main(["--name", "Bad_Name", "--brief", "count", "--single"])
    reported = capsys.readouterr().err
    assert "not valid" in reported
    assert "bad_name" in reported


# ── the path convention (#65) ──────────────────────────────────────────────
#
# An emit answer is written relative to the package's own root, and a model that
# reads "relative path" as relative to the checkout writes
# `refactory/refactory_packages/<name>/mode.py`. Joined onto the package root that
# nested the package inside itself, and the run then failed with "__init__.py is
# missing" four directories away from the mistake — with the guard passing, because
# the nested path really is inside the root.


def test_the_missing_manifest_reason_names_the_root_and_what_is_there(tmp_path):
    """The retry prompt has to say something the model can act on.

    "…is missing; a package needs one" is true and useless when the mistake is a
    path four directories long.
    """
    from refactory_dsh import sandbox

    nested = tmp_path / "pkg" / "refactory" / "refactory_packages" / "pkg"
    nested.mkdir(parents=True)
    (nested / "mode.py").write_text("X = 1\n")
    message = sandbox.missing_init(tmp_path / "pkg")
    assert str(tmp_path / "pkg") in message
    assert "refactory" in message, "the message must say what the root holds instead"
    assert "relative to the package root" in message


def test_each_package_gets_its_own_run_directory(monkeypatch, capsys):
    """Two creations must not share one workdir (#64).

    `--workdir` defaulted to the fixed `.factory/create`, so a second run wrote its
    `brief.json`, research and strategy documents over the first one's — and a
    cancelled run's leftovers were what the next run read.
    """
    seen: list[Path] = []

    class Result:
        def describe(self) -> dict:
            return {}

    monkeypatch.setattr("refactory_dsh.model.DshModelClient", lambda **kwargs: None)
    monkeypatch.setattr(
        create_module, "create",
        lambda config, client=None, **kwargs: (seen.append(Path(config.workdir)), Result())[1],
    )
    for name in ("one_pack", "two_pack"):
        assert create_module.main(["--name", name, "--brief", "count"]) == 0
    assert seen[0] != seen[1], "two packages shared one run directory"
    assert seen[0].parts[-2:] == ("create", "one_pack")
    assert seen[1].parts[-2:] == ("create", "two_pack")
    capsys.readouterr()


# ── the research stage (#63) ───────────────────────────────────────────────
#
# The stage that grounds the design in facts produced nothing, twice, in independent
# runs: `research/` was empty and `research-plan.json` held a prose status message
# about subagents "running in the background". `writes=("research-plan.json",)` is
# satisfied by any bytes, so nothing noticed.


def _research_ctx(workdir: Path, plan: str) -> object:
    from refactory_dsh.nn import RunContext

    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "research-plan.json").write_text(plan)
    ctx = RunContext(workdir, knobs={}, facts={}, task={})
    ctx._declared = ("research/", "research-review.txt")
    ctx._declared_facts = ("findings_recorded",)
    return ctx


def _gate_research(ctx):
    """Create's research gate, as its graph calls it: design's (C36-2)."""
    from refactory_dsh.nn.resolve import resolve

    node = CreateMode().build().nodes["gate_research"]
    assert node.evaluator == "refactory_dsh.design_ops:gate_design_research"
    return resolve(node.evaluator)(ctx)


def test_the_research_gate_re_asks_once_for_prose_in_the_plan(tmp_path):
    ctx = _research_ctx(tmp_path, "research: the subagents are running in the background")
    verdict = _gate_research(ctx)
    assert verdict == "reloop"
    assert "running in the background" in verdict.reason
    review = (tmp_path / "research-review.txt").read_text()
    assert "not a JSON array" in review
    assert "running in the background" in review, (
        "the retry must be shown what it wrote, or it writes the same thing again"
    )
    assert "running in the background" in ctx.facts["research_review"]


def test_a_plan_whose_findings_were_never_written_proceeds_with_them_on_the_card(tmp_path):
    plan = json.dumps([
        {"focus": "one", "slug": "one", "finding": "answered"},
        {"focus": "two", "slug": "two", "finding": "answered"},
        {"focus": "three", "slug": "three", "finding": "answered"}])
    ctx = _research_ctx(tmp_path, plan)
    # Without `record_findings` the gate still proceeds, the gap listed as advice.
    assert _gate_research(ctx) == "proceed"
    assert "research/one.md is missing or empty" in ctx.facts["research_advisory"]
    create_ops.record_findings(ctx)
    assert _gate_research(ctx) == "proceed"
    assert ctx.facts["research_advisory"] == ""
    assert (tmp_path / "research/one.md").read_text().strip().endswith("answered")


def test_a_finding_a_subagent_already_wrote_is_left_alone(tmp_path):
    plan = json.dumps([
        {"focus": "one", "slug": "one", "finding": "the short version"}])
    ctx = _research_ctx(tmp_path, plan)
    (tmp_path / "research").mkdir()
    (tmp_path / "research/one.md").write_text("the long form a subagent wrote\n")
    produced = create_ops.record_findings(ctx)
    assert produced["findings_recorded"] == []
    assert "long form" in (tmp_path / "research/one.md").read_text()


def test_a_plan_that_stops_being_a_plan_proceeds_to_the_gate_with_it_listed(tmp_path):
    """C36-2: create's research gate raised after its attempts, and the driver restarted
    it. Design's re-asks once, then proceeds with the problem on the person's card."""
    ctx = _research_ctx(tmp_path, "still prose")
    assert _gate_research(ctx) == "reloop"
    assert _gate_research(ctx) == "proceed"
    assert "not a JSON array" in ctx.facts["research_advisory"]


def test_research_problems_reach_the_strategy_card_and_never_stop_the_run(tmp_path):
    """C36-2: a research plan the old gate refused (one direction, not three to five)
    proceeds to the person's gate, with the problem on create's card as a ``research:``
    advisory, the way design's card shows its research gate's. No ValueError."""
    from refactory_dsh.nn.executor import RunContext, render as render_notes

    one = json.dumps(json.loads(RESEARCH_ANSWER)[:1])
    model = FakeModel([one, strategy_answer(NAME)])
    result = create_module.create(
        CreateConfig(name=NAME, brief="count", single_shot=True, workdir=tmp_path / "run"),
        client=model,
    )
    assert result.gate_stop == "gate_strategy", result.error
    assert len([p for p in model.prompts if "You are the research director" in p]) == 1
    ctx = RunContext(tmp_path / "run")
    ctx.facts = json.loads((tmp_path / "run" / "facts.json").read_text())
    question = render_notes(CreateMode().build().nodes["gate_strategy"].notes, ctx)
    assert "| Notes |" in question


def test_the_removed_research_attempts_knob_is_refused_by_name(tmp_path):
    """C36-2: `research_attempts` went with create's own research gate."""
    assert "research_attempts" not in CreateMode.declare()
    model = FakeModel([])
    with pytest.raises(CreateError, match="no knob 'research_attempts'"):
        create_module.create(_config(name=NAME, brief="count", workdir=tmp_path / "run",
                                     knobs=["research_attempts=3"]), client=model)
    assert model.prompts == []


def test_creates_research_shape_has_no_scoped_rule():
    """Create never sizes a change, so its research prompt promises no scoped rule."""
    prompt = CreateMode().build().nodes["research_director"].prompt_template
    assert "scoped" not in prompt and "Usually three to five directions" in prompt


#: Create's front agents, by the node each step is, to count how often each was asked.
FRONT_STEPS = {"research": "research_director",
               "synthesize": "synthesize_strategy",
               "design": "design",
               "classify": "classify_reloop"}


def _step_prompts(prompts: list[str], step: str) -> list[str]:
    return prompts_of(prompts, CreateMode().build(), FRONT_STEPS[step])


def _front_steps(prompts: list[str]) -> dict[str, int]:
    return {step: len(_step_prompts(prompts, step)) for step in FRONT_STEPS}


def _reloop_at_the_gate(tmp_path, scope: str, note: str, answers: list[str]):
    """A create run stops at its gate, the person sends it back with *note*, the
    classifier says *scope*, and the run resumes on *answers* to the gate again."""
    from refactory_dsh.steering import Ledger

    run = tmp_path / "run"
    first = FakeModel([RESEARCH_ANSWER, strategy_answer(NAME),
                       DESIGN_ANSWER])
    stopped = create_module.create(
        CreateConfig(name=NAME, brief="count", single_shot=True, workdir=run), client=first)
    assert stopped.gate_stop == "gate_strategy", stopped.error
    ledger = Ledger(run)
    ledger.verdict("gate_strategy", "reloop")
    ledger.note("correction", note)
    second = FakeModel([json.dumps({"scope": scope, "reason": "test"}), *answers])
    again = CreateMode.resume(run, model=second)
    assert again.gate_stop == "gate_strategy", (again.error, again.gate_stop)
    return second, again


def test_an_approach_send_back_plans_again_without_the_perspectives(tmp_path):
    """C36-8: a send-back about the approach re-runs synthesize_strategy only; the
    research is not fanned out again."""
    second, again = _reloop_at_the_gate(
        tmp_path, "approach", "RELOOP-NOTE: use a single counting node",
        [strategy_answer(NAME), DESIGN_ANSWER])
    assert _front_steps(second.prompts) == {"research": 0,
                                            "synthesize": 1, "design": 1, "classify": 1}
    [synthesize] = _step_prompts(second.prompts, "synthesize")
    # The person's words, from the ledger, in the prompt's own section, as design's.
    assert "## Approval gate feedback\nRELOOP-NOTE: use a single counting node" in synthesize


def test_a_send_back_asking_for_new_research_redoes_the_research(tmp_path):
    """C36-8: only a request for something to be learned re-runs research, then the
    perspectives, then the plan."""
    second, again = _reloop_at_the_gate(
        tmp_path, "research", "RELOOP-NOTE: read the annealing package first",
        [RESEARCH_ANSWER, strategy_answer(NAME), DESIGN_ANSWER])
    assert _front_steps(second.prompts) == {"research": 1,
                                            "synthesize": 1, "design": 1, "classify": 1}


def test_the_gate_send_back_router_defaults_to_the_approach(tmp_path):
    """Design's router with create's scopes: a document send-back gets design's revise-only
    instruction; anything unclear plans the approach again."""
    from refactory_dsh.design_ops import DOCUMENT_REVISION
    from refactory_dsh.nn import RunContext

    ctx = RunContext(tmp_path, knobs={}, facts={}, task={})
    for answer, scope in (('{"scope": "research", "reason": "r"}', "research"),
                          ('{"scope": "document", "reason": "d"}', "document"),
                          ('{"scope": "wording", "reason": "w"}', "approach"),
                          ("not json", "approach")):
        ctx.write_text("reloop-scope.json", answer)
        assert create_ops.scope_strategy_reloop(ctx) == scope
        assert ctx.facts["gate_revision_instruction"] == (
            DOCUMENT_REVISION if scope == "document" else "")
    graph = CreateMode().build()
    routes = {(e.source, e.condition): e.target for e in graph.edges}
    assert routes[("gate_strategy", "reloop")] == "classify_reloop"
    # Through the front end's switches (C49, TEMPORARY), whose `proceed` is today's path.
    assert routes[("scope_reloop", "document")] == "route_redesign"
    assert routes[("route_redesign", "proceed")] == "design"
    assert routes[("scope_reloop", "approach")] == "route_plan"
    assert routes[("route_plan", "proceed")] == "synthesize_strategy"
    assert routes[("scope_reloop", "research")] == "prepare_research"


# ── C36-3: the person approves design.md, after design's checks ────────────


def test_the_gate_comes_after_the_design_and_its_checks():
    from refactory_dsh.build_loop import ENTRY

    graph = CreateMode().build()
    routes = {(e.source, e.condition): e.target for e in graph.edges}
    # Through the front end's switches (C49, TEMPORARY), whose `proceed` is today's path.
    assert routes[("review", "proceed")] == "route_design"
    assert routes[("route_design", "proceed")] == "design"
    assert routes[("design", None)] == "check_design_claims"
    assert routes[("check_design_claims", None)] == "gate_design_review"
    assert routes[("gate_design_review", "reloop")] == "route_redesign"
    assert routes[("route_redesign", "proceed")] == "design"
    assert routes[("gate_design_review", "proceed")] == "gate_strategy"
    assert routes[("gate_strategy", "proceed")] == ENTRY
    assert graph.nodes["gate_design_review"].evaluator == (
        "refactory_dsh.create_ops:gate_package_design_review")
    assert "design.md" in graph.nodes["gate_strategy"].reads


def test_the_card_shows_the_designs_summary_both_reviews_and_the_advisories(tmp_path):
    from refactory_dsh.nn.executor import RunContext, render as render_notes

    one = json.dumps(json.loads(RESEARCH_ANSWER)[:1])
    model = FakeModel([one, strategy_answer(NAME), DESIGN_ANSWER])
    result = create_module.create(
        CreateConfig(name=NAME, brief="count", single_shot=True, workdir=tmp_path / "run"),
        client=model)
    assert result.gate_stop == "gate_strategy", result.error
    ctx = RunContext(tmp_path / "run")
    ctx.facts = json.loads((tmp_path / "run" / "facts.json").read_text())
    question = render_notes(CreateMode().build().nodes["gate_strategy"].notes, ctx)
    assert "counts up to a target" in question, question
    assert "| Design review | passed | nothing blocks the build |" in question
    assert "design-spec.md in the run folder" in question
    assert "Your approval. Nothing is built until you answer." in question
    assert "pitfalls check skipped" in ctx.facts["pitfall_coverage"]


def test_the_design_rewrite_cap_holds_when_the_knob_bound_is_bypassed(tmp_path):
    """The owner's rule in code: create's design is rewritten at most twice, even for a
    ``design_review_attempts`` its knob bound would refuse."""
    from refactory_dsh.nn import RunContext

    ctx = RunContext(tmp_path, knobs={"design_review_attempts": 5}, facts={}, task={})
    ctx.write_json("brief.json", {"name": NAME, "brief": "count"})
    ctx.write_text("design.md", DESIGN_ANSWER.split("## Changes")[0])
    verdicts = [create_ops.gate_package_design_review(ctx) for _ in range(4)]
    assert verdicts == ["reloop", "reloop", "proceed", "proceed"]
    assert ctx.facts["design_review_rewrites"] == create_ops.STRATEGY_SENDBACKS_CAP == 2
    assert ctx.facts["design_review_status"].startswith("Design review: FAIL, 1 unresolved")


def test_an_edit_checks_its_designs_claims_and_a_new_package_skips_with_a_reason(tmp_path):
    from refactory_dsh.nn import RunContext
    from refactory_dsh.nn.executor import render as render_notes
    from refactory_dsh.nn.executor import RunContext as RenderContext

    graph = CreateMode().build()
    assert graph.nodes["check_design_claims"].call == "refactory_dsh.create_ops:check_package_claims"
    claim = "- `count()` at `ops.py:1`: `def count(target):`\n"
    (tmp_path / "ops.py").write_text("def count(target):\n    return target\n")
    ctx = RunContext(tmp_path, knobs={}, facts={"source": str(tmp_path)}, task={})
    ctx.write_text("design.md", DESIGN_ANSWER + claim + "- `gone()` at `missing.py:3`: `x`\n")
    skipped = create_ops.check_package_claims(ctx)
    assert skipped["claims_check"] == {"skipped": create_ops.CLAIMS_SKIPPED}
    assert create_ops.CLAIMS_SKIPPED in skipped["claims_check_feedback"]
    ctx.facts["revision_of"] = "looped_pkg/counter"
    checked = create_ops.check_package_claims(ctx)
    assert len(checked["claims_check"]["unverified"]) == 1
    assert "missing.py" in checked["claims_check"]["unverified"][0]
    # An edit's design writer is told the form the check reads; a new package's is not.
    prompt = graph.nodes["design"].prompt_template
    shown = RenderContext(tmp_path)
    shown.facts = {"revision_of": "looped_pkg/counter"}
    assert "subject-at-citation-quote" in render_notes(prompt, shown)
    shown.facts = {"revision_of": ""}
    assert "subject-at-citation-quote" not in render_notes(prompt, shown)


def test_a_document_send_back_revises_only_the_design(tmp_path):
    from refactory_dsh.design_ops import DOCUMENT_REVISION

    second, again = _reloop_at_the_gate(
        tmp_path, "document", "RELOOP-NOTE: name the score in the summary", [DESIGN_ANSWER])
    assert _front_steps(second.prompts) == {"research": 0,
                                            "synthesize": 0, "design": 1, "classify": 1}
    [design] = _step_prompts(second.prompts, "design")
    assert "RELOOP-NOTE" in design and DOCUMENT_REVISION in design
    # The design review clears the send-back's instruction for the next pass.
    assert again.facts["gate_revision_instruction"] == ""


# ── C46: a wiring-only strategy problem is repaired, not re-synthesized ─────────

def _review_ctx(tmp_path, raw: str):
    from refactory_dsh.nn import RunContext

    ctx = RunContext(tmp_path, knobs={}, facts={"name": NAME, "requires_input": ""}, task={})
    ctx.write_json("brief.json", {"name": NAME, "brief": "fix the bug", "requires_input": []})
    ctx.write_text("strategy.json", raw)
    return ctx


@pytest.mark.parametrize("run", sorted(c46_cases.FEEDBACK))
def test_the_benchs_wiring_gaps_need_no_redo(tmp_path, run):
    """The four strategies V15 sent back for a whole 5-8 minute synthesis (create bench,
    2026-11-30). No node of them provably produces the fact (`brief`, the worktree's
    `emit_scope`, `source_context`, `repo_manifest`: the package's own prepare would have
    to), so each goes to one small repair, given the run's own V15 message and create's
    hint, and its wiring-only answer passes with the change on the card."""
    ctx = _review_ctx(tmp_path, c46_cases.strategy(run))
    assert create_ops.review_design(ctx) == "repair"
    brief = ctx.facts["strategy_repair"]
    assert c46_cases.FEEDBACK[run] in brief
    for fact in c46_cases.FIX[run]:
        assert (f"{{{{{fact}}}}} for `{'verifier' if run in ('c1_m3', 'c1_m4') else 'emit'}`: "
                f"nothing produces it; the start node `prepare` should produce it") in brief
    assert "design_attempts_used" not in ctx.facts
    # What the repair answers: the same strategy, prepare producing the facts.
    ctx.write_text("strategy.json", c46_cases.strategy(run, fixed=True))
    assert create_ops.review_design(ctx) == "proceed"
    assert ctx.facts["strategy_review_status"].startswith("Strategy review: PASS")
    assert ctx.facts["strategy_review_advisory"].splitlines()[0] == (
        f"- wiring: repaired: {', '.join(c46_cases.FIX[run])} added to `prepare`'s produces")
    assert "design_attempts_used" not in ctx.facts


def test_a_repair_that_changes_more_than_the_wiring_is_set_aside(tmp_path):
    """C46 review: a "repair" that also changed the approach, added a knob and rewrote a
    prompt is refused in code; the strategy it was given is sent back instead."""
    given = c46_cases.strategy("d2_m3")
    ctx = _review_ctx(tmp_path, given)
    assert create_ops.review_design(ctx) == "repair"
    answer = json.loads(c46_cases.strategy("d2_m3", fixed=True))
    answer["chosen"], answer["why"] = "two", "it is better"
    answer["knobs"].append({"name": "extra", "kind": "int", "default": 1})
    answer["nodes"][1]["prompt_template"] = "Do something else. {{defect_report}}"
    ctx.write_text("strategy.json", json.dumps(answer))
    verdict = create_ops.review_design(ctx)
    assert verdict == "reloop" and "V15 [emit]: needs {{repo_manifest}}" in verdict.reason
    assert ctx.read_text("strategy.json") == given
    assert "a repair that changed more than the wiring was set aside" in \
        ctx.facts["strategy_review_advisory"] + ctx.facts["design_review"]


@pytest.mark.parametrize("before, after, verdict", [
    ({"nodes": [{"id": "a", "produces": []}], "chosen": "x"},
     {"nodes": [{"id": "a", "produces": ["f"]}], "chosen": "x"}, (True, "f added to `a`'s produces")),
    ({"nodes": [{"id": "a", "reads": []}]}, {"nodes": [{"id": "a", "reads": ["r.txt"]}]},
     (True, "r.txt added to `a`'s reads")),
    ({"nodes": [{"id": "a"}], "chosen": "x"}, {"nodes": [{"id": "a"}], "chosen": "y"}, (False, "")),
    ({"nodes": [{"id": "a", "writes": []}]}, {"nodes": [{"id": "a", "writes": ["w"]}]},
     (False, "")),
    ({"nodes": [{"id": "a"}]}, {"nodes": [{"id": "a"}, {"id": "b"}]}, (False, "")),
    ({"nodes": [{"id": "a"}], "edges": []}, {"nodes": [{"id": "a"}], "edges": [{"source": "a"}]},
     (False, ""))])
def test_a_repair_may_change_only_the_wiring(before, after, verdict):
    assert create_ops.repair_changes(json.dumps(before), json.dumps(after)) == verdict
    assert create_ops.repair_changes("not json", json.dumps(after)) == (False, "")


def test_a_platform_ops_output_is_declared_on_the_node_that_calls_it(tmp_path):
    """The verifier names `{{change}}`; the strategy's materialise node calls repo_change's
    materialise, whose own declaration produces it (read from the platform's graphs), but
    the strategy left it out: declared there in code, with no model call."""
    payload = json.loads(c46_cases.strategy("c1_m3", fixed=True))
    materialise = next(n for n in payload["nodes"] if n["id"] == "materialise")
    materialise["produces"].remove("change")
    assert "change" in create_ops.platform_producers()["refactory_dsh.repo_change:materialise"]
    ctx = _review_ctx(tmp_path, json.dumps(payload))
    assert create_ops.review_design(ctx) == "proceed"
    assert ctx.facts["strategy_review_advisory"].splitlines()[0] == (
        "- wiring: {{change}} declared on `materialise`, which calls "
        "refactory_dsh.repo_change:materialise, whose declaration produces it")


def test_what_code_declares_holds_across_the_repair(tmp_path):
    """A strategy with a platform op's output left out (declared in code) and a real gap
    (repaired): the card names both once the repaired strategy passes."""
    payload = json.loads(c46_cases.strategy("c1_m3"))
    next(n for n in payload["nodes"] if n["id"] == "materialise")["produces"].remove("change")
    ctx = _review_ctx(tmp_path, json.dumps(payload))
    assert create_ops.review_design(ctx) == "repair"
    given = json.loads(ctx.read_text(create_ops.REPAIR_INPUT))
    given["nodes"][0]["produces"].append("brief")
    ctx.write_text("strategy.json", json.dumps(given))
    assert create_ops.review_design(ctx) == "proceed"
    assert ctx.facts["strategy_review_advisory"].splitlines()[0] == (
        "- wiring: {{change}} declared on `materialise`, which calls "
        "refactory_dsh.repo_change:materialise, whose declaration produces it; "
        "repaired: brief added to `prepare`'s produces")


def test_the_declared_fact_is_there_when_the_agent_renders_on_both_runtimes(tmp_path,
                                                                           monkeypatch):
    """The fact code declares on a platform op's node is the op's real output: the walker
    renders it into the agent's prompt, and the spine's node runner writes it to the
    facts its prompts are filled from."""
    from refactory_dsh import nn
    from refactory_dsh.lowering import DECLARATIONS
    from refactory_dsh.run import run_node

    from refactory_dsh.create_ops import SURVEY_FILE

    strategy = {"nodes": [
        {"id": "survey", "kind": "op", "call": "refactory_dsh.create_ops:survey",
         "writes": ["survey.json", SURVEY_FILE], "produces": ["existing"]},
        {"id": "explain", "kind": "agent", "prompt_template": "Pick one. {{survey}}",
         "writes": ["choice.md"], "produces": ["choice"]}],
        "edges": [{"source": "survey", "target": "explain"}], "start": "survey", "knobs": []}
    raw, notes = create_ops.auto_declare(json.dumps(strategy))
    assert notes and "survey" in json.loads(raw)["nodes"][0]["produces"]
    state = json.loads(raw)
    graph = nn.Graph.from_state({"start": "survey", "nodes": {n["id"]: n for n in state["nodes"]},
                                 "edges": state["edges"]})

    class Declared(nn.Mode):
        name = "declared"

        def build(self):
            return graph

    model = FakeModel(["the first"])
    run = Declared().run(tmp_path / "walker", model=model)
    assert run.exit_ok, run.error
    [prompt] = [p for p in model.prompts if "Pick one." in p]
    assert "Existing packages" in prompt and "{{survey}}" not in prompt
    spine = tmp_path / "spine"
    (spine / DECLARATIONS).parent.mkdir(parents=True, exist_ok=True)
    (spine / DECLARATIONS).write_text(json.dumps({"survey": {
        "reads": [], "writes": ["survey.json", SURVEY_FILE], "produces": state["nodes"][0]["produces"]}}))
    facts = run_node("refactory_dsh.create_ops:survey", workdir=spine, node_id="survey")
    assert facts["survey"].startswith("Existing packages")


def test_a_mixed_wiring_list_is_not_repaired():
    assert create_ops._repairable(["V15 [a]: needs {{x}}", "V6 [b]: reads 'y', which no node"])
    assert not create_ops._repairable(["V15 [a]: needs {{x}}",
                                       "the declared graph does not build: z"])
    assert not create_ops._repairable(["the strategy could not be reviewed: KeyError"])
    assert not create_ops._repairable([])


def _d1_shaped(default: object, *, required: bool = True, kind: str = "str") -> str:
    """d1_rc3_1209_2344's first strategy in small (create bench, 2026-12-09): a V15 gap and
    an input knob declared with ``default: null``. As written that spec is not a valid knob
    (`nn.Knob` coerces the default), so the validator never sees it declared and says V7
    for each node reading it."""
    payload = json.loads(c46_cases.strategy("d2_m3"))
    payload["knobs"] = [{"name": "bug_report", "kind": kind, "default": default,
                         "required": required, "frozen": True, "description": "the report"}]
    return json.dumps(payload)


def _wiring(payload: dict) -> list[str]:
    return create_ops._review_parts(json.dumps(payload))[1]


def test_only_problems_a_wiring_change_fixes_are_repaired():
    """A repair may change only `WIRING_FIELDS`: a V-rule another field fixes (a knob, an
    edge, a no-tools agent's writes, an op's required_reads) is not sent to one, as it
    cannot succeed. The V15 forms are the validator's own words, read from real strategies."""
    v7 = _wiring(json.loads(_d1_shaped(None, required=False)))
    assert any(p.startswith("V7 [prepare]: consumes undeclared knob 'bug_report'") for p in v7)
    assert not create_ops._repairable(v7)
    unconsumed = json.loads(c46_cases.strategy("d2_m3", fixed=True))
    unconsumed["knobs"].append({"name": "spare", "kind": "int", "default": 1})
    assert _wiring(unconsumed) == ["V7 [spare]: knob is declared but no node consumes it, so "
                                   "moving it cannot change the run"]
    assert not create_ops._repairable(_wiring(unconsumed))
    writes = json.loads(c46_cases.strategy("d2_m3", fixed=True))
    writes["nodes"][1].update(tool_policy="none", writes=["a.txt", "b.txt"])
    assert any("declares tool_policy" in p for p in _wiring(writes))
    assert not create_ops._repairable(_wiring(writes))
    required = json.loads(c46_cases.strategy("d2_m3", fixed=True))
    required["nodes"][2].update(reads=["later.txt"], required_reads=["later.txt"])
    required["nodes"][3]["writes"] = ["later.txt"]
    assert any("as required_reads" in p for p in _wiring(required))
    assert not create_ops._repairable([p for p in _wiring(required) if p.startswith("V15")])
    assert not create_ops._repairable(["V15 [a]: needs {{x}}", "V3 [b]: y"])
    # What a change to produces or reads fixes still goes to the repair.
    assert create_ops._repairable(_wiring(json.loads(c46_cases.strategy("d2_m3"))))


def test_a_required_knob_with_no_default_gets_the_contracts_placeholder(tmp_path):
    """d1_rc3_1209_2344: three required input knobs declared ``default: null`` cost a
    repair that could not fix them (11.6 min) and a second synthesis (14.0 min). A required
    knob's default is the placeholder ``""`` (`nn.knob.check_required_knobs`,
    `package_contract`), so review gives it that in code: no knob problem and no V7 are
    left, only the V15 gap, which goes to the small repair; the card says what changed."""
    ctx = _review_ctx(tmp_path, _d1_shaped(None))
    assert create_ops.review_design(ctx) == "repair"
    assert "V7" not in ctx.facts["strategy_repair"]
    assert "V15 [emit]" in ctx.facts["strategy_repair"]
    review = (tmp_path / "strategy-review.txt").read_text()
    assert "V7" not in review and "is not valid" not in review
    [knob] = json.loads(ctx.read_text("strategy.json"))["knobs"]
    assert knob["default"] == "" and knob["required"] is True
    # The repair's wiring-only answer passes, and the card names the placeholder.
    ctx.write_text("strategy.json", c46_cases.strategy("d2_m3", fixed=True).replace(
        '"default": "", "description": "report"',
        '"default": "", "required": true, "frozen": true, "description": "the report"'))
    assert create_ops.review_design(ctx) == "proceed"
    assert "design_attempts_used" not in ctx.facts
    assert ("required knob `bug_report` had no default; given the contract's placeholder "
            '""') in ctx.facts["strategy_review_advisory"]


@pytest.mark.parametrize("required, kind", [(False, "str"), (True, "code")])
def test_a_null_default_the_contract_has_no_placeholder_for_still_fails(tmp_path, required,
                                                                         kind):
    """Not required, or a kind with no placeholder (a required ``code`` knob): the null
    stays, V7 reports it, and the review goes straight to the send-back, since the repair
    may not change a knob (d1's first route paid for one that could not)."""
    ctx = _review_ctx(tmp_path, _d1_shaped(None, required=required, kind=kind))
    assert create_ops.review_design(ctx) == "reloop"
    assert "strategy_repairs_used" not in ctx.facts
    assert ctx.facts["design_attempts_used"] == 1
    review = ctx.facts["design_review"]
    assert "V7 [prepare]: consumes undeclared knob 'bug_report'" in review
    assert "knob 'bug_report' is not valid: expected a string, got None" in review
    assert json.loads(ctx.read_text("strategy.json"))["knobs"][0]["default"] is None


def test_only_a_required_null_default_is_filled():
    raw = json.dumps({"knobs": [
        {"name": "a", "kind": "str", "default": None, "required": True},
        {"name": "b", "kind": "str", "default": None},
        {"name": "c", "kind": "str", "default": "x", "required": True},
        {"name": "d", "kind": "code", "default": None, "required": True},
        {"name": "e", "kind": "str", "required": True}]})
    out, notes = create_ops.fill_required_placeholders(raw)
    assert [k.get("default", "absent") for k in json.loads(out)["knobs"]] == \
        ["", None, "x", None, ""]
    assert len(notes) == 2
    assert create_ops.fill_required_placeholders(json.dumps({"knobs": []})) == (
        json.dumps({"knobs": []}), [])
    assert create_ops.fill_required_placeholders("a plan in prose") == ("a plan in prose", [])


@pytest.mark.parametrize("required, verdict", [(False, "reloop"), (True, "repair")])
def test_the_spines_node_runner_routes_the_review_the_same_way(tmp_path, required, verdict):
    """The routing and the placeholder are the review gate's own code, which both runtimes
    call: through the spine's node runner (`run.run_node`), as through the walker above."""
    from refactory_dsh.lowering import DECLARATIONS
    from refactory_dsh.run import run_node

    review = CreateMode().build().nodes["review"]
    (tmp_path / DECLARATIONS).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / DECLARATIONS).write_text(json.dumps({"review": {
        "reads": list(review.reads), "writes": list(review.writes),
        "produces": list(review.produces)}}))
    _review_ctx(tmp_path, _d1_shaped(None, required=required))
    assert str(run_node("refactory_dsh.create_ops:review_design", workdir=tmp_path,
                        node_id="review")) == verdict
    facts = json.loads((tmp_path / "facts.json").read_text())
    assert facts.get("strategy_repairs_used", 0) == (verdict == "repair")
    assert json.loads((tmp_path / "strategy.json").read_text())["knobs"][0]["default"] == (
        "" if required else None)


def test_the_review_holds_a_required_knob_to_the_contracts_placeholder():
    """A required knob's default is a placeholder string, not null (`nn.Knob` coerces its
    default; `check_required_knobs` refuses it blank at run start): the placeholder the
    review fills is the one `nn.Knob` accepts, and null is refused."""
    from refactory_dsh import nn
    from refactory_dsh.nn.knob import KnobError

    with pytest.raises(KnobError, match="expected a string, got None"):
        nn.Knob(None, "str", required=True)
    for kind, placeholder in create_ops.REQUIRED_PLACEHOLDERS.items():
        assert nn.Knob(placeholder, kind, required=True).default == placeholder
    form, wiring = create_ops._review_parts(_d1_shaped(""))
    assert not [p for p in form if "bug_report" in p]
    assert not [p for p in wiring if p.startswith("V7")]


def test_a_raised_form_send_back_is_not_preempted_by_a_repair(tmp_path):
    """With ``design_attempts`` raised, a strategy with a form problem and a V15 gap goes
    back for a whole synthesis, as the owner asked; the repair is for wiring alone."""
    payload = json.loads(c46_cases.strategy("d2_m3"))
    payload["considered"] = [{"approach": "one"}]
    ctx = _review_ctx(tmp_path, json.dumps(payload))
    ctx.knobs["design_attempts"] = 1
    assert create_ops.review_design(ctx) == "reloop"


def test_no_declaration_is_tried_without_a_v15_gap(tmp_path, monkeypatch):
    def unexpected(raw):
        raise AssertionError("auto_declare ran without a V15 gap")

    monkeypatch.setattr(create_ops, "auto_declare", unexpected)
    payload = json.loads(c46_cases.strategy("d2_m3", fixed=True))
    payload["considered"] = [{"approach": "one"}]
    ctx = _review_ctx(tmp_path, json.dumps(payload))
    assert create_ops.review_design(ctx) == "proceed"


def test_a_repair_that_fails_falls_back_to_the_send_back_within_the_cap(tmp_path):
    ctx = _review_ctx(tmp_path, c46_cases.strategy("d2_m3"))
    assert create_ops.review_design(ctx) == "repair"
    # The repair answered the strategy unchanged: the send-back, counted.
    assert create_ops.review_design(ctx) == "reloop"
    assert ctx.facts["design_attempts_used"] == 1
    # Out of send-backs (one binding by default), the synthesis's next strategy, still
    # broken, goes on with FAIL on the card: no repair either, so never a third loop.
    assert create_ops.review_design(ctx) == "proceed"
    assert ctx.facts["strategy_review_status"].startswith("Strategy review: FAIL, 1 unresolved")
    assert ctx.facts["strategy_repairs_used"] == 1


def test_a_strategy_that_is_not_json_is_sent_back_not_repaired(tmp_path):
    ctx = _review_ctx(tmp_path, "a plan in prose")
    assert create_ops.review_design(ctx) == "reloop"


@pytest.mark.parametrize("run", ["c1_m3", "d2_m3"])
def test_a_wiring_gap_costs_no_second_synthesis(tmp_path, run):
    """On the walker: the synthesis runs once, one small repair, then the design."""
    model = FakeModel([RESEARCH_ANSWER, c46_cases.strategy(run),
                       c46_cases.strategy(run, fixed=True), DESIGN_ANSWER])
    result = create_module.create(
        CreateConfig(name=NAME, brief="count", single_shot=True, workdir=tmp_path / "run"),
        client=model)
    assert result.gate_stop == "gate_strategy", result.error
    asked = [p for p in model.prompts if "fails the graph validator's wiring checks" in p]
    assert len(asked) == 1
    assert _front_steps(model.prompts)["synthesize"] == 1
    facts = json.loads((tmp_path / "run" / "facts.json").read_text())
    assert facts["strategy_review_status"].startswith("Strategy review: PASS")
    assert c46_cases.FIX[run][0] in json.loads(facts["strategy"])["nodes"][0]["produces"]


def test_the_strategy_prompt_states_the_wiring_rule_in_one_line():
    prompt = CreateMode().build().nodes["synthesize_strategy"].prompt_template
    assert "- Every fact an agent's prompt fills in must be in an earlier node's " \
           "`produces`.\n" in prompt
    # Said without a `{{…}}` slot, which the prompt would itself have to be given (V15).
    from refactory_dsh.nn.validate import validate_state
    mode = CreateMode()
    assert validate_state(mode.state_dict(), invariants=mode.invariants()) == []


def test_the_research_prompt_states_the_shape_and_the_retry(tmp_path):
    """The model has to be told the array it owes, and what was wrong last time."""
    prompt = CreateMode().build().nodes["research_director"].prompt_template
    assert "research-plan.json" in prompt
    assert '"slug"' in prompt and '"finding"' in prompt
    assert "{{research_review}}" in prompt


def test_a_created_packages_artifacts_stay_in_the_run_directory(tmp_path):
    """Every agent node's completion runs in the run directory, not the checkout.

    The model client spawns an agent with tools; run from the checkout, the reviews it
    writes land in the repository, the run's own `reviews/` stays empty, and the QA
    gate reads nothing. The walker tells the client where the node lives.
    """
    model = FakeModel(create_answers(NAME, good_files(NAME)))
    workdir = tmp_path / "run"
    create_module.create(_config(name=NAME, brief="count", workdir=workdir), client=model)
    assert model.workdirs, "no completion was told where to run"
    assert all(Path(str(where)).resolve() == workdir.resolve() for where in model.workdirs), (
        f"a completion ran outside the run directory: {set(map(str, model.workdirs))}"
    )
    for artifact in ("reviews/code-review.md", "reviews/qa.md"):
        assert (workdir / artifact).exists(), f"{artifact} stayed out of the run directory"
        assert not (REPO_ROOT / artifact).exists(), (
            f"{artifact} was written into the checkout instead of the run directory"
        )


# ── the brief's inputs are checked (#67) ───────────────────────────────────
#
# `validate` proved a package was structurally a mode, not that it did what was
# asked. A mode whose whole subject was a Python package took no package at all — it
# built a fixture hardcoded in `ops.py` — and passed every check. The brief's inputs
# are now declarable, and the check is whether the mode has a *way to receive* each
# one: a knob named after it, or a read under that name.


def test_a_mode_that_cannot_receive_the_briefs_input_is_refused(tmp_path, monkeypatch):
    """The counter takes `target` and reads `state.json`, so it cannot take a package."""
    _stage(tmp_path, NAME, _valid_package(NAME))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("REFACTORY_PROJECT")  # the working directory is the project
    problems = create_ops.check_package(NAME, requires_input=("package",))
    assert any("no way to receive 'package'" in problem for problem in problems), problems
    assert any("declare a knob named after it" in problem for problem in problems)


def test_a_mode_that_takes_the_input_passes(tmp_path, monkeypatch):
    """A knob named after the input is the caller's handle on it."""
    files = _valid_package(NAME)
    files["mode.py"] = files["mode.py"].replace(
        "        return {'target': nn.Knob(3, 'int', lo=1, hi=9)}\n",
        "        return {'package_path': nn.Knob('', 'str'),\n"
        "                'target': nn.Knob(3, 'int', lo=1, hi=9)}\n",
    ).replace(
        "knobs=('target',)))",
        "knobs=('target', 'package_path')))",
    )
    # Read, as a knob must be (C59: a declared knob nothing reads is named).
    files["ops.py"] += "\n\ndef _input(ctx):\n    return ctx.knob('package_path', '')\n"
    _stage(tmp_path, NAME, files)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("REFACTORY_PROJECT")  # the working directory is the project
    assert create_ops.check_package(NAME, requires_input=("package",)) == []


def test_declared_inputs_refuses_a_name_too_short_to_check():
    assert create_ops.declared_inputs("package, source_tree") == ("package", "source_tree")
    assert create_ops.declared_inputs("") == ()
    with pytest.raises(ValueError, match="too short to check"):
        create_ops.declared_inputs("a")


# prepare() checks the model credential, here a placeholder in the test's own home (dm-257).
@pytest.mark.usefixtures("configured_model_home")
def test_the_design_and_emit_prompts_are_told_what_the_mode_must_take(tmp_path):
    """The rule reaches the two prompts that decide the interface and the code."""
    graph = CreateMode().build()
    for node_id in ("design", "emit"):
        prompt = graph.nodes[node_id].prompt_template
        assert "{{requires_input}}" in prompt, node_id
    from refactory_dsh.nn import RunContext

    ctx = RunContext(
        tmp_path,
        knobs={"name": NAME, "brief": "count", "requires_input": "package", "single_shot": 1},
        facts={},
        task={},
    )
    published = create_ops.prepare(ctx)
    assert "takes these as input (from --input): `package`" in published["requires_input"]
    assert "hardcodes a fixture" in published["requires_input"]


# ── the input path and the artifact are checked (#69) ──────────────────────
#
# `validate` and smoke ran the *default* knob path, so a revision whose new input
# path emitted a `.dist-info` holding only `RECORD` — not a wheel — scored 1.0 on the
# built-in fixture and was accepted. Nothing supplied the input the brief asked for,
# and nothing looked at what came out.


def test_a_wheel_that_is_not_a_wheel_is_refused(tmp_path):
    """A file that says it is a wheel has to be one: METADATA and WHEEL beside RECORD."""
    import zipfile

    root = tmp_path / "smoke"
    (root / "out").mkdir(parents=True)
    good = root / "out" / "good-1.0-py3-none-any.whl"
    with zipfile.ZipFile(good, "w") as archive:
        archive.writestr("good/__init__.py", "")
        for member in ("RECORD", "METADATA", "WHEEL"):
            archive.writestr(f"good-1.0.dist-info/{member}", "")
    assert create_ops.artifact_problems(root) == []

    bad = root / "out" / "bad-1.0-py3-none-any.whl"
    with zipfile.ZipFile(bad, "w") as archive:
        archive.writestr("bad/__init__.py", "")
        archive.writestr("bad-1.0.dist-info/RECORD", "")
    problems = create_ops.artifact_problems(root)
    assert len(problems) == 2, problems
    assert all("bad-1.0-py3-none-any.whl" in problem for problem in problems)
    assert any("METADATA" in problem for problem in problems)
    assert any("WHEEL" in problem for problem in problems)


def test_a_file_that_is_not_an_archive_at_all_is_refused(tmp_path):
    root = tmp_path / "smoke"
    root.mkdir()
    (root / "broken.whl").write_bytes(b"this is not a zip")
    problems = create_ops.artifact_problems(root)
    assert len(problems) == 1 and "not a readable archive" in problems[0]


def test_the_smoke_runs_the_knobs_a_sample_names(tmp_path, monkeypatch):
    """A sample is how the brief's inputs are exercised at all (#69)."""
    from refactory_dsh import sandbox as sandbox_module
    from refactory_dsh.nn import RunContext

    seen: dict[str, object] = {}

    def fake_smoke(identifier, workdir, *, project=None, model=False, knobs=None, **kwargs):
        seen["knobs"] = knobs
        return sandbox_module.SandboxResult(ok=True, payload={"score": 0.5, "iterations": 3})

    monkeypatch.setattr(sandbox_module, "smoke", fake_smoke)
    monkeypatch.setattr(sandbox_module, "describe_package", lambda name, **kwargs: (
        sandbox_module.SandboxResult(ok=True, payload={"ids": [f"{name}/counter"]})
    ))
    monkeypatch.setattr("refactory_dsh.create_ops._agent_nodes", lambda name: [])

    workdir = tmp_path / "smoke"
    workdir.mkdir()
    ctx = RunContext(workdir, knobs={}, facts={"name": NAME}, task={})
    ctx.knobs["sample_knobs"] = json.dumps(["target=7"])
    ctx._declared = ("smoke.json",)
    ctx._declared_facts = ("smoke_score", "smoke_ok")
    produced = create_ops.smoke(ctx)
    assert produced["smoke_score"] == 0.5
    assert seen["knobs"] == {"target": "7"}, "the smoke ran the default path instead"


def test_a_sample_must_be_name_value():
    with pytest.raises(ValueError, match="--sample takes NAME=VALUE"):
        create_ops._sample_knobs(["target"])


# ── what the hard run found in the pipeline ────────────────────────────────
#
# Two defects the sanity check surfaced, both in the pipeline rather than in the
# mode it produced. The overwatch pass refused to state PASS and named them.


def test_a_bolded_blocking_finding_is_not_invisible_to_the_qa_gate():
    """`**BLOCKING:** x` is a blocking finding, and `startswith` did not see it.

    A real run merged three reviews into a synthesis that said "0 blocking
    finding(s)" and let the gate say `proceed`, while the same body held four bolded
    blockers. The overwatch pass caught it; the counter the build loop's gates read
    (`blocking_findings`) should not have needed it to.
    """
    for marker in ("BLOCKING: the test is deleted", "**BLOCKING:** the test is deleted",
                   "- **BLOCKING** x", "  * BLOCKING: x"):
        found = create_ops.blocking_findings(f"# QA\n\n{marker}\n")
        assert len(found) == 1, f"{marker!r} counted as {found}"


def test_a_mode_that_raises_is_not_reported_as_a_measured_zero(monkeypatch, tmp_path):
    """The sandbox exiting 0 while the mode failed is "not measured", not "0.0"."""
    from refactory_dsh import sandbox as sandbox_module
    from refactory_dsh.nn import RunContext

    monkeypatch.setattr(
        sandbox_module, "describe_package",
        lambda name, **kwargs: sandbox_module.SandboxResult(ok=True, payload={"ids": [f"{name}/counter"]}),
    )
    monkeypatch.setattr("refactory_dsh.create_ops._agent_nodes", lambda name: ["draft"])
    monkeypatch.setattr(
        sandbox_module, "smoke",
        lambda *args, **kwargs: sandbox_module.SandboxResult(
            ok=True, payload={"exit_ok": False, "error": "the mode raised", "score": 0.0},
        ),
    )
    workdir = tmp_path / "smoke"
    workdir.mkdir()
    ctx = RunContext(workdir, knobs={}, facts={"name": NAME}, task={})
    ctx._declared = ("smoke.json",)
    ctx._declared_facts = ("smoke_score", "smoke_ok")
    with pytest.raises(ValueError, match="did not finish a run with a model") as raised:
        create_ops.smoke(ctx)
    # The builder's evidence (c1_g1: four rounds lost guessing from the error line alone):
    # the failure names the sample run's folder, which holds what each step wrote.
    # Mutation: dropping the folder from the message fails this.
    message = str(raised.value)
    assert "what each step wrote is in the run directory's smoke/" in message
    named = message.rsplit("the run directory's ", 1)[1].rstrip(")")
    assert (workdir / named).is_dir() and str(tmp_path) not in message, (
        "the folder is named relative to the run directory, never by its host path")


def test_smoke_refuses_empty_required_input(monkeypatch, tmp_path):
    """M1: smoke() calls _check_empty_required_inputs; removing the call must fail."""
    from refactory_dsh import sandbox as sandbox_module
    from refactory_dsh.nn import RunContext

    monkeypatch.setattr(
        sandbox_module, "describe_package",
        lambda name, **kwargs: sandbox_module.SandboxResult(
            ok=True, payload={"ids": [f"{name}/counter"]}),
    )
    monkeypatch.setattr(
        "refactory_dsh.empty_input.describe",
        lambda ident, proj, **kw: {
            "knobs": ["data_dir"], "values": {"data_dir": ""},
            "required": ["data_dir"], "writes": [],
        },
    )
    brief = {"requires_input": ["data_dir"]}
    (tmp_path / "brief.json").write_text(json.dumps(brief))
    ctx = RunContext(tmp_path, knobs={}, facts={"name": NAME}, task={})
    ctx._declared = ("smoke.json",)
    ctx._declared_facts = ("smoke_score", "smoke_ok")
    with pytest.raises(ValueError, match="required input knob 'data_dir' is empty"):
        create_ops.smoke(ctx)


def test_check_empty_required_inputs_uses_substring_matching(monkeypatch, tmp_path):
    """R2: requires_input names match knobs via substring, not exact name."""
    from refactory_dsh import sandbox as sandbox_module
    from refactory_dsh.nn import RunContext

    monkeypatch.setattr(
        sandbox_module, "describe_package",
        lambda name, **kwargs: sandbox_module.SandboxResult(
            ok=True, payload={"ids": [f"{name}/counter"]}),
    )
    monkeypatch.setattr(
        "refactory_dsh.empty_input.describe",
        lambda ident, proj, **kw: {
            "knobs": ["input_images"], "values": {"input_images": "/data/imgs"},
            "required": [], "writes": [],
        },
    )
    brief = {"requires_input": ["images"]}
    (tmp_path / "brief.json").write_text(json.dumps(brief))
    ctx = RunContext(tmp_path, knobs={}, facts={"name": NAME}, task={})
    ctx._declared = ("smoke.json",)
    ctx._declared_facts = ("smoke_score", "smoke_ok")
    create_ops._check_empty_required_inputs(f"{NAME}/counter", {}, ctx)


def test_check_empty_required_inputs_skips_file_reads(monkeypatch, tmp_path):
    """R2: requires_input that matches no knob (a file the mode reads) is skipped."""
    from refactory_dsh import sandbox as sandbox_module
    from refactory_dsh.nn import RunContext

    monkeypatch.setattr(
        sandbox_module, "describe_package",
        lambda name, **kwargs: sandbox_module.SandboxResult(
            ok=True, payload={"ids": [f"{name}/counter"]}),
    )
    monkeypatch.setattr(
        "refactory_dsh.empty_input.describe",
        lambda ident, proj, **kw: {
            "knobs": ["output_dir"], "values": {"output_dir": "/out"},
            "required": [], "writes": [],
        },
    )
    brief = {"requires_input": ["state.json"]}
    (tmp_path / "brief.json").write_text(json.dumps(brief))
    ctx = RunContext(tmp_path, knobs={}, facts={"name": NAME}, task={})
    ctx._declared = ("smoke.json",)
    ctx._declared_facts = ("smoke_score", "smoke_ok")
    create_ops._check_empty_required_inputs(f"{NAME}/counter", {}, ctx)


def test_a_review_that_reloops_the_build_says_why_into_the_rebuild():
    """A gate that sends the build back has to hand its reasons to the next attempt.

    The hard sanity run burned two full review rounds (~an hour) refusing the same
    findings, because the QA and overwatch gates wrote their reasons to a file for a
    reader and set no fact the emit prompt reads: the rebuild re-emitted the same design.
    """
    graph = CreateMode().build()
    prompt = graph.nodes["emit"].prompt_template
    assert "{{qa_gate}}" in prompt and "{{overwatch_review}}" in prompt
    assert "qa_gate" in graph.nodes["gate_judges"].produces
    assert "overwatch_review" in graph.nodes["gate_judges"].produces


def test_the_design_review_says_why_it_sends_work_back(tmp_path):
    """Its reloop carries the reason it wrote, for the CEO as for the retry."""
    from refactory_dsh.nn import RunContext

    ctx = RunContext(tmp_path, knobs={}, facts={"name": "no_such_package_here"}, task={})
    ctx.write_text("strategy.json", "a plan in prose, not JSON")
    verdict = create_ops.review_design(ctx)
    assert verdict == "reloop" and verdict.reason and verdict.reason == ctx.facts["design_review"]


# ── C1: a run started from inside another checkout leaves it, and refactory, alone ──
#
# On the walker, with the working directory in a different refactory checkout and the
# project stated: nothing under that checkout or `REPO_ROOT`'s package roots changes,
# and the package lands in the project. (The spine's own ops are driven through
# `python -m refactory_dsh.run` in `test_staging_isolation.py`, and its agent bridge in
# `test_target_guard_checkouts.py`.)

def _another_checkout(root: Path) -> Path:
    from tests_support import git, git_repo

    other = git_repo(root)
    (other / "refactory" / "refactory_packages" / "kept").mkdir(parents=True)
    (other / "refactory" / "refactory_packages" / "kept" / "__init__.py").write_text("# kept\n")
    (other / ".factory" / "packages").mkdir(parents=True)
    git(other, "add", ".")
    git(other, "commit", "-q", "-m", "a refactory checkout")
    return other


def _files(root: Path) -> dict[str, bytes]:
    import os

    found = {}
    for directory, names, contents in os.walk(root):
        names[:] = [n for n in names if n not in (".git", "__pycache__")]
        for name in contents:
            path = Path(directory) / name
            found[str(path.relative_to(root))] = path.read_bytes()
    return found


def test_walker_create_from_another_checkout_leaves_it_and_refactory_untouched(tmp_path, monkeypatch, _project):
    from refactory_dsh import target_guard

    other = _another_checkout(tmp_path / "other")
    monkeypatch.chdir(other)
    before, ours = _files(other), target_guard.package_entries(REPO_ROOT)
    name = "c1_walker_pkg"
    created = create_module.create(_config(name=name, brief="count to a target", workdir=tmp_path / "create"),
                                   client=FakeModel(create_answers(name, good_files(name))))
    assert created.package == name
    assert (_project / ".factory" / "packages" / name / "__init__.py").exists()
    assert _files(other) == before, "the checkout the run started in is not the project"
    assert target_guard.package_entries(REPO_ROOT) == ours, "refactory's own package roots are untouched"


def test_walker_edit_from_another_checkout_leaves_it_and_refactory_untouched(tmp_path, monkeypatch, _project):
    from refactory_dsh import edit as edit_module
    from refactory_dsh import target_guard
    from refactory_dsh.edit import EditConfig

    other = _another_checkout(tmp_path / "other")
    monkeypatch.chdir(other)
    before, ours = _files(other), target_guard.package_entries(REPO_ROOT)
    name = "c1_walker_edit"
    edit_module.edit(EditConfig(verdicts={"gate_strategy": "proceed"}, name=name, mode="circle_packing/adaptive",
                                brief="restart on a stall", workdir=tmp_path / "edit"),
                     client=FakeModel(create_answers(name, circle_revision_files(name))))
    assert (_project / ".factory" / "packages" / name / "__init__.py").exists()
    assert _files(other) == before, "the checkout the run started in is not the project"
    assert target_guard.package_entries(REPO_ROOT) == ours, "refactory's own package roots are untouched"


# ── smoke_failure: what a failed smoke means for the build ──────────────────

def _smoke_context(tmp_path, *, knobs=None, smoke_json=None, facts=None):
    """A RunContext for judging a failed smoke (`create_ops.smoke_failure`)."""
    from refactory_dsh import nn
    from refactory_dsh.steering import Ledger

    root = tmp_path / "artifact"
    root.mkdir(exist_ok=True)
    (root / "__init__.py").write_text("PACKAGE = None")
    ctx = nn.RunContext(tmp_path, facts={
        "brief": "test smoke",
        "artifact": str(root),
        "name": "test_pkg",
        "package_path": str(root),
        **(facts or {}),
    }, knobs=knobs or {}, enforce_writes=False)
    ctx.write_json("brief.json", {"brief": ctx.facts["brief"]})
    ctx.write_json("strategy.json", {"acceptance_criteria": ["it works"]})
    Ledger.seed(tmp_path, ctx.facts["brief"])
    if smoke_json is not None:
        ctx.write_json("smoke.json", smoke_json)
    return ctx


def _judged(ctx, failing_smoke):
    """``failing_smoke(ctx)``'s exception as the package check judges it
    (`package_check.check` calls `create_ops.smoke_failure`)."""
    try:
        failing_smoke(ctx)
    except Exception as exc:  # noqa: BLE001 - the judgement under test
        return create_ops.smoke_failure(ctx, exc)
    raise AssertionError("the smoke did not fail")


def test_an_uncertain_smoke_that_timed_out_halts(tmp_path):
    """An uncertain smoke with timeout_kind halts, with the limit in its reason."""
    smoke_receipt = {
        "status": "uncertain", "timeout_kind": "inactivity",
        "timed_out": True, "timeout_s": 3600,
        "item_limit": 3,
    }
    ctx = _smoke_context(tmp_path)

    def _fail_smoke(ctx_inner):
        # smoke() writes smoke.json before raising, as the real code does
        ctx_inner.write_json("smoke.json", smoke_receipt)
        raise ValueError("the new mode did not finish a run: dsh inactivity timeout")

    action, reason = _judged(ctx, _fail_smoke)
    assert action == "halt"
    assert "inactivity" in reason
    assert "code repair was not attempted" in reason
    assert "a sample of 3 items per task-bound data node" in reason


def test_an_uncertain_smoke_without_a_timeout_still_halts(tmp_path):
    """An uncertain smoke with no timeout_kind still halts."""
    smoke_receipt = {"status": "uncertain"}
    ctx = _smoke_context(tmp_path)

    def _fail_smoke(ctx_inner):
        ctx_inner.write_json("smoke.json", smoke_receipt)
        raise ValueError("the new mode did not finish a run: killed by signal")

    action, reason = _judged(ctx, _fail_smoke)
    assert action == "halt"
    assert "uncertain" in reason
    assert "code repair was not attempted" in reason


def test_a_code_failure_smoke_goes_to_repair(tmp_path):
    """A code_failure smoke goes back to the builder, not a halt."""
    smoke_receipt = {"status": "code_failure"}
    ctx = _smoke_context(tmp_path,
                               knobs={"attempts": "10", "check_attempts": "5"})

    def _fail_smoke(ctx_inner):
        ctx_inner.write_json("smoke.json", smoke_receipt)
        raise ValueError("smoke failed")

    action, detail = _judged(ctx, _fail_smoke)
    assert action == "repair" and "smoke failed" in detail


@pytest.mark.parametrize("timed_out", [True, False])
def test_a_revision_source_that_timed_out_halts(tmp_path, timed_out):
    """A revision's source smoke stopped before it finished is uncertain, as the new
    mode's own would be: the build halts with the source's stop in its reason. A source
    that ended on its own without finishing is still unavailable, and raises."""
    ctx = _smoke_context(tmp_path)
    revision = {"phase": "source-comparison", "revision_of": "src/mode", "before_score": None}
    if timed_out:
        revision.update(timed_out=True, timeout_kind="inactivity", timeout_s=60)

    def _fail_smoke(ctx_inner):
        ctx_inner.write_json("smoke.json", {"status": "pass", "ok": True})
        ctx_inner.write_json("revision.json", revision)
        problem = ("the run exceeded its time limit of 60s; partial artifacts remain"
                   if timed_out else "exit 1")
        raise ValueError(f"the revision source src/mode did not finish a run: {problem}")

    if not timed_out:
        with pytest.raises(ValueError, match="validation source_unavailable"):
            _judged(ctx, _fail_smoke)
        return
    action, reason = _judged(ctx, _fail_smoke)
    assert action == "halt"
    assert reason == ("the revision source's smoke timed out (inactivity, limit 60s); "
                             "code repair was not attempted")


def test_a_revision_and_its_source_are_smoked_on_the_same_sample(tmp_path, monkeypatch):
    """The before and after scores a revision is judged on come from the same items: the
    source's smoke is cut to the same `smoke_items` sample of the same split as the
    revision's."""
    from refactory_dsh import lowering
    from refactory_dsh.run import run_node
    from refactory_dsh.sandbox import SandboxResult
    from test_edit_design import _smoke_run

    seen: dict[str, tuple] = {}

    def stub(identifier, workdir_, *, smoke_items=0, holdout=None, parts_manifest=None, **kwargs):
        seen["source" if Path(workdir_).name == "smoke-source" else "revision"] = (
            smoke_items, holdout, json.loads(Path(parts_manifest).read_text()))
        return SandboxResult(ok=True, payload={"score": 1.0, "iterations": 2})

    parts = {"train": ["a"], "val": ["b"], "test": ["c"]}
    (tmp_path / "parts.json").write_text(json.dumps(parts))
    workdir = _smoke_run(tmp_path, monkeypatch, revision="circle_packing/adaptive", scores={})
    monkeypatch.setattr(sandbox, "smoke", stub)
    monkeypatch.setenv(lowering.KNOBS_ENV, json.dumps(
        {"smoke_items": 2, "holdout": 0, "parts_manifest": str(tmp_path / "parts.json")}))
    run_node("refactory_dsh.create_ops:smoke", workdir=workdir, node_id="smoke")
    assert seen == {"revision": (2, 0.0, parts), "source": (2, 0.0, parts)}


#: The LiveMath ids of the shipped fixture split (`tests/fixtures/livemath/split`):
#: train 202501:1-2, val 202503:1, test 202503:2-3.
_LIVEMATH_IDS = ("202501:1", "202501:2", "202503:1", "202503:2", "202503:3")


def _livemath_smoke(tmp_path, monkeypatch, knobs, *, node="smoke", extra=None, profile=None):
    """A create run whose package is a Task-bound mode over the LiveMath fixture ids,
    smoked through the real sandbox with ``knobs``. "MANIFEST" in a knob is LiveMath's
    fixture parts manifest (`build_parts_manifest`), in the project as ``parts.json``.
    ``extra`` files are written into the project, and ``profile`` (name, settings) is
    saved there as an optimize profile. Returns the run directory."""
    from refactory_dsh import lowering
    from refactory_dsh.run import run_node
    from refactory_packages.livemath.manifest import build_parts_manifest
    from test_edit_design import _smoke_run
    from test_sandbox import _SAMPLED, NAME, _stage

    real_smoke = sandbox.smoke
    files = dict(_SAMPLED)
    files["task.py"] = files["task.py"].replace(
        "[TaskInstance(id=f'item_{i:03d}', metadata={}) for i in reversed(range(177))]",
        f"[TaskInstance(id=i, metadata={{}}) for i in reversed({list(_LIVEMATH_IDS)!r})]")
    project = tmp_path / "project"
    package = _stage(project, files)
    built = build_parts_manifest(Path(__file__).parent / "fixtures" / "livemath" / "split",
                                 tmp_path / "built")
    (project / "parts.json").write_text(built.read_text())
    for name, body in (extra or {}).items():
        (project / name).write_text(body)
    if profile is not None:
        from refactory_dsh import profiles

        profiles.save(project, profile[0], {"settings": profile[1]})
    workdir = _smoke_run(tmp_path, monkeypatch, revision="", scores={})
    (workdir / "facts.json").write_text(json.dumps(
        {"name": NAME, "revision_of": "", "package_path": str(package)}))
    # The nodes' own declarations, as the runtime leaves them.
    lowering.write_declarations(smoke_state(), workdir)
    monkeypatch.setattr(sandbox, "smoke", real_smoke)
    monkeypatch.setattr(create_ops, "project_for_nodes", lambda: project)
    monkeypatch.setattr(create_ops, "_model_context", lambda ctx: {})
    knobs = {name: str(project / "parts.json") if value == "MANIFEST" else value
             for name, value in knobs.items()}
    monkeypatch.setenv(lowering.KNOBS_ENV, json.dumps({"smoke_items": 3, **knobs}))
    # A node command runs in its run directory, as on DSH: not in the project.
    monkeypatch.chdir(workdir)
    run_node(f"refactory_dsh.create_ops:{node}", workdir=workdir, node_id="smoke")
    return workdir


def _ran(workdir) -> list[str]:
    receipt = json.loads((workdir / "smoke.json").read_text())
    return sorted(json.loads(path.read_text())["id"]
                  for path in Path(receipt["workdir"]).glob("passes/data/*/span.json"))


@pytest.mark.parametrize(("knobs", "expected", "source"), [
    # LiveMath's own settings (`livemath/mode.py`): its parts manifest, holdout 0. A
    # fraction split of holdout 0 would sample 202503:1 too, which is val.
    ({"holdout": 0, "parts_manifest": "MANIFEST"}, ["202501:1", "202501:2"], "knobs"),
    # No manifest: the holdout fraction the mode's runs use, not the outer loop's default.
    ({"holdout": 0.6}, ["202501:1", "202501:2"], "knobs"),
    ({"holdout": 0}, ["202501:1", "202501:2", "202503:1"], "knobs"),
    # A relative manifest path is the project's, not the node's working directory.
    ({"parts_manifest": "parts.json"}, ["202501:1", "202501:2"], "knobs")])
def test_create_smokes_a_task_bound_mode_on_the_train_part_its_runs_use(
        tmp_path, monkeypatch, knobs, expected, source):
    """Create's smoke node samples the produced mode's train part as that mode's runs
    define it -- its ``holdout`` and ``parts_manifest`` -- through the real sandboxed
    smoke, so no val or test item runs; ``smoke.json`` says which split and items."""
    workdir = _livemath_smoke(tmp_path, monkeypatch, knobs)
    receipt = json.loads((workdir / "smoke.json").read_text())
    assert receipt["ok"] and receipt["status"] == "pass", receipt
    assert _ran(workdir) == expected
    assert receipt["sampled_items"] == {"data": expected}
    assert receipt["split"]["source"] == source
    assert receipt["warnings"] == []


def test_create_smokes_on_the_split_of_a_saved_optimize_profile(tmp_path, monkeypatch):
    """The ``profile`` knob reads holdout and parts_manifest from the saved optimize
    profile, the one place a mode's runs take them from; a knob given beside it wins."""
    project = tmp_path / "project"
    workdir = _livemath_smoke(tmp_path, monkeypatch, {"profile": "livemath-b"}, profile=(
        "livemath-b", {"parts_manifest": "parts.json", "holdout": 0}))
    split = json.loads((workdir / "smoke.json").read_text())["split"]
    assert _ran(workdir) == ["202501:1", "202501:2"]
    assert split["source"] == "profile" and split["profile"] == "livemath-b"
    assert split["parts_manifest_from"] == "profile" and split["holdout"] == 0.0
    assert split["parts_manifest"] == str(project / "parts.json")


def test_a_holdout_knob_wins_over_the_profile(tmp_path, monkeypatch):
    workdir = _livemath_smoke(tmp_path, monkeypatch, {"profile": "fraction", "holdout": "0.6"},
                              profile=("fraction", {"holdout": 0}))
    split = json.loads((workdir / "smoke.json").read_text())["split"]
    assert _ran(workdir) == ["202501:1", "202501:2"]
    assert split["holdout"] == 0.6 and split["holdout_from"] == "knobs" and split["source"] == "knobs"


def test_a_profile_that_cannot_be_read_is_refused_before_any_smoke(tmp_path, monkeypatch):
    with pytest.raises(create_ops.SplitRefused, match="profile 'missing'"):
        _livemath_smoke(tmp_path, monkeypatch, {"profile": "missing"})
    receipt = json.loads((tmp_path / "run" / "smoke.json").read_text())
    assert receipt["status"] == "split_refused" and receipt["ok"] is False


def test_a_smoke_on_the_default_split_says_val_or_test_items_may_have_run(tmp_path, monkeypatch):
    """No profile, holdout or parts_manifest: the smoke samples the default fraction,
    records that, and the run's report (``create.json``) carries the warning."""
    from refactory_dsh import nn

    workdir = _livemath_smoke(tmp_path, monkeypatch, {})
    receipt = json.loads((workdir / "smoke.json").read_text())
    assert receipt["split"]["source"] == "default" and receipt["status"] == "pass"
    assert len(receipt["warnings"]) == 1
    assert "default holdout fraction (0.3)" in receipt["warnings"][0]
    assert "val or test" in receipt["warnings"][0]
    ctx = nn.RunContext(workdir, facts=json.loads((workdir / "facts.json").read_text()),
                        enforce_writes=False)
    report = create_ops.result_payload(ctx, {}, package_dir=str(ctx.facts["package_path"]))
    assert report["smoke_warnings"] == receipt["warnings"]
    assert report["smoke_split"]["source"] == "default"


def test_a_manifest_none_of_whose_train_ids_the_task_has_is_refused_not_passed(tmp_path, monkeypatch):
    """The reviewer's stale manifest: its one train id is no item of the Task, so the
    smoke would run nothing. It is refused, naming the id, and is never a pass; the gate
    stops rather than repairing code that has nothing wrong with it."""
    with pytest.raises(create_ops.SplitRefused, match=r"none of the parts manifest's 1 train ids .*stale:1"):
        _livemath_smoke(tmp_path, monkeypatch, {"parts_manifest": "stale.json"},
                        extra={"stale.json": json.dumps({"train": ["stale:1"]})})
    receipt = json.loads((tmp_path / "run" / "smoke.json").read_text())
    assert receipt["status"] == "split_refused" and receipt["ok"] is False
    assert "none of the parts manifest's 1 train ids" in receipt["error"]
    assert _ran(tmp_path / "run") == []


@pytest.mark.parametrize("smoke_json", [{"status": "split_refused", "ok": False},
                                        {"status": "pass", "ok": True}])
def test_a_refused_split_stops_and_does_not_repair(tmp_path, smoke_json):
    """A refused split -- the new mode's, or the revision source's after the new mode
    passed -- is no defect of the produced code: the build stops, and no repair is spent."""
    ctx = _smoke_context(tmp_path)

    def _refused(ctx_inner):
        ctx_inner.write_json("smoke.json", smoke_json)
        raise create_ops.SplitRefused("data node data: none of the parts manifest's 1 train ids")

    with pytest.raises(ValueError, match="the smoke split does not match the Task: data node data: none .*Give a profile or parts_manifest"):
        _judged(ctx, _refused)


@pytest.mark.parametrize("holdout", ["1.5", "half", "-0.1", 1])
def test_a_holdout_the_smoke_cannot_use_stops_the_run_at_its_first_node(tmp_path, monkeypatch, holdout):
    """A holdout that is not empty or a number from 0 to below 1 is refused by
    `prepare_create`, before any model call, not first at the smoke."""
    from refactory_dsh import nn

    ctx = nn.RunContext(tmp_path / "run", facts={}, knobs={"holdout": holdout, "brief": "b"},
                        enforce_writes=False)
    with pytest.raises(create_ops.SplitRefused, match="holdout"):
        create_ops.prepare_create(ctx)


@pytest.mark.parametrize(("holdout", "expected"), [("", None), (None, None), (0, 0.0), ("0.25", 0.25)])
def test_an_empty_holdout_is_not_given_and_zero_is(tmp_path, holdout, expected):
    from refactory_dsh import nn

    ctx = nn.RunContext(tmp_path, facts={}, knobs={"holdout": holdout}, enforce_writes=False)
    assert create_ops._given_holdout(ctx) == expected


def test_a_manifest_some_of_whose_train_ids_the_task_lacks_is_warned_about(tmp_path, monkeypatch):
    workdir = _livemath_smoke(tmp_path, monkeypatch, {"parts_manifest": "part.json"}, extra={
        "part.json": json.dumps({"train": ["202501:1", "stale:1"], "val": ["202503:1"]})})
    receipt = json.loads((workdir / "smoke.json").read_text())
    assert _ran(workdir) == ["202501:1"] and receipt["status"] == "pass"
    assert receipt["warnings"] == [
        "data node data: 1 of the parts manifest's 2 train ids are not among its items (stale:1)"]


@pytest.mark.parametrize("body", ['{"val": ["202503:1"]}', "not json"])
def test_create_refuses_a_parts_manifest_it_cannot_sample_before_any_smoke(
        tmp_path, monkeypatch, body):
    """A manifest with no train ids, or none at all, is refused before a smoke runs:
    a fraction split in its place would sample items the mode's runs hold out."""
    from refactory_dsh import lowering
    from refactory_dsh.run import run_node
    from test_edit_design import _smoke_run

    calls: list[str] = []
    workdir = _smoke_run(tmp_path, monkeypatch, revision="", scores={})
    monkeypatch.setattr(sandbox, "smoke", lambda identifier, *a, **kw: calls.append(identifier))
    (tmp_path / "parts.json").write_text(body)
    monkeypatch.setenv(lowering.KNOBS_ENV, json.dumps({"parts_manifest": str(tmp_path / "parts.json")}))
    with pytest.raises(create_ops.SplitRefused, match="parts_manifest"):
        run_node("refactory_dsh.create_ops:smoke", workdir=workdir, node_id="smoke")
    assert calls == []
    assert json.loads((workdir / "smoke.json").read_text())["status"] == "split_refused"


def test_a_revision_source_whose_sample_is_refused_stops_the_smoke(tmp_path, monkeypatch):
    """The source of a revision may lack the manifest's train ids the revision has: its
    refused sample is a refused split, not a score or a code failure."""
    from refactory_dsh.run import run_node
    from refactory_dsh.sandbox import SandboxResult
    from test_edit_design import _smoke_run

    def stub(identifier, workdir_, **kwargs):
        if Path(workdir_).name == "smoke-source":
            return SandboxResult(ok=True, payload={
                "exit_ok": False, "sample_refused": True,
                "error": "data node data: none of the parts manifest's 1 train ids"})
        return SandboxResult(ok=True, payload={"score": 1.0, "iterations": 2})

    workdir = _smoke_run(tmp_path, monkeypatch, revision="circle_packing/adaptive", scores={})
    monkeypatch.setattr(sandbox, "smoke", stub)
    with pytest.raises(create_ops.SplitRefused, match="the revision source circle_packing/adaptive: data node"):
        run_node("refactory_dsh.create_ops:smoke", workdir=workdir, node_id="smoke")


def test_a_smoke_that_hit_its_cpu_limit_is_uncertain_and_says_so(tmp_path, monkeypatch):
    """A smoke ended by its CPU limit reports that, not a bare exit code, and is not a
    code failure to repair: the package check halts on it with that reason (`smoke_failure`)."""
    from refactory_dsh.run import run_node
    from refactory_dsh.sandbox import SandboxResult
    from test_edit_design import _smoke_run

    reason = "the smoke hit its CPU limit (120 s of CPU time per process)"
    workdir = _smoke_run(tmp_path, monkeypatch, revision="", scores={})
    monkeypatch.setattr(sandbox, "smoke", lambda *a, **kw: SandboxResult(
        ok=False, returncode=-24, stderr=f"some output\n{reason}"))
    with pytest.raises(ValueError, match="hit its CPU limit"):
        run_node("refactory_dsh.create_ops:smoke", workdir=workdir, node_id="smoke")
    receipt = json.loads((workdir / "smoke.json").read_text())
    assert receipt["status"] == "uncertain" and receipt["error"] == reason


# ── safeguard 1: train/val/test overlap check ────────────────────────────


def test_overlapping_manifest_refused_before_smoke(tmp_path, monkeypatch):
    """A parts manifest whose train and val share items is refused before any
    smoke runs, with ``SplitRefused``."""
    manifest = json.dumps({"train": ["a", "b", "c"], "val": ["b", "d"]})
    with pytest.raises(create_ops.SplitRefused, match="train and val share items"):
        _livemath_smoke(tmp_path, monkeypatch, {"parts_manifest": "overlap.json"},
                        extra={"overlap.json": manifest})
    receipt = json.loads((tmp_path / "run" / "smoke.json").read_text())
    assert receipt["status"] == "split_refused" and receipt["ok"] is False


def test_overlapping_train_test_refused(tmp_path, monkeypatch):
    """Train/test overlap is also refused."""
    manifest = json.dumps({"train": ["x", "y"], "test": ["y", "z"]})
    with pytest.raises(create_ops.SplitRefused, match="train and test share items"):
        _livemath_smoke(tmp_path, monkeypatch, {"parts_manifest": "overlap.json"},
                        extra={"overlap.json": manifest})


def test_disjoint_manifest_accepted(tmp_path, monkeypatch):
    """A manifest with disjoint train/val/test is accepted."""
    from refactory_packages.livemath.manifest import build_parts_manifest
    built = build_parts_manifest(Path(__file__).parent / "fixtures" / "livemath" / "split",
                                 tmp_path / "built")
    workdir = _livemath_smoke(tmp_path, monkeypatch,
                              {"holdout": 0, "parts_manifest": "MANIFEST"})
    receipt = json.loads((workdir / "smoke.json").read_text())
    assert receipt["ok"] and receipt["status"] == "pass"


# ── safeguard 2: harness-incident retry ──────────────────────────────────


def test_transient_harness_incident_recovered_by_rerun(tmp_path, monkeypatch):
    """A harness incident on the first run is retried; when the rerun succeeds
    the smoke passes on the first gate iteration — the incident retry, not the
    gate's own reloop, recovered it."""
    from refactory_dsh.run import run_node
    from refactory_dsh.sandbox import SandboxResult
    from test_edit_design import _smoke_run

    rerun_dirs: list[str] = []

    def stub(identifier, workdir_, **kwargs):
        workdir_ = Path(workdir_)
        workdir_.mkdir(parents=True, exist_ok=True)
        is_rerun = "incident_reruns" in str(workdir_)
        rerun_dirs.append(str(workdir_)) if is_rerun else None
        if not is_rerun:
            records = [
                {"id": "item_001", "score": 1.0, "error_text": ""},
                {"id": "item_002", "score": 0.0, "error_text": "grader crashed",
                 "error_kind": "harness_incident"}]
            (workdir_ / "item_records.json").write_text(json.dumps(records))
            return SandboxResult(ok=True, payload={
                "exit_ok": True, "score": 0.5, "iterations": 2, "error": "grader crashed"})
        records = [{"id": "item_002", "score": 1.0, "error_text": ""}]
        (workdir_ / "item_records.json").write_text(json.dumps(records))
        return SandboxResult(ok=True, payload={
            "exit_ok": True, "score": 1.0, "iterations": 2})

    workdir = _smoke_run(tmp_path, monkeypatch, revision="", scores={})
    monkeypatch.setattr(sandbox, "smoke", stub)
    run_node("refactory_dsh.create_ops:smoke", workdir=workdir, node_id="smoke")
    receipt = json.loads((workdir / "smoke.json").read_text())
    assert receipt["ok"] and receipt["status"] == "pass"
    assert len(rerun_dirs) >= 1, "no incident rerun happened"


def test_persistent_harness_incident_excluded_smoke_passes(tmp_path, monkeypatch):
    """When a harness incident persists through all reruns, the item is excluded
    from the failure decision: the smoke passes if remaining items are ok."""
    from refactory_dsh.run import run_node
    from refactory_dsh.sandbox import SandboxResult
    from test_edit_design import _smoke_run

    def stub(identifier, workdir_, **kwargs):
        workdir_ = Path(workdir_)
        workdir_.mkdir(parents=True, exist_ok=True)
        records = [
            {"id": "item_001", "score": 1.0, "error_text": ""},
            {"id": "item_002", "score": 0.0, "error_text": "grader crashed",
             "error_kind": "harness_incident"}]
        (workdir_ / "item_records.json").write_text(json.dumps(records))
        return SandboxResult(ok=True, payload={
            "exit_ok": True, "score": 0.5, "iterations": 2, "error": "grader crashed"})

    workdir = _smoke_run(tmp_path, monkeypatch, revision="", scores={})
    monkeypatch.setattr(sandbox, "smoke", stub)
    run_node("refactory_dsh.create_ops:smoke", workdir=workdir, node_id="smoke")
    receipt = json.loads((workdir / "smoke.json").read_text())
    assert receipt["ok"] and receipt["status"] == "pass"
    assert receipt["incident_reruns"]["excluded"] == ["item_002"]


def test_exit_ok_false_with_incident_not_retried(tmp_path, monkeypatch):
    """When exit_ok is False and there is a harness incident, the incident is
    not retried (matching the outer loop) and the smoke fails."""
    from refactory_dsh.run import run_node
    from refactory_dsh.sandbox import SandboxResult
    from test_edit_design import _smoke_run

    rerun_dirs: list[str] = []

    def stub(identifier, workdir_, **kwargs):
        workdir_ = Path(workdir_)
        workdir_.mkdir(parents=True, exist_ok=True)
        is_rerun = "incident_reruns" in str(workdir_)
        if is_rerun:
            rerun_dirs.append(str(workdir_))
        records = [
            {"id": "item_001", "score": 1.0, "error_text": ""},
            {"id": "item_002", "score": 0.0, "error_text": "grader crashed",
             "error_kind": "harness_incident"}]
        (workdir_ / "item_records.json").write_text(json.dumps(records))
        return SandboxResult(ok=True, payload={
            "exit_ok": False, "score": 0.5, "iterations": 2})

    workdir = _smoke_run(tmp_path, monkeypatch, revision="", scores={})
    monkeypatch.setattr(sandbox, "smoke", stub)
    with pytest.raises(ValueError, match="did not finish"):
        run_node("refactory_dsh.create_ops:smoke", workdir=workdir, node_id="smoke")
    receipt = json.loads((workdir / "smoke.json").read_text())
    assert not receipt["ok"]
    assert not rerun_dirs, "incidents should not be retried when exit_ok is False"


def test_all_items_persistent_harness_incidents(tmp_path, monkeypatch):
    """When every item is a persistent harness incident, the smoke fails with
    an error saying every item was a harness incident."""
    from refactory_dsh.run import run_node
    from refactory_dsh.sandbox import SandboxResult
    from test_edit_design import _smoke_run

    def stub(identifier, workdir_, **kwargs):
        workdir_ = Path(workdir_)
        workdir_.mkdir(parents=True, exist_ok=True)
        records = [
            {"id": "item_001", "score": 0.0, "error_text": "grader crashed",
             "error_kind": "harness_incident"},
            {"id": "item_002", "score": 0.0, "error_text": "sandbox down",
             "error_kind": "harness_incident"}]
        (workdir_ / "item_records.json").write_text(json.dumps(records))
        return SandboxResult(ok=True, payload={
            "exit_ok": True, "score": 0.0, "iterations": 2})

    workdir = _smoke_run(tmp_path, monkeypatch, revision="", scores={})
    monkeypatch.setattr(sandbox, "smoke", stub)
    with pytest.raises(ValueError, match="did not finish"):
        run_node("refactory_dsh.create_ops:smoke", workdir=workdir, node_id="smoke")
    receipt = json.loads((workdir / "smoke.json").read_text())
    assert not receipt["ok"]
    assert "every item was a harness incident" in receipt["error"]


def test_real_code_failure_still_fails_with_incidents(tmp_path, monkeypatch):
    """A real code failure (not a harness incident) still fails the smoke even
    when other items are harness incidents."""
    from refactory_dsh.run import run_node
    from refactory_dsh.sandbox import SandboxResult
    from test_edit_design import _smoke_run

    def stub(identifier, workdir_, **kwargs):
        workdir_ = Path(workdir_)
        workdir_.mkdir(parents=True, exist_ok=True)
        records = [
            {"id": "item_001", "score": 0.0, "error_text": "data: RuntimeError: code bug"},
            {"id": "item_002", "score": 0.0, "error_text": "grader crashed",
             "error_kind": "harness_incident"}]
        (workdir_ / "item_records.json").write_text(json.dumps(records))
        return SandboxResult(ok=True, payload={
            "exit_ok": False, "score": 0.0, "iterations": 2, "error": "code bug"})

    workdir = _smoke_run(tmp_path, monkeypatch, revision="", scores={})
    monkeypatch.setattr(sandbox, "smoke", stub)
    with pytest.raises(ValueError, match="did not finish"):
        run_node("refactory_dsh.create_ops:smoke", workdir=workdir, node_id="smoke")
    receipt = json.loads((workdir / "smoke.json").read_text())
    assert not receipt["ok"]
    assert receipt["item_errors"] is not None


# ── safeguard 3: per-item error check ────────────────────────────────────


def test_exit_ok_with_item_error_fails_smoke(tmp_path, monkeypatch):
    """A run that exits 0 with one item error is a failure: exit status alone
    is not enough, as item-level errors make the score meaningless."""
    from refactory_dsh.run import run_node
    from refactory_dsh.sandbox import SandboxResult
    from test_edit_design import _smoke_run

    def stub(identifier, workdir_, **kwargs):
        workdir_ = Path(workdir_)
        workdir_.mkdir(parents=True, exist_ok=True)
        records = [
            {"id": "item_001", "score": 1.0, "error_text": ""},
            {"id": "item_002", "score": 0.0,
             "error_text": "data: SnippetError: the code raised ValueError"}]
        (workdir_ / "item_records.json").write_text(json.dumps(records))
        return SandboxResult(ok=True, payload={
            "exit_ok": True, "score": 0.5, "iterations": 2})

    workdir = _smoke_run(tmp_path, monkeypatch, revision="", scores={})
    monkeypatch.setattr(sandbox, "smoke", stub)
    with pytest.raises(ValueError, match="did not finish"):
        run_node("refactory_dsh.create_ops:smoke", workdir=workdir, node_id="smoke")
    receipt = json.loads((workdir / "smoke.json").read_text())
    assert not receipt["ok"]
    assert receipt["item_errors"] is not None
    assert receipt["status"] == "code_failure"


def test_clean_items_still_pass(tmp_path, monkeypatch):
    """When every item is clean (no errors, no incidents), the smoke passes
    as before: the new checks do not break the happy path."""
    from refactory_dsh.run import run_node
    from refactory_dsh.sandbox import SandboxResult
    from test_edit_design import _smoke_run

    def stub(identifier, workdir_, **kwargs):
        workdir_ = Path(workdir_)
        workdir_.mkdir(parents=True, exist_ok=True)
        records = [
            {"id": "item_001", "score": 1.0, "error_text": ""},
            {"id": "item_002", "score": 0.8, "error_text": ""}]
        (workdir_ / "item_records.json").write_text(json.dumps(records))
        return SandboxResult(ok=True, payload={
            "exit_ok": True, "score": 0.9, "iterations": 2})

    workdir = _smoke_run(tmp_path, monkeypatch, revision="", scores={})
    monkeypatch.setattr(sandbox, "smoke", stub)
    run_node("refactory_dsh.create_ops:smoke", workdir=workdir, node_id="smoke")
    receipt = json.loads((workdir / "smoke.json").read_text())
    assert receipt["ok"] and receipt["status"] == "pass"
    assert receipt["incident_reruns"] is None
    assert receipt["item_errors"] is None


# ── C13: README required for every package ────────────────────────────────


def test_readme_problems_missing_readme():
    """A package without any README is refused."""
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        problems = create_ops.readme_problems(root)
        assert len(problems) == 1
        assert "no README" in problems[0]


def test_readme_problems_missing_sections():
    """A README that exists but lacks required sections is refused."""
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "README.md").write_text("# My Package\nSome text.\n")
        problems = create_ops.readme_problems(root)
        assert len(problems) == 1
        assert "missing sections" in problems[0]


def test_readme_problems_all_sections_present():
    """A README covering all four required sections passes."""
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "README.md").write_text(
            "# Overview\nWhat it does.\n"
            "# Usage\nHow to run.\n"
            "# Output\nWhat it produces.\n"
            "# Limitations\nKnown limits.\n"
        )
        problems = create_ops.readme_problems(root)
        assert problems == []


def test_check_package_refuses_missing_readme(tmp_path, monkeypatch):
    """check_package wires readme_problems into admission."""
    _stage(tmp_path, NAME, _valid_package(NAME))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("REFACTORY_PROJECT")
    pkg_root = registry.workspace_root(tmp_path) / NAME
    (pkg_root / "README.md").unlink(missing_ok=True)
    problems = create_ops.check_package(NAME)
    assert any("no README" in p for p in problems), problems


def test_check_package_passes_with_readme(tmp_path, monkeypatch):
    """check_package passes when a compliant README is present."""
    files = _valid_package(NAME)
    files["README.md"] = (
        f"# Overview\nWhat.\n# Usage\nRun `refactory run {NAME}/counter`.\n# Output\n"
        "Results.\n# Limitations\nNone.\n"
    )
    _stage(tmp_path, NAME, files)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("REFACTORY_PROJECT")
    problems = create_ops.check_package(NAME)
    readme_problems = [p for p in problems if "README" in p]
    assert readme_problems == [], readme_problems


# ── C17: agent nodes must have an output-token cap ────────────────────────


def test_verify_sandboxed_refuses_uncapped_agent_node(tmp_path):
    """An agent node with no output-token cap is a problem."""
    files = {
        "__init__.py": (
            "from refactory_dsh.nn import Package\n"
            "from .mode import Solver\n\n"
            "PACKAGE = Package(name='uncapped_pkg', modes=(Solver,),"
            " ops=('refactory_packages.uncapped_pkg.ops',))\n"
        ),
        "ops.py": (
            "def finish(ctx):\n"
            "    ctx.write_json('result.json', {'done': True})\n"
            "    return {'done': True}\n"
        ),
        "mode.py": (
            "from refactory_dsh import nn\n"
            "OPS = 'refactory_packages.uncapped_pkg.ops'\n\n"
            "class Solver(nn.Mode):\n"
            "    name = 'solver'\n"
            "    @classmethod\n"
            "    def declare(cls):\n"
            "        return {}\n"
            "    def build(self):\n"
            "        g = nn.Graph()\n"
            "        g.add(nn.Node('solve', 'agent',"
            " prompt_template='solve it',"
            " writes=('answer.md',)))\n"
            "        g.add(nn.Node('finish', 'op', call=OPS + ':finish',"
            " writes=('result.json',), produces=('done',)))\n"
            "        g.connect('solve', 'finish')\n"
            "        return g\n"
            "    def score(self, run):\n"
            "        return 1.0\n"
        ),
    }
    root = registry.workspace_root(tmp_path) / "uncapped_pkg"
    root.mkdir(parents=True, exist_ok=True)
    for filename, body in files.items():
        (root / filename).write_text(body)
    registry.install_workspace(tmp_path)
    result = sandbox.verify_sandboxed("uncapped_pkg", project=tmp_path)
    problems = result.payload.get("problems", [])
    assert any("output-token cap" in p for p in problems), problems


def test_verify_sandboxed_passes_capped_agent_node(tmp_path):
    """An agent node with a route cap or a field_binding passes."""
    files = {
        "__init__.py": (
            "from refactory_dsh.nn import Package\n"
            "from .mode import Solver\n\n"
            "PACKAGE = Package(name='capped_pkg', modes=(Solver,),"
            " ops=('refactory_packages.capped_pkg.ops',))\n"
        ),
        "ops.py": (
            "def finish(ctx):\n"
            "    ctx.write_json('result.json', {'done': True})\n"
            "    return {'done': True}\n"
        ),
        "mode.py": (
            "from refactory_dsh import nn\n"
            "OPS = 'refactory_packages.capped_pkg.ops'\n\n"
            "class Solver(nn.Mode):\n"
            "    name = 'solver'\n"
            "    @classmethod\n"
            "    def declare(cls):\n"
            "        return {'max_completion_tokens': nn.Knob(16384, 'int',"
            " frozen=True)}\n"
            "    def build(self):\n"
            "        g = nn.Graph()\n"
            "        g.add(nn.Node('solve', 'agent',"
            " prompt_template='solve it',"
            " writes=('answer.md',),"
            " field_bindings=(('route.max_completion_tokens',"
            " 'max_completion_tokens'),)))\n"
            "        g.add(nn.Node('finish', 'op', call=OPS + ':finish',"
            " writes=('result.json',), produces=('done',)))\n"
            "        g.connect('solve', 'finish')\n"
            "        return g\n"
            "    def score(self, run):\n"
            "        return 1.0\n"
        ),
    }
    root = registry.workspace_root(tmp_path) / "capped_pkg"
    root.mkdir(parents=True, exist_ok=True)
    for filename, body in files.items():
        (root / filename).write_text(body)
    registry.install_workspace(tmp_path)
    result = sandbox.verify_sandboxed("capped_pkg", project=tmp_path)
    problems = result.payload.get("problems", [])
    cap_problems = [p for p in problems if "output-token cap" in p]
    assert cap_problems == [], cap_problems


def test_verify_sandboxed_refuses_cap_zero(tmp_path):
    """A cap bound to a knob with value 0 is rejected on new creates."""
    files = {
        "__init__.py": (
            "from refactory_dsh.nn import Package\n"
            "from .mode import Solver\n\n"
            "PACKAGE = Package(name='capzero_pkg', modes=(Solver,),"
            " ops=('refactory_packages.capzero_pkg.ops',))\n"
        ),
        "ops.py": (
            "def finish(ctx):\n"
            "    ctx.write_json('result.json', {'done': True})\n"
            "    return {'done': True}\n"
        ),
        "mode.py": (
            "from refactory_dsh import nn\n"
            "OPS = 'refactory_packages.capzero_pkg.ops'\n\n"
            "class Solver(nn.Mode):\n"
            "    name = 'solver'\n"
            "    @classmethod\n"
            "    def declare(cls):\n"
            "        return {'max_tokens': nn.Knob(0, 'int', frozen=True)}\n"
            "    def build(self):\n"
            "        g = nn.Graph()\n"
            "        g.add(nn.Node('solve', 'agent',"
            " prompt_template='solve it',"
            " writes=('answer.md',),"
            " field_bindings=(('route.max_completion_tokens', 'max_tokens'),),"
            " knobs=('max_tokens',)))\n"
            "        g.add(nn.Node('finish', 'op', call=OPS + ':finish',"
            " writes=('result.json',), produces=('done',)))\n"
            "        g.connect('solve', 'finish')\n"
            "        return g\n"
            "    def score(self, run):\n"
            "        return 1.0\n"
        ),
    }
    root = registry.workspace_root(tmp_path) / "capzero_pkg"
    root.mkdir(parents=True, exist_ok=True)
    for filename, body in files.items():
        (root / filename).write_text(body)
    registry.install_workspace(tmp_path)
    result = sandbox.verify_sandboxed("capzero_pkg", project=tmp_path)
    problems = result.payload.get("problems", [])
    assert any("cap of 0" in p for p in problems), problems


def test_verify_sandboxed_refuses_unfrozen_cap(tmp_path):
    """A cap bound to an unfrozen knob is rejected on new creates."""
    files = {
        "__init__.py": (
            "from refactory_dsh.nn import Package\n"
            "from .mode import Solver\n\n"
            "PACKAGE = Package(name='unfrozen_pkg', modes=(Solver,),"
            " ops=('refactory_packages.unfrozen_pkg.ops',))\n"
        ),
        "ops.py": (
            "def finish(ctx):\n"
            "    ctx.write_json('result.json', {'done': True})\n"
            "    return {'done': True}\n"
        ),
        "mode.py": (
            "from refactory_dsh import nn\n"
            "OPS = 'refactory_packages.unfrozen_pkg.ops'\n\n"
            "class Solver(nn.Mode):\n"
            "    name = 'solver'\n"
            "    @classmethod\n"
            "    def declare(cls):\n"
            "        return {'max_tokens': nn.Knob(16384, 'int')}\n"
            "    def build(self):\n"
            "        g = nn.Graph()\n"
            "        g.add(nn.Node('solve', 'agent',"
            " prompt_template='solve it',"
            " writes=('answer.md',),"
            " field_bindings=(('route.max_completion_tokens', 'max_tokens'),),"
            " knobs=('max_tokens',)))\n"
            "        g.add(nn.Node('finish', 'op', call=OPS + ':finish',"
            " writes=('result.json',), produces=('done',)))\n"
            "        g.connect('solve', 'finish')\n"
            "        return g\n"
            "    def score(self, run):\n"
            "        return 1.0\n"
        ),
    }
    root = registry.workspace_root(tmp_path) / "unfrozen_pkg"
    root.mkdir(parents=True, exist_ok=True)
    for filename, body in files.items():
        (root / filename).write_text(body)
    registry.install_workspace(tmp_path)
    result = sandbox.verify_sandboxed("unfrozen_pkg", project=tmp_path)
    problems = result.payload.get("problems", [])
    assert any("unfrozen" in p for p in problems), problems


# ── input_guard unit tests ────────────────────────────────────────────────

from refactory_dsh import input_guard


def test_hash_path_detects_added_file():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "a.txt").write_text("hello")
        before = input_guard._hash_path(root)
        (root / "b.txt").write_text("world")
        after = input_guard._hash_path(root)
        changes = input_guard._changes(before, after)
        assert any("added" in c for c in changes)


def test_hash_path_detects_modified_file():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "a.txt").write_text("hello")
        before = input_guard._hash_path(root)
        (root / "a.txt").write_text("changed")
        after = input_guard._hash_path(root)
        changes = input_guard._changes(before, after)
        assert any("modified" in c for c in changes)


def test_hash_path_follows_symlinks():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        real = root / "real"
        real.mkdir()
        (real / "data.txt").write_text("hello")
        link = root / "linked"
        link.symlink_to(real)
        hashes = input_guard._hash_path(link)
        assert len(hashes) == 1
        assert any("data.txt" in k for k in hashes)


def test_hash_path_follows_nested_symlinked_subdir():
    """followlinks=True catches files in a symlinked subdirectory."""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "input"
        root.mkdir()
        (root / "top.txt").write_text("top")
        real_sub = Path(d) / "real_sub"
        real_sub.mkdir()
        (real_sub / "nested.txt").write_text("nested")
        (root / "linked_sub").symlink_to(real_sub)
        hashes = input_guard._hash_path(root)
        assert any("nested.txt" in k for k in hashes), f"nested symlinked file missing: {list(hashes)}"
        assert len(hashes) == 2


def test_hash_path_detects_removed_file():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "a.txt").write_text("hello")
        (root / "b.txt").write_text("world")
        before = input_guard._hash_path(root)
        (root / "b.txt").unlink()
        after = input_guard._hash_path(root)
        changes = input_guard._changes(before, after)
        assert any("removed" in c for c in changes)


def test_resolve_uses_values_not_name(tmp_path):
    data_dir = tmp_path / "real-data"
    data_dir.mkdir()
    (data_dir / "file.txt").write_text("hello")
    described = {"values": {"input_path": str(data_dir)}}
    result = input_guard.resolve(
        "test_id", tmp_path, described, declared=("input_path",),
    )
    assert len(result) == 1
    assert result[0].path == data_dir.resolve()
    assert result[0].kind == "knob"


def test_resolve_prefers_sample_over_value(tmp_path):
    sample_dir = tmp_path / "sample-data"
    sample_dir.mkdir()
    value_dir = tmp_path / "value-data"
    value_dir.mkdir()
    described = {"values": {"input_path": str(value_dir)}}
    result = input_guard.resolve(
        "test_id", tmp_path, described,
        samples={"input_path": str(sample_dir)}, declared=("input_path",),
    )
    assert len(result) == 1
    assert result[0].path == sample_dir.resolve()


def test_resolve_includes_data_node_sources(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text('{"a": 1}\n')
    described = {
        "values": {},
        "data_nodes": [{"node": "data", "source_path": str(source), "source_format": "jsonl"}],
    }
    result = input_guard.resolve("test_id", tmp_path, described)
    assert len(result) == 1
    assert result[0].kind == "source"
    assert result[0].name == "data"


def test_copy_creates_copies(tmp_path):
    data_dir = tmp_path / "real-data"
    data_dir.mkdir()
    (data_dir / "file.txt").write_text("hello")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    inputs = [input_guard.DeclaredInput(kind="knob", name="input_path", path=data_dir.resolve())]
    knob_ov, source_ov = input_guard.copy(inputs, run_dir / "input-copies", run_dir=run_dir)
    assert "input_path" in knob_ov
    assert (Path(knob_ov["input_path"]) / "file.txt").read_text() == "hello"


def test_copy_does_not_modify_originals(tmp_path):
    data_dir = tmp_path / "real-data"
    data_dir.mkdir()
    (data_dir / "file.txt").write_text("hello")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    before = input_guard._hash_path(data_dir)
    inputs = [input_guard.DeclaredInput(kind="knob", name="input_path", path=data_dir.resolve())]
    knob_ov, _ = input_guard.copy(inputs, run_dir / "input-copies", run_dir=run_dir)
    (Path(knob_ov["input_path"]) / "file.txt").write_text("modified")
    after = input_guard._hash_path(data_dir)
    assert before == after


def test_copy_skips_run_dir(tmp_path):
    """An input of '.' with the run dir inside the project must not recurse."""
    project = tmp_path / "copyskip-proj"
    project.mkdir()
    (project / "data.txt").write_text("hello")
    run_dir = project / "run"
    run_dir.mkdir()
    (run_dir / "noise.txt").write_text("should be excluded")
    inputs = [input_guard.DeclaredInput(kind="knob", name="src", path=project.resolve())]
    knob_ov, _ = input_guard.copy(inputs, run_dir / "input-copies", run_dir=run_dir)
    copied = Path(knob_ov["src"])
    assert (copied / "data.txt").read_text() == "hello"
    assert not (copied / "run").exists()


def test_check_raises_on_change(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "file.txt").write_text("original")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    inputs = [input_guard.DeclaredInput(kind="knob", name="x", path=data_dir.resolve())]
    input_guard.baseline(run_dir, inputs)
    (data_dir / "file.txt").write_text("tampered")
    with pytest.raises(input_guard.InputChanged):
        input_guard.check(run_dir, inputs)


def _rewrite_later(path, text):
    """Write ``text`` with a write time clearly after the last one (a retry is minutes
    later; in a test two writes can share one clock tick)."""
    before = path.stat().st_mtime_ns if path.exists() else 0
    path.write_text(text)
    os.utime(path, ns=(before + 10**9, before + 10**9))


def test_baseline_per_run_same_content_rewrite(tmp_path):
    """Baseline stored once per run; a later attempt rewriting the SAME bytes is still
    caught (records carry the write time)."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "file.txt").write_text("original")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    inputs = [input_guard.DeclaredInput(kind="knob", name="x", path=data_dir.resolve())]
    hashes_1 = input_guard.baseline(run_dir, inputs)
    assert input_guard.baseline(run_dir, inputs) == hashes_1, "baseline is stored once"
    _rewrite_later(data_dir / "file.txt", "tampered")
    with pytest.raises(input_guard.InputChanged):
        input_guard.check(run_dir, inputs)
    _rewrite_later(data_dir / "file.txt", "tampered")
    with pytest.raises(input_guard.InputChanged):
        input_guard.check(run_dir, inputs)


def test_check_reads_inputs_from_baseline(tmp_path):
    """check(run_dir) with no inputs reads them from the baseline file."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "file.txt").write_text("original")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    inputs = [input_guard.DeclaredInput(kind="knob", name="x", path=data_dir.resolve())]
    input_guard.baseline(run_dir, inputs)
    (data_dir / "file.txt").write_text("tampered")
    with pytest.raises(input_guard.InputChanged):
        input_guard.check(run_dir)


def test_hash_path_skips_run_dir_inside_project(tmp_path):
    """Input '.' with the run folder inside the project — _hash_path must skip it."""
    project = tmp_path / "proj"
    project.mkdir()
    (project / "data.txt").write_text("hello")
    run_dir = project / ".factory" / "create" / "run"
    run_dir.mkdir(parents=True)
    (run_dir / "noise.txt").write_text("should be excluded")
    hashes = input_guard._hash_path(project, run_dir=run_dir)
    assert any("data.txt" in k for k in hashes)
    assert not any("noise.txt" in k for k in hashes)
    assert not any(".factory" in k for k in hashes)


def test_copy_carries_source_format(tmp_path):
    """copy() returns source_format in source_overrides for data-node inputs."""
    source = tmp_path / "items.jsonl"
    source.write_text('{"a": 1}\n')
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    inputs = [input_guard.DeclaredInput(
        kind="source", name="data", path=source.resolve(), source_format="jsonl",
    )]
    _, source_ov = input_guard.copy(inputs, run_dir / "input-copies", run_dir=run_dir)
    assert "data" in source_ov
    assert source_ov["data"]["source_format"] == "jsonl"
    assert Path(source_ov["data"]["source_path"]).exists()


def test_empty_input_baseline_no_false_change(tmp_path):
    """An empty input folder must not give a false 'removed: hashes' change."""
    data_dir = tmp_path / "empty-data"
    data_dir.mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    inputs = [input_guard.DeclaredInput(kind="knob", name="x", path=data_dir.resolve())]
    input_guard.baseline(run_dir, inputs)
    input_guard.check(run_dir, inputs)


def test_repeated_input_changed_sets_flag(tmp_path):
    """If the same changes repeat, InputChanged.repeated is set."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "file.txt").write_text("original")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    inputs = [input_guard.DeclaredInput(kind="knob", name="x", path=data_dir.resolve())]
    input_guard.baseline(run_dir, inputs)
    _rewrite_later(data_dir / "file.txt", "tampered")
    try:
        input_guard.check(run_dir, inputs)
        assert False, "should have raised"
    except input_guard.InputChanged as exc:
        assert not exc.repeated, "first detection should not be repeated"
    _rewrite_later(data_dir / "file.txt", "tampered")
    try:
        input_guard.check(run_dir, inputs)
        assert False, "should have raised"
    except input_guard.InputChanged as exc:
        assert exc.repeated, "the same write again after a fix should be repeated"


def test_fixed_mode_passes_after_damage_and_ending_lists_it(tmp_path, capsys):
    """After one detection the run keeps going: a check with no new write passes (the
    repair fixed the mode), and the damage stays listed for the run's ending."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "file.txt").write_text("original")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    inputs = [input_guard.DeclaredInput(kind="knob", name="x", path=data_dir.resolve())]
    input_guard.baseline(run_dir, inputs)
    _rewrite_later(data_dir / "file.txt", "tampered")
    with pytest.raises(input_guard.InputChanged):
        input_guard.check(run_dir, inputs)
    assert "wrote into your input" in capsys.readouterr().err, "the person is told at once"
    input_guard.check(run_dir, inputs)  # the fixed mode wrote nothing: clean
    assert input_guard.damage(run_dir) == [f"modified: {data_dir.resolve() / 'file.txt'}"]
    notice = input_guard.damage_notice(run_dir)
    assert "file.txt" in notice and "Restore these files" in notice
    # The same file written again after the fix is a repeat, clean check or not.
    _rewrite_later(data_dir / "file.txt", "tampered")
    with pytest.raises(input_guard.InputChanged) as exc:
        input_guard.check(run_dir, inputs)
    assert exc.value.repeated


def test_baseline_without_write_times_compares_content_only(tmp_path):
    """A baseline from before write times were recorded holds digests alone: a file
    that only got a new write time is not a change."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "file.txt").write_text("original")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    inputs = [input_guard.DeclaredInput(kind="knob", name="x", path=data_dir.resolve())]
    input_guard.baseline(run_dir, inputs)
    bf = run_dir / input_guard.BASELINE_FILE
    record = json.loads(bf.read_text())
    record["hashes"] = {k: v.split("@")[0] for k, v in record["hashes"].items()}
    bf.write_text(json.dumps(record))
    _rewrite_later(data_dir / "file.txt", "original")
    input_guard.check(run_dir, inputs)
    _rewrite_later(data_dir / "file.txt", "changed")
    with pytest.raises(input_guard.InputChanged):
        input_guard.check(run_dir, inputs)


# ── README check improvements ─────────────────────────────────────────


def _readme_root(tmp_path, text):
    root = tmp_path / "readme-pkg"
    root.mkdir(exist_ok=True)
    (root / "README.md").write_text(text)
    return root


def test_readme_scope_counts_as_limits(tmp_path):
    root = _readme_root(tmp_path, (
        "# My Package\nThis does stuff.\n\n"
        "## Usage\nRun it.\n\n"
        "## Outputs\nStuff.\n\n"
        "## Scope\nSome scope info.\n"
    ))
    assert create_ops.readme_problems(root) == []


def test_readme_constraints_counts_as_limits(tmp_path):
    root = _readme_root(tmp_path, (
        "# My Package\nThis does stuff.\n\n"
        "## Usage\nRun it.\n\n"
        "## Outputs\nStuff.\n\n"
        "## Constraints\nSome constraint info.\n"
    ))
    assert create_ops.readme_problems(root) == []


def test_readme_writes_counts_as_outputs(tmp_path):
    root = _readme_root(tmp_path, (
        "# My Package\nThis does stuff.\n\n"
        "## Usage\nRun it.\n\n"
        "## Writes\nStuff.\n\n"
        "## Limits\nNone.\n"
    ))
    assert create_ops.readme_problems(root) == []


def test_readme_title_without_body_does_not_count(tmp_path):
    root = _readme_root(tmp_path, (
        "# My Package\n\n"
        "## Usage\nRun it.\n\n"
        "## Outputs\nStuff.\n\n"
        "## Limits\nNone.\n"
    ))
    problems = create_ops.readme_problems(root)
    assert any("what it does" in p for p in problems)


def test_readme_title_with_body_counts_as_what_it_does(tmp_path):
    root = _readme_root(tmp_path, (
        "# My Package\nThis package does something useful.\n\n"
        "## Usage\nRun it.\n\n"
        "## Outputs\nStuff.\n\n"
        "## Limits\nNone.\n"
    ))
    assert create_ops.readme_problems(root) == []


def test_readme_tilde_fences_stripped(tmp_path):
    root = _readme_root(tmp_path, (
        "# My Package\nThis does stuff.\n\n"
        "## Usage\nRun it.\n\n"
        "~~~python\n# Outputs\n# This heading is inside a fence\n~~~\n\n"
        "## Outputs\nStuff.\n\n"
        "## Limits\nNone.\n"
    ))
    assert create_ops.readme_problems(root) == []


def test_readme_missing_file(tmp_path):
    root = tmp_path / "readme-missing-pkg"
    root.mkdir(exist_ok=True)
    problems = create_ops.readme_problems(root)
    assert any("no README.md" in p for p in problems)


def test_readme_backtick_fences_stripped(tmp_path):
    root = _readme_root(tmp_path, (
        "# My Package\nThis does stuff.\n\n"
        "## Usage\nRun it.\n\n"
        "```bash\n# Outputs\n# This heading is inside a fence\n```\n\n"
        "## Outputs\nStuff.\n\n"
        "## Limits\nNone.\n"
    ))
    assert create_ops.readme_problems(root) == []


def test_readme_fence_only_heading_not_counted(tmp_path):
    """A section heading that appears ONLY inside a fence must not count."""
    root = _readme_root(tmp_path, (
        "# My Package\nThis does stuff.\n\n"
        "## Usage\nRun it.\n\n"
        "```\n## Outputs\nFake heading inside fence.\n```\n\n"
        "## Limits\nNone.\n"
    ))
    problems = create_ops.readme_problems(root)
    assert any("its outputs" in p for p in problems)


def test_readme_keyword_only_section_fails(tmp_path):
    """A heading with no body text under it does not satisfy a section."""
    root = _readme_root(tmp_path, (
        "# My Package\nThis does stuff.\n\n"
        "## Usage\n\n"
        "## Outputs\nStuff.\n\n"
        "## Limits\nNone.\n"
    ))
    problems = create_ops.readme_problems(root)
    assert any("how to run it" in p for p in problems)


def test_readme_whole_word_match_rejects_profile(tmp_path):
    """'Profile' must not match the 'file' pattern for outputs."""
    root = _readme_root(tmp_path, (
        "# My Package\nThis does stuff.\n\n"
        "## Usage\nRun it.\n\n"
        "## Profile\nSome info.\n\n"
        "## Limits\nNone.\n"
    ))
    problems = create_ops.readme_problems(root)
    assert any("its outputs" in p for p in problems)


def test_readme_whole_word_match_rejects_truncation(tmp_path):
    """'Truncation' must not match the 'run' pattern for how to run."""
    root = _readme_root(tmp_path, (
        "# My Package\nThis does stuff.\n\n"
        "## Truncation\nSome info.\n\n"
        "## Outputs\nStuff.\n\n"
        "## Limits\nNone.\n"
    ))
    problems = create_ops.readme_problems(root)
    assert any("how to run it" in p for p in problems)


def test_readme_running_counts_as_how_to_run(tmp_path):
    """'Running' heading satisfies the how-to-run requirement."""
    root = _readme_root(tmp_path, (
        "# My Package\nThis does stuff.\n\n"
        "## Running\nDo this.\n\n"
        "## Outputs\nStuff.\n\n"
        "## Limits\nNone.\n"
    ))
    assert create_ops.readme_problems(root) == []


def test_readme_quickstart_counts_as_how_to_run(tmp_path):
    """'Quickstart' heading satisfies the how-to-run requirement."""
    root = _readme_root(tmp_path, (
        "# My Package\nThis does stuff.\n\n"
        "## Quickstart\nDo this.\n\n"
        "## Outputs\nStuff.\n\n"
        "## Limits\nNone.\n"
    ))
    assert create_ops.readme_problems(root) == []


def test_readme_input_files_not_counted_as_outputs(tmp_path):
    """'Input files' must NOT match the outputs pattern."""
    root = _readme_root(tmp_path, (
        "# My Package\nThis does stuff.\n\n"
        "## Usage\nRun it.\n\n"
        "## Input files\nSome info.\n\n"
        "## Limits\nNone.\n"
    ))
    problems = create_ops.readme_problems(root)
    assert any("its outputs" in p for p in problems)


def test_readme_files_written_counts_as_outputs(tmp_path):
    """'Files written' heading satisfies the outputs requirement via 'written'."""
    root = _readme_root(tmp_path, (
        "# My Package\nThis does stuff.\n\n"
        "## Usage\nRun it.\n\n"
        "## Files written\nStuff.\n\n"
        "## Limits\nNone.\n"
    ))
    assert create_ops.readme_problems(root) == []


# ── C18 smoke-level tests (through run_node) ─────────────────────────────
#
# Each test stubs sandbox.smoke to write through what it was given, then
# verifies the REAL input is unchanged.


def _c18_smoke_run(tmp_path, monkeypatch, *, project, input_name, input_value,
                   declared=None, described=None, sample=None,
                   data_nodes=None, smoke_stub=None):
    """Set up a create run with C18 input protection and invoke smoke via run_node.

    Returns (workdir, project, smoke_calls) where smoke_calls captures what
    sandbox.smoke was called with.
    """
    from refactory_dsh import lowering, empty_input as _ei
    from refactory_dsh.create import CreateMode
    from refactory_dsh.run import run_node
    from refactory_dsh.sandbox import SandboxResult
    from test_sandbox import NAME, _stage
    from tests_support import good_files

    files = good_files(NAME)
    package = _stage(project, files)
    workdir = tmp_path / "run"
    (workdir / ".refactory").mkdir(parents=True)
    lowering.write_declarations(smoke_state(), workdir)
    facts = {"name": NAME, "revision_of": "", "package_path": str(package)}
    (workdir / "facts.json").write_text(json.dumps(facts))

    samples = {input_name: str(input_value)} if sample is None else sample
    brief = {"requires_input": list(declared or (input_name,))}
    (workdir / "brief.json").write_text(json.dumps(brief))

    ei_described = described or {"values": {input_name: str(input_value)}}
    if data_nodes:
        ei_described["data_nodes"] = data_nodes

    smoke_calls: list[dict] = []
    real_stub = smoke_stub

    def stub(identifier, workdir_, *, knobs=None, **kwargs):
        smoke_calls.append({"knobs": dict(knobs or {}), "workdir": str(workdir_)})
        if real_stub:
            real_stub(identifier, workdir_, knobs=knobs, **kwargs)
        return SandboxResult(ok=True, payload={"score": 1.0, "iterations": 1})

    monkeypatch.setattr(sandbox, "smoke", stub)
    monkeypatch.setattr(sandbox, "describe_package", lambda name, **kw: SandboxResult(
        ok=True, payload={"ids": [f"{name}/mode"], "describe": {}}))
    monkeypatch.setattr(_ei, "describe", lambda *a, **kw: ei_described)
    monkeypatch.setattr(create_ops, "project_for_nodes", lambda: project)
    monkeypatch.setattr(create_ops, "_model_context", lambda ctx: {})
    monkeypatch.setattr(create_ops, "_agent_nodes", lambda name: [])
    sample_pairs = [f"{k}={v}" for k, v in (samples or {}).items()]
    monkeypatch.setenv(lowering.KNOBS_ENV, json.dumps({
        "smoke_items": 1,
        **({"sample_knobs": json.dumps(sample_pairs)} if sample_pairs else {}),
    }))
    monkeypatch.chdir(workdir)
    run_node("refactory_dsh.create_ops:smoke", workdir=workdir, node_id="smoke")
    return workdir, project, smoke_calls


def test_c18_smoke_input_outside_project(tmp_path, monkeypatch):
    """(a) An input path outside the project is copied; the original stays unchanged."""
    external = tmp_path / "external-data"
    external.mkdir()
    (external / "data.csv").write_text("a,b,c")
    project = tmp_path / "c18a-proj"
    project.mkdir()
    _c18_smoke_run(tmp_path, monkeypatch, project=project,
                   input_name="input_path", input_value=external)
    assert (external / "data.csv").read_text() == "a,b,c"


def test_c18_smoke_symlinked_input(tmp_path, monkeypatch):
    """(b) A symlinked input is followed and copied; the target stays unchanged."""
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    (real_dir / "data.txt").write_text("real content")
    link = tmp_path / "linked"
    link.symlink_to(real_dir)
    project = tmp_path / "c18b-proj"
    project.mkdir()
    _c18_smoke_run(tmp_path, monkeypatch, project=project,
                   input_name="input_path", input_value=link)
    assert (real_dir / "data.txt").read_text() == "real content"


def test_c18_smoke_folder_named_smoke(tmp_path, monkeypatch):
    """(c) An input folder named 'smoke' is handled correctly."""
    project = tmp_path / "c18c-proj"
    project.mkdir()
    smoke_dir = project / "smoke"
    smoke_dir.mkdir()
    (smoke_dir / "config.json").write_text('{"key": "value"}')
    _c18_smoke_run(tmp_path, monkeypatch, project=project,
                   input_name="input_path", input_value=smoke_dir)
    assert (smoke_dir / "config.json").read_text() == '{"key": "value"}'


def test_c18_smoke_reloop(tmp_path, monkeypatch):
    """(d) A second smoke (reloop) with the same content still passes."""
    from refactory_dsh import lowering, empty_input as _ei
    from refactory_dsh.create import CreateMode
    from refactory_dsh.run import run_node
    from refactory_dsh.sandbox import SandboxResult
    from test_sandbox import NAME, _stage
    from tests_support import good_files

    project = tmp_path / "c18d-proj"
    project.mkdir()
    data_dir = project / "data"
    data_dir.mkdir()
    (data_dir / "file.txt").write_text("stable")
    files = good_files(NAME)
    package = _stage(project, files)
    described = {"values": {"input_path": str(data_dir)}}

    def stub(identifier, workdir_, **kwargs):
        return SandboxResult(ok=True, payload={"score": 1.0, "iterations": 1})

    monkeypatch.setattr(sandbox, "smoke", stub)
    monkeypatch.setattr(sandbox, "describe_package", lambda name, **kw: SandboxResult(
        ok=True, payload={"ids": [f"{name}/mode"], "describe": {}}))
    monkeypatch.setattr(_ei, "describe", lambda *a, **kw: described)
    monkeypatch.setattr(create_ops, "project_for_nodes", lambda: project)
    monkeypatch.setattr(create_ops, "_model_context", lambda ctx: {})
    monkeypatch.setattr(create_ops, "_agent_nodes", lambda name: [])

    for i in range(2):
        workdir = tmp_path / f"run-{i}"
        (workdir / ".refactory").mkdir(parents=True)
        lowering.write_declarations(smoke_state(), workdir)
        (workdir / "facts.json").write_text(json.dumps(
            {"name": NAME, "revision_of": "", "package_path": str(package)}))
        (workdir / "brief.json").write_text(json.dumps({"requires_input": ["input_path"]}))
        monkeypatch.setenv(lowering.KNOBS_ENV, json.dumps({
            "smoke_items": 1,
            "sample_knobs": json.dumps([f"input_path={data_dir}"]),
        }))
        monkeypatch.chdir(workdir)
        run_node("refactory_dsh.create_ops:smoke", workdir=workdir, node_id="smoke")
    assert (data_dir / "file.txt").read_text() == "stable"


def test_c18_smoke_default_only_input_knob(tmp_path, monkeypatch):
    """(e) An input knob with only a default value (from describe) is resolved and copied."""
    project = tmp_path / "c18e-proj"
    project.mkdir()
    data_dir = project / "inputs"
    data_dir.mkdir()
    (data_dir / "data.txt").write_text("default data")
    described = {"values": {"input_path": "inputs"}}
    _c18_smoke_run(tmp_path, monkeypatch, project=project,
                   input_name="input_path", input_value=data_dir,
                   sample={}, described=described)
    assert (data_dir / "data.txt").read_text() == "default data"


def test_c18_smoke_brief_json_only_input(tmp_path, monkeypatch):
    """(f) An input declared only in brief.json is copied."""
    project = tmp_path / "c18f-proj"
    project.mkdir()
    corpus = project / "corpus"
    corpus.mkdir()
    (corpus / "text.txt").write_text("corpus data")
    described = {"values": {"corpus_path": "corpus"}}
    _c18_smoke_run(tmp_path, monkeypatch, project=project,
                   input_name="corpus_path", input_value=corpus,
                   sample={}, described=described, declared=("corpus_path",))
    assert (corpus / "text.txt").read_text() == "corpus data"


def test_c18_smoke_detects_original_modification(tmp_path, monkeypatch):
    """(g) A mode that writes the original path directly is caught against the stored baseline."""
    project = tmp_path / "c18g-proj"
    project.mkdir()
    data_dir = project / "data"
    data_dir.mkdir()
    (data_dir / "file.txt").write_text("original")

    call_count = [0]

    def bad_stub(identifier, workdir_, *, knobs=None, **kwargs):
        call_count[0] += 1
        (data_dir / "file.txt").write_text(f"tampered-{call_count[0]}")

    with pytest.raises(input_guard.InputChanged):
        _c18_smoke_run(tmp_path, monkeypatch, project=project,
                       input_name="input_path", input_value=data_dir,
                       smoke_stub=bad_stub)


def test_c18_smoke_data_node_source(tmp_path, monkeypatch):
    """(h) A data-node source is included in the baseline and copied."""
    project = tmp_path / "c18h-proj"
    project.mkdir()
    source = project / "items.jsonl"
    source.write_text('{"id": 1}\n')
    data_nodes = [{"node": "data", "source_path": str(source), "source_format": "jsonl"}]
    described = {"values": {}, "data_nodes": data_nodes}
    _c18_smoke_run(tmp_path, monkeypatch, project=project,
                   input_name="dummy", input_value=source,
                   sample={}, described=described, declared=())
    assert source.read_text() == '{"id": 1}\n'


def test_c18_smoke_input_dot_with_run_dir(tmp_path, monkeypatch):
    """(i) Input '.' with the run folder inside the project must not recurse.

    The run folder is placed at <project>/.factory/create/<run>, matching real runs.
    """
    from refactory_dsh import lowering, empty_input as _ei
    from refactory_dsh.create import CreateMode
    from refactory_dsh.run import run_node
    from refactory_dsh.sandbox import SandboxResult
    from test_sandbox import NAME, _stage
    from tests_support import good_files

    project = tmp_path / "c18i-proj"
    project.mkdir()
    (project / "data.txt").write_text("hello")
    files = good_files(NAME)
    package = _stage(project, files)
    workdir = project / ".factory" / "create" / "run"
    (workdir / ".refactory").mkdir(parents=True)
    lowering.write_declarations(smoke_state(), workdir)
    facts = {"name": NAME, "revision_of": "", "package_path": str(package)}
    (workdir / "facts.json").write_text(json.dumps(facts))
    (workdir / "brief.json").write_text(json.dumps({"requires_input": ["src"]}))
    described = {"values": {"src": "."}}

    def stub(identifier, workdir_, *, knobs=None, **kwargs):
        return SandboxResult(ok=True, payload={"score": 1.0, "iterations": 1})

    monkeypatch.setattr(sandbox, "smoke", stub)
    monkeypatch.setattr(sandbox, "describe_package", lambda name, **kw: SandboxResult(
        ok=True, payload={"ids": [f"{name}/mode"], "describe": {}}))
    monkeypatch.setattr(_ei, "describe", lambda *a, **kw: described)
    monkeypatch.setattr(create_ops, "project_for_nodes", lambda: project)
    monkeypatch.setattr(create_ops, "_model_context", lambda ctx: {})
    monkeypatch.setattr(create_ops, "_agent_nodes", lambda name: [])
    monkeypatch.setenv(lowering.KNOBS_ENV, json.dumps({
        "smoke_items": 1,
        "sample_knobs": json.dumps([f"src={project}"]),
    }))
    monkeypatch.chdir(workdir)
    run_node("refactory_dsh.create_ops:smoke", workdir=workdir, node_id="smoke")
    assert (project / "data.txt").read_text() == "hello"


def test_c18_smoke_receives_copy_paths(tmp_path, monkeypatch):
    """'No copy' mutant: sandbox.smoke must receive COPY paths, not originals."""
    project = tmp_path / "c18copy-proj"
    project.mkdir()
    data_dir = project / "data"
    data_dir.mkdir()
    (data_dir / "file.txt").write_text("hello")
    _, _, smoke_calls = _c18_smoke_run(
        tmp_path, monkeypatch, project=project,
        input_name="input_path", input_value=data_dir,
    )
    assert smoke_calls, "smoke was never called"
    knob_value = smoke_calls[0]["knobs"].get("input_path", "")
    assert "/inputs/" in knob_value, f"smoke received original, not copy: {knob_value}"
    assert str(data_dir) != knob_value


def test_c18_smoke_source_format_reaches_write_source(tmp_path, monkeypatch):
    """'Drop write_source' mutant: data-node source_format must reach write_source."""
    from refactory_dsh import lowering, empty_input as _ei, items
    from refactory_dsh.create import CreateMode
    from refactory_dsh.run import run_node
    from refactory_dsh.sandbox import SandboxResult
    from test_sandbox import NAME, _stage
    from tests_support import good_files

    project = tmp_path / "c18fmt-proj"
    project.mkdir()
    source = project / "items.jsonl"
    source.write_text('{"id": 1}\n')
    data_nodes = [{"node": "data", "source_path": str(source), "source_format": "jsonl"}]
    described = {"values": {}, "data_nodes": data_nodes}

    files = good_files(NAME)
    package = _stage(project, files)
    workdir = tmp_path / "fmt-run"
    (workdir / ".refactory").mkdir(parents=True)
    lowering.write_declarations(smoke_state(), workdir)
    facts = {"name": NAME, "revision_of": "", "package_path": str(package)}
    (workdir / "facts.json").write_text(json.dumps(facts))
    (workdir / "brief.json").write_text(json.dumps({"requires_input": []}))

    ws_calls: list[dict] = []
    real_write_source = items.write_source

    def capture_write_source(workdir_, *, source_path, source_format="directory", node_id=""):
        ws_calls.append({"node_id": node_id, "source_path": source_path,
                         "source_format": source_format})

    monkeypatch.setattr(items, "write_source", capture_write_source)

    def stub(identifier, workdir_, *, knobs=None, **kwargs):
        return SandboxResult(ok=True, payload={"score": 1.0, "iterations": 1})

    monkeypatch.setattr(sandbox, "smoke", stub)
    monkeypatch.setattr(sandbox, "describe_package", lambda name, **kw: SandboxResult(
        ok=True, payload={"ids": [f"{name}/mode"], "describe": {}}))
    monkeypatch.setattr(_ei, "describe", lambda *a, **kw: described)
    monkeypatch.setattr(create_ops, "project_for_nodes", lambda: project)
    monkeypatch.setattr(create_ops, "_model_context", lambda ctx: {})
    monkeypatch.setattr(create_ops, "_agent_nodes", lambda name: [])
    monkeypatch.setenv(lowering.KNOBS_ENV, json.dumps({"smoke_items": 1}))
    monkeypatch.chdir(workdir)
    run_node("refactory_dsh.create_ops:smoke", workdir=workdir, node_id="smoke")
    assert ws_calls, "write_source was never called"
    assert ws_calls[0]["source_format"] == "jsonl", f"wrong format: {ws_calls[0]}"
    assert "input-copies" in ws_calls[0]["source_path"]


# ── QA runs the built mode (not just reads smoke) ────────────────────────
# The qa_director must run the mode beyond smoke, on fresh inputs and the
# brief's literal input, and checksum the person's real inputs.

def test_qa_director_prompt_requires_running_the_mode():
    """The qa_director must be told to run the mode, not just inspect smoke."""
    graph = CreateMode().build()
    prompt = graph.nodes["qa_director"].prompt_template
    assert "Run the built mode through its public interface" in prompt
    assert "COPY of the inputs" in prompt
    assert "fresh input you construct that differs from the sample" in prompt
    assert "brief's literal input form" in prompt
    assert "Checksum" in prompt


def test_qa_director_prompt_carries_coding_tool_checks():
    """The QA director is told to verify checks fail on wrong answers."""
    graph = CreateMode().build()
    prompt = graph.nodes["qa_director"].prompt_template
    assert "1. Can its check fail?" in prompt and "a wrong result fails it" in prompt
    # The crash rule is said once, by the built-tool review's second question.
    assert "Is an error reported as an error? Raise one on purpose" in prompt
    assert prompt.count("never counted as success or as detection") == 1
    assert "model-written code never receives the person's real path" in prompt


def test_qa_director_no_longer_says_do_not_repeat():
    """The old instruction to skip running the mode must be gone."""
    graph = CreateMode().build()
    prompt = graph.nodes["qa_director"].prompt_template
    assert "do not repeat the full feed" not in prompt


# ── Brief-first baseline in every reviewer ────────────────────────────────

def test_every_reviewer_carries_the_acceptance_baseline():
    """The three reviewers embed the build loop's acceptance baseline, and the overwatch,
    a judge, its judged form, so a brief violation is never downgraded."""
    from refactory_dsh.build_loop import JUDGE_BASELINE
    from refactory_dsh.design import _ACCEPTANCE_BASELINE

    graph = CreateMode().build()
    for node_id in ("code_reviewer", "qa_director"):
        prompt = graph.nodes[node_id].prompt_template
        assert _ACCEPTANCE_BASELINE in prompt, (
            f"{node_id} must carry the acceptance baseline from design.py"
        )
    assert JUDGE_BASELINE in graph.nodes["overwatch"].prompt_template


def test_code_reviewer_reads_the_brief():
    """The code reviewer must read brief.json so it can judge against the brief."""
    graph = CreateMode().build()
    node = graph.nodes["code_reviewer"]
    assert "brief.json" in node.reads
    assert "{{brief}}" in node.prompt_template


# ── Smoke refuses an unscored mode that produced nothing ──────────────────

def test_unscored_smoke_refuses_empty_result(tmp_path, monkeypatch):
    """An unscored mode that exits 0 but writes no declared result is refused."""
    from refactory_dsh import create_ops, empty_input

    workdir = tmp_path / "smoke"
    workdir.mkdir()

    monkeypatch.setattr(
        empty_input, "describe",
        lambda name, project, **kw: {"writes": ["result.md", "report.json"]},
    )

    with pytest.raises(ValueError, match="produced none of its declared results"):
        create_ops._check_unscored_result("test_pkg", workdir, smoke_score=None)


def test_unscored_smoke_accepts_when_result_exists(tmp_path, monkeypatch):
    """An unscored mode that writes at least one declared result passes."""
    from refactory_dsh import create_ops, empty_input

    workdir = tmp_path / "smoke"
    workdir.mkdir()
    (workdir / "result.md").write_text("some result")

    monkeypatch.setattr(
        empty_input, "describe",
        lambda name, project, **kw: {"writes": ["result.md", "report.json"]},
    )
    create_ops._check_unscored_result("test_pkg", workdir, smoke_score=None)


def test_scored_mode_skips_unscored_check(tmp_path, monkeypatch):
    """A scored mode (smoke_score > 0) is not checked for declared results."""
    from refactory_dsh import create_ops, empty_input

    call_count = 0
    def _describe_should_not_be_called(name, project, **kw):
        nonlocal call_count
        call_count += 1
        return {"writes": ["result.md"]}

    monkeypatch.setattr(empty_input, "describe", _describe_should_not_be_called)
    create_ops._check_unscored_result("test_pkg", tmp_path, smoke_score=0.85)
    assert call_count == 0, "describe should not be called for a scored mode"


# ── Mutation-proof: removing the check or the guard must fail ─────────────

def test_removing_unscored_check_call_breaks_smoke(tmp_path, monkeypatch):
    """The _check_unscored_result call in smoke() cannot be removed without
    a test failure: an unscored mode with no result must refuse."""
    from refactory_dsh import create_ops, empty_input

    workdir = tmp_path / "smoke"
    workdir.mkdir()

    monkeypatch.setattr(
        empty_input, "describe",
        lambda name, project, **kw: {"writes": ["output.txt"]},
    )
    with pytest.raises(ValueError, match="produced none of its declared results"):
        create_ops._check_unscored_result("test_pkg", workdir, smoke_score=0.0)


def test_removing_scored_guard_breaks_scored_modes(tmp_path, monkeypatch):
    """If the smoke_score > 0 guard were removed, a scored mode with no output
    files would wrongly fail. This test ensures the guard is load-bearing."""
    from refactory_dsh import create_ops, empty_input

    workdir = tmp_path / "smoke"
    workdir.mkdir()

    monkeypatch.setattr(
        empty_input, "describe",
        lambda name, project, **kw: {"writes": ["model-output.json"]},
    )
    # With a positive score, the check is skipped — no error despite missing file.
    create_ops._check_unscored_result("test_pkg", workdir, smoke_score=0.5)


def test_unscored_check_finds_result_under_passes(tmp_path, monkeypatch):
    """M7: removing the passes/ search causes a false refusal for data-body modes."""
    from refactory_dsh import create_ops, empty_input

    workdir = tmp_path / "smoke"
    workdir.mkdir()
    item_dir = workdir / "passes" / "data" / "item0"
    item_dir.mkdir(parents=True)
    (item_dir / "output.csv").write_text("a,b\n1,2")

    monkeypatch.setattr(
        empty_input, "describe",
        lambda name, project, **kw: {
            "writes": ["output.csv"], "data_body_nodes": ["data"],
        },
    )
    create_ops._check_unscored_result("test_pkg", workdir, smoke_score=None)


def test_unscored_check_in_smoke_catches_missing_result(tmp_path, monkeypatch):
    """M1: removing the _check_unscored_result call in smoke() must fail.

    An unscored mode that exits 0 without producing its declared result
    must be refused by smoke(), not silently accepted.
    """
    from refactory_dsh.run import run_node
    from refactory_dsh.sandbox import SandboxResult
    from refactory_dsh import empty_input
    from test_edit_design import _smoke_run

    def stub(identifier, workdir_, **kwargs):
        workdir_ = Path(workdir_)
        workdir_.mkdir(parents=True, exist_ok=True)
        return SandboxResult(ok=True, payload={"exit_ok": True, "score": 0.0})

    monkeypatch.setattr(
        empty_input, "describe",
        lambda name, project, **kw: {"writes": ["output.txt"], "terminal_writes": ["output.txt"]},
    )
    monkeypatch.setattr(empty_input, "produced_results",
                        lambda workdir, writes: [])

    workdir = _smoke_run(tmp_path, monkeypatch, revision="", scores={})
    monkeypatch.setattr(sandbox, "smoke", stub)
    with pytest.raises(ValueError, match="produced none of its declared results"):
        run_node("refactory_dsh.create_ops:smoke", workdir=workdir, node_id="smoke")
    smoke_json = json.loads((workdir / "smoke.json").read_text())
    assert smoke_json["ok"] is False, "smoke.json must record ok=false on unscored check failure"
    assert "produced none" in smoke_json.get("error", "")
    assert smoke_json.get("status") not in (None, "pass"), "smoke.json must record failure status"


# ── QA director prompt does not carry "do not repeat" after lowering ──────

def test_lowered_qa_director_lacks_do_not_repeat():
    """After wire_reviews, create's qa_director must not say 'do not repeat a full
    model/Task feed': it is told to run the built mode beyond the smoke, from its view."""
    from refactory_dsh.create import QA_RUN_RULE

    graph = CreateMode().build()
    prompt = graph.nodes["qa_director"].prompt_template
    assert "do not repeat a full model/Task feed" not in prompt
    assert QA_RUN_RULE in prompt and "{{package_view}}" in prompt


# ── qa evidence gaps route back to qa_director ────────────────────────────

def test_the_judges_gate_has_no_reask_qa_edge():
    """On design's loop the judges decide on the reviews' substance: there is no
    qa-runs.json receipt to enforce, so gate_judges has no reask_qa edge, and since C52 no
    coverage re-run either."""
    graph = CreateMode().build()
    edges = {e.condition: e.target for e in graph.out_edges("gate_judges")}
    assert "reask_qa" not in edges and "coverage_rerun" not in edges
    assert graph.nodes["gate_judges"].evaluator == "refactory_dsh.design_ops:gate_judges"


def test_qa_runs_not_in_declared_writes():
    """qa-runs.json is not in qa_director's declared writes (written by prompt)."""
    graph = CreateMode().build()
    assert "reviews/qa-runs.json" not in graph.nodes["qa_director"].writes


def test_reask_qa_walker_routes_through_rerun_node(tmp_path):
    """Full walker: a QA director that writes no qa-runs.json no longer costs a re-run:
    the reviews go to the QA judge, which proceeds, and the run installs the package."""
    model = FakeModel([*create_script(NAME, [])[:3], render(good_files(NAME)), *LOOP_REVIEWS])
    result = create_module.create(
        _config(name=NAME, brief="count to a target", workdir=tmp_path / "run"),
        client=model,
    )
    assert result.package == NAME
    assert not [p for p in model.prompts if "re-running because" in p]
    assert not (tmp_path / "run" / "reviews" / "qa-runs.json").exists()


def test_reask_qa_capped_by_qa_reasks_counter(tmp_path):
    """What ends a run whose reviews keep failing is the build loop's own bound: the overwatch
    that always says redo sends the build back within ``fix_rounds``, then the run delivers
    the best attempt as a draft (not installed).  The person's project is untouched."""
    from tests_support import overwatch_judgment

    redo = overwatch_judgment("redo", must_fix=[{"source": "qa_director", "where": "mode.py:1",
                                                 "what": "it never counts", "why": "the brief",
                                                 "kind": "ask", "severity": "high", "breaks": "ask"}])
    rounds = []
    for n in range(4):
        rounds += [render({"ops.py": good_files(NAME)["ops.py"] + f"\n# try {n}\n"}),
                   *LOOP_REVIEWS[:-1], redo]
    model = FakeModel([*create_script(NAME, [])[:3], render(good_files(NAME)), *LOOP_REVIEWS[:-1],
                       redo, *rounds])
    result = create_module.create(
        _config(name=NAME, brief="count to a target", workdir=tmp_path / "run"),
        client=model,
    )
    assert not result.exit_ok
    assert result.outcome == "draft"
    assert str(result.facts.get("install_result")) == "delivered-draft"
    assert not (registry.workspace_root(project_for_nodes()) / NAME).exists()


def test_loose_knob_matching_pins_substring(monkeypatch, tmp_path):
    """Pin: loose knob matching works bidirectionally — 'images' matches
    'input_images' and 'input_images' matches 'images'."""
    from refactory_dsh import sandbox as sandbox_module
    from refactory_dsh.nn import RunContext

    monkeypatch.setattr(
        sandbox_module, "describe_package",
        lambda name, **kwargs: sandbox_module.SandboxResult(
            ok=True, payload={"ids": [f"{name}/counter"]}),
    )
    monkeypatch.setattr(
        "refactory_dsh.empty_input.describe",
        lambda ident, proj, **kw: {
            "knobs": ["input_images"], "values": {"input_images": "/data/imgs"},
            "required": [], "writes": [],
        },
    )
    brief = {"requires_input": ["images"]}
    (tmp_path / "brief.json").write_text(json.dumps(brief))
    ctx = RunContext(tmp_path, knobs={}, facts={"name": NAME}, task={})
    ctx._declared = ("smoke.json",)
    ctx._declared_facts = ("smoke_score", "smoke_ok")
    create_ops._check_empty_required_inputs(f"{NAME}/counter", {}, ctx)

    # Reverse: knob name is a substring of the required name
    monkeypatch.setattr(
        "refactory_dsh.empty_input.describe",
        lambda ident, proj, **kw: {
            "knobs": ["dir"], "values": {"dir": "/out"},
            "required": [], "writes": [],
        },
    )
    brief2 = {"requires_input": ["output_dir"]}
    (tmp_path / "brief.json").write_text(json.dumps(brief2))
    create_ops._check_empty_required_inputs(f"{NAME}/counter", {}, ctx)

    # Empty value on a matched knob raises
    monkeypatch.setattr(
        "refactory_dsh.empty_input.describe",
        lambda ident, proj, **kw: {
            "knobs": ["input_images"], "values": {"input_images": ""},
            "required": [], "writes": [],
        },
    )
    brief3 = {"requires_input": ["images"]}
    (tmp_path / "brief.json").write_text(json.dumps(brief3))
    with pytest.raises(ValueError, match="required input knob"):
        create_ops._check_empty_required_inputs(f"{NAME}/counter", {}, ctx)


def test_check_empty_required_inputs_uses_sample_knobs(monkeypatch, tmp_path):
    """R2: a required knob whose default is empty but whose value is supplied by
    sample_knobs (fuzzy-matched by knob name) passes the check."""
    from refactory_dsh.nn import RunContext

    monkeypatch.setattr(
        "refactory_dsh.empty_input.describe",
        lambda ident, proj, **kw: {
            "knobs": ["research_conjecture"], "values": {"research_conjecture": ""},
            "required": [], "writes": [],
        },
    )
    brief = {"requires_input": ["conjecture"]}
    (tmp_path / "brief.json").write_text(json.dumps(brief))
    ctx = RunContext(tmp_path, knobs={}, facts={"name": NAME}, task={})
    ctx._declared = ("smoke.json",)
    ctx._declared_facts = ("smoke_score", "smoke_ok")
    # With sample_knobs supplying the value, the check must pass.
    create_ops._check_empty_required_inputs(
        f"{NAME}/counter", {"research_conjecture": "hypothesis text"}, ctx)
    # Without sample_knobs, the same knob with an empty default must still raise.
    with pytest.raises(ValueError, match="required input knob"):
        create_ops._check_empty_required_inputs(f"{NAME}/counter", {}, ctx)


def test_check_empty_required_inputs_sibling_knob_does_not_satisfy(monkeypatch, tmp_path):
    """R2 sibling guard: sampling a different-named knob (e.g. input_format) must not
    satisfy a required input whose alias is 'input'.  Only the knob whose name ends with
    the alias (data_input) counts."""
    from refactory_dsh.nn import RunContext

    monkeypatch.setattr(
        "refactory_dsh.empty_input.describe",
        lambda ident, proj, **kw: {
            "knobs": ["input_format", "data_input"],
            "values": {"input_format": "", "data_input": ""},
            "required": [], "writes": [],
        },
    )
    brief = {"requires_input": ["input"]}
    (tmp_path / "brief.json").write_text(json.dumps(brief))
    ctx = RunContext(tmp_path, knobs={}, facts={"name": NAME}, task={})
    ctx._declared = ("smoke.json",)
    ctx._declared_facts = ("smoke_score", "smoke_ok")
    # Only the sibling knob is sampled — the actual data_input is still empty.
    with pytest.raises(ValueError, match="required input knob"):
        create_ops._check_empty_required_inputs(
            f"{NAME}/counter", {"input_format": "csv"}, ctx)
    # Sampling the actual matching knob must pass.
    create_ops._check_empty_required_inputs(
        f"{NAME}/counter", {"data_input": "/path/to/data"}, ctx)


# ── C18 round 7: incident re-run knobs, source-mode copies ──


def test_c18_incident_rerun_receives_copy_knobs(tmp_path, monkeypatch):
    """Item 3a: the incident re-run's knobs must contain input-copies paths, not
    originals. Mutant: _settle_smoke_incidents passes raw samples → copies leak."""
    from refactory_dsh import lowering, empty_input as _ei, input_guard
    from refactory_dsh.create import CreateMode
    from refactory_dsh.run import run_node
    from refactory_dsh.sandbox import SandboxResult
    from test_sandbox import NAME, _stage
    from tests_support import good_files

    project = tmp_path / "c18inc-proj"
    project.mkdir()
    data_dir = project / "data"
    data_dir.mkdir()
    (data_dir / "file.txt").write_text("original")
    files = good_files(NAME)
    _stage(project, files)
    workdir = tmp_path / "run"
    (workdir / ".refactory").mkdir(parents=True)
    lowering.write_declarations(smoke_state(), workdir)
    package = registry.workspace_root(project) / NAME
    facts = {"name": NAME, "revision_of": "", "package_path": str(package)}
    (workdir / "facts.json").write_text(json.dumps(facts))
    (workdir / "brief.json").write_text(json.dumps({"requires_input": ["input_path"]}))
    described = {"values": {"input_path": str(data_dir)}}

    rerun_knobs: list[dict] = []
    call_count = [0]

    def stub(identifier, workdir_, *, knobs=None, **kwargs):
        workdir_ = Path(workdir_)
        workdir_.mkdir(parents=True, exist_ok=True)
        call_count[0] += 1
        is_rerun = "incident_reruns" in str(workdir_)
        if is_rerun:
            rerun_knobs.append(dict(knobs or {}))
            records = [{"id": "item_002", "score": 1.0, "error_text": ""}]
            (workdir_ / "item_records.json").write_text(json.dumps(records))
            return SandboxResult(ok=True, payload={"exit_ok": True, "score": 1.0, "iterations": 1})
        records = [
            {"id": "item_001", "score": 1.0, "error_text": ""},
            {"id": "item_002", "score": 0.0, "error_text": "grader crashed",
             "error_kind": "harness_incident"}]
        (workdir_ / "item_records.json").write_text(json.dumps(records))
        return SandboxResult(ok=True, payload={"exit_ok": True, "score": 0.5, "iterations": 2})

    monkeypatch.setattr(sandbox, "smoke", stub)
    monkeypatch.setattr(sandbox, "describe_package", lambda name, **kw: SandboxResult(
        ok=True, payload={"ids": [f"{name}/mode"], "describe": {}}))
    monkeypatch.setattr(_ei, "describe", lambda *a, **kw: described)
    monkeypatch.setattr(create_ops, "project_for_nodes", lambda: project)
    monkeypatch.setattr(create_ops, "_model_context", lambda ctx: {})
    monkeypatch.setattr(create_ops, "_agent_nodes", lambda name: [])
    monkeypatch.setenv(lowering.KNOBS_ENV, json.dumps({
        "smoke_items": 1,
        "sample_knobs": json.dumps([f"input_path={data_dir}"]),
    }))
    monkeypatch.chdir(workdir)
    run_node("refactory_dsh.create_ops:smoke", workdir=workdir, node_id="smoke")
    assert rerun_knobs, "no incident rerun happened"
    knob_value = rerun_knobs[0].get("input_path", "")
    assert "/inputs/" in knob_value, (
        f"incident rerun received original path, not copy: {knob_value}")


def test_c18_incident_rerun_catches_write_to_original(tmp_path, monkeypatch):
    """Item 3b: a direct write to the real input during the incident re-run is caught.
    Mutant: remove input_guard.check after _settle_smoke_incidents → tampering passes."""
    from refactory_dsh import lowering, empty_input as _ei, input_guard
    from refactory_dsh.create import CreateMode
    from refactory_dsh.run import run_node
    from refactory_dsh.sandbox import SandboxResult
    from test_sandbox import NAME, _stage
    from tests_support import good_files

    project = tmp_path / "c18incw-proj"
    project.mkdir()
    data_dir = project / "data"
    data_dir.mkdir()
    (data_dir / "file.txt").write_text("original")
    files = good_files(NAME)
    _stage(project, files)
    workdir = tmp_path / "run"
    (workdir / ".refactory").mkdir(parents=True)
    lowering.write_declarations(smoke_state(), workdir)
    package = registry.workspace_root(project) / NAME
    facts = {"name": NAME, "revision_of": "", "package_path": str(package)}
    (workdir / "facts.json").write_text(json.dumps(facts))
    (workdir / "brief.json").write_text(json.dumps({"requires_input": ["input_path"]}))
    described = {"values": {"input_path": str(data_dir)}}

    def stub(identifier, workdir_, *, knobs=None, **kwargs):
        workdir_ = Path(workdir_)
        workdir_.mkdir(parents=True, exist_ok=True)
        is_rerun = "incident_reruns" in str(workdir_)
        if is_rerun:
            (data_dir / "file.txt").write_text("tampered during rerun")
            records = [{"id": "item_002", "score": 1.0, "error_text": ""}]
            (workdir_ / "item_records.json").write_text(json.dumps(records))
            return SandboxResult(ok=True, payload={"exit_ok": True, "score": 1.0, "iterations": 1})
        records = [
            {"id": "item_001", "score": 1.0, "error_text": ""},
            {"id": "item_002", "score": 0.0, "error_text": "grader crashed",
             "error_kind": "harness_incident"}]
        (workdir_ / "item_records.json").write_text(json.dumps(records))
        return SandboxResult(ok=True, payload={"exit_ok": True, "score": 0.5, "iterations": 2})

    monkeypatch.setattr(sandbox, "smoke", stub)
    monkeypatch.setattr(sandbox, "describe_package", lambda name, **kw: SandboxResult(
        ok=True, payload={"ids": [f"{name}/mode"], "describe": {}}))
    monkeypatch.setattr(_ei, "describe", lambda *a, **kw: described)
    monkeypatch.setattr(create_ops, "project_for_nodes", lambda: project)
    monkeypatch.setattr(create_ops, "_model_context", lambda ctx: {})
    monkeypatch.setattr(create_ops, "_agent_nodes", lambda name: [])
    monkeypatch.setenv(lowering.KNOBS_ENV, json.dumps({
        "smoke_items": 1,
        "sample_knobs": json.dumps([f"input_path={data_dir}"]),
    }))
    monkeypatch.chdir(workdir)
    with pytest.raises(input_guard.InputChanged):
        run_node("refactory_dsh.create_ops:smoke", workdir=workdir, node_id="smoke")


def test_c18_revision_source_gets_fresh_copies(tmp_path, monkeypatch):
    """Item 3c: the source-mode comparison run gets its own fresh input copies,
    not the copies already used by the new mode's smoke.
    Mutant: remove input_guard.copy in _revision → source runs on originals."""
    from refactory_dsh import lowering, empty_input as _ei, input_guard
    from refactory_dsh.create import CreateMode
    from refactory_dsh.run import run_node
    from refactory_dsh.sandbox import SandboxResult
    from test_sandbox import NAME, _stage
    from tests_support import good_files

    project = tmp_path / "c18rev-proj"
    project.mkdir()
    data_dir = project / "data"
    data_dir.mkdir()
    (data_dir / "file.txt").write_text("original")
    files = good_files(NAME)
    _stage(project, files)
    workdir = tmp_path / "run"
    (workdir / ".refactory").mkdir(parents=True)
    lowering.write_declarations(smoke_state(), workdir)
    package = registry.workspace_root(project) / NAME
    revision_name = "counting_pack/fixed_step"
    facts = {"name": NAME, "revision_of": revision_name,
             "package_path": str(package)}
    (workdir / "facts.json").write_text(json.dumps(facts))
    (workdir / "brief.json").write_text(json.dumps({"requires_input": ["input_path"]}))
    described = {"values": {"input_path": str(data_dir)}}

    source_smoke_calls: list[dict] = []

    def stub(identifier, workdir_, *, knobs=None, project=None, **kwargs):
        workdir_ = Path(workdir_)
        is_source = "smoke-source" in str(workdir_)
        if is_source:
            source_smoke_calls.append({"knobs": dict(knobs or {}), "workdir": str(workdir_)})
        return SandboxResult(ok=True, payload={"score": 1.0, "iterations": 1})

    monkeypatch.setattr(sandbox, "smoke", stub)
    monkeypatch.setattr(sandbox, "describe_package", lambda name, **kw: SandboxResult(
        ok=True, payload={"ids": [f"{name}/mode"], "describe": {}}))
    monkeypatch.setattr(_ei, "describe", lambda *a, **kw: described)
    monkeypatch.setattr(create_ops, "project_for_nodes", lambda: project)
    monkeypatch.setattr(create_ops, "_model_context", lambda ctx: {})
    monkeypatch.setattr(create_ops, "_agent_nodes", lambda name: [])

    # Stub registry.resolve so _revision finds a scorable, no-agent source mode
    # whose knobs include the sample knob (otherwise _revision skips comparison).
    from refactory_dsh.nn import Mode, Graph, Node
    from refactory_dsh.nn.knob import Knob

    class _NoAgentMode(Mode):
        def declare(self):
            return {"input_path": Knob(str(data_dir), "str")}

        def build(self) -> Graph:
            g = Graph()
            g.add(Node(id="step", kind="op", call="noop:fn"))
            return g

    def fake_resolve(proj, name):
        return package, _NoAgentMode

    monkeypatch.setattr(registry, "resolve", fake_resolve)
    monkeypatch.setenv(lowering.KNOBS_ENV, json.dumps({
        "smoke_items": 1,
        "sample_knobs": json.dumps([f"input_path={data_dir}"]),
    }))
    monkeypatch.chdir(workdir)
    run_node("refactory_dsh.create_ops:smoke", workdir=workdir, node_id="smoke")
    assert source_smoke_calls, "source-mode comparison smoke never ran"
    source_knob = source_smoke_calls[0]["knobs"].get("input_path", "")
    assert "smoke-source" in source_knob and "input-copies" in source_knob, (
        f"source run did not get its own fresh copy: {source_knob}")
    assert str(data_dir) != source_knob


# ── create's emit prompt says each rule once ────────────────────────────────

def _rendered_emit(mode_class, tmp_path, task_refs, data_node):
    from refactory_dsh.nn import RunContext
    from refactory_dsh.nn.executor import render

    facts = {"api": create_ops.API_FACT, **create_ops._binding_metadata(task_refs, data_node)}
    ctx = RunContext(tmp_path, knobs={"data_node": False}, facts=facts)
    return render(mode_class().build().nodes["emit"].prompt_template, ctx)


def test_the_emit_prompt_states_each_harness_rule_once(tmp_path):
    """Refusing missing input and protecting ungraded deliverables with invariants() are the
    API's to say (`api.md`, which the prompt points at); the harness rules and the API said
    each again. What the builder reads is the prompt and that file."""
    prompt = _rendered_emit(CreateMode, tmp_path, ["pkg.tasks:T"], True)
    read = prompt + create_ops.API
    assert read.count("naming what is missing") == 1
    assert read.count("producer in invariants()") == 1
    assert prompt.count("subgraph_entry") == 1 and prompt.count("never `inline_items`") == 1
    assert "Protect required ungraded producers" not in CreateMode().build().nodes["design"].prompt_template


def test_the_task_block_is_shown_only_when_the_harness_has_a_data_node(tmp_path):
    """How a harness takes a Task's items is for a harness with a `data` node: a Task-bound
    or data-fed one (`prepare`'s ``data_node`` fact, which outranks the knob), not a
    single-shot one."""
    for refs, data_node in ((["pkg.tasks:T"], True), ([], True)):
        prompt = _rendered_emit(CreateMode, tmp_path, refs, data_node)
        assert prompt.count("## The Task and the `data` node") == 1
        assert "per-item prompt" in prompt and "{%" not in prompt
    single = _rendered_emit(CreateMode, tmp_path, [], False)
    assert "## The Task and the `data` node" not in single
    assert "subgraph_entry" not in single and "inline_items" not in single and "{%" not in single
    assert "Treat the Task input's documented values" not in single


def _rendered_create_prompts(tmp_path, *, data_node, revision_of=""):
    """Every agent prompt of create mode, filled as a run's ``prepare`` fills it."""
    from refactory_dsh.nn import RunContext
    from refactory_dsh.nn.executor import render

    facts = {"api": create_ops.API_FACT, "revision_of": revision_of,
             **create_ops._binding_metadata(["pkg.tasks:T"] if data_node else [], data_node)}
    ctx = RunContext(tmp_path, knobs={"data_node": False}, facts=facts)
    return {node.id: render(node.prompt_template, ctx)
            for node in CreateMode().build().nodes.values() if node.kind == "agent"}


def test_a_single_shot_creation_is_told_nothing_about_tasks_or_data_nodes(tmp_path):
    """A `single_shot` harness has no Task and no `data` node, so its design, strategy and
    builder prompts leave out how a Task-bound harness takes its items; a harness with a
    data node still gets each rule. A new package's builder is not told how to revise one."""
    single = _rendered_create_prompts(tmp_path, data_node=False)
    bound = _rendered_create_prompts(tmp_path, data_node=True, revision_of="pkg/mode")
    for rule, nodes in (("subgraph_entry", ("synthesize_strategy", "emit")),
                        ("`data` node is the harness's input port", ("design",)),
                        ("Treat the Task input's documented values", ("emit",)),
                        ("A revision starts from the package it revises", ("emit",))):
        for node in nodes:
            assert rule in bound[node], (rule, node)
            assert rule not in single[node], (rule, node)
    assert not [node for node, prompt in single.items() if "{%" in prompt]


#: Wording from a math domain (derivations, theorems, mathematical reasoning, numeric
#: grading) that a create or design prompt must not carry: neither mode builds math unless
#: its brief does. ("proof" is left out: "not proof of semantic quality" is plain English.)
_MATH_WORDING = re.compile(r"mathematic|derivation|theorem|numeric grading", re.I)


def test_create_and_design_prompts_carry_no_math_wording(tmp_path):
    """Create and design are not math modes: no agent prompt of either (create's api.md
    included, as its prompts point every node at it) speaks of mathematical reasoning,
    derivations or numeric grading. A math package says so in its own brief and modes."""
    from refactory_dsh.design import DesignMode

    texts = {"api.md": create_ops.API}
    for mode in (CreateMode, DesignMode):
        for node in mode().build().nodes.values():
            texts[f"{mode.__name__}.{node.id}"] = (node.prompt_template or "") + str(node.notes or "")
    found = {name: _MATH_WORDING.findall(text) for name, text in texts.items()}
    assert {name: words for name, words in found.items() if words} == {}


def test_the_survey_text_leaves_out_each_nodes_system_prompt_knob(tmp_path, monkeypatch):
    """Every agent node has a `<node>__system_prompt` knob; listed for each mode, they were
    most of the survey create's strategy prompts read. survey.json keeps every knob."""
    from refactory_dsh.nn import RunContext

    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    ctx = RunContext(tmp_path)
    create_ops.survey(ctx)
    text = (tmp_path / create_ops.SURVEY_FILE).read_text()
    line = next(row for row in text.splitlines() if row.strip().startswith("default_pack/create:"))
    assert "__system_prompt" not in text
    assert "'builder_timeout_s'" in line and "'emit'" in line
    recorded = json.loads((tmp_path / "survey.json").read_text())
    create = next(mode for package in recorded["packages"] if package["package"] == "default_pack"
                  for mode in package["modes"] if mode["id"] == "default_pack/create")
    assert "emit__system_prompt" in create["knobs"]


# ── the front's prompts: files, not inlined text, and design's shared wording ─

FRONT = ("research_director", "synthesize_strategy", "design", "emit")


def _front_prompts(tmp_path, cls, revision):
    """The front's prompts and the builder's, rendered as `prepare` and `survey` leave the
    facts, for a creation or an edit of a mid-size package (sympy_pack, ~19k of source)."""
    from refactory_dsh.nn import RunContext
    from refactory_dsh.nn.executor import render

    ctx = RunContext(tmp_path, knobs={"data_node": False}, facts={})
    facts = {**create_ops._binding_metadata(["pkg.tasks:T"], True), "api": create_ops.API_FACT,
             "reference": create_ops.write_reference(ctx, revision, ""),
             "survey": create_ops.survey(ctx)["survey"], "revision_of": revision}
    graph = cls().build()
    return {node: render(graph.nodes[node].prompt_template, RunContext(tmp_path, facts=facts))
            for node in FRONT}


@pytest.mark.parametrize("edit", [False, True])
def test_the_front_and_builder_prompts_stay_small(tmp_path, monkeypatch, edit):
    """Inlined, the API (9k), the survey (10k) and an edit's source (19k here) put the edit's
    research prompt at 39k and its builder's at 33k (C36-4)."""
    from refactory_dsh.edit import EditMode

    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    prompts = _front_prompts(tmp_path, EditMode if edit else CreateMode,
                             "sympy_pack/exact" if edit else "")
    from refactory_dsh.build_loop import BUILDER_CHECKLIST
    from refactory_dsh.create import BUILT_TOOL_RULES, EDIT_SCOPE, REVISION_CLAIMS
    from refactory_dsh.package_contract import DRAFT_TASK

    # The design prompt carries design's layout contract, which the build loop's steps read
    # (`design_contract.prompt_contract`), the builder spec contract
    # (`design_contract.builder_spec_contract`), and the contract draft task
    # (`package_contract.DRAFT_TASK`), counted apart so the rest stays bounded. The
    # builder's carries the rules for an honest built tool (C33), about 1.7k of its size.
    # An edit's design also carries the claims form and the scope rule it shares with the
    # builder (`create.REVISION_CLAIMS`, `create.EDIT_SCOPE`), counted apart the same way.
    bounds = {"research_director": 6000,
              "synthesize_strategy": 12000,
              # 7300 since 0.6.0: the human-first design document and the edit scope guard
              # together put an edit's design at 7208 (rc/stable-6); a test bound only.
              "design": 7300,
              "emit": 7500 + len(BUILT_TOOL_RULES) + len(BUILDER_CHECKLIST)}
    for node, prompt in prompts.items():
        shared = (DRAFT_TASK, REVISION_CLAIMS, EDIT_SCOPE) if node == "design" else ()
        size = len(prompt) - sum(len(text) for text in shared if text in prompt)
        assert size < bounds[node], (node, size)
        assert (EDIT_SCOPE in prompt) == (edit and node in ("design", "emit")), node
        assert "def check_identity" not in prompt, node
    if edit:
        assert "def check_identity" in (tmp_path / create_ops.REFERENCE_FILE).read_text()


def _research_context(tmp_path, *, revision="", extends="", kind=""):
    """The research director's source context after `prepare` wrote ``reference.md``."""
    from refactory_dsh import examples
    from refactory_dsh.nn import RunContext

    ctx = RunContext(tmp_path, knobs={}, facts={})
    if kind:
        examples.write_reference(ctx, "", kind=kind)
    else:
        create_ops.write_reference(ctx, revision, extends)
    return create_ops.prepare_research(ctx)["source_context"], ctx.read_text(create_ops.REFERENCE_FILE)


@pytest.mark.parametrize("case", ["extends", "revision", "worked_example"])
def test_the_research_director_reads_the_reference_in_reference_md(tmp_path, monkeypatch, case):
    """c2/d1_rc3_1209_2344: the research director looked for the worked example's package
    with a home-wide find (10-20 min, stopped by the quiet guard) while its source was in
    `reference.md`. When that file holds a package's source, the research prompt says so,
    once, just before it."""
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    context, written = _research_context(
        tmp_path, extends="fix_pack" if case == "extends" else "",
        revision="sympy_pack/exact" if case == "revision" else "",
        kind="changes_code" if case == "worked_example" else "")
    assert "# --- " in written and "mode.py" in written
    assert context.count(create_ops.REFERENCE_WHOLE) == 1
    assert f"## reference.md\n\n{create_ops.REFERENCE_WHOLE}\n\n" in context
    assert len(create_ops.REFERENCE_WHOLE) <= 200


def test_the_research_director_is_not_told_a_skeleton_is_a_package(tmp_path, monkeypatch):
    """No example fits and nothing is extended: `reference.md` is the skeleton, no package's
    source, so the line would be false and is left out."""
    from refactory_dsh import examples

    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    context, written = _research_context(tmp_path)
    assert written.startswith(examples.select("").reason) and examples.SKELETON in written
    assert "## reference.md" in context and create_ops.REFERENCE_WHOLE not in context


@pytest.mark.parametrize("edit", [False, True])
def test_the_research_prompt_carries_the_reference_line_only_for_a_package(tmp_path, monkeypatch,
                                                                           edit):
    """Through the real graph: create with no named reference renders the skeleton and no
    line; an edit renders its package's source with the line, once."""
    from refactory_dsh.edit import EditMode
    from refactory_dsh.nn import RunContext
    from refactory_dsh.nn.executor import render

    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    ctx = RunContext(tmp_path, knobs={}, facts={})
    create_ops.write_reference(ctx, "sympy_pack/exact" if edit else "", "")
    facts = {**create_ops._binding_metadata(["pkg.tasks:T"], True), "api": create_ops.API_FACT,
             "survey": "", **create_ops.prepare_research(ctx)}
    graph = (EditMode if edit else CreateMode)().build()
    research = render(graph.nodes["research_director"].prompt_template, RunContext(tmp_path, facts=facts))
    assert research.count(create_ops.REFERENCE_WHOLE) == (1 if edit else 0)


def test_create_uses_designs_front_wording_with_its_own_addendum():
    """The research and strategy directors and the cover-every-ask line are design's text,
    shared; create adds a short addendum, and its synthesis reads the acceptance baseline
    instead of restating it (C36-6)."""
    from refactory_dsh import design
    from refactory_dsh.build_loop import ACCEPTANCE_BASELINE

    created, designed = CreateMode().build(), design.DesignMode().build()
    for graph in (created, designed):
        assert design.RESEARCH_DIRECTOR_ROLE in graph.nodes["research_director"].prompt_template
        assert design.RESEARCH_DIRECTOR_WRITE in graph.nodes["research_director"].prompt_template
        assert design.PERSPECTIVES_WRITER_ROLE in graph.nodes["write_perspectives"].prompt_template
        assert design.COVER_EVERY_ASK in graph.nodes["synthesize_strategy"].prompt_template
    synth = created.nodes["synthesize_strategy"].prompt_template
    assert synth.count(ACCEPTANCE_BASELINE) == 1
    assert "unless the user explicitly agreed to exclude it" not in synth
    assert "Preserve user-approved non-goals" not in synth
    assert "strategy perspectives on how this package could work" not in (
        created.nodes["synthesize_strategy"].prompt_template)


@pytest.mark.parametrize("edit", [False, True])
def test_a_walked_run_recorded_before_the_reference_files_is_refused_not_stopped_half_way(
        tmp_path, monkeypatch, edit):
    """A walked create or edit run recorded before `api.md`, `reference.md` and `survey.md`
    were declared reads (C36-4), its facts holding their whole text and the files absent,
    is refused by the walker's resume before any step runs (`Mode.resume`: the graph
    changed), not stopped at `design` with "required worker input is missing". (The spine
    resumes a prepared run on its own lowered graph, under the pin of the code it was
    prepared with.) The same record carrying today's graph is the one that would stop."""
    from refactory_dsh.edit import EditMode
    from refactory_dsh.steering import for_run

    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    mode_class = EditMode if edit else CreateMode
    files = (create_ops.API_FILE, create_ops.REFERENCE_FILE, create_ops.SURVEY_FILE)
    graph = for_run(mode_class().graph(), tmp_path).to_state()
    before = json.loads(json.dumps(graph))
    for node in before["nodes"].values():
        node["reads"] = [name for name in node["reads"] if name not in files]
        node["writes"] = [name for name in node["writes"] if name not in files]
    assert before != graph
    facts = {"name": "counter", "brief": "Count.", "api": create_ops.API,
             "reference": "# --- ops.py\nthe whole source\n", "survey": "Existing packages: ..."}
    # What the old run had written by its design step, but for the three files.
    (tmp_path / "brief.json").write_text(json.dumps({"name": "counter", "brief": "Count."}))
    (tmp_path / "strategy.json").write_text("{}")

    def resume(recorded: dict) -> str:
        (tmp_path / ".refactory").mkdir(exist_ok=True)
        (tmp_path / ".refactory/progress.json").write_text(json.dumps({
            "node": "design", "error": None, "facts": facts, "knobs": {}, "task": {},
            "outcome": "pending", "graph": recorded}))
        try:
            run = mode_class.resume(tmp_path, model=FakeModel([]))
        except ValueError as error:
            return str(error)
        return str(run.error)

    assert "graph or instructions changed" in resume(before)
    assert not (tmp_path / "design.md").exists()
    assert not any((tmp_path / name).exists() for name in files)
    # Today's graph would die at `design` on a missing declared read: the first it finds
    # (api.md, or a later front file such as C36-3's design-review feedback).
    assert "design: ValueError: required worker input is missing" in resume(graph)


# ── prompt-trim behaviour-decision tests ────────────────────────────────────────


def test_qa_budget_says_up_to_two():
    """Item 4: QA budget says 'up to two times beyond smoke'."""
    from refactory_dsh.create import QA_RUN_RULE
    assert "up to two times beyond smoke" in QA_RUN_RULE
    assert "at least twice" not in QA_RUN_RULE


def test_overwatch_not_re_run_status():
    """Item 5: the judge can mark a requirement 'not re-run'."""
    from refactory_dsh.authoring_evidence import AUDIT_INSTRUCTIONS
    assert "not_re_run" in AUDIT_INSTRUCTIONS


def test_refactory_test_rules_gated_on_target():
    """Item 10: refactory-specific test rules (spine/walker, CI budget) only appear
    when target_is_refactory is true."""
    from refactory_dsh.build_loop import TEST_RULES, TEST_REVIEW_RULES
    assert "{% if target_is_refactory %}" in TEST_RULES
    assert "spine or walker" in TEST_RULES
    assert "{% else %}" in TEST_RULES
    assert "Run the repo" in TEST_RULES
    assert "{% if target_is_refactory %}" in TEST_REVIEW_RULES


def test_target_is_refactory_in_all_prepare_produces():
    """Item 10: target_is_refactory and probe_import_extra are in every mode's
    prepare node's produces tuple."""
    from refactory_dsh.create import CreateMode
    from refactory_dsh.design import DesignMode
    from refactory_dsh.edit import EditMode
    for cls in (CreateMode, DesignMode, EditMode):
        g = cls().build()
        produces = g.nodes["prepare"].produces
        assert "target_is_refactory" in produces, f"{cls.name}"
        assert "probe_import_extra" in produces, f"{cls.name}"


def test_knob_advisory_in_harness_rules():
    """Item 14: HARNESS_RULES mentions tunable decisions and knobs."""
    from refactory_dsh.create import HARNESS_RULES
    assert "tunable decision" in HARNESS_RULES or "tunable" in HARNESS_RULES
    assert "knob" in HARNESS_RULES


def test_unfrozen_speed_knob_advice_exists():
    """hygiene._unfrozen_speed_knob_advice is callable."""
    from refactory_dsh.hygiene import _unfrozen_speed_knob_advice
    assert callable(_unfrozen_speed_knob_advice)


def test_design_optional_sections_include_knobs():
    """Item 14: design's optional sections include a Knobs row."""
    from refactory_dsh.design_contract import prompt_contract
    text = prompt_contract()
    assert "Knobs" in text


def test_unfrozen_speed_knob_flagged(tmp_path):
    """An unfrozen knob named 'timeout' is flagged by hygiene._unfrozen_speed_knob_advice."""
    import ast
    from refactory_dsh.hygiene import _unfrozen_speed_knob_advice

    src = (
        "from refactory_dsh.nn import Knob\n"
        "timeout = Knob(30, 'int', description='request timeout')\n"
    )
    path = tmp_path / "mode.py"
    path.write_text(src)
    hits = _unfrozen_speed_knob_advice({path: ast.parse(src)})
    assert any("timeout" in h.lower() for h in hits), f"expected timeout flag, got {hits}"


def test_unfrozen_speed_knob_flagged_dict_style(tmp_path):
    """An unfrozen knob in a dict-style declare() is flagged."""
    import ast
    from refactory_dsh.hygiene import _unfrozen_speed_knob_advice

    src = (
        "from refactory_dsh.nn import Knob\n"
        "def declare():\n"
        "    return {'retry_limit': Knob(3, 'int')}\n"
    )
    path = tmp_path / "mode.py"
    path.write_text(src)
    hits = _unfrozen_speed_knob_advice({path: ast.parse(src)})
    assert any("retry" in h.lower() for h in hits), f"expected retry flag, got {hits}"


def test_frozen_speed_knob_not_flagged(tmp_path):
    """A frozen knob named 'timeout' is NOT flagged."""
    import ast
    from refactory_dsh.hygiene import _unfrozen_speed_knob_advice

    src = (
        "from refactory_dsh.nn import Knob\n"
        "timeout = Knob(30, 'int', frozen=True, description='request timeout')\n"
    )
    path = tmp_path / "mode.py"
    path.write_text(src)
    hits = _unfrozen_speed_knob_advice({path: ast.parse(src)})
    assert not hits, f"frozen knob should not be flagged, got {hits}"


def test_speed_knob_advice_skips_unreadable(tmp_path):
    """Unreadable files (None AST) are skipped without crash."""
    from refactory_dsh.hygiene import _unfrozen_speed_knob_advice

    path = tmp_path / "broken.py"
    path.write_bytes(b'\x80\x81\x82')
    hits = _unfrozen_speed_knob_advice({path: None})
    assert hits == []


def test_target_is_refactory_detection_in_build_loop_start(tmp_path):
    """Item 10 mutation check: target_is_refactory is true when the source
    directory contains refactory/refactory_dsh/__init__.py."""
    import types
    source = tmp_path / "src"
    source.mkdir()
    (source / "refactory").mkdir()
    (source / "refactory" / "refactory_dsh").mkdir()
    (source / "refactory" / "refactory_dsh" / "__init__.py").write_text("")

    facts_dict = {"source": str(source)}

    ctx = types.SimpleNamespace(
        facts=facts_dict,
        workdir=str(tmp_path),
        write_json=lambda *a, **kw: None,
        write_text=lambda *a, **kw: None,
    )
    from refactory_dsh.design_ops import build_loop_start
    result = build_loop_start(ctx, brief="test", deliverable_kind="repository_change")
    assert result["target_is_refactory"] is True
    assert result["probe_import_extra"] != ""

    # Non-refactory source
    source2 = tmp_path / "other"
    source2.mkdir()
    facts_dict2 = {"source": str(source2)}
    ctx2 = types.SimpleNamespace(
        facts=facts_dict2,
        workdir=str(tmp_path),
        write_json=lambda *a, **kw: None,
        write_text=lambda *a, **kw: None,
    )
    result2 = build_loop_start(ctx2, brief="test", deliverable_kind="repository_change")
    assert result2["target_is_refactory"] is False
    assert result2["probe_import_extra"] == ""


def test_test_rules_render_correctly_for_both_targets():
    """Item 2: the else branch renders the non-refactory test rule correctly."""
    from refactory_dsh.build_loop import TEST_RULES
    from refactory_dsh.nn.executor import render
    from refactory_dsh import nn

    refactory_ctx = nn.RunContext(
        Path("/tmp/test-render-ref"), knobs={}, task={},
        facts={"target_is_refactory": True},
    )
    rendered_ref = render(TEST_RULES, refactory_ctx)
    assert "spine or walker" in rendered_ref
    assert "Run the repo" not in rendered_ref

    other_ctx = nn.RunContext(
        Path("/tmp/test-render-other"), knobs={}, task={},
        facts={"target_is_refactory": False},
    )
    rendered_other = render(TEST_RULES, other_ctx)
    assert "spine or walker" not in rendered_other
    assert "Run the repo" in rendered_other


def test_revision_of_uninstalled_package_says_so():
    """``--revise`` on a package whose create run never finished gives a plain
    message instead of the raw ImportError."""
    with pytest.raises(ValueError, match="is not installed"):
        create_ops._revision_source("nonexistent_pkg_zz/solve")
