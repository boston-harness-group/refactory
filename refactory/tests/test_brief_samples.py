"""The plan takes each input's sample from the brief, and the smoke runs on it.

c1_1129_2130: the brief named the sample repo and report, but the smoke only took
samples from `--sample`, so it refused ("required input knob 'target' is empty"),
the builder hardcoded the sample paths as knob defaults and stopped declaring
`target`, and the input guard never watched the folder the mode then git-initialised.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from refactory_dsh import create_ops, input_guard

BRIEF = ("write a regression test. the sample repo is in /data/fixtures/c1/repo and "
         "the first report is /data/fixtures/c1/reports/B1.txt.")


class _Ctx:
    def __init__(self, workdir: Path, brief: dict, knobs: dict | None = None):
        self.workdir = workdir
        workdir.mkdir(parents=True, exist_ok=True)
        self.facts: dict[str, str] = {}
        self.knobs = knobs or {}
        self.write_json("brief.json", brief)

    def knob(self, name, default=None):
        return self.knobs.get(name, default)

    def read_json(self, name, default=None):
        path = self.workdir / name
        return json.loads(path.read_text()) if path.exists() else default

    def write_json(self, name, payload):
        (self.workdir / name).write_text(json.dumps(payload))

    def set_fact(self, name, value):
        self.facts[name] = value

    def read_text(self, name):
        return (self.workdir / name).read_text()

    def write_text(self, name, text):
        (self.workdir / name).write_text(text)

    def exists(self, name):
        return (self.workdir / name).exists()


def _strategy(inputs, samples):
    return json.dumps({"chosen": "a", "inputs": inputs, "samples": samples})


def test_the_plan_keeps_only_samples_the_brief_gives_for_declared_inputs(tmp_path):
    ctx = _Ctx(tmp_path / "run", {"name": "n", "brief": BRIEF})
    create_ops._adopt_strategy_inputs(ctx, _strategy(
        ["target", "bug_report", "notes"],
        {"target": "/data/fixtures/c1/repo",
         "bug_report": "/data/fixtures/c1/reports/B1.txt",
         "notes": "/data/invented/notes.txt",          # not in the brief: invented
         "extra": "/data/fixtures/c1/repo"}))           # not a declared input

    brief = ctx.read_json("brief.json")
    assert brief["requires_input"] == ["target", "bug_report", "notes"]
    assert brief["samples"] == {"target": "/data/fixtures/c1/repo",
                                "bug_report": "/data/fixtures/c1/reports/B1.txt"}
    fact = ctx.facts["requires_input"]
    assert "`target` = `/data/fixtures/c1/repo`" in fact
    assert "Do not use them as knob defaults" in fact
    assert "invented" not in fact


def test_a_reloop_plan_without_samples_drops_the_earlier_ones(tmp_path):
    ctx = _Ctx(tmp_path / "run", {"name": "n", "brief": BRIEF})
    create_ops._adopt_strategy_inputs(ctx, _strategy(["target"], {"target": "/data/fixtures/c1/repo"}))
    create_ops._adopt_strategy_inputs(ctx, _strategy(["target"], {}))
    assert "samples" not in ctx.read_json("brief.json")
    create_ops._adopt_strategy_inputs(ctx, _strategy(["target"], {"target": "/data/fixtures/c1/repo"}))
    create_ops._adopt_strategy_inputs(ctx, _strategy([], {}))
    assert "samples" not in ctx.read_json("brief.json")


def test_inputs_from_the_flag_still_take_the_plans_samples(tmp_path):
    ctx = _Ctx(tmp_path / "run", {"name": "n", "brief": BRIEF, "requires_input": ["target"],
                                  "requires_input_source": "--input"})
    create_ops._adopt_strategy_inputs(ctx, _strategy(
        ["repo"], {"target": "/data/fixtures/c1/repo", "repo": "/data/fixtures/c1/repo"}))
    brief = ctx.read_json("brief.json")
    assert brief["requires_input"] == ["target"]
    assert brief["samples"] == {"target": "/data/fixtures/c1/repo"}


def test_the_persons_sample_wins_over_the_briefs(tmp_path):
    ctx = _Ctx(tmp_path / "run",
               {"name": "n", "brief": BRIEF,
                "samples": {"target": "/data/fixtures/c1/repo",
                            "bug_report": "/data/fixtures/c1/reports/B1.txt"}},
               knobs={"sample_knobs": json.dumps(["bug_report=/mine/B9.txt"])})
    assert create_ops._smoke_samples(ctx) == {"target": "/data/fixtures/c1/repo",
                                             "bug_report": "/mine/B9.txt"}


def test_an_empty_knob_is_not_filled_from_facts(tmp_path):
    """An empty-default knob must NOT be filled from ctx.facts: facts["target"] is the
    package-repo scaffold, an empty directory. The smoke and model-run check use the
    brief's samples, never the outer run's facts."""
    ctx = _Ctx(tmp_path / "run", {"name": "n", "brief": BRIEF})
    ctx.facts["target"] = "/scaffold/package-repo"
    ctx.facts["check"] = "python -m pytest"
    samples = create_ops._smoke_samples(ctx)
    assert "target" not in samples, "facts must not leak into smoke samples"
    assert "check" not in samples


def _project_with_package(tmp_path: Path) -> Path:
    project = tmp_path / "proj"
    (project / ".factory" / "packages" / "p").mkdir(parents=True)
    return project


def test_an_undeclared_knob_defaulting_to_a_folder_of_input_is_guarded(tmp_path):
    project = _project_with_package(tmp_path)
    repo = project / "sample-repo"
    repo.mkdir()
    (repo / "money.py").write_text("x = 1\n")
    (project / "settings.toml").write_text("a = 1\n")
    (project / "out").mkdir()
    described = {"writes": ["out"], "values": {
        "target": str(repo),                                      # undeclared folder: guarded
        "check": "python -m pytest",                              # a setting
        "settings": str(project / "settings.toml"),               # a file: left alone
        "pkg_dir": str(project / ".factory" / "packages" / "p"),  # the package's own
        "here": str(project),                                     # the project itself
        "out": "out",                                             # a path the graph writes
        "python": "/usr/bin",                                     # a system location
        "rng": "/dev",                                            # not under project or home
        "bug_report": str(repo / "money.py"),                     # declared
    }}

    found = input_guard.resolve("p/m", project, described, declared=("bug_report",),
                                run_root=tmp_path / "run")

    assert {(i.name, i.path) for i in found} == {
        ("bug_report", (repo / "money.py").resolve()),
        ("target", repo.resolve()),
    }


def test_the_persons_own_sample_for_an_undeclared_knob_is_left_alone(tmp_path):
    project = _project_with_package(tmp_path)
    out = project / "results"
    out.mkdir()
    found = input_guard.resolve("p/m", project, {"values": {"out": str(out)}},
                                samples={"out": str(out)}, run_root=tmp_path / "run")
    assert found == []


def test_a_cache_folder_is_not_guarded(tmp_path, monkeypatch):
    project = _project_with_package(tmp_path)
    cache = project / "hf-cache"
    (cache / "models").mkdir(parents=True)
    monkeypatch.setenv("HF_HOME", str(cache))
    found = input_guard.resolve("p/m", project, {"values": {"models": str(cache / "models")}},
                                run_root=tmp_path / "run")
    assert found == []


def test_a_folder_too_big_to_copy_is_warned_about_not_copied(tmp_path, monkeypatch):
    from refactory_dsh import target_guard

    project = _project_with_package(tmp_path)
    data = project / "dataset"
    data.mkdir()
    for i in range(4):
        (data / f"{i}.csv").write_text("1\n")
    monkeypatch.setattr(input_guard, "_UNDECLARED_MAX_FILES", 3)
    warned: list[str] = []
    monkeypatch.setattr(target_guard, "warn", warned.append)
    found = input_guard.resolve("p/m", project, {"values": {"data": str(data)}},
                                run_root=tmp_path / "run")
    assert found == []
    assert len(warned) == 1 and "too big" in warned[0] and "'data'" in warned[0]


@pytest.mark.parametrize(("value", "brief", "named"), [
    ("/data/fixtures/c1/repo", "the repo is in /data/fixtures/c1/repo and", True),
    ("/data/fixtures/c1/repo", "the repo is /data/fixtures/c1/repo.", True),
    ("/data/fixtures/c1/repo", "(see /data/fixtures/c1/repo)", True),
    ("/data/fixtures/c1/repo", "the repo is /data/fixtures/c1/repo2 and", False),
    ("/data/fixtures/c1/repo", "the repo is /data/fixtures/c1/repo/sub", False),
    ("B1", "the report is B12.txt", False),
    ("3", "use 30 items", False),
    ("/x/B1.txt", "first /x/B1.txt.gz then", False),
])
def test_a_sample_must_be_named_whole(value, brief, named):
    assert create_ops._named_in(value, brief) is named


from refactory_dsh import repo_change  # noqa: E402


@pytest.mark.parametrize("answer", [
    "===FILE: tests/test_bug.py===\ndef test_x():\n    assert 1\n===END===\n",
    "===FILE: a.py===\nx = 1\n===END FILE===\n\n===FILE: b.py===\ny = 2\n",
    "===FILE: a.py===\nx = 1\n=== end ===",
    "===FILE: a.py===\nx = 1\n===EOF===\n\n\n",
])
def test_an_invented_end_marker_closing_a_block_is_refused(answer):
    with pytest.raises(repo_change.AttemptRefused, match="no end marker"):
        repo_change._emitted(answer, edits=False)


@pytest.mark.parametrize("body", [
    "Title\n=====\n",
    "x = '===ENDING==='\n",
    "# ===END=== of section\n",
    "===ENDPOINT===\n",
    "=== End of report ===\nsigned\n",                       # a footer, then more text
    "cat <<'EOF'\n===END===\nEOF\necho done\n",              # refactory's pre-compact.sh
])
def test_marker_like_text_inside_a_file_is_kept(body):
    files, _e, _d = repo_change._emitted(f"===FILE: README.md===\n{body}", edits=False)
    assert list(files.values()) == [body]


def _smoke_with_brief_sample(tmp_path, monkeypatch, data_dir: Path, project: Path):
    """The smoke (`create_ops.smoke`, as the package check runs it) with the sample only in
    brief.json (no `--sample`), the mode's own default for the input empty: the C1 shape."""
    from refactory_dsh import authoring_evidence as evidence, empty_input as _ei, lowering
    from refactory_dsh import registry, sandbox
    from refactory_dsh.run import run_node
    from refactory_dsh.sandbox import SandboxResult
    from test_sandbox import NAME, _stage
    from tests_support import good_files, smoke_state

    _stage(project, good_files(NAME))
    workdir = tmp_path / "run"
    (workdir / ".refactory").mkdir(parents=True)
    lowering.write_declarations(smoke_state(), workdir)
    package = registry.workspace_root(project) / NAME
    (workdir / "facts.json").write_text(json.dumps(
        {"name": NAME, "revision_of": "", "package_path": str(package)}))
    (workdir / "brief.json").write_text(json.dumps(
        {"brief": f"the data is in {data_dir} today", "requires_input": ["input_path"],
         "samples": {"input_path": str(data_dir)}}))
    knobs_seen: list[dict] = []
    monkeypatch.setattr(sandbox, "smoke", lambda *a, **k: knobs_seen.append(k.get("knobs") or {})
                        or SandboxResult(ok=True, payload={"score": None, "iterations": 1}))
    monkeypatch.setattr(sandbox, "describe_package", lambda name, **kw: SandboxResult(
        ok=True, payload={"ids": [f"{name}/mode"], "describe": {}}))
    monkeypatch.setattr(_ei, "describe", lambda *a, **kw: {"values": {"input_path": ""}})
    monkeypatch.setattr(create_ops, "project_for_nodes", lambda: project)
    monkeypatch.setattr(create_ops, "_model_context", lambda ctx: {})
    monkeypatch.setattr(create_ops, "_agent_nodes", lambda name: [])
    monkeypatch.setattr(evidence, "record", lambda *a, **k: {})
    monkeypatch.setenv(lowering.KNOBS_ENV, json.dumps({"smoke_items": 1}))
    monkeypatch.chdir(workdir)
    run_node("refactory_dsh.create_ops:smoke", workdir=workdir, node_id="smoke")
    return knobs_seen


def test_the_smoke_runs_on_a_copy_of_the_briefs_sample(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    data_dir = project / "sample"
    data_dir.mkdir(parents=True)
    (data_dir / "file.txt").write_text("original")

    knobs_seen = _smoke_with_brief_sample(tmp_path, monkeypatch, data_dir, project)

    assert knobs_seen, "the smoke must run, not refuse an empty required input"
    copied = Path(knobs_seen[0]["input_path"])
    assert copied != data_dir and "input-copies" in copied.parts
    assert (copied / "file.txt").read_text() == "original"


def test_the_empty_input_check_is_given_the_briefs_samples(tmp_path, monkeypatch):
    from refactory_dsh import empty_input, registry, sandbox
    from refactory_dsh.sandbox import SandboxResult

    project = tmp_path / "proj"
    data_dir = project / "sample"
    data_dir.mkdir(parents=True)
    ctx = _Ctx(tmp_path / "run", {"brief": f"data in {data_dir} now",
                                  "requires_input": ["input_path"],
                                  "samples": {"input_path": str(data_dir)}})
    ctx.facts.update({"name": "pkg", "package_path": str(project / "pkg")})
    ctx.write_json("smoke.json", {"mode": "pkg/mode"})
    seen: dict = {}

    def run(identifier, workdir, **kw):
        seen.update(kw)
        return {"status": "pass"}

    monkeypatch.setattr(empty_input, "run", run)
    monkeypatch.setattr(create_ops, "project_for_nodes", lambda: project)
    monkeypatch.setattr(create_ops, "_model_context", lambda ctx: {})
    monkeypatch.setattr(create_ops, "_agent_nodes", lambda name: [])
    monkeypatch.setattr(create_ops, "_smoke_split", lambda ctx: ({}, {}))
    monkeypatch.setattr(sandbox, "describe_package", lambda name, **kw: SandboxResult(
        ok=True, payload={"ids": ["pkg/mode"], "describe": {}}))

    create_ops.check_empty_input(ctx)

    assert seen["samples"] == {"input_path": str(data_dir)}


def test_the_plan_cannot_adopt_a_truncated_sample(tmp_path):
    brief = "the repo is /data/fixtures/c1/repo2 and the report /data/r/B12.txt."
    ctx = _Ctx(tmp_path / "run", {"name": "n", "brief": brief})
    create_ops._adopt_strategy_inputs(ctx, _strategy(
        ["target", "bug_report"],
        {"target": "/data/fixtures/c1/repo", "bug_report": "/data/r/B1"}))
    assert "samples" not in ctx.read_json("brief.json")


def test_required_input_sample_adopted_even_when_not_named_in_brief(tmp_path):
    """When the brief text does not contain the sample path but the input is
    user-declared (--input), the strategy's proposed value is kept so the smoke
    has a value instead of refusing with 'required input knob target is empty'."""
    brief = "Bug B1 (from accounts)\nWhen we split a $100 dinner bill three ways."
    ctx = _Ctx(tmp_path / "run", {"name": "n", "brief": brief,
                                   "requires_input": ["target"],
                                   "requires_input_source": "--input"})
    create_ops._adopt_strategy_inputs(ctx, _strategy(
        ["target"], {"target": "./fixtures/sample"}))
    adopted = ctx.read_json("brief.json")
    assert adopted["samples"] == {"target": "./fixtures/sample"}


def test_required_input_fallback_on_spine_path(tmp_path):
    """Same regression on the fast/spine path: adopt_design_inputs must keep the
    strategy's sample for a --input-declared required input whose value is not
    literally in the brief."""
    from refactory_dsh import fast_ops

    brief = "Bug B1 (from accounts)\nWhen we split a $100 dinner bill three ways."
    ctx = _Ctx(tmp_path / "run", {"name": "n", "brief": brief,
                                   "requires_input": ["target"],
                                   "requires_input_source": "--input"})
    ctx.write_text("strategy.json", _strategy(
        ["target"], {"target": "./fixtures/sample"}))
    fast_ops.adopt_design_inputs(ctx)
    adopted = ctx.read_json("brief.json")
    assert adopted["samples"] == {"target": "./fixtures/sample"}


def test_named_in_sample_still_preferred_over_fallback(tmp_path):
    """When a --input-declared required input's sample IS named in the brief,
    the named-in value wins (not duplicated or overwritten by the fallback loop)."""
    brief = "the repo is /data/fixtures/c1/repo and needs a test."
    ctx = _Ctx(tmp_path / "run", {"name": "n", "brief": brief,
                                   "requires_input": ["target"],
                                   "requires_input_source": "--input"})
    create_ops._adopt_strategy_inputs(ctx, _strategy(
        ["target"], {"target": "/data/fixtures/c1/repo"}))
    adopted = ctx.read_json("brief.json")
    assert adopted["samples"] == {"target": "/data/fixtures/c1/repo"}


def test_a_small_folder_linking_to_a_big_one_is_not_taken_for_small(tmp_path, monkeypatch):
    from refactory_dsh import target_guard

    project = _project_with_package(tmp_path)
    big = tmp_path / "big"
    big.mkdir()
    for i in range(4):
        (big / f"{i}.csv").write_text("1\n")
    small = project / "data"
    small.mkdir()
    (small / "readme.txt").write_text("x\n")
    (small / "all").symlink_to(big, target_is_directory=True)
    monkeypatch.setattr(input_guard, "_UNDECLARED_MAX_FILES", 3)
    warned: list[str] = []
    monkeypatch.setattr(target_guard, "warn", warned.append)
    found = input_guard.resolve("p/m", project, {"values": {"data": str(small)}},
                                run_root=tmp_path / "run")
    assert found == [] and len(warned) == 1


@pytest.mark.parametrize(("value", "brief"), [
    ("/data/repo", "repo:/data/repo and report"),
    ("/data/repo", "the repo is /data/repo/ today"),
    ("/data/repo", "the repo is /data/repo/."),
])
def test_common_spellings_around_a_whole_sample_still_name_it(value, brief):
    assert create_ops._named_in(value, brief)


def test_a_linked_big_file_counts_at_its_target_size(tmp_path, monkeypatch):
    from refactory_dsh import target_guard

    project = _project_with_package(tmp_path)
    big = tmp_path / "big.bin"
    big.write_bytes(b"x" * 2048)
    data = project / "data"
    data.mkdir()
    (data / "big.bin").symlink_to(big)
    monkeypatch.setattr(input_guard, "_UNDECLARED_MAX_BYTES", 1024)
    monkeypatch.setattr(target_guard, "warn", lambda _m: None)
    assert input_guard.resolve("p/m", project, {"values": {"data": str(data)}},
                               run_root=tmp_path / "run") == []


def test_smoke_does_not_use_facts_for_empty_knobs(tmp_path, monkeypatch):
    """When the brief declares no samples and the built mode has a required knob
    with an empty default, the smoke must NOT fill it from ctx.facts["target"]
    (which is the package-repo scaffold). The brief's samples are the only source;
    without them the knob stays empty. (Fix for c1_m8, d2_m8.)"""
    from refactory_dsh import authoring_evidence as evidence, empty_input as _ei, lowering
    from refactory_dsh import registry, sandbox
    from refactory_dsh.run import run_node
    from refactory_dsh.sandbox import SandboxResult
    from test_sandbox import NAME, _stage
    from tests_support import good_files, smoke_state

    project = tmp_path / "proj"
    target = project / "sample-repo"
    target.mkdir(parents=True)
    (target / "file.py").write_text("x = 1\n")

    _stage(project, good_files(NAME))
    workdir = tmp_path / "run"
    (workdir / ".refactory").mkdir(parents=True)
    lowering.write_declarations(smoke_state(), workdir)
    package = registry.workspace_root(project) / NAME
    (workdir / "facts.json").write_text(json.dumps(
        {"name": NAME, "revision_of": "", "package_path": str(package),
         "target": str(target)}))
    (workdir / "brief.json").write_text(json.dumps(
        {"brief": "write a test for the repo", "requires_input": []}))
    knobs_seen: list[dict] = []
    monkeypatch.setattr(sandbox, "smoke", lambda *a, **k: knobs_seen.append(k.get("knobs") or {})
                        or SandboxResult(ok=True, payload={"score": None, "iterations": 1}))
    monkeypatch.setattr(sandbox, "describe_package", lambda name, **kw: SandboxResult(
        ok=True, payload={"ids": [f"{name}/mode"], "describe": {}}))
    monkeypatch.setattr(_ei, "describe", lambda *a, **kw: {
        "values": {"target": ""}, "knobs": ["target"], "required": ["target"]})
    monkeypatch.setattr(create_ops, "project_for_nodes", lambda: project)
    monkeypatch.setattr(create_ops, "_model_context", lambda ctx: {})
    monkeypatch.setattr(create_ops, "_agent_nodes", lambda name: [])
    monkeypatch.setattr(evidence, "record", lambda *a, **k: {})
    monkeypatch.setenv(lowering.KNOBS_ENV, json.dumps({"smoke_items": 1}))
    monkeypatch.chdir(workdir)
    run_node("refactory_dsh.create_ops:smoke", workdir=workdir, node_id="smoke")
    assert knobs_seen, "the smoke should have run"
    assert "target" not in knobs_seen[0], \
        "the target knob must not be filled from ctx.facts (the package-repo scaffold)"


def test_adopt_design_inputs_populates_brief_samples(tmp_path):
    """create_fast's adopt_design_inputs op reads the strategy's inputs and
    samples from strategy.json (the short design's output) and writes them into
    brief.json, so the smoke and model-run check see the brief's sample target."""
    from refactory_dsh import fast_ops

    ctx = _Ctx(tmp_path / "run", {"name": "n", "brief": BRIEF})
    ctx.write_text("strategy.json", _strategy(
        ["target", "bug_report"],
        {"target": "/data/fixtures/c1/repo",
         "bug_report": "/data/fixtures/c1/reports/B1.txt"}))
    fast_ops.adopt_design_inputs(ctx)
    brief = ctx.read_json("brief.json")
    assert brief["requires_input"] == ["target", "bug_report"]
    assert brief["samples"] == {"target": "/data/fixtures/c1/repo",
                                "bug_report": "/data/fixtures/c1/reports/B1.txt"}


def test_adopt_design_inputs_is_a_noop_without_a_strategy(tmp_path):
    """When strategy.json does not exist, adopt_design_inputs leaves
    brief.json untouched."""
    from refactory_dsh import fast_ops

    ctx = _Ctx(tmp_path / "run", {"name": "n", "brief": BRIEF})
    result = fast_ops.adopt_design_inputs(ctx)
    brief = ctx.read_json("brief.json")
    assert "requires_input" not in brief
    assert "samples" not in brief
    assert result == {"requires_input": ""}


def test_adopt_design_inputs_does_not_auto_answer_gate(tmp_path):
    """The op must not write a gate_strategy verdict to the ledger.

    The approval gate is handled by the upfront verdicts mechanism
    (--approve / verdicts={}), not by this op.  An interactive run should
    wait at the gate for the person; a headless run supplies the verdict
    via --approve.  If the op writes a verdict, interactive users never
    get asked.
    """
    from refactory_dsh import fast_ops
    from refactory_dsh.steering import Ledger
    from refactory_dsh.front_end import APPROVAL

    run = tmp_path / "run"
    ctx = _Ctx(run, {"name": "n", "brief": BRIEF})
    graph = {"nodes": {APPROVAL: {"evaluator_type": "user",
                                   "reads": ["design.md", "brief.json"]}}}
    graphs_dir = run / "graphs"
    graphs_dir.mkdir(parents=True)
    (graphs_dir / "fast.graph.json").write_text(json.dumps(graph))
    fast_ops.adopt_design_inputs(ctx)
    ledger = Ledger(run)
    assert ledger.verdicts().get(APPROVAL) is None, \
        "adopt_design_inputs should not write a gate verdict"
