"""The package check's hygiene (C59): a score that measures nothing, knobs nothing reads,
loop limits bound to no knob, a change outside the declared output scope, the 1-based
visit count both runtimes give an op, and the reviewers' probe of unbacked claims.

The packages are the plate modes of `test_empty_input_check`, real and run in the sandbox.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from refactory_dsh import hygiene, nn, package_check
from test_empty_input_check import _CONFIG_KNOBS, REFUSES, plate_files
from test_package_check import _run, plates, project  # noqa: F401  (fixtures)

NAME = "plate_pkg"


# ── a score that measures nothing ───────────────────────────────────────────────────

def _constant(files: dict[str, str], *, unscored: bool = False) -> dict[str, str]:
    mode = files["mode.py"].replace('return float(run.facts["rows"])', "return 1.0")
    if unscored:
        mode = mode.replace('    name = "plate"', '    name = "plate"\n'
                            '    unscored_reason = "a summary is judged by its reader"')
    return {**files, "mode.py": mode}


def test_a_score_that_is_the_same_on_an_empty_run_is_advice(tmp_path, project, plates,
                                                            monkeypatch):
    """C59 review: an honest zero (a report with no findings) equals an empty run's, so a
    constant score is advice for the reviewers, never a refusal."""
    ctx = _run(tmp_path, monkeypatch, _constant(plate_files(NAME, REFUSES)), plates)
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    assert "score() gives 1.0 on the smoke's output and the same on an empty run" in \
        ctx.read_text(hygiene.ADVICE)


def test_a_score_that_reads_the_run_passes_and_an_unscored_mode_is_not_asked(
        tmp_path, project, plates, monkeypatch):
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    assert package_check.check(ctx, attempt="a1").ok
    smoke = ctx.read_json("smoke.json")
    assert smoke["score"] == 3.0 and smoke["degraded_score"] == "error: KeyError"
    assert smoke["scored"] is True and smoke["changed"] is None
    unscored = _run(tmp_path / "u", monkeypatch,
                    _constant(plate_files(NAME, REFUSES), unscored=True), plates)
    assert package_check.check(unscored, attempt="a2").ok


# ── knobs nothing reads, loop limits bound to no knob ────────────────────────────────

def test_a_knob_nothing_reads_is_advice(tmp_path, project, plates, monkeypatch):
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES, knobs=_CONFIG_KNOBS), plates)
    problems = package_check.structural(ctx, package_check.attempt_view(ctx, "a1"))
    assert problems == []
    assert "plate_pkg/plate: no code was found reading knob(s) config, reference" in \
        ctx.read_text(hygiene.ADVICE)


def _package(root: Path, ops: str) -> Path:
    root.mkdir(parents=True)
    (root / "ops.py").write_text(ops)
    return root


GATE = '''
def check(ctx):
    used = int(ctx.facts.get("attempts_used", 0)) + 1
    ctx.set_fact("attempts_used", used)
    return "proceed" if ctx.facts.get("ok") or LIMIT else "reloop"
'''


@pytest.mark.parametrize("limit, flagged", [
    ("used >= 3", True),                                   # a literal limit
    ("ctx.attempt >= 3", True),                            # the visit count, still literal
    ("ctx.attempt >= MAX_ATTEMPTS", True),                 # a module constant
    ("used >= int(ctx.knob('attempts', 3))", False),       # bound to a knob
    ("used >= 3 and bool(ctx.knob('strict', True))", False),  # the gate reads a knob
    ("ctx.attempt >= int(ctx.knob('attempts', 3))", False),
    ("ctx.facts.get('done')", False),                      # no counter: not a retry limit
    ("int(ctx.facts.get('failure_count', 0)) == 0", False),  # a data count, not a limit
    ("int(ctx.facts.get('entry_count', 0)) > 0", False),
    ("len(ctx.facts.get('rows') or []) >= 3", False),      # a number, no counter
])
def test_a_retry_limit_written_in_the_code_is_advice(tmp_path, limit, flagged):
    root = _package(tmp_path / "pkg", "MAX_ATTEMPTS = 3\n" + GATE.replace("LIMIT", limit))
    use = {"pkg/m": {"knobs": ["attempts"], "bound": [],
                     "gates": [["check", "refactory_packages.pkg.ops:check"]]}}
    advice = [line for line in hygiene.knob_advice(root, use) if "gate" in line]
    assert bool(advice) == flagged, advice
    if flagged:
        assert "gate 'check' compares a retry counter with a number in its code" in advice[0]


def test_a_knob_read_by_a_binding_a_prompt_the_code_or_a_helper_is_read(tmp_path):
    root = _package(tmp_path / "pkg", (
        "from refactory_dsh import repo_change\n\n"
        "def run(ctx):\n    found = repo_change.locate(ctx)\n"
        "    step = 'solve'\n    return ctx.knob('depth'), ctx.knob(f'{step}_task')\n"))
    use = {"pkg/m": {"knobs": ["depth", "cap", "style", "idle", "agent__system_prompt",
                               "worktree", "base", "solve_task"],
                     "bound": ["cap", "style"], "gates": []}}
    assert hygiene.knob_advice(root, use) == [
        "pkg/m: no code was found reading knob(s) idle (no ctx.knob, field binding, prompt "
        "slot or platform helper): check each is read"]


# ── the output scope ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("changed, scope, is_diff, refused, advised", [
    (["tests/test_bug.py"], ["tests/"], True, "", ""),
    (["tests/test_bug.py", "explanation.txt"], ["tests/*.py"], True, "explanation.txt, outside", ""),
    (["tests/test_bug.py", "explanation.txt"], ["tests/*.py"], False, "",
     "lie outside the mode's output_scope"),
    (["src/a.py"], [], True, "", "declares no `output_scope`"),
    (["src/a.py"], ["*"], True, "", "allows any path"),
    (None, [], False, "", ""),
])
def test_a_change_stays_in_the_declared_output_scope(tmp_path, changed, scope, is_diff, refused,
                                                     advised):
    ctx = nn.RunContext(tmp_path)
    ctx.write_json("smoke.json", {"score": 1.0, "degraded_score": "error: KeyError",
                                  "scored": True, "changed": changed, "output_scope": scope,
                                  "changed_is_diff": is_diff})
    if refused:
        with pytest.raises(hygiene.Finding, match=refused):
            hygiene.check_smoke(ctx)
        return
    advice = hygiene.check_smoke(ctx)
    assert (advised in " ".join(advice)) if advised else advice == []


# ── the visit count, on both runtimes ────────────────────────────────────────────────

_COUNTED = '''
def step(ctx):
    seen = list(ctx.facts.get("seen") or [])
    seen.append(ctx.attempt)
    ctx.set_fact("seen", seen)
    return {"seen": seen}


def again(ctx):
    return "proceed" if ctx.attempt >= int(ctx.knob("rounds", 3)) else "reloop"
'''


def test_the_walker_gives_each_node_its_visit_from_one(tmp_path, monkeypatch):
    import os

    # The walker runs each op in a child process, which imports the module itself.
    modules = tmp_path / "modules"
    modules.mkdir()
    (modules / "c59_counted.py").write_text(_COUNTED)
    monkeypatch.syspath_prepend(str(modules))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        filter(None, [str(modules), os.environ.get("PYTHONPATH", "")])))

    class Counted(nn.Mode):
        name = "counted"

        @classmethod
        def declare(cls):
            return {"rounds": nn.Knob(3, "int", lo=1, hi=5)}

        def build(self):
            graph = nn.Graph()
            graph.add(nn.Node("step", "op", call="c59_counted:step", produces=("seen",)))
            graph.add(nn.Node("again", "gate", evaluator="c59_counted:again",
                              knobs=("rounds",), max_iterations=5))
            graph.add(nn.Node("done", "op", call="c59_counted:step", produces=("seen",)))
            graph.connect("step", "again")
            graph.connect("again", "step", condition="reloop")
            graph.connect("again", "done", condition="proceed")
            return graph

        def score(self, run):
            return float(len(run.facts.get("seen") or []))

    run = Counted().run(tmp_path / "run")
    assert run.exit_ok, run.error
    # step's visits 1, 2, 3, then done's first.
    assert run.facts["seen"] == [1, 2, 3, 1]


def test_the_spines_node_runner_counts_visits_from_one(tmp_path, monkeypatch):
    from refactory_dsh.lowering import DECLARATIONS
    from refactory_dsh.nn.executor.context import ATTEMPTS_FILE, count_attempt
    from refactory_dsh.run import run_node

    modules = tmp_path / "modules"
    modules.mkdir()
    (modules / "c59_counted.py").write_text(_COUNTED)
    monkeypatch.syspath_prepend(str(modules))
    run = tmp_path / "run"
    (run / DECLARATIONS).parent.mkdir(parents=True, exist_ok=True)
    (run / DECLARATIONS).write_text(json.dumps(
        {"step": {"reads": [], "writes": [], "produces": ["seen"]}}))
    run_node("c59_counted:step", workdir=run, node_id="step")
    facts = run_node("c59_counted:step", workdir=run, node_id="step")
    assert facts["seen"] == [1, 2]
    assert [count_attempt(tmp_path, "check") for _ in range(3)] == [1, 2, 3]
    assert count_attempt(tmp_path, "other") == 1
    assert json.loads((tmp_path / ATTEMPTS_FILE).read_text()) == {"check": 3, "other": 1}


def _count_many(workdir: str, node: str) -> None:
    from refactory_dsh.nn.executor.context import count_attempt

    for _ in range(50):
        count_attempt(Path(workdir), node)


def test_visits_counted_at_once_are_never_lost(tmp_path):
    """C59 review: nodes run at once (a fork's branches, a data node's passes) count
    under one lock, the file replaced whole: 4 processes x 50 visits lose none."""
    import multiprocessing

    from refactory_dsh.nn.executor.context import ATTEMPTS_FILE

    context = multiprocessing.get_context("spawn")
    workers = [context.Process(target=_count_many, args=(str(tmp_path), node))
               for node in ("b", "d", "b", "d")]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(60)
    assert json.loads((tmp_path / ATTEMPTS_FILE).read_text()) == {"b": 100, "d": 100}


def test_the_walker_counts_only_what_the_spine_counts(tmp_path, monkeypatch):
    """The spine's node runner counts ops and function gates; the walker counts the same
    nodes, never an agent's or a person's gate's visit, so both leave the same file."""
    import os

    from refactory_dsh.nn.executor.context import ATTEMPTS_FILE
    from tests_support import FakeModel

    modules = tmp_path / "modules"
    modules.mkdir()
    (modules / "c59_counted.py").write_text(_COUNTED)
    monkeypatch.syspath_prepend(str(modules))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        filter(None, [str(modules), os.environ.get("PYTHONPATH", "")])))

    class Mixed(nn.Mode):
        name = "mixed"

        @classmethod
        def declare(cls):
            return {"rounds": nn.Knob(2, "int", lo=1, hi=5)}

        def build(self):
            graph = nn.Graph()
            graph.add(nn.Node("step", "op", call="c59_counted:step", produces=("seen",)))
            graph.add(nn.Node("think", "agent", prompt_template="Think.", writes=("t.md",)))
            graph.add(nn.Node("again", "gate", evaluator="c59_counted:again",
                              knobs=("rounds",), max_iterations=5))
            graph.connect("step", "think")
            graph.connect("think", "again")
            graph.connect("again", "step", condition="reloop")
            graph.connect("again", "step", condition="proceed")
            return graph

    Mixed().run(tmp_path / "run", model=FakeModel(["a thought"] * 4), max_steps=8)
    counts = json.loads((tmp_path / "run" / ATTEMPTS_FILE).read_text())
    assert set(counts) == {"step", "again"}, counts


# ── platform patching (C59, blocking) ──────────────────────────────────────────────

_M7_PATCH = '''\
import re as _re
import refactory_dsh.nn.package as _pkg
if not _pkg._BARE.match('xA'):
    _pkg._BARE = _re.compile(r'^[a-zA-Z][a-zA-Z0-9_]*$')
'''


def test_m7_pattern_is_refused(tmp_path):
    """The m7 evidence: reassigning ``refactory_dsh.nn.package._BARE`` through an alias."""
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "__init__.py").write_text(_M7_PATCH)
    problems = hygiene.platform_patch_problems(root)
    assert len(problems) == 1
    assert "assigns to an attribute of a refactory_dsh module" in problems[0]
    assert "fix the cause instead" in problems[0]
    assert "__init__.py:4" in problems[0]


def test_aliased_from_import_is_refused(tmp_path):
    """``from refactory_dsh.nn import package; package._BARE = ...``"""
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "patch.py").write_text(
        "from refactory_dsh.nn import package\npackage._BARE = None\n")
    problems = hygiene.platform_patch_problems(root)
    assert len(problems) == 1
    assert "assigns to an attribute of a refactory_dsh module" in problems[0]


def test_setattr_on_platform_module_is_refused(tmp_path):
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "ops.py").write_text(
        "import refactory_dsh.nn.package as _pkg\nsetattr(_pkg, '_BARE', None)\n")
    problems = hygiene.platform_patch_problems(root)
    assert len(problems) == 1
    assert "calls setattr() on a refactory_dsh module" in problems[0]


def test_delattr_on_platform_module_is_refused(tmp_path):
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "ops.py").write_text(
        "import refactory_dsh.nn.package as _pkg\ndelattr(_pkg, '_BARE')\n")
    problems = hygiene.platform_patch_problems(root)
    assert len(problems) == 1
    assert "calls delattr() on a refactory_dsh module" in problems[0]


def test_sitecustomize_file_is_refused(tmp_path):
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "sitecustomize.py").write_text("# hook\n")
    problems = hygiene.platform_patch_problems(root)
    assert len(problems) == 1
    assert "must not ship sitecustomize.py" in problems[0]


def test_usercustomize_and_pth_are_refused(tmp_path):
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "usercustomize.py").write_text("# hook\n")
    (root / "easy-install.pth").write_text("/some/path\n")
    problems = hygiene.platform_patch_problems(root)
    assert len(problems) == 2
    names = [p.split(":")[0] for p in problems]
    assert "usercustomize.py" in names
    assert "easy-install.pth" in names


def test_sys_path_insert_of_refactory_checkout_is_refused(tmp_path):
    """Inserting a path to a refactory checkout or refactory_dsh package is blocking."""
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "ops.py").write_text(
        "import sys\nsys.path.insert(0, '/opt/refactory_dsh/lib')\n")
    problems = hygiene.platform_patch_problems(root)
    assert len(problems) == 1
    assert "shadow refactory" in problems[0]


def test_sys_path_reassignment_is_refused(tmp_path):
    """Full reassignment of sys.path is always blocking."""
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "ops.py").write_text("import sys\nsys.path = ['/tmp']\n")
    problems = hygiene.platform_patch_problems(root)
    assert len(problems) == 1
    assert "reassigns sys.path" in problems[0]


def test_sys_path_insert_of_unrelated_literal_is_advisory(tmp_path):
    """A static path not targeting refactory is advisory, not blocking."""
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "ops.py").write_text("import sys\nsys.path.insert(0, '/tmp/shadow')\n")
    advice: list[str] = []
    problems = hygiene.platform_patch_problems(root, advice=advice)
    assert problems == []
    assert len(advice) == 1
    assert "adds a path to sys.path" in advice[0]


def test_sys_path_insert_of_runtime_value_is_advisory(tmp_path):
    """A runtime-computed path (e.g. sys.argv[1] or os.getcwd()) is advisory."""
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "reproducer.py").write_text(
        "import sys\nsys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else 'repo')\n")
    advice: list[str] = []
    problems = hygiene.platform_patch_problems(root, advice=advice)
    assert problems == []
    assert len(advice) == 1
    assert "adds a path to sys.path" in advice[0]


def test_sys_path_insert_of_getcwd_is_advisory(tmp_path):
    """The lab's d2_m6 pattern: sys.path.insert(0, os.getcwd()) is advisory."""
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "check.py").write_text(
        "import sys, os\nsys.path.insert(0, os.getcwd())\n")
    advice: list[str] = []
    problems = hygiene.platform_patch_problems(root, advice=advice)
    assert problems == []
    assert len(advice) == 1
    assert "adds a path to sys.path" in advice[0]


def test_sys_path_shadow_blocking_cannot_be_removed(tmp_path):
    """Mutation check: removing the blocking rule for refactory paths must fail this test."""
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "ops.py").write_text(
        "import sys\nsys.path.insert(0, '/somewhere/refactory_dsh/modules')\n")
    problems = hygiene.platform_patch_problems(root)
    assert len(problems) == 1, "removing the blocking rule for refactory paths must not pass"
    assert "shadow refactory" in problems[0]


def test_reads_imports_and_subclassing_pass(tmp_path):
    """A package that only reads, imports and subclasses refactory classes is fine."""
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "__init__.py").write_text(
        "from refactory_dsh import nn\n"
        "from refactory_dsh.nn import Mode, Graph, Node\n\n"
        "class MyMode(Mode):\n"
        "    name = 'mine'\n"
        "    def build(self): return Graph()\n"
        "    def score(self, run): return 0.0\n\n"
        "x = nn.Graph\n"
        "y = nn.Mode.name\n"
    )
    problems = hygiene.platform_patch_problems(root)
    assert problems == []


def test_direct_attribute_assignment_is_refused(tmp_path):
    """Direct ``refactory_dsh.some.module.attr = ...`` without aliasing."""
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "ops.py").write_text(
        "import refactory_dsh.nn.package\nrefactory_dsh.nn.package._BARE = None\n")
    problems = hygiene.platform_patch_problems(root)
    assert len(problems) == 1
    assert "assigns to an attribute of a refactory_dsh module" in problems[0]


# ── new patching forms (C59 polish) ──────────────────────────────────────────────────


def test_builtins_setattr_on_platform_is_refused(tmp_path):
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "ops.py").write_text(
        "import builtins, refactory_dsh.nn.package as _pkg\n"
        "builtins.setattr(_pkg, '_BARE', None)\n")
    problems = hygiene.platform_patch_problems(root)
    assert any("builtins.setattr()" in p for p in problems)


def test_dunder_dict_assignment_is_refused(tmp_path):
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "ops.py").write_text(
        "import refactory_dsh.nn.package as _pkg\n_pkg.__dict__['_BARE'] = None\n")
    problems = hygiene.platform_patch_problems(root)
    assert any("__dict__" in p for p in problems)


def test_vars_assignment_is_refused(tmp_path):
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "ops.py").write_text(
        "import refactory_dsh.nn.package as _pkg\nvars(_pkg)['_BARE'] = None\n")
    problems = hygiene.platform_patch_problems(root)
    assert any("vars()" in p for p in problems)


def test_sys_modules_attribute_assignment_is_refused(tmp_path):
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "ops.py").write_text(
        "import sys\nsys.modules['refactory_dsh.nn.package'].x = 1\n")
    problems = hygiene.platform_patch_problems(root)
    assert any("sys.modules" in p for p in problems)


def test_import_sys_as_alias_path_mutation_caught(tmp_path):
    """``import sys as s; s.path.insert(...)`` must be caught."""
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "ops.py").write_text(
        "import sys as s\ns.path.insert(0, '/tmp/shadow')\n")
    advice: list[str] = []
    problems = hygiene.platform_patch_problems(root, advice=advice)
    assert problems == []
    assert any("adds a path" in a for a in advice)


def test_from_sys_import_path_mutation_caught(tmp_path):
    """``from sys import path; path.insert(...)`` — the dead alias branch, now fixed."""
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "ops.py").write_text(
        "from sys import path\npath.insert(0, '/tmp/shadow')\n")
    advice: list[str] = []
    problems = hygiene.platform_patch_problems(root, advice=advice)
    assert problems == []
    assert any("adds a path" in a for a in advice)


def test_binary_pth_file_passes(tmp_path):
    """A binary .pth file (e.g. a PyTorch weight file) must not be blocked."""
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "model.pth").write_bytes(b"\x80\x02\x8a\x0a" + b"\xff" * 100)
    problems = hygiene.platform_patch_problems(root)
    assert problems == []


def test_text_pth_with_import_is_refused(tmp_path):
    """A text .pth file with an import line is blocked (a Python path config file)."""
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "easy-install.pth").write_text("import site_hook\n/some/path\n")
    problems = hygiene.platform_patch_problems(root)
    assert any(".pth" in p for p in problems)


def test_text_pth_with_path_entry_is_refused(tmp_path):
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "my.pth").write_text("/opt/lib/python\n")
    problems = hygiene.platform_patch_problems(root)
    assert any(".pth" in p for p in problems)


def test_refactory_dsh_subfolder_is_refused(tmp_path):
    """A package must not contain its own refactory_dsh/ folder."""
    root = tmp_path / "pkg"
    (root / "refactory_dsh").mkdir(parents=True)
    (root / "refactory_dsh" / "__init__.py").write_text("")
    problems = hygiene.platform_patch_problems(root)
    assert any("refactory_dsh/" in p for p in problems)


def test_refactory_packages_subfolder_is_refused(tmp_path):
    root = tmp_path / "pkg"
    (root / "refactory_packages").mkdir(parents=True)
    (root / "refactory_packages" / "__init__.py").write_text("")
    problems = hygiene.platform_patch_problems(root)
    assert any("refactory_packages/" in p for p in problems)


def test_function_parameter_shadowing_is_allowed(tmp_path):
    """A function parameter named refactory_dsh must not be blocked when its attribute
    is assigned to."""
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "ops.py").write_text(
        "def process(refactory_dsh):\n    refactory_dsh.x = 1\n")
    problems = hygiene.platform_patch_problems(root)
    assert problems == []


def test_wiring_check_package_calls_hygiene(tmp_path, project, plates, monkeypatch):
    """WIRING: removing the platform_patch_problems call from check_package must
    fail a test."""
    from refactory_dsh import create_ops

    called = []
    real = hygiene.platform_patch_problems

    def spy(root, **kw):
        called.append(root)
        return real(root, **kw)

    monkeypatch.setattr(hygiene, "platform_patch_problems", spy)
    files = plate_files(NAME, REFUSES)
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    from refactory_dsh import registry
    registry.install_workspace(project)
    pkg = registry.workspace_root(project) / NAME
    pkg.mkdir(parents=True, exist_ok=True)
    for relative, content in files.items():
        (pkg / relative).parent.mkdir(parents=True, exist_ok=True)
        (pkg / relative).write_text(content)
    create_ops.check_package(NAME, project_override=project)
    assert called, "platform_patch_problems was never called by check_package"


# ── the prompts ─────────────────────────────────────────────────────────────────────

def test_the_reviewers_probe_claims_and_the_builder_is_told():
    from refactory_dsh.create import CreateMode

    graph = CreateMode().build()
    assert "a guard that misses a file that can change the verdict" in \
        graph.nodes["qa_director"].prompt_template
    assert "declares `output_scope`" in graph.nodes["emit"].prompt_template


# ── missing parallelism knob advisory (C59) ─────────────────────────────────────

def test_task_bound_data_node_without_parallelism_knob_is_advice(tmp_path):
    """A Task-bound data node with no parallelism_knob is an advisory."""
    from refactory_dsh.create_ops import missing_parallelism_knob_advice

    (tmp_path / "mode.py").write_text(
        "from refactory_dsh import nn\n"
        "class M(nn.Mode):\n"
        "    name = 'slow'\n"
        "    def build(self):\n"
        "        g = nn.Graph()\n"
        "        g.add(nn.Node('data', 'data', subgraph_entry='op',\n"
        "              subgraph_exit='op', task_ref='some:Task',\n"
        "              writes=('current_item.json',), produces=('item_scores',)))\n"
        "        return g\n"
    )
    advice = missing_parallelism_knob_advice(tmp_path)
    assert len(advice) == 1
    assert "parallelism_knob" in advice[0]
    assert "one item at a time" in advice[0]


def test_task_bound_data_node_with_parallelism_knob_is_silent(tmp_path):
    """A Task-bound data node with parallelism_knob produces no advisory."""
    from refactory_dsh.create_ops import missing_parallelism_knob_advice

    (tmp_path / "mode.py").write_text(
        "from refactory_dsh import nn\n"
        "class M(nn.Mode):\n"
        "    name = 'fast'\n"
        "    def build(self):\n"
        "        g = nn.Graph()\n"
        "        g.add(nn.Node('data', 'data', subgraph_entry='op',\n"
        "              subgraph_exit='op', task_ref='some:Task',\n"
        "              parallelism_knob='data_parallelism',\n"
        "              knobs=('data_parallelism',),\n"
        "              writes=('current_item.json',), produces=('item_scores',)))\n"
        "        return g\n"
    )
    advice = missing_parallelism_knob_advice(tmp_path)
    assert advice == []


def test_non_task_bound_data_node_is_silent(tmp_path):
    """A data node with no task_ref produces no advisory."""
    from refactory_dsh.create_ops import missing_parallelism_knob_advice

    (tmp_path / "mode.py").write_text(
        "from refactory_dsh import nn\n"
        "class M(nn.Mode):\n"
        "    name = 'inline'\n"
        "    def build(self):\n"
        "        g = nn.Graph()\n"
        "        g.add(nn.Node('data', 'data', subgraph_entry='op',\n"
        "              subgraph_exit='op',\n"
        "              inline_items=({'id': '1'},),\n"
        "              writes=('current_item.json',), produces=('item_scores',)))\n"
        "        return g\n"
    )
    advice = missing_parallelism_knob_advice(tmp_path)
    assert advice == []


def test_serial_exception_with_default_one_is_silent(tmp_path):
    """A Task-bound node with parallelism_knob but default 1 is not flagged."""
    from refactory_dsh.create_ops import missing_parallelism_knob_advice

    (tmp_path / "mode.py").write_text(
        "from refactory_dsh import nn\n"
        "class M(nn.Mode):\n"
        "    name = 'serial'\n"
        "    def build(self):\n"
        "        g = nn.Graph()\n"
        "        g.add(nn.Node('data', 'data', subgraph_entry='op',\n"
        "              subgraph_exit='op', task_ref='some:Task',\n"
        "              parallelism_knob='data_parallelism',\n"
        "              knobs=('data_parallelism',),\n"
        "              writes=('current_item.json',), produces=('item_scores',)))\n"
        "        return g\n"
    )
    advice = missing_parallelism_knob_advice(tmp_path)
    assert advice == []


def test_builder_guidance_mentions_parallelism_knob():
    """The strategy schema tells the builder about parallelism_knob."""
    from refactory_dsh.create_ops import STRATEGY_SCHEMA

    assert "parallelism_knob" in STRATEGY_SCHEMA
    assert "data_parallelism" in STRATEGY_SCHEMA


def test_task_bound_score_without_item_scores_is_advice(tmp_path):
    """A Task-bound mode whose score() doesn't read item_scores is an advisory."""
    from refactory_dsh.create_ops import nonstandard_task_score_advice

    (tmp_path / "mode.py").write_text(
        "from refactory_dsh import nn\n"
        "class M(nn.Mode):\n"
        "    name = 'bad_score'\n"
        "    def build(self):\n"
        "        g = nn.Graph()\n"
        "        g.add(nn.Node('data', 'data', subgraph_entry='op',\n"
        "              subgraph_exit='op', task_ref='some:Task',\n"
        "              writes=('current_item.json',), produces=('item_scores',)))\n"
        "        return g\n"
        "    def score(self, run):\n"
        "        return float(run.facts['result'])\n"
    )
    advice = nonstandard_task_score_advice(tmp_path)
    assert len(advice) == 1
    assert "item_scores" in advice[0]


def test_task_bound_score_with_item_scores_is_silent(tmp_path):
    """A Task-bound mode whose score() reads item_scores produces no advisory."""
    from refactory_dsh.create_ops import nonstandard_task_score_advice

    (tmp_path / "mode.py").write_text(
        "from refactory_dsh import nn\n"
        "class M(nn.Mode):\n"
        "    name = 'good_score'\n"
        "    def build(self):\n"
        "        g = nn.Graph()\n"
        "        g.add(nn.Node('data', 'data', subgraph_entry='op',\n"
        "              subgraph_exit='op', task_ref='some:Task',\n"
        "              writes=('current_item.json',), produces=('item_scores',)))\n"
        "        return g\n"
        "    def score(self, run):\n"
        "        scores = [e['score'] for e in run.facts.get('item_scores', [])]\n"
        "        return sum(scores) / len(scores) if scores else 0.0\n"
    )
    advice = nonstandard_task_score_advice(tmp_path)
    assert advice == []


def test_non_task_bound_score_is_silent_for_advisory(tmp_path):
    """A mode without a Task-bound data node produces no score advisory."""
    from refactory_dsh.create_ops import nonstandard_task_score_advice

    (tmp_path / "mode.py").write_text(
        "from refactory_dsh import nn\n"
        "class M(nn.Mode):\n"
        "    name = 'custom'\n"
        "    def build(self):\n"
        "        g = nn.Graph()\n"
        "        g.add(nn.Node('compute', 'op', call='some:op'))\n"
        "        return g\n"
        "    def score(self, run):\n"
        "        return float(run.facts['result'])\n"
    )
    advice = nonstandard_task_score_advice(tmp_path)
    assert advice == []
