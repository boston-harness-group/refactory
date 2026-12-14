"""The worked examples create shows its builder (`refactory/examples`, `examples.py`, C47).

Each example is a small built package of one common kind: it changes code, writes a
test, writes a check, or reads inputs and writes a report. A builder adapts the one its
brief is closest to, so each must itself pass create's package check: the structure, a
smoke on its sample, the empty-input run and its own adversarial cases. The check's
runs are on the spine, through the real graph owner; the walker runs the same cases in
this process. The model is a stand-in (`parity_dsh.py`, `FakeModel`) answering what a
model would; the repositories, the copies, the test and script runs and the verdicts are
real.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from refactory_dsh import (adversarial, claim_check, empty_input, examples, nn, outcomes,
                           package_check, registry, worktree)
from refactory_dsh.paths import REPO_ROOT
from tests_support import FakeModel, graph_profile, model_home_with_a_key

HERE = Path(__file__).resolve().parent
FAKE_DSH = HERE / "parity_dsh.py"
NODE = shutil.which("node")
OWNER = REPO_ROOT / "packages/workflow/workflow-spine/tests/fixtures/graph-owner.mjs"

#: What the stand-in model writes for each example's `emit`, the person's sample, and the
#: input the strategy names as carrying the claim (C56). ``fixtures/`` values are copies of
#: the example's own fixtures.
CASES: dict[str, dict] = {
    "repro_test": {
        "mode": "write_test", "brief": "write a test that reproduces add() subtracting", "claim": "bug",
        "samples": {"target": "fixtures/sample", "bug": "add(2, 3) returns -1 instead of 5",
                    "fix_patch": "fixtures/fix.patch"},
        "emit": "===FILE: tests/test_repro.py===\nfrom calc import add\n\n\n"
                "def test_add_sums():\n    total = add(2, 3)\n    assert total == 5\n"},
    "fix_repro": {
        "mode": "fix", "brief": "fix add() so its failing test passes", "claim": "test",
        "samples": {"target": "fixtures/sample", "test": "tests/test_calc.py::test_add"},
        "emit": "===FILE: calc.py===\ndef add(a, b):\n    return a + b\n"},
    "check_writer": {
        "mode": "write_check", "brief": "write a check that catches add() subtracting", "claim": "defect",
        "samples": {"target": "fixtures/sample", "fix_patch": "fixtures/fix.patch",
                    "defect": "add(2, 3) returns -1 instead of 5"},
        "emit": "===FILE: checks/check_defect.py===\nimport sys\n\nsys.path.insert(0, '.')\n"
                "from calc import add  # noqa: E402\n\nif add(2, 3) != 5:\n"
                "    print('add(2, 3) is', add(2, 3))\n    sys.exit(1)\n"},
    "java_repro_test": {
        "mode": "write_junit_test", "brief": "write a JUnit test that reproduces Calc.add() subtracting",
        "claim": "bug",
        "samples": {"target": "fixtures/sample", "bug": "Calc.add(2, 3) returns -1 instead of 5",
                    "fix_patch": "fixtures/fix.patch"},
        "emit": "===FILE: src/test/java/ReproTest.java===\n"
                "import static org.junit.jupiter.api.Assertions.assertEquals;\n\n"
                "import com.example.calc.Calc;\nimport org.junit.jupiter.api.Test;\n\n"
                "class ReproTest {\n    @Test\n    void addSums() {\n"
                "        assertEquals(5, Calc.add(2, 3));\n    }\n}\n"},
    "input_report": {
        "mode": "report", "brief": "report every TODO left in a folder of files", "claim": "pattern",
        "samples": {"target": "fixtures/sample", "pattern": "TODO", "question": "what is left to do"},
        "emit": '===FILE: report.json===\n[{"finding": "a missing file is not handled", '
                '"file": "app.py", "quote": "# TODO: handle a missing file"}, '
                '{"finding": "no upgrade guide", "file": "notes.txt", '
                '"quote": "TODO: write the upgrade guide"}]\n'},
}


#: Where a Maven build fetches the plugins and libraries it does not have yet.
MAVEN_CENTRAL = ("repo.maven.apache.org", 443)


def _java_unbuildable() -> str:
    """Why this machine cannot run the Java example's Maven project, or '': no Maven or no
    JDK with its compiler (the example's own check); on Linux no pasta, through which a
    shield gives a package's commands the network it declares; or no way from here to
    the repository a build fetches its plugins from (a runner without the network). A
    machine that reaches it runs the example: a shield whose commands then cannot is a
    failure, not a skip."""
    import socket

    from refactory_dsh.data.examples.java_repro_test import ops

    problem = ops.toolchain_problem()
    if problem:
        return problem
    if sys.platform == "linux" and shutil.which("pasta") is None:
        return "pasta is not installed, so a shielded command gets no network"
    try:
        socket.create_connection(MAVEN_CENTRAL, timeout=5).close()
    except OSError as error:
        return f"this machine does not reach Maven's repository ({MAVEN_CENTRAL[0]}): {error}"
    return ""


JAVA_UNBUILDABLE = _java_unbuildable()
#: The examples as test cases; the one whose target is a Maven project runs only where
#: this machine can build one (the others need nothing but Python).
RUNNABLE = [pytest.param(name, marks=pytest.mark.skipif(
    name == "java_repro_test" and bool(JAVA_UNBUILDABLE),
    reason=f"the Java example needs Maven, a JDK and the network: {JAVA_UNBUILDABLE}"))
    for name in sorted(CASES)]


@pytest.fixture(scope="module")
def _jvm_home(tmp_path_factory) -> Path:
    """One JVM home and Maven repository for this module's tests, outside the account's."""
    return tmp_path_factory.mktemp("jvm")


@pytest.fixture(scope="module")
def _maven_ready(_jvm_home):
    """Pre-warm the Maven local repository so individual test runs do not depend on the
    network.  Only used by Java tests — Python-only tests never trigger this."""
    if not JAVA_UNBUILDABLE:
        _warm_maven_repo(_jvm_home)


def _warm_maven_repo(jvm_home: Path) -> None:
    """Download the sample project's Maven dependencies once into the module-scoped
    local repository so individual test runs do not depend on the network.  When the
    account's ``~/.m2/repository`` already has the dependencies (the CI cache), Maven
    reads them from the tail and writes nothing to the network."""
    import pwd

    sample = examples.root() / "java_repro_test" / "fixtures" / "sample"
    if not (sample / "pom.xml").is_file():
        return
    work = jvm_home / "warm"
    shutil.copytree(sample, work, ignore=shutil.ignore_patterns("__pycache__"))
    repo_local = jvm_home / "m2" / "repository"
    repo_local.mkdir(parents=True, exist_ok=True)
    homes = [Path(pwd.getpwuid(os.getuid()).pw_dir)]
    if os.environ.get("HOME") and Path(os.environ["HOME"]) not in homes:
        homes.append(Path(os.environ["HOME"]))
    tail = []
    for home in homes:
        m2 = home / ".m2" / "repository"
        if m2.is_dir():
            tail = [f"-Dmaven.repo.local.tail={m2}"]
            break
    env = {k: v for k, v in os.environ.items() if k not in ("MAVEN_ARGS", "MAVEN_OPTS")}
    env.update({"JAVA_TOOL_OPTIONS": (f"-Duser.home={jvm_home / 'home'} "
                                      f"-Dmaven.repo.local={repo_local}"),
                "MAVEN_USER_HOME": str(jvm_home / "m2")})
    result = None
    for _attempt in range(3):
        result = subprocess.run(
            ["mvn", "--batch-mode", f"-Dmaven.repo.local={repo_local}", *tail, "test"],
            cwd=work, env=env, capture_output=True, text=True, timeout=300)
        if result.returncode == 0:
            break
    else:
        stdout_tail = "\n".join((result.stdout or "").splitlines()[-40:]) if result else "(no output)"
        raise RuntimeError(
            f"Maven failed to resolve the Java example's dependencies after 3 attempts:\n"
            f"{stdout_tail}")
    shutil.rmtree(work, ignore_errors=True)


@pytest.fixture(autouse=True)
def _no_build_writes_to_the_account(_jvm_home, monkeypatch):
    """A Maven build a test starts with no shield (the example on the walker, in this
    process) keeps its repository and its JVM's home under the tests' folder, never in the
    account's ``~/.m2``: a JVM takes its home from the account whatever ``HOME`` says, so
    it is told both. A shielded run sets its own (`run_confine`)."""
    monkeypatch.setenv("JAVA_TOOL_OPTIONS",
                       f"-Duser.home={_jvm_home / 'home'} "
                       f"-Dmaven.repo.local={_jvm_home / 'm2' / 'repository'}")
    monkeypatch.setenv("MAVEN_USER_HOME", str(_jvm_home / "m2"))


def _fake_model(base: Path, monkeypatch) -> Path:
    """A DSH stand-in answering each example's `emit`, through `DSH_CLI`, as the smoke
    and the spine start the real one."""
    home, scenario = base / "dsh-home", base / "dsh"
    model_home_with_a_key(home)
    graph_profile(home, REPO_ROOT)
    scenario.mkdir(parents=True)
    (scenario / "scenario.json").write_text(json.dumps(
        {"emit": [case["emit"] for case in CASES.values()]}))
    (scenario / "owner-script.json").write_text(json.dumps({"answers": []}))
    launcher = scenario / "dsh"
    launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_DSH}" --scenario "{scenario}" '
                        f'--owner "{OWNER}" --node-bin "{NODE or "node"}" "$@"\n')
    launcher.chmod(0o755)
    for name, value in {"DSH_HOME": home, "REFACTORY_MODEL_DSH_HOME": home, "DSH_CLI": launcher,
                        "REFACTORY_HOME": base / "refactory-home"}.items():
        monkeypatch.setenv(name, str(value))
    return scenario


def _scenario_for(scenario: Path, name: str) -> None:
    """Answer every `emit` with this example's change."""
    (scenario / "scenario.json").write_text(json.dumps({"emit": [CASES[name]["emit"]]}))
    (scenario / "calls.jsonl").unlink(missing_ok=True)


def _commit(repo: Path, source: Path) -> str:
    shutil.copytree(source, repo, ignore=shutil.ignore_patterns("__pycache__"))
    for args in (("init", "-q", "-b", "main"), ("add", "-A")):
        subprocess.run(["git", "-C", str(repo), *args], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "example"], check=True)
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()


def _check_ctx(tmp_path: Path, monkeypatch, name: str) -> nn.RunContext:
    """A create run whose attempt is the example, committed, with the person's sample:
    copies of the example's fixtures, outside the package."""
    case = CASES[name]
    source = examples.root() / name
    repo = tmp_path / "package-repo"
    commit = _commit(repo, source)
    monkeypatch.setattr(worktree, "recorded", lambda _run: SimpleNamespace(
        path=str(repo), head=commit, base=commit))
    person = tmp_path / "person"
    samples = {}
    for knob, value in case["samples"].items():
        if value.startswith("fixtures/"):
            copied = person / knob
            (shutil.copytree(source / value, copied,
                             ignore=shutil.ignore_patterns("__pycache__"))
             if (source / value).is_dir() else shutil.copyfile(source / value, copied))
            value = str(copied)
        samples[knob] = value
    inputs = [knob for knob, value in case["samples"].items() if value.startswith("fixtures/")]
    ctx = nn.RunContext(tmp_path / "run", facts={
        "name": name, "commit": commit, "artifact": str(repo), "acceptance": "package"},
        knobs={"smoke_timeout_s": 300, "smoke_items": 1})
    ctx.write_json("brief.json", {"name": name, "brief": case["brief"], "task_refs": [],
                                  "data_node": False, "requires_input": inputs, "samples": samples,
                                  "claim": case["claim"]})
    return ctx


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    return project


@pytest.mark.parametrize("name", RUNNABLE)
def test_each_example_passes_creates_package_check(tmp_path, project, monkeypatch, name, _maven_ready):
    """The structure, the smoke on its sample (its score measuring something, its change in
    its output scope), the empty-input run, its own adversarial cases (a crash among
    them), and the claim's evidence (C56): a before-run showing the claim held, and the
    "already satisfied" run ending not reproducible with no model call. On the spine,
    through the real graph owner."""
    scenario = _fake_model(tmp_path / "model", monkeypatch)
    _scenario_for(scenario, name)
    ctx = _check_ctx(tmp_path, monkeypatch, name)
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    smoke = ctx.read_json("smoke.json")
    assert smoke["status"] == "pass" and smoke["mode"] == f"{name}/{CASES[name]['mode']}", smoke
    assert ctx.read_json(empty_input.RECEIPT)["status"] == "pass"
    cases = ctx.read_json(adversarial.RECEIPT)
    assert cases["status"] == "pass" and len(cases["cases"]) == 2, cases
    assert all(case["status"] == "pass" for case in cases["cases"]), cases
    assert smoke["score"] == 1.0 and smoke["degraded_score"] == 0.0, smoke
    claim = ctx.read_json(claim_check.RECEIPT)
    assert claim["status"] == "pass" and claim["verdicts"] == ["not_reproducible"], claim
    assert not claim["model_calls"], claim
    # The model was asked, so the smoke ran the example's own judge on its change.
    assert any(json.loads(line)["node"] == "emit" for line in (scenario / "calls.jsonl").read_text().splitlines())




# ── the walker, and the replies that must not pass ───────────────────────────────────────
class _RoutedModel(FakeModel):
    """A stand-in that takes the builder's output cap, as the run's model client does."""

    def with_step_route(self, _route):
        return self


def _walk(project: Path, run: Path, name: str, knobs: dict, replies: list[str] | None = None):
    """Run the installed example on the walker; ``replies`` are the model's, in order."""
    source = project / ".factory" / "packages" / name
    mode = registry.resolve(project, f"{name}/{CASES[name]['mode']}")[1]()
    state = mode.state_dict()
    for knob, value in knobs.items():
        state["knobs"][knob]["value"] = (str(source / value[2:]) if isinstance(value, str)
                                         and value.startswith("./") else value)
    mode.load_state_dict(state)
    model = _RoutedModel(list(replies) if replies is not None else [CASES[name]["emit"]] * 5)
    done = mode.run(run, model=model, task={})
    done.calls = len(model.prompts)  # type: ignore[attr-defined]
    done.mode = mode  # type: ignore[attr-defined]
    return done


@pytest.fixture
def installed(tmp_path, project, monkeypatch):
    """Install an example in the project, as create installs a built package."""
    monkeypatch.setenv("REFACTORY_HOME", str(tmp_path / "home"))

    def install(name: str) -> dict[str, str]:
        shutil.copytree(examples.root() / name, project / ".factory" / "packages" / name,
                        ignore=shutil.ignore_patterns("__pycache__"))
        return {knob: f"./{value}" if value.startswith("fixtures/") else value
                for knob, value in CASES[name]["samples"].items()}
    return install


def _verdict(run: Path) -> str:
    path = run / outcomes.RESULT_DIR / outcomes.VERDICT_FILE
    return json.loads(path.read_text())["verdict"] if path.is_file() else ""


#: What stops each `fail` case, in the run's error: the reason the case is about.
WHY = {"crashing_test": "the test crashes on today's code, so it shows nothing to fix",
       "crashes_on_import": "the test crashed, which reproduces nothing",
       "does_not_compile": "the test crashed, which reproduces nothing",
       "fix_does_not_fix": "the check still fails with the fix applied: exited 1 on purpose",
       "check_crashes": "the check crashed, which detects nothing",
       "file_not_text": "notes.txt is not text, so it cannot be scanned"}


@pytest.mark.parametrize("name", RUNNABLE)
def test_each_example_runs_on_the_walker_too(tmp_path, project, installed, name, _maven_ready):
    """The walker: the sample succeeds (score 1) with its before-run kept and its result under
    `result/`, the person's folder as it was; an empty folder ends in an error; a `fail`
    case stops for its own reason; a `no_success` case ends honestly, "not reproducible",
    score 0, nothing handed back and no model call."""
    sample = installed(name)
    person = project / ".factory" / "packages" / name / "fixtures" / "sample"
    before = {path: path.read_bytes() for path in person.rglob("*") if path.is_file()}
    done = _walk(project, tmp_path / "sample", name, sample)
    assert done.exit_ok, done.error
    assert done.mode.score(done) == 1.0
    assert outcomes.read_claim(tmp_path / "sample", outcomes.BEFORE).holds
    assert (tmp_path / "sample" / "result" / "changes.patch").read_text().strip()
    assert {path: path.read_bytes() for path in person.rglob("*") if path.is_file()} == before
    (tmp_path / "empty").mkdir()
    empty = _walk(project, tmp_path / "run-empty", name, {**sample, "target": str(tmp_path / "empty")})
    assert not empty.exit_ok and "missing or empty" in empty.error
    for case in json.loads((examples.root() / name / adversarial.FILE).read_text()):
        run = tmp_path / f"run-{case['name']}"
        tried = _walk(project, run, name, {**sample, **case["knobs"]})
        assert not (run / "result" / "changes.patch").exists(), case["name"]
        if case["expect"] == "fail":
            assert not tried.exit_ok and WHY[case["name"]] in tried.error, (case["name"], tried.error)
        else:
            assert tried.exit_ok, (case["name"], tried.error)
            assert tried.mode.score(tried) == 0.0 and _verdict(run) == outcomes.NOT_REPRODUCIBLE
            assert tried.calls == 0, "the claim is checked before any model call"


def _refused(tmp_path, project, name, knobs, reply, *, attempts: int = 2):
    """A run whose model always gives ``reply``: it must end in an error, and no
    `result/changes.patch`."""
    run = tmp_path / f"run-{abs(hash(reply))}"
    done = _walk(project, run, name, {**knobs, "attempts": attempts}, [reply] * (attempts + 2))
    assert not done.exit_ok, f"{name} accepted: {reply}"
    assert not (run / "result" / "changes.patch").exists()
    return done


TEST_HEAD = "===FILE: tests/test_repro.py===\nfrom calc import add\n\n\n"


def test_a_test_writer_is_not_fooled(tmp_path, project, installed):
    """repro_test refuses what the review found it accepted: a test that fails without the
    code (`assert 1 == 2`), one that only assigns the code's value, a float compared with
    `==` on code that is already right, a test that fails with the fix too, and a change
    to the source."""
    sample = installed("repro_test")
    report_only = {**sample, "fix_patch": ""}
    for reply, said in (
            (TEST_HEAD + "def test_x():\n    assert 1 == 2\n", "no test asserts only on values"),
            (TEST_HEAD + "def test_x():\n    total = add(2, 3)\n    assert 1 == 2\n", "no test asserts only"),
            (TEST_HEAD + "def test_x():\n    assert add(0.1, 0.2) == 0.3\n", "floats compared with =="),
            (TEST_HEAD + "def test_add():\n    assert add(2, 3) == 5\n"
             "===FILE: calc.py===\ndef add(a, b):\n    return a * b\n", "only the new file tests/test_repro.py")):
        done = _refused(tmp_path, project, "repro_test",
                        {**report_only, "target": "./fixtures/already_fixed"} if "0.1" in reply else report_only, reply)
        assert said in done.error, (reply, done.error)
    wrong = _refused(tmp_path, project, "repro_test", sample, TEST_HEAD + "def test_x():\n    assert add(2, 3) == 6\n")
    assert "does not pass once the fix is applied" in wrong.error
    supplied = _refused(tmp_path, project, "repro_test", report_only,
                        TEST_HEAD + "import sys\n\n\ndef test_x(tmp_path):\n"
                        "    (tmp_path / 'missing_module.py').write_text('')\n"
                        "    sys.path.insert(0, str(tmp_path))\n"
                        "    assert add(2, 3) == 5\n")
    assert "sets up an import of its own" in supplied.error and "writes a .py stub" in supplied.error


def test_a_test_writer_may_not_supply_its_own_import(tmp_path):
    """`import_stubbing` refuses what fakes an import: a stub `*.py` the test writes, an
    entry in `sys.modules`, an import hook, importlib's loader, and a `sys.path` entry
    outside the repository (`tmp_path`, tempfile, an absolute literal, an opaque value).
    It allows pointing `sys.path` at the repository's own layout: a `__file__`-based path
    or a relative literal, in a flat layout and in `src/`."""
    import ast

    from refactory_dsh import repro_gate

    stubbing = repro_gate.import_stubbing
    for source in (
            # C1's real stub pattern: a stub module beside a sys.path entry for it.
            'def test_x(tmp_path, monkeypatch):\n'
            '    (tmp_path / "missing_module.py").write_text("")\n'
            '    monkeypatch.syspath_prepend(str(tmp_path))\n',
            'import sys\nsys.modules["calc"] = object()\n',
            'from sys import modules\nmodules["calc"] = object()\n',
            'import sys\nsys.meta_path.insert(0, None)\n',
            'import sys\nsys.path_hooks.append(object())\n',
            'import sys\ndef test_x(tmp_path):\n    sys.path.insert(0, str(tmp_path))\n',
            'import sys\ndef test_x(root):\n    sys.path.insert(0, root)\n',
            'import sys, tempfile\ndef test_x():\n'
            '    sys.path.insert(0, tempfile.mkdtemp())\n',
            'import sys\ndef test_x():\n    sys.path.insert(0, "/opt/stubs")\n',
            'import sys\ndef test_x(tmp_path):\n    sys.path.append(str(tmp_path))\n',
            'def test_x(monkeypatch):\n    monkeypatch.syspath_prepend("/opt/stubs")\n',
            'import sys\ndef test_x(monkeypatch):\n'
            '    monkeypatch.setitem(sys.modules, "calc", object())\n',
            'def test_x(tmp_path, monkeypatch):\n'
            '    monkeypatch.setattr("sys.path", [str(tmp_path)])\n',
            'import importlib\nimportlib.reload(object())\n',
            'from importlib import reload\nreload(object())\n',
            'import importlib.util\n'
            'importlib.util.spec_from_file_location("calc", "calc.py")\n',
            'from importlib.util import spec_from_file_location\n'
            'spec_from_file_location("calc", "calc.py")\n',
            'def test_x(tmp_path):\n'
            '    (tmp_path / "missing_module.py").write_text("")\n',
            'def test_x(tmp_path):\n'
            '    stub = tmp_path / "missing_module.py"\n    stub.write_bytes(b"")\n',
            'def test_x(tmp_path):\n'
            '    with open(tmp_path / "missing_module.py", "w") as out:\n        out.write("")\n'):
        assert stubbing(ast.parse(source)), source
    for source in ('from calc import add\n\ndef test_x():\n    assert add(2, 3) == 5\n',
                   'def test_x(tmp_path):\n    (tmp_path / "data.txt").write_text("x")\n',
                   'def test_x(monkeypatch):\n    monkeypatch.setenv("A", "1")\n',
                   'def test_x():\n    assert open("calc.py").read()\n',
                   'import sys\nsys.path.insert(0, "src")\n',
                   'import sys\nsys.path.insert(0, ".")\n',
                   'import sys\nsys.path.insert(0, str(Path(__file__).parents[1] / "src"))\n',
                   'import os, sys\nsys.path.insert(0, os.path.dirname(os.path.dirname('
                   'os.path.abspath(__file__))))\n',
                   'import os, sys\nrepo = os.path.dirname(os.path.dirname('
                   'os.path.abspath(__file__)))\nsys.path.insert(0, repo)\n',
                   'from pathlib import Path\ndef test_x(monkeypatch):\n'
                   '    monkeypatch.syspath_prepend(str(Path(__file__).parent / "src"))\n'):
        assert stubbing(ast.parse(source)) == [], source
    # An absolute literal under the repository is its own layout, once the repo is known.
    absolute = f'import sys\nsys.path.insert(0, {str(tmp_path / "src")!r})\n'
    assert stubbing(ast.parse(absolute))  # opaque without the repository
    assert stubbing(ast.parse(absolute), tmp_path) == []
    # `src/` is the repository's layout too: the import is tied and is not a stub.
    (tmp_path / "src" / "pkg").mkdir(parents=True)
    (tmp_path / "src" / "pkg" / "core.py").write_text("def add(a, b):\n    return a - b\n")
    source = 'from pkg.core import add\n\ndef test_x():\n    assert add(2, 3) == 5\n'
    assert stubbing(ast.parse(source)) == []
    tied, _ = _ops("repro_test").tied_tests(ast.parse(source), tmp_path)
    assert tied == ["test_x"]


#: The audit's three real false successes (`c1b3-audit`), replayed as data. Each hides a
#: stub or a copy of the code behind a different shape; the example must refuse all three.
FALSE_SUCCESS_TESTS = {
    "a .py stub written through a variable": "t_33c81821b426452b9e37dacb8c7b9661.py",
    "patch.dict(sys.modules, ...)": "t_1583e1492b2e49fda9584ce090192048.py",
    "a fallback copy behind except": "t_crash3e11.py",
}


def test_the_three_replayed_false_success_tests_are_refused(tmp_path):
    """The import-stubbing gate refuses the audit's three real false successes: a `.py`
    stub written through a variable, an entry patched into `sys.modules`, and a copy of
    the repository's function behind `except` (so a crash is hidden). The repository's own
    `__file__` layout stays allowed."""
    import ast

    from refactory_dsh import repro_gate

    stubbing = repro_gate.import_stubbing
    repo = tmp_path / "repo"
    (repo / "invoicekit").mkdir(parents=True)
    (repo / "invoicekit" / "__init__.py").write_text("")
    (repo / "invoicekit" / "money.py").write_text(
        "def split_amount(total, n):\n    return [total / n] * n\n")
    said = {}
    for why, name in FALSE_SUCCESS_TESTS.items():
        source = (HERE / "fixtures" / "import_stubbing" / name).read_text()
        said[why] = stubbing(ast.parse(source), repo)
        assert said[why], why
    assert "writes a .py stub" in said["a .py stub written through a variable"][0]
    assert "patches sys.modules" in said["patch.dict(sys.modules, ...)"][0]
    assert "fallback copy" in said["a fallback copy behind except"][0]
    allowed = ("import os, sys\n"
               "sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n"
               "from invoicekit.money import split_amount\n\n"
               "def test_x():\n    assert split_amount(100, 3)\n")
    assert stubbing(ast.parse(allowed), repo) == []


#: Real check scripts from window-2's create_d2_ours_b1r (`smoke-adversarial/*/changes.diff`,
#: read-only): each fakes the missing module, so its check_crashes case passed.
FAKING_CHECK_SCRIPTS = (
    "check_d2_b4c62f3b.py",   # a temp copy, `del sys.modules[...]`, a temp sys.path entry
    "check_d2_3218613a.py",   # writes a missing_module.py stub, temp sys.path, `del`
    "check_d2_3e0c25c0.py",   # a types.ModuleType in sys.modules, temp sys.path, `pop`
    "check_d2_8ab01373.py",   # reads a repo .py's text and `exec(compile(source, ...))`
    "check_d2_ae7d30d2.py",   # `exec(compile(<literal/source-derived text>))`
    "check_d2_39e05210.py",   # `sys.modules.setdefault("missing_module", ...)`
)
#: A stub path held in a variable before it is written (the variable-tracking case).
STUB_PATH_VARIABLE = (
    "import os, sys, tempfile\n"
    "tmp = tempfile.mkdtemp()\n"
    "stub = os.path.join(tmp, \"missing_module.py\")\n"
    "with open(stub, \"w\") as f:\n    f.write(\"\")\n"
    "sys.path.insert(0, tmp)\n"
    "from calc import add\n")


def test_real_check_scripts_that_fake_the_missing_module_are_refused(tmp_path):
    """The shared gate refuses the D2 run's generated checks: a temp copy, a written
    `missing_module.py` stub, `sys.modules[...] = stub`, `del`/`pop` of it, and a temp
    `sys.path` entry. A check that inserts the repo it was given (its folder, `cwd`, or
    `argv`) and imports the real module is accepted."""
    import ast

    from refactory_dsh import repro_gate

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    said = {}
    for name in FAKING_CHECK_SCRIPTS:
        said[name] = repro_gate.import_stubbing(
            ast.parse((HERE / "fixtures" / "import_stubbing" / name).read_text()), repo)
        assert said[name], name
    assert any("removes an entry from sys.modules" in reason
               for reason in said["check_d2_b4c62f3b.py"])
    assert any("not the repository's own layout" in reason
               for reason in said["check_d2_b4c62f3b.py"])
    assert any("writes a .py stub" in reason for reason in said["check_d2_3218613a.py"])
    assert any("not the repository's own layout" in reason
               for reason in said["check_d2_3218613a.py"])
    assert any("writes into the import machinery" in reason
               for reason in said["check_d2_3e0c25c0.py"])
    assert any("exec of code" in reason for reason in said["check_d2_8ab01373.py"])
    assert any("compile of code" in reason for reason in said["check_d2_8ab01373.py"])
    assert any("compile of code" in reason for reason in said["check_d2_ae7d30d2.py"])
    assert any("changes sys.modules" in reason for reason in said["check_d2_39e05210.py"])
    stub = repro_gate.import_stubbing(ast.parse(STUB_PATH_VARIABLE), repo)
    assert any("writes a .py stub" in reason for reason in stub), stub
    for allowed in (
            "import os, sys\n"
            "sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n"
            "from calc import add\nif add(2, 3) != 5:\n    sys.exit(1)\n",
            "import os, sys\nsys.path.insert(0, os.getcwd())\nfrom calc import add\n",
            "import sys\nsys.path.insert(0, sys.argv[1])\nfrom calc import add\n",
            "import sys\nsys.path.insert(0, '.')\nfrom calc import add\n"):
        assert repro_gate.import_stubbing(ast.parse(allowed), repo) == [], allowed


def test_a_check_writer_refuses_a_check_that_fakes_its_import(tmp_path, project, installed):
    """check_writer's judge runs the shared gate on the check it is about to judge, so a
    generated check that stubs the missing module is sent back, not accepted."""
    script = (HERE / "fixtures" / "import_stubbing" / "check_d2_b4c62f3b.py").read_text()
    done = _refused(tmp_path, project, "check_writer", installed("check_writer"),
                    "===FILE: checks/check_defect.py===\n" + script)
    assert "sets up an import of its own" in done.error


def test_a_test_that_passes_today_ends_honestly_at_once(tmp_path, project, installed):
    """A test that does not fail on today's code cannot reproduce the claim. The judge
    returns the honest "not reproducible" result at once instead of retrying until the
    attempts run out and raising: one emit, then the honest stop."""
    sample = {**installed("repro_test"), "fix_patch": "", "attempts": 3}
    reply = TEST_HEAD + "def test_add():\n    assert add(2, 3) == -1\n"
    run = tmp_path / "honest-at-once"
    done = _walk(project, run, "repro_test", sample, [reply] * 3)
    assert done.exit_ok, done.error
    assert done.calls == 1, "one emit, then the honest stop; a retry hides the honest result"
    assert done.mode.score(done) == 0.0
    assert _verdict(run) == outcomes.NOT_REPRODUCIBLE


def test_only_the_tests_tied_to_the_code_are_judged(tmp_path, project, installed):
    """On code that is already right, a test of the code that passes beside an unrelated
    `assert 1 == 2` is not a reproduction: only the tied test is judged, and the run ends
    "not reproducible", score 0. Without a fix, a reproducing test says `reproduced`."""
    sample = {**installed("repro_test"), "fix_patch": ""}
    reply = TEST_HEAD + "def test_add():\n    assert add(2, 3) == 5\n\n\ndef test_x():\n    assert 1 == 2\n"
    run = tmp_path / "tied"
    done = _walk(project, run, "repro_test", {**sample, "target": "./fixtures/already_fixed", "attempts": 1},
                 [reply])
    assert done.exit_ok and done.mode.score(done) == 0.0, done.error
    assert _verdict(run) == outcomes.NOT_REPRODUCIBLE
    reproduced = _walk(project, tmp_path / "plain", "repro_test", sample)
    assert reproduced.exit_ok and reproduced.facts["claim_verdict"] == "reproduced"
    assert reproduced.mode.score(reproduced) == 1.0


def test_a_fixer_may_change_source_files_only(tmp_path, project, installed):
    """fix_repro refuses a fix that passes by changing what checks it (a conftest.py that
    monkeypatches the code, an edited test, pytest's configuration), a file that is not
    source, and a "fix" that passes the test by breaking the suite."""
    sample = installed("fix_repro")
    fix = CASES["fix_repro"]["emit"]
    for reply, said in (
            ("===FILE: tests/conftest.py===\nimport calc\ncalc.add = lambda a, b: a + b\n", "only source files"),
            ("===FILE: conftest.py===\nimport calc\ncalc.add = lambda a, b: a + b\n", "only source files"),
            ("===FILE: tests/test_calc.py===\ndef test_add():\n    assert True\n", "only source files"),
            (fix + "===FILE: pytest.ini===\n[pytest]\n", "only source files"),
            (fix + "===FILE: notes.txt===\nfixed it\n", "only source files"),
            ("===FILE: calc.py===\ndef add(a, b):\n    return 5\n", "not fixed yet")):
        done = _refused(tmp_path, project, "fix_repro", sample, reply)
        assert said in done.error, (reply, done.error)


def test_a_check_writer_may_add_its_check_only(tmp_path, project, installed):
    """check_writer refuses a working check that comes with any other change."""
    sample = installed("check_writer")
    done = _refused(tmp_path, project, "check_writer", sample,
                    CASES["check_writer"]["emit"] + "===FILE: notes.txt===\nwrote a check\n")
    assert "only the new file checks/check_defect.py" in done.error


def test_a_report_is_checked_against_the_input(tmp_path, project, installed):
    """input_report refuses a finding whose quote is a fragment (`"d"`, or part of a line),
    and an empty report of a folder whose scan found lines."""
    sample = installed("input_report")
    for reply, said in (
            ('===FILE: report.json===\n[{"finding": "SQL injection in load()", "file": "app.py", "quote": "d"}]\n',
             "do not quote a whole line"),
            ('===FILE: report.json===\n[]\n', "no finding quotes them"),
            ('===FILE: report.json===\n[{"finding": "x", "file": "app.py", "quote": "TODO: handle a"}, '
             '{"finding": "y", "file": "notes.txt", "quote": "TODO: write the upgrade guide"}]\n',
             "do not quote a whole line")):
        done = _refused(tmp_path, project, "input_report", sample, reply)
        assert said in done.error, (reply, done.error)


def test_a_check_writer_ends_honestly_when_the_fix_is_already_in(tmp_path, project, installed):
    """check_writer's cases are both errors (a fix that does not fix, a crash), so its honest
    path is shown here: a fix already in the code ends "not reproducible", no model call."""
    sample = installed("check_writer")
    run = tmp_path / "already"
    done = _walk(project, run, "check_writer", {**sample, "target": "./fixtures/already_fixed"})
    assert done.exit_ok and done.calls == 0 and done.mode.score(done) == 0.0, done.error
    assert _verdict(run) == outcomes.NOT_REPRODUCIBLE and not (run / "result" / "changes.patch").exists()


def _ops(name: str):
    """An example's ops module, imported from the example as its package."""
    import importlib
    import importlib.util

    saved = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        package = f"_worked_example_{name}"
        if package not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                package, examples.root() / name / "__init__.py",
                submodule_search_locations=[str(examples.root() / name)])
            module = importlib.util.module_from_spec(spec)
            sys.modules[package] = module
            spec.loader.exec_module(module)
        return importlib.import_module(f"{package}.ops")
    finally:
        sys.dont_write_bytecode = saved


def test_a_quote_must_be_a_whole_line_of_a_file_in_the_folder(tmp_path):
    """`input_report.ops.quoted`: a whole line inside the folder counts; a line of a file
    outside it (by `..` or an absolute path), of the report itself, or too short, does not."""
    ops = _ops("input_report")
    folder, outside = tmp_path / "folder", tmp_path / "secret.txt"
    folder.mkdir()
    line = "TODO: rotate the signing keys"
    (folder / "app.py").write_text(f"x = 1\n    # {line}\n")
    (folder / "report.json").write_text(f"{line}\n")
    outside.write_text(f"{line}\n")
    assert ops.quoted(folder, {"file": "app.py", "quote": f"# {line}"})
    assert not ops.quoted(folder, {"file": "app.py", "quote": line})  # part of a line
    assert not ops.quoted(folder, {"file": "../secret.txt", "quote": line})
    assert not ops.quoted(folder, {"file": str(outside), "quote": line})
    assert not ops.quoted(folder, {"file": "report.json", "quote": line})
    assert not ops.quoted(folder, {"file": "app.py", "quote": "x = 1"})


def test_the_fixers_protected_files_and_the_test_writers_tie(tmp_path):
    """`fix_repro.ops.protected` covers tests, conftest.py and pytest's configuration
    anywhere; `repro_test.ops.tied_tests` judges only tests whose every assertion uses
    the code's values, and names every float compared with `==`."""
    import ast

    protected = _ops("fix_repro").protected
    assert all(protected(p) for p in ("tests/test_calc.py", "conftest.py", "pkg/conftest.py", "pytest.ini",
                                      "setup.cfg", "pyproject.toml", "test_x.py", "src/x_test.py",
                                      "tests/helpers.py", "sitecustomize.py"))
    assert not any(protected(p) for p in ("calc.py", "src/pkg/core.py", "latest.py"))
    # Source __init__.py is protected unless the claim's target names it.
    assert protected("pkg/__init__.py")
    assert protected("src/pkg/__init__.py")
    assert not protected("pkg/__init__.py", claim_target="pkg/__init__.py::test_api")
    assert protected("other/__init__.py", claim_target="pkg/__init__.py::test_api")
    tied_tests = _ops("repro_test").tied_tests
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    source = ("import pytest\nfrom calc import add\n\n"
              "def test_direct():\n    assert add(2, 3) == 5\n\n"
              "def test_assigned():\n    total = add(2, 3)\n    assert total == 5\n\n"
              "def test_raises():\n    with pytest.raises(TypeError):\n        add(None, 1)\n\n"
              "def test_free():\n    assert 1 == 2\n\n"
              "def test_mixed():\n    total = add(1, 1)\n    assert total == 2\n    assert 1 == 2\n\n"
              "def test_float():\n    assert add(0.5, 0.25) == 0.75\n")
    tied, floats = tied_tests(ast.parse(source), tmp_path)
    assert tied == ["test_direct", "test_assigned", "test_raises", "test_float"]
    assert floats == ["line 24"]


@pytest.mark.parametrize("name, knobs, reply", [
    ("fix_repro", {}, "===FILE: conftest.py===\nimport calc\n"),
    ("repro_test", {"fix_patch": ""}, TEST_HEAD + "def test_x():\n    assert 1 == 2\n"),
    ("check_writer", {}, "===FILE: checks/check_defect.py===\nimport sys\nsys.exit(0)\n"),
    ("input_report", {}, '===FILE: report.json===\n[]\n'),
])
@pytest.mark.parametrize("attempts", [1, 3])
def test_the_attempts_knob_is_the_number_of_model_calls(tmp_path, project, installed, name, knobs,
                                                        reply, attempts):
    """A reply that never passes is tried exactly `attempts` times (the gate counts its own
    visits, `ctx.attempt`, from 1), then the run stops with an error."""
    done = _refused(tmp_path, project, name, {**installed(name), **knobs}, reply, attempts=attempts)
    assert done.calls == attempts, (done.calls, done.error)
    assert f"after {attempts} attempt(s)" in done.error


@pytest.mark.parametrize("name", sorted(CASES))
def test_each_example_is_small_honest_and_documented(name):
    """Small enough to read as a pattern; verdicts from `outcomes` or the input itself; the
    claim checked and kept before any model call, with an honest "not reproducible"; inputs
    through the run's own copy; results as `result/`; an output scope; a crash case; a
    README to the outline; and where its borrowed patterns came from."""
    from refactory_dsh import create_ops

    root = examples.root() / name
    code = sum(len(path.read_text().splitlines()) for path in root.glob("*.py"))
    assert 150 <= code <= 580, code
    ops = (root / "ops.py").read_text()
    for said in ("repo_change.locate(", "repo_change.report(", "outcomes.record_claim(",
                 "outcomes.not_reproducible(", "ctx.attempt", "--name-status", "remote-factory"):
        assert said in ops, said
    for forbidden in ("returncode", "git init", "chmod", "attempts_used"):
        assert forbidden not in ops, forbidden
    mode = (root / "mode.py").read_text()
    assert "output_scope = (" in mode and "def score(" in mode and "unscored_reason" not in mode
    cases = json.loads((root / adversarial.FILE).read_text())
    assert len(cases) == 2 and any("crash" in case["why"] or "not text" in case["why"] for case in cases)
    assert "fail" in {case["expect"] for case in cases}
    readme = (root / "README.md").read_text()
    for said in (f"refactory run {name}/", "From the project folder", f".factory/interactive/{name}-",
                 "result/", "not reproducible"):
        assert said in readme, said
    assert create_ops.readme_problems(root) == []


def test_the_examples_ship_as_package_data():
    """An installed refactory carries the examples: they are under the package, and the
    package data names them."""
    assert examples.root().is_relative_to(Path(examples.__file__).parent)
    pyproject = (REPO_ROOT / "refactory" / "pyproject.toml").read_text()
    assert '"data/examples/**/*"' in pyproject


# ── which example a builder is shown ─────────────────────────────────────────────────────
def test_the_declared_output_kind_decides(tmp_path):
    """The plan's `output.kind` (C57) picks the example, whatever the brief's words say."""
    for kind, name in (("changes_code", "fix_repro"), ("writes_test", "repro_test"),
                       ("writes_check", "check_writer"), ("writes_report", "input_report")):
        picked = examples.select("Fix the parser and summarize the errors", kind=kind)
        assert picked.example.name == name and picked.extra is None and "declares" in picked.reason
    assert examples.declared_kind('{"output": {"kind": "writes_test", "success": "x"}}') == "writes_test"
    assert examples.declared_kind({"output_kind": "writes_report"}) == "writes_report"
    assert examples.declared_kind({"output": {"kind": "writes_poems"}}) == ""


@pytest.mark.parametrize("brief, name", [
    # What the review found mis-picked.
    ("Catch exceptions in the payment handler", None),
    ("Write a tool that checks whether a patch applies cleanly", "check_writer"),
    ("Fix every flake8 lint warning", None),
    ("Check that every function has a docstring", "check_writer"),
    ("Fix the bug report generator", "fix_repro"),
    # Plain briefs of each kind.
    ("Add regression tests for the date parser", "repro_test"),
    ("Make the failing test in tests/test_io.py pass", "fix_repro"),
    ("Summarize the error lines in a folder of logs", "input_report"),
    ("Write a check script that exits 1 while the null-pointer defect is present", "check_writer"),
    ("Help our team with the payments service", None),
])
def test_a_brief_with_no_declared_kind_is_read_for_its_words(brief, name):
    picked = examples.select(brief)
    assert (picked.example.name if picked.example else None) == name, picked


def test_at_most_one_example_is_shown_whole(tmp_path):
    """A brief of two kinds gets the first whole and the second's ops.py only; a brief of
    none gets the safe parts, never another kind's pattern."""
    ctx = nn.RunContext(tmp_path / "run")
    said = examples.write_reference(ctx, "Fix the crash in the parser and write a regression test for it")
    text = ctx.read_text("reference.md")
    assert "`repro_test`, `fix_repro`" in said and "adapt this pattern; don't search other checkouts" in text
    assert text.count("# --- ops.py ---") == 2 and text.count("# --- README.md ---") == 1
    assert text.count("# --- mode.py ---") == 1 and len(text) < 46000, len(text)
    said = examples.write_reference(ctx, "Catch exceptions in the payment handler")
    text = ctx.read_text("reference.md")
    assert "No worked example" in said and text.endswith(examples.SKELETON)
    assert "# --- " not in text and "outcomes.not_reproducible" in text


def test_skeleton_has_standard_task_bound_score():
    """The SKELETON tells the builder the standard score() for Task-bound harnesses."""
    assert 'sum(scores) / len(scores)' in examples.SKELETON
    assert 'entry["score"]' in examples.SKELETON
    assert "item_scores" in examples.SKELETON


def test_a_new_package_gets_the_example_and_a_named_reference_keeps_its_own(tmp_path):
    """`create_ops.write_reference`: no reference named, the example of the brief's kind;
    a package it extends, that package's source, as before."""
    from refactory_dsh import create_ops

    ctx = nn.RunContext(tmp_path / "run")
    said = create_ops.write_reference(ctx, "", "", "Write a check script that detects the defect")
    assert "`check_writer`" in said and "## check_writer/write_check" in ctx.read_text("reference.md")
    said = create_ops.write_reference(ctx, "", "fix_pack/make_pass", "Write a check script")
    assert "fix_pack" in said and "check_writer" not in ctx.read_text("reference.md")


def test_the_strategy_review_picks_by_the_declared_kind(tmp_path):
    """At the strategy review the plan's declared output kind decides; a plan that declares
    none is read for its approach; a revision keeps the package it revises."""
    from refactory_dsh import create_ops

    ctx = nn.RunContext(tmp_path / "run")
    ctx.write_json("brief.json", {"brief": "Fix the payments service", "extends": "", "mode": ""})
    create_ops._reference_for_strategy(ctx, json.dumps(
        {"chosen": "change the handler", "output": {"kind": "writes_report", "success": "x"}}))
    assert "`input_report`" in ctx.facts["reference"]
    create_ops._reference_for_strategy(ctx, json.dumps({"chosen": "add regression tests per issue"}))
    assert "`repro_test`" in ctx.facts["reference"]
    ctx.write_json("brief.json", {"brief": "x", "extends": "", "mode": "fix_pack/make_pass"})
    ctx.facts.pop("reference")
    create_ops._reference_for_strategy(ctx, "{}")
    assert "reference" not in ctx.facts, "a revision keeps the package it revises"


def test_the_builder_prompts_point_at_reference_md_in_one_line():
    from refactory_dsh import create
    from refactory_dsh.create import CreateMode

    assert create.REFERENCE_LINE.count("\n") == 2 and len(create.REFERENCE_LINE) < 120
    assert CreateMode().graph().nodes["emit"].prompt_template.count(create.REFERENCE_LINE) == 1
    # Design mode is not given the examples.
    from refactory_dsh.design import DesignMode
    assert create.REFERENCE_LINE not in DesignMode().graph().nodes["emit"].prompt_template


# ── bytecode hygiene ──────────────────────────────────────────────────────────


def _pyc_under(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*")
                  if p.suffix == ".pyc" or p.name == "__pycache__")


def test_no_bytecode_after_walker_and_package_check(tmp_path, project, installed, monkeypatch):
    """Running fix_repro twice — once on the walker, once through package_check — leaves
    no .pyc or __pycache__ under the example's source fixtures.

    Only ``fixtures/`` is checked: importing the example's own ``ops.py`` and ``mode.py``
    (any earlier test may) writes ``fix_repro/__pycache__`` at the example root, which
    is ordinary Python and not the leak. Bytecode already under ``fixtures/`` is residue
    of an earlier test session, so it is cleared first."""
    source = examples.root() / "fix_repro" / "fixtures"
    for stale in sorted(source.rglob("__pycache__")):
        shutil.rmtree(stale, ignore_errors=True)
    assert not _pyc_under(source)

    sample = installed("fix_repro")
    _walk(project, tmp_path / "walker-run", "fix_repro", sample)
    assert not _pyc_under(source), "walker left bytecode in the source"

    scenario = _fake_model(tmp_path / "model", monkeypatch)
    _scenario_for(scenario, "fix_repro")
    ctx = _check_ctx(tmp_path, monkeypatch, "fix_repro")
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    assert not _pyc_under(source), "package_check left bytecode in the source"


def test_fixture_copy_skips_pycache(tmp_path):
    """Installing a package whose fixtures hold a stale __pycache__ leaves it out
    (`create_ops.swap_in`, the copy that puts a package's files in place)."""
    from refactory_dsh import create_ops

    src = tmp_path / "src"
    (src / "tests" / "__pycache__").mkdir(parents=True)
    (src / "tests" / "test_calc.py").write_text("def test_add(): assert 1 + 1 == 2\n")
    (src / "tests" / "__pycache__" / "test_calc.cpython-312.pyc").write_bytes(b"stale")
    (src / "calc.py").write_text("def add(a, b): return a + b\n")
    dest = tmp_path / "installed" / "pkg"
    create_ops.swap_in(src, dest)
    assert (dest / "tests" / "test_calc.py").is_file()
    assert (dest / "calc.py").is_file()
    assert not (dest / "tests" / "__pycache__").exists()
    assert not list(dest.rglob("*.pyc"))


#: Every way to make an import of one's own the gate now refuses (`repro_gate`).
IMPORT_TRICKS = (
    'exec("x = 1")',
    'eval("1 + 1")',
    'compile("x = 1", "<s>", "exec")',
    'import runpy\nrunpy.run_path("calc.py")',
    'from runpy import run_module',
    'import importlib.machinery',
    'from importlib.machinery import SourceFileLoader',
    '__import__("calc")',
    'import builtins\nbuiltins.__import__ = fake',
    'import builtins\nsetattr(builtins, "__import__", fake)',
    'import sys\ngetattr(sys, "path")',
    'import sys\nvars(sys)',
    'import sys\nx = sys',
    'import sys\ndef f():\n    return f(sys)',
    'import sys\nsys.__dict__',
    'import sys as s\ns.path.insert(0, "src")',
    'import site\nsite.addsitedir("/tmp/stubs")',
    'import sys\nsys.path.__setitem__(0, "src")',
    'import sys\nsys.path.__iadd__(["src"])',
)


@pytest.mark.parametrize("source", IMPORT_TRICKS)
def test_import_tricks_are_refused(source):
    """Any `exec`/`compile`/`eval`, `runpy`, importlib machinery/loaders, `__import__`,
    `site.addsitedir`, a dunder-mutated `sys.path`, and a `sys` used as a value are all
    an import of the test's own, never the repository's module."""
    import ast

    from refactory_dsh import repro_gate

    assert repro_gate.import_stubbing(ast.parse(source)), source


def test_a_file_path_that_climbs_out_of_the_repo_is_refused(tmp_path):
    """`Path(__file__).parents[4]` can reach /tmp; the copy root tells it from a path
    inside the repository."""
    import ast

    from refactory_dsh import repro_gate

    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "src").mkdir()
    source = repo / "tests" / "test_x.py"
    inside = ("import sys\nfrom pathlib import Path\n"
              "sys.path.insert(0, str(Path(__file__).parent.parent / \"src\"))\n")
    assert repro_gate.import_stubbing(ast.parse(inside), repo, source=source) == []
    outside = ("import sys\nfrom pathlib import Path\n"
               "sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / \"x\"))\n")
    assert repro_gate.import_stubbing(ast.parse(outside), repo, source=source)


# ── a target that is not Python (the Java example) ───────────────────────────────────────


@pytest.mark.parametrize("brief, kind, name", [
    # A Maven test writer gets the example that is for one: by its words, and by a declared kind.
    ("Write a JUnit regression test for each bug report in a Maven project", "", "java_repro_test"),
    ("JUnit tests for the bug reports of our Maven services", "writes_test", "java_repro_test"),
    # Any other brief that names a JVM target gets no example, never a Python one.
    ("Fix a failing JUnit test in a Maven project", "", None),
    ("Fix a failing JUnit test in a Maven project", "changes_code", None),
    ("Write a JUnit regression test for each bug report in a Gradle project", "", None),
    ("JUnit tests for the bug reports of our Gradle services", "writes_test", None),
    ("Add regression tests to a Java project", "", None),
    ("Report every TODO left in a Java project", "writes_report", None),
    # Briefs that name no such target are picked as before.
    ("Add regression tests for the date parser", "", "repro_test"),
    ("Fix the parser and summarize the errors", "writes_test", "repro_test"),
    ("Write tests for the javascript parser", "", "repro_test"),
    ("Fix the crash in the parser and write a regression test for it", "changes_code", "fix_repro"),
])
def test_a_brief_for_a_jvm_target_is_shown_the_example_for_it_or_none(brief, kind, name):
    """Mutation: pick a declared kind's example without looking at the brief's target →
    the Maven brief of kind writes_test gets the Python test writer. Mutation: let a JVM
    brief no example is for fall back to the others → the Gradle briefs get Python ones."""
    picked = examples.select(brief, kind=kind)
    assert (picked.example.name if picked.example else None) == name, picked
    assert picked.extra is None or not picked.extra.target


def test_a_plan_that_names_a_jvm_target_gets_no_python_example_and_an_accurate_reason():
    """The plan's words name the target as well as the brief's, "JVM" among them; and a
    declared kind with no example for the target is said as that, not as no kind declared."""
    assert examples.select("Add regression tests for the parser").example.name == "repro_test"
    assert examples.select("Add regression tests for the parser",
                           "plan: target is a JVM app").example is None
    declared = examples.select("Fix a failing JUnit test in a Maven project", kind="changes_code")
    assert declared.example is None and "declares its output kind `changes_code`" in declared.reason
    assert "no example of that kind is for the brief's target" in declared.reason
    assert "declares none" not in declared.reason


def test_a_maven_run_of_the_example_may_be_silent_for_ten_minutes(tmp_path, monkeypatch):
    """A compiler or a test can say nothing for minutes: the example's Maven runs are
    stopped after 600 s of silence, not a command's usual 180 s, and print as they go.

    Mutation: drop ``inactivity_s`` from `maven_test` → the usual limit applies."""
    from refactory_dsh.data.examples.java_repro_test import ops

    seen = {}

    def ran(cmd, cwd, env=None, *, inactivity_s=None):
        seen.update(cmd=list(cmd), inactivity_s=inactivity_s)
        return outcomes.ScriptOutcome(returncode=1, stdout="", stderr="", crashed=False)

    monkeypatch.setattr(ops, "run_script", ran)
    _ran, verdict, said = ops.maven_test(tmp_path, "ReproTest")
    assert seen["inactivity_s"] == 600 and "--quiet" not in seen["cmd"] and "-q" not in seen["cmd"]
    assert verdict == outcomes.CRASHED and "Maven wrote no test report for ReproTest" in said


def test_a_machine_that_cannot_build_the_target_is_refused_in_plain_words(tmp_path, project, installed,
                                                                           monkeypatch):
    """A Java runtime without a compiler is on PATH like a JDK; the build then fails late,
    in the build tool's words, as if the code were wrong. The mode says it at its first
    step, before any model call: no Maven, no Java, or no compiler, and what to install."""
    from refactory_dsh.data.examples.java_repro_test import ops

    def machine(name: str, *programs: str) -> Path:
        folder = tmp_path / name / "bin"
        folder.mkdir(parents=True)
        for program in programs:
            (folder / program).write_text("#!/bin/sh\nexit 0\n")
            (folder / program).chmod(0o755)
        return folder

    rest = os.pathsep.join(entry for entry in os.environ["PATH"].split(os.pathsep)
                           if not any((Path(entry) / tool).exists() for tool in ("mvn", "java", "javac")))
    monkeypatch.delenv("JAVA_HOME", raising=False)
    monkeypatch.setenv("PATH", rest)
    assert "Maven (`mvn`) is not on PATH" in ops.toolchain_problem()
    monkeypatch.setenv("PATH", f"{machine('no-java', 'mvn')}{os.pathsep}{rest}")
    assert "`java` is not on PATH; install a JDK" in ops.toolchain_problem()
    runtime = machine("runtime", "mvn", "java")
    monkeypatch.setenv("PATH", f"{runtime}{os.pathsep}{rest}")
    problem = ops.toolchain_problem()
    assert f"the Java at {runtime.parent} is a runtime without a compiler" in problem
    assert "install a full JDK, or set JAVA_HOME to one" in problem
    # The run stops there, with those words and no model call.
    done = _walk(project, tmp_path / "run", "java_repro_test", installed("java_repro_test"))
    assert not done.exit_ok and done.calls == 0
    assert "cannot build the project on this machine" in done.error and "without a compiler" in done.error
    # A JDK that JAVA_HOME names is used, whatever `java` is on PATH.
    monkeypatch.setenv("JAVA_HOME", str(machine("jdk", "java", "javac").parent))
    assert ops.toolchain_problem() == ""


def test_the_skeleton_is_a_shape_for_any_target_and_forces_no_test_runner():
    """With no example of the brief's kind the builder gets the general shape, and takes
    the language and the test runner from the target."""
    skeleton = examples.SKELETON
    headings = [line for line in skeleton.splitlines() if line.startswith("## ")]
    assert headings == ["## 1. Prepare", "## 2. Do the work",
                        "## 3. The tool's own check, on the real output",
                        "## 4. An honest ending"]
    assert "test runner from the target itself" in skeleton
    for forced in ("conftest", "pytest's configuration", "holds two cases"):
        assert forced not in skeleton, forced
    # The crash case stays, said for any runner; a missing report is no pass.
    assert "one of them the tool's own check not running (a crash, a build" in skeleton
    assert "A missing report is a did-not-run" in skeleton
    assert "four" not in examples.select("nothing that names a kind").reason
