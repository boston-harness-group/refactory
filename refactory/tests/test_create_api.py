"""The authoring API's example must resolve in the generated-package namespace."""

from importlib import import_module
from textwrap import dedent

import pytest
import refactory_packages

from refactory_dsh import create_ops, nn, registry
from refactory_dsh.nn.resolve import resolve


@pytest.fixture
def example_package(tmp_path, monkeypatch):
    # Compile the supplied example itself, without correcting its import strings.
    source = dedent(create_ops.API.split("\n\n", 1)[1].split("\nFor required", 1)[0])
    first = dedent(
        create_ops.API.split("An operation is a plain function of the run context:\n\n", 1)[1]
        .split("\nThe context", 1)[0]
    )
    package_dir = registry.workspace_root(tmp_path) / "my_pkg"
    package_dir.mkdir(parents=True)
    (package_dir / "__init__.py").write_text(source)
    (package_dir / "ops.py").write_text(
        first + "\n" + dedent("""\
        def check(ctx):
            return "proceed"

        def done(ctx):
            return {"best": ctx.read_json("a.json")["value"]}

        def observe(ctx):
            return {"spread": 0}
        """)
    )
    monkeypatch.setattr(refactory_packages, "__path__", list(refactory_packages.__path__))
    previous = getattr(refactory_packages, "my_pkg", None)
    try:
        yield registry.load("my_pkg", tmp_path), package_dir
    finally:
        registry._evict_workspace("my_pkg", tmp_path)
        if previous is None:
            vars(refactory_packages).pop("my_pkg", None)
        else:
            refactory_packages.my_pkg = previous


def test_api_manifest_imports_generated_operation_module(example_package):
    package, package_dir = example_package
    assert package.ids() == ["my_pkg/shortname"]
    assert len(package.ops) == 1
    assert import_module(package.ops[0]).__file__ == str(package_dir / "ops.py")


@pytest.mark.parametrize("node_id", ["first", "check", "done", "observe"])
def test_api_node_references_resolve_in_workspace(example_package, node_id, tmp_path):
    package, _ = example_package
    mode = package.mode("shortname")()
    nodes = {**mode.graph().nodes, **{node.id: node for node in mode.insertable()}}
    node = nodes[node_id]
    operation = resolve(node.call or node.evaluator)
    assert operation.__name__ == node_id
    if node_id == "first":
        ctx = nn.RunContext(tmp_path, knobs={"rounds": 5}, facts={})
        assert operation(ctx) == {"a": 5}
        assert ctx.read_json("a.json") == {"value": 5}


# api.md lists the outcomes helpers' real arguments, generated from outcomes.py: a builder
# that saw `run_tests` only in an example guessed `timeout_s=` and lost a build
# (c2_rc4_1210_0550).

def _helper_line(name):
    lines = [line for line in create_ops.API.splitlines()
             if line.startswith(f"  outcomes.{name}(")]
    assert len(lines) == 1, (name, lines)
    return lines[0]


def test_api_md_gives_run_tests_its_real_arguments():
    """The builder reads `inactivity_s`, not a guessed `timeout_s`, and every parameter
    each listed helper takes is on its line."""
    import inspect

    from refactory_dsh import outcomes

    line = _helper_line("run_tests")
    assert line.startswith("  outcomes.run_tests(args, cwd, env=None, *, python=None, "
                           "judge=None, inactivity_s=None) -> TestOutcome — ")
    assert "timeout_s" not in create_ops.API
    for name in create_ops.OUTCOMES_HELPERS:
        signature = _helper_line(name).split(" — ", 1)[0]
        for parameter in inspect.signature(getattr(outcomes, name)).parameters:
            assert f"{parameter}" in signature, (name, parameter)


def test_api_md_outcomes_section_is_generated_from_the_signatures(monkeypatch):
    """Changing a helper's signature or docstring changes api.md's text: it is generated,
    not written out, and API carries the generated section."""
    from refactory_dsh import outcomes

    assert create_ops._outcomes_section() in create_ops.API

    def run_tests(args, cwd, *, deadline_s=30):
        """Run the tests until the deadline. More detail here."""

    monkeypatch.setattr(outcomes, "run_tests", run_tests)
    section = create_ops._outcomes_section()
    assert "  outcomes.run_tests(args, cwd, *, deadline_s=30) — Run the tests until the " \
           "deadline.\n" in section
    assert "inactivity_s=None) -> TestOutcome" not in section
    assert "More detail here" not in section
    # api.md stays short; `read_report` and the test outcomes' names came with the example
    # whose target is not Python, which reads a build's own report.
    assert len(create_ops._outcomes_section()) <= 2750


def test_every_outcomes_name_api_md_uses_is_listed():
    """Each `outcomes.<name>` the API's prose and examples use, and each outcomes function
    named bare there, has its own line in the generated section (constants: the stage line)."""
    import inspect
    import re

    from refactory_dsh import outcomes

    section = create_ops._outcomes_section()
    body = create_ops.API.replace(section, "")
    used = set(re.findall(r"outcomes\.([A-Za-z_]\w*)", body))
    functions = {name for name, obj in vars(outcomes).items()
                 if inspect.isfunction(obj) and obj.__module__ == outcomes.__name__
                 and not name.startswith("_")}
    # A quoted name is a fact's or a file's (the remap's "claim_verdict"), not the function.
    bare = re.sub(r'"\w+"', "", body)
    used |= {name for name in functions if re.search(rf"\b{name}\b", bare)}
    assert {"record_claim", "claim_from_tests", "run_tests", "not_reproducible",
            "Unreachable", "BEFORE"} <= used
    for name in used:
        if name.isupper():
            assert f"outcomes.{name} (" in section, name
        else:
            _helper_line(name)


# api.md names what builders had to guess in rc5: the keys `not_reproducible` returns (a
# reviewer sent a design back because `prepare`'s produces lacked them), `ctx.attempt` (a
# reviewer flagged it as undocumented) and `worktree.venv_bin`'s arguments (a builder
# passed one; it takes none). Each is generated from the code.

def test_api_md_names_the_keys_not_reproducible_returns(tmp_path):
    """The keys api.md names are the keys the function returns, and the remap api.md
    shows is the one the worked examples use."""
    from pathlib import Path

    from refactory_dsh import outcomes

    before = outcomes.ClaimRun(holds=False, detail="passes on the original")
    returned = outcomes.not_reproducible(tmp_path, before)
    assert tuple(returned) == outcomes.NOT_REPRODUCIBLE_KEYS == ("verdict", "detail")
    assert ("  outcomes.not_reproducible returns a dict with the keys verdict, detail: an op "
            "that returns it as is lists verdict, detail in its produces;") in create_ops.API
    remap = create_ops.NOT_REPRODUCIBLE_REMAP
    assert f"`{remap}`" in create_ops._outcomes_section()
    assert f"        {remap}   # declared in this node's produces\n" in create_ops.API
    examples = Path(create_ops.__file__).parent / "data" / "examples"
    for name in ("check_writer", "repro_test", "input_report", "fix_repro"):
        assert f"    {remap}\n" in (examples / name / "ops.py").read_text(), name
    # api.md stays short; `read_report` and the test outcomes' names came with the example
    # whose target is not Python, which reads a build's own report.
    assert len(create_ops._outcomes_section()) <= 2750


def test_api_md_documents_ctx_attempt_and_not_the_runtime_dependent_iteration():
    # ctx.iteration is a whole-run step count on the walker and always 0 on the spine, so
    # a package that used it would behave differently by runtime: api.md offers only attempt.
    lines = create_ops.API.splitlines()
    at = lines.index("`ctx.attempt` (use it for retry limits and loop visits):")
    assert lines[at + 1].startswith("  ctx.attempt — This node's visit in the run, from 1: it "
                                    "goes up each time the run comes back to the node")
    assert "ctx.iteration" not in create_ops.API
    assert "<<RUN_CONTEXT>>" not in create_ops.API


def test_api_md_gives_venv_bin_its_real_signature():
    assert ("  worktree.venv_bin() -> Path — The `bin` folder of the venv whose python has "
            "refactory_dsh and the packages installed.\n") in create_ops.API
    assert "  worktree.git(repo, *args, env=None) -> str — " in create_ops.API
    assert "  worktree.recorded(run) -> Worktree | None — " in create_ops.API
    assert "  worktree.Worktree: path, branch, base, head, target, run.\n" in create_ops.API
    assert len(create_ops._helpers_section()) <= 1000  # api.md stays short


def test_the_new_api_md_text_is_generated_from_the_code(monkeypatch):
    """Changing the returned keys, a worktree helper's signature or RunContext's comment
    changes api.md's text."""
    import inspect

    from refactory_dsh import outcomes, worktree
    from refactory_dsh.nn.executor import context

    monkeypatch.setattr(outcomes, "NOT_REPRODUCIBLE_KEYS", ("verdict", "detail", "why"))
    assert "the keys verdict, detail, why:" in create_ops._outcomes_section()

    def venv_bin(flavour="py"):
        """Where the binaries are."""

    monkeypatch.setattr(worktree, "venv_bin", venv_bin)
    assert "  worktree.venv_bin(flavour='py') — Where the binaries are." \
        in create_ops._helpers_section()

    source = inspect.getsource(context.RunContext.__init__).replace(
        "#: This node's visit in the run, from 1:", "#: The visit, counted from 1:")
    monkeypatch.setattr(inspect, "getsource", lambda obj: source)
    assert create_ops._run_context_section().startswith(
        "  ctx.attempt — The visit, counted from 1: it goes up")
    monkeypatch.setattr(inspect, "getsource",
                        lambda obj: source.replace("        self.attempt = 1\n", ""))
    with pytest.raises(ValueError, match="RunContext.attempt has no"):
        create_ops._run_context_section()


# Reviewers flag a call to a refactory_dsh name api.md does not document (#978), so code a
# builder copies from the worked examples (`reference.md`) must not draw that finding: rc5
# C2's reviewers flagged `worktree.recorded()` and `worktree.git()`.

def _example_calls():
    """Every `refactory_dsh` function or class the worked examples call, as
    ``module.name``, read from their source with a plain scan (not `_example_names`)."""
    import re

    from refactory_dsh import examples

    calls = set()
    for path in examples.ROOT.rglob("*.py"):
        text = path.read_text()
        modules = {name.strip().split(" as ")[-1]: name.strip().split(" as ")[0]
                   for line in re.findall(r"^\s*from refactory_dsh import (.+)$", text, re.M)
                   for name in line.split(",")}
        for alias, module in modules.items():
            calls |= {f"{module}.{name}" for name in re.findall(rf"\b{alias}\.(\w+)\(", text)}
        for module, names in re.findall(r"^\s*from refactory_dsh\.([\w.]+) import (.+)$", text, re.M):
            for name in (n.strip().split(" as ")[-1] for n in names.split(",")):
                if re.search(rf"(?<![\w.]){name}\(", text):
                    calls.add(f"{module.split('.')[-1]}.{name}")
    return calls


def test_every_function_the_worked_examples_call_is_in_api_md():
    calls = _example_calls()
    assert {"worktree.git", "worktree.recorded", "run_inputs.original", "outcomes.read_claim",
            "outcomes.ClaimRun", "nn.Verdict", "repo_change.locate"} <= calls
    missing = sorted(call for call in calls if f"{call}(" not in create_ops.API)
    assert not missing, missing


def test_the_helpers_section_follows_what_the_examples_call(tmp_path, monkeypatch):
    """A worktree helper a worked example starts calling is listed without editing
    create_ops: the list comes from the examples, not from a hand-kept tuple."""
    from refactory_dsh import examples

    assert "worktree.diff(" not in create_ops.API
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "ops.py").write_text(
        "from refactory_dsh import worktree\n\ndef op(ctx):\n    worktree.diff(ctx.workdir)\n")
    monkeypatch.setattr(examples, "ROOT", tmp_path)
    assert "\n  worktree.diff(" in create_ops._helpers_section()
