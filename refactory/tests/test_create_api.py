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
    assert len(create_ops._outcomes_section()) <= 2500  # api.md stays short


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
    used |= {name for name in functions if re.search(rf"\b{name}\b", body)}
    assert {"record_claim", "claim_from_tests", "run_tests", "not_reproducible",
            "Unreachable", "BEFORE"} <= used
    for name in used:
        if name.isupper():
            assert f"outcomes.{name} (" in section, name
        else:
            _helper_line(name)
