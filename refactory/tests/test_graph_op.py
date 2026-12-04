"""``refactory graph-op``: one operator applied to a package's mode as a change to its code.

- success writes the patched ``mode.py`` and records the op in ``.origin.json``;
- a refusal (an unknown step, a protected node, a frozen knob, the mode's own invariant)
  exits non-zero and leaves every file byte-identical;
- ``--dry-run`` prints the change and leaves every file byte-identical;
- a structural op round-trips: load, op, reload builds the expected graph;
- in a run's workspace (the package root is a git repository) the record stays out of the
  package, and the search for the package never leaves the workspace;
- the help's operator list is the catalogue's.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from refactory_dsh import cli, graph_op
from refactory_dsh.code_edits import load_mode_from_source
from refactory_dsh.nn import edits as nn_edits
from test_create_keep_files import project  # noqa: F401 - the fixture: a project of its own

INIT = '''from refactory_dsh.nn import Package

from .mode import Demo

PACKAGE = Package(
    name="{name}",
    description="a two-step demo",
    modes=(Demo,),
    ops=("refactory_packages.{name}.ops",),
    trust="generated",
)
'''

OPS = '''def finish(ctx):
    return {"answer": ctx.read_text("draft.md")}
'''

MODE = '''from refactory_dsh import nn
from refactory_dsh.nn.graph import Graph, Node
from refactory_dsh.nn.knob import Knob


class Demo(nn.Mode):
    name = "basic"

    @classmethod
    def declare(cls) -> dict[str, Knob]:
        return {
            "topic": Knob("cats", "str", description="what to write about"),
            "budget": Knob(3, "int", lo=1, hi=9, frozen=True, description="fixed"),
        }

    def build(self) -> Graph:
        graph = Graph()
        graph.add(Node("draft", "agent", prompt_template="Write about {{topic}} in {{budget}} lines.",
                       knobs=("topic", "budget"), writes=("draft.md",)))
        graph.add(Node("finish", "op", call="refactory_packages.NAME.ops:finish",
                       reads=("draft.md",), produces=("answer",)))
        graph.connect("draft", "finish")
        return graph

    def protected_nodes(self) -> tuple[str, ...]:
        return ("finish",)
INVARIANTS
    def score(self, run) -> float:
        return 0.0
'''

#: A mode invariant the operators know nothing of: one agent step only.
AGENT_LIMIT = '''
    def invariants(self):
        def one_agent(graph, knobs):
            agents = [n for n in graph.nodes.values() if n.kind == "agent"]
            return None if len(agents) <= 1 else f"{len(agents)} agent steps; this mode has one"
        return (nn.Invariant("one-agent", "one agent step", one_agent),)
'''

LOOP = {"step": "draft", "judge": "agent", "text": "Is it about the topic?"}


def write_package(root: Path, name: str = "gopdemo", *, invariant: bool = False,
                  origin: dict | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "__init__.py").write_text(INIT.format(name=name))
    (root / "ops.py").write_text(OPS)
    (root / "mode.py").write_text(MODE.replace("NAME", name)
                                  .replace("INVARIANTS", AGENT_LIMIT if invariant else ""))
    if origin is not None:
        (root / ".origin.json").write_text(json.dumps(origin, indent=2))
    return root


def project_package(tmp_path: Path, **kwargs) -> Path:
    """A project with the package installed at .factory/packages/gopdemo."""
    return write_package(tmp_path / "project" / ".factory" / "packages" / "gopdemo", **kwargs)


def snapshot(root: Path) -> dict[str, bytes]:
    """Every file under ``root``, by relative path, with its bytes."""
    return {str(path.relative_to(root)): path.read_bytes()
            for path in sorted(root.rglob("*")) if path.is_file()}


def run(argv: list[str], cwd: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    monkeypatch.chdir(cwd)
    code = cli.main(["graph-op", *argv])
    out = capsys.readouterr()
    return code, out.out, out.err


def built(root: Path) -> dict:
    """What the mode's code on disk builds now, loaded afresh from its file."""
    with graph_op.importable("gopdemo", root):
        _, state = load_mode_from_source((root / "mode.py").read_text(), "Demo",
                                         package="refactory_packages.gopdemo",
                                         source_file=str(root / "mode.py"))
    return state


def edges(state: dict) -> set[tuple[str, str, str | None]]:
    return {(edge["source"], edge["target"], edge.get("condition"))
            for edge in state["graph"]["edges"]}


# ── success ───────────────────────────────────────────────────────────────


def test_success_writes_code_and_records_the_op(tmp_path, monkeypatch, capsys):
    root = project_package(tmp_path, origin={"run_id": "r1", "smoke": "passed",
                                             "trust": "generated"})
    before = (root / "mode.py").read_text()
    code, out, err = run(["gopdemo/basic", "loop", "--args", json.dumps(LOOP)],
                         tmp_path / "project", monkeypatch, capsys)
    assert code == 0, err
    after = (root / "mode.py").read_text()
    assert after != before
    assert "'draft_check'" in after and "graph.connect('draft_check', 'draft', condition='reloop')" in after
    # The diff is printed, and it is the change made to the file.
    assert "--- a/mode.py" in out and "+++ b/mode.py" in out
    assert "+        graph.connect('draft_check', 'draft', condition='reloop')" in out
    origin = json.loads((root / ".origin.json").read_text())
    # Every key the record had is kept; the op is appended.
    assert {key: origin[key] for key in ("run_id", "smoke", "trust")} == {
        "run_id": "r1", "smoke": "passed", "trust": "generated"}
    [entry] = origin["graph_ops"]
    assert entry["op"] == "loop" and entry["args"] == LOOP
    assert entry["mode"] == "gopdemo/basic" and entry["ts"]
    # The recorded candidate is what the written code builds.
    from refactory_dsh.optim.types import candidate_id
    assert entry["candidate"] == candidate_id(built(root))
    assert entry["candidate"] in out


def test_a_second_op_appends_to_the_record(tmp_path, monkeypatch, capsys):
    root = project_package(tmp_path)
    assert run(["gopdemo/basic", "loop", "--args", json.dumps(LOOP)],
               tmp_path / "project", monkeypatch, capsys)[0] == 0
    code, _, err = run(["gopdemo/basic", "set_knob", "--args",
                        json.dumps({"name": "topic", "value": "dogs"})],
                       tmp_path / "project", monkeypatch, capsys)
    assert code == 0, err
    ops = [entry["op"] for entry in json.loads((root / ".origin.json").read_text())["graph_ops"]]
    assert ops == ["loop", "set_knob"]
    assert built(root)["knobs"]["topic"]["value"] == "dogs"


def test_insert_round_trips_through_the_code(tmp_path, monkeypatch, capsys):
    """Load, op, reload: the code written back builds the graph the operator planned."""
    root = project_package(tmp_path)
    start = built(root)
    insert = {"after": "draft", "kind": "agent", "text": "Polish the draft.", "takes_over": "draft"}
    code, _, err = run(["gopdemo/basic", "insert", "--args", json.dumps(insert)],
                       tmp_path / "project", monkeypatch, capsys)
    assert code == 0, err
    state = built(root)
    nodes = state["graph"]["nodes"]
    assert set(nodes) == set(start["graph"]["nodes"]) | {"draft_next", "draft_next_inputs"}
    assert nodes["draft_next"]["kind"] == "agent"
    # The new step takes over draft's output: it writes draft.md, which finish reads.
    assert "draft.md" in nodes["draft_next"]["writes"]
    assert ("draft_next", "finish", None) in edges(state)
    assert ("draft", "finish", None) not in edges(state)


def test_loop_round_trips_through_the_code(tmp_path, monkeypatch, capsys):
    root = project_package(tmp_path)
    code, _, err = run(["gopdemo/basic", "loop", "--args", json.dumps(LOOP)],
                       tmp_path / "project", monkeypatch, capsys)
    assert code == 0, err
    state = built(root)
    assert state["graph"]["nodes"]["draft_check"]["kind"] == "gate"
    assert {("draft_check", "draft", "reloop"), ("draft_check", "finish", "proceed")} <= edges(state)
    assert ("draft", "finish", None) not in edges(state)


# ── refusals change nothing ───────────────────────────────────────────────


@pytest.mark.parametrize("operator, args, reason", [
    ("loop", {"step": "nope", "judge": "agent", "text": "x"}, "E-precondition: no step 'nope'"),
    ("remove", {"step": "finish"}, "E-protected: node 'finish' is protected"),
    ("set_knob", {"name": "budget", "value": 5}, "E-frozen: knob 'budget'"),
    ("frobnicate", {}, "E-op: unknown edit 'frobnicate'"),
])
def test_refusal_exits_nonzero_and_changes_nothing(tmp_path, monkeypatch, capsys,
                                                   operator, args, reason):
    root = project_package(tmp_path, origin={"run_id": "r1"})
    before = snapshot(root)
    code, out, err = run(["gopdemo/basic", operator, "--args", json.dumps(args)],
                         tmp_path / "project", monkeypatch, capsys)
    assert code == 1
    assert "was refused; nothing was changed" in err
    assert reason in err, err
    assert out == ""
    assert snapshot(root) == before


def test_the_modes_own_invariant_refuses(tmp_path, monkeypatch, capsys):
    """The mode's invariants() are the validator's: an agent judge is a second agent step."""
    root = project_package(tmp_path, invariant=True)
    before = snapshot(root)
    code, _, err = run(["gopdemo/basic", "loop", "--args", json.dumps(LOOP)],
                       tmp_path / "project", monkeypatch, capsys)
    assert code == 1
    assert "this mode has one" in err, err
    assert snapshot(root) == before


def test_dry_run_prints_the_change_and_changes_nothing(tmp_path, monkeypatch, capsys):
    root = project_package(tmp_path, origin={"run_id": "r1"})
    before = snapshot(root)
    code, out, err = run(["gopdemo/basic", "loop", "--args", json.dumps(LOOP), "--dry-run"],
                         tmp_path / "project", monkeypatch, capsys)
    assert code == 0, err
    assert "dry run" in out and "+        graph.connect('draft_check', 'draft', condition='reloop')" in out
    assert snapshot(root) == before


@pytest.mark.parametrize("argv, message", [
    (["gopdemo/basic", "loop", "--args", "{not json"], "--args is not JSON"),
    (["gopdemo/basic", "loop", "--args", "[1]"], "--args must be one JSON object"),
    (["gopdemo/nomode", "loop", "--args", "{}"], "has no mode 'nomode'"),
    (["elsewhere/basic", "loop", "--args", "{}"], "no package named 'elsewhere' here"),
    (["gopdemo/basic", "loop", "--args", '{"op": "insert"}'], "--args names op 'insert'"),
])
def test_nothing_to_apply_to_exits_2(tmp_path, monkeypatch, capsys, argv, message):
    root = project_package(tmp_path)
    before = snapshot(root)
    code, _, err = run(argv, tmp_path / "project", monkeypatch, capsys)
    assert code == 2 and message in err, err
    assert snapshot(root) == before


def test_a_mode_written_outside_the_package_is_refused(tmp_path, monkeypatch, capsys):
    """Its code can only be changed where it is written, never in another package's file."""
    root = project_package(tmp_path)
    (root / "__init__.py").write_text(
        (root / "__init__.py").read_text().replace(
            "modes=(Demo,)", "modes=(Demo, CreateFastMode)").replace(
            "from .mode import Demo", "from .mode import Demo\nfrom refactory_dsh.fast import CreateFastMode"))
    before = snapshot(root)
    code, _, err = run(["gopdemo/create_fast", "loop", "--args", json.dumps(LOOP)],
                       tmp_path / "project", monkeypatch, capsys)
    assert code == 2 and "outside the package" in err, err
    assert snapshot(root) == before


# ── in a run's workspace ──────────────────────────────────────────────────


def _git_root(path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(path)], check=True)


def test_in_a_workspace_the_record_stays_out_of_the_package(tmp_path, monkeypatch, capsys):
    """A builder's workspace is a clone whose root is the package's root, under any folder
    name: graph-op finds the package by its manifest, from a folder inside it, and records
    the op under the workspace's .refactory/ (left out of its diff), never in the package."""
    clone = write_package(tmp_path / "workspaces" / "emit" / "clone")
    _git_root(clone)
    (clone / "docs").mkdir()
    code, out, err = run(["gopdemo/basic", "loop", "--args", json.dumps(LOOP)],
                         clone / "docs", monkeypatch, capsys)
    assert code == 0, err
    assert not (clone / ".origin.json").exists()
    record = clone / graph_op.WORKSPACE_RECORD
    [line] = record.read_text().splitlines()
    assert json.loads(line)["op"] == "loop"
    assert "draft_check" in (clone / "mode.py").read_text()
    # The workspace's diff is the mode's code only (.refactory/ is git-ignored in a clone).
    (clone / ".git" / "info" / "exclude").write_text("/.refactory/\n")
    listed = subprocess.run(["git", "-C", str(clone), "status", "--porcelain"], check=True,
                            capture_output=True, text=True).stdout
    assert ".refactory" not in listed and ".origin.json" not in listed


@pytest.mark.parametrize("manifest, found", [
    ('PACKAGE = Package(name="gopdemo")', True),
    ('PACKAGE = nn.Package("gopdemo", modes=())', True),
    ('PACKAGE = Package(name="other")', False),
    ('NAME = "gopdemo"\nPACKAGE = Package(name=NAME)', False),
])
def test_the_package_is_found_by_its_literal_name(tmp_path, manifest, found):
    """As `package import` reads it: a literal name, keyword or positional."""
    (tmp_path / "__init__.py").write_text(manifest + "\n")
    _git_root(tmp_path)
    assert (graph_op.find_package("gopdemo", tmp_path) == tmp_path.absolute()) is found


def test_the_search_never_leaves_a_workspace(tmp_path, monkeypatch, capsys):
    """A workspace inside the person's project, whose package does not (yet) name itself:
    graph-op refuses rather than editing the package installed in the project around it."""
    installed = project_package(tmp_path)
    before = snapshot(installed)
    clone = tmp_path / "project" / ".factory" / "create" / "run1" / "clone"
    write_package(clone, name="unnamed")
    _git_root(clone)
    code, _, err = run(["gopdemo/basic", "loop", "--args", json.dumps(LOOP)], clone,
                       monkeypatch, capsys)
    assert code == 2 and "no package named 'gopdemo' here" in err, err
    assert snapshot(installed) == before


def test_the_workspace_copy_wins_over_an_imported_one(tmp_path, monkeypatch, capsys):
    """The run's own process may have imported the installed package: graph-op reads the
    workspace's copy, and puts the imported modules back after."""
    installed = project_package(tmp_path)
    clone = write_package(tmp_path / "clone")
    _git_root(clone)
    with graph_op.importable("gopdemo", installed):
        import importlib
        module = importlib.import_module("refactory_packages.gopdemo")
        sys.modules["refactory_packages.gopdemo"] = module
        code, _, err = run(["gopdemo/basic", "loop", "--args", json.dumps(LOOP)], clone,
                           monkeypatch, capsys)
        assert sys.modules["refactory_packages.gopdemo"] is module
    assert code == 0, err
    assert "draft_check" in (clone / "mode.py").read_text()
    assert "draft_check" not in (installed / "mode.py").read_text()


# ── the help ──────────────────────────────────────────────────────────────


def test_help_lists_the_catalogue(capsys):
    with pytest.raises(SystemExit) as stopped:
        cli.main(["graph-op", "--help"])
    assert stopped.value.code == 0
    out = capsys.readouterr().out
    for entry in nn_edits.catalogue():
        assert f"  {entry['op']} ({', '.join(entry['fields'])})" in out
    assert "--dry-run" in out and "--args JSON" in out


def test_top_level_help_names_graph_op(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert "graph-op" in capsys.readouterr().out


# ── the builders' guidance, behind structure_via_operators ────────────────


def _modes():
    from refactory_dsh.create import CreateMode
    from refactory_dsh.edit import EditMode
    from refactory_dsh.fast import CreateFastMode, EditFastMode

    return (CreateMode, EditMode, CreateFastMode, EditFastMode)


def _rendered(mode_class, tmp_path: Path, on: bool | float) -> tuple[str, str]:
    """The builder's prompt template, and its rendering with the switch ``on`` or off: a
    bool as the walker holds it, or a number as the spine's knobs carry a lowered bool
    (both render through `nn.executor.render`)."""
    from refactory_dsh.nn.executor import RunContext, render

    mode = mode_class()
    emit = mode.state_dict()["graph"]["nodes"]["emit"]
    assert "structure_via_operators" in emit["knobs"]
    knobs = {**mode.values(), "structure_via_operators": on}
    return emit["prompt_template"], render(emit["prompt_template"],
                                           RunContext(tmp_path, knobs=knobs,
                                                      facts={"name": "gopdemo"}))


@pytest.mark.parametrize("off", [False, 0.0], ids=["walker", "spine"])
@pytest.mark.parametrize("index", range(4), ids=["create", "edit", "create_fast", "edit_fast"])
def test_switch_off_leaves_the_builder_prompt_as_it_was(tmp_path, index, off):
    from refactory_dsh.create import GRAPH_OP_GUIDANCE
    from refactory_dsh.nn.executor import RunContext, render

    mode_class = _modes()[index]
    assert mode_class.declare()["structure_via_operators"].default is False
    template, rendered = _rendered(mode_class, tmp_path, on=off)
    assert GRAPH_OP_GUIDANCE in template
    knobs = {**mode_class().values(), "structure_via_operators": off}
    without = render(template.replace(GRAPH_OP_GUIDANCE, ""),
                     RunContext(tmp_path, knobs=knobs, facts={"name": "gopdemo"}))
    assert rendered == without
    assert "graph-op" not in rendered


#: The builder guidance the create-mode owner set (2026-12-04), word for word.
OWNER_GUIDANCE = (
    "For structure (a judge or check with a send-back, a retry loop, parallel steps, a "
    "fallback, an extra step), apply it with `refactory-graph-op <pkg>/<mode> <operator> "
    "--args '<json>'` (`--dry-run` first if unsure). Write only the step contents yourself: "
    "prompts, op functions, the scorer. If it refuses, read the reason, which is the same "
    "rule the outer loop enforces, and change the request. Don't hand-write that wiring "
    "instead. `refactory-graph-op --help` lists the operators."
)


@pytest.mark.parametrize("on", [True, 1.0], ids=["walker", "spine"])
@pytest.mark.parametrize("index", range(4), ids=["create", "edit", "create_fast", "edit_fast"])
def test_switch_on_tells_the_builder_about_graph_op(tmp_path, index, on):
    """On, the builder reads the owner's text, naming only its workspace's command."""
    _, rendered = _rendered(_modes()[index], tmp_path, on=on)
    assert OWNER_GUIDANCE + "\n\n" in rendered
    assert "refactory graph-op" not in rendered and "python -m refactory_dsh.graph_op" not in rendered


def _builder_workspace(tmp_path: Path) -> tuple[Path, dict]:
    """A package-building workspace as `clones.prepare` makes one: a clone whose root is the
    package's root, with the commands `package_check.install` puts on its PATH."""
    from refactory_dsh import package_check

    clone = write_package(tmp_path / "node" / "repo")
    _git_root(clone)
    workdir = tmp_path / "run"
    workdir.mkdir()
    (workdir / "brief.json").write_text(json.dumps({"task_refs": [], "data_node": False}))
    prepared = {"path": str(clone), "base": "", "env": {"PATH": "/usr/bin:/bin"}}
    package_check.install(workdir, tmp_path / "node", prepared,
                          {"name": "gopdemo", "acceptance": "package"})
    return clone, prepared


def test_the_workspace_command_is_on_the_builders_path_and_runs(tmp_path, monkeypatch):
    """`refactory-graph-op` is on the builder's PATH and applies an op to the workspace's
    package, on refactory's own code: a PYTHONPATH or a module in the workspace that would
    shadow one changes nothing."""
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    clone, prepared = _builder_workspace(tmp_path)
    (clone / "json.py").write_text("raise SystemExit('the workspace shadowed a module')\n")
    env = {**os.environ, "PATH": prepared["env"]["PATH"], "PYTHONPATH": str(clone)}
    assert shutil.which("refactory-graph-op", path=env["PATH"]) == str(
        tmp_path / "node" / "bin" / "refactory-graph-op")
    done = subprocess.run(["refactory-graph-op", "--help"], cwd=clone, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and done.stdout.startswith("usage: refactory-graph-op"), done.stderr
    done = subprocess.run(["refactory-graph-op", "gopdemo/basic", "loop", "--args", json.dumps(LOOP)],
                          cwd=clone, env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "draft_check" in (clone / "mode.py").read_text()
    assert json.loads((clone / graph_op.WORKSPACE_RECORD).read_text())["op"] == "loop"
    done = subprocess.run(["refactory-graph-op", "gopdemo/basic", "remove", "--args",
                           '{"step": "finish"}'], cwd=clone, env=env, capture_output=True,
                          text=True, timeout=120)
    assert done.returncode == 1 and "refactory-graph-op: remove on gopdemo/basic was refused" in done.stderr


# ── the record reaches the installed package's .origin.json ───────────────


def _run(tmp_path: Path, monkeypatch, run: str, revision_of: str):
    """A create (or, with ``revision_of``, an edit) run of the counter package, prepared
    as `prepare_create` prepares one."""
    from refactory_dsh import create_ops, nn
    from test_create_keep_files import NAME, _prepared

    monkeypatch.setattr(create_ops, "prepare", _prepared(revision_of))
    ctx = nn.RunContext(tmp_path / run, knobs={"refusal_attempts": 3})
    ctx.facts.update(create_ops.prepare_create(ctx))
    assert ctx.facts["name"] == NAME
    return ctx


def _builder_applies(ctx, files: dict[str, str], edit: dict) -> dict:
    """The builder, in its workspace (the emit node's clone), applies ``edit`` with
    graph-op; its changed mode.py becomes the run's next attempt, as materialise makes one."""
    from refactory_dsh.workspace import ROOT
    from test_create_keep_files import NAME, _emit
    from tests_support import render

    clone = Path(ctx.workdir) / ROOT / graph_op.BUILDER_NODE / "repo"
    for relative, content in files.items():
        (clone / relative).parent.mkdir(parents=True, exist_ok=True)
        (clone / relative).write_text(content)
    if not (clone / ".git").exists():
        _git_root(clone)
    edit = dict(edit)
    outcome = graph_op.apply(f"{NAME}/counter", edit.pop("op"), edit, cwd=clone)
    assert outcome.ok, outcome.refused
    _emit(ctx, render({"mode.py": (clone / "mode.py").read_text()}))
    return json.loads((clone / graph_op.WORKSPACE_RECORD).read_text().splitlines()[-1])


def test_ops_a_builder_applied_reach_the_installed_origin_and_an_edit_keeps_them(
        tmp_path, project, monkeypatch):
    """create: the builder's op is carried into the installed .origin.json; edit: the
    revision's op is appended after it, every other key kept; the registry reads both."""
    from refactory_dsh import registry
    from test_create_keep_files import NAME, _emit, _install
    from tests_support import good_files, render

    created = _run(tmp_path, monkeypatch, "run1", "")
    _emit(created, render(good_files(NAME)))
    first = _builder_applies(created, good_files(NAME), {"op": "set_knob", "name": "target",
                                                         "value": 5})
    shared = _install(created)
    origin = json.loads((shared / registry.ORIGIN).read_text())
    assert origin["graph_ops"] == [first]
    assert set(first) >= {"op", "args", "ts"} and first["op"] == "set_knob"
    assert first["args"] == {"name": "target", "value": 5}
    assert "target\": nn.Knob(5" in (shared / "mode.py").read_text().replace("'", "\"")

    revised = _run(tmp_path, monkeypatch, "run2", f"{NAME}/counter")
    files = {path.name: path.read_text() for path in shared.iterdir() if path.is_file()
             and path.name != registry.ORIGIN}
    second = _builder_applies(revised, files, {"op": "set_knob", "name": "target", "value": 7})
    shared = _install(revised)
    after = json.loads((shared / registry.ORIGIN).read_text())
    assert after["graph_ops"] == [first, second]
    assert after["run_id"] and after["run_id"] != origin["run_id"]
    assert after["trust"] == "generated" and after[registry.SMOKE] == registry.SMOKE_PASSED
    assert registry.provenance(NAME, project)["graph_ops"] == [first, second]


def test_an_install_without_ops_adds_no_record(tmp_path, project, monkeypatch):
    """No op applied (the switch off, or the builder never used the command): the
    installed .origin.json has the keys it had before graph-op existed."""
    from refactory_dsh import registry
    from test_create_keep_files import NAME, _emit, _install
    from tests_support import good_files, render

    ctx = _run(tmp_path, monkeypatch, "run1", "")
    _emit(ctx, render(good_files(NAME)))
    origin = json.loads((_install(ctx) / registry.ORIGIN).read_text())
    assert "graph_ops" not in origin


def test_carried_appends_only_new_entries():
    old = [{"op": "loop", "args": {}, "ts": "1"}]
    new = {"op": "insert", "args": {}, "ts": "2"}
    assert graph_op.carried(old, [old[0], new]) == [*old, new]
    assert graph_op.carried(old, [new]) == [*old, new]
    assert graph_op.carried(None, [new]) == [new]
