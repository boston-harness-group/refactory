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


#: A grading step the mode declares (`Mode.grader_nodes`): the drafting agent.
GRADER = '''
    def grader_nodes(self):
        return ("draft",)
'''


def write_package(root: Path, name: str = "gopdemo", *, invariant: bool = False,
                  grader: bool = False, origin: dict | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "__init__.py").write_text(INIT.format(name=name))
    (root / "ops.py").write_text(OPS)
    (root / "mode.py").write_text(MODE.replace("NAME", name).replace(
        "INVARIANTS", (AGENT_LIMIT if invariant else "") + (GRADER if grader else "")))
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
    if (cwd / ".factory").is_dir():
        # The project the person stands in, trusted (`trust.is_trusted` honours it).
        monkeypatch.setenv("REFACTORY_PROJECT", str(cwd))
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


# ── a package a model wrote ───────────────────────────────────────────────

#: The records of a package a model wrote: create's and edit's mark now, what create
#: recorded before 0.6.0, and a run's delivered draft.
MODEL_WRITTEN = [pytest.param({"run_id": "r1", "smoke": "passed", "confined": True}, id="built-now"),
                 pytest.param({"origin": "create-mode", "trust": "generated"}, id="created-before-0.6.0"),
                 pytest.param({"draft": True, "commit": "abc"}, id="draft")]


def _shieldless(monkeypatch: pytest.MonkeyPatch) -> None:
    from refactory_dsh import run_confine, workspace

    monkeypatch.delenv(workspace.UNCONFINED_OPT_IN[0], raising=False)
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("", "no runner here"))


@pytest.mark.parametrize("origin", MODEL_WRITTEN)
def test_a_model_written_package_is_changed_with_its_code_run_behind_the_shield(
        tmp_path, monkeypatch, capsys, origin):
    """graph-op on a package a model wrote works as on any other, and the package's own
    code (its import, its mode's build) runs in a child behind the shield, never in this
    process: the code and the record are written here from the data the child gives back.

    Mutation: import it here (`attempt_at` for every package) → the import is refused
    (`shielded_package._Guard`), and with the guard off the package records this pid."""
    from refactory_dsh import run_confine, workspace

    from test_safe_by_default import STAND_IN

    monkeypatch.delenv(workspace.UNCONFINED_OPT_IN[0], raising=False)
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    monkeypatch.setattr(run_confine, "code_shield", lambda confinement, **kw: (STAND_IN, ""))
    root = project_package(tmp_path, origin=origin)
    seen = tmp_path / "imported-in"
    init = root / "__init__.py"
    init.write_text("import os as _os\n"
                    f"open({str(seen)!r}, 'a').write(f'{{_os.getpid()}} "
                    "{_os.environ.get(\"REFACTORY_SHIELDED\")}\\n')\n" + init.read_text())
    before = (root / "mode.py").read_text()
    code, out, err = run(["gopdemo/basic", "loop", "--args", json.dumps(LOOP)],
                         tmp_path / "project", monkeypatch, capsys)
    assert code == 0, err
    after = (root / "mode.py").read_text()
    assert after != before and "graph.connect('draft_check', 'draft', condition='reloop')" in after
    assert "+        graph.connect('draft_check', 'draft', condition='reloop')" in out
    recorded = json.loads((root / ".origin.json").read_text())
    assert {key: recorded[key] for key in origin} == origin
    [entry] = recorded["graph_ops"]
    assert entry["op"] == "loop" and entry["args"] == LOOP and entry["made"]
    ran = [line.split() for line in seen.read_text().splitlines()]
    assert ran and all(pid != str(os.getpid()) and shielded == "1" for pid, shielded in ran), ran
    # A refusal comes back as one too, with its reason and nothing written.
    code, out, err = run(["gopdemo/basic", "remove", "--args", json.dumps({"step": "finish"})],
                         tmp_path / "project", monkeypatch, capsys)
    assert code == 1 and "E-protected: node 'finish' is protected" in err
    assert (root / "mode.py").read_text() == after


CHAIN_INIT = '''import os as _os
open({seen!r}, "a").write(f"{{_os.getpid()}} {{_os.environ.get('REFACTORY_SHIELDED')}}\\n")
from refactory_dsh.nn import Package

from .mode import Demo

PACKAGE = Package(name="gopchain", description="a chain of two modes", modes=(Demo,))
'''
CHAIN_MODE = '''from refactory_dsh import nn
from refactory_dsh.nn.chain import Chain, Component


class Demo(nn.Mode):
    name = "basic"
    description = "two modes, one after the other"

    def build(self):
        chain = Chain(self)
        chain.add(Component("first", "missing/one"))
        chain.add(Component("second", "missing/two"))
        return chain.compile()
'''


@pytest.mark.parametrize("origin", MODEL_WRITTEN)
def test_a_model_written_chain_is_still_refused_and_is_read_behind_the_shield(
        tmp_path, monkeypatch, capsys, origin):
    """graph-op refuses a chain (its steps are its components' to change), and for a
    package a model wrote the chain is found in the child behind the shield: the refusal
    comes back in the same words, nothing is written, and the package never ran here.

    Mutation: look for the chain only where the package is imported in this process →
    a model-written chain is tried as a plain mode (or its import refused here)."""
    from refactory_dsh import run_confine, workspace

    from test_safe_by_default import STAND_IN

    monkeypatch.delenv(workspace.UNCONFINED_OPT_IN[0], raising=False)
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    monkeypatch.setattr(run_confine, "code_shield", lambda confinement, **kw: (STAND_IN, ""))
    root = tmp_path / "project" / ".factory" / "packages" / "gopchain"
    root.mkdir(parents=True)
    seen = tmp_path / "imported-in"
    (root / "__init__.py").write_text(CHAIN_INIT.format(seen=str(seen)))
    (root / "mode.py").write_text(CHAIN_MODE)
    (root / ".origin.json").write_text(json.dumps(origin))
    before = snapshot(root)
    code, out, err = run(["gopchain/basic", "loop", "--args", json.dumps(LOOP)],
                         tmp_path / "project", monkeypatch, capsys)
    assert code == 2 and "gopchain/basic" in err and "is a chain of" in err, err
    assert snapshot(root) == before
    ran = [line.split() for line in seen.read_text().splitlines()]
    assert ran and all(pid != str(os.getpid()) and shielded == "1" for pid, shielded in ran), ran


@pytest.mark.parametrize("origin", MODEL_WRITTEN)
def test_a_model_written_package_is_refused_only_where_nothing_can_shield_it(
        tmp_path, monkeypatch, capsys, origin):
    """With neither bubblewrap nor a Landlock launcher graph-op says the plain refusal,
    with the opt-out, and changes nothing; opted out it works in this process, as before.

    Mutation: let the refusal reach the caller as an exception → a traceback, not a line."""
    from refactory_dsh import workspace

    _shieldless(monkeypatch)
    root = project_package(tmp_path, origin=origin)
    before = snapshot(root)
    code, out, err = run(["gopdemo/basic", "loop", "--args", json.dumps(LOOP)],
                         tmp_path / "project", monkeypatch, capsys)
    assert code != 0 and "Traceback" not in err
    assert "=".join(workspace.UNCONFINED_OPT_IN) in err and snapshot(root) == before
    monkeypatch.setenv(*workspace.UNCONFINED_OPT_IN)
    code, out, err = run(["gopdemo/basic", "loop", "--args", json.dumps(LOOP)],
                         tmp_path / "project", monkeypatch, capsys)
    assert code == 0, err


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
    ("set_knob", {"name": "budget", "value": 5}, "E-knob: knob 'budget' is frozen"),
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


# ── in a run's workspace ──────────────────────────────────────────────────


def _git_root(path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(path)], check=True)


def _create_run(tmp_path: Path, monkeypatch, run: str = "run1", revision_of: str = ""):
    """A create (or, with ``revision_of``, an edit) run of the counter package, prepared
    as `prepare_create` prepares one."""
    from refactory_dsh import create_ops, nn
    from test_create_keep_files import NAME, _prepared

    monkeypatch.setattr(create_ops, "prepare", _prepared(revision_of))
    ctx = nn.RunContext(tmp_path / run, knobs={"refusal_attempts": 3})
    ctx.facts.update(create_ops.prepare_create(ctx))
    assert ctx.facts["name"] == NAME
    return ctx


def _dispatch(ctx) -> dict:
    """The builder's workspace for one dispatch, as the runtime prepares it
    (`clones.prepare`): its clone of the last attempt, the package's root, with
    `refactory-graph-op` on its PATH."""
    from refactory_dsh import clones
    from refactory_dsh.workspace import ROOT

    return clones.prepare(ctx.workdir, Path(ctx.workdir) / ROOT / graph_op.BUILDER_NODE,
                          "attempt", facts={**ctx.facts, "acceptance": "package"},
                          command_timeout_s=60)


TARGET = {"op": "set_knob", "name": "target"}


#: A judge after the counter's last step: the structure the record tests follow.
JUDGE = {"op": "loop", "step": "finish", "judge": "agent", "text": "Is the best right?"}


def _apply_in(clone: Path, value: int | None = None, edit: dict | None = None) -> dict:
    """The builder applies ``edit`` (by default, sets the counter's target to ``value``) with
    graph-op in its workspace; the record line."""
    from test_create_keep_files import NAME

    from refactory_dsh.clones import BUILDER_CLONE

    edit = dict(edit) if edit is not None else {**TARGET, "value": value}
    # The builder's environment names its clone, as the runtime's does (`clones._prepare`).
    saved = os.environ.get(BUILDER_CLONE)
    os.environ[BUILDER_CLONE] = str(clone)
    try:
        outcome = graph_op.apply(f"{NAME}/counter", edit.pop("op"), edit, cwd=clone / "docs"
                                 if (clone / "docs").is_dir() else clone)
    finally:
        if saved is None:
            os.environ.pop(BUILDER_CLONE, None)
        else:
            os.environ[BUILDER_CLONE] = saved
    assert outcome.ok, outcome.refused
    return json.loads((clone / graph_op.WORKSPACE_RECORD).read_text().splitlines()[-1])


def _emit_clone(ctx, clone: Path) -> None:
    """Materialise the clone's mode.py as the run's next attempt, as the build loop does."""
    from test_create_keep_files import _emit
    from tests_support import render

    _emit(ctx, render({"mode.py": (clone / "mode.py").read_text()}))


def test_in_a_workspace_the_record_stays_out_of_the_package(tmp_path, project, monkeypatch):
    """A builder's workspace (the runtime's own clone) is the package's root under any folder
    name: graph-op finds the package from a folder inside it, and records the op under the
    workspace's .refactory/, which its diff leaves out, never in the package."""
    from test_create_keep_files import NAME, _emit
    from tests_support import good_files, render

    ctx = _create_run(tmp_path, monkeypatch)
    _emit(ctx, render(good_files(NAME)))
    clone = Path(_dispatch(ctx)["path"])
    (clone / "docs").mkdir()
    entry = _apply_in(clone, 5)
    assert entry["op"] == "set_knob" and not (clone / ".origin.json").exists()
    listed = subprocess.run(["git", "-C", str(clone), "status", "--porcelain"], check=True,
                            capture_output=True, text=True).stdout.split()
    assert listed == ["M", "mode.py"]


def test_a_persons_own_package_repository_gets_no_workspace_folder(tmp_path, monkeypatch, capsys):
    """A package that is the root of a person's own git repository is not a workspace: the
    op is recorded in its .origin.json, and no .refactory/ folder is left in it."""
    repo = write_package(tmp_path / "mine")
    _git_root(repo)
    code, _, err = run(["gopdemo/basic", "loop", "--args", json.dumps(LOOP)], repo,
                       monkeypatch, capsys)
    assert code == 0, err
    assert not (repo / ".refactory").exists()
    assert json.loads((repo / ".origin.json").read_text())["graph_ops"][0]["op"] == "loop"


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

    return (CreateMode, EditMode)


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
@pytest.mark.parametrize("index", range(2), ids=["create", "edit"])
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
@pytest.mark.parametrize("index", range(2), ids=["create", "edit"])
def test_switch_on_tells_the_builder_about_graph_op(tmp_path, index, on):
    """On, the builder reads the owner's text, naming only its workspace's command."""
    _, rendered = _rendered(_modes()[index], tmp_path, on=on)
    assert OWNER_GUIDANCE + "\n\n" in rendered
    assert "refactory graph-op" not in rendered and "python -m refactory_dsh.graph_op" not in rendered


def test_the_workspace_command_is_on_the_builders_path_and_runs(tmp_path, project, monkeypatch):
    """`refactory-graph-op` is on the builder's PATH and applies an op to the workspace's
    package, on refactory's own code: a PYTHONPATH or a module in the workspace that would
    shadow one changes nothing."""
    from test_create_keep_files import NAME, _emit
    from tests_support import good_files, render

    ctx = _create_run(tmp_path, monkeypatch)
    _emit(ctx, render(good_files(NAME)))
    prepared = _dispatch(ctx)
    clone = Path(prepared["path"])
    (clone / "json.py").write_text("raise SystemExit('the workspace shadowed a module')\n")
    # The agent's environment, as the runtime gives it (`prepared["env"]` over the run's).
    env = {**os.environ, **{name: value for name, value in prepared["env"].items()
                            if value is not None}, "PYTHONPATH": str(clone)}
    found = shutil.which("refactory-graph-op", path=env["PATH"])
    assert found and Path(found).parent == Path(prepared["env"]["PATH"].split(":")[0])
    done = subprocess.run(["refactory-graph-op", "--help"], cwd=clone, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and done.stdout.startswith("usage: refactory-graph-op"), done.stderr
    done = subprocess.run(["refactory-graph-op", f"{NAME}/counter", "set_knob", "--args",
                           json.dumps({"name": "target", "value": 5})],
                          cwd=clone, env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    assert json.loads((clone / graph_op.WORKSPACE_RECORD).read_text())["op"] == "set_knob"
    assert not list(clone.rglob("__pycache__")), "no bytecode is left in the workspace"
    done = subprocess.run(["refactory-graph-op", f"{NAME}/counter", "set_knob", "--args",
                           json.dumps({"name": "target", "value": 99})], cwd=clone, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 1, done.stdout + done.stderr
    assert f"refactory-graph-op: set_knob on {NAME}/counter was refused" in done.stderr


# ── the record reaches the installed package's .origin.json ───────────────


def test_ops_a_builder_applied_reach_the_installed_origin_and_an_edit_keeps_them(
        tmp_path, project, monkeypatch):
    """create: the builder's ops in the delivered code are carried into the installed
    .origin.json, each with what it made; edit: the revision's op is appended after those
    the revised code still holds, every other key kept; the registry reads them."""
    from refactory_dsh import package_delivery, registry
    from test_create_keep_files import NAME, _emit, _install
    from tests_support import good_files, render

    created = _create_run(tmp_path, monkeypatch, "run1")
    _emit(created, render(good_files(NAME)))
    clone = Path(_dispatch(created)["path"])
    first = _apply_in(clone, 5)
    _emit_clone(created, clone)
    _dispatch(created)  # a send-back: the next dispatch, on the attempt just made
    second = _apply_in(clone, edit=JUDGE)
    _emit_clone(created, clone)
    shared = _install(created)
    origin = json.loads((shared / registry.ORIGIN).read_text())
    assert origin["graph_ops"] == [first, second]
    assert set(first) >= {"op", "args", "ts"} and first["args"] == {"name": "target", "value": 5}
    assert first["made"]["knobs"] == {"target": 5}
    assert "finish_check" in second["made"]["nodes"]
    assert ["finish_check", "finish", "reloop"] in second["made"]["edges"]

    # The edit sets the target again: the ops recorded before are checked against the
    # delivered code too, so the first (target 5) is no longer carried; the judge is.
    revised = _create_run(tmp_path, monkeypatch, "run2", f"{NAME}/counter")
    clone = Path(_dispatch(revised)["path"])
    third = _apply_in(clone, 7)
    _emit_clone(revised, clone)
    produced = package_delivery.install_package(revised)
    assert "graph-op records not carried: 1 not in the delivered code" in produced["install_note"]
    shared = Path(produced["package_path"])
    after = json.loads((shared / registry.ORIGIN).read_text())
    assert after["graph_ops"] == [second, third]
    assert after["run_id"] and after["run_id"] != origin["run_id"]
    assert after["trust"] == "generated" and after[registry.SMOKE] == registry.SMOKE_PASSED
    assert registry.provenance(NAME, project)["graph_ops"] == [second, third]


def test_an_op_whose_structure_the_builder_deleted_is_not_carried(tmp_path, project, monkeypatch):
    """The builder added a judge with graph-op, then took it out of mode.py again: the
    delivered code has no judge, so the op is not carried; the op after it is."""
    from refactory_dsh import registry
    from test_create_keep_files import NAME, _emit, _install
    from tests_support import good_files, render

    ctx = _create_run(tmp_path, monkeypatch)
    _emit(ctx, render(good_files(NAME)))
    clone = Path(_dispatch(ctx)["path"])
    _apply_in(clone, edit=JUDGE)
    (clone / "mode.py").write_text(good_files(NAME)["mode.py"])
    kept = _apply_in(clone, 5)
    _emit_clone(ctx, clone)
    origin = json.loads((_install(ctx) / registry.ORIGIN).read_text())
    assert origin["graph_ops"] == [kept]


def test_an_op_from_a_reset_workspace_is_carried_when_its_structure_was_delivered(
        tmp_path, project, monkeypatch):
    """The judge reached an attempt; a later attempt was made from elsewhere, so the runtime
    reset the builder's clone. The delivered code still holds the judge: the op is carried."""
    from refactory_dsh import registry
    from test_create_keep_files import NAME, _emit, _install
    from tests_support import good_files, render

    ctx = _create_run(tmp_path, monkeypatch)
    _emit(ctx, render(good_files(NAME)))
    clone = Path(_dispatch(ctx)["path"])
    judged = _apply_in(clone, edit=JUDGE)
    _emit_clone(ctx, clone)
    _emit(ctx, render({"README.md": good_files(NAME)["README.md"] + "\nMore.\n"}))
    assert _dispatch(ctx)["synced"] == "reset"
    origin = json.loads((_install(ctx) / registry.ORIGIN).read_text())
    assert origin["graph_ops"] == [judged]


@pytest.mark.parametrize("delivered", [True, False], ids=["mode-delivered", "mode-not-delivered"])
def test_an_op_in_a_partly_refused_change_is_carried_iff_delivered(tmp_path, project,
                                                                   monkeypatch, delivered):
    """The builder's workspace holds a file no attempt can carry (a binary one) beside the
    judge graph-op added: the op is carried exactly when the delivered mode holds the judge."""
    from refactory_dsh import registry
    from refactory_dsh.workspace import derive_emission
    from test_create_keep_files import NAME, _emit, _install
    from tests_support import good_files, render

    ctx = _create_run(tmp_path, monkeypatch)
    _emit(ctx, render(good_files(NAME)))
    prepared = _dispatch(ctx)
    clone = Path(prepared["path"])
    judged = _apply_in(clone, edit=JUDGE)
    (clone / "plot.bin").write_bytes(bytes(range(256)))
    assert derive_emission(clone, prepared["base"])[1], "the workspace's change is partly refused"
    if delivered:
        _emit_clone(ctx, clone)
    else:
        _emit(ctx, render({"README.md": good_files(NAME)["README.md"] + "\nMore.\n"}))
    origin = json.loads((_install(ctx) / registry.ORIGIN).read_text())
    assert origin.get("graph_ops", []) == ([judged] if delivered else [])


def test_ops_of_a_change_no_attempt_took_are_not_carried(tmp_path, project, monkeypatch):
    """The builder applied an op, but the attempt made was not its workspace's change (the
    runtime resets the clone at the next dispatch): that op is dropped from the record, and
    only the ops in the delivered code are carried."""
    from refactory_dsh import registry
    from test_create_keep_files import NAME, _emit, _install
    from tests_support import good_files, render

    ctx = _create_run(tmp_path, monkeypatch)
    _emit(ctx, render(good_files(NAME)))
    clone = Path(_dispatch(ctx)["path"])
    _apply_in(clone, 4)
    _emit(ctx, render({"README.md": good_files(NAME)["README.md"] + "\nMore.\n"}))
    assert _dispatch(ctx)["synced"] == "reset"
    kept = _apply_in(clone, 5)
    _emit_clone(ctx, clone)
    origin = json.loads((_install(ctx) / registry.ORIGIN).read_text())
    assert origin["graph_ops"] == [kept]


def test_pending_ops_the_delivered_attempt_does_not_hold_are_not_carried(tmp_path, project,
                                                                        monkeypatch):
    """An op still pending in the clone whose change no attempt took (the builder's last
    work was never materialised) is not in the delivered code, so it is not carried."""
    from refactory_dsh import registry
    from test_create_keep_files import NAME, _emit, _install
    from tests_support import good_files, render

    ctx = _create_run(tmp_path, monkeypatch)
    _emit(ctx, render(good_files(NAME)))
    clone = Path(_dispatch(ctx)["path"])
    _apply_in(clone, 4)
    origin = json.loads((_install(ctx) / registry.ORIGIN).read_text())
    assert "graph_ops" not in origin


def test_an_install_without_ops_adds_no_record(tmp_path, project, monkeypatch):
    """No op applied (the switch off, or the builder never used the command): the
    installed .origin.json has the keys it had before graph-op existed."""
    from refactory_dsh import registry
    from test_create_keep_files import NAME, _emit, _install
    from tests_support import good_files, render

    ctx = _create_run(tmp_path, monkeypatch)
    _emit(ctx, render(good_files(NAME)))
    origin = json.loads((_install(ctx) / registry.ORIGIN).read_text())
    assert "graph_ops" not in origin


# ── review follow-ups ─────────────────────────────────────────────────────


def test_a_grading_step_is_protected(tmp_path, monkeypatch, capsys):
    """The mode's grader_nodes() hold as the outer loop holds them: no edit rewires one."""
    root = project_package(tmp_path, grader=True)
    before = snapshot(root)
    # The same loop applies to the mode without the grader (test_loop_round_trips_...).
    code, _, err = run(["gopdemo/basic", "loop", "--args", json.dumps(LOOP)],
                       tmp_path / "project", monkeypatch, capsys)
    assert code == 1 and "E-protected: node 'draft'" in err, err
    assert snapshot(root) == before


def test_an_untrusted_projects_package_code_never_runs(tmp_path, monkeypatch, capsys):
    """Found in a project's .factory/packages, the package is code of that project: it runs
    (it is imported) only once the person trusts the project, as `refactory list` asks."""
    root = project_package(tmp_path)
    marker = tmp_path / "ran"
    (root / "__init__.py").write_text(f"open({str(marker)!r}, 'w').close()\n"
                                      + (root / "__init__.py").read_text())
    monkeypatch.chdir(tmp_path / "project")
    monkeypatch.delenv("REFACTORY_PROJECT", raising=False)
    code = cli.main(["graph-op", "gopdemo/basic", "loop", "--args", json.dumps(LOOP), "--dry-run"])
    err = capsys.readouterr().err
    assert code == 2 and "is not trusted" in err and "refactory trust" in err, err
    assert not marker.exists()
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path / "project"))
    assert cli.main(["graph-op", "gopdemo/basic", "loop", "--args", json.dumps(LOOP),
                     "--dry-run"]) == 0
    assert marker.exists(), "trusted, the package's code runs: the marker can tell"


#: Each process waits this long between reading the code and writing it, so two of them
#: overlap whatever the machine's speed.
SLOW_GRAPH_OP = """
import sys, time
sys.path.insert(0, {root!r})
from refactory_dsh import graph_op
real = graph_op.attempt
def slow(located, edit):
    outcome = real(located, edit)
    time.sleep(1.5)
    return outcome
graph_op.attempt = slow
raise SystemExit(graph_op.main(sys.argv[1:]))
"""


def test_two_graph_ops_at_once_both_land(tmp_path):
    """Two processes changing one package at once: the second waits for the first, then
    applies its op to the code the first wrote; both changes are in the code and both
    are recorded."""
    project_package(tmp_path)
    project = tmp_path / "project"
    script = SLOW_GRAPH_OP.format(root=str(Path(graph_op.__file__).resolve().parents[1]))
    env = {**os.environ, "REFACTORY_PROJECT": str(project)}
    ops = [["gopdemo/basic", "loop", "--args", json.dumps(LOOP)],
           ["gopdemo/basic", "set_knob", "--args", json.dumps({"name": "topic", "value": "dogs"})]]
    running = [subprocess.Popen([sys.executable, "-c", script, *argv], cwd=project, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
               for argv in ops]
    results = [(process.wait(timeout=300), process.stderr.read()) for process in running]
    assert [code for code, _ in results] == [0, 0], results
    root = project / ".factory" / "packages" / "gopdemo"
    code = (root / "mode.py").read_text()
    assert "draft_check" in code and "dogs" in code
    recorded = json.loads((root / ".origin.json").read_text())["graph_ops"]
    assert sorted(entry["op"] for entry in recorded) == ["loop", "set_knob"]


def test_code_changed_after_it_was_read_is_never_overwritten(tmp_path, monkeypatch, capsys):
    """Someone edits mode.py while graph-op works on it: graph-op refuses and writes
    nothing, and the other edit stays."""
    root = project_package(tmp_path)
    real = graph_op.attempt

    def edited_meanwhile(located, edit):
        outcome = real(located, edit)
        located.source_file.write_text(outcome.before + "# edited meanwhile\n")
        return outcome

    monkeypatch.setattr(graph_op, "attempt", edited_meanwhile)
    code, _, err = run(["gopdemo/basic", "loop", "--args", json.dumps(LOOP)],
                       tmp_path / "project", monkeypatch, capsys)
    assert code == 1 and "E-changed" in err, err
    assert (root / "mode.py").read_text().endswith("# edited meanwhile\n")
    assert "draft_check" not in (root / "mode.py").read_text()
    assert not (root / ".origin.json").exists()


def test_a_second_judge_on_a_step_is_noted_not_refused(tmp_path, monkeypatch, capsys):
    project_package(tmp_path)
    code, out, _ = run(["gopdemo/basic", "loop", "--args", json.dumps(LOOP)],
                       tmp_path / "project", monkeypatch, capsys)
    assert code == 0 and "beside the gate" not in out
    code, out, err = run(["gopdemo/basic", "loop", "--args", json.dumps(LOOP)],
                         tmp_path / "project", monkeypatch, capsys)
    assert code == 0, err
    [note] = [line for line in out.splitlines() if "beside the gate" in line]
    assert note.startswith("note: loop added gate step 'draft_check2' beside the gate step(s) "
                           "'draft_check' already there")


def test_a_package_busy_past_the_wait_is_refused_and_nothing_changes(tmp_path, monkeypatch,
                                                                       capsys):
    """Another graph-op holds the package longer than graph-op waits: it refuses (E-busy),
    exits 1 and changes nothing."""
    import fcntl

    root = project_package(tmp_path)
    before = snapshot(root)
    monkeypatch.setattr(graph_op, "LOCK_WAIT_S", 0.3)
    holder = os.open(str(root), os.O_RDONLY)
    fcntl.flock(holder, fcntl.LOCK_EX)
    try:
        code, out, err = run(["gopdemo/basic", "loop", "--args", json.dumps(LOOP)],
                             tmp_path / "project", monkeypatch, capsys)
    finally:
        fcntl.flock(holder, fcntl.LOCK_UN)
        os.close(holder)
    assert code == 1 and "E-busy" in err and "nothing was changed" in err, err
    assert snapshot(root) == before
    code, _, err = run(["gopdemo/basic", "loop", "--args", json.dumps(LOOP)],
                       tmp_path / "project", monkeypatch, capsys)
    assert code == 0, err


def test_a_renamed_mode_drops_its_ops_and_the_install_still_succeeds(tmp_path, project,
                                                                     monkeypatch):
    """The builder renamed the mode after an op on it: the delivered package has no mode by
    the recorded name, so its ops are not carried, the install succeeds, and its note says
    how many were dropped and why."""
    from refactory_dsh import package_delivery, registry
    from test_create_keep_files import NAME, _emit
    from tests_support import good_files, render

    ctx = _create_run(tmp_path, monkeypatch)
    _emit(ctx, render(good_files(NAME)))
    clone = Path(_dispatch(ctx)["path"])
    _apply_in(clone, edit=JUDGE)
    mode = (clone / "mode.py").read_text()
    (clone / "mode.py").write_text(mode.replace('name = "counter"', 'name = "tally"'))
    _emit_clone(ctx, clone)
    produced = package_delivery.install_package(ctx)
    assert produced["install_result"] == "installed", produced
    assert ("graph-op records not carried: 1 whose mode(s) counter could not be read"
            in produced["install_note"]), produced["install_note"]
    origin = json.loads((Path(produced["package_path"]) / registry.ORIGIN).read_text())
    assert "graph_ops" not in origin


def test_a_remove_only_op_holds_only_while_what_it_removed_stays_gone(tmp_path, monkeypatch):
    """remove_knob adds nothing; it is in the delivered code only while the knob is gone."""
    root = project_package(tmp_path)
    mode = (root / "mode.py").read_text()
    (root / "mode.py").write_text(mode.replace(
        '"budget": Knob(3', '"spare": Knob("x", "str", description="unused"),\n'
        '            "budget": Knob(3'))
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path / "project"))
    before = built(root)
    outcome = graph_op.apply("gopdemo/basic", "remove_knob", {"name": "spare"},
                             cwd=tmp_path / "project")
    assert outcome.ok, outcome.refused
    assert outcome.made["removed_knobs"] == ["spare"]
    assert graph_op.holds(outcome.made, built(root))
    assert not graph_op.holds(outcome.made, before)


def test_of_ops_that_added_the_same_steps_only_the_last_is_carried(tmp_path, monkeypatch):
    """A judge added, taken out by hand, then added again: both records name the same new
    steps, and the delivered code has one judge, so one op (the last) is carried."""
    from refactory_dsh.workspace import ROOT

    root = project_package(tmp_path)
    original = (root / "mode.py").read_text()
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path / "project"))
    project = tmp_path / "project"
    assert graph_op.apply("gopdemo/basic", "loop", dict(LOOP), cwd=project).ok
    (root / "mode.py").write_text(original)
    assert graph_op.apply("gopdemo/basic", "loop", dict(LOOP), cwd=project).ok
    first, second = json.loads((root / ".origin.json").read_text())["graph_ops"]
    assert set(first["made"]["nodes"]) == set(second["made"]["nodes"])
    record = tmp_path / "run" / ROOT / graph_op.BUILDER_NODE / "repo" / graph_op.WORKSPACE_RECORD
    record.parent.mkdir(parents=True)
    record.write_text("".join(json.dumps(entry) + "\n" for entry in (first, second)))
    kept, note = graph_op.run_records(tmp_path / "run", root, "gopdemo")
    assert kept == [second] and note == ""


#: Prepended to a package's __init__.py: says where it ran, and exits where graph-op's
#: structure check imports it (graph_op is loaded only there).
#: Behind a shield that keeps the package's writes in its run (macOS's Seatbelt) the
#: marker, outside the run, is refused: then the process is not the driver, which no
#: shield holds and whose write would land.
EXITING_INIT = """import os as _os, sys as _sys
try:
    with open({marker!r}, "a") as _seen:
        _seen.write(f"{{_os.getpid()}}\\n")
except PermissionError:
    pass
if "refactory_dsh.graph_op" in _sys.modules:
    _sys.exit(3)
"""


def test_the_install_never_runs_the_package_in_the_driver(tmp_path, project, monkeypatch):
    """The delivered package is read in the sandbox: an __init__ that calls sys.exit()
    there never runs in the install's own process and does not stop the install; the ops
    on its mode are not carried, and the note says why."""
    from refactory_dsh import package_delivery, registry
    from test_create_keep_files import NAME, _emit
    from tests_support import good_files, render

    ctx = _create_run(tmp_path, monkeypatch)
    _emit(ctx, render(good_files(NAME)))
    clone = Path(_dispatch(ctx)["path"])
    _apply_in(clone, edit=JUDGE)
    marker = tmp_path / "ran-in"
    init = EXITING_INIT.format(marker=str(marker)) + good_files(NAME)["__init__.py"]
    _emit(ctx, render({"mode.py": (clone / "mode.py").read_text(), "__init__.py": init}))
    produced = package_delivery.install_package(ctx)
    assert produced["install_result"] == "installed", produced
    assert "could not be read" in produced["install_note"] and "SystemExit" in produced["install_note"]
    # It ran (its SystemExit is in the note), and never here: the driver's own write of
    # its pid would be in the marker, refused or not elsewhere.
    pids = {int(line) for line in marker.read_text().split()} if marker.exists() else set()
    assert os.getpid() not in pids, "the package ran in another process only"
    assert "graph_ops" not in json.loads((Path(produced["package_path"]) / registry.ORIGIN).read_text())


def test_malformed_records_are_skipped_and_counted(tmp_path, monkeypatch):
    """A record line of the wrong shape never stops an install: it is skipped and counted,
    and a well-formed op beside it is still checked and carried."""
    from refactory_dsh.workspace import ROOT

    root = project_package(tmp_path)
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path / "project"))
    assert graph_op.apply("gopdemo/basic", "loop", dict(LOOP), cwd=tmp_path / "project").ok
    [good] = json.loads((root / ".origin.json").read_text())["graph_ops"]
    lines = [json.dumps("x"), json.dumps({"mode": "gopdemo/basic", "made": [1]}),
             json.dumps({"mode": "gopdemo/basic", "made": {"edges": [1]}}),
             json.dumps({"mode": 3, "made": {"nodes": ["a"]}}),
             json.dumps({"mode": "gopdemo/basic", "made": {"fields": {"draft": 1}}}),
             "{not json", json.dumps(good)]
    record = tmp_path / "run" / ROOT / graph_op.BUILDER_NODE / "repo" / graph_op.WORKSPACE_RECORD
    record.parent.mkdir(parents=True)
    record.write_text("\n".join(lines) + "\n")
    kept, note = graph_op.run_records(tmp_path / "run", root, "gopdemo")
    assert kept == [good]
    assert note == "graph-op records not carried: 6 malformed"


def test_an_op_with_nothing_to_check_is_not_carried_and_fields_are_checked(tmp_path):
    """An op whose record shows no change cannot be told to be delivered, so it is not
    carried; a rewire's change (a step's reads) is recorded, and held only while it is."""
    from refactory_dsh.workspace import ROOT

    before = {"graph": {"nodes": {"draft": {"kind": "agent", "reads": ["a.md"]}}, "edges": []},
              "knobs": {}}
    after = {"graph": {"nodes": {"draft": {"kind": "agent", "reads": ["b.md"]}}, "edges": []},
             "knobs": {}}
    rewired = graph_op.made(before, after)
    assert rewired["fields"] == {"draft": {"reads": ["b.md"]}} and graph_op.checkable(rewired)
    assert graph_op.holds(rewired, after) and not graph_op.holds(rewired, before)
    root = project_package(tmp_path)
    record = tmp_path / "run" / ROOT / graph_op.BUILDER_NODE / "repo" / graph_op.WORKSPACE_RECORD
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({"op": "rewire", "mode": "gopdemo/basic", "made": {}}) + "\n")
    assert graph_op.run_records(tmp_path / "run", root, "gopdemo") == (
        [], "graph-op records not carried: 1 nothing to check")


def test_inside_a_workspace_a_package_outside_it_is_refused(tmp_path, project, monkeypatch):
    """A builder whose shell stands in the person's project would find the package installed
    there: the runtime names the builder's clone, and graph-op edits only that copy, whatever
    HOME says; without the name, inside a workspace, it refuses (fails closed)."""
    from refactory_dsh.clones import BUILDER_CLONE
    from test_create_keep_files import NAME, _emit, _install_source
    from tests_support import good_files, render

    installed = _install_source(project)
    before = snapshot(installed)
    ctx = _create_run(tmp_path, monkeypatch)
    _emit(ctx, render(good_files(NAME)))
    prepared = _dispatch(ctx)
    clone = Path(prepared["path"])
    assert prepared["env"][BUILDER_CLONE] == str(clone)
    knob = {"name": "target", "value": 5}
    monkeypatch.setenv(BUILDER_CLONE, prepared["env"][BUILDER_CLONE])
    monkeypatch.setenv("HOME", str(tmp_path / "elsewhere"))  # HOME=... changes nothing
    with pytest.raises(graph_op.GraphOpError, match="E-workspace: this runs in the workspace"):
        graph_op.apply(f"{NAME}/counter", "set_knob", dict(knob), cwd=project)
    assert snapshot(installed) == before
    assert graph_op.apply(f"{NAME}/counter", "set_knob", dict(knob), cwd=clone).ok
    # Without the name: in the clone, or with the clone's HOME anywhere, it refuses.
    monkeypatch.delenv(BUILDER_CLONE)
    with pytest.raises(graph_op.GraphOpError, match=f"E-workspace: .*{BUILDER_CLONE} does not"):
        graph_op.apply(f"{NAME}/counter", "set_knob", {"name": "target", "value": 6}, cwd=clone)
    monkeypatch.setenv("HOME", str(prepared["env"]["HOME"]))
    with pytest.raises(graph_op.GraphOpError, match="E-workspace"):
        graph_op.apply(f"{NAME}/counter", "set_knob", dict(knob), cwd=project)
    assert snapshot(installed) == before


@pytest.mark.parametrize("backend", ["dsh", "claude_code", "codex"])
def test_every_backend_names_the_builders_clone(tmp_path, project, monkeypatch, backend):
    """The clone's name reaches the agent on every backend (`workspace.agent_env` drops HOME
    for the native ones), and the workspace's shell does not unset it."""
    import fnmatch
    from types import SimpleNamespace

    from refactory_dsh import workspace
    from refactory_dsh.clones import BUILDER_CLONE
    from test_create_keep_files import NAME, _emit
    from tests_support import good_files, render

    ctx = _create_run(tmp_path, monkeypatch)
    _emit(ctx, render(good_files(NAME)))
    prepared = _dispatch(ctx)
    env = workspace.agent_env(SimpleNamespace(env=prepared["env"]), {"worker_backend": backend})
    assert env[BUILDER_CLONE] == prepared["path"]
    assert not any(fnmatch.fnmatch(BUILDER_CLONE, pattern) for pattern in workspace.RUN_VARIABLES)
