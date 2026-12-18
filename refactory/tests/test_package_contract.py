"""A created package's contract (`refactory_dsh.package_contract`): the planner's draft on
the approval card, the build's check of the built package's cards against it, and the
card delivered with the installed package.

The packages here are real and their cards are generated as the check generates them: by
``refactory mode card`` in a subprocess, never in this process.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from refactory_dsh import create_ops, package_contract, package_delivery, registry
from test_create import _stage, _valid_package

NAME = "contract_pkg"

#: The fixture mode (`_valid_package`'s counter) declaring `best.json` as its output.
PORTS = (
    "    def ports(self):\n"
    "        return (nn.Port('best', 'best.json', media_type='application/json'),)\n"
)

#: What the person approved: the counter takes its target and gives best.json.
DRAFT = {"modes": [{
    "mode": "counter",
    "takes": [{"name": "target", "what": "the number to count to", "format": "integer"}],
    "gives": [{"name": "best.json", "what": "the best count", "format": "json"}],
}]}


def _package(*, ports: str = PORTS) -> dict[str, str]:
    files = _valid_package(NAME)
    files["mode.py"] = files["mode.py"].replace("    def score(self, run):",
                                                ports + "    def score(self, run):")
    return files


def _check(tmp_path: Path, monkeypatch, files: dict[str, str], draft: dict | None) -> list[str]:
    _stage(tmp_path, NAME, files)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("REFACTORY_PROJECT", raising=False)
    return create_ops.check_package(NAME, contract_draft=draft)


def _contract(problems: list[str]) -> list[str]:
    return [problem for problem in problems if "approved contract" in problem]


# ── the approval card ───────────────────────────────────────────────────────────────


def test_the_card_renders_the_draft_in_plain_words(tmp_path):
    from refactory_dsh.nn import RunContext

    ctx = RunContext(tmp_path, knobs={}, facts={}, task={})
    ctx.write_json(package_contract.DRAFT, {"modes": [{
        "mode": "fix",
        "takes": [{"name": "target", "what": "a Python repo", "format": "folder"},
                  {"name": "defect_report", "what": "a defect report", "format": "text"}],
        "gives": [{"name": "changes.patch", "what": "a patch", "format": "patch"},
                  {"name": "explanation.md", "what": "an explanation", "format": ""}]}]})
    lines = package_contract.card_lines(ctx.workdir)
    assert lines == [
        "Takes and gives:",
        "- takes: a Python repo (`target`, folder) and a defect report (`defect_report`, text)",
        "- gives: a patch (`changes.patch`, patch) and an explanation (`explanation.md`)",
        "- gives `explanation.md` with no format named; the build checks it has one",
    ]


def test_the_design_gate_shows_design_sections_on_the_card(tmp_path):
    """The card shows sections 1-7 from design.md as written (gate_visible_text)."""
    from refactory_dsh.nn import RunContext
    from tests_support import DESIGN_ANSWER

    ctx = RunContext(tmp_path, knobs={}, facts={}, task={})
    ctx.write_json("brief.json", {"name": NAME, "brief": "count"})
    ctx.write_text("design.md", DESIGN_ANSWER)
    ctx.write_json(package_contract.DRAFT, DRAFT)
    create_ops.gate_package_design_review(ctx)
    card = ctx.facts["design_card"]
    assert "# Count to a target" in card
    assert "## Summary" in card
    assert "## What the tool needs" in card
    assert "## Changes" not in card
    assert "design-spec.md in the run folder" in card


def test_a_missing_draft_is_said_on_the_card(tmp_path):
    lines = package_contract.card_lines(tmp_path)
    assert lines == [f"Takes and gives: none to approve: the plan wrote no "
                     f"{package_contract.DRAFT}, so the build is not held to one"]


# ── the build's check ───────────────────────────────────────────────────────────────


def test_a_matching_contract_passes(tmp_path, monkeypatch):
    assert _check(tmp_path, monkeypatch, _package(), DRAFT) == []


def test_an_undeclared_give_fails_the_check(tmp_path, monkeypatch):
    """The draft gives a file the mode writes but never declares as an output."""
    problems = _check(tmp_path, monkeypatch, _package(ports=""), DRAFT)
    assert _contract(problems) == [
        f"{NAME}/counter writes `best.json` (the best count) but does not declare it as an "
        "output, which the approved contract says it gives: add `nn.Port('best', "
        "'best.json', media_type='application/json')` to the mode's `ports()`"], problems


def test_a_give_the_mode_never_writes_fails_the_check(tmp_path, monkeypatch):
    draft = json.loads(json.dumps(DRAFT))
    draft["modes"][0]["gives"].append(
        {"name": "explanation.md", "what": "why it counted so", "format": "markdown"})
    problems = _check(tmp_path, monkeypatch, _package(), draft)
    assert _contract(problems) == [
        f"{NAME}/counter never writes `explanation.md` (why it counted so), which the "
        "approved contract says it gives: write it from the step that makes it (name it in "
        "that step's `writes`) and declare it in the mode's `ports()` as `nn.Port("
        "'explanation', 'explanation.md', media_type='text/markdown')`"], problems


def test_a_give_without_a_format_fails_the_check(tmp_path, monkeypatch):
    """A declared output whose card shows no format: no known extension or media type."""
    files = _package(ports=PORTS.replace("'best', 'best.json', media_type='application/json'",
                                         "'best', 'best.out', media_type='x-unknown/x'"))
    files["mode.py"] = files["mode.py"].replace("'best.json'", "'best.out'")
    files["ops.py"] = files["ops.py"].replace("'best.json'", "'best.out'")
    draft = json.loads(json.dumps(DRAFT))
    draft["modes"][0]["gives"] = [{"name": "best.out", "what": "the best count", "format": ""}]
    problems = _check(tmp_path, monkeypatch, files, draft)
    assert [problem for problem in problems if "no format" in problem] == [
        f"{NAME}/counter gives `best.out` with no format: give it an extension the card "
        "knows (.json, .jsonl, .csv, .txt, .md, .yaml, .yml, .xml, .html, .py, .js, .ts, "
        ".toml, .patch, .diff) or declare it as `nn.Port('best', 'best.out', "
        "media_type=<its media type>)`"], problems


#: The formats a card shows today; a format dropped from `nn.contract.FORMATS` is a change
#: to every package's card, so this list changes with it on purpose.
CARD_FORMATS = {"csv", "html", "javascript", "json", "jsonl", "markdown", "patch", "python",
                "text", "toml", "typescript", "xml", "yaml"}


#: Every media type the card reads a format from: those packages already declare, and the
#: common aliases (`text/x-diff`, `text/x-patch`, `text/yaml`, ...).
CARD_MEDIA = {
    "application/json": "json", "application/x-ndjson": "jsonl", "text/csv": "csv",
    "text/plain": "text", "text/markdown": "markdown", "text/html": "html",
    "application/xml": "xml", "text/xml": "xml", "application/toml": "toml",
    "text/x-diff": "patch", "text/x-patch": "patch", "text/x-python": "python",
    "application/yaml": "yaml", "text/yaml": "yaml", "text/javascript": "javascript",
    "text/x-typescript": "typescript",
}


def _card_format(port: str, path: str) -> str:
    """The format the generated card shows for *path*, written by a step and declared by
    the port the check's advice gives (*port*, its text, evaluated as the builder writes it)."""
    from refactory_dsh import nn
    from refactory_dsh.nn.contract import Contract

    declared = eval(port, {"nn": nn})  # the advice's own text, `nn.Port(...)`

    class Writer(nn.Mode):
        name = "writer"

        def build(self):
            graph = nn.Graph()
            graph.add(nn.Node("write", "op", call="x:y", writes=(path,)))
            return graph

        def ports(self):
            return (declared,)

    card = Contract.from_mode(Writer, "pkg")
    return next(give.format for give in card.gives if give.name == path)


def test_following_the_advice_gives_every_format_the_card_knows():
    """For each format, the port the check advises makes the card show that format, from
    the media type alone (the file's extension says nothing), so the advice can always
    satisfy the check."""
    assert set(package_contract.formats()) == CARD_FORMATS
    for fmt in sorted(CARD_FORMATS):
        port = package_contract._port_hint("out.bin", fmt)
        assert "<its media type>" not in port, (fmt, port)
        assert _card_format(port, "out.bin") == fmt, (fmt, port)


def test_every_known_media_type_and_the_diff_extension_give_their_format():
    """The media types packages declare in practice, aliases included (#963's edit run
    declared `fix.diff` as text/x-diff and was sent back on every build)."""
    from refactory_dsh.nn.contract import _format_of

    assert _card_format("nn.Port('fix', 'fix.diff', media_type='text/x-diff')",
                        "fix.diff") == "patch"
    for media, fmt in CARD_MEDIA.items():
        assert _format_of("out.bin", media) == fmt, media
    assert _format_of("fix.diff") == "patch"


def test_a_diff_declared_as_the_advice_says_passes_the_check(tmp_path, monkeypatch):
    """The check itself, on a package giving `fix.diff` as the approved patch."""
    files = _package(ports=PORTS.replace("'best', 'best.json', media_type='application/json'",
                                         "'fix', 'fix.diff', media_type='text/x-diff'"))
    files["mode.py"] = files["mode.py"].replace("'best.json'", "'fix.diff'")
    files["ops.py"] = files["ops.py"].replace(
        "ctx.write_json('best.json', {'best': ctx.knob('target', 3)})",
        "ctx.write_text('fix.diff', '')")
    draft = json.loads(json.dumps(DRAFT))
    draft["modes"][0]["gives"] = [{"name": "fix.diff", "what": "the fix", "format": "patch"}]
    assert _contract(_check(tmp_path, monkeypatch, files, draft)) == []


def test_a_take_the_mode_has_no_input_for_fails_the_check(tmp_path, monkeypatch):
    draft = json.loads(json.dumps(DRAFT))
    draft["modes"][0]["takes"].append({"name": "start", "what": "where to start"})
    problems = _check(tmp_path, monkeypatch, _package(), draft)
    assert len(_contract(problems)) == 1, problems
    assert _contract(problems)[0].startswith(
        f"{NAME}/counter has no input `start` (where to start), which the approved contract "
        "says it takes: declare it as a knob"), problems


def test_an_output_the_draft_does_not_list_fails_the_check(tmp_path, monkeypatch):
    draft = json.loads(json.dumps(DRAFT))
    draft["modes"][0]["gives"] = []
    problems = _check(tmp_path, monkeypatch, _package(), draft)
    assert _contract(problems) == [
        f"{NAME}/counter declares `best.json` as an output in `ports()`, which the approved "
        "contract does not list: remove that port (the contract is what the person "
        "approved)"], problems


def test_without_a_draft_the_contract_is_not_checked(tmp_path, monkeypatch):
    assert _check(tmp_path, monkeypatch, _package(ports=""), None) == []


def test_the_builders_self_check_carries_the_approved_draft(tmp_path, monkeypatch):
    """`package_check.install` puts the run's draft in the self-check's inputs, so the
    builder's quick check holds the package to it as the run's structure stage does."""
    from refactory_dsh import package_check

    run, root = tmp_path / "run", tmp_path / "ws"
    run.mkdir()
    root.mkdir()
    (run / "brief.json").write_text(json.dumps({"name": NAME}))
    (run / package_contract.DRAFT).write_text(json.dumps(DRAFT))
    monkeypatch.setattr("refactory_dsh.paths.project_for_nodes", lambda: tmp_path)
    package_check.install(run, root, {"path": str(tmp_path / "clone")}, {"name": NAME})
    context = json.loads((root / package_check.CONTEXT).read_text())
    assert context["contract_draft"] == DRAFT


# ── the delivered card ──────────────────────────────────────────────────────────────


def test_the_delivered_card_is_written(tmp_path, monkeypatch):
    """The installed package carries its card, and delivery.md says what it takes and
    gives, as `refactory mode card` prints it."""
    from test_staging_isolation import _attempt, _make_project, _mock_describe, _run

    project = _make_project(tmp_path)
    monkeypatch.setattr("refactory_dsh.paths.project_for_nodes", lambda: project)
    monkeypatch.setattr("refactory_dsh.create_ops.project_for_nodes", lambda: project)
    monkeypatch.setattr("refactory_dsh.sandbox.describe_package", _mock_describe)
    monkeypatch.setattr("refactory_dsh.create_ops.prepare", lambda ctx: {
        "name": NAME, "brief": "count"})
    ctx = _run(tmp_path, "run")
    _attempt(ctx, _package())
    assert package_delivery.install_package(ctx)["install_result"] == "installed"
    installed = registry.workspace_root(project) / NAME / package_contract.CARD_FILE
    card = installed.read_text()
    assert card.startswith(f"Contract for {NAME}/counter\n"), card
    assert "Gives:\n  best.json (json) [published]\n" in card, card
    delivery = (ctx.workdir / "delivery.md").read_text()
    assert "## What it takes and gives" in delivery
    assert card in delivery


def test_the_card_is_generated_from_a_relative_package_path(tmp_path, monkeypatch):
    """The card's subprocess runs in a scratch folder: a relative path still finds it."""
    _stage(tmp_path, NAME, _package())
    monkeypatch.chdir(registry.workspace_root(tmp_path))
    cards, errors = package_contract.cards(Path(NAME), NAME)
    assert errors == {} and list(cards) == [f"{NAME}/counter"], errors


# ── a mode bound to a Task of its own package ───────────────────────────────────────

#: A package that brings its own Task (`tasks.py`) and binds its mode's data node to it.
OWN_TASK = f"refactory_packages.{NAME}.tasks:OwnTask"
#: What the Task's module prints wherever it is imported: the process and whether the
#: shield holds it.
IMPORTED = "own task imported, shielded="
TASKS = (
    "import os\nimport sys\n\n"
    "from refactory_dsh.objective import Metric\n"
    "from refactory_dsh.task import Task, TaskInstance\n\n"
    f"print({IMPORTED!r} + str(os.environ.get('REFACTORY_SHIELDED')), file=sys.stderr)\n\n\n"
    "class OwnTask(Task):\n"
    "    name = 'own_task'\n"
    "    metrics = {'right': Metric('1 when the answer is right', 'maximize')}\n"
    "    grader_fields = ('answer',)\n"
    "    item_fields = ('question', 'answer')\n\n"
    "    def instances(self, **kw):\n"
    "        return [TaskInstance(id='a', metadata={'question': 'q', 'answer': '1'})]\n"
)
OWN_DRAFT = {"modes": [{"mode": "chore", "takes": [], "gives": []}]}


def _task_package() -> dict[str, str]:
    from tests_support import good_data_files

    return {**good_data_files(NAME, OWN_TASK), "tasks.py": TASKS}


def _card_command(target: str, cwd: Path, **env: str) -> subprocess.CompletedProcess[str]:
    """`refactory mode card <target>` as a person runs it, from ``cwd``."""
    import os
    import sys

    from refactory_dsh.paths import REPO_ROOT

    # Not the suite's opt-out on a machine without a shield (conftest): the command runs
    # as a person's does, and a test whose machine cannot shield skips.
    environment = {key: value for key, value in os.environ.items()
                   if key not in ("REFACTORY_PROJECT", "REFACTORY_WORKSPACE_SANDBOX")}
    environment["PYTHONPATH"] = str(REPO_ROOT / "refactory")
    environment.update(env)
    return subprocess.run([sys.executable, "-m", "refactory_dsh.cli", "mode", "card", target],
                          cwd=cwd, env=environment, capture_output=True, text=True, timeout=300)


def test_a_mode_bound_to_its_packages_own_task_gets_its_card(tmp_path, monkeypatch):
    """The card of a package being built, generated as the build's check generates it
    (from the package's folder, which is no installed package of the project the command
    runs in): the Task the mode binds lives in that folder and is read from it."""
    _stage(tmp_path, NAME, _task_package())
    monkeypatch.chdir(tmp_path)
    cards, errors = package_contract.cards(registry.workspace_root(tmp_path) / NAME, NAME)
    assert errors == {}, errors
    assert cards[f"{NAME}/chore"]["item"] == {"fields": ["question"]}, cards


def test_the_check_holds_a_package_with_its_own_task_to_the_contract(tmp_path, monkeypatch):
    """Create's check of the built cards against the approved contract, on a package whose
    mode binds its own Task: the card is generated, so the check has something to hold."""
    assert _check(tmp_path, monkeypatch, _task_package(), OWN_DRAFT) == []
    extra = json.loads(json.dumps(OWN_DRAFT))
    extra["modes"][0]["gives"] = [{"name": "report.md", "what": "a report", "format": "markdown"}]
    problems = _contract(_check(tmp_path, monkeypatch, _task_package(), extra))
    assert len(problems) == 1 and "`report.md`" in problems[0], problems
    assert "could not be generated" not in problems[0], problems


def test_a_folders_own_task_is_never_imported_outside_the_shield(tmp_path):
    """`refactory mode card <folder>`: the folder's code is untrusted, its Task included.
    Where the shield loads the package, the Task is read behind it too; the command's own
    process (whose stderr this is) never imports it."""
    import sys

    import pytest

    _stage(tmp_path / "project", NAME, _task_package())
    folder = registry.workspace_root(tmp_path / "project") / NAME
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    opted_out = _card_command(str(folder), elsewhere, REFACTORY_WORKSPACE_SANDBOX="unconfined")
    assert opted_out.returncode == 0, opted_out.stderr
    assert "Item:\n  fields: question\n" in opted_out.stdout, opted_out.stdout
    assert IMPORTED + "None" in opted_out.stderr, opted_out.stderr  # in process, as asked
    if not sys.platform.startswith("linux"):
        return
    done = _card_command(str(folder), elsewhere)
    if done.returncode != 0 and "did not load" in done.stderr:
        pytest.skip("nothing on this machine can shield a package's code")
    assert done.returncode == 0, done.stderr
    assert done.stdout == opted_out.stdout
    assert IMPORTED not in done.stderr, done.stderr


def test_an_installed_built_package_with_its_own_task_gets_its_card(tmp_path):
    """`refactory mode card <package>/<mode>` on a package create installed (walled off,
    `.origin.json`): its modes are stand-ins here, and its Task is read behind the shield."""
    import sys

    import pytest

    project = tmp_path / "project"
    _stage(project, NAME, _task_package())
    (registry.workspace_root(project) / NAME / ".origin.json").write_text(
        json.dumps({"confined": True}))
    done = _card_command(f"{NAME}/chore", project, REFACTORY_PROJECT=str(project))
    if sys.platform.startswith("linux") and "did not load" in done.stderr:
        pytest.skip("nothing on this machine can shield a package's code")
    assert done.returncode == 0, done.stderr
    assert "Item:\n  fields: question\n" in done.stdout, done.stdout
    if sys.platform.startswith("linux"):
        assert IMPORTED not in done.stderr, done.stderr


def _stand_ins_without_the_shielded_read(monkeypatch):
    """Stand-in modes as they would be were the card's shielded read of the Task taken
    away: the card then falls back to importing the Task where it is generated."""
    from refactory_dsh import shielded_package

    real = shielded_package._stand_in

    def stripped(*args, **kwargs):
        made = real(*args, **kwargs)
        delattr(made, shielded_package.CARD_ITEM_ATTRIBUTE)
        return made

    monkeypatch.setattr(shielded_package, "_stand_in", stripped)


def test_the_shielded_card_route_never_makes_the_folder_importable_here(
        tmp_path, monkeypatch, capsys):
    """Defence in depth: the shielded route hands the folder to its children only. Even
    with the shielded read of the Task taken away, this process cannot import the
    folder's code: the card fails, and the Task's module never ran here."""
    import sys

    import pytest

    import refactory_packages
    from refactory_dsh import cli

    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    project = tmp_path / "project"
    project.mkdir()
    folder = tmp_path / "loose" / NAME
    folder.mkdir(parents=True)
    for filename, body in _task_package().items():
        (folder / filename).write_text(body)
    monkeypatch.chdir(project)
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.delenv("REFACTORY_WORKSPACE_SANDBOX", raising=False)
    _stand_ins_without_the_shielded_read(monkeypatch)
    before = list(refactory_packages.__path__)
    code = cli.main(["mode", "card", str(folder)])
    said = capsys.readouterr().err
    if "did not load" in said:
        pytest.skip("nothing on this machine can shield a package's code")
    assert code == 2 and "cannot generate card" in said, said
    assert IMPORTED not in said, said
    assert not [name for name in sys.modules if name.startswith(f"refactory_packages.{NAME}")]
    assert list(refactory_packages.__path__) == before


FORGED = (
    {"item": {"fields": ["question", 7]}},
    {"item": {"fields": ["question", None]}},
    {"item": {"fields": ["one\ntwo"]}},
    {"item": {"fields": ["x" * 121]}},
    {"item": {"fields": [""]}},
    {"item": {"fields": [f"f{at}" for at in range(65)]}},
    {"item": {"fields": "anything"}},
    {"item": {"fields": {"question": 1}}},
    {"item": {"other": []}},
    {"item": ["question"]},
    {"item": None},
    {},
    ["question"],
)


def test_a_forged_answer_to_the_cards_item_fields_is_refused():
    """What a shielded child answers is the package's to forge: only none, undeclared or
    a short list of short one-line names reaches the card, and no other key with it."""
    import pytest

    from refactory_dsh.shielded_package import _checked_card_item

    assert _checked_card_item({"item": {"fields": None}}) == {"fields": None, "objective": None}
    assert _checked_card_item({"item": {"fields": "undeclared"}}) == {
        "fields": "undeclared", "objective": None}
    assert _checked_card_item({"item": {"fields": []}}) == {"fields": [], "objective": None}
    big = {"item": {"fields": ["question"], "k" * (30 << 20): "x", "more": {"a": 1}}}
    assert _checked_card_item(big) == {"fields": ["question"], "objective": None}
    for forged in FORGED:
        with pytest.raises(RuntimeError, match="did not answer its card's item fields"):
            _checked_card_item(forged)


def _declared(**changes):
    said = {"metrics": {"acc": {"description": "1 when right", "direction": "maximize",
                                "components": {"exact": "matches exactly"}}},
            "constraints": {"parses": "the answer parses"},
            "objective": {"primary": "acc", "limits": {"time": 30}}, "per_item": True}
    return {**said, **changes}


def test_a_shielded_cards_objective_is_held_to_a_declarations_bounds():
    """What a shielded child answers for its score is the package's to forge too: it
    reaches the card and the outer loop only as a declaration that reads back whole,
    under the same one-line bounds a declared one is held to."""
    import pytest

    from refactory_dsh.shielded_package import CARD_FIELDS, _checked_card_item

    good = _checked_card_item({"item": {"fields": ["q"]}, "objective": _declared()})
    assert good == {"fields": ["q"], "objective": _declared()}
    metric = _declared()["metrics"]["acc"]
    many = {f"m{i}": {"description": "x", "direction": "minimize"} for i in range(CARD_FIELDS)}
    for forged in (
            _declared(metrics={"acc": {**metric, "description": "line one\nline two"}}),
            _declared(metrics={"acc": {**metric, "description": "x" * 301}}),
            _declared(metrics={"acc": {**metric, "direction": "sideways"}}),
            _declared(metrics={"acc": {**metric, "components": {"a b": "x"}}}),
            _declared(metrics={"a c c": metric}),
            _declared(metrics={"acc": metric, **many}),
            _declared(constraints={"parses": "tab\there"}),
            _declared(objective={"primary": "other", "limits": {}}),
            _declared(objective={"primary": "acc", "limits": {"time": "soon"}}),
            _declared(objective={"primary": "acc", "limits": {"speed": 1}}),
            {"metrics": "acc"}, ["acc"], "acc", {}):
        with pytest.raises(RuntimeError, match="did not answer what its score measures"):
            _checked_card_item({"item": {"fields": ["q"]}, "objective": forged})


def test_a_forged_answer_is_a_plain_card_error_and_a_good_one_is_asked_once(
        tmp_path, monkeypatch):
    """Through the stand-in a card is generated from: a forged answer fails that card in
    plain words; a good one is kept for the package as it stands, not asked again."""
    import pytest

    from refactory_dsh import shielded_package
    from refactory_dsh.nn.contract import Contract

    answers: list = [{"item": {"fields": ["one\ntwo"]}},
                     {"item": {"fields": ["question"], "extra": "dropped"}}]
    asked = []

    def ask(name, project, package_dir, request, **kwargs):
        asked.append(request["do"])
        return answers.pop(0)

    monkeypatch.setattr(shielded_package, "ask", ask)
    folder = tmp_path / NAME
    folder.mkdir()
    (folder / "mode.py").write_text("")
    from refactory_dsh import nn

    graph = nn.Graph()
    graph.add(nn.Node("data", "data", subgraph_entry="work", subgraph_exit="work",
                      task_ref=OWN_TASK, writes=("current_item.json",),
                      produces=("item_scores",)))
    graph.add(nn.Node("work", "agent", prompt_template="do it",
                      reads=("current_item.json",), writes=("out.txt",)))
    entry = {"mode": "chore", "class": "Chore", "module": f"refactory_packages.{NAME}.mode",
             "description": "", "unscored_reason": "", "output_scope": [], "scored": False,
             "upgrades": False, "insertable": [], "invariants": [], "hooks": {},
             "state": {"graph": graph.to_state(), "knobs": {}}}
    stand_in = shielded_package._stand_in(NAME, None, folder, entry)
    with pytest.raises(RuntimeError, match="did not answer its card's item fields"):
        Contract.from_mode(stand_in, NAME)
    assert Contract.from_mode(stand_in, NAME).item == {"fields": ["question"]}
    assert Contract.from_mode(stand_in, NAME).item == {"fields": ["question"]}
    assert asked == ["card_item", "card_item"], asked
    (folder / "mode.py").write_text("# changed\n")
    answers.append({"item": {"fields": "undeclared"}})
    assert Contract.from_mode(stand_in, NAME).item == {"fields": "undeclared"}


def test_a_card_that_cannot_be_generated_says_its_cause(tmp_path, monkeypatch):
    """A Task that cannot be imported: the check is told why (the import's own error),
    not only the advice that follows it."""
    files = _task_package()
    files["tasks.py"] = "import a_library_nobody_installed\n" + files["tasks.py"]
    _stage(tmp_path, NAME, files)
    monkeypatch.chdir(tmp_path)
    cards, errors = package_contract.cards(registry.workspace_root(tmp_path) / NAME, NAME)
    assert cards == {}
    assert errors[NAME].startswith(
        f"refactory: cannot generate card for {NAME}/chore: "
        "No module named 'a_library_nobody_installed'"), errors


def test_why_a_card_failed_is_its_own_message_from_the_cause_on():
    said = ("a warning from somewhere\n"
            "refactory: cannot generate card for p/m: No module named 'x'\n"
            "If this is a chain mode, its component modes must be importable.\n"
            "Run from inside the project that holds them, or set REFACTORY_PROJECT.\n")
    assert package_contract._why(said) == (
        "refactory: cannot generate card for p/m: No module named 'x'")
    crashed = "Traceback (most recent call last):\n  File \"x.py\", line 1\nValueError: boom\n"
    assert package_contract._why(crashed) == "ValueError: boom"
    assert package_contract._why("") == ""
    assert len(package_contract._why("refactory: " + "x" * 5000)) == package_contract.WHY_CHARS


# ── access field ───────────────────────────────────────────────────────────────


def test_access_field_valid():
    """A well-formed access field passes validation."""
    from refactory_dsh import design_contract
    assert design_contract.validate_access(
        {"secrets": ["STRIPE_KEY", "DB_PASSWORD"], "network": True}) == []
    assert design_contract.validate_access(
        {"secrets": [], "network": False}) == []


def test_access_field_invalid_secret_name():
    """A secret name that is not ^[A-Z][A-Z0-9_]*$ is refused."""
    from refactory_dsh import design_contract
    problems = design_contract.validate_access(
        {"secrets": ["good_name"], "network": False})
    assert len(problems) == 1
    assert "good_name" in problems[0]

    problems = design_contract.validate_access(
        {"secrets": ["VALID", "1BAD"], "network": True})
    assert any("1BAD" in p for p in problems)
    assert not any("VALID" in p for p in problems)


def test_access_field_missing_from_draft():
    """A draft without the access field produces a contract finding."""
    draft = {"modes": [{"mode": "m", "takes": [], "gives": []}]}
    problems = package_contract.access_problems(draft)
    assert len(problems) == 1
    assert "missing" in problems[0].lower()


def test_access_field_present_and_valid():
    """A draft with a valid access field produces no findings."""
    draft = {"modes": [], "access": {"secrets": ["API_KEY"], "network": True}}
    assert package_contract.access_problems(draft) == []


def test_access_field_invalid_produces_findings():
    """A draft with an invalid access field produces findings."""
    draft = {"modes": [], "access": {"secrets": "not_a_list", "network": True}}
    problems = package_contract.access_problems(draft)
    assert len(problems) >= 1
    assert any("secrets" in p for p in problems)


def test_services_row_rendered_from_access():
    """The Services row is generated from the access field, not from design.md."""
    from refactory_dsh import design_contract
    row = design_contract.render_services_row(
        {"secrets": ["STRIPE_KEY"], "network": True})
    assert "STRIPE_KEY" in row
    assert "network: yes" in row
    assert row.startswith("| Services |")

    row_none = design_contract.render_services_row(
        {"secrets": [], "network": False})
    assert "secrets: none" in row_none
    assert "network: no" in row_none


def test_services_row_via_package_contract(tmp_path):
    """access_services_row returns the Services row from the draft."""
    draft = {"modes": [], "access": {"secrets": ["DB_KEY"], "network": False}}
    row = package_contract.access_services_row(draft)
    assert "DB_KEY" in row
    assert "network: no" in row


def test_correction_updates_access_field(tmp_path):
    """The CORRECTIONS_TASK mentions access so the agent updates it."""
    assert "access" in package_contract.CORRECTIONS_TASK
    assert "secrets" in package_contract.CORRECTIONS_TASK


def test_draft_task_includes_access_schema():
    """The DRAFT_TASK tells the design agent to write the access field."""
    assert '"access"' in package_contract.DRAFT_TASK
    assert '"secrets"' in package_contract.DRAFT_TASK
    assert '"network"' in package_contract.DRAFT_TASK


def test_gate_validates_access_field(tmp_path):
    """gate_package_design_review validates access from the draft's field."""
    from refactory_dsh.nn import RunContext
    from tests_support import DESIGN_ANSWER

    draft_with_access = {**DRAFT, "access": {"secrets": ["STRIPE_KEY"], "network": True}}
    ctx = RunContext(tmp_path, knobs={}, facts={}, task={})
    ctx.write_json("brief.json", {"name": NAME, "brief": "count"})
    ctx.write_text("design.md", DESIGN_ANSWER)
    ctx.write_json(package_contract.DRAFT, draft_with_access)
    create_ops.gate_package_design_review(ctx)
    findings = ctx.facts.get("design_review_findings", "")
    assert "access" not in findings.lower() or "missing" not in findings.lower()


def test_gate_reports_missing_access_as_finding(tmp_path):
    """A draft without access produces a finding in design_review_findings."""
    from refactory_dsh.nn import RunContext
    from tests_support import DESIGN_ANSWER

    ctx = RunContext(tmp_path, knobs={}, facts={}, task={})
    ctx.write_json("brief.json", {"name": NAME, "brief": "count"})
    ctx.write_text("design.md", DESIGN_ANSWER)
    ctx.write_json(package_contract.DRAFT, DRAFT)
    create_ops.gate_package_design_review(ctx)
    findings = ctx.facts.get("design_review_findings", "")
    assert "access" in findings.lower()


def test_gate_reports_invalid_access_as_finding(tmp_path):
    """A draft with an invalid access field produces a finding."""
    from refactory_dsh.nn import RunContext
    from tests_support import DESIGN_ANSWER

    bad_draft = {**DRAFT, "access": {"secrets": ["bad_name"], "network": "yes"}}
    ctx = RunContext(tmp_path, knobs={}, facts={}, task={})
    ctx.write_json("brief.json", {"name": NAME, "brief": "count"})
    ctx.write_text("design.md", DESIGN_ANSWER)
    ctx.write_json(package_contract.DRAFT, bad_draft)
    create_ops.gate_package_design_review(ctx)
    findings = ctx.facts.get("design_review_findings", "")
    assert "bad_name" in findings
    assert "network" in findings.lower()
