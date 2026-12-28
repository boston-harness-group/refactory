"""`scripts/clean_run.py` and `scripts/clean_run_check.py`: one whole outer-loop run, clean.

A counted dry run with a scripted model: both arms, two rounds, killed and resumed in
every phase; the test command; a void for a changed submitted file and for a leak; every
rule of the check against a deliberate leak; two runs at once; and the memory the next
round's proposer gets of a round's tuned results.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from refactory_dsh import cli, profiles

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import clean_run  # noqa: E402
import clean_run_check  # noqa: E402

CODE_PROBLEMS = clean_run_check.code_problems
ENV_DIGESTED, ENV_NAMED = clean_run.ENV_DIGESTED, clean_run.ENV_NAMED

PKG_INIT = '''from __future__ import annotations
from refactory_dsh.nn import Package
from .mode import Dry
PACKAGE = Package(name='dry_pack', description='', modes=(Dry,), ops=('refactory_packages.dry_pack.ops',))
'''
PKG_OPS = '''from __future__ import annotations
def prep(ctx):
    item = ctx.read_json("current_item.json", {}) or {}
    return {"question": str(item.get("id"))}
def finish(ctx):
    return {"done": True}
'''
PKG_MODE = '''from __future__ import annotations
from refactory_dsh import nn
from refactory_dsh import task as task_module
TASK_REF = "dry_pack_task"
ITEMS = [f"t{i}" for i in range(1, 7)] + [f"v{i}" for i in range(1, 5)] + [f"x{i}" for i in range(1, 4)]
class DryTask(task_module.Task):
    name = TASK_REF
    metrics = {"score": nn.Metric("1 when the answer names the item as right, else 0", "maximize")}
    def instances(self, *, part=None, seed=None):
        return [task_module.TaskInstance(id=item) for item in ITEMS]
    def verify(self, instance, workspace, *, part=None, seed=None):
        answer = workspace / "answer.txt"
        passed = f"OK:{instance.id}" in (answer.read_text() if answer.exists() else "")
        return task_module.VerifyResult(passed=passed, score=1.0 if passed else 0.0)
task_module.register_task(TASK_REF, DryTask)
class Dry(nn.Mode):
    name = "dry"
    @classmethod
    def declare(cls):
        return {"solve__task": nn.Knob("Item {{question}}", "str", description="the solve step's prompt"),
                "solve__system_prompt": nn.Knob("You answer items.", "str", description="the solve step's system prompt")}
    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("data", "data", subgraph_entry="prep", subgraph_exit="solve",
                          task_ref=TASK_REF, writes=("current_item.json",), produces=("item_scores",)))
        graph.add(nn.Node("prep", "op", call="refactory_packages.dry_pack.ops:prep", reads=("current_item.json",), produces=("question",)))
        graph.add(nn.Node("solve", "agent", prompt_template="Item {{question}}",
                          system_prompt_template="You answer items.", writes=("answer.txt",), tool_policy="none",
                          knobs=("solve__task", "solve__system_prompt"),
                          field_bindings=(("prompt_template", "solve__task"), ("system_prompt_template", "solve__system_prompt"))))
        graph.add(nn.Node("finish", "op", call="refactory_packages.dry_pack.ops:finish", produces=("done",)))
        graph.connect("prep", "solve"); graph.connect("data", "finish")
        return graph
    def score(self, run):
        scores = [e["score"] for e in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0
'''
PARTS = {"train": [f"t{i}" for i in range(1, 7)], "val": [f"v{i}" for i in range(1, 5)],
         "test": [f"x{i}" for i in range(1, 4)]}


class Killed(BaseException):
    """The process was killed here."""


class Model:
    """A scripted model. A pipeline's `solve` step answers an item right when its system
    prompt names the item's number (``fix:c<n>``, what a tuning proposal appends) or when
    a checker sent it back (``REDO``). A structure request gets, in turn, a checker on
    `solve` and two steps that change nothing, each under an id the request does not
    hold. A tuning request gets the fix of the first items; how many depends on the
    search's seed, so searches that differ in nothing else find different winners."""

    requests: list[str] = []
    die_in: int | None = None
    seed = 0
    blind = False  # every answer is wrong, whatever the pipeline (a bad draw of a scoring)

    @classmethod
    def fixes(cls) -> int:
        return 4 - cls.seed % 4 if (cls.seed // 10000) % 2 == 0 else 1 + cls.seed % 4

    def __init__(self, **kw):
        self.kw, self.node = kw, None

    def for_node(self, node_id, role=None):
        view = object.__new__(Model)
        view.__dict__ = {**self.__dict__, "node": node_id}
        return view

    def with_tool_policy(self, policy):
        return self

    def with_wall(self, wall):
        return self

    def with_budget(self, budget):
        return self

    def context(self):
        return {}

    def route(self):
        return {"worker_backend": "dsh", "provider": "fake", "model": "m"}

    def complete(self, prompt, *, system="", **_):
        if Model.die_in is not None:
            Model.die_in -= 1
            if Model.die_in <= 0:
                Model.die_in = None
                raise Killed()
        if prompt.startswith("# Update request"):
            if re.search(r"^- `insert` \(", prompt, re.M):
                Model.requests.append(prompt)
                return json.dumps({"diagnosis": "d", "proposals": [
                    {"edit": self.structure(prompt), "rationale": "r", "prediction": "p"}]})
            fix = "".join(f" fix:c{n}" for n in range(1, Model.fixes() + 1))
            return json.dumps({"diagnosis": "d", "proposals": [{"edit": {
                "op": "set_knob", "name": "solve__system_prompt",
                "patch": [{"kind": "append", "content": fix}]},
                "rationale": "r", "prediction": "p"}]})
        if str(self.node or "").startswith("check"):
            return "reloop\nREDO" if "WRONG:" in prompt and "REDO" not in prompt else "proceed\nfine"
        item = re.search(r"Item ([a-z])(\d+)", prompt)
        if not item:
            return "seen"
        right = (f"fix:c{item.group(2)}" in (system or "") or "REDO" in prompt) and not Model.blind
        return ("OK:" if right else "WRONG:") + item.group(1) + item.group(2)

    @staticmethod
    def structure(prompt):
        for n in range(1, 50):
            for name, edit in ((f"check{n}", {"op": "loop", "step": "solve", "judge": "agent",
                                              "text": "Is the answer right?"}),
                               (f"look{n}", {"op": "insert", "after": "prep", "kind": "agent",
                                             "text": "Look at {{question}}"}),
                               (f"spare{n}", {"op": "fallback", "step": "solve", "kind": "agent",
                                              "text": "Item {{question}} again"})):
                if f"`{name}`" not in prompt and f'id="{name}"' not in prompt:
                    return {**edit, "id": name}
        raise AssertionError("no free step id")


class Harness:
    """Runs the driver's commands in this process, logs them, and kills where told."""

    def __init__(self):
        self.log: list[list[str]] = []
        self.kills: list[tuple[str, object, str]] = []
        self.fired: list[str] = []
        self.after = None

    def count(self, *words):
        return sum(1 for args in self.log if all(word in args for word in words))

    def __call__(self, args, env, cwd):
        args = list(args)
        # Every matcher sees every command (some count them); the first that matches fires.
        for kill in [kill for kill in list(self.kills) if kill[1](args)][:1]:
            name, match, how = kill
            self.kills.remove(kill)
            self.fired.append(name)
            if how == "before":
                raise Killed()
            if how == "cut off":  # an adoption that wrote part of its folder
                target = Path(cwd) / ".factory" / "packages" / args[args.index("--as") + 1]
                target.mkdir(parents=True)
                (target / "mode.py").write_text("half")
                raise Killed()
            if how == "during":
                Model.die_in = 3
            elif how == "after":
                self.run(args, env, cwd)
                raise Killed()
        out = self.run(args, env, cwd)
        if self.after:
            self.after(args)
        return out

    def run(self, args, env, cwd):
        self.log.append(args)
        if "--seed" in args:
            Model.seed = int(args[args.index("--seed") + 1])
        old, here = dict(os.environ), os.getcwd()
        os.environ.clear()
        os.environ.update(env)
        os.chdir(cwd)
        out, err = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli.main(args)
        finally:
            Model.die_in = None
            os.environ.clear()
            os.environ.update(old)
            os.chdir(here)
        if code:
            raise SystemExit(f"refactory {args[:2]} failed: {err.getvalue()[-1500:]}")
        return out.getvalue()


def source(folder: Path) -> Path:
    """A project outside every run: the original package, the parts, the base profile."""
    package = folder / "dry_pack"
    package.mkdir(parents=True)
    for name, text in (("__init__.py", PKG_INIT), ("ops.py", PKG_OPS), ("mode.py", PKG_MODE)):
        (package / name).write_text(text)
    (folder / "parts.json").write_text(json.dumps(PARTS))
    profiles.save(folder, "base", {"settings": {
        "optimizer": "autoresearch", "holdout": 0.0, "batch_size": 2, "provider": "fake",
        "model": "m", "parts_manifest": str(folder / "parts.json"),
        "provider_config": {"fake": {"baseUrl": "http://proxy.internal:8082/v1"}}}})
    return folder


def patched(patch: pytest.MonkeyPatch) -> None:
    import refactory_dsh.model as model_module

    patch.setattr(model_module, "DshModelClient", Model)
    # The checkout under test has uncommitted work; `code_problems` has its own test.
    patch.setattr(clean_run_check, "code_problems", lambda checkout, commit: [])
    # Each test here has its own DSH home (conftest); `test_settings_are_frozen` puts
    # the comparison with the frozen environment back.
    patch.setattr(clean_run, "ENV_DIGESTED", ())
    patch.setattr(clean_run, "ENV_NAMED", ("NO_SUCH_PREFIX_",))


def argv(root: Path, src: Path, arm: str, seed: int = 1, rounds: int = 2) -> list[str]:
    return ["run", "--root", str(root), "--arm", arm, "--seed", str(seed), "--mode",
            "dry_pack/dry", "--profile", "base", "--from-project", str(src),
            "--package", str(src / "dry_pack"), "--rounds", str(rounds)]


def drive(args: list[str], harness: Harness) -> tuple[int, int]:
    """Run the driver until it returns, starting it again after each kill."""
    kills = 0
    while True:
        try:
            return clean_run.main(args, harness), kills
        except Killed:
            kills += 1


def is_cmd(command, folder="", *words):
    """Matches a command by its name, the end of the run folder it works on, and words."""
    def matcher(args):
        where = next((args[n + 1] for n, arg in enumerate(args[:-1])
                      if arg in ("--runs-root", "--run")), "")
        return args[0] == command and where.endswith(folder) and all(w in " ".join(args) for w in words)
    return matcher


def nth(match, number):
    seen = []

    def matcher(args):
        if match(args):
            seen.append(1)
        return match(args) and len(seen) == number
    return matcher


def rescores(run: Path) -> dict[tuple[str, str], int]:
    counts: dict[tuple[str, str], int] = {}
    for event in clean_run.journal(run):
        result = event.get("result") or {}
        if event.get("event") == "part_result" and result.get("rescore"):
            key = (str(event["id"]), str(result.get("part") or event.get("part")))
            counts[key] = counts.get(key, 0) + 1
    return counts


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patched(patch)
        yield source(tmp_path_factory.mktemp("src"))


@pytest.fixture(scope="module")
def structure(world, tmp_path_factory):
    """The structure arm, two rounds, killed once in every phase and resumed each time."""
    root, harness = tmp_path_factory.mktemp("s") / "R", Harness()
    first = len(Model.requests)
    harness.kills = [
        ("during the propose search", is_cmd("optimize", "round-1/propose"), "during"),
        ("after the propose search", nth(is_cmd("optimize", "round-1/propose"), 2), "after"),
        ("an adoption cut off", is_cmd("adopt", "", "--candidate"), "cut off"),
        ("during a tune search", is_cmd("optimize", "round-1/tune/start"), "during"),
        ("after a scoring", is_cmd("rescore"), "after"),
        ("during a scoring of a change", nth(lambda args: args[0] == "rescore" and "tune/start" not in " ".join(args), 2), "during"),
        ("before a confirm scoring", nth(is_cmd("rescore", "round-1/tune/start"), 5), "before"),
        ("before the kept change is adopted", is_cmd("adopt", "", "--allow-overfit"), "before"),
        ("during round 2's propose search", is_cmd("optimize", "round-2/propose"), "during"),
    ]
    code, kills = drive(argv(root, world, "structure"), harness)
    return {"root": root, "harness": harness, "code": code, "kills": kills,
            "requests": Model.requests[first:],
            "report": json.loads((root / clean_run.REPORT).read_text())}


@pytest.fixture(scope="module")
def tuning(world, tmp_path_factory):
    root, harness = tmp_path_factory.mktemp("t") / "R", Harness()
    harness.kills = [
        ("during a tune search", is_cmd("optimize", "round-1/tune/start-2"), "during"),
        ("after a tune search", is_cmd("optimize", "round-1/tune/start-3"), "after"),
        ("after a scoring", nth(is_cmd("rescore"), 2), "after"),
        ("before round 2", is_cmd("optimize", "round-2/tune/start"), "before"),
    ]
    code, kills = drive(argv(root, world, "tuning"), harness)
    return {"root": root, "harness": harness, "code": code, "kills": kills,
            "report": json.loads((root / clean_run.REPORT).read_text())}


def counts(run):
    """What the test's own log and the runs' journals say each round used."""
    out = []
    for result in run["report"]["rounds"]:
        folder = f"round-{result['round']}/"
        searches = {args[args.index("--runs-root") + 1] for args in run["harness"].log
                    if args[0] == "optimize" and folder in args[args.index("--runs-root") + 1]}
        scored = [n for name in searches for n in clean_run.used(Path(name))["scoring_rollouts"]]
        out.append({"searches": len(searches), "scorings": len(scored), "scoring_rollouts": sum(scored),
                    "search_rollouts": sum(clean_run.used(Path(name))["search_rollouts"]
                                           for name in searches)})
    return out


def test_structure_arm_two_rounds_killed_in_every_phase(structure):
    report, harness, root = structure["report"], structure["harness"], structure["root"]
    assert structure["code"] == 0 and not harness.kills, (
        harness.kills, (root / clean_run.VOID).read_text() if (root / clean_run.VOID).exists() else "")
    assert structure["kills"] == 9 and not (root / clean_run.VOID).exists()
    one, two = report["rounds"]
    # Round 1: three changes submitted, tuned like the start, each scored three times.
    assert one["changes_submitted"] == 3 and set(one["branches"]) > {"start"}
    assert all(len(b["scores"]) == clean_run.SCORINGS for b in one["branches"].values())
    kept = one["kept"]
    assert kept and one["winner"] == kept
    assert one["start_scores"] == [1.0, 1.0, 1.0]       # the tuned start: one val item of four
    assert one["branches"][kept]["scores"] == [4.0, 4.0, 4.0]
    assert one["branches"][kept]["net_items"] == 3.0 and one["branches"][kept]["above_noise"]
    confirm = one["branches"][kept]["confirm"]
    assert confirm["scores"] == [4.0] * 3 and confirm["start_scores"] == [1.0] * 3
    assert [b["confirm"] for name, b in one["branches"].items() if name != kept] == [None] * 3
    # Round 2 starts from what round 1 kept, and keeps nothing more.
    assert two["start"] == one["next_start"] == "cr1_kept/dry"
    assert two["kept"] is None and report["final_start"] == "cr1_kept/dry" and report["done"]
    # Finished work was not repeated: one search per folder beyond the kills in it, each
    # adoption once, each tuned winner scored three times, six with the confirm.
    for folder, killed in (("round-1/propose", 1), ("round-1/tune/start", 1),
                           ("round-2/propose", 1), (f"round-1/tune/{kept}", 0)):
        assert harness.count("optimize", str(root / folder)) == 1 + killed, folder
    assert harness.count("adopt") == 3 + 1 + len(two["branches"]) - 1
    for result in (one, two):
        for name, branch in result["branches"].items():
            confirmed = result["winner"] is not None and name in (result["winner"], "start")
            assert rescores(Path(branch["run"])) == {
                (branch["tuned"], "val"): clean_run.SCORINGS + clean_run.CONFIRM * confirmed}
    stamps = [json.loads(p.read_text())["settings"] for p in root.rglob(clean_run.STAMP)]
    assert len(stamps) == 2 + 4 + len(two["branches"])
    assert set(stamps) == {clean_run.Driver(root).settings_hash()}
    # Every search this run made is clean, on the config it wrote.
    driver = clean_run.Driver(root)
    driver.s = json.loads((root / clean_run.SETTINGS).read_text())
    configs = sorted(root.glob("round-*/**/config.json"))
    assert len(configs) == 2 + 4 + len(two["branches"])
    assert [driver.check(config) for config in configs] == [[]] * len(configs)


def test_what_a_round_used_is_counted(structure, tuning):
    for run, arm in ((structure, "structure"), (tuning, "tuning")):
        used = run["report"]["used_per_round"]
        assert [u["round"] for u in used] == [1, 2]
        for told, seen in zip(used, counts(run)):
            assert told["tune"]["searches"] + (arm == "structure") == seen["searches"]
            assert told["score_and_confirm"] == {"scorings": seen["scorings"],
                                                 "rollouts": seen["scoring_rollouts"]}
            assert told["rollouts"] == seen["search_rollouts"] + seen["scoring_rollouts"]
            # Each scoring is the whole val part, once.
            assert told["score_and_confirm"]["rollouts"] == 4 * told["score_and_confirm"]["scorings"]
            assert (told["propose"]["rollouts"] > 0) == (arm == "structure")
    path = os.environ.get("CLEAN_RUN_COUNTS")
    if path:
        Path(path).write_text(json.dumps({"structure": structure["report"]["used_per_round"],
                                          "tuning": tuning["report"]["used_per_round"]}, indent=2))


def test_tuning_arm_has_the_same_branches_and_scorings(structure, tuning):
    report, harness = tuning["report"], tuning["harness"]
    assert tuning["code"] == 0 and not harness.kills and tuning["kills"] == 4
    for result in report["rounds"]:
        # As many tuned branches as the structure arm is set to: the start and 3 more,
        # each the unedited start with its own seed.
        assert list(result["branches"]) == ["start", "start-2", "start-3", "start-4"]
        assert len({b["seed"] for b in result["branches"].values()}) == 4
        assert {b["mode"] for b in result["branches"].values()} == {result["start"]}
        assert all(len(b["scores"]) == clean_run.SCORINGS for b in result["branches"].values())
        assert result["used"]["propose"] is None
        for name, branch in result["branches"].items():
            confirmed = result["winner"] is not None and name in (result["winner"], "start")
            assert rescores(Path(branch["run"])) == {
                (branch["tuned"], "val"): clean_run.SCORINGS + clean_run.CONFIRM * confirmed}
    assert harness.count("optimize") == 8 + 1          # one search was killed part way
    assert harness.count("optimize", "clean-run-propose") == 0
    assert len(structure["report"]["rounds"][0]["branches"]) == len(report["rounds"][0]["branches"])
    # The same winner, confirm and keep rule: the first branch plays the start's role.
    one, two = report["rounds"]
    assert one["start_scores"] == [1.0] * 3 and one["winner"] == one["kept"] == "start-4"
    assert one["branches"]["start-4"]["confirm"]["scores"] == [4.0] * 3
    assert two["start"] == one["next_start"] == "cr1_kept/dry" and two["kept"] is None
    assert harness.count("adopt") == 1


def test_the_next_round_is_told_the_tuned_results(structure):
    one = structure["report"]["rounds"][0]
    kept = one["kept"]
    held = json.loads((structure["root"] / "round-1" / "propose" / "round_result.json").read_text())
    told = held["changes"][kept]
    assert told["scores"] == [4.0] * 3 and told["start_scores"] == [1.0] * 3 and told["kept"]
    assert (told["net_items"], told["noise_items"], told["bar"]) == (3.0, 0.0, 1.5)
    assert told["confirm"]["scores"] == [4.0] * 3
    assert (told["val_higher"], told["val_lower"]) == (3, 0)
    assert told["train_compared"] == 6 and len(told["train_fixed"]) == 5 and not told["train_broken"]
    # The checker it added: every item's first answer was sent back once, then passed.
    (checker,) = told["checkers"].values()
    assert checker["reloop"] > 0 and checker["proceed"] > 0
    # Only the visits of its finished scorings are counted: one of its scorings was cut
    # off and done again, and the passes of the one that was cut off are still on disk.
    run, tuned = Path(one["branches"][kept]["run"]), one["branches"][kept]["tuned"]
    finished = [result["occasion"] for result in clean_run.scorings(run, tuned, "val")]
    assert len(finished) == 6

    def visits(occasion):
        return sum(1 for path in occasion.rglob(".item_record.json")
                   for step in json.loads(path.read_text()).get("steps") or ()
                   if step.get("kind") == "gate" and step.get("node") in told["checkers"])
    folders = {int(path.name.split("_")[1]): path
               for path in (run / "runs" / tuned / "occasions").glob("val_*")}
    assert sum(checker.values()) == sum(visits(folders[n]) for n in finished)
    assert set(folders) - set(finished)  # the search's own evaluation, the cut-off scoring
    others = [c for name, c in held["changes"].items() if name != kept]
    assert len(others) == 2 and not any(c["kept"] or c["train_fixed"] for c in others)
    assert all("reloop" not in verdicts for c in others for verdicts in c["checkers"].values())
    # Round 2's proposer reads them, as facts, with no val item named.
    request = next(r for r in structure["requests"] if "Tuned, round 1" in r)
    (line,) = [ln for ln in request.splitlines() if f"candidate `{kept}`" in ln and "Tuned" in ln]
    assert "Untuned, in its own round:" in line
    assert "it passed 4, 4, 4; the start 1, 1, 1; net 3 items, noise 0" in line
    assert "fresh scorings to confirm: it passed 4, 4, 4" in line
    assert "kept as the next round's start" in line
    assert "val items higher 3, lower 0" in line and not re.search(r"\bv[1-4]\b", line)
    assert "fixed t" in line and "broken none" in line
    assert re.search(r"step `\w+` answered: proceed \d+, reloop \d+", line)
    for word in ("fail", "try", "should", "instead", "worse", "better"):
        assert word not in line.split("Tuned, round 1", 1)[1].lower(), word
    assert sum("not kept" in ln for ln in request.splitlines() if "Tuned, round 1" in ln) == 2
    # Round 1 had no earlier round: nothing of the kind.
    assert "Tuned, round" not in structure["requests"][0]


def test_test_is_scored_once_after_the_last_round(structure, tuning, world, tmp_path):
    for run in (structure, tuning):
        root, harness = run["root"], run["harness"]
        before = harness.count("rescore", "test")
        assert before == 0
        assert clean_run.main(["test", "--root", str(root)], harness) == 0
        out = json.loads((root / clean_run.TEST).read_text())
        assert harness.count("rescore", "test") == 2
        assert out == {"original": {"mode": "dry_pack/dry", "score": 0.0, "items": 3},
                       "final": {"pipeline": "cr1_kept/dry", "score": 1.0, "items": 3}}
        with pytest.raises(SystemExit, match="it is scored once"):
            clean_run.main(["test", "--root", str(root)], harness)
        (root / clean_run.TEST).unlink()  # even with its result gone: it was started
        assert clean_run.main(["test", "--root", str(root)], harness) == 3
        assert "second time" in json.loads((root / clean_run.VOID).read_text())["why"]
        assert harness.count("rescore", "test") == 2
    # Before the last round: refused.
    root, harness = tmp_path / "R", Harness()
    harness.kills = [("at once", is_cmd("optimize"), "before")]
    with pytest.raises(Killed):
        clean_run.main(argv(root, world, "tuning", rounds=1), harness)
    with pytest.raises(SystemExit, match="after the last round"):
        clean_run.main(["test", "--root", str(root)], harness)
    assert harness.log == []
    # A run that kept nothing: its final pipeline is the original start, scored once.
    root, harness = tmp_path / "same", Harness()
    args = [*argv(root, world, "tuning", seed=2, rounds=1), "--changes", "1"]
    assert clean_run.main(args, harness) == 0
    report = json.loads((root / clean_run.REPORT).read_text())
    assert report["rounds"][0]["kept"] is None and list(report["rounds"][0]["branches"]) == ["start", "start-2"]
    assert clean_run.main(["test", "--root", str(root)], harness) == 0
    out = json.loads((root / clean_run.TEST).read_text())
    assert harness.count("rescore", "test") == 1 and out["final"]["same_as_original"]
    assert out["final"]["score"] == out["original"]["score"] == 0.0 and "scored once" in out["final"]["note"]


def _started(world, tmp_path, arm, stop):
    """A one-round run stopped where ``stop`` matches, before that command."""
    root, harness = tmp_path / "R", Harness()
    harness.kills = [("stop", stop, "before")]
    with pytest.raises(Killed):
        clean_run.main(argv(root, world, arm, rounds=1), harness)
    return root, harness


def _void(root, harness, args, why):
    """The run is void for ``why``, and for good: nothing runs in it again."""
    assert clean_run.main(args, harness) == 3
    assert why in json.loads((root / clean_run.VOID).read_text())["why"]
    ran = len(harness.log)
    assert clean_run.main(args, harness) == 3 and len(harness.log) == ran
    assert clean_run.main(["test", "--root", str(root)], harness) == 3 and len(harness.log) == ran


def test_a_changed_submitted_file_voids_the_run(world, tmp_path):
    root, harness = _started(world, tmp_path, "structure", is_cmd("optimize", "", "clean-run-tune", "cr1_"))
    for changed in (root / "project/.factory/packages").glob("cr1_*/mode.py"):
        changed.write_text(changed.read_text().replace("Is the answer right?", "Is the answer right??")
                           .replace("Look at ", "Look hard at ").replace(" again", " once again"))
    searched = harness.count("optimize")
    _void(root, harness, argv(root, world, "structure", rounds=1),
          "is not the pipeline that was submitted")
    # Found when the tuning of that change ended, on what it started from: no other
    # pipeline was tuned after it and nothing was scored.
    assert harness.count("optimize") == searched + 1 and harness.count("rescore") == 0


def test_changed_records_of_the_submission_void_the_run(world, tmp_path):
    root, harness = _started(world, tmp_path, "structure", is_cmd("optimize", "", "clean-run-tune", "cr1_"))
    journal = root / "round-1" / "propose" / "journal.jsonl"
    journal.write_text(journal.read_text().replace("Look at ", "Look twice at "))
    _void(root, harness, argv(root, world, "structure", rounds=1),
          "no longer holds the changes that were submitted")


def test_a_pipeline_changed_after_tuning_voids_the_run_before_it_is_scored(world, tmp_path):
    """The tuned pipeline of a change is checked against the submitted graph before each
    scoring: the search's record of it changed after the tuning ended, nothing is scored."""
    root, harness = _started(world, tmp_path, "structure", is_cmd("rescore"))
    changed = set()
    for run in sorted((root / "round-1" / "tune").iterdir()):
        if run.name == "start":
            continue
        journal, first, lines = run / "journal.jsonl", clean_run.seed_id(run), []
        for line in journal.read_text().splitlines():
            event = json.loads(line)
            if event.get("event") == "candidate" and str(event.get("id")) != first:
                again = (line.replace("Is the answer right?", "Is the answer right??")
                         .replace("Look at ", "Look hard at ").replace(" again", " once again"))
                if again != line:
                    changed.add((str(run), str(event["id"])))
                line = again
            lines.append(line)
        journal.write_text("\n".join(lines) + "\n")
    assert changed
    _void(root, harness, argv(root, world, "structure", rounds=1),
          "is not the pipeline that was submitted (graph differ)")
    scored = {(args[args.index("--run") + 1], args[args.index("--candidate") + 1])
              for args in harness.log if args[0] == "rescore"}
    assert not scored & changed  # (a pipeline that was not changed may have been scored first)


def test_a_winner_that_does_not_hold_on_fresh_scorings_is_not_kept(world, tmp_path):
    """The branch that gains most over the tuned start on the first three scorings is
    scored three more times, as is the start. Its fresh scorings are all wrong here: it
    is the winner, it is not kept, and the start stays."""
    root, harness = tmp_path / "R", Harness()
    seen: dict[tuple[str, str], int] = {}
    run_command = harness.run

    def run(args, env, cwd):
        if args[0] == "rescore":
            key = (args[args.index("--run") + 1], args[args.index("--candidate") + 1])
            seen[key] = seen.get(key, 0) + 1
            Model.blind = seen[key] > clean_run.SCORINGS and not key[0].endswith("tune/start")
        try:
            return run_command(args, env, cwd)
        finally:
            Model.blind = False
    harness.run = run
    assert clean_run.main(argv(root, world, "tuning", rounds=1), harness) == 0
    result = json.loads((root / "round-1" / clean_run.RESULT).read_text())
    won = result["winner"]
    assert won and won != "start" and result["kept"] is None and "next_start" not in result
    confirm = result["branches"][won]["confirm"]
    assert result["branches"][won]["above_noise"] is True and confirm["above_noise"] is False
    assert confirm["scores"] == [0.0] * 3 and len(confirm["start_scores"]) == 3
    assert sorted(seen.values()) == [3, 3, 6, 6]  # the winner and the start, three more each
    report = json.loads((root / clean_run.REPORT).read_text())
    assert report["final_start"] == "dry_pack/dry"


def test_a_leak_voids_the_run(world, tmp_path):
    root, harness = tmp_path / "R", Harness()

    def leak(args):  # the search that just ended read three earlier runs
        config = root / "round-1" / "tune" / "start" / "config.json"
        if args[0] == "optimize" and config.is_file():
            config.write_text(json.dumps({**json.loads(config.read_text()), "prior_runs": 3}))
    harness.after = leak
    _void(root, harness, argv(root, world, "tuning", rounds=1), "prior_runs is 3, not 0")
    assert harness.count("optimize") == 1 and harness.count("rescore") == 0


@pytest.mark.parametrize("arm", ["structure", "tuning"])
def test_each_role_runs_on_the_model_the_settings_name(world, tmp_path, arm):
    """The steps, the tuner and the proposer each get their model by the settings alone:
    the frozen settings name it per role, each search's profile carries it, and the
    search really ran with it (the check passes on the config the search wrote)."""
    root, harness = tmp_path / "R", Harness()
    harness.kills = [("stop", is_cmd("rescore"), "before")]
    args = [*argv(root, world, arm, rounds=1), "--model-steps", "for-steps",
            "--model-tuner", "for-tuner", "--model-proposer", "for-proposer"]
    with pytest.raises(Killed):
        clean_run.main(args, harness)
    assert not (root / clean_run.VOID).exists()
    frozen = json.loads((root / clean_run.SETTINGS).read_text())
    assert frozen["models"] == {"steps": "for-steps", "tuner": "for-tuner", "proposer": "for-proposer"}
    ran = {"tune": "for-tuner", **({"propose": "for-proposer"} if arm == "structure" else {})}
    configs = {("propose" if json.loads(path.read_text())["strategy"] == "structure_step" else "tune"):
               json.loads(path.read_text()) for path in root.glob("round-1/**/config.json")}
    assert set(configs) == set(ran)
    for kind, model in ran.items():
        assert configs[kind]["model"] == "for-steps"
        assert configs[kind]["role_routes"]["optimizer"]["model"] == model


def test_settings_are_frozen(world, tmp_path, monkeypatch):
    monkeypatch.setattr(clean_run, "ENV_DIGESTED", ENV_DIGESTED)
    monkeypatch.setattr(clean_run, "ENV_NAMED", ENV_NAMED)
    root, harness = _started(world, tmp_path, "tuning", is_cmd("optimize", "tune/start-2"))
    ran = len(harness.log)
    for change in (["--seed", "2"], ["--arm", "structure"], ["--rounds", "3"], ["--changes", "2"],
                   ["--model-proposer", "other"]):
        with pytest.raises(SystemExit, match="froze other settings"):
            clean_run.main([*argv(root, world, "tuning", rounds=1), *change], harness)
    with pytest.raises(SystemExit, match="not empty"):
        (tmp_path / "used").mkdir()
        (tmp_path / "used" / "old.txt").write_text("x")
        clean_run.main(argv(tmp_path / "used", world, "tuning"), harness)
    with monkeypatch.context() as patch:
        patch.setenv("REFACTORY_AGENT_SHELL", "other")
        with pytest.raises(SystemExit, match="frozen with.*: REFACTORY_AGENT_SHELL"):
            clean_run.main(["run", "--root", str(root)], harness)
    with monkeypatch.context() as patch:
        patch.setenv("DSH_NEW_NAME", "1")
        with pytest.raises(SystemExit, match="frozen with.*: DSH_NEW_NAME"):
            clean_run.main(["run", "--root", str(root)], harness)
    assert len(harness.log) == ran and not (root / clean_run.VOID).exists()
    settings = root / clean_run.SETTINGS
    frozen = json.loads(settings.read_text())
    # What is frozen: no value of the inherited environment, no address.
    assert frozen["code"]["commit"] and frozen["keep_rule"] == {"scorings": 3, "confirm": 3, "bar": 1.5}
    assert frozen["parts"]["val"]["items"] == 4 and frozen["seed"] == 1 and frozen["model"]["model"] == "m"
    assert frozen["models"] == {"steps": "m", "proposer": "m", "tuner": "m"}  # the base profile's
    assert set(frozen["env"]) == {"set", "pythonpath", "dropped", "inherited_names", "inherited_hashes"}
    assert all(len(value) == 12 for value in frozen["env"]["inherited_hashes"].values())
    assert "proxy.internal" not in settings.read_text()
    assert set(frozen["searches"]["tune"]["provider_config"]) == {"hash"}
    assert "proxy.internal" in (root / "project/.factory/profiles/clean-run-tune/1.json").read_text()
    settings.write_text(json.dumps({**frozen, "rounds": 1, "seed": 7}))
    _void(root, harness, ["run", "--root", str(root)], "is not what")
    assert len(harness.log) == ran


LEAKS = {
    "steps on another model": (lambda c, x: c.update(model="other"),
                               "the steps ran on the model other, not the frozen m"),
    "the proposer on another model": (lambda c, x: c.update(role_routes={"optimizer": {"model": "other"}}),
                                      "the proposer ran on the model other, not the frozen m"),
    "memory of another run": (lambda c, x: c["strategy_options"].update(memory_from=str(x / "old")),
                              "memory_from names another run"),
    "prior runs": (lambda c, x: c.update(prior_runs=3), "prior_runs is 3"),
    "prior runs unset": (lambda c, x: c.pop("prior_runs"), "prior_runs is unset"),
    "global memory": (lambda c, x: c.update(memory_global_root=str(x / "mem")), "memory_global_root is set"),
    "saved scores": (lambda c, x: c.update(seed_results=str(x / "scores.json")), "saved scores of another run"),
    "test in a search": (lambda c, x: c.update(final_test=True), "final_test is on"),
    "search folder outside": (lambda c, x: c.update(runs_root=str(x / "run")), "is not under the run's root"),
    "parts outside": (lambda c, x: c.update(parts_manifest=str(x / "parts.json")),
                      "the parts manifest is not under"),
    "claude settings": (lambda c, x: c.update(setting_sources="user,project"), "loads Claude Code settings"),
    "claude settings on a route": (lambda c, x: c.update(role_routes={"optimizer": {"setting_sources": "user"}}),
                                   "route role_routes optimizer loads Claude Code settings"),
    "start of another run": (lambda c, x: c.update(mode="elsewhere/dry"), "has no adoption record"),
    "another profile": (lambda c, x: c["resolved_profile"]["profile"].update(name="mine"),
                        "not the propose profile the run froze"),
    "an override": (lambda c, x: c["resolved_profile"]["overrides"].update(intent="do well"),
                    "overrode its frozen profile: intent"),
    "a strategy option": (lambda c, x: c["resolved_profile"]["overrides"].update(
        strategy_option=["memory_from=x", "variants=9"]), "overrode its frozen profile: variants=9"),
    "a worker setting from the environment": (
        lambda c, x: c["resolved_profile"]["worker_configuration"]["provenance"]["fields"].update(model="environment"),
        "the worker setting model came from environment"),
    "a workers file": (
        lambda c, x: c["resolved_profile"]["worker_configuration"]["provenance"]["file"].update(loaded=True),
        "worker settings were read from"),
}
ENV_LEAKS = {
    "REFACTORY_HOME": (None, "REFACTORY_HOME is not set"),
    "REFACTORY_MEMORY_HOME": ("{x}/memory", "REFACTORY_MEMORY_HOME is outside"),
    "REFACTORY_MODEL_SCRATCH": (None, "REFACTORY_MODEL_SCRATCH is not set"),
    "REFACTORY_PROJECTS_DIR": ("{x}/projects", "REFACTORY_PROJECTS_DIR is outside"),
    "REFACTORY_PROJECT": ("{x}", "REFACTORY_PROJECT is outside"),
    "REFACTORY_WORKER_CONTEXT": ("{x}/context.json", "REFACTORY_WORKER_CONTEXT is set"),
    "REFACTORY_BUDGET_LEDGER": ("{x}/ledger", "REFACTORY_BUDGET_LEDGER is set"),
    "REFACTORY_INTENT": ("win", "REFACTORY_INTENT is set"),
    "REFACTORY_KNOBS": ("solve__task=x", "REFACTORY_KNOBS is set"),
}


@pytest.fixture()
def finished(structure, tmp_path):
    """A copy of the finished structure run's project-side facts, to leak into."""
    root = structure["root"]
    driver = clean_run.Driver(root)
    driver.s = json.loads((root / clean_run.SETTINGS).read_text())
    config = root / "round-2" / "propose" / "config.json"
    return driver, config, json.loads(config.read_text())


@pytest.mark.parametrize("leak", sorted(LEAKS))
def test_the_check_finds_a_leak_in_the_config(finished, tmp_path, leak):
    driver, config, held = finished
    change, message = LEAKS[leak]
    assert driver.check(config) == []
    change(held, tmp_path)
    leaked = config.with_name("leaked.json")
    leaked.write_text(json.dumps(held))
    try:
        found = driver.check(leaked)
    finally:
        leaked.unlink()
    assert any(message in line for line in found), found


@pytest.mark.parametrize("name", sorted(ENV_LEAKS))
def test_the_check_finds_a_leak_in_the_environment(finished, tmp_path, name):
    driver, config, _ = finished
    value, message = ENV_LEAKS[name]
    env = driver.env()
    assert not [k for k in env if k.startswith("REFACTORY_")
                and k not in (*clean_run_check.ENV_INSIDE, *clean_run_check.ENV_KEPT)]
    env.pop(name, None)
    if value is not None:
        env[name] = value.format(x=tmp_path)
    found = clean_run_check.problems(config, driver.root, driver.project, "dry_pack/dry",
                                     Path(driver.s["code"]["checkout"]), driver.s["code"]["commit"],
                                     driver.root / clean_run.SETTINGS, env)
    assert any(message in line for line in found), found


def test_the_driver_drops_what_it_inherits(finished, monkeypatch, tmp_path):
    driver, _, _ = finished
    for name in ("REFACTORY_WORKER_CONTEXT", "REFACTORY_INTENT", "REFACTORY_HOME", "REFACTORY_PROJECT",
                 "REFACTORY_MEMORY_HOME", "REFACTORY_MODEL_SCRATCH", "REFACTORY_PROJECTS_DIR"):
        monkeypatch.setenv(name, str(tmp_path / "outside"))
    env = driver.env()
    assert "REFACTORY_WORKER_CONTEXT" not in env and "REFACTORY_INTENT" not in env
    for name, place in clean_run.ENV_SET.items():
        assert env[name] == str(driver.root / place)
    assert env["PYTHONPATH"] == str(Path(driver.s["code"]["checkout"]) / "refactory")


def test_the_check_finds_other_leaks(finished, tmp_path, monkeypatch):
    driver, config, held = finished
    root, project = driver.root, driver.project

    def found(**changes):
        args = {"config": config, "root": root, "project": project, "original": "dry_pack/dry",
                "checkout": Path(driver.s["code"]["checkout"]), "commit": driver.s["code"]["commit"],
                "settings": root / clean_run.SETTINGS, "environ": driver.env(), **changes}
        return clean_run_check.problems(**args)

    assert found() == []
    assert any("is not under the run's root" in line for line in found(root=root / "round-2"))
    outside = tmp_path / "project"
    shutil.copytree(project, outside)
    assert any(f"the project {outside} is not under" in line for line in found(project=outside))
    # Its start was adopted by this run; a record naming another run's folder is a leak.
    record = project / ".factory" / "packages" / "cr1_kept" / ".adopted.json"
    was = record.read_text()
    try:
        record.write_text(json.dumps({**json.loads(was), "run": str(tmp_path / "other-run")}))
        assert any("was made by another run" in line for line in found())
    finally:
        record.write_text(was)
    # A package from neither the frozen checkout nor the root.
    monkeypatch.setattr(clean_run_check, "package_place", lambda mode, project: tmp_path / "pkgs" / "p")
    assert any("neither in the frozen checkout nor under" in line for line in found())
    monkeypatch.undo()
    # Parts that overlap, or an empty one.
    parts = root / "parts.json"
    was = parts.read_text()
    try:
        parts.write_text(json.dumps({**PARTS, "val": ["t1", "v2"]}))
        assert any("train and val share 1 items" in line for line in found())
        parts.write_text(json.dumps({**PARTS, "test": []}))
        assert any("empty part" in line for line in found())
    finally:
        parts.write_text(was)
    # The stored profile changed after the run froze it.
    stored = project / ".factory" / "profiles" / "clean-run-propose" / "1.json"
    was = stored.read_text()
    try:
        stored.write_text(was.replace('"epochs": 1', '"epochs": 2'))
        assert any("the propose profile is not the one the run froze" in line for line in found())
    finally:
        stored.write_text(was)
    # Claude Code memory kept for a folder of this run.
    home = tmp_path / "claude"
    memory = home / "projects" / (re.sub(r"[^a-zA-Z0-9]", "-", str(root)) + "-round-2-propose") / "memory"
    memory.mkdir(parents=True)
    env = {**driver.env(), "CLAUDE_CONFIG_DIR": str(home)}
    assert found(environ=env) == []
    (memory / "MEMORY.md").write_text("earlier")
    assert any("Claude Code holds a memory folder" in line for line in found(environ=env))


def test_the_check_reads_the_code(tmp_path, monkeypatch):
    def git(*args):
        return subprocess.run(["git", "-C", str(tmp_path), *args], capture_output=True, text=True,
                              check=True, env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull,
                                               "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
                                               "GIT_COMMITTER_NAME": "t",
                                               "GIT_COMMITTER_EMAIL": "t@example.com"}).stdout.strip()
    git("init", "-q")
    (tmp_path / "refactory" / "refactory_dsh").mkdir(parents=True)
    (tmp_path / "refactory" / "refactory_dsh" / "a.py").write_text("x = 1\n")
    git("add", "refactory")
    git("commit", "-q", "-m", "one")
    commit = git("rev-parse", "HEAD")
    monkeypatch.setattr(clean_run_check, "imported_from", lambda: tmp_path / "refactory" / "refactory_dsh")
    assert CODE_PROBLEMS(tmp_path, commit) == []
    assert any("not the frozen" in line for line in CODE_PROBLEMS(tmp_path, "0" * 40))
    (tmp_path / "notes.txt").write_text("not code")
    assert CODE_PROBLEMS(tmp_path, commit) == []
    (tmp_path / "refactory" / "sitecustomize.py").write_text("import os\n")
    assert any("1 untracked code file(s), e.g. refactory/sitecustomize.py" in line
               for line in CODE_PROBLEMS(tmp_path, commit))
    (tmp_path / "refactory" / "sitecustomize.py").unlink()
    (tmp_path / "refactory" / "refactory_dsh" / "a.py").write_text("x = 2\n")
    assert any("uncommitted changes" in line for line in CODE_PROBLEMS(tmp_path, commit))
    git("checkout", "-q", "--", ".")
    monkeypatch.setattr(clean_run_check, "imported_from", lambda: tmp_path.parent / "elsewhere")
    assert any("not from the frozen checkout" in line
               for line in CODE_PROBLEMS(tmp_path, commit))


def test_the_check_as_a_command(structure, capsys):
    root = structure["root"]
    settings = json.loads((root / clean_run.SETTINGS).read_text())
    args = ["--config", str(root / "round-1" / "propose" / "config.json"), "--root", str(root),
            "--project", str(root / "project"), "--original", "dry_pack/dry",
            "--checkout", settings["code"]["checkout"], "--commit", settings["code"]["commit"]]
    # In this shell's environment, not the search's: the homes are not the run's.
    assert clean_run_check.main(args) == 1
    out = capsys.readouterr().out
    assert "NOT CLEAN: REFACTORY_HOME" in out and out.strip().splitlines()[-1].startswith("VOID ")


def test_keep_rule():
    def scoring(*passed):
        return {f"v{n}": float(n in passed) for n in range(1, 9)}
    steady = [scoring(1, 2), scoring(1, 2), scoring(1, 2)]
    better = clean_run.gain([scoring(1, 2, 3, 4)] * 3, steady)
    assert (better["net_items"], better["noise_items"], better["above_noise"]) == (2.0, 0.0, True)
    assert better["higher"] == ["v3", "v4"] and better["lower"] == []
    # One item more on average, inside the noise of scorings that disagree.
    noisy = clean_run.gain([scoring(1, 2, 3), scoring(1, 2, 3, 4, 5), scoring(1)],
                           [scoring(1, 2), scoring(2, 6), scoring(1, 2)])
    assert noisy["net_items"] == 1.0 and noisy["noise_items"] > 1 / 1.5 and not noisy["above_noise"]
    assert not clean_run.gain(steady, steady)["above_noise"]
    # One scoring a side has no measured noise: never above it.
    once = clean_run.gain([scoring(1, 2, 3, 4)], [scoring(1)])
    assert once["net_items"] == 3.0 and once["noise_items"] is None and not once["above_noise"]
    # Only the items every scoring holds count.
    partial = clean_run.gain([{"v1": 1.0, "v2": 1.0}] * 2, [{"v1": 0.0}] * 2)
    assert partial["items"] == 1 and partial["net_items"] == 1.0
    worse = clean_run.gain(steady, [scoring(1, 2, 3)] * 3)
    assert clean_run.winner({"a": better, "b": noisy, "c": worse}) == "a"
    assert clean_run.winner({"b": noisy, "c": worse}) is None
    most = clean_run.gain([scoring(1, 2, 3, 4, 5)] * 3, steady)
    assert clean_run.winner({"a": better, "d": most}) == "d"


def test_tuned_results_in_memory(tmp_path):
    from refactory_dsh.optim import structure_memory as sm
    from refactory_dsh.optim.request.context import _structural_memory_lines

    entry = {"candidate": "c1", "edits": [{"op": "insert", "id": "look", "kind": "agent", "after": "prep"}],
             "added": [], "removed": [], "trial": {"outcome": "passed", "items": 1},
             "kept": "kept by the structure step", "per_item_effect": None}
    (plain,) = _structural_memory_lines([entry])
    assert "Status: passed the trial on 1 item(s)" in plain and "Tuned" not in plain
    assert sm.tuned_results(tmp_path) == {}
    (tmp_path / sm.ROUND_RESULT).write_text("not json")
    assert sm.tuned_results(tmp_path) == {}
    tuned = {"round": 2, "scores": [20.0, 21.0, 19.0], "start_scores": [20.0, 20.0, 22.0], "items": 38,
             "net_items": -0.667, "noise_items": 1.2, "bar": 1.5, "above_noise": False, "confirm": None,
             "kept": False, "val_higher": 4, "val_lower": 5, "train_compared": 40,
             "train_fixed": ["t3", "old7"], "train_broken": ["t9"],
             "checkers": {"look_check": {"proceed": 30, "reloop": 12}}}
    (tmp_path / sm.ROUND_RESULT).write_text(json.dumps({"round": 2, "changes": {"c1": tuned, "c2": 5}}))
    assert sm.tuned_results(tmp_path) == {"c1": tuned}
    (line,) = _structural_memory_lines([{**entry, "tuned": tuned}])
    assert line.endswith(
        "Untuned, in its own round: passed the trial on 1 item(s); kept by the structure step; "
        "not scored (trial run only). Tuned, round 2 (it and its start tuned the same way, each "
        "winner scored 3 times on the 38 val items): it passed 20, 21, 19; the start 20, 20, 22; "
        "net -0.667 items, noise 1.2 (above the keep rule's 1.5 x noise: no); not kept; val items "
        "higher 4, lower 5; on the 40 train items both tuned pipelines were scored on: fixed t3, "
        "old7; broken t9; step `look_check` answered: proceed 30, reloop 12.")
    won = {**tuned, "kept": True, "above_noise": True, "net_items": 5.0, "confirm": {
        "scores": [25.0, 26.0, 25.0], "start_scores": [20.0, 21.0, 20.0], "net_items": 5.0,
        "noise_items": 0.5, "above_noise": True}}
    text = sm.tuned_text(won)
    assert ("fresh scorings to confirm: it passed 25, 26, 25; the start 20, 21, 20; net 5 items, "
            "noise 0.5 (above the keep rule's 1.5 x noise: yes); kept as the next round's start") in text
    # An entry with a tuned result names items, with or without a per-item effect.
    assert sm.names_items([{**entry, "tuned": tuned}]) and not sm.names_items([entry])
    # An earlier run's train item that is no train item of this run is shown keyed.
    keyed = sm.key_val_items([{**entry, "run": "/r/round-1/propose", "tuned": tuned}],
                             lambda item: f"key-{item}", {"t3", "t9"})
    assert keyed[0]["tuned"]["train_fixed"] == ["t3", "key-old7"]
    assert keyed[0]["tuned"]["train_broken"] == ["t9"]
    assert sm.key_val_items([{**entry, "tuned": tuned}], str, None)[0]["tuned"] == tuned


def test_an_earlier_round_is_read_with_its_tuned_results(structure, tmp_path):
    from refactory_dsh.history import structural_history_from_paths
    from refactory_dsh.optim import session_memory

    propose = structure["root"] / "round-1" / "propose"
    kept = structure["report"]["rounds"][0]["kept"]
    entries = structural_history_from_paths([propose], every=True)
    tuned = {e["candidate"]: e.get("tuned") for e in entries if e.get("candidate")}
    assert tuned[kept]["kept"] and tuned[kept]["scores"] == [4.0] * 3
    assert sum(1 for value in tuned.values() if value) == 3
    # A run with no such file reads as before.
    bare = tmp_path / "bare"
    shutil.copytree(propose, bare)
    (bare / "round_result.json").unlink()
    assert not any("tuned" in e for e in structural_history_from_paths([bare], every=True))
    # What an earlier session submitted is said with it too.
    result = next(e for e in entries if e.get("candidate") == kept)
    lines = session_memory._session_lines(  # noqa: SLF001
        {"session": 1, "run": str(propose), "reopened": False, "parent": "p", "tries": [],
         "no_change": None, "submitted": result["edits"], "result": result, "notes": ""}, "earlier/earlier-1/1")
    (said,) = [line for line in lines if line.startswith("- it submitted")]
    assert "Untuned, in its own round:" in said and "Tuned, round 1" in said
    assert "kept as the next round's start" in said


def test_commands_run_as_refactory(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(SCRIPTS.parent)}
    assert "--runs-root" in clean_run.cli_runner(["optimize", "--help"], env, tmp_path)
    with pytest.raises(SystemExit, match=r"refactory optimize no-such/mode failed \(\d+\)"):
        clean_run.cli_runner(["optimize", "no-such/mode"], env, tmp_path)


def child_main() -> int:
    """One driver in its own process, with the scripted model (`test_two_runs_at_once`)."""
    with pytest.MonkeyPatch.context() as patch:
        patched(patch)
        return clean_run.main(sys.argv[1:], Harness())


def test_two_runs_at_once_share_nothing_writable(world, tmp_path):
    import tempfile

    # (A temp folder of its own with a short path: an op's process is reached through a
    # socket under it, and a socket's path has a length limit.)
    home, temp = tmp_path / "home", Path(tempfile.mkdtemp(prefix="cr-", dir="/tmp"))
    home.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("REFACTORY_")}
    env.update(HOME=str(home), TMPDIR=str(temp), XDG_CACHE_HOME=str(home / ".cache"),
               PYTHONPATH=os.pathsep.join([str(SCRIPTS.parent), str(Path(__file__).parent)]),
               PYTHONDONTWRITEBYTECODE="1")
    before = {str(p): p.read_bytes() for p in sorted(world.rglob("*")) if p.is_file()}
    roots = {"structure": tmp_path / "a" / "R", "tuning": tmp_path / "b" / "R"}
    children = {arm: subprocess.Popen(
        [sys.executable, "-c", "import sys, test_clean_run; sys.exit(test_clean_run.child_main())",
         *argv(root, world, arm, rounds=1)], env=env, cwd=tmp_path, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True) for arm, root in roots.items()}
    for arm, child in children.items():
        out, err = child.communicate(timeout=600)
        assert child.returncode == 0, (arm, err[-3000:])
    for root in roots.values():
        report = json.loads((root / clean_run.REPORT).read_text())
        assert report["done"] and not (root / clean_run.VOID).exists()
    # Nothing was written beside the two roots: not in the home, not in the temp folder,
    # not in the project the run was started from.
    assert [str(p) for p in home.rglob("*") if p.is_file()] == []
    left = [str(p) for p in temp.rglob("*") if p.is_file()]
    shutil.rmtree(temp)
    assert left == []
    assert {str(p): p.read_bytes() for p in sorted(world.rglob("*")) if p.is_file()} == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a", "b", "home"]
