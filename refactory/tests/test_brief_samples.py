"""The plan takes each input's sample from the brief, and the smoke runs on it.

c1_1129_2130: the brief named the sample repo and report, but the smoke only took
samples from `--sample`, so it refused ("required input knob 'target' is empty"),
the builder hardcoded the sample paths as knob defaults and stopped declaring
`target`, and the input guard never watched the folder the mode then git-initialised.
"""
from __future__ import annotations

import json
from pathlib import Path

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


def test_an_undeclared_knob_defaulting_to_an_existing_folder_is_guarded(tmp_path, monkeypatch):
    from refactory_dsh import empty_input

    monkeypatch.setattr(empty_input, "_temp_roots", lambda: ())  # tmp_path is under /tmp
    project = tmp_path / "proj"
    (project / ".factory" / "packages" / "p").mkdir(parents=True)
    person = tmp_path / "persons-repo"
    person.mkdir()
    (person / "money.py").write_text("x = 1\n")
    described = {"values": {
        "target": str(person),                                   # undeclared, existing
        "check": "python -m pytest",                             # a setting
        "pkg_file": str(project / ".factory" / "packages" / "p"),  # the package's own
        "here": str(project),                                    # the project itself
        "bug_report": str(person / "money.py"),                  # declared
    }}

    found = input_guard.resolve("p/m", project, described, declared=("bug_report",))

    assert {(i.name, i.path) for i in found} == {
        ("bug_report", (person / "money.py").resolve()),
        ("target", person.resolve()),
    }


def test_a_default_in_a_scratch_folder_is_not_guarded(tmp_path, monkeypatch):
    from refactory_dsh import empty_input

    scratch = tmp_path / "scratch"
    (scratch / "x").mkdir(parents=True)
    monkeypatch.setattr(empty_input, "_temp_roots", lambda: (scratch.resolve(),))
    found = input_guard.resolve("p/m", tmp_path / "proj",
                                {"values": {"out": str(scratch / "x")}})
    assert found == []


import pytest  # noqa: E402

from refactory_dsh import repo_change  # noqa: E402


@pytest.mark.parametrize("marker", ["===END===", "===END FILE===", "=== end ===", "===EOF==="])
def test_an_invented_end_marker_is_refused_not_written_into_the_file(marker):
    answer = f"===FILE: tests/test_bug.py===\ndef test_x():\n    assert 1\n{marker}\n"
    with pytest.raises(repo_change.AttemptRefused, match="no end marker"):
        repo_change._emitted(answer, edits=False)


@pytest.mark.parametrize("body", ["Title\n=====\n", "x = '===ENDING==='\n", "# ===END=== of section\n",
                                  "===ENDPOINT===\n"])
def test_text_that_merely_looks_similar_is_kept(body):
    files, _e, _d = repo_change._emitted(f"===FILE: README.md===\n{body}", edits=False)
    assert list(files.values()) == [body]
