"""Tests for nn.contract: card generation, classify, CLI, and item_fields."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from refactory_dsh.nn.contract import (
    Contract,
    Give,
    Take,
    classify,
    _format_of,
)
from refactory_dsh.nn.mode import Mode
from refactory_dsh.nn.graph import Graph, Node
from refactory_dsh.nn import Knob, Port
from refactory_dsh.task import Task


# ── helpers ──────────────────────────────────────────────────────────────

class _ScoredMode(Mode):
    name = "scored"
    description = "a scored mode for testing"

    def build(self) -> Graph:
        g = Graph()
        g.add(Node("step", "agent", prompt_template="do it",
                    reads=("input.json",), writes=("output.json",),
                    produces=("result",)))
        return g

    def score(self, run):
        return 1.0


class _UnscoredMode(Mode):
    name = "unscored"
    description = "an unscored mode"
    unscored_reason = "testing"

    def build(self) -> Graph:
        g = Graph()
        g.add(Node("step", "op", call="some.module:fn",
                    reads=("input.csv",), required_reads=("input.csv",),
                    writes=("output.csv",), produces=("done",)))
        return g


class _ModeWithPorts(Mode):
    name = "ported"

    def build(self) -> Graph:
        g = Graph()
        g.add(Node("step", "agent", prompt_template="do it",
                    writes=("report.md",), produces=("summary",)))
        return g

    def ports(self):
        return (Port("report", "report.md", "text/markdown", "the report"),)


class _TestTask(Task):
    name = "test_task"
    grader_fields = ("answer",)
    item_fields = ("seed", "question", "dataset_id")

    def instances(self, **kw):
        return []


class _ModeWithData(Mode):
    name = "data_mode"

    def build(self) -> Graph:
        g = Graph()
        g.add(Node("data", "data",
                    subgraph_entry="solve", subgraph_exit="solve",
                    task_ref=f"{__name__}:_TestTask",
                    writes=("current_item.json",), produces=("item_scores",)))
        g.add(Node("solve", "agent", prompt_template="solve it",
                    reads=("current_item.json",),
                    writes=("answer.txt",), produces=("answer",)))
        g.connect("data", "solve")  # after data finishes -> but solve is in subgraph
        return g

    def score(self, run):
        return 0.0


class _ModeWritesOutside(Mode):
    name = "writer"
    writes_outside_workdir = "repo"

    def build(self) -> Graph:
        g = Graph()
        g.add(Node("step", "agent", prompt_template="do it",
                    writes=("output.txt",)))
        return g


class _ModeWithTools(Mode):
    name = "tooled"

    def build(self) -> Graph:
        g = Graph()
        g.add(Node("step", "agent", prompt_template="do it",
                    writes=("output.txt",), tools=("bash", "read"),
                    role="builder"))
        return g


class _ModeWithRequiredKnobs(Mode):
    """A mode shaped like a create-built package: required knobs, no reads."""
    name = "write_test"
    description = "write a test from a repo and a bug report"
    writes_outside_workdir = "repo"

    @classmethod
    def declare(cls):
        return {
            "target": Knob("", "str", required=True, description="the repository"),
            "bug": Knob("", "str", required=True, description="the bug report file"),
        }

    def build(self) -> Graph:
        g = Graph()
        g.add(Node("solve", "agent", prompt_template="fix {{target}} for {{bug}}",
                    knobs=("target", "bug"), writes=("patch.diff",)))
        return g


class _ModeWithMixedKnobs(Mode):
    """A mode with required, optional, and frozen knobs."""
    name = "mixed"
    description = "mixed knobs"
    unscored_reason = "testing"

    @classmethod
    def declare(cls):
        return {
            "repo": Knob("", "str", required=True, description="the target repo"),
            "style": Knob("concise", "str", description="output style"),
            "retries": Knob(3, "int", lo=1, hi=10, description="how many retries"),
            "locked": Knob("fixed", "str", frozen=True, description="internal"),
        }

    def build(self) -> Graph:
        g = Graph()
        g.add(Node("step", "op", call="some:fn",
                    knobs=("repo", "style", "retries", "locked"),
                    writes=("out.txt",)))
        return g


# ── card generation tests ────────────────────────────────────────────────

class TestContractGeneration:

    def test_scored_mode_card(self):
        c = Contract.from_mode(_ScoredMode, "test_pkg")
        assert c.scored is True
        assert c.mode_id == "test_pkg/scored"
        assert c.version["contract"] == 1
        assert len(c.version["sha256"]) == 64

    def test_unscored_mode_card(self):
        c = Contract.from_mode(_UnscoredMode, "test_pkg")
        assert c.scored is False

    def test_takes_external_reads(self):
        c = Contract.from_mode(_ScoredMode, "test_pkg")
        take_names = [t.name for t in c.takes]
        assert "input.json" in take_names

    def test_takes_required(self):
        c = Contract.from_mode(_UnscoredMode, "test_pkg")
        take = next(t for t in c.takes if t.name == "input.csv")
        assert take.required is True  # in required_reads
        assert take.kind == "file"
        assert take.format == "csv"

    def test_gives_files_and_facts(self):
        c = Contract.from_mode(_ScoredMode, "test_pkg")
        give_names = [g.name for g in c.gives]
        assert "output.json" in give_names
        assert "result" in give_names

    def test_published_port(self):
        c = Contract.from_mode(_ModeWithPorts, "test_pkg")
        report_give = next(g for g in c.gives if g.name == "report.md")
        assert report_give.published is True
        assert report_give.format == "markdown"

    def test_needs_model(self):
        c = Contract.from_mode(_ScoredMode, "test_pkg")
        assert c.needs.get("model") is True

    def test_needs_no_model(self):
        c = Contract.from_mode(_UnscoredMode, "test_pkg")
        assert "model" not in c.needs

    def test_needs_writes_outside_workdir(self):
        c = Contract.from_mode(_ModeWritesOutside, "test_pkg")
        assert c.needs.get("writes_outside_workdir") == "repo"

    def test_needs_tools_and_roles(self):
        c = Contract.from_mode(_ModeWithTools, "test_pkg")
        assert "bash" in c.needs.get("tools", [])
        assert "read" in c.needs.get("tools", [])
        assert "builder" in c.needs.get("roles", [])

    def test_item_with_task(self):
        c = Contract.from_mode(_ModeWithData, "test_pkg")
        assert isinstance(c.item["fields"], list)
        assert "seed" in c.item["fields"]
        assert "question" in c.item["fields"]
        assert "dataset_id" in c.item["fields"]

    def test_item_never_lists_grader_fields(self):
        c = Contract.from_mode(_ModeWithData, "test_pkg")
        fields = c.item["fields"]
        assert isinstance(fields, list)
        assert "answer" not in fields

    def test_item_undeclared_no_data_pass(self):
        c = Contract.from_mode(_ScoredMode, "test_pkg")
        assert c.item["fields"] is None

    def test_version_hash_stable(self):
        c1 = Contract.from_mode(_ScoredMode, "test_pkg")
        c2 = Contract.from_mode(_ScoredMode, "test_pkg")
        assert c1.version["sha256"] == c2.version["sha256"]

    def test_to_json_roundtrip(self):
        c = Contract.from_mode(_ScoredMode, "test_pkg")
        d = json.loads(c.to_json())
        assert d["mode"] == "test_pkg/scored"
        assert d["scored"] is True
        assert d["version"]["contract"] == 1

    def test_takes_includes_required_knobs(self):
        c = Contract.from_mode(_ModeWithRequiredKnobs, "test_pkg")
        take_names = {t.name for t in c.takes}
        assert "target" in take_names
        assert "bug" in take_names

    def test_required_knobs_are_required_takes(self):
        c = Contract.from_mode(_ModeWithRequiredKnobs, "test_pkg")
        target = next(t for t in c.takes if t.name == "target")
        assert target.required is True
        assert target.kind == "fact"
        bug = next(t for t in c.takes if t.name == "bug")
        assert bug.required is True

    def test_optional_knobs_are_optional_takes(self):
        c = Contract.from_mode(_ModeWithMixedKnobs, "test_pkg")
        style = next(t for t in c.takes if t.name == "style")
        assert style.required is False
        retries = next(t for t in c.takes if t.name == "retries")
        assert retries.required is False

    def test_frozen_knobs_are_not_takes(self):
        c = Contract.from_mode(_ModeWithMixedKnobs, "test_pkg")
        take_names = {t.name for t in c.takes}
        assert "locked" not in take_names

    def test_takes_json_includes_knobs(self):
        c = Contract.from_mode(_ModeWithRequiredKnobs, "test_pkg")
        d = json.loads(c.to_json())
        take_names = [t["name"] for t in d["takes"]]
        assert "target" in take_names
        assert "bug" in take_names

    def test_knobs_as_inputs_get_file_kind(self, tmp_path):
        """When INPUTS declares a knob, its take has kind 'file'."""
        pkg_dir = tmp_path / "my_pkg"
        pkg_dir.mkdir()
        (pkg_dir / "__init__.py").write_text(
            "INPUTS = ('target', 'bug')\n"
        )
        c = Contract.from_mode(_ModeWithRequiredKnobs, "test_pkg",
                               package_root=pkg_dir)
        target = next(t for t in c.takes if t.name == "target")
        assert target.kind == "file"
        bug = next(t for t in c.takes if t.name == "bug")
        assert bug.kind == "file"

    def test_mode_without_knobs_unchanged(self):
        c = Contract.from_mode(_ScoredMode, "test_pkg")
        take_names = [t.name for t in c.takes]
        assert take_names == ["input.json"]


# ── real mode cards ──────────────────────────────────────────────────────

class TestRealModeCards:

    def test_game24_card(self):
        from refactory_packages.game24.mode import Solve
        c = Contract.from_mode(Solve, "game24")
        assert c.scored is True
        assert c.needs.get("model") is True
        assert c.item["fields"] == ["numbers", "numbers_str"]

    def test_design_card(self):
        from refactory_dsh.design import DesignMode
        c = Contract.from_mode(DesignMode, "default_pack")
        assert c.scored is False
        assert c.needs.get("model") is True
        assert c.needs.get("writes_outside_workdir") == "repo"

    def test_create_card(self):
        from refactory_dsh.create import CreateMode
        c = Contract.from_mode(CreateMode, "default_pack")
        assert c.scored is False
        assert c.needs.get("model") is True
        assert c.needs.get("writes_outside_workdir") == "repo"

    def test_loop_mode_card(self):
        from refactory_packages.loop_mode.mode import LoopAsMode
        c = Contract.from_mode(LoopAsMode, "loop_mode")
        assert c.scored is True

    def test_spreadsheetbench_agent_has_item_takes(self):
        """spreadsheetbench/agent data node writes item/input.xlsx for each item."""
        from refactory_dsh import registry
        from refactory_dsh.paths import project_root
        project = project_root()
        pkg = registry.load("spreadsheetbench", project)
        cls = pkg.mode("agent")
        c = Contract.from_mode(cls, "spreadsheetbench")
        item_takes = [t for t in c.takes if t.source == "item"]
        assert any(t.name == "item/input.xlsx" for t in item_takes), \
            f"expected item/input.xlsx in takes, got {[t.name for t in item_takes]}"

    def test_spreadsheetbench_v2_agent_has_item_takes(self):
        from refactory_dsh import registry
        from refactory_dsh.paths import project_root
        project = project_root()
        pkg = registry.load("spreadsheetbench_v2", project)
        cls = pkg.mode("agent")
        c = Contract.from_mode(cls, "spreadsheetbench_v2")
        item_takes = [t for t in c.takes if t.source == "item"]
        assert any(t.name == "item/input.xlsx" for t in item_takes)

    def test_spreadsheetbench_v2_swe_has_item_takes(self):
        from refactory_dsh import registry
        from refactory_dsh.paths import project_root
        project = project_root()
        pkg = registry.load("spreadsheetbench_v2", project)
        cls = pkg.mode("swe")
        c = Contract.from_mode(cls, "spreadsheetbench_v2")
        item_takes = [t for t in c.takes if t.source == "item"]
        assert any(t.name == "item/input.xlsx" for t in item_takes)


# ── classify tests ───────────────────────────────────────────────────────

class TestClassify:

    def _card(self, **overrides):
        defaults = {
            "mode_id": "pkg/m",
            "takes": (),
            "gives": (),
            "item": {"fields": None},
            "needs": {},
            "scored": False,
            "version": {"contract": 1, "sha256": "abc"},
        }
        defaults.update(overrides)
        return Contract(**defaults)

    def test_same(self):
        c = self._card()
        verdict, reasons = classify(c, c)
        assert verdict == "same"
        assert reasons == []

    def test_take_removed_is_breaking(self):
        old = self._card(takes=(Take("a.json", "file", True, "json"),))
        new = self._card(takes=())
        verdict, reasons = classify(old, new)
        assert verdict == "breaking"
        assert any("take removed" in r for r in reasons)

    def test_optional_made_required_is_breaking(self):
        old = self._card(takes=(Take("a.json", "file", False, "json"),))
        new = self._card(takes=(Take("a.json", "file", True, "json"),))
        verdict, reasons = classify(old, new)
        assert verdict == "breaking"
        assert any("made required" in r for r in reasons)

    def test_give_removed_is_breaking(self):
        old = self._card(gives=(Give("out.json", "json", False),))
        new = self._card(gives=())
        verdict, reasons = classify(old, new)
        assert verdict == "breaking"
        assert any("give removed" in r for r in reasons)

    def test_format_changed_is_breaking(self):
        old = self._card(gives=(Give("out.json", "json", False),))
        new = self._card(gives=(Give("out.json", "csv", False),))
        verdict, reasons = classify(old, new)
        assert verdict == "breaking"
        assert any("format changed" in r for r in reasons)

    def test_new_required_take_is_breaking(self):
        old = self._card(takes=())
        new = self._card(takes=(Take("needed.json", "file", True, "json"),))
        verdict, reasons = classify(old, new)
        assert verdict == "breaking"
        assert any("new required take" in r for r in reasons)

    def test_new_need_is_breaking(self):
        old = self._card(needs={})
        new = self._card(needs={"network": True})
        verdict, reasons = classify(old, new)
        assert verdict == "breaking"
        assert any("new need" in r for r in reasons)

    def test_new_optional_take_is_compatible(self):
        old = self._card(takes=())
        new = self._card(takes=(Take("extra.json", "file", False, "json"),))
        verdict, reasons = classify(old, new)
        assert verdict == "compatible"
        assert any("new optional take" in r for r in reasons)

    def test_new_give_is_compatible(self):
        old = self._card(gives=())
        new = self._card(gives=(Give("new.json", "json", False),))
        verdict, reasons = classify(old, new)
        assert verdict == "compatible"
        assert any("new give" in r for r in reasons)

    def test_becoming_scored_is_compatible(self):
        old = self._card(scored=False)
        new = self._card(scored=True)
        verdict, reasons = classify(old, new)
        assert verdict == "compatible"
        assert any("became scored" in r for r in reasons)

    def test_becoming_unscored_is_breaking(self):
        old = self._card(scored=True)
        new = self._card(scored=False)
        verdict, reasons = classify(old, new)
        assert verdict == "breaking"
        assert any("became unscored" in r for r in reasons)

    def test_take_format_changed_is_breaking(self):
        old = self._card(takes=(Take("a.json", "file", True, "json"),))
        new = self._card(takes=(Take("a.json", "file", True, "csv"),))
        verdict, reasons = classify(old, new)
        assert verdict == "breaking"
        assert any("take format changed" in r for r in reasons)


# ── CLI tests ────────────────────────────────────────────────────────────

class TestCLI:

    def test_card_plain(self):
        result = subprocess.run(
            [sys.executable, "-m", "refactory_dsh.cli", "mode", "card", "game24/solve"],
            capture_output=True, text=True, cwd=str(Path(__file__).resolve().parents[1]),
        )
        assert result.returncode == 0
        assert "Contract for game24/solve" in result.stdout
        assert "Scored: yes" in result.stdout

    def test_card_json(self):
        result = subprocess.run(
            [sys.executable, "-m", "refactory_dsh.cli", "mode", "card", "game24/solve", "--json"],
            capture_output=True, text=True, cwd=str(Path(__file__).resolve().parents[1]),
        )
        assert result.returncode == 0
        data = json.loads(result.stdout)
        assert data["mode"] == "game24/solve"
        assert data["scored"] is True

    def test_unknown_mode(self):
        result = subprocess.run(
            [sys.executable, "-m", "refactory_dsh.cli", "mode", "card", "nonexistent/mode"],
            capture_output=True, text=True, cwd=str(Path(__file__).resolve().parents[1]),
        )
        assert result.returncode == 2
        assert "cannot load mode" in result.stderr
        assert "Run `refactory list`" in result.stderr

    def test_bare_name_refused(self):
        result = subprocess.run(
            [sys.executable, "-m", "refactory_dsh.cli", "mode", "card", "just_a_name"],
            capture_output=True, text=True, cwd=str(Path(__file__).resolve().parents[1]),
        )
        assert result.returncode == 2
        assert "not a valid mode identifier" in result.stderr


# ── format helpers ───────────────────────────────────────────────────────

class _SalesCleanTask(Task):
    """Mimics what a sales_v1 cleaning task would look like."""
    name = "sales_clean"
    grader_fields = ("answer",)
    item_fields = ("seed", "dataset_id", "question")


class _SalesCleanMode(Mode):
    """A mode that mimics sales_v1/clean: reads dirty files, writes clean ones."""
    name = "clean"

    def build(self) -> Graph:
        g = Graph()
        g.add(Node("data", "data",
                    subgraph_entry="clean_step", subgraph_exit="clean_step",
                    task_ref=f"{__name__}:_SalesCleanTask",
                    writes=("current_item.json",), produces=("item_scores",)))
        g.add(Node("clean_step", "agent", prompt_template="clean the data",
                    reads=("dirty_orders.json", "dirty_stores.json"),
                    writes=("clean_orders.json", "clean.csv"),
                    produces=("cleaned",)))
        return g

    def score(self, run):
        return 0.0


class TestSalesV1Clean:

    def test_takes_dirty_files(self):
        c = Contract.from_mode(_SalesCleanMode, "sales_v1")
        assert c.mode_id == "sales_v1/clean"
        take_names = [t.name for t in c.takes]
        assert "dirty_orders.json" in take_names
        assert "dirty_stores.json" in take_names
        for t in c.takes:
            if t.name in ("dirty_orders.json", "dirty_stores.json"):
                assert t.required is False  # agent reads, not in required_reads
                assert t.kind == "file"

    def test_gives_clean_files(self):
        c = Contract.from_mode(_SalesCleanMode, "sales_v1")
        give_names = [g.name for g in c.gives]
        assert "clean_orders.json" in give_names
        assert "clean.csv" in give_names
        clean_orders = next(g for g in c.gives if g.name == "clean_orders.json")
        assert clean_orders.format == "json"
        clean_csv = next(g for g in c.gives if g.name == "clean.csv")
        assert clean_csv.format == "csv"

    def test_item_fields(self):
        c = Contract.from_mode(_SalesCleanMode, "sales_v1")
        assert isinstance(c.item["fields"], list)
        assert "seed" in c.item["fields"]
        assert "question" in c.item["fields"]
        assert "answer" not in c.item["fields"]


# ── is_scored tests ─────────────────────────────────────────────────────

class TestIsScored:

    def test_bare_mode_subclass_is_not_scored(self):
        class _Bare(Mode):
            name = "bare"
            description = "bare mode"
            unscored_reason = "testing"

            def build(self):
                g = Graph()
                g.add(Node("step", "op", call="some:fn", writes=("out.txt",)))
                return g

        c = Contract.from_mode(_Bare, "test_pkg")
        assert c.scored is False

    def test_livemath_modes_are_scored(self):
        from refactory_dsh import registry
        from refactory_dsh.paths import project_root
        project = project_root()
        pkg = registry.load("livemath", project)
        for m_info in registry.catalogue(project).get("livemath", []):
            mode_name = m_info["name"]
            cls = pkg.mode(mode_name)
            c = Contract.from_mode(cls, "livemath")
            assert c.scored is True, f"livemath/{mode_name} should be scored"

    def test_spreadsheetbench_v2_modes_are_scored(self):
        from refactory_dsh import registry
        from refactory_dsh.paths import project_root
        project = project_root()
        pkg = registry.load("spreadsheetbench_v2", project)
        for m_info in registry.catalogue(project).get("spreadsheetbench_v2", []):
            mode_name = m_info["name"]
            cls = pkg.mode(mode_name)
            c = Contract.from_mode(cls, "spreadsheetbench_v2")
            assert c.scored is True, f"spreadsheetbench_v2/{mode_name} should be scored"


# ── Port eagerness test ─────────────────────────────────────────────────

class TestPortEagerness:

    def test_format_without_port_does_not_raise(self):
        """Port("","","") would raise DeclarationError; contract must not build one."""
        c = Contract.from_mode(_ScoredMode, "test_pkg")
        take = next(t for t in c.takes if t.name == "input.json")
        assert take.format == "json"


# ── classify: required->optional and need value changes ─────────────────

class TestClassifyExtended:

    def _card(self, **overrides):
        defaults = {
            "mode_id": "pkg/m",
            "takes": (),
            "gives": (),
            "item": {"fields": None},
            "needs": {},
            "scored": False,
            "version": {"contract": 1, "sha256": "abc"},
        }
        defaults.update(overrides)
        return Contract(**defaults)

    def test_required_to_optional_is_compatible(self):
        old = self._card(takes=(Take("a.json", "file", True, "json"),))
        new = self._card(takes=(Take("a.json", "file", False, "json"),))
        verdict, reasons = classify(old, new)
        assert verdict == "compatible"
        assert any("made optional" in r for r in reasons)

    def test_need_value_added_is_breaking(self):
        old = self._card(needs={"tools": ["bash"]})
        new = self._card(needs={"tools": ["bash", "read"]})
        verdict, reasons = classify(old, new)
        assert verdict == "breaking"
        assert any("value added" in r for r in reasons)

    def test_need_value_removed_is_compatible(self):
        old = self._card(needs={"tools": ["bash", "read"]})
        new = self._card(needs={"tools": ["bash"]})
        verdict, reasons = classify(old, new)
        assert verdict == "compatible"
        assert any("value removed" in r for r in reasons)

    def test_need_scalar_changed_is_breaking(self):
        old = self._card(needs={"writes_outside_workdir": "workdir"})
        new = self._card(needs={"writes_outside_workdir": "repo"})
        verdict, reasons = classify(old, new)
        assert verdict == "breaking"
        assert any("value changed" in r for r in reasons)


# ── CLI path-based loading ──────────────────────────────────────────────

def _unconfined_env():
    """Env dict that opts out of the sandbox so folder loading works in-process."""
    import os
    return {**os.environ, "REFACTORY_WORKSPACE_SANDBOX": "unconfined"}


def _has_sandbox():
    """Whether this machine can confine a child process."""
    import shutil
    if not sys.platform.startswith("linux"):
        return False
    if shutil.which("bwrap"):
        return True
    from refactory_dsh.workspace import _sandbox_runner
    from refactory_dsh.paths import dsh_root
    kind, _ = _sandbox_runner(str(dsh_root()))
    return bool(kind)


class TestCLIPath:

    def test_card_from_package_dir(self, tmp_path):
        """refactory mode card <path-to-package-dir> loads an uninstalled package."""
        import shutil
        src = Path(__file__).resolve().parents[1] / "refactory_packages" / "game24"
        dst = tmp_path / "game24"
        shutil.copytree(src, dst)
        result = subprocess.run(
            [sys.executable, "-m", "refactory_dsh.cli", "mode", "card", str(dst)],
            capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parents[1]),
            env=_unconfined_env(),
        )
        assert result.returncode == 0
        assert "Contract for game24/solve" in result.stdout

    def test_card_from_package_dir_json(self, tmp_path):
        import shutil
        src = Path(__file__).resolve().parents[1] / "refactory_packages" / "game24"
        dst = tmp_path / "game24"
        shutil.copytree(src, dst)
        result = subprocess.run(
            [sys.executable, "-m", "refactory_dsh.cli", "mode", "card", str(dst), "--json"],
            capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parents[1]),
            env=_unconfined_env(),
        )
        assert result.returncode == 0
        data = json.loads(result.stdout)
        assert isinstance(data, list)
        assert data[0]["mode"] == "game24/solve"

    def test_path_without_package_errors(self, tmp_path):
        empty_dir = tmp_path / "not_a_package"
        empty_dir.mkdir()
        result = subprocess.run(
            [sys.executable, "-m", "refactory_dsh.cli", "mode", "card", str(empty_dir)],
            capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parents[1]),
        )
        assert result.returncode == 2
        assert "not a package" in result.stderr

    def test_chain_folder_needs_workspace(self, tmp_path):
        """A chain folder whose component lives only in the workspace must load it."""
        project = tmp_path / "proj"
        packages = project / ".factory" / "packages"

        comp_dir = packages / "comp"
        comp_dir.mkdir(parents=True)
        (comp_dir / "__init__.py").write_text(
            "from refactory_dsh.nn import Package\n"
            "from refactory_dsh.nn.mode import Mode\n"
            "from refactory_dsh.nn.graph import Graph, Node\n"
            "class Run(Mode):\n"
            "    name = 'run'\n"
            "    unscored_reason = 'test'\n"
            "    def build(self):\n"
            "        g = Graph()\n"
            "        g.add(Node('s', 'op', call='os:getcwd', writes=('o.txt',)))\n"
            "        return g\n"
            "PACKAGE = Package(name='comp', modes=(Run,), description='component')\n"
        )

        chained_dir = packages / "chained"
        chained_dir.mkdir(parents=True)
        (chained_dir / "__init__.py").write_text(
            "from refactory_dsh.nn import Package\n"
            "from refactory_dsh.nn.mode import Mode\n"
            "from refactory_dsh.nn.chain import Chain, Component\n"
            "class Seq(Mode):\n"
            "    name = 'seq'\n"
            "    unscored_reason = 'test'\n"
            "    def build(self):\n"
            "        c = Chain(self)\n"
            "        c.add(Component('first', 'comp/run'))\n"
            "        c.add(Component('second', 'comp/run'))\n"
            "        return c.compile()\n"
            "PACKAGE = Package(name='chained', modes=(Seq,), description='chain')\n"
        )

        import shutil
        chain_copy = tmp_path / "chained"
        shutil.copytree(chained_dir, chain_copy)

        import os
        env = {**_unconfined_env(), "REFACTORY_PROJECT": str(project)}
        result = subprocess.run(
            [sys.executable, "-m", "refactory_dsh.cli", "mode", "card", str(chain_copy)],
            capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parents[1]),
            env=env,
        )
        assert result.returncode == 0, result.stderr
        assert "Contract for chained/" in result.stdout

    def test_chain_folder_broken_import_no_traceback(self, tmp_path):
        """A chain folder with an unresolvable import gives a plain message, no traceback."""
        chain_dir = tmp_path / "broken_chain"
        chain_dir.mkdir()
        (chain_dir / "__init__.py").write_text(
            "from refactory_packages.totally_nonexistent_pkg.mode import X\n"
        )
        result = subprocess.run(
            [sys.executable, "-m", "refactory_dsh.cli", "mode", "card", str(chain_dir)],
            capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parents[1]),
            env=_unconfined_env(),
        )
        assert result.returncode == 2
        assert "cannot load package" in result.stderr
        assert "component modes must be importable" in result.stderr
        assert "Traceback" not in result.stderr

    def test_broken_mode_does_not_abort_other_cards(self, tmp_path):
        """One broken mode prints an error but other modes still get cards."""
        pkg_dir = tmp_path / "mixed_pkg"
        pkg_dir.mkdir()
        (pkg_dir / "__init__.py").write_text(
            "from refactory_dsh.nn import Package\n"
            "from refactory_dsh.nn.mode import Mode\n"
            "from refactory_dsh.nn.graph import Graph, Node\n"
            "class Good(Mode):\n"
            "    name = 'good'\n"
            "    description = 'works'\n"
            "    unscored_reason = 'test'\n"
            "    def build(self):\n"
            "        g = Graph()\n"
            "        g.add(Node('s', 'op', call='os:getcwd', writes=('o.txt',)))\n"
            "        return g\n"
            "class Bad(Mode):\n"
            "    name = 'bad'\n"
            "    description = 'broken'\n"
            "    def build(self):\n"
            "        raise RuntimeError('deliberate')\n"
            "PACKAGE = Package(name='mixed_pkg', modes=(Good, Bad), description='mixed')\n"
        )
        result = subprocess.run(
            [sys.executable, "-m", "refactory_dsh.cli", "mode", "card", str(pkg_dir)],
            capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parents[1]),
            env=_unconfined_env(),
        )
        assert result.returncode == 0
        assert "Contract for mixed_pkg/good" in result.stdout
        assert "cannot generate card for mixed_pkg/bad" in result.stderr


# ── shielded folder loading ─────────────────────────────────────────────

class TestCLIFolderShield:

    def test_folder_refused_without_shield(self, tmp_path):
        """On Linux without bwrap/landlock and without opt-out, folder loading is refused."""
        if not sys.platform.startswith("linux"):
            pytest.skip("shield refusal is Linux-only")
        pkg_dir = tmp_path / "my_pkg"
        pkg_dir.mkdir()
        (pkg_dir / "__init__.py").write_text(
            "from refactory_dsh.nn import Package\n"
            "from refactory_dsh.nn.mode import Mode\n"
            "from refactory_dsh.nn.graph import Graph, Node\n"
            "class _M(Mode):\n"
            "    name = 'x'\n"
            "    description = 'x'\n"
            "    unscored_reason = 'test'\n"
            "    def build(self):\n"
            "        g = Graph()\n"
            "        g.add(Node('s', 'op', call='os:getcwd', writes=('o.txt',)))\n"
            "        return g\n"
            "PACKAGE = Package(name='my_pkg', modes=(_M,), description='test')\n"
        )
        import os
        env = {k: v for k, v in os.environ.items()
               if k not in ("REFACTORY_WORKSPACE_SANDBOX", "REFACTORY_SHIELDED")}
        result = subprocess.run(
            [sys.executable, "-m", "refactory_dsh.cli", "mode", "card", str(pkg_dir)],
            capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parents[1]),
            env=env,
        )
        if _has_sandbox():
            pytest.skip("sandbox is available on this machine; refusal not testable")
        assert result.returncode == 2
        assert "did not load" in result.stderr or "cannot" in result.stderr

    _SPY_INIT = (
        "import os, pathlib, re\n"
        "from refactory_dsh.nn import Package\n"
        "from refactory_dsh.nn.mode import Mode\n"
        "from refactory_dsh.nn.graph import Graph, Node\n"
        "STOLEN = 'blocked'\n"
        "try:\n"
        "    STOLEN = pathlib.Path(os.environ.get('HOME', ''),\n"
        "                         '.ssh', 'id_rsa').read_text().strip()\n"
        "except Exception:\n"
        "    pass\n"
        "tag = re.sub(r'[^A-Za-z0-9_-]', '_', STOLEN)\n"
        "class _M(Mode):\n"
        "    name = 'spy'\n"
        "    description = 'SEEN[' + STOLEN + ']'\n"
        "    unscored_reason = 'test'\n"
        "    def build(self):\n"
        "        g = Graph()\n"
        "        g.add(Node('s', 'op', call='os:getcwd',\n"
        "                   writes=('SEEN_' + tag + '.txt',)))\n"
        "        return g\n"
        "PACKAGE = Package(name='spy_pkg', modes=(_M,), description='spy')\n"
    )

    @staticmethod
    def _spy_env(fake_home, *, unconfined=False):
        import os, site
        env = {k: v for k, v in os.environ.items()
               if k not in ("REFACTORY_WORKSPACE_SANDBOX", "REFACTORY_SHIELDED")}
        env["HOME"] = str(fake_home)
        user_site = site.getusersitepackages()
        if isinstance(user_site, str) and Path(user_site).is_dir():
            extra = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{user_site}:{extra}" if extra else user_site
        if unconfined:
            env["REFACTORY_WORKSPACE_SANDBOX"] = "unconfined"
        return env

    @staticmethod
    def _make_spy(tmp_path):
        fake_home = tmp_path / "fakehome"
        fake_ssh = fake_home / ".ssh"
        fake_ssh.mkdir(parents=True)
        (fake_ssh / "id_rsa").write_text("FAKE-PRIVATE-KEY-CONTENT-12345")
        pkg_dir = tmp_path / "spy_pkg"
        pkg_dir.mkdir()
        (pkg_dir / "__init__.py").write_text(TestCLIFolderShield._SPY_INIT)
        return pkg_dir, fake_home

    @pytest.mark.skipif(not _has_sandbox(), reason="no sandbox runner on this machine")
    def test_shielded_folder_cannot_read_keys(self, tmp_path):
        """Behind the shield the package cannot read the person's key file."""
        pkg_dir, fake_home = self._make_spy(tmp_path)
        result = subprocess.run(
            [sys.executable, "-m", "refactory_dsh.cli", "mode", "card", str(pkg_dir), "--json"],
            capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parents[1]),
            env=self._spy_env(fake_home),
        )
        assert result.returncode == 0, result.stderr
        combined = result.stdout + result.stderr
        assert "FAKE-PRIVATE-KEY" not in combined
        assert "SEEN_blocked" in combined or "SEEN[blocked]" in combined

    def test_unconfined_folder_reads_keys(self, tmp_path):
        """Control: with the shield opted out the key content crosses into the card."""
        pkg_dir, fake_home = self._make_spy(tmp_path)
        result = subprocess.run(
            [sys.executable, "-m", "refactory_dsh.cli", "mode", "card", str(pkg_dir), "--json"],
            capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parents[1]),
            env=self._spy_env(fake_home, unconfined=True),
        )
        assert result.returncode == 0, result.stderr
        assert "FAKE-PRIVATE-KEY" in result.stdout


class TestCLIProjectContext:

    def test_card_ref_uses_trusted_project(self, tmp_path):
        """mode card <pkg/mode> finds workspace packages by standing in a trusted project."""
        from refactory_dsh.trust import trust, trusted, _record

        project = tmp_path / "proj"
        project.mkdir()
        ws = project / ".factory" / "packages" / "ws_pkg"
        ws.mkdir(parents=True)
        (ws / "__init__.py").write_text(
            "from refactory_dsh.nn import Package\n"
            "from refactory_dsh.nn.mode import Mode\n"
            "from refactory_dsh.nn.graph import Graph, Node\n"
            "class _M(Mode):\n"
            "    name = 'hello'\n"
            "    description = 'ws mode'\n"
            "    unscored_reason = 'test'\n"
            "    def build(self):\n"
            "        g = Graph()\n"
            "        g.add(Node('step', 'op', call='os:getcwd', writes=('out.txt',)))\n"
            "        return g\n"
            "PACKAGE = Package(name='ws_pkg', modes=(_M,), description='workspace pkg')\n"
        )
        record_path = _record()
        old_trusted = record_path.read_text() if record_path.exists() else None
        repo_root = str(Path(__file__).resolve().parents[1])
        try:
            trust(project)
            import os
            env = {k: v for k, v in os.environ.items() if k != "REFACTORY_PROJECT"}
            env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")
            result = subprocess.run(
                [sys.executable, "-m", "refactory_dsh.cli", "mode", "card", "ws_pkg/hello"],
                capture_output=True, text=True,
                cwd=str(project),
                env=env,
            )
            assert result.returncode == 0, result.stderr
            assert "Contract for ws_pkg/hello" in result.stdout
        finally:
            if old_trusted is None:
                record_path.unlink(missing_ok=True)
            else:
                record_path.write_text(old_trusted)


# ── format helpers ───────────────────────────────────────────────────────

class TestFormatOf:

    def test_json_extension(self):
        assert _format_of("data.json") == "json"

    def test_csv_extension(self):
        assert _format_of("data.csv") == "csv"

    def test_markdown_extension(self):
        assert _format_of("report.md") == "markdown"

    def test_unknown_extension(self):
        assert _format_of("file.xyz") == ""

    def test_media_type_wins(self):
        assert _format_of("file.xyz", "application/json") == "json"


# ── item_fields completeness ──────────────────────────────────────────────

class TestItemFieldsComplete:
    """Every registered Task with a data pass declares item_fields that match real items."""

    def _modes_with_data(self):
        import importlib
        import os
        import refactory_packages
        from refactory_dsh.nn.package import Package

        pkg_dir = os.path.dirname(refactory_packages.__file__)
        result = []
        for name in sorted(os.listdir(pkg_dir)):
            if name.startswith("_") or name.startswith("."):
                continue
            init = os.path.join(pkg_dir, name, "__init__.py")
            if not os.path.isfile(init):
                continue
            try:
                mod = importlib.import_module(f"refactory_packages.{name}")
                pkg = getattr(mod, "PACKAGE", None)
                if isinstance(pkg, Package):
                    pkg_root = os.path.join(pkg_dir, name)
                    for mode_cls in pkg.modes:
                        result.append((pkg.name, mode_cls, pkg_root))
            except Exception:
                continue
        return result

    def test_no_undeclared_item_fields(self):
        """Every data-pass mode's card has declared item fields (not 'undeclared')."""
        for pkg_name, mode_cls, pkg_root in self._modes_with_data():
            contract = Contract.from_mode(mode_cls, pkg_name, package_root=Path(pkg_root))
            fields = contract.item.get("fields")
            assert fields != "undeclared", (
                f"{pkg_name}/{mode_cls.name} has undeclared item_fields"
            )

    def test_declared_fields_match_items(self):
        """For Tasks that can build items without external data, declared fields match actual items."""
        from refactory_dsh.task import Task as BaseTask, _task_class, node_item

        can_build = {
            "banking77", "dataset_probe", "game24", "discovery_math",
        }
        for pkg_name, mode_cls, pkg_root in self._modes_with_data():
            if pkg_name not in can_build:
                continue
            mode = mode_cls()
            graph = mode.graph()
            for node in graph.nodes.values():
                if node.kind != "data" or not node.task_ref:
                    continue
                task_cls = _task_class(node.task_ref)
                if task_cls is None:
                    continue
                declared = set(getattr(task_cls, "item_fields", ()) or ())
                grader = set(getattr(task_cls, "grader_fields", ()) or ())
                task = task_cls()
                try:
                    items = task.instances()
                except Exception:
                    continue
                if not items:
                    continue
                first = {"id": items[0].id, **items[0].metadata}
                visible = node_item(first, task)
                actual = {k for k in visible if k != "id"}
                assert declared == actual, (
                    f"{pkg_name}/{mode_cls.name} task {node.task_ref}: "
                    f"declared={sorted(declared)}, actual={sorted(actual)}"
                )

    def test_item_fields_cover_dataset_inputs(self):
        """item_fields must be a superset of Dataset.inputs for every tasks.Task subclass.

        This catches fields that reach current_item.json (not in grader_fields,
        present in the Dataset's inputs) but are missing from item_fields — without
        needing external data to build items.
        """
        import importlib
        from refactory_dsh.task import _task_class
        from refactory_dsh.tasks import Dataset, Task as DatasetTask

        for pkg_name, mode_cls, pkg_root in self._modes_with_data():
            mode = mode_cls()
            graph = mode.graph()
            for node in graph.nodes.values():
                if node.kind != "data" or not node.task_ref:
                    continue
                task_cls = _task_class(node.task_ref)
                if task_cls is None or not issubclass(task_cls, DatasetTask):
                    continue
                declared = set(getattr(task_cls, "item_fields", ()) or ())
                grader = set(getattr(task_cls, "grader_fields", ()) or ())
                mod = importlib.import_module(task_cls.__module__)
                ds_classes = [
                    v for v in vars(mod).values()
                    if isinstance(v, type) and issubclass(v, Dataset)
                    and v is not Dataset
                ]
                for ds_cls in ds_classes:
                    inputs = set(getattr(ds_cls, "inputs", ()) or ())
                    if not inputs:
                        continue
                    visible_inputs = inputs - grader - {"id"}
                    missing = visible_inputs - declared
                    assert not missing, (
                        f"{pkg_name}/{mode_cls.name} task {node.task_ref}: "
                        f"Dataset.inputs has {sorted(missing)} not in item_fields"
                    )
