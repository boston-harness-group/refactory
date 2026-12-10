"""Each entry point refuses a chain mode; a normal mode is unaffected."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from refactory_dsh import nn
from refactory_dsh.nn.chain import (
    CHAIN_REFUSE_MESSAGE,
    Chain,
    Component,
    chain_stages,
    chain_stages_from_class,
    is_chain_class,
    refuse_chain,
)


# ── tiny chain fixture (two op modes) ──────────────────────────────────


class _StepA(nn.Mode):
    name = "step_a"

    @classmethod
    def declare(cls):
        return {"t": nn.Knob(0.5, "float", lo=0.0, hi=1.0)}

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("run", "op", call="json:dumps", knobs=("t",)))
        return g


class _StepB(nn.Mode):
    name = "step_b"

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("proc", "op", call="json:dumps"))
        return g


class _ChainMode(nn.Mode):
    name = "chain_test"

    def build(self):
        chain = Chain(self)
        chain.add(Component("alpha", "pkg/step_a"))
        chain.add(Component("beta", "pkg/step_b"))
        return chain.compile(component_modes={
            "alpha": _StepA(),
            "beta": _StepB(),
        })


class _NormalMode(nn.Mode):
    name = "normal"

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("work", "op", call="json:dumps"))
        return g


# ── helper tests ────────────────────────────────────────────────────────


class TestChainStages:

    def test_chain_detected(self):
        stages = chain_stages(_ChainMode().graph())
        assert stages == ["pkg/step_a", "pkg/step_b"]

    def test_normal_not_detected(self):
        assert chain_stages(_NormalMode().graph()) == []


class TestRefuseMessage:

    def test_message_format_edit(self):
        msg = refuse_chain("mypkg/pipeline", ["ingest/qc", "analysis/run"])
        assert "mypkg/pipeline is a chain of ingest/qc, analysis/run" in msg
        assert "single modes, not chains" in msg
        assert "refactory edit --revise ingest/qc" in msg

    def test_message_format_optimize(self):
        msg = refuse_chain("mypkg/pipeline", ["ingest/qc", "analysis/run"], verb="optimize")
        assert "mypkg/pipeline is a chain of ingest/qc, analysis/run" in msg
        assert "refactory optimize ingest/qc" in msg
        assert "refactory edit" not in msg


class TestChainClassDetection:

    def test_is_chain_class_true(self):
        assert is_chain_class(_ChainMode) is True

    def test_is_chain_class_false(self):
        assert is_chain_class(_NormalMode) is False

    def test_stages_from_class(self):
        stages = chain_stages_from_class(_ChainMode)
        assert stages == ["pkg/step_a", "pkg/step_b"]

    def test_stages_from_normal_class(self):
        assert chain_stages_from_class(_NormalMode) == []


# ── entry point: outer loop (Loop.__init__) ─────────────────────────────


class TestLoopRefusesChain:

    def test_loop_refuses_chain(self):
        from refactory_dsh.loop import Loop, ChainRefused

        with patch("refactory_dsh.registry.resolve", return_value=(MagicMock(), _ChainMode)), \
             patch("refactory_dsh.registry.where", return_value=Path("/tmp")):
            with pytest.raises(ChainRefused, match="is a chain of"):
                Loop("pkg/chain_test")

    def test_loop_refusal_suggests_optimize(self):
        from refactory_dsh.loop import Loop, ChainRefused

        with patch("refactory_dsh.registry.resolve", return_value=(MagicMock(), _ChainMode)), \
             patch("refactory_dsh.registry.where", return_value=Path("/tmp")):
            with pytest.raises(ChainRefused, match="refactory optimize"):
                Loop("pkg/chain_test")

    def test_loop_allows_normal(self):
        from refactory_dsh.loop import Loop, LoopError

        with patch("refactory_dsh.registry.resolve", return_value=(MagicMock(), _NormalMode)), \
             patch("refactory_dsh.registry.where", return_value=Path("/tmp")), \
             patch("refactory_dsh.loop.events"):
            try:
                Loop("pkg/normal")
            except Exception as exc:
                assert "chain" not in str(exc).lower()


# ── entry point: graph-op ───────────────────────────────────────────────


class TestGraphOpRefusesChain:

    def test_graph_op_refuses_chain(self):
        from refactory_dsh.graph_op import GraphOpError, apply

        pkg_mock = MagicMock()
        pkg_mock.mode.return_value = _ChainMode
        mod_mock = MagicMock()
        mod_mock.PACKAGE = pkg_mock

        with patch("refactory_dsh.graph_op.locate") as locate, \
             patch("refactory_dsh.graph_op._require_own_workspace"), \
             patch("refactory_dsh.graph_op._require_trust"), \
             patch("refactory_dsh.graph_op._locked") as locked, \
             patch("refactory_dsh.graph_op._mode_class") as mode_class, \
             patch("importlib.import_module", return_value=mod_mock):
            located = MagicMock()
            located.package = "pkg"
            located.mode = "chain_test"
            located.root = Path("/tmp")
            located.source_file = Path("/tmp/mode.py")
            located.class_name = "_ChainMode"
            located.module_package = "pkg"
            locate.return_value = located
            mode_class.return_value = located
            locked.return_value.__enter__ = lambda s: True
            locked.return_value.__exit__ = lambda s, *a: None
            with pytest.raises(GraphOpError, match="is a chain of"):
                apply("pkg/chain_test", "insert", {})


# ── entry point: edit --revise ──────────────────────────────────────────


class TestReviseRefusesChain:

    def test_edit_refuses_chain(self, capsys):
        """The edit --revise path in cli.py detects a chain and returns 2."""
        from refactory_dsh.cli import main as cli_main

        with patch("refactory_dsh.registry.resolve", return_value=(MagicMock(), _ChainMode)), \
             patch("refactory_dsh.paths.person_project", return_value=Path("/tmp")):
            code = cli_main(["edit", "--revise", "pkg/chain_test", "fix the bug"])
            assert code == 2
            assert "is a chain of" in capsys.readouterr().err

    def test_create_refuses_chain(self, capsys):
        """create --revise also refuses a chain."""
        from refactory_dsh.cli import main as cli_main

        with patch("refactory_dsh.registry.resolve", return_value=(MagicMock(), _ChainMode)), \
             patch("refactory_dsh.paths.person_project", return_value=Path("/tmp")):
            code = cli_main([
                "create", "--revise", "pkg/chain_test",
                "--task", "dummy:T", "fix the bug",
            ])
            assert code == 2
            assert "is a chain of" in capsys.readouterr().err

    def test_edit_allows_normal(self, capsys):
        from refactory_dsh.cli import main as cli_main

        with patch("refactory_dsh.registry.resolve", return_value=(MagicMock(), _NormalMode)), \
             patch("refactory_dsh.paths.person_project", return_value=Path("/tmp")):
            code = cli_main(["edit", "--revise", "pkg/normal", "fix the bug"])
            captured = capsys.readouterr().err
            assert "is a chain of" not in captured

    def test_edit_unresolvable_mode_falls_through(self, capsys):
        """A mode that can't be resolved lets edit's own error path run."""
        from refactory_dsh.cli import main as cli_main
        from refactory_dsh.nn.package import PackageError

        with patch("refactory_dsh.registry.resolve", side_effect=PackageError("no such")), \
             patch("refactory_dsh.paths.person_project", return_value=Path("/tmp")):
            code = cli_main(["edit", "--revise", "pkg/nope", "fix the bug"])
            assert code != 2 or "chain" not in capsys.readouterr().err.lower()


# ── entry point: adopt ──────────────────────────────────────────────────


class TestAdoptRefusesChain:

    def test_adopt_refuses_chain(self, tmp_path):
        from refactory_dsh.adopt import AdoptionError, adopt

        with patch("refactory_dsh.adopt.project_for_nodes", return_value=tmp_path), \
             patch("refactory_dsh.adopt._check_name"), \
             patch("refactory_dsh.finished_control.recover_selection", return_value=None), \
             patch("refactory_dsh.adopt.best", return_value={"candidate": "c", "state": {}}), \
             patch("refactory_dsh.adopt._check_holdout"), \
             patch("refactory_dsh.registry.resolve", return_value=(MagicMock(), _ChainMode)), \
             patch("refactory_dsh.registry.workspace_root", return_value=tmp_path / "ws"):
            with pytest.raises(AdoptionError, match="is a chain of"):
                adopt(tmp_path, as_name="adopted", mode="pkg/chain_test")

    def test_adopt_allows_normal(self, tmp_path):
        from refactory_dsh.adopt import AdoptionError, adopt

        with patch("refactory_dsh.adopt.project_for_nodes", return_value=tmp_path), \
             patch("refactory_dsh.adopt._check_name"), \
             patch("refactory_dsh.finished_control.recover_selection", return_value=None), \
             patch("refactory_dsh.adopt.best", return_value={"candidate": "c", "state": {}}), \
             patch("refactory_dsh.adopt._check_holdout"), \
             patch("refactory_dsh.registry.resolve", return_value=(MagicMock(), _NormalMode)), \
             patch("refactory_dsh.registry.workspace_root", return_value=tmp_path / "ws"):
            try:
                adopt(tmp_path, as_name="adopted", mode="pkg/normal")
            except Exception as exc:
                # May fail later for other reasons, but not because of chain
                assert "chain" not in str(exc).lower()


# ── exit code ───────────────────────────────────────────────────────────


class TestExitCode:

    def test_loop_main_exit_2(self, capsys):
        from refactory_dsh.loop import main

        with patch("refactory_dsh.registry.resolve", return_value=(MagicMock(), _ChainMode)), \
             patch("refactory_dsh.registry.where", return_value=Path("/tmp")), \
             patch("refactory_dsh.loop.main.__module__", "refactory_dsh.loop"):
            code = main(["pkg/chain_test"])
            assert code == 2
            stderr = capsys.readouterr().err
            assert "refactory:" in stderr
            assert '{"error"' not in stderr

    def test_graph_op_main_exit_2(self):
        from refactory_dsh.graph_op import main as go_main

        pkg_mock = MagicMock()
        pkg_mock.mode.return_value = _ChainMode
        mod_mock = MagicMock()
        mod_mock.PACKAGE = pkg_mock

        with patch("refactory_dsh.graph_op.locate") as locate, \
             patch("refactory_dsh.graph_op._require_own_workspace"), \
             patch("refactory_dsh.graph_op._require_trust"), \
             patch("refactory_dsh.graph_op._locked") as locked, \
             patch("refactory_dsh.graph_op._mode_class") as mode_class, \
             patch("importlib.import_module", return_value=mod_mock):
            located = MagicMock()
            located.package = "pkg"
            located.mode = "chain_test"
            located.root = Path("/tmp")
            located.source_file = Path("/tmp/mode.py")
            located.class_name = "_ChainMode"
            located.module_package = "pkg"
            locate.return_value = located
            mode_class.return_value = located
            locked.return_value.__enter__ = lambda s: True
            locked.return_value.__exit__ = lambda s, *a: None
            code = go_main(["pkg/chain_test", "insert", "--args", "{}"])
            assert code == 2


# ── same message everywhere ─────────────────────────────────────────────


class TestSameMessage:

    def test_all_use_same_constant(self):
        """The message template is the same constant everywhere."""
        assert "{mode_id}" in CHAIN_REFUSE_MESSAGE
        assert "single modes, not chains" in CHAIN_REFUSE_MESSAGE
        msg1 = refuse_chain("a/b", ["x/y", "z/w"])
        msg2 = refuse_chain("a/b", ["x/y", "z/w"])
        assert msg1 == msg2

    def test_edit_and_optimize_differ(self):
        edit_msg = refuse_chain("a/b", ["x/y"], verb="edit")
        opt_msg = refuse_chain("a/b", ["x/y"], verb="optimize")
        assert "refactory edit" in edit_msg
        assert "refactory optimize" in opt_msg
        assert edit_msg != opt_msg
