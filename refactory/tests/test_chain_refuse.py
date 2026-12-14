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
        assert '--revise ingest/qc' in msg
        assert "Pick the stage" in msg

    def test_message_format_optimize(self):
        msg = refuse_chain("mypkg/pipeline", ["ingest/qc", "analysis/run"], verb="optimize")
        assert "mypkg/pipeline is a chain of ingest/qc, analysis/run" in msg
        assert "refactory optimize ingest/qc" in msg
        assert "refactory edit" not in msg

    def test_edit_hint_parses_with_cli(self):
        """The edit hint in the refusal must not fail argparse."""
        import re
        import shlex
        msg = refuse_chain("pkg/chain", ["stage/a", "stage/b"])
        match = re.search(r'`(refactory edit .+?)`', msg)
        assert match, f"no edit hint found in: {msg}"
        hint = match.group(1)
        argv = shlex.split(hint)
        assert argv[0] == "refactory"
        from refactory_dsh.cli import build_parser
        parser = build_parser()
        args = parser.parse_args(argv[1:])
        assert args.verb == "edit"
        assert args.revise == "stage/a"
        assert args.what

    def test_optimize_hint_parses_with_cli(self):
        """The optimize hint must not fail argparse."""
        import re
        import shlex
        msg = refuse_chain("pkg/chain", ["stage/a"], verb="optimize")
        match = re.search(r'`(refactory optimize .+?)`', msg)
        assert match, f"no optimize hint found in: {msg}"
        hint = match.group(1)
        argv = shlex.split(hint)
        from refactory_dsh.cli import build_parser
        parser = build_parser()
        args = parser.parse_args(argv[1:])
        assert args.verb == "optimize"
        assert args.mode == "stage/a"


class TestChainClassDetection:

    def test_is_chain_class_true(self):
        _ChainMode()
        assert is_chain_class(_ChainMode) is True

    def test_is_chain_class_false(self):
        _NormalMode()
        assert is_chain_class(_NormalMode) is False

    def test_stages_from_class(self):
        _ChainMode()
        stages = chain_stages_from_class(_ChainMode)
        assert stages == ["pkg/step_a", "pkg/step_b"]

    def test_stages_from_normal_class(self):
        _NormalMode()
        assert chain_stages_from_class(_NormalMode) is None

    def test_marker_set_before_component_load(self):
        """Chain.compile() marks the class even if loading a component fails."""
        class _Broken(nn.Mode):
            name = "broken_chain"
            def build(self):
                chain = Chain(self)
                chain.add(Component("a", "nonexistent/pkg"))
                return chain.compile()
        with pytest.raises(Exception):
            _Broken()
        assert is_chain_class(_Broken)
        assert chain_stages_from_class(_Broken) == ["nonexistent/pkg"]

    def test_via_helper(self):
        """A chain built through a helper function is detected."""
        def _make(owner):
            c = Chain(owner)
            c.add(Component("a", "h/x"))
            c.add(Component("b", "h/y"))
            return c.compile(component_modes={"a": _StepA(), "b": _StepB()})
        class _Helper(nn.Mode):
            name = "helper"
            def build(self):
                return _make(self)
        _Helper()
        assert is_chain_class(_Helper)
        assert chain_stages_from_class(_Helper) == ["h/x", "h/y"]

    def test_inherited_chain(self):
        """A subclass inheriting build() from a chain is detected."""
        class _Base(nn.Mode):
            name = "base_chain"
            def build(self):
                c = Chain(self)
                c.add(Component("a", "i/x"))
                c.add(Component("b", "i/y"))
                return c.compile(component_modes={"a": _StepA(), "b": _StepB()})
        class _Sub(_Base):
            name = "sub_chain"
        _Sub()
        assert is_chain_class(_Sub)

    def test_aliased_chain(self):
        """Chain imported under an alias is detected."""
        from refactory_dsh.nn.chain import Chain as Pipeline
        class _Aliased(nn.Mode):
            name = "aliased"
            def build(self):
                c = Pipeline(self)
                c.add(Component("a", "a/x"))
                c.add(Component("b", "a/y"))
                return c.compile(component_modes={"a": _StepA(), "b": _StepB()})
        _Aliased()
        assert is_chain_class(_Aliased)

    def test_no_false_positive_on_similar_names(self):
        """A class with 'Chain' in an unrelated name is not detected."""
        class _NotAChain(nn.Mode):
            name = "not_chain"
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("run", "op", call="json:dumps"))
                return g
        _NotAChain()
        assert not is_chain_class(_NotAChain)

    def test_broken_subclass_of_chain_not_detected(self):
        """A subclass that overrides build() without Chain is not a chain,
        even if the parent is."""
        class _ChainBase(nn.Mode):
            name = "chain_base"
            def build(self):
                c = Chain(self)
                c.add(Component("a", "s/x"))
                return c.compile(component_modes={"a": _StepA()})
        _ChainBase()
        assert is_chain_class(_ChainBase)

        class _BrokenSub(_ChainBase):
            name = "broken_sub"
            def build(self):
                raise RuntimeError("broken")
        with pytest.raises(RuntimeError):
            _BrokenSub()
        assert not is_chain_class(_BrokenSub)
        assert chain_stages_from_class(_BrokenSub) is None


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

    def test_edit_unresolvable_mode_refuses_immediately(self, capsys):
        """A --revise mode that can't be resolved refuses before any run starts."""
        from refactory_dsh.cli import main as cli_main
        from refactory_dsh.nn.package import PackageError

        forward_mock = MagicMock(side_effect=AssertionError("run must not start"))
        with patch("refactory_dsh.registry.resolve", side_effect=PackageError("no such")), \
             patch("refactory_dsh.paths.person_project", return_value=Path("/tmp")), \
             patch("refactory_dsh.paths.untrusted_project", return_value=None), \
             patch("refactory_dsh.cli._forward", forward_mock):
            code = cli_main(["edit", "--revise", "pkg/nope", "fix the bug"])
            assert code == 2
            err = capsys.readouterr().err
            assert "cannot find pkg/nope" in err
            assert "refactory list" in err
            forward_mock.assert_not_called()

    def test_run_mode_edit_unresolvable_refuses(self, capsys):
        """run --mode edit --revise with unknown package also refuses immediately."""
        from refactory_dsh.cli import main as cli_main
        from refactory_dsh.nn.package import PackageError

        forward_mock = MagicMock(side_effect=AssertionError("run must not start"))
        with patch("refactory_dsh.registry.resolve", side_effect=PackageError("no such")), \
             patch("refactory_dsh.paths.person_project", return_value=Path("/tmp")), \
             patch("refactory_dsh.paths.untrusted_project", return_value=None), \
             patch("refactory_dsh.cli._forward", forward_mock):
            code = cli_main(["run", "--mode", "edit", "--revise", "pkg/nope", "fix it"])
            assert code == 2
            forward_mock.assert_not_called()

    def test_edit_unresolvable_mentions_untrusted(self, capsys):
        """When an untrusted project exists, the refusal mentions how to trust it."""
        from refactory_dsh.cli import main as cli_main
        from refactory_dsh.nn.package import PackageError

        with patch("refactory_dsh.registry.resolve", side_effect=PackageError("no such")), \
             patch("refactory_dsh.paths.person_project", return_value=Path("/tmp")), \
             patch("refactory_dsh.paths.untrusted_project", return_value=Path("/home/u/myproj")):
            code = cli_main(["edit", "--revise", "pipeline/pipeline", "make it better"])
            assert code == 2
            err = capsys.readouterr().err
            assert "cannot find pipeline/pipeline" in err
            assert "refactory trust" in err
            assert "/home/u/myproj" in err

    def test_edit_resolves_via_person_project(self, capsys):
        """The chain check must resolve from the person's trusted project, not
        project_root(). Reverting to project_root() makes this fail."""
        from refactory_dsh.cli import main as cli_main

        person_dir = Path("/tmp/my-trusted-project")
        resolve_mock = MagicMock(return_value=(MagicMock(), _ChainMode))
        with patch("refactory_dsh.registry.resolve", resolve_mock), \
             patch("refactory_dsh.paths.person_project", return_value=person_dir):
            cli_main(["edit", "--revise", "pkg/chain_test", "fix the bug"])
            resolve_mock.assert_called_once_with(person_dir, "pkg/chain_test")

    def test_edit_chain_with_missing_component(self, capsys):
        """A chain whose component can't be imported is still refused."""
        from refactory_dsh.cli import main as cli_main

        class _BrokenChain(nn.Mode):
            name = "broken"
            def build(self):
                c = Chain(self)
                c.add(Component("a", "missing/pkg"))
                return c.compile()
        with patch("refactory_dsh.registry.resolve", return_value=(MagicMock(), _BrokenChain)), \
             patch("refactory_dsh.paths.person_project", return_value=Path("/tmp")):
            code = cli_main(["edit", "--revise", "pkg/broken", "fix the bug"])
            assert code == 2
            assert "is a chain" in capsys.readouterr().err

    def test_edit_broken_nonchain_carries_on(self, capsys):
        """A non-chain mode whose build() raises does not crash edit --revise."""
        from refactory_dsh.cli import main as cli_main

        class _BrokenNormal(nn.Mode):
            name = "broken_normal"
            def build(self):
                raise RuntimeError("broken build")
        with patch("refactory_dsh.registry.resolve", return_value=(MagicMock(), _BrokenNormal)), \
             patch("refactory_dsh.paths.person_project", return_value=Path("/tmp")):
            code = cli_main(["edit", "--revise", "pkg/broken_normal", "fix the bug"])
            captured = capsys.readouterr().err
            assert "chain" not in captured.lower()


# ── entry point: graph-op (broken component) ──────────────────────────


class TestGraphOpBrokenChain:

    def _make_graph_op_mocks(self, cls):
        pkg_mock = MagicMock()
        pkg_mock.mode.return_value = cls
        mod_mock = MagicMock()
        mod_mock.PACKAGE = pkg_mock
        located = MagicMock()
        located.package = "pkg"
        located.mode = cls.name
        located.root = Path("/tmp")
        located.source_file = Path("/tmp/mode.py")
        located.class_name = cls.__name__
        located.module_package = "pkg"
        return mod_mock, located

    def test_graph_op_refuses_chain_with_missing_component(self):
        """graph-op refuses a chain even when compile() can't load components."""
        from refactory_dsh.graph_op import GraphOpError, apply

        class _BrokenChain(nn.Mode):
            name = "broken"
            def build(self):
                c = Chain(self)
                c.add(Component("a", "missing/pkg"))
                return c.compile()

        mod_mock, located = self._make_graph_op_mocks(_BrokenChain)
        with patch("refactory_dsh.graph_op.locate", return_value=located), \
             patch("refactory_dsh.graph_op._require_own_workspace"), \
             patch("refactory_dsh.graph_op._require_trust"), \
             patch("refactory_dsh.graph_op._locked") as locked, \
             patch("refactory_dsh.graph_op._mode_class", return_value=located), \
             patch("importlib.import_module", return_value=mod_mock):
            locked.return_value.__enter__ = lambda s: True
            locked.return_value.__exit__ = lambda s, *a: None
            with pytest.raises(GraphOpError, match="is a chain of"):
                apply("pkg/broken", "insert", {})

    def test_graph_op_broken_nonchain_carries_on(self):
        """A non-chain mode whose build() raises reaches attempt() with no
        exception escaping — reverting the ``raise`` makes this fail."""
        from refactory_dsh.graph_op import apply

        class _BrokenNormal(nn.Mode):
            name = "broken_normal"
            def build(self):
                raise RuntimeError("broken build")

        mod_mock, located = self._make_graph_op_mocks(_BrokenNormal)
        fake_outcome = MagicMock()
        fake_outcome.ok = False
        fake_outcome.refused = ["E-load: broken build"]
        with patch("refactory_dsh.graph_op.attempt", return_value=fake_outcome) as mock_attempt, \
             patch("refactory_dsh.graph_op.locate", return_value=located), \
             patch("refactory_dsh.graph_op._require_own_workspace"), \
             patch("refactory_dsh.graph_op._require_trust"), \
             patch("refactory_dsh.graph_op._locked") as locked, \
             patch("refactory_dsh.graph_op._mode_class", return_value=located), \
             patch("importlib.import_module", return_value=mod_mock):
            locked.return_value.__enter__ = lambda s: True
            locked.return_value.__exit__ = lambda s, *a: None
            result = apply("pkg/broken_normal", "insert", {})
        mock_attempt.assert_called_once()
        assert result.refused[0].startswith("E-load")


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
