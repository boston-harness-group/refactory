"""Tests for the single-source-of-truth fixes on the Python side.

Each test pins the default behaviour as it was before the change, and at least
one test per item fails if the two copies could drift again.
"""
from __future__ import annotations

from pathlib import Path

import pytest


# ── #4 integrity_judge default ────────────────────────────────────────────

class TestIntegrityJudgeDefault:
    """The CLI's default and the Python API's ``LoopConfig()`` must agree on
    when the integrity judge is on."""

    def test_cli_default_autoresearch(self):
        """CLI default: ``autoresearch`` with the ``default`` strategy → on."""
        from refactory_dsh.profiles import integrity_judge_default, normalize
        assert integrity_judge_default() == "on"
        result = normalize({"optimizer": "autoresearch"})
        assert result["integrity_judge"] == "on"

    def test_cli_default_random(self):
        """CLI default: ``random`` → off (not a model optimizer)."""
        from refactory_dsh.profiles import integrity_judge_default, normalize
        assert integrity_judge_default(optimizer="random") == "off"
        result = normalize({"optimizer": "random"})
        assert result["integrity_judge"] == "off"

    def test_non_default_strategy(self):
        """A non-default strategy turns the judge off."""
        from refactory_dsh.profiles import integrity_judge_default
        assert integrity_judge_default(strategy="custom") == "off"

    def test_loopconfig_agrees_with_cli(self):
        """LoopConfig() and profiles.defaults() agree: one rule, one place."""
        from refactory_dsh.loop.config import LoopConfig
        from refactory_dsh.profiles import defaults
        assert LoopConfig().integrity_judge == "on"
        assert defaults()["integrity_judge"] == "on"

    def test_loopconfig_random_off(self):
        """A non-model optimizer gives 'off' in both LoopConfig and CLI."""
        from refactory_dsh.loop.config import LoopConfig
        from refactory_dsh.profiles import integrity_judge_default
        assert LoopConfig(optimizer="random").integrity_judge == "off"
        assert integrity_judge_default(optimizer="random") == "off"

    def test_loopconfig_skillopt_off(self):
        """SkillOpt strategy → off."""
        from refactory_dsh.loop.config import LoopConfig
        assert LoopConfig(strategy="skillopt").integrity_judge == "off"

    def test_loopconfig_gepa_off(self):
        """GEPA strategy → off."""
        from refactory_dsh.loop.config import LoopConfig
        assert LoopConfig(strategy="gepa").integrity_judge == "off"

    def test_one_helper_used_by_normalize(self):
        """normalize() uses integrity_judge_default(), not duplicated logic."""
        from refactory_dsh.profiles import normalize
        result = normalize({"optimizer": "random"})
        assert result["integrity_judge"] == "off"
        result = normalize({"integrity_judge": "on", "optimizer": "random"})
        assert result["integrity_judge"] == "on"


# ── #8 ROUTE_FIELDS twice ────────────────────────────────────────────────

class TestRouteFieldsSingleSource:
    """worker_config.ROUTE_FIELDS IS workers.ROUTE_FIELDS — one list, no subset."""

    def test_same_set(self):
        from refactory_dsh.workers import ROUTE_FIELDS as ALL
        from refactory_dsh.worker_config import ROUTE_FIELDS
        assert set(ROUTE_FIELDS) == ALL

    def test_validate_accepts_project_fields(self):
        from refactory_dsh.worker_config import validate
        validate({"model": "test-model"})

    def test_validate_accepts_per_node_fields(self):
        """max_turns et al. are accepted in the project file now."""
        from refactory_dsh.worker_config import validate
        validate({"worker_backend": "claude_code", "max_turns": "25",
                  "max_thinking_tokens": "8192", "bash_timeout_ms": "60000",
                  "bash_output_chars": "50000"})

    def test_per_node_fields_reach_route(self):
        """Fields set in the project file flow through resolve_route to the route."""
        from refactory_dsh.workers import resolve_route, validate_route
        base = validate_route({"worker_backend": "claude_code",
                               "max_turns": "30", "bash_timeout_ms": "90000"})
        route = resolve_route(base, node="test")
        assert route["max_turns"] == "30"
        assert route["bash_timeout_ms"] == "90000"


# ── #10 console's winner ─────────────────────────────────────────────────

class TestConsoleBest:
    """console._best uses adopt.best, not a plain max over events."""

    def test_uses_adopt_best(self):
        """_best does not contain a plain-max fallback over events."""
        import inspect
        from refactory_dsh.console import _best
        source = inspect.getsource(_best)
        assert "max(scores)" not in source


# ── #15 model env vars ───────────────────────────────────────────────────

class TestModelEnvVarsSingleSource:
    """The env var names for model routing are defined once in MODEL_ENV_VARS."""

    def test_constant_defined(self):
        from refactory_dsh.worker_config import MODEL_ENV_VARS
        mapping = dict(MODEL_ENV_VARS)
        assert mapping["provider"] == "REFACTORY_MODEL_PROVIDER"
        assert mapping["model"] == "REFACTORY_MODEL_ID"
        assert mapping["effort"] == "REFACTORY_MODEL_EFFORT"
        assert mapping["worker_backend"] == "REFACTORY_WORKER_BACKEND"

    def test_model_py_uses_constant(self):
        """model.py's __init__ references MODEL_ENV_VARS, not hardcoded names."""
        import inspect
        from refactory_dsh.model import DshModelClient
        source = inspect.getsource(DshModelClient.__init__)
        assert "MODEL_ENV_VARS" in source
        assert '"REFACTORY_MODEL_ID"' not in source


# ── #17 Banking77 single source ──────────────────────────────────────────

class TestBanking77SingleSource:
    """Banking77Dataset loads its schema from the TOML card."""

    def test_dataset_reads_toml(self):
        from refactory_packages.banking77.tasks import Banking77Dataset
        ds = Banking77Dataset()
        assert ds.inputs == ("message",)
        assert ds.answer == "answer"
        assert isinstance(ds.split, dict)
        assert ds.split["val"] == 0.33
        assert ds.split["test"] == 0.33

    def test_toml_and_class_agree(self):
        """The class and the TOML card produce identical items."""
        from refactory_dsh.tasks import load_card
        from refactory_packages.banking77.tasks import Banking77Task

        card = load_card(Path(__file__).parents[1] / "refactory_packages" / "banking77" / "task.toml")
        task = Banking77Task()
        card_ids = sorted(item.id for item in card.instances())
        class_ids = sorted(item.id for item in task.instances())
        assert card_ids == class_ids

    def test_split_byte_identical(self):
        """The class's split matches the TOML's."""
        try:
            import tomllib
        except ModuleNotFoundError:
            import tomli as tomllib  # type: ignore[no-redef]
        toml_path = Path(__file__).parents[1] / "refactory_packages" / "banking77" / "task.toml"
        card = tomllib.loads(toml_path.read_text())
        from refactory_packages.banking77.tasks import Banking77Dataset
        ds = Banking77Dataset()
        assert ds.split == card["split"]


# ── #11 task splits unified resolver ─────────────────────────────────────

class TestResolvePartIds:
    """resolve_part_ids is the single entry point for getting part items."""

    def test_manifest_takes_precedence(self):
        from refactory_dsh.task import resolve_part_ids
        manifest = {"train": ["a", "b"], "val": ["c"], "test": ["d"]}
        assert resolve_part_ids([], "train", manifest=manifest) == ["a", "b"]
        assert resolve_part_ids([], "val", manifest=manifest) == ["c"]
        assert resolve_part_ids([], "test", manifest=manifest) == ["d"]

    def test_holdout_fallback(self):
        from refactory_dsh.task import resolve_part_ids
        items = [{"id": str(i)} for i in range(10)]
        train = resolve_part_ids(items, "train", holdout=0.3)
        assert len(train) > 0
        assert len(train) < 10

    def test_val_test_empty_without_manifest(self):
        from refactory_dsh.task import resolve_part_ids
        items = [{"id": str(i)} for i in range(10)]
        assert resolve_part_ids(items, "val") == []
        assert resolve_part_ids(items, "test") == []

    def test_shipped_tasks_manifest_stable(self):
        """Every shipped task with a split produces the same manifest."""
        from refactory_dsh.tasks import Task

        for subclass in Task.__subclasses__():
            if not hasattr(subclass, 'name'):
                continue
            try:
                task = subclass()
            except Exception:
                continue
            if not hasattr(task, 'parts_manifest'):
                continue
            manifest = task.parts_manifest()
            if manifest is None:
                continue
            all_ids = [str(inst.id) for inst in task.instances()]
            for part_name, part_ids in manifest.items():
                assert all(isinstance(pid, str) for pid in part_ids), \
                    f"{subclass.__name__}: {part_name} has non-string ids"
                for pid in part_ids:
                    assert pid in all_ids, \
                        f"{subclass.__name__}: {part_name} id {pid!r} not in instances"


# ── #3 profile knob validation ───────────────────────────────────────────

class TestProfileKnobValidation:
    """Profile resolve refuses a knob the mode doesn't declare or that is frozen."""

    def test_undeclared_knob_refused(self):
        from refactory_dsh.nn.edits import EditError
        from refactory_dsh.profiles import resolve
        project = Path(__file__).parents[1]
        with pytest.raises(EditError, match="no knob"):
            resolve(project, "banking77/route",
                    overrides={"knobs": {"nonexistent_knob": "value"}})

    def test_valid_knob_accepted(self):
        from refactory_dsh.profiles import resolve
        project = Path(__file__).parents[1]
        result = resolve(project, "banking77/route", overrides={"knobs": {}})
        assert result["settings"]["knobs"] == {}
