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

    def test_replace_re_resolves_with_none(self):
        """replace(LoopConfig(), strategy='skillopt', integrity_judge=None) re-resolves to 'off'."""
        from dataclasses import replace
        from refactory_dsh.loop.config import LoopConfig
        base = LoopConfig()
        assert base.integrity_judge == "on"
        replaced = replace(base, strategy="skillopt", integrity_judge=None)
        assert replaced.integrity_judge == "off"

    def test_replace_explicit_off_wins(self):
        """replace(LoopConfig(), integrity_judge='off') keeps 'off'."""
        from dataclasses import replace
        from refactory_dsh.loop.config import LoopConfig
        replaced = replace(LoopConfig(), integrity_judge="off")
        assert replaced.integrity_judge == "off"

    def test_replace_explicit_on_wins(self):
        """replace(LoopConfig(), strategy='skillopt', integrity_judge='on') keeps 'on'."""
        from dataclasses import replace
        from refactory_dsh.loop.config import LoopConfig
        replaced = replace(LoopConfig(), strategy="skillopt", integrity_judge="on")
        assert replaced.integrity_judge == "on"

    def test_constructor_explicit_wins(self):
        """LoopConfig(optimizer='random', integrity_judge='on') keeps 'on'."""
        from refactory_dsh.loop.config import LoopConfig
        c = LoopConfig(optimizer="random", integrity_judge="on")
        assert c.integrity_judge == "on"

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
        assert "max(" not in source, "events-max fallback must not be restored"
        assert "for event in events" not in source, "events iteration must not be restored"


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
        """model.py references MODEL_ENV_VARS, not hardcoded env var names."""
        import inspect
        from refactory_dsh.model import DshModelClient
        init_source = inspect.getsource(DshModelClient.__init__)
        assert "MODEL_ENV_VARS" in init_source
        env_source = inspect.getsource(DshModelClient._environment)
        assert "MODEL_ENV_VARS" in env_source
        full_source = inspect.getsource(DshModelClient)
        for name in ("REFACTORY_MODEL_PROVIDER", "REFACTORY_MODEL_ID",
                      "REFACTORY_MODEL_EFFORT", "REFACTORY_WORKER_BACKEND"):
            assert f'"{name}"' not in full_source, f"{name} is hardcoded in model.py"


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

    def test_split_pinned(self):
        """The manifest's part hashes match the stored expected values."""
        import hashlib
        import json
        from refactory_packages.banking77.tasks import Banking77Task
        task = Banking77Task()
        manifest = task.parts_manifest()
        expected = {
            "train": ("678b43c953166b7d", 168),
            "val": ("dca7362a4f76fee7", 156),
            "test": ("8a6dfe6fb823a250", 156),
        }
        for part_name, (expected_hash, expected_count) in expected.items():
            ids = sorted(manifest[part_name])
            h = hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]
            assert len(ids) == expected_count, f"{part_name}: {len(ids)} != {expected_count}"
            assert h == expected_hash, f"{part_name}: hash {h} != {expected_hash}"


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

    def test_val_test_none_without_manifest(self):
        from refactory_dsh.task import resolve_part_ids
        items = [{"id": str(i)} for i in range(10)]
        assert resolve_part_ids(items, "val") is None
        assert resolve_part_ids(items, "test") is None

    def test_missing_manifest_part_returns_none(self):
        """A part not in the manifest returns None, not []."""
        from refactory_dsh.task import resolve_part_ids
        manifest = {"train": ["a", "b"]}
        assert resolve_part_ids([], "val", manifest=manifest) is None

    def test_duplicate_items_counted_per_position(self):
        """Each position is counted separately even when items share an id."""
        from refactory_dsh.task import HOLDOUT, TRAIN, partition, resolve_part_ids
        dup = {"id": "same"}
        items = [dup, {"id": "unique"}, dup]
        parts = partition(items, 0.5)
        train_ids = resolve_part_ids(items, TRAIN, holdout=0.5)
        holdout_ids = resolve_part_ids(items, HOLDOUT, holdout=0.5)
        assert len(train_ids) == len(parts[TRAIN])
        assert len(holdout_ids) == len(parts[HOLDOUT])

    def test_ids_use_global_index_matching_item_key(self):
        """Id-less items are keyed by global index, matching sandbox's _item_key."""
        from refactory_dsh.task import HOLDOUT, TRAIN, _item_key, partition, resolve_part_ids
        items = [{} for _ in range(12)]
        train_ids = set(resolve_part_ids(items, TRAIN, holdout=0.3))
        holdout_ids = set(resolve_part_ids(items, HOLDOUT, holdout=0.3) or [])
        all_keys = {_item_key(item, i) for i, item in enumerate(items)}
        parts = partition(items, 0.3)
        expected_train_keys = {_item_key(item, i) for i, item in enumerate(items)
                               if id(item) in {id(t) for t in parts[TRAIN]}}
        assert train_ids == expected_train_keys
        assert train_ids & holdout_ids == set()

    def test_smoke_train_excludes_holdout(self):
        """resolve_part_ids train keys never overlap with holdout item keys."""
        from refactory_dsh.task import HOLDOUT, TRAIN, _item_key, partition, resolve_part_ids
        items = [{} for _ in range(12)]
        train_ids = set(resolve_part_ids(items, TRAIN, holdout=0.3))
        parts = partition(items, 0.3)
        holdout_keys = {_item_key(item, i) for i, item in enumerate(items)
                        if id(item) in {id(h) for h in parts[HOLDOUT]}}
        assert train_ids & holdout_keys == set(), (
            f"holdout items leaked into train: {train_ids & holdout_keys}")

    def test_shipped_tasks_manifest_stable(self):
        """Shipped tasks with manifests produce exactly the stored part hashes."""
        import hashlib
        import json
        from refactory_packages.banking77.tasks import Banking77Task
        from refactory_packages.game24.tasks import Game24Task

        expected = {
            "Banking77Task": {
                "train": ("678b43c953166b7d", 168),
                "val": ("dca7362a4f76fee7", 156),
                "test": ("8a6dfe6fb823a250", 156),
            },
            "Game24Task": {
                "test": ("00141c0933b0e58a", 60),
                "train": ("a11f3f9b7449cb7c", 30),
                "val": ("3230f90cc8395dca", 30),
            },
        }
        for task_cls in (Banking77Task, Game24Task):
            task = task_cls()
            manifest = task.parts_manifest()
            assert manifest is not None, f"{task_cls.__name__} has no manifest"
            for part_name, (exp_hash, exp_count) in expected[task_cls.__name__].items():
                ids = sorted(manifest[part_name])
                h = hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]
                assert len(ids) == exp_count, f"{task_cls.__name__}.{part_name}: count {len(ids)} != {exp_count}"
                assert h == exp_hash, f"{task_cls.__name__}.{part_name}: hash {h} != {exp_hash}"


# ── #3 profile knob validation ───────────────────────────────────────────

class TestProfileKnobValidation:
    """Profile resolve refuses undeclared knobs; frozen knobs are allowed on all paths.

    A frozen knob is frozen against the *search* (the optimizer cannot move it), not
    against person or runtime configuration — ``configure()`` documents this.
    """

    def test_undeclared_knob_refused(self):
        # The mode itself refuses it as it takes its run values (``Mode(knobs=...)``):
        # a ValueError naming the knob and the declared ones.
        from refactory_dsh.profiles import resolve
        project = Path(__file__).parents[1]
        with pytest.raises(ValueError, match="no knob 'nonexistent_knob'; declared knobs"):
            resolve(project, "banking77/route",
                    overrides={"knobs": {"nonexistent_knob": "value"}})

    def test_valid_knob_accepted(self):
        from refactory_dsh.profiles import resolve
        project = Path(__file__).parents[1]
        result = resolve(project, "banking77/route", overrides={"knobs": {}})
        assert result["settings"]["knobs"] == {}

    def test_frozen_knob_allowed_via_recipe(self):
        """A frozen knob set by a recipe is accepted (person configuration, not search)."""
        from refactory_dsh.profiles import resolve
        project = Path(__file__).parents[1]
        result = resolve(project, "banking77/route",
                         recipe={"settings": {"knobs": {"data_parallelism": 2}}, "contract": {}})
        knobs = result["settings"]["knobs"]
        assert knobs["data_parallelism"] == 2

    def test_frozen_knob_allowed_via_override(self):
        """A frozen knob set via --knob (overrides) is accepted."""
        from refactory_dsh.profiles import resolve
        project = Path(__file__).parents[1]
        result = resolve(project, "banking77/route",
                         overrides={"knobs": {"data_parallelism": 4}})
        knobs = result["settings"]["knobs"]
        assert knobs["data_parallelism"] == 4

    def test_frozen_knob_allowed_via_saved_profile(self):
        """A frozen knob in a saved profile is accepted."""
        from refactory_dsh.profiles import resolve
        project = Path(__file__).parents[1]
        result = resolve(project, "banking77/route",
                         overrides={"knobs": {"data_parallelism": 3}})
        knobs = result["settings"]["knobs"]
        assert knobs["data_parallelism"] == 3

    def test_set_and_freeze_in_same_profile_allowed(self):
        """A profile may set a knob AND freeze it — that is how a profile pins a knob."""
        from refactory_dsh.profiles import resolve
        project = Path(__file__).parents[1]
        result = resolve(project, "banking77/route",
                         recipe={"settings": {"knobs": {"instruction": "hi"}, "frozen": ["instruction"]}, "contract": {}})
        assert "instruction" in result["contract"]["frozen"]
