"""integrity_judge defaults to 'on' only when the optimizer uses a model and the
strategy is 'default'."""
from __future__ import annotations

from refactory_dsh import profiles


def test_default_strategy_gets_on():
    settings = profiles.normalize({})
    assert settings["integrity_judge"] == "on"


def test_skillopt_strategy_gets_off():
    settings = profiles.normalize({"strategy": "skillopt"})
    assert settings["integrity_judge"] == "off"


def test_gepa_strategy_gets_off():
    settings = profiles.normalize({"strategy": "gepa"})
    assert settings["integrity_judge"] == "off"


def test_explicit_on_respected_for_skillopt():
    settings = profiles.normalize({"strategy": "skillopt", "integrity_judge": "on"})
    assert settings["integrity_judge"] == "on"


def test_explicit_off_respected_for_default():
    settings = profiles.normalize({"strategy": "default", "integrity_judge": "off"})
    assert settings["integrity_judge"] == "off"


def test_resume_keeps_recorded_value():
    """config.json stores the resolved value; normalize preserves an explicit setting."""
    settings = profiles.normalize({"strategy": "skillopt", "integrity_judge": "on"})
    assert settings["integrity_judge"] == "on"
    settings2 = profiles.normalize({"strategy": "default", "integrity_judge": "off"})
    assert settings2["integrity_judge"] == "off"


def test_random_optimizer_gets_off():
    settings = profiles.normalize({"optimizer": "random"})
    assert settings["integrity_judge"] == "off"


def test_autoresearch_optimizer_gets_on():
    settings = profiles.normalize({"optimizer": "autoresearch"})
    assert settings["integrity_judge"] == "on"


def test_explicit_on_with_random_honoured():
    settings = profiles.normalize({"optimizer": "random", "integrity_judge": "on"})
    assert settings["integrity_judge"] == "on"


def test_resume_keeps_integrity_judge_from_config_json(tmp_path):
    """A run recorded with integrity_judge 'off' resumes as 'off', even though
    defaults() now says 'on'.  The earlier test_resume_keeps_recorded_value tested
    normalize() (profile resolution), not the resume path through
    _keep_recorded_run_shape which reads config.json."""
    import json
    from refactory_dsh.loop.resume import _ResumeMixin

    assert "integrity_judge" in _ResumeMixin.RESUME_KEEPS

    config_data = {"integrity_judge": "off", "selection": "single", "pool_size": 4}
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps(config_data))

    from refactory_dsh.loop.config import LoopConfig
    cfg = LoopConfig()
    cfg.resume = True
    cfg.integrity_judge = "on"
    cfg.resolved_profile = {"overrides": {}}

    class FakeLoop(_ResumeMixin):
        root = tmp_path
        config = cfg
        population = []
        _default_selection = "checkpoint"
    loop = FakeLoop()

    loop._keep_recorded_run_shape()
    assert loop.config.integrity_judge == "off"
