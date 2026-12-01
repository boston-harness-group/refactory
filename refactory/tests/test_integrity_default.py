"""integrity_judge defaults to 'on' only for strategy 'default'."""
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
