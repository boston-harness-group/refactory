"""The newest CHANGELOG.md version heading equals the package version."""
from __future__ import annotations

import re
from pathlib import Path

from refactory_dsh.paths import REPO_ROOT

_CHANGELOG = REPO_ROOT / "CHANGELOG.md"
_PYPROJECTS = [REPO_ROOT / "pyproject.toml", REPO_ROOT / "refactory" / "pyproject.toml"]
_HEADING = re.compile(r"^## v(\S+)")
_VERSION = re.compile(r'^version\s*=\s*"([^"]+)"', re.MULTILINE)


def test_changelog_heading_matches_package_version():
    text = _CHANGELOG.read_text()
    for line in text.splitlines():
        m = _HEADING.match(line)
        if m:
            changelog_version = m.group(1).lstrip("v")
            break
    else:
        raise AssertionError(
            f"No version heading (## vX.Y.Z) found in {_CHANGELOG}"
        )

    # The heading's date portion is free-form ("(date set when tagged)" is fine).
    changelog_version = changelog_version.split("—")[0].strip()

    for pyproject in _PYPROJECTS:
        content = pyproject.read_text()
        pm = _VERSION.search(content)
        assert pm, f"No version field found in {pyproject}"
        assert pm.group(1) == changelog_version, (
            f"CHANGELOG heading says v{changelog_version} but "
            f"{pyproject.name} says {pm.group(1)}"
        )
