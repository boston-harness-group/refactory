"""What the shield's tests share: whether this run requires the sandboxes to work, and one
way to skip a test that needs a shield this machine lacks -- or to fail it where the
shield is required.

CI runs the sandboxes on both platforms (Linux with user namespaces allowed, macOS with
Seatbelt). On macOS's job ``REFACTORY_REQUIRE_CODE_SANDBOX=1`` is set, and a shield that
stopped loading fails these tests instead of skipping them. Elsewhere (a developer's
machine, a session that already runs inside a sandbox, where Seatbelt cannot be applied
again) they skip, saying why.
"""

from __future__ import annotations

import os
import sys

import pytest

#: CI requires the sandboxes: there one that cannot run fails the test (`need`).
REQUIRED = (os.environ.get("REFACTORY_REQUIRE_CODE_SANDBOX") == "1"
            or os.environ.get("GITHUB_ACTIONS") == "true")

#: The word each platform's refusal names for what would make the shield work here
#: (`run_confine._remedy`).
REMEDY = "sandbox-exec" if sys.platform == "darwin" else "bubblewrap"

#: The runner a test stands in for this machine's (`workspace._sandbox_runner`) when the
#: shield is then really set up for it (`run_confine.shield`): one this platform has --
#: Seatbelt on macOS, DSH's Landlock launcher on Linux.
RUNNER = "seatbelt" if sys.platform == "darwin" else "landlock"


def need(ok: object, why: str) -> None:
    """Go on when ``ok``; otherwise fail with ``why`` where the shield is required on
    macOS (`REQUIRED`), and skip with it everywhere else (Linux keeps its own skips:
    its CI job decides with its own machine)."""
    if ok:
        return
    if REQUIRED and sys.platform == "darwin":
        pytest.fail(f"the shield must work on this Mac: {why}")
    pytest.skip(why)


def seatbelt_here() -> tuple[bool, str]:
    """``(ok, why)``: whether the shield's Seatbelt profile applies on this machine."""
    if sys.platform != "darwin":
        return False, "Seatbelt is macOS's"
    from refactory_dsh import seatbelt

    return seatbelt.probe()
