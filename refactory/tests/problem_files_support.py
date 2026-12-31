"""What the problem-files tests share: ``sealed``, a machine where a candidate runs."""

import pytest

from refactory_dsh import seal
from refactory_packages.problem_files import kit


@pytest.fixture(scope="module")
def sealed() -> None:
    """The seal, and the pinned interpreter a candidate runs under (built once with uv
    where it is missing); the test is skipped where either is missing."""
    ok, why = seal.available()
    if not ok:
        pytest.skip(f"no seal here: {why}")
    try:
        kit.harness_python()
    except (RuntimeError, OSError) as exc:
        pytest.skip(f"no pinned interpreter: {exc}")
