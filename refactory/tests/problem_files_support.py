"""What the problem-files tests share: ``sealed``, a machine where a candidate runs, and
the problem files they grade: the pack's bundled job_shop, and vm_sort, a fixture (its
grader exec()s code built from the candidate in its own process, so it does not ship)."""

from pathlib import Path

import pytest

from refactory_dsh import seal
from refactory_packages import problem_files
from refactory_packages.problem_files import kit

JOB_SHOP = Path(problem_files.__file__).parent / "benchmarks" / "job_shop.py"
VM_SORT = Path(__file__).parent / "fixtures" / "problem_files" / "vm_sort.py"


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
