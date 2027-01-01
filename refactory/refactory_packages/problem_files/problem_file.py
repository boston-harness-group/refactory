"""A Swarm Refactory problem file, loaded and graded as Swarm grades it.

A problem file is a plain Python module (Swarm's ``AGENTS.md``, "Recipe 1"):

- ``BRIEF`` (str, required): the problem statement, what to produce and how it is scored;
- ``SEED`` (str): a starting program. Swarm requires one; here it is optional, and a
  problem file without one starts from ``STUB``, whose result its grader takes as invalid
  (or as a 0), so it scores 0;
- one grader, exactly: ``score(output)``, given the dict the candidate's ``main()``
  returns (run sealed, `kit.run_harness`), or ``evaluate(program)``, given the program's
  source (sync or async), which runs candidate code itself, in a subprocess with a
  timeout (`kit.run_harness`);
- ``validate(program)`` and ``test(program)`` (optional): the hidden graders, with the
  same return convention;
- ``NAME``, ``TIMEOUT_S`` (60), ``BEST``, ``SCALE`` ("linear" or "log") and ``FILES``
  (name -> text or bytes, placed next to program.py when it runs).

A grader returns a number, ``(number, feedback)``, or ``None`` (or raises) for an invalid
candidate; higher is better. ``result`` normalises that as Swarm's ``custom._result``
does: an invalid result, a NaN or an infinite score is ``Graded(0.0, False, reason)``.

A problem file written for Swarm imports ``swarm.problems.kit``; where Swarm is not
installed, that import is this pack's own ``kit`` while the file loads (``load``).
"""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import math
import re
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

#: The program a problem file without a SEED starts from.
STUB = ("# The problem file gave no starting program: this stub's result is invalid (or 0),\n"
        "# so it scores 0. Write the program the brief asks for.\n"
        "def main():\n"
        "    return {}\n")

#: How long a candidate may run when the problem file names no TIMEOUT_S (Swarm's default).
DEFAULT_TIMEOUT_S = 60
#: What ``score`` problems add to TIMEOUT_S for the whole sealed run (Swarm's slack:
#: starting the interpreter and importing numpy count too).
RUN_SLACK_S = 15

# Swarm's artifact contracts (``custom.SCORE_CONTRACT`` and ``EVALUATE_CONTRACT``): what
# every agent is told under the brief.
SCORE_CONTRACT = """\
## Artifact contract

Your artifact is a single Python 3.12 file `program.py` that defines `main()` and returns a
JSON-serialisable dict, as described above. It may use the standard library, numpy and scipy.
It must be deterministic (seed any randomness) and finish within {limit} seconds on a single CPU
core. No network access.{files} The grader runs `main()` and scores the returned dict; higher
scores are better.{best}
"""

EVALUATE_CONTRACT = """\
## Artifact contract

Your artifact is a single file `program.py`, as described above. It is graded by this problem's
evaluator within about {limit} seconds; higher scores are better.{best}
"""

#: The graders a problem file may define, by role.
GRADERS = ("score", "evaluate", "validate", "test")
#: The file names a problem's FILES may not take: the program, and what a run writes.
RESERVED_FILES = ("program.py", "out.json", "current_item.json", "run_result.json",
                  "result.json")
#: A FILES name: a plain file name on every platform (a team build's folder takes no other).
FILE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}")


class ProblemFileError(ValueError):
    """A problem file that cannot be loaded or does not follow the spec."""


@dataclass(frozen=True)
class Graded:
    """A grader's result, normalised: the score (0 when invalid), whether it was valid, and
    the feedback the agents read."""

    score: float
    valid: bool
    feedback: str


def result(value: Any) -> Graded:
    """Normalise a grader's return value: a number, ``(number, feedback)`` or ``None``."""
    if value is None:
        return Graded(0.0, False, "invalid (the grader returned None)")
    feedback = ""
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError(f"grader returned a {len(value)}-tuple; expected (score, feedback)")
        value, feedback = value
        if value is None:
            return Graded(0.0, False, str(feedback) or "invalid")
    score = float(value)
    if math.isnan(score) or math.isinf(score):
        return Graded(0.0, False, f"invalid score {score}. {feedback}".strip())
    return Graded(score, True, str(feedback) or f"score {score:.6g}")


def call(fn: Callable[[Any], Any], argument: Any) -> Graded:
    """``fn(argument)`` normalised (``result``); a coroutine function is run to its end on a
    loop of its own; a raise is an invalid result naming the error, as Swarm's ``_call``."""
    try:
        if inspect.iscoroutinefunction(fn):
            # A thread of its own, so a caller already inside an event loop can grade too.
            with ThreadPoolExecutor(max_workers=1) as pool:
                value = pool.submit(asyncio.run, fn(argument)).result()
        else:
            value = fn(argument)
        return result(value)
    except Exception as exc:  # a bad candidate must not crash the run
        return Graded(0.0, False, f"grader error: {type(exc).__name__}: {exc}")


_LOAD_LOCK = threading.Lock()
_LOADED: dict[tuple[str, int, int, str | None], "ProblemFile"] = {}


def load(path: str | Path, *, default_name: str | None = None) -> "ProblemFile":
    """The problem file at ``path`` (``ProblemFile``), loaded once per process while it is
    unchanged."""
    path = Path(path).expanduser().resolve()
    try:
        info = path.stat()
    except OSError as exc:
        raise ProblemFileError(f"problem file {path} cannot be read: {exc}") from exc
    key = (str(path), info.st_mtime_ns, info.st_size, default_name)
    with _LOAD_LOCK:
        if key not in _LOADED:
            _LOADED[key] = ProblemFile(path, default_name=default_name)
        return _LOADED[key]


def _module(path: Path) -> types.ModuleType:
    """Import ``path`` under a name of its own, with ``swarm.problems.kit`` this pack's kit
    while it runs where Swarm is not installed."""
    name = "refactory_problem_file_" + "".join(c if c.isalnum() else "_" for c in path.stem)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ProblemFileError(f"cannot import problem file {path}")
    module = importlib.util.module_from_spec(spec)
    aliased = _alias_swarm_kit()
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise ProblemFileError(f"problem file {path} failed to load: "
                               f"{type(exc).__name__}: {exc}") from exc
    finally:
        for alias in aliased:
            sys.modules.pop(alias, None)
    return module


def _alias_swarm_kit() -> list[str]:
    """Make ``swarm.problems.kit`` this pack's kit, unless a ``swarm`` is importable; the
    names it added, for the caller to remove."""
    if "swarm" in sys.modules or importlib.util.find_spec("swarm") is not None:
        return []
    from refactory_packages.problem_files import kit

    swarm, problems = types.ModuleType("swarm"), types.ModuleType("swarm.problems")
    swarm.__path__, problems.__path__ = [], []  # packages, so the dotted import resolves
    swarm.problems, problems.kit = problems, kit
    sys.modules.update({"swarm": swarm, "swarm.problems": problems, "swarm.problems.kit": kit})
    return ["swarm", "swarm.problems", "swarm.problems.kit"]


class ProblemFile:
    """A loaded problem file: its names (see the module docstring) and its graders."""

    def __init__(self, path: str | Path, *, default_name: str | None = None) -> None:
        """Load ``path``; its name is its NAME, else ``default_name`` (a generated pack's
        copy, problem.py, keeps the original file's stem), else its file's stem."""
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise ProblemFileError(f"problem file {path} does not exist")
        m = _module(self.path)
        if not isinstance(getattr(m, "BRIEF", None), str):
            raise ProblemFileError(f"{path}: missing BRIEF (a string)")
        seed = getattr(m, "SEED", None)
        if seed is not None and not isinstance(seed, str):
            raise ProblemFileError(f"{path}: SEED must be a string")
        self._graders: dict[str, Callable[[Any], Any]] = {}
        for role in GRADERS:
            fn = getattr(m, role, None)
            if fn is not None:
                if not callable(fn):
                    raise ProblemFileError(f"{path}: {role} must be a function")
                self._graders[role] = fn
        if ("score" in self._graders) == ("evaluate" in self._graders):
            raise ProblemFileError(f"{path}: define exactly one grader, score(output) or "
                                   "evaluate(program)")
        self.grader = "score" if "score" in self._graders else "evaluate"
        self.name = str(getattr(m, "NAME", default_name or self.path.stem))
        self.seed: str | None = seed
        try:
            self.timeout_s = int(getattr(m, "TIMEOUT_S", DEFAULT_TIMEOUT_S))
        except (TypeError, ValueError) as exc:
            raise ProblemFileError(f"{path}: TIMEOUT_S must be a whole number of seconds") from exc
        if self.timeout_s <= 0:
            raise ProblemFileError(f"{path}: TIMEOUT_S must be positive")
        self.best = getattr(m, "BEST", None)
        self.scale = str(getattr(m, "SCALE", "linear"))
        if self.scale not in ("linear", "log"):
            raise ProblemFileError(f"{path}: SCALE must be 'linear' or 'log'")
        files = getattr(m, "FILES", {}) or {}
        if not isinstance(files, Mapping):
            raise ProblemFileError(f"{path}: FILES must be a dict of file name to text or bytes")
        self.files: dict[str, str | bytes] = {}
        for name, data in files.items():
            if (not isinstance(name, str) or not FILE_NAME.fullmatch(name)
                    or name in RESERVED_FILES):
                raise ProblemFileError(f"{path}: FILES cannot name {name!r}: a plain file name "
                                       f"of its own beside program.py (letters, digits, "
                                       f"'_', '.', '-'), not one of {RESERVED_FILES}")
            if not isinstance(data, (str, bytes)):
                raise ProblemFileError(f"{path}: FILES[{name!r}] must be text or bytes")
            self.files[name] = data
        best = f" The best known score is {self.best}." if self.best is not None else ""
        if self.grader == "score":
            listed = (" Files in the working directory you may read: "
                      + ", ".join(f"`{f}`" for f in sorted(self.files)) + "." if self.files else "")
            contract = SCORE_CONTRACT.format(limit=self.timeout_s, files=listed, best=best)
        else:
            contract = EVALUATE_CONTRACT.format(limit=self.timeout_s, best=best)
        #: What every agent is told, as Swarm composes it.
        self.brief = f"# Problem: {self.name}\n\n{m.BRIEF.strip()}\n\n{contract}"

    @property
    def starting_program(self) -> str:
        """SEED, or ``STUB`` when the problem file gives none."""
        return self.seed if self.seed is not None else STUB

    def has(self, role: str) -> bool:
        return role in self._graders

    @property
    def run_timeout_s(self) -> int:
        """The wall clock of a ``score`` problem's whole sealed run of ``main()``."""
        return self.timeout_s + RUN_SLACK_S

    def grade(self, role: str, argument: Any) -> Graded:
        """The grader ``role`` on ``argument`` (``score``: main()'s dict; the others: the
        program's source), normalised."""
        fn = self._graders.get(role)
        if fn is None:
            raise ProblemFileError(f"{self.path}: defines no {role}()")
        return call(fn, argument)
