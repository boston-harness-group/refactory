"""The Task of a pack generated from a problem file: its items, its parts, its grading.

One item per part, each graded by one of the problem file's graders (a problem file is a
single score, so a part holds the one item that asks for it):

- ``train`` -- ``score`` (on what the program's ``main()`` returned, `ops.run`) or
  ``evaluate`` (on the program's source);
- ``val`` -- ``validate``; where the problem file has none, Swarm uses the visible score
  to choose, so this item is graded as ``train`` is, and val then equals train;
- ``test`` -- ``test``; where the problem file has none, Swarm reports nothing, and the
  pack has no test part.

The parts manifest says so (``parts_manifest``), and the loop takes it from the Task. Each
item shows the composed brief (``problem``), whether its grader reads what ``main()``
returned (``runs_main``) and how long that run may take (``timeout_s``); the problem
file's FILES are laid next to program.py in every item's pass (``item_files``), and a
team build's folder holds them too (``build_files``).

A grader's feedback is the item record's prediction and, for an invalid result, its
reason (``VerifyResult.details``): the train side shows both. An invalid result scores 0.
The graders run in this process, as Swarm runs them: the problem file is trusted, and
model-written code runs only where it runs it, sealed (`kit.run_harness`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, ClassVar, Mapping

from refactory_dsh.task import TaskInstance, ToolEnvironment, VerifyResult
from refactory_dsh.tasks import Dataset, Task

from refactory_packages.problem_files import problem_file
from refactory_packages.problem_files.problem_file import Graded, ProblemFile

#: The program the graph writes, and what its sealed run of ``main()`` left.
PROGRAM = "program.py"
RUN_RESULT = "run_result.json"
#: The items, one per part, by part.
TRAIN, VAL, TEST = "train", "val", "test"


def file_roles(names: Any) -> dict[str, str]:
    """``{role: name}`` for FILES ``names``: each name made a word (``vm.py`` -> ``vm_py``),
    numbered where two would be the same word."""
    roles: dict[str, str] = {}
    for name in sorted(names):
        base = re.sub(r"\W", "_", name) or "file"
        role, n = base, 2
        while role.casefold() in {r.casefold() for r in roles}:
            role, n = f"{base}_{n}", n + 1
        roles[role] = name
    return roles


def item_roles(problem: ProblemFile) -> dict[str, str]:
    """The grader of each item, by item id (see the module docstring)."""
    roles = {TRAIN: problem.grader,
             VAL: "validate" if problem.has("validate") else problem.grader}
    if problem.has("test"):
        roles[TEST] = "test"
    return roles


def _tool_python() -> str:
    from refactory_packages.problem_files import kit

    return kit.harness_python()


def _tool_environment() -> ToolEnvironment:
    from refactory_packages.discovery_math import interpreter

    return ToolEnvironment(summary=interpreter.SUMMARY, python=_tool_python,
                           packages=tuple((name, interpreter.PINS[name])
                                          for name in interpreter.NAMED))


class _Items(Dataset):
    """The problem's items (see the module docstring)."""

    inputs = ("problem", "runs_main", "timeout_s")

    def __init__(self, problem: ProblemFile, item_files: Mapping[str, str]) -> None:
        self.problem = problem
        self.item_files = dict(item_files)
        self._items = [{"id": item, "problem": problem.brief, "runs_main": role == "score",
                        "timeout_s": problem.run_timeout_s}
                       for item, role in item_roles(problem).items()]

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return dict(self._items[index])

    def setup(self, item: dict[str, Any], workspace: Path) -> None:
        """The problem's FILES, next to where program.py is written."""
        for name in self.item_files.values():
            data = self.problem.files[name]
            target = Path(workspace) / name
            target.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))


class ProblemTask(Task):
    """A problem file as a Task (see the module docstring). A generated pack subclasses it,
    naming its problem file (``problem_file``) and laying its FILES (``item_files``,
    ``file_roles`` of their names)."""

    #: The problem file, beside the generated pack's ``tasks.py``, and the name it goes by
    #: where it gives no NAME (`problem_file.ProblemFile`).
    problem_file: ClassVar[Path]
    default_name: ClassVar[str | None] = None
    graded_files = (PROGRAM, RUN_RESULT)
    grader_fields: tuple[str, ...] = ()
    item_fields = ("problem", "runs_main", "timeout_s")
    #: What a sealed step an edit adds runs with: the interpreter ``run`` and
    #: ``kit.run_harness`` run the program under.
    tool_environment = _tool_environment()

    def __init__(self) -> None:
        self.problem = problem_file.load(self.problem_file, default_name=self.default_name)
        self.roles = item_roles(self.problem)
        super().__init__(_Items(self.problem, type(self).item_files))

    def build_files(self) -> dict[str, str | bytes]:
        """The problem's FILES, which a team build's folder holds read only
        (`refactory_packages.team.problem.task_files`), as Swarm puts them in each agent's
        scratch directory."""
        return dict(self.problem.files)

    def parts_manifest(self) -> dict[str, list[str]]:
        """One item per part: train, val, and test where the problem file has a ``test``."""
        return {part: [part] for part in self.roles}

    def verify(self, instance: TaskInstance, workspace: Path, *, part: str | None = None,
               seed: int | None = None) -> VerifyResult:
        graded = self.grade(instance.id, Path(workspace))
        return VerifyResult(passed=graded.valid, score=graded.score if graded.valid else 0.0,
                            details=graded.feedback, prediction=graded.feedback)

    def grade(self, item: str, workspace: Path) -> Graded:
        """Item ``item``'s grader on what its pass in ``workspace`` left."""
        role = self.roles.get(item)
        if role is None:
            return Graded(0.0, False, f"the problem has no item {item!r}")
        if role == "score":
            return self._score(workspace)
        program = workspace / PROGRAM
        if not program.is_file():
            return Graded(0.0, False, f"no {PROGRAM} was written")
        return self.problem.grade(role, program.read_text(encoding="utf-8"))

    def _score(self, workspace: Path) -> Graded:
        try:
            ran = json.loads((workspace / RUN_RESULT).read_text())
        except (OSError, ValueError) as exc:
            return Graded(0.0, False, f"the program's main() did not run: {exc}")
        if not isinstance(ran, dict) or not isinstance(ran.get("output"), dict):
            return Graded(0.0, False, str((ran or {}).get("error") or "the program's main() "
                                          "returned nothing readable"))
        return self.problem.grade("score", ran["output"])
