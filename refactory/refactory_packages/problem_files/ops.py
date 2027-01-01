"""The operations a generated pack's mode calls (`mode.program_graph`).

- ``place`` writes the candidate program, the ``program`` knob, as program.py;
- ``run`` (a ``score`` problem's only) runs program.py's ``main()`` sealed, with the
  problem's FILES beside it (`kit.run_harness`), and writes what it returned, or why it
  did not, as ``run_result.json``, which the Task's ``score`` grader reads;
- ``finish`` publishes the item scores as the run's score, as discovery-math's does.
"""

from __future__ import annotations

from typing import Any

from refactory_packages.problem_files import kit
from refactory_packages.problem_files.task import PROGRAM, RUN_RESULT

#: Runs program.py's ``main()`` -- or ``main(inp)``, given ``{}`` -- and writes the dict it
#: returns as out.json; discovery-math's ``{"files": {"construction.json": ...}}`` form is
#: read as that file's JSON. Swarm's ``_runner.py``, after the determinism prelude.
RUN_MAIN = kit.DETERMINISM_PRELUDE + r'''
import importlib.util as _ilu, inspect as _inspect, json as _json
_spec = _ilu.spec_from_file_location("candidate", "program.py")
_module = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_module)
_main = getattr(_module, "main", None)
if _main is None:
    raise SystemExit("program defines no main()")
_result = _main({}) if _inspect.signature(_main).parameters else _main()
if isinstance(_result, dict) and isinstance(_result.get("files"), dict):
    _text = _result["files"].get("construction.json")
    _result = _json.loads(_text) if isinstance(_text, str) else _text
if not isinstance(_result, dict):
    raise SystemExit(f"main() returned {type(_result).__name__}, expected a dict")
with open("out.json", "w") as _fh:
    _json.dump(_result, _fh)
'''


def place(ctx: Any) -> dict[str, Any]:
    """Write the ``program`` knob as program.py."""
    ctx.write_text(PROGRAM, str(ctx.knob("program", "") or ""))
    return {}


def run(ctx: Any) -> dict[str, Any]:
    """Run program.py's ``main()`` sealed, for an item whose grader reads what it returns,
    with every other file the node reads beside it (the problem's FILES), within the item's
    ``timeout_s``; write ``run_result.json``: ``{"output": <the dict>}``, or ``{"error":
    <why>}``, or ``{"skipped": <why>}`` for an item graded on the program's source."""
    item = ctx.read_json("current_item.json", {}) or {}
    if not item.get("runs_main"):
        ctx.write_json(RUN_RESULT, {"skipped": "this item's grader reads the program's source"})
        return {}
    files = {name: ctx.path(name).read_bytes() for name in ctx.declared_reads
             if name not in (PROGRAM, "current_item.json") and ctx.exists(name)}
    limit = int(item.get("timeout_s") or 0) or None
    output, error = kit.run_harness(ctx.read_text(PROGRAM), RUN_MAIN, files,
                                    **({"timeout_s": limit} if limit else {}))
    if error:
        why = error if error.startswith("timed out") else f"program failed: {error}"
        ctx.write_json(RUN_RESULT, {"error": why})
    elif not isinstance(output, dict):
        ctx.write_json(RUN_RESULT, {"error": "main() returned nothing readable"})
    else:
        ctx.write_json(RUN_RESULT, {"output": output})
    return {}


def finish(ctx: Any) -> dict[str, Any]:
    """Publish the item scores as the run's score."""
    ctx.write_json("result.json", {"done": True})
    return {"score": 1.0}
