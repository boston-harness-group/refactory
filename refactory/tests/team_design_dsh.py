"""A stand-in for `dsh --profile headless` for the team's calls in a scripted design run of
``team_design/design`` (``test_team_design_mode.py``): it never reaches a provider.

A walker runs the ``team_build`` op in a child process, where a monkeypatched client does
not reach, so the test points the op's own model client at this script (``DSH_CLI``), as
``parity_dsh.py`` is pointed at for both runtimes. It reads the prompt on stdin and knows
which call it is from the worker receipt (``REFACTORY_WORKER_RECEIPT``'s ``node_id``):

- ``team_research``, ``team_strategize``, ``team_review``: the JSON each stage reads;
- ``team_build``: the build session, in its clone (its working directory): it fixes
  ``calc.py``, marked with the build's number, and replies with its rationale; the first
  build adds ``FAKE_TEAM_NOTE`` to the run's intent ledger first (``FAKE_TEAM_RUN``), as
  ``refactory steer --note ... --kind constraint`` would while the team builds;
- ``judge_val``: the pairwise judge, preferring the candidate marked ``# tidy``.

Every call is appended to ``FAKE_TEAM_LOG``: the node, the prompt, the working directory and
the worker receipt the client opened for it.
"""

from __future__ import annotations

import fcntl
import json
import os
import sys
from pathlib import Path

FIXED = "def add(a, b):\n    return a + b\n\n\ndef mul(a, b):\n    return a * b\n"
STAGES = {
    "team_research": lambda n: {"notes": [{"title": f"Note {n}",
                                           "body": "The tests call add and mul."}]},
    "team_strategize": lambda n: {"title": f"Strategy {n}", "approach": "Write add and mul.",
                                  "rationale": "Tests pass.", "differs_from": "No strategy yet."},
    "team_review": lambda n: {"diagnosis": f"Diagnosis {n}.", "keep": "The names.",
                              "next_steps": ["Mark it tidy."]},
}


def _node() -> str:
    path = os.environ.get("REFACTORY_WORKER_RECEIPT", "")
    try:
        receipt = json.loads(Path(path).read_text()) if path else {}
    except (OSError, ValueError):
        receipt = {}
    return str(receipt.get("node_id") or "") if isinstance(receipt, dict) else ""


def _log(record: dict) -> int:
    """Append ``record`` and return how many calls of its node came before it."""
    path = Path(os.environ["FAKE_TEAM_LOG"])
    with open(path, "a+", encoding="utf-8") as out:
        fcntl.flock(out, fcntl.LOCK_EX)
        out.seek(0)
        before = sum(1 for line in out if json.loads(line)["node"] == record["node"])
        out.write(json.dumps(record) + "\n")
    return before


def main() -> int:
    prompt = sys.stdin.read()
    node = _node()
    cwd = Path.cwd()
    number = _log({"node": node, "prompt": prompt, "cwd": str(cwd),
                   "receipt": os.environ.get("REFACTORY_WORKER_RECEIPT", "")}) + 1
    if node in STAGES:
        answer = json.dumps(STAGES[node](number))
    elif node == "team_build":
        note, run = os.environ.get("FAKE_TEAM_NOTE"), os.environ.get("FAKE_TEAM_RUN")
        if number == 1 and note and run:
            from refactory_dsh import steering

            steering.Ledger(Path(run)).note("constraint", note)
        if not os.environ.get("FAKE_TEAM_IDLE"):
            (cwd / "calc.py").write_text(f"{FIXED}\n\n# built by build {number}\n")
        answer = f"why build {number}"
    elif node == "judge_val":
        first, _, second = prompt.partition("## Candidate B")
        winner = "A" if "# tidy" in first else "B" if "# tidy" in second else "tie"
        answer = json.dumps({"winner": winner, "reason": "JUDGE-REASON"})
    else:
        print(f"team_design_dsh: no scripted answer for node {node!r}", file=sys.stderr)
        return 1
    sys.stdout.write(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
