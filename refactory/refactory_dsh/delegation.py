"""Decisions the person hands to the CEO, and takes back.

Without one, the CEO's words never decide (`reply.CEO_ACTIONS`). A person may hand a
decision over in their own words ("you decide on the design gate", "use your judgement for
the rest of this run"); that reply is read and applied with the person's authority, like
any other (`reply`), and recorded here. While a delegation covers a question, the CEO's
words may approve it, send it back, or answer a reply held there; each such act is said
back as done on the person's behalf, naming the delegation, and recorded in the ledger as
the CEO's, with the delegation's id. "I'll decide again" revokes every delegation.

A delegation's ``scope`` is:

- ``visit``: this one asking of the question (its round, `reply._round`); it lapses when the
  question is answered or put again;
- ``gate``: the question, every time it is asked, for the rest of the run;
- ``run``: every question, for the rest of the run.

Decisions between questions -- a pause, a draft, carrying on -- stay the person's.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

#: Where a run keeps its delegations, one JSON object per line, the latest per id current.
LOG = Path(".refactory") / "delegations.jsonl"

#: How far a delegation reaches.
SCOPES: tuple[str, ...] = ("visit", "gate", "run")


@dataclass
class Delegation:
    scope: str
    gate: str = ""
    round: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    #: The reply that gave it (`reply.Reading.id`), and the one that took it back.
    given_by: str = ""
    revoked_by: str = ""
    revoked_at: str = ""

    def covers(self, gate: str, round_: str) -> bool:
        """Whether this delegation lets the CEO decide at ``gate`` in ``round_``."""
        if self.revoked_at or not gate:
            return False
        if self.scope == "run":
            return True
        if self.scope == "gate":
            return self.gate == gate
        return self.gate == gate and self.round == round_

    def describe(self) -> str:
        """Plain words for where it applies, and since when."""
        since = self.at[11:16] if len(self.at) >= 16 else self.at
        if self.scope == "run":
            return f"every question for the rest of the run (since {since})"
        if self.scope == "gate":
            return f"{self.gate}, every time it is asked (since {since})"
        return f"{self.gate}, this time it is asked (since {since})"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _save(run_root: Path, delegation: Delegation) -> None:
    path = Path(run_root) / LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(delegation.to_dict()) + "\n")


def all_of(run_root: Path) -> list[Delegation]:
    """Every delegation of the run, each in its latest state."""
    path = Path(run_root) / LOG
    if not path.is_file():
        return []
    latest: dict[str, Delegation] = {}
    known = set(Delegation.__dataclass_fields__)
    for line in path.read_text().splitlines():
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if isinstance(data, dict) and data.get("id"):
            latest[str(data["id"])] = Delegation(**{k: v for k, v in data.items() if k in known})
    return list(latest.values())


def active(run_root: Path) -> list[Delegation]:
    """The delegations not taken back."""
    return [d for d in all_of(run_root) if not d.revoked_at]


def covering(run_root: Path, gate: str, round_: str) -> Delegation | None:
    """The delegation that lets the CEO decide at ``gate`` in ``round_``, if one does."""
    return next((d for d in reversed(active(run_root)) if d.covers(gate, round_)), None)


def give(run_root: Path, scope: str, gate: str, round_: str, *, reply_id: str) -> Delegation:
    if scope not in SCOPES:
        raise ValueError(f"unknown delegation scope {scope!r}")
    if scope != "run" and not gate:
        raise ValueError("a question to hand over is needed for that")
    delegation = Delegation(scope=scope, gate=gate if scope != "run" else "",
                            round=round_ if scope == "visit" else "", given_by=reply_id)
    _save(run_root, delegation)
    return delegation


def revoke(run_root: Path, *, reply_id: str) -> list[Delegation]:
    """Take every active delegation back; the ones taken back."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    taken = active(run_root)
    for delegation in taken:
        delegation.revoked_at, delegation.revoked_by = now, reply_id
        _save(run_root, delegation)
    return taken


__all__ = ["Delegation", "LOG", "SCOPES", "active", "all_of", "covering", "give", "revoke"]
