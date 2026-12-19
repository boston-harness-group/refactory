"""A mode's contract: what it takes, gives, needs, and whether it is scored.

Generated from a Mode class and its Task, never written by hand.  The contract
is a frozen snapshot of the mode's public surface — what another mode, a chain,
or a person can rely on.

``Contract.from_mode`` is the single entry point.  ``classify`` compares two
contracts and says whether the change is compatible, breaking, or the same.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .graph import Graph, Node
from .mode import Mode


# ── small value types ────────────────────────────────────────────────────

@dataclass(frozen=True)
class Take:
    """A file or fact the mode needs from outside it."""

    name: str
    kind: str  # "file" or "fact"
    required: bool
    format: str  # from extension or Port media_type; "" when unknown
    source: str = ""  # "item" when provided by the data node's item setup


@dataclass(frozen=True)
class Give:
    """A file or fact the mode produces."""

    name: str
    format: str
    published: bool  # True when the mode declares a Port for it


# ── format helpers ───────────────────────────────────────────────────────

#: Every format a card can show for a file: the media types a port may declare for it (the
#: first is the one the package check's advice gives, `package_contract`), then the file
#: extensions that say it when no known media type does. The one list both read, so
#: following the advice always gives the card that format.
FORMATS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "json": (("application/json",), (".json",)),
    "jsonl": (("application/x-ndjson",), (".jsonl",)),
    "csv": (("text/csv",), (".csv",)),
    "text": (("text/plain",), (".txt",)),
    "markdown": (("text/markdown",), (".md",)),
    "yaml": (("application/yaml", "text/yaml"), (".yaml", ".yml")),
    "xml": (("application/xml", "text/xml"), (".xml",)),
    "html": (("text/html",), (".html",)),
    "python": (("text/x-python",), (".py",)),
    "javascript": (("text/javascript",), (".js",)),
    "typescript": (("text/x-typescript",), (".ts",)),
    "toml": (("application/toml",), (".toml",)),
    "patch": (("text/x-diff", "text/x-patch"), (".patch", ".diff")),
}

_EXT_FORMAT: dict[str, str] = {
    ext: fmt for fmt, (_, exts) in FORMATS.items() for ext in exts}

_MEDIA_FORMAT: dict[str, str] = {
    media: fmt for fmt, (medias, _) in FORMATS.items() for media in medias}

#: The media type a port declares for each format (its first in `FORMATS`).
PORT_MEDIA: dict[str, str] = {
    fmt: medias[0] for fmt, (medias, _) in FORMATS.items() if medias}


def _format_of(name: str, media_type: str = "") -> str:
    if media_type:
        found = _MEDIA_FORMAT.get(media_type, "")
        if found:
            return found
    suffix = Path(name).suffix.lower()
    return _EXT_FORMAT.get(suffix, "")


# ── the contract ─────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Contract:
    """The v1 card for one mode, generated from its code."""

    mode_id: str
    takes: tuple[Take, ...]
    gives: tuple[Give, ...]
    item: dict[str, Any]
    needs: dict[str, Any]
    scored: bool
    version: dict[str, Any]
    #: What the mode's score measures, as its Tasks (or the mode itself, with no
    #: Task-bound data pass) declare it (`refactory_dsh.objective.card`): ``metrics``
    #: (each with its direction and component names), ``constraints`` and the
    #: ``objective`` (primary and limits). Empty when nothing is declared.
    measures: dict[str, Any] = field(default_factory=dict)

    # ── generation ────────────────────────────────────────────────────

    @classmethod
    def from_mode(
        cls,
        mode_cls: type[Mode],
        package_name: str,
        *,
        package_root: Path | None = None,
    ) -> "Contract":
        mode = mode_cls()
        graph = mode.graph()
        mode_id = f"{package_name}/{mode_cls.name}"

        takes = _derive_takes(graph, mode)
        gives = _derive_gives(graph, mode)
        item = _derive_item(graph, mode_cls)
        needs = _derive_needs(graph, mode, mode_cls, package_root)
        scored = mode.is_scored()
        measures = _derive_measures(mode, mode_cls) if scored else {}

        card_data = _canonical(mode_id, takes, gives, item, needs, scored, measures)
        card_hash = hashlib.sha256(
            json.dumps(card_data, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

        return cls(
            mode_id=mode_id,
            takes=takes,
            gives=gives,
            item=item,
            needs=needs,
            scored=scored,
            version={"contract": 1, "sha256": card_hash},
            measures=measures,
        )

    # ── serialisation ─────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode_id,
            "takes": [
                {k: v for k, v in [("name", t.name), ("kind", t.kind), ("required", t.required),
                                    ("format", t.format), ("from", t.source)] if v != ""}
                for t in self.takes
            ],
            "gives": [
                {"name": g.name, "format": g.format, "published": g.published}
                for g in self.gives
            ],
            "item": self.item,
            "needs": self.needs,
            "scored": self.scored,
            **self.measures,
            "version": self.version,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=False)

    def to_plain(self) -> str:
        lines: list[str] = []
        lines.append(f"Contract for {self.mode_id}")
        lines.append("")

        # Takes
        lines.append("Takes:")
        if self.takes:
            for t in self.takes:
                req = "required" if t.required else "optional"
                fmt = f" ({t.format})" if t.format else ""
                src = f" [from {t.source}]" if t.source else ""
                lines.append(f"  {t.name}: {t.kind}, {req}{fmt}{src}")
        else:
            lines.append("  (none)")
        lines.append("")

        # Gives
        lines.append("Gives:")
        if self.gives:
            for g in self.gives:
                fmt = f" ({g.format})" if g.format else ""
                pub = " [published]" if g.published else ""
                lines.append(f"  {g.name}{fmt}{pub}")
        else:
            lines.append("  (none)")
        lines.append("")

        # Item
        lines.append("Item:")
        item_fields = self.item.get("fields")
        if isinstance(item_fields, list) and item_fields:
            lines.append(f"  fields: {', '.join(item_fields)}")
        elif isinstance(item_fields, list):
            lines.append("  (no item fields)")
        elif item_fields is None:
            lines.append("  (no data pass)")
        else:
            lines.append("  undeclared")
        lines.append("")

        # Needs
        lines.append("Needs:")
        if self.needs:
            for key, value in sorted(self.needs.items()):
                if isinstance(value, list):
                    lines.append(f"  {key}: {', '.join(str(v) for v in value)}")
                elif isinstance(value, bool):
                    if value:
                        lines.append(f"  {key}")
                else:
                    lines.append(f"  {key}: {value}")
        else:
            lines.append("  (none)")
        lines.append("")

        # Scored
        lines.append(f"Scored: {'yes' if self.scored else 'no'}")
        lines.append("")

        # What the score measures: only a scored mode has anything to declare.
        if self.scored:
            lines += self._measures_plain()

        # Version
        lines.append(f"Version: contract {self.version['contract']}, {self.version['sha256'][:12]}")
        return "\n".join(lines)


    def _measures_plain(self) -> list[str]:
        """The card's ``Metrics:``, ``Constraints:`` and ``Objective:`` sections."""
        metrics = self.measures.get("metrics")
        if not metrics:
            return ["Metrics:", "  undeclared", ""]
        lines = ["Metrics:"]
        for name, metric in metrics.items():
            parts = metric.get("components") or []
            lines.append(f"  {name}: {metric['direction']}"
                         + (f" (components: {', '.join(parts)})" if parts else ""))
        lines += ["", "Constraints:"]
        lines += [f"  {name}" for name in self.measures.get("constraints") or []] or ["  (none)"]
        objective = self.measures["objective"]
        limits = ", ".join(f"{name} {bound:g}" for name, bound in objective["limits"].items())
        lines += ["", "Objective:", f"  maximize {objective['primary']}"
                  + (f"; limits: {limits}" if limits else "; no limits"), ""]
        return lines


# ── derivation helpers ───────────────────────────────────────────────────

_BOOKKEEPING_FILES = frozenset({
    "current_item.json",
    ".item_record.json",
    ".done",
    ".done.json",
})


def _derive_takes(graph: Graph, mode: Mode) -> tuple[Take, ...]:
    """Files and facts the mode needs from outside it.

    takes = (a) every file a data node writes for the item (excluding
    framework bookkeeping), marked ``source="item"``, plus (b) any read
    no node writes, plus (c) facts ops take as inputs that no node
    produces.  Required = data-node writes and required_reads.
    """
    non_data_writes: set[str] = set()
    data_writes: set[str] = set()
    all_produces: set[str] = set()
    all_reads: set[str] = set()
    all_inputs: set[str] = set()
    required_reads: set[str] = set()

    for node in graph.nodes.values():
        if node.kind == "data":
            data_writes.update(node.writes)
        else:
            non_data_writes.update(node.writes)
        all_produces.update(node.produces)
        all_reads.update(node.reads)
        all_inputs.update(node.inputs)
        required_reads.update(node.required_reads)

    port_map = {p.path: p for p in mode.port_declarations()}

    takes: list[Take] = []

    # (a) Item files: data-node writes minus bookkeeping.
    item_files = sorted(data_writes - _BOOKKEEPING_FILES)
    for name in item_files:
        fmt = _format_of(name, port_map[name].media_type if name in port_map else "")
        takes.append(Take(name=name, kind="file", required=True, format=fmt, source="item"))

    # (b) External reads: files any node reads that no non-data node writes
    #     and that are not already listed as item files.
    external_reads = sorted(all_reads - non_data_writes - data_writes)
    for name in external_reads:
        is_required = name in required_reads
        fmt = _format_of(name, port_map[name].media_type if name in port_map else "")
        takes.append(Take(name=name, kind="file", required=is_required, format=fmt))

    # (c) External inputs: facts ops take that no node produces.
    external_inputs = sorted(all_inputs - all_produces)
    for name in external_inputs:
        takes.append(Take(name=name, kind="fact", required=True, format=""))

    return tuple(takes)


def _derive_gives(graph: Graph, mode: Mode) -> tuple[Give, ...]:
    """Files the mode writes and facts it produces."""
    all_writes: set[str] = set()
    all_produces: set[str] = set()
    all_reads: set[str] = set()

    for node in graph.nodes.values():
        all_writes.update(node.writes)
        all_produces.update(node.produces)
        all_reads.update(node.reads)

    port_paths = {p.path for p in mode.port_declarations()}
    port_map = {p.path: p for p in mode.port_declarations()}

    gives: list[Give] = []
    # Files: everything any node writes
    for name in sorted(all_writes):
        pub = name in port_paths
        media = port_map[name].media_type if name in port_map else ""
        gives.append(Give(name=name, format=_format_of(name, media), published=pub))

    # Facts: everything any node produces (these are outputs too)
    for name in sorted(all_produces):
        gives.append(Give(name=name, format="", published=False))

    return tuple(gives)


def _derive_item(graph: Graph, mode_cls: type[Mode]) -> dict[str, Any]:
    """The item fields when the mode runs per item."""
    data_nodes = [n for n in graph.nodes.values() if n.kind == "data" and n.task_ref]
    if not data_nodes:
        return {"fields": None}

    from ..shielded_package import CARD_ITEM_ATTRIBUTE
    from ..task import Task, _task_class

    # A mode whose package runs behind the shield: its Tasks are read there, not here.
    shielded = getattr(mode_cls, CARD_ITEM_ATTRIBUTE, None)
    if shielded is not None:
        return {"fields": shielded()["fields"]}

    item_fields_all: list[str] = []
    any_declared = False
    for dn in data_nodes:
        task_cls = _task_class(dn.task_ref)
        if task_cls is None:
            continue
        if any("item_fields" in c.__dict__ for c in task_cls.__mro__
               if c is not Task):
            any_declared = True
        declared = tuple(getattr(task_cls, "item_fields", ()) or ())
        grader = set(getattr(task_cls, "grader_fields", ()) or ())
        item_fields_all.extend(f for f in declared if f not in grader)

    if item_fields_all:
        return {"fields": list(dict.fromkeys(item_fields_all))}
    if any_declared:
        return {"fields": []}
    return {"fields": "undeclared"}


def _derive_measures(mode: Mode, mode_cls: type[Mode]) -> dict[str, Any]:
    """What the mode's score measures, for the card (`refactory_dsh.objective.card`): the
    declaration of its Tasks, or its own with no Task-bound data pass; a mode behind the
    shield answers there (`objective.of_mode`). ``{}`` when nothing is declared."""
    from .. import objective

    return objective.card(objective.of_mode(mode_cls, mode.state_dict()))


def _derive_needs(
    graph: Graph,
    mode: Mode,
    mode_cls: type[Mode],
    package_root: Path | None,
) -> dict[str, Any]:
    """What the mode requires to run."""
    needs: dict[str, Any] = {}

    # model: when any agent node exists
    if any(n.kind == "agent" for n in graph.nodes.values()):
        needs["model"] = True

    # tools: from tool_policy and node tools
    all_tools: set[str] = set()
    for node in graph.nodes.values():
        all_tools.update(node.tools)
    # Include roles that are non-default
    roles: set[str] = set()
    for node in graph.nodes.values():
        if node.kind == "agent" and node.role and node.role != "ceo":
            roles.add(node.role)
    if all_tools:
        needs["tools"] = sorted(all_tools)
    if roles:
        needs["roles"] = sorted(roles)

    # network: from the package's NETWORK = True declaration
    if package_root is not None:
        from refactory_dsh.run_confine import declares_network
        if declares_network(package_root):
            needs["network"] = True

    # secrets: from the package's secrets opt-in
    if package_root is not None:
        from refactory_dsh.secrets import declared as secrets_declared
        secret_names = secrets_declared(package_root)
        if secret_names:
            needs["secrets"] = list(secret_names)

    # writes_outside_workdir: from mode class attribute
    writes_outside = getattr(mode_cls, "writes_outside_workdir", None)
    if writes_outside:
        needs["writes_outside_workdir"] = writes_outside
    elif getattr(mode_cls, "output_scope", ()):
        needs["writes_outside_workdir"] = "repo"

    # Extra needs declared by the mode class
    extra = getattr(mode_cls, "contract_needs", None)
    if isinstance(extra, dict):
        for key, value in extra.items():
            if key not in needs:
                needs[key] = value

    return needs


def _canonical(
    mode_id: str,
    takes: tuple[Take, ...],
    gives: tuple[Give, ...],
    item: dict[str, Any],
    needs: dict[str, Any],
    scored: bool,
    measures: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The canonical JSON structure used for hashing. What the score measures is part of
    it when the mode declares it, so a card that declares nothing hashes as before."""
    return {
        **(measures or {}),
        "mode": mode_id,
        "takes": [
            {k: v for k, v in [("name", t.name), ("kind", t.kind), ("required", t.required),
                                ("format", t.format), ("from", t.source)] if v != ""}
            for t in takes
        ],
        "gives": [
            {"name": g.name, "format": g.format, "published": g.published}
            for g in gives
        ],
        "item": item,
        "needs": needs,
        "scored": scored,
    }


# ── classify ─────────────────────────────────────────────────────────────

def classify(
    old: Contract, new: Contract
) -> tuple[str, list[str]]:
    """Compare two contracts and return ``(verdict, reasons)``.

    ``verdict`` is one of ``"same"``, ``"compatible"`` or ``"breaking"``.

    Breaking: a take removed, optional made required, a give removed or renamed,
    a format changed, a new required take, or a new need.

    Compatible: a new optional take, a new give, or becoming scored.
    """
    reasons: list[str] = []
    breaking = False
    compatible = False

    old_takes = {t.name: t for t in old.takes}
    new_takes = {t.name: t for t in new.takes}
    old_gives = {g.name: g for g in old.gives}
    new_gives = {g.name: g for g in new.gives}
    old_needs = old.needs
    new_needs = new.needs

    # Takes removed
    for name in sorted(set(old_takes) - set(new_takes)):
        reasons.append(f"take removed: {name}")
        breaking = True

    # Takes: required/optional changes
    for name in sorted(set(old_takes) & set(new_takes)):
        if not old_takes[name].required and new_takes[name].required:
            reasons.append(f"take made required: {name}")
            breaking = True
        elif old_takes[name].required and not new_takes[name].required:
            reasons.append(f"take made optional: {name}")
            compatible = True
        if old_takes[name].format and new_takes[name].format and old_takes[name].format != new_takes[name].format:
            reasons.append(f"take format changed: {name} ({old_takes[name].format} -> {new_takes[name].format})")
            breaking = True

    # New takes
    for name in sorted(set(new_takes) - set(old_takes)):
        if new_takes[name].required:
            reasons.append(f"new required take: {name}")
            breaking = True
        else:
            reasons.append(f"new optional take: {name}")
            compatible = True

    # Gives removed
    for name in sorted(set(old_gives) - set(new_gives)):
        reasons.append(f"give removed: {name}")
        breaking = True

    # Give format changed
    for name in sorted(set(old_gives) & set(new_gives)):
        if old_gives[name].format and new_gives[name].format and old_gives[name].format != new_gives[name].format:
            reasons.append(f"give format changed: {name} ({old_gives[name].format} -> {new_gives[name].format})")
            breaking = True

    # New gives
    for name in sorted(set(new_gives) - set(old_gives)):
        reasons.append(f"new give: {name}")
        compatible = True

    # Needs added
    for key in sorted(set(new_needs) - set(old_needs)):
        reasons.append(f"new need: {key}")
        breaking = True

    # Needs removed (compatible)
    for key in sorted(set(old_needs) - set(new_needs)):
        reasons.append(f"need removed: {key}")
        compatible = True

    # Need value changes
    for key in sorted(set(old_needs) & set(new_needs)):
        old_val, new_val = old_needs[key], new_needs[key]
        if old_val == new_val:
            continue
        if isinstance(old_val, list) and isinstance(new_val, list):
            added = sorted(set(new_val) - set(old_val))
            removed = sorted(set(old_val) - set(new_val))
            if added:
                reasons.append(f"need value added in {key}: {added}")
                breaking = True
            if removed:
                reasons.append(f"need value removed in {key}: {removed}")
                compatible = True
        else:
            reasons.append(f"need value changed: {key} ({old_val!r} -> {new_val!r})")
            breaking = True

    # What the score measures
    was, now = old.measures, new.measures
    if was != now:
        old_primary = (was.get("objective") or {}).get("primary")
        new_primary = (now.get("objective") or {}).get("primary")
        if old_primary and old_primary != new_primary:
            reasons.append(f"primary metric changed: {old_primary} -> {new_primary or 'none'}")
            breaking = True
        else:
            reasons.append("declared metrics, constraints or limits changed")
            compatible = True

    # Becoming scored
    if not old.scored and new.scored:
        reasons.append("became scored")
        compatible = True
    if old.scored and not new.scored:
        reasons.append("became unscored")
        breaking = True

    if breaking:
        return "breaking", reasons
    if compatible:
        return "compatible", reasons
    if reasons:
        return "compatible", reasons
    return "same", []
