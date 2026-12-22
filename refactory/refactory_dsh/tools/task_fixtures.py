"""Record and check per-Task behavioural fixtures.

Usage::

    python -m refactory_dsh.tools.task_fixtures record \\
        --task MODULE:Class --out FILE \\
        [--parts train val test] [--seeds 0 1] \\
        [--cases DIR] [--raw]

    python -m refactory_dsh.tools.task_fixtures check FILE \\
        [--task MODULE:Class] [--cases DIR]

``record`` builds a fixture capturing the Task's declarations, item ordering per
part/seed, per-item views and verify results.  ``check`` loads a recorded fixture
and re-derives every value, exiting non-zero with a readable diff on mismatch.

Values are stored as sha256 digests of their canonical JSON by default; ``--raw``
stores full values instead (use only for repo-shipped tasks whose content is public).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Canonical JSON and digest helpers
# ---------------------------------------------------------------------------

def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _store(value: Any, *, raw: bool) -> Any:
    return value if raw else _digest(value)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


_REPO_ROOT: Path | None = None

def _repo_root() -> Path:
    global _REPO_ROOT
    if _REPO_ROOT is None:
        p = Path(__file__).resolve()
        while p != p.parent:
            if (p / ".git").exists() or (p / "refactory").is_dir():
                _REPO_ROOT = p
                break
            p = p.parent
        if _REPO_ROOT is None:
            _REPO_ROOT = Path.cwd()
    return _REPO_ROOT


def _rel_path(p: str | None) -> str | None:
    """Absolute path → repo-relative string; None stays None."""
    if p is None:
        return None
    normed = os.path.abspath(p)
    rr = str(_repo_root())
    if normed.startswith(rr + os.sep) or normed == rr:
        try:
            return str(Path(normed).relative_to(rr))
        except ValueError:
            pass
    for env in _DATA_ENVS:
        val = os.environ.get(env, "")
        if val:
            abs_val = os.path.abspath(val)
            if normed.startswith(abs_val + os.sep) or normed == abs_val:
                return f"${{{env}}}{normed[len(abs_val):]}"
    return p


def _relativise(value: Any) -> Any:
    """Walk a JSON-like value and replace absolute paths with repo-relative ones."""
    if isinstance(value, str) and os.sep in value and os.path.isabs(value):
        return _rel_path(value)
    if isinstance(value, dict):
        return {k: _relativise(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_relativise(v) for v in value]
    return value


_DATA_ENVS = ("SB_DATA", "SB_MANIFEST", "SB2_DATA", "SB2_MANIFEST",
              "LIVEMATH_DATA_PATH")


def _normalize_secret(s: str) -> str:
    """Strip volatile path prefixes so grader-secret digests are path-independent."""
    for env in _DATA_ENVS:
        val = os.environ.get(env, "")
        if val and val in s:
            s = s.replace(val, f"${{{env}}}")
    rr = str(_repo_root())
    if rr in s:
        s = s.replace(rr, "${REPO}")
    return s


# ---------------------------------------------------------------------------
# Graph and workdir plumbing (built once)
# ---------------------------------------------------------------------------

def _build_graph(task_ref: str) -> tuple[Any, dict[str, Any]]:
    """Build a graph and its state dict once; return (graph, state)."""
    from refactory_dsh import nn
    from refactory_dsh.nn.executor import CURRENT_ITEM

    graph = nn.Graph()
    graph.add(nn.Node(
        "data", "data", subgraph_entry="work", subgraph_exit="work",
        writes=(CURRENT_ITEM,), produces=("item_scores",), task_ref=task_ref,
    ))
    graph.add(nn.Node("work", "op", call="loop_ops:noop", reads=(CURRENT_ITEM,)))
    graph.connect("data", "work")
    state = {"graph": graph.to_state()}
    return graph, state


def _make_workdir(tmpdir: Path, state: dict[str, Any]) -> tuple[Path, Any]:
    """Create a minimal run directory wired to *task_ref* and return (workdir, node)."""
    from refactory_dsh import lowering
    from refactory_dsh.items import data_node

    workdir = Path(tmpdir) / "run"
    workdir.mkdir(parents=True, exist_ok=True)
    lowering.write_declarations(state, workdir)
    node = data_node(workdir, "data")
    return workdir, node


# ---------------------------------------------------------------------------
# The single place that reads Task class attributes.
#
# Every fixture field that comes from the Task class (not from the runtime's
# load_items / command_begin / command_end) is read HERE.  When the Task →
# Dataset migration lands, this function is the only code that must be updated.
# ---------------------------------------------------------------------------

def _declared_contract(task_ref: str) -> dict[str, Any]:
    """Class-level declarations, the only direct Task-class access.

    Records only what the Task *declares* — never resolved paths, discovered
    binaries or computed summaries.
    """
    from refactory_dsh.task import _task_class, checked_item_files

    cls = _task_class(task_ref)
    if cls is None:
        raise ValueError(f"cannot resolve task ref {task_ref!r}")

    te = getattr(cls, "tool_environment", None)
    te_dict: Any = None
    if te is not None:
        te_dict = {
            "summary": te.summary,
            "packages": [list(p) for p in te.packages],
            "private_tmp": te.private_tmp,
            "has_hidden": te.hidden is not None,
            "has_reads": te.reads is not None,
        }
        if te.commands is not None:
            try:
                te_dict["command_names"] = sorted(te.commands())
            except Exception:
                te_dict["command_names"] = []

    return {
        "graded_files": list(getattr(cls, "graded_files", ()) or ()),
        "item_files": dict(checked_item_files(cls)),
        "tool_environment": te_dict,
        "grader_fields": list(getattr(cls, "grader_fields", ()) or ()),
        "item_metadata": list(getattr(cls, "item_metadata", ()) or ()),
        "item_context": list(getattr(cls, "item_context", ()) or ()),
        # What the Task says it measures (`objective.declaration`); None for none.
        "objective": _declared_objective(cls),
    }


def _declared_objective(cls: Any) -> Any:
    from refactory_dsh import objective

    declared = objective.declaration(cls)
    return declared.to_dict() if declared is not None else None


# ---------------------------------------------------------------------------
# Part/seed helpers
# ---------------------------------------------------------------------------

_TIMING_KEYS = frozenset({"duration_s", "elapsed_s", "limit_s"})


def _write_parts_manifest(workdir: Path, items: list[dict[str, Any]]) -> None:
    """Write a deterministic parts.json with train/val/test."""
    from refactory_dsh.task import split_to_manifest
    split_to_manifest(workdir, items, holdout=0.3, val_fraction=0.5)


def _write_subset(workdir: Path, part: str, seed: int) -> None:
    from refactory_dsh.task import write_subset, DEFAULT_HOLDOUT
    write_subset(workdir, part, DEFAULT_HOLDOUT, seed=seed)


def _load_all_items(node: Any, workdir: Path) -> list[dict[str, Any]]:
    """Load all items (no part filter) for partitioning."""
    from refactory_dsh.nn.executor.items import load_items

    subset = workdir / "subset.json"
    if subset.exists():
        subset.unlink()
    manifest = workdir / "parts.json"
    if manifest.exists():
        manifest.unlink()
    return load_items(node, workdir)


def _load_items_for_part_seed(
    node: Any, workdir: Path, part: str, seed: int,
) -> list[dict[str, Any]]:
    """Load items for a specific part and seed, with subset.json written."""
    from refactory_dsh.nn.executor.items import load_items

    _write_subset(workdir, part, seed)
    return load_items(node, workdir)


# ---------------------------------------------------------------------------
# Case loading with requirements and per-seed overrides
# ---------------------------------------------------------------------------

def _check_requires(requires: list[str]) -> str | None:
    """Return the first missing requirement, or None if all are met."""
    for req in requires:
        if req == "javac":
            from refactory_packages.java_build_pack.tasks import java_bin
            if java_bin() is None:
                return req
        elif shutil.which(req) is None:
            return req
    return None


def _case_requires(case_dir: Path) -> list[str]:
    """Read the requires list from case.json, if it exists."""
    meta = case_dir / "case.json"
    if meta.is_file():
        data = json.loads(meta.read_text())
        return data.get("requires", [])
    return []


def _case_files(case_dir: Path) -> dict[str, Path]:
    """Collect all files in a case dir, excluding case.json."""
    files: dict[str, Path] = {}
    for f in case_dir.rglob("*"):
        if f.is_file() and f.name != "case.json":
            files[str(f.relative_to(case_dir))] = f
    return files


def _load_cases(
    cases_dir: Path | None, item_id: str, seed: int,
) -> dict[str, tuple[dict[str, Path], list[str]]]:
    """Load cases for an item, with per-seed overrides.

    Returns ``{case_name: (files, requires)}``; a ``seed_<n>/<case>`` dir
    overrides ``<case>``.
    """
    if cases_dir is None or not cases_dir.is_dir():
        return {}
    item_dir = cases_dir / item_id
    if not item_dir.is_dir():
        return {}
    out: dict[str, tuple[dict[str, Path], list[str]]] = {}
    for case in sorted(item_dir.iterdir()):
        if not case.is_dir() or case.name.startswith("seed_"):
            continue
        files = _case_files(case)
        if files:
            out[case.name] = (files, _case_requires(case))
    seed_dir = item_dir / f"seed_{seed}"
    if seed_dir.is_dir():
        for case in sorted(seed_dir.iterdir()):
            if not case.is_dir():
                continue
            files = _case_files(case)
            if files:
                out[case.name] = (files, _case_requires(case))
    return out


# ---------------------------------------------------------------------------
# Per-item view
# ---------------------------------------------------------------------------

def _item_view(
    node: Any, workdir: Path,
    index: int, state: dict[str, Any],
    contract: dict[str, Any], *, raw: bool,
) -> dict[str, Any]:
    """Record one item's view from the runtime's command_begin/end output."""
    from refactory_dsh.items import PASS_RECORD, command_begin, command_end
    from refactory_dsh.nn.executor import CURRENT_ITEM
    from refactory_dsh.task import item_metadata_reader

    begin_result = command_begin(node, workdir, index)
    pass_dir = Path(begin_result.get("pass_dir", ""))

    current_item_path = pass_dir / CURRENT_ITEM
    if current_item_path.exists():
        current_item = json.loads(current_item_path.read_text())
    else:
        current_item = {}
    current_item = _relativise(current_item)

    begin_info = {k: _relativise(v) for k, v in begin_result.items()
                  if k != "pass_dir"}

    item_files_recorded: dict[str, str] = {}
    for role, rel in contract.get("item_files", {}).items():
        fp = pass_dir / rel
        if fp.exists():
            item_files_recorded[role] = _file_sha256(fp)

    try:
        command_end(node, workdir, index)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        pass
    record_path = pass_dir / PASS_RECORD
    record = json.loads(record_path.read_text()) if record_path.exists() else {}

    meta_reader = item_metadata_reader(state)
    ctx_reader = item_metadata_reader(state, context=True)
    item_meta = meta_reader(record) if meta_reader else {}
    item_context = ctx_reader(record) if ctx_reader else {}

    return {
        "current_item": _store(current_item, raw=raw),
        "begin": _store(begin_info, raw=raw),
        "item_files": item_files_recorded,
        "item_meta": _store(item_meta, raw=raw) if item_meta else {},
        "item_context": _store(item_context, raw=raw) if item_context else {},
    }


# ---------------------------------------------------------------------------
# Verify
# ---------------------------------------------------------------------------

def _verify_case(
    node: Any, workdir: Path,
    index: int, case_files: dict[str, Path] | None, *, raw: bool,
) -> Any:
    """Run verify for one item and return the digested record."""
    from refactory_dsh.items import command_begin, command_end

    begin_result = command_begin(node, workdir, index)
    pass_dir_str = begin_result.get("pass_dir")
    if not pass_dir_str:
        return _store({"passed": False, "score": 0.0, "error_kind": "no_pass_dir"}, raw=raw)

    pass_dir = Path(pass_dir_str)
    if case_files:
        for name, src in case_files.items():
            dst = pass_dir / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(src), str(dst))

    try:
        end_result = command_end(node, workdir, index)
    except Exception as exc:
        return _store({
            "passed": False, "score": 0.0,
            "error_kind": "runtime_error",
            "error_class": type(exc).__name__,
            "error_message": str(exc)[:300],
        }, raw=raw)

    record = {k: v for k, v in end_result.items() if k not in _TIMING_KEYS}
    record.pop("exchanges", None)
    record.pop("steps", None)
    record.pop("metadata", None)
    record = _relativise(record)
    return _store(record, raw=raw)


# ---------------------------------------------------------------------------
# Grader secrets
# ---------------------------------------------------------------------------

def _grader_secrets_digest(state: dict[str, Any]) -> list[str]:
    from refactory_dsh.task import grader_secrets

    secrets = grader_secrets(state, part="train")
    return sorted(hashlib.sha256(_normalize_secret(s).encode()).hexdigest()
                  for s in secrets)


def _recalc_mode(task_ref: str) -> str | None:
    """Detect recalc mode: ``"stand-in"`` or ``"real"``, or None when N/A.

    Records the mode only when the Task's module imports the recalc module
    (structural check, not a string match on the task_ref).
    """
    from refactory_dsh.task import _task_class

    cls = _task_class(task_ref)
    if cls is None:
        return None
    task_module = sys.modules.get(cls.__module__)
    if task_module is None:
        return None
    os_mod = None
    for attr in vars(task_module).values():
        if hasattr(attr, "available") and hasattr(attr, "version") and hasattr(attr, "program_dir"):
            os_mod = attr
            break
    if os_mod is None:
        return None
    if not os_mod.available():
        return None
    v = os_mod.version()
    return "stand-in" if "stand-in" in v.lower() else "real"


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

def record_fixture(
    task_ref: str,
    *,
    parts: list[str] | None = None,
    seeds: list[int] | None = None,
    cases_dir: Path | None = None,
    raw: bool = False,
) -> dict[str, Any]:
    if parts is None:
        parts = ["train", "val", "test"]
    if seeds is None:
        seeds = [0, 1]

    _, state = _build_graph(task_ref)
    contract = _declared_contract(task_ref)

    fixture: dict[str, Any] = {
        "task_ref": task_ref,
        "declarations": contract,
    }

    with tempfile.TemporaryDirectory(prefix="task-fix-") as tmpdir:
        base_workdir, base_node = _make_workdir(Path(tmpdir) / "base", state)

        all_items = _load_all_items(base_node, base_workdir)
        _write_parts_manifest(base_workdir, all_items)

        manifest = json.loads((base_workdir / "parts.json").read_text())
        available_parts = [p for p in parts if p in manifest]

        parts_fixture: dict[str, Any] = {}
        for part in available_parts:
            for seed in seeds:
                key = f"{part}/seed_{seed}"
                ps_dir = Path(tmpdir) / f"ps_{part}_{seed}"
                ps_dir.mkdir(parents=True, exist_ok=True)
                workdir, node = _make_workdir(ps_dir, state)

                shutil.copy2(str(base_workdir / "parts.json"), str(workdir / "parts.json"))
                items = _load_items_for_part_seed(node, workdir, part, seed)
                ids = [str(i.get("id", idx)) for idx, i in enumerate(items)]

                items_data: dict[str, Any] = {}
                for idx, item in enumerate(items):
                    iid = str(item.get("id", idx))
                    iv_dir = Path(tmpdir) / f"iv_{part}_{seed}_{iid}"
                    iv_dir.mkdir(parents=True, exist_ok=True)
                    iv_wd, iv_node = _make_workdir(iv_dir, state)
                    shutil.copy2(str(base_workdir / "parts.json"),
                                 str(iv_wd / "parts.json"))
                    _write_subset(iv_wd, part, seed)
                    items_data[iid] = _item_view(
                        iv_node, iv_wd, idx, state, contract, raw=raw)

                verify_data: dict[str, Any] = {}
                for idx, item in enumerate(items):
                    iid = str(item.get("id", idx))
                    item_cases: dict[str, Any] = {}

                    ed = Path(tmpdir) / f"ve_{part}_{seed}_{iid}"
                    ed.mkdir(parents=True, exist_ok=True)
                    ew, en = _make_workdir(ed, state)
                    shutil.copy2(str(base_workdir / "parts.json"),
                                 str(ew / "parts.json"))
                    _write_subset(ew, part, seed)
                    item_cases["empty"] = _verify_case(
                        en, ew, idx, None, raw=raw)

                    if cases_dir:
                        for case_name, (c_files, c_reqs) in _load_cases(
                                cases_dir, iid, seed).items():
                            missing = _check_requires(c_reqs) if c_reqs else None
                            if missing is not None:
                                item_cases[case_name] = {"skipped": f"missing {missing}"}
                                continue
                            cd = Path(tmpdir) / f"vc_{part}_{seed}_{iid}_{case_name}"
                            cd.mkdir(parents=True, exist_ok=True)
                            cw, cn = _make_workdir(cd, state)
                            shutil.copy2(str(base_workdir / "parts.json"),
                                         str(cw / "parts.json"))
                            _write_subset(cw, part, seed)
                            item_cases[case_name] = _verify_case(
                                cn, cw, idx, c_files, raw=raw)

                    verify_data[iid] = item_cases

                parts_fixture[key] = {
                    "ids": ids,
                    "items": items_data,
                    "verify": verify_data,
                }

        fixture["parts"] = parts_fixture

    fixture["grader_secrets_train"] = _grader_secrets_digest(state)

    mode = _recalc_mode(task_ref)
    if mode:
        fixture["recalc_mode"] = mode

    return fixture


# ---------------------------------------------------------------------------
# Checking
# ---------------------------------------------------------------------------

def _diff_values(path: str, expected: Any, actual: Any) -> list[str]:
    diffs: list[str] = []
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(set(expected) | set(actual)):
            sub = f"{path}/{key}"
            if key not in expected:
                if isinstance(actual[key], dict) and actual[key].get("skipped"):
                    continue
                diffs.append(f"  {sub}: ADDED {_trunc(actual[key])}")
            elif key not in actual:
                if isinstance(expected[key], dict) and expected[key].get("skipped"):
                    continue
                diffs.append(f"  {sub}: MISSING (expected {_trunc(expected[key])})")
            elif expected[key] != actual[key]:
                if isinstance(expected[key], dict) and expected[key].get("skipped"):
                    continue
                if isinstance(actual[key], dict) and actual[key].get("skipped"):
                    continue
                diffs.extend(_diff_values(sub, expected[key], actual[key]))
    elif isinstance(expected, list) and isinstance(actual, list):
        if expected != actual:
            diffs.append(f"  {path}:")
            diffs.append(f"    expected: {_trunc(expected)}")
            diffs.append(f"    actual:   {_trunc(actual)}")
    else:
        diffs.append(f"  {path}:")
        diffs.append(f"    expected: {_trunc(expected)}")
        diffs.append(f"    actual:   {_trunc(actual)}")
    return diffs


def _trunc(v: Any, limit: int = 200) -> str:
    s = repr(v)
    return s if len(s) <= limit else s[:limit] + "..."


def check_fixture(
    fixture: dict[str, Any],
    *,
    task_ref: str | None = None,
    cases_dir: Path | None = None,
) -> list[str]:
    ref = task_ref or fixture["task_ref"]
    sample_part = next(iter(fixture.get("parts", {})), {})
    sample_items = fixture.get("parts", {}).get(sample_part, {}).get("items", {})
    sample_view = next(iter(sample_items.values()), {}).get("current_item")
    raw = not isinstance(sample_view, str) if sample_view is not None else True

    parts_set: list[str] = []
    seeds_set: list[int] = []
    for key in fixture.get("parts", {}):
        part, seed_str = key.rsplit("/seed_", 1)
        if part not in parts_set:
            parts_set.append(part)
        seed = int(seed_str)
        if seed not in seeds_set:
            seeds_set.append(seed)

    recorded_mode = fixture.get("recalc_mode")
    if recorded_mode:
        current_mode = _recalc_mode(ref)
        if current_mode != recorded_mode:
            return [f"  recalc_mode mismatch: fixture recorded with {recorded_mode!r} "
                    f"but current environment has {current_mode!r}; "
                    f"re-record the fixture or switch to the matching LibreOffice mode"]

    actual = record_fixture(
        ref,
        parts=parts_set or None,
        seeds=seeds_set or None,
        cases_dir=cases_dir,
        raw=raw,
    )
    return _diff_values("fixture", fixture, actual)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m refactory_dsh.tools.task_fixtures",
        description="Record and check per-Task behavioural fixtures.",
    )
    sub = parser.add_subparsers(dest="command")

    rec = sub.add_parser("record", help="Record a fixture")
    rec.add_argument("--task", required=True, help="Task reference (module:Class)")
    rec.add_argument("--out", required=True, help="Output JSON file")
    rec.add_argument("--parts", nargs="*", default=None)
    rec.add_argument("--seeds", nargs="*", type=int, default=None)
    rec.add_argument("--cases", default=None, help="Cases directory")
    rec.add_argument("--raw", action="store_true")

    chk = sub.add_parser("check", help="Check a fixture")
    chk.add_argument("fixture", help="Fixture JSON file")
    chk.add_argument("--task", default=None)
    chk.add_argument("--cases", default=None)

    args = parser.parse_args(argv)
    if args.command == "record":
        fixture = record_fixture(
            args.task,
            parts=args.parts,
            seeds=args.seeds,
            cases_dir=Path(args.cases) if args.cases else None,
            raw=args.raw,
        )
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(fixture, indent=2, default=str) + "\n")
        print(f"fixture written: {out}")
    elif args.command == "check":
        fixture = json.loads(Path(args.fixture).read_text())
        diffs = check_fixture(
            fixture,
            task_ref=args.task,
            cases_dir=Path(args.cases) if args.cases else None,
        )
        if diffs:
            print("MISMATCH:")
            print("\n".join(diffs))
            sys.exit(1)
        else:
            print("OK: fixture matches")
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
