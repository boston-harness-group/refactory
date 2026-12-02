"""``refactory task from``: generate a TOML task card from a data source.

Reads a JSONL, CSV or Hugging Face dataset, infers the field roles (id,
inputs, answer) and the task kind, writes a TOML card, and runs ``task check``
on it.
"""
from __future__ import annotations

import argparse
import csv as _csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

# ── constants ───────────────────────────────────────────────────────────

_ID_CANDIDATES = ("id", "qid", "uid")
_ANSWER_CANDIDATES = ("answer", "label", "target", "output")
_MAX_AUTO_DISTINCT = 50
_MIN_PER_VALUE = 3

_KIND_SCORERS = {
    "classification": "exact_match",
    "exact-answer": "answer_match",
    "numeric": "numeric_close",
}


# ── data loading ─────────────────────────────────────────────────────────

def _load_rows(source: str, limit: int | None = None) -> tuple[list[dict[str, Any]], str]:
    """Load rows from a file or HF source. Returns (rows, resolved_source_path)."""
    if source.startswith("hf:"):
        return _load_hf(source, limit)
    path = Path(source)
    if not path.exists():
        raise SystemExit(f"error: source file not found: {source}")
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows = _read_jsonl(path)
    elif suffix == ".csv":
        rows = _read_csv(path)
    else:
        raise SystemExit(f"error: unsupported format {suffix!r}; use .jsonl or .csv")
    if limit is not None and limit > 0:
        rows = rows[:limit]
    return rows, str(path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                row = {"value": row}
            rows.append(row)
    return rows


def _read_csv(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, newline="") as fh:
        for row in _csv.DictReader(fh):
            rows.append(dict(row))
    return rows


def _load_hf(source: str, limit: int | None = None) -> tuple[list[dict[str, Any]], str]:
    """Load from ``hf:<dataset>[:<config>]:<split>``."""
    try:
        import datasets  # type: ignore[import-untyped]
    except ImportError:
        raise SystemExit(
            "error: the 'datasets' package is not installed.\n"
            "Install it with: pip install datasets"
        )
    parts = source[3:].split(":")
    if len(parts) == 2:
        dataset_id, split = parts
        config = None
    elif len(parts) == 3:
        dataset_id, config, split = parts
    else:
        raise SystemExit(
            f"error: bad HF source {source!r}; "
            "use hf:<dataset>:<split> or hf:<dataset>:<config>:<split>"
        )
    ds = datasets.load_dataset(dataset_id, config, split=split)
    rows: list[dict[str, Any]] = []
    for i, item in enumerate(ds):
        row = dict(item)
        if limit is not None and limit > 0 and i >= limit:
            break
        rows.append(row)
    return rows, source


# ── field inference ──────────────────────────────────────────────────────

def _infer_id_field(fields: list[str]) -> str | None:
    for candidate in _ID_CANDIDATES:
        if candidate in fields:
            return candidate
    return None


def _infer_answer_field(fields: list[str]) -> str | None:
    for candidate in _ANSWER_CANDIDATES:
        if candidate in fields:
            return candidate
    return None


def _is_numeric_value(v: Any) -> bool:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return True
    if isinstance(v, str):
        try:
            float(v)
            return True
        except (ValueError, OverflowError):
            return False
    return False


def _infer_kind(rows: list[dict[str, Any]], answer_field: str | None) -> str:
    """Infer kind from the data."""
    if answer_field is None:
        return "score-only"
    values = [row.get(answer_field) for row in rows if answer_field in row]
    if not values:
        return "score-only"
    if all(_is_numeric_value(v) for v in values):
        return "numeric"
    str_values = [str(v) for v in values]
    counts = Counter(str_values)
    if (len(counts) <= _MAX_AUTO_DISTINCT
            and all(c >= _MIN_PER_VALUE for c in counts.values())):
        return "classification"
    return "exact-answer"


# ── card writing ────────────────────────────────────────────────────────

def _write_data_file(rows: list[dict[str, Any]], out_dir: Path, name: str) -> Path:
    """Write rows to a JSONL file next to the card."""
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    data_path = data_dir / f"{name}.jsonl"
    with open(data_path, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return data_path


def _build_card(
    *,
    source_rel: str,
    id_field: str | None,
    inputs: list[str],
    answer: str | None,
    kind: str,
    scorer: str,
    split: dict[str, Any] | None,
    stratify: str | None,
    meta_source: str,
    meta_license: str,
) -> str:
    """Build TOML card content."""
    lines: list[str] = []
    lines.append(f'source = "{source_rel}"')
    if id_field and id_field != "id":
        lines.append(f'id = "{id_field}"')
    lines.append(f'inputs = [{", ".join(repr(f) for f in inputs)}]')
    if answer:
        lines.append(f'answer = "{answer}"')
    lines.append(f'kind = "{kind}"')
    lines.append(f'scorer = "{scorer}"')
    lines.append("")

    if split:
        lines.append("[split]")
        for k, v in split.items():
            if isinstance(v, bool):
                lines.append(f"{k} = {'true' if v else 'false'}")
            elif isinstance(v, str):
                lines.append(f'{k} = "{v}"')
            elif isinstance(v, float):
                lines.append(f"{k} = {v}")
            elif isinstance(v, int):
                lines.append(f"{k} = {v}")
        lines.append("")

    lines.append("[meta]")
    lines.append(f'source = "{meta_source}"')
    lines.append(f'license = "{meta_license}"')
    lines.append("")

    return "\n".join(lines)


# ── main logic ──────────────────────────────────────────────────────────

def task_from(
    source: str,
    *,
    id_field: str | None = None,
    inputs: list[str] | None = None,
    answer: str | None = None,
    kind: str | None = None,
    scorer: str | None = None,
    val: float = 0.2,
    test: float = 0.2,
    seed: int = 0,
    stratify: str | None = None,
    limit: int | None = None,
    out: str | None = None,
    force: bool = False,
) -> int:
    """Generate a TOML task card from a data source. Returns exit code."""
    rows, resolved_source = _load_rows(source, limit)
    if not rows:
        print("error: no rows loaded from source", file=sys.stderr)
        return 1

    fields = list(rows[0].keys())

    # -- infer / validate id field --
    if id_field is None:
        id_field = _infer_id_field(fields)
        if id_field:
            print(f"  id:      {id_field!r} (found known id field)")
        else:
            print("  id:      auto-assigned (no id/qid/uid field found)")
    else:
        if id_field not in fields:
            print(
                f"error: --id {id_field!r} not in fields: {', '.join(fields)}",
                file=sys.stderr,
            )
            return 1

    # -- infer / validate answer field --
    if answer is None:
        answer = _infer_answer_field(fields)
        if answer:
            print(f"  answer:  {answer!r} (found known answer field)")
        else:
            print("  answer:  none (no answer/label/target/output field found)")
    else:
        if answer not in fields:
            print(
                f"error: --answer {answer!r} not in fields: {', '.join(fields)}",
                file=sys.stderr,
            )
            return 1

    # -- infer / validate inputs --
    if inputs is None:
        excluded = {"id", id_field} if id_field else {"id"}
        if answer:
            excluded.add(answer)
        inputs = [f for f in fields if f not in excluded]
        print(f"  inputs:  {inputs} (every field except id and answer)")
    else:
        for f in inputs:
            if f not in fields:
                print(
                    f"error: --inputs field {f!r} not in fields: {', '.join(fields)}",
                    file=sys.stderr,
                )
                return 1

    # -- infer / validate kind --
    if kind is None:
        kind = _infer_kind(rows, answer)
        reason = {
            "classification": f"categorical answer ({len(Counter(str(r.get(answer)) for r in rows))} labels, each ≥ {_MIN_PER_VALUE}×)",
            "numeric": "all answer values are numeric",
            "exact-answer": "free-form text answers",
            "score-only": "no answer field",
        }.get(kind, "")
        print(f"  kind:    {kind!r} ({reason})")
    else:
        valid_kinds = ("classification", "exact-answer", "numeric", "score-only")
        if kind not in valid_kinds:
            print(
                f"error: --kind {kind!r} not valid; choose from: {', '.join(valid_kinds)}",
                file=sys.stderr,
            )
            return 1

    # -- scorer --
    if scorer is None:
        if kind == "score-only":
            print(
                "error: score-only tasks require --scorer module:fn",
                file=sys.stderr,
            )
            return 1
        scorer = _KIND_SCORERS[kind]
        print(f"  scorer:  {scorer!r} (default for {kind})")
    else:
        print(f"  scorer:  {scorer!r} (user-specified)")

    # -- split --
    split_spec: dict[str, Any] | None = None
    if len(rows) == 1:
        split_spec = None
        print("  split:   none (single item)")
    else:
        split_spec = {"val": val, "test": test, "seed": seed}
        if kind == "classification" and stratify is None:
            stratify_field = answer if answer else None
            if stratify_field:
                split_spec["stratify"] = stratify_field
                print(f"  split:   val={val} test={test} seed={seed}, stratified by {stratify_field!r}")
            else:
                print(f"  split:   val={val} test={test} seed={seed}")
        elif stratify and stratify != "none":
            split_spec["stratify"] = stratify
            print(f"  split:   val={val} test={test} seed={seed}, stratified by {stratify!r}")
        else:
            if stratify == "none":
                split_spec["stratify"] = False
            print(f"  split:   val={val} test={test} seed={seed}")

    # -- output path --
    if out is None:
        if source.startswith("hf:"):
            parts = source[3:].split(":")
            name = parts[0].replace("/", "_")
            out = f"{name}.toml"
        else:
            out = Path(source).stem + ".toml"

    out_path = Path(out)
    if out_path.exists() and not force:
        print(
            f"error: {out} already exists; use --force to overwrite",
            file=sys.stderr,
        )
        return 1

    # -- assign IDs if needed --
    if id_field is None:
        for i, row in enumerate(rows):
            row.setdefault("id", str(i))

    # -- write data file when needed --
    source_rel = ""
    needs_data_file = source.startswith("hf:") or (limit is not None and limit > 0)
    if needs_data_file:
        if source.startswith("hf:"):
            parts = source[3:].split(":")
            name = parts[0].replace("/", "_")
        else:
            name = Path(source).stem
        data_path = _write_data_file(rows, out_path.parent, name)
        source_rel = str(data_path.relative_to(out_path.parent))
        print(f"  data:    wrote {len(rows)} rows to {data_path}")
    else:
        source_path = Path(source)
        try:
            source_rel = str(source_path.relative_to(out_path.parent.resolve()))
        except ValueError:
            source_rel = str(source_path.resolve())

    # -- license --
    meta_license = "unknown"
    meta_source = resolved_source

    # -- write card --
    card_content = _build_card(
        source_rel=source_rel,
        id_field=id_field,
        inputs=inputs,
        answer=answer,
        kind=kind,
        scorer=scorer,
        split=split_spec,
        stratify=stratify if stratify and stratify != "none" else None,
        meta_source=meta_source,
        meta_license=meta_license,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(card_content)
    print(f"\n  card written to {out_path}")

    if meta_license == "unknown":
        print("  reminder: license is 'unknown'; update [meta].license in the card")

    # -- run task check --
    print("\n  running task check …\n")
    from refactory_dsh.task_check import run_checks
    report = run_checks(str(out_path.resolve()))
    print(report.render())
    return report.exit_code


# ── CLI entry point ─────────────────────────────────────────────────────

def cli_main(argv: list[str]) -> int:
    """``refactory task from <source> [options]``."""
    parser = argparse.ArgumentParser(
        prog="refactory task from",
        description="Generate a TOML task card from a data source.",
    )
    parser.add_argument("source", help="data source: a .jsonl/.csv path, or hf:<dataset>[:<config>]:<split>")
    parser.add_argument("--id", dest="id_field", default=None, metavar="F",
                        help="field name for item IDs")
    parser.add_argument("--inputs", default=None, metavar="F,...",
                        help="comma-separated input field names")
    parser.add_argument("--answer", default=None, metavar="F",
                        help="field name for the gold answer")
    parser.add_argument("--kind", default=None, choices=["classification", "exact-answer", "numeric", "score-only"],
                        help="task kind")
    parser.add_argument("--scorer", default=None, metavar="S",
                        help="scorer name (built-in or module:fn)")
    parser.add_argument("--val", type=float, default=0.2, help="val split fraction (default: 0.2)")
    parser.add_argument("--test", type=float, default=0.2, help="test split fraction (default: 0.2)")
    parser.add_argument("--seed", type=int, default=0, help="split seed (default: 0)")
    parser.add_argument("--stratify", default=None, metavar="F|none",
                        help="field to stratify by, or 'none' to disable")
    parser.add_argument("--limit", type=int, default=None, metavar="N",
                        help="limit to N rows")
    parser.add_argument("--out", default=None, metavar="FILE",
                        help="output card path (default: <source-stem>.toml)")
    parser.add_argument("--force", action="store_true",
                        help="overwrite existing output file")

    args = parser.parse_args(argv)

    inputs_list = None
    if args.inputs:
        inputs_list = [f.strip() for f in args.inputs.split(",")]

    return task_from(
        args.source,
        id_field=args.id_field,
        inputs=inputs_list,
        answer=args.answer,
        kind=args.kind,
        scorer=args.scorer,
        val=args.val,
        test=args.test,
        seed=args.seed,
        stratify=args.stratify,
        limit=args.limit,
        out=args.out,
        force=args.force,
    )
