"""Redirect — the canonical split-module tool lives at ``refactory/tools/split_module.py``."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_TOOLS_MODULE = Path(__file__).resolve().parents[2] / "tools" / "split_module.py"
_spec = importlib.util.spec_from_file_location("split_module", _TOOLS_MODULE)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
split_module = _mod.split_mixin_module  # noqa: F811


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Split a module into mixin classes.")
    parser.add_argument("source", help="path to the source .py file")
    parser.add_argument("mapping", help="path to the JSON mapping file")
    parser.add_argument("output", help="path to the output package directory")
    args = parser.parse_args(argv)
    split_module(Path(args.source), Path(args.mapping), Path(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
