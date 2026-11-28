"""Redirect — the canonical split-module tool lives at ``refactory/tools/split_module.py``."""

from __future__ import annotations

import sys
from pathlib import Path

# Re-export the mixin-split function so existing callers still work.
_TOOLS = Path(__file__).resolve().parents[2] / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

from split_module import split_mixin_module as split_module  # noqa: E402, F401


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
