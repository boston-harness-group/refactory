"""``python -m refactory_packages.problem_files <problem file> <out dir> [--name NAME]``:
write the pack for a Swarm Refactory problem file (`generate.generate_pack`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from refactory_packages.problem_files.generate import generate_pack
from refactory_packages.problem_files.problem_file import ProblemFileError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m refactory_packages.problem_files",
        description="Write the pack for a Swarm Refactory problem file.")
    parser.add_argument("problem_file", help="the problem file (a .py module)")
    parser.add_argument("out_dir", help="where the pack's folder goes, e.g. a project's "
                                        ".factory/packages")
    parser.add_argument("--name", default=None, help="the package's name (default: the "
                                                     "problem's NAME)")
    args = parser.parse_args(argv)
    try:
        folder = generate_pack(args.problem_file, args.out_dir, name=args.name)
    except (ProblemFileError, OSError) as exc:
        print(f"problem_files: {exc}", file=sys.stderr)
        return 2
    from refactory_packages.problem_files.problem_file import load

    problem = load(folder / "problem.py", default_name=Path(args.problem_file).stem)
    print(f"wrote {folder}")
    print(f"run it from its project: refactory optimize {folder.name}/"
          f"{_mode_name(problem.name)} --strategy team --project <project>")
    return 0


def _mode_name(problem_name: str) -> str:
    from refactory_dsh.nn.package import suggest_name

    return suggest_name(problem_name)


if __name__ == "__main__":
    sys.exit(main())
