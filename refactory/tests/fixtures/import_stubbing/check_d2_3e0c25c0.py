"""Check that add(a, b) returns the correct sum, not a difference."""

import importlib
import os
import shutil
import sys
import tempfile
import types


def main():
    # Create a temporary copy of the repository so the test cannot affect the real repo.
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    tmp_dir = tempfile.mkdtemp(prefix="check_defect_")
    try:
        # Copy the whole repo into the temp directory.
        tmp_repo = os.path.join(tmp_dir, "repo")
        shutil.copytree(repo_root, tmp_repo)

        # Prepare to import calc from the temp copy.
        # Provide a stub for missing_module so the import of calc.py doesn't crash.
        stub = types.ModuleType("missing_module")
        stub.rounding = None  # placeholder attribute
        sys.modules["missing_module"] = stub

        sys.path.insert(0, tmp_repo)
        try:
            # If calc was already imported, remove it so we reload from the temp copy.
            sys.modules.pop("calc", None)
            import calc  # noqa: E402
        except Exception as exc:
            print(f"Could not import calc: {exc}")
            sys.exit(1)
        finally:
            sys.path.pop(0)

        # Test the defect: add(2, 3) should return 5.
        try:
            result = calc.add(2, 3)
        except Exception as exc:
            print(f"add(2, 3) raised an exception: {exc}")
            sys.exit(1)

        if result != 5:
            print(
                f"DEFECT DETECTED: add(2, 3) returned {result} instead of 5; "
                "subtraction operator is used where addition should be."
            )
            sys.exit(1)

        # If we reach here the function works correctly.
        print("add(2, 3) correctly returns 5. No defect detected.")
        sys.exit(0)

    finally:
        # Clean up.
        shutil.rmtree(tmp_dir, ignore_errors=True)
        sys.modules.pop("missing_module", None)


if __name__ == "__main__":
    main()
