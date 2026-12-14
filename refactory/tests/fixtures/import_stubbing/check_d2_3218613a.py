"""Check that add(2, 3) returns 5, not -1 (subtraction bug)."""

import importlib
import os
import shutil
import sys
import tempfile

def main():
    tmp = tempfile.mkdtemp()
    try:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))

        # Copy calc.py into temp dir
        src = os.path.join(repo_root, "calc.py")
        shutil.copy2(src, os.path.join(tmp, "calc.py"))

        # Create a stub for missing_module so import doesn't crash
        with open(os.path.join(tmp, "missing_module.py"), "w") as f:
            f.write("def rounding(*a, **k): pass\n")

        # Import calc from the temp copy
        sys.path.insert(0, tmp)
        try:
            if "calc" in sys.modules:
                del sys.modules["calc"]
            if "missing_module" in sys.modules:
                del sys.modules["missing_module"]
            calc = importlib.import_module("calc")
        except Exception as exc:
            print(f"FAIL: could not import calc: {exc}")
            sys.exit(1)
        finally:
            sys.path.pop(0)

        result = calc.add(2, 3)
        if result != 5:
            print(
                f"FAIL: add(2, 3) returned {result} instead of 5; "
                "the subtraction operator is used where addition should be."
            )
            sys.exit(1)

        print("OK: add(2, 3) returns 5.")
        sys.exit(0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

if __name__ == "__main__":
    main()
