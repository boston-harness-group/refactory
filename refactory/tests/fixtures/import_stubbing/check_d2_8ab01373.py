import sys
import os
import tempfile
import shutil

def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tmp_dir = tempfile.mkdtemp()
    try:
        # Copy the entire repo into a throwaway folder
        work_dir = os.path.join(tmp_dir, "repo")
        shutil.copytree(repo_root, work_dir)

        # Read calc.py from the copy
        calc_path = os.path.join(work_dir, "calc.py")
        if not os.path.exists(calc_path):
            print("ERROR: calc.py not found")
            sys.exit(1)

        with open(calc_path, "r") as f:
            source = f.read()

        # Execute the source; ImportError from missing_module is expected and
        # unrelated to the defect, so we tolerate it.
        ns = {}
        try:
            exec(compile(source, calc_path, "exec"), ns)
        except ImportError:
            pass  # missing_module is not the defect under test
        except Exception as exc:
            print(f"Unexpected error loading calc.py: {exc}")
            sys.exit(1)

        if "add" not in ns:
            print("ERROR: 'add' function not found in calc.py")
            sys.exit(1)

        add = ns["add"]
        result = add(2, 3)
        expected = 5
        if result != expected:
            print(f"DEFECT: add(2, 3) returned {result} instead of {expected}; "
                  "subtraction operator is used where addition should be.")
            sys.exit(1)

        # The function behaves correctly.
        print("OK: add(2, 3) correctly returns 5.")
        sys.exit(0)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

if __name__ == "__main__":
    main()
