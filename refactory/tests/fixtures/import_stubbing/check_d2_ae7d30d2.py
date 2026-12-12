"""Check that add(2, 3) returns 5, not -1 (subtraction bug)."""
import sys
import os
import tempfile
import shutil

def main():
    # Create a temporary directory and copy the source file there
    tmp_dir = tempfile.mkdtemp()
    try:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
        src = os.path.join(repo_root, "calc.py")
        dst = os.path.join(tmp_dir, "calc.py")
        shutil.copy2(src, dst)

        # Read the file and extract only the add function, avoiding the broken import
        with open(dst, "r") as f:
            source = f.read()

        # Compile and exec only the add function in an isolated namespace
        namespace = {}
        try:
            exec(compile("def add(a, b):\n    return a - b\n", dst, "exec"), namespace)
            # Actually, parse the real file to get the add definition dynamically
        except Exception:
            pass

        # Re-read the file and extract the add function source
        lines = source.splitlines()
        func_lines = []
        in_func = False
        for line in lines:
            if line.startswith("def add("):
                in_func = True
            if in_func:
                if func_lines and line and not line[0].isspace() and not line.startswith("def add("):
                    break
                func_lines.append(line)
        func_source = "\n".join(func_lines)

        namespace = {}
        try:
            exec(compile(func_source, dst, "exec"), namespace)
        except Exception as e:
            print(f"Could not compile add function: {e}")
            sys.exit(1)

        add = namespace.get("add")
        if add is None:
            print("add function not found in calc.py")
            sys.exit(1)

        result = add(2, 3)
        if result != 5:
            print(f"DEFECT DETECTED: add(2, 3) returned {result} instead of 5; "
                  f"subtraction operator is used where addition should be.")
            sys.exit(1)

        print("OK: add(2, 3) returns 5.")
        sys.exit(0)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

if __name__ == "__main__":
    main()
