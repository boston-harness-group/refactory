import os
import sys
import tempfile
import shutil

repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

tmp = tempfile.mkdtemp()
copy = os.path.join(tmp, 'work')
shutil.copytree(repo_root, copy, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.git', 'checks'))

# Ensure no stale calc module in sys.modules
if 'calc' in sys.modules:
    del sys.modules['calc']

# Put copy first on sys.path so import finds the copied code
sys.path.insert(0, copy)

from calc import add

result = add(2, 3)

# Clean up before exiting
sys.path.remove(copy)
shutil.rmtree(tmp, ignore_errors=True)

if result != 5:
    print(f"DEFECT: add(2, 3) returned {result} instead of 5; subtraction operator is used where addition should be")
    sys.exit(1)

print("OK: add(2, 3) returned 5")
sys.exit(0)
