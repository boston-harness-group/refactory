import os
import sys
import tempfile
import shutil
import types

repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

tmp = tempfile.mkdtemp()
try:
    copy = os.path.join(tmp, 'work')
    shutil.copytree(repo_root, copy)
    sys.path.insert(0, copy)

    # Provide the missing dependency so the module under test can be imported.
    # The module "missing_module" does not exist; without this the import of
    # calc crashes before we can test add().  We are NOT creating any files in
    # the copy — just satisfying the import at the sys.modules level.
    _mm = types.ModuleType('missing_module')
    _mm.rounding = None
    sys.modules.setdefault('missing_module', _mm)

    from calc import add

    result = add(2, 3)
    if result != 5:
        print(f"DEFECT: add(2, 3) returned {result} instead of 5; "
              "subtraction operator is used where addition should be.")
        sys.exit(1)

    print("OK: add(2, 3) returns 5.")
    sys.exit(0)
finally:
    shutil.rmtree(tmp)
