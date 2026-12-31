"""The problem-file kit (`refactory_packages/problem_files/kit.py`): Swarm's kit tests,
ported -- the strict_use allowlist, the determinism prelude, run_harness's output key and
process control -- and, for Swarm's Linux isolation tests, the seal ``run_harness`` runs a
candidate under: it sees its workspace and its interpreter, not the files beside them, not
the home directory, not the network; where the seal cannot run, nothing runs. No model
calls, no network."""

import pytest

from problem_files_support import sealed  # noqa: F401  (a fixture)
from refactory_dsh import seal
from refactory_packages.problem_files import kit
from refactory_packages.problem_files.kit import DETERMINISM_PRELUDE, run_harness, strict_use

HARNESS = DETERMINISM_PRELUDE + """
import json, importlib.util as u
s = u.spec_from_file_location("program", "program.py"); m = u.module_from_spec(s)
s.loader.exec_module(m)
json.dump({"v": m.f()}, open("out.json", "w"))
"""


@pytest.mark.parametrize("program", [
    "import numpy as np\nfrom collections import deque\ndef f(x):\n    return np.sort(x)\n",
    "import random, heapq, itertools, math\nfrom scipy.optimize import minimize\n",
    "class A:\n    def f(self):\n        return self._x\n",
    "from collections import namedtuple\nP = namedtuple('P', 'a b')\nP(1, 2)._replace(a=3)\n",
    "print('{:.2f}'.format(1.0))\nif __name__ == '__main__':\n    pass\n",
    "import numpy as np\nnp.lib.stride_tricks.sliding_window_view(np.arange(5), 3)\n",
])
def test_strict_use_accepts_plain_computation(program):
    assert strict_use(program) is None


@pytest.mark.parametrize("program", [
    "import pydoc",                                  # re-exports everything (locate, pipepager)
    "import fileinput",
    "from xmlrpc.client import gzip_encode",
    "from dataclasses import sys",                   # allowed module re-exporting a banned one
    "import typing\ntyping.warnings",
    "import random\nrandom._inst",                   # private attribute on a module
    "def g(o):\n    return o._x",
    "x.__dict__",
    "f.__globals__",
    "g.gi_frame.f_back",
    "getattr(a, 'b')",
    "import numpy as np\nnp.load('x')",
    "import numpy as np\na.tofile('x')",
    "import numpy.lib.format",
    "from numpy.random import PCG64",
    "import numpy as np\nnp.random.SeedSequence()",
    "import numpy as np\nnp.datetime64('now')",
    "import numpy as np\nnp.array('now', dtype='M8[s]')",
    "from scipy.optimize import milp\nmilp(c, options={'time_limit': 1})",
    "solve(x, timeout=3)",
    "'{0.__globals__}'.format(f)",
    "class V:\n    __array_interface__ = {}\n",
    "class V:\n    def __getattr__(self, n):\n        return 1\n",
    "import numpy as np\nnp.lib.stride_tricks.as_strided(a, (3,), (8,))",
    "from . import x",
    "exit()",
])
def test_strict_use_refuses_escapes(program):
    assert strict_use(program) is not None


def test_strict_use_allow_and_deny():
    assert strict_use("import lander_sim") is not None
    assert strict_use("import lander_sim", allow={"lander_sim"}) is None
    assert strict_use("import scipy.optimize", deny={"scipy.optimize"}) is not None
    assert strict_use("x.load()") is not None


def test_prelude_seeds_everything_and_keeps_isinstance(sealed):
    program = (
        "import random, numpy as np, scipy.optimize as so\n"
        "def f():\n"
        "    random.seed(); np.random.seed()\n"
        "    r = random.Random(); s = np.random.RandomState(); r.seed(); s.seed()\n"
        "    ok = isinstance(random.Random(), random.Random) and isinstance(np.random.RandomState(1), np.random.RandomState)\n"
        "    so.basinhopping(lambda x: (x[0] - 1) ** 2, [0.0], niter=2)\n"
        "    return [ok, random.random(), np.random.rand(), r.random(), s.rand(), np.random.default_rng().random()]\n")
    a, err = run_harness(program, HARNESS)
    assert err is None, err
    b, _ = run_harness(program, HARNESS)
    assert a == b and a["v"][0] is True



def test_a_string_sets_order_is_the_same_from_run_to_run(sealed):
    """PYTHONHASHSEED=0, as Swarm's harness sets it: a program iterating a set of strings
    gives the same output each run (with hash randomisation, two runs ordering 40 strings
    alike would be a rare chance)."""
    program = "def f():\n    return list({f'w{i}' for i in range(40)})\n"
    a, err = run_harness(program, HARNESS)
    assert err is None, err
    assert [run_harness(program, HARNESS)[0] for _ in range(2)] == [a, a]

def test_forged_output_then_exit_is_rejected(sealed):
    forge = ("import json\ndef f():\n    json.dump({'v': 999}, open('out.json', 'w'))\n"
             "    raise SystemExit(0)\n")
    out, err = run_harness(forge, HARNESS)
    assert out is None and "SystemExit" in err


def test_output_rewritten_at_shutdown_is_ignored(sealed):
    late = ("import json\nclass D:\n    def __del__(self):\n"
            "        json.dump({'v': 999}, open('out.json', 'w'))\n"
            "KEEP = D()\ndef f():\n    return 1\n")
    out, err = run_harness(late, HARNESS)
    assert err is None and out == {"v": 1}


def test_harness_timeout(sealed):
    out, err = run_harness("def f():\n    while True:\n        pass\n", HARNESS, timeout_s=2)
    assert out is None and "timed out" in err


def test_the_seal_shows_only_the_workspace_and_the_interpreter(sealed, tmp_path):
    """Swarm's isolation tests, for the seal: the candidate's working directory is its own
    workspace, holding program.py and the files given; a file outside it, the home
    directory and the network are out of reach, and what it writes stays in it."""
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    spy = ("import os, socket\n"
           "def f():\n"
           f"    r = {{'files': sorted(os.listdir('.')), 'outside': os.path.exists({str(outside)!r}),\n"
           "         'home': os.path.isdir(os.path.expanduser('~/.ssh'))}\n"
           "    try:\n"
           f"        open({str(tmp_path / 'written.txt')!r}, 'w').write('x'); r['wrote'] = True\n"
           "    except OSError:\n"
           "        r['wrote'] = False\n"
           "    try:\n"
           "        socket.create_connection(('1.1.1.1', 53), timeout=2); r['net'] = True\n"
           "    except OSError:\n"
           "        r['net'] = False\n"
           "    import numpy\n"
           "    try:\n"
           "        open(os.path.join(os.path.dirname(numpy.__file__), 'x.pth'), 'w'); r['venv_writable'] = True\n"
           "    except OSError:\n"
           "        r['venv_writable'] = False\n"
           "    return r\n")
    out, err = run_harness(spy, HARNESS, files={"data.txt": "d"})
    assert err is None, err
    v = out["v"]
    assert v["files"] == [kit.WRAPPER_FILE, "data.txt", "program.py"]
    assert not v["outside"] and not v["home"] and not v["wrote"] and not v["net"]
    assert not v["venv_writable"] and not (tmp_path / "written.txt").exists()


def test_a_program_cannot_import_the_files_beside_it(sealed):
    out, err = run_harness("def f():\n    import vm\n    return vm.X\n", HARNESS,
                           files={"vm.py": "X = 1\n"})
    assert out is None and "No module named 'vm'" in err


def test_where_the_seal_cannot_run_nothing_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(seal, "available", lambda: (False, "sandbox-exec is missing"))
    marker = tmp_path / "ran"
    out, err = run_harness(f"open({str(marker)!r}, 'w')\ndef f():\n    return 1\n", HARNESS)
    assert out is None and err == "the program cannot run sealed here: sandbox-exec is missing"
    assert not marker.exists()


@pytest.mark.parametrize("program", [
    "import functools\n@functools.singledispatch\ndef d(x):\n    return x\n",
    "def g(a: 'evil'):\n    return a\n",
    "def g(a) -> 'evil':\n    return a\n",
    "x: list['evil'] = []\n",
    "from functools import update_wrapper\n",
    "import functools\nfunctools.wraps(f)\n",
    "class A:\n    __annotations__ = {'x': int}\n",
    "class G:\n    def __setattr__(self, k, v):\n        pass\n",
    "class G:\n    def __init_subclass__(cls):\n        pass\n",
    "class A(metaclass=M):\n    pass\n",
    "import numpy as np\nnp.random.mtrand.RandomState()\n",
    "import random\nrandom.Random.mro()[1]()\n",
    "import numpy as np\nnp.random.default_rng(0).bit_generator\n",
    "type(x)\n",
])
def test_strict_use_refuses_code_execution_and_entropy_routes(program):
    assert strict_use(program) is not None


def test_strict_use_accepts_ordinary_classes():
    program = ("from dataclasses import dataclass\n@dataclass\nclass P:\n    x: int = 0\n"
               "    def __post_init__(self):\n        pass\n    def __lt__(self, o):\n"
               "        return self.x < o.x\n    def __add__(self, o):\n        return P(self.x + o.x)\n"
               "def f(a: int, b: list[int]) -> float:\n    return 1.0\n")
    assert strict_use(program) is None


def test_run_harness_reports_kernel_cpu_time(sealed):
    usage = {}
    out, err = run_harness("def f():\n    s = 0\n    for i in range(3_000_000):\n        s += i\n"
                           "    return s\n", HARNESS, usage=usage)
    assert err is None and usage["cpu_s"] > 0.05
