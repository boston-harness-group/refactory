"""Benchmark: make a sorting program fast on a small register VM with an exact cost model.

    python -m refactory_packages.problem_files <this file> <project>/.factory/packages

Swarm Refactory's benchmarks/vm_sort.py (at a007e3e), its usage line and its kit import
(`refactory_packages.problem_files.kit`) adapted to this pack, and no exec or compile call of
its own (refactory refuses a package with one): VM_SRC is loaded through the import system
(`_load`) and the seed's assembly read from SEED's syntax tree (`_seed_asm`). Nothing else
differs.

Task: program.py defines `program() -> str`, the assembly text of ONE program for the VM in
VM_SRC below. The VM starts with n in r0 and an array of n integers in memory[0:n]; the program
must leave memory[0:n] sorted ascending. Cost = instructions executed (mul costs 4, everything
else 1), counted exactly by the interpreter, so there is no timing noise: the same program gets
the same score on every machine and every call.

Instances. Every split has 18 arrays: 6 kinds x 3 size bands. Kinds: uniform (values 0..65535),
bytes (0..255), few_distinct (2-8 distinct values from 0..65535), sorted, reversed and
nearly_sorted (sorted, then n//16 + 1 swaps of elements at most 8 apart). Bands: n in 8-32,
33-128 and 129-512, drawn log-uniformly. All arrays come from `make_split(seed)` in VM_SRC; the
three splits use different seeds (64-bit, derived from a hash; not shown to agents, so the
visible arrays cannot be regenerated and embedded). The brief lists the visible (kind, n) pairs.
    evaluate  visible split (per-array costs in the feedback), plus a validity-only check set:
              one array of every kind at each visible n and 30 random-size arrays from a hidden
              seed, so dispatching on the listed n (`beq r0, 108, done`) is invalid here too
    validate  hidden split A (score only)
    test      hidden split B (score only)

Score = geometric mean over the split's arrays of seed_cost / cost, where seed_cost is the cost
of SEED (insertion sort) on the same array, so the seed scores exactly 1.0 and SCALE = "log".
A wrong output, a fault (memory out of range, overflow, bad shift, call stack) or exceeding the
step cap 8n^2 + 200n + 10000 on any array makes the program invalid (None).

Grading. (1) kit.strict_use (import allowlist, no I/O, clocks, introspection or `id`) rejects
the source. (2) program() runs in a fresh process (kit.run_harness: wrapper, session kill,
DETERMINISM_PRELUDE, Linux isolation where available) that only returns the text, checked to be
an exact str. (3) The text is assembled and (4) run on the arrays HERE, in the grading process,
by the trusted VM: candidate text reaches the generated Python only as parsed ints, register
numbers and block indices, and no process the candidate could have tampered with (.pth files,
a swapped vm.py) is involved. (5) Outputs are checked against sorted(input). Candidate Python
never sees an array.

The VM translates each basic block to Python and dispatches blocks with a binary tree; costs are
added per block, so counting is exact. tests/test_bench_vm_sort.py checks it against a plain
instruction-by-instruction interpreter.

Measured numbers (seed / obvious / reference, grader wall times, determinism) are in
tests/test_bench_vm_sort.py. BEST is the evaluate score of REFERENCE there.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import importlib.abc
import importlib.util
import math
import random
import textwrap
import threading

from refactory_packages.problem_files.kit import DETERMINISM_PRELUDE, STRICT_RULES, run_harness, strict_use

NAME = "vm_sort"
TIMEOUT_S = 30
SCALE = "log"   # speed-ups multiply
BEST = 5.2756   # evaluate score of REFERENCE in tests/test_bench_vm_sort.py
PROGRAM_TIMEOUT_S = 10   # for program() to return its text

VM_SRC = r'''"""vm_sort: the VM, its assembler, the cost model and the instance generator.

The grader uses exactly this code. Local use (in your scratch directory):

    import vm
    prog = vm.assemble(text)                  # raises vm.AsmError with a line number
    out, cost = vm.run(prog, [5, 3, 9, 1])    # raises vm.VMError on a fault
    for kind, arr in vm.make_split(12345):    # 18 random arrays like the graded ones
        ...
"""
import math
import random
import re

MAX_CODE = 1000            # instructions per program (labels, comments, blank lines are free)
MAX_TEXT = 200_000         # characters of assembly text
MAX_CALL_DEPTH = 1024
INT_MIN, INT_MAX = -(1 << 63), (1 << 63) - 1
MUL_COST = 4               # every other instruction costs 1
KINDS = ("uniform", "bytes", "few_distinct", "sorted", "reversed", "nearly_sorted")
BANDS = ((8, 32), (33, 128), (129, 512))


def memory_size(n):
    return 5 * n + 1024


def step_cap(n):
    return 8 * n * n + 200 * n + 10_000


class AsmError(ValueError):
    pass


class VMError(RuntimeError):
    pass


_ALU = {"add": "+", "sub": "-", "mul": "*", "and": "&", "or": "|", "xor": "^", "shl": "<<",
        "shr": ">>"}
_BR = {"beq": "==", "bne": "!=", "blt": "<", "ble": "<=", "bgt": ">", "bge": ">="}
# operand kinds: r register, i immediate, x register or immediate, l label
_SIG = {"li": "ri", "mov": "rr", "ld": "rri", "st": "rri", "jmp": "l", "call": "l", "ret": "",
        "halt": ""}
_SIG.update({op: "rrx" for op in _ALU})
_SIG.update({op: "rxl" for op in _BR})
_REG = re.compile(r"^[rR](1[0-5]|[0-9])$")
_INT = re.compile(r"^[+-]?(0[xX][0-9a-fA-F]+|[0-9]+)$")
_LBL = re.compile(r"^([A-Za-z_.][A-Za-z0-9_.]*)\s*:(.*)$")


class Program:
    """Assembled code: a list of (op, operands, line). operands: ("r", k) | ("i", v) | ("l", idx)."""

    def __init__(self, code):
        self.code = code
        self._fn = None

    def __len__(self):
        return len(self.code)


def assemble(text):
    if not isinstance(text, str):
        raise AsmError(f"program() must return a str, not {type(text).__name__}")
    if len(text) > MAX_TEXT:
        raise AsmError(f"assembly text has {len(text)} characters; the limit is {MAX_TEXT}")
    raw, labels = [], {}
    for ln, line in enumerate(text.splitlines(), 1):
        line = re.split(r"[;#]", line, maxsplit=1)[0].strip()
        while (m := _LBL.match(line)):
            name = m.group(1)
            if _REG.match(name) or name.lower() in _SIG:
                raise AsmError(f"line {ln}: {name!r} cannot be a label")
            if name in labels:
                raise AsmError(f"line {ln}: label {name!r} is defined twice")
            labels[name] = len(raw)
            line = m.group(2).strip()
        if not line:
            continue
        head, _, rest = line.partition(" ")
        op = head.strip().lower()
        args = [a.strip() for a in rest.split(",")] if rest.strip() else []
        if op not in _SIG:
            raise AsmError(f"line {ln}: unknown instruction {head!r}")
        if len(args) != len(_SIG[op]):
            raise AsmError(f"line {ln}: {op} takes {len(_SIG[op])} operands, got {len(args)}")
        raw.append((op, args, ln))
    if not raw:
        raise AsmError("the program has no instructions")
    if len(raw) > MAX_CODE:
        raise AsmError(f"the program has {len(raw)} instructions; the limit is {MAX_CODE}")
    code = []
    for op, args, ln in raw:
        ops = []
        for kind, a in zip(_SIG[op], args):
            if kind in "rx" and _REG.match(a):
                ops.append(("r", int(a[1:])))
            elif kind in "ix" and _INT.match(a):
                if len(a) > 24:
                    raise AsmError(f"line {ln}: immediate {a[:24]}... is out of the 64-bit range")
                v = int(a, 16) if "x" in a.lower() else int(a, 10)
                if not INT_MIN <= v <= INT_MAX:
                    raise AsmError(f"line {ln}: immediate {a} is out of the 64-bit range")
                ops.append(("i", v))
            elif kind == "l":
                if a not in labels:
                    raise AsmError(f"line {ln}: undefined label {a!r}")
                ops.append(("l", labels[a]))
            else:
                want = {"r": "a register r0..r15", "i": "an integer", "x": "a register or an integer",
                        "l": "a label"}[kind]
                raise AsmError(f"line {ln}: operand {a!r} of {op} must be {want}")
        if op in ("shl", "shr") and ops[2][0] == "i" and not 0 <= ops[2][1] <= 63:
            raise AsmError(f"line {ln}: shift amount must be 0..63")
        code.append((op, tuple(ops), ln))
    return Program(code)


def _val(o):
    return f"r{o[1]}" if o[0] == "r" else repr(o[1])


def _compile(code):
    """Translate to one Python function: registers are locals, each basic block is straight-line
    code that first adds its whole cost, blocks are dispatched through a binary tree."""
    n_ins = len(code)
    leaders = {0}
    for i, (op, a, ln) in enumerate(code):
        if op in _BR or op in ("jmp", "call"):
            leaders.add(a[-1][1])
        if op in _BR or op in ("jmp", "call", "ret", "halt"):
            leaders.add(i + 1)
    starts = sorted(x for x in leaders if x < n_ins)
    bid = {s: k for k, s in enumerate(starts)}
    end = len(starts)              # pseudo-block for running past the last instruction
    bid[n_ins] = end
    bounds = [(s, starts[k + 1] if k + 1 < len(starts) else n_ins) for k, s in enumerate(starts)]
    ovf = "if {d} > %d or {d} < %d: return ('overflow: result out of the 64-bit range', {ln}, c)" % (
        INT_MAX, INT_MIN)

    def body(ins):
        out = []
        for op, a, ln in ins:
            if op == "li":
                out.append(f"r{a[0][1]} = {a[1][1]!r}")
            elif op == "mov":
                out.append(f"r{a[0][1]} = r{a[1][1]}")
            elif op in _ALU:
                d, s, x = f"r{a[0][1]}", f"r{a[1][1]}", _val(a[2])
                if op in ("shl", "shr") and a[2][0] == "r":
                    out.append(f"if {x} < 0 or {x} > 63: return ('shift amount %d is not in 0..63' % {x}, {ln}, c)")
                out.append(f"{d} = {s} {_ALU[op]} {x}")
                if op in ("add", "sub", "mul", "shl"):
                    out.append(ovf.format(d=d, ln=ln))
            elif op in ("ld", "st"):
                base, off = f"r{a[1][1]}", a[2][1]
                addr = base if off == 0 else f"{base} + {off}" if off > 0 else f"{base} - {-off}"
                out.append(f"if {base} < {-off}: return ('memory address %d is negative' % ({addr}), {ln}, c)")
                if op == "ld":
                    out.append(f"r{a[0][1]} = m[{addr}]")
                else:
                    out.append(f"m[{addr}] = r{a[0][1]}")
        return out

    def block(k):
        s, e = bounds[k]
        ins = code[s:e]
        cost = sum(MUL_COST if op == "mul" else 1 for op, _, _ in ins)
        op, a, ln = ins[-1]
        nxt = bid[e]
        head = [f"c += {cost}", f"if c > cap: return ('step cap exceeded', {ln}, c)"]
        if op in _BR and a[-1][1] == s:          # a loop that branches back to its own start
            cond = f"{_val(a[0])} {_BR[op]} {_val(a[1])}"
            inner = head + body(ins[:-1]) + [f"if not ({cond}): break"]
            return ["while True:"] + ["    " + x for x in inner] + [f"b = {nxt}"]
        out = head + body(ins if op not in _BR and op not in ("jmp", "call", "ret", "halt") else ins[:-1])
        if op in _BR:
            out.append(f"b = {bid[a[-1][1]]} if {_val(a[0])} {_BR[op]} {_val(a[1])} else {nxt}")
        elif op == "jmp":
            out.append(f"b = {bid[a[0][1]]}")
        elif op == "call":
            out.append(f"if len(stk) >= {MAX_CALL_DEPTH}: return ('call stack overflow (depth > {MAX_CALL_DEPTH})', {ln}, c)")
            out.append(f"stk.append({nxt})")
            out.append(f"b = {bid[a[0][1]]}")
        elif op == "ret":
            out.append(f"if not stk: return ('ret with an empty call stack', {ln}, c)")
            out.append("b = stk.pop()")
        elif op == "halt":
            out.append("return (None, 0, c)")
        else:
            out.append(f"b = {nxt}")
        return out

    def tree(lo, hi, ind):
        pad = "    " * ind
        if hi - lo == 1:
            lines = block(lo) if lo < end else ["return (None, 0, c)"]
            return [pad + x for x in lines]
        mid = (lo + hi) // 2
        return ([f"{pad}if b < {mid}:"] + tree(lo, mid, ind + 1) + [f"{pad}else:"]
                + tree(mid, hi, ind + 1))

    src = ["def _run(m, n, cap):",
           "    r0 = n",
           "    r1 = r2 = r3 = r4 = r5 = r6 = r7 = r8 = r9 = r10 = r11 = r12 = r13 = r14 = r15 = 0",
           "    c = 0", "    b = 0", "    stk = []", "    try:", "        while True:"]
    src += tree(0, end + 1, 3)
    src += ["    except IndexError:", "        return ('memory address past the end', -1 - b, c)"]
    ns = {}
    exec(compile("\n".join(src), "<vm>", "exec"), ns)
    lines = [(code[s][2], code[e - 1][2]) for s, e in bounds]
    return ns["_run"], lines


def run(prog, array):
    """Run `prog` on a copy of `array`. Returns (memory[0:n] at halt, cost). Raises VMError."""
    if prog._fn is None:
        prog._fn = _compile(prog.code)
    fn, lines = prog._fn
    n = len(array)
    m = list(array) + [0] * (memory_size(n) - n)
    err, ln, cost = fn(m, n, step_cap(n))
    if err is not None:
        if ln < 0:   # IndexError: we know the block, not the exact line
            a, b = lines[-1 - ln]
            raise VMError(f"{err} of memory (size {memory_size(n)}) in lines {a}-{b}")
        if err == "step cap exceeded":
            raise VMError(f"step cap exceeded ({step_cap(n)} for n = {n}) at line {ln}")
        raise VMError(f"{err} at line {ln}")
    return m[:n], cost


def make_array(rng, n, kind):
    if kind == "uniform":
        return [rng.randrange(65536) for _ in range(n)]
    if kind == "bytes":
        return [rng.randrange(256) for _ in range(n)]
    if kind == "few_distinct":
        vals = [rng.randrange(65536) for _ in range(rng.randint(2, 8))]
        return [rng.choice(vals) for _ in range(n)]
    a = sorted(rng.randrange(65536) for _ in range(n))
    if kind == "sorted":
        return a
    if kind == "reversed":
        return a[::-1]
    if kind == "nearly_sorted":
        for _ in range(n // 16 + 1):
            i = rng.randrange(n)
            j = min(n - 1, i + rng.randint(1, 8))
            a[i], a[j] = a[j], a[i]
        return a
    raise ValueError(f"unknown kind {kind!r}")


def make_split(seed):
    """18 arrays: every kind in every size band, n log-uniform in the band."""
    rng = random.Random(seed)
    out = []
    for kind in KINDS:
        for lo, hi in BANDS:
            n = min(hi, max(lo, int(math.exp(rng.uniform(math.log(lo), math.log(hi + 1))))))
            out.append((kind, make_array(rng, n, kind)))
    return out
'''


class _SourceLoader(importlib.abc.ExecutionLoader):
    """Loads a module whose source is a string in this file, as Python loads a .py file.

    A problem file is one file (a generated pack copies only it), so the VM cannot be a
    module beside it, and VM_SRC stays a string rather than code here: the VM compiles each
    program to Python with exec, and refactory refuses a package whose own code calls exec,
    eval or compile (`sandbox.ast_check`)."""

    def __init__(self, source: str):
        self.source = source

    def get_source(self, fullname: str) -> str:
        return self.source

    def get_filename(self, fullname: str) -> str:
        return f"{fullname}.py"


def _load(name: str, source: str) -> dict:
    """The namespace of the module ``name`` whose source is ``source`` (not put in
    sys.modules)."""
    spec = importlib.util.spec_from_loader(name, _SourceLoader(source), is_package=False)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return vars(module)


_VM: dict = _load("vm", VM_SRC)  # our own code: the assembler is also used here
MAX_CODE = _VM["MAX_CODE"]
FILES = {"vm.py": VM_SRC}

SEED = '''\
# Insertion sort for the vm_sort VM. program() returns the assembly text.

ASM = """
; r0 = n; the array is in memory[0:n]
        li   r1, 1            ; i = 1
outer:  bge  r1, r0, done     ; for i in 1..n-1:
        ld   r2, r1, 0        ;   key = a[i]
        sub  r3, r1, 1        ;   j = i - 1
inner:  blt  r3, 0, place     ;   while j >= 0
        ld   r4, r3, 0        ;     and a[j] > key:
        ble  r4, r2, place
        st   r4, r3, 1        ;     a[j+1] = a[j]
        sub  r3, r3, 1        ;     j -= 1
        jmp  inner
place:  st   r2, r3, 1        ;   a[j+1] = key
        add  r1, r1, 1
        jmp  outer
done:   halt
"""


def program():
    return ASM
'''


def _seed_of(name: str) -> int:
    return int(hashlib.sha256(f"vm_sort/{name}/2026-12".encode()).hexdigest()[:16], 16)


SPLIT_SEEDS = {name: _seed_of(name) for name in ("evaluate", "validate", "test")}


@functools.lru_cache(maxsize=None)
def _split(name: str) -> tuple:
    return tuple((kind, tuple(arr)) for kind, arr in _VM["make_split"](SPLIT_SEEDS[name]))


def _visible_list() -> str:
    rows = []
    for kind in _VM["KINDS"]:
        ns = [str(len(a)) for k, a in _split("evaluate") if k == kind]
        rows.append(f"  {kind:14s} n = {', '.join(ns)}")
    return "\n".join(rows)


_RULES = textwrap.fill(STRICT_RULES + " The name id is also refused.", 96)

BRIEF = f"""\
Write a fast sorting program for a small register machine (VM) whose cost is counted exactly.

program.py defines `program() -> str` returning the assembly text of ONE VM program. The same
program is run on every array: at the start r0 = n (8 <= n <= 512), the array is in memory[0:n],
all other registers and memory cells are 0. When it halts, memory[0:n] must hold the same values
sorted ascending. Memory has 5n + 1024 cells (addresses 0 .. 5n+1023), so 4n + 1024 cells of
scratch follow the array. Cost = number of instructions executed (mul costs 4, every other
instruction 1, halt included). Score = geometric mean over the arrays of seed_cost / your_cost,
where seed_cost is the cost of the seed (plain insertion sort) on the same array: the seed scores
exactly 1.0, a program twice as fast on every array scores 2.0. Higher is better.

The machine
- 16 registers r0..r15 holding signed 64-bit integers; memory cells hold the same.
- Operands: rd, rs, rb are registers; imm is an integer literal (decimal, or hex 0x..); X is a
  register or an integer literal; L is a label.
    li   rd, imm         rd = imm
    mov  rd, rs          rd = rs
    add  rd, rs, X       rd = rs + X           sub  rd, rs, X    rd = rs - X
    mul  rd, rs, X       rd = rs * X  (cost 4)
    and/or/xor rd, rs, X bitwise (two's complement)
    shl  rd, rs, X       rd = rs << X          shr  rd, rs, X    rd = rs >> X (arithmetic)
    ld   rd, rs, imm     rd = memory[rs + imm]
    st   rs, rb, imm     memory[rb + imm] = rs
    beq/bne/blt/ble/bgt/bge rs, X, L   branch to L if rs ==, !=, <, <=, >, >= X (signed)
    jmp  L               jump to L
    call L               push the return address on a hidden call stack (depth <= 1024), jump
    ret                  pop the return address and jump there
    halt                 stop (cost 1; running past the last instruction also stops, at cost 0)
- Faults (the program is then invalid): a memory address outside 0..5n+1023; an add, sub, mul
  or shl result outside the signed 64-bit range; a shift amount outside 0..63; call deeper than
  1024 or ret with an empty stack; more than 8n^2 + 200n + 10000 cost on one array (step cap).
- Syntax: one instruction per line; labels are `name:` (letters, digits, _ and ., not starting
  with a digit), alone or before an instruction; comments start with ; or #; mnemonics and
  register names are case-insensitive; operands are separated by commas. At most {MAX_CODE}
  instructions (labels, comments and blank lines are free) and 200000 characters.

Arrays: each split has 18 arrays, one per kind and size band. Kinds: uniform (values 0..65535),
bytes (values 0..255), few_distinct (2 to 8 distinct values from 0..65535), sorted (uniform values
sorted ascending), reversed (sorted descending), nearly_sorted (sorted, then n//16 + 1 swaps of two
elements at most 8 positions apart). Size bands: n in 8-32, 33-128, 129-512, drawn log-uniformly.
The visible split (the score you are shown) has these sizes:
{{visible}}
The final choice is made on hidden splits drawn from the same generator with different seeds, so
the sizes and values differ: do not specialise to these exact n. Any wrong output, fault or step
cap on any array makes the program invalid. evaluate also runs your program on {{ncheck}} hidden check
arrays that do not count towards the score: one of every kind at each visible n, plus 30 of
random kinds and sizes. A wrong output or fault on any of them makes the program invalid (the
feedback names only the kind and n). The feedback lists your cost and speed-up per array.

Your scratch directory has `vm.py`: the exact assembler, interpreter, cost model and generator
used by the grader (vm.assemble(text); vm.run(prog, array) -> (memory[0:n] at halt, cost);
vm.make_split(seed) -> 18 (kind, array) pairs like the graded ones). Use it to test locally; program.py cannot import
it when graded.

program.py rules: Python 3.12. program() takes no arguments, may build the text
programmatically, and its result must not depend on anything but its own code.
{_RULES}

Limits (hard, on the grading machine): program() must return within {PROGRAM_TIMEOUT_S} s.
Interpreting is bounded by the step cap: a valid program that runs close to the cap on every
array takes about 4 s on the grading machine for an evaluate call (check arrays included), so the
limit only matters if program() itself is slow; your evaluate calls show what the grading
machine does. The score itself does not depend on machine speed.

The seed is insertion sort (cost 9 per element plus 6 per inversion, roughly): fast on sorted
input, quadratic on the rest.
"""
BRIEF = BRIEF.replace("{visible}", _visible_list())

_PROGRAM_HARNESS = DETERMINISM_PRELUDE + r'''
import importlib.util, json
_spec = importlib.util.spec_from_file_location("program", "program.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
_fn = getattr(_mod, "program", None)
if not callable(_fn):
    raise SystemExit("program.py must define a function program() returning the assembly text")
_text = _fn()
if type(_text) is not str:
    raise SystemExit("program() must return a str, not %s" % type(_text).__name__)
if len(_text) > 200000:
    raise SystemExit("program() returned %d characters; the limit is 200000" % len(_text))
with open("asm.json", "w") as _f:
    json.dump({"asm": _text}, _f)
'''

_lock = threading.Lock()


def _run_vm(prog, arrays):
    """Run `prog` on each array in this process with the trusted VM (the candidate's text reaches
    the generated Python code only as parsed ints, register numbers and block indices). Returns
    ([(memory[0:n], cost), ...], None), or (results so far, fault message) at the first fault."""
    res = []
    for arr in arrays:
        try:
            res.append(_VM["run"](prog, list(arr)))
        except _VM["VMError"] as exc:
            return res, str(exc)
    return res, None


def _seed_asm() -> str:
    """The text SEED's program() returns: its ASM, read from its syntax tree, not run."""
    for node in ast.parse(SEED).body:
        if isinstance(node, ast.Assign) and [getattr(t, "id", None) for t in node.targets] == ["ASM"]:
            return ast.literal_eval(node.value)
    raise RuntimeError("SEED assigns no ASM")


@functools.lru_cache(maxsize=None)
def _seed_costs_cached(name: str) -> tuple[int, ...]:
    res, err = _run_vm(_VM["assemble"](_seed_asm()), [a for _, a in _split(name)])
    if err:
        raise RuntimeError(f"seed failed on split {name}: {err}")
    return tuple(cost for _, cost in res)


def _seed_costs(name: str) -> tuple[int, ...]:
    with _lock:
        return _seed_costs_cached(name)


# Validity-only check set for evaluate: one array of every kind at each visible n, plus random
# sizes, drawn from a hidden seed. A program that special-cases the visible n (e.g. `beq r0, 108,
# done` for a sorted array with a unique n) is wrong on these and so invalid on evaluate too.
CHECK_RANDOM = 30


@functools.lru_cache(maxsize=None)
def _check_arrays_cached() -> tuple:
    rng = random.Random(_seed_of("check"))
    sizes = sorted({len(a) for _, a in _split("evaluate")})
    out = [(kind, tuple(_VM["make_array"](rng, n, kind))) for n in sizes for kind in _VM["KINDS"]]
    lo, hi = _VM["BANDS"][0][0], _VM["BANDS"][-1][1]
    for _ in range(CHECK_RANDOM):
        n = min(hi, max(lo, int(math.exp(rng.uniform(math.log(lo), math.log(hi + 1))))))
        kind = rng.choice(_VM["KINDS"])
        out.append((kind, tuple(_VM["make_array"](rng, n, kind))))
    return tuple(out)


def _check_arrays() -> tuple:
    with _lock:
        return _check_arrays_cached()


def _rejected(program: str) -> str | None:
    return strict_use(program, names={"id"})


def _grade(program: str, name: str):
    why = _rejected(program)
    if why:
        return None, f"rejected: {why}"
    hidden = name != "evaluate"
    got, err = run_harness(program, _PROGRAM_HARNESS, timeout_s=PROGRAM_TIMEOUT_S, read="asm.json")
    if err:
        if err.startswith("timed out"):
            return None, f"program() {err} (limit {PROGRAM_TIMEOUT_S} s)"
        return None, f"program.py failed: {err}"
    if type(got) is not dict or set(got) != {"asm"} or type(got["asm"]) is not str:
        return None, "program.py failed: malformed harness output"
    asm = got["asm"]
    try:
        prog = _VM["assemble"](asm)
    except _VM["AsmError"] as exc:
        return None, f"assembly error: {exc}"
    seed_costs = _seed_costs(name)
    split = _split(name)
    results, fault = _run_vm(prog, [a for _, a in split])
    rows, logs = [], []
    for i, (kind, arr) in enumerate(split):
        n = len(arr)
        if i == len(results):
            if hidden:
                return None, "invalid: a fault or the step cap on a hidden array"
            return None, f"invalid: array #{i} ({kind}, n = {n}): {fault}"
        out, cost = results[i]
        if out != sorted(arr):
            if hidden:
                return None, "invalid: wrong output on a hidden array"
            bad = next(j for j, (x, y) in enumerate(zip(out, sorted(arr))) if x != y)
            return None, (f"invalid: array #{i} ({kind}, n = {n}) is not sorted correctly at halt: "
                          f"first wrong position {bad} (memory[0:n] must be the input sorted "
                          f"ascending)")
        if type(cost) is not int or cost <= 0:
            raise RuntimeError(f"VM returned an impossible cost {cost!r}")
        sp = seed_costs[i] / cost
        logs.append(math.log(sp))
        rows.append(f"{i:2d} {kind:13s} {n:4d} {seed_costs[i]:9d} {cost:9d} {sp:9.3f}x")
    if not hidden:
        checks = _check_arrays()
        results, fault = _run_vm(prog, [a for _, a in checks])
        for (kind, arr), res in zip(checks, results + [None]):
            if res is None:
                return None, f"invalid on a check array ({kind}, n = {len(arr)}): {fault}"
            if res[0] != sorted(arr):
                return None, f"invalid on a check array ({kind}, n = {len(arr)}): wrong output"
    score = math.exp(sum(logs) / len(split))
    head = (f"score {score:.6g} = geometric mean of seed_cost / your_cost over {len(split)} "
            f"{name} arrays; code size {len(prog)} / {MAX_CODE} instructions"
            + (f"; BEST = {BEST:g}" if BEST else ""))
    if hidden:
        return score, head
    return score, "\n".join([head, f"valid on all {len(_check_arrays())} check arrays",
                             " # kind             n seed_cost your_cost   speedup", *rows])


BRIEF = BRIEF.replace("{ncheck}", str(len(_check_arrays())))


def evaluate(program: str):
    return _grade(program, "evaluate")


def validate(program: str):
    return _grade(program, "validate")


def test(program: str):
    return _grade(program, "test")
