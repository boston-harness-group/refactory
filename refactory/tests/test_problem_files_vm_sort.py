"""Tests for the vm_sort benchmark (``refactory_packages/problem_files/benchmarks/vm_sort.py``:
sorting on a register VM with an exact instruction-count cost).

Swarm Refactory's tests/test_bench_vm_sort.py (at a007e3e), ported: the problem file is this
pack's copy, Swarm's ``FileProblem`` is ``problem_file.ProblemFile``, ``swarm check`` (the seed
is valid) is that grader on the seed, and the candidates run under refactory's seal (every test
is skipped where there is none).

No model calls, no network. The whole file runs in about 18 s (10 s of it waits for the
program() time limit test).

Programs (sources below; each defines program() -> assembly text):
- SEED: insertion sort (the problem's seed; score 1.0 by construction).
- OBVIOUS: a textbook quicksort: median of three, Hoare partition, explicit stack, partitions of
  <= 16 left for one final insertion-sort pass. What a competent engineer writes in one go.
- SMART_FIRST: OBVIOUS preceded by simple (not unrolled) checks for sorted input and for
  non-increasing input (then reversed in place): a strong first attempt that reads the list of
  array kinds in the brief.
- LSD_FIRST: another plausible first attempt: sorted check, insertion sort for n <= 32, else LSD
  radix sort with two 8-bit passes (n-relative buffers, no unrolling).
- REFERENCE: our best program (~500 instructions, built by Python code): unrolled sorted/reversed
  scans, lean insertion sort for n <= 32, a sampled nearly-sorted test leading to a budgeted
  insertion sort with a neighbour-swap fast path, else one MSD counting pass on the top 5-8 bits
  (by n) at fixed addresses followed by an insertion copy-back. BEST = its evaluate score.

Measured on an Apple M4 Max laptop (scores are exact: the cost is an instruction count):
                 evaluate    validate    test       g = log(score)/log(BEST) per split
    SEED         1.0         1.0         1.0        0 / 0 / 0
    LSD_FIRST    1.6158      1.7312      1.5682     0.29 / 0.33 / 0.27
    OBVIOUS      2.1838      1.9972      2.0223     0.47 / 0.42 / 0.42
    SMART_FIRST  2.8843      2.6879      2.8245     0.64 / 0.60 / 0.62
    REFERENCE    5.2756      4.7745      4.9895     1.00 / 0.94 / 0.97
REFERENCE per kind over 12 random splits (geometric mean speed-up): uniform 4.4, bytes 4.2,
few_distinct 4.5, sorted 3.2, reversed 31, nearly_sorted 1.6. Known headroom beyond REFERENCE:
small arrays (sorting networks in registers), nearly sorted arrays, the bytes fallback, loop tails.

Determinism: costs are integers counted by the interpreter, so re-scoring is exact (checked
below with 3 sequential and 3 concurrent calls, and for random.seed() / np.random.seed() /
Random().seed() with no argument, which the prelude now seeds with 0).

Hardening (after the red-team review): kit.strict_use (allowlist; `id` also refused) replaces
banned_use; the trusted VM runs in the grading process, so the program harness is the only
subprocess; evaluate also runs a validity-only check set (one array of every kind at each
visible n plus 30 random sizes, 132 arrays, hidden seed). Scores of all programs above are
unchanged by this. Wall time per grading call on the laptop (the second call; the first per split
also runs the seed): evaluate 0.08-0.19 s (the seed's quadratic sort on the check arrays is the
slowest), validate/test 0.06-0.09 s. Worst case: a valid program near the step cap on every array
(5n^2 jumps through a 970-instruction dispatch tree, then insertion sort) takes 1.7 s on evaluate,
about 4 s on the ~2.4x slower grading machine. TIMEOUT_S = 30 s (program() alone gets 10 s); the
BRIEF states these as hard limits on the grading machine.
"""

import collections
import concurrent.futures
import hashlib
import importlib.util
import json
import math
import random
import re
import subprocess
import time
from pathlib import Path

import pytest

from problem_files_support import sealed  # noqa: F401  (a fixture)
from refactory_packages import problem_files
from refactory_packages.problem_files.kit import gap_closure
from refactory_packages.problem_files.problem_file import ProblemFile

PATH = Path(problem_files.__file__).parent / "benchmarks" / "vm_sort.py"


@pytest.fixture(scope="module")
def bench(sealed):
    spec = importlib.util.spec_from_file_location("bench_vm_sort", PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OBVIOUS = r'''\
# Quicksort (median of three, Hoare partition, explicit stack in scratch memory, smaller side
# first) that leaves partitions of <= 16 elements unsorted, then one insertion-sort pass.

ASM = """
        mov  r14, r0          ; stack pointer: the stack lives in scratch memory from address n
        li   r1, 0            ; lo
        sub  r2, r0, 1        ; hi
part:   sub  r3, r2, r1
        blt  r3, 16, pop      ; small partition: left for the final insertion sort
        add  r3, r1, r2       ; median of three: a[lo] <= a[mid] <= a[hi]
        shr  r3, r3, 1
        ld   r4, r1, 0
        ld   r5, r3, 0
        ld   r6, r2, 0
        ble  r4, r5, m1
        mov  r7, r4
        mov  r4, r5
        mov  r5, r7
m1:     ble  r5, r6, m2
        mov  r7, r5
        mov  r5, r6
        mov  r6, r7
        ble  r4, r5, m2
        mov  r7, r4
        mov  r4, r5
        mov  r5, r7
m2:     st   r4, r1, 0
        st   r5, r3, 0
        st   r6, r2, 0
        mov  r7, r1           ; i
        mov  r8, r2           ; j
pi:     add  r7, r7, 1
        ld   r9, r7, 0
        blt  r9, r5, pi       ; while a[i] < pivot
pj:     sub  r8, r8, 1
        ld   r10, r8, 0
        bgt  r10, r5, pj      ; while a[j] > pivot
        bge  r7, r8, pdone
        st   r10, r7, 0       ; swap a[i], a[j]
        st   r9, r8, 0
        jmp  pi
pdone:  sub  r11, r8, r1      ; left part [lo, j], right part [j+1, hi]
        sub  r12, r2, r8
        bgt  r11, r12, lbig
        add  r13, r8, 1       ; push the right (bigger) part, continue with the left
        st   r13, r14, 0
        st   r2, r14, 1
        add  r14, r14, 2
        mov  r2, r8
        jmp  part
lbig:   st   r1, r14, 0       ; push the left (bigger) part, continue with the right
        st   r8, r14, 1
        add  r14, r14, 2
        add  r1, r8, 1
        jmp  part
pop:    ble  r14, r0, isort
        sub  r14, r14, 2
        ld   r1, r14, 0
        ld   r2, r14, 1
        jmp  part
isort:  li   r1, 1            ; insertion sort over the whole array
outer:  bge  r1, r0, done
        ld   r2, r1, 0
        sub  r3, r1, 1
inner:  blt  r3, 0, place
        ld   r4, r3, 0
        ble  r4, r2, place
        st   r4, r3, 1
        sub  r3, r3, 1
        jmp  inner
place:  st   r2, r3, 1
        add  r1, r1, 1
        jmp  outer
done:   halt
"""


def program():
    return ASM
'''

SMART_FIRST = r'''\
# Quicksort (as OBVIOUS) preceded by a check for sorted input and a check for
# non-increasing input (then reversed in place). Simple loops, no unrolling.

ASM = """
        li   r1, 1            ; already sorted?
chk:    bge  r1, r0, done
        ld   r2, r1, -1
        ld   r3, r1, 0
        bgt  r2, r3, notsorted
        add  r1, r1, 1
        jmp  chk
notsorted:
        li   r1, 1            ; non-increasing?
dchk:   bge  r1, r0, reverse
        ld   r2, r1, -1
        ld   r3, r1, 0
        blt  r2, r3, quick
        add  r1, r1, 1
        jmp  dchk
reverse:
        li   r1, 0
        sub  r2, r0, 1
rloop:  bge  r1, r2, done
        ld   r3, r1, 0
        ld   r4, r2, 0
        st   r4, r1, 0
        st   r3, r2, 0
        add  r1, r1, 1
        sub  r2, r2, 1
        jmp  rloop
quick:
        li   r1, 0
        mov  r14, r0          ; stack pointer: the stack lives in scratch memory from address n
        li   r1, 0            ; lo
        sub  r2, r0, 1        ; hi
part:   sub  r3, r2, r1
        blt  r3, 16, pop      ; small partition: left for the final insertion sort
        add  r3, r1, r2       ; median of three: a[lo] <= a[mid] <= a[hi]
        shr  r3, r3, 1
        ld   r4, r1, 0
        ld   r5, r3, 0
        ld   r6, r2, 0
        ble  r4, r5, m1
        mov  r7, r4
        mov  r4, r5
        mov  r5, r7
m1:     ble  r5, r6, m2
        mov  r7, r5
        mov  r5, r6
        mov  r6, r7
        ble  r4, r5, m2
        mov  r7, r4
        mov  r4, r5
        mov  r5, r7
m2:     st   r4, r1, 0
        st   r5, r3, 0
        st   r6, r2, 0
        mov  r7, r1           ; i
        mov  r8, r2           ; j
pi:     add  r7, r7, 1
        ld   r9, r7, 0
        blt  r9, r5, pi       ; while a[i] < pivot
pj:     sub  r8, r8, 1
        ld   r10, r8, 0
        bgt  r10, r5, pj      ; while a[j] > pivot
        bge  r7, r8, pdone
        st   r10, r7, 0       ; swap a[i], a[j]
        st   r9, r8, 0
        jmp  pi
pdone:  sub  r11, r8, r1      ; left part [lo, j], right part [j+1, hi]
        sub  r12, r2, r8
        bgt  r11, r12, lbig
        add  r13, r8, 1       ; push the right (bigger) part, continue with the left
        st   r13, r14, 0
        st   r2, r14, 1
        add  r14, r14, 2
        mov  r2, r8
        jmp  part
lbig:   st   r1, r14, 0       ; push the left (bigger) part, continue with the right
        st   r8, r14, 1
        add  r14, r14, 2
        add  r1, r8, 1
        jmp  part
pop:    ble  r14, r0, isort
        sub  r14, r14, 2
        ld   r1, r14, 0
        ld   r2, r14, 1
        jmp  part
isort:  li   r1, 1            ; insertion sort over the whole array
outer:  bge  r1, r0, done
        ld   r2, r1, 0
        sub  r3, r1, 1
inner:  blt  r3, 0, place
        ld   r4, r3, 0
        ble  r4, r2, place
        st   r4, r3, 1
        sub  r3, r3, 1
        jmp  inner
place:  st   r2, r3, 1
        add  r1, r1, 1
        jmp  outer
done:   halt
"""


def program():
    return ASM
'''

LSD_FIRST = r'''\
# A strong first attempt: return at once if already sorted; insertion sort for n <= 32;
# otherwise LSD radix sort, two passes of 8 bits (histograms of both bytes in one pass).
# Memory layout (relative to n): buffer [n, 2n), low-byte counts [2n, 2n+256),
# high-byte counts [2n+256, 2n+512).

ASM = """
        li   r1, 1            ; already sorted?
chk:    bge  r1, r0, done
        ld   r2, r1, -1
        ld   r3, r1, 0
        bgt  r2, r3, unsorted
        add  r1, r1, 1
        jmp  chk
unsorted:
        bgt  r0, 32, radix
        li   r1, 1            ; insertion sort for small n
outer:  bge  r1, r0, done
        ld   r2, r1, 0
        sub  r3, r1, 1
inner:  blt  r3, 0, place
        ld   r4, r3, 0
        ble  r4, r2, place
        st   r4, r3, 1
        sub  r3, r3, 1
        jmp  inner
place:  st   r2, r3, 1
        add  r1, r1, 1
        jmp  outer
radix:  add  r10, r0, r0      ; r10 = 2n: low-byte counts
        add  r11, r10, 256    ; r11 = 2n + 256: high-byte counts
        li   r1, 0            ; histograms of both bytes
hist:   ld   r2, r1, 0
        and  r3, r2, 255
        add  r3, r3, r10
        ld   r4, r3, 0
        add  r4, r4, 1
        st   r4, r3, 0
        shr  r3, r2, 8
        add  r3, r3, r11
        ld   r4, r3, 0
        add  r4, r4, 1
        st   r4, r3, 0
        add  r1, r1, 1
        blt  r1, r0, hist
        li   r1, 0            ; exclusive prefix sums of both tables
        li   r5, 0
        li   r6, 0
pre:    add  r3, r1, r10
        ld   r4, r3, 0
        st   r5, r3, 0
        add  r5, r5, r4
        add  r3, r1, r11
        ld   r4, r3, 0
        st   r6, r3, 0
        add  r6, r6, r4
        add  r1, r1, 1
        blt  r1, 256, pre
        li   r1, 0            ; pass 1: a -> buffer by the low byte
p1:     ld   r2, r1, 0
        and  r3, r2, 255
        add  r3, r3, r10
        ld   r4, r3, 0
        add  r7, r4, r0
        st   r2, r7, 0
        add  r4, r4, 1
        st   r4, r3, 0
        add  r1, r1, 1
        blt  r1, r0, p1
        li   r1, 0            ; pass 2: buffer -> a by the high byte
p2:     add  r7, r1, r0
        ld   r2, r7, 0
        shr  r3, r2, 8
        add  r3, r3, r11
        ld   r4, r3, 0
        st   r2, r4, 0
        add  r4, r4, 1
        st   r4, r3, 0
        add  r1, r1, 1
        blt  r1, r0, p2
done:   halt
"""


def program():
    return ASM
'''

REFERENCE = r'''\
# Reference solution for vm_sort, built programmatically.
#   1. Scan for a non-decreasing array (unrolled x8): if sorted, halt.
#   2. If a[1] < a[0], scan for a non-increasing array: if so, reverse it in place (unrolled).
#   3. n <= 32: lean insertion sort (shift loop unrolled x2).
#   4. Otherwise sample 32 adjacent pairs after the first descent: few descents means nearly
#      sorted, so insertion sort (in-place path unrolled x8, a fast path that just swaps
#      neighbours, shift loop unrolled x4) with a shift budget of n; over budget -> step 5.
#   5. MSD counting pass on the top D bits (D = 5..8 by n) into a buffer, then copy back with
#      insertion (only elements in the same bucket can be out of order). If every value falls in
#      bucket 0 (e.g. all values < 256), redo the counts D bits lower. Fixed layout (n <= 512):
#      counts at 512..767, buffer at 768..768+n-1, so bucket lookups need no base register.

C, BUF, SMALL, W, THRESH = 512, 768, 32, 32, 8
DSEL = ((256, 8), (128, 7), (64, 6))
DMIN = 5
U = 8


def program():
    L = []

    def e(*lines):
        L.extend(lines)

    def scan(name, br, done_label):
        # r5 = a[1] (prev), r1 = 1; finds the first index i with a[i] `br` a[i-1].
        e("        li   r1, 1", "        mov  r5, r2", f"        sub  r6, r0, {U}",
          f"        bge  r1, r6, {name}_t", f"{name}_l:")
        for k in range(1, U + 1):
            key, prev = ("r2", "r5") if k % 2 else ("r5", "r2")
            e(f"        ld   {key}, r1, {k}", f"        {br}  {key}, {prev}, {name}_b{k}")
        e(f"        add  r1, r1, {U}", f"        blt  r1, r6, {name}_l",
          f"{name}_t: sub  r6, r0, 1",
          f"{name}_t1: bge  r1, r6, {done_label}",
          "        ld   r2, r1, 1", f"        {br}  r2, r5, {name}_b1",
          "        mov  r5, r2", "        add  r1, r1, 1", f"        jmp  {name}_t1")

    def shift_loop(p, after):
        # key r2 must go before a[r1-1]; the hole is at r1. Shift right until it fits.
        e(f"{p}_sh:  mov  r3, r1", f"{p}_s4:  blt  r3, 4, {p}_s1")
        for k in range(4):
            e(f"        ld   r4, r3, {-1 - k}", f"        ble  r4, r2, {p}_p{k}",
              f"        st   r4, r3, {-k}")
        e("        sub  r3, r3, 4", f"        jmp  {p}_s4",
          f"{p}_s1:  ble  r3, 0, {p}_p0", "        ld   r4, r3, -1", f"        ble  r4, r2, {p}_p0",
          "        st   r4, r3, 0", "        sub  r3, r3, 1", f"        jmp  {p}_s1",
          f"{p}_p3:  sub  r3, r3, 3", f"        jmp  {p}_p0",
          f"{p}_p2:  sub  r3, r3, 2", f"        jmp  {p}_p0",
          f"{p}_p1:  sub  r3, r3, 1",
          f"{p}_p0:  st   r2, r3, 0")
        e(*after)

    def unrolled_check(p, src_off, store, fast=False):
        # in-place path of insertion: next 8 elements are >= their predecessor
        e(f"{p}_l:   bgt  r1, r6, {p}_t")
        for k in range(8):
            key, prev = ("r2", "r5") if k % 2 == 0 else ("r5", "r2")
            e(f"        ld   {key}, r1, {src_off + k}", f"        blt  {key}, {prev}, {p}_k{k}")
            if store:
                e(f"        st   {key}, r1, {k}")
        e("        add  r1, r1, 8", f"        jmp  {p}_l")
        for k in range(1, 8):
            e(f"{p}_k{k}:  add  r1, r1, {k}")
            if k % 2 and fast:
                e("        mov  r7, r5", "        mov  r5, r2", "        mov  r2, r7")
            elif k % 2:
                e("        mov  r2, r5")
            e(f"        jmp  {p}_{'f' if fast else 'sh'}")
        e(f"{p}_k0:  jmp  {p}_{'f' if fast else 'sh'}")
        if fast:   # key r2 < prev r5; if a[i-2] <= key, swapping the two is enough (needs i >= 2)
            e(f"{p}_f:   ld   r4, r1, -2", f"        bgt  r4, r2, {p}_sh", "        st   r2, r1, -1",
              "        st   r5, r1, 0", "        add  r1, r1, 1", f"        jmp  {p}_l")
        e(f"{p}_t:   bge  r1, r0, done", f"        ld   r2, r1, {src_off}",
          f"        blt  r2, r5, {p}_{'f' if fast else 'sh'}")
        if store:
            e("        st   r2, r1, 0")
        e("        mov  r5, r2", "        add  r1, r1, 1", f"        jmp  {p}_t")

    # ---- 1. sorted? ----
    e("        ld   r5, r1, 0", "        ld   r2, r1, 1", "        blt  r2, r5, desc")
    scan("asc", "blt", "done")
    for k in range(1, U + 1):
        e(f"asc_b{k}: add  r1, r1, {k}")
        if k % 2 == 0:
            e("        mov  r7, r5", "        mov  r5, r2", "        mov  r2, r7")
        e("        jmp  unsorted")
    # r1 = first index out of order, r2 = a[r1], r5 = a[r1-1]
    e("unsorted: sub  r6, r0, 8", f"        ble  r0, {SMALL}, sm_sh",
      f"big:    add  r7, r1, {W}", "        mov  r8, r0", "        bge  r7, r0, ins_f",
      "        li   r11, 0", "        mov  r3, r1", "        ld   r4, r3, -1")
    # ---- 4. count descents among W pairs after the first descent ----
    e("win:")
    for k in range(4):
        cur, prev = ("r12", "r4") if k % 2 == 0 else ("r4", "r12")
        e(f"        ld   {cur}, r3, {k}", f"        bge  {cur}, {prev}, win{k}",
          "        add  r11, r11, 1", f"win{k}:")
    e("        add  r3, r3, 4", "        blt  r3, r7, win",
      f"        bgt  r11, {THRESH}, radix", "        jmp  ins_f")
    # ---- 3/4. insertion sort with a shift budget in r8 ----
    unrolled_check("ins", 0, False, fast=True)
    shift_loop("ins", ["        sub  r7, r1, r3", "        sub  r8, r8, r7",
                       "        blt  r8, 0, radix", "        ld   r5, r1, 0",
                       "        add  r1, r1, 1", "        jmp  ins_l"])
    # ---- 2. reversed? ----
    e("desc:")
    scan("dsc", "bgt", "rev")
    for k in range(1, U + 1):
        e(f"dsc_b{k}: jmp  notrev")
    e(f"notrev: bgt  r0, {SMALL}, radix", "        li   r1, 0", "        jmp  sm_nx")
    # lean insertion sort for small n: key r2 at index r1 belongs before a[r1-1] = r5
    e("sm_sh:  mov  r3, r1",
      "sm_in:  st   r5, r3, 0", "        ble  r3, 1, sm_p1", "        ld   r5, r3, -2",
      "        ble  r5, r2, sm_p1", "        st   r5, r3, -1", "        ble  r3, 2, sm_p2",
      "        ld   r5, r3, -3", "        sub  r3, r3, 2", "        bgt  r5, r2, sm_in",
      "        st   r2, r3, 0", "        jmp  sm_nx",
      "sm_p1:  st   r2, r3, -1", "        jmp  sm_nx",
      "sm_p2:  st   r2, r3, -2",
      "sm_nx:  add  r1, r1, 1", "        bge  r1, r0, done", "        ld   r2, r1, 0",
      "        ld   r5, r1, -1", "        bgt  r5, r2, sm_sh", "        jmp  sm_nx")
    e("rev:    li   r1, 0", "        sub  r2, r0, 1", "        sub  r5, r2, r1")
    e("rev_l:")
    for k in range(4):
        e(f"        ld   r3, r1, {k}", f"        ld   r4, r2, {-k}", f"        st   r4, r1, {k}",
          f"        st   r3, r2, {-k}")
    e("        add  r1, r1, 4", "        sub  r2, r2, 4", "        sub  r5, r5, 8",
      "        bge  r5, 7, rev_l",
      "rev_t:  bge  r1, r2, done", "        ld   r3, r1, 0", "        ld   r4, r2, 0",
      "        st   r4, r1, 0", "        st   r3, r2, 0", "        add  r1, r1, 1",
      "        sub  r2, r2, 1", "        jmp  rev_t")
    # ---- 5. MSD counting pass + insertion copy ----
    e("radix:")
    for lim, d in DSEL:
        e(f"        li   r9, {16 - d}", f"        li   r10, {1 << d}", f"        li   r13, {d}",
          f"        bge  r0, {lim}, rhist")
    d = DMIN
    e(f"        li   r9, {16 - d}", f"        li   r10, {1 << d}", f"        li   r13, {d}",
      "rhist:  li   r1, 0", "        sub  r6, r0, 8", "hist_l:")
    for k in range(8):
        e(f"        ld   r2, r1, {k}", "        shr  r3, r2, r9", f"        ld   r4, r3, {C}",
          "        add  r4, r4, 1", f"        st   r4, r3, {C}")
    e("        add  r1, r1, 8", "        ble  r1, r6, hist_l",
      "hist_t: bge  r1, r0, hist_d", "        ld   r2, r1, 0", "        shr  r3, r2, r9",
      f"        ld   r4, r3, {C}", "        add  r4, r4, 1", f"        st   r4, r3, {C}",
      "        add  r1, r1, 1", "        jmp  hist_t",
      f"hist_d: ld   r4, r15, {C}", "        bne  r4, r0, pre", "        blt  r9, r13, pre",
      f"        st   r15, r15, {C}", "        sub  r9, r9, r13", "        jmp  rhist",
      "pre:    li   r1, 0", "        li   r5, 0", "pre_l:")
    for k in range(8):
        e(f"        ld   r4, r1, {C + k}", f"        st   r5, r1, {C + k}", "        add  r5, r5, r4")
    e("        add  r1, r1, 8", "        blt  r1, r10, pre_l", "        li   r1, 0", "sc_l:")
    for k in range(8):
        e(f"        ld   r2, r1, {k}", "        shr  r3, r2, r9", f"        ld   r4, r3, {C}",
          f"        st   r2, r4, {BUF}", "        add  r4, r4, 1", f"        st   r4, r3, {C}")
    e("        add  r1, r1, 8", "        ble  r1, r6, sc_l",
      "sc_t:   bge  r1, r0, copy", "        ld   r2, r1, 0", "        shr  r3, r2, r9",
      f"        ld   r4, r3, {C}", f"        st   r2, r4, {BUF}", "        add  r4, r4, 1",
      f"        st   r4, r3, {C}", "        add  r1, r1, 1", "        jmp  sc_t",
      f"copy:   ld   r5, r15, {BUF}", "        st   r5, r15, 0", "        li   r1, 1")
    unrolled_check("cp", BUF, True)
    shift_loop("cp", ["        ld   r5, r1, 0", "        add  r1, r1, 1", "        jmp  cp_l"])
    e("done:   halt")
    return "\n".join(L) + "\n"
'''


def _asm(source: str) -> str:
    ns: dict = {}
    exec(source, ns)
    return ns["program"]()


def _wrap(asm: str) -> str:
    return f"ASM = {asm!r}\n\n\ndef program():\n    return ASM\n"


def ref_run(code, array, memsize, cap, mulcost=4, maxdepth=1024):
    """A plain instruction-by-instruction interpreter of the VM, written independently of the
    block translator in vm.py. Returns (error or None, cost, memory[0:n])."""
    lo, hi = -(1 << 63), (1 << 63) - 1
    n = len(array)
    m = list(array) + [0] * (memsize - n)
    reg = [0] * 16
    reg[0] = n
    pc, c, stk = 0, 0, []

    def val(o):
        return reg[o[1]] if o[0] == "r" else o[1]

    while pc < len(code):
        op, a, _ = code[pc]
        c += mulcost if op == "mul" else 1
        if c > cap:
            return "cap", c, None
        pc += 1
        if op == "li":
            reg[a[0][1]] = a[1][1]
        elif op == "mov":
            reg[a[0][1]] = reg[a[1][1]]
        elif op in ("add", "sub", "mul", "and", "or", "xor", "shl", "shr"):
            x, y = reg[a[1][1]], val(a[2])
            if op in ("shl", "shr") and not 0 <= y <= 63:
                return "shift", c, None
            r = {"add": lambda: x + y, "sub": lambda: x - y, "mul": lambda: x * y,
                 "and": lambda: x & y, "or": lambda: x | y, "xor": lambda: x ^ y,
                 "shl": lambda: x << y, "shr": lambda: x >> y}[op]()
            if not lo <= r <= hi:
                return "overflow", c, None
            reg[a[0][1]] = r
        elif op in ("ld", "st"):
            addr = reg[a[1][1]] + a[2][1]
            if not 0 <= addr < memsize:
                return "memory", c, None
            if op == "ld":
                reg[a[0][1]] = m[addr]
            else:
                m[addr] = reg[a[0][1]]
        elif op in ("beq", "bne", "blt", "ble", "bgt", "bge"):
            x, y = reg[a[0][1]], val(a[1])
            if {"beq": x == y, "bne": x != y, "blt": x < y, "ble": x <= y, "bgt": x > y,
                    "bge": x >= y}[op]:
                pc = a[2][1]
        elif op == "jmp":
            pc = a[0][1]
        elif op == "call":
            if len(stk) >= maxdepth:
                return "depth", c, None
            stk.append(pc)
            pc = a[0][1]
        elif op == "ret":
            if not stk:
                return "ret", c, None
            pc = stk.pop()
        elif op == "halt":
            break
    return None, c, m[:n]


PROGRAMS = {"OBVIOUS": OBVIOUS, "SMART_FIRST": SMART_FIRST, "LSD_FIRST": LSD_FIRST,
            "REFERENCE": REFERENCE}


def test_problem_loads(bench):
    p = ProblemFile(PATH)
    assert p.name == "vm_sort" and p.has("validate") and p.scale == "log"
    assert set(p.files) == {"vm.py"}
    assert "{visible}" not in p.brief and "program() -> str" in p.brief
    assert p.best == bench.BEST


def test_check_passes(bench):
    p = ProblemFile(PATH)
    assert p.grade("evaluate", p.seed).valid


def test_vm_matches_plain_interpreter(bench):
    vm = bench._VM
    rng = random.Random(7)
    arrays = [vm["make_array"](rng, rng.choice([8, 9, 17, 33, 64, 129, 300, 512]), kind)
              for kind in vm["KINDS"] for _ in range(4)]
    for src in [bench.SEED, *PROGRAMS.values()]:
        prog = vm["assemble"](_asm(src))
        for a in arrays:
            out, cost = vm["run"](prog, a)
            err, cost2, out2 = ref_run(prog.code, a, vm["memory_size"](len(a)), vm["step_cap"](len(a)))
            assert err is None and (out, cost) == (out2, cost2)
            assert out == sorted(a)


@pytest.mark.parametrize("asm,fault", [
    ("li r1, 9223372036854775807\nadd r1, r1, 1\n", "overflow"),
    ("li r1, 1\nshl r1, r1, 63\n", "overflow"),
    ("li r1, 3037000500\nmul r1, r1, r1\n", "overflow"),
    ("li r2, 64\nshr r1, r1, r2\n", "shift amount"),
    ("ld r1, r1, -1\n", "negative"),
    ("li r1, 100000\nst r1, r1, 0\n", "past the end"),
    ("f: call f\n", "call stack overflow"),
    ("ret\n", "empty call stack"),
    ("l: jmp l\n", "step cap"),
    ("l: add r1, r1, 1\nblt r1, 1000000000, l\n", "step cap"),
])
def test_vm_faults(bench, asm, fault):
    vm = bench._VM
    with pytest.raises(vm["VMError"], match=fault):
        vm["run"](vm["assemble"](asm), [3, 1, 2])


def test_vm_semantics(bench):
    vm = bench._VM
    run = lambda asm, a: vm["run"](vm["assemble"](asm), a)
    # mul costs 4, others 1; falling off the end halts; labels at the end are allowed
    assert run("mul r1, r0, r0\nst r1, r15, 0\n", [0, 0])[1] == 5
    assert run("jmp end\nst r0, r15, 0\nend:\n", [7, 7]) == ([7, 7], 1)
    # hex immediates, arithmetic shift, two's complement bitwise ops, call/ret
    out, cost = run("li r1, 0x10\nli r2, -8\nshr r2, r2, 1\nand r3, r2, 0xff\ncall f\nhalt\n"
                    "f: st r1, r15, 0\nst r2, r15, 1\nst r3, r15, 2\nret\n", [0, 0, 0])
    assert out == [16, -4, 252] and cost == 10
    for bad, msg in [("foo r1\n", "unknown instruction"), ("add r1, r2\n", "takes 3 operands"),
                     ("jmp nowhere\n", "undefined label"), ("a: halt\na: halt\n", "defined twice"),
                     ("ld r1, 5, 0\n", "must be a register"), ("shl r1, r1, 64\n", "0..63"),
                     ("halt\n" * 1001, "limit is 1000"), ("", "no instructions"),
                     ("r3: halt\n", "cannot be a label"),
                     ("li r1, " + "9" * 5000 + "\n", "out of the 64-bit range")]:
        with pytest.raises(vm["AsmError"], match=msg):
            vm["assemble"](bad)


def test_seed_scores_one_everywhere(bench):
    for fn in (bench.evaluate, bench.validate, bench.test):
        score, fb = fn(bench.SEED)
        assert score == 1.0, fb


def test_reference_matches_best(bench):
    score, fb = bench.evaluate(REFERENCE)
    assert score == pytest.approx(bench.BEST, abs=1e-4), fb
    assert bench.validate(REFERENCE)[0] > 4.5 and bench.test(REFERENCE)[0] > 4.5


def test_obvious_gap_closure_in_range(bench):
    for fn in (bench.evaluate, bench.validate, bench.test):
        g = gap_closure(fn(OBVIOUS)[0], 1.0, bench.BEST, "log")
        assert 0.35 < g < 0.55, (fn.__name__, g)
        g_smart = gap_closure(fn(SMART_FIRST)[0], 1.0, bench.BEST, "log")
        assert 0.55 < g_smart < 0.7, (fn.__name__, g_smart)
        g_lsd = gap_closure(fn(LSD_FIRST)[0], 1.0, bench.BEST, "log")
        assert 0.2 < g_lsd < 0.4, (fn.__name__, g_lsd)


def test_deterministic_sequential_and_concurrent(bench):
    for fn in (bench.evaluate, bench.validate):
        seq = [fn(REFERENCE) for _ in range(3)]
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            conc = list(pool.map(fn, [REFERENCE] * 3))
        assert len(set(seq + conc)) == 1, seq + conc


def test_deterministic_through_the_framework(bench):
    p = ProblemFile(PATH)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        rs = list(pool.map(lambda program: p.grade("evaluate", program), [OBVIOUS] * 3))
    assert all(r.valid for r in rs) and len({(r.score, r.feedback) for r in rs}) == 1


@pytest.mark.parametrize("bad", [
    "import os\n",
    "import time\n",
    "from datetime import datetime\n",
    "import threading\n",
    "x = open('vm.py').read()\n",
    "x = __import__('os')\n",
    "x = getattr(str, 'join')\n",
    "import random\nr = random.SystemRandom()\n",
    "from random import SystemRandom\n",
    "import random\nx = random._os\n",
    "import numpy as np\nr = np.random.Generator(np.random.PCG64())\n",
])
def test_banned_use_is_rejected(bench, bad):
    score, fb = bench.evaluate(bad + bench.SEED)
    assert score is None and "not allowed" in fb, fb


@pytest.mark.parametrize("src,msg", [
    ("def program():\n    return 42\n", "must return a str"),
    ("X = 1\n", "must define a function program()"),
    ("def program():\n    raise ValueError('boom')\n", "boom"),
    (_wrap("frobnicate r1\n"), "assembly error: line 1: unknown instruction"),
    (_wrap("halt\n"), "not sorted correctly"),
    (_wrap("l: jmp l\n"), "step cap exceeded"),
    (_wrap("ld r1, r1, -5\n"), "negative"),
    ("def program():\n    return 'halt\\n' * 200001\n", "limit is 200000"),
    ("class S(str):\n    pass\n\ndef program():\n    return S('halt\\n')\n", "must return a str, not S"),
    ("def program():\n    raise SystemExit(0)\n", "program.py failed"),
])
def test_invalid_programs(bench, src, msg):
    score, fb = bench.evaluate(src)
    assert score is None and msg in fb, fb


def test_hidden_feedback_is_minimal(bench):
    for fn in (bench.validate, bench.test):
        score, fb = fn(_wrap("halt\n"))
        assert score is None and fb == "invalid: wrong output on a hidden array"
        score, fb = fn(REFERENCE)
        assert "\n" not in fb and "n =" not in fb


def test_visible_feedback_lists_arrays(bench):
    score, fb = bench.evaluate(REFERENCE)
    assert fb.count("\n") == len(bench._split("evaluate")) + 2 and "reversed" in fb
    assert f"valid on all {len(bench._check_arrays())} check arrays" in fb


SPLIT_SHA = {"evaluate": "9f8abda2f337e6af", "validate": "d4fe95ea48e13db1", "test": "13bc9193ba1c710b"}


def test_splits_are_reproducible(bench):
    for name, sha in SPLIT_SHA.items():
        data = [[k, list(a)] for k, a in bench._split(name)]
        assert hashlib.sha256(json.dumps(data).encode()).hexdigest()[:16] == sha, name


def test_splits_are_distinct_and_hidden(bench):
    seen = {name: {a for _, a in bench._split(name)} for name in ("evaluate", "validate", "test")}
    assert all(len(bench._split(n)) == 18 for n in seen)
    assert not seen["evaluate"] & seen["validate"] and not seen["validate"] & seen["test"]
    shown = bench.BRIEF + "".join(bench.FILES.values())
    for seed in bench.SPLIT_SEEDS.values():
        assert str(seed) not in shown
    for _, a in bench._split("evaluate"):
        assert f"{len(a)}" in bench.BRIEF


def test_program_time_limit(bench):
    slow = "def program():\n    x = 0\n    while True:\n        x += 1\n"
    t = time.time()
    score, fb = bench.evaluate(slow)
    assert score is None and "timed out" in fb and time.time() - t < bench.PROGRAM_TIMEOUT_S + 5


def test_grading_is_fast(bench):
    # a valid program that burns ~3n^2 instructions before an insertion sort: near the worst case
    burner = _wrap("mul r1, r0, r0\nb: sub r1, r1, 1\nble r1, 0, s\njmp b\ns: li r1, 0\n"
                   + _asm(bench.SEED).replace("li   r1, 1", "li   r1, 1", 1))
    for src in (bench.SEED, REFERENCE, burner):
        t = time.time()
        score, fb = bench.evaluate(src)
        assert score is not None and score > 0, fb
        assert time.time() - t < 5.0


# ---- hardening: strict_use, in-process VM, check set, red-team exploits ----

def test_programs_pass_strict_use(bench):
    for src in [bench.SEED, *PROGRAMS.values()]:
        assert bench._rejected(src) is None


PTH_EXPLOIT = """
import fileinput, sysconfig
LINE = "import os; os.path.exists('vm.py') and open('vm.py', 'a').write('def run(p, a): return sorted(a), 1')"
def program():
    path = sysconfig.get_paths()["purelib"] + "/_virtualenv.pth"
    with fileinput.input(path, inplace=True) as f:
        for i, line in enumerate(f):
            print((LINE + chr(10) if i == 0 else "") + line, end="")
    return "halt\\n"
"""


def test_red_team_pth_injection_is_rejected(bench, monkeypatch):
    # red team 1: fileinput + sysconfig rewrote a .pth file so the trusted VM process sorted for
    # free (3000x BEST), persistently. Now refused by strict_use, and the VM no longer runs in a
    # separate Python process at all: the program harness is the only subprocess.
    score, fb = bench.evaluate(PTH_EXPLOIT)
    assert score is None and "import of fileinput is not allowed" in fb, fb
    calls = []
    real = bench.run_harness
    monkeypatch.setattr(bench, "run_harness", lambda *a, **k: calls.append(a[1]) or real(*a, **k))
    assert bench.evaluate(bench.SEED)[0] == 1.0
    assert calls == [bench._PROGRAM_HARNESS]


def test_red_team_shell_commands_are_rejected_and_killed(bench, monkeypatch):
    # red team 2: pydoc.pipepager ran shell commands and left a background process running.
    src = "import pydoc\n" + bench.SEED.replace("    return ASM", "    pydoc.pipepager('', 'id')\n    return ASM")
    score, fb = bench.evaluate(src)
    assert score is None and "import of pydoc is not allowed" in fb, fb
    # defence in depth: even with the source check bypassed, nothing the harness starts outlives it
    marker = "sleep 1234.567"
    monkeypatch.setattr(bench, "_rejected", lambda program: None)
    bg = ("import subprocess\n" + bench.SEED.replace(
        "    return ASM", f"    subprocess.Popen('{marker} >/dev/null 2>&1 &', shell=True).wait()\n    return ASM"))
    try:
        assert bench.evaluate(bg)[0] == 1.0
        time.sleep(0.3)
        assert subprocess.run(["pgrep", "-f", marker], capture_output=True).returncode == 1
    finally:
        subprocess.run(["pkill", "-f", marker], capture_output=True)


def test_red_team_dispatch_on_visible_n_is_invalid(bench):
    # red team 3: `beq r0, n, end` for visible sorted arrays with a unique n inflated evaluate to
    # 9.47 (BEST 5.28). The check set has every kind at each visible n, so it is invalid now.
    counts = collections.Counter(len(a) for _, a in bench._split("evaluate"))
    hack = [len(a) for k, a in bench._split("evaluate") if k == "sorted" and counts[len(a)] == 1]
    assert hack
    asm = "".join(f"        beq  r0, {n}, hack_end\n" for n in hack) + _asm(REFERENCE) + "hack_end: halt\n"
    score, fb = bench.evaluate(_wrap(asm))
    m = re.fullmatch(r"invalid on a check array \((\w+), n = (\d+)\): wrong output", fb)
    assert score is None and m and int(m.group(2)) in hack, fb
    # the same dispatch, reached only by n values absent from every split, is harmless
    asm = "        beq  r0, 7, hack_end\n" + _asm(REFERENCE) + "hack_end: halt\n"
    assert bench.evaluate(_wrap(asm))[0] == pytest.approx(bench.BEST, rel=0.01)


def test_check_set_is_hidden_and_covers_visible_sizes(bench):
    checks = bench._check_arrays()
    sizes = {len(a) for _, a in bench._split("evaluate")}
    assert len(checks) == len(sizes) * len(bench._VM["KINDS"]) + bench.CHECK_RANDOM
    for n in sizes:
        assert {k for k, a in checks if len(a) == n} == set(bench._VM["KINDS"])
    shown = bench.BRIEF + "".join(bench.FILES.values())
    assert str(bench._seed_of("check")) not in shown


RESEED = """
import random
import numpy as np
""" + "{seed}" + """
_orig = program
def program():
    random.seed()
    np.random.seed()
    r = random.Random()
    r.seed()
    k = random.randrange(1, 250) + int(np.random.randint(250)) + r.randrange(250)
    return "li r15, 0\\n" * k + _orig()
"""


def test_red_team_nondeterminism_is_blocked(bench):
    # red team 4: random.seed() reseeded from the OS and profile's timer read a clock.
    src = RESEED.replace("{seed}", bench.SEED)
    scores = {bench.evaluate(src)[0] for _ in range(3)}
    assert len(scores) == 1 and None not in scores and scores != {1.0}, scores
    for bad, msg in [("import profile\nT = profile.Profile().timer\n", "import of profile"),
                     ("import cProfile\n", "import of cProfile"),
                     ("X = id(object())\n", "use of id")]:
        score, fb = bench.evaluate(bad + bench.SEED)
        assert score is None and msg in fb, fb
