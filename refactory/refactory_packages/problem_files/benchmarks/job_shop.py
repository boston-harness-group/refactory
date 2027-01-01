"""Benchmark: job-shop scheduling (minimise makespan) on Taillard-style random instances.

    python -m refactory_packages.problem_files <this file> <project>/.factory/packages

Swarm Refactory's benchmarks/job_shop.py (at a007e3e), its usage line and its kit import
(`refactory_packages.problem_files.kit`) adapted to this pack; nothing else differs.

Task: program.py defines schedule(jobs) -> start times. jobs[j] is job j's ordered list of
(machine, duration) operations; every job visits every machine exactly once. A schedule must
respect the order within each job and run at most one operation at a time on each machine.
Score per instance = LB / makespan with LB = max(longest job, heaviest machine load), a valid
lower bound, so scores are at most 1; an infeasible schedule scores 0. Split score = mean.

Instances: Taillard's generator (E. Taillard, "Benchmarks for basic scheduling problems", EJOR
64, 1993: his portable LCG, durations U[1, 99], machine orders by random swaps), reimplemented
in `taillard()`; with Taillard's published seeds it reproduces ta01 exactly (checked in the
test file). We use our own seeds, so no instance here is a published one and no best-known
makespans exist to look up. Each split has 5 instances, one per size in SIZES (Taillard's
families ta01-50: 15x15, 20x15, 20x20, 30x15, 30x20). evaluate (visible; also given to agents
as instance_<i>.txt), validate (hidden A) and test (hidden B) use different seeds. The harness
subprocess gets only the jobs; checking and scoring happen in this process.

What limits the score: the trivial bound LB is often well below the optimum on square
instances (on Taillard's own 15x15 and 20x20 families the optimum is 1.2-1.3 x LB, e.g. ta01:
1231 vs 977) and close to it on 30x15, so even an optimal schedule scores below 1 on most
instances, by an amount that varies from instance to instance (and so from split to split).
BEST, the reference's evaluate score, is a yardstick, not a ceiling (the same search run 4x
longer reaches ~0.89); the reference's own gap closure on the hidden splits is below 1 because
LB tightness differs between splits (0.85 validate, 0.95 test).

Headroom (details in the test file): the priority-rule-plus-swap-descent first attempt closes
0.38-0.54 of the seed-to-BEST gap; a plain tabu search that re-evaluates every move exactly
closes 0.51-0.60 at equal compute; an efficient N5 tabu search (the reference) closes all of
it. Most of the headroom is implementation quality: the N5 neighbourhood, the O(1) estimate of
a swap's makespan and fast head/tail updates buy ~30x more iterations in pure Python.

Scores, timings, determinism: see the test file's docstring (measured numbers) and BEST below.

Hardening: programs must pass kit.strict_use (STRICT_RULES in the brief) and run under
kit.run_harness (output counts only if the harness finishes; isolated on Linux). The harness
copies whatever the candidate returns into plain ints with exact type checks (no bool, int or
list subclasses, so a lying __len__ gets nothing) and catches BaseException around candidate
code. This process then re-validates the parsed output with exact types, counts and ranges,
one result per expected instance, and averages over the expected count; an impossible value
makes the whole call invalid. Each red-team exploit has a test in the test file.
"""

from __future__ import annotations

import functools
import json
import math
import textwrap
import time

from refactory_packages.problem_files.kit import DETERMINISM_PRELUDE, STRICT_RULES, run_harness, strict_use

NAME = "job_shop"
TIMEOUT_S = 40             # hard wall-clock limit for one call (all 5 instances, one process) on
                           # the grading machine, which is ~2.4x slower per thread than the
                           # laptop of the test file's timings: REFERENCE takes 5.2 s there, so
                           # ~12.5 s on the grading machine, about 3.2x headroom
SCALE = "linear"
BEST = 0.8790              # REFERENCE's evaluate score (test file; 0.87905)

SIZES = [(15, 15), (20, 15), (20, 20), (30, 15), (30, 20)]   # (jobs, machines)
_SEEDS = {"visible": 5_381, "validate": 7_727, "test": 9_929}
SPLITS = list(_SEEDS)
_MOD = 2_147_483_647


def taillard(n: int, m: int, time_seed: int, machine_seed: int) -> list[list[tuple[int, int]]]:
    """Taillard's (1993) job-shop generator: jobs[j] = [(machine, duration), ...] in job order,
    machines 0-based. Durations U[1, 99] drawn job by job from time_seed; each job's machine
    order starts as 0..m-1 and position i is swapped with a uniform position in i..m-1, drawn
    from machine_seed."""
    def unif(state: list[int], low: int, high: int) -> int:
        a, b, c = 16807, 127773, 2836
        k = state[0] // b
        s = a * (state[0] % b) - k * c
        if s < 0:
            s += _MOD
        state[0] = s
        return low + int(s / _MOD * (high - low + 1))

    ts, ms = [time_seed], [machine_seed]
    dur = [[unif(ts, 1, 99) for _ in range(m)] for _ in range(n)]
    order = []
    for _ in range(n):
        perm = list(range(m))
        for i in range(m):
            r = unif(ms, i, m - 1)
            perm[i], perm[r] = perm[r], perm[i]
        order.append(perm)
    return [[(order[j][i], dur[j][i]) for i in range(m)] for j in range(n)]


def lower_bound(jobs: list[list[tuple[int, int]]]) -> int:
    load: dict[int, int] = {}
    for job in jobs:
        for mc, p in job:
            load[mc] = load.get(mc, 0) + p
    return max(max(sum(p for _, p in job) for job in jobs), max(load.values()))


@functools.lru_cache(maxsize=None)
def instances(split: str) -> tuple[dict, ...]:
    out = []
    for i, (n, m) in enumerate(SIZES):
        base = _SEEDS[split] * 1_000_003 + i * 7_919
        time_seed, machine_seed = base % (_MOD - 1) + 1, (base * 48_271) % (_MOD - 1) + 1
        jobs = taillard(n, m, time_seed, machine_seed)
        out.append({"label": f"{n}x{m}", "jobs": jobs, "lb": lower_bound(jobs)})
    return tuple(out)


def _file_text(inst: dict) -> str:
    """Taillard's text layout: 'n m', then n lines of durations, then n lines of machines
    (here 0-based), each line in job order."""
    jobs = inst["jobs"]
    lines = [f"{len(jobs)} {len(jobs[0])}"]
    lines += [" ".join(str(p) for _, p in job) for job in jobs]
    lines += [" ".join(str(mc) for mc, _ in job) for job in jobs]
    return "\n".join(lines) + "\n"


FILES = {f"instance_{i + 1}.txt": _file_text(x) for i, x in enumerate(instances("visible"))}

# Candidate output is converted to plain ints inside the harness and checked again here with
# exact types, so nothing the candidate's process returns or writes is trusted.
_HARNESS = DETERMINISM_PRELUDE + r'''
import importlib.util as _ilu, json as _json, time as _t
import numpy as _npx

# Captured before the candidate is imported. Exact types only: no subclasses (bool, int or
# list subclasses that lie about their length or value) get through.
_INT_TYPES = (int, _npx.int8, _npx.int16, _npx.int32, _npx.int64, _npx.uint8, _npx.uint16,
              _npx.uint32, _npx.uint64)
_NDARRAY = _npx.ndarray


def _dump(obj):
    with open("out.json", "w") as fh:
        _json.dump(obj, fh)


def _describe(exc):
    try:
        return (type(exc).__name__ + ": " + str(exc))[:400]
    except BaseException:
        return "an exception that cannot be printed"


def _is_int(v):
    t = type(v)
    for k in _INT_TYPES:
        if t is k:
            return True
    return False


def _plain_list(x):
    """A plain list copy of a list, tuple or exact numpy array, else None."""
    if type(x) is _NDARRAY:
        return x.tolist()
    if isinstance(x, (list, tuple)):
        return list(x)
    return None


def _convert(res, jobs, horizon):
    """Plain list of rows of plain ints in 0..horizon, one row per job and one int per
    operation, or (None, reason)."""
    rows = _plain_list(res)
    if type(rows) is not list or len(rows) != len(jobs):
        return None, f"must return a list of {len(jobs)} lists (one per job)"
    out = []
    for j, job in enumerate(jobs):
        row = _plain_list(rows[j])
        if type(row) is not list or len(row) != len(job):
            return None, f"job {j}: expected a list of {len(job)} start times"
        clean = []
        for i, s in enumerate(row):
            if not _is_int(s):
                return None, f"job {j} operation {i}: start time of type {type(s).__name__} is not an int"
            s = int(s)
            if s < 0:
                return None, f"job {j} operation {i}: start time {s} is negative"
            if s > horizon:
                return None, (f"job {j} operation {i}: start time {s} is after {horizon}, the "
                              "total duration of all operations")
            clean.append(s)
        out.append(clean)
    return out, None


_insts = _json.load(open("jobs.json"))
_out = None
_schedule = None
_spec = _ilu.spec_from_file_location("program", "program.py")
_mod = _ilu.module_from_spec(_spec)
try:
    _spec.loader.exec_module(_mod)
    _schedule = _mod.__dict__.get("schedule")
except BaseException as _exc:
    _out = {"error": "importing program.py failed: " + _describe(_exc)}
if _out is None and not callable(_schedule):
    _out = {"error": "program.py must define schedule(jobs)"}
if _out is None:
    _results = []
    for _raw in _insts:
        _jobs = [[(int(mc), int(p)) for mc, p in job] for job in _raw]
        _horizon = sum(p for job in _jobs for _, p in job)
        _arg = [list(job) for job in _jobs]
        _t0 = _t.perf_counter()
        try:
            _st, _err = _convert(_schedule(_arg), _jobs, _horizon)
        except BaseException as _exc:
            _st, _err = None, "schedule() raised " + _describe(_exc)
        _results.append({"starts": _st, "error": _err,
                         "seconds": float(_t.perf_counter() - _t0)})
    _out = {"results": _results}
_dump(_out)
'''


def horizon(jobs: list[list[tuple[int, int]]]) -> int:
    """Total duration of all operations: no start time needs to be later."""
    return sum(p for job in jobs for _, p in job)


def plain_starts(jobs: list[list[tuple[int, int]]], starts) -> str | None:
    """Why `starts` (parsed JSON) is not exactly one list of plain ints in 0..horizon per job
    with one entry per operation, or None."""
    h = horizon(jobs)
    if type(starts) is not list or len(starts) != len(jobs):
        return f"expected {len(jobs)} rows"
    for j, (job, row) in enumerate(zip(jobs, starts)):
        if type(row) is not list or len(row) != len(job):
            return f"job {j}: expected {len(job)} start times"
        if not all(type(s) is int and 0 <= s <= h for s in row):
            return f"job {j}: start times must be ints in 0..{h}"
    return None


def check(jobs: list[list[tuple[int, int]]], starts) -> tuple[int | None, str]:
    """(makespan, "") for a feasible schedule, else (None, reason)."""
    if bad := plain_starts(jobs, starts):
        return None, bad
    by_machine: dict[int, list[tuple[int, int, int, int]]] = {}
    for j, (job, row) in enumerate(zip(jobs, starts)):
        ready = 0
        for i, ((mc, p), s) in enumerate(zip(job, row)):
            if s < ready:
                return None, (f"job {j}: operation {i} starts at {s}, before operation {i - 1} "
                              f"ends at {ready}")
            ready = s + p
            by_machine.setdefault(mc, []).append((s, s + p, j, i))
    for mc, ops in by_machine.items():
        ops.sort()
        for (s0, e0, j0, i0), (s1, e1, j1, i1) in zip(ops, ops[1:]):
            if s1 < e0:
                return None, (f"machine {mc}: job {j0} operation {i0} [{s0}, {e0}) overlaps "
                              f"job {j1} operation {i1} [{s1}, {e1})")
    return max(s + p for job, row in zip(jobs, starts) for (_, p), s in zip(job, row)), ""


def _score_output(out, insts, wall: float, detail: bool):
    """Score the harness's parsed output against the expected instances. Everything is checked
    again with exact types and counts; the mean is over the expected number of instances; a
    score above 1 (makespan below the lower bound) is impossible and makes the call invalid."""
    malformed = "malformed harness output: "
    if type(out) is not dict:
        return None, malformed + "not an object"
    if "error" in out:
        return None, out["error"] if type(out["error"]) is str else malformed + "bad error"
    res = out.get("results")
    if type(res) is not list or len(res) != len(insts):
        return None, malformed + f"expected exactly {len(insts)} results"
    scores, lines, feasible = [0.0] * len(insts), [], 0
    for i, (x, r) in enumerate(zip(insts, res)):
        if type(r) is not dict or set(r) != {"starts", "error", "seconds"}:
            return None, malformed + f"result {i + 1} has the wrong fields"
        err, starts, secs = r["error"], r["starts"], r["seconds"]
        took = f"{secs:.2f} s" if type(secs) is float and math.isfinite(secs) else "time unknown"
        if err is not None:
            if type(err) is not str or starts is not None:
                return None, malformed + f"result {i + 1} is inconsistent"
            msg = err[:400]
        else:
            if bad := plain_starts(x["jobs"], starts):
                return None, malformed + f"instance {i + 1}: {bad}"
            cmax, msg = check(x["jobs"], starts)
            if cmax is not None:
                s = x["lb"] / cmax
                if not (math.isfinite(s) and 0 < s <= 1):
                    return None, malformed + f"instance {i + 1}: impossible score {s}"
                scores[i], feasible = s, feasible + 1
                msg = f"makespan {cmax} (LB {x['lb']})"
            else:
                msg = "infeasible: " + msg
        lines.append(f"  instance {i + 1} ({x['label']}): score {scores[i]:.4f}; {msg}; {took}")
    total = sum(scores) / len(insts)
    head = (f"score {total:.4f} = mean over {len(insts)} instances of LB / makespan (0 if "
            f"infeasible); {feasible}/{len(insts)} feasible; {wall:.1f} s wall of the "
            f"{TIMEOUT_S} s limit")
    if not detail:
        return total, head
    return total, head + "\n" + "\n".join(lines)


def _grade(program: str, split: str, detail: bool):
    if bad := strict_use(program):
        return None, f"rejected: {bad}"
    insts = instances(split)
    payload = json.dumps([x["jobs"] for x in insts])
    t0 = time.perf_counter()
    out, err = run_harness(program, _HARNESS, {"jobs.json": payload}, timeout_s=TIMEOUT_S)
    wall = time.perf_counter() - t0
    if err:
        if err.startswith("timed out"):
            return None, (f"{err}: all {len(insts)} instances must be scheduled within "
                          f"{TIMEOUT_S} s on the grading machine; reduce your iteration counts")
        return None, f"program failed: {err}"
    return _score_output(out, insts, wall, detail)


def evaluate(program: str):
    return _grade(program, "visible", detail=True)


def validate(program: str):
    return _grade(program, "validate", detail=False)


def test(program: str):
    return _grade(program, "test", detail=False)


SEED = '''\
def schedule(jobs):
    """Round-robin dispatch: take the next operation of job 0, job 1, ..., job n-1, and repeat;
    start each operation as soon as its job and its machine are both free."""
    job_ready = [0] * len(jobs)
    machine_ready = {}
    starts = [[0] * len(job) for job in jobs]
    for i in range(max(len(job) for job in jobs)):
        for j, job in enumerate(jobs):
            if i < len(job):
                machine, duration = job[i]
                s = max(job_ready[j], machine_ready.get(machine, 0))
                starts[j][i] = s
                job_ready[j] = machine_ready[machine] = s + duration
    return starts
'''

BRIEF = f"""\
Job-shop scheduling: minimise the makespan. Write program.py defining

    def schedule(jobs: list[list[tuple[int, int]]]) -> list[list[int]]

jobs[j] is job j's list of operations in the order they must be done; each operation is
(machine, duration) with machines numbered 0..m-1 and integer durations. Every job visits every
machine exactly once. Return start times: result[j][i] is the start time of job j's operation i,
an int between 0 and the total duration of all operations (a list of lists of ints; a 2-D numpy
integer array is also accepted). A schedule is feasible when
- within each job, operation i + 1 starts no earlier than operation i ends (start + duration);
- on each machine, operations do not overlap (one may start exactly when another ends).
The makespan is the latest end time of any operation.

Score per instance: LB / makespan, where LB = max(the longest job's total duration, the heaviest
machine's total duration) is a lower bound on any feasible makespan, so scores are at most 1. On
square instances even an optimal schedule often scores well below 1 (by an amount that varies
between instances); on 30x15 it is usually close to 1. An infeasible schedule, a wrong shape, a start time that is not an int in range (bools and
int subclasses are refused), or an exception in schedule() scores 0 for that instance. The
split score is the mean over its 5 instances; a call that does not return exactly one answer
per instance is invalid. evaluate feedback gives the makespan, LB and time per instance, and says what is
infeasible.

Instances. Every split has 5 random instances, sizes (jobs x machines) 15x15, 20x15, 20x20,
30x15 and 30x20, in this order, from Taillard's (1993) generator: durations uniform on 1..99,
each job's machine order a uniformly random permutation. The visible ones (the evaluate split)
are instance_1.txt .. instance_5.txt: first line "n m", then n lines of durations, then n lines
of machines (0-based), each line in job order. The hidden checks use two more sets of 5
instances of the same sizes from the same generator with different seeds, which you never see,
so do not tune to the visible instances.

Limits. All 5 instances are scheduled one after another in a single Python process (one CPU
core) on the grading machine, with a hard limit of {TIMEOUT_S} s wall-clock for the whole call;
exceeding it makes the call invalid. Clocks are unavailable; size your search by iteration
counts so it finishes within the limit (time limits of any kind, including scipy's milp
time_limit option, are refused). The grading machine is slower than a typical laptop and
may be busy, so do not assume speeds: evaluate feedback reports the wall time of the call and of
each instance as measured on the grading machine. Use those numbers to size your iteration
counts and stay well inside the limit (under about half of it). The same program gets exactly
the same score every time.

Rules for program.py, checked before it runs:
{textwrap.fill(STRICT_RULES, 98)}

The seed program dispatches round-robin (the next operation of job 0, job 1, ..., each started
as soon as its job and machine are free); it scores about 0.63 on evaluate.
"""
