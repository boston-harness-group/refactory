"""Three math discovery tasks from Jia et al., "When Does the Harness Matter
for LLM-Driven Discovery?"

Each task is a single-item dataset: one problem, no train/val/test split.
A candidate is a Python program that constructs an answer; the scorer
validates and scores the construction (pure math, no code execution).

For discovery tasks ``passed`` means valid (not optimal) and the score is the
normalized objective against the best known value.

Starting programs adapted from SkyDiscover (Apache-2.0,
google-deepmind/alphaevolve_results).
"""
from __future__ import annotations

import itertools
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping

from refactory_dsh.task import ToolEnvironment
from refactory_dsh.tasks import Dataset, ScorerOutput, Task, Verdict

from . import interpreter

_FIXTURES = Path(__file__).parent / "fixtures"

# ── Best-known values (paper Appendix B.2) ────────────────────────────────

CIRCLE_PACKING_BEST = 2.6359830849
HEILBRONN_BEST = 0.030936889034895654
C2_BEST = 0.96359

# ── Circle packing ────────────────────────────────────────────────────────

_CP_TOLERANCE = 1e-9

CIRCLE_PACKING_PROBLEM = (
    "Construct 26 circles in the unit square [0,1]x[0,1], maximising the sum "
    "of radii. Each circle has centre (x, y) and radius r >= 0, must be "
    "contained in the square (x-r >= 0, x+r <= 1, y-r >= 0, y+r <= 1), and "
    "no two circles may overlap (distance between centres >= sum of radii). "
    "Tolerance: 1e-9. Write construction.json with "
    '{"circles": [[x, y, r], ...]} (26 rows).'
)


def _score_circle_packing(item: dict, output: ScorerOutput) -> Verdict:
    path = output.files.get("construction.json")
    if path is None or not path.exists():
        return Verdict(score=0.0, passed=False, prediction="no construction.json")
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        return Verdict(score=0.0, passed=False, prediction=f"invalid JSON: {exc}")
    return score_circle_packing(data)


def score_circle_packing(data: dict) -> Verdict:
    circles = data.get("circles")
    if not isinstance(circles, list):
        return Verdict(score=0.0, passed=False, prediction="missing circles array")
    if len(circles) != 26:
        return Verdict(score=0.0, passed=False,
                       prediction=f"expected 26 circles, got {len(circles)}")
    parsed: list[tuple[float, float, float]] = []
    for i, entry in enumerate(circles):
        if not isinstance(entry, (list, tuple)) or len(entry) != 3:
            return Verdict(score=0.0, passed=False,
                           prediction=f"circle {i}: expected [x, y, r]")
        try:
            x, y, r = float(entry[0]), float(entry[1]), float(entry[2])
        except (TypeError, ValueError):
            return Verdict(score=0.0, passed=False,
                           prediction=f"circle {i}: non-numeric values")
        if math.isnan(x) or math.isnan(y) or math.isnan(r):
            return Verdict(score=0.0, passed=False,
                           prediction=f"circle {i}: NaN value")
        if math.isinf(x) or math.isinf(y) or math.isinf(r):
            return Verdict(score=0.0, passed=False,
                           prediction=f"circle {i}: infinite value")
        if r < 0:
            return Verdict(score=0.0, passed=False,
                           prediction=f"circle {i}: negative radius {r}")
        parsed.append((x, y, r))
    for i, (x, y, r) in enumerate(parsed):
        if (x - r < -_CP_TOLERANCE or x + r > 1 + _CP_TOLERANCE
                or y - r < -_CP_TOLERANCE or y + r > 1 + _CP_TOLERANCE):
            return Verdict(score=0.0, passed=False,
                           prediction=f"circle {i}: outside unit square")
    for i in range(len(parsed)):
        for j in range(i + 1, len(parsed)):
            x1, y1, r1 = parsed[i]
            x2, y2, r2 = parsed[j]
            dist = math.hypot(x1 - x2, y1 - y2)
            if dist < r1 + r2 - _CP_TOLERANCE:
                return Verdict(score=0.0, passed=False,
                               prediction=f"circles {i} and {j}: overlap "
                                          f"(dist={dist:.10f}, sum_r={r1+r2:.10f})")
    total = sum(r for _, _, r in parsed)
    score = total / CIRCLE_PACKING_BEST
    return Verdict(
        score=score, passed=True,
        prediction=f"sum of radii {total:.6f} ({score:.5f} of best known)")


# ── Heilbronn (convex region, 13 points) ──────────────────────────────────

HEILBRONN_PROBLEM = (
    "Place 13 distinct finite planar points with positive convex-hull area. "
    "The objective is the smallest of their C(13,3) = 286 triangle areas "
    "divided by the hull area. Exact rational arithmetic is used on the "
    "submitted floating-point coordinates. Write construction.json with "
    '{"points": [[x, y], ...]} (13 rows).'
)


def _cross_2d(o: tuple[Fraction, Fraction],
              a: tuple[Fraction, Fraction],
              b: tuple[Fraction, Fraction]) -> Fraction:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _convex_hull_exact(pts: list[tuple[Fraction, Fraction]]
                       ) -> list[tuple[Fraction, Fraction]]:
    pts = sorted(pts)
    if len(pts) <= 1:
        return list(pts)
    lower: list[tuple[Fraction, Fraction]] = []
    for p in pts:
        while len(lower) >= 2 and _cross_2d(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[Fraction, Fraction]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and _cross_2d(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _polygon_area_exact(hull: list[tuple[Fraction, Fraction]]) -> Fraction:
    area = Fraction(0)
    n = len(hull)
    for i in range(n):
        j = (i + 1) % n
        area += hull[i][0] * hull[j][1] - hull[j][0] * hull[i][1]
    return abs(area) / 2


def _triangle_area_exact(p1: tuple[Fraction, Fraction],
                         p2: tuple[Fraction, Fraction],
                         p3: tuple[Fraction, Fraction]) -> Fraction:
    return abs(p1[0] * (p2[1] - p3[1]) + p2[0] * (p3[1] - p1[1])
               + p3[0] * (p1[1] - p2[1])) / 2


def _score_heilbronn(item: dict, output: ScorerOutput) -> Verdict:
    path = output.files.get("construction.json")
    if path is None or not path.exists():
        return Verdict(score=0.0, passed=False, prediction="no construction.json")
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        return Verdict(score=0.0, passed=False, prediction=f"invalid JSON: {exc}")
    return score_heilbronn(data)


def score_heilbronn(data: dict) -> Verdict:
    points = data.get("points")
    if not isinstance(points, list):
        return Verdict(score=0.0, passed=False, prediction="missing points array")
    if len(points) != 13:
        return Verdict(score=0.0, passed=False,
                       prediction=f"expected 13 points, got {len(points)}")
    parsed: list[tuple[float, float]] = []
    for i, entry in enumerate(points):
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            return Verdict(score=0.0, passed=False,
                           prediction=f"point {i}: expected [x, y]")
        try:
            x, y = float(entry[0]), float(entry[1])
        except (TypeError, ValueError):
            return Verdict(score=0.0, passed=False,
                           prediction=f"point {i}: non-numeric values")
        if not math.isfinite(x) or not math.isfinite(y):
            return Verdict(score=0.0, passed=False,
                           prediction=f"point {i}: non-finite coordinate")
        parsed.append((x, y))
    seen: set[tuple[float, float]] = set()
    for i, p in enumerate(parsed):
        if p in seen:
            return Verdict(score=0.0, passed=False,
                           prediction=f"duplicate point at index {i}")
        seen.add(p)
    fpoints = [(Fraction(x), Fraction(y)) for x, y in parsed]
    hull = _convex_hull_exact(fpoints)
    hull_area = _polygon_area_exact(hull)
    if hull_area == 0:
        return Verdict(score=0.0, passed=False,
                       prediction="zero convex-hull area (collinear points)")
    min_area: Fraction | None = None
    for p1, p2, p3 in itertools.combinations(fpoints, 3):
        area = _triangle_area_exact(p1, p2, p3)
        if min_area is None or area < min_area:
            min_area = area
    assert min_area is not None
    ratio = float(min_area / hull_area)
    score = ratio / HEILBRONN_BEST
    return Verdict(
        score=score, passed=True,
        prediction=f"min_area/hull_area {ratio:.10f} ({score:.5f} of best known)")


# ── Second autocorrelation inequality (C2) ────────────────────────────────

C2_PROBLEM = (
    "Construct a sampled nonnegative function to maximise "
    "C2(f) = ||f*f||_2^2 / (||f*f||_1 ||f*f||_inf). The array must be "
    "finite, nonempty, match its declared integer length, and contain no "
    "values below -1e-6. Write construction.json with "
    '{"values": [...], "length": N}.'
)

_C2_NEG_THRESHOLD = -1e-6


def _score_c2(item: dict, output: ScorerOutput) -> Verdict:
    path = output.files.get("construction.json")
    if path is None or not path.exists():
        return Verdict(score=0.0, passed=False, prediction="no construction.json")
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        return Verdict(score=0.0, passed=False, prediction=f"invalid JSON: {exc}")
    return score_c2(data)


def score_c2(data: dict) -> Verdict:
    values = data.get("values")
    length = data.get("length")
    if not isinstance(values, list) or not values:
        return Verdict(score=0.0, passed=False, prediction="missing or empty values array")
    if not isinstance(length, int):
        return Verdict(score=0.0, passed=False, prediction="length must be an integer")
    if len(values) != length:
        return Verdict(score=0.0, passed=False,
                       prediction=f"length mismatch: declared {length}, actual {len(values)}")
    floats: list[float] = []
    for i, v in enumerate(values):
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return Verdict(score=0.0, passed=False,
                           prediction=f"value {i}: non-numeric")
        if not math.isfinite(fv):
            return Verdict(score=0.0, passed=False,
                           prediction=f"value {i}: non-finite ({fv})")
        floats.append(fv)
    for i, fv in enumerate(floats):
        if fv < _C2_NEG_THRESHOLD:
            return Verdict(score=0.0, passed=False,
                           prediction=f"value {i}: below -1e-6 ({fv})")
    clipped = [max(v, 0.0) for v in floats]
    if all(v == 0.0 for v in clipped):
        return Verdict(score=0.0, passed=False, prediction="all values zero after clipping")
    max_amp = max(clipped)
    scaled = [v / max_amp for v in clipped]
    n = len(scaled)
    conv_len = 2 * n - 1
    convolution = [0.0] * conv_len
    for i in range(n):
        for j in range(n):
            convolution[i + j] += scaled[i] * scaled[j]
    num_conv = len(convolution)
    h = 1.0 / (num_conv + 1)
    y_points = [0.0] + list(convolution) + [0.0]
    l2_sq = 0.0
    for i in range(len(y_points) - 1):
        y1, y2 = y_points[i], y_points[i + 1]
        l2_sq += (h / 3.0) * (y1 ** 2 + y1 * y2 + y2 ** 2)
    norm_1 = sum(abs(v) for v in convolution) / (num_conv + 1)
    norm_inf = max(abs(v) for v in convolution)
    if norm_1 == 0.0 or norm_inf == 0.0:
        return Verdict(score=0.0, passed=False, prediction="degenerate norms")
    c2 = l2_sq / (norm_1 * norm_inf)
    if not math.isfinite(c2):
        return Verdict(score=0.0, passed=False, prediction=f"non-finite C2 ({c2})")
    score = c2 / C2_BEST
    return Verdict(
        score=score, passed=True,
        prediction=f"C2 = {c2:.8f} ({score:.5f} of best known)")


# ── Starting programs (adapted from SkyDiscover, Apache-2.0) ─────────────

CIRCLE_PACKING_PROGRAM = '''\
import numpy as np, json

def main(inp):
    n = 26
    centers = np.zeros((n, 2))
    centers[0] = [0.5, 0.5]
    for i in range(8):
        angle = 2 * np.pi * i / 8
        centers[i + 1] = [0.5 + 0.3 * np.cos(angle), 0.5 + 0.3 * np.sin(angle)]
    for i in range(16):
        angle = 2 * np.pi * i / 16
        centers[i + 9] = [0.5 + 0.7 * np.cos(angle), 0.5 + 0.7 * np.sin(angle)]
    centers = np.clip(centers, 0.01, 0.99)
    radii = np.ones(n)
    for i in range(n):
        x, y = centers[i]
        radii[i] = min(x, y, 1 - x, 1 - y)
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.sqrt(np.sum((centers[i] - centers[j]) ** 2))
            if radii[i] + radii[j] > dist:
                scale = dist / (radii[i] + radii[j])
                radii[i] *= scale
                radii[j] *= scale
    circles = [[float(centers[i][0]), float(centers[i][1]), float(radii[i])]
               for i in range(n)]
    content = json.dumps({"circles": circles})
    return {"facts": {}, "files": {"construction.json": content}}
'''

HEILBRONN_PROGRAM = '''\
import numpy as np, json

def main(inp):
    rng = np.random.default_rng(seed=42)
    points = rng.random((13, 2))
    pts = [[float(p[0]), float(p[1])] for p in points]
    content = json.dumps({"points": pts})
    return {"facts": {}, "files": {"construction.json": content}}
'''

C2_PROGRAM = '''\
import numpy as np, json

def main(inp):
    n = 50
    values = [1.0] * n
    content = json.dumps({"values": values, "length": n})
    return {"facts": {}, "files": {"construction.json": content}}
'''


# ── Datasets ──────────────────────────────────────────────────────────────

class _DiscoveryDataset(Dataset):
    """A single-item dataset for a discovery task."""

    inputs = ("problem", "starting_program")
    answer = ""

    def __init__(self, item_id: str, problem: str, program: str,
                 fixture_name: str) -> None:
        self._item = {
            "id": item_id,
            "problem": problem,
            "starting_program": program,
        }
        self._fixture_name = fixture_name

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index != 0:
            raise IndexError(index)
        return dict(self._item)

    def reference_output(self, item: dict[str, Any]) -> Mapping[str, Path] | None:
        return {"construction.json": _FIXTURES / self._fixture_name}


# ── Tool environment ──────────────────────────────────────────────────────

def _dm_interpreter() -> str:
    return interpreter.interpreter()


_tool_env = ToolEnvironment(
    summary=interpreter.SUMMARY,
    python=_dm_interpreter,
    packages=(("numpy", interpreter.PINS["numpy"]),
              ("scipy", interpreter.PINS["scipy"])),
)


# ── Task subclasses ───────────────────────────────────────────────────────

class CirclePackingTask(Task):
    """Circle packing: 26 circles in the unit square, maximise sum of radii."""

    name = "circle_packing"
    graded_files = ("construction.json",)
    grader_fields: tuple[str, ...] = ()
    tool_environment = _tool_env

    def __init__(self) -> None:
        ds = _DiscoveryDataset(
            "circle_packing", CIRCLE_PACKING_PROBLEM,
            CIRCLE_PACKING_PROGRAM, "circle_packing.json")
        super().__init__(ds, scorer=_score_circle_packing)


class HeilbronnTask(Task):
    """Heilbronn: 13 points, maximise min triangle area / hull area."""

    name = "heilbronn"
    graded_files = ("construction.json",)
    grader_fields: tuple[str, ...] = ()
    tool_environment = _tool_env

    def __init__(self) -> None:
        ds = _DiscoveryDataset(
            "heilbronn", HEILBRONN_PROBLEM,
            HEILBRONN_PROGRAM, "heilbronn.json")
        super().__init__(ds, scorer=_score_heilbronn)


class C2Task(Task):
    """Second autocorrelation inequality: maximise C2(f).

    Starting program is a constant function ([1.0]*50), not SkyDiscover's
    original (which requires jax/optax, unavailable in the pinned environment).
    """

    name = "c2"
    graded_files = ("construction.json",)
    grader_fields: tuple[str, ...] = ()
    tool_environment = _tool_env

    def __init__(self) -> None:
        ds = _DiscoveryDataset(
            "c2", C2_PROBLEM,
            C2_PROGRAM, "c2.json")
        super().__init__(ds, scorer=_score_c2)
