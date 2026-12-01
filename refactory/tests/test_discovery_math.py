"""Tests for the discovery_math package: scorers, tasks and the basic graph."""
from __future__ import annotations

import itertools
import json
import math
import os
import shutil
from fractions import Fraction
from pathlib import Path

import pytest

from refactory_packages.discovery_math.tasks import (
    C2_BEST,
    CIRCLE_PACKING_BEST,
    HEILBRONN_BEST,
    score_c2,
    score_circle_packing,
    score_heilbronn,
)

_FIXTURES = Path(__file__).resolve().parents[1] / "refactory_packages" / "discovery_math" / "fixtures"


# ── Circle packing ────────────────────────────────────────────────────────


def _valid_circle_packing() -> dict:
    """A fixed construction: 26 circles on a 5x5 grid with one extra."""
    circles = []
    r = 0.07
    for row in range(5):
        for col in range(5):
            x = 0.1 + col * 0.2
            y = 0.1 + row * 0.2
            circles.append([x, y, r])
    circles.append([0.2, 0.2, 0.005])
    return {"circles": circles}


class TestCirclePackingScorer:
    def test_valid_gives_expected_score(self):
        data = _valid_circle_packing()
        v = score_circle_packing(data)
        assert v.passed is True
        total = sum(c[2] for c in data["circles"])
        expected = total / CIRCLE_PACKING_BEST
        assert abs(v.score - expected) < 1e-10

    def test_overlap_by_2e9_is_invalid(self):
        data = _valid_circle_packing()
        c = data["circles"]
        x1, y1, r1 = c[11]  # (0.3, 0.5) — well inside the square
        x2, y2, _ = c[12]   # (0.5, 0.5)
        dist = math.hypot(x1 - x2, y1 - y2)
        c[12] = [x2, y2, dist - r1 + 2e-9]
        v = score_circle_packing(data)
        assert v.passed is False
        assert "overlap" in v.prediction

    def test_overlap_by_5e10_is_valid(self):
        data = _valid_circle_packing()
        c = data["circles"]
        x1, y1, r1 = c[11]
        x2, y2, _ = c[12]
        dist = math.hypot(x1 - x2, y1 - y2)
        c[12] = [x2, y2, dist - r1 + 5e-10]
        v = score_circle_packing(data)
        assert v.passed is True

    def test_outside_by_2e9_is_invalid(self):
        data = _valid_circle_packing()
        data["circles"][0] = [0.07, 0.5, 0.07 + 2e-9]
        v = score_circle_packing(data)
        assert v.passed is False
        assert "outside" in v.prediction

    def test_negative_radius_is_invalid(self):
        data = _valid_circle_packing()
        data["circles"][0][2] = -0.01
        v = score_circle_packing(data)
        assert v.passed is False
        assert "negative" in v.prediction

    def test_wrong_count_is_invalid(self):
        data = _valid_circle_packing()
        data["circles"] = data["circles"][:25]
        v = score_circle_packing(data)
        assert v.passed is False
        assert "25" in v.prediction

    def test_nan_is_invalid(self):
        data = _valid_circle_packing()
        data["circles"][0] = [float("nan"), 0.5, 0.01]
        v = score_circle_packing(data)
        assert v.passed is False
        assert "NaN" in v.prediction

    def test_fixture_is_valid(self):
        data = json.loads((_FIXTURES / "circle_packing.json").read_text())
        v = score_circle_packing(data)
        assert v.passed is True
        assert 0.3 < v.score < 0.5


# ── Heilbronn ─────────────────────────────────────────────────────────────


def _known_heilbronn() -> dict:
    """13 points on a parabola y = x^2 — no three are collinear."""
    pts = [[i / 14.0, (i / 14.0) ** 2] for i in range(1, 14)]
    return {"points": pts}


class TestHeilbronnScorer:
    def test_known_configuration(self):
        data = _known_heilbronn()
        v = score_heilbronn(data)
        assert v.passed is True
        assert v.score > 0

        pts = [(Fraction(x), Fraction(y)) for x, y in data["points"]]
        from refactory_packages.discovery_math.tasks import (
            _convex_hull_exact,
            _polygon_area_exact,
            _triangle_area_exact,
        )

        hull = _convex_hull_exact(pts)
        hull_area = _polygon_area_exact(hull)
        min_area = min(
            _triangle_area_exact(p1, p2, p3)
            for p1, p2, p3 in itertools.combinations(pts, 3)
        )
        expected_ratio = float(min_area / hull_area)
        expected_score = expected_ratio / HEILBRONN_BEST
        assert abs(v.score - expected_score) < 1e-12

    def test_collinear_triple_gives_zero(self):
        data = _known_heilbronn()
        data["points"][0] = [0.0, 0.0]
        data["points"][1] = [0.5, 0.0]
        data["points"][2] = [1.0, 0.0]
        v = score_heilbronn(data)
        assert v.passed is True
        assert v.score == 0.0

    def test_duplicate_points_invalid(self):
        data = _known_heilbronn()
        data["points"][1] = list(data["points"][0])
        v = score_heilbronn(data)
        assert v.passed is False
        assert "duplicate" in v.prediction

    def test_zero_hull_area_invalid(self):
        pts = [[float(i), 0.0] for i in range(13)]
        v = score_heilbronn({"points": pts})
        assert v.passed is False
        assert "hull area" in v.prediction.lower() or "collinear" in v.prediction.lower()

    def test_scale_invariance(self):
        data = _known_heilbronn()
        v1 = score_heilbronn(data)
        scaled = {"points": [[x * 7.3, y * 7.3] for x, y in data["points"]]}
        v2 = score_heilbronn(scaled)
        assert abs(v1.score - v2.score) < 1e-12

    def test_fixture_is_valid(self):
        data = json.loads((_FIXTURES / "heilbronn.json").read_text())
        v = score_heilbronn(data)
        assert v.passed is True
        assert v.score > 0

    def test_exact_arithmetic_on_decimally_collinear_triple(self):
        """Points (0.2,0.3), (1.0,0.0), (0.6,0.15) lie on y = -3x/8 + 3/8
        in decimal, but the binary doubles are not collinear.  Float area
        computation cancels to exactly 0; Fraction preserves the nonzero
        area.  The scorer must report a nonzero score matching independent
        Fraction computation."""
        pts = [
            [0.1, 0.1], [0.2, 0.3], [0.3, 0.5],
            [0.0, 0.7], [1.0, 0.0], [0.0, 1.0],
            [0.5, 0.8], [0.6, 0.15], [0.8, 0.65],
            [0.15, 0.55], [0.85, 0.35],
            [0.45, 0.05], [0.95, 0.9],
        ]
        v = score_heilbronn({"points": pts})
        assert v.passed is True

        from refactory_packages.discovery_math.tasks import (
            _convex_hull_exact,
            _polygon_area_exact,
            _triangle_area_exact,
        )

        fpts = [(Fraction(x), Fraction(y)) for x, y in pts]
        hull = _convex_hull_exact(fpts)
        hull_area = _polygon_area_exact(hull)
        min_area = min(
            _triangle_area_exact(p1, p2, p3)
            for p1, p2, p3 in itertools.combinations(fpts, 3)
        )
        assert min_area > 0, "Fraction arithmetic must see nonzero min area"
        expected = float(min_area / hull_area) / HEILBRONN_BEST
        assert v.score == expected

    def test_scorer_matches_independent_geometry(self):
        """Verify the scorer against hull area and triangle area computed
        entirely in the test with no scorer code."""
        data = _known_heilbronn()
        v = score_heilbronn(data)
        assert v.passed is True

        coords = [(Fraction(x), Fraction(y)) for x, y in data["points"]]

        def _shoelace(hull):
            a = Fraction(0)
            n = len(hull)
            for i in range(n):
                j = (i + 1) % n
                a += hull[i][0] * hull[j][1] - hull[j][0] * hull[i][1]
            return abs(a) / 2

        def _andrew_hull(pts):
            pts = sorted(pts)
            if len(pts) <= 1:
                return list(pts)

            def cross(o, a, b):
                return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

            lo: list[tuple[Fraction, Fraction]] = []
            for p in pts:
                while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
                    lo.pop()
                lo.append(p)
            hi: list[tuple[Fraction, Fraction]] = []
            for p in reversed(pts):
                while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
                    hi.pop()
                hi.append(p)
            return lo[:-1] + hi[:-1]

        def _det_area(p1, p2, p3):
            return abs(
                p1[0] * (p2[1] - p3[1])
                + p2[0] * (p3[1] - p1[1])
                + p3[0] * (p1[1] - p2[1])
            ) / 2

        hull_area = _shoelace(_andrew_hull(coords))
        min_area = min(
            _det_area(a, b, c)
            for a, b, c in itertools.combinations(coords, 3)
        )
        expected = float(min_area / hull_area) / HEILBRONN_BEST
        rel = abs(v.score - expected) / expected
        assert rel < 1e-12, f"relative error {rel:.3e}"


# ── C2 ────────────────────────────────────────────────────────────────────


class TestC2Scorer:
    def test_constant_function(self):
        data = {"values": [1.0] * 50, "length": 50}
        v = score_c2(data)
        assert v.passed is True
        assert abs(v.score - 2 / 3 / C2_BEST) < 1e-6

    def test_known_small_array(self):
        data = {"values": [1.0, 2.0, 1.0], "length": 3}
        v = score_c2(data)
        assert v.passed is True
        scaled = [v / 2.0 for v in [1.0, 2.0, 1.0]]
        conv = [0.0] * 5
        for i in range(3):
            for j in range(3):
                conv[i + j] += scaled[i] * scaled[j]
        h = 1.0 / 6
        y = [0.0] + conv + [0.0]
        l2_sq = sum((h / 3) * (y[i] ** 2 + y[i] * y[i + 1] + y[i + 1] ** 2)
                     for i in range(len(y) - 1))
        n1 = sum(abs(c) for c in conv) / 6
        ni = max(abs(c) for c in conv)
        expected_c2 = l2_sq / (n1 * ni)
        expected_score = expected_c2 / C2_BEST
        assert abs(v.score - expected_score) < 1e-10

    def test_value_below_neg_1e6_invalid(self):
        data = {"values": [1.0, -2e-6, 1.0], "length": 3}
        v = score_c2(data)
        assert v.passed is False
        assert "-1e-6" in v.prediction or "below" in v.prediction

    def test_value_neg_5e7_clipped_valid(self):
        data = {"values": [1.0, -5e-7, 1.0], "length": 3}
        v = score_c2(data)
        assert v.passed is True

    def test_all_zeros_invalid(self):
        data = {"values": [0.0, 0.0, 0.0], "length": 3}
        v = score_c2(data)
        assert v.passed is False
        assert "zero" in v.prediction

    def test_length_mismatch_invalid(self):
        data = {"values": [1.0, 1.0], "length": 3}
        v = score_c2(data)
        assert v.passed is False
        assert "mismatch" in v.prediction

    def test_inf_invalid(self):
        data = {"values": [float("inf"), 1.0, 1.0], "length": 3}
        v = score_c2(data)
        assert v.passed is False
        assert "non-finite" in v.prediction or "inf" in v.prediction.lower()

    def test_amplitude_scaling_invariance(self):
        base = {"values": [1.0, 2.0, 0.5, 1.5, 0.3], "length": 5}
        v_base = score_c2(base)
        small = {"values": [v * 1e-200 for v in base["values"]], "length": 5}
        v_small = score_c2(small)
        large = {"values": [v * 1e200 for v in base["values"]], "length": 5}
        v_large = score_c2(large)
        assert v_base.passed and v_small.passed and v_large.passed
        assert abs(v_base.score - v_small.score) < 1e-10
        assert abs(v_base.score - v_large.score) < 1e-10

    def test_fixture_is_valid(self):
        data = json.loads((_FIXTURES / "c2.json").read_text())
        v = score_c2(data)
        assert v.passed is True


# ── Task integration ──────────────────────────────────────────────────────


class TestTaskIntegration:
    def test_circle_packing_task_loads(self):
        from refactory_packages.discovery_math.tasks import CirclePackingTask

        t = CirclePackingTask()
        insts = t.instances()
        assert len(insts) == 1
        assert insts[0].id == "circle_packing"

    def test_heilbronn_task_loads(self):
        from refactory_packages.discovery_math.tasks import HeilbronnTask

        t = HeilbronnTask()
        insts = t.instances()
        assert len(insts) == 1
        assert insts[0].id == "heilbronn"

    def test_c2_task_loads(self):
        from refactory_packages.discovery_math.tasks import C2Task

        t = C2Task()
        insts = t.instances()
        assert len(insts) == 1
        assert insts[0].id == "c2"

    def test_reference_output_circle_packing(self):
        from refactory_packages.discovery_math.tasks import CirclePackingTask

        t = CirclePackingTask()
        insts = t.instances()
        item = {"id": insts[0].id, **insts[0].metadata}
        ref = t._dataset.reference_output(item)
        assert ref is not None
        assert "construction.json" in ref
        path = ref["construction.json"]
        assert path.exists()
        data = json.loads(path.read_text())
        assert len(data["circles"]) == 26

    def test_reference_output_heilbronn(self):
        from refactory_packages.discovery_math.tasks import HeilbronnTask

        t = HeilbronnTask()
        insts = t.instances()
        item = {"id": insts[0].id, **insts[0].metadata}
        ref = t._dataset.reference_output(item)
        assert ref is not None
        data = json.loads(ref["construction.json"].read_text())
        assert len(data["points"]) == 13

    def test_reference_output_c2(self):
        from refactory_packages.discovery_math.tasks import C2Task

        t = C2Task()
        insts = t.instances()
        item = {"id": insts[0].id, **insts[0].metadata}
        ref = t._dataset.reference_output(item)
        assert ref is not None
        data = json.loads(ref["construction.json"].read_text())
        assert len(data["values"]) == data["length"]


# ── Mode validation ───────────────────────────────────────────────────────


class TestModeValidation:
    def test_all_modes_validate(self):
        from refactory_dsh import nn, registry

        pkg = registry.load("discovery_math")
        for mc in pkg.modes:
            mode = mc()
            issues = nn.validate_state(
                mode.state_dict(), invariants=mode.invariants(),
                resolve_calls=True)
            assert issues == [], f"{mc.name}: {issues}"


# ── Walker end-to-end ─────────────────────────────────────────────────────

_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def dm_python():
    from refactory_packages.discovery_math import interpreter
    if shutil.which("uv") is None and not os.environ.get(interpreter.ENV):
        pytest.skip("building the pinned interpreter needs uv")
    try:
        python = os.environ.get(interpreter.ENV) or str(interpreter.provision())
        interpreter.check(python)
    except (interpreter.InterpreterError, OSError) as exc:
        pytest.skip(f"pinned interpreter unavailable: {exc}")
    return python


class TestWalkerEndToEnd:
    def test_circle_packing(self, tmp_path, dm_python):
        from refactory_dsh import registry
        from refactory_dsh.evaluators import WalkerEvaluator

        _, mc = registry.resolve(_ROOT, "discovery_math/circle_packing")
        mode = mc()
        result = WalkerEvaluator(model=None, project=_ROOT).evaluate(
            mode, mode.state_dict(), tmp_path / "run")
        assert result.exit_ok, result.error
        assert 0.3 < result.score < 0.5

    def test_heilbronn(self, tmp_path, dm_python):
        from refactory_dsh import registry
        from refactory_dsh.evaluators import WalkerEvaluator

        _, mc = registry.resolve(_ROOT, "discovery_math/heilbronn")
        mode = mc()
        result = WalkerEvaluator(model=None, project=_ROOT).evaluate(
            mode, mode.state_dict(), tmp_path / "run")
        assert result.exit_ok, result.error
        assert result.score > 0

    def test_c2(self, tmp_path, dm_python):
        from refactory_dsh import registry
        from refactory_dsh.evaluators import WalkerEvaluator

        _, mc = registry.resolve(_ROOT, "discovery_math/c2")
        mode = mc()
        result = WalkerEvaluator(model=None, project=_ROOT).evaluate(
            mode, mode.state_dict(), tmp_path / "run")
        assert result.exit_ok, result.error
        assert 0.5 < result.score < 1.0


# ── Spine per-item commands ──────────────────────────────────────────────

class TestSpinePerItem:
    def test_circle_packing_spine(self, tmp_path):
        from refactory_dsh import task as task_module
        from refactory_dsh.items import command_begin, command_end
        from refactory_packages.discovery_math.mode import CirclePackingProgram

        mode = CirclePackingProgram()
        graph = mode.build()
        data_node = graph.nodes["data"]

        workdir = tmp_path / "spine"
        workdir.mkdir()
        task_module.write_subset(workdir, "train", 0.0)
        task_module.make_manifest(workdir, train_ids=["circle_packing"])
        decl = {data_node.id: {
            "task_ref": data_node.task_ref,
            "produces": list(data_node.produces),
        }}
        (workdir / "declarations.json").write_text(json.dumps(decl))

        begin_result = command_begin(data_node, workdir, 0)
        pass_dir = Path(begin_result["pass_dir"])

        fixture = _FIXTURES / "circle_packing.json"
        (pass_dir / "construction.json").write_text(fixture.read_text())

        record = command_end(data_node, workdir, 0)
        assert record.get("passed") is True
        assert 0.3 < record["score"] < 0.5
