"""Per-task recorded fixtures: each production Task's behaviour is pinned by a fixture
recorded with ``refactory_dsh.tools.task_fixtures`` and checked here.

Repo-shipped tasks (dataset_probe, java_build_pack) use raw fixtures committed alongside
their cases.  External-data tasks (livemath, spreadsheetbench, spreadsheetbench_v2 and
their subclasses) have synthetic data roots under fixtures/task_parity/ and digest
fixtures checked in CI; a skip-unless-env test checks real-data fixtures when the
environment provides them.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures" / "task_parity"


def _check(fixture_path: Path, *, task: str | None = None, cases: Path | None = None) -> list[str]:
    from refactory_dsh.tools.task_fixtures import check_fixture

    fixture = json.loads(fixture_path.read_text())
    return check_fixture(fixture, task_ref=task, cases_dir=cases)


def _assert_clean(fixture_path: Path, **kw: object) -> None:
    diffs = _check(fixture_path, **kw)
    if diffs:
        pytest.fail("fixture mismatch:\n" + "\n".join(diffs))


# ---------------------------------------------------------------------------
# Repo-shipped tasks (raw fixtures, always run)
# ---------------------------------------------------------------------------


class TestDatasetProbe:
    DIR = FIXTURES / "dataset_probe"

    def test_fixture_check(self):
        _assert_clean(self.DIR / "fixture.json", cases=self.DIR / "cases")


class TestJavaBuildPack:
    DIR = FIXTURES / "java_build_pack"

    def test_fixture_check(self):
        _assert_clean(self.DIR / "fixture.json", cases=self.DIR / "cases")


# ---------------------------------------------------------------------------
# Synthetic-data tasks (digest fixtures, always run)
# ---------------------------------------------------------------------------


class TestLiveMath:
    DIR = FIXTURES / "livemath"

    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch):
        monkeypatch.setenv("LIVEMATH_DATA_PATH", str(self.DIR / "data"))

    def test_fixture_check(self):
        _assert_clean(self.DIR / "fixture.json", cases=self.DIR / "cases")


class TestSpreadsheetBench:
    DIR = FIXTURES / "spreadsheetbench"

    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch):
        monkeypatch.setenv("SB_DATA", str(self.DIR / "data"))
        monkeypatch.setenv("SB_MANIFEST", str(self.DIR / "data" / "manifest.json"))
        monkeypatch.setenv("SB_GRADER", "cached")

    def test_fixture_check(self):
        _assert_clean(self.DIR / "fixture.json", cases=self.DIR / "cases")


class TestSpreadsheetBenchAgent:
    DIR = FIXTURES / "spreadsheetbench_agent"

    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch):
        monkeypatch.setenv("SB_DATA", str(FIXTURES / "spreadsheetbench" / "data"))
        monkeypatch.setenv("SB_MANIFEST", str(FIXTURES / "spreadsheetbench" / "data" / "manifest.json"))
        monkeypatch.setenv("SB_GRADER", "cached")

    def test_fixture_check(self):
        _assert_clean(self.DIR / "fixture.json", cases=FIXTURES / "spreadsheetbench" / "cases")


def _setup_fake_lo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from sb2_fakes import make_fake_lo
    from refactory_packages.spreadsheetbench import recalc

    folder = make_fake_lo(tmp_path / "fake-lo")
    monkeypatch.setenv(recalc.SOFFICE_ENV, str(folder / "soffice"))
    return folder


class TestSpreadsheetBenchV2:
    DIR = FIXTURES / "spreadsheetbench_v2"

    @pytest.fixture(autouse=True)
    def _env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SB2_DATA", str(self.DIR / "data"))
        monkeypatch.setenv("SB2_MANIFEST", str(self.DIR / "data" / "manifest.json"))
        _setup_fake_lo(tmp_path, monkeypatch)

    def test_fixture_check(self):
        _assert_clean(self.DIR / "fixture.json", cases=self.DIR / "cases")


class TestSpreadsheetBenchV2Swe:
    DIR = FIXTURES / "spreadsheetbench_v2_swe"

    @pytest.fixture(autouse=True)
    def _env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SB2_DATA", str(FIXTURES / "spreadsheetbench_v2" / "data"))
        monkeypatch.setenv("SB2_MANIFEST", str(FIXTURES / "spreadsheetbench_v2" / "data" / "manifest.json"))
        _setup_fake_lo(tmp_path, monkeypatch)

    def test_fixture_check(self):
        _assert_clean(self.DIR / "fixture.json", cases=FIXTURES / "spreadsheetbench_v2" / "cases")


class TestSpreadsheetBenchV2Steps:
    DIR = FIXTURES / "spreadsheetbench_v2_steps"

    @pytest.fixture(autouse=True)
    def _env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SB2_DATA", str(FIXTURES / "spreadsheetbench_v2" / "data"))
        monkeypatch.setenv("SB2_MANIFEST", str(FIXTURES / "spreadsheetbench_v2" / "data" / "manifest.json"))
        _setup_fake_lo(tmp_path, monkeypatch)

    def test_fixture_check(self):
        _assert_clean(self.DIR / "fixture.json", cases=FIXTURES / "spreadsheetbench_v2" / "cases")


# ---------------------------------------------------------------------------
# Gold-pass / wrong-fail invariant
# ---------------------------------------------------------------------------


def test_gold_passes_wrong_fails(tmp_path, monkeypatch):
    """For every task with both gold and wrong cases, gold passes and wrong fails."""
    from refactory_dsh.tools.task_fixtures import record_fixture

    _setup_fake_lo(tmp_path, monkeypatch)
    tasks = [
        ("livemath", "refactory_packages.livemath.tasks:LiveMathTask",
         FIXTURES / "livemath" / "cases",
         {"LIVEMATH_DATA_PATH": str(FIXTURES / "livemath" / "data")}),
        ("spreadsheetbench", "refactory_packages.spreadsheetbench.tasks:SpreadsheetBenchTask",
         FIXTURES / "spreadsheetbench" / "cases",
         {"SB_DATA": str(FIXTURES / "spreadsheetbench" / "data"),
          "SB_MANIFEST": str(FIXTURES / "spreadsheetbench" / "data" / "manifest.json"),
          "SB_GRADER": "cached"}),
        ("spreadsheetbench_v2", "refactory_packages.spreadsheetbench_v2.tasks:SpreadsheetBenchV2Task",
         FIXTURES / "spreadsheetbench_v2" / "cases",
         {"SB2_DATA": str(FIXTURES / "spreadsheetbench_v2" / "data"),
          "SB2_MANIFEST": str(FIXTURES / "spreadsheetbench_v2" / "data" / "manifest.json")}),
    ]
    checked = 0
    for name, task_ref, cases_dir, env in tasks:
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        fixture = record_fixture(task_ref, cases_dir=cases_dir, raw=True)
        for pk, pv in fixture["parts"].items():
            for iid, cases in pv.get("verify", {}).items():
                gold = cases.get("gold_answer") or cases.get("gold_pred")
                wrong = cases.get("wrong_choice") or cases.get("wrong_pred")
                if gold is None or wrong is None:
                    continue
                if isinstance(gold, dict) and gold.get("skipped"):
                    continue
                assert gold["passed"] is True, f"{name} {pk}/{iid}: gold should pass"
                assert gold["score"] > 0, f"{name} {pk}/{iid}: gold score should be > 0"
                assert wrong["passed"] is False, f"{name} {pk}/{iid}: wrong should fail"
                checked += 1
    assert checked > 0, "no gold/wrong pairs found to check"


# ---------------------------------------------------------------------------
# Skip-unless-env: real-data fixtures
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not os.environ.get("LIVEMATH_DATA_PATH"), reason="LIVEMATH_DATA_PATH not set")
@pytest.mark.skipif(not os.environ.get("REFACTORY_TASK_FIXTURES_DIR"), reason="REFACTORY_TASK_FIXTURES_DIR not set")
def test_livemath_real_data():
    fixtures_dir = Path(os.environ["REFACTORY_TASK_FIXTURES_DIR"])
    fixture_path = fixtures_dir / "livemath.json"
    if not fixture_path.exists():
        pytest.skip(f"{fixture_path} not found")
    _assert_clean(fixture_path, task="refactory_packages.livemath.tasks:LiveMathTask")


@pytest.mark.skipif(not os.environ.get("SB_DATA"), reason="SB_DATA not set")
@pytest.mark.skipif(not os.environ.get("REFACTORY_TASK_FIXTURES_DIR"), reason="REFACTORY_TASK_FIXTURES_DIR not set")
def test_spreadsheetbench_real_data():
    fixtures_dir = Path(os.environ["REFACTORY_TASK_FIXTURES_DIR"])
    fixture_path = fixtures_dir / "spreadsheetbench.json"
    if not fixture_path.exists():
        pytest.skip(f"{fixture_path} not found")
    _assert_clean(fixture_path, task="refactory_packages.spreadsheetbench.tasks:SpreadsheetBenchTask")


@pytest.mark.skipif(not os.environ.get("SB2_DATA"), reason="SB2_DATA not set")
@pytest.mark.skipif(not os.environ.get("REFACTORY_TASK_FIXTURES_DIR"), reason="REFACTORY_TASK_FIXTURES_DIR not set")
def test_spreadsheetbench_v2_real_data():
    fixtures_dir = Path(os.environ["REFACTORY_TASK_FIXTURES_DIR"])
    fixture_path = fixtures_dir / "spreadsheetbench_v2.json"
    if not fixture_path.exists():
        pytest.skip(f"{fixture_path} not found")
    _assert_clean(fixture_path, task="refactory_packages.spreadsheetbench_v2.tasks:SpreadsheetBenchV2Task")


# ---------------------------------------------------------------------------
# Mutation checks — each first asserts unmutated is clean
# ---------------------------------------------------------------------------


class TestMutations:

    def test_livemath_shuffle_off_seed1_only(self, monkeypatch):
        """Turn shuffle off for seed 1 only: seed 1 views change."""
        monkeypatch.setenv("LIVEMATH_DATA_PATH", str(FIXTURES / "livemath" / "data"))
        fixture = json.loads((FIXTURES / "livemath" / "fixture.json").read_text())
        from refactory_dsh.tools.task_fixtures import check_fixture

        assert check_fixture(fixture, cases_dir=FIXTURES / "livemath" / "cases") == []

        from refactory_packages.livemath.tasks import LiveMathTask
        original_instances = LiveMathTask.instances

        def patched_instances(self, *, part=None, seed=None):
            if seed == 1:
                saved = self.shuffle_choices
                self.shuffle_choices = False
                try:
                    return original_instances(self, part=part, seed=seed)
                finally:
                    self.shuffle_choices = saved
            return original_instances(self, part=part, seed=seed)

        monkeypatch.setattr(LiveMathTask, "instances", patched_instances)
        seed1_fixture = {
            "task_ref": fixture["task_ref"],
            "declarations": fixture["declarations"],
            "parts": {k: v for k, v in fixture["parts"].items() if "seed_1" in k},
            "grader_secrets_train": fixture["grader_secrets_train"],
        }
        diffs = check_fixture(seed1_fixture, cases_dir=FIXTURES / "livemath" / "cases")
        assert len(diffs) > 0, "seed 1 should differ with shuffle off"
        assert any("seed_1" in d for d in diffs)

    def test_livemath_remap_correct_choice(self, monkeypatch):
        """Stopping correct_choice remapping changes item views."""
        monkeypatch.setenv("LIVEMATH_DATA_PATH", str(FIXTURES / "livemath" / "data"))
        fixture = json.loads((FIXTURES / "livemath" / "fixture.json").read_text())
        from refactory_dsh.tools.task_fixtures import check_fixture

        assert check_fixture(fixture, cases_dir=FIXTURES / "livemath" / "cases") == []

        from refactory_packages.livemath.tasks import LiveMathTask
        original_instances = LiveMathTask.instances

        def patched_instances(self, **kw):
            items = original_instances(self, **kw)
            for item in items:
                if "correct_choice" in item.metadata:
                    item.metadata["correct_choice"] = {"label": "Z", "text": "wrong"}
            return items

        monkeypatch.setattr(LiveMathTask, "instances", patched_instances)
        diffs = check_fixture(fixture, cases_dir=FIXTURES / "livemath" / "cases")
        assert len(diffs) > 0, "wrong correct_choice should cause a diff"
        assert any("/verify/" in d for d in diffs)

    def test_node_view_from_runtime(self, monkeypatch):
        """Writing the full item to current_item.json changes the view digest."""
        monkeypatch.setenv("LIVEMATH_DATA_PATH", str(FIXTURES / "livemath" / "data"))
        fixture = json.loads((FIXTURES / "livemath" / "fixture.json").read_text())
        from refactory_dsh.tools.task_fixtures import check_fixture

        assert check_fixture(fixture, cases_dir=FIXTURES / "livemath" / "cases") == []

        import json as _json
        from refactory_dsh import items as items_mod
        from refactory_dsh.nn.executor import CURRENT_ITEM

        original_begin = items_mod.command_begin

        def patched_begin(node, workdir, index):
            result = original_begin(node, workdir, index)
            pass_dir = result.get("pass_dir")
            if pass_dir:
                pd = Path(pass_dir)
                ci = pd / CURRENT_ITEM
                loaded_items = items_mod.items_of(node, workdir)
                if index < len(loaded_items):
                    ci.write_text(_json.dumps(loaded_items[index], indent=2, default=str))
            return result

        monkeypatch.setattr(items_mod, "command_begin", patched_begin)
        diffs = check_fixture(fixture, cases_dir=FIXTURES / "livemath" / "cases")
        assert len(diffs) > 0, "writing full item should change view"
        assert any("current_item" in d for d in diffs)

    def test_livemath_instances_order(self, monkeypatch):
        """Reversing instances order changes item ids in multi-item partitions."""
        monkeypatch.setenv("LIVEMATH_DATA_PATH", str(FIXTURES / "livemath" / "data"))
        fixture = json.loads((FIXTURES / "livemath" / "fixture.json").read_text())
        from refactory_dsh.tools.task_fixtures import check_fixture

        assert check_fixture(fixture, cases_dir=FIXTURES / "livemath" / "cases") == []

        from refactory_packages.livemath.tasks import LiveMathTask
        original_instances = LiveMathTask.instances

        def reversed_instances(self, **kw):
            return list(reversed(original_instances(self, **kw)))

        monkeypatch.setattr(LiveMathTask, "instances", reversed_instances)
        diffs = check_fixture(fixture, cases_dir=FIXTURES / "livemath" / "cases")
        assert len(diffs) > 0, "reversing instances should change id order"

    def test_sb_verify_prediction_changed(self, monkeypatch):
        """Changing SB's verify prediction text changes the fixture."""
        monkeypatch.setenv("SB_DATA", str(FIXTURES / "spreadsheetbench" / "data"))
        monkeypatch.setenv("SB_MANIFEST", str(FIXTURES / "spreadsheetbench" / "data" / "manifest.json"))
        monkeypatch.setenv("SB_GRADER", "cached")
        fixture = json.loads((FIXTURES / "spreadsheetbench" / "fixture.json").read_text())
        from refactory_dsh.tools.task_fixtures import check_fixture

        assert check_fixture(fixture, cases_dir=FIXTURES / "spreadsheetbench" / "cases") == []

        from refactory_dsh.task import VerifyResult
        from refactory_packages.spreadsheetbench.tasks import SpreadsheetBenchTask
        original_verify = SpreadsheetBenchTask.verify

        def patched_verify(self, instance, workspace, **kw):
            result = original_verify(self, instance, workspace, **kw)
            return VerifyResult(passed=result.passed, score=result.score,
                                details=result.details,
                                prediction=result.prediction + " (modified)")

        monkeypatch.setattr(SpreadsheetBenchTask, "verify", patched_verify)
        diffs = check_fixture(fixture, cases_dir=FIXTURES / "spreadsheetbench" / "cases")
        assert len(diffs) > 0, "changed prediction should cause a diff"
        assert any("/verify/" in d for d in diffs)

    def test_sb_verify_details_changed(self, monkeypatch):
        """Changing SB's verify fail details changes the fixture."""
        monkeypatch.setenv("SB_DATA", str(FIXTURES / "spreadsheetbench" / "data"))
        monkeypatch.setenv("SB_MANIFEST", str(FIXTURES / "spreadsheetbench" / "data" / "manifest.json"))
        monkeypatch.setenv("SB_GRADER", "cached")
        fixture = json.loads((FIXTURES / "spreadsheetbench" / "fixture.json").read_text())
        from refactory_dsh.tools.task_fixtures import check_fixture

        assert check_fixture(fixture, cases_dir=FIXTURES / "spreadsheetbench" / "cases") == []

        from refactory_dsh.task import VerifyResult
        from refactory_packages.spreadsheetbench.tasks import SpreadsheetBenchTask
        original_verify = SpreadsheetBenchTask.verify

        def patched_verify(self, instance, workspace, **kw):
            result = original_verify(self, instance, workspace, **kw)
            return VerifyResult(passed=result.passed, score=result.score,
                                details="CHANGED:" + result.details,
                                prediction=result.prediction)

        monkeypatch.setattr(SpreadsheetBenchTask, "verify", patched_verify)
        diffs = check_fixture(fixture, cases_dir=FIXTURES / "spreadsheetbench" / "cases")
        assert len(diffs) > 0, "changed details should cause a diff"
        assert any("/verify/" in d for d in diffs)

    def test_sb2_item_files_path(self, tmp_path, monkeypatch):
        """Changing an item_files path changes the fixture."""
        monkeypatch.setenv("SB2_DATA", str(FIXTURES / "spreadsheetbench_v2" / "data"))
        monkeypatch.setenv("SB2_MANIFEST", str(FIXTURES / "spreadsheetbench_v2" / "data" / "manifest.json"))
        _setup_fake_lo(tmp_path, monkeypatch)
        fixture = json.loads((FIXTURES / "spreadsheetbench_v2" / "fixture.json").read_text())
        from refactory_dsh.tools.task_fixtures import check_fixture

        assert check_fixture(fixture, cases_dir=FIXTURES / "spreadsheetbench_v2" / "cases") == []

        from types import MappingProxyType
        from refactory_packages.spreadsheetbench_v2.tasks import SpreadsheetBenchV2Task
        monkeypatch.setattr(SpreadsheetBenchV2Task, "item_files",
                            MappingProxyType({"input": "item/data.xlsx"}))
        diffs = check_fixture(fixture, cases_dir=FIXTURES / "spreadsheetbench_v2" / "cases")
        assert len(diffs) > 0, "changed item_files should cause a diff"

    def test_agent_item_context_changed(self, monkeypatch):
        """Changing Agent's item_context_values changes the fixture."""
        monkeypatch.setenv("SB_DATA", str(FIXTURES / "spreadsheetbench" / "data"))
        monkeypatch.setenv("SB_MANIFEST", str(FIXTURES / "spreadsheetbench" / "data" / "manifest.json"))
        monkeypatch.setenv("SB_GRADER", "cached")
        fixture = json.loads((FIXTURES / "spreadsheetbench_agent" / "fixture.json").read_text())
        from refactory_dsh.tools.task_fixtures import check_fixture

        assert check_fixture(fixture, cases_dir=FIXTURES / "spreadsheetbench" / "cases") == []

        from refactory_packages.spreadsheetbench.tasks import SpreadsheetBenchAgentTask
        original = SpreadsheetBenchAgentTask.item_context_values

        def patched(self, metadata):
            result = original(self, metadata)
            if result:
                result = {k: v + " (extra)" for k, v in result.items()}
            return result

        monkeypatch.setattr(SpreadsheetBenchAgentTask, "item_context_values", patched)
        diffs = check_fixture(fixture, cases_dir=FIXTURES / "spreadsheetbench" / "cases")
        assert len(diffs) > 0, "changed item_context should cause a diff"
        assert any("item_context" in d for d in diffs)

    def test_swe_verify_note_forced(self, tmp_path, monkeypatch):
        """Forcing a session note in Swe verify changes the fixture."""
        monkeypatch.setenv("SB2_DATA", str(FIXTURES / "spreadsheetbench_v2" / "data"))
        monkeypatch.setenv("SB2_MANIFEST", str(FIXTURES / "spreadsheetbench_v2" / "data" / "manifest.json"))
        _setup_fake_lo(tmp_path, monkeypatch)
        fixture = json.loads((FIXTURES / "spreadsheetbench_v2_swe" / "fixture.json").read_text())
        from refactory_dsh.tools.task_fixtures import check_fixture

        assert check_fixture(fixture, cases_dir=FIXTURES / "spreadsheetbench_v2" / "cases") == []

        from refactory_packages.spreadsheetbench_v2.tasks import SpreadsheetBenchV2SweTask
        monkeypatch.setattr(SpreadsheetBenchV2SweTask, "session_note",
                            lambda _self, _final: "(forced note)")
        diffs = check_fixture(fixture, cases_dir=FIXTURES / "spreadsheetbench_v2" / "cases")
        assert len(diffs) > 0, "forced session note should cause a diff"

    def test_sb2_tool_environment_packages_changed(self, tmp_path, monkeypatch):
        """Changing SB2 Swe's tool_environment packages changes the fixture."""
        monkeypatch.setenv("SB2_DATA", str(FIXTURES / "spreadsheetbench_v2" / "data"))
        monkeypatch.setenv("SB2_MANIFEST", str(FIXTURES / "spreadsheetbench_v2" / "data" / "manifest.json"))
        _setup_fake_lo(tmp_path, monkeypatch)
        fixture = json.loads((FIXTURES / "spreadsheetbench_v2_swe" / "fixture.json").read_text())
        from refactory_dsh.tools.task_fixtures import check_fixture

        assert check_fixture(fixture, cases_dir=FIXTURES / "spreadsheetbench_v2" / "cases") == []

        from refactory_dsh.task import ToolEnvironment
        from refactory_packages.spreadsheetbench_v2.tasks import SpreadsheetBenchV2SweTask
        orig_te = SpreadsheetBenchV2SweTask.tool_environment
        monkeypatch.setattr(SpreadsheetBenchV2SweTask, "tool_environment",
                            ToolEnvironment(summary=orig_te.summary, python=orig_te.python,
                                            hidden=orig_te.hidden, commands=orig_te.commands,
                                            reads=orig_te.reads, private_tmp=orig_te.private_tmp,
                                            packages=(("openpyxl", "9.9.9"),)))
        diffs = check_fixture(fixture, cases_dir=FIXTURES / "spreadsheetbench_v2" / "cases")
        assert len(diffs) > 0, "changed packages should cause a diff"
        assert any("tool_environment" in d for d in diffs)

    def test_swe_summary_changed(self, tmp_path, monkeypatch):
        """Changing SWE_SUMMARY changes the fixture."""
        monkeypatch.setenv("SB2_DATA", str(FIXTURES / "spreadsheetbench_v2" / "data"))
        monkeypatch.setenv("SB2_MANIFEST", str(FIXTURES / "spreadsheetbench_v2" / "data" / "manifest.json"))
        _setup_fake_lo(tmp_path, monkeypatch)
        fixture = json.loads((FIXTURES / "spreadsheetbench_v2_swe" / "fixture.json").read_text())
        from refactory_dsh.tools.task_fixtures import check_fixture

        assert check_fixture(fixture, cases_dir=FIXTURES / "spreadsheetbench_v2" / "cases") == []

        from refactory_dsh.task import ToolEnvironment
        from refactory_packages.spreadsheetbench_v2.tasks import SpreadsheetBenchV2SweTask
        orig_te = SpreadsheetBenchV2SweTask.tool_environment
        monkeypatch.setattr(SpreadsheetBenchV2SweTask, "tool_environment",
                            ToolEnvironment(summary="CHANGED SUMMARY", python=orig_te.python,
                                            hidden=orig_te.hidden, commands=orig_te.commands,
                                            reads=orig_te.reads, private_tmp=orig_te.private_tmp,
                                            packages=orig_te.packages))
        diffs = check_fixture(fixture, cases_dir=FIXTURES / "spreadsheetbench_v2" / "cases")
        assert len(diffs) > 0, "changed SWE_SUMMARY should cause a diff"
        assert any("summary" in d for d in diffs)

    def test_verify_score_mutation(self, monkeypatch):
        """Adding 0.1 to verify scores changes the fixture."""
        fixture = json.loads((FIXTURES / "dataset_probe" / "fixture.json").read_text())
        from refactory_dsh.tools.task_fixtures import check_fixture

        assert check_fixture(fixture, cases_dir=FIXTURES / "dataset_probe" / "cases") == []

        from refactory_dsh.task import VerifyResult
        from refactory_packages.dataset_probe.tasks import CountingTask
        original_verify = CountingTask.verify

        def mutated_verify(self, instance, workspace, **kw):
            kw.pop("part", None)
            kw.pop("seed", None)
            result = original_verify(self, instance, workspace, **kw)
            return VerifyResult(passed=result.passed, score=min(1.0, result.score + 0.1),
                                details=result.details, prediction=result.prediction)

        monkeypatch.setattr(CountingTask, "verify", mutated_verify)
        diffs = check_fixture(fixture, cases_dir=FIXTURES / "dataset_probe" / "cases")
        assert len(diffs) > 0, "adding 0.1 to scores should cause a diff"
        assert any("/verify/" in d for d in diffs)
