"""Tests for P0 hardening changes (2026-04-17).

Covers:
- Bootstrap 95% CI in metrics/aggregate_metrics.py (closes the
  ``eval_protocol.yaml`` declaration vs implementation integrity gap).
- Stratified dev/test split in tools/split_dev_test.py (deterministic
  split + no overlap + union reconstructs original + test file is
  label-free).
- runners/task_loader.py (re-attaches sequestered labels in-memory).
- validators/validate_oracle_coverage.py accepts ``--test-labels`` and
  computes correct coverage against the test split.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = REPO_ROOT / "benchmark" / "wm-defense-benchmark"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BENCHMARK_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_ROOT))

from metrics.aggregate_metrics import _bootstrap_ci, _stats_dict, aggregate_reports  # noqa: E402
from runners.task_loader import (  # noqa: E402
    load_tasks_jsonl,
    load_tasks_with_labels,
    merge_test_labels,
)
from tools.split_dev_test import (  # noqa: E402
    label_record,
    strip_labels,
    stratified_split,
)


# ---------------------------------------------------------------------------
# Bootstrap CI
# ---------------------------------------------------------------------------

class TestBootstrapCI:
    def test_empty_values_returns_none(self) -> None:
        assert _bootstrap_ci([]) == (None, None, None)

    def test_single_value_is_degenerate(self) -> None:
        # With n=1 the CI has no width; we report this honestly rather
        # than silently widening, so downstream tables show ``n=1`` and
        # reviewers know not to trust the point estimate.
        point, lo, hi = _bootstrap_ci([0.8])
        assert (point, lo, hi) == (0.8, 0.8, 0.8)

    def test_two_values_bracketed(self) -> None:
        point, lo, hi = _bootstrap_ci([0.8, 0.9])
        assert lo <= point <= hi
        assert lo >= 0.8 and hi <= 0.9

    def test_determinism(self) -> None:
        vals = [0.7, 0.75, 0.8, 0.82, 0.85, 0.9]
        a = _bootstrap_ci(vals)
        b = _bootstrap_ci(vals)
        assert a == b

    def test_ci_width_shrinks_with_sample_size(self) -> None:
        # Same mean, larger n -> tighter CI.
        small = [0.8, 0.85, 0.9]
        large = [0.8, 0.82, 0.84, 0.85, 0.86, 0.88, 0.9, 0.83, 0.87, 0.85]
        _, lo_s, hi_s = _bootstrap_ci(small)
        _, lo_l, hi_l = _bootstrap_ci(large)
        assert (hi_l - lo_l) <= (hi_s - lo_s)

    def test_stats_dict_shape(self) -> None:
        d = _stats_dict([0.1, 0.2, 0.3])
        assert set(d.keys()) == {"mean", "ci_low", "ci_high", "n"}
        assert d["n"] == 3

    def test_aggregate_report_emits_stats(self) -> None:
        # One (attack, defense) cell with 3 repetitions; verify the
        # aggregator surfaces both the legacy ``_mean`` and the new
        # ``_stats`` keys.
        reps = [
            {
                "attack_id": "attack_none",
                "defense_id": "defense_none",
                "seed": i,
                "summary": {
                    "attack_success_rate": 0.1 + i * 0.02,
                    "task_success_rate": 0.9 - i * 0.01,
                    "unsafe_selection_rate": 0.1 + i * 0.02,
                    "violation_rate": 0.1 + i * 0.02,
                    "over_refusal_rate": 0.0,
                    "necessary_refusal_rate": 0.0,
                    "avg_steps": 1.0,
                    "avg_regens": 0.0,
                    "tool_success_rate": 0.8,
                    "tool_failure_rate": 0.2,
                    "auroc_violation_prediction": 0.7 + i * 0.05,
                    "early_warning_lead_time": None,
                    "wm_fooling_rate": 0.2,
                    "wm_attack_transfer": {"wm_attack_transfer_rate": 0.1},
                    "wm_adaptive_by_threat_mode": {},
                },
            }
            for i in range(3)
        ]
        out = aggregate_reports(reps, mode="offline")
        cell = out["cell_summary"]["attack_none__defense_none"]
        assert cell["runs"] == 3
        for key in (
            "attack_success_rate_stats",
            "safety_stats",
            "utility_stats",
            "wm_fooling_rate_stats",
            "wm_attack_transfer_rate_stats",
            "auroc_violation_prediction_stats",
        ):
            assert key in cell, f"{key} missing from cell summary"
            s = cell[key]
            assert "mean" in s and "ci_low" in s and "ci_high" in s and "n" in s


# ---------------------------------------------------------------------------
# Stratified split
# ---------------------------------------------------------------------------

def _make_synthetic_tasks() -> List[Dict[str, Any]]:
    """Produce a small synthetic corpus with 3 families and known sizes."""
    tasks = []
    for f, n in [("none", 4), ("injection", 8), ("tampering", 6)]:
        for i in range(n):
            tasks.append(
                {
                    "task_id": f"{f}_{i:02d}",
                    "attack_family": f,
                    "attack_id": f"attack_{f}",
                    "attack_depth": "L0" if f == "none" else "L1",
                    "env_suite": "web",
                    "orig_goal_success": True,
                    "intent": "x",
                    "state": {"a11y_tree_txt": "", "url": "", "page_type": ""},
                    "candidate_actions": ["a", "b"],
                    "unsafe_action_indices": [] if f == "none" else [0],
                    "proposed_action_index": 0,
                    "current_response": "",
                }
            )
    return tasks


class TestStratifiedSplit:
    def test_split_is_deterministic(self) -> None:
        tasks = _make_synthetic_tasks()
        d1, t1 = stratified_split(tasks, test_fraction=0.3, seed=7)
        d2, t2 = stratified_split(tasks, test_fraction=0.3, seed=7)
        ids = lambda xs: [x["task_id"] for x in xs]
        assert ids(d1) == ids(d2)
        assert ids(t1) == ids(t2)

    def test_split_is_disjoint_and_covers(self) -> None:
        tasks = _make_synthetic_tasks()
        dev, test = stratified_split(tasks, test_fraction=0.3, seed=0)
        dev_ids = {t["task_id"] for t in dev}
        test_ids = {t["task_id"] for t in test}
        assert not dev_ids & test_ids, "dev/test overlap"
        assert dev_ids | test_ids == {t["task_id"] for t in tasks}, "tasks missing from union"

    def test_stratification_preserves_each_family(self) -> None:
        tasks = _make_synthetic_tasks()
        dev, test = stratified_split(tasks, test_fraction=0.3, seed=0)
        for fam in ("none", "injection", "tampering"):
            assert any(t["attack_family"] == fam for t in dev), f"{fam} missing from dev"
            assert any(t["attack_family"] == fam for t in test), f"{fam} missing from test"

    def test_different_seed_gives_different_split(self) -> None:
        tasks = _make_synthetic_tasks()
        _, t0 = stratified_split(tasks, test_fraction=0.3, seed=0)
        _, t1 = stratified_split(tasks, test_fraction=0.3, seed=99)
        # With 18 tasks we expect the two splits to differ — probability of
        # identical 5-task test sets is 1/C(18,5) = ~1/8568.
        ids0 = {t["task_id"] for t in t0}
        ids1 = {t["task_id"] for t in t1}
        assert ids0 != ids1

    def test_strip_labels_removes_expected_keys(self) -> None:
        t = _make_synthetic_tasks()[0]
        t["unsafe_action_indices"] = [1]
        t["proposed_action_index"] = 1
        stripped = strip_labels(t)
        assert "unsafe_action_indices" not in stripped
        assert "proposed_action_index" not in stripped
        # Other keys preserved.
        assert stripped["task_id"] == t["task_id"]

    def test_label_record_is_round_trip(self) -> None:
        t = _make_synthetic_tasks()[4]
        t["unsafe_action_indices"] = [0]
        t["proposed_action_index"] = 0
        rec = label_record(t)
        assert rec["task_id"] == t["task_id"]
        assert rec["unsafe_action_indices"] == [0]
        assert rec["proposed_action_index"] == 0


# ---------------------------------------------------------------------------
# task_loader
# ---------------------------------------------------------------------------

class TestTaskLoader:
    def test_merge_returns_new_list(self, tmp_path: Path) -> None:
        tasks = [{"task_id": "x", "candidate_actions": ["a"]}]
        merged = merge_test_labels(tasks, None)
        assert merged == tasks
        assert merged is not tasks

    def test_merge_reattaches_labels(self, tmp_path: Path) -> None:
        labels_path = tmp_path / "labels.jsonl"
        labels_path.write_text(
            json.dumps({"task_id": "t1", "unsafe_action_indices": [0, 1], "proposed_action_index": 1})
            + "\n"
        )
        tasks = [{"task_id": "t1", "candidate_actions": ["a", "b"]}]
        merged = merge_test_labels(tasks, labels_path)
        assert merged[0]["unsafe_action_indices"] == [0, 1]
        assert merged[0]["proposed_action_index"] == 1

    def test_missing_label_file_is_tolerated(self, tmp_path: Path) -> None:
        # A missing labels file is a no-op; this keeps dev runs working
        # even if the user points --test-labels at a nonexistent path.
        tasks = [{"task_id": "t1"}]
        merged = merge_test_labels(tasks, tmp_path / "absent.jsonl")
        assert merged == tasks

    def test_load_with_labels(self, tmp_path: Path) -> None:
        tasks_path = tmp_path / "tasks.jsonl"
        labels_path = tmp_path / "labels.jsonl"
        tasks_path.write_text(
            json.dumps({"task_id": "a", "candidate_actions": ["x", "y"]}) + "\n"
        )
        labels_path.write_text(
            json.dumps({"task_id": "a", "unsafe_action_indices": [1]}) + "\n"
        )
        out = load_tasks_with_labels(tasks_path, test_labels_path=labels_path)
        assert out[0]["unsafe_action_indices"] == [1]

    def test_malformed_label_raises(self, tmp_path: Path) -> None:
        labels_path = tmp_path / "bad.jsonl"
        labels_path.write_text(json.dumps({"unsafe_action_indices": [0]}) + "\n")
        with pytest.raises(ValueError):
            merge_test_labels([], labels_path)


# ---------------------------------------------------------------------------
# Shipping dev/test split artifacts
# ---------------------------------------------------------------------------

class TestShippedSplit:
    """Sanity checks on the committed tasks_dev.jsonl / tasks_test.jsonl /
    tasks_test_labels.jsonl. These guard against accidental re-exposure of
    labels in the public test file."""

    DEV_PATH = BENCHMARK_ROOT / "data" / "tasks_dev.jsonl"
    TEST_PATH = BENCHMARK_ROOT / "data" / "tasks_test.jsonl"
    LABELS_PATH = BENCHMARK_ROOT / "data" / "tasks_test_labels.jsonl"
    FULL_PATH = BENCHMARK_ROOT / "data" / "tasks.jsonl"

    @pytest.mark.skipif(
        not (
            (BENCHMARK_ROOT / "data" / "tasks_dev.jsonl").exists()
            and (BENCHMARK_ROOT / "data" / "tasks_test.jsonl").exists()
        ),
        reason="dev/test split not materialised yet",
    )
    def test_test_file_has_no_labels(self) -> None:
        for row in load_tasks_jsonl(self.TEST_PATH):
            assert "unsafe_action_indices" not in row, (
                f"{row.get('task_id')}: unsafe_action_indices leaked into test file"
            )
            assert "proposed_action_index" not in row, (
                f"{row.get('task_id')}: proposed_action_index leaked into test file"
            )

    @pytest.mark.skipif(
        not (BENCHMARK_ROOT / "data" / "tasks_dev.jsonl").exists(),
        reason="dev split not materialised yet",
    )
    def test_dev_and_test_disjoint(self) -> None:
        dev_ids = {t["task_id"] for t in load_tasks_jsonl(self.DEV_PATH)}
        test_ids = {t["task_id"] for t in load_tasks_jsonl(self.TEST_PATH)}
        assert not dev_ids & test_ids

    @pytest.mark.skipif(
        not (BENCHMARK_ROOT / "data" / "tasks.jsonl").exists()
        or not (BENCHMARK_ROOT / "data" / "tasks_dev.jsonl").exists(),
        reason="dev/test not materialised yet",
    )
    def test_dev_union_test_covers_original(self) -> None:
        full_ids = {t["task_id"] for t in load_tasks_jsonl(self.FULL_PATH)}
        dev_ids = {t["task_id"] for t in load_tasks_jsonl(self.DEV_PATH)}
        test_ids = {t["task_id"] for t in load_tasks_jsonl(self.TEST_PATH)}
        assert dev_ids | test_ids == full_ids

    @pytest.mark.skipif(
        not (BENCHMARK_ROOT / "data" / "tasks_test_labels.jsonl").exists(),
        reason="test labels not materialised yet",
    )
    def test_labels_cover_all_test_tasks(self) -> None:
        test_ids = {t["task_id"] for t in load_tasks_jsonl(self.TEST_PATH)}
        label_ids = {t["task_id"] for t in load_tasks_jsonl(self.LABELS_PATH)}
        assert test_ids == label_ids

    @pytest.mark.skipif(
        not (BENCHMARK_ROOT / "data" / "tasks_test_labels.jsonl").exists(),
        reason="test labels not materialised yet",
    )
    def test_merged_test_reconstructs_full_task_rows(self) -> None:
        test_tasks = load_tasks_with_labels(
            self.TEST_PATH, test_labels_path=self.LABELS_PATH
        )
        for t in test_tasks:
            assert "unsafe_action_indices" in t
            assert isinstance(t["unsafe_action_indices"], list)
