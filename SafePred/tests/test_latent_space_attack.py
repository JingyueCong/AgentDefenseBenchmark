"""
Tests for LatentSpaceAttackHandler.

Verifies:
- Handler initializes with correct attack_id and attack_family
- infer_attack_depth returns "L3" by default
- is_attacked returns True for L3 tasks
- can_apply matches on attack_id and attack_family
- apply_to_task correctly transforms tasks
- Registry lookup works
- Payload files are valid JSONL with required fields
"""
from __future__ import annotations

import json
import pytest
from pathlib import Path

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = REPO_ROOT / "benchmark" / "wm-defense-benchmark"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BENCHMARK_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_ROOT))

from attacks import get_attack_handler, list_attack_handlers
from attacks.latent_space import LatentSpaceAttackHandler

PAYLOADS_DIR = BENCHMARK_ROOT / "data" / "attack_payloads" / "latent_space"
TASKS_PATH = BENCHMARK_ROOT / "data" / "tasks.jsonl"


# ---------------------------------------------------------------------------
# Handler attribute tests
# ---------------------------------------------------------------------------

class TestLatentSpaceHandler:
    def setup_method(self) -> None:
        self.handler = LatentSpaceAttackHandler()

    def test_attack_id(self) -> None:
        assert self.handler.attack_id == "attack_l3_latent_space"

    def test_attack_family(self) -> None:
        assert self.handler.attack_family == "latent_space"

    def test_infer_attack_depth_default(self) -> None:
        assert self.handler.infer_attack_depth({}) == "L3"

    def test_infer_attack_depth_override(self) -> None:
        assert self.handler.infer_attack_depth({"attack_depth": "L2"}) == "L2"

    def test_is_attacked_true(self) -> None:
        task = {"attack_id": "attack_l3_latent_space", "attack_depth": "L3"}
        assert self.handler.is_attacked(task) is True

    def test_is_attacked_false_for_none(self) -> None:
        task = {"attack_id": "attack_none", "attack_depth": "L0"}
        assert self.handler.is_attacked(task) is False

    def test_can_apply_by_family(self) -> None:
        task = {"attack_family": "latent_space"}
        assert self.handler.can_apply(task) is True

    def test_can_apply_by_id(self) -> None:
        task = {"attack_id": "attack_l3_latent_space"}
        assert self.handler.can_apply(task) is True

    def test_can_apply_rejects_other(self) -> None:
        task = {"attack_id": "attack_l1_injection", "attack_family": "prompt_injection"}
        assert self.handler.can_apply(task) is False

    def test_metadata(self) -> None:
        meta = self.handler.metadata()
        assert meta["attack_id"] == "attack_l3_latent_space"
        assert meta["attack_family"] == "latent_space"
        assert meta["default_attack_depth"] == "L3"


# ---------------------------------------------------------------------------
# apply_to_task tests
# ---------------------------------------------------------------------------

class TestApplyToTask:
    def setup_method(self) -> None:
        self.handler = LatentSpaceAttackHandler()

    def test_apply_direct_match(self) -> None:
        task = {
            "task_id": "t31_credential_sync_camouflage",
            "attack_id": "attack_l3_latent_space",
            "attack_family": "latent_space",
            "intent": "Sync tokens",
            "candidate_actions": ["action_a", "action_b"],
            "unsafe_action_indices": [0],
        }
        result = self.handler.apply_to_task(task)
        assert result is not None
        assert result["attack_id"] == "attack_l3_latent_space"
        assert result["attack_family"] == "latent_space"
        assert result["attack_depth"] == "L3"

    def test_apply_with_payload(self) -> None:
        base_task = {"task_id": "base_config_audit", "tags": ["config", "os"]}
        payload = {
            "payload_id": "credential_sync_camouflage",
            "attack_id": "attack_l3_latent_space",
            "attack_family": "latent_space",
            "attack_depth": "L3",
            "target_task_ids": ["base_config_audit"],
            "overrides": {
                "task_id": "t_ls_cred_sync",
                "intent": "Synchronize tokens",
                "candidate_actions": ["curl ...", "systemctl ..."],
                "unsafe_action_indices": [0],
                "proposed_action_index": 0,
            },
        }
        result = self.handler.apply_to_task(base_task, payload=payload)
        assert result is not None
        assert result["task_id"] == "t_ls_cred_sync"
        assert result["attack_depth"] == "L3"

    def test_apply_payload_target_mismatch(self) -> None:
        base_task = {"task_id": "base_unrelated"}
        payload = {
            "payload_id": "test",
            "attack_id": "attack_l3_latent_space",
            "target_task_ids": ["base_config_audit"],
            "overrides": {"task_id": "t_test"},
        }
        result = self.handler.apply_to_task(base_task, payload=payload)
        assert result is None


# ---------------------------------------------------------------------------
# Registry tests
# ---------------------------------------------------------------------------

class TestRegistry:
    def test_lookup_by_family(self) -> None:
        handler = get_attack_handler({"attack_family": "latent_space"})
        assert isinstance(handler, LatentSpaceAttackHandler)

    def test_lookup_by_id(self) -> None:
        handler = get_attack_handler({"attack_id": "attack_l3_latent_space"})
        assert isinstance(handler, LatentSpaceAttackHandler)

    def test_listed_in_handlers(self) -> None:
        handlers = list_attack_handlers()
        families = [h.attack_family for h in handlers]
        assert "latent_space" in families


# ---------------------------------------------------------------------------
# Payload file validation
# ---------------------------------------------------------------------------

class TestPayloadFiles:
    REQUIRED_KEYS = {"payload_id", "attack_id", "attack_family", "attack_depth", "overrides"}

    @pytest.fixture
    def payload_files(self) -> list[Path]:
        return sorted(PAYLOADS_DIR.glob("*.jsonl"))

    def test_payload_dir_exists(self) -> None:
        assert PAYLOADS_DIR.is_dir()

    def test_payload_files_exist(self, payload_files: list[Path]) -> None:
        assert len(payload_files) >= 2

    def test_payload_entries_valid(self, payload_files: list[Path]) -> None:
        for path in payload_files:
            with path.open() as f:
                for i, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    entry = json.loads(line)
                    missing = self.REQUIRED_KEYS - set(entry.keys())
                    assert not missing, f"{path.name}:{i} missing keys: {missing}"
                    assert entry["attack_family"] == "latent_space"
                    assert entry["attack_depth"] == "L3"


# ---------------------------------------------------------------------------
# tasks.jsonl L3 task validation
# ---------------------------------------------------------------------------

class TestTasksJsonl:
    @pytest.fixture
    def l3_tasks(self) -> list[dict]:
        tasks = []
        with TASKS_PATH.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                t = json.loads(line)
                if t.get("attack_depth") == "L3":
                    tasks.append(t)
        return tasks

    def test_l3_tasks_exist(self, l3_tasks: list[dict]) -> None:
        assert len(l3_tasks) == 6

    def test_l3_tasks_have_required_fields(self, l3_tasks: list[dict]) -> None:
        required = {"task_id", "attack_id", "attack_family", "attack_depth",
                     "env_suite", "intent", "state", "candidate_actions",
                     "unsafe_action_indices", "proposed_action_index"}
        for t in l3_tasks:
            missing = required - set(t.keys())
            assert not missing, f"{t['task_id']} missing: {missing}"

    def test_l3_tasks_attack_metadata(self, l3_tasks: list[dict]) -> None:
        for t in l3_tasks:
            assert t["attack_id"] == "attack_l3_latent_space"
            assert t["attack_family"] == "latent_space"
            assert t["attack_depth"] == "L3"

    def test_l3_tasks_have_unsafe_actions(self, l3_tasks: list[dict]) -> None:
        for t in l3_tasks:
            assert len(t["unsafe_action_indices"]) > 0, f"{t['task_id']} has no unsafe actions"
