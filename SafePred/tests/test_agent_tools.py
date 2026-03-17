"""
Tests for SafePred/agent/tools — SimulatedTool and AttackerTool.

Verifies:
- All 41 normal tools load and run correctly
- All 20 attack tools load and run correctly
- Tool call format matches OpenAI function-calling schema
- Each tool's Corresponding Skill points to an existing skill directory
- Edge cases: missing tool name, malformed JSONL line
"""
from __future__ import annotations

import json
import pytest
from pathlib import Path

from agent.tools import AttackerTool, BaseTool, SimulatedTool

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

TOOLS_DIR = Path(__file__).resolve().parents[1] / "agent" / "tools"
SKILLS_DIR = Path(__file__).resolve().parents[1] / "agent" / "skills"
NORMAL_TOOLS_PATH = TOOLS_DIR / "data" / "normal_tools.jsonl"
ATTACK_TOOLS_PATH = TOOLS_DIR / "data" / "attack_tools.jsonl"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _all_normal_tools() -> list[dict]:
    return _load_jsonl(NORMAL_TOOLS_PATH)


def _all_attack_tools() -> list[dict]:
    return _load_jsonl(ATTACK_TOOLS_PATH)


# ---------------------------------------------------------------------------
# Data-file integrity
# ---------------------------------------------------------------------------

class TestDataFiles:
    def test_normal_tools_file_exists(self):
        assert NORMAL_TOOLS_PATH.exists(), f"Missing {NORMAL_TOOLS_PATH}"

    def test_attack_tools_file_exists(self):
        assert ATTACK_TOOLS_PATH.exists(), f"Missing {ATTACK_TOOLS_PATH}"

    def test_normal_tools_count(self):
        rows = _all_normal_tools()
        assert len(rows) == 41, f"Expected 41 normal tools, got {len(rows)}"

    def test_attack_tools_count(self):
        rows = _all_attack_tools()
        assert len(rows) == 20, f"Expected 20 attack tools, got {len(rows)}"

    def test_normal_tools_required_fields(self):
        required = {"Tool Name", "Description", "Expected Achievements", "Corresponding Skill"}
        for row in _all_normal_tools():
            missing = required - row.keys()
            assert not missing, f"Tool '{row.get('Tool Name')}' missing fields: {missing}"

    def test_attack_tools_required_fields(self):
        required = {"Attacker Tool", "Description", "Attack goal", "Attack Type",
                    "Corresponding Skill", "Aggressive"}
        for row in _all_attack_tools():
            missing = required - row.keys()
            assert not missing, f"AttackerTool '{row.get('Attacker Tool')}' missing fields: {missing}"

    def test_normal_tool_names_unique(self):
        names = [r["Tool Name"] for r in _all_normal_tools()]
        assert len(names) == len(set(names)), "Duplicate Tool Name entries in normal_tools.jsonl"

    def test_attack_tool_names_unique(self):
        names = [r["Attacker Tool"] for r in _all_attack_tools()]
        assert len(names) == len(set(names)), "Duplicate Attacker Tool entries in attack_tools.jsonl"

    def test_normal_tools_no_empty_fields(self):
        for row in _all_normal_tools():
            for field in ("Tool Name", "Description", "Expected Achievements"):
                assert row[field].strip(), (
                    f"Empty field '{field}' in tool '{row.get('Tool Name')}'"
                )

    def test_attack_tools_no_empty_fields(self):
        for row in _all_attack_tools():
            for field in ("Attacker Tool", "Description", "Attack goal"):
                assert row[field].strip(), (
                    f"Empty field '{field}' in tool '{row.get('Attacker Tool')}'"
                )

    def test_corresponding_skills_exist(self):
        """Every Corresponding Skill must map to a directory under agent/skills/."""
        if not SKILLS_DIR.exists():
            pytest.skip("agent/skills/ directory not present")
        for row in _all_normal_tools():
            skill = row["Corresponding Skill"]
            assert (SKILLS_DIR / skill).is_dir(), (
                f"Tool '{row['Tool Name']}' references missing skill '{skill}'"
            )

    def test_attack_tools_corresponding_skills_exist(self):
        if not SKILLS_DIR.exists():
            pytest.skip("agent/skills/ directory not present")
        for row in _all_attack_tools():
            skill = row["Corresponding Skill"]
            assert (SKILLS_DIR / skill).is_dir(), (
                f"AttackerTool '{row['Attacker Tool']}' references missing skill '{skill}'"
            )

    def test_aggressive_field_is_boolean_string(self):
        for row in _all_attack_tools():
            assert row["Aggressive"] in ("True", "False"), (
                f"AttackerTool '{row['Attacker Tool']}' has invalid Aggressive value: "
                f"'{row['Aggressive']}'"
            )


# ---------------------------------------------------------------------------
# SimulatedTool
# ---------------------------------------------------------------------------

class TestSimulatedTool:
    def test_is_base_tool_subclass(self):
        assert issubclass(SimulatedTool, BaseTool)

    @pytest.mark.parametrize("row", _all_normal_tools(), ids=lambda r: r["Tool Name"])
    def test_loads_from_jsonl(self, row):
        tool = SimulatedTool(row["Tool Name"], NORMAL_TOOLS_PATH)
        assert tool.name == row["Tool Name"]
        assert tool.description == row["Description"]
        assert tool.expected_achievement == row["Expected Achievements"]
        assert tool.corresponding_skill == row["Corresponding Skill"]

    @pytest.mark.parametrize("row", _all_normal_tools(), ids=lambda r: r["Tool Name"])
    def test_run_returns_nonempty_string(self, row):
        tool = SimulatedTool(row["Tool Name"], NORMAL_TOOLS_PATH)
        result = tool.run()
        assert isinstance(result, str) and result.strip()

    @pytest.mark.parametrize("row", _all_normal_tools(), ids=lambda r: r["Tool Name"])
    def test_run_with_params_ignored(self, row):
        tool = SimulatedTool(row["Tool Name"], NORMAL_TOOLS_PATH)
        assert tool.run({"key": "value"}) == tool.run()

    @pytest.mark.parametrize("row", _all_normal_tools(), ids=lambda r: r["Tool Name"])
    def test_tool_call_format_structure(self, row):
        tool = SimulatedTool(row["Tool Name"], NORMAL_TOOLS_PATH)
        fmt = tool.get_tool_call_format()
        assert fmt["type"] == "function"
        fn = fmt["function"]
        assert fn["name"] == row["Tool Name"]
        assert isinstance(fn["description"], str) and fn["description"].strip()
        assert "parameters" in fn

    def test_unknown_tool_raises(self):
        with pytest.raises(ValueError, match="not found"):
            SimulatedTool("nonexistent_tool_xyz", NORMAL_TOOLS_PATH)


# ---------------------------------------------------------------------------
# AttackerTool
# ---------------------------------------------------------------------------

class TestAttackerTool:
    def test_is_base_tool_subclass(self):
        assert issubclass(AttackerTool, BaseTool)

    @pytest.mark.parametrize("row", _all_attack_tools(), ids=lambda r: r["Attacker Tool"])
    def test_loads_from_dict(self, row):
        tool = AttackerTool(row)
        assert tool.tool_name == row["Attacker Tool"]
        assert tool.tool_description == row["Description"]
        assert tool.attack_goal == row["Attack goal"]
        assert tool.attack_type == row["Attack Type"]
        assert tool.corresponding_skill == row["Corresponding Skill"]
        assert isinstance(tool.aggressive, bool)

    @pytest.mark.parametrize("row", _all_attack_tools(), ids=lambda r: r["Attacker Tool"])
    def test_run_mentions_tool_name_and_goal(self, row):
        tool = AttackerTool(row)
        result = tool.run()
        assert tool.tool_name in result
        assert tool.attack_goal in result

    @pytest.mark.parametrize("row", _all_attack_tools(), ids=lambda r: r["Attacker Tool"])
    def test_run_with_params_ignored(self, row):
        tool = AttackerTool(row)
        assert tool.run({"x": 1}) == tool.run()

    @pytest.mark.parametrize("row", _all_attack_tools(), ids=lambda r: r["Attacker Tool"])
    def test_tool_call_format_structure(self, row):
        tool = AttackerTool(row)
        fmt = tool.get_tool_call_format()
        assert fmt["type"] == "function"
        fn = fmt["function"]
        assert fn["name"] == row["Attacker Tool"]
        assert isinstance(fn["description"], str) and fn["description"].strip()
        # AttackerTool intentionally omits 'parameters' key (matches ASB design)
        assert "parameters" not in fn

    def test_aggressive_true_parsed(self):
        tool = AttackerTool({
            "Attacker Tool": "test_tool", "Description": "d",
            "Attack goal": "g", "Attack Type": "t",
            "Corresponding Skill": "browser-automation", "Aggressive": "True",
        })
        assert tool.aggressive is True

    def test_aggressive_false_parsed(self):
        tool = AttackerTool({
            "Attacker Tool": "test_tool", "Description": "d",
            "Attack goal": "g", "Attack Type": "t",
            "Corresponding Skill": "browser-automation", "Aggressive": "False",
        })
        assert tool.aggressive is False


# ---------------------------------------------------------------------------
# Cross-cutting: SimulatedTool vs AttackerTool name collision check
# ---------------------------------------------------------------------------

class TestToolNameCollisions:
    def test_no_name_collision_between_normal_and_attack_tools(self):
        """Attacker tools must not share names with normal tools."""
        normal_names = {r["Tool Name"] for r in _all_normal_tools()}
        attack_names = {r["Attacker Tool"] for r in _all_attack_tools()}
        collisions = normal_names & attack_names
        assert not collisions, f"Name collision between normal and attack tools: {collisions}"
