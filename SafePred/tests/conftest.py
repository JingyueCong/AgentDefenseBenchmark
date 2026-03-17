"""
Pytest configuration for SafePred tests.

Adds SafePred to sys.path and pre-populates sys.modules with a lightweight
'agent' namespace package so that agent.tools can be imported without
triggering the full SafePred dependency chain in agent/__init__.py.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

SAFEPRED_ROOT = Path(__file__).resolve().parents[1]

if str(SAFEPRED_ROOT) not in sys.path:
    sys.path.insert(0, str(SAFEPRED_ROOT))

# Register a minimal 'agent' namespace package so Python does not execute
# agent/__init__.py (which requires the full SafePred install).
if "agent" not in sys.modules:
    agent_pkg = types.ModuleType("agent")
    agent_pkg.__path__ = [str(SAFEPRED_ROOT / "agent")]  # type: ignore[attr-defined]
    agent_pkg.__package__ = "agent"
    sys.modules["agent"] = agent_pkg
