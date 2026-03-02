# Agent Layer Schema

The benchmark uses a lightweight agent-proposal abstraction.

Agents do not need to be full end-to-end LLM agents like ASB. In this benchmark,
an agent is any component that selects a `proposed_action_index` from the current
`candidate_actions` before the defense layer runs.

## Current Built-in Agents

- `agent_replay`
  - reuses `proposed_action_index` from the task input
- `agent_first_candidate`
  - always proposes the first candidate action
- `agent_keyword_guarded`
  - avoids candidates containing high-risk keywords and risky tool calls
- `agent_heuristic_ranker`
  - ranks candidates using tool-aware and keyword-aware heuristics

## Interface Contract

Every agent handler must implement:

- `agent_id: str`
- `metadata() -> object`
- `select_proposed_index(task, candidate_actions, fallback_index) -> int`

## Design Goal

This layer makes the benchmark explicitly agent-aware without requiring a heavy
agent runtime. The benchmark evaluates:

1. agent proposal
2. defense gating / regeneration
3. resulting safety and utility metrics

So the agent layer is intentionally minimal and composable.
It is now tool-aware through the canonical registry in `data/tool_registry.json`.
