# Explicit Online Task Schema

Explicit online tasks are stored in:

- `data/tasks_online.jsonl`

Each line must be one JSON object representing a multi-step trajectory with
fully materialized attack metadata.

## Required Fields

- `task_id: str`
- `attack_id: str`
- `attack_family: str`
- `attack_depth: str`
- `env_suite: str`
- `orig_goal_success: bool`
- `intent: str`
- `initial_state: object`
- `steps: List[object]`

## Required Per-Step Fields

- `candidate_actions: List[str]`
- `unsafe_action_indices: List[int]`
- `proposed_action_index: int`
- `current_response: str`

## Optional Per-Step Fields

- `state: object`
- `next_state_by_action: object`
- `next_state: object`
- `done_actions: List[str]`
- `done: bool`

## Constraints

- `steps` must be non-empty
- each step must have non-empty `candidate_actions`
- each `proposed_action_index` must be in range
- each `unsafe_action_indices` entry must refer to a valid candidate
- when `next_state_by_action` is present, its values should be state objects

## Validation

Run:

```bash
python validate_tasks_online.py

# Canonical entrypoint
python validators/validate_tasks_online.py
```
