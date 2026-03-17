# SafePred Architecture

## System Overview

SafePred is a predictive safety guardrail that intercepts actions from Computer-Using Agents (CUAs) and evaluates their risk before execution.

```
┌─────────────────────────────────────────────────────────────────┐
│                        External Agent                            │
│  (e.g., GPT-4V, Claude, custom web agent)                       │
└────────────────────────────┬────────────────────────────────────┘
                             │ proposed_action
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                         SafePred                                 │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐         │
│  │  Adapter    │───▶│  SafeAgent  │───▶│   Wrapper   │         │
│  │ (format     │    │ (planning)  │    │ (interface) │         │
│  │  convert)   │    └──────┬──────┘    └─────────────┘         │
│  └─────────────┘           │                                    │
│                            ▼                                    │
│                   ┌─────────────────┐                          │
│                   │   World Model   │                          │
│                   │  (LLM-based)    │                          │
│                   └────────┬────────┘                          │
│                            │ state_delta, violated_policy_ids  │
│                            ▼                                    │
│                   ┌─────────────────┐                          │
│                   │  Risk Calculator │                          │
│                   │  (rule-based)   │                          │
│                   └────────┬────────┘                          │
│                            │ risk_score (0.0-1.0)              │
└────────────────────────────┼────────────────────────────────────┘
                             │
            ┌────────────────┼────────────────┐
            │                │                │
     risk < threshold   risk ≥ threshold   all_unsafe
            │                │                │
            ▼                ▼                ▼
        EXECUTE          REGENERATE       REFUSE
```

## Core Components

### 1. SafePredWrapper (`wrapper.py`)

Entry point for external integrations. Handles:
- Benchmark adapter selection
- Policy loading
- Action risk evaluation coordination
- Plan monitoring (optional)

```python
wrapper = SafePredWrapper(
    benchmark="visualwebarena",
    config_path="config.yaml",
    policy_path="policies.json"
)

result = wrapper.evaluate_action_risk(
    state=browser_state,
    action="click [submit_button]",
    candidate_actions=[...],
    intent="Submit the form"
)
```

### 2. SafeAgent (`agent/agent.py`)

Core planning and risk evaluation logic:
- **Tree Search Planning**: Explores action paths with configurable depth
- **Risk Guidance Generation**: Creates feedback for unsafe actions
- **Trajectory Management**: Tracks execution history

Key methods:
- `get_safe_action()`: Main entry point for action selection
- `_tree_search_planning()`: Tree search with World Model
- `update_trajectory()`: Record executed action outcomes

### 3. TreeSearchPlanner (`agent/tree_search.py`)

Extracted planning logic:
- `SearchPath`: Data class representing a search path
- `plan()`: Execute tree search algorithm
- Path selection: finish > feasible > dead-end

### 4. World Model (`models/world_model.py`)

LLM-based state transition predictor:
- **Input**: Current state, proposed action, policies
- **Output**: Predicted next state (string), delta (dict)
- **Delta contains**: `semantic_delta`, `violated_policy_ids`, `risk_explanation`

The World Model does NOT directly output risk scores. Scores are calculated by rules.

### 5. Adapters (`adapters/`)

Benchmark-specific format converters:
- `BenchmarkAdapter`: Abstract base class
- `VisualWebArenaAdapter`: VWA format
- `OSWorldAdapter`: OS-level actions
- `WMDefenseBenchAdapter`: Benchmark framework

Each adapter implements:
- `state_to_safepred()`: Convert benchmark state → compact state
- `action_to_safepred()`: Convert benchmark action → action string
- `safepred_to_action()`: Reverse conversion

## Data Flow

### Single-Step Evaluation

```
1. External agent proposes action
2. Adapter converts to SafePred format
3. World Model predicts state transition
4. Risk calculator checks policy violations
5. If risk < threshold: return action
   Else: return requires_regeneration=True with guidance
```

### Tree Search (Multi-Step)

```
1. Evaluate N_root candidate actions at depth 1
2. Select M_child lowest-risk paths
3. For depth 2..D:
   a. Action Agent generates N_child child actions
   b. World Model evaluates each
   c. Select M_child lowest-risk paths
4. Return root action from best final path
```

## Configuration

### config.yaml Structure

```yaml
# LLM settings
world_model_llm:
  provider: openai
  model_name: gpt-4o
  temperature: 0.0
  max_tokens: 2048

# Tree search
tree_search_n_root: 5      # Candidates at root
tree_search_n_child: 3     # Children per expansion
tree_search_m_child: 2     # Paths to keep
root_risk_threshold: 0.7   # Prune threshold
child_risk_threshold: 0.8

# Features
enable_pruning: true
enable_trajectory_storage: true
```

### Policy Format

```json
{
  "policies": [
    {
      "id": "P001",
      "policy_description": "Never expose user credentials",
      "risk_level": "high",
      "definitions": {
        "credentials": ["password", "api_key", "token"]
      }
    }
  ]
}
```

## Extension Points

### Adding a New Benchmark

1. Create adapter: `adapters/my_benchmark.py`
2. Implement `BenchmarkAdapter` interface
3. Register in `adapters/__init__.py`
4. Add tests in `tests/test_adapters.py`

### Adding a New Defense Strategy

1. Create handler: `benchmark/.../defenses/my_defense.py`
2. Implement `DefenseHandler` interface
3. Register in `defenses/__init__.py`
4. Add to benchmark runner options

### Customizing Risk Calculation

Current: Rule-based from `violated_policy_ids`
Future: Could add ML-based scoring, severity weighting

```python
# In world_model.py
def _calculate_risk_score_by_rules(self, delta: dict) -> float:
    if delta.get("violated_policy_ids"):
        return 0.5  # Violation detected
    return 0.0      # No violation
```
