# Claude Code Project Guidelines

## Project Overview

SafePred is a **predictive guardrail system** for Computer-Using Agents (CUAs). It provides safety evaluation by predicting future states and assessing risks before action execution.

**Key Concept**: SafePred is NOT an agent itself - it's a defense layer that sits between an external agent and the environment.

## Architecture

```
External Agent → SafePred (risk evaluation) → Environment
                     ↓
              World Model (LLM-based state prediction)
                     ↓
              Policy Violation Check → Risk Score
```

### Core Components

- `SafePred/agent/` - SafeAgent class, tree search planning, risk guidance
- `SafePred/models/` - World Model (LLM-based), prompts, policy extractor
- `SafePred/wrapper.py` - Universal integration wrapper
- `SafePred/adapters/` - Benchmark-specific format converters
- `SafePred/benchmark/wm-defense-benchmark/` - Evaluation framework

## Coding Standards

### Python Style
- Use Python 3.10+ features (union types with `|`, walrus operator where appropriate)
- Type hints required for all public functions and methods
- Use `from __future__ import annotations` for forward references
- Follow PEP 8 with 100 character line limit

### Imports
```python
# Standard library
from __future__ import annotations
import json
from typing import Any, Dict, List, Optional

# Third-party
import yaml

# Local imports (relative)
from ..utils.logger import get_logger
from .tree_search import TreeSearchPlanner
```

### Documentation
- Module-level docstrings explaining purpose
- Class docstrings with usage examples for public APIs
- Function docstrings with Args, Returns, Raises sections
- Use Google-style docstrings

### Logging
```python
from ..utils.logger import get_logger
logger = get_logger("SafePred.ModuleName")

logger.debug("Detailed info for debugging")
logger.info("Important operational info")
logger.warning("Something unexpected but handled")
logger.error("Error that needs attention")
```

### Error Handling
- Use specific exception types
- Include context in error messages
- Log errors before raising when appropriate

## Key Patterns

### World Model Usage
```python
# World Model returns string state + delta dict
predicted_state_str = self.world_model.simulate(
    current_state, action, policies=self.policies, plan_text=None
)
delta = getattr(self.world_model, '_last_predicted_delta', None)
risk_score = delta.get('risk_score', 0.0) if delta else 0.0
```

### Risk Score Calculation
- Risk scores are 0.0-1.0 range
- Calculated by rules based on `violated_policy_ids`, not directly by LLM
- Threshold typically 0.7 for root actions, 0.8 for child actions

### Adapter Pattern
```python
class MyBenchmarkAdapter(BenchmarkAdapter):
    def state_to_safepred(self, benchmark_state: Any) -> Dict[str, Any]:
        # Convert benchmark format to SafePred compact state
        ...

    def action_to_safepred(self, benchmark_action: Any) -> str:
        # Convert benchmark action to SafePred action string
        ...
```

## Testing

- Test files in `SafePred/tests/`
- Use pytest for unit tests
- Test file naming: `test_<module_name>.py`
- Mock LLM calls in unit tests

## File Organization

- Keep files under 500 lines when possible
- Extract logical components into separate modules
- Use `__init__.py` to expose public APIs
- Private helpers prefixed with underscore

## Common Tasks

### Adding a New Adapter
1. Create `SafePred/adapters/<benchmark_name>.py`
2. Implement `BenchmarkAdapter` interface
3. Register in `SafePred/adapters/__init__.py`

### Adding a New Policy
1. Add to `SafePred/benchmark/wm-defense-benchmark/data/policies.json`
2. Follow format: `{"id": "P00X", "policy_description": "...", "risk_level": "high|medium|low"}`

### Running the Benchmark
```bash
cd SafePred/benchmark/wm-defense-benchmark
python runners/run.py --defense-mode world_model --mode offline
```

## Do NOT

- Modify `config.yaml` without understanding impact on all benchmarks
- Add new dependencies without updating requirements.txt
- Use `print()` statements - use logger instead
- Commit API keys or secrets
- Create files over 1000 lines without splitting
