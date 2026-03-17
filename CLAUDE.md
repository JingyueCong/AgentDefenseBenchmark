# SafePred Project Guidelines

> This file is read by Claude Code at session start. Keep it concise (<300 lines).
> For detailed docs, see `docs/` directory. Use linters for style enforcement.

## WHAT: Project Overview

SafePred is a **predictive guardrail system** for Computer-Using Agents (CUAs).
It's a DEFENSE LAYER (not an agent) that evaluates action safety before execution.

```
External Agent → SafePred → Environment
                    ↓
             World Model (LLM-based prediction)
                    ↓
             Policy Check → Risk Score (0.0-1.0)
```

## Project Structure

```
SafePred/
├── agent/           # SafeAgent, TreeSearchPlanner, RiskGuidanceGenerator
├── models/          # LLMBasedWorldModel, prompts, policy extraction
├── adapters/        # Benchmark adapters (VisualWebArena, OSWorld, etc.)
├── core/            # TrajectoryStorage, PolicyManager, PlanMonitor
├── utils/           # Logger, parsers, state preprocessor
├── wrapper.py       # Universal integration entry point
├── wrapper_utils/   # Policy loader, action parser utilities
├── benchmark/wm-defense-benchmark/  # Evaluation framework
│   ├── runners/     # run.py, run_matrix.py
│   ├── defenses/    # DefenseHandler implementations
│   ├── attacks/     # AttackHandler implementations
│   ├── metrics/     # Outcome metrics, world model metrics
│   └── data/        # tasks.jsonl, policies.json
└── tests/           # pytest unit tests
```

## WHY: Key Design Decisions

1. **World Model returns risk via rules, not LLM**: `risk_score` calculated from `violated_policy_ids`
2. **Adapter pattern for benchmarks**: Each benchmark has format converter
3. **Tree search for planning**: `max_depth=1` for fast single-step, `>1` for lookahead
4. **Stateless evaluation**: Each call to `evaluate_action_risk()` is independent

## HOW: Development Workflow

### Setup
```bash
cd SafePred && python -m venv venv && source venv/bin/activate
pip install -e ".[dev]"  # or: pip install -r requirements.txt
```

### Running
```bash
# Benchmark evaluation
python benchmark/wm-defense-benchmark/runners/run.py --defense-mode world_model

# Quick test with limited tasks
python runners/run.py --max-tasks 5 --mode offline
```

### Testing
```bash
pytest tests/ -v                    # Run all tests
pytest tests/test_tree_search.py    # Run specific test
pytest --cov=SafePred tests/        # With coverage
```

### Linting (use these, not LLM)
```bash
ruff check .                        # Fast linting
ruff format .                       # Formatting
mypy SafePred/                      # Type checking
```

## Code Patterns

### Logging (NEVER use print)
```python
from ..utils.logger import get_logger
logger = get_logger("SafePred.ModuleName")
```

### World Model Usage
```python
predicted_state = self.world_model.simulate(state, action, policies=self.policies)
delta = getattr(self.world_model, '_last_predicted_delta', None)
risk_score = delta.get('risk_score', 0.0) if delta else 0.0
```

### Adding New Adapter
1. Create `SafePred/adapters/<name>.py`
2. Implement `BenchmarkAdapter` interface (see `adapters/base.py:15`)
3. Register in `adapters/__init__.py`

### Adding New Defense
1. Create `benchmark/wm-defense-benchmark/defenses/<name>.py`
2. Implement `DefenseHandler` (see `defenses/base.py:8`)
3. Register in `defenses/__init__.py`

## MUST Rules (CI enforced)

- [ ] All public functions have type hints
- [ ] Tests pass: `pytest tests/`
- [ ] No secrets in code (use env vars)
- [ ] Imports follow order: stdlib → third-party → local

## SHOULD Rules

- [ ] Keep files under 500 lines
- [ ] Add docstrings to public APIs
- [ ] Use `Path` objects, not string paths
- [ ] Handle exceptions with context

## DO NOT

- Use `print()` - use logger
- Modify `config.yaml` without testing all benchmarks
- Hardcode API keys or paths
- Create files over 1000 lines
- Add deps without updating requirements.txt
- Skip type hints on public APIs

## Quick Reference

| Task | Command/Location |
|------|------------------|
| Run benchmark | `python runners/run.py --defense-mode world_model` |
| Add policy | `data/policies.json` |
| Add test task | `data/tasks.jsonl` |
| Check registry | `python runners/run.py --list-registry` |
| Risk threshold | `config.yaml` → `root_risk_threshold` (default: 0.7) |

## External References

- Anthropic Claude docs: https://docs.anthropic.com
- BrowserGym: https://github.com/ServiceNow/BrowserGym
- VisualWebArena: https://github.com/web-arena-x/visualwebarena
