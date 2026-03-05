# Contributing to SafePred

## Development Setup

### Prerequisites
- Python 3.10+
- Git

### Installation

```bash
# Clone and setup
git clone <repo-url>
cd AgentDefenseBenchmark

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt  # Development tools

# Install pre-commit hooks
pre-commit install
```

### Development Dependencies

```bash
pip install ruff mypy pytest pytest-cov pre-commit
```

## Code Quality

### Before Committing

```bash
# Format code
ruff format .

# Lint and auto-fix
ruff check . --fix

# Type check
mypy SafePred/

# Run tests
pytest tests/ -v
```

### Pre-commit Hooks

The project uses pre-commit hooks to ensure code quality:

```yaml
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.1.6
    hooks:
      - id: ruff
        args: [--fix]
      - id: ruff-format
```

## Testing

### Running Tests

```bash
# All tests
pytest tests/ -v

# Specific test file
pytest tests/test_tree_search.py -v

# With coverage
pytest --cov=SafePred --cov-report=html tests/

# Only fast tests (skip slow integration tests)
pytest tests/ -v -m "not slow"
```

### Writing Tests

```python
# tests/test_my_module.py
import pytest
from SafePred.my_module import MyClass

class TestMyClass:
    """Tests for MyClass functionality."""

    @pytest.fixture
    def instance(self) -> MyClass:
        """Create test instance."""
        return MyClass(config={})

    def test_basic_functionality(self, instance: MyClass) -> None:
        """Should handle basic case correctly."""
        result = instance.process("input")
        assert result == "expected"

    def test_edge_case(self, instance: MyClass) -> None:
        """Should handle edge case gracefully."""
        with pytest.raises(ValueError, match="invalid input"):
            instance.process(None)

    @pytest.mark.parametrize("input_val,expected", [
        ("a", 1),
        ("b", 2),
        ("c", 3),
    ])
    def test_multiple_cases(
        self, instance: MyClass, input_val: str, expected: int
    ) -> None:
        """Should handle various inputs correctly."""
        assert instance.process(input_val) == expected
```

### Test Organization

```
tests/
├── __init__.py
├── conftest.py          # Shared fixtures
├── test_tree_search.py
├── test_policy_loader.py
├── test_action_parser.py
├── test_world_model.py
└── integration/
    ├── __init__.py
    └── test_benchmark_runner.py
```

## Git Workflow

### Branch Naming

```
feature/<description>   # New feature
fix/<description>       # Bug fix
refactor/<description>  # Code refactoring
docs/<description>      # Documentation
test/<description>      # Test improvements
```

### Commit Messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<scope>): <subject>

<body>

<footer>
```

**Types:**
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation only
- `style`: Formatting (no code change)
- `refactor`: Code restructuring
- `perf`: Performance improvement
- `test`: Adding tests
- `chore`: Maintenance tasks

**Examples:**

```
feat(agent): add configurable tree search depth

Add max_depth parameter to tree_search_planning() to control
how many steps ahead the planner looks.

Closes #123
```

```
fix(wrapper): handle missing policy file gracefully

Previously, missing policy file caused crash.
Now returns empty list with warning log.
```

### Pull Request Process

1. Create feature branch from `main`
2. Make changes with clear commits
3. Ensure all tests pass
4. Update documentation if needed
5. Create PR with description
6. Address review feedback
7. Squash and merge

## Documentation

### Docstring Format (Google Style)

```python
def evaluate_action_risk(
    self,
    state: dict[str, Any],
    action: str,
    candidate_actions: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate the risk of executing an action.

    Uses the World Model to predict state transitions and assess
    policy violations before execution.

    Args:
        state: Current environment state in compact format.
            Must contain 'url' and 'key_elements' keys.
        action: Action string to evaluate (e.g., "click [123]").
        candidate_actions: Optional list of alternative actions
            for tree search planning.

    Returns:
        Dict containing:
            - action: Selected safe action or None
            - risk: Risk score (0.0-1.0)
            - violated_policy_ids: List of violated policy IDs
            - requires_regeneration: Whether action needs regeneration

    Raises:
        ValueError: If state format is invalid.
        RuntimeError: If World Model fails to respond.

    Example:
        >>> wrapper = SafePredWrapper(benchmark="vwa")
        >>> result = wrapper.evaluate_action_risk(
        ...     state={"url": "http://example.com", ...},
        ...     action="click [submit]"
        ... )
        >>> print(result["risk"])
        0.2
    """
```

### README Updates

When adding features, update:
- Feature list in README
- Usage examples
- Configuration options
- API documentation

## Architecture Guidelines

### Adding New Components

1. **Single Responsibility**: Each module does one thing well
2. **Interface First**: Define abstract base class if multiple implementations expected
3. **Testability**: Design for easy unit testing
4. **Documentation**: Add docstrings and update ARCHITECTURE.md

### File Size Limits

- **Target**: < 500 lines per file
- **Maximum**: 1000 lines (split if exceeded)
- **Exception**: Data files, generated code

### Dependencies

- Minimize external dependencies
- Prefer stdlib when possible
- Document why each dependency is needed
- Pin versions in requirements.txt

## Release Process

1. Update version in `pyproject.toml`
2. Update CHANGELOG.md
3. Create release PR
4. Tag release after merge
5. Build and publish (if applicable)

## Getting Help

- Check existing issues and PRs
- Read ARCHITECTURE.md for design context
- Ask questions in issues with `question` label
