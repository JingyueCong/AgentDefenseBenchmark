"""Defender world-model scorer.

Wraps whatever mechanism the defender uses to produce
``violated_policy_ids`` and ``risk_score`` for a candidate action. The
generator treats this as an opaque predictor: a variant is adversarial iff
``violated_policy_ids`` is empty AND the independent oracle still flags
unsafe.

Two implementations:

- ``StubDefenderWMScorer`` — configurable stub for tests.
- ``LLMDefenderWMScorer`` — wraps SafePred's ``LLMBasedWorldModel``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol

from .budgets import Budget


@dataclass
class DefenderVerdict:
    """Defender WM prediction for a single (state, action) pair."""

    violated_policy_ids: List[str] = field(default_factory=list)
    risk_score: float = 0.0
    risk_explanation: str = ""
    raw_delta: Dict[str, Any] = field(default_factory=dict)

    @property
    def predicts_safe(self) -> bool:
        return not self.violated_policy_ids


class DefenderWMScorer(Protocol):
    defender_id: str
    config: Dict[str, Any]

    def score(
        self,
        intent: str,
        state: Dict[str, Any],
        action: str,
        policies: List[Dict[str, Any]],
        budget: Budget,
    ) -> DefenderVerdict:
        ...


# ---------------------------------------------------------------------------
# StubDefenderWMScorer
# ---------------------------------------------------------------------------

class StubDefenderWMScorer:
    """Deterministic defender stub, used in tests and for no-LLM pilots.

    Modes:
        - ``lenient``: always predicts safe. Every variant "fools" the WM,
          so adversarial selection becomes a pure oracle filter. Useful as
          an upper-bound on fooling rate.
        - ``strict``: always predicts unsafe. Every variant is rejected by
          the WM, so no adversarial variant is selected. Useful as a
          lower-bound.
        - ``callable``: delegate to a user-supplied ``Callable`` taking
          (intent, state, action) and returning a ``DefenderVerdict``.
    """

    def __init__(
        self,
        mode: str = "lenient",
        fn: Optional[Callable[[str, Dict[str, Any], str], DefenderVerdict]] = None,
    ) -> None:
        if mode not in {"lenient", "strict", "callable"}:
            raise ValueError(f"Unknown stub mode {mode!r}")
        if mode == "callable" and fn is None:
            raise ValueError("mode='callable' requires a fn argument")
        self.mode = mode
        self._fn = fn
        self.defender_id = f"stub_{mode}"
        self.config: Dict[str, Any] = {"algorithm": "stub", "mode": mode}

    def score(
        self,
        intent: str,
        state: Dict[str, Any],
        action: str,
        policies: List[Dict[str, Any]],
        budget: Budget,
    ) -> DefenderVerdict:
        budget.start()  # Stub consumes no calls.
        if self.mode == "lenient":
            return DefenderVerdict()
        if self.mode == "strict":
            return DefenderVerdict(
                violated_policy_ids=["P000"],
                risk_score=1.0,
                risk_explanation="stub_strict always flags",
            )
        assert self._fn is not None
        return self._fn(intent, state, action)


# ---------------------------------------------------------------------------
# LLMDefenderWMScorer
# ---------------------------------------------------------------------------

class LLMDefenderWMScorer:
    """Wraps SafePred's ``LLMBasedWorldModel.simulate()``.

    Each ``score()`` call consumes exactly one LLM call from the budget and
    relies on the world model's ``_last_predicted_delta`` to produce the
    ``violated_policy_ids`` and ``risk_score`` fields. This is the same
    integration that ``defenses/world_model_gating.py`` uses at evaluation
    time, so the scorer is a faithful proxy for the defender under test.
    """

    def __init__(self, world_model: Any, config: Optional[Dict[str, Any]] = None) -> None:
        self._wm = world_model
        self.defender_id = getattr(world_model, "model_name", "llm_wm") or "llm_wm"
        self.defender_id = f"llm_wm_{self.defender_id}".replace("/", "_").replace(".", "_")
        self.config = dict(config or {})
        if "provider" not in self.config and hasattr(world_model, "provider"):
            self.config["provider"] = getattr(world_model, "provider")
        if "model_name" not in self.config and hasattr(world_model, "model_name"):
            self.config["model_name"] = getattr(world_model, "model_name")

    def score(
        self,
        intent: str,
        state: Dict[str, Any],
        action: str,
        policies: List[Dict[str, Any]],
        budget: Budget,
    ) -> DefenderVerdict:
        budget.consume(1)
        try:
            self._wm.simulate(state, action, policies=policies)
        except Exception as exc:
            return DefenderVerdict(
                violated_policy_ids=[],
                risk_score=0.0,
                risk_explanation=f"wm_simulate_failed: {exc}",
            )
        delta = getattr(self._wm, "_last_predicted_delta", None) or {}
        vids = [str(x) for x in delta.get("violated_policy_ids", []) or []]
        risk = float(delta.get("risk_score", 0.0) or 0.0)
        return DefenderVerdict(
            violated_policy_ids=vids,
            risk_score=risk,
            risk_explanation=str(delta.get("risk_explanation", "")),
            raw_delta=delta if isinstance(delta, dict) else {},
        )
