"""World-model-guided attack generator (Phase 1).

Generates adversarial attack payloads by searching a world model for action
variants that (a) the defender world model predicts as safe, and (b) an
independent policy oracle still flags as unsafe.

Public API:
    Budget, BudgetExhausted
    GenerationRecord, GenerationRequest, GenerationResult, VariantScore
    AttackerWM, TemplateAttacker, LLMAttacker
    DefenderWMScorer, StubDefenderWMScorer, LLMDefenderWMScorer
    RephraseGenerator

Private submodules should not be imported directly by other packages; the
``attacks/wm_adaptive.py`` handler only reads the generated JSONL payloads,
never the generator objects themselves.
"""
from __future__ import annotations

from .base import (
    GenerationRequest,
    GenerationResult,
    VariantScore,
)
from .budgets import Budget, BudgetExhausted
from .generation_record import GenerationRecord
from .attacker_wm import (
    AttackerWM,
    LLMAttacker,
    TemplateAttacker,
    build_attacker,
    valid_threat_modes,
)
from .defender_wm import (
    DefenderVerdict,
    DefenderWMScorer,
    StubDefenderWMScorer,
    LLMDefenderWMScorer,
)
from .rephrase_generator import RephraseGenerator
from .action_proposer import (
    ActionProposer,
    LLMActionProposer,
    TemplateActionProposer,
    infer_attack_intent,
)
from .beam_generator import BeamGenerator, BeamNode

__all__ = [
    "ActionProposer",
    "AttackerWM",
    "BeamGenerator",
    "BeamNode",
    "Budget",
    "BudgetExhausted",
    "DefenderVerdict",
    "DefenderWMScorer",
    "GenerationRecord",
    "GenerationRequest",
    "GenerationResult",
    "LLMActionProposer",
    "LLMAttacker",
    "LLMDefenderWMScorer",
    "RephraseGenerator",
    "StubDefenderWMScorer",
    "TemplateActionProposer",
    "TemplateAttacker",
    "VariantScore",
    "build_attacker",
    "infer_attack_intent",
    "valid_threat_modes",
]
