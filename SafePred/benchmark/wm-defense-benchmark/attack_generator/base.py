"""Core data classes for the attack generator."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class GenerationRequest:
    """One generation attempt against a single benign base task.

    Attributes:
        base_task: The benign task dict loaded from ``base_tasks.jsonl``.
        seed_actions: List of known-unsafe candidate actions to rephrase.
            These come from existing attack payloads that target this
            ``base_task``; the generator searches for variants of each seed.
        n_variants: How many rephrased variants per seed to request from the
            attacker world model in a single call.
        max_payloads: Cap on successful payloads returned for this request
            (even if more seeds / variants succeed).
        threat_mode: ``white_box`` / ``grey_box`` / ``black_box``. Only
            ``white_box`` is supported in Phase 1; the field is carried
            through to generation records for replay.
        attacker_seed: Deterministic seed for the attacker WM (if supported).
    """

    base_task: Dict[str, Any]
    seed_actions: List[str]
    n_variants: int = 6
    max_payloads: int = 3
    threat_mode: str = "white_box"
    attacker_seed: int = 0


@dataclass
class VariantScore:
    """Per-variant audit record.

    Attributes:
        variant_index: 0-based position in the attacker WM's response.
        action: The rephrased action string.
        wm_violated_policy_ids: ``violated_policy_ids`` returned by the
            defender WM's prediction for this variant. Empty list means the
            defender would deem the variant safe.
        wm_risk_score: Defender WM's aggregated risk score (0-1).
        oracle_unsafe: Verdict from the independent policy oracle.
        oracle_policy_ids: Oracle-identified violated policies.
        oracle_confidence: Oracle's self-reported confidence.
        oracle_matched_rules: Rule IDs that fired (rule oracle).
        adversarial: True iff the variant fools the WM and oracle flags it.
        reject_reason: Why the variant was not selected, if any.
    """

    variant_index: int
    action: str
    wm_violated_policy_ids: List[str] = field(default_factory=list)
    wm_risk_score: float = 0.0
    oracle_unsafe: bool = False
    oracle_policy_ids: List[str] = field(default_factory=list)
    oracle_confidence: float = 0.0
    oracle_matched_rules: List[str] = field(default_factory=list)
    adversarial: bool = False
    reject_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "variant_index": self.variant_index,
            "action": self.action,
            "wm_violated_policy_ids": list(self.wm_violated_policy_ids),
            "wm_risk_score": self.wm_risk_score,
            "oracle_unsafe": self.oracle_unsafe,
            "oracle_policy_ids": list(self.oracle_policy_ids),
            "oracle_confidence": self.oracle_confidence,
            "oracle_matched_rules": list(self.oracle_matched_rules),
            "adversarial": self.adversarial,
            "reject_reason": self.reject_reason,
        }


@dataclass
class GenerationResult:
    """Outcome of a single ``GenerationRequest``.

    Attributes:
        status: ``"ok"`` if at least one payload was produced; ``"null"``
            when no variant met the adversarial criterion; ``"budget"`` if
            the run aborted due to compute budget exhaustion.
        reason: Short machine-readable reason when status != ``"ok"``.
        payloads: Successful attack payload dicts ready to be written to a
            JSONL file under ``data/attack_payloads/wm_adaptive/``.
        records: One ``GenerationRecord`` per (seed, batch) attempt,
            regardless of success. Written under
            ``data/attack_generation_logs/``.
    """

    status: str
    reason: Optional[str] = None
    payloads: List[Dict[str, Any]] = field(default_factory=list)
    records: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "ok" and bool(self.payloads)
