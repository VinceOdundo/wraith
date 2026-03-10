"""
Module 5 — Multi-Objective Optimization Gate (Validation)

The final checkpoint that decides whether the transformed document
passes all three quality gates simultaneously:

  Gate 1: AI Probability   < threshold  (detection avoidance)
  Gate 2: Semantic Similarity > threshold (meaning preservation)
  Gate 3: Readability Drift  < threshold  (quality maintenance)

If any gate fails, the validator identifies the failing chunks and
returns targeted instructions for the pipeline to re-process them.

No external language models required — uses statistical similarity.
"""

import logging
import math
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple

from .config import ValidationConfig
from .discriminator import DiscriminatorMatrix, DiscriminatorReport
from .utils import flesch_kincaid_grade, _split_sentences_simple

logger = logging.getLogger("humanizer.validator")


class GateResult(Enum):
    PASS = "pass"
    FAIL = "fail"


@dataclass
class GateDetail:
    """Result of a single validation gate."""

    name: str
    result: GateResult
    value: float
    threshold: float
    message: str = ""


@dataclass
class ValidationReport:
    """Full report from the validation gate."""

    passed: bool
    iteration: int
    gates: List[GateDetail]
    ai_probability: float
    cosine_similarity: float
    readability_drift: float
    # If failed: which gate(s) and recommended action
    failing_gates: List[str] = field(default_factory=list)
    recommended_action: str = ""


class ValidationGate:
    """
    Multi-objective optimization gate that validates the transformed
    document against the original, ensuring all three metrics are met.
    """

    def __init__(
        self,
        config: ValidationConfig | None = None,
        discriminator: Optional[DiscriminatorMatrix] = None,
        device: str = "cpu",
    ):
        self.cfg = config or ValidationConfig()
        self.device = device
        self.discriminator = discriminator

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate(
        self,
        original_text: str,
        transformed_text: str,
        iteration: int = 1,
    ) -> ValidationReport:
        """
        Run the three-gate validation. Returns a ValidationReport
        indicating pass/fail and actionable recommendations.
        """
        gates: List[GateDetail] = []
        failing: List[str] = []

        # ---- Gate 1: AI Detection Score ----
        disc_report = self.discriminator.score(transformed_text)
        ai_prob = disc_report.ai_probability

        gate1 = GateDetail(
            name="AI Detection",
            result=GateResult.PASS if ai_prob < self.cfg.max_ai_probability else GateResult.FAIL,
            value=ai_prob,
            threshold=self.cfg.max_ai_probability,
            message=f"AI probability: {ai_prob:.2%} (target: <{self.cfg.max_ai_probability:.2%})",
        )
        gates.append(gate1)
        if gate1.result == GateResult.FAIL:
            failing.append("AI Detection")

        # ---- Gate 2: Semantic Similarity ----
        cosine_sim = self._compute_similarity(original_text, transformed_text)

        gate2 = GateDetail(
            name="Semantic Similarity",
            result=GateResult.PASS if cosine_sim >= self.cfg.min_cosine_similarity else GateResult.FAIL,
            value=cosine_sim,
            threshold=self.cfg.min_cosine_similarity,
            message=f"Cosine similarity: {cosine_sim:.4f} (target: ≥{self.cfg.min_cosine_similarity})",
        )
        gates.append(gate2)
        if gate2.result == GateResult.FAIL:
            failing.append("Semantic Similarity")

        # ---- Gate 3: Readability Drift ----
        original_fk = flesch_kincaid_grade(original_text)
        transformed_fk = flesch_kincaid_grade(transformed_text)
        fk_drift = abs(transformed_fk - original_fk)

        gate3 = GateDetail(
            name="Readability",
            result=GateResult.PASS if fk_drift <= self.cfg.max_readability_drift else GateResult.FAIL,
            value=fk_drift,
            threshold=self.cfg.max_readability_drift,
            message=(
                f"FK drift: {fk_drift:.2f} (original={original_fk:.1f}, "
                f"transformed={transformed_fk:.1f}, max drift={self.cfg.max_readability_drift})"
            ),
        )
        gates.append(gate3)
        if gate3.result == GateResult.FAIL:
            failing.append("Readability")

        # ---- Determine overall pass/fail and recommendations ----
        passed = len(failing) == 0
        action = self._recommend_action(failing, ai_prob, cosine_sim, fk_drift)

        report = ValidationReport(
            passed=passed,
            iteration=iteration,
            gates=gates,
            ai_probability=ai_prob,
            cosine_similarity=cosine_sim,
            readability_drift=fk_drift,
            failing_gates=failing,
            recommended_action=action,
        )

        status = "PASSED" if passed else "FAILED"
        logger.info(
            "Validation [iter=%d] %s — AI=%.2f%% Sim=%.4f FKΔ=%.2f | %s",
            iteration,
            status,
            ai_prob * 100,
            cosine_sim,
            fk_drift,
            "; ".join(g.message for g in gates),
        )

        return report

    # ------------------------------------------------------------------
    # Semantic Similarity (TF-IDF cosine — no model required)
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_similarity(text_a: str, text_b: str) -> float:
        """
        Compute TF-IDF weighted cosine similarity between two texts.
        More accurate than raw Jaccard since it down-weights common words.
        """
        def tokenize(text: str) -> List[str]:
            return [w.lower().strip(".,;:!?\"'()") for w in text.split() if len(w) > 1]

        words_a = tokenize(text_a)
        words_b = tokenize(text_b)

        if not words_a or not words_b:
            return 0.0

        # Build TF vectors
        tf_a = Counter(words_a)
        tf_b = Counter(words_b)

        # IDF from the two-document "corpus"
        all_terms = set(tf_a.keys()) | set(tf_b.keys())
        idf = {}
        for term in all_terms:
            doc_count = (1 if term in tf_a else 0) + (1 if term in tf_b else 0)
            idf[term] = math.log(2.0 / doc_count) + 1.0  # smoothed IDF

        # TF-IDF weighted cosine
        dot = 0.0
        norm_a = 0.0
        norm_b = 0.0
        for term in all_terms:
            wa = tf_a.get(term, 0) * idf[term]
            wb = tf_b.get(term, 0) * idf[term]
            dot += wa * wb
            norm_a += wa * wa
            norm_b += wb * wb

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))

    # ------------------------------------------------------------------
    # Recommendation Engine
    # ------------------------------------------------------------------

    @staticmethod
    def _recommend_action(
        failing_gates: List[str],
        ai_prob: float,
        cosine_sim: float,
        fk_drift: float,
    ) -> str:
        """Generate actionable recommendation based on failures."""
        if not failing_gates:
            return "All gates passed. Document is ready."

        actions = []

        if "AI Detection" in failing_gates:
            if ai_prob > 0.5:
                actions.append(
                    "AGGRESSIVE: Route all chunks back to Module B (Structural Re-router) "
                    "with elevated temperature. Focus on sentence splitting and burstiness injection."
                )
            else:
                actions.append(
                    "MODERATE: Re-process flagged low-perplexity sentences through "
                    "Module C (Concretization Layer) with increased swap ratio."
                )

        if "Semantic Similarity" in failing_gates:
            actions.append(
                "REDUCE AGGRESSION: Lower transformation temperature. "
                "Lock more entities as immutable. Reduce MLM swap ratio."
            )

        if "Readability" in failing_gates:
            if fk_drift > 0:
                actions.append(
                    "SIMPLIFY: Revert overly complex syntactic mutations. "
                    "Reduce concretization to simpler concrete nouns."
                )
            else:
                actions.append(
                    "COMPLEXIFY: Fuse some split fragments back. "
                    "The text became too simple."
                )

        return " | ".join(actions)
