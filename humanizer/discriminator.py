"""
Module 2 — Adversarial Discriminator Matrix

Profiles the AI-likeness of text by computing:
  1. Statistical Perplexity Estimate (word-frequency entropy)
  2. Burstiness Index (sentence-length variance)
  3. AI Marker Density (fingerprint saturation)

No external language models required — uses pure statistical analysis.
"""

import logging
import math
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional

from .ai_markers import score_ai_marker_density
from .config import DiscriminatorConfig
from .utils import (
    coefficient_of_variation,
    flesch_kincaid_grade,
    sentence_lengths,
    _split_sentences_simple,
)

logger = logging.getLogger("humanizer.discriminator")


@dataclass
class DiscriminatorReport:
    """Full scoring report for a text passage."""

    # Aggregate perplexity (lower = more AI-like)
    perplexity: float
    # Per-sentence perplexity values
    sentence_perplexities: List[float]
    # Indices of sentences flagged as low-perplexity
    low_perplexity_indices: List[int]
    # Burstiness coefficient of variation
    burstiness_cv: float
    # Sentence length sequence
    sent_lengths: List[int]
    # AI marker density 0-1
    marker_density: float
    # Flesch-Kincaid grade level
    readability_grade: float
    # Composite AI probability estimate 0-1
    ai_probability: float


class DiscriminatorMatrix:
    """
    Ensemble discriminator that mimics the detection logic of
    GPTZero / Turnitin / Originality.ai by evaluating perplexity,
    burstiness, and marker density.
    """

    def __init__(
        self,
        config: DiscriminatorConfig | None = None,
        device: str = "cpu",
    ):
        self.cfg = config or DiscriminatorConfig()
        self.device = device

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score(self, text: str) -> DiscriminatorReport:
        """Run the full discriminator battery and return a report."""
        sentences = _split_sentences_simple(text)
        if not sentences:
            return self._empty_report()

        # 1. Statistical perplexity estimate
        sent_ppls = [self._estimate_sentence_perplexity(s) for s in sentences]
        agg_ppl = self._estimate_text_perplexity(text)
        low_ppl_idx = [
            i
            for i, p in enumerate(sent_ppls)
            if p < self.cfg.low_perplexity_threshold
        ]

        # 2. Burstiness
        lengths = sentence_lengths(sentences)
        burst_cv = coefficient_of_variation([float(l) for l in lengths])

        # 3. AI marker density
        marker_d = score_ai_marker_density(text)

        # 4. Readability
        fk_grade = flesch_kincaid_grade(text)

        # 5. Composite AI probability (weighted heuristic)
        ai_prob = self._composite_ai_probability(
            agg_ppl, burst_cv, marker_d, len(
                low_ppl_idx) / max(len(sentences), 1)
        )

        report = DiscriminatorReport(
            perplexity=agg_ppl,
            sentence_perplexities=sent_ppls,
            low_perplexity_indices=low_ppl_idx,
            burstiness_cv=burst_cv,
            sent_lengths=lengths,
            marker_density=marker_d,
            readability_grade=fk_grade,
            ai_probability=ai_prob,
        )

        logger.info(
            "Discriminator → PPL=%.1f  BurstCV=%.3f  MarkerD=%.3f  AI_P=%.2f%%",
            agg_ppl,
            burst_cv,
            marker_d,
            ai_prob * 100,
        )
        return report

    # ------------------------------------------------------------------
    # Statistical perplexity estimation (no model required)
    # ------------------------------------------------------------------

    def _estimate_text_perplexity(self, text: str) -> float:
        """
        Estimate perplexity using word-frequency entropy.
        AI text uses predictable, repetitive vocabulary → lower entropy.
        Human text uses varied vocabulary → higher entropy.

        We compute: PP ≈ 2^H  where H = Shannon entropy of bigrams.
        """
        words = [w.lower().strip(".,;:!?\"'()")
                 for w in text.split() if w.strip()]
        if len(words) < 3:
            return 999.0

        # Bigram entropy gives a decent proxy for sequence predictability
        bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]
        counts = Counter(bigrams)
        total = len(bigrams)
        entropy = -sum(
            (c / total) * math.log2(c / total) for c in counts.values()
        )

        # Vocabulary richness factor (type-token ratio)
        ttr = len(set(words)) / len(words)

        # Scale to roughly match GPT-2 perplexity ranges:
        #   AI text: ~15-40, Human text: ~50-200+
        perplexity = 2 ** entropy * (0.5 + ttr)

        return max(5.0, perplexity)

    def _estimate_sentence_perplexity(self, sentence: str) -> float:
        """Estimate perplexity for a single sentence."""
        if len(sentence.split()) < 3:
            return 999.0
        try:
            return self._estimate_text_perplexity(sentence)
        except Exception:
            return 999.0

    # ------------------------------------------------------------------
    # Composite scoring
    # ------------------------------------------------------------------

    @staticmethod
    def _composite_ai_probability(
        perplexity: float,
        burstiness_cv: float,
        marker_density: float,
        low_ppl_fraction: float,
    ) -> float:
        """
        Weighted heuristic combining signals into a 0-1 AI probability.

        Lower perplexity → more AI-like → higher score.
        Lower burstiness CV → more uniform → higher score.
        Higher marker density → more AI tells → higher score.
        """
        # Normalize perplexity: AI text typically 15-40, human 50-200+
        ppl_score = max(0.0, 1.0 - (perplexity - 15.0) / 150.0)
        ppl_score = min(1.0, max(0.0, ppl_score))

        # Normalize burstiness: AI CV ~0.15-0.30, human ~0.45-0.80
        burst_score = max(0.0, 1.0 - (burstiness_cv - 0.15) / 0.55)
        burst_score = min(1.0, max(0.0, burst_score))

        # Marker density is already 0-1
        marker_score = min(1.0, marker_density * 10)  # boost signal

        # Combine with weights
        composite = (
            0.40 * ppl_score
            + 0.25 * burst_score
            + 0.15 * marker_score
            + 0.20 * low_ppl_fraction
        )
        return min(1.0, max(0.0, composite))

    def _empty_report(self) -> DiscriminatorReport:
        return DiscriminatorReport(
            perplexity=0.0,
            sentence_perplexities=[],
            low_perplexity_indices=[],
            burstiness_cv=0.0,
            sent_lengths=[],
            marker_density=0.0,
            readability_grade=0.0,
            ai_probability=0.0,
        )
