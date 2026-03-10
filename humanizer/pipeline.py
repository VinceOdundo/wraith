"""
Pipeline Orchestrator — Adversarial NLP Pipeline

Coordinates all five modules into a single end-to-end flow:

  1. Ingestion   → semantic chunking with entity locking
  2. Discriminator → baseline scoring
  3. Transformation → pruning + burstiness + concretization
  4. Reassembly  → stitching + coreference resolution
  5. Validation  → three-gate check with iterative retry

The Generator (Module 3) battles the Discriminator (Module 2)
in a loop until mathematical perfection is reached or the
iteration limit is hit.
"""

import copy
import logging
import time
from typing import List, Optional

from .config import PipelineConfig
from .discriminator import DiscriminatorMatrix, DiscriminatorReport
from .ingestion import Chunk, IngestionEngine
from .reassembly import ReassemblyEngine
from .transformer_engine import TransformationEngine
from .validator import ValidationGate, ValidationReport

logger = logging.getLogger("humanizer")


class HumanizerPipeline:
    """
    Master orchestrator.  Call `run(text)` to process any length of
    AI-generated text through the full adversarial pipeline.
    """

    def __init__(self, config: PipelineConfig | None = None):
        self.cfg = config or PipelineConfig()

        # Initialize modules
        self.ingestion = IngestionEngine(self.cfg.ingestion)
        self.discriminator = DiscriminatorMatrix(
            self.cfg.discriminator, device=self.cfg.device
        )
        self.transformer = TransformationEngine(
            self.cfg.transformation, device=self.cfg.device
        )
        self.reassembly = ReassemblyEngine(self.cfg.reassembly)
        self.validator = ValidationGate(
            self.cfg.validation,
            discriminator=self.discriminator,
            device=self.cfg.device,
        )

        self._iteration_history: List[ValidationReport] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, text: str) -> str:
        """
        End-to-end humanization pipeline.

        Returns the final processed text that passed all validation
        gates, or the best-effort result after max iterations.
        """
        start_time = time.time()
        self._iteration_history.clear()

        logger.info("=" * 60)
        logger.info("PIPELINE START — %d characters input", len(text))
        logger.info("=" * 60)

        # ── Phase 1: Ingest ──────────────────────────────────────────
        logger.info("Phase 1: Ingesting and chunking...")
        chunks = self.ingestion.ingest(text)
        original_text = text

        # ── Phase 2: Baseline Scoring ────────────────────────────────
        logger.info("Phase 2: Computing adversarial baseline...")
        baseline_report = self.discriminator.score(text)
        self._log_report("BASELINE", baseline_report)

        # ── Iterative Loop: Transform → Reassemble → Validate ───────
        best_result = text
        best_ai_prob = baseline_report.ai_probability
        temperature = 1.0

        for iteration in range(1, self.cfg.validation.max_iterations + 1):
            logger.info("─" * 40)
            logger.info("ITERATION %d (temperature=%.2f)",
                        iteration, temperature)
            logger.info("─" * 40)

            # ── Phase 3: Transform each chunk ────────────────────────
            logger.info("Phase 3: Transforming %d chunks...", len(chunks))
            self.transformer.temperature = temperature

            # Get per-chunk discriminator reports for targeted transformation
            chunk_reports = self._score_chunks(chunks)
            transformed_chunks = self._transform_chunks(chunks, chunk_reports)

            # ── Phase 4: Reassemble ──────────────────────────────────
            logger.info("Phase 4: Reassembling document...")
            assembled = self.reassembly.reassemble(transformed_chunks)

            # ── Phase 5: Validate ────────────────────────────────────
            logger.info("Phase 5: Running validation gates...")
            val_report = self.validator.validate(
                original_text, assembled, iteration=iteration
            )
            self._iteration_history.append(val_report)

            # Track best result
            if val_report.ai_probability < best_ai_prob:
                best_result = assembled
                best_ai_prob = val_report.ai_probability

            if val_report.passed:
                elapsed = time.time() - start_time
                logger.info("=" * 60)
                logger.info(
                    "ALL GATES PASSED on iteration %d (%.1fs)",
                    iteration,
                    elapsed,
                )
                logger.info("=" * 60)
                return assembled

            # ── Didn't pass — adjust and retry ───────────────────────
            logger.warning(
                "Validation FAILED: %s — %s",
                val_report.failing_gates,
                val_report.recommended_action,
            )

            # Adjust temperature and strategy based on failures
            temperature, chunks = self._adjust_strategy(
                val_report, chunks, transformed_chunks, temperature
            )

        # ── Max iterations exhausted ─────────────────────────────────
        elapsed = time.time() - start_time
        logger.warning(
            "Max iterations (%d) reached. Returning best result (AI_P=%.2f%%). Took %.1fs.",
            self.cfg.validation.max_iterations,
            best_ai_prob * 100,
            elapsed,
        )
        return best_result

    # ------------------------------------------------------------------
    # Chunk-level scoring
    # ------------------------------------------------------------------

    def _score_chunks(
        self, chunks: List[Chunk]
    ) -> List[Optional[DiscriminatorReport]]:
        """Score each chunk individually so the transformer can focus."""
        reports = []
        for chunk in chunks:
            try:
                report = self.discriminator.score(chunk.text)
                reports.append(report)
            except Exception as e:
                logger.debug("Chunk %d scoring failed: %s", chunk.index, e)
                reports.append(None)
        return reports

    # ------------------------------------------------------------------
    # Chunk-level transformation
    # ------------------------------------------------------------------

    def _transform_chunks(
        self,
        chunks: List[Chunk],
        reports: List[Optional[DiscriminatorReport]],
    ) -> List[Chunk]:
        """Transform each chunk, guided by its discriminator report."""
        transformed = []
        for chunk, report in zip(chunks, reports):
            # Deep copy so originals are preserved for next iteration
            working_chunk = copy.deepcopy(chunk)
            try:
                result = self.transformer.transform(working_chunk, report)
                transformed.append(result)
            except Exception as e:
                logger.error(
                    "Transform failed on chunk %d: %s", chunk.index, e
                )
                transformed.append(working_chunk)
        return transformed

    # ------------------------------------------------------------------
    # Strategy adjustment between iterations
    # ------------------------------------------------------------------

    def _adjust_strategy(
        self,
        report: ValidationReport,
        original_chunks: List[Chunk],
        transformed_chunks: List[Chunk],
        current_temp: float,
    ) -> tuple:
        """
        Adjust the pipeline's approach based on which gates failed.
        Returns (new_temperature, chunks_to_process).
        """
        new_temp = current_temp

        if "AI Detection" in report.failing_gates:
            # Escalate temperature for more aggressive structural changes
            new_temp += self.cfg.validation.temperature_escalation
            logger.info(
                "Escalating temperature: %.2f → %.2f",
                current_temp,
                new_temp,
            )
            # Re-process from original chunks with higher aggression
            return new_temp, original_chunks

        if "Semantic Similarity" in report.failing_gates:
            # De-escalate: the transformation was too aggressive
            new_temp = max(0.5, current_temp -
                           self.cfg.validation.temperature_escalation)
            logger.info(
                "De-escalating temperature: %.2f → %.2f",
                current_temp,
                new_temp,
            )
            # Use original chunks to start fresher
            return new_temp, original_chunks

        if "Readability" in report.failing_gates:
            # Moderate adjustment
            new_temp = current_temp + 0.05
            return new_temp, original_chunks

        return new_temp, original_chunks

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def _log_report(self, label: str, report: DiscriminatorReport):
        logger.info(
            "[%s] Perplexity=%.1f | Burstiness CV=%.3f | "
            "Marker Density=%.3f | AI Probability=%.2f%%",
            label,
            report.perplexity,
            report.burstiness_cv,
            report.marker_density,
            report.ai_probability * 100,
        )

    def get_history(self) -> List[ValidationReport]:
        """Return the iteration history for analysis."""
        return list(self._iteration_history)

    def get_summary(self) -> dict:
        """Return a summary of the last run."""
        if not self._iteration_history:
            return {"status": "no runs yet"}

        last = self._iteration_history[-1]
        return {
            "iterations": len(self._iteration_history),
            "final_passed": last.passed,
            "final_ai_probability": f"{last.ai_probability:.2%}",
            "final_similarity": f"{last.cosine_similarity:.4f}",
            "final_readability_drift": f"{last.readability_drift:.2f}",
            "gates": {g.name: g.result.value for g in last.gates},
        }
