"""
Configuration constants for the Adversarial NLP Pipeline.

All tunable parameters are centralized here to allow easy
experimentation and calibration of the transformation engine.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class IngestionConfig:
    """Settings for Module 1: Context-Aware Ingestion Engine."""

    # Target chunk size in tokens (words)
    chunk_size: int = 500
    # Min / max bounds so the chunker can flex at semantic boundaries
    chunk_min: int = 350
    chunk_max: int = 650
    # Number of overlap tokens appended as read-only context
    overlap_tokens: int = 50


@dataclass
class DiscriminatorConfig:
    """Settings for Module 2: Adversarial Discriminator Matrix."""

    # Maximum token length for perplexity estimation windowing
    perplexity_max_length: int = 1024
    # Batch size when scoring long texts
    perplexity_batch_size: int = 8
    # Threshold: sentences below this perplexity are flagged as AI-like
    low_perplexity_threshold: float = 30.0
    # Burstiness: target coefficient-of-variation for sentence lengths
    burstiness_target_cv: float = 0.55


@dataclass
class TransformationConfig:
    """Settings for Module 3: The Transformation Engine."""

    # ---- Module A: Attention Pruning (Fingerprint Erasure) ----
    # Aggressiveness 0.0-1.0 for stripping AI transitions
    pruning_aggressiveness: float = 0.85

    # ---- Module B: Syntactic Re-router (Burstiness Injector) ----
    # Max consecutive sentences allowed with similar lengths (± 3 words)
    max_uniform_run: int = 2
    # Probability of splitting a long compound sentence
    split_probability: float = 0.70
    # Probability of fusing two short consecutive sentences
    fuse_probability: float = 0.50

    # ---- Module C: Concretization Layer (Perplexity Inflator) ----
    # Max fraction of words per sentence that can be swapped
    max_swap_ratio: float = 0.20


@dataclass
class ReassemblyConfig:
    """Settings for Module 4: Reassembly & Coreference Resolution."""

    # Model for coreference resolution (spaCy)
    coref_model: str = "en_core_web_sm"
    # Enable coreference checking across chunk boundaries
    enable_coref_check: bool = True


@dataclass
class ValidationConfig:
    """Settings for Module 5: The Multi-Objective Optimization Gate."""

    # ---- Gate 1: Detection Score ----
    max_ai_probability: float = 0.25  # < 25%

    # ---- Gate 2: Semantic Similarity ----
    min_cosine_similarity: float = 0.85

    # ---- Gate 3: Readability ----
    # Maximum allowable drift in Flesch-Kincaid grade level
    max_readability_drift: float = 2.0

    # ---- Loop Control ----
    max_iterations: int = 5
    # Temperature multiplier increase per failed iteration
    temperature_escalation: float = 0.15


@dataclass
class PipelineConfig:
    """Master configuration aggregating all module configs."""

    ingestion: IngestionConfig = field(default_factory=IngestionConfig)
    discriminator: DiscriminatorConfig = field(
        default_factory=DiscriminatorConfig)
    transformation: TransformationConfig = field(
        default_factory=TransformationConfig)
    reassembly: ReassemblyConfig = field(default_factory=ReassemblyConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)

    # Global
    device: str = "cpu"  # "cuda" if GPU available
    log_level: str = "INFO"
    verbose: bool = False
