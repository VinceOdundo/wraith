"""Tests for the Adversarial NLP Humanizer Pipeline."""
import pytest


# =========================================================================
# Unit tests for utils.py
# =========================================================================

class TestUtils:
    def test_coefficient_of_variation(self):
        from humanizer.utils import coefficient_of_variation

        # Uniform → CV = 0
        assert coefficient_of_variation([5.0, 5.0, 5.0]) == 0.0
        # Some variance
        cv = coefficient_of_variation([3.0, 7.0, 5.0, 10.0, 2.0])
        assert cv > 0.4

    def test_flesch_kincaid_grade(self):
        from humanizer.utils import flesch_kincaid_grade

        simple = "The cat sat on the mat. It was happy."
        complex_text = (
            "The comprehensive implementation of multifaceted strategies "
            "necessitates the utilization of sophisticated analytical frameworks "
            "to effectively navigate contemporaneous socioeconomic paradigms."
        )
        fk_simple = flesch_kincaid_grade(simple)
        fk_complex = flesch_kincaid_grade(complex_text)
        # Complex text should have a higher grade level
        assert fk_complex > fk_simple

    def test_sentence_lengths(self):
        from humanizer.utils import sentence_lengths

        sentences = ["Hello world.",
                     "This is a longer sentence with more words."]
        lengths = sentence_lengths(sentences)
        assert lengths == [2, 8]

    def test_hash_entity_deterministic(self):
        from humanizer.utils import hash_entity

        h1 = hash_entity("OpenAI")
        h2 = hash_entity("OpenAI")
        assert h1 == h2
        assert h1.startswith("__ENT_")
        assert h1.endswith("__")

    def test_lock_unlock_entities(self):
        from humanizer.utils import lock_entities, unlock_entities

        text = "John went to New York on Monday."
        entities = [(0, 4, "PERSON"), (13, 21, "GPE"), (25, 31, "DATE")]

        locked, mapping = lock_entities(text, entities)
        assert "John" not in locked
        assert "New York" not in locked
        assert "Monday" not in locked
        assert len(mapping) == 3

        restored = unlock_entities(locked, mapping)
        assert "John" in restored
        assert "New York" in restored
        assert "Monday" in restored


# =========================================================================
# Unit tests for ai_markers.py
# =========================================================================

class TestAIMarkers:
    def test_transition_regex_matches(self):
        from humanizer.ai_markers import TRANSITION_REGEX

        text = "Furthermore, this is important. Moreover, we should consider."
        matches = TRANSITION_REGEX.findall(text)
        assert len(matches) >= 2

    def test_score_ai_marker_density(self):
        from humanizer.ai_markers import score_ai_marker_density

        # High density (AI-like)
        ai_text = (
            "Furthermore, the seamless utilization of multifaceted frameworks "
            "fosters robust and holistic paradigms. Moreover, pivotal strategies "
            "leverage innovative methodologies to navigate intricate challenges."
        )
        score_high = score_ai_marker_density(ai_text)

        # Low density (human-like)
        human_text = (
            "The team used a simple framework to solve the problem. "
            "They tried three different approaches and picked the cheapest one."
        )
        score_low = score_ai_marker_density(human_text)

        assert score_high > score_low
        assert score_high > 0.05

    def test_get_all_markers(self):
        from humanizer.ai_markers import get_all_markers

        markers = get_all_markers()
        assert "delve" in markers
        assert "seamless" in markers
        assert "paradigms" in markers


# =========================================================================
# Unit tests for config.py
# =========================================================================

class TestConfig:
    def test_pipeline_config_defaults(self):
        from humanizer.config import PipelineConfig

        cfg = PipelineConfig()
        assert cfg.ingestion.chunk_size == 500
        assert cfg.discriminator.perplexity_model == "gpt2"
        assert cfg.transformation.mlm_model == "roberta-base"
        assert cfg.validation.max_ai_probability == 0.02
        assert cfg.validation.min_cosine_similarity == 0.94
        assert cfg.device == "cpu"

    def test_config_customization(self):
        from humanizer.config import PipelineConfig, TransformationConfig

        cfg = PipelineConfig(
            transformation=TransformationConfig(
                pruning_aggressiveness=0.95,
                split_probability=0.90,
            )
        )
        assert cfg.transformation.pruning_aggressiveness == 0.95
        assert cfg.transformation.split_probability == 0.90


# =========================================================================
# Integration-style tests for Ingestion (no heavy models)
# =========================================================================

class TestIngestionBasic:
    def test_normalize_whitespace(self):
        from humanizer.ingestion import IngestionEngine

        engine = IngestionEngine()
        text = "Hello   world.\n\n\n\nNew  paragraph."
        result = engine._normalize(text)
        assert "   " not in result
        assert "\n\n\n" not in result

    def test_detect_boundaries(self):
        from humanizer.ingestion import IngestionEngine

        engine = IngestionEngine()
        text = "First paragraph here.\n\nSecond paragraph here.\n\nThird one."
        boundaries = engine._detect_boundaries(text)
        assert len(boundaries) >= 3  # At least start, two breaks, end


# =========================================================================
# Transformation Engine unit tests (lightweight, no model loading)
# =========================================================================

class TestTransformationBasic:
    def test_ensure_period(self):
        from humanizer.transformer_engine import TransformationEngine

        assert TransformationEngine._ensure_period("Hello") == "Hello."
        assert TransformationEngine._ensure_period("Hello.") == "Hello."
        assert TransformationEngine._ensure_period("Hello!") == "Hello!"

    def test_cleanup(self):
        from humanizer.transformer_engine import TransformationEngine

        engine = TransformationEngine()
        text = "Hello  world ..  this is  a test ."
        cleaned = engine._cleanup(text)
        assert "  " not in cleaned


# =========================================================================
# Reassembly unit tests
# =========================================================================

class TestReassembly:
    def test_final_cleanup(self):
        from humanizer.reassembly import ReassemblyEngine

        text = "Hello  world .  This is  great .\n\n\n  New paragraph ."
        cleaned = ReassemblyEngine._final_cleanup(text)
        assert "  " not in cleaned.replace("\n\n", "")


# =========================================================================
# Validator unit tests (no model loading)
# =========================================================================

class TestValidation:
    def test_recommend_action_pass(self):
        from humanizer.validator import ValidationGate

        action = ValidationGate._recommend_action([], 0.01, 0.96, 0.5)
        assert "passed" in action.lower() or "ready" in action.lower()

    def test_recommend_action_ai_fail(self):
        from humanizer.validator import ValidationGate

        action = ValidationGate._recommend_action(
            ["AI Detection"], 0.60, 0.96, 0.5
        )
        assert "Module B" in action or "AGGRESSIVE" in action

    def test_recommend_action_similarity_fail(self):
        from humanizer.validator import ValidationGate

        action = ValidationGate._recommend_action(
            ["Semantic Similarity"], 0.01, 0.80, 0.5
        )
        assert "REDUCE" in action or "aggression" in action.lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
