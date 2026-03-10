"""
Shared utility functions used across pipeline modules.
"""

import hashlib
import logging
import re
import textwrap
from typing import List, Tuple

import spacy

logger = logging.getLogger("humanizer")


# ---------------------------------------------------------------------------
# Text metrics
# ---------------------------------------------------------------------------

def sentence_lengths(sentences: List[str]) -> List[int]:
    """Return word counts for each sentence."""
    return [len(s.split()) for s in sentences if s.strip()]


def coefficient_of_variation(values: List[float]) -> float:
    """CV = std / mean.  Higher = more bursty."""
    if not values or len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    if mean == 0:
        return 0.0
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    return (variance ** 0.5) / mean


def flesch_kincaid_grade(text: str) -> float:
    """
    Compute the Flesch-Kincaid Grade Level.
    FK = 0.39*(words/sentences) + 11.8*(syllables/words) - 15.59
    """
    sentences = _split_sentences_simple(text)
    words = text.split()
    if not sentences or not words:
        return 0.0
    syllable_count = sum(_count_syllables(w) for w in words)
    asl = len(words) / len(sentences)
    asw = syllable_count / len(words)
    return 0.39 * asl + 11.8 * asw - 15.59


def _count_syllables(word: str) -> int:
    """Rough syllable count using vowel-group heuristic."""
    word = word.lower().strip(".,;:!?\"'()")
    if not word:
        return 0
    count = len(re.findall(r"[aeiouy]+", word))
    if word.endswith("e") and count > 1:
        count -= 1
    return max(count, 1)


def _split_sentences_simple(text: str) -> List[str]:
    """Quick regex sentence splitter (no model dependency)."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p.strip()]


# ---------------------------------------------------------------------------
# Hashing for NER entity locking
# ---------------------------------------------------------------------------

def hash_entity(text: str) -> str:
    """Return a short deterministic placeholder hash for an entity."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return f"__ENT_{digest}__"


def lock_entities(text: str, entities: List[Tuple[int, int, str]]) -> Tuple[str, dict]:
    """
    Replace entity spans with hash placeholders.
    Returns (locked_text, mapping_dict) where mapping_dict maps hash -> original.
    Sort entities by start position descending so replacements don't shift indices.
    """
    mapping = {}
    # Sort descending by start so we replace from end to start
    for start, end, label in sorted(entities, key=lambda e: e[0], reverse=True):
        original = text[start:end]
        placeholder = hash_entity(original)
        mapping[placeholder] = original
        text = text[:start] + placeholder + text[end:]
    return text, mapping


def unlock_entities(text: str, mapping: dict) -> str:
    """Restore original entities from placeholders."""
    for placeholder, original in mapping.items():
        text = text.replace(placeholder, original)
    return text


# ---------------------------------------------------------------------------
# spaCy model loader (cached)
# ---------------------------------------------------------------------------

_SPACY_CACHE = {}


def get_spacy_model(model_name: str = "en_core_web_sm"):
    """Load and cache a spaCy model."""
    if model_name not in _SPACY_CACHE:
        try:
            _SPACY_CACHE[model_name] = spacy.load(model_name)
        except OSError:
            logger.warning(
                "spaCy model '%s' not found. Downloading...", model_name
            )
            spacy.cli.download(model_name)  # type: ignore[attr-defined]
            _SPACY_CACHE[model_name] = spacy.load(model_name)
    return _SPACY_CACHE[model_name]
