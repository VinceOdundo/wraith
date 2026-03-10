"""
Module 3 — The Transformation Engine (Core Logic)

Three sequential sub-modules that manipulate the mathematical
fingerprint of AI text while preserving semantic meaning:

  A. Attention Pruning   — strips AI transitional fingerprints
  B. Structural Re-router — injects burstiness via syntax mutation
  C. Concretization Layer — inflates perplexity via synonym swapping

No external language models required — uses rule-based transforms.
"""

import logging
import random
import re
from typing import List, Optional, Tuple

import spacy

from .ai_markers import (
    ADJECTIVE_REPLACEMENTS,
    AI_SENTENCE_STARTERS,
    HUMAN_CONJUNCTIONS,
    OVERUSED_ADJECTIVES,
    OVERUSED_VERBS,
    TRANSITION_REGEX,
    VERB_REPLACEMENTS,
    GENERAL_SYNONYMS,
)
from .config import TransformationConfig
from .discriminator import DiscriminatorReport
from .ingestion import Chunk
from .utils import get_spacy_model, _split_sentences_simple

logger = logging.getLogger("humanizer.transformer")


class TransformationEngine:
    """
    Heart of the Adversarial Pipeline.  Processes a single Chunk
    through three sequential modules, guided by the Discriminator
    report.
    """

    def __init__(
        self,
        config: TransformationConfig | None = None,
        device: str = "cpu",
        temperature: float = 1.0,
    ):
        self.cfg = config or TransformationConfig()
        self.device = device
        self.temperature = temperature  # escalates on retry
        self._nlp = None

    # Lazy loaders -------------------------------------------------------

    @property
    def nlp(self):
        if self._nlp is None:
            self._nlp = get_spacy_model("en_core_web_sm")
        return self._nlp

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def transform(
        self,
        chunk: Chunk,
        report: Optional[DiscriminatorReport] = None,
    ) -> Chunk:
        """
        Apply the three transformation modules in sequence to a chunk.
        The discriminator report guides which sentences get extra attention.
        """
        text = chunk.text

        # Module A: Attention Pruning (Fingerprint Erasure)
        text = self._prune_fingerprints(text)

        # Module B: Structural Re-router (Burstiness Injection)
        text = self._inject_burstiness(text, report)

        # Module C: Concretization Layer (Perplexity Inflation)
        text = self._inflate_perplexity(text, report)

        # Final cleanup
        text = self._cleanup(text)

        chunk.text = text
        return chunk

    # ==================================================================
    # MODULE A: ATTENTION PRUNING (Fingerprint Erasure)
    # ==================================================================

    def _prune_fingerprints(self, text: str) -> str:
        """
        1. Strip AI transition phrases using the master regex.
        2. Replace overused verbs and adjectives.
        3. Neutralize robotic sentence openers.
        """
        aggressiveness = self.cfg.pruning_aggressiveness * self.temperature

        # --- Strip transitions ---
        def _transition_replacer(match: re.Match) -> str:
            if random.random() < aggressiveness:
                # Decide: delete entirely vs replace with human conjunction
                if random.random() < 0.6:
                    return ""  # Hard delete — implicit transition
                else:
                    conj = random.choice(HUMAN_CONJUNCTIONS)
                    return (conj + " ") if conj else ""
            return match.group(0)

        text = TRANSITION_REGEX.sub(_transition_replacer, text)

        # --- Replace overused verbs ---
        text = self._replace_overused_words(
            text, OVERUSED_VERBS, VERB_REPLACEMENTS, aggressiveness
        )

        # --- Replace overused adjectives ---
        text = self._replace_overused_words(
            text, OVERUSED_ADJECTIVES, ADJECTIVE_REPLACEMENTS, aggressiveness
        )

        # --- Neutralize AI sentence starters ---
        text = self._neutralize_starters(text, aggressiveness)

        return text

    def _replace_overused_words(
        self,
        text: str,
        word_set: set,
        replacement_map: dict,
        aggressiveness: float,
    ) -> str:
        """Replace words from word_set using the replacement map."""
        words = text.split()
        result = []
        for word in words:
            clean = word.strip(".,;:!?\"'()").lower()
            if clean in word_set and random.random() < aggressiveness:
                # Find the base form for lookup
                base = None
                for key in replacement_map:
                    if clean.startswith(key) or clean == key:
                        base = key
                        break
                if base and base in replacement_map:
                    replacement = random.choice(replacement_map[base])
                    # Preserve original capitalization
                    if word[0].isupper():
                        replacement = replacement.capitalize()
                    # Preserve trailing punctuation
                    trailing = ""
                    for ch in reversed(word):
                        if ch in ".,;:!?\"'()":
                            trailing = ch + trailing
                        else:
                            break
                    result.append(replacement + trailing)
                else:
                    result.append(word)
            else:
                result.append(word)
        return " ".join(result)

    def _neutralize_starters(self, text: str, aggressiveness: float) -> str:
        """Rewrite robotic sentence openers to be more natural."""
        sentences = _split_sentences_simple(text)
        result = []
        for sent in sentences:
            if AI_SENTENCE_STARTERS.match(sent) and random.random() < aggressiveness:
                # Strip the matched prefix and let the remaining content stand
                cleaned = AI_SENTENCE_STARTERS.sub("", sent).strip()
                if cleaned:
                    # Capitalize first letter
                    cleaned = cleaned[0].upper() + cleaned[1:]
                    result.append(cleaned)
                else:
                    result.append(sent)
            else:
                result.append(sent)
        return " ".join(result)

    # ==================================================================
    # MODULE B: STRUCTURAL RE-ROUTER (Burstiness Injection)
    # ==================================================================

    def _inject_burstiness(
        self,
        text: str,
        report: Optional[DiscriminatorReport] = None,
    ) -> str:
        """
        Destroy uniform sentence cadence by:
          1. Splitting long compound sentences into fragments.
          2. Fusing consecutive short sentences.
          3. Breaking runs of similar-length sentences.
        """
        sentences = _split_sentences_simple(text)
        if len(sentences) < 2:
            return text

        mutated: List[str] = []
        i = 0
        while i < len(sentences):
            sent = sentences[i]
            word_count = len(sent.split())

            # --- SPLIT long compound sentences ---
            if word_count > 20 and random.random() < self.cfg.split_probability * self.temperature:
                fragments = self._split_compound(sent)
                mutated.extend(fragments)
                i += 1
                continue

            # --- FUSE consecutive short sentences ---
            if (
                word_count < 10
                and i + 1 < len(sentences)
                and len(sentences[i + 1].split()) < 10
                and random.random() < self.cfg.fuse_probability * self.temperature
            ):
                fused = self._fuse_sentences(sent, sentences[i + 1])
                mutated.append(fused)
                i += 2
                continue

            # --- BREAK uniform runs ---
            if len(mutated) >= self.cfg.max_uniform_run:
                recent_lengths = [len(s.split())
                                  for s in mutated[-self.cfg.max_uniform_run:]]
                if max(recent_lengths) - min(recent_lengths) <= 3:
                    # Force a structural break
                    if word_count > 12:
                        fragments = self._force_fragment(sent)
                        mutated.extend(fragments)
                        i += 1
                        continue

            mutated.append(sent)
            i += 1

        return " ".join(mutated)

    def _split_compound(self, sentence: str) -> List[str]:
        """
        Split a compound/complex sentence at coordinating conjunctions,
        semicolons, em-dashes, or subordinate clause boundaries.
        """
        # Try splitting at semicolons or em-dashes first
        for sep in ["; ", " — ", " – ", " - "]:
            if sep in sentence:
                parts = sentence.split(sep, 1)
                parts = [p.strip() for p in parts if p.strip()]
                if len(parts) == 2 and all(len(p.split()) >= 4 for p in parts):
                    # Ensure both fragments end with periods
                    parts = [self._ensure_period(p) for p in parts]
                    return parts

        # Try splitting at ", and ", ", but ", ", which ", ", so "
        patterns = [", and ", ", but ", ", which ", ", so ", ", yet "]
        for pat in patterns:
            if pat in sentence.lower():
                idx = sentence.lower().index(pat)
                left = sentence[:idx].strip()
                right = sentence[idx + len(pat):].strip()
                if left and right and len(left.split()) >= 4 and len(right.split()) >= 3:
                    right = right[0].upper() + right[1:] if right else right
                    return [self._ensure_period(left), self._ensure_period(right)]

        # Try splitting at relative clauses using spaCy parse
        doc = self.nlp(sentence)
        for token in doc:
            if token.dep_ in ("relcl", "advcl") and token.i > 3:
                left = sentence[: token.idx].strip().rstrip(",").strip()
                right = sentence[token.idx:].strip()
                if left and right:
                    right = right[0].upper() + right[1:]
                    return [self._ensure_period(left), self._ensure_period(right)]

        return [sentence]

    def _fuse_sentences(self, sent_a: str, sent_b: str) -> str:
        """Fuse two short sentences into one using subordination."""
        a = sent_a.rstrip(".!?").strip()
        b = sent_b.strip()
        if not b:
            return sent_a

        # Lowercase the start of b if we're fusing
        b_lower = b[0].lower() + b[1:] if b else b

        connectors = [
            f"{a}, and {b_lower}",
            f"{a} — {b_lower}",
            f"{a}; {b_lower}",
            f"{a}, which means {b_lower}",
        ]
        return random.choice(connectors)

    def _force_fragment(self, sentence: str) -> List[str]:
        """Force a sentence into an uneven split to break cadence."""
        words = sentence.split()
        if len(words) < 8:
            return [sentence]

        # Split at a natural-ish point (40% / 60% roughly)
        split_point = max(3, len(words) * 2 // 5)
        left = " ".join(words[:split_point])
        right = " ".join(words[split_point:])
        right = right[0].upper() + right[1:] if right else right
        return [self._ensure_period(left), self._ensure_period(right)]

    # ==================================================================
    # MODULE C: CONCRETIZATION LAYER (Perplexity Inflation)
    # ==================================================================

    def _inflate_perplexity(
        self,
        text: str,
        report: Optional[DiscriminatorReport] = None,
    ) -> str:
        """
        Replace predictable words with varied synonyms using
        the rule-based synonym dictionary.  Focus on sentences
        flagged with low perplexity.
        """
        sentences = _split_sentences_simple(text)
        if not sentences:
            return text

        # Determine which sentences need treatment
        target_indices = set()
        if report and report.low_perplexity_indices:
            target_indices = set(report.low_perplexity_indices)
        else:
            # Without a report, treat ~40% of sentences
            target_indices = set(
                i for i in range(len(sentences))
                if random.random() < 0.4 * self.temperature
            )

        result = []
        for i, sent in enumerate(sentences):
            if i in target_indices:
                result.append(self._synonym_swap_sentence(sent))
            else:
                result.append(sent)

        return " ".join(result)

    def _synonym_swap_sentence(self, sentence: str) -> str:
        """
        Replace up to max_swap_ratio of words in a sentence
        using the GENERAL_SYNONYMS dictionary.
        """
        words = sentence.split()
        if len(words) < 5:
            return sentence

        max_swaps = max(1, int(len(words) * self.cfg.max_swap_ratio))

        # Identify candidate positions: skip short words, entities, punctuation
        candidate_indices = []
        for idx, word in enumerate(words):
            clean = word.strip(".,;:!?\"'()").lower()
            if (
                len(clean) >= 4
                and not clean.startswith("__ent_")
                and clean.isalpha()
                and clean in GENERAL_SYNONYMS
            ):
                candidate_indices.append(idx)

        if not candidate_indices:
            return sentence

        # Randomly select positions to swap
        swap_count = min(max_swaps, len(candidate_indices))
        chosen = random.sample(candidate_indices, swap_count)

        for idx in chosen:
            original_word = words[idx]
            clean = original_word.strip(".,;:!?\"'()")

            # Preserve punctuation around word
            prefix = ""
            suffix = ""
            for ch in original_word:
                if ch in "\"'(":
                    prefix += ch
                else:
                    break
            for ch in reversed(original_word):
                if ch in ".,;:!?\"')":
                    suffix = ch + suffix
                else:
                    break

            replacement = random.choice(GENERAL_SYNONYMS[clean.lower()])
            # Preserve capitalization
            if clean[0].isupper():
                replacement = replacement.capitalize()
            words[idx] = prefix + replacement + suffix

        return " ".join(words)
    # ==================================================================
    # Cleanup
    # ==================================================================

    def _cleanup(self, text: str) -> str:
        """Final pass: fix spacing, double periods, capitalization."""
        # Fix double spaces
        text = re.sub(r"  +", " ", text)
        # Fix double periods
        text = re.sub(r"\.{2,}", ".", text)
        # Fix space before punctuation
        text = re.sub(r"\s+([.,;:!?])", r"\1", text)
        # Ensure sentences start with capital after period
        text = re.sub(
            r"(?<=\. )([a-z])",
            lambda m: m.group(1).upper(),
            text,
        )
        return text.strip()

    @staticmethod
    def _ensure_period(text: str) -> str:
        """Add a period if the text doesn't end with terminal punctuation."""
        text = text.strip()
        if text and text[-1] not in ".!?":
            text += "."
        return text
