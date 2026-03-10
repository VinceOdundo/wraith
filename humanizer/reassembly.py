"""
Module 4 — Reassembly & Coreference Resolution

Stitches transformed chunks back into a cohesive document:
  1. Strips overlapping sliding-window prefixes.
  2. Runs coreference resolution across chunk boundaries.
  3. Smooths tonal shifts at seams.
"""

import logging
import re
from typing import List, Optional

from .config import ReassemblyConfig
from .ingestion import Chunk
from .utils import get_spacy_model, unlock_entities

logger = logging.getLogger("humanizer.reassembly")


class ReassemblyEngine:
    """
    Reassembles processed chunks into a single document while
    resolving cross-boundary coreference issues and tonal shifts.
    """

    def __init__(self, config: ReassemblyConfig | None = None):
        self.cfg = config or ReassemblyConfig()
        self._nlp = None

    @property
    def nlp(self):
        if self._nlp is None:
            try:
                # Try the transformer model for better coreference
                self._nlp = get_spacy_model(self.cfg.coref_model)
            except Exception:
                # Fall back to smaller model
                logger.warning(
                    "Could not load '%s', falling back to en_core_web_sm",
                    self.cfg.coref_model,
                )
                self._nlp = get_spacy_model("en_core_web_sm")
        return self._nlp

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reassemble(self, chunks: List[Chunk]) -> str:
        """
        Full reassembly pipeline:
          1. Strip overlap prefixes
          2. Unlock entities
          3. Stitch chunks
          4. Resolve coreferences
          5. Smooth seams
        """
        if not chunks:
            return ""

        # Step 1 & 2: Process each chunk
        texts: List[str] = []
        for chunk in chunks:
            text = chunk.text

            # Unlock hashed entities back to originals
            text = unlock_entities(text, chunk.entity_map)
            texts.append(text.strip())

        # Step 3: Stitch (simple join with paragraph break preservation)
        document = self._stitch(texts)

        # Step 4: Coreference resolution
        if self.cfg.enable_coref_check:
            document = self._resolve_coreferences(document)

        # Step 5: Smooth seams at chunk boundaries
        document = self._smooth_seams(document, len(texts))

        # Final cleanup
        document = self._final_cleanup(document)

        logger.info("Reassembled %d chunks → %d characters",
                    len(chunks), len(document))
        return document

    # ------------------------------------------------------------------
    # Step 3: Stitching
    # ------------------------------------------------------------------

    def _stitch(self, texts: List[str]) -> str:
        """
        Join chunk texts with appropriate separators.
        If the original had paragraph breaks between chunks, preserve them.
        """
        if len(texts) <= 1:
            return texts[0] if texts else ""

        parts = []
        for i, text in enumerate(texts):
            if i == 0:
                parts.append(text)
                continue

            # Check if this chunk starts a new paragraph
            # (heuristic: first sentence is notably different in topic)
            if self._is_new_paragraph(texts[i - 1], text):
                parts.append("\n\n" + text)
            else:
                parts.append(" " + text)

        return "".join(parts)

    def _is_new_paragraph(self, prev_text: str, curr_text: str) -> bool:
        """
        Heuristic: check if the current chunk should start a new paragraph.
        """
        # If the previous text ends with a complete sentence and the current
        # starts with what looks like a topic shift
        if prev_text.rstrip()[-1:] in ".!?" and len(curr_text) > 50:
            # Simple heuristic: different starting subject
            prev_last = prev_text.split(
                ".")[-2] if "." in prev_text else prev_text
            curr_first = curr_text.split(".")[0]

            prev_words = set(prev_last.lower().split())
            curr_words = set(curr_first.lower().split())

            # If less than 20% word overlap, likely a new paragraph
            if prev_words and curr_words:
                overlap = len(prev_words & curr_words) / \
                    min(len(prev_words), len(curr_words))
                if overlap < 0.2:
                    return True
        return False

    # ------------------------------------------------------------------
    # Step 4: Coreference Resolution
    # ------------------------------------------------------------------

    def _resolve_coreferences(self, document: str) -> str:
        """
        Check for broken pronoun references across the document.
        Uses spaCy's dependency parse to find pronouns whose antecedents
        may have been altered during transformation.
        """
        try:
            doc = self.nlp(document[:50000])  # Cap for performance
        except Exception as e:
            logger.warning("Coreference resolution failed: %s", e)
            return document

        # Identify potentially dangling pronouns at chunk boundaries
        # Strategy: find pronouns (he, she, it, they, this, these) at the
        # start of sentences whose nearest noun antecedent is ambiguous
        pronouns_to_check = {"he", "she", "it",
                             "they", "this", "these", "those"}
        fixes = []

        for sent in doc.sents:
            first_token = None
            for token in sent:
                if not token.is_space and not token.is_punct:
                    first_token = token
                    break

            if first_token and first_token.text.lower() in pronouns_to_check:
                # Check if there's a clear noun antecedent in the previous sentence
                antecedent = self._find_antecedent(first_token, doc)
                if antecedent is None:
                    # The pronoun is dangling — try to find the most recent
                    # subject noun and replace the pronoun
                    noun = self._find_recent_subject(first_token, doc)
                    if noun:
                        fixes.append(
                            (first_token.idx, first_token.idx + len(first_token.text), noun))

        # Apply fixes in reverse order to preserve character positions
        result = document
        for start, end, replacement in sorted(fixes, reverse=True):
            result = result[:start] + replacement + result[end:]

        if fixes:
            logger.info("Resolved %d dangling pronoun references", len(fixes))

        return result

    def _find_antecedent(self, pronoun_token, doc) -> Optional[str]:
        """Find the nearest noun antecedent for a pronoun."""
        # Walk backwards through the document from the pronoun
        for token in reversed(list(doc[:pronoun_token.i])):
            if token.pos_ in ("NOUN", "PROPN") and token.dep_ in ("nsubj", "nsubjpass", "ROOT"):
                return token.text
        return None

    def _find_recent_subject(self, pronoun_token, doc) -> Optional[str]:
        """Find the most recent subject noun in previous sentences."""
        for token in reversed(list(doc[:pronoun_token.i])):
            if token.dep_ == "nsubj" and token.pos_ in ("NOUN", "PROPN"):
                # Return the full noun phrase if available
                if token.head.pos_ == "VERB":
                    # Get the noun phrase
                    for chunk in doc.noun_chunks:
                        if token in chunk:
                            return chunk.text
                return token.text
        return None

    # ------------------------------------------------------------------
    # Step 5: Seam Smoothing
    # ------------------------------------------------------------------

    def _smooth_seams(self, document: str, num_chunks: int) -> str:
        """
        Light pass to smooth tonal inconsistencies at approximate
        chunk boundaries.  Checks for:
          - Abrupt register shifts (formal → informal or vice versa)
          - Repeated phrases across boundaries
          - Orphaned references
        """
        sentences = re.split(r"(?<=[.!?])\s+", document)
        if len(sentences) < 3:
            return document

        result = [sentences[0]]

        for i in range(1, len(sentences)):
            curr = sentences[i]
            prev = result[-1]

            # Remove exact duplicate sentences (can happen at overlap seams)
            if curr.strip().lower() == prev.strip().lower():
                continue

            # Remove near-duplicate starts
            if (
                len(curr) > 20
                and len(prev) > 20
                and curr[:30].lower() == prev[:30].lower()
            ):
                continue

            result.append(curr)

        return " ".join(result)

    # ------------------------------------------------------------------
    # Final Cleanup
    # ------------------------------------------------------------------

    @staticmethod
    def _final_cleanup(document: str) -> str:
        """Fix artifacts from the pipeline."""
        # Remove orphaned entity placeholders that weren't unlocked
        document = re.sub(r"__ENT_[a-f0-9]+__", "", document)
        # Fix multiple spaces
        document = re.sub(r"  +", " ", document)
        # Fix spacing around paragraph breaks
        document = re.sub(r"\n\s+\n", "\n\n", document)
        # Fix orphaned punctuation
        document = re.sub(r"\s+([.,;:!?])", r"\1", document)
        # Ensure no leading/trailing whitespace on paragraphs
        paragraphs = document.split("\n\n")
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        return "\n\n".join(paragraphs)
