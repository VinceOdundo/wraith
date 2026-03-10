"""
Module 1 — Context-Aware Ingestion Engine

Breaks long-form text into semantically coherent chunks with
sliding-window overlap and NER entity locking, preserving narrative
flow and factual accuracy throughout the pipeline.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import List, Tuple

from .config import IngestionConfig
from .utils import get_spacy_model, hash_entity, lock_entities

logger = logging.getLogger("humanizer.ingestion")


@dataclass
class Chunk:
    """A single processing unit produced by the ingestion engine."""

    index: int
    text: str
    # Read-only overlap context prepended from previous chunk
    overlap_prefix: str = ""
    # Locked entities: list of (start, end, label) in *original* text
    entities: list = field(default_factory=list)
    # Mapping of hash placeholders -> original strings
    entity_map: dict = field(default_factory=dict)
    # Metadata
    is_first: bool = False
    is_last: bool = False


class IngestionEngine:
    """
    Ingests raw text and produces a list of Chunks ready for the
    transformation pipeline.

    Steps:
      1. NER scan — identify and tag immutable entities.
      2. Semantic boundary detection — find paragraph / section breaks.
      3. Sliding-window chunking — split at boundaries with overlap.
      4. Entity locking — replace entities with placeholders.
    """

    def __init__(self, config: IngestionConfig | None = None):
        self.cfg = config or IngestionConfig()
        self._nlp = None  # lazy-loaded

    @property
    def nlp(self):
        if self._nlp is None:
            self._nlp = get_spacy_model("en_core_web_sm")
        return self._nlp

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ingest(self, text: str) -> List[Chunk]:
        """Full ingestion pipeline. Returns ordered list of Chunks."""
        text = self._normalize(text)

        # Step 1: Extract entities
        entities = self._extract_entities(text)

        # Step 2: Detect semantic boundaries
        boundaries = self._detect_boundaries(text)

        # Step 3: Build chunks at boundaries with target sizes
        raw_chunks = self._build_chunks(text, boundaries)

        # Step 4: Apply sliding-window overlap & lock entities
        chunks = self._apply_overlap_and_lock(raw_chunks, entities)

        logger.info(
            "Ingested %d characters → %d chunks (overlap=%d tokens)",
            len(text),
            len(chunks),
            self.cfg.overlap_tokens,
        )
        return chunks

    # ------------------------------------------------------------------
    # Step 1: Named Entity Recognition
    # ------------------------------------------------------------------

    def _extract_entities(self, text: str) -> List[Tuple[int, int, str]]:
        """
        Run NER to find immutable spans: PERSON, ORG, GPE, DATE,
        MONEY, PERCENT, PRODUCT, EVENT, LAW, WORK_OF_ART, etc.
        Also lock quoted strings and citations.
        """
        doc = self.nlp(text[:100_000])  # cap for spaCy perf

        entities: List[Tuple[int, int, str]] = []
        for ent in doc.ents:
            entities.append((ent.start_char, ent.end_char, ent.label_))

        # Lock direct quotes (anything between quotation marks)
        for m in re.finditer(r'["\u201c](.*?)["\u201d]', text):
            entities.append((m.start(), m.end(), "QUOTE"))

        # Lock citation patterns  e.g. (Author, 2024) or [1]
        for m in re.finditer(r"\([A-Z][a-z]+(?:\s(?:et al\.)?)?,\s*\d{4}\)", text):
            entities.append((m.start(), m.end(), "CITATION"))
        for m in re.finditer(r"\[\d+\]", text):
            entities.append((m.start(), m.end(), "CITATION"))

        # Deduplicate overlapping spans: keep the longest
        entities = self._deduplicate_spans(entities)
        logger.debug("Found %d immutable entities", len(entities))
        return entities

    @staticmethod
    def _deduplicate_spans(
        spans: List[Tuple[int, int, str]],
    ) -> List[Tuple[int, int, str]]:
        """Remove overlapping spans, keeping the longest."""
        spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
        result = []
        last_end = -1
        for start, end, label in spans:
            if start >= last_end:
                result.append((start, end, label))
                last_end = end
        return result

    # ------------------------------------------------------------------
    # Step 2: Semantic Boundary Detection
    # ------------------------------------------------------------------

    def _detect_boundaries(self, text: str) -> List[int]:
        """
        Return character offsets of safe splitting points:
        paragraph breaks, section headers, and hard topic transitions.
        """
        boundaries = [0]

        # Paragraph breaks (double newline)
        for m in re.finditer(r"\n\s*\n", text):
            boundaries.append(m.end())

        # Section headers: lines that are short, possibly title-cased
        for m in re.finditer(r"\n(#{1,4}\s+.+|[A-Z][A-Za-z\s]{3,60})\n", text):
            boundaries.append(m.start())

        # Sentence boundaries — fallback splitting points
        for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z])", text):
            boundaries.append(m.start() + 1)

        boundaries.append(len(text))
        return sorted(set(boundaries))

    # ------------------------------------------------------------------
    # Step 3: Build Chunks at Boundaries
    # ------------------------------------------------------------------

    def _build_chunks(self, text: str, boundaries: List[int]) -> List[str]:
        """
        Greedily accumulate text between boundaries until the chunk
        hits the target size window [chunk_min, chunk_max].
        """
        chunks: List[str] = []
        current_start = 0
        current_words = 0

        # Find the boundary closest to target that's within [min, max]
        i = 0
        while i < len(boundaries):
            boundary = boundaries[i]
            segment = text[current_start:boundary]
            word_count = len(segment.split())

            if word_count >= self.cfg.chunk_min:
                # Good enough — commit this chunk
                chunks.append(segment.strip())
                current_start = boundary
                current_words = 0
            elif word_count >= self.cfg.chunk_max:
                # Overshot — commit and move on
                chunks.append(segment.strip())
                current_start = boundary
                current_words = 0

            i += 1

        # Remaining text
        remainder = text[current_start:].strip()
        if remainder:
            if chunks and len(remainder.split()) < self.cfg.chunk_min // 2:
                # Too short — merge with last chunk
                chunks[-1] = chunks[-1] + " " + remainder
            else:
                chunks.append(remainder)

        return chunks

    # ------------------------------------------------------------------
    # Step 4: Overlap & Entity Locking
    # ------------------------------------------------------------------

    def _apply_overlap_and_lock(
        self,
        raw_chunks: List[str],
        global_entities: List[Tuple[int, int, str]],
    ) -> List[Chunk]:
        """
        Add sliding-window overlap from previous chunk and lock
        entities inside each chunk with hash placeholders.
        """
        chunks: List[Chunk] = []

        for idx, raw in enumerate(raw_chunks):
            # Build overlap prefix from previous chunk's last N tokens
            overlap = ""
            if idx > 0:
                prev_words = raw_chunks[idx - 1].split()
                overlap_words = prev_words[-self.cfg.overlap_tokens:]
                overlap = " ".join(overlap_words)

            # Identify entities that fall within this chunk
            # (approximate: match by substring since global offsets shifted)
            chunk_entities = self._find_entities_in_chunk(raw, global_entities)

            # Lock entities
            locked_text, entity_map = lock_entities(raw, chunk_entities)

            chunks.append(
                Chunk(
                    index=idx,
                    text=locked_text,
                    overlap_prefix=overlap,
                    entities=chunk_entities,
                    entity_map=entity_map,
                    is_first=(idx == 0),
                    is_last=(idx == len(raw_chunks) - 1),
                )
            )

        return chunks

    def _find_entities_in_chunk(
        self,
        chunk_text: str,
        global_entities: List[Tuple[int, int, str]],
    ) -> List[Tuple[int, int, str]]:
        """
        Re-run lightweight NER on the chunk text to get accurate
        local offsets (cheaper than mapping global offsets).
        """
        doc = self.nlp(chunk_text)
        local_ents: List[Tuple[int, int, str]] = []
        for ent in doc.ents:
            local_ents.append((ent.start_char, ent.end_char, ent.label_))

        # Also lock quotes and citations in chunk
        for m in re.finditer(r'["\u201c](.*?)["\u201d]', chunk_text):
            local_ents.append((m.start(), m.end(), "QUOTE"))
        for m in re.finditer(r"\[\d+\]", chunk_text):
            local_ents.append((m.start(), m.end(), "CITATION"))

        return self._deduplicate_spans(local_ents)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize(text: str) -> str:
        """Basic whitespace normalization."""
        # Collapse multiple spaces, preserve paragraph breaks
        text = re.sub(r"[^\S\n]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()
