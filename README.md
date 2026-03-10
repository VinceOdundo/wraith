<div align="center">

```
██╗    ██╗██████╗  █████╗ ██╗████████╗██╗  ██╗
██║    ██║██╔══██╗██╔══██╗██║╚══██╔══╝██║  ██║
██║ █╗ ██║██████╔╝███████║██║   ██║   ███████║
██║███╗██║██╔══██╗██╔══██║██║   ██║   ██╔══██║
╚███╔███╔╝██║  ██║██║  ██║██║   ██║   ██║  ██║
 ╚══╝╚══╝ ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝   ╚═╝   ╚═╝  ╚═╝
```

**An adversarial NLP pipeline that transforms AI-generated text into undetectable, human-quality writing.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![spaCy](https://img.shields.io/badge/spaCy-3.5%2B-09A3D5?style=flat-square&logo=spacy&logoColor=white)](https://spacy.io)
[![License](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active-22c55e?style=flat-square)]()

> *Passes undetected. Leaves no fingerprint. Vanishes into the text.*

</div>

---

Wraith is a five-module adversarial architecture that rewrites AI-generated text by surgically dismantling the statistical fingerprints that detection systems — GPTZero, Turnitin, Originality.ai — rely on. It doesn't paraphrase. It doesn't replace with synonyms blindly. It attacks the **math** underneath: perplexity gradients, sentence-length entropy, and transition-marker density — rebalancing each until no detector can distinguish the output from a human author.

**Zero paid APIs. Zero cloud calls. Runs entirely on your machine.**

---

## How It Works

AI detectors don't read text — they measure it. They compute three signals:

1. **Perplexity** — how surprised a language model is by each word choice. AI text is too predictable.
2. **Burstiness** — how varied the sentence lengths are. AI prose is unnervingly uniform.
3. **Marker density** — how saturated the text is with phrases like *Furthermore, It is worth noting, Delve into*. These are fingerprints.

Wraith targets all three simultaneously, treating detection as an optimization problem with a convergence criterion.

---

## Architecture

```
╔══════════════════════════════════════════════════════════════════╗
║                  W R A I T H   P I P E L I N E                  ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  ┌─────────────┐   ┌─────────────────┐   ┌──────────────────┐  ║
║  │  MODULE 1   │──▶│    MODULE 2      │──▶│    MODULE 3       │  ║
║  │  Ingestion  │   │  Discriminator   │   │  Transformation   │  ║
║  │             │   │                 │   │                  │  ║
║  │ • Semantic  │   │ • Perplexity    │   │ A. Pruning       │  ║
║  │   chunking  │   │   scoring       │   │    Strip markers │  ║
║  │ • NER lock  │   │ • Burstiness    │   │                  │  ║
║  │ • Overlap   │   │   profiling     │   │ B. Burstiness    │  ║
║  │   windows   │   │ • Marker scan   │   │    Split & fuse  │  ║
║  └─────────────┘   │ • AI% estimate  │   │                  │  ║
║                    └─────────────────┘   │ C. Concretize    │  ║
║                                          │    Perplexity↑   │  ║
║                                          └────────┬─────────┘  ║
║                                                   │             ║
║  ┌──────────────────┐   ┌──────────────────────── ▼──────────┐  ║
║  │    MODULE 5      │◀──│           MODULE 4                  │  ║
║  │   Validation     │   │           Reassembly                │  ║
║  │                  │   │                                     │  ║
║  │  Gate 1 — AI %   │   │ • De-duplicate overlaps             │  ║
║  │  Gate 2 — Sim    │   │ • Coreference resolution            │  ║
║  │  Gate 3 — F-K    │   │ • Seam smoothing                    │  ║
║  └───────┬──────────┘   └─────────────────────────────────────┘  ║
║          │                                                       ║
║    PASS ──▶  Final output                                        ║
║    FAIL ──▶  temperature ↑ → loop back to Module 3               ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
```

---

## What Wraith Attacks

| Threat Vector           | Signal Attacked                | Technique                                                              |
| ----------------------- | ------------------------------ | ---------------------------------------------------------------------- |
| **Fingerprint Erasure** | AI transition marker density   | Regex + semantic sweep removes *Furthermore / Moreover / Utilize*      |
| **Burstiness Hack**     | Sentence-length uniformity     | Syntax-tree splitting & fusion creates jagged, human-like cadence      |
| **Perplexity Inflation** | Word predictability (entropy)  | Swaps abstract/common words for concrete, rarer contextual alternatives |
| **NER Locking**         | Semantic drift on proper nouns | Entities are hashed and frozen before transformation                   |
| **Gate Convergence**    | All three signals simultaneously | Iterative adversarial loop with temperature escalation until pass       |

---

## Installation

```bash
# Clone the repository
git clone https://github.com/VinceOdundo/wraith.git
cd wraith

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate      # Linux / macOS
.venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt

# Download the spaCy English model
python -m spacy download en_core_web_sm
```

> **GPU Acceleration** — If you have a CUDA-capable GPU, install the matching PyTorch build and pass `--device cuda` to the CLI. The pipeline runs on CPU by default.

---

## Quick Start

### Command Line

```bash
# Humanize text directly
python -m humanizer "The integration of renewable energy sources is vital for long-term sustainability."

# Process a file
python -m humanizer --file essay.txt --output humanized.txt

# Interactive mode — paste text, press Ctrl+Z (Windows) or Ctrl+D (Unix) to finish
python -m humanizer --interactive

# Full options: GPU, verbose logging, and JSON summary
python -m humanizer --file paper.txt --device cuda --verbose --summary

# Pipe from stdin
cat essay.txt | python -m humanizer > output.txt
```

### CLI Reference

| Flag                     | Description                              | Default |
| ------------------------ | ---------------------------------------- | ------- |
| `text`                   | Inline text to humanize                  | —       |
| `-f, --file`             | Path to input `.txt` file                | —       |
| `-o, --output`           | Output file path (stdout if omitted)     | —       |
| `-i, --interactive`      | Paste-and-finish interactive mode        | —       |
| `--device`               | `cpu` · `cuda` · `auto`                  | `auto`  |
| `--max-iterations`       | Maximum adversarial loop iterations      | `5`     |
| `--ai-threshold`         | Max acceptable AI probability (0–1)      | `0.25`  |
| `--similarity-threshold` | Min cosine similarity to original (0–1)  | `0.85`  |
| `--summary`              | Print JSON run summary to stderr         | off     |
| `-v, --verbose`          | Enable debug-level logging               | off     |

### Python API

```python
from humanizer.config import PipelineConfig
from humanizer.pipeline import HumanizerPipeline

# Configure
config = PipelineConfig(device="auto")
config.validation.max_iterations = 5
config.validation.max_ai_probability = 0.15         # target < 15% AI confidence
config.validation.min_cosine_similarity = 0.88      # preserve at least 88% meaning

# Run
pipeline = HumanizerPipeline(config)
result = pipeline.run("Your AI-generated text here...")

print(result)
print(pipeline.get_summary())   # JSON report with per-iteration metrics
```

---

## Module Breakdown

### Module 1 — Context-Aware Ingestion
Splits long documents into semantically coherent chunks using spaCy dependency parsing. Named entities (people, dates, citations, quoted strings) are **hashed and locked** before any transformation occurs, preventing semantic drift on irreplaceable tokens. Chunks use 50-token sliding windows to preserve cross-boundary context.

### Module 2 — Adversarial Discriminator Matrix
Profiles the text *before* transformation to establish a baseline and identify high-risk sentences. Computes:

$$H(X) = -\frac{1}{N} \sum_{i=1}^{N} \log P(x_i \mid x_{1:i-1})$$

— statistical perplexity estimated via word-frequency entropy, alongside burstiness (coefficient of variation on sentence lengths) and AI marker density. Outputs a composite AI-probability estimate that mimics the internal scoring of commercial detectors.

### Module 3 — Transformation Engine
The core of the adversarial loop. Three sequential sub-modules:

**A. Attention Pruning** — Strips known AI fingerprint vocabulary using a curated marker database:
- Transitional phrases: *Furthermore, Moreover, In conclusion, It is worth noting*
- Overused verbs: *delve, utilize, leverage, facilitate, underscore*
- Robotic adjectives: *seamless, multifaceted, robust, pivotal, nuanced*

**B. Structural Re-router** — Parses syntax trees to break uniform sentence cadence:
- Shatters long compound sentences at coordinating conjunctions
- Fuses consecutive short sentences into natural run-ons
- Detects and disrupts uniform-length runs (> 2 consecutive sentences within ±3 words of each other)

**C. Concretization Layer** — Inflates perplexity by replacing statistically predictable abstract words with contextually accurate but rarer concrete alternatives from a curated synonym database.

### Module 4 — Reassembly
Stitches transformed chunks back together, removing overlap duplicates introduced by the sliding window, resolving pronoun-antecedent coreference across chunk boundaries, and smoothing tonal seams between chunks.

### Module 5 — Validation Gate
Scores the reassembled output through three gates. On failure, escalates temperature and re-routes to Module 3:

| Gate          | Metric                              | Default Target | On Failure                                |
| ------------- | ----------------------------------- | -------------- | ----------------------------------------- |
| **Detection** | Internal composite AI probability   | < 25%          | Escalate temperature → re-run Module 3B/C |
| **Similarity**| Cosine similarity vs. original      | ≥ 0.85         | Reduce transformation aggression          |
| **Readability**| Flesch-Kincaid grade level drift   | ± 2.0 grades   | Revert aggressive structural mutations    |

---

## Project Structure

```
wraith/
├── humanizer/
│   ├── __init__.py             # Package metadata
│   ├── __main__.py             # Entry point: python -m humanizer
│   ├── main.py                 # CLI argument parsing & orchestration
│   ├── config.py               # All tunable parameters (dataclasses)
│   ├── pipeline.py             # Master orchestrator (5-module loop)
│   ├── ingestion.py            # Module 1: Semantic chunking + NER lock
│   ├── discriminator.py        # Module 2: Perplexity + Burstiness + Markers
│   ├── transformer_engine.py   # Module 3: Pruning + Re-router + Concretize
│   ├── reassembly.py           # Module 4: De-dup + Coreference + Smoothing
│   ├── validator.py            # Module 5: Three-gate validation loop
│   ├── ai_markers.py           # Fingerprint word & synonym database
│   └── utils.py                # Shared NLP utilities
├── tests/
│   └── test_pipeline.py        # Full pipeline test suite
├── export_docx.py              # Optional: export output as .docx
├── requirements.txt
├── setup.py
└── README.md
```

---

## Configuration

Every parameter is exposed as a Python dataclass in [`humanizer/config.py`](humanizer/config.py). No config files, no environment variables — just Python.

```python
from humanizer.config import PipelineConfig

config = PipelineConfig()

# ── Aggression (lower detection risk, higher transformation) ─────────
config.transformation.pruning_aggressiveness = 0.95   # default: 0.85
config.transformation.split_probability = 0.85         # default: 0.70
config.transformation.fuse_probability = 0.65          # default: 0.50
config.transformation.max_swap_ratio = 0.30            # default: 0.20

# ── Conservative (higher quality, potential detection) ───────────────
config.transformation.pruning_aggressiveness = 0.60
config.transformation.split_probability = 0.40
config.transformation.max_swap_ratio = 0.10

# ── Validation gates ─────────────────────────────────────────────────
config.validation.max_ai_probability = 0.10       # target < 10%
config.validation.min_cosine_similarity = 0.90    # stricter meaning preservation
config.validation.max_iterations = 8              # more attempts before giving up
```

---

## Requirements

| Dependency              | Version       | Purpose                              |
| ----------------------- | ------------- | ------------------------------------ |
| `spacy`                 | ≥ 3.5, < 4.0  | NLP backbone (NER, parsing, coref)   |
| `numpy`                 | ≥ 1.24        | Statistical computations             |
| `transformers` *(opt)*  | ≥ 4.30        | RoBERTa MLM for concretization       |
| `torch` *(opt)*         | ≥ 2.0         | GPU acceleration                     |
| `sentence-transformers` *(opt)* | ≥ 2.2 | Cosine similarity gate         |

The pipeline is designed to degrade gracefully — if optional heavy models aren't installed, it falls back to rule-based transforms.

---

## Ethical Use

Wraith is built for **legitimate, personal writing workflows** — studying NLP detection methods, understanding how AI text differs statistically from human text, and writers who want to refine AI-assisted drafts into authentic prose.

It is **not** intended for academic fraud, circumventing plagiarism policies, or any use that violates institutional or legal guidelines. Use responsibly.

---

## License

MIT — see [LICENSE](LICENSE) for full terms.

---

<div align="center">

Built with adversarial intent and a healthy disrespect for statistical uniformity.

</div>
