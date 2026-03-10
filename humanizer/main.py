"""
CLI Entry Point — Adversarial NLP Humanizer Pipeline

Usage:
    python -m humanizer "Your AI-generated text here"
    python -m humanizer --file input.txt --output output.txt
    python -m humanizer --interactive
    python -m humanizer --file input.txt --device cuda --verbose
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import PipelineConfig
from .pipeline import HumanizerPipeline


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    fmt = "%(asctime)s | %(name)-28s | %(levelname)-7s | %(message)s"
    logging.basicConfig(level=level, format=fmt, stream=sys.stderr)


def parse_args():
    parser = argparse.ArgumentParser(
        prog="humanizer",
        description=(
            "Adversarial NLP Pipeline — Transform AI-generated text into "
            "human-quality output that passes AI detection."
        ),
    )

    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument(
        "text",
        nargs="?",
        help="Direct text input to humanize.",
    )
    input_group.add_argument(
        "-f", "--file",
        type=str,
        help="Path to input text file.",
    )
    input_group.add_argument(
        "-i", "--interactive",
        action="store_true",
        help="Interactive mode: paste text and press Ctrl+Z (Windows) or Ctrl+D (Unix) when done.",
    )

    parser.add_argument(
        "-o", "--output",
        type=str,
        help="Path to write the output file. Prints to stdout if omitted.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["cpu", "cuda", "auto"],
        help="Compute device (default: auto-detect).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=5,
        help="Maximum adversarial loop iterations (default: 5).",
    )
    parser.add_argument(
        "--ai-threshold",
        type=float,
        default=0.25,
        help="Maximum acceptable AI probability 0-1 (default: 0.25 = 25%%).",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.85,
        help="Minimum cosine similarity to original (default: 0.85).",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print a JSON summary of the pipeline run to stderr.",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable debug-level logging.",
    )

    return parser.parse_args()


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cpu"
    return requested


def read_input(args) -> str:
    """Read text from the specified source."""
    if args.text:
        return args.text

    if args.file:
        path = Path(args.file)
        if not path.exists():
            print(f"Error: File not found: {args.file}", file=sys.stderr)
            sys.exit(1)
        return path.read_text(encoding="utf-8")

    if args.interactive:
        print(
            "Paste your text below. Press Ctrl+Z then Enter (Windows) "
            "or Ctrl+D (Unix) when done:\n",
            file=sys.stderr,
        )
        return sys.stdin.read()

    # No input provided — check if stdin has data (piped)
    if not sys.stdin.isatty():
        return sys.stdin.read()

    print("Error: No input provided. Use --help for usage.", file=sys.stderr)
    sys.exit(1)


def main():
    args = parse_args()
    setup_logging(args.verbose)

    logger = logging.getLogger("humanizer.cli")

    # Read input
    text = read_input(args)
    if not text.strip():
        print("Error: Input text is empty.", file=sys.stderr)
        sys.exit(1)

    logger.info("Input: %d characters, ~%d words",
                len(text), len(text.split()))

    # Configure
    device = resolve_device(args.device)
    config = PipelineConfig(device=device, verbose=args.verbose)
    config.validation.max_iterations = args.max_iterations
    config.validation.max_ai_probability = args.ai_threshold
    config.validation.min_cosine_similarity = args.similarity_threshold

    logger.info("Device: %s", device)

    # Run pipeline
    pipeline = HumanizerPipeline(config)
    result = pipeline.run(text)

    # Output
    if args.output:
        Path(args.output).write_text(result, encoding="utf-8")
        logger.info("Output written to: %s", args.output)
    else:
        print(result)

    # Summary
    if args.summary:
        summary = pipeline.get_summary()
        print(json.dumps(summary, indent=2), file=sys.stderr)

    logger.info("Done.")


if __name__ == "__main__":
    main()
