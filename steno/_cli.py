"""Command-line interface for steno."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import steno


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="steno",
        description="Transcribe audio files.",
    )
    sub = parser.add_subparsers(dest="command")

    # -- transcribe (default) ----------------------------------------
    tp = sub.add_parser(
        "transcribe",
        help="Transcribe an audio file.",
    )
    tp.add_argument(
        "audio",
        help="Path to the audio file.",
    )
    tp.add_argument(
        "-b",
        "--backend",
        default="whisper",
        choices=["whisper", "parakeet"],
        help="Transcription backend (default: whisper).",
    )
    tp.add_argument(
        "-m",
        "--model",
        default=None,
        help="Model name or size (default depends on backend).",
    )
    tp.add_argument(
        "-l",
        "--language",
        default="en",
        help="Language code, e.g. 'en', 'fr' (default: en).",
    )
    tp.add_argument(
        "-f",
        "--format",
        default="text",
        choices=["text", "words", "srt"],
        dest="output_format",
        help="Output format (default: text).",
    )
    tp.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output file path. Prints to stdout if omitted.",
    )

    # -- preload -----------------------------------------------------
    pp = sub.add_parser(
        "preload",
        help="Download and cache models for later use.",
    )
    pp.add_argument(
        "models",
        nargs="+",
        help="Model names/sizes to preload.",
    )
    pp.add_argument(
        "-b",
        "--backend",
        default="whisper",
        choices=["whisper", "parakeet"],
        help="Transcription backend (default: whisper).",
    )

    args = parser.parse_args(argv)

    if args.command == "preload":
        _run_preload(args)
    elif args.command == "transcribe":
        _run_transcribe(args)
    else:
        parser.print_help()
        sys.exit(1)


def _run_preload(args: argparse.Namespace) -> None:
    try:
        steno.preload(args.models, backend=args.backend)
    except steno.BackendNotInstalled as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


def _run_transcribe(args: argparse.Namespace) -> None:
    fmt = steno.OutputFormat(args.output_format)

    try:
        result = steno.transcribe(
            args.audio,
            backend=args.backend,
            model=args.model,
            language=args.language,
            output=fmt,
        )
    except steno.BackendNotInstalled as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except steno.TranscriptionError as exc:
        print(f"Transcription failed: {exc}", file=sys.stderr)
        sys.exit(1)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    output_text = _format_output(result, fmt)

    if args.output:
        Path(args.output).write_text(output_text)
    else:
        print(output_text, end="")


def _format_output(
    result: steno.Transcript, fmt: steno.OutputFormat
) -> str:
    if fmt == steno.OutputFormat.TEXT:
        return result.text + "\n"
    if fmt == steno.OutputFormat.SRT:
        return result.srt
    # WORDS
    lines = []
    for w in result.words:
        lines.append(f"{w.start:.3f}\t{w.end:.3f}\t{w.text}")
    return "\n".join(lines) + "\n"
