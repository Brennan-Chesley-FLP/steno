"""steno -- audio transcription with pluggable backends."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from steno._errors import (
    BackendNotInstalled,
    StenoError,
    TranscriptionError,
)
from steno._types import OutputFormat, Transcript, Word

__all__ = [
    "preload",
    "transcribe",
    "OutputFormat",
    "Transcript",
    "Word",
    "StenoError",
    "BackendNotInstalled",
    "TranscriptionError",
]


def preload(
    models: Sequence[str],
    *,
    backend: str = "whisper",
) -> None:
    """Download and cache models for later use.

    Args:
        models: Model names/sizes to preload, e.g.
            ``["base", "large-v3"]``.
        backend: ``"whisper"`` or ``"parakeet"``.
    """
    engine = _get_backend(backend)
    for model in models:
        engine.preload(model)


def transcribe(
    audio: str | os.PathLike[str],
    *,
    backend: str = "whisper",
    model: str | None = None,
    language: str = "en",
    output: OutputFormat = OutputFormat.TEXT,
) -> Transcript:
    """Transcribe an audio file.

    Args:
        audio: Path to the audio file.
        backend: ``"whisper"`` or ``"parakeet"``.
        model: Model name/size. Defaults differ per backend:
            whisper ``"base"``, parakeet
            ``"nvidia/parakeet-tdt-0.6b-v3"``.
        language: BCP-47 language code. Default ``"en"``.
        output: Desired output granularity.

    Returns:
        A :class:`Transcript` containing the text and, depending
        on *output*, word-level timestamps or SRT-formatted string.
    """
    audio_path = Path(audio)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    engine = _get_backend(backend)

    try:
        raw = engine.transcribe(
            audio_path,
            model=model or "",
            language=language,
        )
    except (BackendNotInstalled, FileNotFoundError, ValueError):
        raise
    except Exception as exc:
        raise TranscriptionError(str(exc)) from exc

    srt_text = ""
    if output == OutputFormat.SRT:
        from steno._srt import format_srt

        srt_text = format_srt(raw.words)

    return Transcript(
        text=raw.text,
        words=(
            raw.words
            if output in (OutputFormat.WORDS, OutputFormat.SRT)
            else ()
        ),
        srt=srt_text,
        language=raw.language,
        duration=raw.duration,
    )


def _get_backend(name: str):  # type: ignore[no-untyped-def]
    """Lazily import and return the requested backend."""
    if name == "whisper":
        try:
            from steno._whisper import WhisperBackend
        except ImportError as err:
            raise BackendNotInstalled(
                "Install the whisper extra: "
                "pip install steno[whisper]"
            ) from err
        return WhisperBackend()

    if name == "parakeet":
        try:
            from steno._parakeet import ParakeetBackend
        except ImportError as err:
            raise BackendNotInstalled(
                "Install the parakeet extra: "
                "pip install steno[parakeet]"
            ) from err
        return ParakeetBackend()

    raise ValueError(
        f"Unknown backend {name!r}. Choose 'whisper' or 'parakeet'."
    )
