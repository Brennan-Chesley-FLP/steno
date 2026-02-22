"""Data models for transcription results."""

from __future__ import annotations

import enum
from dataclasses import dataclass


class OutputFormat(enum.Enum):
    """What level of detail to include in the transcript."""

    TEXT = "text"
    WORDS = "words"
    SRT = "srt"


@dataclass(frozen=True, slots=True)
class Word:
    """A single word with its time boundaries (in seconds)."""

    text: str
    start: float
    end: float


@dataclass(frozen=True, slots=True)
class Transcript:
    """Result of a transcription.

    Always contains ``text``. Contains ``words`` when output format
    is WORDS or SRT. Contains ``srt`` when output format is SRT.
    """

    text: str
    words: tuple[Word, ...] = ()
    srt: str = ""
    language: str = ""
    duration: float = 0.0
