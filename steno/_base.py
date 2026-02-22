"""Abstract base class for transcription backends."""

from __future__ import annotations

import abc
from dataclasses import dataclass
from pathlib import Path

from steno._types import Word


class Backend(abc.ABC):
    """Interface that each transcription backend must implement."""

    @abc.abstractmethod
    def transcribe(
        self,
        audio: Path,
        *,
        model: str,
        language: str,
    ) -> BackendResult:
        """Run transcription and return normalized results."""
        ...

    @abc.abstractmethod
    def preload(self, model: str) -> None:
        """Download and cache a model for later use."""
        ...


@dataclass(frozen=True, slots=True)
class BackendResult:
    """Normalized result from any backend."""

    text: str
    words: tuple[Word, ...]
    language: str
    duration: float
