"""faster-whisper backend."""

from __future__ import annotations

from pathlib import Path

from faster_whisper import WhisperModel

from steno._base import Backend, BackendResult
from steno._types import Word

_DEFAULT_MODEL = "base"


class WhisperBackend(Backend):
    def transcribe(
        self,
        audio: Path,
        *,
        model: str,
        language: str,
    ) -> BackendResult:
        model_name = model or _DEFAULT_MODEL
        whisper = WhisperModel(model_name)
        segments, info = whisper.transcribe(
            str(audio),
            language=language,
            word_timestamps=True,
        )

        words: list[Word] = []
        text_parts: list[str] = []
        for segment in segments:
            text_parts.append(segment.text)
            if segment.words:
                for w in segment.words:
                    words.append(
                        Word(
                            text=w.word.strip(),
                            start=w.start,
                            end=w.end,
                        )
                    )

        return BackendResult(
            text=" ".join(text_parts).strip(),
            words=tuple(words),
            language=info.language,
            duration=info.duration,
        )

    def preload(self, model: str) -> None:
        WhisperModel(model or _DEFAULT_MODEL)
