"""NVIDIA NeMo Parakeet backend."""

from __future__ import annotations

from pathlib import Path

from steno._base import Backend, BackendResult
from steno._errors import TranscriptionError
from steno._types import Word

_DEFAULT_MODEL = "nvidia/parakeet-tdt-0.6b-v3"
_SUPPORTED_EXTENSIONS = {".wav", ".flac"}
# Parakeet full-attention limit is ~24 minutes; use local attention above.
_LONG_AUDIO_THRESHOLD_SECONDS = 24 * 60


class ParakeetBackend(Backend):
    def transcribe(
        self,
        audio: Path,
        *,
        model: str,
        language: str,
    ) -> BackendResult:
        if audio.suffix.lower() not in _SUPPORTED_EXTENSIONS:
            raise TranscriptionError(
                f"Parakeet requires WAV or FLAC files, "
                f"got '{audio.suffix}'"
            )

        import nemo.collections.asr as nemo_asr
        import soundfile as sf

        model_name = model or _DEFAULT_MODEL
        asr_model = nemo_asr.models.ASRModel.from_pretrained(
            model_name=model_name
        )

        duration = _get_duration(audio, sf)
        if duration > _LONG_AUDIO_THRESHOLD_SECONDS:
            asr_model.change_attention_model(
                self_attention_model="rel_pos_local_attn",
                att_context_size=[256, 256],
            )

        output = asr_model.transcribe(
            [str(audio)],
            timestamps=True,
        )

        result = output[0]
        text: str = result.text

        words: list[Word] = []
        for stamp in result.timestamp.get("word", []):
            words.append(
                Word(
                    text=stamp["word"],
                    start=stamp["start_offset"],
                    end=stamp["end_offset"],
                )
            )

        return BackendResult(
            text=text,
            words=tuple(words),
            language=language,
            duration=duration,
        )


    def preload(self, model: str) -> None:
        import nemo.collections.asr as nemo_asr

        nemo_asr.models.ASRModel.from_pretrained(
            model_name=model or _DEFAULT_MODEL
        )


def _get_duration(audio: Path, sf) -> float:  # type: ignore[no-untyped-def]
    """Get audio duration in seconds using soundfile."""
    info = sf.info(str(audio))
    return info.duration
