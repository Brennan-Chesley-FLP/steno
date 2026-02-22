"""Tests for the Parakeet backend (mocked)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from steno._base import BackendResult
from steno._errors import TranscriptionError
from steno._parakeet import ParakeetBackend
from steno._types import Word


def _make_mocks(duration: float = 1.0):
    """Build mock nemo_asr and soundfile objects."""
    mock_result = SimpleNamespace(
        text="hello world",
        timestamp={
            "word": [
                {
                    "word": "hello",
                    "start_offset": 0.0,
                    "end_offset": 0.5,
                },
                {
                    "word": "world",
                    "start_offset": 0.6,
                    "end_offset": 1.0,
                },
            ]
        },
    )

    mock_model = MagicMock()
    mock_model.transcribe.return_value = [mock_result]

    # Build nemo_asr mock with concrete attribute chain so
    # `import nemo.collections.asr as nemo_asr` resolves.
    mock_nemo_asr = MagicMock()
    mock_nemo_asr.models.ASRModel.from_pretrained.return_value = (
        mock_model
    )
    mock_nemo = MagicMock()
    mock_nemo_collections = MagicMock()
    mock_nemo.collections = mock_nemo_collections
    mock_nemo_collections.asr = mock_nemo_asr

    mock_sf = MagicMock()
    mock_sf.info.return_value = SimpleNamespace(
        duration=duration
    )

    modules = {
        "nemo": mock_nemo,
        "nemo.collections": mock_nemo_collections,
        "nemo.collections.asr": mock_nemo_asr,
        "soundfile": mock_sf,
    }
    return modules, mock_model, mock_sf


class TestParakeetBackend:
    def test_transcribe_returns_backend_result(
        self, tmp_path
    ):
        modules, _, _ = _make_mocks(duration=1.0)
        audio = tmp_path / "test.wav"
        audio.touch()

        with patch.dict("sys.modules", modules):
            backend = ParakeetBackend()
            result = backend.transcribe(
                audio, model="", language="en"
            )

        assert isinstance(result, BackendResult)
        assert result.text == "hello world"
        assert len(result.words) == 2
        assert result.words[0] == Word(
            text="hello", start=0.0, end=0.5
        )
        assert result.language == "en"
        assert result.duration == 1.0

    def test_rejects_unsupported_format(self, tmp_path):
        audio = tmp_path / "test.mp3"
        audio.touch()

        backend = ParakeetBackend()
        with pytest.raises(
            TranscriptionError, match="WAV or FLAC"
        ):
            backend.transcribe(
                audio, model="", language="en"
            )

    def test_switches_attention_for_long_audio(
        self, tmp_path
    ):
        modules, mock_model, _ = _make_mocks(
            duration=30 * 60
        )
        audio = tmp_path / "test.flac"
        audio.touch()

        with patch.dict("sys.modules", modules):
            backend = ParakeetBackend()
            backend.transcribe(
                audio, model="", language="en"
            )

        mock_model.change_attention_model.assert_called_once_with(
            self_attention_model="rel_pos_local_attn",
            att_context_size=[256, 256],
        )

    def test_no_attention_switch_for_short_audio(
        self, tmp_path
    ):
        modules, mock_model, _ = _make_mocks(duration=1.0)
        audio = tmp_path / "test.wav"
        audio.touch()

        with patch.dict("sys.modules", modules):
            backend = ParakeetBackend()
            backend.transcribe(
                audio, model="", language="en"
            )

        mock_model.change_attention_model.assert_not_called()
