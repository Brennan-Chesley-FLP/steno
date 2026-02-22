"""Tests for the Whisper backend (mocked)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from steno._base import BackendResult
from steno._types import Word


@pytest.fixture
def mock_whisper_model():
    """Return a mock WhisperModel class and configure its output."""
    mock_word_1 = SimpleNamespace(
        word=" hello", start=0.0, end=0.5
    )
    mock_word_2 = SimpleNamespace(
        word=" world", start=0.6, end=1.0
    )
    mock_segment = SimpleNamespace(
        text=" hello world",
        words=[mock_word_1, mock_word_2],
    )
    mock_info = SimpleNamespace(language="en", duration=1.0)

    mock_cls = MagicMock()
    mock_instance = MagicMock()
    mock_instance.transcribe.return_value = (
        iter([mock_segment]),
        mock_info,
    )
    mock_cls.return_value = mock_instance

    return mock_cls, mock_instance


class TestWhisperBackend:
    def test_transcribe_returns_backend_result(
        self, mock_whisper_model, tmp_path
    ):
        mock_cls, _ = mock_whisper_model
        audio = tmp_path / "test.wav"
        audio.touch()

        with patch(
            "steno._whisper.WhisperModel", mock_cls
        ):
            from steno._whisper import WhisperBackend

            backend = WhisperBackend()
            result = backend.transcribe(
                audio, model="base", language="en"
            )

        assert isinstance(result, BackendResult)
        assert result.text == "hello world"
        assert len(result.words) == 2
        assert result.words[0] == Word(
            text="hello", start=0.0, end=0.5
        )
        assert result.words[1] == Word(
            text="world", start=0.6, end=1.0
        )
        assert result.language == "en"
        assert result.duration == 1.0

    def test_uses_default_model(
        self, mock_whisper_model, tmp_path
    ):
        mock_cls, _ = mock_whisper_model
        audio = tmp_path / "test.wav"
        audio.touch()

        with patch(
            "steno._whisper.WhisperModel", mock_cls
        ):
            from steno._whisper import WhisperBackend

            backend = WhisperBackend()
            backend.transcribe(
                audio, model="", language="en"
            )

        mock_cls.assert_called_with("base")

    def test_passes_language(
        self, mock_whisper_model, tmp_path
    ):
        mock_cls, mock_instance = mock_whisper_model
        audio = tmp_path / "test.wav"
        audio.touch()

        with patch(
            "steno._whisper.WhisperModel", mock_cls
        ):
            from steno._whisper import WhisperBackend

            backend = WhisperBackend()
            backend.transcribe(
                audio, model="base", language="fr"
            )

        mock_instance.transcribe.assert_called_once_with(
            str(audio),
            language="fr",
            word_timestamps=True,
        )

    def test_handles_segments_without_words(
        self, tmp_path
    ):
        mock_segment = SimpleNamespace(
            text=" hello", words=None
        )
        mock_info = SimpleNamespace(
            language="en", duration=0.5
        )

        mock_cls = MagicMock()
        mock_instance = MagicMock()
        mock_instance.transcribe.return_value = (
            iter([mock_segment]),
            mock_info,
        )
        mock_cls.return_value = mock_instance

        audio = tmp_path / "test.wav"
        audio.touch()

        with patch(
            "steno._whisper.WhisperModel", mock_cls
        ):
            from steno._whisper import WhisperBackend

            backend = WhisperBackend()
            result = backend.transcribe(
                audio, model="base", language="en"
            )

        assert result.text == "hello"
        assert result.words == ()
