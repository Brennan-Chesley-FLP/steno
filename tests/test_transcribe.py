"""Tests for the top-level transcribe() function."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

import steno
from steno._base import BackendResult
from steno._types import OutputFormat, Word


@pytest.fixture
def fake_backend_result():
    return BackendResult(
        text="hello world",
        words=(
            Word(text="hello", start=0.0, end=0.5),
            Word(text="world", start=0.6, end=1.0),
        ),
        language="en",
        duration=1.0,
    )


@pytest.fixture
def mock_backend(fake_backend_result):
    backend = MagicMock()
    backend.transcribe.return_value = fake_backend_result
    return backend


class TestTranscribe:
    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            steno.transcribe("/nonexistent/audio.wav")

    def test_unknown_backend(self, tmp_path):
        audio = tmp_path / "test.wav"
        audio.touch()
        with pytest.raises(ValueError, match="Unknown backend"):
            steno.transcribe(audio, backend="invalid")

    def test_text_output(self, mock_backend, tmp_path):
        audio = tmp_path / "test.wav"
        audio.touch()

        with patch(
            "steno._get_backend", return_value=mock_backend
        ):
            result = steno.transcribe(
                audio, output=OutputFormat.TEXT
            )

        assert result.text == "hello world"
        assert result.words == ()
        assert result.srt == ""

    def test_words_output(self, mock_backend, tmp_path):
        audio = tmp_path / "test.wav"
        audio.touch()

        with patch(
            "steno._get_backend", return_value=mock_backend
        ):
            result = steno.transcribe(
                audio, output=OutputFormat.WORDS
            )

        assert result.text == "hello world"
        assert len(result.words) == 2
        assert result.words[0].text == "hello"
        assert result.srt == ""

    def test_srt_output(self, mock_backend, tmp_path):
        audio = tmp_path / "test.wav"
        audio.touch()

        with patch(
            "steno._get_backend", return_value=mock_backend
        ):
            result = steno.transcribe(
                audio, output=OutputFormat.SRT
            )

        assert result.text == "hello world"
        assert len(result.words) == 2
        assert result.srt != ""
        assert "00:00:00,000" in result.srt
        assert "hello world" in result.srt

    def test_backend_exception_wrapped(
        self, tmp_path
    ):
        audio = tmp_path / "test.wav"
        audio.touch()

        backend = MagicMock()
        backend.transcribe.side_effect = RuntimeError(
            "GPU error"
        )

        with (
            patch(
                "steno._get_backend", return_value=backend
            ),
            pytest.raises(
                steno.TranscriptionError, match="GPU error"
            ),
        ):
            steno.transcribe(audio)

    def test_passes_params_to_backend(
        self, mock_backend, tmp_path
    ):
        audio = tmp_path / "test.wav"
        audio.touch()

        with patch(
            "steno._get_backend", return_value=mock_backend
        ):
            steno.transcribe(
                audio,
                model="large-v3",
                language="fr",
            )

        mock_backend.transcribe.assert_called_once()
        call_kwargs = (
            mock_backend.transcribe.call_args
        )
        assert call_kwargs.kwargs["model"] == "large-v3"
        assert call_kwargs.kwargs["language"] == "fr"

    def test_defaults(self, mock_backend, tmp_path):
        audio = tmp_path / "test.wav"
        audio.touch()

        with patch(
            "steno._get_backend", return_value=mock_backend
        ) as mock_get:
            steno.transcribe(audio)

        mock_get.assert_called_with("whisper")


class TestPreload:
    def test_calls_backend_preload_for_each_model(self):
        mock_backend = MagicMock()
        with patch(
            "steno._get_backend", return_value=mock_backend
        ) as mock_get:
            steno.preload(["base", "large-v3"])

        mock_get.assert_called_with("whisper")
        assert mock_backend.preload.call_count == 2
        mock_backend.preload.assert_any_call("base")
        mock_backend.preload.assert_any_call("large-v3")

    def test_uses_specified_backend(self):
        mock_backend = MagicMock()
        with patch(
            "steno._get_backend", return_value=mock_backend
        ) as mock_get:
            steno.preload(
                ["nvidia/parakeet-tdt-0.6b-v3"],
                backend="parakeet",
            )

        mock_get.assert_called_with("parakeet")
        mock_backend.preload.assert_called_once_with(
            "nvidia/parakeet-tdt-0.6b-v3"
        )

    def test_empty_list_is_noop(self):
        mock_backend = MagicMock()
        with patch(
            "steno._get_backend", return_value=mock_backend
        ):
            steno.preload([])

        mock_backend.preload.assert_not_called()

    def test_unknown_backend_raises(self):
        with pytest.raises(ValueError, match="Unknown backend"):
            steno.preload(["base"], backend="bogus")


class TestGetBackend:
    def test_unknown_raises_value_error(self):
        with pytest.raises(ValueError, match="Unknown backend"):
            steno._get_backend("bogus")

    def test_whisper_import_error(self):
        with (
            patch.dict(
                "sys.modules", {"faster_whisper": None}
            ),
            pytest.raises(steno.BackendNotInstalled),
        ):
            steno._get_backend("whisper")

    def test_parakeet_returns_backend(self):
        # _parakeet module imports fine (nemo is lazy)
        backend = steno._get_backend("parakeet")
        from steno._parakeet import ParakeetBackend

        assert isinstance(backend, ParakeetBackend)
