"""Tests for the CLI."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from steno._cli import _format_output, main
from steno._types import OutputFormat, Transcript, Word


@pytest.fixture
def sample_transcript():
    return Transcript(
        text="hello world",
        words=(
            Word(text="hello", start=0.0, end=0.5),
            Word(text="world", start=0.6, end=1.0),
        ),
        srt=(
            "1\n00:00:00,000 --> 00:00:01,000\n"
            "hello world\n\n"
        ),
        language="en",
        duration=1.0,
    )


class TestFormatOutput:
    def test_text(self, sample_transcript):
        result = _format_output(
            sample_transcript, OutputFormat.TEXT
        )
        assert result == "hello world\n"

    def test_srt(self, sample_transcript):
        result = _format_output(
            sample_transcript, OutputFormat.SRT
        )
        assert "00:00:00,000" in result

    def test_words(self, sample_transcript):
        result = _format_output(
            sample_transcript, OutputFormat.WORDS
        )
        lines = result.strip().split("\n")
        assert len(lines) == 2
        assert lines[0] == "0.000\t0.500\thello"
        assert lines[1] == "0.600\t1.000\tworld"


class TestTranscribeCLI:
    def test_file_not_found(self, capsys):
        with pytest.raises(SystemExit) as exc_info:
            main(["transcribe", "/nonexistent/file.wav"])
        assert exc_info.value.code == 1
        captured = capsys.readouterr()
        assert "Error" in captured.err

    def test_text_to_stdout(
        self, sample_transcript, tmp_path, capsys
    ):
        audio = tmp_path / "test.wav"
        audio.touch()

        with patch(
            "steno.transcribe",
            return_value=sample_transcript,
        ):
            main(["transcribe", str(audio)])

        captured = capsys.readouterr()
        assert captured.out == "hello world\n"

    def test_output_to_file(
        self, sample_transcript, tmp_path
    ):
        audio = tmp_path / "test.wav"
        audio.touch()
        out_file = tmp_path / "out.txt"

        with patch(
            "steno.transcribe",
            return_value=sample_transcript,
        ):
            main([
                "transcribe", str(audio),
                "-o", str(out_file),
            ])

        assert out_file.read_text() == "hello world\n"

    def test_format_flag(
        self, sample_transcript, tmp_path, capsys
    ):
        audio = tmp_path / "test.wav"
        audio.touch()

        with patch(
            "steno.transcribe",
            return_value=sample_transcript,
        ) as mock_transcribe:
            main(["transcribe", str(audio), "-f", "srt"])

        call_kwargs = mock_transcribe.call_args
        assert call_kwargs.kwargs["output"] == OutputFormat.SRT

    def test_backend_flag(
        self, sample_transcript, tmp_path
    ):
        audio = tmp_path / "test.wav"
        audio.touch()

        with patch(
            "steno.transcribe",
            return_value=sample_transcript,
        ) as mock_transcribe:
            main([
                "transcribe", str(audio),
                "-b", "parakeet",
            ])

        call_kwargs = mock_transcribe.call_args
        assert call_kwargs.kwargs["backend"] == "parakeet"

    def test_language_flag(
        self, sample_transcript, tmp_path
    ):
        audio = tmp_path / "test.wav"
        audio.touch()

        with patch(
            "steno.transcribe",
            return_value=sample_transcript,
        ) as mock_transcribe:
            main(["transcribe", str(audio), "-l", "fr"])

        call_kwargs = mock_transcribe.call_args
        assert call_kwargs.kwargs["language"] == "fr"

    def test_model_flag(
        self, sample_transcript, tmp_path
    ):
        audio = tmp_path / "test.wav"
        audio.touch()

        with patch(
            "steno.transcribe",
            return_value=sample_transcript,
        ) as mock_transcribe:
            main([
                "transcribe", str(audio),
                "-m", "large-v3",
            ])

        call_kwargs = mock_transcribe.call_args
        assert call_kwargs.kwargs["model"] == "large-v3"


class TestPreloadCLI:
    def test_preloads_models(self):
        with patch("steno.preload") as mock_preload:
            main(["preload", "base", "large-v3"])

        mock_preload.assert_called_once_with(
            ["base", "large-v3"], backend="whisper"
        )

    def test_preload_with_backend(self):
        with patch("steno.preload") as mock_preload:
            main([
                "preload",
                "nvidia/parakeet-tdt-0.6b-v3",
                "-b", "parakeet",
            ])

        mock_preload.assert_called_once_with(
            ["nvidia/parakeet-tdt-0.6b-v3"],
            backend="parakeet",
        )

    def test_no_command_exits(self, capsys):
        with pytest.raises(SystemExit) as exc_info:
            main([])
        assert exc_info.value.code == 1
