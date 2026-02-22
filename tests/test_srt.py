"""Tests for SRT formatting."""

from steno._srt import format_srt
from steno._types import Word


def _words(*specs: tuple[str, float, float]) -> tuple[Word, ...]:
    return tuple(Word(text=t, start=s, end=e) for t, s, e in specs)


class TestFormatSrt:
    def test_empty(self):
        assert format_srt(()) == ""

    def test_single_word(self):
        words = _words(("hello", 0.0, 0.5))
        result = format_srt(words)
        assert "1\n" in result
        assert "00:00:00,000 --> 00:00:00,500" in result
        assert "hello" in result

    def test_respects_max_words_per_line(self):
        words = _words(
            ("one", 0.0, 0.1),
            ("two", 0.1, 0.2),
            ("three", 0.2, 0.3),
            ("four", 0.3, 0.4),
        )
        result = format_srt(words, max_words_per_line=2)
        # Should produce 2 cues
        assert "1\n" in result
        assert "2\n" in result

    def test_respects_max_duration(self):
        words = _words(
            ("start", 0.0, 0.5),
            ("end", 5.0, 6.0),
        )
        result = format_srt(words, max_duration=3.0)
        # Second word exceeds 3s from start, so should split
        assert "2\n" in result

    def test_timestamp_formatting(self):
        words = _words(("test", 3661.5, 3662.0))
        result = format_srt(words)
        # 3661.5s = 1h 1m 1.5s
        assert "01:01:01,500" in result

    def test_groups_words_into_cue_text(self):
        words = _words(
            ("hello", 0.0, 0.5),
            ("world", 0.6, 1.0),
        )
        result = format_srt(words, max_words_per_line=10)
        assert "hello world" in result

    def test_cue_numbering(self):
        words = _words(
            ("a", 0.0, 0.1),
            ("b", 0.2, 0.3),
            ("c", 0.4, 0.5),
        )
        result = format_srt(words, max_words_per_line=1)
        lines = result.strip().split("\n")
        # Each cue is 3 lines + blank separator
        cue_numbers = [
            line for line in lines if line.strip().isdigit()
        ]
        assert cue_numbers == ["1", "2", "3"]
