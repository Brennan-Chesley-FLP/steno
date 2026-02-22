"""Tests for data models."""

from steno._types import OutputFormat, Transcript, Word


class TestWord:
    def test_fields(self):
        w = Word(text="hello", start=1.0, end=1.5)
        assert w.text == "hello"
        assert w.start == 1.0
        assert w.end == 1.5

    def test_frozen(self):
        w = Word(text="hi", start=0.0, end=0.1)
        try:
            w.text = "bye"  # type: ignore[misc]
            raise AssertionError("Should be frozen")
        except AttributeError:
            pass


class TestTranscript:
    def test_defaults(self):
        t = Transcript(text="hello world")
        assert t.text == "hello world"
        assert t.words == ()
        assert t.srt == ""
        assert t.language == ""
        assert t.duration == 0.0

    def test_with_words(self):
        words = (
            Word(text="hello", start=0.0, end=0.5),
            Word(text="world", start=0.6, end=1.0),
        )
        t = Transcript(text="hello world", words=words)
        assert len(t.words) == 2
        assert t.words[0].text == "hello"


class TestOutputFormat:
    def test_values(self):
        assert OutputFormat.TEXT.value == "text"
        assert OutputFormat.WORDS.value == "words"
        assert OutputFormat.SRT.value == "srt"

    def test_from_string(self):
        assert OutputFormat("text") is OutputFormat.TEXT
        assert OutputFormat("words") is OutputFormat.WORDS
        assert OutputFormat("srt") is OutputFormat.SRT
