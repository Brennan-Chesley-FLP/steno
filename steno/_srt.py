"""SRT subtitle formatting."""

from __future__ import annotations

from steno._types import Word


def format_srt(
    words: tuple[Word, ...],
    *,
    max_words_per_line: int = 8,
    max_duration: float = 5.0,
) -> str:
    """Group words into subtitle cues and format as SRT.

    Groups words into lines of at most *max_words_per_line* words
    or *max_duration* seconds, whichever limit is hit first.
    """
    if not words:
        return ""

    cues: list[str] = []
    group: list[Word] = []
    group_start = 0.0

    for word in words:
        if not group:
            group_start = word.start

        would_exceed_duration = (
            group and (word.end - group_start) >= max_duration
        )
        if would_exceed_duration:
            cues.append(
                _format_cue(len(cues) + 1, group_start, group)
            )
            group = []
            group_start = word.start

        group.append(word)

        if len(group) >= max_words_per_line:
            cues.append(
                _format_cue(len(cues) + 1, group_start, group)
            )
            group = []

    if group:
        cues.append(_format_cue(len(cues) + 1, group_start, group))

    return "\n".join(cues) + "\n"


def _format_cue(
    index: int, start: float, words: list[Word]
) -> str:
    end = words[-1].end
    text = " ".join(w.text for w in words)
    return f"{index}\n{_ts(start)} --> {_ts(end)}\n{text}\n"


def _ts(seconds: float) -> str:
    """Format seconds as SRT timestamp: HH:MM:SS,mmm."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds % 1) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
