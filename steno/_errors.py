"""Exception hierarchy for steno."""


class StenoError(Exception):
    """Base exception for all steno errors."""


class BackendNotInstalled(StenoError, ImportError):
    """Raised when a backend's dependencies are not installed."""


class TranscriptionError(StenoError, RuntimeError):
    """Raised when transcription fails."""
