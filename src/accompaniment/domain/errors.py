"""Domain-level errors."""


class DomainError(Exception):
    """Base class for invalid domain operations."""


class InvalidMelodyError(DomainError, ValueError):
    """Raised when a melody does not meet domain requirements."""


class UnsupportedStyleError(DomainError, ValueError):
    """Raised when a style is not supported."""


class GenerationError(DomainError, RuntimeError):
    """Raised when accompaniment generation cannot complete."""


class UploadValidationError(DomainError, ValueError):
    """Raised when an uploaded melody is invalid or outside documented limits."""


class GenerationQueueFullError(DomainError, RuntimeError):
    """Raised when the bounded generation queue has no available slot."""
