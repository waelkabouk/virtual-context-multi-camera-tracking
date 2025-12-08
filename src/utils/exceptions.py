"""Custom exceptions for the application."""


class VideoLoadError(Exception):
    """Raised when video file cannot be loaded."""
    pass


class ModelLoadError(Exception):
    """Raised when model file cannot be loaded."""
    pass


class ProcessingError(Exception):
    """Raised when video processing fails."""
    pass


class ConfigError(Exception):
    """Raised when configuration is invalid or missing."""
    pass


class ValidationError(Exception):
    """Raised when input validation fails."""
    pass


