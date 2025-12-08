"""Input validation utilities."""

from pathlib import Path
from typing import Optional
import numpy as np
from .exceptions import ValidationError, VideoLoadError, ModelLoadError


def validate_video_path(path: str) -> Path:
    """
    Validate and sanitize video file path.
    
    Args:
        path: Path to video file as string
        
    Returns:
        Resolved Path object
        
    Raises:
        VideoLoadError: If path is invalid or file doesn't exist
        ValidationError: If file format is not supported
    """
    if not path or not isinstance(path, str):
        raise VideoLoadError(f"Invalid video path: {path}")
    
    video_path = Path(path).resolve()
    
    if not video_path.exists():
        raise VideoLoadError(f"Video file not found: {path}")
    
    if not video_path.is_file():
        raise VideoLoadError(f"Path is not a file: {path}")
    
    # Check file extension
    supported_formats = ['.mp4', '.avi', '.mkv', '.mov', '.wmv']
    if video_path.suffix.lower() not in supported_formats:
        raise ValidationError(
            f"Unsupported video format: {video_path.suffix}. "
            f"Supported formats: {', '.join(supported_formats)}"
        )
    
    return video_path


def validate_model_path(path: str) -> Path:
    """
    Validate model file path.
    
    Args:
        path: Path to model file as string
        
    Returns:
        Resolved Path object
        
    Raises:
        ModelLoadError: If path is invalid or file doesn't exist
    """
    if not path or not isinstance(path, str):
        raise ModelLoadError(f"Invalid model path: {path}")
    
    model_path = Path(path).resolve()
    
    if not model_path.exists():
        raise ModelLoadError(f"Model file not found: {path}")
    
    if not model_path.is_file():
        raise ModelLoadError(f"Path is not a file: {path}")
    
    if model_path.suffix.lower() != '.pt':
        raise ModelLoadError(f"Model file must have .pt extension: {path}")
    
    return model_path


def validate_frame_dimensions(frame: np.ndarray) -> bool:
    """
    Validate frame dimensions.
    
    Args:
        frame: Frame as numpy array
        
    Returns:
        True if valid
        
    Raises:
        ValidationError: If frame is invalid
    """
    if frame is None:
        raise ValidationError("Frame is None")
    
    if not isinstance(frame, np.ndarray):
        raise ValidationError(f"Frame must be numpy array, got {type(frame)}")
    
    if frame.size == 0:
        raise ValidationError("Frame is empty")
    
    if len(frame.shape) != 3:
        raise ValidationError(f"Frame must be 3D array (H, W, C), got shape {frame.shape}")
    
    height, width, channels = frame.shape
    if height <= 0 or width <= 0:
        raise ValidationError(f"Invalid frame dimensions: {height}x{width}")
    
    if channels not in [1, 3, 4]:
        raise ValidationError(f"Frame must have 1, 3, or 4 channels, got {channels}")
    
    return True


def validate_roi_coordinates(x: int, y: int, w: int, h: int, max_w: int, max_h: int) -> bool:
    """
    Validate ROI coordinates.
    
    Args:
        x: X coordinate
        y: Y coordinate
        w: Width
        h: Height
        max_w: Maximum width
        max_h: Maximum height
        
    Returns:
        True if valid
        
    Raises:
        ValidationError: If coordinates are invalid
    """
    if x < 0 or y < 0:
        raise ValidationError(f"ROI coordinates must be non-negative: x={x}, y={y}")
    
    if w <= 0 or h <= 0:
        raise ValidationError(f"ROI dimensions must be positive: w={w}, h={h}")
    
    if x + w > max_w:
        raise ValidationError(
            f"ROI extends beyond width: x={x}, w={w}, max_w={max_w}"
        )
    
    if y + h > max_h:
        raise ValidationError(
            f"ROI extends beyond height: y={y}, h={h}, max_h={max_h}"
        )
    
    return True

