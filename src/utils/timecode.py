"""Conversion between frame numbers and mm:ss.sss time strings."""

import math
import re

# mm:ss with an optional decimal fraction, so "00:02.5" is two and a half seconds
TIMESTAMP_PATTERN = re.compile(r'(\d+):(\d{1,2}(?:\.\d+)?)', re.ASCII)

ROUNDING = 1e-6  # absorbs floating point noise such as 98.9999999 instead of 99


def parse_timestamp(timestamp: str) -> float:
    """
    Convert a time string to seconds.

    Args:
        timestamp: Timestamp string (mm:ss.sss)

    Returns:
        Seconds

    Raises:
        ValueError: If the format is wrong
    """
    match = TIMESTAMP_PATTERN.fullmatch(timestamp.strip())
    if match is None:
        raise ValueError(f"Invalid time '{timestamp}', use mm:ss.sss")
    return int(match.group(1)) * 60 + float(match.group(2))


def timestamp_to_frame(timestamp: str, fps: float) -> int:
    """Get the frame that is shown at a time (mm:ss.sss)."""
    return int(parse_timestamp(timestamp) * fps + ROUNDING)


def frame_to_timestamp(frame: int, fps: float) -> str:
    """
    Get the time of a frame as mm:ss.sss.

    Rounded up to the millisecond, so that timestamp_to_frame() returns the same frame.
    """
    milliseconds = math.ceil(frame * 1000 / fps - ROUNDING)
    seconds, milliseconds = divmod(milliseconds, 1000)
    return f"{seconds // 60:02}:{seconds % 60:02}.{milliseconds:03}"
