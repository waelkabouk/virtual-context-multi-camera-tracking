"""Frame annotation utilities."""

import colorsys
from functools import lru_cache
from typing import Tuple
import cv2
import cvzone
import numpy as np
from ..utils.constants import (
    PENDING_COLOR, CENTER_POINT_RADIUS, CORNER_RECT_LENGTH,
    CORNER_RECT_THICKNESS, CORNER_LINE_THICKNESS, TEXT_SCALE, TEXT_THICKNESS, TEXT_OFFSET,
    DEFAULT_TEXT_OFFSET_Y
)


@lru_cache(maxsize=4096)
def id_color(track_id: int) -> Tuple[int, int, int]:
    """
    Get the BGR color of a vehicle, the same in every view.

    Consecutive IDs are a golden angle apart in hue, so neighbours look different.
    """
    if track_id <= 0:
        return PENDING_COLOR
    red, green, blue = colorsys.hsv_to_rgb(track_id * 0.618034 % 1.0, (0.85, 0.55)[track_id // 8 % 2], 1.0)
    return int(blue * 255), int(green * 255), int(red * 255)


class FrameAnnotator:
    """Frame annotator for drawing detection results."""
    
    def draw_bounding_box(
        self,
        frame: np.ndarray,
        x1: int,
        y1: int,
        w: int,
        h: int,
        track_id: int
    ) -> np.ndarray:
        """
        Draw bounding box with track ID.
        
        Args:
            frame: Input frame
            x1: Top-left x coordinate
            y1: Top-left y coordinate
            w: Width
            h: Height
            track_id: Tracking ID
            
        Returns:
            Annotated frame
        """
        color = id_color(track_id)
        cvzone.cornerRect(
            frame,
            (x1, y1, w, h),
            l=CORNER_RECT_LENGTH,
            t=CORNER_LINE_THICKNESS,
            rt=CORNER_RECT_THICKNESS,
            colorR=color,
            colorC=color
        )
        
        if track_id <= 0:
            return frame  # identity not decided yet
        
        blue, green, red = color
        bright = 0.114 * blue + 0.587 * green + 0.299 * red > 110
        cvzone.putTextRect(
            frame,
            f' {track_id}',
            (max(0, x1), max(DEFAULT_TEXT_OFFSET_Y, y1)),
            scale=TEXT_SCALE,
            thickness=TEXT_THICKNESS,
            offset=TEXT_OFFSET,
            colorT=(0, 0, 0) if bright else (255, 255, 255),
            colorR=color
        )
        
        return frame
    
    def draw_center_point(
        self,
        frame: np.ndarray,
        cx: int,
        cy: int,
        color: Tuple[int, int, int],
        radius: int = CENTER_POINT_RADIUS
    ) -> np.ndarray:
        """
        Draw center point.
        
        Args:
            frame: Input frame
            cx: Center x coordinate
            cy: Center y coordinate
            color: BGR color
            radius: Point radius
            
        Returns:
            Annotated frame
        """
        cv2.circle(frame, (cx, cy), radius, color, cv2.FILLED)
        return frame
    
    def draw_detection(
        self,
        frame: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        track_id: int
    ) -> np.ndarray:
        """
        Draw complete detection (box + center point).
        
        Args:
            frame: Input frame
            x1: Top-left x coordinate
            y1: Top-left y coordinate
            x2: Bottom-right x coordinate
            y2: Bottom-right y coordinate
            track_id: Tracking ID
            
        Returns:
            Annotated frame
        """
        w = x2 - x1
        h = y2 - y1
        
        self.draw_bounding_box(frame, x1, y1, w, h, track_id)
        
        cx = x1 + w // 2
        cy = y1 + h // 2
        self.draw_center_point(frame, cx, cy, id_color(track_id))
        
        return frame

