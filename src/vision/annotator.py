"""Frame annotation utilities."""

from typing import Tuple
import cv2
import cvzone
import numpy as np
from ..utils.constants import (
    DETECTION_COLOR, CENTER_POINT_RADIUS, CORNER_RECT_LENGTH,
    CORNER_RECT_THICKNESS, TEXT_SCALE, TEXT_THICKNESS, TEXT_OFFSET,
    DEFAULT_TEXT_OFFSET_Y
)


class FrameAnnotator:
    """Frame annotator for drawing detection results."""
    
    def __init__(self, color: Tuple[int, int, int] = DETECTION_COLOR):
        """
        Initialize frame annotator.
        
        Args:
            color: BGR color tuple for annotations
        """
        self.color = color
    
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
        cvzone.cornerRect(
            frame,
            (x1, y1, w, h),
            l=CORNER_RECT_LENGTH,
            rt=CORNER_RECT_THICKNESS,
            colorR=self.color
        )
        
        cvzone.putTextRect(
            frame,
            f' {track_id}',
            (max(0, x1), max(DEFAULT_TEXT_OFFSET_Y, y1)),
            scale=TEXT_SCALE,
            thickness=TEXT_THICKNESS,
            offset=TEXT_OFFSET
        )
        
        return frame
    
    def draw_center_point(
        self,
        frame: np.ndarray,
        cx: int,
        cy: int,
        radius: int = CENTER_POINT_RADIUS
    ) -> np.ndarray:
        """
        Draw center point.
        
        Args:
            frame: Input frame
            cx: Center x coordinate
            cy: Center y coordinate
            radius: Point radius
            
        Returns:
            Annotated frame
        """
        cv2.circle(frame, (cx, cy), radius, self.color, cv2.FILLED)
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
        self.draw_center_point(frame, cx, cy)
        
        return frame

