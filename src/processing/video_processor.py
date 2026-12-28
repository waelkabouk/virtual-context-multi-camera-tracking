"""Video processing utilities."""

from typing import List, Optional, Tuple
import cv2
import numpy as np
from ..utils.exceptions import ProcessingError
from ..utils.validators import validate_frame_dimensions


class VideoProcessor:
    """Video processing operations."""
    
    def __init__(self, source_width: int, source_height: int):
        """
        Initialize video processor.
        
        Args:
            source_width: Source video width
            source_height: Source video height
        """
        self.source_width = source_width
        self.source_height = source_height
    
    def normalize_frames(
        self,
        frames: List[np.ndarray],
        rois: List[Tuple[int, int, int, int]],
        target_height: int
    ) -> List[np.ndarray]:
        """
        Normalize frames by cropping to ROI and resizing.
        
        Args:
            frames: List of input frames
            rois: List of ROI tuples (x, y, width, height)
            target_height: Target height for output frames
            
        Returns:
            List of normalized frames
            
        Raises:
            ProcessingError: If normalization fails
        """
        if len(frames) != len(rois):
            raise ProcessingError(
                f"Frames and ROIs count mismatch: {len(frames)} vs {len(rois)}"
            )
        
        result_frames = []
        widths = self.normalized_widths(rois, target_height)
        
        for i, (frame, roi) in enumerate(zip(frames, rois)):
            try:
                validate_frame_dimensions(frame)
                
                x, y, width, height = roi
                
                # Resize to source dimensions first
                resized = cv2.resize(frame, (self.source_width, self.source_height))
                
                # Crop to ROI
                if (y + height <= resized.shape[0] and x + width <= resized.shape[1]):
                    cropped = resized[y:y + height, x:x + width]
                else:
                    raise ProcessingError(
                        f"ROI {roi} exceeds frame dimensions {resized.shape}"
                    )
                
                # Resize to target height maintaining aspect ratio
                normalized = cv2.resize(cropped, (widths[i], target_height))
                
                result_frames.append(normalized)
            
            except Exception as e:
                raise ProcessingError(f"Error normalizing frame {i}: {e}") from e
        
        return result_frames
    
    @staticmethod
    def normalized_widths(rois: List[Tuple[int, int, int, int]], target_height: int) -> List[int]:
        """
        Get the width of each view after normalize_frames().

        Args:
            rois: List of ROI tuples (x, y, width, height)
            target_height: Target height for output frames

        Returns:
            List of widths
        """
        return [int(width * (target_height / height)) for _, _, width, height in rois]

    @staticmethod
    def locate_in_view(
        box: Tuple[float, float, float, float],
        roi: Tuple[int, int, int, int],
        view_size: Tuple[int, int],
        offset: int = 0
    ) -> Optional[Tuple[float, float, float, float]]:
        """
        Find a box of the camera image in the composite.

        Args:
            box: Box (x1, y1, x2, y2) in panel coordinates, like the ROI
            roi: Region (x, y, width, height) that the view shows
            view_size: Size (width, height) of the view in the composite
            offset: X position of the view in the composite

        Returns:
            Box in the composite, cut off at the view, or None if it is outside
        """
        x, y, width, height = roi
        x1, x2 = (min(max((v - x) / width, 0), 1) * view_size[0] + offset for v in box[::2])
        y1, y2 = (min(max((v - y) / height, 0), 1) * view_size[1] for v in box[1::2])
        return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None

    def crop_source(self, frame: np.ndarray, roi: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Crop a ROI from a frame without reducing its resolution.

        Args:
            frame: Frame in camera resolution
            roi: ROI (x, y, width, height) in panel coordinates

        Returns:
            View on the region of the original frame
        """
        x, y, width, height = roi
        sx = frame.shape[1] / self.source_width
        sy = frame.shape[0] / self.source_height
        return frame[round(y * sy):round((y + height) * sy), round(x * sx):round((x + width) * sx)]

    def stack_frames_horizontally(self, frames: List[np.ndarray]) -> np.ndarray:
        """
        Stack frames horizontally.
        
        Args:
            frames: List of frames to stack
            
        Returns:
            Horizontally stacked frame
            
        Raises:
            ProcessingError: If stacking fails
        """
        if not frames:
            raise ProcessingError("No frames to stack")
        
        try:
            for frame in frames:
                validate_frame_dimensions(frame)
            
            stacked = np.hstack(frames)
            return stacked
        
        except Exception as e:
            raise ProcessingError(f"Error stacking frames: {e}") from e
    
    def resize_frame(
        self,
        frame: np.ndarray,
        target_size: Tuple[int, int]
    ) -> np.ndarray:
        """
        Resize frame to target size.
        
        Args:
            frame: Input frame
            target_size: Target size (width, height)
            
        Returns:
            Resized frame
        """
        validate_frame_dimensions(frame)
        return cv2.resize(frame, target_size)

