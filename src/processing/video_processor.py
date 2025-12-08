"""Video processing utilities."""

from typing import List, Tuple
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
                target_width = int(width * (target_height / height))
                normalized = cv2.resize(cropped, (target_width, target_height))
                
                result_frames.append(normalized)
            
            except Exception as e:
                raise ProcessingError(f"Error normalizing frame {i}: {e}") from e
        
        return result_frames
    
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

